import { Quaternion, Vector3 } from 'three';
import type { HairBinding } from '../cook/hair-binding.ts';
import { strandSources, type StrandSet } from './strands.ts';

export type HairRig = HairBinding | { bindingA: HairBinding; bindingB: HairBinding; blend: Float32Array };

// One 48-byte record per influence. The index fits exactly in f32
// for supported guide counts.
function shader(pair: boolean) {
  return /* wgsl */ `
struct Link { info: vec4f, offset: vec4f, rest: vec4f }
@group(0) @binding(0) var<storage,read> points: array<vec4f>;
@group(0) @binding(1) var<storage,read> rotations: array<vec4f>;
@group(0) @binding(2) var<storage,read> links: array<Link>;
@group(0) @binding(3) var<storage,read_write> vertices: array<vec4f>;

fn rotate(q: vec4f, v: vec3f) -> vec3f {
  return v + 2.0 * cross(q.xyz, cross(q.xyz, v) + q.w * v);
}
fn deform(link: Link) -> vec3f {
  let i = u32(link.info.x);
  let a = points[i].xyz;
  let b = points[i+1u].xyz;
  let p = mix(a,b,link.info.y);
  if (link.info.z > 0.0) {
    // Offset stored in the rest segment's local frame.
    return p + rotate(normalize(rotations[i]), link.offset.xyz);
  }
  let d = b-a;
  if (dot(d,d) == 0.0) { return p + link.offset.xyz; }
  let u = normalize(link.rest.xyz);
  let v = normalize(d);
  let axis = cross(u,v);
  var q = vec4f(axis, 1.0 + dot(u,v));
  if (q.w < 1e-6) {
    if (dot(axis,axis) > 2e-8) {
      q.w = dot(axis,axis) / (1.0 - dot(u,v));
    } else {
      q = vec4f(select(vec3f(0,-u.z,u.y),vec3f(-u.y,u.x,0),abs(u.x)>abs(u.z)),0);
    }
  }
  return p + rotate(normalize(q),link.offset.xyz);
}
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3u) {
  if (id.x >= arrayLength(&vertices)) { return; }
  ${pair ? `let first = links[2u*id.x];
  let pos = mix(deform(first),deform(links[2u*id.x+1u]),first.info.w);` : 'let pos = deform(links[id.x]);'}
  vertices[id.x] = vec4f(pos,1);
}`;
}

export function packHairRig(rig: HairRig, strands: StrandSet, limit: number) {
  const bindings = 'bindingA' in rig ? [rig.bindingA, rig.bindingB] : [rig];
  const n = bindings[0].starts.length, count = strands.verts * strands.count;
  if (!n || count > 2**24 || n*bindings.length*48 > limit) throw new RangeError('Hair rig size');
  const blend = 'bindingA' in rig ? rig.blend : undefined;
  if (bindings.length === 2 && (!(blend instanceof Float32Array) || blend.length !== n))
    throw new RangeError('Hair blend shape');
  const data = new Float32Array(n*bindings.length*12);
  const v = new Vector3(), q = new Quaternion();
  for (const [j, b] of bindings.entries()) {
    if (b.verts !== strands.verts || b.guideVertices !== count || b.starts.length !== n ||
        b.t.length !== n || b.offsets.length !== n*3 || b.frames.length !== n*(b.twist ? 4 : 3))
      throw new RangeError('Hair binding shape');
    for (let i = 0; i < n; i++) {
      const k = (i*bindings.length+j)*12, start = b.starts[i], t = b.t[i], mix = blend?.[i] ?? 0;
      if (!Number.isInteger(start) || start < 0 || start >= count || start % b.verts === b.verts-1 ||
          !(t >= 0 && t <= 1 && mix >= 0 && mix <= 1)) throw new RangeError('Hair binding index or weight');
      data.set([start,t,+b.twist,mix], k);
      v.fromArray(b.offsets, i*3);
      if (b.twist) {
        q.fromArray(b.frames, i*4);
        if (!(Math.abs(q.lengthSq()-1) < .001)) throw new RangeError('Hair frame');
        v.applyQuaternion(q.normalize().invert());
      } else {
        const tangent = b.frames.subarray(i*3,i*3+3);
        if (!(Math.abs(Math.hypot(...tangent)-1) < 1e-5)) throw new RangeError('Hair tangent');
        data.set(tangent, k+8);
      }
      v.toArray(data, k+4);
    }
  }
  if (!data.every(Number.isFinite)) throw new RangeError('Non-finite hair binding');
  return { data, n, pair: bindings.length === 2 };
}

/** Borrow the output until dispose or strand removal. Dispatch after stepping and before rendering. */
export function createHairDeformer(strands: StrandSet, rig: HairRig) {
  return bindHairOutput(strands, rig);
}

// Only the renderer bridge supplies a destination. Never accept arbitrary
// application buffers that might alias a solver or a different device.
export function bindHairOutput(strands: StrandSet, rig: HairRig, destination?: GPUBuffer) {
  const source = strandSources.get(strands);
  if (!source || !strands.alive) throw new Error('Expected live World strands');
  const { device, solver, releases } = source;
  const { data, n, pair } = packHairRig(rig, strands, Math.min(device.limits.maxBufferSize,device.limits.maxStorageBufferBindingSize));
  if (Math.ceil(n/64) > device.limits.maxComputeWorkgroupsPerDimension) throw new RangeError('Hair dispatch size');
  if (destination && (destination.size !== 16*n || !(destination.usage & GPUBufferUsage.STORAGE) ||
      destination.mapState !== 'unmapped' || destination === solver.positionBuffer || destination === solver.orientationBuffer))
    throw new RangeError('Hair output buffer');
  const module = device.createShaderModule({ label: 'hair skinning', code: shader(pair) });
  const pipeline = device.createComputePipeline({ layout: 'auto', compute: { module, entryPoint: 'main' } });
  const links = device.createBuffer({ size: data.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
  let owned: GPUBuffer | undefined, disposed = false;
  function dispose() {
    if (disposed) return;
    disposed = true;
    releases.delete(dispose);
    links.destroy();
    owned?.destroy();
  }
  try {
    const output = destination ?? (owned = device.createBuffer({ size: 16*n,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_SRC }));
    device.queue.writeBuffer(links, 0, data);
    const buffers = [solver.positionBuffer, solver.orientationBuffer, links, output];
    const group = device.createBindGroup({ layout: pipeline.getBindGroupLayout(0),
      entries: buffers.map((buffer,binding) => ({ binding, resource: { buffer } })) });
    releases.add(dispose);
    return {
      output, dispose,
      update() {
        if (disposed || !strands.alive) throw new Error('Hair deformer disposed');
        const encoder = device.createCommandEncoder();
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipeline);
        pass.setBindGroup(0, group);
        pass.dispatchWorkgroups(Math.ceil(n/64));
        pass.end();
        device.queue.submit([encoder.finish()]);
      },
    };
  } catch (e) { dispose(); throw e; }
}
