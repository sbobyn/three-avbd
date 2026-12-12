// Gallery only. Contact candidates are the groom's root neighbours at similar arc lengths.
// This approximates local volume, not general self-collision between arbitrary crossing locks.
import { DT } from './hair-eval-scene.ts';

const LIMIT = 12;

/** Symmetric adjacency, each slot stores a guide index and a minimum gap in metres. Empty slots have zero gap. */
export function volumeLinks(rest: Float32Array, verts: number, pairs: readonly [number, number][]) {
  const guides = rest.length / (3 * verts);
  const links = new Float32Array(guides * LIMIT * 2);
  const degree = new Uint8Array(guides);
  // Represent less hair per guide as the count rises. Root spacing limits pressure at a narrow tie.
  const width = Math.min(.009, .005 * Math.sqrt(2000 / guides));
  for (const [a, b] of pairs) {
    if (degree[a] >= LIMIT || degree[b] >= LIMIT) continue;
    const i = 3 * a * verts, j = 3 * b * verts;
    const spacing = Math.hypot(rest[i] - rest[j], rest[i + 1] - rest[j + 1], rest[i + 2] - rest[j + 2]);
    const gap = Math.min(width, .95 * spacing);
    if (!gap) continue;
    links.set([b, gap], 2 * (LIMIT * a + degree[a]++));
    links.set([a, gap], 2 * (LIMIT * b + degree[b]++));
  }
  return links;
}

// One lane owns one velocity. Positions remain read-only until the rod dispatch.
// A unilateral spring in each overlap, capped at 6 m/s² total per vertex. No tangential or attractive force.
const code = /* wgsl */ `
@group(0) @binding(0) var<storage, read> pos: array<vec4f>;
@group(0) @binding(1) var<storage, read_write> vel: array<vec4f>;
@group(0) @binding(2) var<storage, read> links: array<vec2f>;
override verts: u32;
@compute @workgroup_size(64)
fn volume(@builtin(global_invocation_id) id: vec3u) {
  let i = id.x;
  let k = i % verts;
  if (i >= arrayLength(&pos) || k == 0u) { return; }
  let base = i - k;
  let x = pos[i].xyz;
  var push = vec3f(0.0);
  for (var l = 0u; l < ${LIMIT}u; l++) {
    let link = links[(i / verts) * ${LIMIT}u + l];
    if (link.y == 0.0) { break; }
    let other = u32(link.x) * verts;
    for (var j = max(k - 1u, 1u); j <= min(k + 1u, verts - 1u); j++) {
      let d = x - pos[other + j].xyz;
      let d2 = dot(d, d);
      if (d2 < link.y * link.y) {
        // Distinct roots give opposite escape directions even at exact coincidence.
        let normal = select(pos[base].xyz - pos[other].xyz, d, d2 > 1e-14);
        push += normal * ((link.y - sqrt(d2)) * inverseSqrt(max(dot(normal, normal), 1e-16)));
      }
    }
  }
  let dv = push * (${DT} * min(1800.0, 6.0 / max(length(push), 1e-6)));
  vel[i] = vec4f(vel[i].xyz + dv, vel[i].w);
}
`;

export function buildHairVolume(device: GPUDevice, particles: { pos: GPUBuffer; vel: GPUBuffer }, rest: Float32Array, verts: number, pairs: readonly [number, number][]) {
  const data = volumeLinks(rest, verts, pairs);
  const module = device.createShaderModule({ label: 'hair volume', code });
  const pipeline = device.createComputePipeline({ layout: 'auto', compute: { module, entryPoint: 'volume', constants: { verts } } });
  const links = device.createBuffer({ label: 'hair volume links', size: data.byteLength, usage: GPUBufferUsage.STORAGE, mappedAtCreation: true });
  new Float32Array(links.getMappedRange()).set(data);
  links.unmap();
  const group = device.createBindGroup({
    layout: pipeline.getBindGroupLayout(0),
    entries: [particles.pos, particles.vel, links].map((buffer, binding) => ({ binding, resource: { buffer } })),
  });
  const groups = Math.ceil(rest.length / (3 * 64));
  return {
    encode(pass: GPUComputePassEncoder) {
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, group);
      pass.dispatchWorkgroups(groups);
    },
    destroy() { links.destroy(); },
  };
}
