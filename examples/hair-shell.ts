// A generated shell has a continuous lining as well as loose outer locks.
// Follow the rigid head at the lining, fading to guide motion across 24 mm.
import { HEAD, R } from './hair-scene.ts';

const shader = `
struct Head { centre: vec4f, q: vec4f }
@group(0) @binding(0) var<uniform> head: Head;
@group(0) @binding(1) var<storage,read> rest: array<vec4f>;
@group(0) @binding(2) var<storage,read_write> points: array<vec4f>;

@compute @workgroup_size(64)
fn fit(@builtin(global_invocation_id) id: vec3u) {
  let i = id.x;
  if (i >= arrayLength(&rest)) { return; }
  let r = rest[i].xyz;
  let q = head.q;
  let rigid = r + 2.0 * cross(q.xyz, cross(q.xyz,r) + q.w*r);
  let clearance = head.centre.w;
  let weight = 0.65 * smoothstep(clearance, clearance + 0.024, length(r));
  var d = mix(rigid, points[i].xyz - head.centre.xyz, weight);
  if (length(d) < 0.00001) { d = rigid; }
  points[i] = vec4f(head.centre.xyz + d * max(1.0, clearance/length(d)), points[i].w);
}`;

export function createShellFit(device: GPUDevice, output: GPUBuffer, xyz: ArrayLike<number>) {
  const count = xyz.length/3;
  if (!count || !Number.isInteger(count) || output.size !== 16*count) throw new Error('Hair shell size mismatch');
  const data = new Float32Array(4*count);
  for (let i=0; i<count; i++) for (let j=0; j<3; j++) data[4*i+j] = xyz[3*i+j]-HEAD[j];
  const module = device.createShaderModule({ code: shader, label: 'Hair shell' });
  const pipeline = device.createComputePipeline({ layout: 'auto', compute: { module, entryPoint: 'fit' } });
  const usage = GPUBufferUsage.COPY_DST;
  const rest = device.createBuffer({ size: data.byteLength, usage: usage | GPUBufferUsage.STORAGE });
  let params: GPUBuffer | undefined;
  function dispose() { rest.destroy(); params?.destroy(); }
  try {
    const head = params = device.createBuffer({ size: 32, usage: usage | GPUBufferUsage.UNIFORM });
    device.queue.writeBuffer(rest,0,data);
    const group = device.createBindGroup({ layout: pipeline.getBindGroupLayout(0),
      entries: [head,rest,output].map((buffer,binding) => ({ binding, resource: { buffer } })) });
    const pose = new Float32Array(8);
    return {
      dispose,
      update(centre: readonly number[], rotation: readonly number[]) {
        pose.set(centre);
        pose[3] = R+.001;
        pose.set(rotation,4);
        device.queue.writeBuffer(head,0,pose);
        const encoder = device.createCommandEncoder();
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipeline);
        pass.setBindGroup(0,group);
        pass.dispatchWorkgroups(Math.ceil(count/64));
        pass.end();
        device.queue.submit([encoder.finish()]);
      },
    };
  } catch (error) { dispose(); throw error; }
}
