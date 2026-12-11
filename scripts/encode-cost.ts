// What a compute command costs the host to encode in Dawn (STE-3288, 2026-12-10): the floor under a step's encode
// time. One encoder and one pass with 500 of a command, 120 times; the median, less the empty pass's, over 500.
// Headless Dawn on the machine it runs on (measured on an M4 Max only; nothing here is a claim for the M1 or the
// GTX 1080). The commands launch one workgroup of a kernel that does nothing, so the GPU's time is not in it.
//
// 2026-12-10, M4 Max: an encoder, a pass, finish and submit 12.0 µs; dispatchWorkgroups 0.40 µs;
// dispatchWorkgroupsIndirect 7.84 µs (Dawn validates its arguments on the GPU); setPipeline 0.28 µs; setBindGroup
// 0.38 µs, 0.73 µs with a dynamic offset. A step of N direct dispatches costs at least 12 + 0.40 N µs, and about
// 1.4 µs a dispatch that also sets a pipeline and a dynamic offset.
//
// Run: node --experimental-transform-types --no-warnings scripts/encode-cost.ts
import { device, skip } from '../tests-gpu/device.ts';

if (!device) {
  console.log(`skipped: ${skip}`);
  process.exit(0);
}
const gpu: GPUDevice = device;
const median = (xs: number[]) => [...xs].sort((a, b) => a - b)[Math.floor(xs.length / 2)];

const code = `struct P { c: u32, a: f32, p0: u32, p1: u32 }
@group(0) @binding(0) var<storage, read_write> x: array<u32>;
@group(1) @binding(0) var<uniform> pass_: P;
@compute @workgroup_size(64) fn main() { if (x[0] == 12345u + pass_.c) { x[1] = 1u; } }`;
const module = gpu.createShaderModule({ code });
const l0 = gpu.createBindGroupLayout({ entries: [{ binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } }] });
const l1 = gpu.createBindGroupLayout({ entries: [{ binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform', hasDynamicOffset: true, minBindingSize: 16 } }] });
const layout = gpu.createPipelineLayout({ bindGroupLayouts: [l0, l1] });
const pipes = [0, 1].map((i) => gpu.createComputePipeline({ label: `p${i}`, layout, compute: { module, entryPoint: 'main' } }));
const data = gpu.createBuffer({ size: 16, usage: GPUBufferUsage.STORAGE });
const uni = gpu.createBuffer({ size: 256 * 64, usage: GPUBufferUsage.UNIFORM });
const g0 = gpu.createBindGroup({ layout: l0, entries: [{ binding: 0, resource: { buffer: data } }] });
const g1 = gpu.createBindGroup({ layout: l1, entries: [{ binding: 0, resource: { buffer: uni, size: 16 } }] });
const args = gpu.createBuffer({ size: 12 * 64, usage: GPUBufferUsage.INDIRECT | GPUBufferUsage.COPY_DST });
gpu.queue.writeBuffer(args, 0, new Uint32Array(3 * 64).fill(1));
const off = new Uint32Array(1);
const N = 500;
type Body = (pass: GPUComputePassEncoder, i: number) => void;
const cases: [string, Body][] = [
  ['nothing (pass only)', () => {}],
  ['setPipeline (alternating two)', (p, i) => p.setPipeline(pipes[i & 1])],
  ['setPipeline (same one)', (p) => p.setPipeline(pipes[0])],
  ['setBindGroup(0, group)', (p) => p.setBindGroup(0, g0)],
  ['setBindGroup(1, group, Uint32Array offset)', (p, i) => { off[0] = (i % 64) * 256; p.setBindGroup(1, g1, off, 0, 1); }],
  ['dispatchWorkgroups(1)', (p) => p.dispatchWorkgroups(1)],
  ['dispatchWorkgroupsIndirect', (p, i) => p.dispatchWorkgroupsIndirect(args, (i % 64) * 12)],
  ['setBindGroup(dyn) + dispatchWorkgroups(1)', (p, i) => { off[0] = (i % 64) * 256; p.setBindGroup(1, g1, off, 0, 1); p.dispatchWorkgroups(1); }],
  ['setBindGroup(dyn) + dispatchIndirect', (p, i) => { off[0] = (i % 64) * 256; p.setBindGroup(1, g1, off, 0, 1); p.dispatchWorkgroupsIndirect(args, (i % 64) * 12); }],
  ['setPipeline(alt) + setBindGroup(dyn) + dispatchIndirect', (p, i) => { p.setPipeline(pipes[i & 1]); off[0] = (i % 64) * 256; p.setBindGroup(1, g1, off, 0, 1); p.dispatchWorkgroupsIndirect(args, (i % 64) * 12); }],
];
const run = async (body: Body, n: number) => {
  const enc: number[] = [], fin: number[] = [], sub: number[] = [], all: number[] = [];
  for (let k = 0; k < 120; k++) {
    const t0 = performance.now();
    const encoder = gpu.createCommandEncoder();
    const pass = encoder.beginComputePass();
    pass.setPipeline(pipes[0]); pass.setBindGroup(0, g0); off[0] = 0; pass.setBindGroup(1, g1, off, 0, 1);
    for (let i = 0; i < n; i++) body(pass, i);
    pass.end();
    const t1 = performance.now();
    const buffer = encoder.finish();
    const t2 = performance.now();
    gpu.queue.submit([buffer]);
    const t3 = performance.now();
    enc.push(t1 - t0); fin.push(t2 - t1); sub.push(t3 - t2); all.push(t3 - t0);
    if (k % 10 === 9) await gpu.queue.onSubmittedWorkDone();
  }
  return { enc: median(enc), fin: median(fin), sub: median(sub), all: median(all) };
};
const base = await run(cases[0][1], 0);
console.log(`fixed cost of one encoder + one pass + finish + submit: encode ${(1000 * base.enc).toFixed(1)} µs, finish ${(1000 * base.fin).toFixed(1)} µs, submit ${(1000 * base.sub).toFixed(1)} µs, total ${(1000 * base.all).toFixed(1)} µs`);
for (const [name, body] of cases.slice(1)) {
  const r = await run(body, N);
  const per = (a: number, b: number) => ((1000 * (a - b)) / N).toFixed(2);
  console.log(`${name}: per command, encode ${per(r.enc, base.enc)} µs, finish ${per(r.fin, base.fin)} µs, submit ${per(r.sub, base.sub)} µs, total ${per(r.all, base.all)} µs`);
}
process.exit(0);
