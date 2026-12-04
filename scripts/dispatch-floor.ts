// What a dispatch costs by itself (STE-3332 S6, docs/FINDINGS.md 2026-12-04 "Where a mostly-asleep step's
// time goes"): one compute pass of `n` dispatches of a kernel that does nothing, direct (1 workgroup) or
// indirect (0 workgroups, as the solver's empty colours), each with its setPipeline and setBindGroup as
// the solver encodes them, and with setBindGroup and dispatch only. Host: the time to encode and submit;
// GPU: timestamps at the pass's start and end. Medians of 200 submits. Run alone (pgrep -fl "bench3d|bench2d|tests-gpu").
//
//   node --experimental-transform-types --no-warnings scripts/dispatch-floor.ts [n]

import { device, skip } from '../tests-gpu/device.ts';

if (skip || !device) {
  console.log(`skipped: ${skip}`);
  process.exit(0);
}
const gpu = device;
const n = Number(process.argv[2] ?? 100);
const module = gpu.createShaderModule({ code: '@group(0) @binding(0) var<storage, read_write> x: array<u32>;\n@compute @workgroup_size(64) fn main() { if (x[0] == 12345u) { x[1] = 1u; } }' });
const pipeline = gpu.createComputePipeline({ label: 'nothing', layout: 'auto', compute: { module, entryPoint: 'main' } });
const data = gpu.createBuffer({ size: 16, usage: GPUBufferUsage.STORAGE });
const group = gpu.createBindGroup({ layout: pipeline.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: data } }] });
const args = gpu.createBuffer({ size: 12, usage: GPUBufferUsage.INDIRECT | GPUBufferUsage.COPY_DST });
gpu.queue.writeBuffer(args, 0, new Uint32Array([0, 1, 1]));
const querySet = gpu.createQuerySet({ type: 'timestamp', count: 2 });
const resolve = gpu.createBuffer({ size: 16, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC });
const read = gpu.createBuffer({ size: 16, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });

async function run(kind: 'direct' | 'indirect', full: boolean, count: number): Promise<{ host: number; gpu: number }> {
  const host: number[] = [];
  const times: number[] = [];
  for (let k = 0; k < 200; k++) {
    const t = performance.now();
    const encoder = gpu.createCommandEncoder();
    const pass = encoder.beginComputePass({ timestampWrites: { querySet, beginningOfPassWriteIndex: 0, endOfPassWriteIndex: 1 } });
    pass.setPipeline(pipeline);
    for (let i = 0; i < count; i++) {
      if (full) pass.setPipeline(pipeline);
      pass.setBindGroup(0, group);
      if (kind === 'direct') pass.dispatchWorkgroups(1);
      else pass.dispatchWorkgroupsIndirect(args, 0);
    }
    pass.end();
    encoder.resolveQuerySet(querySet, 0, 2, resolve, 0);
    encoder.copyBufferToBuffer(resolve, 0, read, 0, 16);
    gpu.queue.submit([encoder.finish()]);
    host.push(performance.now() - t);
    await read.mapAsync(GPUMapMode.READ);
    const s = new BigUint64Array(read.getMappedRange().slice(0));
    read.unmap();
    times.push(Number(s[1] - s[0]) / 1e6);
  }
  const median = (v: number[]) => [...v].sort((a, b) => a - b)[v.length >> 1];
  return { host: median(host), gpu: median(times) };
}

console.log(`| ${n} dispatches in one pass | host ms (encode + submit) | GPU ms | host µs a dispatch | GPU µs a dispatch |`);
console.log('|---|---|---|---|---|');
const zero = { direct: await run('direct', false, 0) };
for (const [kind, full] of [['direct', true], ['indirect', true], ['direct', false], ['indirect', false]] as const) {
  const r = await run(kind, full, n);
  const label = `${kind}${kind === 'indirect' ? ' (0 workgroups)' : ' (1 workgroup)'}, ${full ? 'setPipeline + setBindGroup + dispatch' : 'setBindGroup + dispatch'}`;
  console.log(`| ${label} | ${r.host.toFixed(3)} | ${r.gpu.toFixed(3)} | ${((1000 * (r.host - zero.direct.host)) / n).toFixed(2)} | ${((1000 * (r.gpu - zero.direct.gpu)) / n).toFixed(2)} |`);
}
console.log(`| none (the pass alone) | ${zero.direct.host.toFixed(3)} | ${zero.direct.gpu.toFixed(3)} | | |`);
process.exit(0);
