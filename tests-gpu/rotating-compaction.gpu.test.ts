// rotatingCompaction (STE-3748, GpuSolverOptions.rotatingCompaction) on a small jointed drop (src/avbd3d/bench-scenes.ts
// jointedDrop(3, 2, 16): 1157 bodies, a jointed net catching jointed stacks), 300 steps with the adaptation awaited every
// 10 steps. The default keeps the colours its first steps needed (stragglers at the cap's last colour hold the top); with
// the option the colouring compacts. Bounds stated before writing the test (2026-12-04, from scripts/recolour-scenes.ts on
// the 34k drop: 30 colours against 10): the option ends with at least 5 fewer colours than the default, nothing pending,
// never more pending at a readback than the default, and two runs with the option are bit-identical (bodies and colours).

import assert from 'node:assert/strict';
import { jointedDrop } from '../src/avbd3d/bench-scenes.ts';
import { GpuSolver3D } from '../src/avbd3d/gpu/solver.ts';
import { Solver } from '../src/avbd3d/ref/solver.ts';
import { gpuTest } from './device.ts';

async function words(device: GPUDevice, buffer: GPUBuffer, count: number): Promise<Uint32Array> {
  const staging = device.createBuffer({ size: count * 4, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
  try {
    const encoder = device.createCommandEncoder();
    encoder.copyBufferToBuffer(buffer, 0, staging, 0, count * 4);
    device.queue.submit([encoder.finish()]);
    await staging.mapAsync(GPUMapMode.READ);
    return new Uint32Array(staging.getMappedRange().slice(0));
  } finally {
    staging.destroy();
  }
}

async function drop(device: GPUDevice, rotatingCompaction: boolean) {
  const ref = new Solver();
  jointedDrop(ref, 3, 2, 16);
  const gpu = new GpuSolver3D(device, ref, rotatingCompaction ? { rotatingCompaction } : {});
  try {
    let pending = 0;
    for (let i = 0; i < 300; i++) {
      gpu.step();
      if (i % 10 === 0) {
        const counters = await gpu.readCounters();
        pending = Math.max(pending, counters.clashes);
        gpu.adapt(counters);
      }
    }
    const counters = await gpu.readCounters();
    const colour = (gpu as unknown as { storage: { colorBuffer: GPUBuffer } }).storage.colorBuffer;
    return { colours: counters.colors, pendingAtEnd: counters.clashes, pending, bodies: new Uint32Array((await gpu.readBodies()).buffer), colour: await words(device, colour, ref.bodies.length) };
  } finally {
    gpu.destroy();
  }
}

gpuTest('rotatingCompaction: a jointed drop compacts its colours, deterministically', async (device) => {
  const plain = await drop(device, false);
  const on = await drop(device, true);
  assert.ok(on.colours <= plain.colours - 5, `colours ${on.colours} with the option, ${plain.colours} without`);
  assert.equal(on.pendingAtEnd, 0);
  assert.ok(on.pending <= plain.pending, `most pending at a readback ${on.pending} with the option, ${plain.pending} without`);
  const again = await drop(device, true);
  assert.equal(again.colours, on.colours);
  assert.deepEqual(again.bodies, on.bodies, 'bodies bit-identical between runs');
  assert.deepEqual(again.colour, on.colour, 'colours bit-identical between runs');
});
