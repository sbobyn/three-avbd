import assert from 'node:assert/strict';
import { B_ANGVEL, B_MOMENT, B_POS, B_SIZE, B_VEL, BODY_FLOATS } from '../src/avbd3d/gpu/layout.ts';
import { GpuSolver3D } from '../src/avbd3d/gpu/solver.ts';
import { Rigid } from '../src/avbd3d/ref/body.ts';
import { Solver } from '../src/avbd3d/ref/solver.ts';
import { sphere } from '../src/avbd3d/shapes.ts';
import { gpuTest } from './device.ts';

// All 48 drops at one rate share a floor. Keep every frame for the energy ceiling.
for (const hz of [60, 120]) gpuTest(`flat and round rebounds at ${hz} Hz`, async device => {
  const s = new Solver();
  s.dt = 1 / hz;
  s.gravity = -9.81;
  s.restitutionCombine = 'max';
  new Rigid(s, [24, 24, 1], 0, 0.5, [0, 0, -0.5]);
  const drops = [];
  for (const shape of ['sphere', 'box']) for (const h of [0.5, 1, 2, 5]) for (const e of [0, 0.3, 0.5, 0.7, 0.9, 1]) {
    const index = s.bodies.length;
    const pos = [(index % 7 - 3) * 3, (Math.floor(index / 7) - 3) * 3, h + 0.5];
    const b = shape === 'sphere' ? sphere(s, 0.5, 1, 0.5, pos) : new Rigid(s, [1, 1, 1], 1, 0.5, pos);
    b.restitution = e;
    drops.push({ shape, h, e, index, hits: 0, prev: 0, peak: 0, apex: -Infinity, impacts: [] as number[][] });
  }
  const g = new GpuSolver3D(device, s, { spatialSort: false, directPrimal: true, directDual: true });
  const bytes = s.bodies.length * BODY_FLOATS * 4;
  const frames = device.createBuffer({ size: bytes * 32, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
  try {
    for (let step = 0; step < 25 * hz; step += 32) {
      for (let f = 0; f < 32; f++) {
        g.step();
        const encoder = device.createCommandEncoder();
        encoder.copyBufferToBuffer(g.bodyBuffer, 0, frames, f * bytes, bytes);
        device.queue.submit([encoder.finish()]);
      }
      await frames.mapAsync(GPUMapMode.READ);
      const data = new Float32Array(frames.getMappedRange());
      for (let f = 0; f < 32; f++) for (const d of drops) {
        const o = f * bytes / 4 + d.index * BODY_FLOATS;
        const z = data[o + B_POS + 2] - 0.5, v = data[o + B_VEL + 2];
        let kinetic = 0;
        for (let k = 0; k < 3; k++) kinetic += data[o+B_VEL+k] ** 2 + data[o+B_MOMENT+k] / data[o+B_SIZE+3] * data[o+B_ANGVEL+k] ** 2;
        d.peak = Math.max(d.peak, (z + kinetic / 19.62) / d.h);
        if (d.prev < 0 && v > 0) {
          d.hits++;
          if (d.e === 1) d.impacts.push([step + f + 1, z, v, ...data.slice(o + B_ANGVEL, o + B_ANGVEL + 3)]);
        }
        if (d.hits === 1) d.apex = Math.max(d.apex, z);
        d.prev = v;
      }
      frames.unmap();
      if (drops.every(d => d.e !== 1 || d.hits >= 10)) break;
    }
    for (const shape of ['sphere', 'box']) {
      const group = drops.filter(d => d.shape === shape);
      const error = Math.max(...group.filter(d => d.e).map(d => Math.abs(d.apex / (d.e ** 2 * d.h) - 1)));
      const peak = Math.max(...group.filter(d => d.e === 1).map(d => d.peak));
      console.log({ hz, shape, error, peak });
    }
    for (const d of drops) {
      assert.ok(d.e ? Math.abs(d.apex / (d.e ** 2 * d.h) - 1) <= 0.05 : d.apex <= 0, JSON.stringify(d));
      if (d.e === 1) assert.ok(d.hits >= 10 && d.peak <= 1.01, JSON.stringify(d));
    }
  } finally { frames.destroy(); g.destroy(); }
});
