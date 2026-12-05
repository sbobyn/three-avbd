// GpuSolverOptions.gridLevels 'median' (STE-3757) against the default on a mixed-size pour (tests/helpers/mixed-sizes.ts):
// with storage sized for the worst case and no adapt, neither run overflows, so each is the same bits every time
// (GpuSolverOptions.capacity). Every step the two must count the same pairs, manifolds and contacts and hold the same
// bodies to the bit: the same pairs found, in a different order, reach the same state.

import assert from 'node:assert/strict';
import { GpuSolver3D, type GpuSolverOptions } from '../src/avbd3d/gpu/solver.ts';
import { mixedSizes } from '../tests/helpers/mixed-sizes.ts';
import { gpuTest } from './device.ts';

const STEPS = 120;

/** FNV-1a over the words of `a`. */
function hash(a: Float32Array): number {
  const u = new Uint32Array(a.buffer, a.byteOffset, a.length);
  let h = 0x811c9dc5;
  for (let i = 0; i < u.length; i++) h = Math.imul(h ^ u[i], 0x01000193) >>> 0;
  return h;
}

gpuTest("gridLevels 'median': the default's pairs, manifolds, contacts and bodies at every step of a mixed-size pour", async (device) => {
  const make = (extra: GpuSolverOptions) => new GpuSolver3D(device, mixedSizes(400, 72), { spatialSort: false, capacity: { pairs: 16384, manifolds: 16384, contacts: 65536, colors: 48 }, ...extra });
  const plain = make({});
  const median = make({ gridLevels: 'median' });
  try {
    plain.step();
    median.step();
    // The fixture splits under 'median' and not by default
    assert.equal(Reflect.get(plain, 'fineCellSize'), Reflect.get(plain, 'cellSize'));
    assert.ok(Reflect.get(median, 'fineCellSize') < Reflect.get(median, 'cellSize') / 3);
    let touching = 0;
    for (let step = 1; step <= STEPS; step++) {
      if (step > 1) { plain.step(); median.step(); }
      const [a, b] = [await plain.readCounters(), await median.readCounters()];
      assert.equal(a.overflow, 0, `step ${step}: the default overflowed`);
      assert.equal(b.overflow, 0, `step ${step}: 'median' overflowed`);
      assert.deepEqual([b.pairs, b.manifolds, b.contacts], [a.pairs, a.manifolds, a.contacts], `step ${step}: counts`);
      assert.equal(hash(await median.readBodies()), hash(await plain.readBodies()), `step ${step}: bodies`);
      touching = Math.max(touching, a.manifolds);
    }
    // The pour reached the large boxes: small on large, large on large
    assert.ok(touching > 300, `manifolds at most ${touching}`);
  } finally {
    plain.destroy();
    median.destroy();
  }
});
