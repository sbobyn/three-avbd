// GpuSolverOptions.gridLevels (STE-3757), host side, on a recording fake device (no GPU). Absent or 'largest', every
// module, write and dispatch is exactly the default's. 'median' compiles, binds and dispatches the same; the only
// difference it may make is in the params writes' fine-level words (fineGrid: f[44..46]), and only where it splits.

import assert from 'node:assert/strict';
import { test } from 'node:test';
import { GpuSolver3D, type GpuSolverOptions } from '../src/avbd3d/gpu/solver.ts';
import { fakeDevice } from './helpers/fake-gpu-log.ts';
import { mixedSizes } from './helpers/mixed-sizes.ts';
import { rigidScene, rigidWorld, solverScenarios } from './helpers/sleep-scenarios.ts';

/** Bytes of the params block the fine level writes: f[44] fineCellSize, f[45] fineRadius, f[46] coarseDynamic. */
const FINE_GRID = [44 * 4, 47 * 4];

/** Lines of `on` that differ from `plain` only in the fine level's params bytes; anything else fails. */
function fineOnly(plain: string[], on: string[], name: string): number {
  assert.equal(on.length, plain.length, `${name}: as many calls`);
  let differ = 0;
  for (let i = 0; i < plain.length; i++) {
    if (on[i] === plain[i]) continue;
    assert.ok(plain[i].startsWith('w params 3d @0 '), `${name}: line ${i} differs and is not a params write`);
    const [a, b] = [plain[i], on[i]].map((l) => l.slice('w params 3d @0 '.length).split(','));
    assert.equal(b.length, a.length);
    for (let k = 0; k < a.length; k++) if (a[k] !== b[k]) assert.ok(k >= FINE_GRID[0] && k < FINE_GRID[1], `${name}: params byte ${k} differs`);
    differ++;
  }
  return differ;
}

test("gridLevels: absent and 'largest' are the default exactly; 'median' on scenes without a useful split too", async () => {
  for (const [name, run] of Object.entries(solverScenarios)) {
    const plain = run({});
    assert.deepEqual(run({ gridLevels: 'largest' }), plain, name);
    assert.deepEqual(run({ gridLevels: 'median' }), plain, name);
  }
  for (const extra of [{}, { sleep: true }] as const) {
    const plain = await rigidWorld(extra);
    assert.deepEqual(await rigidWorld({ ...extra, gridLevels: 'largest' }), plain);
    assert.deepEqual(await rigidWorld({ ...extra, gridLevels: 'median' }), plain);
  }
});

test("gridLevels 'median' on a mixed-size pour: only the fine level's params differ, re-picked when bodies change", () => {
  const run = (extra: GpuSolverOptions) => {
    const f = fakeDevice(8);
    const ref = mixedSizes(200, 72);
    const gpu = new GpuSolver3D(f.device, ref, { spatialSort: false, ...extra });
    const levels = () => [Reflect.get(gpu, 'cellSize'), Reflect.get(gpu, 'fineCellSize'), Reflect.get(gpu, 'fineRadius'), Reflect.get(gpu, 'coarseDynamic')] as number[];
    gpu.step();
    const first = levels();
    // Freeing 20 large boxes' mass (fixed): 52 large movers left, so the default's own rule splits too
    for (let i = 1; i <= 20; i++) ref.bodies[i].mass = 0;
    gpu.rewriteBodies(Uint32Array.from({ length: 20 }, (_, i) => i + 1), ref.bodies);
    gpu.step();
    return { log: f.log, first, second: levels() };
  };
  const plain = run({});
  const median = run({ gridLevels: 'median' });
  // The default: one level (the fine cell is the coarse one); 'median': small boxes (radius at most 0.5 √3 / 2) in finer cells
  assert.equal(plain.first[1], plain.first[0]);
  assert.ok(median.first[1] < median.first[0] / 3 && median.first[2] > 0.25 * Math.sqrt(3) && median.first[2] < 0.75 * Math.sqrt(3), `${median.first}`);
  assert.equal(median.first[0], plain.first[0], 'the coarse cells are the default\'s');
  assert.equal(median.first[3], true, 'large movers in the coarse level');
  // After the change both split at the small boxes
  assert.deepEqual(median.second, plain.second);
  assert.ok(plain.second[1] < plain.second[0]);
  assert.ok(fineOnly(plain.log, median.log, 'mixed') > 0);
});

test("gridLevels must be 'largest' or 'median'", async () => {
  for (const bad of ['fine', true, 1, null]) {
    assert.throws(() => new GpuSolver3D(fakeDevice(8).device, rigidScene(), { gridLevels: bad as never }), /gridLevels must be 'largest' or 'median'/);
    await assert.rejects(rigidWorld({ gridLevels: bad as never }), /gridLevels must be 'largest' or 'median'/);
  }
});
