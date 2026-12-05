// A mixed-size pour for GpuSolverOptions.gridLevels (STE-3757), shared by tests/grid-levels.test.ts and
// tests-gpu/grid-levels-median.gpu.test.ts: a fixed ground, `large` boxes of 1.5-2.5 m in two layers on a 3 m lattice
// and `small` boxes of 0.3-0.5 m above them, dropping in. With more than MAX_LARGE large movers, the default rule keeps
// one grid level sized by the large boxes and 'median' puts the small ones in a fine level.

import { Rigid } from '../../src/avbd3d/ref/body.ts';
import { Solver } from '../../src/avbd3d/ref/solver.ts';

export function mixedSizes(small: number, large: number, seed = 1): Solver {
  const ref = new Solver();
  let s = seed;
  const random = () => ((s = (Math.imul(s, 1664525) + 1013904223) >>> 0) / 2 ** 32);
  const side = Math.ceil(Math.sqrt(large / 2));
  const span = side * 3;
  new Rigid(ref, [span + 20, span + 20, 1], 0, 0.5, [0, 0, -0.5]);
  for (let i = 0; i < large; i++) {
    const k = i % (side * side);
    const e = 1.5 + random();
    new Rigid(ref, [e, e, e], 1, 0.5, [(k % side) * 3 - span / 2 + 1.5, Math.floor(k / side) * 3 - span / 2 + 1.5, 1.5 + 3 * Math.floor(i / (side * side)) + random() * 0.2]);
  }
  const row = Math.max(1, Math.floor(span / 0.6));
  for (let i = 0; i < small; i++) {
    const k = i % (row * row);
    const e = 0.3 + 0.2 * random();
    new Rigid(ref, [e, e, e], 1, 0.5, [(k % row) * 0.6 - span / 2 + 0.3, Math.floor(k / row) * 0.6 - span / 2 + 0.3, 7 + 0.6 * Math.floor(i / (row * row)) + random() * 0.05]);
  }
  return ref;
}
