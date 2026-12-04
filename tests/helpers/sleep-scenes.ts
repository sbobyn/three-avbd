// Scenes of the sleeping tests (tests/sleeping*.test.ts, scripts/sleep-s2b.ts), shared by the GPU
// sleeping tests (tests-gpu/sleeping.gpu.test.ts) and scripts/sleep-gpu.ts.

import { Rigid } from '../../src/avbd3d/ref/body.ts';
import { Joint } from '../../src/avbd3d/ref/forces.ts';
import { sceneByName } from '../../src/avbd3d/ref/scenes.ts';
import type { Solver } from '../../src/avbd3d/ref/solver.ts';

export const ground = (s: Solver): Rigid => new Rigid(s, [100, 100, 1], 0, 0.5, [0, 0, 0]);

/** n unit boxes stacked from z0 (centres 1 apart), at (x, y). */
export const column = (s: Solver, n: number, x = 0, y = 0, z0 = 1): Rigid[] => Array.from({ length: n }, (_, i) => new Rigid(s, [1, 1, 1], 1, 0.5, [x, y, z0 + i]));

/** A seeded n×n×layers pile of jittered boxes dropped on the ground (tests/sleeping.test.ts: 3×3×3; scripts/sleep-s2b.ts: 10×10×10). */
export function pile(s: Solver, n = 3, layers = 3, seed = 1, groundSize = 100): Rigid[] {
  new Rigid(s, [groundSize, groundSize, 1], 0, 0.5, [0, 0, 0]);
  let state = seed;
  const rnd = (): number => ((state = (state * 1664525 + 1013904223) >>> 0) / 2 ** 32) * 2 - 1;
  const out: Rigid[] = [];
  for (let k = 0; k < layers; k++) for (let j = 0; j < n; j++) for (let i = 0; i < n; i++) {
    const b = new Rigid(s, [0.8 + 0.2 * rnd(), 0.8 + 0.2 * rnd(), 0.6], 1, 0.5, [i * 1.2 + 0.2 * rnd(), j * 1.2 + 0.2 * rnd(), 1 + k * 0.9]);
    const a = 0.3 * rnd();
    b.positionAng.set([0, 0, Math.sin(a / 2), Math.cos(a / 2)]);
    out.push(b);
  }
  return out;
}

/** Running bond: bricks 1 × 0.5 × 0.5, every other course offset by half a brick. */
export function wall(s: Solver, wide = 6, courses = 10): void {
  ground(s);
  for (let k = 0; k < courses; k++) for (let i = 0; i < wide; i++) new Rigid(s, [1, 0.5, 0.5], 1, 0.5, [i * 1.01 + (k % 2) * 0.5, 0, 0.75 + k * 0.5]);
}

/** Four slabs and a five-link ball-jointed chain lying on the top one. */
export function chainOnSlabs(s: Solver): void {
  ground(s);
  for (let i = 0; i < 4; i++) new Rigid(s, [3, 2, 1], 1, 0.5, [0, 0, 1 + i]);
  let prev: Rigid | null = null;
  for (let i = 0; i < 5; i++) {
    const link = new Rigid(s, [0.5, 0.3, 0.3], 1, 0.5, [-1.1 + i * 0.55, 0, 4.66]);
    if (prev) new Joint(s, prev, link, [0.275, 0, 0], [-0.275, 0, 0]);
    prev = link;
  }
}

/** The scenes the reference's sleep rule is checked on (S2, S2b). */
export const sleepScenes: [string, (s: Solver) => void][] = [
  ['Stack (10)', (s) => sceneByName('Stack').build(s)],
  ['Pyramid', (s) => sceneByName('Pyramid').build(s)],
  ['pile (3×3×3)', (s) => void pile(s)],
  ['chain on slabs', chainOnSlabs],
  ['wall (6×10)', (s) => wall(s)],
];
