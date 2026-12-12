// Shared by the deep-arrivals diagnostic and the CCD regression (STE-3760).
import { B_POS, B_ROT, B_SIZE, BODY_FLOATS } from '../../src/avbd3d/gpu/layout.ts';
import type { Quat } from '../../src/lib/index.ts';

export const N = 10, SPACING = 1.6, HALF_FLOOR = N * SPACING * 1.5;

/** Lowest y of box slot i's corners: centre y − Σ_k |R_yk| h_k. */
export function lowest(b: Float32Array, i: number): number {
  const o = i * BODY_FLOATS;
  const [x, y, z, w] = [b[o + B_ROT], b[o + B_ROT + 1], b[o + B_ROT + 2], b[o + B_ROT + 3]];
  const r = [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)];
  return b[o + B_POS + 1] - (Math.abs(r[0]) * b[o + B_SIZE] + Math.abs(r[1]) * b[o + B_SIZE + 1] + Math.abs(r[2]) * b[o + B_SIZE + 2]) / 2;
}
/** The 2,000 boxes' sizes and rotations, in rest-depth.ts's order (layer y, then x, then z). */
export function boxSpecs(): { size: [number, number, number]; rotation: Quat; x: number; z: number; layer: number }[] {
  let seed = 12345;
  const rand = () => ((seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0) / 2 ** 32);
  const out: ReturnType<typeof boxSpecs> = [];
  for (let y = 0; y < 20; y++) for (let x = 0; x < N; x++) for (let z = 0; z < N; z++) {
    const q = [rand() - 0.5, rand() - 0.5, rand() - 0.5, rand() - 0.5];
    const l = Math.hypot(...q);
    out.push({ rotation: q.map((c) => c / l) as Quat, size: [0.5 + rand() * 0.7, 0.5 + rand() * 0.7, 0.5 + rand() * 0.7], x: (x - N / 2) * SPACING, z: (z - N / 2) * SPACING, layer: y });
  }
  return out;
}

/** Split corner descent into translation and change of vertical support.
 * Positive values move the lowest corner down. The latter includes rotation. */
export function cornerMotion(before: Float32Array, after: Float32Array, slot: number) {
  const y = slot * BODY_FLOATS + B_POS + 1;
  const clearance = lowest(before, slot);
  const depth = -lowest(after, slot);
  const descent = before[y] - after[y];
  const supportChange = clearance + depth - descent;
  if (![clearance, depth, descent, supportChange].every(Number.isFinite)) throw new Error('Invalid arrival at slot ' + slot);
  return { clearance, depth, descent, supportChange };
}
