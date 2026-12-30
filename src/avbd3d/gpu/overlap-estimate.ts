// How many broadphase pairs a batch of bodies starts with, for sizing contact storage before its
// first step (GpuSolver3D.addBodies, STE-3695): pairs, not both fixed and not both particles, whose
// bounding spheres and world AABBs overlap (the GPU broadphase's first two tests; the constructor's
// CPU estimate, solver.ts estimatePairs, adds a separating-axis test and took about 3 s on 500,000
// loose bodies). Exact up to `samples` bodies; past that, the neighbours of every k-th body counted
// and scaled, so its cost stays near one pass over the batch. Pure: tested on the CPU.

import { largestSmall } from './radii.ts';

/** What the estimate reads of a body (a reference Rigid has all of it). */
export interface OverlapBody {
  readonly positionLin: ArrayLike<number>;
  readonly positionAng: ArrayLike<number>;
  readonly size: ArrayLike<number>;
  readonly radius: number;
  readonly mass: number;
  readonly particle?: boolean;
}

/** Bodies counted exactly; a larger batch is sampled at a stride that counts about this many. */
export const OVERLAP_SAMPLES = 16384;

/**
 * Overlapping pairs among `bodies` (exact for up to `samples` bodies, else estimated from a
 * stride's sample). `round` says which bodies' AABB is their bounding sphere's (spheres, particles). `length`: the
 * World's unit (./units.ts), for the smallest cell.
 */
export function estimateOverlaps<B extends OverlapBody>(bodies: readonly B[], round: (b: B) => boolean, samples = OVERLAP_SAMPLES, length = 1): number {
  const n = bodies.length;
  if (n < 2) return 0;
  const pos = new Float64Array(3 * n);
  const half = new Float64Array(3 * n);
  const radius = new Float64Array(n);
  const flags = new Uint8Array(n); // 1 dynamic, 2 particle
  for (let i = 0; i < n; i++) {
    const b = bodies[i];
    const p = b.positionLin;
    pos[3 * i] = p[0];
    pos[3 * i + 1] = p[1];
    pos[3 * i + 2] = p[2];
    radius[i] = b.radius;
    flags[i] = (b.mass > 0 ? 1 : 0) | (b.particle ? 2 : 0);
    if (round(b)) {
      half[3 * i] = half[3 * i + 1] = half[3 * i + 2] = b.radius;
      continue;
    }
    // |R| times the half size: R's columns are the body's axes in the world
    const q = b.positionAng;
    const x = q[0], y = q[1], z = q[2], w = q[3];
    const sx = 0.5 * b.size[0], sy = 0.5 * b.size[1], sz = 0.5 * b.size[2];
    half[3 * i] = sx * Math.abs(1 - 2 * (y * y + z * z)) + sy * Math.abs(2 * (x * y - z * w)) + sz * Math.abs(2 * (x * z + y * w));
    half[3 * i + 1] = sx * Math.abs(2 * (x * y + z * w)) + sy * Math.abs(1 - 2 * (x * x + z * z)) + sz * Math.abs(2 * (y * z - x * w));
    half[3 * i + 2] = sx * Math.abs(2 * (x * z - y * w)) + sy * Math.abs(2 * (y * z + x * w)) + sz * Math.abs(1 - 2 * (x * x + y * y));
  }
  const overlap = (i: number, j: number) => {
    if (!((flags[i] | flags[j]) & 1) || (flags[i] & flags[j] & 2)) return false;
    let d2 = 0;
    for (let k = 0; k < 3; k++) {
      const d = pos[3 * i + k] - pos[3 * j + k];
      if (Math.abs(d) > half[3 * i + k] + half[3 * j + k]) return false;
      d2 += d * d;
    }
    const r = radius[i] + radius[j];
    return d2 <= r * r;
  };
  // The broadphase's classification (radii.ts): the largest radii are tested against everything,
  // the rest bin into cells twice the largest small radius, so a pair is at most a cell apart
  const maxSmall = largestSmall(radius.slice());
  const cell = Math.max(2 * maxSmall, 1e-3 * length);
  const cells = new Int32Array(3 * n);
  const isLarge = new Uint8Array(n);
  const large: number[] = [];
  const size = 2 ** Math.ceil(Math.log2(2 * n));
  const mask = size - 1;
  const hash = (x: number, y: number, z: number) => (Math.imul(x, 73856093) ^ Math.imul(y, 19349663) ^ Math.imul(z, 83492791)) & mask;
  const start = new Int32Array(size + 1);
  for (let i = 0; i < n; i++) {
    if (radius[i] > maxSmall) {
      isLarge[i] = 1;
      large.push(i);
      continue;
    }
    for (let k = 0; k < 3; k++) cells[3 * i + k] = Math.floor(pos[3 * i + k] / cell);
    start[hash(cells[3 * i], cells[3 * i + 1], cells[3 * i + 2]) + 1]++;
  }
  for (let h = 0; h < size; h++) start[h + 1] += start[h];
  const fill = start.slice(0, size);
  const items = new Int32Array(n - large.length);
  for (let i = 0; i < n; i++) if (!isLarge[i]) items[fill[hash(cells[3 * i], cells[3 * i + 1], cells[3 * i + 2])]++] = i;
  // Each pair is found from both ends: count every neighbour of the sampled bodies, then halve
  const stride = Math.max(1, Math.ceil(n / Math.max(1, samples)));
  let ends = 0;
  for (let i = 0; i < n; i += stride) {
    if (isLarge[i]) continue;
    const cx = cells[3 * i], cy = cells[3 * i + 1], cz = cells[3 * i + 2];
    for (let dz = -1; dz <= 1; dz++)
      for (let dy = -1; dy <= 1; dy++)
        for (let dx = -1; dx <= 1; dx++) {
          const h = hash(cx + dx, cy + dy, cz + dz);
          for (let s = start[h]; s < start[h + 1]; s++) {
            const j = items[s];
            // Only bodies in that very cell (a bucket shared with another cell would count twice)
            if (j === i || cells[3 * j] !== cx + dx || cells[3 * j + 1] !== cy + dy || cells[3 * j + 2] !== cz + dz) continue;
            if (overlap(i, j)) ends++;
          }
        }
  }
  // Large bodies: against every sampled body, and once against each other
  for (const l of large) {
    for (let j = 0; j < n; j += stride) if (!isLarge[j] && overlap(l, j)) ends += 2;
  }
  let pairs = (ends * stride) / 2;
  for (let a = 0; a < large.length; a++) for (let b = 0; b < a; b++) if (overlap(large[a], large[b])) pairs++;
  return Math.ceil(pairs);
}
