// Fitted primitives for the collider cook (docs/MESH_INGEST_DESIGN.md §3, STE-3770): the box of a point set along a
// given frame's axes, the smallest enclosing sphere, and a capsule along one of the frame's axes. Pure functions over
// plain arrays; every result holds every point given (to rounding).

import type { Quat, Vec3 } from './mesh.ts';

export const qrot = (q: Quat, v: ArrayLike<number>): Vec3 => {
  const [x, y, z, w] = q;
  const t = [2 * (y * v[2] - z * v[1]), 2 * (z * v[0] - x * v[2]), 2 * (x * v[1] - y * v[0])];
  return [v[0] + w * t[0] + (y * t[2] - z * t[1]), v[1] + w * t[1] + (z * t[0] - x * t[2]), v[2] + w * t[2] + (x * t[1] - y * t[0])];
};
export const qconj = (q: Quat): Quat => [-q[0], -q[1], -q[2], q[3]];
export const qmul = (a: Quat, b: Quat): Quat => [
  a[3] * b[0] + a[0] * b[3] + a[1] * b[2] - a[2] * b[1],
  a[3] * b[1] - a[0] * b[2] + a[1] * b[3] + a[2] * b[0],
  a[3] * b[2] + a[0] * b[1] - a[1] * b[0] + a[2] * b[3],
  a[3] * b[3] - a[0] * b[0] - a[1] * b[1] - a[2] * b[2],
];
export const qnorm = (q: ArrayLike<number>): Quat => {
  const l = Math.hypot(q[0], q[1], q[2], q[3]) || 1;
  const s = q[3] < 0 ? -1 / l : 1 / l;
  return [q[0] * s, q[1] * s, q[2] * s, q[3] * s];
};
/** The three axes of a frame (the columns of its rotation), in the frame it sits in. */
export const axesOf = (q: Quat): [Vec3, Vec3, Vec3] => [qrot(q, [1, 0, 0]), qrot(q, [0, 1, 0]), qrot(q, [0, 0, 1])];

/** A deterministic generator (mulberry32). */
export function random(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export interface BoxFit { center: Vec3; rotation: Quat; size: Vec3 }
export interface SphereFit { center: Vec3; radius: number }
export interface CapsuleFit { center: Vec3; rotation: Quat; radius: number; halfLength: number }

/** The box of `points` (x, y, z each) along the axes of `rotation`: its centre, that rotation and its full widths. */
export function fitBox(points: ArrayLike<number>, rotation: Quat): BoxFit {
  const inverse = qconj(rotation);
  const lo = [Infinity, Infinity, Infinity], hi = [-Infinity, -Infinity, -Infinity];
  for (let i = 0; i < points.length; i += 3) {
    const v = qrot(inverse, [points[i], points[i + 1], points[i + 2]]);
    for (let k = 0; k < 3; k++) { if (v[k] < lo[k]) lo[k] = v[k]; if (v[k] > hi[k]) hi[k] = v[k]; }
  }
  return { center: qrot(rotation, [(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, (lo[2] + hi[2]) / 2]), rotation, size: [hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]] };
}

type Ball = { c: number[]; r2: number };

/** The smallest ball through 1 to `dims + 1` points on its boundary (in 2 or 3 dimensions), or null when they don't define one. */
function ballThrough(s: number[][], dims: 2 | 3): Ball | null {
  const a = s[0];
  if (s.length === 1) return { c: [...a], r2: 0 };
  const sub = (p: number[], q: number[]) => [p[0] - q[0], p[1] - q[1], p[2] - q[2]];
  const dot = (p: number[], q: number[]) => p[0] * q[0] + p[1] * q[1] + p[2] * q[2];
  const cross = (p: number[], q: number[]) => [p[1] * q[2] - p[2] * q[1], p[2] * q[0] - p[0] * q[2], p[0] * q[1] - p[1] * q[0]];
  if (s.length === 2) {
    const d = sub(s[1], a);
    return { c: [a[0] + d[0] / 2, a[1] + d[1] / 2, a[2] + d[2] / 2], r2: dot(d, d) / 4 };
  }
  const ab = sub(s[1], a), ac = sub(s[2], a);
  const n = cross(ab, ac);
  const n2 = dot(n, n);
  if (s.length === 3 || dims === 2) {
    if (s.length !== 3) return null;
    // The circumcircle in the points' plane
    if (!(n2 > 1e-24 * dot(ab, ab) * dot(ac, ac))) return null;
    const u = cross(n, ab), v = cross(ac, n);
    const k = 1 / (2 * n2), bb = dot(ab, ab), cc = dot(ac, ac);
    const o = [(u[0] * cc + v[0] * bb) * k, (u[1] * cc + v[1] * bb) * k, (u[2] * cc + v[2] * bb) * k];
    return { c: [a[0] + o[0], a[1] + o[1], a[2] + o[2]], r2: dot(o, o) };
  }
  // The circumsphere: 2 (p - a)·o = |p - a|² for the other three points (Cramer's rule)
  const ad = sub(s[3], a);
  const det = dot(ab, cross(ac, ad));
  if (!(Math.abs(det) > 1e-12 * Math.sqrt(dot(ab, ab) * dot(ac, ac) * dot(ad, ad)))) return null;
  const bb = dot(ab, ab), cc = dot(ac, ac), dd = dot(ad, ad);
  const x = cross(ac, ad), y = cross(ad, ab), z = cross(ab, ac);
  const k = 1 / (2 * det);
  const o = [(x[0] * bb + y[0] * cc + z[0] * dd) * k, (x[1] * bb + y[1] * cc + z[1] * dd) * k, (x[2] * bb + y[2] * cc + z[2] * dd) * k];
  return { c: [a[0] + o[0], a[1] + o[1], a[2] + o[2]], r2: dot(o, o) };
}

/**
 * The smallest ball holding every point (Welzl's algorithm, written as its loops: a point outside the ball so far
 * must be on the boundary of the ball of the points before it). `dims` 2 takes points with z = 0 and gives the
 * smallest circle. The points are visited in a seeded shuffle, so the answer depends only on the input.
 */
function smallestBall(input: number[][], dims: 2 | 3, seed: number): { center: number[]; radius: number } {
  const p = input.slice();
  const rand = random(seed);
  for (let i = p.length - 1; i > 0; i--) { const j = Math.floor(rand() * (i + 1)); [p[i], p[j]] = [p[j], p[i]]; }
  let scale = 0;
  for (const v of p) scale = Math.max(scale, Math.abs(v[0]), Math.abs(v[1]), Math.abs(v[2]));
  const slack = 1e-20 * scale * scale;
  const outside = (b: Ball, v: number[]) => (v[0] - b.c[0]) ** 2 + (v[1] - b.c[1]) ** 2 + (v[2] - b.c[2]) ** 2 > b.r2 * (1 + 1e-12) + slack;
  let ball: Ball = { c: p[0] ? [...p[0]] : [0, 0, 0], r2: 0 };
  for (let i = 1; i < p.length; i++) {
    if (!outside(ball, p[i])) continue;
    ball = { c: [...p[i]], r2: 0 };
    for (let j = 0; j < i; j++) {
      if (!outside(ball, p[j])) continue;
      ball = ballThrough([p[i], p[j]], dims)!;
      for (let k = 0; k < j; k++) {
        if (!outside(ball, p[k])) continue;
        // Three points in a line: the ball of the two that are farthest apart
        ball = ballThrough([p[i], p[j], p[k]], dims) ?? [[p[i], p[j]], [p[i], p[k]], [p[j], p[k]]].map((s) => ballThrough(s, dims)!).reduce((a, b) => (b.r2 > a.r2 ? b : a));
        if (dims === 2) continue;
        for (let l = 0; l < k; l++) {
          if (!outside(ball, p[l])) continue;
          const four = ballThrough([p[i], p[j], p[k], p[l]], 3);
          if (four) ball = four;
        }
      }
    }
  }
  // The radius that holds every point from the centre found, whatever rounding did above
  let r2 = 0;
  for (const v of p) r2 = Math.max(r2, (v[0] - ball.c[0]) ** 2 + (v[1] - ball.c[1]) ** 2 + (v[2] - ball.c[2]) ** 2);
  return { center: ball.c, radius: Math.sqrt(r2) };
}

/** The smallest sphere holding every point (x, y, z each). */
export function fitSphere(points: ArrayLike<number>, seed = 1): SphereFit {
  const p: number[][] = [];
  for (let i = 0; i < points.length; i += 3) p.push([points[i], points[i + 1], points[i + 2]]);
  const { center, radius } = smallestBall(p, 3, seed);
  return { center: center as Vec3, radius };
}

/**
 * A capsule along axis `axis` (0, 1 or 2) of the frame `rotation`: its line is through the centre of the smallest
 * circle holding the points seen along that axis, its radius that circle's (the farthest point off the line), and
 * its segment the shortest that then holds every point. The capsule's own frame has that axis as its y (as
 * World.addCapsule wants) and the frame's other two axes, in order, as z and x.
 */
export function fitCapsule(points: ArrayLike<number>, rotation: Quat, axis: 0 | 1 | 2, seed = 1): CapsuleFit {
  const axes = axesOf(rotation);
  const y = axes[axis], z = axes[(axis + 1) % 3], x = axes[(axis + 2) % 3];
  const dot = (u: Vec3, i: number) => u[0] * points[i] + u[1] * points[i + 1] + u[2] * points[i + 2];
  const flat: number[][] = [];
  for (let i = 0; i < points.length; i += 3) flat.push([dot(x, i), dot(z, i), 0]);
  const circle = smallestBall(flat, 2, seed);
  const r = circle.radius;
  let lo = Infinity, hi = -Infinity;
  for (let i = 0; i < points.length; i += 3) {
    const t = dot(y, i);
    const d2 = (flat[i / 3][0] - circle.center[0]) ** 2 + (flat[i / 3][1] - circle.center[1]) ** 2;
    const reach = Math.sqrt(Math.max(r * r - d2, 0)); // how far along the axis a cap reaches at this distance off it
    lo = Math.min(lo, t + reach);
    hi = Math.max(hi, t - reach);
  }
  const halfLength = Math.max(0, (hi - lo) / 2);
  const mid = (hi + lo) / 2;
  const [cx, cz] = circle.center;
  const center: Vec3 = [x[0] * cx + z[0] * cz + y[0] * mid, x[1] * cx + z[1] * cz + y[1] * mid, x[2] * cx + z[2] * cz + y[2] * mid];
  // The frame (x, y, z) as a quaternion: `rotation` times the turn taking (e_x, e_y, e_z) to (e_{axis+2}, e_axis, e_{axis+1})
  const cycle: Quat = axis === 1 ? [0, 0, 0, 1] : axis === 0 ? [-0.5, -0.5, -0.5, 0.5] : [0.5, 0.5, 0.5, 0.5];
  return { center, rotation: qnorm(qmul(rotation, cycle)), radius: r, halfLength };
}
