// f64 oracles for capsule bodies in the query snapshot (STE-3344), written independently of
// src/queries/snapshot: no GJK, no hierarchy, none of the kernels. A capsule is the points within
// `radius` of a segment, so every query is segment maths:
//   - point and segment distances by projection (Ericson 5.1.9 for two segments);
//   - segment to box by minimising the box distance of a point along the segment (convex, so a
//     ternary search finds it);
//   - rays and sweeps by the same fact: the distance from a translating point or segment to the
//     capsule's segment is convex in the travel, so the first time it falls to the radius sum is a
//     bisection on the side of the minimum where it is falling.
// Non-capsule bodies in a mixed world go to the existing reference (query-reference.ts).

import { refOverlap, refPointDistance, refRay, refSweep, turn, type RefBody, type RefShape, type Vec3 } from './query-reference.ts';

type Quat = [number, number, number, number];
const sub = (a: ArrayLike<number>, b: ArrayLike<number>): Vec3 => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const add = (a: ArrayLike<number>, b: ArrayLike<number>): Vec3 => [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
const mul = (a: ArrayLike<number>, s: number): Vec3 => [a[0] * s, a[1] * s, a[2] * s];
const dot = (a: ArrayLike<number>, b: ArrayLike<number>) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const len = (a: ArrayLike<number>) => Math.sqrt(dot(a, a));
const clamp01 = (x: number) => (x < 0 ? 0 : x > 1 ? 1 : x);

/** A capsule body as the oracle sees it: its segment in the world and its radius. */
export interface RefCapsule {
  id: number;
  shape: 'capsule';
  position: Vec3;
  rotation: Quat;
  radius: number;
  /** Half the segment's length. */
  half: number;
  group: number;
  /** The segment's ends in the world: position plus and minus the turned y axis times `half`. */
  a: Vec3;
  b: Vec3;
}

export type AnyBody = RefBody | RefCapsule;

export function refCapsule(id: number, position: Vec3, rotation: Quat, radius: number, half: number, group: number): RefCapsule {
  const axis = turn(rotation, [0, half, 0]);
  return { id, shape: 'capsule', position, rotation, radius, half, group, a: add(position, axis), b: sub(position, axis) };
}

// --- Points, segments, boxes -------------------------------------------------------------------------

/** The point of segment a-b nearest p. */
export function nearestOnSegment(p: ArrayLike<number>, a: Vec3, b: Vec3): Vec3 {
  const ab = sub(b, a);
  const l2 = dot(ab, ab);
  return add(a, mul(ab, l2 === 0 ? 0 : clamp01(dot(sub(p, a), ab) / l2)));
}

export function pointSegment(p: ArrayLike<number>, a: Vec3, b: Vec3): number {
  return len(sub(p, nearestOnSegment(p, a, b)));
}

/** Distance between segments p1-q1 and p2-q2 (Ericson, Real-Time Collision Detection, 5.1.9). */
export function segmentSegment(p1: Vec3, q1: Vec3, p2: Vec3, q2: Vec3): number {
  const d1 = sub(q1, p1);
  const d2 = sub(q2, p2);
  const r = sub(p1, p2);
  const a = dot(d1, d1);
  const e = dot(d2, d2);
  const f = dot(d2, r);
  let s: number;
  let t: number;
  if (a === 0 && e === 0) return len(r);
  if (a === 0) {
    s = 0;
    t = clamp01(f / e);
  } else {
    const c = dot(d1, r);
    if (e === 0) {
      t = 0;
      s = clamp01(-c / a);
    } else {
      const b = dot(d1, d2);
      const denom = a * e - b * b;
      s = denom > 0 ? clamp01((b * f - c * e) / denom) : 0;
      t = (b * s + f) / e;
      if (t < 0) {
        t = 0;
        s = clamp01(-c / a);
      } else if (t > 1) {
        t = 1;
        s = clamp01((b - c) / a);
      }
    }
  }
  return len(sub(add(p1, mul(d1, s)), add(p2, mul(d2, t))));
}

/** Distance from a point to a box of half extents h turned by q about c (0 inside). */
export function pointBox(p: ArrayLike<number>, c: Vec3, q: Quat, h: Vec3): number {
  const l = turn([-q[0], -q[1], -q[2], q[3]], sub(p, c));
  return Math.hypot(Math.max(Math.abs(l[0]) - h[0], 0), Math.max(Math.abs(l[1]) - h[1], 0), Math.max(Math.abs(l[2]) - h[2], 0));
}

/** The least of a convex function over [lo, hi] by ternary search: its value and where. */
export function convexMin(f: (t: number) => number, lo: number, hi: number): { at: number; value: number } {
  let a = lo;
  let b = hi;
  for (let k = 0; k < 200; k++) {
    const m1 = a + (b - a) / 3;
    const m2 = b - (b - a) / 3;
    if (f(m1) <= f(m2)) b = m2;
    else a = m1;
  }
  const at = 0.5 * (a + b);
  // The ends too: the ternary search may stop short of a boundary minimum by rounding
  let best = { at, value: f(at) };
  for (const t of [lo, hi]) {
    const v = f(t);
    if (v < best.value) best = { at: t, value: v };
  }
  return best;
}

/** Distance from segment a-b to a box (0 when they touch). */
export function segmentBox(a: Vec3, b: Vec3, c: Vec3, q: Quat, h: Vec3): number {
  return convexMin((s) => pointBox(add(a, mul(sub(b, a), s)), c, q, h), 0, 1).value;
}

/**
 * The first t in [0, maxT] at which the convex function f is at most `limit`: 0 if it starts so,
 * null if its least is above. `least` is f's least over [0, maxT] (the margin for tangent cases).
 */
export function firstBelow(f: (t: number) => number, limit: number, maxT: number): { t: number | null; least: number } {
  const f0 = f(0);
  if (f0 <= limit) return { t: 0, least: f0 };
  const m = convexMin(f, 0, maxT);
  if (m.value > limit) return { t: null, least: m.value };
  let lo = 0;
  let hi = m.at;
  for (let k = 0; k < 200; k++) {
    const mid = 0.5 * (lo + hi);
    if (f(mid) <= limit) hi = mid;
    else lo = mid;
  }
  return { t: hi, least: m.value };
}

// --- Rays --------------------------------------------------------------------------------------------

export interface OracleRay {
  t: number;
  normal: Vec3;
}

/**
 * A ray against a capsule: the first distance, and the outward normal there, or null. `margin` is how far
 * inside (positive) or outside the capsule's radius the ray's closest approach (t >= 0) passes: near 0 it is
 * tangent and the answer is not decidable to better than the f64 rounding of the inputs.
 */
export function rayCapsule(c: RefCapsule, o: Vec3, d: Vec3, maxT: number): { hit: OracleRay | null; margin: number } {
  const f = (t: number) => pointSegment(add(o, mul(d, t)), c.a, c.b);
  if (f(0) <= c.radius) return { hit: { t: 0, normal: mul(d, -1) }, margin: c.radius - f(0) };
  // The closest approach of a ray and a segment lies between the points' projections on the ray
  const ta = dot(sub(c.a, o), d);
  const tb = dot(sub(c.b, o), d);
  const lo = Math.max(0, Math.min(ta, tb));
  const hi = Math.max(lo, Math.max(ta, tb));
  const m = convexMin(f, lo, hi);
  const margin = c.radius - m.value;
  if (margin < 0) return { hit: null, margin };
  let a = 0;
  let b = m.at;
  for (let k = 0; k < 200; k++) {
    const mid = 0.5 * (a + b);
    if (f(mid) <= c.radius) b = mid;
    else a = mid;
  }
  if (b > maxT) return { hit: null, margin: Math.min(margin, maxT - b) };
  const p = add(o, mul(d, b));
  const n = sub(p, nearestOnSegment(p, c.a, c.b));
  return { hit: { t: b, normal: mul(n, 1 / len(n)) }, margin: Math.min(margin, maxT - b) };
}

// --- Dispatch over a mixed world ---------------------------------------------------------------------

/** Margin that no query of a non-capsule body is ambiguous by (the existing reference is exact for those). */
const DECIDED = Infinity;

export function oracleRay(b: AnyBody, o: Vec3, d: Vec3, maxT: number): { hit: OracleRay | null; margin: number } {
  if (b.shape === 'capsule') return rayCapsule(b, o, d, maxT);
  return { hit: refRay(b, o, d, maxT), margin: DECIDED };
}

/** Distance from a point to the solid, and how close the point is to the surface (for the inside/outside call). */
export function oraclePoint(b: AnyBody, p: Vec3): { distance: number; margin: number } {
  if (b.shape === 'capsule') {
    const s = pointSegment(p, b.a, b.b);
    return { distance: Math.max(0, s - b.radius), margin: Math.abs(s - b.radius) };
  }
  return { distance: refPointDistance(b, p), margin: DECIDED };
}

/** The query shape's axis ends at a pose (a sphere's are its centre twice). */
export function axisOf(shape: RefShape, position: Vec3, rotation: Quat): [Vec3, Vec3] {
  if (shape.type !== 'capsule') return [position, position];
  const axis = turn(rotation, [0, shape.height / 2, 0]);
  return [add(position, axis), sub(position, axis)];
}

/** Whether the query shape at a pose touches or overlaps the body; `margin` is its distance from deciding otherwise. */
export function oracleOverlap(b: AnyBody, shape: RefShape, position: Vec3, rotation: Quat): { hit: boolean; margin: number } {
  if (b.shape !== 'capsule') return { hit: refOverlap(b, shape, position, rotation), margin: DECIDED };
  let gap: number;
  if (shape.type === 'box') {
    gap = segmentBox(b.a, b.b, position, rotation, [shape.size[0] / 2, shape.size[1] / 2, shape.size[2] / 2]) - b.radius;
  } else {
    const [qa, qb] = axisOf(shape, position, rotation);
    gap = (shape.type === 'sphere' ? pointSegment(position, b.a, b.b) : segmentSegment(qa, qb, b.a, b.b)) - shape.radius - b.radius;
  }
  return { hit: gap <= 0, margin: Math.abs(gap) };
}

/** First travel at which the sphere or capsule at a pose touches the body along unit `dir`, or null. */
export function oracleSweep(b: AnyBody, shape: Exclude<RefShape, { type: 'box' }>, position: Vec3, rotation: Quat, dir: Vec3, maxDistance: number): { t: number | null; margin: number } {
  if (b.shape !== 'capsule') return { t: refSweep(b, shape, position, rotation, dir, maxDistance), margin: DECIDED };
  const [qa, qb] = axisOf(shape, position, rotation);
  const f = shape.type === 'sphere'
    ? (t: number) => pointSegment(add(position, mul(dir, t)), b.a, b.b)
    : (t: number) => segmentSegment(add(qa, mul(dir, t)), add(qb, mul(dir, t)), b.a, b.b);
  const limit = shape.radius + b.radius;
  const r = firstBelow(f, limit, maxDistance);
  return { t: r.t, margin: Math.abs(r.least - limit) };
}
