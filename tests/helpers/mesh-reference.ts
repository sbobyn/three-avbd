// Brute-force f64 reference for the mesh query kernels, written independently of src/queries/snapshot/
// (and of src/queries/geometry.ts): the cooked mesh as a list of world-space triangles, and every query
// by testing all of them, with no BVH and no GJK. Distances come from point and segment to triangle
// formulas, rays from Möller-Trumbore with a strict and a loose acceptance (the kernel's lies between,
// so a degenerate ray through an edge or a vertex has a window, not a single right answer), box overlaps
// from the separating axis theorem, sweeps from the fact that the distance from a moving convex shape
// to a convex triangle is a convex function of time (found by ternary search, crossing by bisection).

import type { CookedMesh } from '../../src/queries/mesh-cook.ts';
import { turn, type Vec3 } from './query-reference.ts';

export type Quat = [number, number, number, number];
const sub = (a: Vec3, b: Vec3): Vec3 => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const add = (a: Vec3, b: Vec3): Vec3 => [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
const mul = (a: Vec3, s: number): Vec3 => [a[0] * s, a[1] * s, a[2] * s];
const dot = (a: Vec3, b: Vec3) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const cross = (a: Vec3, b: Vec3): Vec3 => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const len = (a: Vec3) => Math.sqrt(dot(a, a));
const unit = (a: Vec3): Vec3 => mul(a, 1 / len(a));

export interface RefTriangle {
  /** World corners. */
  p: [Vec3, Vec3, Vec3];
  /** Unit front normal (counter-clockwise), world. */
  n: Vec3;
  /** The input triangle index (`sourceTriangle`). */
  source: number;
  double: boolean;
  lo: Vec3;
  hi: Vec3;
}

export interface RefMesh {
  triangles: RefTriangle[];
  /** The body pose a snapshot gets: position xyz, rotation xyzw. */
  pose: number[];
  position: Vec3;
  rotation: Quat;
}

/** The mesh at a pose: every triangle's world corners from the cook's f32 vertices (widened), the body at `cookedMeshPose`. */
export function refMesh(mesh: CookedMesh, origin: Vec3, rotation: Quat): RefMesh {
  // The body sits at the box centre: the geometry's origin plus the cook's centre turned (written here, not taken from cookedMeshPose)
  const position = add(origin, turn(rotation, [mesh.center[0], mesh.center[1], mesh.center[2]]));
  const pose = [...position, ...rotation];
  const corner = (v: number): Vec3 => add(turn(rotation, [mesh.vertices[4 * v], mesh.vertices[4 * v + 1], mesh.vertices[4 * v + 2]]), position);
  const triangles: RefTriangle[] = [];
  for (let t = 0; t < mesh.triangleCount; t++) {
    const p: [Vec3, Vec3, Vec3] = [corner(mesh.triangles[4 * t]), corner(mesh.triangles[4 * t + 1]), corner(mesh.triangles[4 * t + 2])];
    const n = unit(cross(sub(p[1], p[0]), sub(p[2], p[0])));
    const lo: Vec3 = [Math.min(p[0][0], p[1][0], p[2][0]), Math.min(p[0][1], p[1][1], p[2][1]), Math.min(p[0][2], p[1][2], p[2][2])];
    const hi: Vec3 = [Math.max(p[0][0], p[1][0], p[2][0]), Math.max(p[0][1], p[1][1], p[2][1]), Math.max(p[0][2], p[1][2], p[2][2])];
    triangles.push({ p, n, source: mesh.sourceTriangle[t], double: (mesh.triangles[4 * t + 3] & 64) !== 0, lo, hi });
  }
  return { triangles, pose, position, rotation };
}

// --- Rays -------------------------------------------------------------------------------------------

export interface RefMeshRay { t: number; source: number; normal: Vec3 }

/** Möller-Trumbore on one triangle with the stated acceptance; the distance or null. */
function rayOne(o: Vec3, d: Vec3, tri: RefTriangle, detMin: number, slack: number): number | null {
  const [a, b, c] = tri.p;
  const e1 = sub(b, a);
  const e2 = sub(c, a);
  const p = cross(d, e2);
  const det = dot(e1, p);
  const scale = len(cross(e1, e2));
  if (!(Math.abs(det) > detMin * scale)) return null;
  if (det < 0 && !tri.double) return null;
  const s = sub(o, a);
  const u = dot(s, p) / det;
  if (u < -slack || u > 1 + slack) return null;
  const q = cross(s, e1);
  const v = dot(d, q) / det;
  if (v < -slack || u + v > 1 + slack) return null;
  const t = dot(e2, q) / det;
  return t >= -slack ? Math.max(0, t) : null;
}

/** The nearest hit: `strict` (barycentric slack 0, |det| > 1e-9) or loose (slack 1e-7, |det| > 1e-15); ties go to the lower source triangle. */
export function refMeshRay(mesh: RefMesh, o: Vec3, d: Vec3, maxT: number, loose: boolean): RefMeshRay | null {
  let best: RefMeshRay | null = null;
  for (const tri of mesh.triangles) {
    const t = rayOne(o, d, tri, loose ? 1e-15 : 1e-9, loose ? 1e-7 : 0);
    if (t === null || t > maxT) continue;
    if (!best || t < best.t || (t === best.t && tri.source < best.source)) {
      // Facing the ray: the face normal on a front hit, its negative from behind
      best = { t, source: tri.source, normal: dot(d, tri.n) < 0 ? tri.n : mul(tri.n, -1) };
    }
  }
  return best;
}

// --- Points ---------------------------------------------------------------------------------------

/** The point of the triangle nearest p: projection onto its plane if inside, else the nearest of the three edges. */
export function nearestOnTriangle(p: Vec3, tri: RefTriangle): Vec3 {
  const [a, b, c] = tri.p;
  const n = tri.n;
  const q = sub(p, mul(n, dot(sub(p, a), n)));
  const inside = [[a, b], [b, c], [c, a]].every(([u, v]) => dot(cross(sub(v, u), sub(q, u)), n) >= 0);
  if (inside) return q;
  let best = a;
  let bestD = Infinity;
  for (const [u, v] of [[a, b], [b, c], [c, a]]) {
    const e = sub(v, u);
    const s = Math.max(0, Math.min(1, dot(sub(p, u), e) / dot(e, e)));
    const r = add(u, mul(e, s));
    const dd = len(sub(p, r));
    if (dd < bestD) {
      bestD = dd;
      best = r;
    }
  }
  return best;
}

export const pointTriangleDistance = (p: Vec3, tri: RefTriangle) => len(sub(p, nearestOnTriangle(p, tri)));

/** Distance between segments p1-q1 and p2-q2 (Ericson 5.1.9). */
function segmentSegment(p1: Vec3, q1: Vec3, p2: Vec3, q2: Vec3): number {
  const d1 = sub(q1, p1);
  const d2 = sub(q2, p2);
  const r = sub(p1, p2);
  const a = dot(d1, d1);
  const e = dot(d2, d2);
  const f = dot(d2, r);
  let s: number;
  let t: number;
  if (a <= 1e-30 && e <= 1e-30) return len(r);
  if (a <= 1e-30) {
    s = 0;
    t = Math.max(0, Math.min(1, f / e));
  } else {
    const c = dot(d1, r);
    if (e <= 1e-30) {
      t = 0;
      s = Math.max(0, Math.min(1, -c / a));
    } else {
      const b = dot(d1, d2);
      const denom = a * e - b * b;
      s = denom > 1e-18 * a * e ? Math.max(0, Math.min(1, (b * f - c * e) / denom)) : 0;
      t = (b * s + f) / e;
      if (t < 0) {
        t = 0;
        s = Math.max(0, Math.min(1, -c / a));
      } else if (t > 1) {
        t = 1;
        s = Math.max(0, Math.min(1, (b - c) / a));
      }
    }
  }
  return len(sub(add(p1, mul(d1, s)), add(p2, mul(d2, t))));
}

/** Distance from the segment a-b to the triangle (0 when it crosses or touches it). */
export function segmentTriangleDistance(a: Vec3, b: Vec3, tri: RefTriangle): number {
  const [p0, p1, p2] = tri.p;
  // A crossing of the interior
  const u = sub(b, a);
  const denom = dot(u, tri.n);
  if (denom !== 0) {
    const s = dot(sub(p0, a), tri.n) / denom;
    if (s >= 0 && s <= 1) {
      const x = add(a, mul(u, s));
      if ([[p0, p1], [p1, p2], [p2, p0]].every(([v, w]) => dot(cross(sub(w, v), sub(x, v)), tri.n) >= 0)) return 0;
    }
  }
  let best = Math.min(pointTriangleDistance(a, tri), pointTriangleDistance(b, tri));
  for (const [v, w] of [[p0, p1], [p1, p2], [p2, p0]]) best = Math.min(best, segmentSegment(a, b, v, w));
  return best;
}

// --- Shapes ----------------------------------------------------------------------------------------

export type MeshShape =
  | { type: 'sphere'; radius: number }
  | { type: 'box'; size: Vec3 }
  | { type: 'capsule'; radius: number; height: number };

export function axisEnds(shape: MeshShape, position: Vec3, rotation: Quat): [Vec3, Vec3] {
  if (shape.type !== 'capsule') return [position, position];
  const axis = turn(rotation, [0, shape.height / 2, 0]);
  return [add(position, axis), sub(position, axis)];
}

/** Separation of an oriented box from a triangle: the largest gap over the 13 separating axes (touching or overlapping: 0 or less). */
function boxTriangleSeparation(size: Vec3, position: Vec3, rotation: Quat, tri: RefTriangle): number {
  const axes: Vec3[] = [turn(rotation, [1, 0, 0]), turn(rotation, [0, 1, 0]), turn(rotation, [0, 0, 1])];
  const h = mul(size, 0.5);
  const edges = [sub(tri.p[1], tri.p[0]), sub(tri.p[2], tri.p[1]), sub(tri.p[0], tri.p[2])];
  const candidates: Vec3[] = [...axes, tri.n];
  for (const a of axes) for (const e of edges) {
    const c = cross(a, e);
    if (len(c) > 1e-12 * len(e)) candidates.push(unit(c));
  }
  let worst = -Infinity;
  for (const axis of candidates) {
    const centre = dot(sub(position, tri.p[0]), axis);
    const reach = Math.abs(dot(axes[0], axis)) * h[0] + Math.abs(dot(axes[1], axis)) * h[1] + Math.abs(dot(axes[2], axis)) * h[2];
    const t = [0, 1, 2].map((k) => dot(sub(tri.p[k], tri.p[0]), axis));
    const gap = Math.max(Math.min(...t) - (centre + reach), centre - reach - Math.max(...t));
    worst = Math.max(worst, gap);
  }
  return worst;
}

/** A signed margin of the shape against a triangle: at most 0 when they touch or overlap (a gap otherwise: for boxes, the largest separating-axis gap). */
export function shapeMargin(shape: MeshShape, position: Vec3, rotation: Quat, tri: RefTriangle): number {
  if (shape.type === 'box') return boxTriangleSeparation(shape.size, position, rotation, tri);
  const [a, b] = axisEnds(shape, position, rotation);
  return segmentTriangleDistance(a, b, tri) - shape.radius;
}

/** The triangles that may touch a shape placed anywhere along a path (by boxes: a cheap filter, never a verdict). */
export function nearTriangles(mesh: RefMesh, lo: Vec3, hi: Vec3): RefTriangle[] {
  return mesh.triangles.filter((t) => t.lo[0] <= hi[0] && t.hi[0] >= lo[0] && t.lo[1] <= hi[1] && t.hi[1] >= lo[1] && t.lo[2] <= hi[2] && t.hi[2] >= lo[2]);
}

export function shapeReach(shape: MeshShape): number {
  return shape.type === 'sphere' ? shape.radius : shape.type === 'box' ? len(shape.size) / 2 : shape.height / 2 + shape.radius;
}

/** The overlap verdict with its smallest margin: `hit` when some triangle's margin is <= -tol, `miss` when every one is >= tol, else `unsure`. */
export function refMeshOverlap(mesh: RefMesh, shape: MeshShape, position: Vec3, rotation: Quat, tol: number): { verdict: 'hit' | 'miss' | 'unsure'; margin: number; touching: Set<number> } {
  const r = shapeReach(shape) + 1e-6;
  const near = nearTriangles(mesh, [position[0] - r, position[1] - r, position[2] - r], [position[0] + r, position[1] + r, position[2] + r]);
  let margin = Infinity;
  const touching = new Set<number>();
  for (const t of near) {
    const m = shapeMargin(shape, position, rotation, t);
    margin = Math.min(margin, m);
    if (m <= tol) touching.add(t.source);
  }
  return { verdict: margin <= -tol ? 'hit' : margin >= tol ? 'miss' : 'unsure', margin, touching };
}

// --- Sweeps ----------------------------------------------------------------------------------------

export interface RefSweepTriangle { source: number; t: number; least: number }

const CULL = 1e-9;

/**
 * Per triangle: the first travel at which the shape touches it (or 0 at the start), and the least margin
 * reached over the whole travel. A convex function of time, so: ternary search for the least value, then
 * bisection for the first time at or under zero. Triangles the motion runs along are skipped, as the kernel does.
 */
export function refMeshSweepTriangles(mesh: RefMesh, shape: Exclude<MeshShape, { type: 'box' }>, position: Vec3, rotation: Quat, dir: Vec3, maxDistance: number): RefSweepTriangle[] {
  const r = shapeReach(shape) + 1e-6;
  const end = add(position, mul(dir, maxDistance));
  const near = nearTriangles(mesh, [Math.min(position[0], end[0]) - r, Math.min(position[1], end[1]) - r, Math.min(position[2], end[2]) - r], [Math.max(position[0], end[0]) + r, Math.max(position[1], end[1]) + r, Math.max(position[2], end[2]) + r]);
  const out: RefSweepTriangle[] = [];
  for (const tri of near) {
    if (!tri.double && dot(dir, tri.n) > CULL) continue;
    const f = (t: number) => shapeMargin(shape, add(position, mul(dir, t)), rotation, tri);
    const f0 = f(0);
    if (f0 <= 0) {
      out.push({ source: tri.source, t: 0, least: f0 });
      continue;
    }
    // Least value of the convex f on [0, maxDistance]
    let lo = 0;
    let hi = maxDistance;
    for (let i = 0; i < 45; i++) {
      const m1 = lo + (hi - lo) / 3;
      const m2 = hi - (hi - lo) / 3;
      if (f(m1) < f(m2)) hi = m2;
      else lo = m1;
    }
    const tLeast = 0.5 * (lo + hi);
    const least = Math.min(f(tLeast), f0, f(maxDistance));
    if (least > 1e-6) continue;
    // f is non-increasing up to its least point: the first time it reaches 0 (or its least value if it stays above)
    let a = 0;
    let b = tLeast;
    if (f(b) > 0) {
      out.push({ source: tri.source, t: b, least });
      continue;
    }
    for (let i = 0; i < 55; i++) {
      const m = 0.5 * (a + b);
      if (f(m) <= 0) b = m;
      else a = m;
    }
    out.push({ source: tri.source, t: b, least });
  }
  return out;
}

// --- Closest point --------------------------------------------------------------------------------

export function refMeshClosest(mesh: RefMesh, p: Vec3): { distance: number; point: Vec3; source: number; second: number } {
  let best = Infinity;
  let second = Infinity;
  let point: Vec3 = [0, 0, 0];
  let source = -1;
  for (const t of mesh.triangles) {
    const q = nearestOnTriangle(p, t);
    const d = len(sub(p, q));
    if (d < best) {
      second = best;
      best = d;
      point = q;
      source = t.source;
    } else if (d < second) second = d;
  }
  return { distance: best, point, source, second };
}
