// Brute-force reference for the query snapshot, written independently of src/queries/snapshot:
// bodies as world-space triangle meshes (and analytic spheres), rays by Moller-Trumbore, overlaps by
// the separating axis theorem and exact point/segment-to-triangle distances, sweeps by sampling
// and bisecting the reference overlap, closest points by point-to-triangle distance over every body.
// Nothing here uses GJK, the BVH or the snapshot's kernels.

import { convexHull, type HullShape } from '../../src/avbd3d/shapes.ts';
import { closest as closestOnTriangle, type Triangle, type Vec3 } from '../../src/queries/geometry.ts';
import { capsuleContact } from '../../src/queries/capsule.ts';

export type { Vec3 };
const sub = (a: Vec3, b: Vec3): Vec3 => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const add = (a: Vec3, b: Vec3): Vec3 => [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
const mul = (a: Vec3, s: number): Vec3 => [a[0] * s, a[1] * s, a[2] * s];
const dot = (a: Vec3, b: Vec3) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const cross = (a: Vec3, b: Vec3): Vec3 => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const len = (a: Vec3) => Math.sqrt(dot(a, a));
const unit = (a: Vec3): Vec3 => mul(a, 1 / len(a));

export function turn(q: ArrayLike<number>, v: Vec3): Vec3 {
  const u: Vec3 = [q[0], q[1], q[2]];
  const t = mul(cross(u, v), 2);
  return add(add(v, mul(t, q[3])), cross(u, t));
}

export interface RefBody {
  id: number;
  shape: 'box' | 'sphere' | 'hull';
  position: Vec3;
  rotation: [number, number, number, number];
  /** Box: full widths. Sphere: diameter on every axis. Hull: its bounds. */
  size: Vec3;
  hull: HullShape | null;
  group: number;
  /** Derived. */
  radius: number;
  center: Vec3;
  triangles: Triangle[];
  /** Outward unit normal of each triangle. */
  normals: Vec3[];
  vertices: Vec3[];
  /** Bounding sphere radius about the centre. */
  reach: number;
}

const BOX_FACES: number[][] = [[0, 1, 3, 2], [4, 6, 7, 5], [0, 4, 5, 1], [2, 3, 7, 6], [0, 2, 6, 4], [1, 5, 7, 3]];

export function refBody(b: Omit<RefBody, 'radius' | 'center' | 'triangles' | 'normals' | 'vertices' | 'reach'>): RefBody {
  const out = b as RefBody;
  out.radius = b.shape === 'sphere' ? b.size[0] / 2 : 0;
  out.center = b.position;
  out.triangles = [];
  out.normals = [];
  out.vertices = [];
  if (b.shape === 'sphere') {
    out.reach = out.radius;
    return out;
  }
  let local: Vec3[];
  let faces: number[][];
  if (b.shape === 'box') {
    const h = mul(b.size, 0.5);
    local = [];
    for (let i = 0; i < 8; i++) local.push([i & 1 ? h[0] : -h[0], i & 2 ? h[1] : -h[1], i & 4 ? h[2] : -h[2]]);
    faces = BOX_FACES;
  } else {
    const v = b.hull!.vertices;
    local = [];
    for (let i = 0; i < v.length; i += 3) local.push([v[i], v[i + 1], v[i + 2]]);
    faces = b.hull!.faces.map((f) => f.verts);
  }
  out.vertices = local.map((p) => add(turn(b.rotation, p), b.position));
  out.reach = Math.max(...out.vertices.map((p) => len(sub(p, b.position))));
  for (const f of faces) {
    for (let k = 1; k + 1 < f.length; k++) {
      const t: Triangle = [out.vertices[f[0]], out.vertices[f[k]], out.vertices[f[k + 1]]];
      let n = cross(sub(t[1], t[0]), sub(t[2], t[0]));
      // Outward: the body is convex about its centre (the box's and the hull's principal frame origin)
      if (dot(n, sub(t[0], b.position)) < 0) n = mul(n, -1);
      out.triangles.push(t);
      out.normals.push(unit(n));
    }
  }
  return out;
}

export function hullBody(points: number[]): HullShape {
  const h = convexHull(points);
  if (!h) throw new Error('degenerate hull');
  return h;
}

/** Whether a point is inside the polytope (on every triangle's inner side). */
function insidePolytope(b: RefBody, p: Vec3): boolean {
  return b.triangles.every((t, k) => dot(sub(p, t[0]), b.normals[k]) <= 0);
}

// --- Rays ----------------------------------------------------------------------------------------

export interface RefRay { t: number; normal: Vec3 }

/** Möller-Trumbore, two-sided: distance along (o, d) to the triangle, or null. */
function rayTriangle(o: Vec3, d: Vec3, t: Triangle): number | null {
  const e1 = sub(t[1], t[0]);
  const e2 = sub(t[2], t[0]);
  const p = cross(d, e2);
  const det = dot(e1, p);
  if (Math.abs(det) < 1e-14) return null;
  const inv = 1 / det;
  const s = sub(o, t[0]);
  const u = dot(s, p) * inv;
  if (u < 0 || u > 1) return null;
  const q = cross(s, e1);
  const v = dot(d, q) * inv;
  if (v < 0 || u + v > 1) return null;
  const x = dot(e2, q) * inv;
  return x >= 0 ? x : null;
}

export function refRay(b: RefBody, o: Vec3, d: Vec3, maxT: number): RefRay | null {
  if (b.shape === 'sphere') {
    const oc = sub(o, b.position);
    const bb = dot(oc, d);
    const c = dot(oc, oc) - b.radius * b.radius;
    if (c <= 0) return { t: 0, normal: mul(d, -1) };
    const disc = bb * bb - c;
    if (disc < 0) return null;
    const t = -bb - Math.sqrt(disc);
    if (t < 0 || t > maxT) return null;
    return { t, normal: unit(sub(add(o, mul(d, t)), b.position)) };
  }
  if (insidePolytope(b, o)) return { t: 0, normal: mul(d, -1) };
  let best = Infinity;
  let normal: Vec3 = [0, 0, 0];
  b.triangles.forEach((tri, k) => {
    const t = rayTriangle(o, d, tri);
    if (t !== null && t < best) {
      best = t;
      normal = b.normals[k];
    }
  });
  return Number.isFinite(best) && best <= maxT ? { t: best, normal } : null;
}

// --- Points and segments ---------------------------------------------------------------------------

/** Distance from a point to the solid (0 inside). */
export function refPointDistance(b: RefBody, p: Vec3): number {
  if (b.shape === 'sphere') return Math.max(0, len(sub(p, b.position)) - b.radius);
  if (insidePolytope(b, p)) return 0;
  let best = Infinity;
  for (const t of b.triangles) best = Math.min(best, len(sub(p, closestOnTriangle(p, t))));
  return best;
}

export function pointSegmentDistance(p: Vec3, a: Vec3, c: Vec3): number {
  const ab = sub(c, a);
  const l2 = dot(ab, ab);
  const s = l2 === 0 ? 0 : Math.max(0, Math.min(1, dot(sub(p, a), ab) / l2));
  return len(sub(p, add(a, mul(ab, s))));
}

/** Distance from a segment to the solid (0 when it touches or is inside). */
function refSegmentDistance(b: RefBody, a: Vec3, c: Vec3): number {
  if (b.shape === 'sphere') return Math.max(0, pointSegmentDistance(b.position, a, c) - b.radius);
  if (insidePolytope(b, a) || insidePolytope(b, c)) return 0;
  let best = Infinity;
  for (const t of b.triangles) best = Math.min(best, capsuleContact(a, c, t).distance);
  return best;
}

// --- Query shapes ---------------------------------------------------------------------------------

export type RefShape =
  | { type: 'sphere'; radius: number }
  | { type: 'box'; size: Vec3 }
  | { type: 'capsule'; radius: number; height: number };

export function shapeCenters(shape: RefShape, position: Vec3, rotation: [number, number, number, number]): [Vec3, Vec3] {
  if (shape.type !== 'capsule') return [position, position];
  const axis = turn(rotation, [0, shape.height / 2, 0]);
  return [add(position, axis), sub(position, axis)];
}

/** The box query shape as a reference polytope. */
function boxAsBody(size: Vec3, position: Vec3, rotation: [number, number, number, number]): RefBody {
  return refBody({ id: -1, shape: 'box', position, rotation, size, hull: null, group: 1 });
}

function projection(vertices: Vec3[], axis: Vec3): [number, number] {
  let lo = Infinity;
  let hi = -Infinity;
  for (const v of vertices) {
    const s = dot(v, axis);
    lo = Math.min(lo, s);
    hi = Math.max(hi, s);
  }
  return [lo, hi];
}

function edgeDirections(b: RefBody): Vec3[] {
  const out: Vec3[] = [];
  for (const t of b.triangles) for (let k = 0; k < 3; k++) out.push(sub(t[(k + 1) % 3], t[k]));
  return out;
}

/** Face normals, then every nonparallel pair of triangle edges, including face diagonals. */
function polytopeAxes(a: RefBody, b: RefBody): Vec3[] {
  const axes: Vec3[] = [...a.normals, ...b.normals];
  const ea = edgeDirections(a);
  const eb = edgeDirections(b);
  for (const x of ea) for (const y of eb) {
    const c = cross(x, y);
    if (len(c) > 1e-9 * len(x) * len(y)) axes.push(unit(c));
  }
  return axes;
}

/** First contact of two translating polytopes over one step. Project every
 * vertex on every axis, independent of the GPU support and Gauss-map tests. */
export function refPolySweep(a: RefBody, b: RefBody, travel: Vec3): number | null {
  let enter = 0, exit = 1;
  for (const axis of polytopeAxes(a, b)) {
    const [a0, a1] = projection(a.vertices, axis);
    const [b0, b1] = projection(b.vertices, axis);
    const v = dot(axis, travel);
    if (v === 0) {
      if (a1 < b0 || b1 < a0) return null;
      continue;
    }
    const lo = (b0 - a1) / v, hi = (b1 - a0) / v;
    enter = Math.max(enter, Math.min(lo, hi));
    exit = Math.min(exit, Math.max(lo, hi));
    if (enter > exit) return null;
  }
  return enter;
}

function polytopesOverlap(a: RefBody, b: RefBody): boolean {
  for (const axis of polytopeAxes(a, b)) {
    const [a0, a1] = projection(a.vertices, axis);
    const [b0, b1] = projection(b.vertices, axis);
    if (a1 < b0 || b1 < a0) return false;
  }
  return true;
}

/** Whether the query shape at a pose touches or overlaps the body. */
export function refOverlap(b: RefBody, shape: RefShape, position: Vec3, rotation: [number, number, number, number]): boolean {
  // Far apart by bounding spheres: no need for the exact test
  const reach = shape.type === 'sphere' ? shape.radius : shape.type === 'box' ? len(shape.size) / 2 : shape.height / 2 + shape.radius;
  if (len(sub(position, b.position)) > b.reach + reach + 1e-9) return false;
  if (shape.type === 'box') {
    const q = boxAsBody(shape.size, position, rotation);
    if (b.shape === 'sphere') return refPointDistance(q, b.position) <= b.radius;
    return polytopesOverlap(q, b);
  }
  const [p0, p1] = shapeCenters(shape, position, rotation);
  return refSegmentDistance(b, p0, p1) <= shape.radius;
}

// --- Sweeps ---------------------------------------------------------------------------------------

/** First distance along the unit direction at which the shape touches the body, by sampling then bisecting; null if none. */
export function refSweep(b: RefBody, shape: RefShape, position: Vec3, rotation: [number, number, number, number], dir: Vec3, maxDistance: number, samples = 400): number | null {
  const at = (t: number) => refOverlap(b, shape, add(position, mul(dir, t)), rotation);
  if (at(0)) return 0;
  let previous = 0;
  for (let k = 1; k <= samples; k++) {
    const t = (maxDistance * k) / samples;
    if (at(t)) {
      let lo = previous;
      let hi = t;
      for (let i = 0; i < 60; i++) {
        const mid = 0.5 * (lo + hi);
        if (at(mid)) hi = mid;
        else lo = mid;
      }
      return hi;
    }
    previous = t;
  }
  return null;
}
