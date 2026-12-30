// A cooked triangle mesh as a snapshot body (docs/WORLD_COLLIDERS_DESIGN.md §6, WC-7; STE-3343). The
// mesh is static, non-convex and made of surfaces, so it does not fit the convex-core contract of the
// other kernels (`support`, GJK on the whole body): its kernel answers rays, overlaps, sweeps and
// closest points itself, by walking the cook's BVH (`cookTriangleMesh`: the same arrays the GPU upload
// uses, referenced and never copied) and, per candidate triangle, running the snapshot's own GJK
// between the query shape's core and the triangle (a triangle is a three-point support set).
//
// Frame. The body's pose is that of the cook's frame (`cookedMeshPose`): vertices are the cook's f32
// numbers relative to its centre, and every query is turned into that frame once, answered in f64 on the
// f32 vertices as stored (what the GPU sees), and its results turned back.
//
// Sides (the one place the kernels differ from solids; a mesh has no inside):
//   ray        one-sided: only a front face (counter-clockwise from the ray's side, i.e. the ray runs
//              against the triangle's normal) is hit, unless the cook was `doubleSided`; a back face
//              and a ray in a triangle's plane are passed through. Never a "from inside" hit: a ray that
//              starts on a surface hits it at distance 0 with the face normal. The normal reported is
//              the face normal, flipped to face the ray on a double-sided triangle.
//   sweep      a triangle the motion runs along (direction · normal > SWEEP_CULL) is skipped, as a ray
//              passes a back face: leaving the front or crossing from behind never hits. Every other
//              triangle is hit from whichever side the shape reaches it, and a shape that starts
//              touching or overlapping one hits it at distance 0 (`startedOverlapping`), from either
//              side. Double-sided cooks skip nothing.
//   overlap    side-independent: a shape touching a triangle from either side counts.
//   closest    side-independent: the nearest point of any triangle; there is no `inside`.
//   contacts   one-sided, unless the cook was `doubleSided`: a triangle whose nearest point the shape is behind is
//              skipped (in a closed mesh the triangle across that edge answers), so a shape under a sheet passes up
//              through it. A shape whose core crosses a triangle gets the face normal and the core's depth behind it.
// Results gain `subshape`, the input triangle's index (`CookedMesh.sourceTriangle`).

import { TRI_DOUBLE_SIDED, type CookedMesh } from '../mesh-cook.ts';
import type { ShapeKernel } from './data.ts';
import { Gjk, type Support } from './gjk.ts';
import { CAPSULE, QuerySupport } from './query-shape.ts';
import type { BodySupport } from './support.ts';

/** A ray hits a triangle grown by this much in barycentric coordinates (seams between neighbours cannot leak). */
const BARY = 1e-9;
/** A ray parameter this far behind the origin still counts as at the origin (distance 0). */
const BEHIND = 1e-9;
/** |direction · unit normal| at or under this is "parallel" (no hit; checked against the unnormalised normal's length). */
const PARALLEL = 1e-14;
/** A sweep skips a one-sided triangle whose unit normal this much runs along the direction. */
export const SWEEP_CULL = 1e-9;
/** A swept shape and a triangle count as touching within this distance (the snapshot's own). */
const TOUCH = 1e-9;
const ADVANCE_ITERATIONS = 64;
const STACK = 128;
/** The boxes of a query are grown by this, as the snapshot's body boxes are. */
const PAD = 1e-9;

/** Where a cooked mesh's body sits: the geometry's origin at `position`, turned by `rotation` (x, y, z, w; default none). Returns position xyz, rotation xyzw. */
export function cookedMeshPose(mesh: CookedMesh, position: ArrayLike<number> = [0, 0, 0], rotation: ArrayLike<number> = [0, 0, 0, 1]): number[] {
  const l = Math.hypot(rotation[0], rotation[1], rotation[2], rotation[3]);
  if (!(l > 0) || !Number.isFinite(l)) throw new RangeError('cookedMeshPose: a finite nonzero rotation');
  const q = [rotation[0] / l, rotation[1] / l, rotation[2] / l, rotation[3] / l];
  const c = mesh.center;
  // The body is at the box centre: position + R * center
  const tx = 2 * (q[1] * c[2] - q[2] * c[1]);
  const ty = 2 * (q[2] * c[0] - q[0] * c[2]);
  const tz = 2 * (q[0] * c[1] - q[1] * c[0]);
  return [
    position[0] + c[0] + q[3] * tx + (q[1] * tz - q[2] * ty),
    position[1] + c[1] + q[3] * ty + (q[2] * tx - q[0] * tz),
    position[2] + c[2] + q[3] * tz + (q[0] * ty - q[1] * tx),
    q[0], q[1], q[2], q[3],
  ];
}

class TriangleSupport implements Support {
  /** Corners a, b, c: x y z each. */
  readonly v = new Float64Array(9);
  support(dir: Float64Array, out: Float64Array, o: number): void {
    const { v } = this;
    const d0 = dir[0] * v[0] + dir[1] * v[1] + dir[2] * v[2];
    const d1 = dir[0] * v[3] + dir[1] * v[4] + dir[2] * v[5];
    const d2 = dir[0] * v[6] + dir[1] * v[7] + dir[2] * v[8];
    const k = d1 > d0 ? (d2 > d1 ? 6 : 3) : d2 > d0 ? 6 : 0;
    out[o] = v[k];
    out[o + 1] = v[k + 1];
    out[o + 2] = v[k + 2];
  }
}

/** Module scratch (queries are synchronous and never nest), made on first use. */
class Work {
  readonly q = new QuerySupport();
  readonly gjk = new Gjk();
  readonly tri = new TriangleSupport();
  readonly stackNode = new Int32Array(STACK);
  readonly stackT = new Float64Array(STACK);
  readonly box = new Float64Array(6);
  readonly o = new Float64Array(3);
  readonly u = new Float64Array(3);
  readonly inv = new Float64Array(3);
  readonly p = new Float64Array(3);
  /** The best so far: point xyz, normal xyz, flags, triangle (source index). */
  readonly best = new Float64Array(8);
  readonly cand = new Float64Array(8);
  readonly nearest = new Float64Array(3);
  readonly tmp = new Float64Array(3);
}
let work: Work | null = null;
const scratch = (): Work => (work ??= new Work());

function meshOf(d: { meshes: CookedMesh[]; params: Float64Array }, i: number): CookedMesh {
  return d.meshes[d.params[3 * i]];
}

function loadTriangle(mesh: CookedMesh, t: number, v: Float64Array): void {
  const w = mesh.vertices;
  const tri = mesh.triangles;
  for (let c = 0; c < 3; c++) {
    const o = 4 * tri[4 * t + c];
    v[3 * c] = w[o];
    v[3 * c + 1] = w[o + 1];
    v[3 * c + 2] = w[o + 2];
  }
}

/** The world vector (x, y, z) in the body's frame: R^T v (r row-major to world). */
function toLocal(r: Float64Array, x: number, y: number, z: number, out: Float64Array): void {
  out[0] = r[0] * x + r[3] * y + r[6] * z;
  out[1] = r[1] * x + r[4] * y + r[7] * z;
  out[2] = r[2] * x + r[5] * y + r[8] * z;
}

// --- Rays -------------------------------------------------------------------------------------------

/** The distance at which the ray (o, d, 1/d) enters node's box grown by `pad` (0 if inside), or Infinity beyond `limit`. */
function enters(mesh: CookedMesh, node: number, o: Float64Array, d: Float64Array, inv: Float64Array, limit: number, pad: number): number {
  const n = mesh.nodes;
  const b = node * 8;
  let lo = 0;
  let hi = limit;
  for (let k = 0; k < 3; k++) {
    const mn = n[b + k] - pad;
    const mx = n[b + 4 + k] + pad;
    if (d[k] === 0) {
      if (o[k] < mn || o[k] > mx) return Infinity;
      continue;
    }
    let a = (mn - o[k]) * inv[k];
    let c = (mx - o[k]) * inv[k];
    if (a > c) {
      const t = a;
      a = c;
      c = t;
    }
    if (a > lo) lo = a;
    if (c < hi) hi = c;
    if (lo > hi) return Infinity;
  }
  return lo;
}

/**
 * The nearest triangle a ray hits (see the file header for sides), as the distance (out[3]), the unit
 * normal (out[0..3]) and the source triangle (out[4]); false on a miss.
 */
function rayMesh(mesh: CookedMesh, ray: Float64Array, out: Float64Array): boolean {
  const w = scratch();
  const { o, u, inv, stackNode, stackT } = w;
  for (let k = 0; k < 3; k++) {
    o[k] = ray[k];
    u[k] = ray[3 + k];
    inv[k] = u[k] === 0 ? Infinity : 1 / u[k];
  }
  let best = ray[6];
  let bestTriangle = -1;
  let bestSource = 0;
  let nx = 0;
  let ny = 0;
  let nz = 0;
  const words = mesh.nodeWords;
  const tris = mesh.triangles;
  const verts = mesh.vertices;
  let top = 0;
  const t0 = enters(mesh, 0, o, u, inv, best, 0);
  if (t0 === Infinity) return false;
  stackNode[top] = 0;
  stackT[top++] = t0;
  while (top) {
    top--;
    if (stackT[top] > best) continue;
    const node = stackNode[top];
    const count = words[8 * node + 7];
    if (count === 0) {
      const a = words[8 * node + 3];
      const ta = enters(mesh, a, o, u, inv, best, 0);
      const tb = enters(mesh, a + 1, o, u, inv, best, 0);
      // Nearer on top of the stack
      if (ta <= tb) {
        if (tb !== Infinity) { stackNode[top] = a + 1; stackT[top++] = tb; }
        if (ta !== Infinity) { stackNode[top] = a; stackT[top++] = ta; }
      } else {
        if (ta !== Infinity) { stackNode[top] = a; stackT[top++] = ta; }
        if (tb !== Infinity) { stackNode[top] = a + 1; stackT[top++] = tb; }
      }
      continue;
    }
    const first = words[8 * node + 3];
    for (let t = first; t < first + count; t++) {
      const ia = 4 * tris[4 * t];
      const ib = 4 * tris[4 * t + 1];
      const ic = 4 * tris[4 * t + 2];
      const ax = verts[ia], ay = verts[ia + 1], az = verts[ia + 2];
      const e1x = verts[ib] - ax, e1y = verts[ib + 1] - ay, e1z = verts[ib + 2] - az;
      const e2x = verts[ic] - ax, e2y = verts[ic + 1] - ay, e2z = verts[ic + 2] - az;
      // Möller-Trumbore: det = e1 . (d x e2) = -(d . n) for n = e1 x e2, so det > 0 is a front face
      const px = u[1] * e2z - u[2] * e2y, py = u[2] * e2x - u[0] * e2z, pz = u[0] * e2y - u[1] * e2x;
      const det = e1x * px + e1y * py + e1z * pz;
      const cx = e1y * e2z - e1z * e2y, cy = e1z * e2x - e1x * e2z, cz = e1x * e2y - e1y * e2x;
      const nl = Math.sqrt(cx * cx + cy * cy + cz * cz);
      if (!(Math.abs(det) > PARALLEL * nl)) continue;
      const double = (tris[4 * t + 3] & TRI_DOUBLE_SIDED) !== 0;
      if (det < 0 && !double) continue;
      const id = 1 / det;
      const sx = o[0] - ax, sy = o[1] - ay, sz = o[2] - az;
      const bu = (sx * px + sy * py + sz * pz) * id;
      if (bu < -BARY || bu > 1 + BARY) continue;
      const qx = sy * e1z - sz * e1y, qy = sz * e1x - sx * e1z, qz = sx * e1y - sy * e1x;
      const bv = (u[0] * qx + u[1] * qy + u[2] * qz) * id;
      if (bv < -BARY || bu + bv > 1 + BARY) continue;
      let s = (e2x * qx + e2y * qy + e2z * qz) * id;
      if (s < -BEHIND) continue;
      if (s < 0) s = 0;
      const source = mesh.sourceTriangle[t];
      if (s > best || (s === best && bestTriangle >= 0 && source > bestSource)) continue;
      best = s;
      bestTriangle = t;
      bestSource = source;
      // The unit normal facing the ray's side: the face normal on a front hit, its negative from behind
      const f = det > 0 ? 1 / nl : -1 / nl;
      nx = cx * f;
      ny = cy * f;
      nz = cz * f;
    }
  }
  if (bestTriangle < 0) return false;
  out[0] = nx;
  out[1] = ny;
  out[2] = nz;
  out[3] = best;
  out[4] = bestSource;
  return true;
}

// --- Closest point ----------------------------------------------------------------------------------

/** The point of triangle v (a, b, c) nearest p, into q (Ericson 5.1.5). */
function nearestOnTriangle(px: number, py: number, pz: number, v: Float64Array, q: Float64Array): void {
  const ax = v[0], ay = v[1], az = v[2];
  const abx = v[3] - ax, aby = v[4] - ay, abz = v[5] - az;
  const acx = v[6] - ax, acy = v[7] - ay, acz = v[8] - az;
  const apx = px - ax, apy = py - ay, apz = pz - az;
  const d1 = abx * apx + aby * apy + abz * apz;
  const d2 = acx * apx + acy * apy + acz * apz;
  if (d1 <= 0 && d2 <= 0) { q[0] = ax; q[1] = ay; q[2] = az; return; }
  const bpx = px - v[3], bpy = py - v[4], bpz = pz - v[5];
  const d3 = abx * bpx + aby * bpy + abz * bpz;
  const d4 = acx * bpx + acy * bpy + acz * bpz;
  if (d3 >= 0 && d4 <= d3) { q[0] = v[3]; q[1] = v[4]; q[2] = v[5]; return; }
  const vc = d1 * d4 - d3 * d2;
  if (vc <= 0 && d1 >= 0 && d3 <= 0) {
    const s = d1 / (d1 - d3);
    q[0] = ax + s * abx; q[1] = ay + s * aby; q[2] = az + s * abz;
    return;
  }
  const cpx = px - v[6], cpy = py - v[7], cpz = pz - v[8];
  const d5 = abx * cpx + aby * cpy + abz * cpz;
  const d6 = acx * cpx + acy * cpy + acz * cpz;
  if (d6 >= 0 && d5 <= d6) { q[0] = v[6]; q[1] = v[7]; q[2] = v[8]; return; }
  const vb = d5 * d2 - d1 * d6;
  if (vb <= 0 && d2 >= 0 && d6 <= 0) {
    const s = d2 / (d2 - d6);
    q[0] = ax + s * acx; q[1] = ay + s * acy; q[2] = az + s * acz;
    return;
  }
  const va = d3 * d6 - d5 * d4;
  if (va <= 0 && d4 - d3 >= 0 && d5 - d6 >= 0) {
    const s = (d4 - d3) / (d4 - d3 + (d5 - d6));
    q[0] = v[3] + s * (v[6] - v[3]); q[1] = v[4] + s * (v[7] - v[4]); q[2] = v[5] + s * (v[8] - v[5]);
    return;
  }
  const denom = 1 / (va + vb + vc);
  const s = vb * denom;
  const t = vc * denom;
  q[0] = ax + abx * s + acx * t;
  q[1] = ay + aby * s + acy * t;
  q[2] = az + abz * s + acz * t;
}

function distanceToNode(mesh: CookedMesh, node: number, px: number, py: number, pz: number): number {
  const n = mesh.nodes;
  const b = node * 8;
  const dx = Math.max(n[b] - px, 0, px - n[b + 4]);
  const dy = Math.max(n[b + 1] - py, 0, py - n[b + 5]);
  const dz = Math.max(n[b + 2] - pz, 0, pz - n[b + 6]);
  return dx * dx + dy * dy + dz * dz;
}

/**
 * The triangle nearest a point (body frame), no farther than `limit`: its squared distance is returned
 * (Infinity if none), the nearest point is in w.nearest and the cooked triangle in `w.best[7]`. Exact ties go to the lower source triangle.
 */
function closestMesh(mesh: CookedMesh, px: number, py: number, pz: number, limit: number): number {
  const w = scratch();
  const { stackNode, stackT, tri, nearest, tmp: p } = w;
  const words = mesh.nodeWords;
  let best = limit * limit;
  let found = false;
  let bestSource = 0;
  let top = 0;
  const d0 = distanceToNode(mesh, 0, px, py, pz);
  if (d0 > best) return Infinity;
  stackNode[top] = 0;
  stackT[top++] = d0;
  while (top) {
    top--;
    if (stackT[top] > best) continue;
    const node = stackNode[top];
    const count = words[8 * node + 7];
    if (count === 0) {
      const a = words[8 * node + 3];
      const da = distanceToNode(mesh, a, px, py, pz);
      const db = distanceToNode(mesh, a + 1, px, py, pz);
      if (da <= db) {
        if (db <= best) { stackNode[top] = a + 1; stackT[top++] = db; }
        if (da <= best) { stackNode[top] = a; stackT[top++] = da; }
      } else {
        if (da <= best) { stackNode[top] = a; stackT[top++] = da; }
        if (db <= best) { stackNode[top] = a + 1; stackT[top++] = db; }
      }
      continue;
    }
    const first = words[8 * node + 3];
    for (let t = first; t < first + count; t++) {
      loadTriangle(mesh, t, tri.v);
      nearestOnTriangle(px, py, pz, tri.v, p);
      const dx = px - p[0];
      const dy = py - p[1];
      const dz = pz - p[2];
      const d2 = dx * dx + dy * dy + dz * dz;
      const source = mesh.sourceTriangle[t];
      if (d2 < best || (d2 === best && (!found || source < bestSource))) {
        best = d2;
        found = true;
        bestSource = source;
        nearest[0] = p[0];
        nearest[1] = p[1];
        nearest[2] = p[2];
        w.best[7] = t;
      }
    }
  }
  return found ? best : Infinity;
}

// --- Query shapes in the mesh's frame -------------------------------------------------------------

/** The world query shape `qs` turned into the body's frame, into w.q (its offset zero). */
function localQuery(w: Work, bs: BodySupport, qs: QuerySupport): QuerySupport {
  const { r, p } = bs;
  const q = w.q;
  q.type = qs.type;
  q.radius = qs.radius;
  q.hx = qs.hx;
  q.hy = qs.hy;
  q.hz = qs.hz;
  toLocal(r, qs.c[0] - p[0], qs.c[1] - p[1], qs.c[2] - p[2], q.c);
  // R^T * Rq
  for (let i = 0; i < 3; i++) {
    for (let j = 0; j < 3; j++) q.r[3 * i + j] = r[i] * qs.r[j] + r[3 + i] * qs.r[3 + j] + r[6 + i] * qs.r[6 + j];
  }
  q.offset.fill(0);
  return q;
}

/** The first triangle (source index) the query shape touches, or -1. Side-independent. */
function overlapMesh(mesh: CookedMesh, bs: BodySupport, qs: QuerySupport): number {
  const w = scratch();
  const q = localQuery(w, bs, qs);
  const { box, stackNode, tri, gjk } = w;
  q.bounds(box);
  box[0] -= PAD; box[1] -= PAD; box[2] -= PAD;
  box[3] += PAD; box[4] += PAD; box[5] += PAD;
  const n = mesh.nodes;
  const words = mesh.nodeWords;
  const tris = mesh.triangles;
  const verts = mesh.vertices;
  let top = 0;
  stackNode[top++] = 0;
  while (top) {
    const node = stackNode[--top];
    const b = 8 * node;
    if (n[b] > box[3] || n[b + 4] < box[0] || n[b + 1] > box[4] || n[b + 5] < box[1] || n[b + 2] > box[5] || n[b + 6] < box[2]) continue;
    const count = words[b + 7];
    if (count === 0) {
      stackNode[top++] = words[b + 3] + 1;
      stackNode[top++] = words[b + 3];
      continue;
    }
    const first = words[b + 3];
    for (let t = first; t < first + count; t++) {
      // The triangle's own box against the query's, then the exact test
      const ia = 4 * tris[4 * t], ib = 4 * tris[4 * t + 1], ic = 4 * tris[4 * t + 2];
      let touch = true;
      for (let k = 0; k < 3 && touch; k++) {
        const lo = Math.min(verts[ia + k], verts[ib + k], verts[ic + k]);
        const hi = Math.max(verts[ia + k], verts[ib + k], verts[ic + k]);
        touch = lo <= box[3 + k] && hi >= box[k];
      }
      if (!touch) continue;
      loadTriangle(mesh, t, tri.v);
      if (gjk.within(q, tri, q.radius)) return mesh.sourceTriangle[t];
    }
  }
  return -1;
}

/** Every front (or double-sided) triangle within `margin` of the sphere or capsule: see `ConcaveOps.contacts`. */
function contactsMesh(mesh: CookedMesh, bs: BodySupport, qs: QuerySupport, margin: number, out: Float64Array, emit: () => void): void {
  const w = scratch();
  const q = localQuery(w, bs, qs);
  const { box, stackNode, tri, gjk } = w;
  const { r, p } = bs;
  q.bounds(box);
  for (let k = 0; k < 3; k++) {
    box[k] -= margin + PAD;
    box[3 + k] += margin + PAD;
  }
  const n = mesh.nodes;
  const words = mesh.nodeWords;
  let top = 0;
  stackNode[top++] = 0;
  while (top) {
    const node = stackNode[--top];
    const b = 8 * node;
    if (n[b] > box[3] || n[b + 4] < box[0] || n[b + 1] > box[4] || n[b + 5] < box[1] || n[b + 2] > box[5] || n[b + 6] < box[2]) continue;
    const count = words[b + 7];
    if (count === 0) {
      stackNode[top++] = words[b + 3] + 1;
      stackNode[top++] = words[b + 3];
      continue;
    }
    const first = words[b + 3];
    for (let t = first; t < first + count; t++) {
      loadTriangle(mesh, t, tri.v);
      const v = tri.v;
      let near = true;
      for (let k = 0; k < 3 && near; k++) near = Math.min(v[k], v[3 + k], v[6 + k]) <= box[3 + k] && Math.max(v[k], v[3 + k], v[6 + k]) >= box[k];
      if (!near) continue;
      gjk.between(q, tri);
      if (!gjk.intersect && gjk.distance > q.radius + margin) continue;
      const e1x = v[3] - v[0], e1y = v[4] - v[1], e1z = v[5] - v[2];
      const e2x = v[6] - v[0], e2y = v[7] - v[1], e2z = v[8] - v[2];
      let fx = e1y * e2z - e1z * e2y, fy = e1z * e2x - e1x * e2z, fz = e1x * e2y - e1y * e2x;
      const l = Math.sqrt(fx * fx + fy * fy + fz * fz) || 1;
      fx /= l;
      fy /= l;
      fz /= l;
      let nx: number, ny: number, nz: number, px: number, py: number, pz: number, gap: number;
      if (gjk.intersect) {
        // The core crosses the triangle: out along its front, from the end of the core farthest behind it
        const h = q.type === CAPSULE ? q.hy : 0;
        const c = fx * (q.c[0] - v[0]) + fy * (q.c[1] - v[1]) + fz * (q.c[2] - v[2]);
        const end = c - Math.abs(fx * q.r[1] + fy * q.r[4] + fz * q.r[7]) * h;
        nx = fx;
        ny = fy;
        nz = fz;
        gap = end - q.radius;
        px = q.c[0] - fx * c;
        py = q.c[1] - fy * c;
        pz = q.c[2] - fz * c;
      } else {
        [nx, ny, nz] = gjk.normal;
        if ((mesh.triangles[4 * t + 3] & TRI_DOUBLE_SIDED) === 0 && fx * nx + fy * ny + fz * nz < -1e-9) continue;
        [px, py, pz] = gjk.pointB;
        gap = gjk.distance - q.radius;
      }
      for (let a = 0; a < 3; a++) {
        out[a] = r[3 * a] * px + r[3 * a + 1] * py + r[3 * a + 2] * pz + p[a];
        out[3 + a] = r[3 * a] * nx + r[3 * a + 1] * ny + r[3 * a + 2] * nz;
      }
      out[6] = gap;
      out[7] = mesh.sourceTriangle[t];
      emit();
    }
  }
}

/**
 * Conservative advancement of the (local) query shape along its direction u against the triangle in
 * `tri`, up to `limit`: the travel at which they touch (the snapshot's `timeOfImpact`, with the triangle
 * as the body), or -1. Touch details go to w.cand: point xyz, normal xyz (triangle to shape), flags (1 started, 2 core crossed).
 */
function advance(w: Work, ux: number, uy: number, uz: number, limit: number): number {
  const { q, gjk, tri, cand } = w;
  const rSum = q.radius;
  const off = q.offset;
  let t = 0;
  let gap = Infinity;
  for (let iteration = 0; iteration < ADVANCE_ITERATIONS; iteration++) {
    off[0] = ux * t;
    off[1] = uy * t;
    off[2] = uz * t;
    gjk.between(q, tri);
    if (gjk.intersect) {
      // The cores cross (the sphere's centre, the capsule's axis, is on the triangle)
      cand[0] = q.c[0] + off[0];
      cand[1] = q.c[1] + off[1];
      cand[2] = q.c[2] + off[2];
      cand[3] = -ux;
      cand[4] = -uy;
      cand[5] = -uz;
      cand[6] = t === 0 ? 3 : 2;
      off.fill(0);
      return t;
    }
    gap = gjk.distance - rSum;
    if (gap <= TOUCH) return touched(w, t, t === 0);
    const closing = -(ux * gjk.normal[0] + uy * gjk.normal[1] + uz * gjk.normal[2]);
    if (!(closing > 1e-12)) {
      off.fill(0);
      return -1;
    }
    t += gap / closing;
    if (t > limit) {
      off.fill(0);
      return -1;
    }
  }
  // Slow convergence (a grazing edge): a hit if it all but touches
  if (gap <= 1e3 * TOUCH) return touched(w, t, false);
  off.fill(0);
  return -1;
}

function touched(w: Work, t: number, started: boolean): number {
  const { gjk, cand } = w;
  for (let k = 0; k < 3; k++) {
    cand[3 + k] = gjk.normal[k];
    cand[k] = gjk.pointB[k];
  }
  cand[6] = started ? 1 : 0;
  w.q.offset.fill(0);
  return t;
}

/**
 * The first triangle a sphere or capsule hits moving `limit` along the world unit direction (ux, uy,
 * uz): the travel, or -1. `out`: point xyz and normal xyz (world; the normal runs from the triangle to the shape), started (1) and core crossed (2) bits, source triangle.
 */
function sweepMesh(mesh: CookedMesh, bs: BodySupport, qs: QuerySupport, ux: number, uy: number, uz: number, limit: number, out: Float64Array): number {
  const w = scratch();
  const q = localQuery(w, bs, qs);
  const { u, o, inv, stackNode, stackT, tri, best, cand } = w;
  toLocal(bs.r, ux, uy, uz, u);
  for (let k = 0; k < 3; k++) {
    o[k] = q.c[k];
    inv[k] = u[k] === 0 ? Infinity : 1 / u[k];
  }
  // A sphere around the shape's centre that holds all of it
  const reach = q.radius + (q.type === CAPSULE ? Math.abs(q.hy) : 0) + PAD;
  const words = mesh.nodeWords;
  const tris = mesh.triangles;
  const verts = mesh.vertices;
  let bestT = -1;
  let bestSource = 0;
  let reachT = limit;
  let top = 0;
  const t0 = enters(mesh, 0, o, u, inv, reachT, reach);
  if (t0 === Infinity) return -1;
  stackNode[top] = 0;
  stackT[top++] = t0;
  while (top) {
    top--;
    if (stackT[top] > reachT) continue;
    const node = stackNode[top];
    const b = 8 * node;
    const count = words[b + 7];
    if (count === 0) {
      const a = words[b + 3];
      const ta = enters(mesh, a, o, u, inv, reachT, reach);
      const tb = enters(mesh, a + 1, o, u, inv, reachT, reach);
      if (ta <= tb) {
        if (tb !== Infinity) { stackNode[top] = a + 1; stackT[top++] = tb; }
        if (ta !== Infinity) { stackNode[top] = a; stackT[top++] = ta; }
      } else {
        if (ta !== Infinity) { stackNode[top] = a; stackT[top++] = ta; }
        if (tb !== Infinity) { stackNode[top] = a + 1; stackT[top++] = tb; }
      }
      continue;
    }
    const first = words[b + 3];
    for (let t = first; t < first + count; t++) {
      const ia = 4 * tris[4 * t], ib = 4 * tris[4 * t + 1], ic = 4 * tris[4 * t + 2];
      // The triangle's own box, grown by the reach, against the shape's path
      let lo = 0;
      let hi = reachT;
      let miss = false;
      for (let k = 0; k < 3 && !miss; k++) {
        const mn = Math.min(verts[ia + k], verts[ib + k], verts[ic + k]) - reach;
        const mx = Math.max(verts[ia + k], verts[ib + k], verts[ic + k]) + reach;
        if (u[k] === 0) miss = o[k] < mn || o[k] > mx;
        else {
          let s0 = (mn - o[k]) * inv[k];
          let s1 = (mx - o[k]) * inv[k];
          if (s0 > s1) { const s = s0; s0 = s1; s1 = s; }
          if (s0 > lo) lo = s0;
          if (s1 < hi) hi = s1;
          miss = lo > hi;
        }
      }
      if (miss) continue;
      loadTriangle(mesh, t, tri.v);
      if ((tris[4 * t + 3] & TRI_DOUBLE_SIDED) === 0) {
        // Skip a triangle the motion runs along its normal of (leaving its front, or crossing from behind)
        const v = tri.v;
        const e1x = v[3] - v[0], e1y = v[4] - v[1], e1z = v[5] - v[2];
        const e2x = v[6] - v[0], e2y = v[7] - v[1], e2z = v[8] - v[2];
        const cx = e1y * e2z - e1z * e2y, cy = e1z * e2x - e1x * e2z, cz = e1x * e2y - e1y * e2x;
        if (u[0] * cx + u[1] * cy + u[2] * cz > SWEEP_CULL * Math.sqrt(cx * cx + cy * cy + cz * cz)) continue;
      }
      const s = advance(w, u[0], u[1], u[2], reachT);
      if (s < 0) continue;
      const source = mesh.sourceTriangle[t];
      if (bestT < 0 || s < bestT || (s === bestT && source < bestSource)) {
        bestT = s;
        bestSource = source;
        reachT = s;
        for (let k = 0; k < 7; k++) best[k] = cand[k];
      }
    }
  }
  if (bestT < 0) return -1;
  // Back to the world: the point (R x + p) and the normal (R n); a crossed core's normal is exactly -direction
  const { r, p } = bs;
  for (let a = 0; a < 3; a++) {
    out[a] = r[3 * a] * best[0] + r[3 * a + 1] * best[1] + r[3 * a + 2] * best[2] + p[a];
    out[3 + a] = r[3 * a] * best[3] + r[3 * a + 1] * best[4] + r[3 * a + 2] * best[5];
  }
  if (best[6] >= 2) {
    out[3] = -ux;
    out[4] = -uy;
    out[5] = -uz;
  }
  out[6] = best[6] === 1 || best[6] === 3 ? 1 : 0;
  out[7] = bestSource;
  return bestT;
}

/**
 * A cooked triangle mesh: params[0] is the index of its data. Not convex: `support` is unavailable and
 * the snapshot asks `concave` for overlaps, sweeps and closest points instead.
 */
export const meshKernel: ShapeKernel = {
  shape: 'mesh',
  encode(source, d, i, ctx) {
    if (!source.mesh) throw new Error("querySnapshot: a 'mesh' body without its cooked mesh");
    d.params[3 * i] = ctx.mesh(source.mesh);
    d.params[3 * i + 1] = d.params[3 * i + 2] = 0;
    d.radius[i] = 0;
  },
  localBounds(d, i, out) {
    const m = meshOf(d, i);
    for (let k = 0; k < 3; k++) {
      out[k] = m.boxMin[k];
      out[3 + k] = m.boxMax[k];
    }
  },
  support() {
    throw new Error('a mesh has no convex core: it is queried through its concave kernel');
  },
  ray(d, i, ray, out) {
    return rayMesh(meshOf(d, i), ray, out);
  },
  exitNormal(_d, _i, _p, out) {
    // Never asked: a mesh has no inside
    out[0] = 0;
    out[1] = 1;
    out[2] = 0;
  },
  subshapes: true,
  concave: {
    overlap(d, i, bs, qs) {
      return overlapMesh(meshOf(d, i), bs, qs);
    },
    sweep(d, i, bs, qs, ux, uy, uz, limit, out) {
      return sweepMesh(meshOf(d, i), bs, qs, ux, uy, uz, limit, out);
    },
    contacts(d, i, bs, qs, margin, out, emit) {
      contactsMesh(meshOf(d, i), bs, qs, margin, out, emit);
    },
    closest(d, i, bs, px, py, pz, limit, out) {
      const mesh = meshOf(d, i);
      const w = scratch();
      const { r, p } = bs;
      toLocal(r, px - p[0], py - p[1], pz - p[2], w.p);
      const lx = w.p[0], ly = w.p[1], lz = w.p[2];
      const d2 = closestMesh(mesh, lx, ly, lz, limit);
      if (d2 === Infinity) return Infinity;
      const q = w.nearest;
      const distance = Math.sqrt(d2);
      const t = w.best[7];
      let nx = lx - q[0], ny = ly - q[1], nz = lz - q[2];
      if (distance > 1e-12) {
        nx /= distance;
        ny /= distance;
        nz /= distance;
      } else {
        // On the surface: the triangle's front normal
        loadTriangle(mesh, t, w.tri.v);
        const v = w.tri.v;
        const e1x = v[3] - v[0], e1y = v[4] - v[1], e1z = v[5] - v[2];
        const e2x = v[6] - v[0], e2y = v[7] - v[1], e2z = v[8] - v[2];
        nx = e1y * e2z - e1z * e2y;
        ny = e1z * e2x - e1x * e2z;
        nz = e1x * e2y - e1y * e2x;
        const l = Math.sqrt(nx * nx + ny * ny + nz * nz) || 1;
        nx /= l;
        ny /= l;
        nz /= l;
      }
      for (let a = 0; a < 3; a++) {
        out[a] = r[3 * a] * q[0] + r[3 * a + 1] * q[1] + r[3 * a + 2] * q[2] + p[a];
        out[3 + a] = r[3 * a] * nx + r[3 * a + 1] * ny + r[3 * a + 2] * nz;
      }
      out[6] = mesh.sourceTriangle[t];
      return distance;
    },
  },
};
