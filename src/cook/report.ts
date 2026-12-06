// The collider cook's surface error (docs/MESH_INGEST_DESIGN.md §3, STE-3770): how far the mesh's surface is from
// the collider's and the collider's from the mesh's, sampled. Distances to the collider are exact (a box, sphere,
// capsule or convex hull); distances to the mesh are exact to its triangles (a small bounding-volume tree). The
// samples are area-weighted and drawn from a seeded generator, so a report depends only on the mesh and the options.

import type { HullShape } from '../avbd3d/hull.ts';
import { qconj, qrot, random } from './fit.ts';
import type { Quat, Vec3, WeldedMesh } from './mesh.ts';

export type ColliderShape =
  | { shape: 'box'; size: Vec3 }
  | { shape: 'sphere'; radius: number }
  | { shape: 'capsule'; radius: number; halfLength: number }
  | { shape: 'hull'; hull: HullShape };

export interface Frame { position: Vec3; rotation: Quat }

export interface SurfaceReport {
  /** The mesh's bounding-box diagonal: divide a distance by it for a share of the mesh's size. */
  diagonal: number;
  /** Area-weighted samples drawn on each surface, and the seed they were drawn with. */
  samples: number;
  seed: number;
  /** From points of the mesh's surface to the collider's surface: the farthest (its vertices included) and the mean over the samples. */
  meshToCollider: { max: number; mean: number };
  /** From points of the collider's surface to the mesh's surface: the farthest (its corners, edge midpoints and face centres included) and the mean. */
  colliderToMesh: { max: number; mean: number };
  /** The farthest the mesh pokes out of the collider (0: all of it is inside): things sink in visibly. */
  meshBeyondCollider: number;
  /** The farthest the collider pokes out of the mesh: things float, or cannot enter a hollow. Null when the mesh is open (no inside to speak of). */
  colliderBeyondMesh: number | null;
}

function closestOnTriangle(p: ArrayLike<number>, v: ArrayLike<number>, ia: number, ib: number, ic: number): number {
  // Ericson, Real-Time Collision Detection §5.1.5; returns the squared distance
  const ax = v[ia], ay = v[ia + 1], az = v[ia + 2];
  const abx = v[ib] - ax, aby = v[ib + 1] - ay, abz = v[ib + 2] - az;
  const acx = v[ic] - ax, acy = v[ic + 1] - ay, acz = v[ic + 2] - az;
  const apx = p[0] - ax, apy = p[1] - ay, apz = p[2] - az;
  const d1 = abx * apx + aby * apy + abz * apz, d2 = acx * apx + acy * apy + acz * apz;
  let s = 0, t = 0;
  if (d1 <= 0 && d2 <= 0) { /* a */ } else {
    const bpx = apx - abx, bpy = apy - aby, bpz = apz - abz;
    const d3 = abx * bpx + aby * bpy + abz * bpz, d4 = acx * bpx + acy * bpy + acz * bpz;
    if (d3 >= 0 && d4 <= d3) s = 1;
    else {
      const vc = d1 * d4 - d3 * d2;
      if (vc <= 0 && d1 >= 0 && d3 <= 0) s = d1 / (d1 - d3);
      else {
        const cpx = apx - acx, cpy = apy - acy, cpz = apz - acz;
        const d5 = abx * cpx + aby * cpy + abz * cpz, d6 = acx * cpx + acy * cpy + acz * cpz;
        if (d6 >= 0 && d5 <= d6) t = 1;
        else {
          const vb = d5 * d2 - d1 * d6;
          if (vb <= 0 && d2 >= 0 && d6 <= 0) t = d2 / (d2 - d6);
          else {
            const va = d3 * d6 - d5 * d4;
            if (va <= 0 && d4 - d3 >= 0 && d5 - d6 >= 0) { t = (d4 - d3) / (d4 - d3 + d5 - d6); s = 1 - t; }
            else { const k = 1 / (va + vb + vc); s = vb * k; t = vc * k; }
          }
        }
      }
    }
  }
  const dx = apx - abx * s - acx * t, dy = apy - aby * s - acy * t, dz = apz - abz * s - acz * t;
  return dx * dx + dy * dy + dz * dz;
}

/** A bounding-box tree over a mesh's triangles, for the distance from a point to the nearest. */
class TriangleTree {
  private readonly boxes: number[] = [];
  /** Per node: left child (or -1 for a leaf), then first triangle and count for a leaf, or the right child. */
  private readonly nodes: number[] = [];
  private readonly order: Uint32Array;
  private readonly positions: Float64Array;
  private readonly indices: Uint32Array;

  constructor(positions: Float64Array, indices: Uint32Array) {
    this.positions = positions;
    this.indices = indices;
    const n = indices.length / 3;
    this.order = new Uint32Array(n);
    const centroids = new Float64Array(3 * n);
    for (let t = 0; t < n; t++) {
      this.order[t] = t;
      for (let k = 0; k < 3; k++) centroids[3 * t + k] = (positions[3 * indices[3 * t] + k] + positions[3 * indices[3 * t + 1] + k] + positions[3 * indices[3 * t + 2] + k]) / 3;
    }
    this.build(0, n, centroids);
  }

  private build(from: number, to: number, centroids: Float64Array): number {
    const node = this.nodes.length / 3;
    this.nodes.push(0, 0, 0);
    const lo = [Infinity, Infinity, Infinity], hi = [-Infinity, -Infinity, -Infinity];
    const clo = [Infinity, Infinity, Infinity], chi = [-Infinity, -Infinity, -Infinity];
    for (let i = from; i < to; i++) {
      const t = this.order[i];
      for (let c = 0; c < 3; c++) {
        const v = 3 * this.indices[3 * t + c];
        for (let k = 0; k < 3; k++) { lo[k] = Math.min(lo[k], this.positions[v + k]); hi[k] = Math.max(hi[k], this.positions[v + k]); }
      }
      for (let k = 0; k < 3; k++) { clo[k] = Math.min(clo[k], centroids[3 * t + k]); chi[k] = Math.max(chi[k], centroids[3 * t + k]); }
    }
    this.boxes.push(...lo, ...hi);
    const axis = chi[0] - clo[0] >= chi[1] - clo[1] && chi[0] - clo[0] >= chi[2] - clo[2] ? 0 : chi[1] - clo[1] >= chi[2] - clo[2] ? 1 : 2;
    if (to - from <= 4 || !(chi[axis] > clo[axis])) {
      this.nodes[3 * node] = -1; this.nodes[3 * node + 1] = from; this.nodes[3 * node + 2] = to - from;
      return node;
    }
    // Split at the middle triangle along the widest axis of the centroids (ties by triangle number: one order only)
    const part = Array.from(this.order.subarray(from, to)).sort((a, b) => centroids[3 * a + axis] - centroids[3 * b + axis] || a - b);
    this.order.set(part, from);
    const mid = from + ((to - from) >> 1);
    this.nodes[3 * node] = this.build(from, mid, centroids);
    this.nodes[3 * node + 2] = this.build(mid, to, centroids);
    return node;
  }

  /** The distance from `p` to the nearest triangle. */
  distance(p: ArrayLike<number>): number {
    let best = Infinity;
    const stack = [0];
    while (stack.length) {
      const node = stack.pop()!;
      const b = 6 * node;
      let d = 0;
      for (let k = 0; k < 3; k++) { const e = Math.max(this.boxes[b + k] - p[k], 0, p[k] - this.boxes[b + 3 + k]); d += e * e; }
      if (d >= best) continue;
      if (this.nodes[3 * node] < 0) {
        const from = this.nodes[3 * node + 1], count = this.nodes[3 * node + 2];
        for (let i = from; i < from + count; i++) {
          const t = 3 * this.order[i];
          best = Math.min(best, closestOnTriangle(p, this.positions, 3 * this.indices[t], 3 * this.indices[t + 1], 3 * this.indices[t + 2]));
        }
      } else stack.push(this.nodes[3 * node], this.nodes[3 * node + 2]);
    }
    return Math.sqrt(best);
  }
}

/** Whether `p` is inside a closed mesh: its winding number (the triangles' solid angles over 4π, Van Oosterom and Strackee) is above a half. */
function insideMesh(p: ArrayLike<number>, positions: Float64Array, indices: Uint32Array): boolean {
  let total = 0;
  for (let t = 0; t < indices.length; t += 3) {
    const ia = 3 * indices[t], ib = 3 * indices[t + 1], ic = 3 * indices[t + 2];
    const ax = positions[ia] - p[0], ay = positions[ia + 1] - p[1], az = positions[ia + 2] - p[2];
    const bx = positions[ib] - p[0], by = positions[ib + 1] - p[1], bz = positions[ib + 2] - p[2];
    const cx = positions[ic] - p[0], cy = positions[ic + 1] - p[1], cz = positions[ic + 2] - p[2];
    const la = Math.hypot(ax, ay, az), lb = Math.hypot(bx, by, bz), lc = Math.hypot(cx, cy, cz);
    const det = ax * (by * cz - bz * cy) + ay * (bz * cx - bx * cz) + az * (bx * cy - by * cx);
    total += 2 * Math.atan2(det, la * lb * lc + (ax * bx + ay * by + az * bz) * lc + (bx * cx + by * cy + bz * cz) * la + (cx * ax + cy * ay + cz * az) * lb);
  }
  return total > 2 * Math.PI;
}

/** A hull's faces as fan triangles over its own vertex array (index triples times 3), with each triangle's face. */
function hullTriangles(hull: HullShape): { corners: number[]; face: number[] } {
  const corners: number[] = [], face: number[] = [];
  hull.faces.forEach((f, k) => {
    for (let j = 1; j + 1 < f.verts.length; j++) { corners.push(3 * f.verts[0], 3 * f.verts[j], 3 * f.verts[j + 1]); face.push(k); }
  });
  return { corners, face };
}

/** The signed distance from a point in the collider's own frame to its surface (negative inside), exact. */
export function signedDistance(collider: ColliderShape, p: ArrayLike<number>, hullFan?: { corners: number[]; face: number[] }): number {
  switch (collider.shape) {
    case 'sphere': return Math.hypot(p[0], p[1], p[2]) - collider.radius;
    case 'capsule': {
      const y = Math.min(Math.max(p[1], -collider.halfLength), collider.halfLength);
      return Math.hypot(p[0], p[1] - y, p[2]) - collider.radius;
    }
    case 'box': {
      const qx = Math.abs(p[0]) - collider.size[0] / 2, qy = Math.abs(p[1]) - collider.size[1] / 2, qz = Math.abs(p[2]) - collider.size[2] / 2;
      const out = Math.hypot(Math.max(qx, 0), Math.max(qy, 0), Math.max(qz, 0));
      return out > 0 ? out : Math.max(qx, qy, qz);
    }
    case 'hull': {
      const { hull } = collider;
      let deepest = -Infinity;
      for (const f of hull.faces) deepest = Math.max(deepest, f.normal[0] * p[0] + f.normal[1] * p[1] + f.normal[2] * p[2] - f.d);
      if (deepest <= 0) return deepest;
      // Outside: the nearest point is on a face the point is in front of
      const fan = hullFan ?? hullTriangles(hull);
      let best = Infinity;
      for (let t = 0; t < fan.face.length; t++) {
        const f = hull.faces[fan.face[t]];
        if (f.normal[0] * p[0] + f.normal[1] * p[1] + f.normal[2] * p[2] - f.d <= 0) continue;
        best = Math.min(best, closestOnTriangle(p, hull.vertices, fan.corners[3 * t], fan.corners[3 * t + 1], fan.corners[3 * t + 2]));
      }
      return Math.sqrt(best);
    }
  }
}

/** A sampler of area-weighted points on the collider's surface (its own frame), and its feature points (corners, edge midpoints, face centres). */
function colliderSurface(collider: ColliderShape, rand: () => number): { sample(): Vec3; corners: Vec3[] } {
  const onSphere = (): Vec3 => {
    const z = 1 - 2 * rand(), a = 2 * Math.PI * rand(), s = Math.sqrt(Math.max(1 - z * z, 0));
    return [s * Math.cos(a), z, s * Math.sin(a)];
  };
  switch (collider.shape) {
    case 'sphere': {
      const r = collider.radius;
      return { sample: () => { const d = onSphere(); return [d[0] * r, d[1] * r, d[2] * r]; }, corners: [] };
    }
    case 'capsule': {
      const r = collider.radius, h = collider.halfLength;
      // The side's area 2πr·2h against the two caps' 4πr²
      const side = h / (h + r);
      return {
        sample: () => {
          if (rand() < side) { const a = 2 * Math.PI * rand(); return [r * Math.cos(a), (2 * rand() - 1) * h, r * Math.sin(a)]; }
          const d = onSphere();
          return [d[0] * r, d[1] * r + (d[1] >= 0 ? h : -h), d[2] * r];
        },
        corners: [],
      };
    }
    case 'box': {
      const [x, y, z] = collider.size;
      const areas = [y * z, x * z, x * y];
      const total = areas[0] + areas[1] + areas[2];
      // Its corners, edge midpoints and face centres
      const corners: Vec3[] = [];
      for (const i of [-0.5, 0, 0.5]) for (const j of [-0.5, 0, 0.5]) for (const k of [-0.5, 0, 0.5]) if (i || j || k) corners.push([i * x, j * y, k * z]);
      return {
        sample: () => {
          const pick = rand() * total;
          const axis = pick < areas[0] ? 0 : pick < areas[0] + areas[1] ? 1 : 2;
          const p: Vec3 = [(rand() - 0.5) * x, (rand() - 0.5) * y, (rand() - 0.5) * z];
          p[axis] = (rand() < 0.5 ? -0.5 : 0.5) * collider.size[axis];
          return p;
        },
        corners,
      };
    }
    case 'hull': {
      const v = collider.hull.vertices;
      const { corners: tri } = hullTriangles(collider.hull);
      const sampler = areaSampler(v, tri.map((c) => c / 3), rand);
      // Its vertices, edge midpoints and face centroids
      const corners: Vec3[] = [];
      for (let i = 0; i < v.length; i += 3) corners.push([v[i], v[i + 1], v[i + 2]]);
      for (const [a, b] of collider.hull.edges) corners.push([(v[3 * a] + v[3 * b]) / 2, (v[3 * a + 1] + v[3 * b + 1]) / 2, (v[3 * a + 2] + v[3 * b + 2]) / 2]);
      for (const f of collider.hull.faces) {
        const c: Vec3 = [0, 0, 0];
        for (const i of f.verts) for (let k = 0; k < 3; k++) c[k] += v[3 * i + k] / f.verts.length;
        corners.push(c);
      }
      return { sample: sampler, corners };
    }
  }
}

/** A sampler of points spread evenly over a triangle list's area. */
function areaSampler(positions: ArrayLike<number>, indices: ArrayLike<number>, rand: () => number): () => Vec3 {
  const n = indices.length / 3;
  const cumulative = new Float64Array(n);
  let total = 0;
  for (let t = 0; t < n; t++) {
    const a = 3 * indices[3 * t], b = 3 * indices[3 * t + 1], c = 3 * indices[3 * t + 2];
    const ux = positions[b] - positions[a], uy = positions[b + 1] - positions[a + 1], uz = positions[b + 2] - positions[a + 2];
    const vx = positions[c] - positions[a], vy = positions[c + 1] - positions[a + 1], vz = positions[c + 2] - positions[a + 2];
    total += Math.hypot(uy * vz - uz * vy, uz * vx - ux * vz, ux * vy - uy * vx) / 2;
    cumulative[t] = total;
  }
  return () => {
    const pick = rand() * total;
    let lo = 0, hi = n - 1;
    while (lo < hi) { const mid = (lo + hi) >> 1; if (cumulative[mid] > pick) hi = mid; else lo = mid + 1; }
    const a = 3 * indices[3 * lo], b = 3 * indices[3 * lo + 1], c = 3 * indices[3 * lo + 2];
    const r = Math.sqrt(rand()), s = rand();
    const wa = 1 - r, wb = r * (1 - s), wc = r * s;
    return [wa * positions[a] + wb * positions[b] + wc * positions[c], wa * positions[a + 1] + wb * positions[b + 1] + wc * positions[c + 1], wa * positions[a + 2] + wb * positions[b + 2] + wc * positions[c + 2]];
  };
}

/**
 * The two-sided surface distance between a welded mesh and a collider placed at `frame` in the mesh's frame.
 * `closed`: the mesh has an inside (colliderBeyondMesh is reported).
 */
export function surfaceReport(mesh: WeldedMesh, closed: boolean, collider: ColliderShape, frame: Frame, samples: number, seed: number): SurfaceReport {
  const rand = random(seed);
  const inverse = qconj(frame.rotation);
  const toLocal = (p: ArrayLike<number>): Vec3 => qrot(inverse, [p[0] - frame.position[0], p[1] - frame.position[1], p[2] - frame.position[2]]);
  const toMesh = (p: Vec3): Vec3 => { const v = qrot(frame.rotation, p); return [v[0] + frame.position[0], v[1] + frame.position[1], v[2] + frame.position[2]]; };
  const fan = collider.shape === 'hull' ? hullTriangles(collider.hull) : undefined;

  // Mesh → collider: area-weighted samples for the mean; the vertices too for the farthest (the distance outside a
  // convex collider is greatest at a vertex of the mesh)
  const onMesh = areaSampler(mesh.positions, mesh.indices, rand);
  let meshMax = 0, meshSum = 0, beyond = 0;
  for (let i = 0; i < samples; i++) {
    const d = signedDistance(collider, toLocal(onMesh()), fan);
    meshSum += Math.abs(d);
    meshMax = Math.max(meshMax, Math.abs(d));
    beyond = Math.max(beyond, d);
  }
  for (let i = 0; i < mesh.positions.length; i += 3) {
    const d = signedDistance(collider, toLocal([mesh.positions[i], mesh.positions[i + 1], mesh.positions[i + 2]]), fan);
    meshMax = Math.max(meshMax, Math.abs(d));
    beyond = Math.max(beyond, d);
  }

  // Collider → mesh: area-weighted samples for the mean; its corners too for the farthest
  const tree = new TriangleTree(mesh.positions, mesh.indices);
  const surface = colliderSurface(collider, rand);
  const points: Vec3[] = [];
  const distances: number[] = [];
  let colliderSum = 0;
  for (let i = 0; i < samples; i++) {
    const p = toMesh(surface.sample());
    const d = tree.distance(p);
    colliderSum += d;
    points.push(p);
    distances.push(d);
  }
  for (const corner of surface.corners) {
    const p = toMesh(corner);
    points.push(p);
    distances.push(tree.distance(p));
  }
  let colliderMax = 0;
  for (const d of distances) colliderMax = Math.max(colliderMax, d);
  // The farthest sample that is outside the mesh: tried from the farthest down, so few need the inside test
  let colliderBeyondMesh: number | null = null;
  if (closed) {
    colliderBeyondMesh = 0;
    const order = distances.map((_, i) => i).sort((a, b) => distances[b] - distances[a] || a - b);
    for (const i of order) {
      if (!(distances[i] > 1e-9 * mesh.diagonal)) break;
      if (!insideMesh(points[i], mesh.positions, mesh.indices)) { colliderBeyondMesh = distances[i]; break; }
    }
  }
  return {
    diagonal: mesh.diagonal, samples, seed,
    meshToCollider: { max: meshMax, mean: meshSum / samples },
    colliderToMesh: { max: colliderMax, mean: colliderSum / samples },
    meshBeyondCollider: Math.max(0, beyond),
    colliderBeyondMesh,
  };
}
