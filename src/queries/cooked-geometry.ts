// A cooked triangle mesh (`cookTriangleMesh`) as the geometry of a StaticQueryScene mesh: the scene
// adopts the cook's typed arrays and BVH instead of building its own TriangleBvh from arrays of arrays
// (docs/WORLD_COLLIDERS_DESIGN.md §6 "one cook, two users"; STE-3343 WC-7). Only the world-space vertices
// are made here (f64, 3 per vertex, about half a triangle's worth of them); triangles are built on demand
// from them for the exact tests, which are the scene's own, so a query answers as it does for a scene that
// built the same triangles itself.
//
// The tree is walked in the cook's own frame (vertices relative to its centre, rotated by the placement):
// the query ray is turned into it once, and the node boxes (f32, rounded outward) are tested against it
// exactly as `TriangleBvh.visit` tests its own, with the same inflation by the caller.

import type { CookedMesh } from './mesh-cook.ts';
import type { QueryStats } from './bvh.ts';
import { add, mul, cross, type Triangle, type Vec3 } from './geometry.ts';

export class CookedGeometry {
  readonly cook: CookedMesh;
  /** World vertices, x y z each. */
  readonly vertices: Float64Array;
  /** The largest `tolerance(triangle)` over the triangles (what the scene computes for a mesh it built). */
  readonly epsilon: number;
  /** Row-major rotation (placement), and the translation. */
  private readonly r = new Float64Array(9);
  private readonly position: Vec3;
  private readonly stack: Int32Array;

  /**
   * `q` is the placement's unit quaternion (x, y, z, w) and `position` its translation: a vertex of the
   * cook's input frame at p lands at position + rotate(q, p), as `StaticQueryScene.addMesh` places one.
   */
  constructor(cook: CookedMesh, position: Vec3, q: readonly number[]) {
    this.cook = cook;
    this.position = position;
    const [x, y, z, w] = q;
    this.r.set([
      1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w),
      2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
      2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y),
    ]);
    const n = cook.vertexCount;
    const out = new Float64Array(3 * n);
    const u: Vec3 = [x, y, z];
    const c = cook.center;
    for (let i = 0; i < n; i++) {
      // The same operations, in the same order, as the scene's own placement of an input vertex (the cook's
      // local vertex plus its centre is that input vertex: exact for any input a cook of it reproduced)
      const p: Vec3 = [cook.vertices[4 * i] + c[0], cook.vertices[4 * i + 1] + c[1], cook.vertices[4 * i + 2] + c[2]];
      const v = mul(cross(u, p), 2);
      const t = add(position, add(p, add(mul(v, w), cross(u, v))));
      if (!t.every(Number.isFinite)) throw new Error('transformed positions exceed numeric range');
      out.set(t, 3 * i);
    }
    this.vertices = out;
    let epsilon = 0;
    const tri = cook.triangles;
    for (let t = 0; t < cook.triangleCount; t++) {
      const a = 3 * tri[4 * t], b = 3 * tri[4 * t + 1], d = 3 * tri[4 * t + 2];
      // tolerance(): 1e-10 * max(1, |e1|, |e2|) + 64 eps * the largest coordinate magnitude, without making the triangle
      const e1 = Math.hypot(out[b] - out[a], out[b + 1] - out[a + 1], out[b + 2] - out[a + 2]);
      const e2 = Math.hypot(out[d] - out[a], out[d + 1] - out[a + 1], out[d + 2] - out[a + 2]);
      let big = 0;
      for (let k = 0; k < 3; k++) big = Math.max(big, Math.abs(out[a + k]), Math.abs(out[b + k]), Math.abs(out[d + k]));
      epsilon = Math.max(epsilon, 1e-10 * Math.max(1, e1, e2) + 64 * Number.EPSILON * big);
    }
    this.epsilon = epsilon;
    this.stack = new Int32Array(Math.max(64, 2 * (cook.report.depth + 2)));
  }

  /** The triangle in slot i (the cook's triangle order), world space. */
  triangle(i: number): Triangle {
    const { vertices: v, cook } = this;
    const a = 3 * cook.triangles[4 * i], b = 3 * cook.triangles[4 * i + 1], c = 3 * cook.triangles[4 * i + 2];
    return [[v[a], v[a + 1], v[a + 2]], [v[b], v[b + 1], v[b + 2]], [v[c], v[c + 1], v[c + 2]]];
  }

  /** The index results report for slot i: the input triangle the cook's came from. */
  id(i: number): number {
    return this.cook.sourceTriangle[i];
  }

  /** Slots whose node boxes, grown by `radius`, the segment origin + s direction (0 <= s <= limit()) touches. As `TriangleBvh.visit`. */
  visit(origin: Vec3, direction: Vec3, radius: number, limit: () => number, test: (triangle: number) => void, stats?: QueryStats): void {
    const { cook, r, position, stack } = this;
    // The query in the cook's frame: R^T (x - position) - centre, and R^T direction
    const dx = origin[0] - position[0], dy = origin[1] - position[1], dz = origin[2] - position[2];
    const o: Vec3 = [
      r[0] * dx + r[3] * dy + r[6] * dz - cook.center[0],
      r[1] * dx + r[4] * dy + r[7] * dz - cook.center[1],
      r[2] * dx + r[5] * dy + r[8] * dz - cook.center[2],
    ];
    const d: Vec3 = [
      r[0] * direction[0] + r[3] * direction[1] + r[6] * direction[2],
      r[1] * direction[0] + r[4] * direction[1] + r[7] * direction[2],
      r[2] * direction[0] + r[5] * direction[1] + r[8] * direction[2],
    ];
    const nodes = cook.nodes;
    const words = cook.nodeWords;
    let top = 0;
    stack[top++] = 0;
    while (top) {
      const id = stack[--top];
      if (stats) stats.nodesVisited++;
      let lo = 0, hi = limit();
      const b = 8 * id;
      for (let k = 0; k < 3; k++) {
        const min = nodes[b + k] - radius, max = nodes[b + 4 + k] + radius;
        if (d[k] === 0) { if (o[k] < min || o[k] > max) hi = -1; }
        else {
          const a = (min - o[k]) / d[k], c = (max - o[k]) / d[k];
          lo = Math.max(lo, Math.min(a, c)); hi = Math.min(hi, Math.max(a, c));
        }
      }
      if (lo > hi) continue;
      const count = words[b + 7], first = words[b + 3];
      if (count) for (let i = 0; i < count; i++) {
        if (stats) stats.trianglesTested++;
        test(first + i);
      } else { stack[top++] = first + 1; stack[top++] = first; }
    }
  }
}
