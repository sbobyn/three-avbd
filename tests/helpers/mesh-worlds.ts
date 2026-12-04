// Generated triangle meshes for the mesh query tests (no assets: everything is made in code), and the
// handles and poses a query snapshot is built from for a cooked mesh at a pose.

import type { Body } from '../../src/lib/world.ts';
import { cookedMeshPose } from '../../src/queries/snapshot/mesh.ts';
import type { CookedMesh } from '../../src/queries/mesh-cook.ts';

export interface RawMesh { positions: Float64Array; indices: Uint32Array }

/** A grid of 2 · n · n triangles in the x-z plane of half width `half`, faces up (+y); heights from `height(x, z)`. */
export function gridMesh(n: number, half: number, height: (x: number, z: number) => number = () => 0): RawMesh {
  const positions = new Float64Array(3 * (n + 1) * (n + 1));
  for (let i = 0; i <= n; i++) {
    for (let j = 0; j <= n; j++) {
      const x = -half + (2 * half * i) / n;
      const z = -half + (2 * half * j) / n;
      positions.set([x, height(x, z), z], 3 * (i * (n + 1) + j));
    }
  }
  const indices: number[] = [];
  const at = (i: number, j: number) => i * (n + 1) + j;
  for (let i = 0; i < n; i++) {
    for (let j = 0; j < n; j++) {
      // Both triangles run so that (b - a) x (c - a) points +y
      if ((i + j) % 2 === 0) indices.push(at(i, j), at(i, j + 1), at(i + 1, j), at(i + 1, j), at(i, j + 1), at(i + 1, j + 1));
      else indices.push(at(i, j), at(i, j + 1), at(i + 1, j + 1), at(i, j), at(i + 1, j + 1), at(i + 1, j));
    }
  }
  return { positions, indices: Uint32Array.from(indices) };
}

/** Hills and ridges: height up to about 1.5 m over 1 m cells. */
export function terrainMesh(n = 24, half = 12): RawMesh {
  return gridMesh(n, half, (x, z) => 0.9 * Math.sin(0.7 * x) * Math.cos(0.55 * z) + 0.5 * Math.sin(1.9 * x + 0.4 * z) + 0.2 * Math.cos(3.1 * z));
}

/** The surface of a box of half extents `half`, each face cut into div x div quads; the faces look outward, or inward (a room). */
export function boxSurface(half: [number, number, number], div: number, inward: boolean): RawMesh {
  const positions: number[] = [];
  const indices: number[] = [];
  const index = new Map<string, number>();
  const vertex = (p: number[]): number => {
    const key = p.map((v) => v.toFixed(9)).join(',');
    let id = index.get(key);
    if (id === undefined) {
      id = positions.length / 3;
      positions.push(...p);
      index.set(key, id);
    }
    return id;
  };
  for (let axis = 0; axis < 3; axis++) {
    for (const sign of [-1, 1]) {
      const u = (axis + 1) % 3;
      const v = (axis + 2) % 3;
      const point = (a: number, b: number) => {
        const p = [0, 0, 0];
        p[axis] = sign * half[axis];
        p[u] = -half[u] + (2 * half[u] * a) / div;
        p[v] = -half[v] + (2 * half[v] * b) / div;
        return vertex(p);
      };
      for (let a = 0; a < div; a++) {
        for (let b = 0; b < div; b++) {
          const p00 = point(a, b), p10 = point(a + 1, b), p01 = point(a, b + 1), p11 = point(a + 1, b + 1);
          // u x v = +axis for the cyclic order; (p10 - p00) x (p01 - p00) = +axis * (sign flip): outward when sign * that > 0
          const out = sign > 0;
          const tri = (x: number, y: number, z: number) => (out !== inward ? indices.push(x, y, z) : indices.push(x, z, y));
          tri(p00, p10, p11);
          tri(p00, p11, p01);
        }
      }
    }
  }
  return { positions: Float64Array.from(positions), indices: Uint32Array.from(indices) };
}

/** A rough sphere: an icosphere with `levels` subdivisions, each vertex pushed in or out by a smooth function of its direction (outward faces). */
export function roughSphere(radius: number, levels: number, roughness = 0.12): RawMesh {
  const t = (1 + Math.sqrt(5)) / 2;
  let verts: number[][] = [[-1, t, 0], [1, t, 0], [-1, -t, 0], [1, -t, 0], [0, -1, t], [0, 1, t], [0, -1, -t], [0, 1, -t], [t, 0, -1], [t, 0, 1], [-t, 0, -1], [-t, 0, 1]];
  let faces: number[][] = [[0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11], [1, 5, 9], [5, 11, 4], [11, 10, 2], [10, 7, 6], [7, 1, 8], [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9], [4, 9, 5], [2, 4, 11], [6, 2, 10], [8, 6, 7], [9, 8, 1]];
  const norm = (p: number[]) => {
    const l = Math.hypot(p[0], p[1], p[2]);
    return [p[0] / l, p[1] / l, p[2] / l];
  };
  verts = verts.map(norm);
  for (let level = 0; level < levels; level++) {
    const cache = new Map<string, number>();
    const mid = (a: number, b: number) => {
      const key = a < b ? `${a},${b}` : `${b},${a}`;
      let id = cache.get(key);
      if (id === undefined) {
        id = verts.length;
        verts.push(norm([(verts[a][0] + verts[b][0]) / 2, (verts[a][1] + verts[b][1]) / 2, (verts[a][2] + verts[b][2]) / 2]));
        cache.set(key, id);
      }
      return id;
    };
    const next: number[][] = [];
    for (const [a, b, c] of faces) {
      const ab = mid(a, b), bc = mid(b, c), ca = mid(c, a);
      next.push([a, ab, ca], [b, bc, ab], [c, ca, bc], [ab, bc, ca]);
    }
    faces = next;
  }
  const positions = new Float64Array(3 * verts.length);
  verts.forEach((p, i) => {
    const bump = 1 + roughness * (0.6 * Math.sin(5 * p[0] + 2 * p[1]) + 0.4 * Math.cos(4 * p[2] - 3 * p[0]));
    positions.set([p[0] * radius * bump, p[1] * radius * bump, p[2] * radius * bump], 3 * i);
  });
  return { positions, indices: Uint32Array.from(faces.flat()) };
}

/** A mesh body's handle, as `addStaticMesh` is to record it: shape 'mesh' and its cooked mesh. */
export function meshHandle(id: number, mesh: CookedMesh, group: number, world: unknown): Body {
  return { id, shape: 'mesh', size: [mesh.boxMax[0] - mesh.boxMin[0], mesh.boxMax[1] - mesh.boxMin[1], mesh.boxMax[2] - mesh.boxMin[2]], hull: null, mesh, group, alive: true, world } as unknown as Body;
}

/** The pose a snapshot is given for a mesh whose geometry origin is at `position`, turned by `rotation`. */
export { cookedMeshPose };
