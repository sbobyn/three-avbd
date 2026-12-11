// NeDO-Web-Sim's procedural meshes, ported so that this library can run the same scenes for a benchmark (STE-3774).
//
// Ported from NeDO-Web-Sim (https://github.com/scottstts/NeDO-Web-Sim), src/core/mesh/primitives.ts at tag v0.3.0,
// commit 444eb5381fad94e91637a2be6efe8b451920290c: createClothGrid, createTetBox and createTetSphere.
// Copyright the NeDO-Web-Sim contributors. Licensed under the Apache License, Version 2.0
// (http://www.apache.org/licenses/LICENSE-2.0; the text and their NOTICE are in THIRD_PARTY_NOTICES.md). Changes made
// here: renamed (clothGrid, tetBox, tetSphere), options required instead of defaulted, the cloth grid's UVs and 'xy'
// orientation dropped (no benchmark scene uses them), and two helpers added (clothMasses, tetMasses) that compute
// masses as their World does (src/core/World.ts and src/core/mesh/topology.ts at the same commit). The arithmetic of
// the three generators is theirs, step for step, so positions and indices are the same to the bit: Float32 positions,
// orientation tests in double on the Float32 values. Their code was read, not run: tests/nedo-web-sim-meshes.test.ts
// pins the counts of their benchmark scenes and a hash of this port's output.
//
// No three-avbd code is needed: these are plain arrays. The scenes are nedo-web-sim-*-scene.ts.

export type Vec3 = readonly [number, number, number];

export interface ClothGrid {
  /** x, y, z per vertex (m), vertex j·(segmentsX + 1) + i at column i, row j. */
  readonly positions: Float32Array;
  /** Three vertex indices per triangle. */
  readonly triangles: Uint32Array;
  readonly vertexCount: number;
  readonly triangleCount: number;
}

export interface TetMesh {
  readonly positions: Float32Array;
  /** Four vertex indices per tet, each positively oriented. */
  readonly tetrahedra: Uint32Array;
  readonly vertexCount: number;
  readonly tetCount: number;
}

/**
 * Their createClothGrid in its 'xz' orientation: (segmentsX + 1) × (segmentsY + 1) vertices in a horizontal plane at
 * center[1], turned by rotationY about y. Cell (i, j) is split along alternating diagonals: (i + j) even gives
 * (a, c, d), (a, d, b); odd gives (a, c, b), (b, c, d), with a = j·nx + i, b = a + 1, c = a + nx, d = c + 1.
 */
export function clothGrid(options: { width: number; height: number; segmentsX: number; segmentsY: number; center: Vec3; rotationY?: number }): ClothGrid {
  const { width, height } = options;
  const segX = Math.max(1, Math.floor(options.segmentsX));
  const segY = Math.max(1, Math.floor(options.segmentsY));
  const [cx, cy, cz] = options.center;
  const rotY = options.rotationY ?? 0;
  const cosY = Math.cos(rotY);
  const sinY = Math.sin(rotY);
  const nx = segX + 1;
  const ny = segY + 1;
  const vertexCount = nx * ny;
  const positions = new Float32Array(vertexCount * 3);
  for (let j = 0; j < ny; j++) {
    const v = j / segY;
    for (let i = 0; i < nx; i++) {
      const u = i / segX;
      const idx = j * nx + i;
      const lx = (u - 0.5) * width;
      const ly = 0;
      const lz = (v - 0.5) * height;
      const rx = lx * cosY + lz * sinY;
      const rz = -lx * sinY + lz * cosY;
      positions[idx * 3] = cx + rx;
      positions[idx * 3 + 1] = cy + ly;
      positions[idx * 3 + 2] = cz + rz;
    }
  }
  const triangleCount = segX * segY * 2;
  const triangles = new Uint32Array(triangleCount * 3);
  let t = 0;
  for (let j = 0; j < segY; j++) {
    for (let i = 0; i < segX; i++) {
      const a = j * nx + i;
      const b = a + 1;
      const c = a + nx;
      const d = c + 1;
      if ((i + j) % 2 === 0) {
        triangles[t++] = a; triangles[t++] = c; triangles[t++] = d;
        triangles[t++] = a; triangles[t++] = d; triangles[t++] = b;
      } else {
        triangles[t++] = a; triangles[t++] = c; triangles[t++] = b;
        triangles[t++] = b; triangles[t++] = c; triangles[t++] = d;
      }
    }
  }
  return { positions, triangles, vertexCount, triangleCount };
}

/** 6 × the signed volume of tet (p0, p1, p2, p3), in double on Float32 positions, as theirs. */
function det6(p: Float32Array, p0: number, p1: number, p2: number, p3: number): number {
  const e1x = p[p1 * 3] - p[p0 * 3], e1y = p[p1 * 3 + 1] - p[p0 * 3 + 1], e1z = p[p1 * 3 + 2] - p[p0 * 3 + 2];
  const e2x = p[p2 * 3] - p[p0 * 3], e2y = p[p2 * 3 + 1] - p[p0 * 3 + 1], e2z = p[p2 * 3 + 2] - p[p0 * 3 + 2];
  const e3x = p[p3 * 3] - p[p0 * 3], e3y = p[p3 * 3 + 1] - p[p0 * 3 + 1], e3z = p[p3 * 3 + 2] - p[p0 * 3 + 2];
  return e1x * (e2y * e3z - e2z * e3y) + e1y * (e2z * e3x - e2x * e3z) + e1z * (e2x * e3y - e2y * e3x);
}

/** The six Kuhn orders: each walks a cell from its low corner to its high one, one axis at a time. */
const ORDERS = [[0, 1, 2], [0, 2, 1], [1, 0, 2], [1, 2, 0], [2, 0, 1], [2, 1, 0]] as const;

/**
 * Their createTetBox: a box of size[0] × size[1] × size[2] about `center`, cells[0] × cells[1] × cells[2] cells, each
 * split into the 6 Kuhn tets (all sharing the cell's main diagonal). Vertex (ix·vy + iy)·vz + iz; a tet with negative
 * volume has its vertices 1 and 2 swapped.
 */
export function tetBox(options: { size: Vec3; cells: Vec3; center: Vec3 }): TetMesh {
  const [sx, sy, sz] = options.size;
  const [nx, ny, nz] = options.cells;
  const [cx, cy, cz] = options.center;
  const vx = nx + 1, vy = ny + 1, vz = nz + 1;
  const vertexCount = vx * vy * vz;
  const positions = new Float32Array(vertexCount * 3);
  const vid = (ix: number, iy: number, iz: number) => (ix * vy + iy) * vz + iz;
  for (let ix = 0; ix < vx; ix++) {
    const px = cx + (ix / nx - 0.5) * sx;
    for (let iy = 0; iy < vy; iy++) {
      const py = cy + (iy / ny - 0.5) * sy;
      for (let iz = 0; iz < vz; iz++) {
        const pz = cz + (iz / nz - 0.5) * sz;
        const id = vid(ix, iy, iz);
        positions[id * 3] = px;
        positions[id * 3 + 1] = py;
        positions[id * 3 + 2] = pz;
      }
    }
  }
  const tetCount = nx * ny * nz * 6;
  const tetrahedra = new Uint32Array(tetCount * 4);
  let out = 0;
  for (let ix = 0; ix < nx; ix++) {
    for (let iy = 0; iy < ny; iy++) {
      for (let iz = 0; iz < nz; iz++) {
        for (const order of ORDERS) {
          const c = [ix, iy, iz];
          const p0 = vid(c[0], c[1], c[2]);
          c[order[0]]++;
          const p1 = vid(c[0], c[1], c[2]);
          c[order[1]]++;
          const p2 = vid(c[0], c[1], c[2]);
          c[order[2]]++;
          const p3 = vid(c[0], c[1], c[2]);
          if (det6(positions, p0, p1, p2, p3) >= 0) {
            tetrahedra[out++] = p0; tetrahedra[out++] = p1; tetrahedra[out++] = p2; tetrahedra[out++] = p3;
          } else {
            tetrahedra[out++] = p0; tetrahedra[out++] = p2; tetrahedra[out++] = p1; tetrahedra[out++] = p3;
          }
        }
      }
    }
  }
  return { positions, tetrahedra, vertexCount, tetCount };
}

/**
 * Their createTetSphere: a tetBox of size 2 and resolution³ cells about the origin, mapped onto the unit ball by
 * Nowell's cube-to-ball map, x' = x·√(1 − y²/2 − z²/2 + y²z²/3) (and cyclically), scaled by `radius` and moved to
 * `center`; tets turned negative by the map have vertices 1 and 2 swapped. (resolution + 1)³ vertices, 6·resolution³
 * tets.
 */
export function tetSphere(options: { radius: number; resolution: number; center: Vec3 }): TetMesh {
  const { radius } = options;
  const res = Math.max(2, Math.floor(options.resolution));
  const [cx, cy, cz] = options.center;
  const box = tetBox({ size: [2, 2, 2], cells: [res, res, res], center: [0, 0, 0] });
  const positions = new Float32Array(box.vertexCount * 3);
  for (let i = 0; i < box.vertexCount; i++) {
    const x = box.positions[i * 3];
    const y = box.positions[i * 3 + 1];
    const z = box.positions[i * 3 + 2];
    const x2 = x * x, y2 = y * y, z2 = z * z;
    const sx = x * Math.sqrt(Math.max(0, 1 - y2 * 0.5 - z2 * 0.5 + (y2 * z2) / 3));
    const sy = y * Math.sqrt(Math.max(0, 1 - z2 * 0.5 - x2 * 0.5 + (z2 * x2) / 3));
    const sz = z * Math.sqrt(Math.max(0, 1 - x2 * 0.5 - y2 * 0.5 + (x2 * y2) / 3));
    positions[i * 3] = cx + sx * radius;
    positions[i * 3 + 1] = cy + sy * radius;
    positions[i * 3 + 2] = cz + sz * radius;
  }
  const tetrahedra = new Uint32Array(box.tetrahedra);
  for (let t = 0; t < box.tetCount; t++) {
    const [p0, p1, p2, p3] = [tetrahedra[t * 4], tetrahedra[t * 4 + 1], tetrahedra[t * 4 + 2], tetrahedra[t * 4 + 3]];
    if (det6(positions, p0, p1, p2, p3) < 0) {
      tetrahedra[t * 4 + 1] = p2;
      tetrahedra[t * 4 + 2] = p1;
    }
  }
  return { positions, tetrahedra, vertexCount: box.vertexCount, tetCount: box.tetCount };
}

/**
 * Per-vertex masses as their World gives a cloth (kg): a third of each incident triangle's area times `density`
 * (kg/m²), the areas in double on the Float32 positions, the masses as Float32 (their buffer). Returned as doubles of
 * those Float32 values.
 */
export function clothMasses(grid: Pick<ClothGrid, 'positions' | 'triangles'>, density: number): Float64Array {
  const p = grid.positions, f = grid.triangles;
  const area = new Float64Array(p.length / 3);
  for (let t = 0; t < f.length; t += 3) {
    const [i0, i1, i2] = [f[t], f[t + 1], f[t + 2]];
    const e1x = p[i1 * 3] - p[i0 * 3], e1y = p[i1 * 3 + 1] - p[i0 * 3 + 1], e1z = p[i1 * 3 + 2] - p[i0 * 3 + 2];
    const e2x = p[i2 * 3] - p[i0 * 3], e2y = p[i2 * 3 + 1] - p[i0 * 3 + 1], e2z = p[i2 * 3 + 2] - p[i0 * 3 + 2];
    const a3 = (0.5 * Math.hypot(e1y * e2z - e1z * e2y, e1z * e2x - e1x * e2z, e1x * e2y - e1y * e2x)) / 3;
    area[i0] += a3; area[i1] += a3; area[i2] += a3;
  }
  return Float64Array.from(Float32Array.from(area, (a) => a * density));
}

/**
 * Per-vertex masses as their World gives a soft body without per-tet density (kg): a quarter of each incident tet's
 * volume times `density` (kg/m³), volumes in double on the Float32 positions, masses as Float32, returned as doubles.
 */
export function tetMasses(mesh: Pick<TetMesh, 'positions' | 'tetrahedra'>, density: number): Float64Array {
  const p = mesh.positions, k = mesh.tetrahedra;
  const volume = new Float64Array(p.length / 3);
  for (let t = 0; t < k.length; t += 4) {
    const v4 = det6(p, k[t], k[t + 1], k[t + 2], k[t + 3]) / 6 / 4;
    for (let c = 0; c < 4; c++) volume[k[t + c]] += v4;
  }
  return Float64Array.from(Float32Array.from(volume, (v) => v * density));
}

/** Their benchmark meshes (tests/browser/benchmark.spec.ts at v0.3.0): the squishy ball, one 3-layer-cloth layer, the 10K cloth. */
export const BENCH_MESHES = {
  /** createTetSphere({ radius: 0.15, resolution: 10, center: [0, 0.35, 0] }): 1,331 vertices, 6,000 tets. */
  ball: { radius: 0.15, resolution: 10, center: [0, 0.35, 0] as Vec3 },
  /** Layer l of 3: createClothGrid({ width 1.1, height 1.1, segments 30 × 30, center [0, 0.5 + 0.008·l, 0] }): 961 vertices, 1,800 triangles each. */
  layer: (l: number) => ({ width: 1.1, height: 1.1, segmentsX: 30, segmentsY: 30, center: [0, 0.5 + l * 0.008, 0] as Vec3 }),
  /** createClothGrid({ width 1.2, height 1.2, segments 100 × 100, center [0, 0.7, 0] }): 10,201 vertices, 20,000 triangles. */
  cloth10k: { width: 1.2, height: 1.2, segmentsX: 100, segmentsY: 100, center: [0, 0.7, 0] as Vec3 },
} as const;
