// Heightfields on the CPU (docs/WORLD_COLLIDERS_DESIGN.md §2, §6, §7.2; STE-3343 WC-8): the samples checked and
// quantised once, the record's numbers (src/avbd3d/gpu/geometry-buffer.ts packs them), the active edges the GPU
// computes on the fly (wgsl-heightfield.ts) written again here in f64, and the triangle mesh a query snapshot walks.
//
// Grid. Sample (row i, column j) of the heightfield's own frame is at x = (j / (columns - 1) - 1/2) · size[0],
// z = (i / (rows - 1) - 1/2) · size[1], y = heights[i · columns + j]: the frame's origin is the grid's centre at
// height 0, up is +y. Cell (i, j) (0 <= i < rows - 1, 0 <= j < columns - 1) has corners v00 = (i, j),
// v01 = (i, j + 1), v10 = (i + 1, j), v11 = (i + 1, j + 1) and two triangles on the fixed diagonal v00-v11,
// both facing +y (counter-clockwise seen from above):
//   triangle 2c     (v00, v11, v01)   edges: diagonal, the column-(j + 1) side, the row-i side
//   triangle 2c + 1 (v00, v10, v11)   edges: the column-j side, the row-(i + 1) side, diagonal
// with c = i · (columns - 1) + j. A hole cell has neither. Triangle ids fit the 21 bits of a contact key
// (at most 1024² cells).
//
// Local frame. As a mesh, the body sits at its box's centre: (0, yc, 0) in the heightfield's frame, yc the middle
// of the height range, so local y = height - yc. Heights are stored as u16 quanta (y = offset + scale · q, f32
// offset and scale) or as f32; `local` holds the f32 numbers the GPU computes from them, which every CPU user
// (oracles, the snapshot's mesh) shares.
//
// Active edges (as the mesh cook, mesh-cook.ts): an edge is active if it has one triangle (the grid's border, or
// a hole's side) or if its two triangles meet at a convex angle above HEIGHTFIELD_EDGE_ANGLE; a vertex is active
// if any edge at it is. The angle is the cook's: the signed angle from n1 to n2 about the edge's direction.

import { MAX_MESH_TRIANGLES, TRI_ACTIVE_EDGE_0, TRI_ACTIVE_VERTEX_0, outwardDown, outwardUp, type CookedMesh } from './mesh-cook.ts';

/** The most samples along a side (decision 6: 1024² cells, two triangles each, in 21 bits). */
export const MAX_HEIGHTFIELD_SAMPLES = 1025;
/** Degrees: a convex crease sharper than this is an active edge (the mesh cook's default, §1.4). */
export const HEIGHTFIELD_EDGE_ANGLE = 5;
/** u16 quanta coarser than this (metres) make a heightfield without a `precision` store f32 instead (§7.2). */
export const HEIGHTFIELD_U16_QUANTUM = 1e-3;

export interface HeightfieldInput {
  /** rows · columns heights, row-major (row i along z, column j along x). */
  heights: ArrayLike<number>;
  rows: number;
  columns: number;
  /** [x, z] extent in metres. */
  size: readonly [number, number];
  /** One per cell ((rows - 1) · (columns - 1), row-major): nonzero is a hole. */
  holes?: ArrayLike<number>;
  /** u16 quanta (default, when they are 1 mm or finer) or f32. */
  precision?: 'u16' | 'f32';
}

export interface Heightfield {
  readonly rows: number;
  readonly columns: number;
  readonly size: readonly [number, number];
  readonly precision: 'u16' | 'f32';
  /** True when `precision` was not given and the height range quantised worse than 1 mm in u16 (the caller warns). */
  readonly promoted: boolean;
  /** u16: the quanta (one per sample); f32: null. */
  readonly quanta: Uint16Array | null;
  /** u16: local y = heightOffset + heightScale · q (both f32). f32: 0 and 0. */
  readonly heightOffset: number;
  readonly heightScale: number;
  /** Local y of every sample, as the GPU has it (f32 values). */
  readonly local: Float32Array;
  /** Local x of column j and z of row i (f32: lo + j · cell, as the GPU computes them). */
  readonly xs: Float32Array;
  readonly zs: Float32Array;
  /** f32 grid start (local) and cell sizes. */
  readonly lo: readonly [number, number];
  readonly cell: readonly [number, number];
  /** One per cell, 1 for a hole; null without holes. */
  readonly holes: Uint8Array | null;
  /** The body's centre in the heightfield's own frame: (0, yc, 0). */
  readonly center: readonly [number, number, number];
  /** Local box (f32 bounds of the samples). */
  readonly boxMin: readonly [number, number, number];
  readonly boxMax: readonly [number, number, number];
  /** Cells that are not holes, and their triangles. */
  readonly solidCells: number;
  readonly triangles: number;
}

/** Check, quantise and place a heightfield (see the file header). Throws RangeError on bad input, its message starting with `what`. */
export function prepareHeightfield(input: HeightfieldInput, what = 'prepareHeightfield'): Heightfield {
  const fail = (message: string): never => {
    throw new RangeError(`${what}: ${message}`);
  };
  const { rows, columns, size, precision } = input;
  for (const [name, n] of [['rows', rows], ['columns', columns]] as const) {
    if (!Number.isInteger(n) || n < 2 || n > MAX_HEIGHTFIELD_SAMPLES) fail(`${name} must be an integer from 2 to ${MAX_HEIGHTFIELD_SAMPLES} (got ${n})`);
  }
  if (!Array.isArray(size) && !ArrayBuffer.isView(size)) fail('size must be [x, z] in metres');
  if (size.length !== 2 || !size.every((s) => typeof s === 'number' && Number.isFinite(s) && Math.fround(s) > 0)) fail('size must be [x, z], finite and positive');
  if (precision !== undefined && precision !== 'u16' && precision !== 'f32') fail(`precision must be 'u16' or 'f32'`);
  const heights = input.heights;
  const S = rows * columns;
  if (!heights || typeof heights.length !== 'number' || heights.length !== S) fail(`heights must hold rows × columns = ${S} values (got ${heights?.length})`);
  let min = Infinity, max = -Infinity;
  for (let s = 0; s < S; s++) {
    const h = heights[s];
    if (typeof h !== 'number' || !Number.isFinite(h) || !Number.isFinite(Math.fround(h))) fail(`height ${s} (${h}) is not finite`);
    if (h < min) min = h;
    if (h > max) max = h;
  }
  const cells = (rows - 1) * (columns - 1);
  let holes: Uint8Array | null = null;
  let solidCells = cells;
  if (input.holes !== undefined) {
    if (!input.holes || typeof input.holes.length !== 'number' || input.holes.length !== cells) fail(`holes must hold one value per cell, (rows - 1) × (columns - 1) = ${cells}`);
    holes = new Uint8Array(cells);
    for (let c = 0; c < cells; c++) if (input.holes[c]) { holes[c] = 1; solidCells--; }
    if (solidCells === 0) fail('every cell is a hole');
  }
  const yc = (min + max) / 2;
  const quantum = (max - min) / 65535;
  const promoted = precision === undefined && quantum > HEIGHTFIELD_U16_QUANTUM;
  const kind = precision ?? (promoted ? 'f32' : 'u16');
  const local = new Float32Array(S);
  let quanta: Uint16Array | null = null;
  let heightOffset = 0, heightScale = 0;
  if (kind === 'u16') {
    quanta = new Uint16Array(S);
    heightOffset = Math.fround(min - yc);
    heightScale = Math.fround(quantum);
    for (let s = 0; s < S; s++) {
      const q = quantum > 0 ? Math.round((heights[s] - min) / quantum) : 0;
      quanta[s] = q;
      local[s] = Math.fround(heightOffset + Math.fround(heightScale * q));
    }
  } else {
    for (let s = 0; s < S; s++) local[s] = heights[s] - yc;
  }
  const lo = [Math.fround(-size[0] / 2), Math.fround(-size[1] / 2)] as const;
  const cell = [Math.fround(size[0] / (columns - 1)), Math.fround(size[1] / (rows - 1))] as const;
  const xs = new Float32Array(columns);
  const zs = new Float32Array(rows);
  for (let j = 0; j < columns; j++) xs[j] = lo[0] + Math.fround(j * cell[0]);
  for (let i = 0; i < rows; i++) zs[i] = lo[1] + Math.fround(i * cell[1]);
  let y0 = Infinity, y1 = -Infinity;
  for (let s = 0; s < S; s++) {
    if (local[s] < y0) y0 = local[s];
    if (local[s] > y1) y1 = local[s];
  }
  return {
    rows, columns, size: [size[0], size[1]], precision: kind, promoted, quanta, heightOffset, heightScale, local, xs, zs, lo, cell, holes,
    center: [0, yc, 0],
    boxMin: [Math.min(xs[0], xs[columns - 1]), y0, Math.min(zs[0], zs[rows - 1])],
    boxMax: [Math.max(xs[0], xs[columns - 1]), y1, Math.max(zs[0], zs[rows - 1])],
    solidCells, triangles: 2 * solidCells,
  };
}

/** Whether cell (i, j) exists and is not a hole. */
export function heightfieldSolid(hf: Heightfield, i: number, j: number): boolean {
  if (i < 0 || j < 0 || i >= hf.rows - 1 || j >= hf.columns - 1) return false;
  return !hf.holes || hf.holes[i * (hf.columns - 1) + j] === 0;
}

/** Sample (i, j), local, into out[o..o + 3]. */
export function heightfieldPoint(hf: Heightfield, i: number, j: number, out: Float64Array | number[], o = 0): void {
  out[o] = hf.xs[j];
  out[o + 1] = hf.local[i * hf.columns + j];
  out[o + 2] = hf.zs[i];
}

/** The grid samples (row, column) of triangle t's corners, in its winding order (see the file header). */
export function heightfieldCorners(hf: Heightfield, t: number): [number, number][] {
  const c = t >> 1;
  const i = Math.floor(c / (hf.columns - 1));
  const j = c - i * (hf.columns - 1);
  return t & 1 ? [[i, j], [i + 1, j], [i + 1, j + 1]] : [[i, j], [i + 1, j + 1], [i, j + 1]];
}

const P = new Float64Array(12);

/**
 * The grid edge from sample (i, j) along `dir` (0: to (i, j + 1), 1: to (i + 1, j), 2: to (i + 1, j + 1)):
 * 0 if no triangle has it, 2 if active, 1 if not. thr in radians.
 */
export function heightfieldEdge(hf: Heightfield, i: number, j: number, dir: 0 | 1 | 2, thr = (HEIGHTFIELD_EDGE_ANGLE * Math.PI) / 180): 0 | 1 | 2 {
  // The two triangles on it: (P, Q, X) runs P to Q, (Q, P, Y) runs back
  let qi: number, qj: number, xi: number, xj: number, yi: number, yj: number, one: boolean, two: boolean;
  if (dir === 0) {
    qi = i; qj = j + 1; xi = i - 1; xj = j; yi = i + 1; yj = j + 1;
    one = heightfieldSolid(hf, i - 1, j); two = heightfieldSolid(hf, i, j);
  } else if (dir === 1) {
    qi = i + 1; qj = j; xi = i + 1; xj = j + 1; yi = i; yj = j - 1;
    one = heightfieldSolid(hf, i, j); two = heightfieldSolid(hf, i, j - 1);
  } else {
    qi = i + 1; qj = j + 1; xi = i; xj = j + 1; yi = i + 1; yj = j;
    one = two = heightfieldSolid(hf, i, j);
  }
  if (!one && !two) return 0;
  if (!one || !two) return 2;
  heightfieldPoint(hf, i, j, P, 0);
  heightfieldPoint(hf, qi, qj, P, 3);
  heightfieldPoint(hf, xi, xj, P, 6);
  heightfieldPoint(hf, yi, yj, P, 9);
  const ex = P[3] - P[0], ey = P[4] - P[1], ez = P[5] - P[2];
  // n1 = (Q - P) × (X - P), n2 = (P - Q) × (Y - Q)
  const ax = P[6] - P[0], ay = P[7] - P[1], az = P[8] - P[2];
  let n1x = ey * az - ez * ay, n1y = ez * ax - ex * az, n1z = ex * ay - ey * ax;
  const bx = P[9] - P[3], by = P[10] - P[4], bz = P[11] - P[5];
  let n2x = -ey * bz + ez * by, n2y = -ez * bx + ex * bz, n2z = -ex * by + ey * bx;
  const l1 = Math.hypot(n1x, n1y, n1z), l2 = Math.hypot(n2x, n2y, n2z);
  if (!(l1 > 0 && l2 > 0)) return 2;
  n1x /= l1; n1y /= l1; n1z /= l1;
  n2x /= l2; n2y /= l2; n2z /= l2;
  const sin = ((n1y * n2z - n1z * n2y) * ex + (n1z * n2x - n1x * n2z) * ey + (n1x * n2y - n1y * n2x) * ez) / Math.hypot(ex, ey, ez);
  return Math.atan2(sin, n1x * n2x + n1y * n2y + n1z * n2z) > thr ? 2 : 1;
}

/** Whether a sample has an active edge. */
export function heightfieldVertexActive(hf: Heightfield, i: number, j: number): boolean {
  return heightfieldEdge(hf, i, j, 0) === 2 || heightfieldEdge(hf, i, j - 1, 0) === 2 || heightfieldEdge(hf, i, j, 1) === 2
    || heightfieldEdge(hf, i - 1, j, 1) === 2 || heightfieldEdge(hf, i, j, 2) === 2 || heightfieldEdge(hf, i - 1, j - 1, 2) === 2;
}

/** Triangle t's flags as a cooked mesh's (mesh-cook.ts TRI_*): active edges (corner k to k + 1) and vertices. */
export function heightfieldTriangleFlags(hf: Heightfield, t: number): number {
  const c = heightfieldCorners(hf, t);
  const [i, j] = c[0];
  const edges = t & 1
    ? [heightfieldEdge(hf, i, j, 1), heightfieldEdge(hf, i + 1, j, 0), heightfieldEdge(hf, i, j, 2)]
    : [heightfieldEdge(hf, i, j, 2), heightfieldEdge(hf, i, j + 1, 1), heightfieldEdge(hf, i, j, 0)];
  let flags = 0;
  for (let k = 0; k < 3; k++) {
    if (edges[k] === 2) flags |= TRI_ACTIVE_EDGE_0 << k;
    if (heightfieldVertexActive(hf, c[k][0], c[k][1])) flags |= TRI_ACTIVE_VERTEX_0 << k;
  }
  return flags;
}

/**
 * The heightfield as a cooked triangle mesh, for the query snapshot's mesh kernel (§6): every sample a vertex,
 * every solid cell's two triangles (sourceTriangle: the heightfield's triangle id, so `subshape` is it) with
 * their flags, and a BVH over them with leaves of 4, built without sorting: the triangles are listed by halving
 * the cell rectangle along its longer side, so each run of the list covers a compact block of cells. Its frame
 * is the body's (`center` = (0, yc, 0)). About 80 bytes a cell; made once per heightfield, when asked.
 */
export function heightfieldQueryMesh(hf: Heightfield): CookedMesh {
  const { rows, columns } = hf;
  const T = hf.triangles;
  if (T > MAX_MESH_TRIANGLES) throw new RangeError(`heightfieldQueryMesh: ${T} triangles are past the ${MAX_MESH_TRIANGLES} a mesh holds`);
  const V = rows * columns;
  const vertices = new Float32Array(4 * V);
  for (let i = 0; i < rows; i++) for (let j = 0; j < columns; j++) {
    const v = 4 * (i * columns + j);
    vertices[v] = hf.xs[j]; vertices[v + 1] = hf.local[i * columns + j]; vertices[v + 2] = hf.zs[i];
  }
  // Every edge's state once (three per sample), then the vertices', then each triangle's flags from them
  const edge = new Uint8Array(3 * V);
  for (let i = 0; i < rows; i++) for (let j = 0; j < columns; j++) for (let d = 0; d < 3; d++) edge[3 * (i * columns + j) + d] = heightfieldEdge(hf, i, j, d as 0 | 1 | 2);
  const at = (i: number, j: number, d: number) => (i < 0 || j < 0 || i >= rows || j >= columns ? 0 : edge[3 * (i * columns + j) + d]);
  const vertexActive = new Uint8Array(V);
  for (let i = 0; i < rows; i++) for (let j = 0; j < columns; j++) {
    vertexActive[i * columns + j] = +(at(i, j, 0) === 2 || at(i, j - 1, 0) === 2 || at(i, j, 1) === 2 || at(i - 1, j, 1) === 2 || at(i, j, 2) === 2 || at(i - 1, j - 1, 2) === 2);
  }
  const triangles = new Uint32Array(4 * T);
  const sourceTriangle = new Uint32Array(T);
  let n = 0;
  const emit = (i: number, j: number) => {
    if (!heightfieldSolid(hf, i, j)) return;
    const c = i * (columns - 1) + j;
    for (const half of [0, 1]) {
      const corners: [number, number][] = half ? [[i, j], [i + 1, j], [i + 1, j + 1]] : [[i, j], [i + 1, j + 1], [i, j + 1]];
      const edges = half ? [at(i, j, 1), at(i + 1, j, 0), at(i, j, 2)] : [at(i, j, 2), at(i, j + 1, 1), at(i, j, 0)];
      let flags = 0;
      for (let k = 0; k < 3; k++) {
        const [a, b] = corners[k];
        triangles[4 * n + k] = a * columns + b;
        if (edges[k] === 2) flags |= TRI_ACTIVE_EDGE_0 << k;
        if (vertexActive[a * columns + b]) flags |= TRI_ACTIVE_VERTEX_0 << k;
      }
      triangles[4 * n + 3] = flags;
      sourceTriangle[n++] = 2 * c + half;
    }
  };
  const walk = (i0: number, i1: number, j0: number, j1: number) => {
    if (i1 - i0 <= 1 && j1 - j0 <= 1) {
      if (i1 > i0 && j1 > j0) emit(i0, j0);
      return;
    }
    if (i1 - i0 >= j1 - j0) {
      const m = (i0 + i1) >> 1;
      walk(i0, m, j0, j1);
      walk(m, i1, j0, j1);
    } else {
      const m = (j0 + j1) >> 1;
      walk(i0, i1, j0, m);
      walk(i0, i1, m, j1);
    }
  };
  walk(0, rows - 1, 0, columns - 1);

  // The BVH over the list as it is: split at a multiple of the leaf size near the middle, as the cook does
  const leafSize = 4;
  const leaves = Math.ceil(T / leafSize);
  const nodeCount = 2 * leaves - 1;
  const buffer = new ArrayBuffer(32 * nodeCount);
  const nodes = new Float32Array(buffer);
  const nodeWords = new Uint32Array(buffer);
  let next = 1;
  let depth = 0;
  const build = (node: number, start: number, end: number, level: number) => {
    if (level > depth) depth = level;
    const o = 8 * node;
    let x0 = Infinity, y0 = Infinity, z0 = Infinity, x1 = -Infinity, y1 = -Infinity, z1 = -Infinity;
    if (end - start <= leafSize) {
      for (let t = start; t < end; t++) for (let k = 0; k < 3; k++) {
        const v = 4 * triangles[4 * t + k];
        x0 = Math.min(x0, vertices[v]); y0 = Math.min(y0, vertices[v + 1]); z0 = Math.min(z0, vertices[v + 2]);
        x1 = Math.max(x1, vertices[v]); y1 = Math.max(y1, vertices[v + 1]); z1 = Math.max(z1, vertices[v + 2]);
      }
      nodeWords[o + 3] = start;
      nodeWords[o + 7] = end - start;
    } else {
      const k = start + Math.ceil(Math.ceil((end - start) / leafSize) / 2) * leafSize;
      const left = next;
      next += 2;
      build(left, start, k, level + 1);
      build(left + 1, k, end, level + 1);
      const l = 8 * left, r = l + 8;
      x0 = Math.min(nodes[l], nodes[r]); y0 = Math.min(nodes[l + 1], nodes[r + 1]); z0 = Math.min(nodes[l + 2], nodes[r + 2]);
      x1 = Math.max(nodes[l + 4], nodes[r + 4]); y1 = Math.max(nodes[l + 5], nodes[r + 5]); z1 = Math.max(nodes[l + 6], nodes[r + 6]);
      nodeWords[o + 3] = left;
      nodeWords[o + 7] = 0;
    }
    nodes[o] = outwardDown(x0); nodes[o + 1] = outwardDown(y0); nodes[o + 2] = outwardDown(z0);
    nodes[o + 4] = outwardUp(x1); nodes[o + 5] = outwardUp(y1); nodes[o + 6] = outwardUp(z1);
  };
  build(0, 0, T, 0);
  let activeEdges = 0, boundaryEdges = 0, edges = 0, activeVertices = 0;
  for (let e = 0; e < 3 * V; e++) {
    if (edge[e] === 0) continue;
    edges++;
    if (edge[e] === 2) activeEdges++;
  }
  for (let i = 0; i < rows; i++) for (let j = 0; j < columns; j++) for (let d = 0; d < 3; d++) {
    if (edge[3 * (i * columns + j) + d] !== 2) continue;
    // A boundary edge has one triangle: the other side is outside or a hole
    const sides = d === 0 ? [heightfieldSolid(hf, i - 1, j), heightfieldSolid(hf, i, j)] : d === 1 ? [heightfieldSolid(hf, i, j), heightfieldSolid(hf, i, j - 1)] : [true, true];
    if (sides[0] !== sides[1]) boundaryEdges++;
  }
  for (let v = 0; v < V; v++) activeVertices += vertexActive[v];
  return {
    triangleCount: T, vertexCount: V, nodeCount, center: [hf.center[0], hf.center[1], hf.center[2]], leafSize, doubleSided: false,
    boxMin: [nodes[0], nodes[1], nodes[2]], boxMax: [nodes[4], nodes[5], nodes[6]],
    vertices, triangles, nodes, nodeWords, sourceTriangle,
    report: {
      inputTriangles: 2 * (rows - 1) * (columns - 1), triangles: T, welded: 0, degenerate: 0, duplicate: 0,
      edges, boundaryEdges, nonManifoldEdges: 0, inconsistentEdges: 0, activeEdges, activeVertices,
      vertices: V, nodes: nodeCount, leaves, depth,
    },
  };
}

/**
 * The heightfield's triangles as plain arrays in its own frame (x, y, z per sample as the GPU has them, plus
 * yc; three indices per solid triangle in id order): the same surface for `addStaticMesh` or a cook.
 */
export function heightfieldTriangles(hf: Heightfield): { positions: Float64Array; indices: Uint32Array; ids: Uint32Array } {
  const { rows, columns } = hf;
  const positions = new Float64Array(3 * rows * columns);
  for (let i = 0; i < rows; i++) for (let j = 0; j < columns; j++) {
    const s = i * columns + j;
    positions[3 * s] = hf.xs[j]; positions[3 * s + 1] = hf.local[s] + hf.center[1]; positions[3 * s + 2] = hf.zs[i];
  }
  const indices = new Uint32Array(3 * hf.triangles);
  const ids = new Uint32Array(hf.triangles);
  let n = 0;
  for (let t = 0; t < 2 * (rows - 1) * (columns - 1); t++) {
    const [[ai, aj]] = heightfieldCorners(hf, t);
    if (!heightfieldSolid(hf, ai, aj)) continue;
    heightfieldCorners(hf, t).forEach(([i, j], k) => { indices[3 * n + k] = i * columns + j; });
    ids[n++] = t;
  }
  return { positions, indices, ids };
}
