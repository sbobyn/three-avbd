// cookTriangleMesh (docs/WORLD_COLLIDERS_DESIGN.md §1.1, §1.4, §7.1; STE-3343 WC-2): the CPU side of a
// static triangle mesh, done once at load and never on the GPU. Weld shared positions, drop degenerate and
// duplicate triangles, find each edge's neighbours, flag the active edges and vertices (boundary, non-manifold
// and sharp convex creases only: the rest are "internal" and never take their own contact normal), build a
// BVH and flatten everything into typed arrays laid out as the geometry buffer's records, so the upload is a
// copy. Pure and deterministic: the same input and options give the same bytes.
//
// Frame. Vertices are stored relative to the centre of the welded bounding box (`center`, f64), rounded once
// to f32: the mesh is placed by a body at that centre and its BVH never needs a refit (§1.1). Every test below
// (areas, normals, bounds) uses the f32 vertices as stored, widened to f64, i.e. what the GPU will see.
//
// Records (u32 words, floats bitcast; the node and triangle arrays are exactly the buffer's records):
//   node (2 vec4): min xyz, left child | first triangle;  max xyz, 0 | triangle count
//     inner node: its children are `left` and `left + 1`; leaf: `count` triangles from `first`
//   triangle (1 vec4): i0, i1, i2, flags
//     flags bits 0-2 active edges (01, 12, 20), 3-5 active vertices (i0, i1, i2), 6 double-sided,
//     8-15 material id (reserved, zero)
//   vertex (1 vec4): x, y, z, 0
// Triangles are in BVH leaf order (a leaf is a contiguous run) and vertices in order of first use by them.

/** Triangle flag bits (§1.1). Edge k joins corner k to corner k + 1 (mod 3). */
export const TRI_ACTIVE_EDGE_0 = 1;
export const TRI_ACTIVE_VERTEX_0 = 8;
export const TRI_DOUBLE_SIDED = 64;
/** The most triangles a mesh may have: 21 bits of triangle id in a contact key (§1.6). */
export const MAX_MESH_TRIANGLES = 2 ** 21;

export interface CookInput {
  /** x, y, z per vertex. Any length multiple of 3; every value finite. */
  positions: ArrayLike<number>;
  /** Three vertex indices per triangle; omitted: every three vertices are a triangle. */
  indices?: ArrayLike<number>;
}

export interface CookOptions {
  /** Weld tolerance, relative to the bounding box diagonal of the referenced vertices; 0 welds only equal positions. Default 1e-5. */
  weld?: number;
  /** Degrees: a convex crease sharper than this is active; flatter and concave ones are not. Default 5. */
  edgeAngle?: number;
  /** The most triangles in a BVH leaf, 1 to 64. Default 4 (the GPU's). */
  leafSize?: number;
  /** Set triangle flag bit 6 on every triangle (§1.5). Default false. */
  doubleSided?: boolean;
}

export interface CookReport {
  /** Triangles in, and triangles kept. */
  inputTriangles: number;
  triangles: number;
  /** Input vertices (referenced ones) merged into another within the weld tolerance. */
  welded: number;
  /** Triangles dropped for a repeated corner after welding, or an area of about zero. */
  degenerate: number;
  /** Triangles dropped for repeating an earlier triangle's corners in the same order. */
  duplicate: number;
  /** Distinct undirected edges, and how many have one, or three or more, triangles. */
  edges: number;
  boundaryEdges: number;
  nonManifoldEdges: number;
  /** Edges with two triangles that run the same way (inconsistent winding): kept active. */
  inconsistentEdges: number;
  /** Edges flagged active (boundary, non-manifold, inconsistent and sharp convex), and vertices with an active edge. */
  activeEdges: number;
  activeVertices: number;
  vertices: number;
  nodes: number;
  leaves: number;
  depth: number;
}

export interface CookedMesh {
  readonly triangleCount: number;
  readonly vertexCount: number;
  readonly nodeCount: number;
  /** Mesh-local position of the input frame's point p is `p - center` (f64). */
  readonly center: readonly [number, number, number];
  /** The local box, outward-rounded f32 (the root node's). */
  readonly boxMin: readonly [number, number, number];
  readonly boxMax: readonly [number, number, number];
  readonly leafSize: number;
  readonly doubleSided: boolean;
  /** 4 f32 per vertex: x, y, z, 0. */
  readonly vertices: Float32Array;
  /** 4 u32 per triangle: i0, i1, i2, flags, in leaf order. */
  readonly triangles: Uint32Array;
  /** 8 f32 per node (bounds as above; words 3 and 7 are u32: use `nodeWords` for those). */
  readonly nodes: Float32Array;
  /** The same bytes as `nodes`, as u32: 8 per node. */
  readonly nodeWords: Uint32Array;
  /** The input triangle each cooked triangle came from (host only, never uploaded). */
  readonly sourceTriangle: Uint32Array;
  readonly report: CookReport;
}

const BIG = 2 ** 23; // a half-edge id (< 3 · 2^21) and a vertex id fit below it; packs (target, id) in an f64
const MIN_NORMAL = 1.1754943508222875e-38;
const MAX_F32 = 3.4028234663852886e38;

const f32 = new Float32Array(1);
const u32 = new Uint32Array(f32.buffer);

/** The next f32 below `v` (one ulp out), never denormal and never -Infinity. */
function stepDown(v: number): number {
  if (v <= -MAX_F32) return -MAX_F32;
  if (v < MIN_NORMAL && v > -MIN_NORMAL) return -MIN_NORMAL;
  f32[0] = v;
  u32[0] += v > 0 ? -1 : 1;
  return f32[0];
}
function stepUp(v: number): number {
  if (v >= MAX_F32) return MAX_F32;
  if (v < MIN_NORMAL && v > -MIN_NORMAL) return MIN_NORMAL;
  f32[0] = v;
  u32[0] += v > 0 ? 1 : -1;
  return f32[0];
}
/** The largest f32 not above `x`, then one ulp further down: a bound that stays below the f64 value it came from. */
export function outwardDown(x: number): number {
  let v = Math.fround(x);
  if (v > x) v = stepDown(v);
  return stepDown(v);
}
/** The smallest f32 not below `x`, then one ulp further up. */
export function outwardUp(x: number): number {
  let v = Math.fround(x);
  if (v < x) v = stepUp(v);
  return stepUp(v);
}

function fail(message: string): never {
  throw new Error(`cookTriangleMesh: ${message}`);
}

/** Cook a triangle mesh (see the file header). Throws on non-finite or out-of-range input, or when nothing is left. */
export function cookTriangleMesh(input: CookInput, options: CookOptions = {}): CookedMesh {
  const weld = options.weld ?? 1e-5;
  const edgeAngle = options.edgeAngle ?? 5;
  const leafSize = options.leafSize ?? 4;
  const doubleSided = options.doubleSided ?? false;
  if (!(weld >= 0) || !Number.isFinite(weld)) fail(`weld ${weld} must be a finite number, 0 or more`);
  if (!(edgeAngle >= 0 && edgeAngle < 180)) fail(`edgeAngle ${edgeAngle} must be in [0, 180) degrees`);
  if (!Number.isInteger(leafSize) || leafSize < 1 || leafSize > 64) fail(`leafSize ${leafSize} must be an integer from 1 to 64`);

  // --- Input ----------------------------------------------------------------------------------
  const pos = input.positions;
  if (pos.length === 0 || pos.length % 3 !== 0) fail(`positions needs 3 numbers per vertex (got ${pos.length})`);
  const V = pos.length / 3;
  for (let i = 0; i < pos.length; i++) if (!Number.isFinite(pos[i])) fail(`position ${i} (vertex ${Math.floor(i / 3)}) is not finite`);
  const idx = input.indices;
  const T0 = idx ? idx.length / 3 : V / 3;
  if (!Number.isInteger(T0)) fail(`${idx ? 'indices' : 'positions'} does not make whole triangles`);
  if (T0 === 0) fail('no triangles');
  const used = new Uint8Array(V);
  if (idx) {
    for (let i = 0; i < idx.length; i++) {
      const v = idx[i];
      if (!Number.isInteger(v) || v < 0 || v >= V) fail(`index ${i} is ${v}, not a vertex (0 to ${V - 1})`);
      used[v] = 1;
    }
  } else used.fill(1);

  // --- Weld -----------------------------------------------------------------------------------
  let nUsed = 0;
  let minX = Infinity, minY = Infinity, minZ = Infinity, maxX = -Infinity, maxY = -Infinity, maxZ = -Infinity;
  for (let v = 0; v < V; v++) {
    if (!used[v]) continue;
    nUsed++;
    const x = pos[3 * v], y = pos[3 * v + 1], z = pos[3 * v + 2];
    if (x < minX) minX = x; if (x > maxX) maxX = x;
    if (y < minY) minY = y; if (y > maxY) maxY = y;
    if (z < minZ) minZ = z; if (z > maxZ) maxZ = z;
  }
  const diag = Math.hypot(maxX - minX, maxY - minY, maxZ - minZ);
  if (diag === 0) fail('every vertex is at one position');
  if (!(diag < 1e30)) fail(`positions are too large for f32 (the bounding box spans ${diag}; f32 holds about 3.4e38)`);
  const tol = weld * diag;
  const cell = tol > 0 ? 2 * tol : diag / 1024;
  const inv = 1 / cell;
  // Representative per input vertex (the lowest-numbered vertex within tolerance), as an index 0..U-1
  const vid = new Int32Array(V).fill(-1);
  const ux = new Float64Array(nUsed), uy = new Float64Array(nUsed), uz = new Float64Array(nUsed);
  let U = 0;
  {
    let size = 16;
    while (size < 2 * nUsed) size *= 2;
    const mask = size - 1;
    const head = new Int32Array(size).fill(-1);
    const next = new Int32Array(nUsed);
    const tol2 = tol * tol;
    const hash = (a: number, b: number, c: number) => (Math.imul(a | 0, 73856093) ^ Math.imul(b | 0, 19349663) ^ Math.imul(c | 0, 83492791)) & mask;
    for (let v = 0; v < V; v++) {
      if (!used[v]) continue;
      const x = pos[3 * v], y = pos[3 * v + 1], z = pos[3 * v + 2];
      const fx = (x - minX) * inv, fy = (y - minY) * inv, fz = (z - minZ) * inv;
      const cx = Math.floor(fx), cy = Math.floor(fy), cz = Math.floor(fz);
      // A point within tol (half a cell) lies in this cell or the neighbour its fraction leans to
      const nx = fx - cx < 0.5 ? cx - 1 : cx + 1, ny = fy - cy < 0.5 ? cy - 1 : cy + 1, nz = fz - cz < 0.5 ? cz - 1 : cz + 1;
      let found = -1;
      for (let k = 0; k < 8; k++) {
        let j = head[hash(k & 1 ? nx : cx, k & 2 ? ny : cy, k & 4 ? nz : cz)];
        while (j >= 0) {
          if (found < 0 || j < found) {
            const dx = ux[j] - x, dy = uy[j] - y, dz = uz[j] - z;
            if (dx * dx + dy * dy + dz * dz <= tol2) found = j;
          }
          j = next[j];
        }
      }
      if (found >= 0) { vid[v] = found; continue; }
      ux[U] = x; uy[U] = y; uz[U] = z;
      const h = hash(cx, cy, cz);
      next[U] = head[h];
      head[h] = U;
      vid[v] = U++;
    }
  }

  // --- Clean triangles --------------------------------------------------------------------------
  // Index-degenerate, then area ~ 0 (|cross| <= 1e-12 diag^2), then repeats of a kept triangle's corners
  const areaEps2 = (1e-12 * diag * diag) ** 2;
  const ta = new Int32Array(T0), tb = new Int32Array(T0), tc = new Int32Array(T0);
  const kept = new Uint32Array(T0);
  let T = 0, degenerate = 0, duplicate = 0;
  {
    let size = 16;
    while (size < 2 * T0) size *= 2;
    const mask = size - 1;
    const table = new Int32Array(size).fill(-1);
    for (let t = 0; t < T0; t++) {
      const a = vid[idx ? idx[3 * t] : 3 * t], b = vid[idx ? idx[3 * t + 1] : 3 * t + 1], c = vid[idx ? idx[3 * t + 2] : 3 * t + 2];
      if (a === b || b === c || a === c) { degenerate++; continue; }
      const abx = ux[b] - ux[a], aby = uy[b] - uy[a], abz = uz[b] - uz[a];
      const acx = ux[c] - ux[a], acy = uy[c] - uy[a], acz = uz[c] - uz[a];
      const nx = aby * acz - abz * acy, ny = abz * acx - abx * acz, nz = abx * acy - aby * acx;
      if (nx * nx + ny * ny + nz * nz <= areaEps2) { degenerate++; continue; }
      // Rotate so the lowest index leads (the winding is kept)
      let p = a, q = b, r = c;
      if (b < a && b < c) { p = b; q = c; r = a; } else if (c < a && c < b) { p = c; q = a; r = b; }
      let slot = (Math.imul(p, 73856093) ^ Math.imul(q, 19349663) ^ Math.imul(r, 83492791)) & mask;
      let dup = false;
      for (let j = table[slot]; j >= 0; j = table[slot]) {
        let jp = ta[j], jq = tb[j], jr = tc[j];
        if (tb[j] < jp && tb[j] < jr) { jp = tb[j]; jq = tc[j]; jr = ta[j]; } else if (tc[j] < jp && tc[j] < tb[j]) { jp = tc[j]; jq = ta[j]; jr = tb[j]; }
        if (jp === p && jq === q && jr === r) { dup = true; break; }
        slot = (slot + 1) & mask;
      }
      if (dup) { duplicate++; continue; }
      ta[T] = a; tb[T] = b; tc[T] = c; kept[T] = t;
      table[slot] = T++;
    }
  }
  if (T === 0) fail('no triangles are left after welding and removing degenerate ones');
  if (T > MAX_MESH_TRIANGLES) fail(`${T} triangles, at most ${MAX_MESH_TRIANGLES} in one mesh (split it)`);

  // --- Local frame and f32 vertices -------------------------------------------------------------
  const inTri = new Uint8Array(U);
  for (let t = 0; t < T; t++) { inTri[ta[t]] = 1; inTri[tb[t]] = 1; inTri[tc[t]] = 1; }
  let lx0 = Infinity, ly0 = Infinity, lz0 = Infinity, lx1 = -Infinity, ly1 = -Infinity, lz1 = -Infinity;
  for (let u = 0; u < U; u++) {
    if (!inTri[u]) continue;
    if (ux[u] < lx0) lx0 = ux[u]; if (ux[u] > lx1) lx1 = ux[u];
    if (uy[u] < ly0) ly0 = uy[u]; if (uy[u] > ly1) ly1 = uy[u];
    if (uz[u] < lz0) lz0 = uz[u]; if (uz[u] > lz1) lz1 = uz[u];
  }
  const center: [number, number, number] = [(lx0 + lx1) / 2, (ly0 + ly1) / 2, (lz0 + lz1) / 2];
  const vf = new Float32Array(3 * U);
  for (let u = 0; u < U; u++) {
    vf[3 * u] = ux[u] - center[0]; vf[3 * u + 1] = uy[u] - center[1]; vf[3 * u + 2] = uz[u] - center[2];
  }
  for (let i = 0; i < vf.length; i++) if (!Number.isFinite(vf[i])) fail('positions are too large for f32 (beyond about 3.4e38)');

  // --- Face normals (f32 vertices, f64 arithmetic) ----------------------------------------------
  const nrm = new Float64Array(3 * T); // unit, or zero for a triangle too thin for f32
  for (let t = 0; t < T; t++) {
    const a = 3 * ta[t], b = 3 * tb[t], c = 3 * tc[t];
    const abx = vf[b] - vf[a], aby = vf[b + 1] - vf[a + 1], abz = vf[b + 2] - vf[a + 2];
    const acx = vf[c] - vf[a], acy = vf[c + 1] - vf[a + 1], acz = vf[c + 2] - vf[a + 2];
    const nx = aby * acz - abz * acy, ny = abz * acx - abx * acz, nz = abx * acy - aby * acx;
    const len = Math.hypot(nx, ny, nz);
    if (len > 0) { nrm[3 * t] = nx / len; nrm[3 * t + 1] = ny / len; nrm[3 * t + 2] = nz / len; }
  }

  // --- Adjacency, active edges and vertices -------------------------------------------------------
  // Half-edge h = 3t + k runs from corner k to corner k + 1. Out-edges are bucketed by source vertex and sorted
  // by (target, h), one f64 each, so an edge's two sides are found by binary search (no quadratic scan at a
  // vertex of high valence).
  const H = 3 * T;
  const ea = new Int32Array(H), eb = new Int32Array(H);
  for (let t = 0; t < T; t++) {
    ea[3 * t] = ta[t]; eb[3 * t] = tb[t];
    ea[3 * t + 1] = tb[t]; eb[3 * t + 1] = tc[t];
    ea[3 * t + 2] = tc[t]; eb[3 * t + 2] = ta[t];
  }
  const outStart = new Int32Array(U + 1);
  for (let h = 0; h < H; h++) outStart[ea[h] + 1]++;
  for (let u = 0; u < U; u++) outStart[u + 1] += outStart[u];
  const out = new Float64Array(H);
  {
    const fill = outStart.slice(0, U);
    for (let h = 0; h < H; h++) out[fill[ea[h]]++] = eb[h] * BIG + h;
    for (let u = 0; u < U; u++) if (outStart[u + 1] - outStart[u] > 1) out.subarray(outStart[u], outStart[u + 1]).sort();
  }
  /** [first, end) of the half-edges from `from` to `to` in `out`. */
  const run = (from: number, to: number): [number, number] => {
    const key = to * BIG;
    let lo = outStart[from], hi = outStart[from + 1];
    while (lo < hi) { const m = (lo + hi) >>> 1; if (out[m] < key) lo = m + 1; else hi = m; }
    const first = lo;
    hi = outStart[from + 1];
    const end = key + BIG;
    while (lo < hi) { const m = (lo + hi) >>> 1; if (out[m] < end) lo = m + 1; else hi = m; }
    return [first, lo];
  };

  const flags = new Uint8Array(T); // bits 0-2: active edges
  const activeVertex = new Uint8Array(U);
  const mark = (h: number) => {
    flags[(h / 3) | 0] |= 1 << h % 3;
    activeVertex[ea[h]] = 1; activeVertex[eb[h]] = 1;
  };
  const thr = (edgeAngle * Math.PI) / 180;
  let edges = 0, boundary = 0, nonManifold = 0, inconsistent = 0, activeEdges = 0;
  for (let h = 0; h < H; h++) {
    const a = ea[h], b = eb[h];
    const [f0, f1] = run(a, b); // the half-edges running the same way as h (h among them)
    const [r0, r1] = run(b, a); // the ones running the other way
    const same = f1 - f0, opposite = r1 - r0;
    const total = same + opposite;
    // An edge is counted once, at its lowest half-edge (each run is sorted by id)
    const g = opposite > 0 ? out[r0] - a * BIG : Infinity;
    const first = Math.min(out[f0] - b * BIG, g) === h;
    if (total !== 2 || same === 2) {
      // Boundary, non-manifold, or two triangles running the same way (inconsistent winding): active, each side its own
      mark(h);
      if (first) {
        edges++; activeEdges++;
        if (total === 1) boundary++; else if (total > 2) nonManifold++; else inconsistent++;
      }
    } else if (h < g) {
      // A manifold edge, judged once, at its lower half-edge, and applied to both sides
      edges++;
      const t1 = (h / 3) | 0, t2 = (g / 3) | 0;
      const n1x = nrm[3 * t1], n1y = nrm[3 * t1 + 1], n1z = nrm[3 * t1 + 2];
      const n2x = nrm[3 * t2], n2y = nrm[3 * t2 + 1], n2z = nrm[3 * t2 + 2];
      let active = true; // (a triangle too thin for a normal keeps its edges active)
      if ((n1x !== 0 || n1y !== 0 || n1z !== 0) && (n2x !== 0 || n2y !== 0 || n2z !== 0)) {
        // The signed angle from n1 to n2 about the edge direction a to b: positive is convex (a cube's outward
        // normals turn that way)
        const ex = vf[3 * b] - vf[3 * a], ey = vf[3 * b + 1] - vf[3 * a + 1], ez = vf[3 * b + 2] - vf[3 * a + 2];
        const sin = ((n1y * n2z - n1z * n2y) * ex + (n1z * n2x - n1x * n2z) * ey + (n1x * n2y - n1y * n2x) * ez) / Math.hypot(ex, ey, ez);
        const phi = Math.atan2(sin, n1x * n2x + n1y * n2y + n1z * n2z);
        // (A fold of about 180 degrees, a thin double-sided plate, is a knife edge from either side)
        active = phi > thr || phi < -(Math.PI - 1e-3);
      }
      if (active) { mark(h); mark(g); activeEdges++; }
    }
  }

  // --- BVH ----------------------------------------------------------------------------------------
  // Triangle boxes (exact: f32 vertices) and centroids
  const tbox = new Float32Array(6 * T);
  const cen = [new Float64Array(T), new Float64Array(T), new Float64Array(T)];
  for (let t = 0; t < T; t++) {
    const a = 3 * ta[t], b = 3 * tb[t], c = 3 * tc[t];
    for (let k = 0; k < 3; k++) {
      const p = vf[a + k], q = vf[b + k], r = vf[c + k];
      const lo = Math.min(p, q, r), hi = Math.max(p, q, r);
      tbox[6 * t + k] = lo; tbox[6 * t + 3 + k] = hi;
      cen[k][t] = (lo + hi) / 2;
    }
  }
  const leaves = Math.ceil(T / leafSize);
  const nodeCount = 2 * leaves - 1;
  const nodeBuffer = new ArrayBuffer(nodeCount * 32);
  const nodes = new Float32Array(nodeBuffer);
  const nodeWords = new Uint32Array(nodeBuffer);
  const order = new Uint32Array(T);
  for (let t = 0; t < T; t++) order[t] = t;
  let nextNode = 1;
  let depth = 0;

  /** Rearrange order[lo, hi) so that order[k] is where it would be sorted by (key, id) and the rest fall on its sides. */
  const select = (lo: number, hi: number, k: number, key: Float64Array) => {
    const less = (p: number, q: number) => key[p] < key[q] || (key[p] === key[q] && p < q);
    while (hi - lo > 1) {
      const m = (lo + hi - 1) >>> 1;
      let x = order[lo], y = order[m], z = order[hi - 1];
      // median of three as the pivot
      if (less(y, x)) { const s = x; x = y; y = s; }
      if (less(z, y)) { y = z; if (less(y, x)) y = x; }
      const pivot = y;
      let i = lo, j = hi - 1;
      while (i <= j) {
        while (less(order[i], pivot)) i++;
        while (less(pivot, order[j])) j--;
        if (i <= j) { const s = order[i]; order[i] = order[j]; order[j] = s; i++; j--; }
      }
      if (k <= j) hi = j + 1;
      else if (k >= i) lo = i;
      else return;
    }
  };

  const build = (node: number, start: number, end: number, level: number) => {
    if (level > depth) depth = level;
    const n = end - start;
    let x0 = Infinity, y0 = Infinity, z0 = Infinity, x1 = -Infinity, y1 = -Infinity, z1 = -Infinity;
    const o = node * 8;
    if (n <= leafSize) {
      for (let i = start; i < end; i++) {
        const b = 6 * order[i];
        if (tbox[b] < x0) x0 = tbox[b]; if (tbox[b + 1] < y0) y0 = tbox[b + 1]; if (tbox[b + 2] < z0) z0 = tbox[b + 2];
        if (tbox[b + 3] > x1) x1 = tbox[b + 3]; if (tbox[b + 4] > y1) y1 = tbox[b + 4]; if (tbox[b + 5] > z1) z1 = tbox[b + 5];
      }
      nodeWords[o + 3] = start;
      nodeWords[o + 7] = n;
    } else {
      // Split on the longest axis of the centroids, at a multiple of leafSize near the middle
      let c0x = Infinity, c0y = Infinity, c0z = Infinity, c1x = -Infinity, c1y = -Infinity, c1z = -Infinity;
      for (let i = start; i < end; i++) {
        const t = order[i];
        const cx = cen[0][t], cy = cen[1][t], cz = cen[2][t];
        if (cx < c0x) c0x = cx; if (cx > c1x) c1x = cx;
        if (cy < c0y) c0y = cy; if (cy > c1y) c1y = cy;
        if (cz < c0z) c0z = cz; if (cz > c1z) c1z = cz;
      }
      const ex = c1x - c0x, ey = c1y - c0y, ez = c1z - c0z;
      const axis = ex >= ey && ex >= ez ? 0 : ey >= ez ? 1 : 2;
      const k = start + Math.ceil(Math.ceil(n / leafSize) / 2) * leafSize;
      select(start, end, k, cen[axis]);
      const left = nextNode;
      nextNode += 2;
      build(left, start, k, level + 1);
      build(left + 1, k, end, level + 1);
      const l = left * 8, r = l + 8;
      x0 = Math.min(nodes[l], nodes[r]); y0 = Math.min(nodes[l + 1], nodes[r + 1]); z0 = Math.min(nodes[l + 2], nodes[r + 2]);
      x1 = Math.max(nodes[l + 4], nodes[r + 4]); y1 = Math.max(nodes[l + 5], nodes[r + 5]); z1 = Math.max(nodes[l + 6], nodes[r + 6]);
      nodeWords[o + 3] = left;
      nodeWords[o + 7] = 0;
    }
    nodes[o] = outwardDown(x0); nodes[o + 1] = outwardDown(y0); nodes[o + 2] = outwardDown(z0);
    nodes[o + 4] = outwardUp(x1); nodes[o + 5] = outwardUp(y1); nodes[o + 6] = outwardUp(z1);
  };
  build(0, 0, T, 0);
  // (A child's bounds are already outward: its parent's union of them is taken before its own widening, and
  // so is wider than both by at least one ulp.)
  if (depth > 32) fail(`BVH depth ${depth} is past the 32 levels the GPU stack holds`);

  // --- Flatten: triangles in leaf order, vertices in order of first use ------------------------------
  const newVertex = new Int32Array(U).fill(-1);
  let vertexCount = 0;
  for (let i = 0; i < T; i++) {
    const t = order[i];
    for (const u of [ta[t], tb[t], tc[t]]) if (newVertex[u] < 0) newVertex[u] = vertexCount++;
  }
  const vertices = new Float32Array(4 * vertexCount);
  for (let u = 0; u < U; u++) {
    const n = newVertex[u];
    if (n >= 0) { vertices[4 * n] = vf[3 * u]; vertices[4 * n + 1] = vf[3 * u + 1]; vertices[4 * n + 2] = vf[3 * u + 2]; }
  }
  const triangles = new Uint32Array(4 * T);
  const sourceTriangle = new Uint32Array(T);
  let activeVertices = 0;
  for (let u = 0; u < U; u++) if (inTri[u] && activeVertex[u]) activeVertices++;
  for (let i = 0; i < T; i++) {
    const t = order[i];
    const a = ta[t], b = tb[t], c = tc[t];
    triangles[4 * i] = newVertex[a]; triangles[4 * i + 1] = newVertex[b]; triangles[4 * i + 2] = newVertex[c];
    triangles[4 * i + 3] = flags[t] | (activeVertex[a] ? TRI_ACTIVE_VERTEX_0 : 0) | (activeVertex[b] ? TRI_ACTIVE_VERTEX_0 << 1 : 0)
      | (activeVertex[c] ? TRI_ACTIVE_VERTEX_0 << 2 : 0) | (doubleSided ? TRI_DOUBLE_SIDED : 0);
    sourceTriangle[i] = kept[t];
  }

  let usedInput = 0;
  for (let v = 0; v < V; v++) if (used[v]) usedInput++;
  return {
    triangleCount: T, vertexCount, nodeCount, center, leafSize, doubleSided,
    boxMin: [nodes[0], nodes[1], nodes[2]], boxMax: [nodes[4], nodes[5], nodes[6]],
    vertices, triangles, nodes, nodeWords, sourceTriangle,
    report: {
      inputTriangles: T0, triangles: T, welded: usedInput - U, degenerate, duplicate,
      edges, boundaryEdges: boundary, nonManifoldEdges: nonManifold, inconsistentEdges: inconsistent, activeEdges, activeVertices,
      vertices: vertexCount, nodes: nodeCount, leaves, depth,
    },
  };
}

// --- Reference traversal (CPU) --------------------------------------------------------------------
// What the GPU kernel will do, on the cooked arrays: the oracle for it and for the cook's own tests.

/** A triangle's own box (exact: its f32 vertices), as [min xyz, max xyz]. */
export function triangleBounds(mesh: CookedMesh, t: number, out = new Float64Array(6)): Float64Array {
  for (let k = 0; k < 3; k++) {
    const p = mesh.vertices[4 * mesh.triangles[4 * t] + k], q = mesh.vertices[4 * mesh.triangles[4 * t + 1] + k], r = mesh.vertices[4 * mesh.triangles[4 * t + 2] + k];
    out[k] = Math.min(p, q, r); out[3 + k] = Math.max(p, q, r);
  }
  return out;
}

/** The triangles whose own boxes touch the closed box [min, max] (mesh-local), found through the BVH, ascending. */
export function meshBoxCandidates(mesh: CookedMesh, min: ArrayLike<number>, max: ArrayLike<number>): number[] {
  const hits: number[] = [];
  const stack = [0];
  const box = new Float64Array(6);
  const n = mesh.nodes, w = mesh.nodeWords;
  while (stack.length) {
    const node = stack.pop()!;
    const o = node * 8;
    if (n[o] > max[0] || n[o + 4] < min[0] || n[o + 1] > max[1] || n[o + 5] < min[1] || n[o + 2] > max[2] || n[o + 6] < min[2]) continue;
    const count = w[o + 7];
    if (count === 0) { stack.push(w[o + 3] + 1, w[o + 3]); continue; }
    for (let t = w[o + 3]; t < w[o + 3] + count; t++) {
      triangleBounds(mesh, t, box);
      if (box[0] <= max[0] && box[3] >= min[0] && box[1] <= max[1] && box[4] >= min[1] && box[2] <= max[2] && box[5] >= min[2]) hits.push(t);
    }
  }
  return hits.sort((a, b) => a - b);
}

/** Whether the ray origin + s · dir, 0 <= s <= tMax, touches the closed box (slab test; `dir` may have zero components). */
export function rayTouchesBox(origin: ArrayLike<number>, dir: ArrayLike<number>, tMax: number, lo: ArrayLike<number>, hi: ArrayLike<number>): boolean {
  let s0 = 0, s1 = tMax;
  for (let k = 0; k < 3; k++) {
    if (dir[k] === 0) {
      if (origin[k] < lo[k] || origin[k] > hi[k]) return false;
      continue;
    }
    const a = (lo[k] - origin[k]) / dir[k], b = (hi[k] - origin[k]) / dir[k];
    s0 = Math.max(s0, Math.min(a, b));
    s1 = Math.min(s1, Math.max(a, b));
    if (s0 > s1) return false;
  }
  return true;
}

/** The triangles whose own boxes the ray touches (mesh-local), found through the BVH, ascending. */
export function meshRayCandidates(mesh: CookedMesh, origin: ArrayLike<number>, dir: ArrayLike<number>, tMax: number): number[] {
  const hits: number[] = [];
  const stack = [0];
  const box = new Float64Array(6);
  const n = mesh.nodes, w = mesh.nodeWords;
  while (stack.length) {
    const node = stack.pop()!;
    const o = node * 8;
    if (!rayTouchesBox(origin, dir, tMax, [n[o], n[o + 1], n[o + 2]], [n[o + 4], n[o + 5], n[o + 6]])) continue;
    const count = w[o + 7];
    if (count === 0) { stack.push(w[o + 3] + 1, w[o + 3]); continue; }
    for (let t = w[o + 3]; t < w[o + 3] + count; t++) {
      triangleBounds(mesh, t, box);
      if (rayTouchesBox(origin, dir, tMax, [box[0], box[1], box[2]], [box[3], box[4], box[5]])) hits.push(t);
    }
  }
  return hits.sort((a, b) => a - b);
}

/** The nearest hit of the ray on a triangle (Möller–Trumbore, both sides), pruned by the BVH: `{ triangle, t }` or null. */
export function meshRayClosest(mesh: CookedMesh, origin: ArrayLike<number>, dir: ArrayLike<number>, tMax: number): { triangle: number; t: number } | null {
  let best: { triangle: number; t: number } | null = null;
  let limit = tMax;
  const stack = [0];
  const n = mesh.nodes, w = mesh.nodeWords, v = mesh.vertices, tri = mesh.triangles;
  while (stack.length) {
    const node = stack.pop()!;
    const o = node * 8;
    if (!rayTouchesBox(origin, dir, limit, [n[o], n[o + 1], n[o + 2]], [n[o + 4], n[o + 5], n[o + 6]])) continue;
    const count = w[o + 7];
    if (count === 0) { stack.push(w[o + 3] + 1, w[o + 3]); continue; }
    for (let t = w[o + 3]; t < w[o + 3] + count; t++) {
      const s = rayTriangle(origin, dir, v, 4 * tri[4 * t], 4 * tri[4 * t + 1], 4 * tri[4 * t + 2]);
      if (s !== null && s <= limit && (!best || s < best.t || (s === best.t && t < best.triangle))) { best = { triangle: t, t: s }; limit = s; }
    }
  }
  return best;
}

/** Möller–Trumbore against the vertices at word offsets a, b, c of `v`; the ray parameter, or null. */
export function rayTriangle(origin: ArrayLike<number>, dir: ArrayLike<number>, v: ArrayLike<number>, a: number, b: number, c: number): number | null {
  const e1x = v[b] - v[a], e1y = v[b + 1] - v[a + 1], e1z = v[b + 2] - v[a + 2];
  const e2x = v[c] - v[a], e2y = v[c + 1] - v[a + 1], e2z = v[c + 2] - v[a + 2];
  const px = dir[1] * e2z - dir[2] * e2y, py = dir[2] * e2x - dir[0] * e2z, pz = dir[0] * e2y - dir[1] * e2x;
  const det = e1x * px + e1y * py + e1z * pz;
  if (det === 0) return null;
  const id = 1 / det;
  const sx = origin[0] - v[a], sy = origin[1] - v[a + 1], sz = origin[2] - v[a + 2];
  const u = (sx * px + sy * py + sz * pz) * id;
  if (u < 0 || u > 1) return null;
  const qx = sy * e1z - sz * e1y, qy = sz * e1x - sx * e1z, qz = sx * e1y - sy * e1x;
  const w = (dir[0] * qx + dir[1] * qy + dir[2] * qz) * id;
  if (w < 0 || u + w > 1) return null;
  const t = (e2x * qx + e2y * qy + e2z * qz) * id;
  return t >= 0 ? t : null;
}
