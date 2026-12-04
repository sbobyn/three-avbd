// Heightfield records on the GPU (docs/WORLD_COLLIDERS_DESIGN.md §2, STE-3343 WC-8): the record of
// packHeightfieldRecord (./geometry-buffer.ts), the grid and triangles of src/queries/heightfield.ts (whose f64
// functions are the CPU twin of these). Included only by the heightfield variants: makeMeshWalkWGSL(buffer, true)
// (./wgsl-mesh.ts), whose walk then answers for a heightfield record as for a mesh, so geometryContacts and the
// raycast variant are unchanged around it.
//
//   candidates  the query box (heightfield-local) gives a cell range, grown by HEIGHTFIELD_CELL_SLACK of a cell
//               on each side so a box on a cell boundary sees both cells; hole cells give nothing; each
//               triangle whose own box touches the query box is a candidate (closed boxes, as the mesh walk).
//               At most HEIGHTFIELD_CELL_CAP cells a walk: past it the rest are dropped and
//               HEIGHTFIELD_WALK_CELLS set in the walk's flags (reported as STAGED_WALK).
//   triangles   id 2c + half, c = i (columns - 1) + j; corners as vertex ids i · columns + j, so meshVertex
//               turns an id back into a sample. Flags (active edges and vertices) are computed from the
//               neighbouring samples on each call: an edge with one triangle (border, hole side) is active;
//               an edge between two triangles is active when they meet at a convex angle above
//               HEIGHTFIELD_EDGE_ANGLE (the cook's signed angle); a vertex is active if any of its six edges is.
//   rays        a 2D grid walk (Amanatides–Woo) through the cells the ray crosses inside the record's box,
//               both triangles of each solid cell tested from both sides (as mesh rays), stopping once the
//               next cell starts past the nearest hit.

import { HEIGHTFIELD_EDGE_ANGLE } from '../../queries/heightfield.ts';
import { TRI_ACTIVE_EDGE_0, TRI_ACTIVE_VERTEX_0 } from '../../queries/mesh-cook.ts';
import { GEOMETRY_KIND, HEIGHTFIELD_FLAG_F32 } from './geometry-buffer.ts';

/** Cells one walk visits at most (§2: 256 cells, 512 triangles). */
export const HEIGHTFIELD_CELL_CAP = 256;
/** Walk flag: the cell range was cut at HEIGHTFIELD_CELL_CAP (the mesh walk's flags are 1 and 2). */
export const HEIGHTFIELD_WALK_CELLS = 4;
/** The query box's cell range is grown by this fraction of a cell on each side (f32 at cell boundaries). */
export const HEIGHTFIELD_CELL_SLACK = 1e-3;

/** The heightfield WGSL over the `array<vec4u>` named `buffer`: grid, edges, walk. makeMeshWalkWGSL(buffer, true) includes it (MeshWalk, MESH_DONE). */
export const makeHeightfieldWGSL = (buffer = 'geometry'): string => /* wgsl */ `
const HEIGHTFIELD_KIND = ${GEOMETRY_KIND.HEIGHTFIELD}u;
const HF_TRI_ACTIVE_EDGE_0 = ${TRI_ACTIVE_EDGE_0}u;
const HF_TRI_ACTIVE_VERTEX_0 = ${TRI_ACTIVE_VERTEX_0}u;
const HEIGHTFIELD_FLAG_F32 = ${HEIGHTFIELD_FLAG_F32}u;
const HEIGHTFIELD_CELL_CAP = ${HEIGHTFIELD_CELL_CAP}u;
const HEIGHTFIELD_WALK_CELLS = ${HEIGHTFIELD_WALK_CELLS}u;
const HEIGHTFIELD_CELL_SLACK = ${HEIGHTFIELD_CELL_SLACK};
const HEIGHTFIELD_EDGE_ANGLE = ${(HEIGHTFIELD_EDGE_ANGLE * Math.PI) / 180};

/** A heightfield record's header, unpacked (absolute vec4 offsets). */
struct HfGrid {
  rows: u32,
  cols: u32,
  heights: u32,
  holes: u32,
  off: f32,
  scale: f32,
  f32h: bool,
  lo: vec3f,
  hi: vec3f,
  cell: vec2f,
}

/** A heightfield walk's state (MeshWalk.hf in the heightfield variant). */
struct HfWalk {
  on: bool,
  g: HfGrid,
  i0: u32,
  j0: u32,
  nj: u32,
  /** The next triangle slot (2 per cell of the range, row-major) and one past the last. */
  k: u32,
  end: u32,
}

fn hfGrid(h: u32) -> HfGrid {
  let h0 = ${buffer}[h];
  let h1 = ${buffer}[h + 1u];
  let h2 = ${buffer}[h + 2u];
  let h3 = ${buffer}[h + 3u];
  var g: HfGrid;
  g.rows = h0.y;
  g.cols = h0.z;
  g.heights = h + h0.w;
  g.holes = select(0u, h + h1.x, h1.x != 0u);
  g.off = bitcast<f32>(h1.y);
  g.scale = bitcast<f32>(h1.z);
  g.f32h = (h1.w & HEIGHTFIELD_FLAG_F32) != 0u;
  g.lo = bitcast<vec3f>(h2.xyz);
  g.hi = bitcast<vec3f>(h3.xyz);
  g.cell = vec2f(bitcast<f32>(h2.w), bitcast<f32>(h3.w));
  return g;
}

/** Local y of sample (i, j). */
fn hfHeight(g: HfGrid, i: u32, j: u32) -> f32 {
  let s = i * g.cols + j;
  if (g.f32h) { return bitcast<f32>(${buffer}[g.heights + (s >> 2u)][s & 3u]); }
  let word = ${buffer}[g.heights + (s >> 3u)][(s >> 1u) & 3u];
  return g.off + g.scale * f32((word >> ((s & 1u) * 16u)) & 0xffffu);
}

fn hfPoint(g: HfGrid, i: u32, j: u32) -> vec3f {
  return vec3f(g.lo.x + f32(j) * g.cell.x, hfHeight(g, i, j), g.lo.z + f32(i) * g.cell.y);
}

/** Whether cell (i, j) exists and is not a hole (signed: a neighbour may be off the grid). */
fn hfSolid(g: HfGrid, i: i32, j: i32) -> bool {
  if (i < 0 || j < 0 || u32(i) + 1u >= g.rows || u32(j) + 1u >= g.cols) { return false; }
  if (g.holes == 0u) { return true; }
  let c = u32(i) * (g.cols - 1u) + u32(j);
  return ((${buffer}[g.holes + (c >> 7u)][(c >> 5u) & 3u] >> (c & 31u)) & 1u) == 0u;
}

/**
 * The grid edge from sample (i, j) along dir (0: to (i, j + 1), 1: to (i + 1, j), 2: to (i + 1, j + 1)): 0 if
 * no triangle has it, 2 if active, 1 if not (src/queries/heightfield.ts heightfieldEdge).
 */
fn hfEdge(g: HfGrid, i: i32, j: i32, dir: u32) -> u32 {
  // The triangles (P, Q, X) and (Q, P, Y) on it
  var q = vec2i(i, j + 1);
  var x = vec2i(i - 1, j);
  var y = vec2i(i + 1, j + 1);
  var one = hfSolid(g, i - 1, j);
  var two = hfSolid(g, i, j);
  if (dir == 1u) {
    q = vec2i(i + 1, j); x = vec2i(i + 1, j + 1); y = vec2i(i, j - 1);
    one = hfSolid(g, i, j); two = hfSolid(g, i, j - 1);
  } else if (dir == 2u) {
    q = vec2i(i + 1, j + 1); x = vec2i(i, j + 1); y = vec2i(i + 1, j);
    one = hfSolid(g, i, j); two = one;
  }
  if (!one && !two) { return 0u; }
  if (!one || !two) { return 2u; }
  let p = hfPoint(g, u32(i), u32(j));
  let qp = hfPoint(g, u32(q.x), u32(q.y));
  let e = qp - p;
  let c1 = cross(e, hfPoint(g, u32(x.x), u32(x.y)) - p);
  let c2 = cross(-e, hfPoint(g, u32(y.x), u32(y.y)) - qp);
  let l1 = length(c1);
  let l2 = length(c2);
  if (!(l1 > 0.0 && l2 > 0.0)) { return 2u; }
  let n1 = c1 / l1;
  let n2 = c2 / l2;
  return select(1u, 2u, atan2(dot(cross(n1, n2), e) / length(e), dot(n1, n2)) > HEIGHTFIELD_EDGE_ANGLE);
}

fn hfVertexActive(g: HfGrid, i: i32, j: i32) -> bool {
  return hfEdge(g, i, j, 0u) == 2u || hfEdge(g, i, j - 1, 0u) == 2u || hfEdge(g, i, j, 1u) == 2u
    || hfEdge(g, i - 1, j, 1u) == 2u || hfEdge(g, i, j, 2u) == 2u || hfEdge(g, i - 1, j - 1, 2u) == 2u;
}

/** Corner k (0, 1, 2) of triangle half (0, 1) of cell (i, j), as (row, column). */
fn hfCorner(i: u32, j: u32, half: u32, k: u32) -> vec2u {
  if (k == 0u) { return vec2u(i, j); }
  if (half == 0u) { return select(vec2u(i, j + 1u), vec2u(i + 1u, j + 1u), k == 1u); }
  return select(vec2u(i + 1u, j + 1u), vec2u(i + 1u, j), k == 1u);
}

/** A heightfield walk for the closed box [lo, hi] (local): the cell range, before the cap (hfWalkFlags). */
fn hfBoxWalk(h: u32, lo: vec3f, hi: vec3f) -> HfWalk {
  var w: HfWalk;
  w.on = true;
  w.g = hfGrid(h);
  let g = w.g;
  w.k = 0u;
  w.end = 0u;
  if (any(lo > g.hi) || any(hi < g.lo)) { return w; }
  let cj = (vec2f(lo.x, hi.x) - g.lo.x) / g.cell.x;
  let ci = (vec2f(lo.z, hi.z) - g.lo.z) / g.cell.y;
  let lastJ = f32(g.cols - 2u);
  let lastI = f32(g.rows - 2u);
  let j0 = u32(clamp(floor(cj.x - HEIGHTFIELD_CELL_SLACK), 0.0, lastJ));
  let j1 = u32(clamp(floor(cj.y + HEIGHTFIELD_CELL_SLACK), 0.0, lastJ));
  let i0 = u32(clamp(floor(ci.x - HEIGHTFIELD_CELL_SLACK), 0.0, lastI));
  let i1 = u32(clamp(floor(ci.y + HEIGHTFIELD_CELL_SLACK), 0.0, lastI));
  w.i0 = i0;
  w.j0 = j0;
  w.nj = j1 - j0 + 1u;
  w.end = 2u * w.nj * (i1 - i0 + 1u);
  return w;
}

/** The walk's cell cap (HEIGHTFIELD_WALK_CELLS if the range had more cells than a walk visits). */
fn hfWalkFlags(w: HfWalk) -> u32 {
  return select(0u, HEIGHTFIELD_WALK_CELLS, w.end > 2u * HEIGHTFIELD_CELL_CAP);
}

/** The next triangle (id) whose own box touches the walk's box, or MESH_DONE. */
fn hfNextInBox(w: ptr<function, MeshWalk>) -> u32 {
  let g = (*w).hf.g;
  let end = min((*w).hf.end, 2u * HEIGHTFIELD_CELL_CAP);
  loop {
    let k = (*w).hf.k;
    if (k >= end) { return MESH_DONE; }
    (*w).hf.k = k + 1u;
    let cell = k >> 1u;
    let half = k & 1u;
    let i = (*w).hf.i0 + cell / (*w).hf.nj;
    let j = (*w).hf.j0 + cell % (*w).hf.nj;
    if (!hfSolid(g, i32(i), i32(j))) {
      (*w).hf.k = (k | 1u) + 1u;
      continue;
    }
    let a = hfPoint(g, i, j);
    let b = select(hfPoint(g, i + 1u, j), hfPoint(g, i, j + 1u), half == 0u);
    let c = hfPoint(g, i + 1u, j + 1u);
    if (all(min(a, min(b, c)) <= (*w).hi) && all((*w).lo <= max(a, max(b, c)))) {
      return 2u * (i * (g.cols - 1u) + j) + half;
    }
  }
}

/** Triangle t of the walk's heightfield: corner vertex ids (i · columns + j) and its flags (mesh-cook.ts TRI_*). */
fn hfTriangle(w: ptr<function, MeshWalk>, t: u32) -> vec4u {
  let g = (*w).hf.g;
  let cell = t >> 1u;
  let half = t & 1u;
  let i = cell / (g.cols - 1u);
  let j = cell % (g.cols - 1u);
  let ii = i32(i);
  let jj = i32(j);
  var edges: vec3u;
  if (half == 0u) { edges = vec3u(hfEdge(g, ii, jj, 2u), hfEdge(g, ii, jj + 1, 1u), hfEdge(g, ii, jj, 0u)); }
  else { edges = vec3u(hfEdge(g, ii, jj, 1u), hfEdge(g, ii + 1, jj, 0u), hfEdge(g, ii, jj, 2u)); }
  var out = vec4u(0u);
  for (var k = 0u; k < 3u; k++) {
    let v = hfCorner(i, j, half, k);
    out[k] = v.x * g.cols + v.y;
    if (edges[k] == 2u) { out.w |= HF_TRI_ACTIVE_EDGE_0 << k; }
    if (hfVertexActive(g, i32(v.x), i32(v.y))) { out.w |= HF_TRI_ACTIVE_VERTEX_0 << k; }
  }
  return out;
}

/** Vertex v (i · columns + j) of the walk's heightfield, local. */
fn hfVertex(w: ptr<function, MeshWalk>, v: u32) -> vec3f {
  let g = (*w).hf.g;
  return hfPoint(g, v / g.cols, v % g.cols);
}
`;

/** Rays on heightfield records (the raycast variant): needs makeHeightfieldWGSL and makeMeshRayWGSL (MeshRayHit) first. */
export const makeHeightfieldRayWGSL = (): string => /* wgsl */ `
/** Ray (o, d) against one triangle from both sides: the distance (or -1) and the face normal against the ray. */
fn hfRayTriangle(o: vec3f, d: vec3f, a: vec3f, b: vec3f, c: vec3f) -> vec4f {
  let e1 = b - a;
  let e2 = c - a;
  let p = cross(d, e2);
  let det = dot(e1, p);
  if (det == 0.0) { return vec4f(-1.0); }
  let id = 1.0 / det;
  let s = o - a;
  let u = dot(s, p) * id;
  if (u < 0.0 || u > 1.0) { return vec4f(-1.0); }
  let q = cross(s, e1);
  let v = dot(d, q) * id;
  if (v < 0.0 || u + v > 1.0) { return vec4f(-1.0); }
  let n = normalize(cross(e1, e2));
  return vec4f(select(n, -n, dot(n, d) > 0.0), dot(e2, q) * id);
}

/** The nearest hit of a ray on a heightfield record (local o, unit d, up to tMax), as meshRayHit's. */
fn hfRayHit(h: u32, o: vec3f, d: vec3f, tMax: f32) -> MeshRayHit {
  var best = MeshRayHit(-1.0, 0u, vec3f(0.0));
  let g = hfGrid(h);
  // A safe reciprocal, never infinite (as meshRaySlab's)
  let safe = select(d, select(vec3f(1.0e-30), vec3f(-1.0e-30), d < vec3f(0.0)), abs(d) < vec3f(1.0e-30));
  let inv = vec3f(1.0) / safe;
  let t0 = (g.lo - o) * inv;
  let t1 = (g.hi - o) * inv;
  let near = max(max(min(t0.x, t1.x), min(t0.y, t1.y)), max(min(t0.z, t1.z), 0.0));
  let far = min(min(max(t0.x, t1.x), max(t0.y, t1.y)), min(max(t0.z, t1.z), tMax));
  if (near > far) { return best; }
  // The cell where the ray enters the box, then cell to cell in x and z
  let p = o + d * near;
  let lastJ = i32(g.cols) - 2;
  let lastI = i32(g.rows) - 2;
  var j = clamp(i32(floor((p.x - g.lo.x) / g.cell.x)), 0, lastJ);
  var i = clamp(i32(floor((p.z - g.lo.z) / g.cell.y)), 0, lastI);
  let sj = select(-1, 1, d.x >= 0.0);
  let si = select(-1, 1, d.z >= 0.0);
  let dj = abs(g.cell.x * inv.x);
  let di = abs(g.cell.y * inv.z);
  // The ray's distance to the next column and row boundary it crosses
  var tj = (g.lo.x + f32(j + select(0, 1, sj > 0)) * g.cell.x - o.x) * inv.x;
  var ti = (g.lo.z + f32(i + select(0, 1, si > 0)) * g.cell.y - o.z) * inv.z;
  var limit = far;
  for (var n = 0u; n < g.rows + g.cols; n++) {
    if (hfSolid(g, i, j)) {
      let ui = u32(i);
      let uj = u32(j);
      let a = hfPoint(g, ui, uj);
      let c = hfPoint(g, ui + 1u, uj + 1u);
      for (var half = 0u; half < 2u; half++) {
        let b = select(hfPoint(g, ui + 1u, uj), hfPoint(g, ui, uj + 1u), half == 0u);
        // (Both sides: the winding does not matter, the normal is turned against the ray)
        let hit = hfRayTriangle(o, d, a, c, b);
        let id = 2u * (ui * (g.cols - 1u) + uj) + half;
        if (hit.w >= 0.0 && hit.w <= limit && (best.t < 0.0 || hit.w < best.t || (hit.w == best.t && id < best.tri))) {
          best = MeshRayHit(hit.w, id, hit.xyz);
          limit = hit.w;
        }
      }
    }
    // The next cell, unless it starts past the nearest hit or the box
    let tNext = min(tj, ti);
    if (tNext > limit) { break; }
    if (tj <= ti) {
      j += sj;
      tj += dj;
      if (j < 0 || j > lastJ) { break; }
    } else {
      i += si;
      ti += di;
      if (i < 0 || i > lastI) { break; }
    }
  }
  return best;
}
`;
