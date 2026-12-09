// Vertex–triangle (STE-3691 S1) and edge–edge (S2) self-contact on the GPU (docs/SELF_CONTACT_DESIGN.md §3; the CPU
// reference is ../ref/self-contact.ts): opt-in, compiled only once a solver is given mesh contact
// (GpuSolver3D.setMeshContact). A solver without it compiles and dispatches exactly what it did.
//
// The passes of a detecting step, after the narrowphase (CollisionStage3D.encode):
// - meshTravel (its own layout, 4 storage buffers): the most any mesh particle moved last step (|v|·dt), into one
//   of two header words by step parity (the other cleared for the next step), and this step's candidate count reset;
// - meshCandidates (the same layout): one thread a triangle scans the particle grid's cells under its box, grown
//   by the thickness and the pad (or every mesh particle slot, when the box covers more cells), and lists every mesh particle within the pair's thickness plus pad (the most the
//   pair closes in the step at last step's velocities) as a candidate, in a region of the pairs buffer past the
//   broadphase's pairs;
// - edge–edge (S2; the same layout): meshEdgeLength (the longest edge this step), meshHashClear, meshHashCount,
//   meshHashScan, meshHashScatter (the edges counting-sorted by their midpoint's cell, as large as the longest edge
//   plus the reach), then meshEdgeHash (one thread an edge tests the 27 cells around its own). It lists each pair of edges (e < f) that share no particle, whose closest points
//   are both inside their segments (an endpoint is a vertex against an edge: a VT row holds it, D3) and within the
//   pair's thickness plus pad, as a candidate;
// - meshContacts (the contacts layout less the hull buffer: 8 storage buffers, whatever the solver's): each
//   candidate's closest point, side and rows, warm-started from last step's contact of the same (vertex, triangle),
//   written as a one-point manifold; an edge–edge candidate's (meshEdgeContact) the same way, warm-started from last
//   step's contact of the same two edges.
// The solve, dual and topology modules take a mesh contact through rewrites of named lines (meshParticlesWGSL,
// meshSolveWGSL, meshTopologyWGSL), as ./wgsl-bending.ts does for its records.
//
// A mesh contact's records (docs/SELF_CONTACT_DESIGN.md §3.4): the manifold's ids are (v, t₀, first, 1 | step << 4)
// and its geo the normal (from the triangle to the vertex) and friction; its one contact point holds the weights
// (b₀, b₁, b₂) in rA, t₁ and t₂ as f32 integers in rB.xy (exact below 2²⁴ bodies), and the key MESH_BIT | side |
// the triangle's index. The rows are a two-body contact's with body B the weighted point Σ bᵢ tᵢ: pairBody of each
// corner, weighted, so the position-precision variant's displacements carry through. An edge–edge contact's: ids
// (a₀, b₀, first, 1 | step << 4), geo the normal (from the second edge to the first) and friction, rA (s, t, 0) the
// closest points' parameters, rB.xy a₁ and b₁, the key MESH_BIT | MESH_EDGE_BIT | side | the first edge's index;
// its rows are a two-body contact's between the points (1 − s) a₀ + s a₁ and (1 − t) b₀ + t b₁.
//
// The pairs region: at vec2 index pairCapacity, (count, capacity); from pairCapacity + 1, three vec2 a candidate:
// (v, t₀), (t₁, t₂), (triangle, τ bits); or (a₀, b₀), (a₁, b₁), (MESH_EDGE_BIT | first edge, τ bits).
//
// The mesh buffer (words): a header of MESH_HEADER_WORDS (H_* below), then the meshes (MESH_RANGE_WORDS each: the
// first body, one past the last, τ bits, 0), sorted by first and disjoint, then the triangles (MESH_TRIANGLE_WORDS
// each: three corners as body indices, then the mesh), then the edges (MESH_EDGE_WORDS each: the lower body, the
// higher, the mesh, 0; sorted by the lower body, then the higher), then the edge hash's cell starts (table + 1 words),
// cursors (table words) and sorted edges (one word an edge).
//
// Edge–edge's broadphase (D2, decided by the S2 bake-off, docs/SELF_CONTACT_DESIGN.md §11): edges hashed by their
// midpoints into cells of the longest edge plus the reach (meshEdgeLength, meshHashClear/Count/Scan/Scatter), then one
// thread an edge over its 27 cells (meshEdgeHash). The bake-off's other arm (one thread an edge over the particle grid)
// is in this file's history.

import { floorContactPenalty } from './layout.ts';
import { BODY_LIFECYCLE_WGSL, contactBasis, PRELUDE_3D } from './layout.ts';

/** Key bit of a mesh contact's point (bits 0-24 its triangle or first edge, 25 edge–edge, 27 its side; 26 is the sensors' and stays 0). */
export const MESH_BIT = 0x40000000;
/** Key bit of a mesh contact whose vertex is on the triangle's back, or whose first edge is on the second's back (σ = −1). */
export const MESH_SIDE_BIT = 0x08000000;
/** Key bit of an edge–edge mesh contact (S2). */
export const MESH_EDGE_BIT = 0x02000000;
/** Key bits holding the triangle's index, or the first edge's. */
export const MESH_INDEX_MASK = 0x01ffffff;
/** Header words of the mesh buffer. */
export const MESH_HEADER_WORDS = 32;
export const MESH_RANGE_WORDS = 4;
export const MESH_TRIANGLE_WORDS = 4;
export const MESH_EDGE_WORDS = 4;
/** meshHashScan's one workgroup. */
export const MESH_SCAN_THREADS = 256;
/** vec2 entries of the pairs buffer a candidate takes. */
export const MESH_CANDIDATE_VEC2 = 3;
/**
 * Most grid cells a triangle scans: a box over more (or over more cells than there are mesh particle slots) loops
 * over the mesh particle slots instead (counted, H_SLOT_SCANS).
 */
export const MESH_CELL_CAP = 4096;
/** Workgroups meshContacts launches at most (its threads stride over the candidates). */
export const MESH_CONTACT_GROUPS = 1024;
/** Below this distance (m) the closest point and the vertex meet (../ref/self-contact.ts MESH_CONTACT_DEGENERATE). */
export const MESH_DEGENERATE = 1e-7;
/** A vertex this near the plane takes its side from a step ago (../ref/self-contact.ts MESH_CONTACT_SIDE_EPS). */
export const MESH_SIDE_EPS = 1e-7;
/** Segments' squared lengths at or under this (m²) are points (../ref/self-contact.ts SEGMENT_EPS). */
const SEGMENT_EPS = '1e-12';

/** Header words. */
export const H_MESHES = 0;
export const H_TRIANGLES = 1;
export const H_TRIANGLE_OFFSET = 2;
export const H_CAPACITY = 3;
/** Two words, by step parity: the most a mesh particle moved last step (f32 bits). */
export const H_TRAVEL = 4;
/** Cumulative: triangles that looped over the mesh particle slots instead of grid cells (MESH_CELL_CAP). */
export const H_SLOT_SCANS = 6;
/** Cumulative: candidates past the capacity (dropped). */
export const H_DROPPED = 7;
/** The largest thickness of any mesh (f32 bits). */
export const H_TAU_MAX = 8;
/** The particle slots meshTravel covers: [first, end). */
export const H_FIRST = 9;
export const H_END = 10;
/** Cumulative: candidates listed (for measurements). */
export const H_LISTED = 11;
/** Edges, and the word their records start at. */
export const H_EDGES = 12;
export const H_EDGE_OFFSET = 13;
/** The edge hash: cell starts (table + 1 words), the table's mask, cursors (table words) and the sorted edges (one a word). */
export const H_HASH_OFFSET = 14;
export const H_HASH_MASK = 15;
export const H_CURSOR_OFFSET = 16;
export const H_SORTED_OFFSET = 17;
/** The longest edge this step (f32 bits; meshEdgeLength). */
export const H_EDGE_MAX = 18;
/** Cumulative: edge–edge candidates listed. */
export const H_EDGE_LISTED = 19;
/** With `edgeRows` (§20) only: the word the edge→triangles region starts at (two triangle indices an edge, MESH_NONE for none). */
export const H_EDGE_TRIANGLES = 20;
/** With `edgeRows` (§20) only, cumulative: edge–edge pairs a vertex's interior vertex–triangle row deferred ('defer') or turned ('align'). */
export const H_EDGE_HELD = 21;
/** No triangle (the edge→triangles region). */
export const MESH_NONE = 0xffffffff;
/** A candidate word's forced side (§20 'align'): this bit set, the side in MESH_SIDE_BIT. */
export const MESH_FORCED_BIT = 0x10000000;

const CONSTANTS_WGSL = /* wgsl */ `
const MESH_BIT = ${MESH_BIT}u;
const MESH_SIDE_BIT = ${MESH_SIDE_BIT}u;
const MESH_EDGE_BIT = ${MESH_EDGE_BIT}u;
const MESH_INDEX_MASK = ${MESH_INDEX_MASK}u;
const MESH_DEGENERATE = ${MESH_DEGENERATE};
const MESH_SIDE_EPS = ${MESH_SIDE_EPS};
`;

/** The closest point on a triangle (../ref/self-contact.ts closestOnTriangle, operation for operation). */
const CLOSEST_WGSL = /* wgsl */ `
/** Barycentric weights of the closest point on triangle (a, a + ab, a + ac) to a + ap, from differences to a; w = 1 in the face's interior region. */
fn closestOnTriangle(ap: vec3f, ab: vec3f, ac: vec3f) -> vec4f {
  let d1 = dot(ab, ap);
  let d2 = dot(ac, ap);
  if (d1 <= 0.0 && d2 <= 0.0) { return vec4f(1.0, 0.0, 0.0, 0.0); }
  let bp = ap - ab;
  let d3 = dot(ab, bp);
  let d4 = dot(ac, bp);
  if (d3 >= 0.0 && d4 <= d3) { return vec4f(0.0, 1.0, 0.0, 0.0); }
  let vc = d1 * d4 - d3 * d2;
  if (vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0) {
    let v = d1 / (d1 - d3);
    return vec4f(1.0 - v, v, 0.0, 0.0);
  }
  let cp = ap - ac;
  let d5 = dot(ab, cp);
  let d6 = dot(ac, cp);
  if (d6 >= 0.0 && d5 <= d6) { return vec4f(0.0, 0.0, 1.0, 0.0); }
  let vb = d5 * d2 - d1 * d6;
  if (vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0) {
    let w = d2 / (d2 - d6);
    return vec4f(1.0 - w, 0.0, w, 0.0);
  }
  let va = d3 * d6 - d5 * d4;
  if (va <= 0.0 && d4 - d3 >= 0.0 && d5 - d6 >= 0.0) {
    let w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
    return vec4f(0.0, 1.0 - w, w, 0.0);
  }
  let denom = 1.0 / (va + vb + vc);
  let v = vb * denom;
  let w = vc * denom;
  return vec4f(1.0 - v - w, v, w, 1.0);
}

/** The closest points' parameters (s, t) of segments (p1, q1) and (p2, q2) (../ref/self-contact.ts closestOnSegments, operation for operation). */
fn closestOnSegments(p1: vec3f, q1: vec3f, p2: vec3f, q2: vec3f) -> vec2f {
  let d1 = q1 - p1;
  let d2 = q2 - p2;
  let r = p1 - p2;
  let a = dot(d1, d1);
  let e = dot(d2, d2);
  let f = dot(d2, r);
  if (a <= ${SEGMENT_EPS} && e <= ${SEGMENT_EPS}) { return vec2f(0.0); }
  if (a <= ${SEGMENT_EPS}) { return vec2f(0.0, clamp(f / e, 0.0, 1.0)); }
  let c = dot(d1, r);
  if (e <= ${SEGMENT_EPS}) { return vec2f(clamp(-c / a, 0.0, 1.0), 0.0); }
  let b = dot(d1, d2);
  let denom = a * e - b * b;
  var s = 0.0;
  if (denom != 0.0) { s = clamp((b * f - c * e) / denom, 0.0, 1.0); }
  let t = (b * s + f) / e;
  if (t < 0.0) { return vec2f(clamp(-c / a, 0.0, 1.0), 0.0); }
  if (t > 1.0) { return vec2f(clamp((b - c) / a, 0.0, 1.0), 1.0); }
  return vec2f(s, t);
}
`;

/** meshTravel, meshCandidates and the edge–edge passes, on their own layout: params, bodies, mesh, grid, pairs. */
export const MESH_CANDIDATES_WGSL = /* wgsl */ `
${PRELUDE_3D}
${BODY_LIFECYCLE_WGSL}
${CONSTANTS_WGSL}
${CLOSEST_WGSL}
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> bodies: array<Body>;
@group(0) @binding(2) var<storage, read_write> mesh: array<atomic<u32>>;
// Grid: bucketStart[tableMask + 2] | cursor[tableMask + 1] | sorted[bodies] | cell[3 * bodies] (./wgsl-collision.ts)
@group(0) @binding(3) var<storage, read> grid: array<u32>;
@group(0) @binding(4) var<storage, read_write> pairs: array<atomic<u32>>;

const MESH_HEADER_WORDS = ${MESH_HEADER_WORDS}u;
const MESH_CELL_CAP = ${MESH_CELL_CAP}u;

fn word(k: u32) -> u32 { return atomicLoad(&mesh[k]); }

/** Mesh of body i (its index in the sorted ranges), or -1. */
fn meshOf(i: u32) -> i32 {
  let n = word(${H_MESHES}u);
  var lo = 0u;
  var hi = n;
  while (lo < hi) {
    let mid = (lo + hi) / 2u;
    if (word(MESH_HEADER_WORDS + ${MESH_RANGE_WORDS}u * mid + 1u) <= i) { lo = mid + 1u; } else { hi = mid; }
  }
  if (lo < n && word(MESH_HEADER_WORDS + ${MESH_RANGE_WORDS}u * lo) <= i) { return i32(lo); }
  return -1;
}

fn thickness(m: u32) -> f32 { return bitcast<f32>(word(MESH_HEADER_WORDS + ${MESH_RANGE_WORDS}u * m + 2u)); }

fn levelOf(i: u32) -> u32 { return select(0u, 1u, bodies[i].moment.w > params.fineGrid.y); }

fn cellHash(c: vec3i, level: u32) -> u32 {
  return ((u32(c.x) * 73856093u) ^ (u32(c.y) * 19349663u) ^ (u32(c.z) * 83492791u) ^ (level * 2654435769u)) & params.tableMask;
}

@compute @workgroup_size(64)
fn meshTravel(@builtin(global_invocation_id) gid: vec3u) {
  if (gid.x == 0u) {
    // The other parity's word is next step's; this step's candidates start at none
    atomicStore(&mesh[${H_TRAVEL}u + ((params.step + 1u) & 1u)], 0u);
    atomicStore(&pairs[2u * params.pairCapacity], 0u);
    atomicStore(&pairs[2u * params.pairCapacity + 1u], word(${H_CAPACITY}u));
    atomicStore(&mesh[${H_EDGE_MAX}u], 0u);
  }
  let i = word(${H_FIRST}u) + gid.x;
  if (i >= word(${H_END}u) || !bodyEnabled(i) || meshOf(i) < 0) { return; }
  // (A non-negative f32's bits order as the number)
  atomicMax(&mesh[${H_TRAVEL}u + (params.step & 1u)], bitcast<u32>(length(bodies[i].vel.xyz) * params.dt));
}

/** A triangle as meshCandidates tests it: corners, t₀ and its edges, velocities, thickness, index. */
struct Tri {
  c: vec3u,
  p0: vec3f,
  ab: vec3f,
  ac: vec3f,
  v0: vec3f,
  v1: vec3f,
  v2: vec3f,
  tau: f32,
  index: u32,
}

/** List mesh particle j as a candidate of triangle T when within the pair's thickness plus the pad. */
fn consider(T: Tri, j: u32) {
  if (j == T.c.x || j == T.c.y || j == T.c.z) { return; }
  let mj = meshOf(j);
  if (mj < 0 || !bodyEnabled(j)) { return; }
  let ap = bodies[j].pos.xyz - T.p0;
  let b = closestOnTriangle(ap, T.ab, T.ac);
  let d = ap - (b.y * T.ab + b.z * T.ac);
  let pair = 0.5 * (T.tau + thickness(u32(mj)));
  let vj = bodies[j].vel.xyz;
  let pad = max(length(vj - T.v0), max(length(vj - T.v1), length(vj - T.v2))) * params.dt;
  if (!(length(d) - pair <= pad)) { return; }
  atomicAdd(&mesh[${H_LISTED}u], 1u);
  let n = atomicAdd(&pairs[2u * params.pairCapacity], 1u);
  if (n >= word(${H_CAPACITY}u)) {
    atomicAdd(&mesh[${H_DROPPED}u], 1u);
    return;
  }
  let q = 2u * (params.pairCapacity + 1u + ${MESH_CANDIDATE_VEC2}u * n);
  atomicStore(&pairs[q], j);
  atomicStore(&pairs[q + 1u], T.c.x);
  atomicStore(&pairs[q + 2u], T.c.y);
  atomicStore(&pairs[q + 3u], T.c.z);
  atomicStore(&pairs[q + 4u], T.index);
  atomicStore(&pairs[q + 5u], bitcast<u32>(pair));
}

/** Grid cells [c0, c1] spans, or past MESH_CELL_CAP (no product overflows: each side is capped first). */
fn cellsOf(c0: vec3i, c1: vec3i) -> u32 {
  let span = vec3u(c1 - c0) + 1u;
  if (any(span > vec3u(MESH_CELL_CAP))) { return MESH_CELL_CAP + 1u; }
  return min(span.x * span.y, MESH_CELL_CAP + 1u) * span.z;
}

@compute @workgroup_size(64)
fn meshCandidates(@builtin(global_invocation_id) gid: vec3u) {
  let t = gid.x;
  if (t >= word(${H_TRIANGLES}u)) { return; }
  let r = word(${H_TRIANGLE_OFFSET}u) + ${MESH_TRIANGLE_WORDS}u * t;
  var T: Tri;
  T.c = vec3u(word(r), word(r + 1u), word(r + 2u));
  T.index = t;
  if (!bodyEnabled(T.c.x) || !bodyEnabled(T.c.y) || !bodyEnabled(T.c.z)) { return; }
  T.p0 = bodies[T.c.x].pos.xyz;
  T.ab = bodies[T.c.y].pos.xyz - T.p0;
  T.ac = bodies[T.c.z].pos.xyz - T.p0;
  let nt = cross(T.ab, T.ac);
  if (!(dot(nt, nt) > 0.0)) { return; }
  T.v0 = bodies[T.c.x].vel.xyz;
  T.v1 = bodies[T.c.y].vel.xyz;
  T.v2 = bodies[T.c.z].vel.xyz;
  T.tau = thickness(word(r + 3u));
  // The box: the triangle grown by the largest pair thickness and the most the pair can close
  let travel = max(length(T.v0), max(length(T.v1), length(T.v2))) * params.dt;
  let grow = 0.5 * (T.tau + bitcast<f32>(word(${H_TAU_MAX}u))) + travel + bitcast<f32>(word(${H_TRAVEL}u + (params.step & 1u)));
  let lo = min(T.p0, min(T.p0 + T.ab, T.p0 + T.ac)) - vec3f(grow);
  let hi = max(T.p0, max(T.p0 + T.ab, T.p0 + T.ac)) + vec3f(grow);
  let lastLevel = select(0u, 1u, params.fineGrid.x < params.cellSize);
  // A box over more cells than there are mesh particle slots: every slot instead (a triangle large against the
  // particles' cells; counted)
  let slots = word(${H_END}u) - word(${H_FIRST}u);
  var cells = 0u;
  for (var level = 0u; level <= lastLevel; level++) {
    let size = select(params.fineGrid.x, params.cellSize, level == 1u);
    cells = min(cells + cellsOf(vec3i(floor(lo / size)), vec3i(floor(hi / size))), MESH_CELL_CAP + 1u);
  }
  if (cells > min(slots, MESH_CELL_CAP)) {
    atomicAdd(&mesh[${H_SLOT_SCANS}u], 1u);
    for (var j = word(${H_FIRST}u); j < word(${H_END}u); j++) { consider(T, j); }
    return;
  }
  for (var level = 0u; level <= lastLevel; level++) {
    let size = select(params.fineGrid.x, params.cellSize, level == 1u);
    let c0 = vec3i(floor(lo / size));
    let c1 = vec3i(floor(hi / size));
    for (var z = c0.z; z <= c1.z; z++) {
      for (var y = c0.y; y <= c1.y; y++) {
        for (var x = c0.x; x <= c1.x; x++) {
          let cell = vec3i(x, y, z);
          let h = cellHash(cell, level);
          let end = grid[h + 1u];
          for (var k = grid[h]; k < end; k++) {
            let j = grid[params.gridSortedOffset + k];
            if (levelOf(j) != level) { continue; }
            let o = params.gridCellOffset + 3u * j;
            if (any(vec3i(bitcast<i32>(grid[o]), bitcast<i32>(grid[o + 1u]), bitcast<i32>(grid[o + 2u])) != cell)) { continue; }
            consider(T, j);
          }
        }
      }
    }
  }
}

// ---- Edge–edge (S2) ----

/** An edge as the edge passes test it: its bodies, ends, velocities, thickness, index. */
struct Edge {
  a: vec2u,
  p0: vec3f,
  p1: vec3f,
  v0: vec3f,
  v1: vec3f,
  tau: f32,
  index: u32,
}

fn edgeRecord(e: u32) -> u32 { return word(${H_EDGE_OFFSET}u) + ${MESH_EDGE_WORDS}u * e; }

/** Edge e, and whether both its bodies are enabled. */
fn edgeOf(e: u32, E: ptr<function, Edge>) -> bool {
  let r = edgeRecord(e);
  (*E).a = vec2u(word(r), word(r + 1u));
  (*E).index = e;
  if (!bodyEnabled((*E).a.x) || !bodyEnabled((*E).a.y)) { return false; }
  (*E).p0 = bodies[(*E).a.x].pos.xyz;
  (*E).p1 = bodies[(*E).a.y].pos.xyz;
  (*E).v0 = bodies[(*E).a.x].vel.xyz;
  (*E).v1 = bodies[(*E).a.y].vel.xyz;
  (*E).tau = thickness(word(r + 2u));
  return true;
}

/** List edges E and f (E's index below f's) as a candidate: no particle shared, both closest points inside their segments, within the pair's thickness plus the pad. */
fn considerEdges(E: Edge, f: u32) {
  let r = edgeRecord(f);
  let b0 = word(r);
  let b1 = word(r + 1u);
  if (b0 == E.a.x || b0 == E.a.y || b1 == E.a.x || b1 == E.a.y) { return; }
  if (!bodyEnabled(b0) || !bodyEnabled(b1)) { return; }
  let q0 = bodies[b0].pos.xyz;
  let q1 = bodies[b1].pos.xyz;
  let st = closestOnSegments(E.p0, E.p1, q0, q1);
  // A closest point at an endpoint is a vertex against an edge: a VT row holds it (D3)
  if (!(st.x > 0.0 && st.x < 1.0 && st.y > 0.0 && st.y < 1.0)) { return; }
  let d = (E.p0 + st.x * (E.p1 - E.p0)) - (q0 + st.y * (q1 - q0));
  let pair = 0.5 * (E.tau + thickness(word(r + 2u)));
  let w0 = bodies[b0].vel.xyz;
  let w1 = bodies[b1].vel.xyz;
  let pad = max(max(length(E.v0 - w0), length(E.v0 - w1)), max(length(E.v1 - w0), length(E.v1 - w1))) * params.dt;
  if (!(length(d) - pair <= pad)) { return; }
  atomicAdd(&mesh[${H_EDGE_LISTED}u], 1u);
  let n = atomicAdd(&pairs[2u * params.pairCapacity], 1u);
  if (n >= word(${H_CAPACITY}u)) {
    atomicAdd(&mesh[${H_DROPPED}u], 1u);
    return;
  }
  let q = 2u * (params.pairCapacity + 1u + ${MESH_CANDIDATE_VEC2}u * n);
  atomicStore(&pairs[q], E.a.x);
  atomicStore(&pairs[q + 1u], b0);
  atomicStore(&pairs[q + 2u], E.a.y);
  atomicStore(&pairs[q + 3u], b1);
  atomicStore(&pairs[q + 4u], MESH_EDGE_BIT | E.index);
  atomicStore(&pairs[q + 5u], bitcast<u32>(pair));
}

/** The most any edge's particles moved last step (|v|·dt), from meshTravel. */
fn travelMax() -> f32 { return bitcast<f32>(word(${H_TRAVEL}u + (params.step & 1u))); }

@compute @workgroup_size(64)
fn meshEdgeLength(@builtin(global_invocation_id) gid: vec3u) {
  let e = gid.x;
  if (e >= word(${H_EDGES}u)) { return; }
  let r = edgeRecord(e);
  let a = word(r);
  let b = word(r + 1u);
  if (!bodyEnabled(a) || !bodyEnabled(b)) { return; }
  atomicMax(&mesh[${H_EDGE_MAX}u], bitcast<u32>(length(bodies[b].pos.xyz - bodies[a].pos.xyz)));
}

/** The edge hash's cell size, the longest edge plus the most a pair's thickness and pad reach (two edges within reach have midpoints within one cell). */
fn hashCell() -> f32 {
  return bitcast<f32>(word(${H_EDGE_MAX}u)) + bitcast<f32>(word(${H_TAU_MAX}u)) + 2.0 * travelMax();
}

fn midCell(e: u32, size: f32) -> vec3i {
  let r = edgeRecord(e);
  return vec3i(floor(0.5 * (bodies[word(r)].pos.xyz + bodies[word(r + 1u)].pos.xyz) / size));
}

fn edgeHash(c: vec3i) -> u32 {
  return ((u32(c.x) * 73856093u) ^ (u32(c.y) * 19349663u) ^ (u32(c.z) * 83492791u)) & word(${H_HASH_MASK}u);
}

@compute @workgroup_size(64)
fn meshHashClear(@builtin(global_invocation_id) gid: vec3u) {
  if (gid.x <= word(${H_HASH_MASK}u) + 1u) { atomicStore(&mesh[word(${H_HASH_OFFSET}u) + gid.x], 0u); }
}

@compute @workgroup_size(64)
fn meshHashCount(@builtin(global_invocation_id) gid: vec3u) {
  if (gid.x >= word(${H_EDGES}u)) { return; }
  atomicAdd(&mesh[word(${H_HASH_OFFSET}u) + edgeHash(midCell(gid.x, hashCell()))], 1u);
}

var<workgroup> partial: array<u32, ${MESH_SCAN_THREADS}>;

/** One workgroup: the counts become exclusive starts (the last word the total), copied to the cursors. */
@compute @workgroup_size(${MESH_SCAN_THREADS})
fn meshHashScan(@builtin(local_invocation_index) li: u32) {
  let table = word(${H_HASH_MASK}u) + 1u;
  let base = word(${H_HASH_OFFSET}u);
  let cursors = word(${H_CURSOR_OFFSET}u);
  let chunk = (table + ${MESH_SCAN_THREADS - 1}u) / ${MESH_SCAN_THREADS}u;
  let lo = min(li * chunk, table);
  let hi = min(lo + chunk, table);
  var sum = 0u;
  for (var j = lo; j < hi; j++) { sum += atomicLoad(&mesh[base + j]); }
  partial[li] = sum;
  workgroupBarrier();
  if (li == 0u) {
    var run = 0u;
    for (var k = 0u; k < ${MESH_SCAN_THREADS}u; k++) {
      let x = partial[k];
      partial[k] = run;
      run += x;
    }
    atomicStore(&mesh[base + table], run);
  }
  workgroupBarrier();
  var run = partial[li];
  for (var j = lo; j < hi; j++) {
    let c = atomicLoad(&mesh[base + j]);
    atomicStore(&mesh[base + j], run);
    atomicStore(&mesh[cursors + j], run);
    run += c;
  }
}

@compute @workgroup_size(64)
fn meshHashScatter(@builtin(global_invocation_id) gid: vec3u) {
  if (gid.x >= word(${H_EDGES}u)) { return; }
  let slot = atomicAdd(&mesh[word(${H_CURSOR_OFFSET}u) + edgeHash(midCell(gid.x, hashCell()))], 1u);
  atomicStore(&mesh[word(${H_SORTED_OFFSET}u) + slot], gid.x);
}

/** Edge e against every later edge whose midpoint is in one of the 27 cells around its own. */
@compute @workgroup_size(64)
fn meshEdgeHash(@builtin(global_invocation_id) gid: vec3u) {
  let e = gid.x;
  if (e >= word(${H_EDGES}u)) { return; }
  var E: Edge;
  if (!edgeOf(e, &E)) { return; }
  let size = hashCell();
  let c = vec3i(floor(0.5 * (E.p0 + E.p1) / size));
  let base = word(${H_HASH_OFFSET}u);
  let sorted = word(${H_SORTED_OFFSET}u);
  for (var dz = -1; dz <= 1; dz++) {
    for (var dy = -1; dy <= 1; dy++) {
      for (var dx = -1; dx <= 1; dx++) {
        let cell = c + vec3i(dx, dy, dz);
        let h = edgeHash(cell);
        let stop = word(base + h + 1u);
        for (var k = word(base + h); k < stop; k++) {
          let f = word(sorted + k);
          // (Another cell with the same hash: its edges are tested from their own cell)
          if (f <= e || any(midCell(f, size) != cell)) { continue; }
          considerEdges(E, f);
        }
      }
    }
  }
}
`;

/**
 * meshContacts, on the contacts layout less the hull buffer (./mesh-contact-stage.ts; its bindings as
 * ./wgsl-collision.ts declares them),
 * with the margin a fraction `marginFraction` of the pair's thickness.
 */
const contactsBase = (marginFraction: number): string => /* wgsl */ `
${PRELUDE_3D}
${BODY_LIFECYCLE_WGSL}
${CONSTANTS_WGSL}
${CLOSEST_WGSL}
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> bodies: array<Body>;
@group(0) @binding(2) var<storage, read> pairs: array<vec2u>;
@group(0) @binding(3) var<storage, read_write> contacts: array<Contact>;
@group(0) @binding(4) var<storage, read> prevContacts: array<Contact>;
@group(0) @binding(5) var<storage, read_write> manifolds: array<Manifold>;
@group(0) @binding(6) var<storage, read> prevManifolds: array<Manifold>;
@group(0) @binding(7) var<storage, read_write> table: array<atomic<u32>>;
@group(0) @binding(8) var<storage, read_write> counters: array<atomic<u32>>;

const MARGIN_FRACTION = ${marginFraction};

/**
 * Last step's mesh contact with ids (a, b), key bits "key" (MESH_BIT, MESH_EDGE_BIT and the index) and its point's
 * rB.y "other" (t₂, or b₁): the manifold, or -1 (./wgsl-collision.ts hashFind, matching the key and rB.y too).
 */
fn findMesh(a: u32, b: u32, key: u32, other: u32) -> i32 {
  var h = hash32((a * 0x9e3779b1u) ^ hash32(b)) & params.hashMask;
  for (var probe = 0u; probe <= params.hashMask; probe++) {
    let s = atomicLoad(&table[h]);
    if (s == 0u) { return -1; }
    let ids = prevManifolds[s - 1u].ids;
    if (ids.x == a && ids.y == b && (ids.w & 15u) == 1u && ids.z < params.contactCapacity) {
      let k = prevContacts[ids.z];
      if ((k.key & (MESH_BIT | MESH_EDGE_BIT | MESH_INDEX_MASK)) == key && u32(k.rB.y) == other) { return i32(s - 1u); }
    }
    h = (h + 1u) & params.hashMask;
  }
  return -1;
}

fn dynamicMass(i: u32) -> f32 {
  return select(bodies[i].size.w, 3.4e38, bodies[i].size.w <= 0.0);
}

fn meshContact(c: u32) {
  let q = params.pairCapacity + 1u + ${MESH_CANDIDATE_VEC2}u * c;
  let e0 = pairs[q];
  let e1 = pairs[q + 1u];
  let e2 = pairs[q + 2u];
  let v = e0.x;
  let t = vec3u(e0.y, e1.x, e1.y);
  let tri = e2.x;
  let tau = bitcast<f32>(e2.y);
  let p0 = bodies[t.x].pos.xyz;
  let ab = bodies[t.y].pos.xyz - p0;
  let ac = bodies[t.z].pos.xyz - p0;
  let ap = bodies[v].pos.xyz - p0;
  let nt = normalize(cross(ab, ac));
  let b = closestOnTriangle(ap, ab, ac);
  let d = ap - (b.y * ab + b.z * ac);
  let dist = length(d);
  // The side: last step's contact's, else which side of the plane the vertex is on (a step ago if on it)
  let pm = findMesh(v, t.x, MESH_BIT | tri, t.z);
  var side = 1.0;
  if (pm >= 0) {
    side = select(1.0, -1.0, (prevContacts[prevManifolds[pm].ids.z].key & MESH_SIDE_BIT) != 0u);
  } else {
    var s = dot(nt, d);
    if (abs(s) < MESH_SIDE_EPS) {
      let back = bodies[v].pos.xyz - bodies[v].vel.xyz * params.dt;
      let back0 = p0 - bodies[t.x].vel.xyz * params.dt;
      let backB = ab - (bodies[t.y].vel.xyz - bodies[t.x].vel.xyz) * params.dt;
      let backC = ac - (bodies[t.z].vel.xyz - bodies[t.x].vel.xyz) * params.dt;
      s = dot(nt, back - back0 - (b.y * backB + b.z * backC));
    }
    side = select(-1.0, 1.0, s >= 0.0);
  }
  var n: vec3f;
  if (b.w == 1.0) { n = side * nt; }
  else if (dist > MESH_DEGENERATE) { n = d / dist; }
  else { return; }
  let gap = dot(n, d) - tau;
  let vel = bodies[v].vel.xyz - (b.x * bodies[t.x].vel.xyz + b.y * bodies[t.y].vel.xyz + b.z * bodies[t.z].vel.xyz);
  // Found only through the pad: kept while closing
  if (gap > 0.0 && !(dot(n, vel) < 0.0)) { return; }

  let m = atomicAdd(&counters[C_MANIFOLDS], 1u);
  if (m >= params.manifoldCapacity) {
    atomicOr(&counters[C_OVERFLOW], 4u);
    return;
  }
  let friction = sqrt(bodies[v].pos.w * bodies[t.x].pos.w);
  let first = atomicAdd(&counters[C_CONTACTS], 1u);
  if (first + 1u > params.contactCapacity) {
    atomicOr(&counters[C_OVERFLOW], 2u);
    manifolds[m] = Manifold(vec4u(v, t.x, first, params.step << 4u), vec4f(n, friction));
    return;
  }
  manifolds[m] = Manifold(vec4u(v, t.x, first, 1u | (params.step << 4u)), vec4f(n, friction));

  var k: Contact;
  k.rA = b.xyz;
  k.key = MESH_BIT | select(0u, MESH_SIDE_BIT, side < 0.0) | tri;
  k.rB = vec3f(f32(t.y), f32(t.z), 0.0);
  k.c0x = gap + MARGIN_FRACTION * tau;
  if (gap > 0.0) { k.c0x = k.c0x / (1.0 - params.alpha); }
  k.c0y = 0.0;
  k.c0z = 0.0;
  if (pm >= 0) {
    // Warm start (Eq. 19)
    let prev = prevContacts[prevManifolds[pm].ids.z];
    k.lam = prev.lam * params.alpha * params.gamma;
    k.pen = clamp(prev.pen * params.gamma, vec3f(PENALTY_MIN), vec3f(PENALTY_MAX));
  } else {
    k.lam = vec3f(0.0);
    k.pen = vec3f(PENALTY_MIN);
  }
  if ((params.flags & FLAG_MASS_PENALTY) != 0u) {
    let light = min(min(dynamicMass(v), dynamicMass(t.x)), min(dynamicMass(t.y), dynamicMass(t.z)));
    let floor = clamp(light / (params.dt * params.dt), PENALTY_MIN, PENALTY_MAX);
    ${floorContactPenalty('k.pen', 'floor')}
  }
  contacts[first] = k;
}

/** Edge–edge candidate c's rows (../ref/self-contact.ts SelfContact.detectEdges): normal σ (eₐ × e_b)/|eₐ × e_b|. */
fn meshEdgeContact(c: u32) {
  let q = params.pairCapacity + 1u + ${MESH_CANDIDATE_VEC2}u * c;
  let e0 = pairs[q];
  let e1 = pairs[q + 1u];
  let e2 = pairs[q + 2u];
  let a0 = e0.x;
  let b0 = e0.y;
  let a1 = e1.x;
  let b1 = e1.y;
  let edge = e2.x & MESH_INDEX_MASK;
  let tau = bitcast<f32>(e2.y);
  let pa0 = bodies[a0].pos.xyz;
  let pa1 = bodies[a1].pos.xyz;
  let pb0 = bodies[b0].pos.xyz;
  let pb1 = bodies[b1].pos.xyz;
  let st = closestOnSegments(pa0, pa1, pb0, pb1);
  let s = st.x;
  let t = st.y;
  if (!(s > 0.0 && s < 1.0 && t > 0.0 && t < 1.0)) { return; }
  let d = (pa0 + s * (pa1 - pa0)) - (pb0 + t * (pb1 - pb0));
  let cr = cross(pa1 - pa0, pb1 - pb0);
  let lc = length(cr);
  if (!(lc > MESH_DEGENERATE * MESH_DEGENERATE)) { return; }
  let cn = cr / lc;
  // The side: last step's contact's, else which side of the second edge the first's closest point is on (a step ago if on it)
  let pm = findMesh(a0, b0, MESH_BIT | MESH_EDGE_BIT | edge, b1);
  var side = 1.0;
  if (pm >= 0) {
    side = select(1.0, -1.0, (prevContacts[prevManifolds[pm].ids.z].key & MESH_SIDE_BIT) != 0u);
  } else {
    var sd = dot(cn, d);
    if (abs(sd) < MESH_SIDE_EPS) {
      let dt = params.dt;
      let back = ((1.0 - s) * (pa0 - bodies[a0].vel.xyz * dt) + s * (pa1 - bodies[a1].vel.xyz * dt)) - ((1.0 - t) * (pb0 - bodies[b0].vel.xyz * dt) + t * (pb1 - bodies[b1].vel.xyz * dt));
      sd = dot(cn, back);
    }
    side = select(-1.0, 1.0, sd >= 0.0);
  }
  let n = side * cn;
  let gap = dot(n, d) - tau;
  let vel = ((1.0 - s) * bodies[a0].vel.xyz + s * bodies[a1].vel.xyz) - ((1.0 - t) * bodies[b0].vel.xyz + t * bodies[b1].vel.xyz);
  // Found only through the pad: kept while closing
  if (gap > 0.0 && !(dot(n, vel) < 0.0)) { return; }

  let m = atomicAdd(&counters[C_MANIFOLDS], 1u);
  if (m >= params.manifoldCapacity) {
    atomicOr(&counters[C_OVERFLOW], 4u);
    return;
  }
  let friction = sqrt(bodies[a0].pos.w * bodies[b0].pos.w);
  let first = atomicAdd(&counters[C_CONTACTS], 1u);
  if (first + 1u > params.contactCapacity) {
    atomicOr(&counters[C_OVERFLOW], 2u);
    manifolds[m] = Manifold(vec4u(a0, b0, first, params.step << 4u), vec4f(n, friction));
    return;
  }
  manifolds[m] = Manifold(vec4u(a0, b0, first, 1u | (params.step << 4u)), vec4f(n, friction));

  var k: Contact;
  k.rA = vec3f(s, t, 0.0);
  k.key = MESH_BIT | MESH_EDGE_BIT | select(0u, MESH_SIDE_BIT, side < 0.0) | edge;
  k.rB = vec3f(f32(a1), f32(b1), 0.0);
  k.c0x = gap + MARGIN_FRACTION * tau;
  if (gap > 0.0) { k.c0x = k.c0x / (1.0 - params.alpha); }
  k.c0y = 0.0;
  k.c0z = 0.0;
  if (pm >= 0) {
    // Warm start (Eq. 19)
    let prev = prevContacts[prevManifolds[pm].ids.z];
    k.lam = prev.lam * params.alpha * params.gamma;
    k.pen = clamp(prev.pen * params.gamma, vec3f(PENALTY_MIN), vec3f(PENALTY_MAX));
  } else {
    k.lam = vec3f(0.0);
    k.pen = vec3f(PENALTY_MIN);
  }
  if ((params.flags & FLAG_MASS_PENALTY) != 0u) {
    let light = min(min(dynamicMass(a0), dynamicMass(b0)), min(dynamicMass(a1), dynamicMass(b1)));
    let floor = clamp(light / (params.dt * params.dt), PENALTY_MIN, PENALTY_MAX);
    ${floorContactPenalty('k.pen', 'floor')}
  }
  contacts[first] = k;
}

@compute @workgroup_size(64)
fn meshContacts(@builtin(global_invocation_id) gid: vec3u, @builtin(num_workgroups) launched: vec3u) {
  let head = pairs[params.pairCapacity];
  let count = min(head.x, head.y);
  for (var c = gid.x; c < count; c += launched.x * 64u) {
    if ((pairs[params.pairCapacity + 3u + ${MESH_CANDIDATE_VEC2}u * c].x & MESH_EDGE_BIT) != 0u) { meshEdgeContact(c); } else { meshContact(c); }
  }
}
`;

/**
 * How a candidate test pads the pair's thickness (STE-3691, docs/SELF_CONTACT_DESIGN.md §15): 'relative', the pair's
 * fastest relative speed times dt (the default); 'directional' (opt-in), at least the fastest of its particles' own
 * travel along the separation towards the other side (the closing if one side stops dead). With 'directional' a pair
 * found only through that pad keeps its row whether closing or not, and a vertex–triangle row on the triangle's
 * boundary (normal d / |d|) keeps last step's side. (The bake-off's other form, 'speed', the full own speed, was
 * measured and removed: §15.1, recoverable from f3d398f.)
 */
export type MeshPad = 'relative' | 'directional';

/**
 * How an edge–edge row treats a vertex–triangle row of the same contact (STE-3691, docs/SELF_CONTACT_DESIGN.md §20):
 * 'independent' (the default), each takes its own side; 'defer' (opt-in), no edge–edge row between an edge of v and an
 * edge of T while v held an interior vertex–triangle row against T last step; 'align' (opt-in), that row kept with
 * its side turned to push v along the vertex–triangle row's normal.
 */
export type MeshEdgeRows = 'independent' | 'defer' | 'align';

/** Replaces `from` in the module `code`, which must hold it exactly once. */
function replaceOnce(code: string, from: string, to: string, what: string): string {
  const parts = code.split(from);
  if (parts.length !== 2) throw new Error(`mesh contact: the module holds ${what} ${parts.length - 1} times, not once; update ./wgsl-mesh-contact.ts`);
  return parts.join(to);
}

/** The own-travel pad ('directional'): of A's particles' velocities and B's, the fastest along `dir` (A's side − B's, unit or zero) towards the other side. */
const OWN_PAD_WGSL = /* wgsl */ `
/** The pad if one side stops dead (§15): A's particles a0, a1 (a vertex repeated), B's b0..b2, along dir. */
fn ownPad(a0: vec3f, a1: vec3f, b0: vec3f, b1: vec3f, b2: vec3f, dir: vec3f) -> f32 {
  return max(0.0, max(max(-dot(a0, dir), -dot(a1, dir)), max(max(dot(b0, dir), dot(b1, dir)), dot(b2, dir)))) * params.dt;
}
`;

/** The unit vector along d, or zero. */
const UNIT_WGSL = /* wgsl */ `
fn unitOr0(d: vec3f) -> vec3f {
  let l = length(d);
  return select(vec3f(0.0), d / l, l > 0.0);
}
`;

/** The candidates module (MESH_CANDIDATES_WGSL itself with 'relative' and 'independent'), its tests padded by `pad` (§15), its edge–edge pairs checked against last step's vertex–triangle rows by `edgeRows` (§20). */
export function meshCandidatesWGSL(pad: MeshPad = 'relative', edgeRows: MeshEdgeRows = 'independent'): string {
  return heldEdges(padCandidates(pad), edgeRows);
}

/** Last step's rows in the candidates module (§20): three bindings past its five, and findMesh's lookup. */
const HELD_WGSL = /* wgsl */ `
@group(0) @binding(5) var<storage, read> prevContacts: array<Contact>;
@group(0) @binding(6) var<storage, read> prevManifolds: array<Manifold>;
@group(0) @binding(7) var<storage, read_write> table: array<atomic<u32>>;

const MESH_NONE = ${MESH_NONE}u;
const MESH_FORCED_BIT = ${MESH_FORCED_BIT}u;

/** Last step's mesh contact (a, b, key, rB.y), or -1 (meshContacts' findMesh). */
fn findMesh(a: u32, b: u32, key: u32, other: u32) -> i32 {
  var h = hash32((a * 0x9e3779b1u) ^ hash32(b)) & params.hashMask;
  for (var probe = 0u; probe <= params.hashMask; probe++) {
    let s = atomicLoad(&table[h]);
    if (s == 0u) { return -1; }
    let ids = prevManifolds[s - 1u].ids;
    if (ids.x == a && ids.y == b && (ids.w & 15u) == 1u && ids.z < params.contactCapacity) {
      let k = prevContacts[ids.z];
      if ((k.key & (MESH_BIT | MESH_EDGE_BIT | MESH_INDEX_MASK)) == key && u32(k.rB.y) == other) { return i32(s - 1u); }
    }
    h = (h + 1u) & params.hashMask;
  }
  return -1;
}

/** Last step's interior vertex–triangle row of v against triangle tri (its weights all above 0): the manifold, or -1. */
fn interiorRow(v: u32, tri: u32) -> i32 {
  if (tri == MESH_NONE) { return -1; }
  let r = word(${H_TRIANGLE_OFFSET}u) + ${MESH_TRIANGLE_WORDS}u * tri;
  let pm = findMesh(v, word(r), MESH_BIT | tri, word(r + 2u));
  if (pm < 0) { return -1; }
  let b = prevContacts[prevManifolds[pm].ids.z].rA;
  return select(-1, pm, min(b.x, min(b.y, b.z)) > 0.0);
}

/**
 * §20: the side (of cn, the first edge's side positive) an interior vertex–triangle row gives the edge pair: a vertex
 * of edge ea against a triangle beside eb (pushed along that row's normal), else a vertex of eb against one beside ea;
 * 0 for none.
 */
fn heldSide(ea: u32, a0: u32, a1: u32, eb: u32, b0: u32, b1: u32, cn: vec3f) -> f32 {
  let region = word(${H_EDGE_TRIANGLES}u);
  for (var j = 0u; j < 2u; j++) {
    let tb = word(region + 2u * eb + j);
    for (var i = 0u; i < 2u; i++) {
      let pm = interiorRow(select(a0, a1, i == 1u), tb);
      if (pm >= 0) { return select(-1.0, 1.0, dot(cn, prevManifolds[pm].geo.xyz) >= 0.0); }
    }
  }
  for (var j = 0u; j < 2u; j++) {
    let ta = word(region + 2u * ea + j);
    for (var i = 0u; i < 2u; i++) {
      let pm = interiorRow(select(b0, b1, i == 1u), ta);
      if (pm >= 0) { return select(1.0, -1.0, dot(cn, prevManifolds[pm].geo.xyz) >= 0.0); }
    }
  }
  return 0.0;
}
`;

/** The candidates module `code` with `edgeRows`' check in considerEdges (§20); `code` itself with 'independent'. */
function heldEdges(code: string, edgeRows: MeshEdgeRows): string {
  if (edgeRows === 'independent') return code;
  const listed = `  if (!(length(d) - pair <= pad)) { return; }\n  atomicAdd(&mesh[${H_EDGE_LISTED}u], 1u);\n`;
  const check = '  // §20: a vertex\'s interior vertex–triangle row of last step against a triangle beside the other edge\n' +
    '  let held = heldSide(E.index, E.a.x, E.a.y, f, b0, b1, cross(E.p1 - E.p0, q1 - q0));\n';
  let s = replaceOnce(code, listed, edgeRows === 'defer'
    ? `  if (!(length(d) - pair <= pad)) { return; }\n${check}  if (held != 0.0) {\n    atomicAdd(&mesh[${H_EDGE_HELD}u], 1u);\n    return;\n  }\n  atomicAdd(&mesh[${H_EDGE_LISTED}u], 1u);\n`
    : `  if (!(length(d) - pair <= pad)) { return; }\n${check}  var forced = 0u;\n  if (held != 0.0) {\n    atomicAdd(&mesh[${H_EDGE_HELD}u], 1u);\n    forced = MESH_FORCED_BIT | select(0u, MESH_SIDE_BIT, held < 0.0);\n  }\n  atomicAdd(&mesh[${H_EDGE_LISTED}u], 1u);\n`, "considerEdges' pad test");
  if (edgeRows === 'align') s = replaceOnce(s, '  atomicStore(&pairs[q + 4u], MESH_EDGE_BIT | E.index);\n', '  atomicStore(&pairs[q + 4u], MESH_EDGE_BIT | forced | E.index);\n', "considerEdges' edge word");
  return s + HELD_WGSL;
}

/** The candidates module with `pad`'s tests (§15). */
function padCandidates(pad: MeshPad): string {
  if (pad === 'relative') return MESH_CANDIDATES_WGSL;
  let s = MESH_CANDIDATES_WGSL;
  s = replaceOnce(s, '  let pad = max(length(vj - T.v0), max(length(vj - T.v1), length(vj - T.v2))) * params.dt;\n',
    '  let pad = max(max(length(vj - T.v0), max(length(vj - T.v1), length(vj - T.v2))) * params.dt, ownPad(vj, vj, T.v0, T.v1, T.v2, unitOr0(d)));\n', "consider's pad");
  s = replaceOnce(s, '  let pad = max(max(length(E.v0 - w0), length(E.v0 - w1)), max(length(E.v1 - w0), length(E.v1 - w1))) * params.dt;\n',
    '  let pad = max(max(max(length(E.v0 - w0), length(E.v0 - w1)), max(length(E.v1 - w0), length(E.v1 - w1))) * params.dt, ownPad(E.v0, E.v1, w0, w1, w1, unitOr0(d)));\n', "considerEdges' pad");
  return s + UNIT_WGSL + OWN_PAD_WGSL;
}

/** meshContacts' module (the default's text with 'relative'): with `pad` (§15), rows found through the own-travel pad kept, and boundary rows' side kept. */
export function meshContactsWGSL(marginFraction: number, pad: MeshPad = 'relative', edgeRows: MeshEdgeRows = 'independent'): string {
  const padded = padContacts(contactsBase(marginFraction), pad);
  if (edgeRows !== 'align') return padded;
  // §20 'align': the candidate's forced side over the kept or geometric one
  return replaceOnce(padded, '  let n = side * cn;\n', `  if ((e2.x & ${MESH_FORCED_BIT}u) != 0u) { side = select(1.0, -1.0, (e2.x & MESH_SIDE_BIT) != 0u); }\n  let n = side * cn;\n`, "meshEdgeContact's normal");
}

/** meshContacts' module `base` with `pad`'s rows (§15). */
function padContacts(base: string, pad: MeshPad): string {
  if (pad === 'relative') return base;
  let s = base;
  s = replaceOnce(s, '  else if (dist > MESH_DEGENERATE) { n = d / dist; }\n',
    '  else if (dist > MESH_DEGENERATE) {\n    n = d / dist;\n    // On the boundary: last step\'s side for this pair\n    if (pm >= 0 && dot(n, prevManifolds[pm].geo.xyz) < 0.0) { n = -n; }\n  }\n', "the boundary normal");
  s = replaceOnce(s, '  let vel = bodies[v].vel.xyz - (b.x * bodies[t.x].vel.xyz + b.y * bodies[t.y].vel.xyz + b.z * bodies[t.z].vel.xyz);\n  // Found only through the pad: kept while closing\n  if (gap > 0.0 && !(dot(n, vel) < 0.0)) { return; }\n',
    '  let vel = bodies[v].vel.xyz - (b.x * bodies[t.x].vel.xyz + b.y * bodies[t.y].vel.xyz + b.z * bodies[t.z].vel.xyz);\n  // Found only through the relative pad: kept while closing; within the own-travel pad (§15): kept\n  let own = ownPad(bodies[v].vel.xyz, bodies[v].vel.xyz, bodies[t.x].vel.xyz, bodies[t.y].vel.xyz, bodies[t.z].vel.xyz, n);\n  if (gap > 0.0 && !(dot(n, vel) < 0.0) && !(gap <= own)) { return; }\n', "the vertex–triangle filter");
  s = replaceOnce(s, '  let vel = ((1.0 - s) * bodies[a0].vel.xyz + s * bodies[a1].vel.xyz) - ((1.0 - t) * bodies[b0].vel.xyz + t * bodies[b1].vel.xyz);\n  // Found only through the pad: kept while closing\n  if (gap > 0.0 && !(dot(n, vel) < 0.0)) { return; }\n',
    '  let vel = ((1.0 - s) * bodies[a0].vel.xyz + s * bodies[a1].vel.xyz) - ((1.0 - t) * bodies[b0].vel.xyz + t * bodies[b1].vel.xyz);\n  // Found only through the relative pad: kept while closing; within the own-travel pad (§15): kept\n  let own = ownPad(bodies[a0].vel.xyz, bodies[a1].vel.xyz, bodies[b0].vel.xyz, bodies[b1].vel.xyz, bodies[b1].vel.xyz, n);\n  if (gap > 0.0 && !(dot(n, vel) < 0.0) && !(gap <= own)) { return; }\n', "the edge–edge filter");
  return s + OWN_PAD_WGSL;
}

/** A mesh contact's two sides as bodies of a two-body contact, in the solve modules. */
const MESH_POINT_WGSL = /* wgsl */ `
const MESH_BIT = ${MESH_BIT}u;
const MESH_EDGE_BIT = ${MESH_EDGE_BIT}u;

/** Whether manifold mf is a mesh contact (one point whose key has MESH_BIT). */
fn isMesh(mf: Manifold) -> bool {
  return pairCount(mf) == 1u && mf.ids.z < params.contactCapacity && (contacts[mf.ids.z].key & MESH_BIT) != 0u;
}

/** Side A of mesh contact point k on a = mf.ids.x: the vertex (VT), or the point (1 − s) a₀ + s a₁ as a pair body (EE). */
fn meshA(a: u32, k: Contact) -> PairBody {
  if ((k.key & MESH_EDGE_BIT) == 0u) { return pairBody(a); }
  let d = (1.0 - k.rA.x) * pairBody(a).dLin + k.rA.x * pairBody(u32(k.rB.x)).dLin;
  return PairBody(a, vec4f(0.0, 0.0, 0.0, 1.0), d, vec3f(0.0));
}

/** Side B on b = mf.ids.y as a pair body (no turn, the particles' displacements weighted): the point Σ bᵢ tᵢ (VT), or (1 − t) b₀ + t b₁ (EE). */
fn meshB(b: u32, k: Contact) -> PairBody {
  var d: vec3f;
  if ((k.key & MESH_EDGE_BIT) == 0u) {
    d = k.rA.x * pairBody(b).dLin + k.rA.y * pairBody(u32(k.rB.x)).dLin + k.rA.z * pairBody(u32(k.rB.y)).dLin;
  } else {
    d = (1.0 - k.rA.y) * pairBody(b).dLin + k.rA.y * pairBody(u32(k.rB.y)).dLin;
  }
  return PairBody(b, vec4f(0.0, 0.0, 0.0, 1.0), d, vec3f(0.0));
}
`;

function rewrite(code: string, from: string, to: string, what: string): string {
  if (code.includes('const MESH_BIT')) throw new Error(`mesh contact: the module already holds mesh contact (${what})`);
  const parts = code.split(from);
  if (parts.length !== 2) throw new Error(`mesh contact: the module holds ${what} ${parts.length - 1} times, not once; update ./wgsl-mesh-contact.ts`);
  return parts.join(to);
}

/** The particle primal `code` (every other variant applied) with a mesh contact's rows on its four particles. */
export function meshParticlesWGSL(code: string): string {
  const fn = 'fn addParticleContacts(acc: ptr<function, PAcc>, m: u32, i: u32) {\n';
  let s = rewrite(
    code,
    fn,
    MESH_POINT_WGSL +
      `
/** Mesh contact mf's rows on particle i, one of its four: the contact's rows weighted by i's share (VT: 1 for the vertex, −bᵢ for a corner; EE: 1 − s and s on the first edge, −(1 − t) and −t on the second). */
fn addMeshContact(acc: ptr<function, PAcc>, mf: Manifold, i: u32) {
  let k = contacts[mf.ids.z];
  var w: f32;
  if ((k.key & MESH_EDGE_BIT) == 0u) {
    w = select(select(select(-k.rA.z, -k.rA.y, i == u32(k.rB.x)), -k.rA.x, i == mf.ids.y), 1.0, i == mf.ids.x);
  } else {
    w = select(select(select(-k.rA.y, -(1.0 - k.rA.y), i == mf.ids.y), k.rA.x, i == u32(k.rB.x)), 1.0 - k.rA.x, i == mf.ids.x);
  }
  let basis = ${contactBasis('mf.geo.xyz')};
  let ev = evalContact(k, basis, mf.geo.w, meshA(mf.ids.x, k), meshB(mf.ids.y, k), pc.alpha);
  addLinRow(acc, basis[0] * w, k.pen.x, ev.F.x);
  addLinRow(acc, basis[1] * w, k.pen.y, ev.F.y);
  addLinRow(acc, basis[2] * w, k.pen.z, ev.F.z);
}

` + fn,
    'addParticleContacts',
  );
  return s.replace(fn, fn + '  if (isMesh(manifolds[m])) {\n    addMeshContact(acc, manifolds[m], i);\n    return;\n  }\n');
}

/** The built-in solve module `code` (every other variant applied) with a mesh contact's dual update. */
export function meshSolveWGSL(code: string): string {
  const fn = 'fn dualManifold(m: u32) {\n  let mf = manifolds[m];\n';
  return rewrite(
    code,
    fn,
    MESH_POINT_WGSL +
      `
/** Mesh contact mf's dual update (dualManifold's, with the weighted points as bodies A and B; no stick bit: no anchors are kept). */
fn dualMesh(mf: Manifold) {
  let c = mf.ids.z;
  let k = contacts[c];
  let basis = ${contactBasis('mf.geo.xyz')};
  let e = evalContact(k, basis, mf.geo.w, meshA(mf.ids.x, k), meshB(mf.ids.y, k), pc.alpha);
  contacts[c].lam = e.F;
  var pen = k.pen;
  if (e.F.x < 0.0) { pen.x = min(pen.x + params.betaLin * abs(e.C.x), PENALTY_MAX); }
  if (e.frictionScale <= e.bounds) {
    pen.y = min(pen.y + params.betaLin * abs(e.C.y), PENALTY_MAX);
    pen.z = min(pen.z + params.betaLin * abs(e.C.z), PENALTY_MAX);
  }
  contacts[c].pen = pen;
}

` + fn + '  if (isMesh(mf)) {\n    dualMesh(mf);\n    return;\n  }\n',
    'dualManifold',
  );
}

/** The four-endpoint topology kernels `code` (./wgsl-bending.ts bendTopologyWGSL, with aero's and tet's if any) with a mesh contact's four particles. */
export function meshTopologyWGSL(code: string): string {
  if (code.includes('// mesh contact: four particles')) throw new Error("mesh contact: the module already holds mesh contact (endpoints4's last return)");
  let s = rewrite(
    code,
    '  return vec4i(e, -1, -1);\n}\n',
    `  // mesh contact: four particles (the vertex, t₀, then t₁ and t₂ from its point; or a₀, b₀, then a₁ and b₁)
  if (id >= params.jointCount) {
    let mf = contacts[id - params.jointCount];
    if ((mf.ids.w & 15u) == 1u && mf.ids.z < params.contactCapacity && (contactPoints[mf.ids.z].key & ${MESH_BIT}u) != 0u) {
      let k = contactPoints[mf.ids.z];
      return vec4i(e, i32(k.rB.x), i32(k.rB.y));
    }
  }
  return vec4i(e, -1, -1);
}
`,
    "endpoints4's last return",
  );
  // §16: the sort key names the second pair of a mesh contact's particles too, so no two of a particle's rows tie
  s = rewrite(
    s,
    `fn adjKey(b: u32, id: u32) -> vec2u {
  if (id < params.jointCount) { return vec2u(0u, id); }
  let e = endpoints(id);
  let other = select(e.x, e.y, e.x == i32(b));
  return vec2u(u32(other + 2), topoSecondary(id - params.jointCount));
}

fn keyLess(a: vec2u, b: vec2u) -> bool {
  return a.x < b.x || (a.x == b.x && a.y < b.y);
}
`,
    `fn adjKey(b: u32, id: u32) -> vec4u {
  if (id < params.jointCount) { return vec4u(0u, id, 0u, 0u); }
  let e = endpoints(id);
  let other = select(e.x, e.y, e.x == i32(b));
  // A mesh contact: also b₀ and b₁ (edge–edge) or t₀ and t₂ (vertex–triangle), which with the key name the row
  var rest = vec2u(0u);
  let mf = contacts[id - params.jointCount];
  if ((mf.ids.w & 15u) == 1u && mf.ids.z < params.contactCapacity && (contactPoints[mf.ids.z].key & ${MESH_BIT}u) != 0u) {
    rest = vec2u(mf.ids.y, u32(contactPoints[mf.ids.z].rB.y));
  }
  return vec4u(u32(other + 2), topoSecondary(id - params.jointCount), rest);
}

fn keyLess(a: vec4u, b: vec4u) -> bool {
  if (a.x != b.x) { return a.x < b.x; }
  if (a.y != b.y) { return a.y < b.y; }
  if (a.z != b.z) { return a.z < b.z; }
  return a.w < b.w;
}
`,
    'adjKey and keyLess',
  );
  return s;
}
