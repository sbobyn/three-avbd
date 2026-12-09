// Vertex–triangle self-contact on the GPU (STE-3691 S1, docs/SELF_CONTACT_DESIGN.md §3; the CPU reference is
// ../ref/self-contact.ts): opt-in, compiled only once a solver is given mesh contact (GpuSolver3D.setMeshContact).
// A solver without it compiles and dispatches exactly what it did.
//
// Three passes a detecting step, after the narrowphase (CollisionStage3D.encode):
// - meshTravel (its own layout, 4 storage buffers): the most any mesh particle moved last step (|v|·dt), into one
//   of two header words by step parity (the other cleared for the next step), and this step's candidate count reset;
// - meshCandidates (the same layout): one thread a triangle scans the particle grid's cells under its box, grown
//   by the thickness and the pad (or every mesh particle slot, when the box covers more cells), and lists every mesh particle within the pair's thickness plus pad (the most the
//   pair closes in the step at last step's velocities) as a candidate, in a region of the pairs buffer past the
//   broadphase's pairs;
// - meshContacts (the contacts layout less the hull buffer: 8 storage buffers, whatever the solver's): each
//   candidate's closest point, side and rows, warm-started from last step's contact of the same (vertex, triangle),
//   written as a one-point manifold.
// The solve, dual and topology modules take a mesh contact through rewrites of named lines (meshParticlesWGSL,
// meshSolveWGSL, meshTopologyWGSL), as ./wgsl-bending.ts does for its records.
//
// A mesh contact's records (docs/SELF_CONTACT_DESIGN.md §3.4): the manifold's ids are (v, t₀, first, 1 | step << 4)
// and its geo the normal (from the triangle to the vertex) and friction; its one contact point holds the weights
// (b₀, b₁, b₂) in rA, t₁ and t₂ as f32 integers in rB.xy (exact below 2²⁴ bodies), and the key MESH_BIT | side |
// the triangle's index. The rows are a two-body contact's with body B the weighted point Σ bᵢ tᵢ: pairBody of each
// corner, weighted, so the position-precision variant's displacements carry through.
//
// The pairs region: at vec2 index pairCapacity, (count, capacity); from pairCapacity + 1, three vec2 a candidate:
// (v, t₀), (t₁, t₂), (triangle, τ bits).
//
// The mesh buffer (words): a header of MESH_HEADER_WORDS (H_* below), then the meshes (MESH_RANGE_WORDS each: the
// first body, one past the last, τ bits, 0), sorted by first and disjoint, then the triangles (MESH_TRIANGLE_WORDS
// each: three corners as body indices, then the mesh).

import { floorContactPenalty } from './layout.ts';
import { BODY_LIFECYCLE_WGSL, contactBasis, PRELUDE_3D } from './layout.ts';

/** Key bit of a mesh contact's point (bits 0-25 its triangle, 27 its side; 26 is the sensors' and stays 0). */
export const MESH_BIT = 0x40000000;
/** Key bit of a mesh contact whose vertex is on the triangle's back (σ = −1). */
export const MESH_SIDE_BIT = 0x08000000;
/** Key bits holding the triangle's index. */
export const MESH_INDEX_MASK = 0x03ffffff;
/** Header words of the mesh buffer. */
export const MESH_HEADER_WORDS = 16;
export const MESH_RANGE_WORDS = 4;
export const MESH_TRIANGLE_WORDS = 4;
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

const CONSTANTS_WGSL = /* wgsl */ `
const MESH_BIT = ${MESH_BIT}u;
const MESH_SIDE_BIT = ${MESH_SIDE_BIT}u;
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
`;

/** meshTravel and meshCandidates, on their own layout: params, bodies, mesh, grid, pairs. */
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
`;

/**
 * meshContacts, on the contacts layout less the hull buffer (./mesh-contact-stage.ts; its bindings as
 * ./wgsl-collision.ts declares them),
 * with the margin a fraction `marginFraction` of the pair's thickness.
 */
export const meshContactsWGSL = (marginFraction: number): string => /* wgsl */ `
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

/** Last step's contact of vertex v on triangle tri (t₀ its first corner): the manifold, or -1 (./wgsl-collision.ts hashFind, matching the key too). */
fn findMesh(v: u32, t0: u32, tri: u32) -> i32 {
  var h = hash32((v * 0x9e3779b1u) ^ hash32(t0)) & params.hashMask;
  for (var probe = 0u; probe <= params.hashMask; probe++) {
    let s = atomicLoad(&table[h]);
    if (s == 0u) { return -1; }
    let ids = prevManifolds[s - 1u].ids;
    if (ids.x == v && ids.y == t0 && (ids.w & 15u) == 1u && ids.z < params.contactCapacity && (prevContacts[ids.z].key & (MESH_BIT | MESH_INDEX_MASK)) == (MESH_BIT | tri)) { return i32(s - 1u); }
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
  let pm = findMesh(v, t.x, tri);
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

@compute @workgroup_size(64)
fn meshContacts(@builtin(global_invocation_id) gid: vec3u, @builtin(num_workgroups) launched: vec3u) {
  let head = pairs[params.pairCapacity];
  let count = min(head.x, head.y);
  for (var c = gid.x; c < count; c += launched.x * 64u) { meshContact(c); }
}
`;

/** The point Σ bᵢ tᵢ of mesh contact point k on t₀ = mf.ids.y as a body of a two-body contact, in the solve modules. */
const MESH_POINT_WGSL = /* wgsl */ `
const MESH_BIT = ${MESH_BIT}u;

/** Whether manifold mf is a mesh contact (one point whose key has MESH_BIT). */
fn isMesh(mf: Manifold) -> bool {
  return pairCount(mf) == 1u && mf.ids.z < params.contactCapacity && (contacts[mf.ids.z].key & MESH_BIT) != 0u;
}

/** The triangle's point as a pair body: t₀'s index, no turn, the corners' displacements weighted. */
fn meshPoint(t0: u32, k: Contact) -> PairBody {
  let d = k.rA.x * pairBody(t0).dLin + k.rA.y * pairBody(u32(k.rB.x)).dLin + k.rA.z * pairBody(u32(k.rB.y)).dLin;
  return PairBody(t0, vec4f(0.0, 0.0, 0.0, 1.0), d, vec3f(0.0));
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
/** Mesh contact mf's rows on particle i, one of its four: the contact's rows weighted by i's share (1 for the vertex, −bᵢ for a corner). */
fn addMeshContact(acc: ptr<function, PAcc>, mf: Manifold, i: u32) {
  let k = contacts[mf.ids.z];
  let w = select(select(select(-k.rA.z, -k.rA.y, i == u32(k.rB.x)), -k.rA.x, i == mf.ids.y), 1.0, i == mf.ids.x);
  let basis = ${contactBasis('mf.geo.xyz')};
  let ev = evalContact(k, basis, mf.geo.w, pairBody(mf.ids.x), meshPoint(mf.ids.y, k), pc.alpha);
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
/** Mesh contact mf's dual update (dualManifold's, with the weighted point as body B; no stick bit: no anchors are kept). */
fn dualMesh(mf: Manifold) {
  let c = mf.ids.z;
  let k = contacts[c];
  let basis = ${contactBasis('mf.geo.xyz')};
  let e = evalContact(k, basis, mf.geo.w, pairBody(mf.ids.x), meshPoint(mf.ids.y, k), pc.alpha);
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
  return rewrite(
    code,
    '  return vec4i(e, -1, -1);\n}\n',
    `  // mesh contact: four particles (the vertex, t₀, then t₁ and t₂ from its point)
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
}
