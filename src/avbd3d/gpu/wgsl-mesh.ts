// BVH traversal of a static mesh record in the geometry buffer (docs/WORLD_COLLIDERS_DESIGN.md §1.1, STE-3343
// WC-3). The record is what packMeshRecord (./geometry-buffer.ts) writes from cookTriangleMesh
// (../../queries/mesh-cook.ts): a header of 4 vec4s, nodes (2 vec4), triangles (1 vec4), vertices (1 vec4), every
// offset relative to the header, floats bitcast. Everything is in mesh-local space.
//
// A walk is an iterator, not a callback (WGSL has no function pointers): meshBoxWalk starts one for a query box,
// and each meshNextInBox returns the next triangle whose own box touches it (closed boxes: touching faces count),
// or MESH_DONE. The candidates are exactly those of a brute-force scan over every triangle's box, because the
// cook's node bounds are outward-rounded f32 that contain their triangles (the CPU twin is meshBoxCandidates).
//
// Stack. Only right children wait on the stack (the left one is visited at once), so a tree of depth d needs d
// entries; the cook refuses a depth past MESH_STACK. A deeper (malformed) tree is walked as far as the stack
// allows: the subtrees that did not fit are skipped and MESH_WALK_STACK is set in the walk's `flags`, never
// silently. A node index past the record, a leaf past its triangles, or more node visits than the tree has
// nodes (a cycle) stop the walk with MESH_WALK_BAD.
//
// Not included in any module unless asked: no default shader changes. The buffer's variable name is a
// parameter (`geometry` in the geometry modules, `hulls` where an existing layout binds the same buffer).
//
// Heightfields (STE-3343 WC-8): with `heightfields`, the walk also answers for a heightfield record (its header's
// kind), through ./wgsl-heightfield.ts: meshBoxWalk starts a cell walk, meshNextInBox returns its candidates,
// meshTriangle gives a triangle's corner ids and flags computed from the grid, meshVertex a sample. Without it
// the text is exactly what it was.

import { makeHeightfieldWGSL } from './wgsl-heightfield.ts';

/** The walk's stack, in node indices: the deepest tree it walks whole (the cook refuses deeper ones). */
export const MESH_STACK = 32;
/** Walk flags: a subtree was skipped because the stack was full; the record was malformed. */
export const MESH_WALK_STACK = 1;
export const MESH_WALK_BAD = 2;

/** The walk's WGSL over the `array<vec4u>` named `buffer` (declared by the including module); `heightfields` adds the heightfield records' walk. */
export const makeMeshWalkWGSL = (buffer = 'geometry', heightfields = false): string => /* wgsl */ `
const MESH_STACK = ${MESH_STACK}u;
const MESH_DONE = 0xffffffffu;
const MESH_WALK_STACK = ${MESH_WALK_STACK}u;
const MESH_WALK_BAD = ${MESH_WALK_BAD}u;

/** A walk over one mesh record (see wgsl-mesh.ts). */
struct MeshWalk {
  stack: array<u32, ${MESH_STACK}>,
  sp: u32,
  /** The node to visit next, or MESH_DONE: take one from the stack. */
  node: u32,
  /** The current leaf's triangles still to test, [tri, triEnd). */
  tri: u32,
  triEnd: u32,
  /** MESH_WALK_STACK | MESH_WALK_BAD. */
  flags: u32,
  /** Nodes visited, and the most stack entries held at once. */
  visits: u32,
  deepest: u32,
  /** Absolute vec4 offsets of node 0, triangle 0 and vertex 0, and the record's counts. */
  nodes: u32,
  tris: u32,
  verts: u32,
  nodeCount: u32,
  triCount: u32,
  vertCount: u32,
  lo: vec3f,
  hi: vec3f,${heightfields ? `
  /** A heightfield record's walk (on: the record is one). */
  hf: HfWalk,` : ''}
}
${heightfields ? makeHeightfieldWGSL(buffer) : ''}
/** A walk over the mesh whose header is at vec4 \`h\`, for the closed box [lo, hi] (mesh-local). */
fn meshBoxWalk(h: u32, lo: vec3f, hi: vec3f) -> MeshWalk {
  let h0 = ${buffer}[h];
  let h1 = ${buffer}[h + 1u];
  var w: MeshWalk;
  w.sp = 0u;
  w.node = select(MESH_DONE, 0u, h0.z > 0u);
  w.tri = 0u;
  w.triEnd = 0u;
  w.flags = 0u;
  w.visits = 0u;
  w.deepest = 0u;
  w.nodes = h + h1.x;
  w.tris = h + h1.y;
  w.verts = h + h1.z;
  w.nodeCount = h0.z;
  w.triCount = h0.y;
  w.vertCount = h0.w;
  w.lo = lo;
  w.hi = hi;${heightfields ? `
  w.hf.on = false;
  if (h0.x == HEIGHTFIELD_KIND) {
    w.node = MESH_DONE;
    w.hf = hfBoxWalk(h, lo, hi);
    w.flags = hfWalkFlags(w.hf);
  }` : ''}
  return w;
}

fn meshBoxesTouch(a0: vec3f, a1: vec3f, b0: vec3f, b1: vec3f) -> bool {
  return all(a0 <= b1) && all(b0 <= a1);
}

/** Triangle \`t\` of the walk's mesh: vertex indices and flags (mesh-cook.ts TRI_*). */
fn meshTriangle(w: ptr<function, MeshWalk>, t: u32) -> vec4u {${heightfields ? `
  if ((*w).hf.on) { return hfTriangle(w, t); }` : ''}
  return ${buffer}[(*w).tris + t];
}

/** Vertex \`v\` of the walk's mesh (mesh-local). */
fn meshVertex(w: ptr<function, MeshWalk>, v: u32) -> vec3f {${heightfields ? `
  if ((*w).hf.on) { return hfVertex(w, v); }` : ''}
  return bitcast<vec3f>(${buffer}[(*w).verts + v].xyz);
}

/** The next triangle whose own box touches the walk's box, or MESH_DONE. */
fn meshNextInBox(w: ptr<function, MeshWalk>) -> u32 {${heightfields ? `
  if ((*w).hf.on) { return hfNextInBox(w); }` : ''}
  loop {
    if ((*w).tri < (*w).triEnd) {
      let t = (*w).tri;
      (*w).tri = t + 1u;
      let tv = ${buffer}[(*w).tris + t];
      if (max(tv.x, max(tv.y, tv.z)) >= (*w).vertCount) {
        (*w).flags |= MESH_WALK_BAD;
        continue;
      }
      let a = meshVertex(w, tv.x);
      let b = meshVertex(w, tv.y);
      let c = meshVertex(w, tv.z);
      if (meshBoxesTouch(min(a, min(b, c)), max(a, max(b, c)), (*w).lo, (*w).hi)) { return t; }
      continue;
    }
    if ((*w).node == MESH_DONE) {
      if ((*w).sp == 0u) { return MESH_DONE; }
      (*w).sp -= 1u;
      (*w).node = (*w).stack[(*w).sp];
    }
    let n = (*w).node;
    (*w).node = MESH_DONE;
    (*w).visits += 1u;
    if (n >= (*w).nodeCount || (*w).visits > (*w).nodeCount) {
      (*w).flags |= MESH_WALK_BAD;
      (*w).sp = 0u;
      return MESH_DONE;
    }
    let lo = ${buffer}[(*w).nodes + 2u * n];
    let hi = ${buffer}[(*w).nodes + 2u * n + 1u];
    if (!meshBoxesTouch(bitcast<vec3f>(lo.xyz), bitcast<vec3f>(hi.xyz), (*w).lo, (*w).hi)) { continue; }
    if (hi.w == 0u) {
      // An inner node: its children are lo.w and lo.w + 1; the left now, the right later
      if ((*w).sp < MESH_STACK) {
        (*w).stack[(*w).sp] = lo.w + 1u;
        (*w).sp += 1u;
        (*w).deepest = max((*w).deepest, (*w).sp);
      } else {
        (*w).flags |= MESH_WALK_STACK;
      }
      (*w).node = lo.w;
    } else if (lo.w >= (*w).triCount || hi.w > (*w).triCount - lo.w) {
      (*w).flags |= MESH_WALK_BAD;
    } else {
      (*w).tri = lo.w;
      (*w).triEnd = lo.w + hi.w;
    }
  }
}
`;

/**
 * Test-only candidate dump (WC-3, design case 1): per query box, every triangle meshNextInBox returns. Two
 * entry points over one layout: `meshCount` writes each query's count, walk flags and deepest stack; the host
 * turns the counts into starts; `meshDump` writes the triangles from each start. Not used by the library.
 *
 * Layout: 0 params (uniform: query count), 1 geometry (read), 2 queries (read: 2 vec4 each, lo xyz + header
 * offset, hi xyz + 0), 3 results (read-write: 4 u32 each, count, flags, deepest, visits), 4 starts (read),
 * 5 out (read-write).
 */
export const meshCandidatesWGSL = /* wgsl */ `
struct DumpParams { queries: u32, pad0: u32, pad1: u32, pad2: u32 }
@group(0) @binding(0) var<uniform> params: DumpParams;
@group(0) @binding(1) var<storage, read> geometry: array<vec4u>;
@group(0) @binding(2) var<storage, read> queries: array<vec4u>;
@group(0) @binding(3) var<storage, read_write> results: array<vec4u>;
@group(0) @binding(4) var<storage, read> starts: array<u32>;
@group(0) @binding(5) var<storage, read_write> out: array<u32>;
${makeMeshWalkWGSL('geometry')}
fn queryWalk(q: u32) -> MeshWalk {
  let a = queries[2u * q];
  let b = queries[2u * q + 1u];
  return meshBoxWalk(a.w, bitcast<vec3f>(a.xyz), bitcast<vec3f>(b.xyz));
}

@compute @workgroup_size(64)
fn meshCount(@builtin(global_invocation_id) id: vec3u) {
  let q = id.x;
  if (q >= params.queries) { return; }
  var w = queryWalk(q);
  var n = 0u;
  loop {
    if (meshNextInBox(&w) == MESH_DONE) { break; }
    n += 1u;
  }
  results[q] = vec4u(n, w.flags, w.deepest, w.visits);
}

@compute @workgroup_size(64)
fn meshDump(@builtin(global_invocation_id) id: vec3u) {
  let q = id.x;
  if (q >= params.queries) { return; }
  var w = queryWalk(q);
  var at = starts[q];
  loop {
    let t = meshNextInBox(&w);
    if (t == MESH_DONE) { break; }
    out[at] = t;
    at += 1u;
  }
}
`;

/**
 * The nearest hit of a ray on a mesh record (WC-4, the raycast variant), both sides, as the CPU's
 * meshRayClosest: `meshRayHit(h, o, d, tMax)` in mesh-local space returns the distance (-1: none), the
 * triangle and its face normal turned against the ray. Same stack rule as the box walk; subtrees past the
 * stack are skipped (the cook refuses trees that deep). Include makeMeshWalkWGSL first (its constants).
 */
export const makeMeshRayWGSL = (buffer = 'geometry'): string => /* wgsl */ `
struct MeshRayHit { t: f32, tri: u32, n: vec3f }

fn meshRaySlab(o: vec3f, inv: vec3f, tMax: f32, lo: vec3f, hi: vec3f) -> bool {
  let t0 = (lo - o) * inv;
  let t1 = (hi - o) * inv;
  let near = max(max(min(t0.x, t1.x), min(t0.y, t1.y)), max(min(t0.z, t1.z), 0.0));
  let far = min(min(max(t0.x, t1.x), max(t0.y, t1.y)), min(max(t0.z, t1.z), tMax));
  return near <= far;
}

fn meshRayHit(h: u32, o: vec3f, d: vec3f, tMax: f32) -> MeshRayHit {
  var best = MeshRayHit(-1.0, 0u, vec3f(0.0));
  let h0 = ${buffer}[h];
  let h1 = ${buffer}[h + 1u];
  let nodes = h + h1.x;
  let tris = h + h1.y;
  let verts = h + h1.z;
  if (h0.z == 0u) { return best; }
  // A safe reciprocal, never infinite: a component below 1e-30 in size counts as ±1e-30 (its slab is then all or nothing)
  let safe = select(d, select(vec3f(1.0e-30), vec3f(-1.0e-30), d < vec3f(0.0)), abs(d) < vec3f(1.0e-30));
  let inv = vec3f(1.0) / safe;
  var limit = tMax;
  var stack: array<u32, ${MESH_STACK}>;
  var sp = 0u;
  var node = 0u;
  var visits = 0u;
  loop {
    visits += 1u;
    if (node >= h0.z || visits > h0.z) { break; }
    let lo = ${buffer}[nodes + 2u * node];
    let hi = ${buffer}[nodes + 2u * node + 1u];
    var next = MESH_DONE;
    if (meshRaySlab(o, inv, limit, bitcast<vec3f>(lo.xyz), bitcast<vec3f>(hi.xyz))) {
      if (hi.w == 0u) {
        if (sp < MESH_STACK) { stack[sp] = lo.w + 1u; sp += 1u; }
        next = lo.w;
      } else {
        for (var t = lo.w; t < min(lo.w + hi.w, h0.y); t++) {
          let tv = ${buffer}[tris + t];
          let a = bitcast<vec3f>(${buffer}[verts + tv.x].xyz);
          let e1 = bitcast<vec3f>(${buffer}[verts + tv.y].xyz) - a;
          let e2 = bitcast<vec3f>(${buffer}[verts + tv.z].xyz) - a;
          // Möller–Trumbore, both sides
          let p = cross(d, e2);
          let det = dot(e1, p);
          if (det == 0.0) { continue; }
          let id = 1.0 / det;
          let s = o - a;
          let u = dot(s, p) * id;
          if (u < 0.0 || u > 1.0) { continue; }
          let q = cross(s, e1);
          let v = dot(d, q) * id;
          if (v < 0.0 || u + v > 1.0) { continue; }
          let tt = dot(e2, q) * id;
          if (tt >= 0.0 && tt <= limit && (best.t < 0.0 || tt < best.t || (tt == best.t && t < best.tri))) {
            let n = normalize(cross(e1, e2));
            best = MeshRayHit(tt, t, select(n, -n, dot(n, d) > 0.0));
            limit = tt;
          }
        }
      }
    }
    if (next == MESH_DONE) {
      if (sp == 0u) { break; }
      sp -= 1u;
      next = stack[sp];
    }
    node = next;
  }
  return best;
}
`;
