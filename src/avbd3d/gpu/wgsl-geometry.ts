// The geometry contact path (docs/WORLD_COLLIDERS_DESIGN.md §4.3, STE-3343 WC-4): pairs with a geometry body
// (a static mesh so far) never reach the contacts module. The routing broadphase variant (wgsl-collision.ts
// makeBroadphaseWGSL, `geometry`) puts them at the top of the pair buffer, from pairCapacity - 1 down, counted
// in C_GEOMETRY_PAIRS; then, compiled and dispatched only in a solver that has had a geometry body:
//
//   geometryPairArgs  (args layout below, 1 thread): the geometry pairs' dispatch, and C_PAIRS clamped so the
//                     ordinary narrowphase never reads a geometry slot (the two regions met: pairs overflow);
//   geometryContacts  (geometry layout, one thread a geometry pair): the BVH walk (wgsl-mesh.ts), sphere and
//                     particle against each candidate triangle (other shapes: WC-5, WC-6), one-sided triangles,
//                     active edges, up to GEOMETRY_SLOTS manifolds a pair by normal, written to the staging
//                     buffer as world-space points;
//   stagedArgs        (args layout, 1 thread): the staged manifolds' dispatch;
//   emitStaged        (the contacts layout, the staging buffer bound where the pairs are): manifold and
//                     contact reservation, warm start from the previous manifold of the pair whose normal is
//                     nearest (within the merge angle), C(x-), exactly as the narrowphase writes them.
//
// Layouts (storage buffers): geometry 5 (bodies, pairs, geometry, staging, counters), args 2 (counters, the
// geometry args), emit = the contacts layout (8, 9 with native hulls). None is added to an existing layout.
//
// Staged manifold, STAGED_VEC4S vec4 (u32, floats bitcast): a, b (a > b), count, flags (bit 0: speculative);
// normal B to A xyz, friction; then per point: point on A (world) xyz, key; point on B (world) xyz, 0.
// Keys: (triangle << 5) | feature | SDF_ROLLING_BIT (sphere and particle contacts roll, as capsules' do),
// feature 1 face, 2 + k edge k (corner k to k + 1), 5 + k vertex k. Bits 0-25 hold it (2^21 triangles).
// C_STAGED counts staged manifolds in bits 0-23; bits 24-26 report truncated work (STAGED_TRIANGLE_CAP, the
// pair tested GEOMETRY_TRIANGLE_CAP triangles and dropped the rest; STAGED_SLOTS, a fifth normal merged into
// the nearest slot; STAGED_WALK, a walk flag) without marking the step as an overflow; a full staging buffer
// is an overflow (OVERFLOW_GEOMETRY), as full contact storage is.

import { TRI_ACTIVE_EDGE_0, TRI_ACTIVE_VERTEX_0, TRI_DOUBLE_SIDED } from '../../queries/mesh-cook.ts';
import { GEOMETRY_KIND, MESH_FLAG_DOUBLE_SIDED } from './geometry-buffer.ts';
import { C_GEOMETRY_PAIRS, C_STAGED, OVERFLOW_GEOMETRY, PRELUDE_3D, SHAPE_GEOMETRY, SHAPE_PARTICLE } from './layout.ts';
import { makeMeshWalkWGSL } from './wgsl-mesh.ts';

/** Vec4s a staged manifold takes: two of header, two per point. */
export const STAGED_POINTS = 8;
export const STAGED_VEC4S = 2 + 2 * STAGED_POINTS;
/** Manifolds (normals) a geometry pair keeps (decision 11). */
export const GEOMETRY_SLOTS = 4;
/** Triangles one geometry pair tests; the rest are dropped and reported (STAGED_TRIANGLE_CAP). */
export const GEOMETRY_TRIANGLE_CAP = 64;
/** Normals within this cosine share a manifold (5 degrees, the cook's default edge angle). */
export const GEOMETRY_MERGE_COS = Math.cos((5 * Math.PI) / 180);
/** One-sided triangles keep a body whose centre is at most this far behind (or its own radius, if less). */
export const GEOMETRY_THICKNESS = 0.1;
/** C_STAGED: the count's bits, and the truncation reports above them. */
export const STAGED_MASK = 0xffffff;
export const STAGED_TRIANGLE_CAP = 1 << 24;
export const STAGED_SLOTS = 1 << 25;
export const STAGED_WALK = 1 << 26;
/** Feature codes in a geometry contact key's bits 0-4, and the triangle's shift. */
export const GEOMETRY_FACE = 1;
export const GEOMETRY_EDGE_0 = 2;
export const GEOMETRY_VERTEX_0 = 5;
export const GEOMETRY_KEY_SHIFT = 5;
/** Geometry-args buffer words: geometryContacts' dispatch triple, then emitStaged's. */
export const GEOMETRY_ARGS_WORDS = 8;

const CONSTANTS = /* wgsl */ `
const SHAPE_PARTICLE = ${SHAPE_PARTICLE}.0;
const SHAPE_GEOMETRY = ${SHAPE_GEOMETRY}.0;
const C_GEOMETRY_PAIRS = ${C_GEOMETRY_PAIRS}u;
const C_STAGED = ${C_STAGED}u;
const OVERFLOW_GEOMETRY = ${OVERFLOW_GEOMETRY}u;
const STAGED_VEC4S = ${STAGED_VEC4S}u;
const STAGED_MASK = ${STAGED_MASK}u;
const GEOMETRY_MERGE_COS = ${GEOMETRY_MERGE_COS};
`;

/** geometryPairArgs and stagedArgs: params (uniform), counters, the geometry args (both read-write). */
export const geometryArgsWGSL = /* wgsl */ `
${PRELUDE_3D}${CONSTANTS}
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read_write> counters: array<atomic<u32>>;
@group(0) @binding(2) var<storage, read_write> gargs: array<u32>;

@compute @workgroup_size(1)
fn geometryPairArgs() {
  let cap = params.pairCapacity;
  let g = min(atomicLoad(&counters[C_GEOMETRY_PAIRS]), cap);
  // The ordinary pairs grow up from 0, the geometry pairs down from the top: where they met, slots were
  // written twice (pairs overflow). The narrowphase then stops below the geometry region.
  if (atomicLoad(&counters[C_PAIRS]) > cap - g) {
    atomicOr(&counters[C_OVERFLOW], 1u);
    atomicStore(&counters[C_PAIRS], cap - g);
  }
  gargs[0] = min(groupsFor(g), 65535u);
  gargs[1] = 1u;
  gargs[2] = 1u;
}

@compute @workgroup_size(1)
fn stagedArgs() {
  gargs[3] = min(groupsFor(atomicLoad(&counters[C_STAGED]) & STAGED_MASK), 65535u);
  gargs[4] = 1u;
  gargs[5] = 1u;
}
`;

/**
 * geometryContacts: params (uniform), bodies, pairs, geometry (read), staging, counters (read-write). With
 * `heightfields` (a solver that has had a heightfield, STE-3343 WC-8), heightfield records are walked too
 * (makeMeshWalkWGSL's heightfield variant: the same triangle tests, slots and staging); without, the text is
 * the static meshes' module as it was.
 */
export const makeGeometryContactsWGSL = (heightfields = false): string => /* wgsl */ `
${PRELUDE_3D}${CONSTANTS}
const MESH_KIND = ${GEOMETRY_KIND.MESH}u;
const MESH_FLAG_DOUBLE_SIDED = ${MESH_FLAG_DOUBLE_SIDED}u;
const TRI_ACTIVE_EDGE_0 = ${TRI_ACTIVE_EDGE_0}u;
const TRI_ACTIVE_VERTEX_0 = ${TRI_ACTIVE_VERTEX_0}u;
const TRI_DOUBLE_SIDED = ${TRI_DOUBLE_SIDED}u;
const GEOMETRY_SLOTS = ${GEOMETRY_SLOTS}u;
const GEOMETRY_TRIANGLE_CAP = ${GEOMETRY_TRIANGLE_CAP}u;
const GEOMETRY_THICKNESS = ${GEOMETRY_THICKNESS};
const GEOMETRY_FACE = ${GEOMETRY_FACE}u;
const GEOMETRY_EDGE_0 = ${GEOMETRY_EDGE_0}u;
const GEOMETRY_VERTEX_0 = ${GEOMETRY_VERTEX_0}u;
const GEOMETRY_KEY_SHIFT = ${GEOMETRY_KEY_SHIFT}u;
const STAGED_TRIANGLE_CAP = ${STAGED_TRIANGLE_CAP}u;
const STAGED_SLOTS = ${STAGED_SLOTS}u;
const STAGED_WALK = ${STAGED_WALK}u;

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> bodies: array<Body>;
@group(0) @binding(2) var<storage, read> pairs: array<vec2u>;
@group(0) @binding(3) var<storage, read> geometry: array<vec4u>;
@group(0) @binding(4) var<storage, read_write> staging: array<vec4u>;
@group(0) @binding(5) var<storage, read_write> counters: array<atomic<u32>>;
${makeMeshWalkWGSL('geometry', heightfields)}
fn isGeometry(i: u32) -> bool {
  return bodies[i].angVel.w < SHAPE_GEOMETRY + 0.5;
}

/** A sphere (centre p, radius R) against one triangle, mesh-local: n from the triangle towards the centre. */
struct TriHit {
  hit: bool,
  n: vec3f,
  depth: f32,
  onTri: vec3f,
  feature: u32,
}

/**
 * The closest point of triangle (a, b, c) to p and its region (Ericson, Real-Time Collision Detection 5.1.5):
 * GEOMETRY_FACE, GEOMETRY_EDGE_0 + k (corner k to k + 1), GEOMETRY_VERTEX_0 + k, in .w as a float.
 */
fn closestOnTriangle(p: vec3f, a: vec3f, b: vec3f, c: vec3f) -> vec4f {
  let ab = b - a;
  let ac = c - a;
  let ap = p - a;
  let d1 = dot(ab, ap);
  let d2 = dot(ac, ap);
  if (d1 <= 0.0 && d2 <= 0.0) { return vec4f(a, f32(GEOMETRY_VERTEX_0)); }
  let bp = p - b;
  let d3 = dot(ab, bp);
  let d4 = dot(ac, bp);
  if (d3 >= 0.0 && d4 <= d3) { return vec4f(b, f32(GEOMETRY_VERTEX_0 + 1u)); }
  let vc = d1 * d4 - d3 * d2;
  if (vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0) { return vec4f(a + ab * (d1 / (d1 - d3)), f32(GEOMETRY_EDGE_0)); }
  let cp = p - c;
  let d5 = dot(ab, cp);
  let d6 = dot(ac, cp);
  if (d6 >= 0.0 && d5 <= d6) { return vec4f(c, f32(GEOMETRY_VERTEX_0 + 2u)); }
  let vb = d5 * d2 - d1 * d6;
  if (vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0) { return vec4f(a + ac * (d2 / (d2 - d6)), f32(GEOMETRY_EDGE_0 + 2u)); }
  let va = d3 * d6 - d5 * d4;
  if (va <= 0.0 && d4 - d3 >= 0.0 && d5 - d6 >= 0.0) { return vec4f(b + (c - b) * ((d4 - d3) / ((d4 - d3) + (d5 - d6))), f32(GEOMETRY_EDGE_0 + 1u)); }
  let denom = 1.0 / (va + vb + vc);
  return vec4f(a + ab * (vb * denom) + ac * (vc * denom), f32(GEOMETRY_FACE));
}

/**
 * Sphere against triangle (WORLD_COLLIDERS_DESIGN §1.3-§1.5): one-sided unless the triangle or mesh is
 * double-sided (then the side the centre is on); a centre more than \`thickness\` behind is let go. On the face,
 * or on an inactive edge or vertex, the normal is the face normal and the depth is measured along it (the
 * point on the triangle is the centre's projection on its plane): a coplanar seam never tilts a contact.
 * On an active edge or vertex the normal runs from the closest point to the centre.
 */
fn sphereTriangle(p: vec3f, R: f32, thickness: f32, a: vec3f, b: vec3f, c: vec3f, flags: u32, meshDouble: bool) -> TriHit {
  var out: TriHit;
  let cr = cross(b - a, c - a);
  let len = length(cr);
  if (!(len > 0.0)) { return out; }
  var nf = cr / len;
  var s = dot(p - a, nf);
  if ((meshDouble || (flags & TRI_DOUBLE_SIDED) != 0u) && s < 0.0) {
    nf = -nf;
    s = -s;
  }
  if (s < -thickness || s > R) { return out; }
  let closest = closestOnTriangle(p, a, b, c);
  let feature = u32(closest.w + 0.5);
  let d = p - closest.xyz;
  let dist = length(d);
  if (dist > R) { return out; }
  var isActive = false;
  if (feature >= GEOMETRY_VERTEX_0) { isActive = (flags & (TRI_ACTIVE_VERTEX_0 << (feature - GEOMETRY_VERTEX_0))) != 0u; }
  else if (feature >= GEOMETRY_EDGE_0) { isActive = (flags & (TRI_ACTIVE_EDGE_0 << (feature - GEOMETRY_EDGE_0))) != 0u; }
  out.hit = true;
  out.feature = feature;
  if (!isActive || dist <= 1.0e-6 * R) {
    out.n = nf;
    out.depth = R - s;
    out.onTri = p - nf * s;
  } else {
    out.n = d / dist;
    out.depth = R - dist;
    out.onTri = closest.xyz;
  }
  return out;
}

@compute @workgroup_size(64)
fn geometryContacts(@builtin(global_invocation_id) gid: vec3u) {
  let cap = params.pairCapacity;
  let k = gid.x;
  if (k >= min(atomicLoad(&counters[C_GEOMETRY_PAIRS]), cap)) { return; }
  let pr = pairs[cap - 1u - k];
  let ga = isGeometry(pr.x);
  // (An ordinary pair that took this slot when the regions met, or no geometry body at all: not ours)
  if (ga == isGeometry(pr.y)) { return; }
  let m = select(pr.y, pr.x, ga);
  let o = select(pr.x, pr.y, ga);
  let shape = bodies[o].angVel.w;
  let particle = shape == SHAPE_PARTICLE;
  // Spheres and particles only (capsules, boxes and hulls against meshes: WC-5, WC-6)
  if (!(shape == SHAPE_SPHERE || particle)) { return; }
  let h = u32(SHAPE_GEOMETRY - bodies[m].angVel.w + 0.5);
  let h1 = geometry[h + 1u];
  if (geometry[h].x != MESH_KIND${heightfields ? ' && geometry[h].x != HEIGHTFIELD_KIND' : ''}) { return; }
  let r = bodies[o].size.x * 0.5;
  // A speculative particle (Params.up.w, particles only) is detected with its radius grown by the distance
  let pad = select(0.0, params.up.w, particle && params.up.w > 0.0 && bodies[o].size.w > 0.0);
  let R = r + pad;
  let qm = bodies[m].rot;
  let cm = bodies[m].pos.xyz;
  let p = qrotate(qconj(qm), bodies[o].pos.xyz - cm);
  let thickness = min(r, GEOMETRY_THICKNESS);
  let meshDouble = (h1.w & MESH_FLAG_DOUBLE_SIDED) != 0u;

  var sn: array<vec3f, ${GEOMETRY_SLOTS}>;
  var sd: array<f32, ${GEOMETRY_SLOTS}>;
  var sp: array<vec3f, ${GEOMETRY_SLOTS}>;
  var sk: array<u32, ${GEOMETRY_SLOTS}>;
  var slots = 0u;
  var report = 0u;
  var tested = 0u;
  var walk = meshBoxWalk(h, p - vec3f(R), p + vec3f(R));
  loop {
    let t = meshNextInBox(&walk);
    if (t == MESH_DONE) { break; }
    if (tested >= GEOMETRY_TRIANGLE_CAP) {
      report |= STAGED_TRIANGLE_CAP;
      break;
    }
    tested += 1u;
    let tv = meshTriangle(&walk, t);
    let hit = sphereTriangle(p, R, thickness, meshVertex(&walk, tv.x), meshVertex(&walk, tv.y), meshVertex(&walk, tv.z), tv.w, meshDouble);
    if (!hit.hit) { continue; }
    let key = (t << GEOMETRY_KEY_SHIFT) | hit.feature | SDF_ROLLING_BIT;
    // The slot of the nearest normal; a new one past the merge angle while there is room
    var best = 0u;
    var bestDot = -2.0;
    for (var i = 0u; i < slots; i++) {
      let d = dot(sn[i], hit.n);
      if (d > bestDot) { bestDot = d; best = i; }
    }
    if (slots == 0u || (bestDot < GEOMETRY_MERGE_COS && slots < GEOMETRY_SLOTS)) {
      sn[slots] = hit.n; sd[slots] = hit.depth; sp[slots] = hit.onTri; sk[slots] = key;
      slots += 1u;
      continue;
    }
    if (bestDot < GEOMETRY_MERGE_COS) { report |= STAGED_SLOTS; }
    // A sphere touches each normal once: the deepest contact speaks for its slot (ties: the lower key)
    if (hit.depth > sd[best] || (hit.depth == sd[best] && key < sk[best])) {
      sn[best] = hit.n; sd[best] = hit.depth; sp[best] = hit.onTri; sk[best] = key;
    }
  }
  if (walk.flags != 0u) { report |= STAGED_WALK; }
  if (report != 0u) { atomicOr(&counters[C_STAGED], report); }
  if (slots == 0u) { return; }

  let capacity = arrayLength(&staging) / STAGED_VEC4S;
  let a = max(pr.x, pr.y);
  let b = min(pr.x, pr.y);
  let sphereIsA = o == a;
  let friction = sqrt(bodies[a].pos.w * bodies[b].pos.w);
  let centre = bodies[o].pos.xyz;
  for (var i = 0u; i < slots; i++) {
    let s = atomicAdd(&counters[C_STAGED], 1u) & STAGED_MASK;
    if (s >= capacity) {
      atomicOr(&counters[C_OVERFLOW], OVERFLOW_GEOMETRY);
      return;
    }
    let n = qrotate(qm, sn[i]);
    let onSphere = centre - n * r;
    let onMesh = cm + qrotate(qm, sp[i]);
    let at = s * STAGED_VEC4S;
    staging[at] = vec4u(a, b, 1u, select(0u, 1u, pad > 0.0));
    staging[at + 1u] = bitcast<vec4u>(vec4f(select(-n, n, sphereIsA), friction));
    staging[at + 2u] = vec4u(bitcast<vec3u>(select(onMesh, onSphere, sphereIsA)), sk[i]);
    staging[at + 3u] = vec4u(bitcast<vec3u>(select(onSphere, onMesh, sphereIsA)), 0u);
  }
}
`;

/** The static meshes' geometryContacts module (no heightfields). */
export const geometryContactsWGSL = makeGeometryContactsWGSL();

/**
 * emitStaged, on the contacts layout (bindings as the contacts module's, the staging buffer at binding 2 in
 * place of the pairs, read-only). The text of the contacts module is not touched: this is its own module.
 */
export const emitStagedWGSL = /* wgsl */ `
${PRELUDE_3D}${CONSTANTS}
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> bodies: array<Body>;
@group(0) @binding(2) var<storage, read> staging: array<vec4u>;
@group(0) @binding(3) var<storage, read_write> contacts: array<Contact>;
@group(0) @binding(4) var<storage, read> prevContacts: array<Contact>;
@group(0) @binding(5) var<storage, read_write> manifolds: array<Manifold>;
@group(0) @binding(6) var<storage, read> prevManifolds: array<Manifold>;
@group(0) @binding(7) var<storage, read_write> table: array<atomic<u32>>;
@group(0) @binding(8) var<storage, read_write> counters: array<atomic<u32>>;

fn pairHash(a: u32, b: u32) -> u32 {
  return hash32((a * 0x9e3779b1u) ^ hash32(b));
}

/** As the contacts module's (FLAG_MASS_PENALTY). */
fn contactPenaltyMin(a: u32, b: u32) -> f32 {
  if ((params.flags & FLAG_MASS_PENALTY) == 0u) { return PENALTY_MIN; }
  let mA = select(bodies[a].size.w, 3.4e38, bodies[a].size.w <= 0.0);
  let mB = select(bodies[b].size.w, 3.4e38, bodies[b].size.w <= 0.0);
  return clamp(min(mA, mB) / (params.dt * params.dt), PENALTY_MIN, PENALTY_MAX);
}

fn isGeometry(i: u32) -> bool {
  return bodies[i].angVel.w < SHAPE_GEOMETRY + 0.5;
}

/**
 * Last step's manifold of (a, b) whose normal is nearest n, within the merge angle, or -1. A geometry pair
 * has several manifolds, all inserted on the pair's probe chain (hashInsert): the chain is walked to its end.
 */
fn previousManifold(a: u32, b: u32, n: vec3f) -> i32 {
  var found = -1;
  var best = GEOMETRY_MERGE_COS;
  var h = pairHash(a, b) & params.hashMask;
  for (var probe = 0u; probe <= params.hashMask; probe++) {
    let v = atomicLoad(&table[h]);
    if (v == 0u) { break; }
    let prev = prevManifolds[v - 1u];
    if (prev.ids.x == a && prev.ids.y == b) {
      let d = dot(prev.geo.xyz, n);
      if (d >= best) { best = d; found = i32(v - 1u); }
    }
    h = (h + 1u) & params.hashMask;
  }
  return found;
}

@compute @workgroup_size(64)
fn emitStaged(@builtin(global_invocation_id) gid: vec3u) {
  let s = gid.x;
  if (s >= min(atomicLoad(&counters[C_STAGED]) & STAGED_MASK, arrayLength(&staging) / STAGED_VEC4S)) { return; }
  let at = s * STAGED_VEC4S;
  let head = staging[at];
  let a = head.x;
  let b = head.y;
  let count = min(head.z, ${STAGED_POINTS}u);
  let geo = bitcast<vec4f>(staging[at + 1u]);
  let n = geo.xyz;
  let m = atomicAdd(&counters[C_MANIFOLDS], 1u);
  if (m >= params.manifoldCapacity) {
    atomicOr(&counters[C_OVERFLOW], 4u);
    return;
  }
  let base = atomicAdd(&counters[C_CONTACTS], count);
  var kept = count;
  if (base + count > params.contactCapacity) {
    atomicOr(&counters[C_OVERFLOW], 2u);
    kept = 0u;
  }
  manifolds[m] = Manifold(vec4u(a, b, base, kept | (params.step << 4u)), geo);
  if (kept == 0u) { return; }

  let pA = bodies[a].pos.xyz;
  let qA = bodies[a].rot;
  let pB = bodies[b].pos.xyz;
  let qB = bodies[b].rot;
  let basis = orthonormal(n);
  var prevFirst = 0u;
  var prevCount = 0u;
  let pm = previousManifold(a, b, n);
  if (pm >= 0) {
    prevFirst = prevManifolds[pm].ids.z;
    prevCount = pairCount(prevManifolds[pm]);
  }
  let matchNearest = (params.flags & FLAG_MATCH_NEAREST) != 0u;
  // The non-geometry body's smallest side (a mesh's box can be flat)
  let other = select(a, b, isGeometry(a));
  let minSide = min(min(bodies[other].size.x, bodies[other].size.y), bodies[other].size.z);
  let penaltyMin = contactPenaltyMin(a, b);
  let speculative = (head.w & 1u) != 0u;

  for (var i = 0u; i < kept; i++) {
    let pa = staging[at + 2u + 2u * i];
    let pb = staging[at + 3u + 2u * i];
    let key = pa.w;
    var rA = qrotate(qconj(qA), bitcast<vec3f>(pa.xyz) - pA);
    var rB = qrotate(qconj(qB), bitcast<vec3f>(pb.xyz) - pB);
    var pen = vec3f(0.0);
    var lam = vec3f(0.0);
    var stick = 0u;
    // Warm start: the same key in the matched manifold; a lone contact follows a lone contact (a sphere
    // rolling onto the next triangle); with matchNearest, the nearest A-local anchor
    var j = -1;
    for (var c = prevFirst; c < prevFirst + prevCount; c++) {
      if ((prevContacts[c].key & ~STICK_BIT) == key) { j = i32(c); break; }
    }
    if (j < 0 && prevCount == 1u && kept == 1u) { j = i32(prevFirst); }
    if (j < 0 && matchNearest) {
      var bestDist = NEAREST_FRACTION * minSide;
      for (var c = prevFirst; c < prevFirst + prevCount; c++) {
        let dist = length(prevContacts[c].rA - rA);
        if (dist <= bestDist) { bestDist = dist; j = i32(c); }
      }
    }
    if (j >= 0) {
      let prev = prevContacts[j];
      pen = prev.pen;
      lam = prev.lam;
      stick = prev.key & STICK_BIT;
      // Rolling contacts (spheres, particles) never pin their anchors
      if (stick != 0u && (key & SDF_ROLLING_BIT) == 0u) {
        rA = prev.rA;
        rB = prev.rB;
      }
    }
    let d = (qrotate(qA, rA) + pA) - (qrotate(qB, rB) + pB);
    var c0 = vec3f(dot(basis[0], d) + params.contactMargin, dot(basis[1], d), dot(basis[2], d));
    // A speculative particle's gap: the whole of it, not 1 - alpha of it (as the narrowphase)
    if (speculative && dot(basis[0], d) > 0.0) { c0.x = c0.x / (1.0 - params.alpha); }
    lam = lam * params.alpha * params.gamma;
    pen = clamp(pen * params.gamma, vec3f(PENALTY_MIN), vec3f(PENALTY_MAX));
    pen.x = max(pen.x, penaltyMin);
    contacts[base + i] = Contact(rA, key | stick, rB, c0.x, pen, c0.y, lam, c0.z);
  }
}
`;
