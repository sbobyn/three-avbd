// The geometry contact path (docs/WORLD_COLLIDERS_DESIGN.md §4.3, STE-3343 WC-4): pairs with a geometry body
// (static mesh, heightfield or compound) never reach the contacts module. The broadphase (wgsl-collision.ts
// makeBroadphaseWGSL, `geometry`) puts them at the top of the pair buffer, from pairCapacity - 1 down, counted
// in C_GEOMETRY_PAIRS; then, compiled and dispatched only in a solver that has had a geometry body:
//
//   geometryPairArgs  (args layout below, 1 thread): the geometry pairs' dispatch, and C_PAIRS clamped so the
//                     ordinary narrowphase never reads a geometry slot (the two regions met: pairs overflow);
//   geometryContacts  (geometry layout, one invocation per pair or GEOMETRY_SLOTS in the wide variant):
//                     compound child tests (wgsl-compound.ts) or the BVH walk (wgsl-mesh.ts), sphere and
//                     particle against each candidate triangle (capsules in the variant compiled once the solver
//                     has them, WC-5; dynamic boxes and hulls in theirs, WC-6, ./wgsl-geometry-poly.ts),
//                     one-sided triangles,
//                     active edges, up to GEOMETRY_SLOTS manifolds a pair by normal, written to the staging
//                     buffer as pairs of points;
//   stagedArgs        (args layout, 1 thread): the staged manifolds' dispatch;
//   emitStaged        (the contacts layout, the staging buffer bound where the pairs are): manifold and
//                     contact reservation, warm start from the previous manifold of the pair whose normal is
//                     nearest (within the merge angle), C(x-), exactly as the narrowphase writes them.
//
// Layouts (storage buffers): geometry 5 (bodies, pairs, geometry, staging, counters), args 2 (counters, the
// geometry args), emit = the contacts layout (8, 9 with native hulls). None is added to an existing layout.
//
// A compound tread uses at most three of eight point slots. Its last unused word
// holds the friction penalty computed with the child's pose (unavailable in emitStaged).
// Staged manifold, STAGED_VEC4S vec4 (u32, floats bitcast): a, b (a > b), count, flags (bit 0: speculative);
// normal B to A xyz, friction; then per point: point on A xyz, key; point on B xyz, signed separation.
// STAGED_LOCAL (bit 4) marks body-local points with a separation measured in the shape's frame (a box or
// hull against triangles). All other writers provide world points and leave the separation word zero.
// Keys: (triangle << 5) | feature | SDF_ROLLING_BIT (sphere and particle contacts roll, as capsules' do),
// feature 1 face, 2 + k edge k (corner k to k + 1), 5 + k vertex k, | 8 for the second point of a capsule's
// two-point contact (GEOMETRY_SECOND_END). Bits 0-25 hold it (2^21 triangles).
// C_STAGED counts staged manifolds in bits 0-23; bits 24-26 report truncated work (STAGED_TRIANGLE_CAP, the
// pair tested GEOMETRY_TRIANGLE_CAP triangles and dropped the rest; STAGED_SLOTS, a fifth normal merged into
// the nearest slot; STAGED_WALK, a walk flag) without marking the step as an overflow; a full staging buffer
// is an overflow (OVERFLOW_GEOMETRY), as full contact storage is.

import { WORKGROUP_SIZE } from '../../core/gpu-layout.ts';
import { TRI_ACTIVE_EDGE_0, TRI_ACTIVE_VERTEX_0, TRI_DOUBLE_SIDED } from '../../queries/mesh-cook.ts';
import { GEOMETRY_KIND, MESH_FLAG_DOUBLE_SIDED } from './geometry-buffer.ts';
import { CAPSULE_PARALLEL } from '../ref/capsule.ts';
import { C_GEOMETRY_PAIRS, C_STAGED, CONTACT_PROJECTION_WGSL, contactBasis, floorContactPenalty, OVERFLOW_GEOMETRY, PRELUDE_3D, SHAPE_CAPSULE, SHAPE_GEOMETRY, SHAPE_PARTICLE } from './layout.ts';
import { CLOSEST_SEGMENT_PARAMS_WGSL } from './wgsl-capsule.ts';
import { GEOMETRY_OBB_WGSL, makePolyBranchWGSL, makePolyTriangleWGSL, polyContactsText, STAGED_LOCAL } from './wgsl-geometry-poly.ts';
import { ROLLING_PENALTY_WGSL, TREAD_EDGE_WGSL } from './wgsl-tread.ts';
import { makeMeshWalkWGSL } from './wgsl-mesh.ts';
import { compoundBranch, makeCompoundWGSL, STAGED_COMPOUND, STAGED_COMPOUND_A, STAGED_COMPOUND_MESH } from './wgsl-compound.ts';
import { COMPOUND_CHILD_MASK, COMPOUND_MESH_CHILD_MASK, COMPOUND_MESH_FOLDED_BIT } from './compound-keys.ts';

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

/** Capsule contacts (WC-5): the second end of a two-point contact sets this bit of the feature (bits 0-4). */
export const GEOMETRY_SECOND_END = 8;
/**
 * Past an active edge or vertex, a capsule takes the face when the part of its segment over the triangle comes
 * within this fraction of its radius of the least distance (as capsule-box's CAPSULE_FACE_TIE): a segment lying
 * level across a boundary edge is as near the face as the edge, and without the tie its contacts would flip
 * between two face points and one edge point with f32 noise.
 */
export const GEOMETRY_FACE_TIE = 1e-3;
/** Two contact points of one triangle or one manifold closer than this (m) are one point. */
export const GEOMETRY_SAME_POINT = 1e-3;

/**
 * capsuleContacts (a capsule body against a mesh or heightfield), or with `child` (STE-3343 WC-10) childCapsuleContacts:
 * the same for a compound's capsule child C (a Piece, ./wgsl-compound.ts) of body o. Without `child` the text is WC-5's
 * (and WC-8's), byte for byte.
 */
export const capsuleContactsText = (heightfields: boolean, child: boolean): string => /* wgsl */ `${child ? `/** Capsule child C of compound o against mesh body m (WC-10): as capsuleContacts, staged as the child's (compound-keys.ts compoundMeshKey), at most COMPOUND_MESH_SLOTS a body pair (*made). */
fn childCapsuleContacts(pr: vec2u, m: u32, o: u32, C: Piece, made: ptr<function, u32>) {` : `/** A capsule's geometry pair (body o against mesh body m): the walk, capsuleTriangle per candidate, slots, staging. */
fn capsuleContacts(pr: vec2u, m: u32, o: u32) {`}
  let h = u32(SHAPE_GEOMETRY - bodies[m].angVel.w + 0.5);
  let h1 = geometry[h + 1u];
  if (geometry[h].x != MESH_KIND${heightfields ? ' && geometry[h].x != HEIGHTFIELD_KIND' : ''}) { return; }
  let r = ${child ? 'C.b.h.x' : 'bodies[o].size.x * 0.5'};
  let halfLength = max(${child ? 'C.b.h.y' : 'bodies[o].size.y * 0.5'} - r, 0.0);
  let qm = bodies[m].rot;
  let cm = bodies[m].pos.xyz;
  let u = qrotate(qconj(qm), qrotate(${child ? 'C.q' : 'bodies[o].rot'}, vec3f(0.0, 1.0, 0.0)));
  let p0 = qrotate(qconj(qm), ${child ? 'C.b.c' : 'bodies[o].pos.xyz'} - cm) - u * halfLength;
  let d = u * (2.0 * halfLength);
  let thickness = min(r, GEOMETRY_THICKNESS);
  let meshDouble = (h1.w & MESH_FLAG_DOUBLE_SIDED) != 0u;

  // Per slot: the normal of its deepest point and that depth; its points nearest each end (lo, hi)
  var sn: array<vec3f, ${GEOMETRY_SLOTS}>;
  var sd: array<f32, ${GEOMETRY_SLOTS}>;
  var lq: array<vec3f, ${GEOMETRY_SLOTS}>;
  var lw: array<vec3f, ${GEOMETRY_SLOTS}>;
  var lt: array<f32, ${GEOMETRY_SLOTS}>;
  var lk: array<u32, ${GEOMETRY_SLOTS}>;
  var hq: array<vec3f, ${GEOMETRY_SLOTS}>;
  var hw: array<vec3f, ${GEOMETRY_SLOTS}>;
  var ht: array<f32, ${GEOMETRY_SLOTS}>;
  var hk: array<u32, ${GEOMETRY_SLOTS}>;
  var slots = 0u;
  var report = 0u;
  var tested = 0u;
  // The capsule's own box (as WC-6's shapes): candidates of the walk's axis-aligned box that miss it are neither
  // tested nor counted toward GEOMETRY_TRIANGLE_CAP
  let toCapsule = qconj(qmul(qconj(qm), ${child ? 'C.q' : 'bodies[o].rot'}));
  let pc = p0 + d * 0.5;
  let he = obbPad(vec3f(r, halfLength + r, r));
  var walk = meshBoxWalk(h, min(p0, p0 + d) - vec3f(r), max(p0, p0 + d) + vec3f(r));
  loop {
    let t = meshNextInBox(&walk);
    if (t == MESH_DONE) { break; }
    let tv = meshTriangle(&walk, t);
    let ta = meshVertex(&walk, tv.x);
    let tb = meshVertex(&walk, tv.y);
    let tc = meshVertex(&walk, tv.z);
    if (!obbTouches(qrotate(toCapsule, ta - pc), qrotate(toCapsule, tb - pc), qrotate(toCapsule, tc - pc), he)) { continue; }
    if (tested >= GEOMETRY_TRIANGLE_CAP) {
      report |= STAGED_TRIANGLE_CAP;
      break;
    }
    tested += 1u;
    let hit = capsuleTriangle(p0, d, r, thickness, ta, tb, tc, tv.w, meshDouble);
    if (hit.count == 0u) { continue; }
    // The slot of the nearest normal; a new one past the merge angle while there is room
    var best = 0u;
    var bestDot = -2.0;
    for (var i = 0u; i < slots; i++) {
      let dn = dot(sn[i], hit.n);
      if (dn > bestDot) { bestDot = dn; best = i; }
    }
    var fresh = false;
    if (slots == 0u || (bestDot < GEOMETRY_MERGE_COS && slots < GEOMETRY_SLOTS)) {
      best = slots;
      slots += 1u;
      fresh = true;
      sd[best] = -3.0e38;
    } else if (bestDot < GEOMETRY_MERGE_COS) {
      report |= STAGED_SLOTS;
    }
    for (var i = 0u; i < hit.count; i++) {
      let key = (t << GEOMETRY_KEY_SHIFT) | hit.feature[i] | SDF_ROLLING_BIT;
      let depth = r - dot(hit.q[i] - hit.w[i], hit.n);
      // The deepest point's normal speaks for the slot (ties: the first)
      if (depth > sd[best]) { sd[best] = depth; sn[best] = hit.n; }
      let ti = hit.t[i];
      if (fresh || ti < lt[best] || (ti == lt[best] && key < lk[best])) { lq[best] = hit.q[i]; lw[best] = hit.w[i]; lt[best] = ti; lk[best] = key; }
      if (fresh || ti > ht[best] || (ti == ht[best] && key < hk[best])) { hq[best] = hit.q[i]; hw[best] = hit.w[i]; ht[best] = ti; hk[best] = key; }
      fresh = false;
    }
  }
  if (walk.flags != 0u) { report |= STAGED_WALK; }
  if (report != 0u) { atomicOr(&counters[C_STAGED], report); }
  if (slots == 0u) { return; }

  let capacity = arrayLength(&staging) / STAGED_VEC4S;
  let a = max(pr.x, pr.y);
  let b = min(pr.x, pr.y);
  let capsuleIsA = o == a;
  let friction = ${child ? 'sqrt(C.friction * bodies[m].pos.w)' : 'sqrt(bodies[a].pos.w * bodies[b].pos.w)'};
  for (var i = 0u; i < slots; i++) {${child ? `
    if (*made >= COMPOUND_MESH_SLOTS) {
      atomicOr(&counters[C_STAGED], STAGED_SLOTS);
      return;
    }
    *made += 1u;` : ''}
    let s = atomicAdd(&counters[C_STAGED], 1u) & STAGED_MASK;
    if (s >= capacity) {
      atomicOr(&counters[C_OVERFLOW], OVERFLOW_GEOMETRY);
      return;
    }
    let count = select(1u, 2u, length(hq[i] - lq[i]) > GEOMETRY_SAME_POINT);
    let nl = sn[i];
    let n = qrotate(qm, nl);
    let at = s * STAGED_VEC4S;
    staging[at] = vec4u(a, b, count, ${child ? 'STAGED_COMPOUND | STAGED_COMPOUND_MESH | select(0u, STAGED_COMPOUND_A, capsuleIsA)' : '0u'});
    staging[at + 1u] = bitcast<vec4u>(vec4f(select(-n, n, capsuleIsA), friction));
    for (var j = 0u; j < count; j++) {
      let q = select(lq[i], hq[i], j == 1u);
      let w = select(lw[i], hw[i], j == 1u);
      // The two points differ along the slot's normal only: the capsule's surface, and the triangle's side
      let onCapsule = cm + qrotate(qm, q - nl * r);
      let onMesh = cm + qrotate(qm, q - nl * dot(q - w, nl));
      let key = ${child ? 'compoundMeshKey(select(lk[i], hk[i], j == 1u), C.child)' : 'select(lk[i], hk[i], j == 1u)'};
      staging[at + 2u + 2u * j] = vec4u(bitcast<vec3u>(select(onMesh, onCapsule, capsuleIsA)), key);
      staging[at + 3u + 2u * j] = vec4u(bitcast<vec3u>(select(onCapsule, onMesh, capsuleIsA)), 0u);
    }
  }
}
`;

/**
 * Capsules against triangles (STE-3343 WC-5, WORLD_COLLIDERS_DESIGN §1.3-§1.5), in the geometry module of a solver
 * that has both (makeGeometryContactsWGSL(true)). Mesh-local, f32; the f64 oracle is in
 * tests-gpu/static-mesh.gpu.test.ts. Per triangle: one-sided by the capsule's centre (thickness min(r, 10 cm));
 * the segment's point of least distance to the triangle (where it crosses the face, an end, or nearest an edge)
 * and that point's region. On the face, or on an inactive edge or vertex (or an active one the part over the face
 * ties with, GEOMETRY_FACE_TIE): the face normal, and each end of the part of the segment over the triangle (its
 * side planes) within reach, depth along the normal (separation is linear along the segment there, so the ends
 * bound it), and past an inactive edge or vertex (or when no part is over it) the point of least distance with the
 * face normal, the two farthest apart along the segment kept. On an active edge: the
 * normal from the edge to the segment, and each end of their common extent when they are parallel
 * (CAPSULE_PARALLEL), else that one point. On an active vertex: that one point. Up to GEOMETRY_SLOTS manifolds a
 * pair by normal, as spheres'; a slot keeps the normal of its deepest point and two points, those nearest each
 * end of the segment (a capsule lying across many triangles keeps its two extreme contacts). Keys:
 * (triangle << 5) | feature (| GEOMETRY_SECOND_END) | SDF_ROLLING_BIT, as capsules' own contacts roll. With
 * `heightfields` (STE-3343 WC-8), capsules walk heightfield records too, through the walk's heightfield variant
 * (the same triangle test and slots); without, the text is WC-5's, byte for byte.
 */
const CAPSULE_TRIANGLE_WGSL = (heightfields = false): string => /* wgsl */ `
// --- Capsules against triangles (WC-5) ---------------------------------------------------------------------
const SHAPE_CAPSULE = ${SHAPE_CAPSULE}.0;
const CAPSULE_PARALLEL = ${CAPSULE_PARALLEL};
const GEOMETRY_SECOND_END = ${GEOMETRY_SECOND_END}u;
const GEOMETRY_FACE_TIE = ${GEOMETRY_FACE_TIE};
const GEOMETRY_SAME_POINT = ${GEOMETRY_SAME_POINT};
${CLOSEST_SEGMENT_PARAMS_WGSL}
/** A capsule's contacts with one triangle, mesh-local: n from the triangle towards the segment; q on the segment, w on the triangle's side, t q's segment parameter. */
struct SegmentHit {
  count: u32,
  n: vec3f,
  q: array<vec3f, 2>,
  w: array<vec3f, 2>,
  t: array<f32, 2>,
  feature: array<u32, 2>,
}

/** Add a point; past two, keep the two farthest apart along the segment (least and greatest t). */
fn segmentHitAdd(h: ptr<function, SegmentHit>, q: vec3f, w: vec3f, t: f32, feature: u32) {
  var i = (*h).count;
  if (i == 2u) {
    let lo = select(1u, 0u, (*h).t[0] <= (*h).t[1]);
    if (t < (*h).t[lo]) { i = lo; } else if (t > (*h).t[1u - lo]) { i = 1u - lo; } else { return; }
  } else {
    (*h).count = i + 1u;
  }
  (*h).q[i] = q;
  (*h).w[i] = w;
  (*h).t[i] = t;
  (*h).feature[i] = feature;
}

/** The part [t0, t1] of the segment p0 + t d (t in [0, 1]) between the triangle's side planes (cr its unnormalised normal); t0 > t1 when none. */
fn prismClip(p0: vec3f, d: vec3f, corners: array<vec3f, 3>, cr: vec3f) -> vec2f {
  var cs = corners;
  var t0 = 0.0;
  var t1 = 1.0;
  for (var k = 0u; k < 3u; k++) {
    let o = cs[k];
    let m = cross(cr, cs[(k + 1u) % 3u] - o);
    let f0 = dot(p0 - o, m);
    let fd = dot(d, m);
    if (fd == 0.0) {
      if (f0 < 0.0) { t0 = 2.0; }
      continue;
    }
    let t = -f0 / fd;
    if (fd > 0.0) { t0 = max(t0, t); } else { t1 = min(t1, t); }
  }
  return vec2f(t0, t1);
}

/** Capsule (segment p0 + t d, t in [0, 1], radius r) against one triangle (see CAPSULE_TRIANGLE_WGSL's comment). */
fn capsuleTriangle(p0: vec3f, d: vec3f, r: f32, thickness: f32, a: vec3f, b: vec3f, c: vec3f, flags: u32, meshDouble: bool) -> SegmentHit {
  var out: SegmentHit;
  let cr = cross(b - a, c - a);
  let len = length(cr);
  if (!(len > 0.0)) { return out; }
  var nf = cr / len;
  var s0 = dot(p0 - a, nf);
  var sd = dot(d, nf);
  if ((meshDouble || (flags & TRI_DOUBLE_SIDED) != 0u) && s0 + 0.5 * sd < 0.0) {
    nf = -nf;
    s0 = -s0;
    sd = -sd;
  }
  if (s0 + 0.5 * sd < -thickness || min(s0, s0 + sd) > r) { return out; }
  var corners = array<vec3f, 3>(a, b, c);
  // The segment's point of least distance: where it crosses the face, an end, or nearest an edge
  var tBest = 0.0;
  var best = 3.0e38;
  if (s0 * (s0 + sd) <= 0.0 && sd != 0.0) {
    let x = p0 + d * (-s0 / sd);
    best = length(x - closestOnTriangle(x, a, b, c).xyz);
    tBest = -s0 / sd;
  }
  for (var e = 0u; e < 2u; e++) {
    let x = p0 + d * f32(e);
    let dist = length(x - closestOnTriangle(x, a, b, c).xyz);
    if (dist < best) { best = dist; tBest = f32(e); }
  }
  for (var k = 0u; k < 3u; k++) {
    let o = corners[k];
    let e = corners[(k + 1u) % 3u] - o;
    let st = closestSegmentParams(p0, d, o, e);
    let dist = length(p0 + d * st.x - (o + e * st.y));
    if (dist < best) { best = dist; tBest = st.x; }
  }
  let qs = p0 + d * tBest;
  let closest = closestOnTriangle(qs, a, b, c);
  let feature = u32(closest.w + 0.5);
  let diff = qs - closest.xyz;
  let dist = length(diff);
  if (dist > r) { return out; }
  var isActive = false;
  if (feature >= GEOMETRY_VERTEX_0) { isActive = (flags & (TRI_ACTIVE_VERTEX_0 << (feature - GEOMETRY_VERTEX_0))) != 0u; }
  else if (feature >= GEOMETRY_EDGE_0) { isActive = (flags & (TRI_ACTIVE_EDGE_0 << (feature - GEOMETRY_EDGE_0))) != 0u; }
  let clip = prismClip(p0, d, corners, cr);
  let overFace = clip.x <= clip.y;
  var face = !isActive || dist <= 1.0e-6 * r;
  if (!face && overFace) { face = min(s0 + sd * clip.x, s0 + sd * clip.y) <= dist + GEOMETRY_FACE_TIE * r; }
  let dl = length(d);
  if (face) {
    out.n = nf;
    if (overFace) {
      let onePoint = dl * (clip.y - clip.x) <= GEOMETRY_SAME_POINT;
      for (var e = 0u; e < 2u; e++) {
        let t = select(clip.y, clip.x, e == 0u);
        let s = s0 + sd * t;
        if (s <= r && !(e == 1u && onePoint)) {
          let q = p0 + d * t;
          segmentHitAdd(&out, q, q - nf * s, t, GEOMETRY_FACE | select(0u, GEOMETRY_SECOND_END, e == 1u));
        }
      }
    }
    // Past an inactive edge or vertex the point of least distance stands too (its depth along the face normal), so
    // the depth does not jump where the part over the triangle appears or vanishes; with no part over it, alone
    if (out.count == 0u || (!isActive && feature != GEOMETRY_FACE)) { segmentHitAdd(&out, qs, qs - nf * (s0 + sd * tBest), tBest, feature); }
    return out;
  }
  out.n = diff / dist;
  if (feature < GEOMETRY_VERTEX_0) {
    // Along an active edge: each end of the part of the segment beside it, when they are parallel
    let o = corners[feature - GEOMETRY_EDGE_0];
    let e = corners[(feature - GEOMETRY_EDGE_0 + 1u) % 3u] - o;
    let ee = dot(e, e);
    if (dl > 0.0 && abs(dot(d, e)) > CAPSULE_PARALLEL * dl * sqrt(ee)) {
      let ta = dot(o - p0, d) / (dl * dl);
      let tb = dot(o + e - p0, d) / (dl * dl);
      let t0 = max(0.0, min(ta, tb));
      let t1 = min(1.0, max(ta, tb));
      let onePoint = dl * (t1 - t0) <= GEOMETRY_SAME_POINT;
      for (var j = 0u; j < 2u; j++) {
        let t = select(t1, t0, j == 0u);
        let q = p0 + d * t;
        let y = o + e * clamp(dot(q - o, e) / ee, 0.0, 1.0);
        if (t0 <= t1 && length(q - y) <= r && !(j == 1u && onePoint)) { segmentHitAdd(&out, q, y, t, feature | select(0u, GEOMETRY_SECOND_END, j == 1u)); }
      }
    }
  }
  if (out.count == 0u) { segmentHitAdd(&out, qs, closest.xyz, tBest, feature); }
  return out;
}

${capsuleContactsText(heightfields, false)}
`;

const CAPSULE_BRANCH = `  // Capsules (WC-5): their own walk, triangle test and slots
  if (shape == SHAPE_CAPSULE) {
    capsuleContacts(pr, m, o);
    return;
  }
`;

/**
 * geometryContacts: params (uniform), bodies, pairs, geometry (read), staging, counters (read-write). With
 * `capsules` (a solver that has capsules as well as a mesh, STE-3343 WC-5), capsules collide too
 * (CAPSULE_TRIANGLE_WGSL); without, the text is the WC-4 module's, byte for byte. With `heightfields` (a solver
 * that has had a heightfield, STE-3343 WC-8), spheres, particles and (with `capsules`) capsules walk heightfield
 * records too (makeMeshWalkWGSL's heightfield variant: the same triangle tests, slots and staging); without, the
 * text is as without heightfields. With `boxes` (dynamic boxes or sails) or `hulls` (dynamic native hulls), those
 * collide with meshes too (WC-6, ./wgsl-geometry-poly.ts), and with `heightfields` with heightfield records as
 * well (WC-8); without, the text is as without them. With `compounds` (a solver that has had a compound, STE-3343
 * WC-10), pairs with a compound go to compoundContacts (./wgsl-compound.ts) first; without, the text is as without it.
 * With `compoundMeshes` too (a solver that has had a compound and a mesh or heightfield, WC-10 slice 3), a compound's
 * children collide with meshes and heightfields (the capsule and box triangle code is then compiled whatever bodies
 * the solver has). With `compoundHulls` too (a solver that has had a compound with a hull part, 2026-12-04), hull parts
 * collide as hulls (./wgsl-compound.ts; with meshes the triangle code reads hull records whatever bodies the solver has).
 * With `capsuleHulls` too (STE-4440: capsules as well, bodies or parts), those meet hulls there. A wide
 * variant still handles WORKGROUP_SIZE pairs per group, one invocation per available slot in each pair.
 */
export const makeGeometryContactsWGSL = (capsules = false, heightfields = false, boxes = false, hulls = false, compounds = false, compoundMeshes = false, compoundHulls = false, capsuleHulls = false, wideCompounds = false, rolling = false): string => {
  // A compound's children against meshes and heightfields need the capsule and box triangle code whatever bodies the solver has
  const mesh = compounds && compoundMeshes;
  const partHulls = compounds && compoundHulls;
  const wide = compounds && wideCompounds;
  return /* wgsl */ `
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

${rolling && (hulls || partHulls) ? TREAD_EDGE_WGSL : ''}${capsules || boxes || hulls || mesh ? GEOMETRY_OBB_WGSL : ''}${capsules || mesh ? CAPSULE_TRIANGLE_WGSL(heightfields) : ''}${boxes || hulls || mesh ? makePolyTriangleWGSL(hulls || (mesh && partHulls), GEOMETRY_SLOTS, heightfields, rolling && (hulls || (mesh && partHulls))) : ''}${compounds ? makeCompoundWGSL(capsules || mesh, mesh ? capsuleContactsText(heightfields, true) + polyContactsText(heightfields, true, partHulls, rolling && partHulls) : null, heightfields, partHulls, partHulls && capsuleHulls, wide, rolling) : ''}@compute @workgroup_size(${WORKGROUP_SIZE * (wide ? GEOMETRY_SLOTS : 1)})
fn geometryContacts(@builtin(global_invocation_id) gid: vec3u) {
  let cap = params.pairCapacity;
  let k = gid.x${wide ? ' / GEOMETRY_SLOTS' : ''};
  if (k >= min(atomicLoad(&counters[C_GEOMETRY_PAIRS]), cap)) { return; }
  let pr = pairs[cap - 1u - k];
${compounds ? compoundBranch(wide) : ''}  let ga = isGeometry(pr.x);
  // (An ordinary pair that took this slot when the regions met, or no geometry body at all: not ours)
  if (ga == isGeometry(pr.y)) { return; }
  let m = select(pr.y, pr.x, ga);
  let o = select(pr.x, pr.y, ga);
  let shape = bodies[o].angVel.w;
  let particle = shape == SHAPE_PARTICLE;
${capsules ? CAPSULE_BRANCH : ''}${boxes || hulls ? makePolyBranchWGSL(boxes, hulls) : ''}  // Spheres and particles only (capsules, boxes and hulls against meshes: WC-5, WC-6)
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
};

export const geometryContactsWGSL = makeGeometryContactsWGSL(false);

// Compute both the displacement and its projection before merging the fresh and reused anchor
// paths, as narrowphase and copyContacts do. On Metal, projecting after the merge changed the
// tangential error on a reused contact by 28 nm, enough to change a later reuse decision.
const PROJECT_ANCHORS = /* wgsl */ `let d = (qrotate(qA, rA) + pA) - (qrotate(qB, rB) + pB);
      gap = contactProjection(basis, d);`;

/**
 * emitStaged, on the contacts layout (bindings as the contacts module's, the staging buffer at binding 2 in
 * place of the pairs, read-only). The text of the contacts module is not touched: this is its own module. With
 * `compounds` (STE-3343 WC-10), a manifold staged as a compound child pair's (STAGED_COMPOUND) warm-starts from last
 * step's manifold of the same pair and child pair (its first contact's key, compound-keys.ts), whatever its normal;
 * a child pair against a body (not a mesh) warm-starts as the contacts module's pairs do (2026-12-04): with
 * FLAG_REUSE_CONTACTS it keeps that manifold when it was generated no earlier than both bodies last moved
 * (reuseContacts, copyContacts), nearest matching is scaled by the smaller of both bodies' smallest sides, and a lone
 * contact does not follow a lone contact. Without, the text is WC-4's.
 */
export const makeEmitStagedWGSL = (compounds = false, rolling = false): string => /* wgsl */ `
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
${compounds ? /* wgsl */ `
const STAGED_COMPOUND = ${STAGED_COMPOUND}u;
const STAGED_COMPOUND_MESH = ${STAGED_COMPOUND_MESH}u;
const STAGED_COMPOUND_A = ${STAGED_COMPOUND_A}u;
const COMPOUND_CHILD_MASK = ${COMPOUND_CHILD_MASK >>> 0}u;
const COMPOUND_MESH_CHILD_MASK = ${COMPOUND_MESH_CHILD_MASK >>> 0}u;
const COMPOUND_MESH_FOLDED_BIT = ${COMPOUND_MESH_FOLDED_BIT >>> 0}u;

/**
 * Last step's manifold of (a, b) whose first contact has these children (key & mask), the one whose normal is nearest
 * n, or -1. A compound child pair has one manifold, whatever its normal; a child against a mesh (STAGED_COMPOUND_MESH)
 * has one a normal, matched within the merge angle as previousManifold matches.
 */
fn previousChildManifold(a: u32, b: u32, mask: u32, children: u32, n: vec3f, mesh: bool) -> i32 {
  var found = -1;
  var best = select(-2.0, GEOMETRY_MERGE_COS, mesh);
  var h = pairHash(a, b) & params.hashMask;
  for (var probe = 0u; probe <= params.hashMask; probe++) {
    let v = atomicLoad(&table[h]);
    if (v == 0u) { break; }
    let prev = prevManifolds[v - 1u];
    if (prev.ids.x == a && prev.ids.y == b && pairCount(prev) > 0u && (prevContacts[prev.ids.z].key & mask) == children) {
      let d = dot(prev.geo.xyz, n);
      if (d >= best) { best = d; found = i32(v - 1u); }
    }
    h = (h + 1u) & params.hashMask;
  }
  return found;
}

` : ''}${CONTACT_PROJECTION_WGSL}
// Mesh and heightfield normals arrive already rounded in staging. Fix which product
// is added last so compiling the compound variant cannot change the second tangent.
fn triangleFrame(n: vec3f) -> mat3x3f {
  let t1 = ${contactBasis('n')}[1];
  let t2 = fma(n.yzx, t1.zxy, -n.zxy * t1.yzx);
  return mat3x3f(n, t1, t2);
}

const STAGED_LOCAL = ${STAGED_LOCAL}u;${rolling && compounds ? `
// Compound hull kind 3 with the tread marker. The low nine bits and both
// child indices vary. Spheres and capsules can also carry the rolling bit.
fn isChildTread(key: u32) -> bool {
  return (key & (SDF_ROLLING_BIT | 0x3fe00u)) == (SDF_ROLLING_BIT | 0x31000u);
}` : ''}
fn stagedAnchor(point: vec3u, p: vec3f, q: vec4f, local: bool) -> vec3f {
  let x = bitcast<vec3f>(point);
  if (local) { return x; }
  return qrotate(qconj(q), x - p);
}

@compute @workgroup_size(64)
fn emitStaged(@builtin(global_invocation_id) gid: vec3u) {
  let s = gid.x;
  if (s >= min(atomicLoad(&counters[C_STAGED]) & STAGED_MASK, arrayLength(&staging) / STAGED_VEC4S)) { return; }
  let at = s * STAGED_VEC4S;
  let head = staging[at];
  let a = head.x;
  let b = head.y;
  ${compounds ? /* wgsl */ `var count = min(head.z, ${STAGED_POINTS}u);
  var geo = bitcast<vec4f>(staging[at + 1u]);
  // A compound child pair against a body (not a mesh) keeps its last manifold as the contacts module's pairs do
  // (reuseContacts): when it was generated no earlier than both bodies last moved, its points, normal and generating
  // step, skipping the staged points
  let childPair = (head.w & (STAGED_COMPOUND | STAGED_COMPOUND_MESH)) == STAGED_COMPOUND;
  // Its last manifold (one a child pair, whatever its normal), found once for the reuse and the warm start below
  var childPm = -1;
  if (childPair) { childPm = previousChildManifold(a, b, COMPOUND_CHILD_MASK, staging[at + 2u].w & COMPOUND_CHILD_MASK, geo.xyz, false); }
  var reuse = -1;
  var generated = params.step << 4u;${rolling ? `
  // Even a small spin replaces the material points on the tread.
  let childTread = childPair && isChildTread(staging[at + 2u].w);
  let oldChildTread = childPm >= 0 && isChildTread(prevContacts[prevManifolds[childPm].ids.z].key);` : ''}
  if (childPm >= 0${rolling ? ' && !childTread && !oldChildTread' : ''} && (params.flags & FLAG_REUSE_CONTACTS) != 0u && (head.w & 1u) == 0u
      && (prevManifolds[childPm].ids.w >> 4u) >= max(bitcast<u32>(bodies[a].inertialPos.w), bitcast<u32>(bodies[b].inertialPos.w))) {
    reuse = childPm;
    generated = prevManifolds[childPm].ids.w & ~15u;
    count = pairCount(prevManifolds[childPm]);
    geo = prevManifolds[childPm].geo;
  }` : /* wgsl */ `let count = min(head.z, ${STAGED_POINTS}u);
  let geo = bitcast<vec4f>(staging[at + 1u]);`}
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
  manifolds[m] = Manifold(vec4u(a, b, base, ${compounds ? 'kept | generated' : 'kept | (params.step << 4u)'}), geo);
  if (kept == 0u) { return; }

  let qA = bodies[a].rot;
  let qB = bodies[b].rot;
  ${compounds ? `var basis = ${contactBasis('n')};
  if (!childPair) {
    basis = triangleFrame(n);
  } else if (reuse < 0) {
    // The native narrowphase starts from sat.n, opposite the stored normal. Use the same
    // orientation for the cross product. Reversing n also reverses t1 and leaves t2 unchanged.
    let frame = ${contactBasis('-n')};
    basis = mat3x3f(n, -frame[1], frame[2]);
  }` : `let basis = triangleFrame(n);`}
  var prevFirst = 0u;
  var prevCount = 0u;
  ${compounds ? /* wgsl */ `var pm = -1;
  if (childPair) { pm = childPm; }
  else if ((head.w & STAGED_COMPOUND) != 0u) {
    let mesh = (head.w & STAGED_COMPOUND_MESH) != 0u;
    let mask = select(COMPOUND_CHILD_MASK, COMPOUND_MESH_CHILD_MASK, mesh);
    pm = previousChildManifold(a, b, mask, staging[at + 2u].w & mask, n, mesh);
  }
  else { pm = previousManifold(a, b, n); }` : 'let pm = previousManifold(a, b, n);'}
  if (pm >= 0) {
    prevFirst = prevManifolds[pm].ids.z;
    prevCount = pairCount(prevManifolds[pm]);
  }
  let matchNearest = (params.flags & FLAG_MATCH_NEAREST) != 0u;
  // The non-geometry body's smallest side (a mesh's box can be flat)${compounds ? ' (a compound against a mesh: the compound\'s; a compound child pair against a body: the smaller of both bodies\', as the contacts module\'s)' : ''}
  let other = ${compounds ? 'select(select(a, b, isGeometry(a)), a, (head.w & STAGED_COMPOUND_A) != 0u)' : 'select(a, b, isGeometry(a))'};
  ${compounds ? /* wgsl */ `var minSide = min(min(bodies[other].size.x, bodies[other].size.y), bodies[other].size.z);
  if (childPair) { minSide = min(min(min(bodies[a].size.x, bodies[a].size.y), bodies[a].size.z), min(min(bodies[b].size.x, bodies[b].size.y), bodies[b].size.z)); }` : 'let minSide = min(min(bodies[other].size.x, bodies[other].size.y), bodies[other].size.z);'}
  let penaltyMin = contactPenaltyMin(a, b);
  let speculative = (head.w & 1u) != 0u;
  let local = (head.w & STAGED_LOCAL) != 0u;${rolling ? `
  // Mesh treads have local anchors. Body pairs carry a packed hull key.
  let tread = ${compounds ? 'childTread || ' : ''}(local && (staging[at + 2u].w & SDF_ROLLING_BIT) != 0u);
  let wasTread = ${compounds ? 'oldChildTread || ' : ''}(local && prevCount > 0u && (prevContacts[prevFirst].key & SDF_ROLLING_BIT) != 0u);
  var treadPenalty = 0.0;
  if (tread && geo.w > 0.0) {
    ${compounds ? `if ((head.w & STAGED_COMPOUND) != 0u) { treadPenalty = bitcast<f32>(staging[at + STAGED_VEC4S - 1u].w); }
    else { treadPenalty = rollingPenalty(other, select(a, b, other == a), kept); }` : 'treadPenalty = rollingPenalty(other, select(a, b, other == a), kept);'}
  }` : ''}
  // For carried triangle anchors, put the origin at the shape. The relative position and
  // mesh arm then cancel before the shape arm is subtracted, even far from the world origin.
  let delta = bodies[a].pos.xyz - bodies[b].pos.xyz;
  let pA = select(bodies[a].pos.xyz, select(delta, vec3f(0.0), other == a), local);
  let pB = select(bodies[b].pos.xyz, select(-delta, vec3f(0.0), other == b), local);

  for (var i = 0u; i < kept; i++) {
    ${compounds ? /* wgsl */ `var key = 0u;
    var rA = vec3f(0.0);
    var rB = vec3f(0.0);
    var pen = vec3f(0.0);
    var lam = vec3f(0.0);
    var stick = 0u;
    var gap: vec3f;
    if (reuse >= 0) {
      // As copyContacts: the point, its key and its warm start as they were; C(x-) below at the current poses
      let k = prevContacts[prevManifolds[reuse].ids.z + i];
      key = k.key & ~STICK_BIT;
      stick = k.key & STICK_BIT;
      rA = k.rA;
      rB = k.rB;
      pen = k.pen;
      lam = k.lam;
      ${PROJECT_ANCHORS}
    } else {
    let pa = staging[at + 2u + 2u * i];
    let pb = staging[at + 3u + 2u * i];
    key = pa.w;
    rA = stagedAnchor(pa.xyz, pA, qA, local);
    rB = stagedAnchor(pb.xyz, pB, qB, local);` : /* wgsl */ `let pa = staging[at + 2u + 2u * i];
    let pb = staging[at + 3u + 2u * i];
    let key = pa.w;
    var rA = stagedAnchor(pa.xyz, pA, qA, local);
    var rB = stagedAnchor(pb.xyz, pB, qB, local);
    var pen = vec3f(0.0);
    var lam = vec3f(0.0);
    var stick = 0u;`}
    var freshLocal = local;
    // Warm start: the same key in the matched manifold; a lone contact follows a lone contact (a sphere
    // rolling onto the next triangle); with matchNearest, the nearest A-local anchor
    var j = -1;
    for (var c = prevFirst; c < prevFirst + prevCount; c++) {${rolling ? `
      // The pair and normal matched above. Carry each end across a triangle seam
      // while leaving the triangle id intact in the public contact feature.
      if (local && tread && wasTread && (prevContacts[c].key & 24u) == (key & 24u)) { j = i32(c); break; }` : ''}
      ${compounds ? `if ((prevContacts[c].key & ~STICK_BIT) == key) {
        if (childPair || (key & COMPOUND_MESH_FOLDED_BIT) == 0u) { j = i32(c); break; }
        // A folded compound-mesh key may be another triangle's (compound-keys.ts): matched as nearest matching
        // matches, within NEAREST_FRACTION of the smallest side, the nearest
        let dist = length(prevContacts[c].rA - rA);
        if (dist <= NEAREST_FRACTION * minSide && (j < 0 || dist < length(prevContacts[j].rA - rA))) { j = i32(c); }
      }` : `if ((prevContacts[c].key & ~STICK_BIT) == key) { j = i32(c); break; }`}
    }
    if (j < 0${compounds ? ' && !childPair' : ''}${rolling ? ' && !tread && !wasTread' : ''} && prevCount == 1u && kept == 1u) { j = i32(prevFirst); }
    if (j < 0 && matchNearest${rolling ? ' && !tread && !wasTread' : ''}) {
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
        freshLocal = false;
      }
    }${compounds ? '' : '\n    var gap: vec3f;'}
    // A fresh triangle pair differs only along its normal. Preserve the signed gap before
    // either lever arm is added to a large position. Sticking anchors can carry tangential error.
    if (freshLocal) {
      gap = vec3f(bitcast<f32>(pb.w), 0.0, 0.0);
    } else {
      ${PROJECT_ANCHORS}
    }${compounds ? '\n    }' : ''}
    var c0 = vec3f(gap.x + params.contactMargin, gap.yz);
    // A speculative particle's gap: the whole of it, not 1 - alpha of it (as the narrowphase)
    if (speculative && gap.x > 0.0) { c0.x = c0.x / (1.0 - params.alpha); }
    lam = lam * params.alpha * params.gamma;
    pen = clamp(pen * params.gamma, vec3f(PENALTY_MIN), vec3f(PENALTY_MAX));
    ${floorContactPenalty('pen', 'penaltyMin')}${rolling ? `
    pen = max(pen, vec3f(0.0, treadPenalty, treadPenalty));` : ''}
    contacts[base + i] = Contact(rA, key | stick, rB, c0.x, pen, c0.y, lam, c0.z);
  }
}
${rolling ? ROLLING_PENALTY_WGSL : ''}`;

export const emitStagedWGSL = makeEmitStagedWGSL(false);
