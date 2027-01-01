// Compound bodies on the geometry path (docs/WORLD_COLLIDERS_DESIGN.md §3, STE-3343 WC-10). A compound is a dynamic
// (or fixed, or kinematic) geometry body: angVel.w = SHAPE_GEOMETRY - offset, its record in the geometry buffer
// (geometry-buffer.ts packCompoundRecord: a header vec4, kind COMPOUND and child count, then 3 vec4 a child: position +
// shape code, rotation, size + friction, in the body's principal frame). The routing broadphase sends every pair with
// one to the geometry region; geometryContacts' compound variant (makeGeometryContactsWGSL `compounds`) hands those pairs
// to compoundContacts here:
//
//   - each side is a list of pieces: a compound's children at their world poses (a sphere child as a capsule of zero
//     length, as the reference compound makes it, so their keys are the reference's), or the other body whole (spheres
//     and particles as spheres, capsules, everything else as its box, as the contacts module collides it);
//   - each child pair whose bounding spheres touch is collided by the contacts module's own functions (the box SAT and
//     clipping, sphere-sphere, sphere-box, and the capsule narrowphase: makeBoxNarrowphaseWGSL, CAPSULE_WGSL), in the
//     narrowphase's order of cases;
//   - each touching child pair is one staged manifold (its normal, √(μ μ) of the two pieces' friction, up to 8 points),
//     at most GEOMETRY_SLOTS a body pair, the deepest (until 2026-12-04, slice 5: the first in child order; more is
//     reported as STAGED_SLOTS), flagged STAGED_COMPOUND;
//   - keys carry both children (compound-keys.ts), and emitStaged's compound variant finds a manifold's predecessor by
//     its child pair rather than by its normal.
//
// Against static meshes and heightfields (slice 3, makeGeometryContactsWGSL `compoundMeshes`): compoundGeometryContacts
// walks the mesh once a child whose bounding sphere touches the mesh's, with the code a body of the child's shape uses
// (childPolyContacts and childCapsuleContacts, instantiated from polyContactsText and capsuleContactsText with
// `child`; sphere children through sphereTriangle in childSphereContacts, as sphere bodies), up to GEOMETRY_SLOTS
// manifolds a child by normal and COMPOUND_MESH_SLOTS a body pair, flagged STAGED_COMPOUND | STAGED_COMPOUND_MESH (and
// STAGED_COMPOUND_A when the compound is the pair's a), keys compoundMeshKey (the child, a 17-bit folded triangle id).
// emitStaged's compound variant matches such a manifold's predecessor by its child and nearest normal.
//
// Hull children (2026-12-04, makeGeometryContactsWGSL `compoundHulls`, from the first compound with one): a child whose
// shape code is SHAPE_HULL + offset is a hull piece, its record (wgsl-hull.ts's layout) in the geometry buffer, which this
// module already binds (no ninth storage buffer, so on every device). It collides as a native hull does in the contacts
// module: against boxes and hulls by collidePoly, against spheres (sphere bodies, particles, sphere children) by
// sphereHull, and against capsules (bodies and children) by capsuleHull in the variant with `capsuleHulls` (STE-4440,
// ./wgsl-capsule-hull.ts, from the first capsule and hull that can meet here). Its contact keys are
// compound-keys.ts compoundHullKey's. Against meshes and heightfields it is childPolyContacts with its hull
// (polyContactsText `childHulls`). Variants without the flag are the text they were. With hullVertexContacts (on by
// default, 2026-12-04) the solver compiles this variant through wgsl-hull-vertices.ts compoundHullVertexContactsWGSL:
// a hull part's face contacts keep the incident shape's vertices as a native hull's do, keyed exactly
// (compound-keys.ts HULL_VERTEX_INDEX). Native hull bodies reach the same code through bodyPiece.
//
// Wide variants (STE-4441) give four invocations to a geometry pair. A compound against a body tests the children
// whose boxes meet the body's bounding sphere in parallel when they fit the manifold budget. Otherwise lane zero
// owns the entire pair, including the usual deepest-four selection and truncation report.

import { CAPSULE_WGSL, CLOSEST_SEGMENT_PARAMS_WGSL } from './wgsl-capsule.ts';
import { makeBoxNarrowphaseWGSL } from './wgsl-collision.ts';
import { COMPOUND_CAPSULE_HULL_WGSL } from './wgsl-capsule-hull.ts';
import { COMPOUND_CAPSULE_HULL_KEYS_WGSL, COMPOUND_HULL_KEYS_WGSL, COMPOUND_KEYS_WGSL, COMPOUND_MESH_KEYS_WGSL } from './compound-keys.ts';
import { GEOMETRY_KIND } from './geometry-buffer.ts';
import { CAPSULE_PARALLEL } from '../ref/capsule.ts';
import { SHAPE_CAPSULE, SHAPE_HULL, SHAPE_SPHERE } from './layout.ts';
import { makeHullWGSL } from './wgsl-hull.ts';
import { ROLLING_CYLINDER_WGSL } from './wgsl-tread.ts';

/** Staged manifold flag (header w, bit 1): a compound child pair's, keys as compound-keys.ts. */
export const STAGED_COMPOUND = 2;
/** With STAGED_COMPOUND (bit 2): a compound child against a mesh or heightfield (keys compoundMeshKey). */
export const STAGED_COMPOUND_MESH = 4;
/** With STAGED_COMPOUND_MESH (bit 3): the compound is the pair's a (emitStaged's nearest-anchor scale is its size). */
export const STAGED_COMPOUND_A = 8;
/** Manifolds a compound stages against one mesh or heightfield (each child up to GEOMETRY_SLOTS); more is STAGED_SLOTS. */
export const COMPOUND_MESH_SLOTS = 16;

/** `text` without each of `parts` (each must occur exactly once). */
function without(text: string, parts: string[], what: string): string {
  for (const part of parts) {
    const n = text.split(part).length - 1;
    if (n !== 1) throw new Error(`${what}: expected one ${JSON.stringify(part.slice(0, 40))}, found ${n}`);
    text = text.replace(part, '');
  }
  return text;
}

/**
 * The capsule narrowphase for the geometry module. Its SHAPE_CAPSULE, CAPSULE_PARALLEL and closestSegmentParams are
 * already there when the module has the capsule-triangle code (`capsuleTriangles`); `isHull` is the contacts module's,
 * which the geometry module lacks (capsulePair reads it; no hull reaches a compound pair).
 */
const capsuleText = (capsuleTriangles: boolean): string => {
  const text = capsuleTriangles
    ? without(CAPSULE_WGSL, [`const SHAPE_CAPSULE = ${SHAPE_CAPSULE}.0;\n`, `const CAPSULE_PARALLEL = ${CAPSULE_PARALLEL};\n`, CLOSEST_SEGMENT_PARAMS_WGSL], 'compound capsule text')
    : CAPSULE_WGSL;
  return `fn isHull(i: u32) -> bool { return false; }\n${text}`;
};

/**
 * The hull narrowphase (./wgsl-hull.ts) for hull children: its records read from the geometry buffer, without isHull
 * (capsuleText's) and polyOf (bodies' records; pieces have polyOfPiece).
 */
const hullText = (wide: boolean): string => {
  const code = makeHullWGSL(wide);
  const from = code.indexOf('fn isHull(');
  const to = code.indexOf('fn vertLocal(');
  if (from < 0 || to < from || !code.slice(from, to).includes('fn polyOf(')) throw new Error('compound hull text: isHull and polyOf not found before vertLocal');
  return without(code, [code.slice(from, to)], 'compound hull text').replaceAll('hulls[', 'geometry[');
};

/** Hull pieces: polyOfPiece (a box or hull piece as wgsl-hull.ts's Poly) and the hull part pair's key; `capsules`: capsules meet them. */
const pieceHullText = (capsules: boolean, treads: boolean): string => /* wgsl */ `
const PIECE_HULL = 3u;

/** A box or hull piece as the hull narrowphase's Poly. */
fn polyOfPiece(P: Piece) -> Poly {
  var X: Poly;
  X.c = P.b.c;
  X.q = P.q;
  X.h = P.b.h;
  X.hull = NO_HULL;
  X.nv = 8u; X.nf = 6u; X.ne = 12u;
  if (P.kind == PIECE_HULL) {
    let h0 = geometry[P.hull];
    let h1 = geometry[P.hull + 1u];
    X.hull = P.hull;
    X.vs = h0.x; X.nv = h0.y; X.fs = h0.z; X.nf = h0.w;
    X.es = h1.x; X.ne = h1.y; X.is = h1.z;
  }
  return X;
}

/** A sphere piece: a sphere body or particle, or a sphere child (a capsule of zero length). */
fn isSpherePiece(P: Piece) -> bool {
  return P.kind == PIECE_SPHERE || (P.kind == PIECE_CAPSULE && P.b.h.y <= P.b.h.x);
}

/** A pair with a hull piece, as the contacts module collides a native hull: spheres by sphereHull,${capsules ? ' capsules by capsuleHull,' : ''} boxes and hulls by collidePoly; sat.n from A towards B. */
fn collideHullPieces(A: Piece, B: Piece, sat: ptr<function, Sat>) -> Found {
  var found: Found;
  if (isSpherePiece(A)) {
    let h = sphereHull(A.b.c, A.b.h.x, polyOfPiece(B));
    (*sat).n = h.n;
    if (h.hit) { addFound(&found, h.onSphere, h.onBox, SPHERE_FEATURE); }
    return found;
  }
  if (isSpherePiece(B)) {
    let h = sphereHull(B.b.c, B.b.h.x, polyOfPiece(A));
    (*sat).n = -h.n;
    if (h.hit) { addFound(&found, h.onBox, h.onSphere, SPHERE_FEATURE); }
    return found;
  }
${capsules ? `  if (A.kind == PIECE_CAPSULE) {
    let hit = capsuleHull(segmentOf(A.b), polyOfPiece(B));
    (*sat).n = hit.n;
    return hit.found;
  }
  if (B.kind == PIECE_CAPSULE) {
    let hit = capsuleHull(segmentOf(B.b), polyOfPiece(A));
    (*sat).n = -hit.n;
    for (var i = 0u; i < hit.found.count; i++) { addFound(&found, hit.found.xB[i], hit.found.xA[i], hit.found.feature[i]); }
    return found;
  }
` : `  // A capsule never meets a hull (World refuses them together)
  if (A.kind == PIECE_CAPSULE || B.kind == PIECE_CAPSULE) { return found; }
`}${treads ? `  if (rollingPair(polyOfPiece(A), polyOfPiece(B), sat, &found)) { return found; }
` : ''}  return collidePoly(polyOfPiece(A), polyOfPiece(B), sat);
}

/** A part pair's contact key: compoundHullKey's with a hull piece, else compoundKey's; rolling with a sphere or capsule. */
fn pieceKey(raw: u32, A: Piece, B: Piece) -> u32 {${treads ? `
  // Kind 3 also carries spheres and capsule features. Preserve the tread
  // marker (bit 12) plus its face/edge and endpoint in the low nine bits.
  if (isTreadKey(raw)) { return compoundHullKey(raw, A.child, B.child, true) | (raw & 0x11ffu); }` : ''}
  let rolling = A.kind == PIECE_SPHERE || A.kind == PIECE_CAPSULE || B.kind == PIECE_SPHERE || B.kind == PIECE_CAPSULE;
  if (A.kind == PIECE_HULL || B.kind == PIECE_HULL) { return compoundHullKey(raw, A.child, B.child, rolling); }
  return compoundKey(raw, A.child, B.child, rolling);
}
`;

const childMaskWGSL = (capsuleHulls: boolean) => /* wgsl */ `
/** A sphere around the other body in each child's box frame. Keep child order, but close up the gaps
 * before expensive hull tests so neighbouring threads can test their first survivor together. */
fn childMask(body: u32, header: u32, count: u32, other: u32, radius: f32, lane: u32) -> u32 {
  if (count <= GEOMETRY_SLOTS) { return select(0u, 1u << lane, lane < count); }
  let centre = bodies[other].pos.xyz;
  let p = qrotate(qconj(bodies[body].rot), centre - bodies[body].pos.xyz);
  // Allow for roundoff in the two inverse rotations and a large world-space origin.
  let scale = max(max(length(centre), length(bodies[body].pos.xyz)), bodies[body].moment.w);
  let reach = radius + 10.0 * PLANE_EPSILON + 4e-6 * scale;
  var mask = 0u;
  for (var child = 0u; child < count; child++) {
    let off = header + 1u + 3u * child;
    let place = bitcast<vec4f>(geometry[off]);
    let local = qrotate(qconj(bitcast<vec4f>(geometry[off + 1u])), p - place.xyz);
    let outside = max(abs(local) - 0.5 * bitcast<vec3f>(geometry[off + 2u].xyz), vec3f(0.0));
    var keep = dot(outside, outside) <= reach * reach;${capsuleHulls ? `
    // hullOver accepts a capsule end just beyond a face boundary. A Euclidean box miss at a
    // corner cannot rule this out. A hull plane beyond the capsule's whole reach can (least in
    // capsuleHull). For a capsule child the hull is in the other frame, so keep the serial test.
    let shape = bodies[other].angVel.w;
    if (!keep && shape == SHAPE_CAPSULE && place.w >= SHAPE_HULL) {
      let head = geometry[u32(place.w - SHAPE_HULL + 0.5)];
      keep = true;
      for (var f = 0u; f < head.w; f++) {
        let plane = bitcast<vec4f>(geometry[head.z + 2u * f]);
        if (dot(local, plane.xyz) > plane.w + reach) { keep = false; break; }
      }
    }
    if (place.w == SHAPE_CAPSULE && shape >= SHAPE_HULL) { keep = true; }` : ''}
    if (keep) { mask |= 1u << child; }
  }
  if (countOneBits(mask) > GEOMETRY_SLOTS) { return select(0u, mask, lane == 0u); }
  for (var i = 0u; i < lane; i++) { mask &= mask - 1u; }
  return mask & (0u - mask);
}
`;

/**
 * A compound's children against a mesh or heightfield (body m): the sphere-child routine, the capsule and box children's
 * (`children`: childCapsuleContacts and childPolyContacts, the bodies' own templates instantiated by the geometry
 * module, wgsl-geometry.ts) and the dispatcher. `heightfields`: the module walks heightfield records too.
 */
const compoundMeshWGSL = (children: string, heightfields: boolean, hulls: boolean): string => /* wgsl */ `
${COMPOUND_MESH_KEYS_WGSL}
const STAGED_COMPOUND_MESH = ${STAGED_COMPOUND_MESH}u;
const STAGED_COMPOUND_A = ${STAGED_COMPOUND_A}u;
const COMPOUND_MESH_SLOTS = ${COMPOUND_MESH_SLOTS}u;

/** A box child's GeoPoly (its half extents; the box accessors of ./wgsl-geometry-poly.ts). */
fn geoBoxOf(h: vec3f) -> GeoPoly {
  var P: GeoPoly;
  P.h = h;
  P.hull = POLY_BOX;
  P.nv = 8u; P.nf = 6u; P.ne = 12u;
  return P;
}
${hulls ? `
/** A box or hull child's GeoPoly (a hull's record offsets, as geoPolyOf reads a hull body's). */
fn geoPieceOf(C: Piece) -> GeoPoly {
  if (C.kind != PIECE_HULL) { return geoBoxOf(C.b.h); }
  var P: GeoPoly;
  P.h = C.b.h;
  let h0 = geometry[C.hull];
  let h1 = geometry[C.hull + 1u];
  P.hull = C.hull;
  P.vs = h0.x; P.nv = h0.y; P.fs = h0.z; P.nf = h0.w;
  P.es = h1.x; P.ne = h1.y; P.is = h1.z;
  return P;
}
` : ''}
/** Sphere child C (radius C.b.h.x) of compound o against mesh body m: sphereTriangle per candidate, one slot a normal, as a sphere body's. */
fn childSphereContacts(pr: vec2u, m: u32, o: u32, C: Piece, made: ptr<function, u32>) {
  let h = u32(SHAPE_GEOMETRY - bodies[m].angVel.w + 0.5);
  let h1 = geometry[h + 1u];
  if (geometry[h].x != MESH_KIND${heightfields ? ' && geometry[h].x != HEIGHTFIELD_KIND' : ''}) { return; }
  let r = C.b.h.x;
  let qm = bodies[m].rot;
  let cm = bodies[m].pos.xyz;
  let p = qrotate(qconj(qm), C.b.c - cm);
  let thickness = min(r, GEOMETRY_THICKNESS);
  let meshDouble = (h1.w & MESH_FLAG_DOUBLE_SIDED) != 0u;
  var sn: array<vec3f, GEOMETRY_SLOTS>;
  var sd: array<f32, GEOMETRY_SLOTS>;
  var sp: array<vec3f, GEOMETRY_SLOTS>;
  var sk: array<u32, GEOMETRY_SLOTS>;
  var slots = 0u;
  var report = 0u;
  var tested = 0u;
  var walk = meshBoxWalk(h, p - vec3f(r), p + vec3f(r));
  loop {
    let t = meshNextInBox(&walk);
    if (t == MESH_DONE) { break; }
    if (tested >= GEOMETRY_TRIANGLE_CAP) {
      report |= STAGED_TRIANGLE_CAP;
      break;
    }
    tested += 1u;
    let tv = meshTriangle(&walk, t);
    let hit = sphereTriangle(p, r, thickness, meshVertex(&walk, tv.x), meshVertex(&walk, tv.y), meshVertex(&walk, tv.z), tv.w, meshDouble);
    if (!hit.hit) { continue; }
    let key = (t << GEOMETRY_KEY_SHIFT) | hit.feature | SDF_ROLLING_BIT;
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
    if (hit.depth > sd[best] || (hit.depth == sd[best] && key < sk[best])) {
      sn[best] = hit.n; sd[best] = hit.depth; sp[best] = hit.onTri; sk[best] = key;
    }
  }
  if (walk.flags != 0u) { report |= STAGED_WALK; }
  if (report != 0u) { atomicOr(&counters[C_STAGED], report); }
  let capacity = arrayLength(&staging) / STAGED_VEC4S;
  let a = max(pr.x, pr.y);
  let b = min(pr.x, pr.y);
  let sphereIsA = o == a;
  let friction = sqrt(C.friction * bodies[m].pos.w);
  for (var i = 0u; i < slots; i++) {
    if (*made >= COMPOUND_MESH_SLOTS) {
      atomicOr(&counters[C_STAGED], STAGED_SLOTS);
      return;
    }
    *made += 1u;
    let s = atomicAdd(&counters[C_STAGED], 1u) & STAGED_MASK;
    if (s >= capacity) {
      atomicOr(&counters[C_OVERFLOW], OVERFLOW_GEOMETRY);
      return;
    }
    let n = qrotate(qm, sn[i]);
    let onSphere = C.b.c - n * r;
    let onMesh = cm + qrotate(qm, sp[i]);
    let at = s * STAGED_VEC4S;
    staging[at] = vec4u(a, b, 1u, STAGED_COMPOUND | STAGED_COMPOUND_MESH | select(0u, STAGED_COMPOUND_A, sphereIsA));
    staging[at + 1u] = bitcast<vec4u>(vec4f(select(-n, n, sphereIsA), friction));
    staging[at + 2u] = vec4u(bitcast<vec3u>(select(onMesh, onSphere, sphereIsA)), compoundMeshKey(sk[i], C.child));
    staging[at + 3u] = vec4u(bitcast<vec3u>(select(onSphere, onMesh, sphereIsA)), 0u);
  }
}
${children}
/** Compound o against mesh or heightfield body m: each child whose bounding sphere reaches the mesh's, by its shape. */
fn compoundGeometryContacts(pr: vec2u, m: u32, o: u32) {
  let hc = u32(SHAPE_GEOMETRY - bodies[o].angVel.w + 0.5);
  let n = geometry[hc].y;
  let centre = bodies[m].pos.xyz;
  let reach = bodies[m].moment.w;
  var made = 0u;
  for (var k = 0u; k < n; k++) {
    let C = childPiece(o, hc, k);
    let d = C.b.c - centre;
    if (dot(d, d) > (C.reach + reach) * (C.reach + reach)) { continue; }
    if (C.kind == PIECE_BOX${hulls ? ' || C.kind == PIECE_HULL' : ''}) { childPolyContacts(pr, m, o, C, &made); }
    else if (C.b.h.y <= C.b.h.x) { childSphereContacts(pr, m, o, C, &made); }
    else { childCapsuleContacts(pr, m, o, C, &made); }
  }
}
`;

/**
 * compoundContacts and what it needs, for makeGeometryContactsWGSL's compound variant. `capsuleTriangles`: the module has
 * the capsule-triangle code (its capsule constants are not repeated); `meshChildren` (the child capsule and box
 * routines, see compoundMeshWGSL): compounds collide with meshes and heightfields (over the module's `heightfields`);
 * null: such pairs are skipped. `hulls` (2026-12-04): hull children (the file's comment; `meshChildren` must then be
 * the `childHulls` text). `capsuleHulls` (STE-4440, with `hulls`): capsules and hulls collide.
 */
export const makeCompoundWGSL = (capsuleTriangles: boolean, meshChildren: string | null = null, heightfields = false, hulls = false, capsuleHulls = false, wide = false, rolling = false): string => {
  const treads = rolling && hulls;
  const meshes = meshChildren !== null;
  return /* wgsl */ `
// --- Compounds (WC-10, ./wgsl-compound.ts) -------------------------------------------------------------------
${makeBoxNarrowphaseWGSL(false)}
${capsuleText(capsuleTriangles)}
${COMPOUND_KEYS_WGSL}${hulls ? (capsuleHulls ? COMPOUND_CAPSULE_HULL_KEYS_WGSL + hullText(wide) + COMPOUND_CAPSULE_HULL_WGSL : COMPOUND_HULL_KEYS_WGSL + hullText(wide)) : ''}${treads ? ROLLING_CYLINDER_WGSL.replaceAll('hulls[', 'geometry[') : ''}
const COMPOUND_KIND = ${GEOMETRY_KIND.COMPOUND}u;
const STAGED_COMPOUND = ${STAGED_COMPOUND}u;
const PIECE_BOX = 0u;
const PIECE_SPHERE = 1u;
const PIECE_CAPSULE = 2u;

/** One side of a child pair: a child at its world pose, or a whole body. As a Box: a sphere's radius is h.x, a capsule's h.x, its h + r h.y, its axis ax[1]. */
struct Piece {
  b: Box,
  q: vec4f,
  kind: u32,
  friction: f32,
  child: u32,
  reach: f32,${hulls ? `
  /** A hull piece's record header (geometry buffer). */
  hull: u32,` : ''}
}
${hulls ? pieceHullText(capsuleHulls, treads) : ''}${wide ? childMaskWGSL(capsuleHulls) : ''}
fn isCompound(i: u32) -> bool {
  if (!isGeometry(i)) { return false; }
  return geometry[u32(SHAPE_GEOMETRY - bodies[i].angVel.w + 0.5)].x == COMPOUND_KIND;
}

/** A whole body as the contacts module collides it: spheres and particles as spheres, capsules, ${hulls ? 'native hulls as hulls, ' : ''}anything else as its box. */
fn bodyPiece(i: u32) -> Piece {
  var P: Piece;
  P.b = makeBox(i);
  P.q = bodies[i].rot;
  let shape = bodies[i].angVel.w;
  P.kind = PIECE_BOX;
  if (shape == SHAPE_SPHERE || shape == SHAPE_PARTICLE) { P.kind = PIECE_SPHERE; }
  if (shape == SHAPE_CAPSULE) { P.kind = PIECE_CAPSULE; }${hulls ? `
  // A native hull body (2026-12-04): SHAPE_HULL + its record's header offset, the record a hull part's (the geometry
  // buffer is the hull buffer), its box its principal box
  if (shape >= SHAPE_HULL - 0.5) {
    P.kind = PIECE_HULL;
    P.hull = u32(shape - SHAPE_HULL + 0.5);
  }` : ''}
  P.friction = bodies[i].pos.w;
  P.child = 0u;
  P.reach = bodies[i].moment.w;
  return P;
}

/** Child k of compound body i, whose record's header is at h, at its world pose. */
fn childPiece(i: u32, h: u32, k: u32) -> Piece {
  let at = h + 1u + 3u * k;
  let place = bitcast<vec4f>(geometry[at]);
  let turn = bitcast<vec4f>(geometry[at + 1u]);
  let size = bitcast<vec4f>(geometry[at + 2u]);
  let qb = bodies[i].rot;
  var P: Piece;
  P.q = qmul(qb, turn);
  P.b.c = bodies[i].pos.xyz + qrotate(qb, place.xyz);
  P.b.h = size.xyz * 0.5;
  P.b.ax[0] = qrotate(P.q, vec3f(1.0, 0.0, 0.0));
  P.b.ax[1] = qrotate(P.q, vec3f(0.0, 1.0, 0.0));
  P.b.ax[2] = qrotate(P.q, vec3f(0.0, 0.0, 1.0));
  // A sphere child is a capsule of zero length (its h + r is r), as in the reference compound
  P.kind = select(PIECE_BOX, PIECE_CAPSULE, place.w == SHAPE_SPHERE || place.w == SHAPE_CAPSULE);${hulls ? `
  // A hull child: SHAPE_HULL + its record's header offset (its box is its principal box)
  if (place.w >= SHAPE_HULL - 0.5) {
    P.kind = PIECE_HULL;
    P.hull = u32(place.w - SHAPE_HULL + 0.5);
  }` : ''}
  P.friction = size.w;
  P.child = k;
  // A box's half diagonal; a capsule's h + r (a sphere's radius) is h.y${hulls ? '; a hull\'s box\'s half diagonal' : ''}
  P.reach = select(P.b.h.y, length(P.b.h), P.kind == PIECE_BOX${hulls ? ' || P.kind == PIECE_HULL' : ''});
  return P;
}

/** Two pieces' contacts, as the narrowphase finds them for bodies of those shapes (in its order of cases); sat.n from A towards B. */
fn collidePieces(A: Piece, B: Piece, sat: ptr<function, Sat>) -> Found {
  if (A.kind == PIECE_SPHERE && B.kind == PIECE_SPHERE) { return sphereSphere(A.b, B.b, sat); }${hulls ? `
  if (A.kind == PIECE_HULL || B.kind == PIECE_HULL) { return collideHullPieces(A, B, sat); }` : ''}
  if (A.kind == PIECE_CAPSULE || B.kind == PIECE_CAPSULE) {
    var hit: CapsuleHit;
    if (A.kind == PIECE_CAPSULE && B.kind == PIECE_CAPSULE) {
      hit = capsuleCapsule(segmentOf(A.b), segmentOf(B.b));
      (*sat).n = hit.n;
      return hit.found;
    }
    // The capsule first
    let capsuleA = A.kind == PIECE_CAPSULE;
    var C = A;
    var O = B;
    if (!capsuleA) {
      C = B;
      O = A;
    }
    if (O.kind == PIECE_SPHERE) { hit = capsuleSphere(segmentOf(C.b), O.b.c, O.b.h.x); }
    else { hit = capsuleBox(segmentOf(C.b), O.b, O.q); }
    if (capsuleA) {
      (*sat).n = hit.n;
      return hit.found;
    }
    (*sat).n = -hit.n;
    var found = hit.found;
    for (var i = 0u; i < found.count; i++) {
      found.xA[i] = hit.found.xB[i];
      found.xB[i] = hit.found.xA[i];
    }
    return found;
  }
  if (A.kind == PIECE_SPHERE || B.kind == PIECE_SPHERE) {
    var found: Found;
    if (A.kind == PIECE_SPHERE) {
      let h = sphereBox(A.b, B.b, B.q);
      (*sat).n = h.n;
      if (h.hit) { addFound(&found, h.onSphere, h.onBox, SPHERE_FEATURE); }
    } else {
      let h = sphereBox(B.b, A.b, A.q);
      (*sat).n = -h.n;
      if (h.hit) { addFound(&found, h.onBox, h.onSphere, SPHERE_FEATURE); }
    }
    return found;
  }
  return collide(A.b, B.b, sat);
}

/**
 * A pair with a compound (either side; a > b as every manifold has them): one staged manifold a touching child pair, at
 * most GEOMETRY_SLOTS a body pair, the deepest (STAGED_SLOTS reports the rest).
 */
fn compoundContacts(pr: vec2u${wide ? ', lane: u32' : ''}) {
  let a = max(pr.x, pr.y);
  let b = min(pr.x, pr.y);
  let ca = isCompound(a);
  let cb = isCompound(b);${wide ? `
  if (lane != 0u && isGeometry(a) && isGeometry(b)) { return; }` : ''}
${meshes ? `  // A static mesh or heightfield: the children against its triangles
  if (!ca && isGeometry(a)) {
    compoundGeometryContacts(pr, a, b);
    return;
  }
  if (!cb && isGeometry(b)) {
    compoundGeometryContacts(pr, b, a);
    return;
  }
${hulls ? `  // Native hulls collide as hull pieces (bodyPiece, 2026-12-04)` : `  // Native hulls are not collided with compounds yet (World refuses them together)
  if (bodies[a].angVel.w >= SHAPE_HULL || bodies[b].angVel.w >= SHAPE_HULL) { return; }`}` : hulls ? `  // Static meshes and heightfields are not collided with compounds here (World refuses them together); native hulls
  // are, as hull pieces (bodyPiece, 2026-12-04)
  if ((!ca && isGeometry(a)) || (!cb && isGeometry(b))) { return; }` : `  // Static meshes, heightfields and native hulls are not collided with compounds here (World refuses them together)
  if ((!ca && isGeometry(a)) || (!cb && isGeometry(b)) || bodies[a].angVel.w >= SHAPE_HULL || bodies[b].angVel.w >= SHAPE_HULL) { return; }`}
  var ha = 0u;
  var hb = 0u;
  var na = 1u;
  var nb = 1u;
  if (ca) {
    ha = u32(SHAPE_GEOMETRY - bodies[a].angVel.w + 0.5);
    na = geometry[ha].y;
  }
  if (cb) {
    hb = u32(SHAPE_GEOMETRY - bodies[b].angVel.w + 0.5);
    nb = geometry[hb].y;
  }
  // A dynamic particle against a fixed compound is detected within Params.up.w (speculative contacts, as against a fixed
  // body or a mesh): its sphere grown by that, its points moved back onto it
  let particleA = bodies[a].angVel.w == SHAPE_PARTICLE && bodies[a].size.w > 0.0 && bodies[b].size.w <= 0.0;
  let particleB = bodies[b].angVel.w == SHAPE_PARTICLE && bodies[b].size.w > 0.0 && bodies[a].size.w <= 0.0;
  let pad = select(0.0, params.up.w, (particleA || particleB) && params.up.w > 0.0);
  let capacity = arrayLength(&staging) / STAGED_VEC4S;
  let centreB = bodies[b].pos.xyz;
  let reachB = bodies[b].moment.w;
  var made = 0u;
  var report = 0u;
  // The GEOMETRY_SLOTS deepest touching part pairs are kept, not the first: each kept one's staging slot and depth (its
  // deepest point along the normal), and a deeper one past the budget overwrites the shallowest in place (its new key
  // costs that manifold's warm start, never a wrong contact)
  var keptSlot: array<u32, GEOMETRY_SLOTS>;
  var keptDepth: array<f32, GEOMETRY_SLOTS>;
${wide ? `  var maskA = (1u << na) - 1u;
  if (!cb) { maskA = childMask(a, ha, na, b, reachB + pad, lane); }
  while (maskA != 0u) {
    let i = firstTrailingBit(maskA);
    maskA &= maskA - 1u;` : '  for (var i = 0u; i < na; i++) {'}
    var A: Piece;
    if (ca) { A = childPiece(a, ha, i); } else { A = bodyPiece(a); }
    if (particleA) { A.b.h.x += pad; A.reach += pad; }
    // Against B's bounding sphere first
    let dB = A.b.c - centreB;
    if (dot(dB, dB) > (A.reach + reachB) * (A.reach + reachB)) { continue; }
${wide ? `    var maskB = (1u << nb) - 1u;
    if (!ca) { maskB = childMask(b, hb, nb, a, A.reach, lane); }
    while (maskB != 0u) {
      let j = firstTrailingBit(maskB);
      maskB &= maskB - 1u;` : '    for (var j = 0u; j < nb; j++) {'}
      var B: Piece;
      if (cb) { B = childPiece(b, hb, j); } else { B = bodyPiece(b); }
      if (particleB) { B.b.h.x += pad; B.reach += pad; }
      let d = A.b.c - B.b.c;
      if (dot(d, d) > (A.reach + B.reach) * (A.reach + B.reach)) { continue; }
      var sat: Sat;
      var found = collidePieces(A, B, &sat);
      if (found.count == 0u) { continue; }
      var depth = -1.0e30; // finite: found.count >= 1 sets it
      for (var k = 0u; k < found.count; k++) {
        if (particleA) { found.xA[k] -= sat.n * pad; }
        if (particleB) { found.xB[k] += sat.n * pad; }
        depth = max(depth, dot(found.xA[k] - found.xB[k], sat.n));
      }
      var s: u32;
      if (made == GEOMETRY_SLOTS) {
        report |= STAGED_SLOTS;
        var low = 0u;
        for (var m = 1u; m < GEOMETRY_SLOTS; m++) {
          if (keptDepth[m] < keptDepth[low]) { low = m; }
        }
        if (depth <= keptDepth[low]) { continue; }
        s = keptSlot[low];
        keptDepth[low] = depth;
      } else {
        s = atomicAdd(&counters[C_STAGED], 1u) & STAGED_MASK;
        if (s >= capacity) {
          atomicOr(&counters[C_OVERFLOW], OVERFLOW_GEOMETRY);
          return;
        }
        keptSlot[made] = s;
        keptDepth[made] = depth;
        made += 1u;
      }
${hulls ? '' : `      let rolling = A.kind != PIECE_BOX || B.kind != PIECE_BOX;
`}      let at = s * STAGED_VEC4S;
      staging[at] = vec4u(a, b, found.count, STAGED_COMPOUND | select(0u, 1u, pad > 0.0));
      staging[at + 1u] = bitcast<vec4u>(vec4f(-sat.n, sqrt(A.friction * B.friction)));${treads ? `
      if (isTreadKey(found.feature[0])) {
        staging[at + STAGED_VEC4S - 1u].w = bitcast<u32>(treadPairPenalty(a, b, polyOfPiece(A), polyOfPiece(B), sat.n, found.count));
      }` : ''}
      for (var k = 0u; k < found.count; k++) {
        staging[at + 2u + 2u * k] = vec4u(bitcast<vec3u>(found.xA[k]), ${hulls ? 'pieceKey(found.feature[k], A, B)' : 'compoundKey(found.feature[k], A.child, B.child, rolling)'});
        staging[at + 3u + 2u * k] = vec4u(bitcast<vec3u>(found.xB[k]), 0u);
      }
    }
  }
  if (report != 0u) { atomicOr(&counters[C_STAGED], report); }
}
${meshes ? compoundMeshWGSL(meshChildren, heightfields, hulls) : ''}
`;
};

/** geometryContacts' compound branch, first thing for every geometry pair. */
export const compoundBranch = (wide: boolean): string => `  // Compounds (WC-10): their own child loop and staging (./wgsl-compound.ts)
  if (isCompound(pr.x) || isCompound(pr.y)) {
    compoundContacts(pr${wide ? ', gid.x % GEOMETRY_SLOTS' : ''});
    return;
  }
${wide ? '  if (gid.x % GEOMETRY_SLOTS != 0u) { return; }\n' : ''}`;

/**
 * Ray against a compound record (the geometry raycast's compound variant, raycast.ts makeRaycastWGSL `compounds`):
 * each child in its own frame (box slabs, sphere, capsule, a hull's face planes (2026-12-04) as the body shapes' ray
 * code), the nearest. `tri` is the child's index. o and d are in the body's frame.
 */
export const makeCompoundRayWGSL = (buffer: string): string => /* wgsl */ `
const COMPOUND_KIND = ${GEOMETRY_KIND.COMPOUND}u;

/** A ray (child frame, unit d) against a capsule along y of radius r and half segment h (h = 0: a sphere); t -1 on a miss. */
fn compoundRayRound(o: vec3f, d: vec3f, r: f32, h: f32) -> vec4f {
  let axis = vec3f(0.0, clamp(o.y, -h, h), 0.0);
  if (dot(o - axis, o - axis) <= r * r) { return vec4f(-d, 0.0); }
  var t = 3.0e38;
  let a = d.x * d.x + d.z * d.z;
  if (h > 0.0 && a > 1.0e-12) {
    let bh = o.x * d.x + o.z * d.z;
    let disc = bh * bh - a * (o.x * o.x + o.z * o.z - r * r);
    if (disc >= 0.0) {
      let s = (-bh - sqrt(disc)) / a;
      if (s >= 0.0 && abs(o.y + d.y * s) <= h) { t = s; }
    }
  }
  for (var k = 0u; k < 2u; k++) {
    let oc = o - vec3f(0.0, select(-h, h, k == 1u), 0.0);
    let bh = dot(oc, d);
    let disc = bh * bh - (dot(oc, oc) - r * r);
    if (disc >= 0.0) {
      let s = -bh - sqrt(disc);
      if (s >= 0.0) { t = min(t, s); }
    }
  }
  if (t >= 3.0e38) { return vec4f(0.0, 0.0, 0.0, -1.0); }
  let p = o + d * t;
  return vec4f(normalize(p - vec3f(0.0, clamp(p.y, -h, h), 0.0)), t);
}

/** A ray (child frame) against a box of half extents e: slabs; t -1 on a miss, 0 from inside. */
fn compoundRayBox(o: vec3f, d: vec3f, e: vec3f) -> vec4f {
  var tin = -3.0e38;
  var tout = 3.0e38;
  var n = vec3f(0.0);
  for (var k = 0u; k < 6u; k++) {
    let axis = k / 2u;
    var u = vec3f(0.0);
    u[axis] = select(-1.0, 1.0, k % 2u == 0u);
    let denom = dot(u, d);
    let dist = e[axis] - dot(u, o);
    if (abs(denom) < 1.0e-12) {
      if (dist < 0.0) { return vec4f(0.0, 0.0, 0.0, -1.0); }
      continue;
    }
    let s = dist / denom;
    if (denom < 0.0) {
      if (s > tin) { tin = s; n = u; }
    } else {
      tout = min(tout, s);
    }
    if (tin > tout) { return vec4f(0.0, 0.0, 0.0, -1.0); }
  }
  if (tout < 0.0) { return vec4f(0.0, 0.0, 0.0, -1.0); }
  if (tin <= 0.0) { return vec4f(-d, 0.0); }
  return vec4f(n, tin);
}

/** A ray (child frame) against the hull whose record's header is at hh: its face planes as the box's slabs; t -1 on a miss, 0 from inside. */
fn compoundRayHull(o: vec3f, d: vec3f, hh: u32) -> vec4f {
  let head = ${buffer}[hh];
  var tin = -3.0e38;
  var tout = 3.0e38;
  var n = vec3f(0.0);
  for (var k = 0u; k < head.w; k++) {
    let plane = bitcast<vec4f>(${buffer}[head.z + 2u * k]);
    let denom = dot(plane.xyz, d);
    let dist = plane.w - dot(plane.xyz, o);
    if (abs(denom) < 1.0e-12) {
      if (dist < 0.0) { return vec4f(0.0, 0.0, 0.0, -1.0); }
      continue;
    }
    let s = dist / denom;
    if (denom < 0.0) {
      if (s > tin) { tin = s; n = plane.xyz; }
    } else {
      tout = min(tout, s);
    }
    if (tin > tout) { return vec4f(0.0, 0.0, 0.0, -1.0); }
  }
  if (tout < 0.0) { return vec4f(0.0, 0.0, 0.0, -1.0); }
  if (tin <= 0.0) { return vec4f(-d, 0.0); }
  return vec4f(n, tin);
}

fn compoundRayHit(g: u32, o: vec3f, d: vec3f, tMax: f32) -> MeshRayHit {
  var best = MeshRayHit(-1.0, 0u, vec3f(0.0));
  let count = ${buffer}[g].y;
  for (var k = 0u; k < count; k++) {
    let at = g + 1u + 3u * k;
    let place = bitcast<vec4f>(${buffer}[at]);
    let q = bitcast<vec4f>(${buffer}[at + 1u]);
    let half = bitcast<vec4f>(${buffer}[at + 2u]).xyz * 0.5;
    let inv = vec4f(-q.xyz, q.w);
    let oc = turn(inv, o - place.xyz);
    let dc = turn(inv, d);
    var hit: vec4f;
    if (place.w == ${SHAPE_CAPSULE}.0) { hit = compoundRayRound(oc, dc, half.x, max(half.y - half.x, 0.0)); }
    else if (place.w == ${SHAPE_SPHERE}.0) { hit = compoundRayRound(oc, dc, half.x, 0.0); }
    else if (place.w >= ${SHAPE_HULL}.0 - 0.5) { hit = compoundRayHull(oc, dc, u32(place.w - ${SHAPE_HULL}.0 + 0.5)); }
    else { hit = compoundRayBox(oc, dc, half); }
    if (hit.w < 0.0 || hit.w > tMax) { continue; }
    if (best.t < 0.0 || hit.w < best.t) { best = MeshRayHit(hit.w, k, turn(q, hit.xyz)); }
  }
  return best;
}
`;
