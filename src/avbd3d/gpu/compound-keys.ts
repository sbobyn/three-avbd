// Contact keys of compound child pairs (docs/WORLD_COLLIDERS_DESIGN.md §3 "Contact keys per child", STE-3343 WC-10).
// A compound's contacts are staged on the geometry path, one manifold a touching child pair; their keys carry the
// two children, so a warm start finds its own child pair's previous manifold and point:
//
//   bits 22-25  child of A (the pair's higher body index; 0 for a body that is not a compound)
//   bits 18-21  child of B
//   bits 0-17   the child pair's feature, repacked from the box narrowphase's key (repackFeature)
//   bit 29      SDF_ROLLING_BIT when either child is a sphere, particle or capsule: lever arms at the step-start
//               rotation and no kept anchors, as the contacts module treats any pair with one
//
// Bits 26 (the sensor preparation's) and 31 (STICK_BIT) stay clear. The box narrowphase's keys (wgsl-collision.ts
// faceManifold, edgeContact; wgsl-capsule.ts; SPHERE_FEATURE) use bits 24-25 for their kind, 16-17, 8-9 and 0-2 for
// axes and the clipped point (face), 8-9 and 0-1 for the edges (edge), and bits 0-6 under the sphere tag (kind 3) for
// sphere and capsule features: nine bits hold every one of them. A child pair with a hull part (2026-12-04) keys the hull
// narrowphase's features with repackHullFeature instead (below). The CPU test (tests/compound-keys.test.ts) enumerates
// every key the narrowphases make and checks the table is one-to-one for every child pair.

import { CAPSULE_BOX_EDGE, CAPSULE_BOX_FACE, CAPSULE_BOX_POINT, CAPSULE_CAPSULE, CAPSULE_FEATURE } from '../ref/capsule.ts';
import { MAX_HULL_VERTICES } from '../hull.ts';
import { SDF_ROLLING_BIT, SPHERE_FEATURE } from './layout.ts';

/** Where the capsule against hull features (./wgsl-capsule-hull.ts) of an edge start, after two for each face; and the one point's. */
export const CAPSULE_HULL_EDGE = 128;
export const CAPSULE_HULL_POINT = 508;

export const COMPOUND_CHILD_A_SHIFT = 22;
export const COMPOUND_CHILD_B_SHIFT = 18;
/** Bits 18-25: both children. */
export const COMPOUND_CHILD_MASK = 0xff << COMPOUND_CHILD_B_SHIFT;
/** Bits 0-17: the repacked feature. */
export const COMPOUND_FEATURE_MASK = (1 << COMPOUND_CHILD_B_SHIFT) - 1;

/** The box narrowphase's feature kinds (bits 24-25 of its keys): face of A, face of B, edge, and the sphere tag. */
const KIND_SPHERE = 3;

/**
 * Every feature key the box, sphere and capsule narrowphases (wgsl-collision.ts, wgsl-capsule.ts) can give a contact:
 * faces (kind 0 or 1, reference axis, incident axis, clipped point 0-7), edges (kind 2, axis of A, axis of B), the
 * sphere feature, and the capsule features (box faces, box edges, the one point, capsule-capsule).
 */
export function boxFamilyKeys(): number[] {
  const keys: number[] = [];
  for (const kind of [0, 1]) for (let r = 0; r < 3; r++) for (let i = 0; i < 3; i++) for (let p = 0; p < 8; p++) keys.push((kind << 24) | (r << 16) | (i << 8) | p);
  for (let a = 0; a < 3; a++) for (let b = 0; b < 3; b++) keys.push((2 << 24) | (a << 8) | b);
  keys.push(SPHERE_FEATURE);
  for (let f = 0; f < 12; f++) keys.push(CAPSULE_FEATURE | CAPSULE_BOX_FACE | f);
  for (let e = 0; e < 6; e++) keys.push(CAPSULE_FEATURE | CAPSULE_BOX_EDGE | e);
  keys.push(CAPSULE_FEATURE | CAPSULE_BOX_POINT);
  for (let c = 0; c < 3; c++) keys.push(CAPSULE_FEATURE | CAPSULE_CAPSULE | c);
  return keys;
}

/**
 * A box-family feature key in 9 bits: kind (2) at 7-8; for boxes the reference or A's axis (2) at 5-6, the incident or
 * B's axis (2) at 3-4 and the clipped point (3) at 0-2; under the sphere tag, the sphere or capsule feature's low 7 bits.
 */
export function repackFeature(raw: number): number {
  const kind = (raw >>> 24) & 3;
  if (kind === KIND_SPHERE) return (kind << 7) | (raw & 0x7f);
  return (kind << 7) | (((raw >>> 16) & 3) << 5) | (((raw >>> 8) & 3) << 3) | (raw & 7);
}

/** The key of a compound child pair's contact (the layout above), as an unsigned 32-bit number. */
export function compoundKey(raw: number, childA: number, childB: number, rolling: boolean): number {
  return ((childA << COMPOUND_CHILD_A_SHIFT) | (childB << COMPOUND_CHILD_B_SHIFT) | repackFeature(raw) | (rolling ? SDF_ROLLING_BIT : 0)) >>> 0;
}

// --- Hull parts (WC-10, 2026-12-04) ------------------------------------------------------------------------------
//
// A child pair with a hull part and no sphere (hull against hull or box, wgsl-hull.ts collidePoly) keys its contacts
// as the hull narrowphase does: a face contact (kind 0 or 1) by its reference face, incident face and clipped point's
// index (MAX_CLIP, up to 63), an edge contact (kind 2) by its two edges. A hull of MAX_HULL_VERTICES vertices has at
// most 2V - 4 = 60 faces and 3V - 6 = 90 edges, so the 18 bits hold them as
//
//   bits 16-17  kind
//   face:       bits 10-15 reference face, 4-9 incident face, 0-3 the clipped point's index
//   edge:       bits 7-13 edge of A, 0-6 edge of B
//   sphere:     (a sphere against a hull, sphereHull: SPHERE_FEATURE) kind 3, the feature's low 7 bits
//   capsule:    (a capsule against a hull, ./wgsl-capsule-hull.ts, STE-4440) kind 3, the feature's low 9 bits
//   tread:      (a rolling cylinder against a box or hull, STE-4474) kind 3, bit 12 and the low 9 bits
//
// exactly, but for a clipped point's index of 16 or more, which is hashed into 4 bits, (p & 15) ^ (p >> 4), and sets
// bit 28 (COMPOUND_MESH_FOLDED_BIT, below). This is the readback format. For warm starts the GPU also keeps the
// index's group of 16 (STE-4444), so even a 62-point clipped face has a one-to-one key. A child pair's shapes never
// change, so its keys never meet the box family's.

/** Faces and edges a hull of MAX_HULL_VERTICES vertices can have (Euler: a triangulated hull's), within 6 and 7 bits. */
export const HULL_MAX_FACES = 2 * MAX_HULL_VERTICES - 4;
export const HULL_MAX_EDGES = 3 * MAX_HULL_VERTICES - 6;
/** Clipped points' indices below this are kept exactly; from it on they are hashed (and the key flagged folded). */
export const HULL_EXACT_CLIP = 16;
/**
 * Hull vertex contacts (wgsl-hull-vertices.ts, the compound variant with `hullVertexContacts`, 2026-12-04): the hull
 * narrowphase keys a vertex contact as a face contact whose clipped point's index is HULL_VERTEX_INDEX + the vertex
 * (below MAX_HULL_VERTICES = 32). The feature returned by readContactList keeps this vertex exactly.
 * Only vertex features there carry COMPOUND_HULL_VERTEX_BIT (bit 27). The kind (0 or 1) is at bit 17,
 * reference face at 11-16, incident face at 5-10 and the vertex at 0-4.
 */
export const HULL_VERTEX_INDEX = 128;
export const COMPOUND_HULL_VERTEX_BIT = 1 << 27;

// A clipped point is always a face (kind 0 or 1), never a vertex. A folded key with bit 27 set is therefore
// unambiguous, including beside mesh keys (which never set bit 27). In that case bit 17, spare in the face kind,
// distinguishes 32–47 from 48–63. A folded key without bit 27 still names 16–31 or a folded mesh triangle.
/** A folded mesh triangle or the readback key of a clip index of 16 or more. */
export const COMPOUND_MESH_FOLDED_BIT = 1 << 28;
const LONG_CLIP = COMPOUND_HULL_VERTEX_BIT | COMPOUND_MESH_FOLDED_BIT;
const LAST_CLIP_GROUP = 1 << 17;

/** Restore the public folded feature without disturbing a vertex, a mesh triangle or either child. */
export function compoundContactFeature(key: number): number {
  return (key & LONG_CLIP) === LONG_CLIP ? (key & ~(COMPOUND_HULL_VERTEX_BIT | LAST_CLIP_GROUP)) >>> 0 : key;
}

/** A hull narrowphase key (wgsl-hull.ts) in 18 bits, with bit 28 when the clipped point's index was hashed (bit 27 for a vertex contact's). */
export function repackHullFeature(raw: number): number {
  const kind = (raw >>> 24) & 3;
  if (kind === KIND_SPHERE) return ((kind << 16) | (raw & 0x11ff)) >>> 0;
  if (kind === 2) return ((kind << 16) | (((raw >>> 8) & 0x7f) << 7) | (raw & 0x7f)) >>> 0;
  const p = raw & 0xff;
  if (p >= HULL_VERTEX_INDEX) return (COMPOUND_HULL_VERTEX_BIT | (kind << 17) | (((raw >>> 16) & 0x3f) << 11) | (((raw >>> 8) & 0x3f) << 5) | (p - HULL_VERTEX_INDEX)) >>> 0;
  const clip = p < HULL_EXACT_CLIP ? p : (p & 15) ^ (p >>> 4);
  return ((kind << 16) | (((raw >>> 16) & 0x3f) << 10) | (((raw >>> 8) & 0x3f) << 4) | clip | (p < HULL_EXACT_CLIP ? 0 : COMPOUND_MESH_FOLDED_BIT)) >>> 0;
}

/** The key of a contact of a child pair with a hull part (compoundKey's layout, repackHullFeature's feature). */
export function compoundHullKey(raw: number, childA: number, childB: number, rolling: boolean): number {
  return ((childA << COMPOUND_CHILD_A_SHIFT) | (childB << COMPOUND_CHILD_B_SHIFT) | repackHullFeature(raw) | (rolling ? SDF_ROLLING_BIT : 0)) >>> 0;
}

/** Every key the hull narrowphase gives a pair of hulls of up to MAX_HULL_VERTICES vertices (and the sphere feature). */
export function hullFamilyKeys(): number[] {
  const keys: number[] = [];
  for (const kind of [0, 1]) for (let r = 0; r < HULL_MAX_FACES; r++) for (let i = 0; i < HULL_MAX_FACES; i++) for (let p = 0; p < 64; p++) keys.push((kind << 24) | (r << 16) | (i << 8) | p);
  for (let a = 0; a < HULL_MAX_EDGES; a++) for (let b = 0; b < HULL_MAX_EDGES; b++) keys.push((2 << 24) | (a << 8) | b);
  keys.push(SPHERE_FEATURE);
  return keys;
}

/** Every key a capsule against a hull adds (./wgsl-capsule-hull.ts): a face or an edge and the segment's end, or the one point. */
export function capsuleHullKeys(): number[] {
  const keys: number[] = [];
  for (let f = 0; f < HULL_MAX_FACES; f++) for (const end of [0, 1]) keys.push(CAPSULE_FEATURE | (2 * f + end));
  for (let e = 0; e < HULL_MAX_EDGES; e++) for (const end of [0, 1]) keys.push(CAPSULE_FEATURE | (CAPSULE_HULL_EDGE + 2 * e + end));
  keys.push(CAPSULE_FEATURE | CAPSULE_HULL_POINT);
  return keys;
}

/** Every key the hull vertex contacts variant adds (wgsl-hull-vertices.ts): face contacts at HULL_VERTEX_INDEX + a vertex. */
export function hullVertexKeys(): number[] {
  const keys: number[] = [];
  for (const kind of [0, 1]) for (let r = 0; r < HULL_MAX_FACES; r++) for (let i = 0; i < HULL_MAX_FACES; i++) for (let v = 0; v < MAX_HULL_VERTICES; v++) keys.push((kind << 24) | (r << 16) | (i << 8) | (HULL_VERTEX_INDEX + v));
  return keys;
}

/** repackHullFeature's clipped point, where the vertex variant keys a vertex contact first. */
const HULL_CLIP_WGSL = `  let p = raw & 0xffu;
  let exact = p < ${HULL_EXACT_CLIP}u;
`;

/**
 * A geometry module whose repackHullFeature (COMPOUND_HULL_KEYS_WGSL) keys vertex contacts exactly (HULL_VERTEX_INDEX
 * above), for the hull vertex contacts variant (wgsl-hull-vertices.ts compoundHullVertexContactsWGSL). Throws unless
 * the module holds repackHullFeature's clipped point once.
 */
export function compoundHullVertexKeysWGSL(code: string): string {
  const parts = code.split(HULL_CLIP_WGSL);
  if (parts.length !== 2) throw new Error(`compoundHullVertexKeysWGSL: the module no longer holds repackHullFeature's clipped point (${parts.length - 1} found, 1 expected); update ./compound-keys.ts`);
  return parts.join(`  let p = raw & 0xffu;
  // Hull vertex contacts (compound-keys.ts HULL_VERTEX_INDEX): exactly, flagged COMPOUND_HULL_VERTEX_BIT
  if (p >= ${HULL_VERTEX_INDEX}u) { return ${COMPOUND_HULL_VERTEX_BIT}u | (kind << 17u) | (((raw >> 16u) & 0x3fu) << 11u) | (((raw >> 8u) & 0x3fu) << 5u) | (p - ${HULL_VERTEX_INDEX}u); }
  let exact = p < ${HULL_EXACT_CLIP}u;
`);
}

// --- Against static meshes and heightfields (WC-10 slice 3) ------------------------------------------------------
//
// A compound child's contact with a mesh or heightfield keeps the geometry path's key (wgsl-geometry.ts: (triangle << 5)
// | feature, the triangle 21 bits) with the child in bits 22-25 (whichever side the compound is), which leaves the
// triangle 17 bits (5-21): the design's (§3) hashed triangle id. The hash folds the bits above 17 onto the low ones,
// `(t & 0x1ffff) ^ (t >> 17)`: the identity below 2^17 triangles. A folded id (t >= 2^17) sets bit 28
// (COMPOUND_MESH_FOLDED_BIT; free on the standard path, and SDF collisions, which use it, refuse compounds), and only
// folded keys can repeat: two triangles touching one child, both at or above 2^17, whose folds meet, in one step's
// manifold or one after the other. emitStaged's compound variant takes a folded key's match only as nearest matching
// would (within NEAREST_FRACTION of the smallest side of the new point, the nearest), so a repeat costs at most a warm
// start, never a sticking anchor pinned at the other triangle's point (tests-gpu/compound-mesh.gpu.test.ts constructs
// one). The rolling bit is the raw key's (sphere and capsule contacts roll; box contacts do not).

/** A compound-mesh key's child (bits 22-25), and the bits a compound-mesh manifold's predecessor is matched by. */
export const COMPOUND_MESH_CHILD_MASK = 0xf << COMPOUND_CHILD_A_SHIFT;
/** The 17 bits of a hashed triangle id. */
export const COMPOUND_MESH_TRIANGLE_BITS = 17;
const TRIANGLE_SHIFT = 5;
const FEATURE_BITS = (1 << TRIANGLE_SHIFT) - 1;

/** A mesh triangle id (21 bits) folded to 17. */
export function foldTriangle(t: number): number {
  return ((t & 0x1ffff) ^ (t >>> COMPOUND_MESH_TRIANGLE_BITS)) >>> 0;
}

/** The key of a compound child's contact with a mesh or heightfield, from the geometry path's raw key. */
export function compoundMeshKey(raw: number, child: number): number {
  const t = (raw >>> TRIANGLE_SHIFT) & 0x1fffff;
  const folded = t >>> COMPOUND_MESH_TRIANGLE_BITS !== 0 ? COMPOUND_MESH_FOLDED_BIT : 0;
  return ((raw & FEATURE_BITS) | (foldTriangle(t) << TRIANGLE_SHIFT) | (child << COMPOUND_CHILD_A_SHIFT) | folded | (raw & SDF_ROLLING_BIT)) >>> 0;
}

/** WGSL of foldTriangle and compoundMeshKey, for the compound variant with meshes or heightfields. */
export const COMPOUND_MESH_KEYS_WGSL = /* wgsl */ `
const COMPOUND_MESH_CHILD_MASK = ${COMPOUND_MESH_CHILD_MASK >>> 0}u;
const COMPOUND_MESH_FOLDED_BIT = ${COMPOUND_MESH_FOLDED_BIT >>> 0}u;

/** A compound child's mesh contact key (compound-keys.ts compoundMeshKey). */
fn compoundMeshKey(raw: u32, child: u32) -> u32 {
  let t = (raw >> ${TRIANGLE_SHIFT}u) & 0x1fffffu;
  let folded = (t & 0x1ffffu) ^ (t >> ${17}u);
  return (raw & ${FEATURE_BITS}u) | (folded << ${TRIANGLE_SHIFT}u) | (child << COMPOUND_CHILD_A_SHIFT) | select(0u, COMPOUND_MESH_FOLDED_BIT, t >= ${2 ** 17}u) | (raw & SDF_ROLLING_BIT);
}
`;

/** WGSL of repackFeature and compoundKey, for the compound variant of geometryContacts (SDF_ROLLING_BIT from the prelude). */
export const COMPOUND_KEYS_WGSL = /* wgsl */ `
const COMPOUND_CHILD_A_SHIFT = ${COMPOUND_CHILD_A_SHIFT}u;
const COMPOUND_CHILD_B_SHIFT = ${COMPOUND_CHILD_B_SHIFT}u;
const COMPOUND_CHILD_MASK = ${COMPOUND_CHILD_MASK >>> 0}u;

/** A box-family feature key in 9 bits (compound-keys.ts repackFeature). */
fn repackFeature(raw: u32) -> u32 {
  let kind = (raw >> 24u) & 3u;
  if (kind == ${KIND_SPHERE}u) { return (kind << 7u) | (raw & 0x7fu); }
  return (kind << 7u) | (((raw >> 16u) & 3u) << 5u) | (((raw >> 8u) & 3u) << 3u) | (raw & 7u);
}

/** A compound child pair's contact key (compound-keys.ts compoundKey). */
fn compoundKey(raw: u32, childA: u32, childB: u32, rolling: bool) -> u32 {
  return (childA << COMPOUND_CHILD_A_SHIFT) | (childB << COMPOUND_CHILD_B_SHIFT) | repackFeature(raw) | select(0u, SDF_ROLLING_BIT, rolling);
}
`;

/** WGSL of repackHullFeature and compoundHullKey, for the compound variant with hull parts (after COMPOUND_KEYS_WGSL). */
export const COMPOUND_HULL_KEYS_WGSL = /* wgsl */ `
const COMPOUND_HULL_FOLDED_BIT = ${COMPOUND_MESH_FOLDED_BIT >>> 0}u;

/** A hull narrowphase key in 18 bits, bit 28 when the clipped point's index was hashed (compound-keys.ts repackHullFeature). */
fn repackHullFeature(raw: u32) -> u32 {
  let kind = (raw >> 24u) & 3u;
  if (kind == ${KIND_SPHERE}u) { return (kind << 16u) | (raw & 0x7fu); }
  if (kind == 2u) { return (kind << 16u) | (((raw >> 8u) & 0x7fu) << 7u) | (raw & 0x7fu); }
  let p = raw & 0xffu;
  let exact = p < ${HULL_EXACT_CLIP}u;
  let clip = select((p & 15u) ^ (p >> 4u), p, exact);
  let group = select(0u, ${COMPOUND_HULL_VERTEX_BIT}u, p >= 32u) | select(0u, ${LAST_CLIP_GROUP}u, p >= 48u);
  return (kind << 16u) | (((raw >> 16u) & 0x3fu) << 10u) | (((raw >> 8u) & 0x3fu) << 4u) | clip | select(COMPOUND_HULL_FOLDED_BIT, 0u, exact) | group;
}

/** A hull part pair's contact key (compound-keys.ts compoundHullKey). */
fn compoundHullKey(raw: u32, childA: u32, childB: u32, rolling: bool) -> u32 {
  return (childA << COMPOUND_CHILD_A_SHIFT) | (childB << COMPOUND_CHILD_B_SHIFT) | repackHullFeature(raw) | select(0u, SDF_ROLLING_BIT, rolling);
}
`;

/** COMPOUND_HULL_KEYS_WGSL keeping a capsule against hull feature's nine bits (the sphere feature's key is the same). */
export const COMPOUND_CAPSULE_HULL_KEYS_WGSL: string = (() => {
  const parts = COMPOUND_HULL_KEYS_WGSL.split('(kind << 16u) | (raw & 0x7fu); }\n');
  if (parts.length !== 2) throw new Error('compound hull keys: the sphere feature\'s line not found once');
  return parts.join('(kind << 16u) | (raw & 0x1ffu); }\n');
})();
