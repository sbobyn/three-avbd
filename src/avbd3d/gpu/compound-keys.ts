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
// sphere and capsule features: nine bits hold every one of them. Hull keys (up to 8 + 8 + 8 bits for faces and clip
// points) do not fit the 18 the design gives them; hull children and hull bodies against compounds are the next slice.
// The CPU test (tests/compound-keys.test.ts) enumerates every key the narrowphases make and checks the table is
// one-to-one for every child pair.

import { CAPSULE_BOX_EDGE, CAPSULE_BOX_FACE, CAPSULE_BOX_POINT, CAPSULE_CAPSULE, CAPSULE_FEATURE } from '../ref/capsule.ts';
import { SDF_ROLLING_BIT, SPHERE_FEATURE } from './layout.ts';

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
