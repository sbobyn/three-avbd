// Drawing between steps (STE-3757, 2026-12-05; docs/API.md "Drawing between steps"): with
// World.create({ interpolate: true }), BodyMesh draws each body at a blend of the pose its record held at the start
// of the last step (initialPos, initialRot: written by warmStartBodies at every step start) and the pose it holds
// now (pos, rot), at world.alpha, the share of a step `update` has carried over.
//
// The blend is written twice, side by side, step for step: blendPose on the CPU (in f32, each operation rounded as
// the GPU rounds it) and blendPoseNode, the TSL node BodyMesh builds. The shader is not run in the tests (no browser
// or render check here), so the CPU tests of blendPose stand for the node: a reader checks the two are the same by
// reading the numbered steps (1) to (4) of one against the other. The only differences are the language and that
// the GPU's normalize may round its last bit differently.

import { dot, float, normalize, select, uint } from 'three/tsl';
import type * as THREE from 'three/webgpu';
import { BODY_COLD, BODY_DISABLED } from '../avbd3d/gpu/layout.ts';

/**
 * Record flags (initialPos.w) under which a body is drawn as it is, at alpha 1: disabled (not stepped, so its two
 * poses are its last step's, however long ago), or cold (re-enabled or reset since its last step: World.setEnabled
 * does not reset the record, so its step-start pose is the one from before it was disabled). A step's warm start
 * writes 0 there for every enabled body.
 */
export const HOLD_FLAGS = BODY_DISABLED | BODY_COLD;

type V = ArrayLike<number>;
const f = Math.fround;

/** The blended pose on the CPU: a record's step-start pose and flags, its pose now, and alpha in [0, 1]. */
export function blendPose(prevPos: V, prevRot: V, prevFlags: number, pos: V, rot: V, alpha: number): { position: number[]; rotation: number[] } {
  // (1) A disabled or cold record is drawn as it is
  const a = (prevFlags & HOLD_FLAGS) !== 0 ? 1 : f(alpha);
  // (2) Position: prev · (1 − a) + now · a (exactly prev at 0 and now at 1)
  const b = f(1 - a);
  const position = [0, 1, 2].map((k) => f(f(prevPos[k] * b) + f(pos[k] * a)));
  // (3) Rotation: q and −q are one turn; the end further from a is flipped into the nearer one's hemisphere, so the
  // blend goes the short way and each end is its own quaternion
  const d = f(f(f(prevRot[0] * rot[0]) + f(prevRot[1] * rot[1])) + f(f(prevRot[2] * rot[2]) + f(prevRot[3] * rot[3])));
  const s0 = d < 0 && a >= 0.5 ? -1 : 1;
  const s1 = d < 0 && a < 0.5 ? -1 : 1;
  const q = [0, 1, 2, 3].map((k) => f(f(prevRot[k] * f(b * s0)) + f(rot[k] * f(a * s1))));
  // (4) Normalized
  const n = f(Math.sqrt(f(f(f(q[0] * q[0]) + f(q[1] * q[1])) + f(f(q[2] * q[2]) + f(q[3] * q[3])))));
  return { position, rotation: q.map((x) => f(x / n)) };
}

type Vec3 = THREE.Node<'vec3'>;
type Vec4 = THREE.Node<'vec4'>;
type Float = THREE.Node<'float'>;

/** Nodes blendPoseNode made (for the tests: BodyMesh's position and normal nodes reach them). */
export const BLENDED = new WeakSet<object>();

/** The same blend as a TSL node: the record's initialPos, initialRot, pos and rot, and the alpha uniform. */
export function blendPoseNode(prevPos: Vec4, prevRot: Vec4, pos: Vec4, rot: Vec4, alpha: Float): { pos: Vec3; rot: Vec4 } {
  // (1) A disabled or cold record is drawn as it is
  const a = select(uint(prevPos.w).bitAnd(uint(HOLD_FLAGS)).notEqual(uint(0)), float(1), alpha) as unknown as Float;
  // (2) Position: prev · (1 − a) + now · a
  const b = float(1).sub(a);
  const position = prevPos.xyz.mul(b).add(pos.xyz.mul(a)) as unknown as Vec3;
  // (3) Rotation: the end further from a flipped into the nearer one's hemisphere
  const d = dot(prevRot, rot);
  const s0 = select(d.lessThan(0).and(a.greaterThanEqual(0.5)), float(-1), float(1));
  const s1 = select(d.lessThan(0).and(a.lessThan(0.5)), float(-1), float(1));
  const q = prevRot.mul(b.mul(s0)).add(rot.mul(a.mul(s1)));
  // (4) Normalized
  const rotation = normalize(q) as unknown as Vec4;
  BLENDED.add(position);
  BLENDED.add(rotation);
  return { pos: position, rot: rotation };
}
