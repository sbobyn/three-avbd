// Capsule ragdolls (STE-3697), apart from any drawing so a GPU test runs them through World
// (tests-gpu/capsule-ragdolls-scene.gpu.test.ts) and a page may later draw the same thing: capsule
// pelvis, torso and limbs and a sphere head, ball joints with swing-twist limits at the spine,
// neck, shoulders and hips, limited hinges at the elbows and knees, dropped onto the staircase of
// examples/hinges-scene.ts (whose box ragdolls they sit beside). Jointed neighbours do not collide
// (every joint adds its no-collide pair); the rest of a ragdoll collides with itself.
// Public World API only.

import type { Body, Joint, Quat, Vec3, World } from 'three-avbd';
import { buildStairs, STAIRS } from './hinges-scene.ts';

/** A capsule: radius and half-length (m) of its straight part, axis local y. */
export interface CapsuleSize { radius: number; halfLength: number }

/**
 * A ragdoll about 1.35 m tall, density `density` kg/m³, standing facing +z, and its limits (rad).
 * Swing-twist limits: `axis` (world, standing) is the twist axis and the cone's centre; `swing` the
 * cone's half-angles about the axis's frame y (world x: bending forward and back) and z (sideways);
 * `twist` the turn about it. Hinges about x: the elbow folds the forearm forward (-), the knee the
 * shin back (+).
 */
export const CAPSULE_RAGDOLL = {
  pelvis: { radius: 0.08, halfLength: 0.08 } as CapsuleSize,
  torso: { radius: 0.12, halfLength: 0.08 } as CapsuleSize,
  head: 0.11,
  upperArm: { radius: 0.04, halfLength: 0.1 } as CapsuleSize,
  forearm: { radius: 0.035, halfLength: 0.095 } as CapsuleSize,
  thigh: { radius: 0.05, halfLength: 0.13 } as CapsuleSize,
  shin: { radius: 0.045, halfLength: 0.135 } as CapsuleSize,
  density: 1000,
  /** Angular damping (1/s) of every part, as the box ragdolls'. */
  damping: 1,
  // The spine and neck turn about the vertical: bending forward and back further than sideways
  spine: { axis: [0, 1, 0] as Vec3, swing: [0.5, 0.35] as [number, number], twist: [-0.5, 0.5] as [number, number] },
  neck: { axis: [0, 1, 0] as Vec3, swing: [0.7, 0.5] as [number, number], twist: [-1, 1] as [number, number] },
  // The shoulder's cone leans out and forward from the hanging arm (0.62 rad off it), the hip's
  // forward from the hanging leg (0.46 rad): a leg swings forward to 1.5 rad and back to 0.5
  shoulder: { axis: [0.5, -1, 0.5] as Vec3, swing: [1.6, 1.3] as [number, number], twist: [-1.2, 1.2] as [number, number] },
  hip: { axis: [0, -1, 0.5] as Vec3, swing: [1, 0.6] as [number, number], twist: [-0.6, 0.6] as [number, number] },
  elbow: [-2.4, 0] as [number, number],
  knee: [0, 2.4] as [number, number],
} as const;

/** Ragdolls as the box ones (examples/hinges-scene.ts RAGDOLLS): `columns` across each step, `spacing` m apart, dropped from `drop` m above the step. */
export const CAPSULE_RAGDOLLS = { count: 200, columns: 20, spacing: 0.75, drop: 0.6 } as const;

/** Bodies (and joints) per ragdoll. */
export const CAPSULE_RAGDOLL_BODIES = 11;
export const CAPSULE_RAGDOLL_JOINTS = 10;

/** World options for `count` ragdolls on the staircase (60 Hz, 10 iterations: the World defaults). */
export function capsuleRagdollWorld(count: number = CAPSULE_RAGDOLLS.count): { maxBodies: number } {
  return { maxBodies: STAIRS.steps + 1 + count * CAPSULE_RAGDOLL_BODIES };
}

export interface CapsuleRagdoll {
  /** pelvis, torso, head, upper arms (left, right), forearms, thighs, shins. */
  bodies: Body[];
  /** spine, neck, shoulders, elbows, hips, knees (left then right, each pair). */
  joints: Joint[];
}

const turnZ90: Quat = [0, 0, Math.SQRT1_2, Math.SQRT1_2];

/** v in body's frame (its rotation inverse, about its centre). */
function toLocal(body: Body, v: Vec3, point: boolean): Vec3 {
  const [x, y, z, w] = body.rotation;
  const d: Vec3 = point ? [v[0] - body.position[0], v[1] - body.position[1], v[2] - body.position[2]] : v;
  // Rotate by the conjugate (-x, -y, -z, w)
  const t = [2 * (-y * d[2] + z * d[1]), 2 * (-z * d[0] + x * d[2]), 2 * (-x * d[1] + y * d[0])];
  return [d[0] + w * t[0] + (-y * t[2] + z * t[1]), d[1] + w * t[1] + (-z * t[0] + x * t[2]), d[2] + w * t[2] + (-x * t[1] + y * t[0])];
}

type Limit = { readonly axis: Vec3; readonly swing: readonly [number, number]; readonly twist: readonly [number, number] };

/**
 * Geometry the builders share (m, relative to the pelvis's centre): shoulder, elbow, hip and knee heights, shoulder
 * and hip offsets. Exported for drawing only (examples/smpl-retarget.ts fits a body mesh to it).
 */
export function capsuleRagdollLayout() {
  const R = CAPSULE_RAGDOLL;
  const torsoY = R.pelvis.radius + 0.01 + R.torso.radius + R.torso.halfLength;
  const neckY = torsoY + R.torso.halfLength + R.torso.radius;
  const shoulderY = neckY - 0.06;
  const hipY = -R.pelvis.radius + 0.02;
  return {
    torsoY,
    neckY,
    shoulderX: R.torso.radius + R.upperArm.radius + 0.03,
    shoulderY,
    elbowY: shoulderY - 2 * R.upperArm.halfLength,
    hipX: R.pelvis.halfLength + R.pelvis.radius - R.thigh.radius - 0.03,
    hipY,
    kneeY: hipY - 2 * R.thigh.halfLength,
  };
}

/** Pelvis centre to sole (m): how far the shin's lowest point is below the pelvis's centre. */
export function capsuleFootToPelvis(): number {
  const R = CAPSULE_RAGDOLL;
  return -(capsuleRagdollLayout().kneeY - 2 * R.shin.halfLength - R.shin.radius);
}

/** A ragdoll standing with its pelvis's centre at `at`, facing +z. Joints are placed by their world pivots. */
export function buildCapsuleRagdoll(world: World, at: Vec3): CapsuleRagdoll {
  const R = CAPSULE_RAGDOLL;
  const L = capsuleRagdollLayout();
  const { density } = R;
  const damping = { angular: R.damping };
  const p = (x: number, y: number, z: number): Vec3 => [at[0] + x, at[1] + y, at[2] + z];
  const capsule = (s: CapsuleSize, position: Vec3, rotation?: Quat) => world.addCapsule({ ...s, position, density, damping, ...(rotation ? { rotation } : {}) })!;
  const pin = (a: Body, b: Body, pivot: Vec3) => ({ anchorA: toLocal(a, pivot, true), anchorB: toLocal(b, pivot, true) });
  const limited = (a: Body, b: Body, pivot: Vec3, limit: Limit, mirror = 1) =>
    world.addJoint(a, b, {
      type: 'ball',
      ...pin(a, b, pivot),
      swingTwist: { axisA: toLocal(a, [mirror * limit.axis[0], limit.axis[1], limit.axis[2]], false), swingAxisA: toLocal(a, [1, 0, 0], false), swing: [...limit.swing], twist: [...limit.twist] },
    });
  const hinge = (a: Body, b: Body, pivot: Vec3, limits: readonly [number, number]) => world.addJoint(a, b, { type: 'hinge', ...pin(a, b, pivot), axisA: toLocal(a, [1, 0, 0], false), limits: [...limits] });

  // The pelvis lies across (axis x); the torso stands on it, the head on the torso
  const pelvis = capsule(R.pelvis, p(0, 0, 0), turnZ90);
  const torso = capsule(R.torso, p(0, L.torsoY, 0));
  const head = world.addSphere({ radius: R.head, position: p(0, L.neckY + 0.01 + R.head, 0), density, damping })!;
  const spine = limited(pelvis, torso, p(0, R.pelvis.radius, 0), R.spine);
  const neck = limited(torso, head, p(0, L.neckY, 0), R.neck);

  // Arms hang from the shoulders, legs from the hips: each joint at the centre of both its limbs'
  // end caps (shoulder and hip: the upper limb's top cap; elbow and knee: its bottom cap and the
  // lower limb's top cap)
  const uppers: Body[] = [];
  const fores: Body[] = [];
  const thighs: Body[] = [];
  const shins: Body[] = [];
  const shoulders: Joint[] = [];
  const elbows: Joint[] = [];
  const hips: Joint[] = [];
  const knees: Joint[] = [];
  for (const side of [-1, 1]) {
    const x = side * L.shoulderX;
    const upper = capsule(R.upperArm, p(x, L.shoulderY - R.upperArm.halfLength, 0));
    const fore = capsule(R.forearm, p(x, L.elbowY - R.forearm.halfLength, 0));
    shoulders.push(limited(torso, upper, p(x, L.shoulderY, 0), R.shoulder, side));
    elbows.push(hinge(upper, fore, p(x, L.elbowY, 0), R.elbow));
    uppers.push(upper);
    fores.push(fore);
    const hx = side * L.hipX;
    const thigh = capsule(R.thigh, p(hx, L.hipY - R.thigh.halfLength, 0));
    const shin = capsule(R.shin, p(hx, L.kneeY - R.shin.halfLength, 0));
    hips.push(limited(pelvis, thigh, p(hx, L.hipY, 0), R.hip, side));
    knees.push(hinge(thigh, shin, p(hx, L.kneeY, 0), R.knee));
    thighs.push(thigh);
    shins.push(shin);
  }
  return { bodies: [pelvis, torso, head, ...uppers, ...fores, ...thighs, ...shins], joints: [spine, neck, ...shoulders, ...elbows, ...hips, ...knees] };
}

export interface CapsuleRagdollStairs {
  stairs: Body[];
  ragdolls: CapsuleRagdoll[];
}

/**
 * The staircase (examples/hinges-scene.ts buildStairs) with its top step at y = `top`, from z = 0,
 * and `count` ragdolls standing `drop` m above the steps, `columns` across each step, pushed down
 * the stairs as the box ragdolls are (buildRagdollStairs), so they tumble.
 */
export function buildCapsuleRagdollStairs(world: World, count: number = CAPSULE_RAGDOLLS.count, top = STAIRS.steps * STAIRS.rise): CapsuleRagdollStairs {
  const stairs = buildStairs(world, top, 0);
  const ragdolls: CapsuleRagdoll[] = [];
  const { columns, spacing, drop } = CAPSULE_RAGDOLLS;
  const footToPelvis = capsuleFootToPelvis();
  for (let n = 0; n < count; n++) {
    const row = Math.floor(n / columns);
    const col = n % columns;
    const step = row % STAIRS.steps;
    const x = (col - (columns - 1) / 2) * spacing;
    const z = (step + 0.5) * STAIRS.run;
    const y = top - step * STAIRS.rise + drop + footToPelvis;
    const doll = buildCapsuleRagdoll(world, [x, y, z]);
    const push: Vec3 = [0.3 * Math.sin(n * 1.7), 0, 1 + 0.5 * Math.cos(n * 0.9)];
    for (const b of doll.bodies) b.set({ velocity: push });
    ragdolls.push(doll);
  }
  return { stairs, ragdolls };
}
