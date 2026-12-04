// Hinge scenes (STE-3336 K1, STE-3337 K2), apart from any drawing so a GPU test runs them through
// World (tests-gpu/hinges-scene.gpu.test.ts) and a page may later draw the same thing:
//   - a chain of 20 box links hanging from a fixed block, hinged about alternating axes with limits (but the first),
//     released level so it swings down and folds against its limits;
//   - 200 simple ragdolls dropped onto a staircase: box pelvis, torso and limbs and a sphere head,
//     ball joints at the shoulders and hips, limited hinges at the spine, neck, elbows and knees.
// Public World API only.

import type { Body, Joint, Vec3, World } from '../src/lib/index.ts';

/**
 * The chain: `links` boxes `length` m long and `width` m square, `density` kg/m³, hinge limits
 * ±`limit` rad (the top hinge free), damping rates `damping` (1/s) (hinges have no friction of
 * their own: undamped, a 20-link chain swings for minutes).
 */
export const CHAIN = { links: 20, length: 0.3, width: 0.06, density: 500, limit: 1.2, damping: { linear: 0.5, angular: 1 } } as const;

/** The staircase: `steps` steps of `rise` and `run` m, `width` m wide (x), descending along +z, on a `floor` m square floor. */
export const STAIRS = { steps: 10, rise: 0.3, run: 0.9, width: 17, floor: 40 } as const;

/**
 * A ragdoll about 1.2 m tall (full box sizes and the head's radius, m) of density `density`
 * kg/m³, and its hinge limits (rad): angle 0 is standing straight, arms down.
 */
export const RAGDOLL = {
  pelvis: [0.3, 0.15, 0.18] as Vec3,
  torso: [0.34, 0.35, 0.2] as Vec3,
  head: 0.11,
  upperArm: [0.08, 0.28, 0.08] as Vec3,
  forearm: [0.07, 0.26, 0.07] as Vec3,
  thigh: [0.1, 0.36, 0.1] as Vec3,
  shin: [0.09, 0.36, 0.09] as Vec3,
  density: 1000,
  /** Angular damping (1/s) of every part: a limb hanging off a step edge otherwise swings on. */
  damping: 1,
  // About x (a's frame): the torso bends forward (-) and back, the head nods, the elbow folds the
  // forearm forward (-), the knee folds the shin back (+)
  spine: [-0.8, 0.4] as [number, number],
  neck: [-0.6, 0.6] as [number, number],
  elbow: [-2.4, 0] as [number, number],
  knee: [0, 2.4] as [number, number],
} as const;

/** 200 ragdolls: `columns` across each of the `STAIRS.steps` steps, `spacing` m apart, dropped from `drop` m above the step. */
export const RAGDOLLS = { count: 200, columns: 20, spacing: 0.75, drop: 0.6 } as const;

/** Bodies (and joints) per ragdoll. */
export const RAGDOLL_BODIES = 11;
export const RAGDOLL_JOINTS = 10;

/** World options for the scenes (60 Hz, 10 iterations: the World defaults); room for both at once. */
export const WORLD = { maxBodies: CHAIN.links + 1 + STAIRS.steps + 1 + RAGDOLLS.count * RAGDOLL_BODIES } as const;

export interface HingeChain {
  /** The fixed block, then the links from the top. */
  bodies: Body[];
  joints: Joint[];
}

/** Hang the chain from a fixed block at `top`, its links laid out level along +x. */
export function buildHingeChain(world: World, top: Vec3): HingeChain {
  const { links, length, width, density, limit } = CHAIN;
  const block = world.addBox({ size: [0.2, 0.2, 0.2], position: top, fixed: true })!;
  const bodies: Body[] = [block];
  const joints: Joint[] = [];
  let prev = block;
  let prevAnchor: Vec3 = [0.1, 0, 0];
  for (let i = 0; i < links; i++) {
    const link = world.addBox({ size: [length, width, width], position: [top[0] + 0.1 + (i + 0.5) * length, top[1], top[2]], density, damping: CHAIN.damping })!;
    // Alternate axes: z (swinging in the vertical plane), then y (sideways), so it folds in 3D
    const axis: Vec3 = i % 2 === 0 ? [0, 0, 1] : [0, 1, 0];
    joints.push(world.addJoint(prev, link, { type: 'hinge', anchorA: prevAnchor, anchorB: [-length / 2, 0, 0], axisA: axis, ...(i === 0 ? {} : { limits: [-limit, limit] as [number, number] }) }));
    bodies.push(link);
    prev = link;
    prevAnchor = [length / 2, 0, 0];
  }
  return { bodies, joints };
}

/** The staircase's fixed boxes (the floor last): step k's top is at `top - k·rise`, from z = z0. */
export function buildStairs(world: World, top: number, z0: number): Body[] {
  const { steps, rise, run, width } = STAIRS;
  const bodies: Body[] = [];
  for (let k = 0; k < steps; k++) {
    const y = top - k * rise;
    // Each step a block from its top down to the floor's level, so nothing slips under
    const bottom = top - steps * rise;
    bodies.push(world.addBox({ size: [width, y - bottom, run], position: [0, (y + bottom) / 2, z0 + (k + 0.5) * run], fixed: true, friction: 0.6 })!);
  }
  // The floor under and around it all, so nothing that tumbles off a side falls out of the world
  const { floor } = STAIRS;
  bodies.push(world.addBox({ size: [floor, 1, floor], position: [0, top - steps * rise - 0.5, z0 + (steps * run) / 2], fixed: true, friction: 0.6 })!);
  return bodies;
}

export interface Ragdoll {
  /** pelvis, torso, head, upper arms (left, right), forearms, thighs, shins. */
  bodies: Body[];
  joints: Joint[];
}

/** A ragdoll standing with its pelvis's centre at `at`, facing +z. */
export function buildRagdoll(world: World, at: Vec3): Ragdoll {
  const R = RAGDOLL;
  const density = R.density;
  const damping = { angular: R.damping };
  const box = (size: Vec3, p: Vec3) => world.addBox({ size, position: [at[0] + p[0], at[1] + p[1], at[2] + p[2]], density, damping })!;
  const ph = R.pelvis[1] / 2;
  const th = R.torso[1] / 2;
  const pelvis = box(R.pelvis, [0, 0, 0]);
  const torso = box(R.torso, [0, ph + th + 0.01, 0]);
  const neckY = ph + 2 * th + 0.01;
  const head = world.addSphere({ radius: R.head, position: [at[0], at[1] + neckY + R.head + 0.02, at[2]], density, damping })!;
  const joints: Joint[] = [];
  const hinge = (a: Body, b: Body, anchorA: Vec3, anchorB: Vec3, limits: [number, number]) =>
    joints.push(world.addJoint(a, b, { type: 'hinge', anchorA, anchorB, axisA: [1, 0, 0], limits }));
  const ball = (a: Body, b: Body, anchorA: Vec3, anchorB: Vec3) => joints.push(world.addJoint(a, b, { type: 'ball', anchorA, anchorB }));
  hinge(pelvis, torso, [0, ph + 0.005, 0], [0, -th - 0.005, 0], R.spine);
  hinge(torso, head, [0, th + 0.01, 0], [0, -R.head - 0.01, 0], R.neck);
  const bodies = [pelvis, torso, head];
  const uh = R.upperArm[1] / 2;
  const fh = R.forearm[1] / 2;
  const sx = R.torso[0] / 2 + R.upperArm[0] / 2 + 0.01;
  const shoulderY = ph + 2 * th + 0.01 - 0.04;
  const arms: Body[] = [];
  const forearms: Body[] = [];
  for (const side of [-1, 1]) {
    const upper = box(R.upperArm, [side * sx, shoulderY - uh, 0]);
    const fore = box(R.forearm, [side * sx, shoulderY - 2 * uh - fh - 0.01, 0]);
    ball(torso, upper, [side * sx, th - 0.04, 0], [0, uh, 0]);
    hinge(upper, fore, [0, -uh - 0.005, 0], [0, fh + 0.005, 0], R.elbow);
    arms.push(upper);
    forearms.push(fore);
  }
  const tl = R.thigh[1] / 2;
  const sl = R.shin[1] / 2;
  const hx = R.pelvis[0] / 2 - R.thigh[0] / 2 - 0.01;
  const thighs: Body[] = [];
  const shins: Body[] = [];
  for (const side of [-1, 1]) {
    const thigh = box(R.thigh, [side * hx, -ph - 0.01 - tl, 0]);
    const shin = box(R.shin, [side * hx, -ph - 0.01 - 2 * tl - 0.01 - sl, 0]);
    ball(pelvis, thigh, [side * hx, -ph - 0.005, 0], [0, tl + 0.005, 0]);
    hinge(thigh, shin, [0, -tl - 0.005, 0], [0, sl + 0.005, 0], R.knee);
    thighs.push(thigh);
    shins.push(shin);
  }
  bodies.push(...arms, ...forearms, ...thighs, ...shins);
  return { bodies, joints };
}

export interface RagdollStairs {
  stairs: Body[];
  ragdolls: Ragdoll[];
}

/**
 * The staircase with its top step at y = `top`, starting at z = 0, and RAGDOLLS.count ragdolls
 * standing `drop` m above the steps, `columns` across each step, each a little turned and pushed
 * down the stairs so they tumble.
 */
export function buildRagdollStairs(world: World, top = STAIRS.steps * STAIRS.rise): RagdollStairs {
  const stairs = buildStairs(world, top, 0);
  const ragdolls: Ragdoll[] = [];
  const { count, columns, spacing, drop } = RAGDOLLS;
  const footToPelvis = RAGDOLL.pelvis[1] / 2 + 0.03 + RAGDOLL.thigh[1] + RAGDOLL.shin[1];
  for (let n = 0; n < count; n++) {
    const row = Math.floor(n / columns);
    const col = n % columns;
    const step = row % STAIRS.steps;
    const x = (col - (columns - 1) / 2) * spacing;
    const z = (step + 0.5) * STAIRS.run;
    const y = top - step * STAIRS.rise + drop + footToPelvis;
    const doll = buildRagdoll(world, [x, y, z]);
    // A forward push and a little spin, varied per ragdoll, so they fall down the stairs
    const push: Vec3 = [0.3 * Math.sin(n * 1.7), 0, 1 + 0.5 * Math.cos(n * 0.9)];
    for (const b of doll.bodies) b.set({ velocity: push });
    ragdolls.push(doll);
  }
  return { stairs, ragdolls };
}
