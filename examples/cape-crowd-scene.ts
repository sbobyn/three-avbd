// The cape crowd's scene (D2-8 of docs/SKELETON_COUPLING_DESIGN.md), apart from its drawing so the
// GPU tests run the same scene through World (tests-gpu/cape-crowd.gpu.test.ts): figures marching
// round concentric rings, each a Three.js Skeleton built here (no character asset) and animated by a
// walk or run cycle that is a pure function of time. Each skeleton is bound to the one World with
// `world.bindSkeleton`: capsule and sphere collision proxies on torso, hips, head and limbs, driven
// by the bones. Each figure wears a cape, a sheet of particles on distance constraints whose collar
// row is pinned through skin weights (spine and shoulder bones), and which collides with every
// figure's proxies. Crates and balls stand in the figures' path, so cloth, kinematic proxies and
// rigid bodies share one solve. Public API only (three-avbd, not three-avbd/advanced).

import { alignStudio, type CrowdFits } from './studio-contact.ts';
import * as THREE from 'three/webgpu';
import type { Body, ParticleSet, ProxySpec, SkeletonBinding, Vec3, World } from 'three-avbd';

/** The bones of a figure, parents first (each bone's parent is in BONE_PARENTS). */
export const BONES = ['hips', 'spine', 'neck', 'head', 'shoulderL', 'armL', 'forearmL', 'shoulderR', 'armR', 'forearmR', 'thighL', 'shinL', 'thighR', 'shinR'] as const;
export type BoneName = (typeof BONES)[number];
const BONE_PARENTS: Record<BoneName, BoneName | null> = {
  hips: null, spine: 'hips', neck: 'spine', head: 'neck',
  shoulderL: 'spine', armL: 'shoulderL', forearmL: 'armL',
  shoulderR: 'spine', armR: 'shoulderR', forearmR: 'armR',
  thighL: 'hips', shinL: 'thighL', thighR: 'hips', shinR: 'thighR',
};
/** Each bone's offset from its parent (m) in the rest pose: the figure stands at the origin facing +z, its left along +x. */
const BONE_OFFSETS: Record<BoneName, Vec3> = {
  hips: [0, 0.95, 0], spine: [0, 0.1, 0], neck: [0, 0.45, 0], head: [0, 0.1, 0],
  shoulderL: [0.06, 0.36, 0], armL: [0.16, 0, 0], forearmL: [0, -0.3, 0],
  shoulderR: [-0.06, 0.36, 0], armR: [-0.16, 0, 0], forearmR: [0, -0.3, 0],
  thighL: [0.1, -0.05, 0], shinL: [0, -0.45, 0], thighR: [-0.1, -0.05, 0], shinR: [0, -0.45, 0],
};

/** The collision proxies, in their bones' frames (world units). They are also what the page draws as the figure. */
export const PROXIES: readonly ProxySpec[] = [
  { bone: 'hips', capsule: { from: [-0.09, 0, 0], to: [0.09, 0, 0], radius: 0.12 } },
  { bone: 'spine', capsule: { from: [0, 0.06, 0], to: [0, 0.3, 0], radius: 0.15 } },
  { bone: 'head', sphere: { center: [0, 0.1, 0], radius: 0.11 } },
  { bone: 'armL', capsule: { from: [0, -0.02, 0], to: [0, -0.27, 0], radius: 0.05 } },
  { bone: 'forearmL', capsule: { from: [0, -0.02, 0], to: [0, -0.26, 0], radius: 0.045 } },
  { bone: 'armR', capsule: { from: [0, -0.02, 0], to: [0, -0.27, 0], radius: 0.05 } },
  { bone: 'forearmR', capsule: { from: [0, -0.02, 0], to: [0, -0.26, 0], radius: 0.045 } },
  { bone: 'thighL', capsule: { from: [0, -0.03, 0], to: [0, -0.4, 0], radius: 0.075 } },
  { bone: 'shinL', capsule: { from: [0, -0.03, 0], to: [0, -0.38, 0], radius: 0.055 } },
  { bone: 'thighR', capsule: { from: [0, -0.03, 0], to: [0, -0.4, 0], radius: 0.075 } },
  { bone: 'shinR', capsule: { from: [0, -0.03, 0], to: [0, -0.38, 0], radius: 0.055 } },
];

/**
 * The cape: nx × ny particles `spacing` apart, hung flat behind the back at `back` m (z) with its
 * collar row at `collar` m up; `mass` kg and `radius` m each. Structural and shear elements at
 * `stiffness` N/m, bend elements (two apart) at `bend`.
 */
export const CAPE = { nx: 10, ny: 16, spacing: 0.055, collar: 1.44, back: -0.19, mass: 0.002, radius: 0.025, friction: 0.4, stiffness: 2e4, bend: 1e3 } as const;
export const CAPE_PARTICLES = CAPE.nx * CAPE.ny;
/** Distance elements per cape: structural, shear, bend. */
export const CAPE_CONSTRAINTS = (CAPE.nx - 1) * CAPE.ny + CAPE.nx * (CAPE.ny - 1) + 2 * (CAPE.nx - 1) * (CAPE.ny - 1) + (CAPE.nx - 2) * CAPE.ny + CAPE.nx * (CAPE.ny - 2);

/**
 * A gait: stride frequency (Hz, one left and one right step), forward speed (m/s), and the swing
 * amplitudes (rad) of thighs, upper arms, knees and elbows; `bob` (m) the hips' rise and fall.
 */
export interface Gait { stride: number; speed: number; thigh: number; arm: number; knee: number; elbow: number; bob: number; lean: number }
export const GAITS = {
  walk: { stride: 0.9, speed: 1.25, thigh: 0.38, arm: 0.32, knee: 0.6, elbow: 0.3, bob: 0.025, lean: 0.04 },
  run: { stride: 1.35, speed: 2.8, thigh: 0.62, arm: 0.6, knee: 1.1, elbow: 0.9, bob: 0.05, lean: 0.14 },
} as const satisfies Record<string, Gait>;
export type GaitName = keyof typeof GAITS;

/** Rings: the innermost radius (m), the gap between rings and the spacing of figures along one (m). */
export const RINGS = { first: 2.2, gap: 1.5, spacing: 1.5 } as const;
/** The props: crate edge (m), ball radius (m), and density (kg/m³) of both. */
export const PROPS = { crate: 0.34, ball: 0.17, density: 60, friction: 0.5 } as const;
/** Proxy friction. */
export const PROXY_FRICTION = 0.5;

/** The count control's range, presets and where the page starts (a count chosen for older GPUs, never the maximum). */
export const COUNTS = { min: 1, max: 4096, start: 16 } as const;
export const PRESETS: readonly number[] = [1, 4, 16, 64, 256, 1024, 4096];

/**
 * Two steps per 60 Hz frame, 10 iterations. At dt 1/60 the run's cape stretches by more than half
 * and its particles are carried into the forearms and shins, with or without speculative contacts
 * (tests-gpu/cape-crowd.gpu.test.ts measures it), so both gaits use 1/120.
 */
export const WORLD = { dt: 1 / 120, iterations: 10 } as const;

export interface RingSpec { radius: number; count: number; direction: 1 | -1 }
export interface CrowdLayout { count: number; rings: RingSpec[]; /** Ground half-width (m). */ half: number }

/** Rings for `count` figures, filled from the inside; the last one holds what is left, evenly spaced. */
export function crowdLayout(count: number): CrowdLayout {
  if (!Number.isSafeInteger(count) || count < 1) throw new RangeError('crowdLayout: count is a positive integer');
  const rings: RingSpec[] = [];
  let left = count;
  for (let j = 0; left > 0; j++) {
    const radius = RINGS.first + j * RINGS.gap;
    const fits = Math.max(1, Math.floor((2 * Math.PI * radius) / RINGS.spacing));
    const n = Math.min(fits, left);
    rings.push({ radius, count: n, direction: j % 2 ? -1 : 1 });
    left -= n;
  }
  return { count, rings, half: rings[rings.length - 1].radius + 2.5 };
}

/** The arena's walls: height and thickness (m). Kicked props would otherwise leave the ground. */
export const WALL = { height: 1.2, thickness: 0.4 } as const;
/** Bodies besides the figures': the ground and four walls. Each figure brings PROXIES.length proxies and one prop. */
export const EXTRA_BODIES = 5;
export const bodiesFor = (count: number) => count * (PROXIES.length + 1) + EXTRA_BODIES;

/** The World options for `count` figures. */
export const worldOptions = (count: number, gait: GaitName | Gait = 'walk', dt: number = WORLD.dt) => ({
  maxBodies: bodiesFor(count),
  maxParticles: count * CAPE_PARTICLES,
  maxTargets: count * BONES.length,
  ...WORLD,
  dt,
  particleContactDistance: contactDistanceFor(typeof gait === 'string' ? GAITS[gait] : gait, dt),
});

/**
 * The speculative contact distance (World particleContactDistance, D2-5) for a gait at a step: the
 * fastest limb end's travel in one step (peakLimbSpeed's world speed times dt), rounded up to the
 * millimetre, and no larger. While proxies sit in the broadphase grid (more than 64 large bodies:
 * from about six figures up), every grid cell grows by it, which is its cost. Walk at 1/120:
 * 0.031 m; run: 0.074 m.
 */
export function contactDistanceFor(gait: Gait, dt: number): number {
  return Math.ceil(peakLimbSpeed(gait).world * dt * 1000) / 1000;
}

/** Where a figure walks: ring radius, starting angle, direction, and its gait's phase offset. */
export interface Path { radius: number; angle: number; direction: 1 | -1; phase: number }

export interface Figure {
  /** The figure's root (on the ground, turned to face along its path); bones hang under it. Not drawn. */
  root: THREE.Object3D;
  bones: THREE.Bone[];
  skeleton: THREE.Skeleton;
  binding: SkeletonBinding;
  cape: ParticleSet;
  /** The cape's pinned collar row (particle indices) and their skin: four skeleton bones and weights each. */
  collar: number[];
  collarSkin: { bones: number[]; weights: number[] };
  path: Path;
}

export interface CapeCrowd {
  layout: CrowdLayout;
  figures: Figure[];
  /** Crates and balls, one per figure, oldest first. */
  props: Body[];
  ground: Body;
  walls: Body[];
  gait: Gait;
  /** Bodies, particles, distance elements, targets and proxies in the World. */
  counts: { figures: number; bodies: number; proxies: number; props: number; particles: number; constraints: number; targets: number };
  /** Pose every skeleton at `time` (s) and hand the poses to the World: call before world.update. */
  frame(time: number): void;
  /** Pose every skeleton at `time` only (Three.js matrices current; nothing sent to the World). */
  pose(time: number): void;
}

/** Cape particle (i, j)'s index: i across (from the figure's right, -x, to its left), j down from the collar. */
export const capeAt = (i: number, j: number): number => j * CAPE.nx + i;

/** A small deterministic generator (mulberry32). */
function random(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** A figure's skeleton in its rest pose, under a root at the origin. */
export function makeSkeleton(): { root: THREE.Object3D; bones: THREE.Bone[]; skeleton: THREE.Skeleton } {
  const root = new THREE.Object3D();
  const bones: THREE.Bone[] = [];
  const byName = new Map<BoneName, THREE.Bone>();
  for (const name of BONES) {
    const bone = new THREE.Bone();
    bone.name = name;
    bone.position.set(...BONE_OFFSETS[name]);
    const parent = BONE_PARENTS[name];
    (parent ? byName.get(parent)! : root).add(bone);
    byName.set(name, bone);
    bones.push(bone);
  }
  root.updateMatrixWorld(true);
  return { root, bones, skeleton: new THREE.Skeleton(bones) };
}

const X = new THREE.Vector3(1, 0, 0);
const Y = new THREE.Vector3(0, 1, 0);
const Z = new THREE.Vector3(0, 0, 1);
const qa = new THREE.Quaternion();
const qb = new THREE.Quaternion();
/** bone.quaternion = rotation about y by `yaw`, then x by `pitch`, then z by `roll` (in the bone's frame). */
function turn(bone: THREE.Object3D, pitch: number, yaw = 0, roll = 0): void {
  bone.quaternion.setFromAxisAngle(Y, yaw);
  if (pitch) bone.quaternion.multiply(qa.setFromAxisAngle(X, pitch));
  if (roll) bone.quaternion.multiply(qb.setFromAxisAngle(Z, roll));
}

/**
 * How long the crowds take to break into stride from standing (s). Their garments are shaped on the
 * rest pose (arms and legs hanging), so a figure built in mid-stride starts with its limbs through its
 * cape or skirt (up to 4 cm walking and 7.8 cm running, scripts/crowd-start.ts): each starts standing
 * and its stride's amplitude, cadence and speed rise together over START (smoothstep).
 */
export const START = 0.5;

/** Over a start of `start` s from standing: the stride's amplitude (0 to 1) at `time`, and the time walked at full pace by then. */
export function started(time: number, start: number): { amount: number; walked: number } {
  if (!(start > 0) || time >= start) return { amount: 1, walked: start > 0 ? time - start / 2 : time };
  const u = Math.max(time, 0) / start;
  return { amount: u * u * (3 - 2 * u), walked: start * u * u * u * (1 - u / 2) };
}

/**
 * Where a figure on `path` is at `time` (s), its heading angle about y, and its gait phase (rad); after
 * a start from standing of `start` s (default none: at full pace from time 0).
 */
export function placeAt(path: Path, gait: Gait, time: number, start = 0): { x: number; z: number; yaw: number; phase: number } {
  const { walked } = started(time, start);
  const theta = path.angle + (path.direction * gait.speed * walked) / path.radius;
  const x = path.radius * Math.cos(theta);
  const z = path.radius * Math.sin(theta);
  // Facing along the path: +z of the figure turned onto the tangent (counter-clockwise from above for +1)
  const yaw = path.direction > 0 ? -theta : Math.PI - theta;
  return { x, z, yaw, phase: 2 * Math.PI * gait.stride * walked + path.phase };
}

/**
 * Pose one skeleton at `time`: a pure function of path, gait and time (no state carried between
 * calls), then `root.updateMatrixWorld(true)`. The legs swing about the hips, the knees bend on the
 * back swing, the arms swing against the legs and the shoulders and spine turn with them. With
 * `start` (s; the crowds pass START) the figure stands in the rest pose at time 0 and breaks into
 * its stride over `start`; without, it is in full stride from time 0.
 */
export function poseSkeleton(root: THREE.Object3D, bones: readonly THREE.Bone[], path: Path, full: Gait, time: number, start = 0): void {
  const { x, z, yaw, phase: p } = placeAt(path, full, time, start);
  root.position.set(x, 0, z);
  root.quaternion.setFromAxisAngle(Y, yaw);
  const [hips, spine, neck, head, shoulderL, armL, forearmL, shoulderR, armR, forearmR, thighL, shinL, thighR, shinR] = bones;
  const { amount } = started(time, start);
  const gait = amount === 1 ? full : { ...full, thigh: amount * full.thigh, arm: amount * full.arm, knee: amount * full.knee, elbow: amount * full.elbow, bob: amount * full.bob, lean: amount * full.lean };
  const s = Math.sin(p);
  hips.position.y = BONE_OFFSETS.hips[1] - gait.bob * (0.5 - 0.5 * Math.cos(2 * p));
  turn(hips, gait.lean * 0.5, 0.08 * amount * s);
  turn(spine, gait.lean * 0.5, -0.14 * amount * s);
  turn(neck, -gait.lean * 0.5, 0.06 * amount * s);
  turn(head, 0, 0);
  // Positive pitch swings a hanging limb backwards (its -y towards -z)
  turn(thighL, -gait.thigh * s, 0, 0);
  turn(thighR, gait.thigh * s, 0, 0);
  // Knee: bends on the swing forward, smooth, never backwards
  const knee = (q: number) => gait.knee * (0.5 - 0.5 * Math.cos(q)) ** 2;
  turn(shinL, knee(p + 0.6 + Math.PI), 0, 0);
  turn(shinR, knee(p + 0.6), 0, 0);
  turn(shoulderL, 0.12 * gait.arm * s, 0, 0.02 * amount * s);
  turn(shoulderR, -0.12 * gait.arm * s, 0, -0.02 * amount * s);
  // Arms against the legs, a little out from the body; elbows bend forwards (negative pitch)
  turn(armL, gait.arm * s, 0, 0.07);
  turn(armR, -gait.arm * s, 0, -0.07);
  turn(forearmL, -gait.elbow * (0.6 - 0.4 * s), 0, 0);
  turn(forearmR, -gait.elbow * (0.6 + 0.4 * s), 0, 0);
  root.updateMatrixWorld(true);
}

const boneIndex = (name: BoneName) => BONES.indexOf(name);

/**
 * The collar's skin: particle i (of nx across) on the spine and the shoulder on its side, more on
 * the shoulder towards the end, so the collar follows both the chest and the shoulders' swing.
 * Four bones and four weights per particle (Three.js skinIndex/skinWeight order).
 */
export function collarSkin(): { bones: number[]; weights: number[] } {
  const bones: number[] = [];
  const weights: number[] = [];
  for (let i = 0; i < CAPE.nx; i++) {
    const u = (2 * i) / (CAPE.nx - 1) - 1; // -1 at the figure's right (-x), +1 at its left
    const shoulder = 0.65 * Math.abs(u);
    bones.push(boneIndex('spine'), boneIndex(u >= 0 ? 'shoulderL' : 'shoulderR'), boneIndex('neck'), 0);
    weights.push(1 - shoulder - 0.1, shoulder, 0.1, 0);
  }
  return { bones, weights };
}

/** The cape's particles in the figure's frame (rest pose): a flat sheet behind the back, collar row first. */
export function capeLocal(): Float64Array {
  const out = new Float64Array(3 * CAPE_PARTICLES);
  const { nx, ny, spacing, collar, back } = CAPE;
  for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) {
    const k = 3 * capeAt(i, j);
    out[k] = (i - (nx - 1) / 2) * spacing;
    out[k + 1] = collar - j * spacing;
    out[k + 2] = back;
  }
  return out;
}

/** Structural, shear and bend pairs of one cape. */
export function capePairs(): { cloth: [number, number][]; bend: [number, number][] } {
  const { nx, ny } = CAPE;
  const pairs = (di: number, dj: number) => {
    const out: [number, number][] = [];
    for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) {
      const [k, l] = [i + di, j + dj];
      if (k >= 0 && k < nx && l < ny) out.push([capeAt(i, j), capeAt(k, l)]);
    }
    return out;
  };
  return { cloth: [...pairs(1, 0), ...pairs(0, 1), ...pairs(1, 1), ...pairs(-1, 1)], bend: [...pairs(2, 0), ...pairs(0, 2)] };
}

/**
 * Build `count` figures, their capes, the props and the ground in `world` (made with
 * worldOptions(count)). Throws if the World runs out of room (it was made too small).
 */
export function buildCrowd(world: World, count: number, gaitOrName: GaitName | Gait = 'walk', fits?: CrowdFits): CapeCrowd {
  const layout = crowdLayout(count);
  const gait: Gait = typeof gaitOrName === 'string' ? GAITS[gaitOrName] : gaitOrName;
  const { half } = layout;
  const ground = world.addBox({ size: [2 * half + 2 * WALL.thickness, 1, 2 * half + 2 * WALL.thickness], position: [0, -0.5, 0], fixed: true, friction: 0.6 });
  if (!ground) throw new Error('buildCrowd: no room for the ground');
  const walls: Body[] = [];
  for (const [sx, sz] of [[1, 0], [-1, 0], [0, 1], [0, -1]]) {
    const along = sx !== 0;
    const wall = world.addBox({
      size: [along ? WALL.thickness : 2 * half + 2 * WALL.thickness, WALL.height, along ? 2 * half + 2 * WALL.thickness : WALL.thickness],
      position: [sx * (half + WALL.thickness / 2), WALL.height / 2, sz * (half + WALL.thickness / 2)],
      fixed: true, friction: 0.6,
    });
    if (!wall) throw new Error('buildCrowd: no room for the walls');
    walls.push(wall);
  }
  const rand = random(count * 7919 + 17);
  const local = capeLocal();
  const { cloth, bend } = capePairs();
  const skin = collarSkin();
  const collar = Array.from({ length: CAPE.nx }, (_, i) => capeAt(i, 0));
  const figures: Figure[] = [];
  const props: Body[] = [];
  const point = new THREE.Vector3();
  let k = 0;
  for (const [j, ring] of layout.rings.entries()) {
    for (let n = 0; n < ring.count; n++, k++) {
      // Every other ring starts half a spacing round, so neighbours on adjacent rings do not line up
      const path: Path = { radius: ring.radius, angle: (2 * Math.PI * (n + 0.5 * (j % 2))) / ring.count, direction: ring.direction, phase: 2 * Math.PI * rand() };
      const { root, bones, skeleton } = makeSkeleton();
      const fit = fits?.[k % 2];
      if (fit) alignStudio(bones,fit);
      poseSkeleton(root, bones, path, gait, 0, START);
      // The cape where the rest-pose sheet lands under the root (the figure stands in the rest pose
      // at t = 0: START); the collar is pinned where it is now in the spine's, shoulders' and neck's frames
      const positions = new Float32Array(3 * CAPE_PARTICLES);
      for (let i = 0; i < CAPE_PARTICLES; i++) {
        point.set(local[3 * i], local[3 * i + 1], local[3 * i + 2]).applyMatrix4(root.matrixWorld);
        positions.set([point.x, point.y, point.z], 3 * i);
      }
      const cape = world.addParticles({ positions, mass: CAPE.mass, radius: CAPE.radius, friction: CAPE.friction });
      const binding = world.bindSkeleton({ skeleton, proxies: fit?.compact ?? PROXIES, friction: PROXY_FRICTION });
      if (!cape || !binding) throw new Error(`buildCrowd: the World has no room for figure ${k}`);
      world.addDistanceConstraints(cape, cloth, { stiffness: CAPE.stiffness });
      world.addDistanceConstraints(cape, bend, { stiffness: CAPE.bend });
      binding.pin(cape, collar, skin);
      figures.push({ root, bones, skeleton, binding, cape, collar, collarSkin: skin, path });

      // A prop half way to the next figure along the ring, a crate or a ball in turn
      const a = path.angle + (Math.PI / ring.count) * (ring.count > 1 ? 1 : 0.5) * ring.direction;
      const r = ring.radius + (rand() - 0.5) * 0.2;
      const position: Vec3 = [r * Math.cos(a), 0, r * Math.sin(a)];
      const prop = k % 2 === 0
        ? world.addBox({ size: [PROPS.crate, PROPS.crate, PROPS.crate], position: [position[0], PROPS.crate / 2, position[2]], rotation: [0, Math.sin(-a / 2), 0, Math.cos(-a / 2)], density: PROPS.density, friction: PROPS.friction })
        : world.addSphere({ radius: PROPS.ball, position: [position[0], PROPS.ball, position[2]], density: PROPS.density, friction: PROPS.friction });
      if (!prop) throw new Error(`buildCrowd: the World has no room for prop ${k}`);
      props.push(prop);
    }
  }
  const proxies = count * PROXIES.length;
  return {
    layout, figures, props, ground, walls, gait,
    counts: { figures: count, bodies: proxies + props.length + EXTRA_BODIES, proxies, props: props.length, particles: count * CAPE_PARTICLES, constraints: count * CAPE_CONSTRAINTS, targets: count * BONES.length },
    pose(time) {
      for (const f of figures) poseSkeleton(f.root, f.bones, f.path, gait, time, START);
    },
    frame(time) {
      for (const f of figures) {
        poseSkeleton(f.root, f.bones, f.path, gait, time, START);
        f.binding.update();
      }
    },
  };
}

/** A gait between walk (0) and run (1), or beyond either: every parameter interpolated linearly. */
export function gaitAt(pace: number): Gait {
  const a: Gait = GAITS.walk;
  const b: Gait = GAITS.run;
  const out = {} as Gait;
  for (const key of Object.keys(a) as (keyof Gait)[]) out[key] = (1 - pace) * a[key] + pace * b[key];
  return out;
}

/**
 * The fastest a limb's far end (forearm and shin proxies' `to` points) moves in a gait, over one
 * stride sampled 400 times: in the world, and relative to the spine bone's origin (what the cape
 * hangs from). m/s.
 */
export function peakLimbSpeed(gait: Gait): { world: number; relative: number } {
  const { root, bones } = makeSkeleton();
  const path: Path = { radius: 5, angle: 0, direction: 1, phase: 0 };
  const ends = PROXIES.filter((p) => 'capsule' in p && /forearm|shin/.test(String(p.bone))).map((p) => ({ bone: bones[BONES.indexOf(p.bone as BoneName)], to: (p as { capsule: { to: Vec3 } }).capsule.to }));
  const spine = bones[BONES.indexOf('spine')];
  const samples = 400;
  const h = 1 / (gait.stride * samples);
  const at = (t: number) => {
    poseSkeleton(root, bones, path, gait, t);
    const s = new THREE.Vector3().setFromMatrixPosition(spine.matrixWorld);
    return { s, ends: ends.map((e) => new THREE.Vector3(...e.to).applyMatrix4(e.bone.matrixWorld)) };
  };
  let world = 0;
  let relative = 0;
  let previous = at(0);
  for (let k = 1; k <= samples; k++) {
    const next = at(k * h);
    const ds = next.s.clone().sub(previous.s);
    next.ends.forEach((p, i) => {
      const d = p.clone().sub(previous.ends[i]);
      world = Math.max(world, d.length() / h);
      relative = Math.max(relative, d.sub(ds).length() / h);
    });
    previous = next;
  }
  return { world, relative };
}

/** The count slider runs 0 to SLIDER_STEPS along a log scale from COUNTS.min to COUNTS.max. */
export const SLIDER_STEPS = 120;
/** The count at a slider position, to two significant figures (1, 2, ... 16, 17, ... 4,100 → 4,096 at the end). */
export function countAt(position: number): number {
  const exact = COUNTS.min * (COUNTS.max / COUNTS.min) ** (Math.min(Math.max(position, 0), SLIDER_STEPS) / SLIDER_STEPS);
  const scale = 10 ** Math.max(0, Math.floor(Math.log10(exact)) - 1);
  return Math.min(COUNTS.max, Math.max(COUNTS.min, Math.round(exact / scale) * scale));
}
/** The slider position of a count (the inverse of countAt, rounded to a notch). */
export const positionOf = (count: number): number =>
  Math.round((SLIDER_STEPS * Math.log(Math.min(Math.max(count, COUNTS.min), COUNTS.max) / COUNTS.min)) / Math.log(COUNTS.max / COUNTS.min));
