// Scene spec version 3 on the GPU (docs/SCENE_SPEC.md; D2-7): a World built from a spec document and the same
// World written call by call must hold the same body and particle data after stepping, bit for bit (the same
// device, the same calls in the same order; the loader's order is documented at the top of
// src/scene/world3d.ts). One test per new entity, then the example document. The CPU half is
// tests/scene-spec-v3.test.ts.

import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { gpuTest } from './device.ts';
import { skeletonSheetSpec, SKELETON_SHEET_PATH } from '../examples/skeleton-sheet-scene.ts';
import { capsuleMassProperties } from '../src/avbd3d/ref/capsule.ts';
import { avbdGpu3D, avbdWorld3D } from '../src/harness/backend.ts';
import { World, type Body, type Joint, type Quat, type Vec3 } from '../src/lib/world.ts';
import type { ParticleSet, Target, TargetGroup } from '../src/lib/particles.ts';
import { createSceneWorld, loadSceneIntoWorld, sceneWorldOptions } from '../src/scene/world3d.ts';
import { sceneSpecFromJSON, type BodySpec3D, type ElementSpec, type ParticleSpec, type SceneSpec3D, type TargetSpec, type TwoEndedElementSpec } from '../src/scene/spec.ts';

const DT = 1 / 120;
const IDENTITY: Quat = [0, 0, 0, 1];
const turn = (axis: 0 | 1 | 2, angle: number): Quat => {
  const q: Quat = [0, 0, 0, Math.cos(angle / 2)];
  q[axis] = Math.sin(angle / 2);
  return q;
};
const base = (name: string): SceneSpec3D => ({ version: 3, dimension: '3d', name, seed: null, up: 'z', gravity: -9.81, hulls: [], bodies: [], constraints: [] });
const bodySpec = (shape: BodySpec3D['shape'], size: Vec3, position: Vec3, mass: number, inertia: Vec3, extra: Partial<BodySpec3D> = {}): BodySpec3D => ({
  shape, size, position, rotation: IDENTITY, velocity: [0, 0, 0], angularVelocity: [0, 0, 0], mass, inertia, friction: 0.5, radius: Math.hypot(...size) / 2, ...extra,
});
const boxInertia = (m: number, [x, y, z]: Vec3): Vec3 => [m * (y * y + z * z) / 12, m * (x * x + z * z) / 12, m * (x * x + y * y) / 12];
const floorSpec = (): BodySpec3D => bodySpec('box', [20, 20, 1], [0, 0, -0.5], 0, [0, 0, 0]);

/** Bodies then particles, 13 numbers each, as `SceneWorld.snapshot` lays them out, taken from the handles of a World written by hand. */
async function readState(world: World, bodies: Body[], sets: ParticleSet[]): Promise<Float64Array> {
  await world.read();
  const particles = sets.reduce((n, s) => n + s.count, 0);
  const out = new Float64Array((bodies.length + particles) * 13);
  bodies.forEach((b, i) => out.set([...b.position, ...b.rotation, ...b.velocity, ...b.angularVelocity], 13 * i));
  let at = bodies.length;
  for (const s of sets) {
    const p = s.positions, v = s.velocities;
    for (let k = 0; k < s.count; k++) out.set([p[3 * k], p[3 * k + 1], p[3 * k + 2], 0, 0, 0, 1, v[3 * k], v[3 * k + 1], v[3 * k + 2], 0, 0, 0], 13 * at++);
  }
  return out;
}

/** Asserts equal bit for bit, naming the first difference (a spec body or particle, and the field). */
function same(a: Float64Array, b: Float64Array, what: string): void {
  assert.equal(a.length, b.length, `${what}: sizes`);
  const names = ['x', 'y', 'z', 'qx', 'qy', 'qz', 'qw', 'vx', 'vy', 'vz', 'wx', 'wy', 'wz'];
  for (let i = 0; i < a.length; i++) {
    if (!Object.is(a[i], b[i])) assert.fail(`${what}: entry ${Math.floor(i / 13)} ${names[i % 13]} differs: ${a[i]} against ${b[i]}`);
  }
}

/** The World a spec asks for, made as a hand-written World is (create options, not the loader's setters). */
const makeWorld = (device: GPUDevice, spec: SceneSpec3D, extra: { iterations?: number } = {}): Promise<World> => World.create({ device, dt: DT, ...extra, ...sceneWorldOptions(spec) });

/** Steps `n` times; with `frame` (a track's clock) the poses are written by the caller before the frame's first step. */
function run(step: () => void, n: number): void {
  for (let i = 0; i < n; i++) step();
}

gpuTest('capsules: a spec World equals the World built with addCapsule', async (device) => {
  const dynamic = capsuleMassProperties(0.25, 0.5, 100), light = capsuleMassProperties(0.125, 0.25, 400);
  const spec = base('capsules');
  spec.bodies = [
    floorSpec(),
    bodySpec('capsule', [0.5, 1.5, 0.5], [0, 0, 1.5], dynamic.mass, dynamic.moments, { rotation: turn(0, 0.4), velocity: [0.5, 0, 0], radius: 0.75 }),
    bodySpec('capsule', [0.25, 0.75, 0.25], [1, 0, 0.5], 0, [0, 0, 0], { rotation: turn(1, 1.3), radius: 0.375 }),
    bodySpec('box', [0.5, 0.5, 0.5], [1, 0.1, 2], 1, boxInertia(1, [0.5, 0.5, 0.5])),
    bodySpec('capsule', [0.25, 0.75, 0.25], [-1.5, 0, 0.7], light.mass, light.moments, { rotation: turn(2, 1), angularVelocity: [0, 0, 2], radius: 0.375 }),
  ];
  const doc = sceneSpecFromJSON(JSON.stringify(spec)) as SceneSpec3D;
  const scene = await createSceneWorld(doc, { device, dt: DT });
  const world = await makeWorld(device, spec);
  try {
    const direct = [
      world.addBox({ size: [20, 20, 1], position: [0, 0, -0.5], fixed: true, friction: 0.5 })!,
      world.addCapsule({ radius: 0.25, halfLength: 0.5, position: [0, 0, 1.5], rotation: turn(0, 0.4), velocity: [0.5, 0, 0], massProperties: dynamic, friction: 0.5 })!,
      world.addCapsule({ radius: 0.125, halfLength: 0.25, position: [1, 0, 0.5], rotation: turn(1, 1.3), fixed: true, friction: 0.5 })!,
      world.addBox({ size: [0.5, 0.5, 0.5], position: [1, 0.1, 2], massProperties: { mass: 1, moments: boxInertia(1, [0.5, 0.5, 0.5]) }, friction: 0.5 })!,
      world.addCapsule({ radius: 0.125, halfLength: 0.25, position: [-1.5, 0, 0.7], rotation: turn(2, 1), angularVelocity: [0, 0, 2], massProperties: light, friction: 0.5 })!,
    ];
    run(() => { scene.step(); world.step(); }, 150);
    const [a, b] = [await scene.snapshot(), await readState(world, direct, [])];
    same(a, b, 'capsules');
    assert.ok(a.every(Number.isFinite));
    // And they collided: the dynamic capsule came to rest on the floor (z about its radius), the box on the fixed capsule or beside it
    assert.ok(a[13 + 2] > 0.2 && a[13 + 2] < 0.6, `capsule z ${a[13 + 2]}`);
    assert.ok(a[13 * 3 + 2] < 1.2, `box z ${a[13 * 3 + 2]}`);
  } finally {
    scene.world.destroy();
    world.destroy();
  }
});

gpuTest('hinges: a spec World equals the World built with addJoint type hinge (limits, a motor, one open side, a break force)', async (device) => {
  const spec = base('hinges');
  const door = boxInertia(2, [0.6, 0.05, 0.8]), arm = boxInertia(1, [1, 0.1, 0.1]);
  spec.bodies = [
    floorSpec(),
    bodySpec('box', [0.1, 0.1, 1], [0, 0, 0.5], 0, [0, 0, 0]),
    bodySpec('box', [0.6, 0.05, 0.8], [0.37, 0, 0.5], 2, door),
    bodySpec('box', [0.3, 0.3, 0.3], [3, 0, 2], 0, [0, 0, 0]),
    bodySpec('box', [1, 0.1, 0.1], [3.65, 0, 2], 1, arm),
  ];
  spec.constraints = [
    { type: 'hinge', a: 1, b: 2, anchorA: [0.06, 0, 0], anchorB: [-0.31, 0, 0], axisA: [0, 0, 1], rest: IDENTITY, limits: [-0.5, 0.5], motor: { type: 'velocity', speed: 1, maxTorque: 3 }, fracture: null, fractureLinear: false },
    { type: 'hinge', a: 3, b: 4, anchorA: [0.15, 0, 0], anchorB: [-0.5, 0, 0], axisA: [0, 1, 0], rest: IDENTITY, limits: [null, 0.7], fracture: 500, fractureLinear: true },
  ];
  const doc = sceneSpecFromJSON(JSON.stringify(spec)) as SceneSpec3D;
  const scene = await createSceneWorld(doc, { device, dt: DT });
  const world = await makeWorld(device, spec);
  try {
    const b = [
      world.addBox({ size: [20, 20, 1], position: [0, 0, -0.5], fixed: true, friction: 0.5 })!,
      world.addBox({ size: [0.1, 0.1, 1], position: [0, 0, 0.5], fixed: true, friction: 0.5 })!,
      world.addBox({ size: [0.6, 0.05, 0.8], position: [0.37, 0, 0.5], massProperties: { mass: 2, moments: door }, friction: 0.5 })!,
      world.addBox({ size: [0.3, 0.3, 0.3], position: [3, 0, 2], fixed: true, friction: 0.5 })!,
      world.addBox({ size: [1, 0.1, 0.1], position: [3.65, 0, 2], massProperties: { mass: 1, moments: arm }, friction: 0.5 })!,
    ];
    const joints: Joint[] = [
      world.addJoint(b[1], b[2], { type: 'hinge', anchorA: [0.06, 0, 0], anchorB: [-0.31, 0, 0], axisA: [0, 0, 1], rest: IDENTITY, limits: [-0.5, 0.5], motor: { type: 'velocity', speed: 1, maxTorque: 3 } }),
      world.addJoint(b[3], b[4], { type: 'hinge', anchorA: [0.15, 0, 0], anchorB: [-0.5, 0, 0], axisA: [0, 1, 0], rest: IDENTITY, limits: [-Infinity, 0.7], breakForce: 500, breakOnPull: true }),
    ];
    run(() => { scene.step(); world.step(); }, 240);
    same(await scene.snapshot(), await readState(world, b, []), 'hinges');
    await world.read();
    await scene.world.read();
    // The limits held (the door driven into its upper stop, the arm swung down against its open side's other limit), the same angle both ways
    assert.deepEqual(scene.joints.map((j) => (j as Joint).angle), joints.map((j) => j.angle));
    assert.ok(joints[0].angle > 0.4 && joints[0].angle < 0.55, `door angle ${joints[0].angle}`);
    assert.ok(joints[1].angle <= 0.75, `arm angle ${joints[1].angle}`);
    assert.ok(joints[0].motor?.type === 'velocity' && joints[0].motor.speed === 1);
  } finally {
    scene.world.destroy();
    world.destroy();
  }
});

/** A 4 × 4 sheet, row-major, 0.2 apart at z = 1.5 with y = row · 0.2; particle 0 pinned (mass 0). */
function sheet(): ParticleSpec[] {
  const out: ParticleSpec[] = [];
  for (let j = 0; j < 4; j++) for (let i = 0; i < 4; i++) out.push({ position: [0.2 * i, 0.2 * j - 0.3, 1.5], velocity: [0, 0.1 * j, 0], mass: i + j === 0 ? 0 : 0.02, radius: 0.03, friction: 0.4 });
  return out;
}

gpuTest('particle sets with distance constraints: a spec World equals addParticles and addDistanceConstraints (ramped, hard, world-point and body ends)', async (device) => {
  const spec = base('sheet');
  spec.bodies = [floorSpec(), bodySpec('sphere', [0.8, 0.8, 0.8], [0.3, 0, 0.5], 0, [0, 0, 0], { radius: 0.4 })];
  spec.particles = sheet();
  spec.particleSets = [{ first: 0, count: 16 }];
  const at = (i: number, j: number) => 4 * j + i;
  const horizontal: [number, number][] = [], vertical: [number, number][] = [];
  for (let j = 0; j < 4; j++) for (let i = 0; i < 3; i++) horizontal.push([at(i, j), at(i + 1, j)]);
  for (let j = 0; j < 3; j++) for (let i = 0; i < 4; i++) vertical.push([at(i, j), at(i, j + 1)]);
  const pair = (stiffness: number | null) => ([a, b]: [number, number]): ElementSpec => ({ type: 'distance', blocks: [{ particle: a }, { particle: b }], stiffness });
  spec.elements = [
    ...horizontal.map(pair(2000)), ...vertical.map(pair(null)),
    { type: 'distance', blocks: [null, { particle: at(3, 3) }], anchors: [[0.6, 0.3, 1.7], [0, 0, 0]], stiffness: 300, rest: 0.4 },
    { type: 'distance', blocks: [{ body: 1 }, { particle: at(0, 3) }], anchors: [[0, 0.4, 0.4], [0, 0, 0]], stiffness: null },
    { type: 'attachment', blocks: [{ body: 1 }, { particle: at(3, 0) }], anchors: [[0.4, -0.3, 0], [0, 0, 0]], stiffness: null },
    { type: 'attachment', blocks: [null, { particle: at(1, 1) }], anchors: [[0.2, -0.1, 2.5], [0, 0, 0]], stiffness: 100 },
  ];
  const doc = sceneSpecFromJSON(JSON.stringify(spec)) as SceneSpec3D;
  const scene = await createSceneWorld(doc, { device, dt: DT });
  const world = await makeWorld(device, spec);
  try {
    const bodies = [
      world.addBox({ size: [20, 20, 1], position: [0, 0, -0.5], fixed: true, friction: 0.5 })!,
      world.addSphere({ radius: 0.4, position: [0.3, 0, 0.5], fixed: true, friction: 0.5 })!,
    ];
    const p = spec.particles!;
    const set = world.addParticles({ positions: p.flatMap((x) => x.position), masses: p.map((x) => x.mass), velocities: p.flatMap((x) => x.velocity), radius: 0.03, friction: 0.4 })!;
    // One batched call per stiffness, where the loader makes one call per element: the same records
    world.addDistanceConstraints(set, horizontal, { stiffness: 2000 });
    world.addDistanceConstraints(set, vertical, { stiffness: 'hard' });
    world.addDistanceConstraints([[{ point: [0.6, 0.3, 1.7] }, { set, index: at(3, 3) }]], { stiffness: 300, rest: 0.4 });
    world.addDistanceConstraints([[{ body: bodies[1], anchor: [0, 0.4, 0.4] }, { set, index: at(0, 3) }]], { stiffness: 'hard' });
    world.attach(set, at(3, 0), bodies[1], { local: [0.4, -0.3, 0] });
    world.attach(set, at(1, 1), [0.2, -0.1, 2.5], { stiffness: 100 });
    run(() => { scene.step(); world.step(); }, 240);
    const [a, b] = [await scene.snapshot(), await readState(world, bodies, [set])];
    same(a, b, 'sheet');
    assert.ok(a.every(Number.isFinite));
    assert.equal(scene.particleSets.length, 1);
    assert.deepEqual(scene.particle(5), { set: scene.particleSets[0], index: 5 });
    // The sheet moved (it fell and was held) and the pinned corner did not
    assert.deepEqual(Array.from(a.subarray(13 * 2, 13 * 2 + 3)), [0, Math.fround(-0.3), 1.5]);
    assert.ok(a[13 * (2 + 10) + 2] < 1.45, 'a free particle fell');
    // A spec without particleSets makes one set of each run of equal radius and friction
    const runs = structuredClone(spec);
    delete runs.particleSets;
    runs.version = 2; // with no particleSets nothing here needs version 3: the loader groups the runs itself
    runs.particles![15].radius = 0.05;
    const loaded = await createSceneWorld(runs, { device, dt: DT });
    assert.deepEqual(loaded.particleSets.map((s) => s.count), [15, 1]);
    loaded.world.destroy();
  } finally {
    scene.world.destroy();
    world.destroy();
  }
});

/** `v` turned by the unit quaternion `q`. */
function rotate(q: Quat, v: Vec3): Vec3 {
  const t = [2 * (q[1] * v[2] - q[2] * v[1]), 2 * (q[2] * v[0] - q[0] * v[2]), 2 * (q[0] * v[1] - q[1] * v[0])];
  return [v[0] + q[3] * t[0] + q[1] * t[2] - q[2] * t[1], v[1] + q[3] * t[1] + q[2] * t[0] - q[0] * t[2], v[2] + q[3] * t[2] + q[0] * t[1] - q[1] * t[0]];
}

/** Frame f of a made-up track for target k: a circle that also turns, 5 frames. */
const trackPose = (k: number, f: number): [Vec3, Quat] => [[0.3 * k + 0.1 * Math.cos(f + k), 0.1 * Math.sin(f + k), 1.2 + 0.05 * f], turn(1, 0.2 * f * (k + 1))];

gpuTest('targets, groups, tracks, pins, skins, attachments and drives: a spec World equals addTargets, setPoses, attach and drive', async (device) => {
  const FRAMES = 5, N = 3;
  const spec = base('rig');
  spec.bodies = [
    floorSpec(),
    bodySpec('capsule', [0.25, 0.75, 0.25], [0, 0, 1.2], 0, [0, 0, 0], { rotation: turn(0, Math.PI / 2), radius: 0.375 }),
    bodySpec('box', [0.2, 0.2, 0.2], [0.6, 0.4, 1.2], 0, [0, 0, 0]),
    bodySpec('box', [0.2, 0.2, 0.2], [0.4, -0.3, 0.4], 1, boxInertia(1, [0.2, 0.2, 0.2])),
  ];
  const targets: TargetSpec[] = [];
  for (let k = 0; k < N + 1; k++) {
    const [position, rotation] = trackPose(k, 0);
    const poses: number[] = [];
    for (let f = 0; f < FRAMES; f++) poses.push(...trackPose(k, f)[0], ...trackPose(k, f)[1]);
    targets.push({ name: `t${k}`, position, rotation, track: { stepsPerFrame: 3, poses, ...(k < N ? { teleport: [2] } : {}) } });
  }
  spec.targets = targets;
  spec.targetGroups = [{ first: 0, count: N }];
  spec.drives = [{ target: 1, body: 1, offset: { position: [0, 0, 0.1], rotation: IDENTITY } }, { target: N, body: 2 }];
  spec.particles = sheet().map((x, i) => ({ ...x, mass: 0.02, position: [x.position[0], x.position[1], 1.2 + 0.01 * (i % 4)] as Vec3 }));
  spec.particleSets = [{ first: 0, count: 16 }];
  spec.particleContactDistance = 0;
  const local = (t: number, i: number): Vec3 => {
    const [pos] = [targets[t].position], p = spec.particles![i].position;
    return [p[0] - pos[0], p[1] - pos[1], p[2] - pos[2]];
  };
  const skin = (i: number, t: number[], w: number[]) => ({ targets: t, weights: w, anchors: t.map((x) => local(x, i)) });
  spec.elements = [
    { type: 'attachment', blocks: [null, { particle: 0 }], target: 0, anchors: [local(0, 0), [0, 0, 0]], stiffness: 'pin' },
    { type: 'attachment', blocks: [null, { particle: 1 }], skin: skin(1, [0, 1], [0.3, 0.7]), stiffness: 'pin' },
    { type: 'attachment', blocks: [null, { particle: 2 }], skin: skin(2, [1, 2, 0], [1, 2, 1]), stiffness: 'pin' },
    { type: 'attachment', blocks: [null, { particle: 3 }], skin: skin(3, [1, 2], [0.5, 0.5]), stiffness: null },
    { type: 'attachment', blocks: [null, { particle: 7 }], skin: skin(7, [2], [1]), stiffness: 400 },
    { type: 'attachment', blocks: [null, { particle: 11 }], target: N, anchors: [local(N, 11), [0, 0, 0]], stiffness: null },
    { type: 'attachment', blocks: [null, { particle: 15 }], target: 2, anchors: [local(2, 15), [0, 0, 0]], stiffness: 800 },
    { type: 'attachment', blocks: [{ particle: 14 }, { body: 3 }], anchors: [[0, 0, 0], [0, 0, 0.1]], stiffness: null },
  ];
  for (let j = 0; j < 4; j++) for (let i = 0; i < 4; i++) {
    if (i < 3) spec.elements.push({ type: 'distance', blocks: [{ particle: 4 * j + i }, { particle: 4 * j + i + 1 }], stiffness: 1500 });
    if (j < 3) spec.elements.push({ type: 'distance', blocks: [{ particle: 4 * j + i }, { particle: 4 * (j + 1) + i }], stiffness: 1500 });
  }
  const doc = sceneSpecFromJSON(JSON.stringify(spec)) as SceneSpec3D;
  const scene = await createSceneWorld(doc, { device, dt: DT });
  const world = await makeWorld(device, spec);
  try {
    const bodies = [
      world.addBox({ size: [20, 20, 1], position: [0, 0, -0.5], fixed: true, friction: 0.5 })!,
      world.addCapsule({ radius: 0.125, halfLength: 0.25, position: [0, 0, 1.2], rotation: turn(0, Math.PI / 2), fixed: true, friction: 0.5 })!,
      world.addBox({ size: [0.2, 0.2, 0.2], position: [0.6, 0.4, 1.2], fixed: true, friction: 0.5 })!,
      world.addBox({ size: [0.2, 0.2, 0.2], position: [0.4, -0.3, 0.4], massProperties: { mass: 1, moments: boxInertia(1, [0.2, 0.2, 0.2]) }, friction: 0.5 })!,
    ];
    const p = spec.particles!;
    const set = world.addParticles({ positions: p.flatMap((x) => x.position), masses: p.map((x) => x.mass), velocities: p.flatMap((x) => x.velocity), radius: 0.03, friction: 0.4 })!;
    const start = (k: number) => [...targets[k].position, ...targets[k].rotation];
    const group: TargetGroup = world.addTargets(N, [0, 1, 2].flatMap(start))!;
    const lone: Target = world.addTarget({ position: targets[N].position, rotation: targets[N].rotation })!;
    const all = [group.target(0), group.target(1), group.target(2), lone];
    all[1].drive(bodies[1], { position: [0, 0, 0.1], rotation: IDENTITY });
    lone.drive(bodies[2]);
    world.attach(set, 0, all[0], { local: local(0, 0), stiffness: 'pin' });
    world.attach(set, 1, { targets: [all[0], all[1]], weights: [0.3, 0.7] }, { local: [...local(0, 1), ...local(1, 1)], stiffness: 'pin' });
    world.attach(set, 2, { targets: [all[1], all[2], all[0]], weights: [1, 2, 1] }, { local: [...local(1, 2), ...local(2, 2), ...local(0, 2)], stiffness: 'pin' });
    world.attach(set, 3, { targets: [all[1], all[2]], weights: [0.5, 0.5] }, { local: [...local(1, 3), ...local(2, 3)] });
    world.attach(set, 7, { targets: [all[2]], weights: [1] }, { local: local(2, 7), stiffness: 400 });
    world.attach(set, 11, lone, { local: local(N, 11) });
    world.attach(set, 15, all[2], { local: local(2, 15), stiffness: 800 });
    world.attach(set, 14, bodies[3], { local: [0, 0, 0.1] });
    for (let j = 0; j < 4; j++) for (let i = 0; i < 4; i++) {
      if (i < 3) world.addDistanceConstraints(set, [[4 * j + i, 4 * j + i + 1]], { stiffness: 1500 });
      if (j < 3) world.addDistanceConstraints(set, [[4 * j + i, 4 * (j + 1) + i]], { stiffness: 1500 });
    }
    // Frames of 3 steps, the poses written before the first (frame 2 a teleport for the group), then 4 frames with nothing written
    for (let f = 0; f < FRAMES + 4; f++) {
      if (f < FRAMES) {
        group.setPoses([0, 1, 2].flatMap((k) => [...trackPose(k, f)[0], ...trackPose(k, f)[1]]), { teleport: f === 2 });
        lone.set({ position: trackPose(N, f)[0], rotation: trackPose(N, f)[1] });
      }
      for (let k = 0; k < 3; k++) {
        scene.step();
        world.step({ targetFraction: (k + 1) / 3 });
      }
    }
    const [a, b] = [await scene.snapshot(), await readState(world, bodies, [set])];
    same(a, b, 'rig');
    assert.ok(a.every(Number.isFinite));
    assert.equal(scene.steps, 27);
    // The pins sat on their blends: particle 0 on target 0's last pose applied to its local point (every step, so at the end)
    const [pos, rot] = trackPose(0, FRAMES - 1), l = local(0, 0);
    const turned = rotate(rot, l), expected = [pos[0] + turned[0], pos[1] + turned[1], pos[2] + turned[2]];
    const o = 13 * bodies.length;
    for (let c = 0; c < 3; c++) assert.ok(Math.abs(a[o + c] - expected[c]) < 1e-5, `pin axis ${c}: ${a[o + c]} against ${expected[c]}`);
    // The drives held: the capsule is on its target's pose times the offset, the box on the lone target's
    const [p1, q1] = trackPose(1, FRAMES - 1), lift = rotate(q1, [0, 0, 0.1]);
    assert.ok(Math.hypot(a[13 + 0] - p1[0] - lift[0], a[13 + 1] - p1[1] - lift[1], a[13 + 2] - p1[2] - lift[2]) < 1e-4, 'the capsule is on its target times the offset');
    assert.ok(Math.hypot(a[26 + 0] - trackPose(N, FRAMES - 1)[0][0], a[26 + 1] - trackPose(N, FRAMES - 1)[0][1], a[26 + 2] - trackPose(N, FRAMES - 1)[0][2]) < 1e-4);
    assert.equal(scene.groups.length, 1);
    assert.deepEqual(scene.targets.map((t) => t.index), [0, 1, 2, 3]);
  } finally {
    scene.world.destroy();
    world.destroy();
  }
});

gpuTest('particleContactDistance: the spec carries the World option, and it changes the run', async (device) => {
  // A sheet hung across a fixed capsule that a target drives through it at 6 m/s (0.05 m a step)
  const make = (distance: number | undefined): SceneSpec3D => {
    const spec = base('sweep');
    spec.bodies = [bodySpec('capsule', [0.12, 1.5, 0.12], [0, -0.4, 1], 0, [0, 0, 0], { rotation: turn(2, Math.PI / 2), radius: 0.75 })];
    spec.particles = sheet().map((x) => ({ ...x, velocity: [0, 0, 0] as Vec3, mass: x.mass === 0 ? 0 : 0.01, position: [x.position[0] - 0.3, x.position[1] + 0.3, 1 + x.position[0] * 0 + 0.0] as Vec3 }));
    spec.particles = spec.particles.map((x, i) => ({ ...x, position: [x.position[0], 0.2 * (i % 4) - 0.3 + 0.3, 1.3 - 0.2 * Math.floor(i / 4)] as Vec3 }));
    spec.particleSets = [{ first: 0, count: 16 }];
    spec.targets = [{ name: 'sweeper', position: [0, -0.4, 1], rotation: IDENTITY, track: { stepsPerFrame: 1, poses: Array.from({ length: 24 }, (_, f) => [0, -0.4 + 0.05 * f, 1, 0, 0, 0, 1]).flat() } }];
    spec.drives = [{ target: 0, body: 0 }];
    spec.elements = [];
    for (let j = 0; j < 4; j++) for (let i = 0; i < 4; i++) {
      if (i < 3) spec.elements.push({ type: 'distance', blocks: [{ particle: 4 * j + i }, { particle: 4 * j + i + 1 }], stiffness: 2000 });
      if (j < 3) spec.elements.push({ type: 'distance', blocks: [{ particle: 4 * j + i }, { particle: 4 * (j + 1) + i }], stiffness: 2000 });
    }
    for (let i = 0; i < 4; i++) spec.elements.push({ type: 'attachment', blocks: [null, { particle: i }], anchors: [[spec.particles[i].position[0], spec.particles[i].position[1], spec.particles[i].position[2]], [0, 0, 0]], stiffness: null });
    if (distance !== undefined) spec.particleContactDistance = distance;
    else spec.version = 3;
    return spec;
  };
  const results: Float64Array[] = [];
  for (const distance of [0.05, 0.05, undefined]) {
    const spec = make(distance);
    // A spec without the option still needs a version 3 feature: the drive and the track carry it
    const scene = await createSceneWorld(spec, { device, dt: DT });
    try {
      assert.equal(scene.world.particleContactDistance, distance ?? 0);
      run(() => scene.step(), 24);
      results.push(await scene.snapshot());
    } finally {
      scene.world.destroy();
    }
  }
  same(results[0], results[1], 'the same spec twice');
  assert.ok(results[0].every(Number.isFinite));
  assert.notDeepEqual(Array.from(results[0]), Array.from(results[2]), 'the option changed the run');
  // The World made with the option in `World.create` equals the spec's
  const spec = make(0.05);
  const world = await makeWorld(device, spec);
  try {
    assert.equal(world.particleContactDistance, 0.05);
    const capsule = world.addCapsule({ radius: 0.06, halfLength: 0.69, position: [0, -0.4, 1], rotation: turn(2, Math.PI / 2), fixed: true, friction: 0.5 })!;
    const p = spec.particles!;
    const set = world.addParticles({ positions: p.flatMap((x) => x.position), masses: p.map((x) => x.mass), velocities: p.flatMap((x) => x.velocity), radius: 0.03, friction: 0.4 })!;
    const sweeper = world.addTarget({ position: [0, -0.4, 1] })!;
    sweeper.drive(capsule);
    for (const e of spec.elements! as TwoEndedElementSpec[]) {
      if (e.type === 'distance') world.addDistanceConstraints(set, [[(e.blocks[0] as { particle: number }).particle, (e.blocks[1] as { particle: number }).particle]], { stiffness: 2000 });
      else world.attach(set, (e.blocks[1] as { particle: number }).particle, e.anchors![0], { stiffness: 'hard' });
    }
    for (let f = 0; f < 24; f++) {
      sweeper.set({ position: [0, -0.4 + 0.05 * f, 1] });
      world.step({ targetFraction: 1 });
    }
    same(results[0], await readState(world, [capsule], [set]), 'sweep');
  } finally {
    world.destroy();
  }
});

/** The example document, written out call by call (numbers from the document; the calls, their order and the clock are the test's own). */
async function skeletonSheetDirect(device: GPUDevice, spec: SceneSpec3D): Promise<{ world: World; step: () => void; state: () => Promise<Float64Array> }> {
  const world = await World.create({ device, dt: DT, iterations: 10, maxBodies: 7, maxParticles: 25, maxTargets: 4, gravity: [0, 0, -9.81], particleContactDistance: 0.05 });
  const [floor, spine, arm, club, post, panel, loose] = spec.bodies;
  const bodies = [
    world.addBox({ size: floor.size, position: floor.position, fixed: true, friction: 0.5 })!,
    world.addCapsule({ radius: 0.125, halfLength: 0.375, position: spine.position, rotation: spine.rotation, fixed: true, friction: 0.5 })!,
    world.addCapsule({ radius: 0.0625, halfLength: 0.1875, position: arm.position, rotation: arm.rotation, fixed: true, friction: 0.5 })!,
    world.addCapsule({ radius: 0.0625, halfLength: 0.3125, position: club.position, rotation: club.rotation, fixed: true, friction: 0.5 })!,
    world.addBox({ size: post.size, position: post.position, fixed: true, friction: 0.5 })!,
    world.addBox({ size: panel.size, position: panel.position, massProperties: { mass: panel.mass, moments: panel.inertia }, friction: 0.5 })!,
    world.addCapsule({ radius: 0.0625, halfLength: 0.125, position: loose.position, rotation: loose.rotation, massProperties: { mass: loose.mass, moments: loose.inertia }, friction: 0.5 })!,
  ];
  const p = spec.particles!;
  const set = world.addParticles({ positions: p.flatMap((x) => x.position), masses: p.map((x) => x.mass), velocities: p.flatMap((x) => x.velocity), radius: 0.02, friction: 0.4 })!;
  const t = spec.targets!;
  const group = world.addTargets(3, t.slice(0, 3).flatMap((x) => [...x.position, ...x.rotation]))!;
  const club0 = world.addTarget({ position: t[3].position, rotation: t[3].rotation })!;
  group.target(0).drive(bodies[1], { position: [0, 0, 0], rotation: spec.drives![0].offset!.rotation });
  group.target(2).drive(bodies[2], { position: [0, 0, 0], rotation: spec.drives![1].offset!.rotation });
  club0.drive(bodies[3]);
  const h = spec.constraints[0] as Extract<SceneSpec3D['constraints'][number], { type: 'hinge' }>;
  world.addJoint(bodies[4], bodies[5], { type: 'hinge', anchorA: h.anchorA, anchorB: h.anchorB, axisA: h.axisA, rest: h.rest, limits: [-0.8, 0.8], motor: { type: 'velocity', speed: 0.5, maxTorque: 0.2 } });
  for (const e of spec.elements! as TwoEndedElementSpec[]) {
    if (e.type === 'distance') {
      world.addDistanceConstraints(set, [[(e.blocks[0] as { particle: number }).particle, (e.blocks[1] as { particle: number }).particle]], { stiffness: e.stiffness as number });
    } else if (e.skin) {
      world.attach(set, (e.blocks[1] as { particle: number }).particle, { targets: e.skin.targets.map((k) => group.target(k)), weights: e.skin.weights }, { local: e.skin.anchors.flat(), stiffness: 'pin' });
    } else {
      world.attach(set, (e.blocks[1] as { particle: number }).particle, group.target(e.target!), { local: e.anchors![0], stiffness: 'pin' });
    }
  }
  const frames = t[0].track!.poses.length / 7;
  let steps = 0;
  const step = () => {
    const k = steps % 2, f = (steps - k) / 2;
    if (k === 0 && f < frames) {
      group.setPoses([0, 1, 2].flatMap((m) => t[m].track!.poses.slice(7 * f, 7 * f + 7)), { teleport: f === 4 });
      club0.set({ position: t[3].track!.poses.slice(7 * f, 7 * f + 3) as Vec3, rotation: t[3].track!.poses.slice(7 * f + 3, 7 * f + 7) as Quat });
    }
    world.step({ targetFraction: (k + 1) / 2 });
    steps++;
  };
  return { world, step, state: () => readState(world, bodies, [set]) };
}

gpuTest('the example document (capsules, a particle sheet, a target group with skinned pins, a hinge) equals the same World written call by call', async (device) => {
  const doc = sceneSpecFromJSON(readFileSync(SKELETON_SHEET_PATH, 'utf8')) as SceneSpec3D;
  assert.deepEqual(doc, skeletonSheetSpec());
  const scene = await createSceneWorld(doc, { device, dt: DT, iterations: 10 });
  const direct = await skeletonSheetDirect(device, doc);
  try {
    // 8 frames of 2 steps (a teleport at frame 4), then 10 more frames with the tracks held
    run(() => { scene.step(); direct.step(); }, 36);
    const a = await scene.snapshot(), b = await direct.state();
    same(a, b, 'skeleton sheet');
    assert.ok(a.every(Number.isFinite));
    assert.equal(a.length, (7 + 25) * 13);
    // The club sweeps +y through the sheet and pushes it about 0.35 m, so this bounds the sheet to the scene (it stays together, near the collar) rather than naming a rest pose
    for (let i = 0; i < 25; i++) {
      const [x, y, z] = a.subarray(13 * (7 + i), 13 * (7 + i) + 3);
      assert.ok(Math.abs(x) < 1 && y > 0 && y < 1 && z > 0.5 && z < 2, `particle ${i} at ${x}, ${y}, ${z}`);
    }
    // The door was turned by the motor, no further than its stop; the loose capsule came to rest on the floor
    const door = scene.bodies[5];
    assert.ok(Math.abs(door.rotation[2]) > 0.01 && Math.abs(door.rotation[2]) < Math.sin(0.4) + 1e-3, `door rotation ${door.rotation}`);
    assert.ok(a[13 * 6 + 2] < 0.2, `loose capsule z ${a[13 * 6 + 2]}`);
    const counters = await scene.world.solver.readCounters();
    assert.equal(counters.overflow, 0);
  } finally {
    scene.world.destroy();
    direct.world.destroy();
  }
});

gpuTest('loading into a World without room names the entry that does not fit, and createSceneWorld destroys the World it made', async (device) => {
  const doc = skeletonSheetSpec();
  const small = await World.create({ device, dt: DT, maxBodies: 1, maxParticles: 25, maxTargets: 4 });
  try {
    assert.throws(() => loadSceneIntoWorld(small, doc), /loadSceneIntoWorld: bodies\[1\] does not fit: the World has no free body slot \(maxBodies\)/);
  } finally {
    small.destroy();
  }
  const noParticles = await World.create({ device, dt: DT, maxBodies: 8 });
  try {
    const bare = structuredClone(doc);
    bare.bodies = bare.bodies.slice(0, 1);
    bare.constraints = [];
    delete bare.drives;
    delete bare.particleContactDistance;
    assert.throws(() => loadSceneIntoWorld(noParticles, bare), /World\.addParticles: this World has no particle region/);
  } finally {
    noParticles.destroy();
  }
  // A spec the World cannot hold is refused before the World is touched
  const world = await World.create({ device, dt: DT, maxBodies: 8, maxParticles: 25, maxTargets: 4 });
  try {
    const hull = structuredClone(doc);
    hull.bodies[4].shape = 'hull';
    hull.bodies[4].hull = 0;
    hull.hulls = [{ vertices: [], faces: [], edges: [], volume: 1, moments: [1, 1, 1], size: [1, 1, 1], radius: 1, center: [0, 0, 0], rotation: IDENTITY }];
    assert.throws(() => loadSceneIntoWorld(world, hull), /loadSceneIntoWorld: bodies\[\d+\] is a (hull|capsule) in a spec with (capsules|hulls)/);
    assert.equal(world.bodies.length, 0);
  } finally {
    world.destroy();
  }
});

gpuTest('the avbd-world-3d backend runs the example document; avbd-gpu-3d runs capsules and a hinge from the reference', async (device) => {
  const doc = skeletonSheetSpec();
  const b = await avbdWorld3D.create(doc, { dt: DT, iterations: 10 }, { device });
  try {
    assert.equal(b.bodyCount, 7 + 25);
    assert.equal(b.stateSize, 13);
    for (let i = 0; i < 20; i++) b.step();
    await b.complete();
    const state = await b.snapshot();
    assert.equal(state.length, 32 * 13);
    assert.ok(state.every(Number.isFinite));
    assert.equal((await b.capabilities.counters!()).overflow, 0);
    // The same steps through the loader directly, on the same device: the backend adds nothing
    const scene = await createSceneWorld(doc, { device, dt: DT, iterations: 10 });
    run(() => scene.step(), 20);
    same(state, await scene.snapshot(), 'backend');
    scene.world.destroy();
  } finally {
    b.dispose();
  }
  // Capsules and a hinge through GpuSolver3D, built from the reference
  const spec = base('capsule and door');
  const cap = capsuleMassProperties(0.25, 0.5, 100);
  spec.bodies = [
    floorSpec(),
    bodySpec('capsule', [0.5, 1.5, 0.5], [0, 0, 1.5], cap.mass, cap.moments, { rotation: turn(0, 0.4), radius: 0.75 }),
    bodySpec('box', [0.1, 0.1, 1], [3, 0, 0.5], 0, [0, 0, 0]),
    bodySpec('box', [0.6, 0.05, 0.8], [3.37, 0, 0.5], 2, boxInertia(2, [0.6, 0.05, 0.8])),
  ];
  spec.constraints = [{ type: 'hinge', a: 2, b: 3, anchorA: [0.06, 0, 0], anchorB: [-0.31, 0, 0], axisA: [0, 0, 1], rest: IDENTITY, limits: [-0.5, 0.5], motor: { type: 'velocity', speed: 1, maxTorque: 3 }, fracture: null, fractureLinear: false }];
  const gpu = await avbdGpu3D.create(spec, { dt: 1 / 60, iterations: 10 }, { device });
  try {
    for (let i = 0; i < 90; i++) gpu.step();
    await gpu.complete();
    const s = await gpu.snapshot();
    assert.ok(s.every(Number.isFinite));
    assert.ok(s[13 + 2] > 0.2 && s[13 + 2] < 0.9, `the capsule landed (z ${s[13 + 2]})`);
    assert.ok(Math.abs(s[13 * 3 + 5]) > 0.05, `the door was turned by the motor (qz ${s[13 * 3 + 5]})`);
  } finally {
    gpu.dispose();
  }
});
