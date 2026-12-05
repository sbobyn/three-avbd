// World.describe (STE-3346 slice 2, 2026-12-04; src/lib/describe.ts), on the shared fake device (no GPU): a World
// written by hand, with every kind of thing a spec holds made in an interleaved order, describes as the spec
// World.load takes, and describe → load → describe gives the same document; the version is the lowest that
// holds it; broken and removed joints are left out; and a World with things a spec cannot hold is refused with
// every one of them listed in one error. Stepped Worlds, the checkpoint recipe and the recovery example are in
// tests-gpu/world-describe.gpu.test.ts.

import assert from 'node:assert/strict';
import { test } from 'node:test';
import { World, convexHull, type SceneSpec3D, type Vec3 } from '../src/lib/index.ts';
import { validateSceneSpec } from '../src/scene/spec.ts';
import { fakeDevice } from './helpers/fake-device.ts';

type Any = any; // eslint-disable-line @typescript-eslint/no-explicit-any

const G: Vec3 = [0, 0, -9.81];
const make = (maxBodies = 16, extra: Record<string, unknown> = {}) => World.create({ device: fakeDevice(9), maxBodies, gravity: G, ...extra });

/** describe → World.load → describe, on the fake device: the second document must be the first. */
async function roundTrip(spec: SceneSpec3D): Promise<SceneSpec3D> {
  const scene = await World.load(spec, { device: fakeDevice(9) });
  try {
    return scene.world.describe();
  } finally {
    scene.world.destroy();
  }
}

test('describe: a World of bodies, joints, particles, elements, targets and drives made in an interleaved order is the spec World.load takes, and describe → load → describe is the same document', async () => {
  const world = await make(16, { maxParticles: 16, maxTargets: 8 });
  try {
    world.particleContactDistance = 0.02;
    const floor = world.addBox({ size: [10, 10, 1], position: [0, 0, -0.5], fixed: true, friction: 0.7 })!;
    const box = world.addBox({ size: [0.5, 0.5, 0.5], position: [0, 0, 2], density: 300 })!;
    const set = world.addParticles({ positions: [1, 0, 2, 1, 0, 1.8, 1, 0, 1.6], masses: [0, 0.1, 0.1], radius: 0.03, friction: 0.4 })!;
    const ball = world.addJoint(floor, box, { type: 'ball', anchorA: [0, 0, 1], anchorB: [0, 0, -0.5], breakForce: 500, breakOnPull: true });
    const sphere = world.addSphere({ radius: 0.3, position: [2, 0, 1], massProperties: { mass: 3, moments: [0.1, 0.1, 0.1] }, velocity: [0, 1, 0] })!;
    world.addDistanceConstraints(set, [[0, 1], [1, 2]], { stiffness: 2000 });
    const capsule = world.addCapsule({ radius: 0.1, halfLength: 0.3, position: [3, 0, 1], fixed: true })!;
    const spring = world.addSpring(box, sphere, { stiffness: 40, rest: 1.5 });
    const t0 = world.addTarget({ position: [0, 2, 2] })!;
    const group = world.addTargets(2, [0, 3, 2, 0, 0, 0, 1, 1, 3, 2, 0, 0, 0.6, 0.8])!;
    const other = world.addParticles({ positions: [0, 2, 1.5, 0.5, 3, 1.5], masses: [0.05, 0.05], radius: 0.05, friction: 0.4 })!;
    world.attach(other, 0, t0, { stiffness: 'pin', local: [0, 0, -0.5] });
    world.attach(set, 2, sphere, { stiffness: 300, local: [0.3, 0, 0] });
    const fixed = world.addJoint(box, sphere, { type: 'fixed', anchorA: [0.25, 0, 0], anchorB: [-0.3, 0, 0], rest: [0, 0, Math.sin(0.1), Math.cos(0.1)], yieldForce: 80, breakBend: 0.5 });
    world.attach(other, 1, { targets: group, weights: [0.25, 0.75] }, { stiffness: 'hard', local: [0, 0, -0.5, 0, 0, -0.5] });
    const hinge = world.addJoint(capsule, box, { type: 'hinge', anchorA: [0, 0.3, 0], anchorB: [0, 0, 0.25], axisA: [1, 0, 0], limits: [-0.4, Infinity], motor: { type: 'velocity', speed: 0.5, maxTorque: 2 } });
    world.addDistanceConstraints([[{ point: [1, 0, 3] }, { set, index: 0 }]], { stiffness: 'hard', rest: 1 });
    group.target(1).drive(capsule, { position: [0, 0, -1] });
    const d = world.describe({ name: 'interleaved', seed: 7 });

    assert.equal(validateSceneSpec(d), d);
    assert.equal(d.version, 3, 'capsules, hinges, a pin and a skin are version 3');
    assert.deepEqual([d.name, d.seed, d.up, d.gravity], ['interleaved', 7, 'z', -9.81]);
    assert.deepEqual(d.bodies.map((b) => b.shape), ['box', 'box', 'sphere', 'capsule']);
    // Mass and inertia stated: from density, massProperties, and 0 for fixed bodies
    assert.equal(d.bodies[1].mass, 300 * 0.125);
    assert.deepEqual(d.bodies[1].inertia, Array(3).fill((300 * 0.125 * 0.5) / 12));
    assert.deepEqual([d.bodies[2].mass, d.bodies[2].inertia, d.bodies[2].velocity], [3, [0.1, 0.1, 0.1], [0, 1, 0]]);
    assert.deepEqual([d.bodies[0].mass, d.bodies[3].mass, d.bodies[0].friction], [0, 0, 0.7]);
    // Constraints in the order made: ball, spring, fixed, hinge
    assert.deepEqual(d.constraints.map((c) => c.type === 'joint' ? (c.stiffnessAng === 0 ? 'ball' : 'fixed') : c.type), ['ball', 'spring', 'fixed', 'hinge']);
    const [cb, cs, cf, ch] = d.constraints as Any[];
    assert.deepEqual([cb.a, cb.b, cb.fracture, cb.fractureLinear], [0, 1, 500, true]);
    assert.deepEqual([cs.stiffness, cs.rest], [40, 1.5]);
    assert.deepEqual([cf.yield, cf.breakBend, cf.rest], [80, 0.5, [...fixed.restRotation!]]);
    assert.deepEqual([ch.axisA, ch.limits, ch.motor, ch.rest], [[1, 0, 0], [-0.4, null], { type: 'velocity', speed: 0.5, maxTorque: 2 }, [...hinge.restRotation!]]);
    // Particles by set, the first pinned by mass 0; two sets of different radius are the loader's runs, so no particleSets
    assert.deepEqual(d.particles!.map((p) => p.mass), [0, Math.fround(0.1), Math.fround(0.1), Math.fround(0.05), Math.fround(0.05)]);
    assert.equal(d.particleSets, undefined);
    // Elements in the order made: two distances, the pin, the body attachment, the skin, the world-point distance
    assert.deepEqual(d.elements!.map((e) => `${e.type}${'stiffness' in e && e.stiffness === 'pin' ? ' pin' : ''}${'skin' in e && e.skin ? ' skin' : ''}`), ['distance', 'distance', 'attachment pin', 'attachment', 'attachment skin', 'distance']);
    assert.deepEqual(d.elements![2], { type: 'attachment', blocks: [null, { particle: 3 }], target: 0, anchors: [[0, 0, -0.5], [0, 0, 0]], stiffness: 'pin' });
    assert.deepEqual(d.elements![3], { type: 'attachment', blocks: [{ body: 2 }, { particle: 2 }], anchors: [[0.3, 0, 0], [0, 0, 0]], stiffness: 300 });
    assert.deepEqual(d.elements![4], { type: 'attachment', blocks: [null, { particle: 4 }], stiffness: null, skin: { targets: [1, 2], weights: [0.25, 0.75], anchors: [[0, 0, -0.5], [0, 0, -0.5]] } });
    assert.deepEqual(d.elements![5], { type: 'distance', blocks: [null, { particle: 0 }], anchors: [[1, 0, 3], [0, 0, 0]], stiffness: null, rest: 1 });
    // Targets by record, the group's run, the drive with its offset
    assert.equal(d.targets!.length, 3);
    assert.deepEqual(d.targetGroups, [{ first: 1, count: 2 }]);
    assert.deepEqual(d.drives, [{ target: 2, body: 3, offset: { position: [0, 0, -1], rotation: [0, 0, 0, 1] } }]);
    assert.equal(d.particleContactDistance, 0.02);
    void ball; void spring;

    assert.deepEqual(await roundTrip(d), { ...d, name: 'world', seed: null }, 'describe → load → describe');
  } finally {
    world.destroy();
  }
});

test('describe: the lowest version; particleSets only when the runs differ; hulls once each, in their principal frame', async () => {
  const world = await make();
  try {
    world.addBox({ size: [4, 4, 1], position: [0, 0, -0.5], fixed: true });
    const points: Vec3[] = [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [0.2, 0.2, 0.9]];
    const shape = convexHull(points.flat())!;
    world.addHull({ shape, position: [0, 0, 1] });
    world.addHull({ shape, position: [2, 0, 1], rotation: [0, 0, Math.SQRT1_2, Math.SQRT1_2] });
    const d = world.describe();
    assert.equal(d.version, 1);
    assert.equal(d.hulls.length, 1);
    assert.deepEqual([d.hulls[0].center, d.hulls[0].rotation], [[0, 0, 0], [0, 0, 0, 1]]);
    // The body sits at the hull's centre of mass, as addHull placed it
    assert.ok(Math.abs(d.bodies[1].position[0] - shape.center[0]) < 1e-6);
    assert.deepEqual(await roundTrip(d), d);
  } finally {
    world.destroy();
  }
  const particles = await make(4, { maxParticles: 8 });
  try {
    particles.addParticles({ positions: [0, 0, 1, 0, 0, 2], radius: 0.05, friction: 0.4 });
    particles.addParticles({ positions: [1, 0, 1], radius: 0.05, friction: 0.4 });
    const d = particles.describe();
    assert.equal(d.version, 3, 'two sets the loader would merge: particleSets, a version 3 field');
    assert.deepEqual(d.particleSets, [{ first: 0, count: 2 }, { first: 2, count: 1 }]);
    assert.deepEqual(await roundTrip(d), d);
  } finally {
    particles.destroy();
  }
});

test('describe: a joint that was removed is left out', async () => {
  const world = await make();
  try {
    const a = world.addBox({ size: [1, 1, 1], fixed: true })!;
    const b = world.addBox({ size: [1, 1, 1], position: [1, 0, 0] })!;
    const c = world.addBox({ size: [1, 1, 1], position: [2, 0, 0] })!;
    world.addJoint(a, b, { type: 'ball', anchorA: [0.5, 0, 0], anchorB: [-0.5, 0, 0] });
    const gone = world.addJoint(b, c, { type: 'ball', anchorA: [0.5, 0, 0], anchorB: [-0.5, 0, 0] });
    world.step();
    gone.remove();
    const d = world.describe();
    assert.equal(d.constraints.length, 1);
    assert.deepEqual([(d.constraints[0] as Any).a, (d.constraints[0] as Any).b], [0, 1]);
  } finally {
    world.destroy();
  }
});

test('describe: a World a spec cannot hold is refused, every gap listed in one error', async () => {
  const world = await World.create({ device: fakeDevice(9), maxBodies: 16, maxParticles: 8 }); // default gravity, along -y: no gap since version 4 takes it (STE-3733)
  try {
    const floor = world.addBox({ size: [10, 1, 10], position: [0, -0.5, 0], fixed: true })!;
    const grouped = [0, 1, 2, 3, 4, 5, 6].map((k) => world.addBox({ size: [0.5, 0.5, 0.5], position: [k, 1, 0], group: 2 })!);
    world.addSphere({ radius: 0.2, position: [0, 3, 0] })!.allowSleep = false;
    world.addBox({ size: [0.5, 0.5, 0.5], position: [1, 3, 0], gravityScale: 0.5, damping: { linear: 0.1 } });
    world.addCompound({ parts: [{ shape: 'box', size: [0.5, 0.5, 0.5] }, { shape: 'sphere', radius: 0.2, position: [0.4, 0, 0] }], position: [2, 3, 0] });
    // Version 4 (STE-3733): groups, allowSleep, gravity scale, damping, torque thresholds, swing-twist limits and position motors are no gap
    world.addJoint(floor, grouped[0], { type: 'fixed', breakTorque: 50 });
    world.addJoint(grouped[1], grouped[2], { type: 'ball', swingTwist: { axisA: [1, 0, 0], swing: 0.5 } });
    world.addJoint(grouped[3], grouped[4], { type: 'hinge', axisA: [0, 0, 1], motor: { type: 'position', targetAngle: 0.3, maxTorque: 5 } });
    world.addWorldJoint(grouped[5], { anchorWorld: [5, 2, 0] } as Any);
    const set = world.addParticles({ positions: [0, 4, 0, 0, 4.2, 0], radius: 0.03 })!;
    world.addDistanceConstraints(set, [[0, 1]], { stiffness: 100, strainLimit: 0.1 });
    // World joints and strain limits are no gap since STE-3733's last slice; self-collision is (no public per-set API)
    world.setSelfCollision(set, true);
    for (const b of grouped) b.applyForce([0, 10, 0]);
    let error: unknown;
    try {
      world.describe();
    } catch (e) {
      error = e;
    }
    assert.ok(error instanceof World.DescribeError, String(error));
    const whys = error.gaps.map((g) => `${g.at}: ${g.why}`);
    for (const expected of [
      /^world: 1 self-colliding particle set \(addCloth selfCollision: self-collision has no public per-set API/,
      /^bodies\[1\]: has a standing force/,
      /^bodies\[7\]: has a standing force/,
    ]) assert.ok(whys.some((w) => expected.test(w)), `${expected} in:\n${whys.join('\n')}`);
    assert.ok(!whys.some((w) => /group|sleep|gravity|damping|torque|swing|motor|world joint|strain/.test(w)), whys.join('\n'));
    // (Compounds are no gap since STE-3733's compounds PR: bodies[10] is written)
    assert.ok(!whys.some((w) => /^bodies\[10\]/.test(w)), whys.join('\n'));
    assert.equal(error.gaps.length, 8, whys.join('\n'));
    // The message groups by why: seven pushed bodies, five named and the rest counted
    assert.match(error.message, /^World\.describe: a scene spec cannot hold 8 things in this World/);
    assert.match(error.message, /bodies\[1\], bodies\[2\], bodies\[3\], bodies\[4\], bodies\[5\] and 2 more: has a standing force/);
  } finally {
    world.destroy();
  }
  // After destroy, describe throws as other calls do
  const gone = await make();
  gone.destroy();
  assert.throws(() => gone.describe(), /World destroyed: World\.describe after destroy\(\)/);
});

test('describe: an empty slot before a live body and a disabled body are refused (a spec numbers bodies from 0 with no gap)', async () => {
  const world = await make();
  try {
    const a = world.addBox({ size: [1, 1, 1], fixed: true })!;
    const b = world.addBox({ size: [1, 1, 1], position: [0, 0, 2] })!;
    world.addBox({ size: [1, 1, 1], position: [0, 0, 4] });
    world.step();
    a.remove();
    b.setEnabled(false);
    assert.throws(() => world.describe(), (e: Any) => e instanceof World.DescribeError && e.gaps.length === 2 && /bodies\[0\]: is an empty slot/.test(e.message) && /bodies\[1\]: is disabled/.test(e.message));
  } finally {
    world.destroy();
  }
});
