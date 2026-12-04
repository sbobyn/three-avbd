// Scene spec version 3 (docs/SCENE_SPEC.md; D2-7 of docs/SKELETON_COUPLING_DESIGN.md): capsule bodies,
// hinges, target tracks and groups, drives, particle sets, pins, skins and `particleContactDistance`.
// Specs without them stay version 1 or 2 with the bytes and hash they had (tests/scene-spec-v2.test.ts
// pins 57 of them); the GPU half is tests-gpu/scene-spec-v3.gpu.test.ts.

import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { test } from 'node:test';
import { Particle, Rigid } from '../src/avbd3d/ref/body.ts';
import { Capsule } from '../src/avbd3d/ref/capsule.ts';
import { DistanceConstraint } from '../src/avbd3d/ref/forces.ts';
import { Hinge } from '../src/avbd3d/ref/hinge.ts';
import { Solver } from '../src/avbd3d/ref/solver.ts';
import { avbdGpu3D, avbdReference3D, backend, rapier3D } from '../src/harness/backend.ts';
import { skeletonSheetJSON, skeletonSheetSpec, SKELETON_SHEET_PATH } from '../examples/skeleton-sheet-scene.ts';
import { referenceUnsupported, specFromSolver3D, toReference3D } from '../src/scene/reference3d.ts';
import { hasSkeletonFeatures, sceneHash, sceneSpecFromJSON, sceneSpecToJSON, sceneSpecVersion, skeletonFeatures, validateSceneSpec, type SceneSpec3D } from '../src/scene/spec.ts';
import { worldUnsupported } from '../src/scene/world3d.ts';

const SETTINGS = { dt: 1 / 60, iterations: 10 };
const state = (s: Solver) => s.bodies.map((b) => [...b.positionLin, ...b.positionAng, ...b.velocityLin, ...b.velocityAng]);
const clone = <T>(x: T): T => structuredClone(x);

test('the example document is what examples/skeleton-sheet-scene.ts builds, is version 3, and survives JSON with its hash', () => {
  const file = readFileSync(SKELETON_SHEET_PATH, 'utf8');
  assert.equal(file, skeletonSheetJSON(), 'regenerate: node --experimental-transform-types examples/skeleton-sheet-scene.ts --write');
  const spec = sceneSpecFromJSON(file) as SceneSpec3D;
  assert.equal(spec.version, 3);
  assert.equal(sceneSpecVersion(spec), 3);
  assert.deepEqual(spec, skeletonSheetSpec());
  assert.equal(sceneHash(spec), sceneHash(skeletonSheetSpec()));
  assert.equal(JSON.stringify(JSON.parse(sceneSpecToJSON(spec))), JSON.stringify(JSON.parse(sceneSpecToJSON(sceneSpecFromJSON(sceneSpecToJSON(spec))))));
  // It uses every version 3 feature once
  assert.deepEqual(skeletonFeatures(spec), [
    'bodies[1].shape (capsule)', 'constraints[0].type (hinge)', 'targets[0].track', 'elements[72].stiffness (pin)', 'elements[74].skin',
    'particleSets', 'targetGroups', 'drives', 'particleContactDistance',
  ]);
  assert.deepEqual(spec.bodies.map((b) => b.shape), ['box', 'capsule', 'capsule', 'capsule', 'box', 'box', 'capsule']);
  assert.equal(spec.targets![0].track!.poses.length, 7 * 8);
  const moved = clone(spec);
  moved.targets![3].track!.poses[8] += 1e-9;
  assert.notEqual(sceneHash(moved), sceneHash(spec));
});

test('a writer gives version 3 only to a spec that uses a version 3 feature; others keep their version', () => {
  const plain = specFromSolver3D(new Solver(), 'empty');
  assert.equal(plain.version, 1);
  assert.equal(hasSkeletonFeatures(plain), false);
  const particles = new Solver();
  new Particle(particles, 1, 0.1, [0, 0, 1]);
  assert.equal(specFromSolver3D(particles, 'p').version, 2);
  const capsule = new Solver();
  new Capsule(capsule, 0.25, 0.5, 1, 0.5, [0, 0, 1]);
  const spec = specFromSolver3D(capsule, 'c');
  assert.equal(spec.version, 3);
  assert.equal(spec.bodies[0].shape, 'capsule');
  assert.deepEqual(spec.bodies[0].size, [0.5, 1.5, 0.5]);
  assert.equal(spec.bodies[0].radius, 0.75);
  // Version 1 and 2 documents keep loading as they did
  for (const version of [1, 2] as const) {
    const old = { ...plain, version };
    if (version === 2) Object.assign(old, { particles: [{ position: [0, 0, 1], velocity: [0, 0, 0], mass: 1, radius: 0.1, friction: 0.5 }] });
    assert.equal(validateSceneSpec(old).version, version);
  }
});

test('version 3 features are refused in a version 1 or 2 document, naming the entry and field', () => {
  const spec = skeletonSheetSpec();
  for (const version of [1, 2]) {
    const old = { ...clone(spec), version };
    assert.throws(() => validateSceneSpec(old), version === 1 ? /particles, elements, targets need version 2/ : /bodies\[1\]\.shape \(capsule\), constraints\[0\]\.type \(hinge\), targets\[0\]\.track, elements\[72\]\.stiffness \(pin\), elements\[74\]\.skin, particleSets, targetGroups, drives, particleContactDistance need version 3/);
  }
  const alone = (change: (s: SceneSpec3D) => void, message: RegExp) => {
    const s = clone(spec);
    s.version = 2;
    s.bodies = [s.bodies[0]];
    s.constraints = []; delete s.drives; delete s.particleSets; delete s.targetGroups; delete s.particleContactDistance;
    s.targets = [{ name: 't', position: [0, 0, 0], rotation: [0, 0, 0, 1] }];
    s.particles = [s.particles![0]];
    delete s.elements;
    change(s);
    assert.throws(() => validateSceneSpec(s), message);
  };
  alone((s) => { s.bodies[0].shape = 'capsule'; }, /bodies\[0\]\.shape \(capsule\) need version 3/);
  alone((s) => { s.constraints = [clone(spec.constraints[0])]; }, /constraints\[0\]\.type \(hinge\) need version 3/);
  alone((s) => { s.targets![0].track = { stepsPerFrame: 1, poses: [0, 0, 0, 0, 0, 0, 1] }; }, /targets\[0\]\.track need version 3/);
  alone((s) => { s.elements = [{ type: 'attachment', blocks: [null, { particle: 0 }], target: 0, stiffness: 'pin' }]; }, /elements\[0\]\.stiffness \(pin\) need version 3/);
  alone((s) => { s.particleContactDistance = 0.05; }, /particleContactDistance need version 3/);
  alone((s) => { s.drives = [{ target: 0, body: 0 }]; }, /drives need version 3/);
  assert.throws(() => validateSceneSpec({ ...clone(spec), version: 5 }), /version 5 \(this build reads 1, 2, 3 and 4\)/);
  // Version 3 with none of them is refused, and says what to write
  const empty = { ...specFromSolver3D(new Solver(), 'empty'), version: 3 };
  assert.throws(() => validateSceneSpec(empty), /version 3 is for a 3D spec that uses a version 3 feature .*write version 1/);
  const particleOnly = clone(spec);
  particleOnly.bodies = [particleOnly.bodies[0]]; particleOnly.constraints = [];
  for (const k of ['drives', 'particleSets', 'targetGroups', 'particleContactDistance'] as const) delete particleOnly[k];
  particleOnly.targets = [{ name: 't', position: [0, 0, 0], rotation: [0, 0, 0, 1] }];
  particleOnly.elements = [particleOnly.elements![0]];
  assert.throws(() => validateSceneSpec(particleOnly), /version 3 is for .*write version 2/);
  assert.throws(() => validateSceneSpec({ version: 3, dimension: '2d', name: 'x', seed: null, up: 'y', gravity: -10, bodies: [], constraints: [] }), /version 3 is for a 3D spec .*write version 1/);
});

test('unknown fields are handled as in version 2: ignored by the validator, kept through JSON', () => {
  const spec = clone(skeletonSheetSpec()) as SceneSpec3D & { note?: string };
  (spec.bodies[1] as unknown as Record<string, unknown>).colour = 'red';
  spec.note = 'x';
  validateSceneSpec(spec);
  assert.deepEqual(sceneSpecFromJSON(sceneSpecToJSON(spec)), spec);
  const v2 = clone(spec) as SceneSpec3D;
  v2.version = 2;
  assert.throws(() => validateSceneSpec(v2), /need version 3/);
});

// --- capsules and hinges through the reference solver -----------------------------------------

/**
 * A fixed floor, a dynamic capsule falling on it tilted, a fixed capsule, and a door on a hinge with limits and a motor.
 * Radii and half lengths are binary fractions: a spec stores a capsule's size [2r, 2(h + r), 2r], so h comes back as
 * (h + r) - r, which is h exactly only when that sum is exact (the document says so; see the inexact case below).
 */
function referenceScene(r = [0.25, 0.5, 0.125, 0.25]): Solver {
  const s = new Solver();
  new Rigid(s, [10, 10, 1], 0, 0.5, [0, 0, -0.5]);
  new Capsule(s, r[0], r[1], 2, 0.5, [0, 0, 1.2], [Math.sin(0.15), 0, 0, Math.cos(0.15)], [0, 0.5, 0]);
  new Capsule(s, r[2], r[3], 0, 0.5, [2, 0, 0.3], [0, 0, Math.SQRT1_2, Math.SQRT1_2]);
  const post = new Rigid(s, [0.2, 0.2, 2], 0, 0.5, [-2, 0, 1]);
  const door = new Rigid(s, [1, 0.1, 1.6], 3, 0.5, [-2.62, 0, 1]);
  const limited = new Hinge(s, post, door, [0.12, 0, 0], [0.5, 0, 0], [0, 0, 1], [0, 0, 0, 1]);
  limited.lower = -0.6;
  limited.upper = 0.9;
  limited.motorSpeed = 0.7;
  limited.motorMaxTorque = 4;
  const free = new Rigid(s, [0.4, 0.4, 0.4], 1, 0.5, [3, 0, 1]);
  const arm = new Rigid(s, [0.6, 0.1, 0.1], 1, 0.5, [3.5, 0, 1]);
  const open = new Hinge(s, free, arm, [0.2, 0, 0], [-0.3, 0, 0], [0, 1, 0], undefined, Infinity, 50);
  open.fractureLinear = true;
  open.lower = -0.5;
  return s;
}

test('capsules and hinges snapshot to a version 3 spec that reloads and steps identically', () => {
  const direct = referenceScene();
  const spec = specFromSolver3D(direct, 'capsules and hinges');
  assert.equal(spec.version, 3);
  assert.deepEqual(spec.bodies.map((b) => b.shape), ['box', 'capsule', 'capsule', 'box', 'box', 'box', 'box']);
  assert.deepEqual(spec.constraints.map((c) => c.type), ['hinge', 'hinge']);
  const h = spec.constraints[0] as Extract<SceneSpec3D['constraints'][number], { type: 'hinge' }>;
  assert.deepEqual([h.a, h.b, h.limits, h.motor, h.fracture, h.fractureLinear], [3, 4, [-0.6, 0.9], { type: 'velocity', speed: 0.7, maxTorque: 4 }, null, false]);
  const o = spec.constraints[1] as typeof h;
  assert.deepEqual([o.limits, o.motor, o.fracture, o.fractureLinear], [[-0.5, null], undefined, 50, true]);
  const back = sceneSpecFromJSON(sceneSpecToJSON(spec)) as SceneSpec3D;
  assert.deepEqual(back, spec);
  const loaded = toReference3D(back);
  assert.ok(loaded.bodies[1] instanceof Capsule && loaded.bodies[2] instanceof Capsule);
  assert.deepEqual(specFromSolver3D(loaded, 'capsules and hinges'), spec);
  Object.assign(direct, SETTINGS);
  Object.assign(loaded, SETTINGS);
  for (let i = 0; i < 90; i++) {
    direct.step();
    loaded.step();
  }
  assert.deepEqual(state(loaded), state(direct));
  assert.ok(loaded.bodies[1].positionLin[2] < 1.2 - 0.3, 'the dynamic capsule fell');
  // The hinge's motor turned the door about its axis (the reference's hinge sags under the door's weight while its rows ramp; the GPU test checks anchors)
  const door = loaded.bodies[4];
  assert.ok(Math.abs(door.positionAng[2]) > 0.01, 'and the motor turned it');
});

test('a capsule whose size does not add exactly reloads with its half length off by an ulp, and steps within round-off', () => {
  const direct = referenceScene([0.2, 0.4, 0.1, 0.3]);
  const loaded = toReference3D(sceneSpecFromJSON(sceneSpecToJSON(specFromSolver3D(direct, 'inexact'))) as SceneSpec3D);
  assert.notEqual((loaded.bodies[1] as Capsule).halfLength, (direct.bodies[1] as Capsule).halfLength);
  assert.ok(Math.abs((loaded.bodies[1] as Capsule).halfLength - 0.4) < 1e-15);
  Object.assign(direct, SETTINGS);
  Object.assign(loaded, SETTINGS);
  for (let i = 0; i < 30; i++) {
    direct.step();
    loaded.step();
  }
  const a = state(direct).flat(), b = state(loaded).flat();
  assert.ok(Math.max(...a.map((x, i) => Math.abs(x - b[i]))) < 1e-9);
});

test('the reference backend runs capsules and hinges; what the reference has no code for is refused, naming it', async () => {
  const spec = specFromSolver3D(referenceScene(), 'x');
  const ref = await avbdReference3D.create(spec, SETTINGS);
  for (let i = 0; i < 5; i++) ref.step();
  assert.equal(ref.bodyCount, 7);
  assert.ok((await ref.snapshot()).every(Number.isFinite));
  ref.dispose();
  const sheet = skeletonSheetSpec();
  assert.deepEqual(referenceUnsupported(sheet), ['targets[0].track', 'elements[72].stiffness (pin)', 'elements[74].skin', 'drives', 'particleContactDistance']);
  assert.throws(() => toReference3D(sheet), /toReference3D: the CPU reference has no code for targets\[0\]\.track, elements\[72\]\.stiffness \(pin\), elements\[74\]\.skin, drives, particleContactDistance/);
  await assert.rejects(avbdReference3D.create(sheet, SETTINGS), /no code for targets\[0\]\.track/);
  await assert.rejects(avbdGpu3D.create(sheet, SETTINGS), /avbd-gpu-3d: targets\[0\]\.track, .*drives, particleContactDistance are not supported .*use avbd-world-3d/);
  await assert.rejects(rapier3D.create(spec, SETTINGS), /rapier-3d: cannot represent version 3 features \(bodies\[1\]\.shape \(capsule\), constraints\[0\]\.type \(hinge\)\)/);
  assert.equal(backend('avbd-world-3d').needsDevice, true);
  await assert.rejects(backend('avbd-world-3d').create(sheet, SETTINGS), /avbd-world-3d: needs a GPU device from the host/);
  await assert.rejects(backend('avbd-world-3d').create(sheet, { ...SETTINGS, margin: 0.01 }), /avbd-world-3d: unknown setting margin/);
  // Static groups and sets are structure only: the reference takes them (no moving target, pin, skin, drive or contact distance)
  const structural = clone(sheet);
  for (const t of structural.targets!) delete t.track;
  structural.elements = structural.elements!.filter((e) => e.type === 'distance');
  delete structural.drives; delete structural.particleContactDistance;
  assert.deepEqual(referenceUnsupported(structural), []);
  const built = toReference3D(structural);
  assert.equal(built.bodies.filter((b) => b.particle).length, 25);
  assert.ok(built.forces.some((f) => f instanceof DistanceConstraint));
});

// --- validation ------------------------------------------------------------------------------

const bad = (change: (s: SceneSpec3D) => void): (() => unknown) => () => {
  const s = clone(skeletonSheetSpec());
  change(s);
  return validateSceneSpec(s);
};

test('validation: capsule bodies', () => {
  const capsule = (s: SceneSpec3D, i = 1) => s.bodies[i];
  assert.throws(bad((s) => { capsule(s).size = [0.25, 1, 0.5]; }), /scene spec: bodies\[1\]\.size must be \[2r, 2\(h \+ r\), 2r\] for a capsule/);
  assert.throws(bad((s) => { capsule(s).size = [0.25, 0.2, 0.25]; }), /bodies\[1\]\.size must be \[2r, 2\(h \+ r\), 2r\]/);
  assert.throws(bad((s) => { capsule(s).size = [0, 0, 0]; }), /bodies\[1\]\.size/);
  assert.throws(bad((s) => { capsule(s, 6).sail = true; }), /bodies\[6\]\.sail does not apply to a capsule/);
  assert.throws(bad((s) => { capsule(s, 6).field = 0; }), /bodies\[6\]\.field does not apply to a capsule/);
  assert.throws(bad((s) => { capsule(s, 6).hull = 0; }), /bodies\[6\]\.hull does not apply to a capsule/);
  assert.throws(bad((s) => { capsule(s).position = [0, 0, Infinity]; }), /bodies\[1\]\.position\[2\] is not finite/);
  validateSceneSpec(clone(skeletonSheetSpec()));
});

test('validation: hinges', () => {
  const hinge = (s: SceneSpec3D) => s.constraints[0] as unknown as Record<string, unknown>;
  assert.throws(bad((s) => { hinge(s).b = 9; }), /scene spec: constraints\[0\]\.b is not a body index/);
  assert.throws(bad((s) => { hinge(s).a = 9; }), /constraints\[0\]\.a is not a body index/);
  assert.throws(bad((s) => { hinge(s).axisA = [0, 0, 0]; }), /constraints\[0\]\.axisA must not be zero/);
  assert.throws(bad((s) => { hinge(s).axisA = [0, 1]; }), /constraints\[0\]\.axisA must be \[x, y, z\]/);
  assert.throws(bad((s) => { hinge(s).anchorB = 'x'; }), /constraints\[0\]\.anchorB must be \[x, y, z\]/);
  assert.throws(bad((s) => { hinge(s).rest = [0, 0, 0, 0]; }), /constraints\[0\]\.rest must be a nonzero quaternion/);
  assert.throws(bad((s) => { delete hinge(s).rest; }), /constraints\[0\]\.rest must be a nonzero quaternion/);
  assert.throws(bad((s) => { hinge(s).limits = [-4, 1]; }), /constraints\[0\]\.limits must be \[lower, upper\], each an angle inside \(-π, π\) or null/);
  assert.throws(bad((s) => { hinge(s).limits = [1, -1]; }), /constraints\[0\]\.limits .*lower at most upper/);
  assert.throws(bad((s) => { hinge(s).limits = [0]; }), /constraints\[0\]\.limits/);
  // A position motor is version 4 (tests/scene-spec-v4.test.ts): in a version 3 document it is refused as such
  assert.throws(bad((s) => { hinge(s).motor = { type: 'position', speed: 1, maxTorque: 1 }; }), /constraints\[0\]\.motor \(position\) need version 4/);
  assert.throws(bad((s) => { hinge(s).motor = { type: 'velocity', speed: 1, maxTorque: 0 }; }), /constraints\[0\]\.motor/);
  assert.throws(bad((s) => { hinge(s).fracture = -1; }), /constraints\[0\]\.fracture must be null \(never\) or at least 0/);
  assert.throws(bad((s) => { delete hinge(s).fractureLinear; }), /constraints\[0\]\.fractureLinear must be true or false/);
  assert.throws(bad((s) => { hinge(s).motor = { type: 'velocity', speed: NaN, maxTorque: 1 }; }), /constraints\[0\]\.motor\.speed is not finite/);
  validateSceneSpec(bad((s) => { hinge(s).limits = [null, 1]; hinge(s).a = null; })() as SceneSpec3D);
});

test('validation: target tracks, groups and drives', () => {
  const track = (s: SceneSpec3D, i = 0) => s.targets![i].track!;
  assert.throws(bad((s) => { track(s).stepsPerFrame = 0; }), /scene spec: targets\[0\]\.track\.stepsPerFrame must be a positive whole number/);
  assert.throws(bad((s) => { track(s).stepsPerFrame = 1.5; }), /targets\[0\]\.track\.stepsPerFrame/);
  assert.throws(bad((s) => { track(s, 3).stepsPerFrame = 4; }), /targets\[3\]\.track\.stepsPerFrame is 4, targets\[0\]\.track's is 2: every track shares one frame clock/);
  assert.throws(bad((s) => { track(s).poses.pop(); }), /targets\[0\]\.track\.poses must be numbers, 7 per frame/);
  assert.throws(bad((s) => { track(s).poses = []; }), /targets\[0\]\.track\.poses must be numbers, 7 per frame/);
  assert.throws(bad((s) => { track(s).poses.fill(0, 10, 14); }), /targets\[0\]\.track\.poses: the rotation of frame 1 is zero/);
  assert.throws(bad((s) => { track(s).poses[5] = Infinity; }), /targets\[0\]\.track\.poses\[5\] is not finite/);
  assert.throws(bad((s) => { track(s).teleport = [4, 4]; }), /targets\[0\]\.track\.teleport must be frame indices below 8, ascending, no repeats/);
  assert.throws(bad((s) => { track(s).teleport = [8]; }), /targets\[0\]\.track\.teleport/);
  assert.throws(bad((s) => { track(s).teleport = []; }), /targets\[0\]\.track\.teleport/);
  assert.throws(bad((s) => { s.targetGroups = [{ first: 2, count: 3 }]; }), /scene spec: targetGroups\[0\] must be \{ first, count \}: a run of targets \(4\)/);
  assert.throws(bad((s) => { s.targetGroups = [{ first: 0, count: 3 }, { first: 2, count: 2 }]; }), /targetGroups\[1\] overlaps targetGroups\[0\] at targets\[2\]/);
  assert.throws(bad((s) => { s.targetGroups = [{ first: 0, count: 0 }]; }), /targetGroups\[0\] must be \{ first, count \}/);
  assert.throws(bad((s) => { delete s.targets![1].track; }), /targetGroups\[0\]: its targets must all have a track, or none/);
  assert.throws(bad((s) => { track(s, 2).poses.length = 7 * 5; }), /targets\[2\]\.track must have the frames and teleport of targets\[0\]\.track \(targetGroups\[0\] is posed whole\)/);
  assert.throws(bad((s) => { track(s, 1).teleport = [3]; }), /targets\[1\]\.track must have the frames and teleport of targets\[0\]\.track/);
  assert.throws(bad((s) => { s.targetGroups = []; }), /targetGroups must be a non-empty array \(omit it when empty\)/);
  assert.throws(bad((s) => { s.drives = []; }), /drives must be a non-empty array/);
  assert.throws(bad((s) => { s.drives![0].target = 4; }), /scene spec: drives\[0\]\.target is not a target index/);
  assert.throws(bad((s) => { s.drives![1].body = 99; }), /drives\[1\]\.body is not a body index/);
  assert.throws(bad((s) => { s.drives![2].body = 5; }), /drives\[2\]\.body: a target drives a fixed body, and bodies\[5\]\.mass is not 0/);
  assert.throws(bad((s) => { s.drives![2].body = 1; }), /drives\[2\]\.body is already driven by drives\[0\]/);
  assert.throws(bad((s) => { s.drives![0].offset = { position: [0, 0, 0], rotation: [0, 0, 0, 0] }; }), /drives\[0\]\.offset must be/);
  assert.throws(bad((s) => { s.drives![0].offset = { position: [0, 0] as never, rotation: [0, 0, 0, 1] }; }), /drives\[0\]\.offset/);
});

test('validation: particle sets and particleContactDistance', () => {
  assert.throws(bad((s) => { s.particleSets = [{ first: 0, count: 10 }, { first: 10, count: 14 }]; }), /scene spec: particleSets cover 24 of 25 particles/);
  assert.throws(bad((s) => { s.particleSets = [{ first: 0, count: 10 }, { first: 11, count: 14 }]; }), /particleSets\[1\]\.first must be 10: sets partition the particles in order/);
  assert.throws(bad((s) => { s.particleSets = [{ first: 0, count: 26 }]; }), /particleSets\[0\] must be \{ first, count \}: a run of particles \(25\)/);
  assert.throws(bad((s) => { s.particles![7].radius = 0.03; }), /particles\[7\]\.radius differs from particles\[0\] in particleSets\[0\]: a set shares one radius and friction/);
  assert.throws(bad((s) => { s.particles![9].friction = 0.1; }), /particles\[9\]\.friction differs from particles\[0\]/);
  assert.throws(bad((s) => { s.particleSets = []; }), /particleSets must be a non-empty array/);
  assert.throws(bad((s) => { s.particleContactDistance = -0.1; }), /scene spec: particleContactDistance must be at least 0/);
  assert.throws(bad((s) => { (s as unknown as Record<string, unknown>).particleContactDistance = 'x'; }), /particleContactDistance must be at least 0/);
  assert.throws(bad((s) => { s.particleContactDistance = Infinity; }), /particleContactDistance is not finite/);
  validateSceneSpec(bad((s) => { s.particleContactDistance = 0; })() as SceneSpec3D);
  // Two sets of different radius are fine, and the loader's default sets are runs of equal radius and friction
  validateSceneSpec(bad((s) => { s.particles![24].radius = 0.03; s.particleSets = [{ first: 0, count: 24 }, { first: 24, count: 1 }]; })() as SceneSpec3D);
});

test('validation: pins and skinned attachments', () => {
  const pin = (s: SceneSpec3D, i = 72) => s.elements![i] as unknown as Record<string, unknown>;
  const skin = (s: SceneSpec3D) => (pin(s, 74).skin) as { targets: number[]; weights: number[]; anchors: number[][] };
  assert.throws(bad((s) => { delete pin(s).target; }), /scene spec: elements\[72\]\.stiffness 'pin' needs blocks \[null, a particle\] and a target or a skin \(not both\)/);
  assert.throws(bad((s) => { pin(s).skin = clone(skin(s)); }), /elements\[72\]\.stiffness 'pin' needs blocks \[null, a particle\] and a target or a skin \(not both\)/);
  assert.throws(bad((s) => { pin(s).blocks = [{ particle: 0 }, { particle: 1 }]; }), /elements\[72\] has a target, so blocks\[0\] must be null/);
  assert.throws(bad((s) => { pin(s, 0).stiffness = 'pin'; }), /elements\[0\]\.stiffness 'pin' is for attachments/);
  assert.throws(bad((s) => { pin(s).stiffness = 'hard'; }), /elements\[72\]\.stiffness must be null \(hard\), 'pin' or at least 0/);
  assert.throws(bad((s) => { pin(s, 0).stiffness = 'hard'; }), /elements\[0\]\.stiffness must be null \(hard\) or at least 0/);
  assert.throws(bad((s) => { pin(s).target = 7; }), /elements\[72\]\.target is not a target index/);
  assert.throws(bad((s) => { pin(s, 74).anchors = [[0, 0, 0], [0, 0, 0]]; }), /elements\[74\]\.anchors must be absent with a skin/);
  assert.throws(bad((s) => { pin(s, 74).stiffness = null; pin(s, 74).target = 0; }), /elements\[74\] has a target and a skin; give one/);
  assert.throws(bad((s) => { pin(s, 74).stiffness = 100; pin(s, 74).blocks = [{ body: 0 }, { particle: 2 }]; }), /elements\[74\]\.skin needs blocks \[null, a particle\]/);
  assert.throws(bad((s) => { skin(s).targets = [0, 1, 2, 3, 0]; skin(s).weights = [1, 1, 1, 1, 1]; skin(s).anchors = [[0, 0, 0], [0, 0, 0], [0, 0, 0], [0, 0, 0], [0, 0, 0]]; }), /elements\[74\]\.skin\.targets holds 1 to 4 targets, not 5/);
  assert.throws(bad((s) => { skin(s).targets = []; }), /elements\[74\]\.skin\.targets holds 1 to 4 targets, not 0/);
  assert.throws(bad((s) => { skin(s).targets = [0, 0]; }), /elements\[74\]\.skin\.targets\[1\] repeats target 0/);
  assert.throws(bad((s) => { skin(s).targets = [0, 9]; }), /elements\[74\]\.skin\.targets\[1\] is not a target index/);
  assert.throws(bad((s) => { skin(s).weights = [0, 0]; }), /elements\[74\]\.skin\.weights must be 2 numbers, each at least 0, summing above 0/);
  assert.throws(bad((s) => { skin(s).weights = [1, -1]; }), /elements\[74\]\.skin\.weights/);
  assert.throws(bad((s) => { skin(s).weights = [1]; }), /elements\[74\]\.skin\.weights/);
  assert.throws(bad((s) => { skin(s).anchors = [[0, 0, 0]]; }), /elements\[74\]\.skin\.anchors must be 2 points \[x, y, z\], one per target/);
  assert.throws(bad((s) => { skin(s).anchors[1] = [0, 0] as never; }), /elements\[74\]\.skin\.anchors/);
  assert.throws(bad((s) => { delete (pin(s, 74).skin as Record<string, unknown>).anchors; }), /elements\[74\]\.skin must be \{ targets, weights, anchors \}, arrays/);
  assert.throws(bad((s) => { skin(s).anchors[0][1] = NaN; }), /elements\[74\]\.skin\.anchors\[0\]\[1\] is not finite/);
  // A skin or pin that is not 'pin' (a hard or soft follow of a skin) is fine
  validateSceneSpec(bad((s) => { pin(s, 74).stiffness = null; pin(s, 75).stiffness = 500; })() as SceneSpec3D);
});

test('the World loader names what it cannot hold before touching a World', () => {
  const sheet = skeletonSheetSpec();
  assert.equal(worldUnsupported(sheet), null);
  const refused = (change: (s: SceneSpec3D) => void) => {
    const s = clone(sheet);
    change(s);
    return worldUnsupported(s);
  };
  // Hulls load (STE-3664), but not with capsules: a World with native hulls does not collide capsule-hull pairs
  assert.deepEqual(refused((s) => { s.bodies[0].shape = 'hull'; s.bodies[0].hull = 0; }), { at: 'bodies[1]', why: 'is a capsule in a spec with hulls; a World with native hulls does not collide capsule-hull pairs' });
  assert.equal(refused((s) => { s.bodies[0].shape = 'hull'; s.bodies[0].hull = 0; for (const b of s.bodies) if (b.shape === 'capsule') b.shape = 'box'; }), null);
  assert.equal(refused((s) => { s.bodies[0].sail = true; })?.at, 'bodies[0]');
  assert.equal(refused((s) => { s.sdf = { fields: [], params: {} }; })?.at, 'sdf');
  assert.equal(refused((s) => { s.materials = [{ name: 'm', params: {} }]; })?.at, 'materials');
  assert.equal(refused((s) => { s.constraints.push({ type: 'ignoreCollision', a: 0, b: 1 }); })?.at, 'constraints[1]');
  assert.match(refused((s) => { (s.constraints[0] as { a: number | null }).a = null; })!.why, /attached to the world/);
  const joint: Extract<SceneSpec3D['constraints'][number], { type: 'joint' }> = { type: 'joint', a: 0, b: 1, anchorA: [0, 0, 0], anchorB: [0, 0, 0], stiffnessLin: null, stiffnessAng: 0, fracture: null, fractureLinear: false, torqueArm: 1, rest: null, restStart: null, yield: null, breakBend: null };
  assert.equal(refused((s) => { s.constraints.push({ ...joint }); }), null);
  assert.match(refused((s) => { s.constraints.push({ ...joint, stiffnessLin: 100 }); })!.why, /soft joint/);
  assert.match(refused((s) => { s.constraints.push({ ...joint, stiffnessAng: 5 }); })!.why, /stiffnessAng 5/);
  assert.match(refused((s) => { s.constraints.push({ ...joint, restStart: [0, 0, 0, 1] }); })!.why, /restStart/);
  assert.equal(refused((s) => { s.constraints.push({ type: 'spring', a: 0, b: 1, anchorA: [0, 0, 0], anchorB: [0, 0, 0], stiffness: null, rest: 1 }); })?.at, 'constraints[1]');
  assert.match(refused((s) => { s.elements![0] = { type: 'distance', blocks: [null, { particle: 0 }], target: 0, stiffness: 100 }; })!.why, /distance element on a target/);
  assert.match(refused((s) => { s.elements![0] = { type: 'distance', blocks: [{ body: 0 }, { body: 1 }], stiffness: 100 }; })!.why, /between rigid bodies/);
  assert.match(refused((s) => { s.elements![72] = { type: 'attachment', blocks: [{ particle: 0 }, { particle: 1 }], stiffness: null }; })!.why, /between two particles/);
});
