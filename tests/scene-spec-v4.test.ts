// Scene spec version 4 (docs/SCENE_SPEC.md "Version 4"; STE-3733 slice 1, 2026-12-04): a body's collision groups,
// gravity scale, damping and allowSleep false; a joint's torque thresholds and swing-twist limits; hinge position
// motors. A writer gives version 4 only to a spec that uses one, so every version 1 to 3 document keeps its version,
// bytes and hash (the 57 pinned version 1 hashes are tests/scene-spec-v2.test.ts; the version 3 example document is
// tests/scene-spec-v3.test.ts; here every registered scene and that document are checked against this build's
// writer). This build reads 1 to 4 and refuses a later version by name. The World round trips are
// tests/world-describe-v4.test.ts and tests-gpu/world-load-v4.gpu.test.ts.

import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { test } from 'node:test';
import { SKELETON_SHEET_PATH } from '../examples/skeleton-sheet-scene.ts';
import { avbdGpu3D, avbdReference3D, rapier3D } from '../src/harness/backend.ts';
import { sceneDefs } from '../src/harness/scenes.ts';
import { referenceUnsupported, toReference3D } from '../src/scene/reference3d.ts';
import { hasWorldFeatures, sceneHash, sceneSpecFromJSON, sceneSpecToJSON, sceneSpecVersion, validateSceneSpec, worldFeatures, type BodySpec3D, type ConstraintSpec3D, type SceneSpec3D } from '../src/scene/spec.ts';

const SETTINGS = { dt: 1 / 60, iterations: 10 };
const clone = <T>(x: T): T => structuredClone(x);

const box = (x: number, mass: number): BodySpec3D => ({
  shape: 'box', size: [1, 1, 1], position: [x, 0, 0.5], rotation: [0, 0, 0, 1], velocity: [0, 0, 0], angularVelocity: [0, 0, 0],
  mass, inertia: mass ? [mass / 6, mass / 6, mass / 6] : [0, 0, 0], friction: 0.5, radius: Math.sqrt(3) / 2,
});
const joint = (a: number, b: number, stiffnessAng: 0 | null): Extract<ConstraintSpec3D, { type: 'joint' }> => ({
  type: 'joint', a, b, anchorA: [0.5, 0, 0], anchorB: [-0.5, 0, 0], stiffnessLin: null, stiffnessAng, fracture: null, fractureLinear: false,
  torqueArm: 1, rest: null, restStart: null, yield: null, breakBend: null,
});
const hinge = (a: number, b: number): Extract<ConstraintSpec3D, { type: 'hinge' }> => ({
  type: 'hinge', a, b, anchorA: [0.5, 0, 0], anchorB: [-0.5, 0, 0], axisA: [0, 0, 1], rest: [0, 0, 0, 1], fracture: null, fractureLinear: false,
});
const plain = (): SceneSpec3D => ({
  version: 1, dimension: '3d', name: 'v4', seed: null, up: 'z', gravity: -9.81, hulls: [],
  bodies: [box(0, 0), box(1, 2), box(2, 2), box(3, 2)], constraints: [joint(0, 1, null), joint(1, 2, 0)],
});
/** Every version 4 feature once, in a version 4 document. */
function full(): SceneSpec3D {
  const s = plain();
  s.version = 4;
  Object.assign(s.bodies[1], { group: 2, collidesWith: 0xfffffffd, gravityScale: -0.5, damping: { linear: 0.1, angular: 0.2 }, allowSleep: false });
  Object.assign(s.constraints[0], { fractureTorque: 50, yieldTorque: 20 });
  Object.assign(s.constraints[1], { rest: [0, 0, 0, 1], fractureTorque: 30, swingTwist: { axisA: [1, 0, 0], swingAxisA: [0, 1, 0], swing: [0.5, 0.3], twist: [-0.2, null] } });
  s.constraints.push({ ...hinge(2, 3), motor: { type: 'position', targetAngle: 0.4, maxTorque: 5, stiffness: 100, damping: 2 }, fractureTorque: 80 });
  return s;
}

test('a writer gives version 4 only to a spec that uses a version 4 feature, naming each first use', () => {
  assert.equal(sceneSpecVersion(plain()), 1);
  assert.deepEqual(worldFeatures(plain()), []);
  const s = full();
  assert.equal(validateSceneSpec(s), s);
  assert.equal(sceneSpecVersion(s), 4);
  assert.deepEqual(worldFeatures(s), [
    'bodies[1].group', 'bodies[1].collidesWith', 'bodies[1].gravityScale', 'bodies[1].damping', 'bodies[1].allowSleep',
    'constraints[0].fractureTorque', 'constraints[0].yieldTorque', 'constraints[1].swingTwist', 'constraints[2].motor (position)',
  ]);
  // Each feature alone makes version 4; a velocity motor does not
  const one: [string, (x: SceneSpec3D) => void][] = [
    ['group', (x) => { x.bodies[1].group = 1; }],
    ['collidesWith', (x) => { x.bodies[1].collidesWith = 0; }],
    ['gravityScale', (x) => { x.bodies[1].gravityScale = 1; }],
    ['damping', (x) => { x.bodies[1].damping = { linear: 0, angular: 0 }; }],
    ['allowSleep', (x) => { x.bodies[1].allowSleep = false; }],
    ['fractureTorque', (x) => { (x.constraints[0] as Extract<ConstraintSpec3D, { type: 'joint' }>).fractureTorque = 1; }],
  ];
  for (const [what, change] of one) {
    const x = plain();
    change(x);
    assert.equal(sceneSpecVersion(x), 4, what);
    assert.ok(hasWorldFeatures(x), what);
  }
  const velocity = plain();
  velocity.constraints.push({ ...hinge(2, 3), motor: { type: 'velocity', speed: 1, maxTorque: 2 } });
  assert.equal(sceneSpecVersion(velocity), 3, 'a hinge with a velocity motor stays version 3');
});

test('every version 1 to 3 document keeps its version, bytes and hash: the registered scenes and the version 3 example document', () => {
  const light = sceneDefs.filter((d) => !d.gpuOnly && !/\d+k$/.test(d.id) || /^bench\/(wall-smash|chain-mail)/.test(d.id));
  assert.ok(light.length >= 50, `only ${light.length} scenes`);
  const versions = new Set<number>();
  for (const d of light) {
    const spec = d.spec();
    const json = sceneSpecToJSON(spec);
    versions.add(spec.version);
    assert.ok(spec.version <= 3, d.id);
    assert.equal(sceneSpecVersion(spec), spec.version, d.id);
    assert.deepEqual(worldFeatures(spec), [], d.id);
    assert.equal(sceneHash(sceneSpecFromJSON(json)), sceneHash(spec), d.id);
  }
  const file = readFileSync(SKELETON_SHEET_PATH, 'utf8');
  const sheet = sceneSpecFromJSON(file);
  assert.equal(sheet.version, 3);
  assert.equal(sceneSpecVersion(sheet), 3);
  assert.equal(sceneSpecToJSON(sheet), JSON.stringify(JSON.parse(file)), 'the example document is written back byte for byte');
  console.log(`documents unchanged: ${light.length} registered scenes (version ${[...versions].sort().join(', ')}) and the version 3 example`);
});

test('this build reads versions 1 to 4: a later version is refused by name, and version 4 content in an earlier version names each entry', () => {
  assert.throws(() => validateSceneSpec({ ...full(), version: 5 as 4 }), /^Error: scene spec: version 5 \(this build reads 1, 2, 3 and 4\)$/);
  assert.throws(() => validateSceneSpec({ ...full(), version: 3 }), /scene spec: bodies\[1\]\.group, bodies\[1\]\.collidesWith, bodies\[1\]\.gravityScale, bodies\[1\]\.damping, bodies\[1\]\.allowSleep, constraints\[0\]\.fractureTorque, constraints\[0\]\.yieldTorque, constraints\[1\]\.swingTwist, constraints\[2\]\.motor \(position\) need version 4/);
  // Without the hinge (version 3) the same document as version 1 names only the version 4 entries
  const noHinge = full();
  noHinge.constraints.pop();
  assert.throws(() => validateSceneSpec({ ...noHinge, version: 1 }), /scene spec: bodies\[1\]\.group, .*constraints\[1\]\.swingTwist need version 4$/);
  assert.throws(() => validateSceneSpec({ ...plain(), version: 4 }), /scene spec: version 4 is for a 3D spec that uses a version 4 feature .*; write version 1/);
  const twoD = { version: 4, dimension: '2d', name: 'flat', seed: null, up: 'y', gravity: -9.81, bodies: [], constraints: [] };
  assert.throws(() => validateSceneSpec(twoD), /version 4 is for a 3D spec .*; write version 1/);
});

test('a version 4 spec survives JSON: equal, valid and with the same hash; a changed field changes the hash', () => {
  const s = full();
  const back = sceneSpecFromJSON(sceneSpecToJSON(s));
  assert.deepEqual(back, s);
  assert.equal(sceneHash(back), sceneHash(s));
  const other = full();
  other.bodies[1].gravityScale = -0.25;
  assert.notEqual(sceneHash(other), sceneHash(s));
});

test('the reference and Rapier backends refuse version 4 features, naming them', async () => {
  const s = full();
  const named = 'bodies[1].group, bodies[1].collidesWith, bodies[1].gravityScale, bodies[1].damping, bodies[1].allowSleep, constraints[0].fractureTorque, constraints[0].yieldTorque, constraints[1].swingTwist, constraints[2].motor (position)';
  assert.deepEqual(referenceUnsupported(s).join(', '), named);
  assert.throws(() => toReference3D(s), /toReference3D: the CPU reference has no code for bodies\[1\]\.group, .*constraints\[2\]\.motor \(position\); the World loader/);
  await assert.rejects(avbdReference3D.create(s, SETTINGS), /no code for bodies\[1\]\.group/);
  await assert.rejects(avbdGpu3D.create(s, SETTINGS), /avbd-gpu-3d: bodies\[1\]\.group, .* are not supported/);
  const noHinge = full();
  noHinge.constraints.pop();
  await assert.rejects(rapier3D.create(noHinge, SETTINGS), /rapier-3d: cannot represent version 4 features \(bodies\[1\]\.group, .*constraints\[1\]\.swingTwist\)/);
});

// --- validation ------------------------------------------------------------------------------

const bad = (change: (s: SceneSpec3D) => void): (() => unknown) => () => {
  const s = full();
  change(s);
  return validateSceneSpec(s);
};
type J = Extract<ConstraintSpec3D, { type: 'joint' }>;
type H = Extract<ConstraintSpec3D, { type: 'hinge' }>;

test('validation: body groups, gravity scale, damping and allowSleep', () => {
  assert.throws(bad((s) => { s.bodies[1].group = -1; }), /bodies\[1\]\.group must be a bitmask/);
  assert.throws(bad((s) => { s.bodies[1].group = 1.5; }), /bodies\[1\]\.group must be a bitmask/);
  assert.throws(bad((s) => { s.bodies[1].collidesWith = 2 ** 32; }), /bodies\[1\]\.collidesWith must be a bitmask/);
  assert.throws(bad((s) => { s.bodies[1].gravityScale = 1001; }), /bodies\[1\]\.gravityScale must be within \[-1000, 1000\]/);
  assert.throws(bad((s) => { s.bodies[1].damping = { linear: -1, angular: 0 }; }), /bodies\[1\]\.damping must be \{ linear, angular \}/);
  assert.throws(bad((s) => { s.bodies[1].damping = { linear: 1 } as never; }), /bodies\[1\]\.damping must be \{ linear, angular \}/);
  assert.throws(bad((s) => { (s.bodies[1] as { allowSleep: unknown }).allowSleep = true; }), /bodies\[1\]\.allowSleep is false or absent/);
  assert.throws(bad((s) => { s.bodies[1].gravityScale = Infinity; }), /is not finite/);
});

test('validation: torque thresholds', () => {
  assert.throws(bad((s) => { (s.constraints[0] as J).fractureTorque = -1; }), /constraints\[0\]\.fractureTorque must be a torque of at least 0/);
  assert.throws(bad((s) => { Object.assign(s.constraints[0], { yieldTorque: undefined, fracture: 10 }); }), /constraints\[0\]\.fractureTorque replaces fracture/);
  assert.throws(bad((s) => { (s.constraints[2] as H).fractureLinear = true; }), /constraints\[2\]\.fractureTorque replaces fracture/);
  assert.throws(bad((s) => { Object.assign(s.constraints[0], { fractureTorque: undefined, yield: 5 }); }), /constraints\[0\]\.yieldTorque replaces yield/);
  assert.throws(bad((s) => { Object.assign(s.constraints[0], { fractureTorque: undefined, fracture: 5 }); }), /constraints\[0\]\.yieldTorque replaces yield: .*mixed units/);
  assert.throws(bad((s) => { Object.assign(s.constraints[1], { swingTwist: undefined, rest: null }); }), /constraints\[1\]\.fractureTorque on a ball joint needs swingTwist/);
  assert.throws(bad((s) => { Object.assign(s.constraints[1], { yieldTorque: 3 }); }), /constraints\[1\]\.yieldTorque is for a fixed joint/);
  assert.throws(bad((s) => { (s.constraints[2] as unknown as J).yieldTorque = 3; }), /constraints\[2\]\.yieldTorque does not apply to a hinge/);
  assert.throws(bad((s) => { s.constraints.push({ type: 'spring', a: 0, b: 3, anchorA: [0, 0, 0], anchorB: [0, 0, 0], stiffness: 1, rest: 1, fractureTorque: 1 } as never); }), /constraints\[3\]\.fractureTorque is for joints and hinges/);
});

test('validation: swing-twist limits', () => {
  const st = (s: SceneSpec3D) => (s.constraints[1] as J).swingTwist!;
  assert.throws(bad((s) => { (s.constraints[0] as J).swingTwist = st(s); Object.assign(s.constraints[0], { yieldTorque: undefined }); }), /constraints\[0\]\.swingTwist is for a ball joint/);
  assert.throws(bad((s) => { (s.constraints[1] as J).rest = null; }), /constraints\[1\]\.rest must be a nonzero quaternion .* with swingTwist/);
  assert.throws(bad((s) => { (s.constraints[1] as J).breakBend = 1; }), /a ball joint with swingTwist neither yields nor bends/);
  assert.throws(bad((s) => { st(s).axisA = [0, 0, 0]; }), /swingTwist\.axisA must be \[x, y, z\], not zero/);
  assert.throws(bad((s) => { st(s).swingAxisA = [2, 0, 0]; }), /swingTwist\.swingAxisA lies along axisA/);
  assert.throws(bad((s) => { st(s).swing = [0, 0.3]; }), /swingTwist\.swing must be \[about y, about z\], half-angles inside \(0, π\)/);
  assert.throws(bad((s) => { st(s).swing = 0.5 as never; }), /swingTwist\.swing must be \[about y, about z\]/);
  assert.throws(bad((s) => { st(s).twist = [0.3, 0.2]; }), /swingTwist\.twist must be \[lower, upper\]/);
  assert.throws(bad((s) => { st(s).twist = [null, Math.PI]; }), /swingTwist\.twist must be \[lower, upper\]/);
  assert.throws(bad((s) => { delete st(s).swing; delete st(s).twist; }), /swingTwist needs swing or twist/);
});

test('validation: hinge position motors', () => {
  const motor = (s: SceneSpec3D) => (s.constraints[2] as H).motor as Record<string, unknown>;
  assert.throws(bad((s) => { motor(s).maxTorque = 0; }), /constraints\[2\]\.motor must be \{ type: 'position', targetAngle, maxTorque, stiffness\?, damping\? \} with maxTorque above 0/);
  assert.throws(bad((s) => { delete motor(s).targetAngle; }), /motor must be \{ type: 'position'/);
  assert.throws(bad((s) => { motor(s).stiffness = 0; }), /constraints\[2\]\.motor\.stiffness must be above 0/);
  assert.throws(bad((s) => { motor(s).damping = -1; }), /constraints\[2\]\.motor\.damping must be at least 0/);
  assert.throws(bad((s) => { delete motor(s).stiffness; }), /constraints\[2\]\.motor\.damping above 0 needs a stiffness/);
  // A hard motor with damping 0 is the World's too
  const hard = full();
  Object.assign((hard.constraints[2] as H).motor!, { stiffness: undefined, damping: 0 });
  assert.equal(validateSceneSpec(JSON.parse(JSON.stringify(hard))).version, 4);
  // The rest of the document is checked as in version 3: a velocity motor's shape still is
  assert.throws(bad((s) => { (s.constraints[2] as H).motor = { type: 'velocity', speed: 1 } as never; }), /motor must be \{ type: 'velocity', speed, maxTorque \}/);
  // Unknown fields are ignored and kept, as in versions 2 and 3
  const extra = clone(full()) as SceneSpec3D & { note?: string };
  extra.note = 'kept';
  assert.equal((sceneSpecFromJSON(sceneSpecToJSON(extra)) as typeof extra).note, 'kept');
});
