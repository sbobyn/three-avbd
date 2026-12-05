// Gravity in any direction in scene spec version 4 (STE-3733, 2026-12-04; docs/SCENE_SPEC.md "Version 4"): `gravity`
// is a number along z or, in version 4, a vector in world axes. Writers write the number whenever gravity is
// [0, 0, g], so z-up documents keep their version and hash (the 57 pinned hashes: tests/scene-spec-v2.test.ts;
// every registered scene: tests/scene-spec-v4.test.ts). The World takes the vector; the CPU reference,
// `avbd-gpu-3d` and Rapier take a number along z, so a vector along z is that number and one off z is refused,
// named with its value. On the fake device: the default World (gravity −y) and an oblique gravity describe,
// load and describe to the same document. Stepped on Dawn: tests-gpu/world-gravity.gpu.test.ts.

import assert from 'node:assert/strict';
import { test } from 'node:test';
import { World, type SceneSpec3D, type Vec3 } from '../src/lib/index.ts';
import { avbdGpu3D, avbdReference3D, rapier3D } from '../src/harness/backend.ts';
import { referenceUnsupported, toReference3D } from '../src/scene/reference3d.ts';
import { gravityAlongZ, gravityVector, sceneHash, sceneSpecFromJSON, sceneSpecToJSON, sceneSpecVersion, validateSceneSpec, worldFeatures, type BodySpec3D } from '../src/scene/spec.ts';
import { fakeDevice } from './helpers/fake-device.ts';

const SETTINGS = { dt: 1 / 60, iterations: 10 };
const box = (position: Vec3, mass: number): BodySpec3D => ({
  shape: 'box', size: [1, 1, 1], position, rotation: [0, 0, 0, 1], velocity: [0.3, 0, 0], angularVelocity: [0, 0, 0],
  mass, inertia: mass ? [mass / 6, mass / 6, mass / 6] : [0, 0, 0], friction: 0.5, radius: Math.sqrt(3) / 2,
});
/** Boxes with no joints (Rapier takes them), with `gravity` and the version it needs. */
const boxes = (gravity: number | Vec3): SceneSpec3D => ({
  version: Array.isArray(gravity) ? 4 : 1, dimension: '3d', name: 'gravity', seed: null, up: 'z', gravity, hulls: [],
  bodies: [{ ...box([0, 0, -0.5], 0), size: [10, 10, 1], velocity: [0, 0, 0] }, box([0, 0, 1], 2), box([0.2, 0, 2.2], 2)], constraints: [],
});

test('a vector gravity is version 4; a number keeps its version; the spec reads either', () => {
  assert.equal(sceneSpecVersion(boxes(-9.81)), 1);
  assert.equal(sceneSpecVersion(boxes([0, -9.81, 0])), 4);
  assert.deepEqual(worldFeatures(boxes([0, -9.81, 0])), ['gravity (vector)']);
  // A vector along z is still a vector in a document: version 4 (writers write the number instead)
  assert.equal(sceneSpecVersion(boxes([0, 0, -9.81])), 4);
  assert.deepEqual([gravityVector(boxes(-9.81)), gravityVector(boxes([1, 2, 3]))], [[0, 0, -9.81], [1, 2, 3]]);
  assert.deepEqual([gravityAlongZ(boxes(-9.81)), gravityAlongZ(boxes([0, 0, -2])), gravityAlongZ(boxes([0, -9.81, 0]))], [-9.81, -2, null]);
  const v = boxes([0.5, -9.81, 0.25]);
  assert.equal(validateSceneSpec(v), v);
  const back = sceneSpecFromJSON(sceneSpecToJSON(v));
  assert.deepEqual(back, v);
  assert.equal(sceneHash(back), sceneHash(v));
  assert.notEqual(sceneHash(boxes([0, -9.81, 0])), sceneHash(boxes([0, 0, -9.81])));
  // Refused: a vector in an earlier version, by name; a vector of the wrong length; a non-finite component
  assert.throws(() => validateSceneSpec({ ...v, version: 3 }), /scene spec: gravity \(vector\) need version 4/);
  assert.throws(() => validateSceneSpec({ ...v, gravity: [0, -9.81] as unknown as Vec3 }), /scene spec: gravity must be a number or \[x, y, z\]/);
  assert.throws(() => validateSceneSpec({ ...v, gravity: [0, NaN, 0] }), /scene spec: spec\.gravity\[1\] is not finite/);
});

test('loaders with gravity along z: a vector along z is its number, one off z is refused naming it', async () => {
  // The reference steps a vector along z exactly as the number
  const state = (spec: SceneSpec3D) => {
    const s = toReference3D(spec);
    for (let i = 0; i < 60; i++) s.step();
    return s.bodies.map((b) => [...b.positionLin, ...b.velocityLin]);
  };
  assert.deepEqual(state(boxes([0, 0, -9.81])), state(boxes(-9.81)));
  assert.deepEqual(referenceUnsupported(boxes([0, 0, -9.81])), []);
  const off = boxes([0, -9.81, 0]);
  assert.deepEqual(referenceUnsupported(off), ['gravity [0, -9.81, 0] (off z)']);
  assert.throws(() => toReference3D(off), /toReference3D: the CPU reference has no code for gravity \[0, -9\.81, 0\] \(off z\)/);
  await assert.rejects(avbdReference3D.create(off, SETTINGS), /no code for gravity \[0, -9\.81, 0\] \(off z\)/);
  await assert.rejects(avbdGpu3D.create(off, SETTINGS), /avbd-gpu-3d: gravity \[0, -9\.81, 0\] \(off z\) (is|are) not supported/);
  await assert.rejects(rapier3D.create(off, SETTINGS), /rapier-3d: cannot represent version 4 features \(gravity \[0, -9\.81, 0\] \(off z\)\)/);
  // Rapier takes a vector along z as its number
  const rapier = await rapier3D.create(boxes([0, 0, -9.81]), SETTINGS);
  try {
    rapier.step();
    assert.ok((await rapier.snapshot()).every(Number.isFinite));
  } finally {
    rapier.dispose();
  }
});

/** describe → World.load → describe, on the fake device. */
async function roundTrip(spec: SceneSpec3D): Promise<SceneSpec3D> {
  const scene = await World.load(spec, { device: fakeDevice(9) });
  try {
    // The World holds the spec gravity (a zero gravity reads back as −0: compared with ===)
    const want = gravityVector(spec);
    assert.ok(scene.world.gravity.every((g, k) => g === want[k]), `the World holds ${want}, not ${scene.world.gravity}`);
    return scene.world.describe();
  } finally {
    scene.world.destroy();
  }
}

test('the default World (gravity −y) and an oblique gravity describe as vectors, z gravity as a number; each round trips', async () => {
  const cases: [string, Vec3 | undefined, number | Vec3, number][] = [
    ['default (−y)', undefined, [0, -9.81, 0], 4],
    ['along z', [0, 0, -9.81], -9.81, 1],
    ['up along z', [0, 0, 3.5], 3.5, 1],
    ['zero', [0, 0, 0], 0, 1],
    ['oblique', [1.3, -2.7, 0.4], [1.3, -2.7, 0.4], 4],
  ];
  for (const [what, gravity, expected, version] of cases) {
    const world = await World.create({ device: fakeDevice(9), maxBodies: 4, ...(gravity ? { gravity } : {}) });
    try {
      const floor = world.addBox({ size: [10, 1, 10], position: [0, -0.5, 0], fixed: true })!;
      const b = world.addBox({ size: [0.5, 0.5, 0.5], position: [0, 1, 0], density: 300 })!;
      world.addJoint(floor, b, { type: 'ball', anchorA: [0, 0.5, 0], anchorB: [0, -0.25, 0] });
      const d = world.describe();
      assert.equal(d.version, version, what);
      if (Array.isArray(expected)) {
        // The vector as the World holds it (a direction and a size): within an ulp of what was set
        assert.ok(Array.isArray(d.gravity), what);
        (d.gravity as Vec3).forEach((g, k) => assert.ok(Math.abs(g - expected[k]) <= 4e-16 * Math.abs(expected[k]) + 1e-300, `${what}: gravity[${k}] ${g} against ${expected[k]}`));
      } else assert.equal(d.gravity, expected, what);
      assert.deepEqual(await roundTrip(d), d, `${what}: describe → load → describe`);
    } finally {
      world.destroy();
    }
  }
});
