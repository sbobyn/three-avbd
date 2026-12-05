// Self-collision per particle set in the public World API and in scene spec version 4 (STE-3737, 2026-12-04;
// docs/SCENE_SPEC.md "Version 4", docs/API.md "Self-collision"), on the shared fake device (no GPU):
// - a self-colliding addCloth cloth (bend 0: hinge pairs kept apart while their interior edge holds; bend > 0: cross
//   springs do it) describes with `particleSets[i].selfCollision` and `excludeWhileHeld`, each triple's element the
//   distance element of that hinge's interior edge, and describe → load → describe is the same document;
// - the pairs go with their constraint (repaint makes new ones) and with their set;
// - what the validator, the loader and the public calls refuse, by name; older documents are untouched
//   (tests/scene-spec-v4.test.ts holds every registered scene's bytes and hash).
// Stepping bit for bit is tests-gpu/world-load-self-collision.gpu.test.ts.

import assert from 'node:assert/strict';
import { test } from 'node:test';
import * as THREE from 'three/webgpu';
import { World, sceneSpecToJSON, type SceneSpec3D } from '../src/lib/index.ts';
import { sceneSpecVersion, validateSceneSpec, worldFeatures, type DistanceElementSpec } from '../src/scene/spec.ts';
import { fakeDevice } from './helpers/fake-device.ts';

type Any = any; // eslint-disable-line @typescript-eslint/no-explicit-any

const sheet = (y: number) => new THREE.Matrix4().makeTranslation(0, y, 0).multiply(new THREE.Matrix4().makeRotationX(-Math.PI / 2));

async function cloth(bend: number, extra: Record<string, unknown> = {}) {
  const world = await World.create({ device: fakeDevice(9), maxBodies: 4, maxParticles: 64, ...extra });
  world.addBox({ size: [3, 0.2, 3], position: [0, -0.1, 0], fixed: true });
  const c = world.addCloth(new THREE.PlaneGeometry(1, 1, 3, 3), { matrix: sheet(0.5), density: 0.2, bend, selfCollision: true })!;
  return { world, c };
}

async function roundTrip(spec: SceneSpec3D): Promise<SceneSpec3D> {
  const scene = await World.load(sceneSpecToJSON(spec), { device: fakeDevice(9) });
  try {
    return scene.world.describe();
  } finally {
    scene.world.destroy();
  }
}

test('a self-colliding cloth with bend 0 describes its set and hinge pairs, each tied to its interior edge, and describe → load → describe is the same document', async () => {
  const { world, c } = await cloth(0);
  try {
    const spec = world.describe();
    assert.equal(spec.version, 4);
    assert.deepEqual(worldFeatures(spec).filter((f) => f.startsWith('particleSets')), ['particleSets[0].selfCollision', 'particleSets[0].excludeWhileHeld']);
    const [set] = spec.particleSets!;
    assert.equal(set.selfCollision, true);
    const hinges = c.topology.hinges;
    assert.equal(set.excludeWhileHeld!.length, hinges.length / 4);
    const want = new Set<string>();
    for (let h = 0; h < hinges.length / 4; h++) want.add(`${Math.min(hinges[4 * h + 2], hinges[4 * h + 3])},${Math.max(hinges[4 * h + 2], hinges[4 * h + 3])}`);
    const edge = (e: DistanceElementSpec) => (e.blocks as Any[]).map((b) => b.particle).sort((x: number, y: number) => x - y);
    for (const [e, a, b] of set.excludeWhileHeld!) {
      want.delete(`${Math.min(a, b)},${Math.max(a, b)}`);
      const element = spec.elements![e] as DistanceElementSpec;
      assert.equal(element.type, 'distance');
      // The element is the hinge's interior edge: its two ends are the hinge's shared vertices, not a or b
      const [p, q] = edge(element);
      const h = [...Array(hinges.length / 4).keys()].find((k) => hinges[4 * k + 2] === a && hinges[4 * k + 3] === b)!;
      assert.deepEqual([p, q], [hinges[4 * h], hinges[4 * h + 1]].sort((x, y) => x - y));
    }
    assert.equal(want.size, 0, 'every hinge pair is written');
    assert.deepEqual(await roundTrip(spec), spec);
    // Stepped (the pairs placed) it describes the same
    world.step();
    assert.deepEqual(world.describe().particleSets, spec.particleSets);
  } finally {
    world.destroy();
  }
});

test('with bend > 0 the cross springs keep hinge pairs apart: selfCollision alone, and the round trip holds', async () => {
  const { world } = await cloth(20);
  try {
    const spec = world.describe();
    assert.deepEqual(spec.particleSets, [{ first: 0, count: 16, selfCollision: true }]);
    assert.deepEqual(await roundTrip(spec), spec);
  } finally {
    world.destroy();
  }
});

test('the pairs go with their constraint (repaint makes new ones) and with their set; a set turned off keeps its pairs', async () => {
  const { world, c } = await cloth(0);
  try {
    const before = world.describe().particleSets![0].excludeWhileHeld!;
    world.step();
    c.repaint({ stiffness: new Array(16).fill(1) });
    const after = world.describe().particleSets![0].excludeWhileHeld!;
    assert.equal(after.length, before.length, 'one triple a hinge, tied to the new constraints');
    world.setSelfCollision(c.set, false);
    assert.equal(world.isSelfColliding(c.set), false);
    const off = world.describe();
    assert.deepEqual(Object.keys(off.particleSets![0]).sort(), ['count', 'excludeWhileHeld', 'first']);
    assert.deepEqual(await roundTrip(off), off);
    c.remove();
    world.step();
    assert.equal(world.describe().particleSets, undefined);
  } finally {
    world.destroy();
  }
});

test('public calls: excludeWhileHeld checks its set, constraint and triples; setSelfCollision is refused with sleep, and the loader names the field', async () => {
  const world = await World.create({ device: fakeDevice(9), maxBodies: 4, maxParticles: 16 });
  const other = await World.create({ device: fakeDevice(9), maxBodies: 4, maxParticles: 16 });
  try {
    const set = world.addParticles({ positions: [0, 1, 0, 0.1, 1, 0, 0.2, 1, 0], radius: 0.02 })!;
    const d = world.addDistanceConstraints(set, [[0, 1]], { stiffness: 100 });
    const foreign = other.addParticles({ positions: [0, 1, 0, 0.1, 1, 0], radius: 0.02 })!;
    assert.throws(() => world.excludeWhileHeld(foreign, d, Uint32Array.of(0, 0, 1)), /World\.excludeWhileHeld: set is a live ParticleSet of this World/);
    assert.throws(() => world.excludeWhileHeld(set, d, Uint32Array.of(1, 0, 2)), RangeError);
    assert.throws(() => world.excludeWhileHeld(set, d, Uint32Array.of(0, 0, 3)), RangeError);
    assert.throws(() => world.excludeWhileHeld(set, d, Uint32Array.of(0, 2, 2)), /the two particles different/);
    assert.throws(() => world.excludeWhileHeld(set, d, [0, 0, 2] as unknown as Uint32Array), /a Uint32Array/);
    const list = Uint32Array.of(0, 0, 2);
    world.excludeWhileHeld(set, d, list);
    list[2] = 1; // copied
    assert.deepEqual(world.describe().particleSets, [{ first: 0, count: 3, excludeWhileHeld: [[0, 0, 2]] }], 'written though the set is a plain run');
    d.remove();
    assert.throws(() => world.excludeWhileHeld(set, d, Uint32Array.of(0, 0, 2)), /d is live DistanceConstraints of this World/);
    assert.equal(world.describe().particleSets, undefined, 'gone with the constraint');
  } finally {
    world.destroy();
    other.destroy();
  }
  // A document with a self-colliding set, loaded into a World with sleep
  const { world: w } = await cloth(0);
  const spec = w.describe();
  w.destroy();
  await assert.rejects(World.load(spec, { device: fakeDevice(9), sleep: true } as Any), /loadSceneIntoWorld: particleSets\[0\]\.selfCollision is refused by this World: .*sleep/);
});

test('the validator: both fields are version 4, and what each refuses, by name', async () => {
  const { world } = await cloth(0);
  const spec = world.describe();
  world.destroy();
  assert.equal(sceneSpecVersion(spec), 4);
  assert.equal(validateSceneSpec(JSON.parse(sceneSpecToJSON(spec))).version, 4);
  const edit = (change: (s: Any) => void) => {
    const s = JSON.parse(sceneSpecToJSON(spec));
    change(s);
    return () => validateSceneSpec(s);
  };
  assert.throws(edit((s) => { s.version = 3; }), /particleSets\[0\]\.selfCollision, particleSets\[0\]\.excludeWhileHeld need version 4/);
  assert.throws(edit((s) => { s.particleSets[0].selfCollision = false; }), /particleSets\[0\]\.selfCollision is true or absent/);
  assert.throws(edit((s) => { s.particleSets[0].excludeWhileHeld = []; }), /particleSets\[0\]\.excludeWhileHeld must be a non-empty array/);
  assert.throws(edit((s) => { s.particleSets[0].excludeWhileHeld[0] = [0, 0, 0]; }), /particleSets\[0\]\.excludeWhileHeld\[0\] must be \[element, a, b\]/);
  assert.throws(edit((s) => { s.particleSets[0].excludeWhileHeld[0][2] = 16; }), /excludeWhileHeld\[0\] must be \[element, a, b\]: .* particles of the set \(0 to 15\)/);
  assert.throws(edit((s) => { s.particleSets[0].excludeWhileHeld[0][0] = s.elements.length; }), /excludeWhileHeld\[0\] must be \[element, a, b\]/);
  const bending = edit((s) => {
    s.elements.push({ type: 'bending', particles: [0, 1, 4, 5], stiffness: 1 });
    s.particleSets[0].excludeWhileHeld[0][0] = s.elements.length - 1;
  });
  assert.throws(bending, /excludeWhileHeld\[0\]: elements\[\d+\] is a bending element; a pair is held apart by a distance element/);
  // A version 4 document with neither field reads as it did
  const plain = edit((s) => {
    delete s.particleSets;
  });
  assert.equal(plain().version, 4);
});
