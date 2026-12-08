// Particle velocity damping's option and setter (STE-3657; `addParticles({ damping })`, `ParticleSet.damping`), on a
// fake device: what is accepted and refused, the default, World.dt's check, the snapshot fingerprint and the scene
// spec's `particleSets[i].damping` (describe, load, validation). The motion is in tests-gpu/particle-damping.gpu.test.ts.
import assert from 'node:assert/strict';
import { test } from 'node:test';
import { World, sceneSpecToJSON } from '../src/lib/index.ts';
import { referenceUnsupported } from '../src/scene/reference3d.ts';
import { validateSceneSpec, worldFeatures } from '../src/scene/spec.ts';
import { fakeDevice } from './helpers/fake-device.ts';

type Any = any; // eslint-disable-line @typescript-eslint/no-explicit-any

const make = () => World.create({ device: fakeDevice(), maxBodies: 4, maxParticles: 64 });
const one = { positions: [0, 1, 0], radius: 0.05 };

test('addParticles: damping defaults to 0, takes a rate within [0, 1000] and refuses anything else before a slot is taken', async () => {
  const world = await make();
  try {
    assert.equal(world.addParticles(one)!.damping, 0);
    assert.equal(world.addParticles({ ...one, damping: 0 })!.damping, 0);
    assert.equal(world.addParticles({ ...one, damping: 2.5 })!.damping, 2.5);
    assert.equal(world.addParticles({ ...one, damping: 1000 })!.damping, 1000);
    const sets = world.particleSets.length;
    for (const bad of [-1, 1001, NaN, Infinity]) assert.throws(() => world.addParticles({ ...one, damping: bad }), RangeError, String(bad));
    for (const bad of ['1', null, { linear: 1 }, [1]]) assert.throws(() => world.addParticles({ ...one, damping: bad as Any }), TypeError, String(bad));
    assert.equal(world.particleSets.length, sets);
  } finally {
    world.destroy();
  }
});

test('ParticleSet.damping: the setter checks as addParticles does, keeps the old rate when it throws, and is refused on a removed set', async () => {
  const world = await make();
  try {
    const set = world.addParticles({ ...one, damping: 1 })!;
    set.damping = 3;
    assert.equal(set.damping, 3);
    world.step();
    set.damping = 0.5;
    assert.equal(set.damping, 0.5);
    assert.throws(() => { set.damping = -1; }, RangeError);
    assert.throws(() => { set.damping = undefined as Any; }, TypeError);
    assert.equal(set.damping, 0.5);
    set.remove();
    assert.throws(() => { set.damping = 1; }, /removed/);
  } finally {
    world.destroy();
  }
});

// Until 2026-12-06 (STE-3657's follow-up) this test also asserted that describe refused a damped set as a gap
// (`particles[0..0]`, "no scene spec field yet"); the spec now holds the rate, and the test below takes its place.
test('a damped set counts in World.dt\'s check and changes the snapshot fingerprint only when its rate is above 0', async () => {
  const world = await make();
  try {
    const set = world.addParticles(one)!;
    const fingerprint = () => (world as Any).fingerprint(new Set()) as string;
    const undamped = fingerprint();
    set.damping = 0;
    assert.equal(fingerprint(), undamped);
    set.damping = 1000;
    assert.notEqual(fingerprint(), undamped);
    assert.throws(() => { world.dt = 1e38; }, RangeError);
  } finally {
    world.destroy();
  }
});

test('scene spec: a damped set describes as particleSets[i].damping (version 4), loads with its rate and describes the same; an undamped World\'s document is unchanged', async () => {
  const world = await make();
  try {
    world.addBox({ size: [3, 0.2, 3], position: [0, -0.1, 0], fixed: true });
    const a = world.addParticles({ positions: [0, 1, 0, 0, 2, 0], radius: 0.05 })!;
    const before = sceneSpecToJSON(world.describe());
    assert.equal(world.describe().particleSets, undefined);
    a.damping = 0;
    assert.equal(sceneSpecToJSON(world.describe()), before, 'rate 0 writes nothing');
    a.damping = 2.5;
    // A second set of the same radius and friction: one run to the loader, told apart only by particleSets
    world.addParticles({ positions: [1, 1, 0], radius: 0.05 })!;
    const spec = world.describe();
    assert.equal(spec.version, 4);
    assert.deepEqual(spec.particleSets, [{ first: 0, count: 2, damping: 2.5 }, { first: 2, count: 1 }]);
    assert.deepEqual(worldFeatures(spec).filter((f) => f.startsWith('particleSets')), ['particleSets[0].damping']);
    const json = sceneSpecToJSON(spec);
    assert.equal(validateSceneSpec(JSON.parse(json)).version, 4);
    const loaded = (await World.load(json, { device: fakeDevice() })).world;
    try {
      assert.deepEqual(loaded.particleSets.map((s) => s.damping), [2.5, 0]);
      assert.equal(sceneSpecToJSON(loaded.describe()), json);
    } finally {
      loaded.destroy();
    }
    const edit = (change: (s: Any) => void) => {
      const s = JSON.parse(json);
      change(s);
      return () => validateSceneSpec(s);
    };
    assert.throws(edit((s) => { s.version = 3; }), /particleSets\[0\]\.damping need version 4/);
    for (const bad of [0, -1, 1001, '1', null]) assert.throws(edit((s) => { s.particleSets[0].damping = bad; }), /particleSets\[0\]\.damping must be a rate above 0 and at most 1000/, String(bad));
    // The CPU reference has no velocity damping: it refuses the document by name
    assert.deepEqual(referenceUnsupported(spec).filter((f) => f.includes('damping')), ['particleSets[0].damping']);
  } finally {
    world.destroy();
  }
});
