// Particle velocity damping's option and setter (STE-3657; `addParticles({ damping })`, `ParticleSet.damping`), on a
// fake device: what is accepted and refused, the default, World.dt's check, the describe gap and the snapshot
// fingerprint. The motion is in tests-gpu/particle-damping.gpu.test.ts.
import assert from 'node:assert/strict';
import { test } from 'node:test';
import { World } from '../src/lib/world.ts';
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

test('a damped set counts in World.dt\'s check, is a describe gap, and changes the snapshot fingerprint only when its rate is above 0', async () => {
  const world = await make();
  try {
    const set = world.addParticles(one)!;
    const fingerprint = () => (world as Any).fingerprint(new Set()) as string;
    const undamped = fingerprint();
    world.describe();
    set.damping = 0;
    assert.equal(fingerprint(), undamped);
    world.describe();
    set.damping = 1000;
    assert.notEqual(fingerprint(), undamped);
    assert.throws(() => { world.dt = 1e38; }, RangeError);
    assert.throws(() => world.describe(), (error: Any) => {
      assert.deepEqual(error.gaps.filter((g: Any) => /damping/.test(g.why)).map((g: Any) => g.at), ['particles[0..0]']);
      return true;
    });
  } finally {
    world.destroy();
  }
});
