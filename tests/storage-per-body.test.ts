// WorldOptions.storage.perBody (STE-3699, opt-in): adaptive storage's starting pair, manifold and contact counts per
// body slot, on a recording fake device (tests/helpers/fake-gpu-log.ts; no GPU). Absent, or with no count in it, the
// World makes, writes and dispatches exactly what it does without the option; present, it starts at that many a slot
// where that is more than the defaults; bad values are refused before anything is made. The held steps it removes are
// measured in tests-gpu/held-steps.gpu.test.ts.

import assert from 'node:assert/strict';
import { test } from 'node:test';
import { type WorldOptions, World } from '../src/lib/index.ts';
import { STAGED_VEC4S } from '../src/avbd3d/gpu/wgsl-geometry.ts';
import { L_PARTS } from './helpers/compounds.ts';
import { fakeDevice } from './helpers/fake-gpu-log.ts';

type Any = any; // eslint-disable-line @typescript-eslint/no-explicit-any

async function made(maxBodies: number, storage?: WorldOptions['storage'], extra: Partial<WorldOptions> = {}) {
  const fake = fakeDevice();
  const world = await World.create({ device: fake.device, maxBodies, ...(storage ? { storage } : {}), ...extra });
  world.addBox({ size: [1, 1, 1], position: [0, 1, 0] });
  world.step();
  const capacity = world.contactStorage.capacity;
  world.destroy();
  return { log: fake.log.join('\n'), capacity };
}

test('storage.perBody absent or empty: the World makes and encodes exactly what it does without it', async () => {
  for (const maxBodies of [8, 10_000]) {
    const plain = await made(maxBodies);
    assert.equal((await made(maxBodies, { growth: 'adaptive' })).log, plain.log, `${maxBodies}: growth 'adaptive'`);
    assert.equal((await made(maxBodies, { growth: 'adaptive', perBody: {} })).log, plain.log, `${maxBodies}: perBody {}`);
    assert.deepEqual(plain.capacity, { pairs: Math.max(4096, 4 * maxBodies), manifolds: Math.max(4096, maxBodies), contacts: Math.max(8192, 4 * maxBodies) });
  }
});

test('storage.perBody starts storage at that many a body slot, past the defaults only', async () => {
  // At 1,000 slots the 4,096 / 8,192 minimums cover four manifolds and six contacts a slot: nothing changes
  assert.equal((await made(1000, { growth: 'adaptive', perBody: { manifolds: 4, contacts: 6 } })).log, (await made(1000)).log);
  assert.deepEqual((await made(10_000, { growth: 'adaptive', perBody: { manifolds: 4, contacts: 6 } })).capacity, { pairs: 40_000, manifolds: 40_000, contacts: 60_000 });
  // Fractions round up over the slots; manifolds are capped at the pairs (every manifold comes from a pair)
  assert.deepEqual((await made(10_000, { growth: 'adaptive', perBody: { pairs: 5.5, manifolds: 2.25 } })).capacity, { pairs: 55_000, manifolds: 22_500, contacts: 40_000 });
  assert.deepEqual((await made(10_000, { growth: 'adaptive', perBody: { manifolds: 6 } })).capacity, { pairs: 40_000, manifolds: 40_000, contacts: 40_000 });
  // Particle slots count: maxBodies rounded up to 256, plus maxParticles
  assert.deepEqual((await made(1000, { growth: 'adaptive', perBody: { contacts: 10 } }, { maxParticles: 1000 })).capacity.contacts, 10 * (1024 + 1000));
});

test('storage.perBody.staged (2026-12-04, STE-3702): the staging buffer starts at that many a slot once a compound stages; without geometry nothing changes', async () => {
  const staging = (log: string) => log.split('\n').filter((l) => l.startsWith('buf geometry staging 3d')).map((l) => Number(l.split(' ')[4]));
  async function compoundWorld(storage?: WorldOptions['storage']) {
    const fake = fakeDevice();
    const world = await World.create({ device: fake.device, maxBodies: 1000, ...(storage ? { storage } : {}) });
    world.addCompound({ parts: L_PARTS, position: [0, 1, 0] });
    world.step();
    world.destroy();
    return fake.log.join('\n');
  }
  const record = STAGED_VEC4S * 16;
  // Default: INITIAL_STAGING (1,024 manifolds) when the compound is added; fitStaging's 1.5 a body in use is below it
  assert.deepEqual(staging(await compoundWorld()), [1024 * record]);
  // 4 a slot over 1,000 slots: 4,000 from the first step
  assert.deepEqual(staging(await compoundWorld({ growth: 'adaptive', perBody: { staged: 4 } })), [1024 * record, 4000 * record]);
  // No geometry path: no staging buffer, and the World is exactly as without it
  assert.equal((await made(1000, { growth: 'adaptive', perBody: { staged: 4 } })).log, (await made(1000)).log);
  await assert.rejects(World.create({ device: fakeDevice().device, maxBodies: 8, storage: { growth: 'adaptive', perBody: { staged: 0 } } }), /storage.perBody.staged must be a positive finite number/);
});

test('storage.perBody refusals, before anything is made', async () => {
  for (const bad of [0, -1, Number.NaN, Infinity, '4' as Any]) {
    const fake = fakeDevice();
    await assert.rejects(World.create({ device: fake.device, maxBodies: 8, storage: { growth: 'adaptive', perBody: { manifolds: bad } } }), /storage.perBody.manifolds must be a positive finite number/);
    assert.equal(fake.log.length, 0, String(bad));
  }
  await assert.rejects(World.create({ device: fakeDevice().device, maxBodies: 8, storage: { growth: 'adaptive', perBody: null as Any } }), /storage.perBody must be an object/);
});
