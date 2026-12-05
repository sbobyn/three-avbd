// Tet bodies that collide (STE-3658 D5 slice 3 item 2, 2026-12-04; docs/API.md "Tet contact"), on the shared fake
// device (no GPU): which pairs `addTets({ collide })` keeps apart (every two particles sharing a tet, each once, with a
// tet that holds both; a tet's first two, x0–x1, are the solver's already as its record's info endpoints), that it
// makes the set self-colliding and removing the tets undoes that, and what it refuses. Stepping is
// tests-gpu/tet-contact.gpu.test.ts.

import assert from 'node:assert/strict';
import { test } from 'node:test';
import { latticeTets, World } from '../src/lib/index.ts';
import { tetExclusions } from '../src/lib/world.ts';
import { fakeDevice } from './helpers/fake-device.ts';

const key = (a: number, b: number) => `${Math.min(a, b)},${Math.max(a, b)}`;

test('tetExclusions: every pair sharing a tet once, but each tet\'s x0–x1, each with a tet holding both', () => {
  for (const n of [1, 3]) {
    const { tets } = latticeTets(n, n, n, 0.1);
    const slots = Array.from({ length: tets.length / 4 }, (_, e) => 1000 + e);
    const sharing = new Set<string>();
    const first = new Set<string>();
    for (let t = 0; t < tets.length; t += 4) {
      for (let i = 0; i < 4; i++) for (let j = i + 1; j < 4; j++) sharing.add(key(tets[t + i], tets[t + j]));
      first.add(key(tets[t], tets[t + 1]));
    }
    const out = tetExclusions(tets, slots);
    const seen = new Set(out.map(({ a, b }) => key(a, b)));
    assert.equal(seen.size, out.length, 'each pair once');
    for (const { a, b, slot } of out) {
      assert.ok(!first.has(key(a, b)), 'not an info pair');
      const e = slot - 1000;
      const q = Array.from(tets.subarray(4 * e, 4 * e + 4));
      assert.ok(q.includes(a) && q.includes(b) && a !== b, 'its tet holds both');
    }
    assert.equal(out.length + first.size, sharing.size, 'with the info pairs, every sharing pair');
    if (n === 3) assert.deepEqual([out.length, first.size, sharing.size], [144, 108, 252]);
  }
});

test('addTets({ collide }): the set self-colliding, 144 pairs kept apart a 3³ cube at placement; removal undoes it; refusals', async () => {
  const world = await World.create({ device: fakeDevice(9), maxBodies: 4, maxParticles: 256 });
  try {
    const { positions, tets } = latticeTets(3, 3, 3, 0.1 / 3);
    const calls: { a: number; b: number; slot: number }[][] = [];
    const exclude = world.solver.excludeParticlePairs.bind(world.solver);
    world.solver.excludeParticlePairs = (pairs) => {
      calls.push([...pairs]);
      exclude(pairs);
    };
    const a = world.addParticles({ positions, radius: 1 / 60 })!;
    const b = world.addParticles({ positions: positions.map((v, i) => (i % 3 === 0 ? v + 0.2 : v)), radius: 1 / 60 })!;
    assert.throws(() => world.addTets(a, tets, { youngs: 1e5, poisson: 0.3, collide: 1 as unknown as boolean }), /collide is a boolean/);
    assert.equal(world.isSelfColliding(a), false, 'a refused call changes nothing');
    const plain = world.addTets(b, tets, { youngs: 1e5, poisson: 0.3 });
    const body = world.addTets(a, tets, { youngs: 1e5, poisson: 0.3, collide: true });
    assert.equal(body.collide, true);
    assert.equal(plain.collide, false);
    assert.equal(world.isSelfColliding(a), true);
    assert.equal(world.isSelfColliding(b), false);
    world.step();
    assert.equal(calls.length, 1, 'one call, for the colliding body only');
    assert.equal(calls[0].length, 144);
    const slots = new Set(body.slots);
    assert.ok(calls[0].every(({ a: i, b: j, slot }) => slots.has(slot) && i < 64 + a.offset && j < 64 + a.offset), 'its own tets and particles');
    body.remove();
    assert.equal(world.isSelfColliding(a), false, 'removing the tets turns the set off');
    world.step();
  } finally {
    world.destroy();
  }
  const sleeping = await World.create({ device: fakeDevice(9), maxBodies: 4, maxParticles: 64, sleep: true });
  try {
    const { positions, tets } = latticeTets(1, 1, 1, 0.1);
    const set = sleeping.addParticles({ positions, radius: 0.05 })!;
    assert.throws(() => sleeping.addTets(set, tets, { youngs: 1e5, poisson: 0.3, collide: true }));
  } finally {
    sleeping.destroy();
  }
});
