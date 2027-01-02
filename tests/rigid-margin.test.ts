// The cap is a dimensionless compile-time choice. There is no additional
// pass or storage binding and the standard shaders stay intact by default.
import assert from 'node:assert/strict';
import { test } from 'node:test';
import { contactsWGSL } from '../src/avbd3d/gpu/wgsl-collision.ts';
import { checkRigidMarginFraction, rigidContactsWGSL } from '../src/avbd3d/gpu/wgsl-rigid-margin.ts';
import { World } from '../src/lib/world.ts';
import { fakeDevice } from './helpers/fake-gpu-log.ts';

test('rigidMarginFraction rejects invalid f32 fractions before allocation', async () => {
  const { device, log } = fakeDevice();
  for (const bad of [null, false, '0.005', -1, 0, 1e-50, 1e-40, 1.01, NaN, Infinity]) {
    await assert.rejects(World.create({ device, maxBodies: 4, rigidMarginFraction: bad as number }),
      { name: 'RangeError', message: /World\.create: rigidMarginFraction/ });
  }
  assert.deepEqual(log, []);
  assert.equal(checkRigidMarginFraction(1, 'test'), 1);
  assert.equal(checkRigidMarginFraction(0.005, 'test'), Math.fround(0.005));
  assert.equal(rigidContactsWGSL(contactsWGSL), contactsWGSL);
  assert.throws(() => rigidContactsWGSL('', 0.005), /contact margin sites/);
  const capped = rigidContactsWGSL(contactsWGSL, 0.005, 1);
  assert.ok(capped.includes('fn rigidMargin(') && !capped.includes('fn supportPenalty('));
});

async function recorded(rigidMarginFraction?: number) {
  const { device, log } = fakeDevice(9);
  const world = await World.create({ device, maxBodies: 8, maxParticles: 2, rigidMarginFraction, particleMarginFraction: 0.01,
    ccd: true, ccdRotation: true, ccdDynamic: true, gravityWarmStart: true, ccdInertOpenRows: true });
  try {
    world.addBox({ fixed: true, size: [2, 0.02, 2] });
    world.addSphere({ radius: 0.05, position: [0, 1, 0], velocity: [0, -100, 0], restitution: 0.6, reportContacts: true });
    world.step();
    world.addCapsule({ radius: 0.1, halfLength: 0.2, position: [1, 1, 0], sensor: true });
    world.step();
    if (rigidMarginFraction !== undefined) {
      await assert.rejects(world.enableSdfCollisions(), /rigidMarginFraction needs built-in collision/);
      assert.throws(() => world.solver.setCollisionBackend({} as never), /rigidMarginFraction needs built-in collision/);
    }
    return log;
  } finally { world.destroy(); }
}

test('rigid margins compose with particles, gravity, reporting and all CCD row readers', async () => {
  const off = await recorded();
  const on = await recorded(0.005);
  const passes = (log: string[]) => log.filter(line => line.startsWith('pipe ') || line.startsWith('layout '));
  assert.deepEqual(passes(on), passes(off));
  assert.ok(!off.some(s => s.includes('fn rigidMargin(')));
  const modules = on.filter(s => s.startsWith('module '));
  for (const fragment of [
    'gap.x + rigidMargin(a, b, particlePairMargin(a, b))',
    'k.pen.x = supportPenalty(a, b, basis[0], k.rA, k.rB, gap.x, k.lam.x, k.pen.x)',
    'pen.x = supportPenalty(a, b, basis[0], rA, rB, gap.x, lam.x, pen.x)',
    'dot(l0, travel - support) + k.c0x > h',
    '!turnImpact(k.key)',
    'let margin = rigidMargin(m.ids.x, m.ids.y, params.contactMargin)',
    'contacts[c].c0x - rigidMargin(mf.ids.x, mf.ids.y, params.contactMargin)',
    'point.c0x - rigidMargin(mf.ids.x, mf.ids.y, params.contactMargin)',
    'let margin = rigidMargin(i, j, params.contactMargin)',
    'dot(n, separation) + rigidMargin(A.index, B.index, params.contactMargin)',
    'k.c0x * (1.0 - params.alpha) > rigidMargin(A.index, B.index, params.contactMargin)',
    'rigidMargin(a, b, params.open) / (1.0 - params.alpha)',
  ]) assert.ok(modules.some(s => s.includes(fragment)), fragment);
  for (const s of modules) {
    if (s.includes('rigidMargin(')) assert.equal(s.split('fn rigidMargin(').length, 2);
  }
});

test('fixed storage reports the exact contact watch allocation with and without a cap', async () => {
  for (const fraction of [undefined, 0.005]) {
    const { device, log } = fakeDevice();
    const world = await World.create({ device, maxBodies: 8, rigidMarginFraction: fraction,
      storage: { growth: 'fixed', pairs: 4096, contacts: 8192, manifolds: 4096, joints: 256, hullVec4s: 4096 } });
    try {
      const plan = world.storageInfo;
      assert.equal(plan.growth, 'fixed');
      const sizes = log.flatMap(line => {
        const match = /^buf contact (?:watch|sets|events|params) (\d+) /.exec(line);
        return match ? [Number(match[1])] : [];
      });
      assert.equal(sizes.length, 4);
      assert.equal(plan.buffers.watch, sizes.reduce((a, b) => a + b, 0));
    } finally { world.destroy(); }
  }
});
