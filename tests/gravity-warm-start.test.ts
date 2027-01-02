// STE-4516. An opt-in pass, with no changes to the default layouts or dispatches.
import assert from 'node:assert/strict';
import { test } from 'node:test';
import { refsWGSL } from '../src/avbd3d/gpu/wgsl-collision.ts';
import { World, type WorldOptions } from '../src/lib/world.ts';
import { fakeDevice } from './helpers/fake-gpu-log.ts';

async function recorded(options: Partial<WorldOptions>) {
  const f = fakeDevice(8);
  const world = await World.create({ device: f.device, maxBodies: 4, ...options });
  try {
    world.addBox({ fixed: true, position: [0, -0.5, 0], size: [4, 1, 4] });
    world.addBox({ position: [0, 0.5, 0], size: [1, 1, 1] });
    world.step();
    return f.log;
  } finally { world.destroy(); }
}

test('gravityWarmStart is opt-in and composes with each contact-aware rest start', async () => {
  for (const options of [{}, { startAtRestMovingSupport: true, startAtRestHeldUp: true }]) {
    const original = await recorded(options);
    assert.deepEqual(await recorded({ ...options, gravityWarmStart: false }), original);
    assert.ok(original.every(l => !l.includes('gravityWarmStart')));
    assert.ok(original.includes(`module ${refsWGSL}`));
    const on = await recorded({ ...options, gravityWarmStart: true });
    assert.ok(on.some(l => l.includes('fn updateRefs') && l.includes('restingSupportBox(i)')));
    assert.equal(on.filter(l => l.startsWith('module ') && l.includes('fn gravityWarmStart')).length, 1);
    const passes = on.filter(l => l.startsWith('pipe '));
    const seed = passes.indexOf('pipe gravityWarmStart');
    assert.ok(seed >= 0);
    assert.equal(passes[seed + 1], 'pipe warmStartBodies');
  }
});

test('World.create rejects invalid gravityWarmStart values', async () => {
  for (const bad of [1, 'true', null]) await assert.rejects(recorded({ gravityWarmStart: bad as never }), /gravityWarmStart must be boolean/);
});
