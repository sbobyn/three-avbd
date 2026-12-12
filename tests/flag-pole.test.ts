// Host timing only. The actual motion and impacts run on Dawn in tests-gpu/flag-pole.gpu.test.ts.
import assert from 'node:assert/strict';
import { test } from 'node:test';
import { buildFlagPole, PAGE_WORLD } from '../examples/flag-pole-scene.ts';
import { World } from '../src/lib/world.ts';
import { fakeDevice } from './helpers/fake-gpu-log.ts';

test('flag-pole keeps real time through a 30 fps frame and a 60 fps frame', async () => {
  const world = await World.create({ device: fakeDevice().device, ...PAGE_WORLD });
  try {
    const scene = buildFlagPole(world);
    scene.setSway(true, 0);
    scene.frame(1 / 30);
    assert.equal(world.update(1 / 30), 8);
    scene.frame(1 / 20);
    assert.equal(world.update(1 / 60), 4);
    assert.equal(world.stepCount * world.dt, 1 / 20);
    assert.equal(world.droppedTime, 0);
  } finally {
    world.destroy();
  }
});
