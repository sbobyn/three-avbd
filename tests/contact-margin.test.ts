import assert from 'node:assert/strict';
import { test } from 'node:test';
import { World } from '../src/lib/index.ts';
import { fakeDevice } from './helpers/fake-gpu-log.ts';

test('contact margin: reject invalid scene distances before touching the device', async () => {
  const { device, log } = fakeDevice();
  for (const bad of [-0.001, -1e-50, NaN, Infinity, 1e40, '0.001', null, false]) {
    await assert.rejects(World.create({ device, maxBodies: 4, contactMargin: bad as number }),
      { name: 'RangeError', message: /World\.create: contactMargin/ });
  }
  assert.deepEqual(log, []);
});

test('contact margin: only the default follows units', async () => {
  for (const [length, margin, expected] of [[1, undefined, 0.01], [100, undefined, 1], [100, 0.2, 0.2], [1, 0, 0]] as const) {
    const { device } = fakeDevice();
    const world = await World.create({ device, maxBodies: 4, units: { length }, contactMargin: margin });
    try {
      assert.equal(world.contactMargin, expected);
      assert.equal(world.solver.params.contactMargin, expected);
    } finally {
      world.destroy();
    }
  }
});

test('contact margin: loading a scene takes the supplied solver setting, including zero', async () => {
  const { device } = fakeDevice();
  const world = await World.create({ device, maxBodies: 4, contactMargin: 0.002 });
  try {
    world.addBox({ size: [1, 1, 1] });
    const scene = await World.load(world.describe(), { device, contactMargin: 0 });
    try {
      assert.equal(scene.world.contactMargin, 0);
    } finally {
      scene.world.destroy();
    }
  } finally {
    world.destroy();
  }
});
