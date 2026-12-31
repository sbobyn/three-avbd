// STE-4407. Exercise the public force path, including the first step after a quiet second.
import assert from 'node:assert/strict';
import { World } from '../src/lib/index.ts';
import { gpuTest } from './device.ts';

const G = 9.81, MU = 0.6, DT = 1 / 60;

async function push(device: GPUDevice, force: number, staticFrictionFloor: boolean) {
  const world = await World.create({ device, maxBodies: 4, staticFrictionFloor });
  try {
    world.addBox({ fixed: true, size: [100, 1, 100], position: [0, -0.5, 0], friction: MU });
    const box = world.addBox({ size: [0.8, 0.8, 0.8], position: [0, 0.4, 0], density: 1000, friction: MU })!;
    for (let i = 0; i < 60; i++) world.step();
    await world.read();
    const start = box.position[0], mm: number[] = [];
    box.applyForce([force, 0, 0]); // persistent
    for (let i = 1; i <= 180; i++) {
      world.step();
      if (i > 10 && i % 30) continue;
      await world.read();
      mm.push(1000 * (box.position[0] - start));
    }
    const stats = await world.readContactStorage();
    assert.equal(stats.heldSteps, 0);
    assert.equal(stats.overflowSteps, 0);
    assert.equal(world.error, null);
    console.log(`static push ${force} N, floor ${staticFrictionFloor}, mm at 1/10/60/180: ${[mm[0], mm[9], mm[11], mm.at(-1)].map(x => x!.toFixed(4)).join(' / ')}`);
    return { mm, mass: box.mass };
  } finally { world.destroy(); }
}

gpuTest('staticFrictionFloor: a resting box holds a sub-limit push from the first step and slides above the limit', async device => {
  for (const force of [500, 1500]) {
    const before = await push(device, force, false);
    assert.ok(before.mm[9] > 10, 'the default reproduces the initial centimetre of slip');
  }
  for (const force of [500, 1500, 2900]) {
    const { mm } = await push(device, force, true);
    assert.ok(mm.every(x => Math.abs(x) < 0.25), `${force} N, slip in mm: ${mm}`);
  }
  const { mm, mass } = await push(device, 3500, true);
  const expected = (3500 / mass - MU * G) * DT ** 2 * 180 * 181 / 2;
  assert.ok(Math.abs(mm.at(-1)! / 1000 - expected) < 0.02 * expected, `above limit: ${mm.at(-1)} mm, expected ${expected} m`);
});
