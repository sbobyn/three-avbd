// The tower of examples/any-size.html (STE-4434, 2026-12-30): 110 wooden blocks round 150 marbles. Told its size, it stands at
// 1 cm a block as it does at 1 m; not told, its marbles go through the floor, which is what the page shows. The page's own scene,
// step and options. Bounds (blocks), written after the first measurement: mean height of the top course 6.40 at 1 m and at
// 1 cm, of the marbles 1.48 and 1.48, and -0.08 at 1 cm without `units`.

import assert from 'node:assert/strict';
import { BODIES, buildTower, pace, RATE } from '../examples/any-size-scene.ts';
import { World } from '../src/lib/index.ts';
import { gpuTest } from './device.ts';

async function stand(device: GPUDevice, size: number, units: boolean): Promise<{ top: number; marbles: number; lowest: number }> {
  const world = await World.create({ device, maxBodies: BODIES, dt: 1 / (RATE * pace(size)), ...(units ? { units: { length: size } } : {}) });
  try {
    const { blocks, marbles } = buildTower(world, size);
    for (let i = 0; i < 2 * RATE; i++) world.step();
    await world.read();
    const height = (list: typeof blocks) => list.map((b) => b.position[1] / size), mean = (v: number[]) => v.reduce((a, b) => a + b, 0) / v.length;
    return { top: mean(height(blocks.slice(-10))), marbles: mean(height(marbles)), lowest: Math.min(...height([...blocks, ...marbles])) };
  } finally {
    world.destroy();
  }
}

gpuTest('the any-size page: a tower of 1 cm blocks holds its marbles as a tower of 1 m blocks does, and only with units', async (device) => {
  const metre = await stand(device, 1, false), small = await stand(device, 0.01, true), before = await stand(device, 0.01, false);
  console.log('any-size:', JSON.stringify({ metre, small, before }));
  assert.ok(Math.abs(small.top - metre.top) < 0.05, 'the top course is as high');
  assert.ok(Math.abs(small.marbles - metre.marbles) < 0.1, 'the marbles fill it as high');
  assert.ok(small.lowest > 0.2 && metre.lowest > 0.2, 'nothing is in the floor');
  assert.ok(before.marbles < metre.marbles - 1, 'the control: without units they sink');
});
