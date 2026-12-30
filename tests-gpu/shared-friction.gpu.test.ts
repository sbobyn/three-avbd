// sharedFrictionPenalty (STE-3787, src/avbd3d/gpu/wgsl-shared-friction.ts): a sliding box keeps its line. Headless Dawn.
// Module text and what the option refuses: tests/shared-friction-variant.test.ts.
//
// Bounds, stated 2026-12-29 before this file first ran, not blind: the same rule patched into the shader had shown 0.00°
// in every cell here, and the default 5.55° at 3 m/s and 22.5°, 8.64° at 50 m/s.
//   1. With the option a box ends within 0.1° of the heading it was given, at 3 m/s (0, 22.5 and 45° to its contact's
//      axes) and at 50 m/s; without it the 22.5° and the 50 m/s boxes are over 3° off, so the measure can fail.
//   2. At 50 m/s it stops within 1% of Coulomb's v²/2μg.
//   3. Twenty boxes stacked at rest stay: none moves over 1 mm sideways in 300 steps with the option.
import assert from 'node:assert/strict';
import { World } from '../src/lib/index.ts';
import { gpuTest } from './device.ts';

const G = 9.81;
type V3 = [number, number, number];

/** Where a box given speed v at `heading` stops: metres run and degrees off its heading. */
async function slide(device: GPUDevice, v: number, heading: number, mu: number, size: V3, steps: number, sharedFrictionPenalty: boolean) {
  const world = await World.create({ device, maxBodies: 4, sleep: false, gravity: [0, -G, 0], sharedFrictionPenalty });
  try {
    world.addBox({ size: [400, 1, 400], position: [0, -0.5, 0], fixed: true, friction: mu });
    const box = world.addBox({ size, position: [0, size[1] / 2, 0], rotation: [0, Math.sin(heading / 2), 0, Math.cos(heading / 2)], velocity: [v * Math.sin(heading), 0, v * Math.cos(heading)], density: 1, friction: mu })!;
    for (let s = 1; s <= steps; s++) { world.step(); if (s % 20 === 0) await world.read(); }
    await world.read();
    const [x, , z] = box.position;
    return { run: Math.hypot(x, z), off: Math.abs(Math.atan2(x, z) - heading) * 180 / Math.PI };
  } finally { world.destroy(); }
}

gpuTest('sharedFrictionPenalty: a sliding box keeps its heading, and the default does not', async (device) => {
  const deg = Math.PI / 180, small: V3 = [0.4, 0.4, 0.4], big: V3 = [4, 2, 6];
  for (const heading of [0, 22.5, 45]) {
    const { off } = await slide(device, 3, heading * deg, 0.5, small, 160, true);
    assert.ok(off < 0.1, `3 m/s at ${heading}°: ${off.toFixed(3)}° off`);
  }
  const fast = await slide(device, 50, 0.3, 1.5, big, 420, true), coulomb = 50 ** 2 / (2 * 1.5 * G);
  assert.ok(fast.off < 0.1, `50 m/s: ${fast.off.toFixed(3)}° off`);
  assert.ok(Math.abs(fast.run / coulomb - 1) < 0.01, `50 m/s: ran ${fast.run.toFixed(2)} m, Coulomb ${coulomb.toFixed(2)}`);
  const before = [await slide(device, 3, 22.5 * deg, 0.5, small, 160, false), await slide(device, 50, 0.3, 1.5, big, 420, false)];
  console.log(`without the option: ${before.map(b => `${b.run.toFixed(3)} m, ${b.off.toFixed(2)}° off`).join('; ')}`);
  assert.ok(before.every(b => b.off > 3), 'the default curves, so the measure can fail');
});

gpuTest('sharedFrictionPenalty: a stack at rest stays', async (device) => {
  const world = await World.create({ device, maxBodies: 24, sleep: false, gravity: [0, -G, 0], sharedFrictionPenalty: true });
  try {
    world.addBox({ size: [20, 1, 20], position: [0, -0.5, 0], fixed: true });
    const boxes = Array.from({ length: 20 }, (_, i) => world.addBox({ size: [0.5, 0.5, 0.5], position: [0, 0.25 + 0.5 * i, 0] })!);
    for (let s = 1; s <= 300; s++) { world.step(); if (s % 20 === 0) await world.read(); }
    await world.read();
    const moved = Math.max(...boxes.map(b => Math.hypot(b.position[0], b.position[2])));
    assert.ok(moved < 1e-3, `moved ${(moved * 1000).toFixed(3)} mm`);
  } finally { world.destroy(); }
});
