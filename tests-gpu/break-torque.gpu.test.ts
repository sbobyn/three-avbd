// Break and yield thresholds as torques (STE-3338, 2026-12-04; JointOptions.breakTorque and yieldTorque),
// headless on Dawn. A joint's breakForce is |λ_ang|, the torque over its torque arm L = |size_a + size_b|²,
// so one number breaks a big joint at a bigger torque; breakTorque is divided by L when the joint is placed.
//
// Rig: no gravity; a cube fixed in place and a cube of the same size joined face to face, the free one
// (1 kg, a solid cube's moments, at either size) turned by a pure torque that grows 1 % a step (cleared
// and set again each step), read every step. Cubes of 0.2 m (L 0.48) and 1 m (L 12, 25 times). The mass
// is the same at both sizes on purpose: a heavy body (500 kg) on a fixed joint rings while the joint's
// penalty ramps, its carried torque swinging up to 2.1 times the applied one at either size (FINDINGS
// 2026-12-04), which breaks it early whatever the threshold's units. Bounds, stated before measuring:
// - with the same breakTorque T, each breaks at an applied torque within 3 % of T (the ramp's 1 % step
//   and the quasi-static lag), and the two within 3 % of each other;
// - control: with the same breakForce T / L_small, the small breaks near T and the big one near 25 T;
// - with the same yieldTorque Y on a fixed joint (and no break), both start to bend at an applied
//   torque within 3 % of Y.

import assert from 'node:assert/strict';
import { type JointOptions, World } from '../src/lib/index.ts';
import { gpuTest } from './device.ts';

/** The applied torque (N·m) at which a cube of side `side` held face to face by a fixed joint with `options` breaks (or first bends), ramping from `from` by 1 % a step. */
async function ramp(device: GPUDevice, side: number, options: JointOptions, from: number, steps: number, until: 'broken' | 'bent'): Promise<number> {
  const world = await World.create({ device, maxBodies: 4, gravity: [0, 0, 0] });
  try {
    const size: [number, number, number] = [side, side, side];
    const base = world.addBox({ size, position: [0, 0, 0], fixed: true })!;
    const I = side * side / 6;
    const cube = world.addBox({ size, position: [side, 0, 0], massProperties: { mass: 1, moments: [I, I, I] } })!;
    const joint = world.addJoint(base, cube, { type: 'fixed', anchorA: [side / 2, 0, 0], anchorB: [-side / 2, 0, 0], ...options });
    let torque = from;
    for (let s = 0; s < steps; s++) {
      cube.clearForces();
      cube.applyTorque([0, 0, torque]);
      world.step();
      await world.read();
      if (until === 'broken' ? joint.broken : joint.bend > 1e-4) return torque;
      torque *= 1.01;
    }
    return Infinity;
  } finally {
    world.destroy();
  }
}

const arm = (side: number): number => 3 * (2 * side) ** 2;

gpuTest('breakTorque: joints of different sizes with the same N·m threshold break at the same applied torque', async (device) => {
  const T = 2;
  const small = await ramp(device, 0.2, { breakTorque: T }, 0.3 * T, 400, 'broken');
  const big = await ramp(device, 1, { breakTorque: T }, 0.3 * T, 400, 'broken');
  console.log(`breakTorque ${T} N·m: the 0.2 m joint broke at ${small.toFixed(4)} N·m (${((100 * (small - T)) / T).toFixed(2)} %), the 1 m one at ${big.toFixed(4)} N·m (${((100 * (big - T)) / T).toFixed(2)} %)`);
  assert.ok(Math.abs(small - T) < 0.03 * T, `small ${small}`);
  assert.ok(Math.abs(big - T) < 0.03 * T, `big ${big}`);
  assert.ok(Math.abs(big - small) < 0.03 * T, `apart ${big - small}`);
  // Control: the same breakForce (|λ_ang|) breaks the big one at a torque L_big / L_small = 25 times the small one's
  const F = T / arm(0.2);
  const smallF = await ramp(device, 0.2, { breakForce: F }, 0.3 * T, 400, 'broken');
  const bigF = await ramp(device, 1, { breakForce: F }, 0.3 * T, 600, 'broken');
  console.log(`breakForce ${F.toFixed(4)}: the 0.2 m joint broke at ${smallF.toFixed(4)} N·m, the 1 m one at ${bigF.toFixed(4)} N·m (${(bigF / smallF).toFixed(2)} times; arms ${arm(1) / arm(0.2)} times)`);
  assert.ok(Math.abs(smallF - T) < 0.03 * T, `small, breakForce ${smallF}`);
  assert.ok(Math.abs(bigF / smallF - arm(1) / arm(0.2)) < 0.03 * (arm(1) / arm(0.2)), `ratio ${bigF / smallF}`);
});

gpuTest('yieldTorque: fixed joints of different sizes with the same N·m yield start to bend at the same applied torque', async (device) => {
  const Y = 2;
  const small = await ramp(device, 0.2, { yieldTorque: Y }, 0.3 * Y, 400, 'bent');
  const big = await ramp(device, 1, { yieldTorque: Y }, 0.3 * Y, 400, 'bent');
  console.log(`yieldTorque ${Y} N·m: the 0.2 m joint first bent at ${small.toFixed(4)} N·m (${((100 * (small - Y)) / Y).toFixed(2)} %), the 1 m one at ${big.toFixed(4)} N·m (${((100 * (big - Y)) / Y).toFixed(2)} %)`);
  assert.ok(Math.abs(small - Y) < 0.03 * Y, `small ${small}`);
  assert.ok(Math.abs(big - Y) < 0.03 * Y, `big ${big}`);
});
