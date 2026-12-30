// Sliders through the public World API (STE-3339 K4), headless on Dawn, against the ticket's bounds: across error at
// most 1 mm per metre and at most 0.5° of turn under a side load ten times the body's weight. World defaults: y-up,
// gravity 9.81, dt 1/60, 10 iterations.

import assert from 'node:assert/strict';
import { World } from '../src/lib/index.ts';
import { gpuTest } from './device.ts';

const G = 9.81;
const degrees = (q: readonly number[]): number => (2 * Math.acos(Math.min(1, Math.abs(q[3]))) * 180) / Math.PI;

gpuTest('slider: a side load of 10 times its weight moves it under 1 mm per metre and turns it under 0.5°', async (device) => {
  const world = await World.create({ device, maxBodies: 4 });
  const post = world.addBox({ size: [0.2, 3, 0.2], position: [0, 2, 0], fixed: true })!;
  const cart = world.addBox({ size: [0.4, 0.4, 0.4], position: [0.5, 2, 0], density: 1000 })!;
  const joint = world.addJoint(post, cart, { type: 'slider', axisA: [0, 1, 0], anchorB: [-0.5, 0, 0], limits: [-1, 1], motor: { type: 'position', targetPosition: 0.5, maxForce: 5e4, stiffness: 2e4, damping: 1600 } });
  let across = 0, turned = 0;
  for (let s = 0; s < 240; s++) {
    // 10 g along z, held off the rail by half a metre: it turns the cart about the post as well
    const v = cart.velocity;
    cart.set({ velocity: [v[0], v[1], v[2] + 10 * G * world.dt] });
    world.step();
    await world.read();
    if (s < 10) continue;
    across = Math.max(across, Math.hypot(cart.position[0] - 0.5, cart.position[2]));
    turned = Math.max(turned, degrees(cart.rotation));
  }
  const rest = 0.5 - (64 * G) / 2e4;
  console.log(`across ${(across * 1000).toFixed(3)} mm, turned ${turned.toFixed(4)}°, slide ${joint.position.toFixed(4)} for ${rest.toFixed(4)}, motor ${joint.motorForce.toFixed(1)} N`);
  assert.ok(across < 1e-3 && turned < 0.5);
  assert.ok(Math.abs(joint.position - rest) < 1e-3 && Math.abs(joint.motorForce - 64 * G) < 5, 'the strut carries the weight at m g / k');
  world.destroy();
});

gpuTest('slider: a lift tracks a moving target, stops at its limit, and lets go when removed', async (device) => {
  const world = await World.create({ device, maxBodies: 4 });
  const post = world.addBox({ size: [0.2, 3, 0.2], position: [0, 2, 0], fixed: true })!;
  const lift = world.addBox({ size: [1, 0.1, 1], position: [1, 1, 0], density: 500 })!;
  const load = world.addBox({ size: [0.4, 0.4, 0.4], position: [1, 1.25, 0], density: 1000 })!;
  const joint = world.addJoint(post, lift, { type: 'slider', axisA: [0, 1, 0], anchorA: [1, -1, 0], limits: [0, 0.8], motor: { type: 'position', targetPosition: 0, maxForce: 2e4 } });
  let behind = 0;
  for (let s = 1; s <= 120; s++) {
    joint.setMotor({ type: 'position', targetPosition: s * 0.01, maxForce: 2e4 });
    world.step();
    await world.read();
    if (s < 75) behind = Math.max(behind, Math.abs(joint.position - s * 0.01));
  }
  console.log(`behind its target ${(behind * 1000).toFixed(2)} mm, at its limit ${joint.position.toFixed(4)}, load at ${(load.position[1] - lift.position[1]).toFixed(4)}`);
  assert.ok(behind < 5e-3 && joint.atLimit && Math.abs(joint.position - 0.8) < 2e-3);
  assert.ok(Math.abs(load.position[1] - lift.position[1] - 0.25) < 0.01, 'the load rides it');
  joint.remove();
  for (let s = 0; s < 30; s++) world.step();
  await world.read();
  assert.ok(lift.position[1] < 1.2, `falls once let go: ${lift.position[1]}`);
  world.destroy();
});

gpuTest('slider: a World with sensors, a position-motor hinge and a slider runs the same rows; save and restore keep the slide', async (device) => {
  const build = async (sensors: boolean) => {
    const world = await World.create({ device, maxBodies: 6 });
    const post = world.addBox({ size: [0.2, 3, 0.2], position: [0, 2, 0], fixed: true })!;
    const cart = world.addBox({ size: [0.4, 0.4, 0.4], position: [1, 2, 0], density: 100 })!;
    const arm = world.addBox({ size: [0.6, 0.1, 0.1], position: [1.6, 2, 0], density: 100 })!;
    const slider = world.addJoint(post, cart, { type: 'slider', axisA: [0, 1, 0], anchorA: [1, 0, 0], motor: { type: 'position', targetPosition: 0.3, maxForce: 1e4 } });
    const hinge = world.addJoint(cart, arm, { type: 'hinge', axisA: [0, 0, 1], anchorA: [0.3, 0, 0], anchorB: [-0.3, 0, 0], motor: { type: 'position', targetAngle: 0.4, maxTorque: 200 } });
    if (sensors) world.addBox({ size: [1, 1, 1], position: [0, -8, 0], fixed: true })!.setSensor(true);
    const run = async (steps: number) => {
      for (let s = 0; s < steps; s++) world.step();
      await world.read();
      return [slider.position, hinge.angle, cart.position[1], arm.position[1]];
    };
    return { world, run };
  };
  const plain = await build(false), sensed = await build(true);
  const got = [await plain.run(90), await sensed.run(90)];
  console.log(`slide and angle ${got[0].map((x) => x.toFixed(4))}, with sensors ${got[1].map((x) => x.toFixed(4))}`);
  for (const [slide, angle] of got) assert.ok(Math.abs(slide - 0.3) < 2e-3 && Math.abs(angle - 0.4) < 5e-3, `${slide} ${angle}`);
  const saved = await plain.world.save();
  const fresh = await build(false);
  await fresh.world.restore(saved);
  assert.deepEqual(await fresh.run(20), await plain.run(20));
  for (const w of [plain, sensed, fresh]) w.world.destroy();
});
