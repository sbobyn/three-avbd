// The walking character in a real World (STE-3787): it reads the scene from query snapshots and acts through impulses and its
// own capsule. What it cannot do to a scene of handles (tests/walking-character.test.ts) is here: crates that slide, a lift, a seesaw.

import assert from 'node:assert/strict';
import { CharacterController } from '../src/lib/character.ts';
import { World, type Vec3 } from '../src/lib/world.ts';
import { gpuTest } from './device.ts';

const DT = 1 / 60;
const floor = (world: World) => world.addBox({ size: [40, 1, 40], position: [0, -0.5, 0], fixed: true, friction: 0.6 });

gpuTest('it pushes a light crate along no faster than it walks, and a heavy one no more than its force does', async (device) => {
  const world = await World.create({ device, dt: DT, maxBodies: 16 });
  try {
    floor(world);
    const light = world.addBox({ size: [0.8, 0.8, 0.8], position: [1.2, 0.4, 0], friction: 0.4, density: 60 })!;
    const heavy = world.addBox({ size: [0.8, 0.8, 0.8], position: [1.2, 0.4, 4], friction: 0.6, density: 1000 })!;
    // Friction starts soft in this engine: a resting box gives before it holds. The same push as a plain force shows how far
    const same = world.addBox({ size: [0.8, 0.8, 0.8], position: [1.2, 0.4, 8], friction: 0.6, density: 1000 })!;
    const a = new CharacterController(world, { position: [0, 0.02, 0] }), b = new CharacterController(world, { position: [0, 0.02, 4] });
    assert.ok(Math.abs(light.mass - 60 * 0.512) < 1e-3, `mass ${light.mass}`);
    let fastest = 0, closest = Infinity;
    let touched = false, before = 0;
    for (let k = 0; k < 150; k++) {
      const s = await world.querySnapshot();
      for (const c of [a, b]) c.step(s, DT, { walk: [1.5, 0, 0] });
      if (!touched && b.touching.some((c) => c.body === heavy)) { touched = true; same.applyForce([b.pushForce, 0, 0]); }
      if (k === 120) before = heavy.position[0];
      fastest = Math.max(fastest, light.velocity[0]);
      if (k > 60) closest = Math.min(closest, light.position[0] - 0.4 - (a.position[0] + 0.3));
      world.step();
    }
    await world.read();
    console.log('pushing', { crate: light.position, fastest, closest, heavy: heavy.position[0], same: same.position[0], creep: heavy.position[0] - before, walker: b.position[0] });
    assert.ok(light.position[0] > 3, 'the light crate went with it');
    assert.ok(fastest < 1.7, `the crate ran ahead at ${fastest} m/s`);
    assert.ok(closest > -0.01, `it went ${-closest} m into the crate`);
    assert.ok(heavy.position[0] - same.position[0] < 0.001, 'half a tonne gives no more than to the same force');
    assert.ok(heavy.position[0] - before < 0.001 && b.position[0] < 0.53, 'and then stands, and stops it');
  } finally { world.destroy(); }
});

gpuTest('a lift and a turning deck carry it, a step of the World behind at most', async (device) => {
  const world = await World.create({ device, dt: DT, maxBodies: 8 });
  try {
    const deck = world.addBox({ size: [4, 0.4, 4], position: [0, -0.2, 0], fixed: true })!;
    const who = new CharacterController(world, { position: [1, 0.02, 0] });
    let worst = 0;
    for (let k = 0; k < 180; k++) {
      const s = await world.querySnapshot();
      who.step(s, DT);
      const p = s.poseOf(deck)!, a = 2 * Math.atan2(p.rotation[1], p.rotation[3]);
      const want: Vec3 = [p.position[0] + Math.cos(a), p.position[1] + 0.22, p.position[2] - Math.sin(a)];
      worst = Math.max(worst, Math.hypot(...who.position.map((v, i) => v - want[i])));
      if (k > 2) assert.equal(who.ground, 'ground', `step ${k}`);
      const t = (k + 1) * DT;
      deck.moveTo([1.5 * t, -0.2 + 1.2 * t, 0], [0, Math.sin(0.2 * t), 0, Math.cos(0.2 * t)]);
      world.step();
    }
    console.log('carried', { worst, at: who.position });
    assert.ok(worst < 0.02, `off its place on the deck by ${worst} m`);
  } finally { world.destroy(); }
});

gpuTest('its weight tips a seesaw, and its capsule stops a ball', async (device) => {
  const world = await World.create({ device, dt: DT, maxBodies: 16 });
  try {
    floor(world);
    const post = world.addBox({ size: [0.2, 0.6, 1], position: [0, 0.3, 0], fixed: true })!;
    const plank = world.addBox({ size: [5, 0.1, 1], position: [0, 0.7, 0], density: 100 })!;
    world.addJoint(post, plank, { type: 'hinge', axisA: [0, 0, 1], anchorA: [0, 0.4, 0], anchorB: [0, 0, 0] });
    const who = new CharacterController(world, { position: [-2, 0.78, 0] });
    const ball = world.addSphere({ radius: 0.2, position: [-2, 6, 0], density: 200 })!;
    let through = Infinity, low = Infinity;
    for (let k = 0; k < 150; k++) {
      const s = await world.querySnapshot();
      who.step(s, DT);
      if (k === 40) ball.set({ position: [who.position[0], who.position[1] + 3, 0], velocity: [0, 0, 0] });
      if (k > 42) {
        const [x, y, z] = ball.position, p = who.position;
        const up = Math.max(p[1] + 0.3, Math.min(p[1] + 1.5, y));
        through = Math.min(through, Math.hypot(x - p[0], y - up, z - p[2]) - 0.5);
      }
      low = Math.min(low, 2 * Math.asin(plank.rotation[2]));
      world.step();
    }
    console.log('seesaw', { tilt: 2 * Math.asin(plank.rotation[2]), low, walker: who.position, ground: who.ground, ball: through });
    assert.ok(2 * Math.asin(plank.rotation[2]) > 0.15, 'its end is down');
    assert.equal(who.ground, 'ground');
    assert.ok(through > -0.03, `the ball went ${-through} m into it`);
  } finally { world.destroy(); }
});
