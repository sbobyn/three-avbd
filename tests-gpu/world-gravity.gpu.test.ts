// Gravity off z through the scene spec on Dawn (STE-3733, 2026-12-04; docs/SCENE_SPEC.md "Version 4"): a World with
// the default gravity (−y) written by hand describes as a version 4 spec with a gravity vector; World.load of its
// JSON describes to the same document and steps bit for bit as the World by hand for 240 steps. The scene is y-up:
// a floor, a stack, a thrown box, a pendulum on a ball joint and a door on a hinge with a velocity motor about y.
// Spec rules, the loaders that refuse a vector off z, and other gravities are in tests/scene-spec-gravity.test.ts.

import assert from 'node:assert/strict';
import { gpuTest } from './device.ts';
import { World, sceneSpecToJSON, type Body, type Vec3 } from '../src/lib/index.ts';

/** Every body: position, rotation, velocity, angular velocity (13 numbers each). */
async function state(world: World, bodies: readonly Body[]): Promise<Float64Array> {
  await world.read();
  const out = new Float64Array(bodies.length * 13);
  bodies.forEach((b, i) => out.set([...b.position, ...b.rotation, ...b.velocity, ...b.angularVelocity], 13 * i));
  return out;
}

gpuTest('the default World (gravity −y) describes, loads, describes to the same document and steps bit for bit as by hand', async (device) => {
  const options = { device, dt: 1 / 120, iterations: 10 };
  const world = await World.create({ ...options, maxBodies: 10 }); // default gravity [0, -9.81, 0]
  const size = (s: number): Vec3 => [s, s, s];
  const floor = world.addBox({ size: [20, 1, 20], position: [0, -0.5, 0], fixed: true, friction: 0.6 })!;
  const stack = [0, 1, 2].map((k) => world.addBox({ size: size(0.5), position: [-2 + 0.03 * k, 0.25 + 0.5 * k, 0], density: 400 })!);
  const thrown = world.addSphere({ radius: 0.2, position: [-4, 1.2, 0], velocity: [5, 1, 0], density: 600 })!;
  const post = world.addBox({ size: [0.2, 3, 0.2], position: [1, 1.5, 0], fixed: true })!;
  const link = world.addBox({ size: [0.6, 0.2, 0.2], position: [1.4, 2.9, 0], density: 300 })!;
  const door = world.addBox({ size: [0.6, 0.8, 0.05], position: [1.37, 0.5, 1], density: 300 })!;
  world.addJoint(post, link, { type: 'ball', anchorA: [0.1, 1.4, 0], anchorB: [-0.3, 0, 0] });
  world.addJoint(post, door, { type: 'hinge', anchorA: [0.1, -1, 1], anchorB: [-0.27, 0, 0], axisA: [0, 1, 0], limits: [-0.6, 0.6], motor: { type: 'velocity', speed: 1, maxTorque: 3 } });
  const byHand = [floor, ...stack, thrown, post, link, door];

  const spec = world.describe({ name: 'default gravity' });
  assert.equal(spec.version, 4, 'gravity −y is a version 4 vector');
  assert.deepEqual(spec.gravity, [0, -9.81, 0]);
  const scene = await World.load(sceneSpecToJSON(spec), options);
  try {
    assert.deepEqual(scene.world.describe({ name: 'default gravity' }), spec, 'describe → load → describe');
    assert.ok(scene.world.gravity.every((g, k) => g === world.gravity[k]), `gravity ${scene.world.gravity} against ${world.gravity}`);
    for (let i = 0; i < 240; i++) {
      scene.step();
      world.step();
    }
    const [a, h] = [await scene.snapshot(), await state(world, byHand)];
    assert.equal(a.length, h.length);
    const names = ['x', 'y', 'z', 'qx', 'qy', 'qz', 'qw', 'vx', 'vy', 'vz', 'wx', 'wy', 'wz'];
    for (let i = 0; i < a.length; i++) if (!Object.is(a[i], h[i])) assert.fail(`bodies[${Math.floor(i / 13)}] ${names[i % 13]}: loaded ${a[i]}, by hand ${h[i]}`);
    // It fell along −y: the thrown sphere came down, the stack stands on the floor, the pendulum swung down
    assert.ok(a.every(Number.isFinite));
    const at = (i: number, k: number) => a[13 * i + k];
    assert.ok(at(4, 1) < 0.5, `the thrown sphere came down to y ${at(4, 1)}`);
    assert.ok(Math.abs(at(1, 1) - 0.25) < 0.02, `the stack's bottom box rests on the floor at y ${at(1, 1)}`);
    assert.ok(at(6, 1) < 2.8, `the pendulum's link swung down to y ${at(6, 1)}`);
    console.log(`default gravity −y: ${byHand.length} bodies, 2 joints, 240 steps, describe → load → describe identical and bit-identical stepping`);
  } finally {
    scene.world.destroy();
    world.destroy();
  }
});
