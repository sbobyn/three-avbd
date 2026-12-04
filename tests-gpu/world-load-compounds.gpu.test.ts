// Compounds through describe and World.load on Dawn (STE-3733, 2026-12-04; docs/SCENE_SPEC.md "Version 4"): a World
// with compounds built by hand (parts by density, not stated mass properties) is described, and its JSON loaded with
// the same options steps bit for bit as the original for 480 steps. Two Worlds, since capsules and hulls never meet:
// one with hull parts (from points, and a prebuilt hull shared by two compounds and a native hull body) beside box
// parts; one with capsule, sphere and box parts and a hinge between two compounds. The spec rules and the CPU round
// trips are tests/scene-spec-compounds.test.ts.

import assert from 'node:assert/strict';
import { gpuTest } from './device.ts';
import { World, convexHull, sceneSpecToJSON, type Body } from '../src/lib/index.ts';

const DT = 1 / 120;

/** Every body: position, rotation, velocity, angular velocity (13 numbers each). */
async function state(world: World, bodies: readonly Body[]): Promise<Float64Array> {
  await world.read();
  const out = new Float64Array(bodies.length * 13);
  bodies.forEach((b, i) => out.set([...b.position, ...b.rotation, ...b.velocity, ...b.angularVelocity], 13 * i));
  return out;
}

/** Describe `world`, load the JSON with `options`, step both 480 times: the same bodies, bit for bit. */
async function loadsAlike(world: World, options: { device: GPUDevice; dt: number; iterations: number }, what: string): Promise<Float64Array> {
  const spec = world.describe({ name: what });
  const scene = await World.load(sceneSpecToJSON(spec), options);
  try {
    for (let i = 0; i < 480; i++) {
      scene.step();
      world.step();
    }
    const [a, h] = [await scene.snapshot(), await state(world, world.bodies)];
    assert.equal(a.length, h.length);
    const names = ['x', 'y', 'z', 'qx', 'qy', 'qz', 'qw', 'vx', 'vy', 'vz', 'wx', 'wy', 'wz'];
    for (let i = 0; i < a.length; i++) if (!Object.is(a[i], h[i])) assert.fail(`${what}: bodies[${Math.floor(i / 13)}] ${names[i % 13]}: loaded ${a[i]}, original ${h[i]}`);
    assert.ok(a.every(Number.isFinite), what);
    return a;
  } finally {
    scene.world.destroy();
  }
}

gpuTest('World.load: compounds described and loaded from JSON step bit for bit as the World built by hand', async (device) => {
  const options = { device, dt: DT, iterations: 10 } as const;
  const at = (a: Float64Array, i: number, k: number) => a[13 * i + k];

  // Hull parts, beside a native hull body sharing their hull (default gravity, −y)
  const hulls = await World.create({ ...options, maxBodies: 8 });
  try {
    const points = [0, 0, 0, 0.4, 0, 0, 0, 0.4, 0, 0, 0, 0.4, 0.3, 0.3, 0.2];
    const shared = convexHull(points)!;
    hulls.addBox({ size: [12, 1, 12], position: [0, -0.5, 0], fixed: true });
    hulls.addCompound({ parts: [{ shape: 'box', size: [2, 0.2, 1] }, { shape: 'hull', hull: shared, position: [0.6, 0.1, 0], rotation: [0, 0.4, 0, 1] }], position: [0, 0.2, 0], rotation: [0, 0, 0.1, 1], fixed: true });
    hulls.addCompound({ parts: [{ shape: 'hull', points, position: [-0.2, 0, 0] }, { shape: 'box', size: [0.3, 0.3, 0.3], position: [0.25, 0, 0], density: 600, friction: 0.8 }], position: [0.2, 1.5, 0.1], density: 400, angularVelocity: [0, 1, 2] });
    hulls.addCompound({ parts: [{ shape: 'hull', hull: shared }, { shape: 'hull', hull: shared, position: [0, 0.35, 0], rotation: [0.3, 0, 0, 1] }], position: [-2, 1, 0], density: 300, velocity: [1, 0, 0] });
    hulls.addHull({ shape: shared, position: [2, 1, 0.5], density: 500 });
    const a = await loadsAlike(hulls, options, 'hull parts');
    // The dropped ones came down onto the floor or the fixed compound and stayed on it
    for (const i of [2, 3, 4]) assert.ok(at(a, i, 1) > 0 && at(a, i, 1) < 1, `hull parts: bodies[${i}] at y ${at(a, i, 1)}`);
  } finally {
    hulls.destroy();
  }

  // Capsule, sphere and box parts, two compounds hinged (gravity along −z)
  const capsules = await World.create({ ...options, maxBodies: 8, gravity: [0, 0, -9.81] });
  try {
    capsules.addBox({ size: [12, 12, 1], position: [0, 0, -0.5], fixed: true });
    const post = capsules.addCompound({ parts: [{ shape: 'box', size: [0.2, 0.2, 2], position: [0, 0, 1] }, { shape: 'sphere', radius: 0.2, position: [0, 0, 2.1] }], fixed: true })!;
    const arm = capsules.addCompound({ parts: [{ shape: 'capsule', radius: 0.06, halfLength: 0.5, rotation: [0, 0, Math.SQRT1_2, Math.SQRT1_2] }, { shape: 'sphere', radius: 0.15, position: [0.6, 0, 0], density: 900 }], position: [0.7, 0, 1.8], density: 500 })!;
    capsules.addJoint(post, arm, { type: 'hinge', anchorA: [0.1, 0, 0.8], anchorB: [-0.6, 0, 0], axisA: [0, 1, 0] });
    capsules.addCompound({ parts: [{ shape: 'capsule', radius: 0.1, halfLength: 0.3 }, { shape: 'box', size: [0.5, 0.1, 0.5], position: [0, -0.4, 0], friction: 0.9 }], position: [-1.5, 0.5, 1], rotation: [0.3, 0.2, 0.1, 1], density: 700, velocity: [0, 0, -1] });
    const a = await loadsAlike(capsules, options, 'capsule parts');
    // The arm is held by the hinge near the post (anchors are in each body's centre-of-mass frame), not dropped
    assert.ok(Math.hypot(at(a, 2, 0), at(a, 2, 1)) < 1.5 && at(a, 2, 2) > 1, `capsule parts: the hinged arm at ${[0, 1, 2].map((k) => at(a, 2, k).toFixed(3))}`);
    assert.ok(at(a, 3, 2) > 0 && at(a, 3, 2) < 0.6, `capsule parts: the dropped compound rests at z ${at(a, 3, 2)}`);
  } finally {
    capsules.destroy();
  }
});
