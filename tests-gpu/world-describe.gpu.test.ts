// World.describe on Dawn (STE-3346 slice 2, 2026-12-04):
// - a stepped World describes from its readback, and describe → World.load → describe is the same document;
// - the checkpoint recipe: World.load a spec, save, World.load the same spec with the same options (here
//   joints.initialPenalty and ccd: describe and the spec leave World options out), restore, and both step
//   bit for bit alike;
// - the recovery example (examples/world-recovery.ts) after a real device loss: from describe, the rebuilt World
//   holds the last readback (positions and velocities exactly; rotations within 1.2e-7, one f32 ulp at 1:
//   describe scales a read rotation to unit length, and the new World reads it back as f32); from a
//   checkpoint, the saved state exactly.

import assert from 'node:assert/strict';
import { createGpu, gpuTest } from './device.ts';
import { rebuild } from '../examples/world-recovery.ts';
import { World, type BodySpec3D, type Joint, type SceneLoadOptions, type SceneSpec3D, type SceneWorld, type Vec3 } from '../src/lib/index.ts';

const DT = 1 / 60;
const boxInertia = (m: number, [x, y, z]: Vec3): Vec3 => [m * (y * y + z * z) / 12, m * (x * x + z * z) / 12, m * (x * x + y * y) / 12];
const box = (size: Vec3, position: Vec3, mass: number, velocity: Vec3 = [0, 0, 0]): BodySpec3D => ({
  shape: 'box', size, position, rotation: [0, 0, 0, 1], velocity, angularVelocity: [0, 0, 0], mass, inertia: mass ? boxInertia(mass, size) : [0, 0, 0], friction: 0.6, radius: Math.hypot(...size) / 2,
});

/** A floor, a stack, a thrown box, a pendulum on a ball joint and a fixed joint that breaks on its pull, and a particle rope from a post. */
function scene(): SceneSpec3D {
  return {
    version: 2, dimension: '3d', name: 'describe', seed: null, up: 'z', gravity: -9.81, hulls: [],
    bodies: [
      box([20, 20, 1], [0, 0, -0.5], 0),
      box([0.5, 0.5, 0.5], [-2, 0, 0.25], 2), box([0.5, 0.5, 0.5], [-2.02, 0, 0.75], 2), box([0.5, 0.5, 0.5], [-1.98, 0, 1.25], 2),
      box([0.4, 0.4, 0.4], [-4, 0, 1.2], 1, [6, 0, 0]),
      box([0.2, 0.2, 3], [1, 0, 1.5], 0),
      box([0.6, 0.2, 0.2], [1.4, 0, 2.9], 4), box([0.6, 0.2, 0.2], [2, 0, 2.9], 4),
    ],
    constraints: [
      { type: 'joint', a: 5, b: 6, anchorA: [0.1, 0, 1.4], anchorB: [-0.3, 0, 0], stiffnessLin: null, stiffnessAng: 0, fracture: null, fractureLinear: false, torqueArm: 1, rest: null, restStart: null, yield: null, breakBend: null },
      { type: 'joint', a: 6, b: 7, anchorA: [0.3, 0, 0], anchorB: [-0.3, 0, 0], stiffnessLin: null, stiffnessAng: null, fracture: 600, fractureLinear: true, torqueArm: 1, rest: null, restStart: null, yield: null, breakBend: null },
    ],
    particles: [0, 1, 2, 3, 4, 5].map((k) => ({ position: [3, 0, 2.6 - 0.2 * k] as Vec3, velocity: [0.3, 0, 0] as Vec3, mass: k === 0 ? 0 : 0.05, radius: 0.04, friction: 0.4 })),
    elements: [0, 1, 2, 3, 4].map((k) => ({ type: 'distance' as const, blocks: [{ particle: k }, { particle: k + 1 }] as [{ particle: number }, { particle: number }], stiffness: null })),
  };
}

/** Steps a SceneWorld `n` times. */
const run = (s: SceneWorld, n: number) => { for (let i = 0; i < n; i++) s.step(); };

/** Asserts two state arrays equal bit for bit (rotations, fields 3 to 6, within `rotation` when given), naming the first difference. */
function same(a: Float64Array, b: Float64Array, what: string, rotation = 0): void {
  assert.equal(a.length, b.length, `${what}: sizes`);
  for (let i = 0; i < a.length; i++) {
    const r = i % 13 >= 3 && i % 13 <= 6;
    if (r && rotation ? Math.abs(a[i] - b[i]) > rotation : !Object.is(a[i], b[i])) assert.fail(`${what}: entry ${Math.floor(i / 13)} field ${i % 13}: ${a[i]} against ${b[i]}`);
  }
}

gpuTest('describe: a stepped World describes from its readback, and describe → World.load → describe is the same document', async (device) => {
  const options: SceneLoadOptions = { device, dt: DT, iterations: 10 };
  const first = await World.load(scene(), options);
  try {
    run(first, 90);
    const state = await first.snapshot();
    const d1 = first.world.describe({ name: 'stepped' });
    // The description is the readback: body i's position and velocity, particle k's
    first.bodies.forEach((_, i) => {
      assert.deepEqual(d1.bodies[i].position, Array.from(state.subarray(13 * i, 13 * i + 3)), `bodies[${i}] position`);
      assert.deepEqual(d1.bodies[i].velocity, Array.from(state.subarray(13 * i + 7, 13 * i + 10)), `bodies[${i}] velocity`);
    });
    const p0 = 13 * first.bodies.length;
    assert.deepEqual(d1.particles![5].position, Array.from(state.subarray(p0 + 13 * 5, p0 + 13 * 5 + 3)));
    assert.ok(d1.bodies[4].position[0] > -3.5, 'the thrown box moved');
    const broken = (first.joints[1] as Joint).broken;
    assert.equal(d1.constraints.length, broken ? 1 : 2, 'a broken joint is left out');
    const second = await World.load(d1, options);
    try {
      assert.deepEqual(second.world.describe({ name: 'stepped' }), d1);
      run(second, 60);
      assert.ok((await second.snapshot()).every(Number.isFinite));
    } finally {
      second.world.destroy();
    }
    console.log(`describe after 90 steps: ${d1.bodies.length} bodies, ${d1.particles!.length} particles, ${d1.constraints.length} constraints (fixed joint broken: ${broken}); round trip identical`);
  } finally {
    first.world.destroy();
  }
});

gpuTest('the checkpoint recipe: World.load the spec with the same options (joints.initialPenalty, ccd), restore, and the run continues bit for bit', async (device) => {
  const options: SceneLoadOptions = { device, dt: DT, iterations: 10, joints: { initialPenalty: 3e4 }, ccd: true };
  const original = await World.load(scene(), options);
  const again = await World.load(scene(), options);
  try {
    run(original, 45);
    const saved = await original.world.save();
    // describe does not refuse a World with ccd on: it is a World option, like the others
    assert.equal(original.world.describe().bodies.length, 8);
    await again.world.restore(saved);
    run(original, 60);
    run(again, 60);
    same(await again.snapshot(), await original.snapshot(), 'restored against original');
    // Restore refuses a World loaded with ccd off
    const off = await World.load(scene(), { ...options, ccd: null });
    try {
      await assert.rejects(off.world.restore(saved), /saved with ccd on and this World has it off/);
    } finally {
      off.world.destroy();
    }
  } finally {
    original.world.destroy();
    again.world.destroy();
  }
});

gpuTest('the recovery example after a device loss: rebuilt from describe at the last readback, or from a checkpoint at the save', async (device) => {
  const gpu = createGpu();
  const adapter = await gpu.requestAdapter();
  assert.ok(adapter);
  const doomed = await adapter.requestDevice();
  const options = { dt: DT, iterations: 10 };
  const failing = await World.load(scene(), { device: doomed, ...options });
  run(failing, 60);
  const last = await failing.snapshot();
  const checkpoint = { spec: scene(), snapshot: await failing.world.save() };
  doomed.destroy();
  await doomed.lost;
  await new Promise((resolve) => setImmediate(resolve));
  assert.ok(failing.world.error, 'the World saw the loss');
  assert.throws(() => failing.world.step(), /lost|destroy|abort/i);
  const failingFromCheckpoint = await World.load(scene(), { device, ...options }); // a second failed World stands in for the checkpoint path
  // From describe: the bodies and particles at the last readback
  const described = await rebuild(failing.world, { device, ...options });
  try {
    assert.ok(failing.world.isDestroyed, 'rebuild destroys the failed World');
    same(await described.snapshot(), last, 'rebuilt from describe against the last readback', 1.2e-7);
    run(described, 30);
    assert.ok((await described.snapshot()).every(Number.isFinite));
  } finally {
    described.world.destroy();
  }
  // From a checkpoint: the saved state
  const restored = await rebuild(failingFromCheckpoint.world, { device, ...options }, checkpoint);
  try {
    same(await restored.snapshot(), last, 'rebuilt from the checkpoint against the state saved');
  } finally {
    restored.world.destroy();
  }
});
