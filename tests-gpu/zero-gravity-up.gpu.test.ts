// Zero gravity and the aero frame on Dawn (STE-3736, 2026-12-04; docs/API.md "World.wind"): with gravity, up is
// against it, as before; with none, it is the wind's `up` (default +y), not whatever gravity pointed along before.
// - The issue's reproduction: a World made with gravity along −z and then set to zero, and one made with zero
//   gravity, each with the same flag (addCloth, aero) in the same gusty wind, step bit for bit alike for 120 steps
//   (before the fix their gusts differed: the first kept +z as up). With `wind.up` +z in both, they step alike again
//   and differently from +y, so the wind's up is what the aero frame takes.
// - Save and restore carry it: a zero-gravity World saved with `wind.up` +x and restored into one rebuilt with the
//   default reads +x back and steps bit for bit as the saved one for 60 steps.
// Worlds with gravity are untouched (the same up as before, the same shaders): every pinned test in the gate.

import assert from 'node:assert/strict';
import * as THREE from 'three/webgpu';
import { World, type Vec3 } from '../src/lib/index.ts';
import { gpuTest } from './device.ts';

/** A World with a 1.2 × 0.8 m flag (aero, its hoist's top and bottom pinned) in gusty wind, gravity as given and then `then`. */
async function flagWorld(device: GPUDevice, gravity: Vec3, then: Vec3 | null, up?: Vec3) {
  const world = await World.create({ device, maxBodies: 4, maxParticles: 512, dt: 1 / 120, iterations: 10, gravity });
  if (then) world.gravity = then;
  world.wind = { velocity: [6, 0, 1], gust: 0.4, ...(up ? { up } : {}) };
  const g = new THREE.PlaneGeometry(1.2, 0.8, 24, 16);
  const cloth = world.addCloth(g, { matrix: new THREE.Matrix4().makeTranslation(0.6, 1.6, 0), density: 0.15, stretch: 2e4, bending: 1e-4, pins: [0, 16 * 25], aero: true })!;
  return { world, cloth };
}

async function positions(world: World, steps: number, cloth: { set: { positions: Float64Array | Float32Array | number[] } }): Promise<number[]> {
  for (let s = 0; s < steps; s++) world.step();
  await world.read();
  return Array.from(cloth.set.positions);
}

const same = (a: number[], b: number[]) => a.length === b.length && a.every((x, i) => Object.is(x, b[i]));

gpuTest('zero gravity: a World set to it and one made with it feel the same gusts; the wind\'s up is the aero frame', async (device) => {
  const runs: Record<string, number[]> = {};
  for (const [name, gravity, then, up] of [
    ['set to zero from −z', [0, 0, -9.81], [0, 0, 0], undefined],
    ['made with zero', [0, 0, 0], null, undefined],
    ['set to zero from −z, wind up +z', [0, 0, -9.81], [0, 0, 0], [0, 0, 1]],
    ['made with zero, wind up +z', [0, 0, 0], null, [0, 0, 3]],
  ] as [string, Vec3, Vec3 | null, Vec3 | undefined][]) {
    const { world, cloth } = await flagWorld(device, gravity, then, up);
    try {
      assert.deepEqual(world.solver.params.up, up ? [0, 0, 1] : [0, 1, 0], `${name}: the solver's up`);
      runs[name] = await positions(world, 120, cloth);
      assert.ok(runs[name].every(Number.isFinite), name);
    } finally {
      world.destroy();
    }
  }
  assert.ok(same(runs['set to zero from −z'], runs['made with zero']), 'set to zero and made with zero step alike');
  assert.ok(same(runs['set to zero from −z, wind up +z'], runs['made with zero, wind up +z']), 'with wind up +z, alike');
  assert.ok(!same(runs['made with zero'], runs['made with zero, wind up +z']), 'the wind\'s up changes the gusts');
  // With gravity, the wind's up does nothing: up stays against gravity
  const { world, cloth } = await flagWorld(device, [0, 0, -9.81], null, [1, 0, 0]);
  const plain = await flagWorld(device, [0, 0, -9.81], null);
  try {
    assert.deepEqual(world.solver.params.up.map((v) => v + 0), [0, 0, 1]);
    assert.ok(same(await positions(world, 60, cloth), await positions(plain.world, 60, plain.cloth)), 'with gravity, wind.up changes nothing');
  } finally {
    world.destroy();
    plain.world.destroy();
  }
});

gpuTest('zero gravity: save and restore carry the wind\'s up', async (device) => {
  const build = async (up?: Vec3) => {
    const world = await World.create({ device, maxBodies: 4, dt: 1 / 120, gravity: [0, 0, 0] });
    if (up) world.wind = { up };
    world.addBox({ size: [1, 1, 1], velocity: [0.5, 0, 0], angularVelocity: [0, 1, 0] });
    return world;
  };
  const saved = await build([1, 0, 0]);
  const restored = await build();
  try {
    for (let s = 0; s < 10; s++) saved.step();
    const snapshot = World.decodeSnapshot(World.encodeSnapshot(await saved.save()));
    assert.deepEqual(restored.wind.up, [0, 1, 0]);
    await restored.restore(snapshot);
    assert.deepEqual([restored.wind.up, restored.solver.params.up], [[1, 0, 0], [1, 0, 0]]);
    // Back to gravity and to zero again: up follows gravity, then the restored wind's up
    restored.gravity = [0, -9.81, 0];
    assert.deepEqual(restored.solver.params.up.map((v) => v + 0), [0, 1, 0]);
    restored.gravity = [0, 0, 0];
    assert.deepEqual(restored.solver.params.up, [1, 0, 0]);
    for (let s = 0; s < 60; s++) {
      saved.step();
      restored.step();
    }
    await Promise.all([saved.read(), restored.read()]);
    const pose = (w: World) => [...w.bodies[0].position, ...w.bodies[0].rotation];
    assert.ok(same(pose(saved), pose(restored)), `restored steps alike: ${pose(saved)} against ${pose(restored)}`);
  } finally {
    saved.destroy();
    restored.destroy();
  }
});
