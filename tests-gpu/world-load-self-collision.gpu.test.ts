// Self-colliding cloth through describe and World.load on Dawn (STE-3737, 2026-12-04; docs/SCENE_SPEC.md "Version 4").
// For bend 0 (hinge pairs kept apart while their interior edge holds: `excludeWhileHeld`) and bend > 0 (cross
// springs), at 3×3 and 20×20: a sheet dropped edge-on onto a table folds onto itself and a second self-colliding sheet
// lands on it crosswise. The World is described, its JSON loaded with the same options, and both step 120 times at
// 120 Hz: every body and particle bit for bit. Then, for 20×20 with bend 0, the same document without `selfCollision`
// steps differently, and so does it without `excludeWhileHeld` (both fields are load-bearing).
// The spec rules and the CPU round trips are tests/self-collision-spec.test.ts.

import assert from 'node:assert/strict';
import * as THREE from 'three/webgpu';
import { gpuTest } from './device.ts';
import { World, sceneSpecToJSON, type SceneSpec3D } from '../src/lib/index.ts';

const DT = 1 / 120;
// clashFallback: 'serial' on both Worlds: this is an exact-equality test over a scene with pending bodies, and a loaded
// scene repeats only with 'serial' (lead's ruling, 2026-12-06, STE-3768)
const options = (device: GPUDevice) => ({ device, dt: DT, iterations: 10, clashFallback: 'serial' }) as const;

/** Every body (position, rotation, velocity, angular velocity) then every particle (position, velocity), in set order. */
async function state(world: World): Promise<number[]> {
  await world.read();
  const out: number[] = [];
  for (const b of world.bodies) out.push(...b.position, ...b.rotation, ...b.velocity, ...b.angularVelocity);
  for (const s of [...world.particleSets].sort((x, y) => x.offset - y.offset)) out.push(...s.positions, ...s.velocities);
  return out;
}

async function build(device: GPUDevice, n: number, bend: number): Promise<World> {
  const world = await World.create({ ...options(device), maxBodies: 4, maxParticles: 2 * (n + 1) ** 2 });
  world.addBox({ size: [3, 0.2, 3], position: [0, -0.1, 0], fixed: true, friction: 0.5 });
  const edgeOn = new THREE.Matrix4().makeTranslation(0, 0.52, 0).multiply(new THREE.Matrix4().makeRotationX((5 * Math.PI) / 180));
  const flat = new THREE.Matrix4().makeTranslation(0, 1.1, 0).multiply(new THREE.Matrix4().makeRotationY(Math.PI / 2)).multiply(new THREE.Matrix4().makeRotationX(-Math.PI / 2));
  for (const matrix of [edgeOn, flat]) world.addCloth(new THREE.PlaneGeometry(1, 1, n, n), { matrix, density: 0.2, friction: 0.5, bend, selfCollision: true });
  return world;
}

async function run(device: GPUDevice, spec: SceneSpec3D): Promise<number[]> {
  const scene = await World.load(sceneSpecToJSON(spec), options(device));
  try {
    for (let i = 0; i < 120; i++) scene.step();
    return await state(scene.world);
  } finally {
    scene.world.destroy();
  }
}

const firstDifference = (a: number[], b: number[]) => (a.length !== b.length ? 0 : a.findIndex((x, i) => !Object.is(x, b[i])));

gpuTest('World.load: self-colliding cloth (bend 0 and > 0, 3×3 and 20×20), described and loaded from JSON, steps bit for bit as the World built by hand', async (device) => {
  for (const n of [3, 20]) for (const bend of [0, 20]) {
    const world = await build(device, n, bend);
    try {
      const spec = world.describe({ name: `self-collision ${n}×${n} bend ${bend}` });
      assert.equal(spec.version, 4);
      assert.ok(spec.particleSets!.every((s) => s.selfCollision), 'both sets self-collide');
      assert.equal(spec.particleSets!.every((s) => s.excludeWhileHeld), bend === 0, 'hinge pairs written for bend 0 only');
      for (let i = 0; i < 120; i++) world.step();
      const [loaded, original] = [await run(device, spec), await state(world)];
      const mismatch = firstDifference(loaded, original);
      assert.equal(mismatch, -1, `${n}×${n} bend ${bend}: first difference at ${mismatch}: loaded ${loaded[mismatch]}, original ${original[mismatch]}`);
      assert.ok(original.every(Number.isFinite));
      const counters = await world.solver.readCounters();
      assert.equal(counters.overflow, 0);
      console.log(`World.load self-collision ${n}×${n} bend ${bend}: ${spec.particles!.length} particles, ${spec.elements!.length} elements, ${spec.particleSets!.reduce((k, s) => k + (s.excludeWhileHeld?.length ?? 0), 0)} held pairs, 120 steps, bit-identical`);
      if (n !== 20 || bend !== 0) continue;
      // The fields are what made it: without either, the cloths step differently
      const strip = (k: 'selfCollision' | 'excludeWhileHeld') => ({ ...spec, particleSets: spec.particleSets!.map((s) => ({ ...s, [k]: undefined })) }) as SceneSpec3D;
      const noSelf = await run(device, JSON.parse(sceneSpecToJSON(strip('selfCollision'))));
      assert.notEqual(firstDifference(noSelf, original), -1, 'without selfCollision the cloths step differently');
      const noHeld = await run(device, JSON.parse(sceneSpecToJSON(strip('excludeWhileHeld'))));
      assert.notEqual(firstDifference(noHeld, original), -1, 'without excludeWhileHeld the hinge pairs collide');
    } finally {
      world.destroy();
    }
  }
});
