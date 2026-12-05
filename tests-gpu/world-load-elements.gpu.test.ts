// Sensors, world joints and cloth through describe and World.load on Dawn (STE-3733's last slice, 2026-12-04;
// docs/SCENE_SPEC.md "Version 4"). A World built by hand with a sensor under the cloth, a legacy and an
// 'inertial-hard' world joint, and a flag made by addCloth (stretch with a strain limit and damping, cross springs,
// bending, aero in gusty wind, tethers, pins) is described, and its JSON loaded with the same options steps bit for bit
// as the original for 240 steps: every body and every particle. Then, mid-run (the cloth deformed), describe writes
// the bending weights of the shape it was made in, and describe → load → describe of that gives the same document.
// The spec rules and the CPU round trips are tests/scene-spec-world-elements.test.ts.

import assert from 'node:assert/strict';
import * as THREE from 'three/webgpu';
import { gpuTest } from './device.ts';
import { World, sceneSpecToJSON, type BendingElementSpec } from '../src/lib/index.ts';

const DT = 1 / 120;

/** Every body (position, rotation, velocity, angular velocity) then every particle (position, velocity), in set order. */
async function state(world: World): Promise<number[]> {
  await world.read();
  const out: number[] = [];
  for (const b of world.bodies) out.push(...b.position, ...b.rotation, ...b.velocity, ...b.angularVelocity);
  for (const s of [...world.particleSets].sort((x, y) => x.offset - y.offset)) out.push(...s.positions, ...s.velocities);
  return out;
}

gpuTest('World.load: sensors, world joints and a cloth with every element kind, described and loaded from JSON, step bit for bit as the World built by hand', async (device) => {
  const options = { device, dt: DT, iterations: 10 } as const;
  const world = await World.create({ ...options, maxBodies: 8, maxParticles: 512 });
  try {
    world.addBox({ size: [1.4, 0.2, 1], position: [0.6, 0.9, 0], fixed: true, sensor: true });
    const bob = world.addBox({ size: [0.2, 0.2, 0.2], position: [2.5, 1, 0], velocity: [0, 0, 1] })!;
    world.addWorldJoint(bob, { anchorWorld: [2.5, 2, 0], anchorBody: [0, 0.1, 0] });
    const ball = world.addSphere({ radius: 0.1, position: [3.2, 1.2, 0], velocity: [1, 0, 0] })!;
    world.addWorldJoint(ball, { anchorWorld: [3.2, 1.7, 0], policy: 'inertial-hard' });
    world.wind = { velocity: [6, 0, 1], gust: 0.4 };
    world.addCloth(new THREE.PlaneGeometry(1.2, 0.8, 18, 12), {
      matrix: new THREE.Matrix4().makeTranslation(0.6, 1.6, 0), density: 0.15, stretch: 2e4, strainLimit: 0.03, damping: 0.002,
      bend: 20, bending: 1e-4, aero: true, tethers: true, pins: [0, 12 * 19],
    });
    const spec = world.describe({ name: 'elements' });
    assert.equal(spec.version, 4);
    const scene = await World.load(sceneSpecToJSON(spec), options);
    try {
      assert.equal(scene.world.bodies[0].sensor, true);
      for (let i = 0; i < 240; i++) {
        scene.step();
        world.step();
      }
      const [a, h] = [await state(scene.world), await state(world)];
      assert.equal(a.length, h.length);
      const mismatch = a.findIndex((x, i) => !Object.is(x, h[i]));
      assert.equal(mismatch, -1, `first difference at ${mismatch}: loaded ${a[mismatch]}, original ${h[mismatch]}`);
      assert.ok(a.every(Number.isFinite));
      // It moved: the flag blew downwind and the pendulums swung, held by their world joints
      const flag = world.particleSets[0].positions;
      let x = 0;
      for (let k = 0; k < flag.length; k += 3) x += flag[k];
      x /= flag.length / 3;
      const [bp, sp] = [bob.position, ball.position];
      assert.ok(x > 0.4, `flag centroid x ${x}`);
      assert.ok(Math.hypot(bp[0] - 2.5, bp[1] - 1.9, bp[2]) < 0.15 && Math.hypot(sp[0] - 3.2, sp[1] - 1.7, sp[2]) < 0.05, `held: bob ${bp}, ball ${sp}`);
      console.log(`World.load elements: ${spec.bodies.length} bodies, ${spec.particles!.length} particles, ${spec.elements!.length} elements, 240 steps, bit-identical; flag centroid x ${x.toFixed(3)} m`);
    } finally {
      scene.world.destroy();
    }

    // Mid-run: the deformed cloth's bending elements carry the weights of the shape they were made in
    const mid = world.describe({ name: 'elements, mid-run' });
    const bends = mid.elements!.filter((e): e is BendingElementSpec => e.type === 'bending');
    const written = bends.filter((e) => e.weights).length;
    assert.ok(written > bends.length / 2, `${written} of ${bends.length} bending elements carry weights`);
    const again = await World.load(sceneSpecToJSON(mid), options);
    try {
      assert.deepEqual(again.world.describe({ name: 'elements, mid-run' }), mid);
      again.step();
      assert.ok((await state(again.world)).every(Number.isFinite));
    } finally {
      again.world.destroy();
    }
  } finally {
    world.destroy();
  }
});
