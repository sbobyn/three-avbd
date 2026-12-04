// Hull bodies through the World scene loader (STE-3664, 2026-12-04), headless on Dawn: the hull scene of
// tests/hull-scene.ts loaded from its spec (through JSON) steps as the same scene built by hand with
// `addHull({ points, position, rotation })`. Bound: one step from the start, every body's position,
// rotation and velocities the same to 1e-6 (both are f32 on the GPU; the poses differ by at most 1.1e-16
// in doubles, tests/scene-world-hulls.test.ts); 120 steps (hulls dropped on the ground and on each other,
// one joint) are printed, not bounded.

import assert from 'node:assert/strict';
import { type Body, World } from '../src/lib/index.ts';
import { validateSceneSpec, type SceneSpec3D } from '../src/scene/spec.ts';
import { loadSceneIntoWorld } from '../src/scene/world3d.ts';
import { HULL_BODIES, HULL_POINTS, hullSceneSpec } from '../tests/hull-scene.ts';
import { gpuTest } from './device.ts';

/** Largest difference of position, rotation (sign-free), velocity and angular velocity between matched bodies. */
function diff(a: readonly Body[], b: readonly Body[]): number {
  let worst = 0;
  a.forEach((x, i) => {
    const y = b[i];
    const sign = Math.sign(x.rotation[3] * y.rotation[3] + x.rotation[0] * y.rotation[0] + x.rotation[1] * y.rotation[1] + x.rotation[2] * y.rotation[2]) || 1;
    for (let k = 0; k < 3; k++) worst = Math.max(worst, Math.abs(x.position[k] - y.position[k]), Math.abs(x.velocity[k] - y.velocity[k]), Math.abs(x.angularVelocity[k] - y.angularVelocity[k]));
    for (let k = 0; k < 4; k++) worst = Math.max(worst, Math.abs(x.rotation[k] - sign * y.rotation[k]));
  });
  return worst;
}

gpuTest('a hull scene loaded from its spec steps as the same scene built by hand with addHull', async (device) => {
  const { spec } = hullSceneSpec();
  const doc = validateSceneSpec(JSON.parse(JSON.stringify(spec))) as SceneSpec3D;
  const loaded = await World.create({ device, maxBodies: 8, requireHulls: true });
  const byHand = await World.create({ device, maxBodies: 8, requireHulls: true });
  try {
    const scene = loadSceneIntoWorld(loaded, doc);
    byHand.gravity = [0, 0, doc.gravity as number];
    const hand = HULL_BODIES.map((b, i) => {
      const s = doc.bodies[i];
      const options = { position: b.position, rotation: b.rotation, friction: s.friction, ...(b.mass ? { massProperties: { mass: s.mass, moments: s.inertia } } : { fixed: true }) };
      return b.shape < 0 ? byHand.addBox({ ...options, position: s.position, rotation: s.rotation, size: s.size })! : byHand.addHull({ ...options, points: HULL_POINTS[b.shape] })!;
    });
    const c = doc.constraints[0];
    assert.ok(c.type === 'joint' && c.a !== null);
    byHand.addJoint(hand[c.a], hand[c.b], { type: 'ball', anchorA: c.anchorA, anchorB: c.anchorB });
    assert.equal(loaded.capabilities.hullCollisions, 'native');
    loaded.step();
    byHand.step();
    await Promise.all([loaded.read(), byHand.read()]);
    const one = diff(scene.bodies, hand);
    for (let s = 1; s < 120; s++) {
      loaded.step();
      byHand.step();
    }
    await Promise.all([loaded.read(), byHand.read()]);
    const later = diff(scene.bodies, hand);
    const moved = Math.max(...scene.bodies.map((b, i) => Math.hypot(b.position[0] - doc.bodies[i].position[0], b.position[1] - doc.bodies[i].position[1], b.position[2] - doc.bodies[i].position[2])));
    console.log(`loaded hulls against addHull by hand: ${one.toExponential(2)} after one step, ${later.toExponential(2)} after 120 (bodies moved up to ${moved.toFixed(3)} m)`);
    assert.ok(one < 1e-6, `one step: ${one}`);
    assert.ok(moved > 0.1, 'the scene moves');
  } finally {
    loaded.destroy();
    byHand.destroy();
  }
});
