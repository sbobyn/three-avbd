// Faceted cylinders and cones on the GPU (STE-3288; World.addCylinder, addCone: hulls of
// ../src/avbd3d/hull.ts cylinderHull, coneHull). y is up, gravity -9.81, dt 1/60.
//
// Bounds, fixed before the first run and loose on purpose (a 16-sided prism is not a round cylinder, and
// the solver applies principal moments about the world axes, docs/API.md "Capsules"):
// - Cylinder across a 20° slope (a 16-gon rests on a face below 180°/16 = 11.25°, so 20° tips it), friction
//   0.8, 2 s: it rolls rather than slides: the distance down the slope is at least 0.4 of a smooth solid
//   cylinder rolling without slip with the larger of its two moments, and at most 1.02 of frictionless
//   sliding; |ω| r / v (along the slope) within [0.7, 1.3]; its axis stays across the slope (|axis · z| >
//   0.98) and it stays on the slope (|z| < 0.5 m).
// - Cone on its base on fixed ground, 3 s: at rest (|v| < 0.02 m/s, |ω| < 0.05 rad/s), upright (axis
//   within 0.02 rad of vertical), its centre of mass within 0.02 m of halfHeight / 2 above the ground and
//   of where it started across, and no vertex more than 0.02 m into the ground.

import assert from 'node:assert/strict';
import { World, type Body, type Quat, type Vec3 } from '../src/lib/index.ts';
import { gpuTest } from './device.ts';

type V = ArrayLike<number>;
const dot = (a: V, b: V) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const sub = (a: V, b: V) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const norm = (a: V) => Math.hypot(a[0], a[1], a[2]);

function rotate(q: V, v: V): number[] {
  const [x, y, z, w] = [q[0], q[1], q[2], q[3]];
  const t = [2 * (y * v[2] - z * v[1]), 2 * (z * v[0] - x * v[2]), 2 * (x * v[1] - y * v[0])];
  return [v[0] + w * t[0] + (y * t[2] - z * t[1]), v[1] + w * t[1] + (z * t[0] - x * t[2]), v[2] + w * t[2] + (x * t[1] - y * t[0])];
}

const steps = (world: World, n: number) => {
  for (let k = 0; k < n; k++) world.step();
};
const axisOf = (body: Body) => rotate(body.rotation, [0, 1, 0]);
/** Lowest world y of a hull body's vertices. */
const lowest = (body: Body) => {
  const s = body.hull!;
  let low = Infinity;
  for (let i = 0; i < s.vertices.length; i += 3) low = Math.min(low, rotate(body.rotation, [s.vertices[i], s.vertices[i + 1], s.vertices[i + 2]])[1] + body.position[1]);
  return low;
};
const ALONG_Z: Quat = [Math.SQRT1_2, 0, 0, Math.SQRT1_2];

gpuTest('a faceted cylinder across a 20° slope rolls down it', async (device) => {
  const world = await World.create({ device, maxBodies: 8, requireHulls: true });
  try {
    const theta = (20 * Math.PI) / 180;
    // The slope's top face has normal (sin θ, cos θ, 0): downhill is +x
    const n = [Math.sin(theta), Math.cos(theta), 0];
    const down = [Math.cos(theta), -Math.sin(theta), 0];
    world.addBox({ size: [40, 1, 6], position: [0, 0, 0], rotation: [0, 0, Math.sin(-theta / 2), Math.cos(-theta / 2)], fixed: true, friction: 0.8 });
    const r = 0.25;
    const h = 0.4;
    // Resting on a side face (its apothem r cos(π/16) from the axis), 1 cm clear
    const lift = 0.5 + r * Math.cos(Math.PI / 16) + 0.01;
    const start: Vec3 = [n[0] * lift - down[0] * 8, n[1] * lift - down[1] * 8, 0];
    const cyl = world.addCylinder({ radius: r, halfHeight: h, position: start, rotation: ALONG_Z, friction: 0.8 })!;
    assert.equal(cyl.hull!.vertices.length / 3, 32);
    const T = 2;
    steps(world, T * 60);
    await world.read();
    const m = cyl.hull!.volume;
    const slowest = Math.max(...cyl.hull!.moments);
    const rolling = (0.5 * 9.81 * Math.sin(theta) * T * T) / (1 + slowest / (m * r * r));
    const sliding = 0.5 * 9.81 * Math.sin(theta) * T * T;
    const travelled = dot(sub(cyl.position, start), down);
    const v = dot(cyl.velocity, down);
    const spin = norm(cyl.angularVelocity);
    console.log(`rolled ${travelled.toFixed(3)} m in ${T} s (smooth rolling ${rolling.toFixed(3)}, sliding ${sliding.toFixed(3)}); v ${v.toFixed(3)}, |ω| r / v ${((spin * r) / v).toFixed(3)}, axis·z ${axisOf(cyl)[2].toFixed(4)}, z ${cyl.position[2].toFixed(4)}`);
    assert.ok(travelled >= 0.4 * rolling && travelled <= 1.02 * sliding, `travelled ${travelled}`);
    assert.ok(v > 0 && (spin * r) / v >= 0.7 && (spin * r) / v <= 1.3, `rolls, not slides: ω ${cyl.angularVelocity}, v ${v}`);
    assert.ok(Math.abs(axisOf(cyl)[2]) > 0.98, 'axis stays across the slope');
    assert.ok(Math.abs(cyl.position[2]) < 0.5, 'stays on the slope');
  } finally {
    world.destroy();
  }
});

gpuTest('a faceted cone stands at rest on its base', async (device) => {
  const world = await World.create({ device, maxBodies: 8, requireHulls: true });
  try {
    world.addBox({ size: [20, 1, 20], position: [0, -0.5, 0], fixed: true });
    const r = 0.3;
    const h = 0.4;
    // The middle of its height h above the ground puts the base there; 1 cm clear
    const cone = world.addCone({ radius: r, halfHeight: h, position: [1, h + 0.01, -2] })!;
    assert.equal(cone.hull!.vertices.length / 3, 17);
    steps(world, 180);
    await world.read();
    const tilt = Math.acos(Math.min(1, axisOf(cone)[1]));
    console.log(`cone: centre of mass y ${cone.position[1].toFixed(4)} (expected ${(h / 2).toFixed(4)}), drift ${Math.hypot(cone.position[0] - 1, cone.position[2] + 2).toExponential(2)}, tilt ${tilt.toExponential(2)} rad, lowest ${lowest(cone).toFixed(4)}, |v| ${norm(cone.velocity).toExponential(2)}, |ω| ${norm(cone.angularVelocity).toExponential(2)}`);
    assert.ok(norm(cone.velocity) < 0.02, `at rest: v ${cone.velocity}`);
    assert.ok(norm(cone.angularVelocity) < 0.05, `not spinning: ω ${cone.angularVelocity}`);
    assert.ok(tilt < 0.02, `upright: tilt ${tilt}`);
    assert.ok(Math.abs(cone.position[1] - h / 2) < 0.02, `on its base: y ${cone.position[1]}`);
    assert.ok(Math.hypot(cone.position[0] - 1, cone.position[2] + 2) < 0.02, 'where it was put down');
    assert.ok(lowest(cone) > -0.02, `not into the ground: ${lowest(cone)}`);
  } finally {
    world.destroy();
  }
});
