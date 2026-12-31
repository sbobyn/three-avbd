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
import { cylinderHull, World, type Body, type Quat, type Vec3 } from '../src/lib/index.ts';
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

gpuTest('rolling cylinders: only a supported tread uses the circular section, in either pair order', async (device) => {
  const world = await World.create({ device, maxBodies: 12, requireHulls: true, gravity: [0, 0, 0], staticFrictionFloor: true });
  try {
    const shape = cylinderHull(0.5, 0.2, 8, { rolling: true });
    // Halfway between vertices. The octagon misses the ground by 33 mm, the circle enters by 5 mm.
    const a = Math.PI / 16, x = Math.SQRT1_2 * Math.cos(a), y = Math.SQRT1_2 * Math.sin(a);
    const rotation: Quat = [x, y, y, x];
    const plain = world.addCylinder({ radius: 0.5, halfHeight: 0.2, segments: 8, rotation, position: [-3, 0.495, 0] })!;
    world.step();
    await world.read(); // an ordinary hull pipeline already in use
    const before = world.addHull({ shape, rotation, position: [-1.5, 0.495, 0] })!;
    const floor = world.addBox({ size: [8, 1, 6], fixed: true, position: [0, -0.5, 0] })!;
    const after = world.addHull({ shape, rotation, position: [0, 0.495, 0] })!;
    const past = world.addHull({ shape, rotation, position: [4.3, 0.495, 0] })!;
    const cap = world.addHull({ shape, position: [3, 0.195, 0] })!;
    const tilt = 0.2, z = (tilt - Math.PI / 2) / 2;
    const rim = world.addHull({ shape, rotation: [0, 0, Math.sin(z), Math.cos(z)],
      position: [1.5, 0.5 * Math.cos(tilt) + 0.2 * Math.sin(tilt) - 0.005, 0] })!;
    world.step();
    const list = await world.solver.readContactList();
    const hits = (b: Body) => list.filter(k => (k.a === floor.index && k.b === b.index) || (k.a === b.index && k.b === floor.index));
    assert.equal(hits(plain).length, 0, 'a normal cylinder stays faceted');
    assert.equal(hits(past).length, 0, 'no invisible extension past the box edge');
    assert.ok(hits(cap).length >= 3 && hits(cap).every(k => !k.rolling), 'standing on the cap still uses SAT');
    assert.equal(hits(rim).length, 1, 'only the lower end reaches the plane');
    assert.ok(hits(rim)[0].rolling);
    for (const wheel of [before, after]) {
      const pair = hits(wheel);
      assert.equal(pair.length, 2);
      assert.notEqual(pair[0].feature, pair[1].feature);
      const ends = pair.map(k => {
        assert.ok(k.rolling);
        const first = k.a === wheel.index;
        assert.ok(k.normal[1] * (first ? 1 : -1) > 0.9999);
        const arm = rotate(rotation, first ? k.rA : k.rB);
        assert.ok(Math.abs(arm[0]) < 1e-6 && Math.abs(arm[1] + 0.5) < 1e-6);
        return arm[2];
      }).sort((l, r) => l - r);
      assert.ok(Math.abs(ends[0] + 0.2) < 1e-6 && Math.abs(ends[1] - 0.2) < 1e-6);
    }
  } finally {
    world.destroy();
  }
});

gpuTest('rolling treads survive late capsule and CCD setup without changing capsule friction', async (device) => {
  const world = await World.create({ device, maxBodies: 8, requireHulls: true, dt: 1 / 240, gravity: [0, 0, 0] });
  try {
    world.addBox({ size: [10, 1, 10], fixed: true, position: [0, -0.5, 0] });
    const pose = { radius: 0.5, rotation: ALONG_Z, density: 100 };
    const y = pose.radius - world.contactMargin;
    const wheel = world.addCylinder({ ...pose, halfHeight: 0.3, position: [-2, y, 0], rolling: true })!;
    world.step();
    await world.read();
    const capsule = world.addCapsule({ ...pose, halfLength: 0.3, position: [2, y, 0] })!;
    world.ccd = true;
    world.step();
    const list = await world.solver.readContactList();
    // Both shapes use bit 29. Only the wheel receives the effective mass floor.
    for (const b of [wheel, capsule]) {
      const rows = list.filter(k => k.a === b.index);
      assert.equal(rows.length, 2);
      assert.ok(rows.every(k => k.rolling));
      assert.ok(rows.every(k => b === wheel ? k.pen[1] > 0.1 * k.pen[0] : k.pen[1] < 0.001 * k.pen[0]));
    }
  } finally {
    world.destroy();
  }
});

gpuTest('a rolling cylinder accelerates down a shallow rotated face at the no-slip rate', async (device) => {
  const hz = 240, seconds = 2;
  const world = await World.create({ device, maxBodies: 8, requireHulls: true, bodyFrameInertia: true, dt: 1 / hz, iterations: 5 });
  try {
    const theta = 5 * Math.PI / 180, r = 0.25;
    const n = [Math.sin(theta), Math.cos(theta), 0], down = [n[1], -n[0], 0];
    world.addBox({ size: [12, 1, 6], fixed: true, rotation: [0, 0, -Math.sin(theta / 2), Math.cos(theta / 2)], friction: 0.8 });
    const lift = 0.5 + r - world.contactMargin;
    const start: Vec3 = [n[0] * lift, n[1] * lift, 0];
    const cyl = world.addCylinder({ radius: r, halfHeight: 0.3, segments: 7, rolling: true, position: start, rotation: ALONG_Z, friction: 0.8 })!;
    const h = cyl.hull!;
    const acceleration = 9.81 * Math.sin(theta) / (1 + h.moments[1] / (h.volume * r * r));
    const features = new Set<number>();
    for (let i = 0; i < seconds; i++) {
      steps(world, hz);
      await world.read();
      const contacts = await world.solver.readContactList();
      assert.equal(contacts.length, 2);
      for (const k of contacts) { assert.ok(k.rolling); features.add(k.feature); }
    }
    const speed = dot(cyl.velocity, down), distance = dot(sub(cyl.position, start), down);
    const expected = seconds * acceleration;
    console.log(`5° rolling: ${speed.toFixed(4)} m/s (no slip ${expected.toFixed(4)}), ${distance.toFixed(4)} m, spin ${-r * cyl.angularVelocity[2]} m/s`);
    assert.equal(features.size, 2, 'spin does not change the endpoint keys');
    assert.ok(Math.abs(speed / expected - 1) < 0.04);
    assert.ok(Math.abs(distance / (0.5 * seconds * expected) - 1) < 0.04);
    assert.ok(Math.abs(speed + r * cyl.angularVelocity[2]) < 0.02);
    assert.ok(Math.abs(cyl.position[2]) < 0.01);
  } finally {
    world.destroy();
  }
});

gpuTest('a spinning cylinder drives a free platform back and reaches rolling speed relative to it', async (device) => {
  const world = await World.create({ device, maxBodies: 8, requireHulls: true, dt: 1 / 240, iterations: 8,
    bodyFrameInertia: true, ccd: true, staticFrictionFloor: true });
  try {
    // No horizontal external force. Give only the wheel weight so there is a normal load.
    const platform = world.addBox({ size: [8, 0.6, 4], position: [0, -0.3, 0], gravityScale: 0, density: 4, friction: 1 })!;
    const wheel = world.addCylinder({ radius: 0.5, halfHeight: 0.2, rolling: true,
      position: [0, 0.5 - world.contactMargin, 0], rotation: ALONG_Z, angularVelocity: [0, 0, -8], density: 20, friction: 1 })!;
    steps(world, 48);
    await world.read();
    const wheelP = wheel.mass * wheel.velocity[0];
    const platformP = platform.mass * platform.velocity[0];
    const slip = wheel.velocity[0] + 0.5 * wheel.angularVelocity[2] - (platform.velocity[0] - 0.3 * platform.angularVelocity[2]);
    console.log(`opposite impulses ${wheelP.toFixed(3)} and ${platformP.toFixed(3)} N s, slip ${slip.toFixed(5)} m/s`);
    assert.ok(wheel.velocity[0] > 1 && platform.velocity[0] < -0.08);
    assert.ok(Math.abs(wheelP + platformP) < 0.01 * wheelP);
    assert.ok(Math.abs(slip) < 0.01);
  } finally {
    world.destroy();
  }
});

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
