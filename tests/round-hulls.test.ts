// Faceted cylinders and cones as convex hulls (STE-3288; ../src/avbd3d/hull.ts cylinderHull, coneHull;
// World.addCylinder, addCone): the points made, mass properties against the polygon prism's and pyramid's
// closed forms, the axis frame, the segment limits and the refusals they inherit from hulls.
import assert from 'node:assert/strict';
import { test } from 'node:test';
import { coneHull, cylinderHull, MAX_CONE_SEGMENTS, MAX_CYLINDER_SEGMENTS, MAX_HULL_VERTICES, type HullShape } from '../src/avbd3d/hull.ts';
import { World, type Quat } from '../src/lib/world.ts';
import { fakeDevice } from './helpers/fake-device.ts';

const close = (a: number, b: number, eps: number, what = '') => assert.ok(Math.abs(a - b) <= eps, `${what} ${a} vs ${b}`);
const vertex = (s: HullShape, i: number) => [s.vertices[3 * i], s.vertices[3 * i + 1], s.vertices[3 * i + 2]];

/** A regular n-gon of circumradius r: area and polar second moment of area about its centre. */
function polygon(n: number, r: number) {
  const s = Math.sin((2 * Math.PI) / n);
  return { area: (n / 2) * r * r * s, polar: ((n * r ** 4) / 12) * s * (2 + Math.cos((2 * Math.PI) / n)) };
}

test('a cylinder hull: two rings of 16 points on its radius, and the prism\'s volume and moments', () => {
  const r = 0.5;
  const h = 1;
  const n = 16;
  const s = cylinderHull(r, h);
  assert.equal(s.vertices.length / 3, 2 * n, 'two rings of the default 16');
  assert.equal(s.faces.length, n + 2, 'sides and two caps');
  assert.equal(s.edges.length, 3 * n);
  assert.deepEqual(s.rotation, [0, 0, 0, 1], 'the axis frame');
  for (const c of s.center) close(c, 0, 1e-12, 'centre');
  // Every vertex on the circle, at either end, at an angle 2πk/16 (r sin θ, y, r cos θ)
  const angles = new Set<number>();
  for (let i = 0; i < s.vertices.length / 3; i++) {
    const [x, y, z] = vertex(s, i);
    close(Math.hypot(x, z), r, 1e-6, 'on the circle');
    close(Math.abs(y), h, 1e-6, 'at an end');
    const k = (Math.atan2(x, z) / (2 * Math.PI)) * n;
    close(k, Math.round(k), 1e-5, 'on a segment');
    angles.add((Math.round(k) + n) % n);
  }
  assert.equal(angles.size, n);
  const { area, polar } = polygon(n, r);
  const H = 2 * h;
  close(s.volume, area * H, 1e-12, 'volume');
  close(s.volume / (Math.PI * r * r * H), (n / (2 * Math.PI)) * Math.sin((2 * Math.PI) / n), 1e-12, 'below the round cylinder');
  close(s.moments[1], polar * H, 1e-9, 'axial moment');
  close(s.moments[0], (polar * H) / 2 + (area * H ** 3) / 12, 1e-9, 'transverse moment');
  assert.equal(s.moments[0], s.moments[2]);
  close(s.size[1], H, 1e-6, 'height');
  for (const f of s.faces) close(Math.hypot(...f.normal), 1, 1e-9, 'unit normal');
  const caps = s.faces.filter((f) => Math.abs(f.normal[1]) > 1 - 1e-9);
  assert.equal(caps.length, 2, 'caps face along the axis');
  for (const f of caps) close(f.d, h, 1e-6, 'cap plane');
});

test('a cylinder whose three moments are equal still keeps the axis frame', () => {
  // h = r √3 / 2 makes a round cylinder's moments equal, so any frame is principal: the shape keeps its own axes
  const s = cylinderHull(1, Math.sqrt(3) / 2, 12);
  assert.deepEqual(s.rotation, [0, 0, 0, 1]);
  for (let i = 0; i < s.vertices.length / 3; i++) close(Math.abs(vertex(s, i)[1]), Math.sqrt(3) / 2, 1e-6, 'ends along y');
  const { polar } = polygon(12, 1);
  close(s.moments[1], polar * Math.sqrt(3), 1e-9, 'axial moment about y');
});

test('a cone hull: a ring of 16 and an apex, the pyramid\'s volume and moments, its centre of mass a quarter up', () => {
  const r = 0.5;
  const h = 1;
  const n = 16;
  const s = coneHull(r, h);
  assert.equal(s.vertices.length / 3, n + 1);
  assert.equal(s.faces.length, n + 1, 'sides and the base');
  assert.equal(s.edges.length, 2 * n);
  assert.deepEqual(s.rotation, [0, 0, 0, 1]);
  close(s.center[0], 0, 1e-12, 'centre x');
  close(s.center[1], -h / 2, 1e-12, 'centre of mass a quarter of the height above the base');
  close(s.center[2], 0, 1e-12, 'centre z');
  let apex = 0;
  for (let i = 0; i < s.vertices.length / 3; i++) {
    const [x, y, z] = vertex(s, i);
    if (Math.abs(y - 1.5 * h) < 1e-6) { apex++; close(Math.hypot(x, z), 0, 1e-6, 'apex on the axis'); continue; }
    close(y, -h / 2, 1e-6, 'base, from the centre of mass');
    close(Math.hypot(x, z), r, 1e-6, 'on the circle');
  }
  assert.equal(apex, 1);
  const { area, polar } = polygon(n, r);
  const H = 2 * h;
  close(s.volume, (area * H) / 3, 1e-12, 'volume');
  close(s.moments[1], (polar * H) / 5, 1e-9, 'axial moment');
  close(s.moments[0], (polar * H) / 10 + (area * H ** 3) / 80, 1e-9, 'transverse moment about the centre of mass');
  assert.equal(s.moments[0], s.moments[2]);
  close(s.size[1], 3 * h, 1e-6, 'bounds symmetric about the centre of mass, as every hull\'s');
});

test('segments: 3 up to the 32-vertex hull limit (16 for a cylinder, 31 for a cone), whole numbers only', () => {
  assert.equal(MAX_CYLINDER_SEGMENTS, 16);
  assert.equal(MAX_CONE_SEGMENTS, 31);
  assert.equal(2 * MAX_CYLINDER_SEGMENTS, MAX_HULL_VERTICES);
  assert.equal(MAX_CONE_SEGMENTS + 1, MAX_HULL_VERTICES);
  assert.equal(cylinderHull(1, 1, 3).vertices.length / 3, 6);
  assert.equal(cylinderHull(1, 1, 16).vertices.length / 3, 32);
  assert.equal(coneHull(1, 1, 3).vertices.length / 3, 4);
  assert.equal(coneHull(1, 1, 31).vertices.length / 3, 32);
  for (const bad of [2, 17, 32, 0, -4, 8.5, NaN, Infinity]) assert.throws(() => cylinderHull(1, 1, bad), /cylinderHull: segments must be a whole number from 3 to 16/, String(bad));
  for (const bad of [2, 32, 8.5]) assert.throws(() => coneHull(1, 1, bad), /coneHull: segments must be a whole number from 3 to 31/, String(bad));
  for (const bad of [0, -1, NaN, Infinity, 1e39, '1' as unknown as number]) {
    assert.throws(() => cylinderHull(bad, 1), /cylinderHull: radius must be finite and positive/, String(bad));
    assert.throws(() => coneHull(1, bad), /coneHull: halfHeight must be finite and positive/, String(bad));
  }
});

test('World.addCylinder and addCone: hull bodies at the given pose, the cone at its centre of mass', async () => {
  const world = await World.create({ device: fakeDevice(9), maxBodies: 16 });
  try {
    const q: Quat = [0, 0, Math.SQRT1_2, Math.SQRT1_2]; // local y onto world -x
    const cyl = world.addCylinder({ radius: 0.3, halfHeight: 0.6, position: [1, 2, 3], rotation: q, density: 2 })!;
    assert.equal(cyl.shape, 'hull');
    assert.equal(cyl.hull!.vertices.length / 3, 32);
    for (let j = 0; j < 3; j++) close(cyl.position[j], [1, 2, 3][j], 1e-6, 'cylinder at its centre');
    for (let j = 0; j < 4; j++) close(cyl.rotation[j], q[j], 1e-7, 'with the rotation given');
    close(cyl.size[1], 1.2, 1e-6, 'size along its axis');
    const h = 0.8;
    const cone = world.addCone({ radius: 0.4, halfHeight: h, segments: 24, position: [0, 1, 0], rotation: q })!;
    assert.equal(cone.hull!.vertices.length / 3, 25);
    // The centre of mass h/2 down its axis, which q turns onto -x: so +h/2 along x
    for (let j = 0; j < 3; j++) close(cone.position[j], [h / 2, 1, 0][j], 1e-6, 'cone at its centre of mass');
    for (let j = 0; j < 4; j++) close(cone.rotation[j], q[j], 1e-7, 'with the rotation given');
    // Errors name the call; nothing is added
    assert.throws(() => world.addCylinder({ radius: 0.3, halfHeight: 0.6, segments: 17 }), /addCylinder: segments must be a whole number from 3 to 16/);
    assert.throws(() => world.addCone({ radius: -1, halfHeight: 0.6 }), /addCone: radius must be finite and positive/);
    assert.throws(() => world.addCylinder({ radius: 0.3, halfHeight: 0.6, density: -1 }), /density/);
  } finally {
    world.destroy();
  }
});

test('cylinders and cones share a World with capsules, as hulls do (STE-4440; refused until 2026-12-30)', async () => {
  const world = await World.create({ device: fakeDevice(9), maxBodies: 16 });
  try {
    assert.equal(world.hullsEnabled, true);
    assert.ok(world.addCapsule({ radius: 0.1, halfLength: 0.2 }));
    assert.ok(world.addCylinder({ radius: 0.2, halfHeight: 0.3 }));
    assert.ok(world.addCone({ radius: 0.2, halfHeight: 0.3 }));
    assert.ok(world.addCapsule({ radius: 0.1, halfLength: 0.2 }));
  } finally {
    world.destroy();
  }
  // Eight storage buffers: hulls collide as their boxes, and capsules join them
  const boxed = await World.create({ device: fakeDevice(8), maxBodies: 16 });
  try {
    assert.equal(boxed.hullsEnabled, false);
    assert.throws(() => boxed.addCylinder({ radius: 1, halfHeight: 1, rolling: true }), /rolling requires native hull/);
    assert.throws(() => boxed.addHull({ shape: cylinderHull(1, 1, 8, { rolling: true }) }), /rolling requires native hull/);
    boxed.addCapsule({ radius: 0.1, halfLength: 0.2 });
    assert.equal(boxed.addCylinder({ radius: 0.2, halfHeight: 0.3 })!.shape, 'hull');
    assert.equal(boxed.addCone({ radius: 0.2, halfHeight: 0.3 })!.shape, 'hull');
  } finally {
    boxed.destroy();
  }
});

test('rolling cylinders keep the prism mass and bound the circular tread even on an odd ring', async () => {
  const prism = cylinderHull(0.5, 0.2, 7);
  assert.deepEqual(cylinderHull(0.5, 0.2, 7, { rolling: false }), prism);
  const wheel = cylinderHull(0.5, 0.2, 7, { rolling: true });
  assert.ok(prism.size[0] < 1);
  assert.deepEqual(wheel, { ...prism, size: [1, 0.4, 1], rollingCylinder: true });
  const world = await World.create({ device: fakeDevice(9), maxBodies: 3 });
  try {
    const options = { radius: 0.5, halfHeight: 0.2, segments: 7 };
    assert.throws(() => world.addCylinder({ ...options, rolling: 1 as unknown as boolean }), /rolling must be a boolean/);
    const first = world.addCylinder({ ...options, rolling: true })!;
    assert.equal(first.index, 0);
    assert.deepEqual(first.hull, wheel);
    assert.deepEqual(world.addCylinder(options)!.hull, prism);
    const spec = world.describe();
    assert.equal(spec.version, 4);
    assert.deepEqual(spec.hulls.map(h => h.rollingCylinder), [true, undefined]);
    const copy = await World.load(JSON.stringify(spec), { device: fakeDevice(9) });
    try {
      assert.deepEqual(copy.world.describe(), spec);
    } finally {
      copy.world.destroy();
    }
    spec.hulls[0].size[2] *= 2;
    await assert.rejects(World.load(spec, { device: fakeDevice(9) }), /rollingCylinder/);
  } finally {
    world.destroy();
  }
});
