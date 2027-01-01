// STE-4471. A tread can span several triangles. Keep the endpoints on real faces
// and carry their loads over seams, including when the wheel is the lower body id.
import assert from 'node:assert/strict';
import { World, type Body, type Quat, type Vec3 } from '../src/lib/index.ts';
import { gridMesh } from '../tests/helpers/meshes.ts';
import { gpuTest } from './device.ts';

const alongZ: Quat = [Math.SQRT1_2, 0, 0, Math.SQRT1_2];
// Halfway between two octagon vertices. At y = 0.495 only the circle can reach the road.
const u = Math.SQRT1_2 * Math.cos(Math.PI / 16), v = Math.SQRT1_2 * Math.sin(Math.PI / 16);
const betweenVertices: Quat = [u, v, v, u];

gpuTest('rolling terrain clips a finite tread across diagonals, holes and outer edges', async (device) => {
  const world = await World.create({ device, maxBodies: 20, requireHulls: true, iterations: 0, gravity: [0, 0, 0] });
  try {
    const shape = { radius: 0.5, halfHeight: 0.38, segments: 8, group: 2, collidesWith: 1 };
    const wheel = (position: Vec3, rolling = true) => world.addCylinder({ ...shape, rotation: betweenVertices, position, rolling })!;
    const ordinary = wheel([-3, 0.495, 0], false);
    const mesh = world.addStaticMesh(gridMesh(16, 8, 0.5, undefined, true), { group: 1 })!;
    world.step();
    await world.read(); // A native prism and a mesh already installed the ordinary pipelines.
    const seam = wheel([0, 0.495, 0]);
    const clipped = wheel([1.25, 0.495, 1.9]);
    const past = wheel([2, 0.495, 2.4]);
    const cap = world.addCylinder({ ...shape, rolling: true, position: [3, 0.375, 0] })!;
    const hole = wheel([12, 0.495, 0]);
    const beside = wheel([14, 0.495, 0]);
    const holes = new Uint8Array(8 * 16);
    for (let row = 2; row < 6; row++) holes.fill(1, row * 16 + 6, row * 16 + 10);
    const field = world.addHeightfield({ rows: 9, columns: 17, size: [8, 4], heights: new Float32Array(9 * 17),
      holes, position: [12, 0, 0], group: 1 })!;
    world.step();
    const contacts = await world.solver.readContactList();
    const hits = (b: Body) => contacts.filter(k => k.a === b.index || k.b === b.index);
    assert.equal(hits(ordinary).length, 0);
    assert.equal(hits(past).length, 0);
    assert.equal(hits(hole).length, 0);
    assert.ok(hits(cap).length >= 3 && hits(cap).every(k => !k.rolling));
    for (const [tire, floor, ends] of [[seam, mesh, [-0.38, 0.38]], [clipped, mesh, [1.52, 2]], [beside, field, [-0.38, 0.38]]] as const) {
      const pair = hits(tire);
      assert.equal(pair.length, 2, 'no extra contact from a cell boundary');
      assert.deepEqual(pair.map(k => k.feature & 31).sort((l, r) => l - r), [1, 9]);
      const z = pair.map(k => {
        const first = k.a === tire.index;
        assert.equal(first ? k.b : k.a, floor.index);
        assert.ok(k.rolling && k.normal[1] * (first ? 1 : -1) > 0.99999);
        const q = first ? k.rA : k.rB;
        assert.ok(Math.abs(Math.hypot(q[0], q[2]) - shape.radius) < 1e-5);
        return (first ? k.rB : k.rA)[2];
      }).sort((l, r) => l - r);
      assert.ok(z.every((v, i) => Math.abs(v - ends[i]) < 1e-5), `contact ends ${z}, expected ${ends}`);
    }
  } finally {
    world.destroy();
  }
});

gpuTest('a split ridge supports both tread ends at rest and during a fast CCD crossing', async (device) => {
  const world = await World.create({ device, maxBodies: 32, requireHulls: true, dt: 1 / 240, iterations: 6,
    gravity: [0, 0, 0], ccd: true });
  try {
    const wheel = (z: number, y: number, speed = 0, rotation = betweenVertices) => world.addCylinder({
      radius: 0.5, halfHeight: 0.3, segments: 8, rotation, rolling: true, position: [0, y, z],
      velocity: [0, speed, 0], group: 2, collidesWith: 1 })!;
    // Yaw 0.2 degrees across the ridge. Both ends of the tread are still in contact.
    const s = Math.sin(Math.PI / 1800), c = Math.cos(Math.PI / 1800);
    const steered: Quat = [c * u + s * v, c * v + s * u, c * v - s * u, c * u - s * v];
    const lanes: { kind: string; angle: number; resting: Body; falling: Body }[] = [];
    for (const kind of ['mesh', 'field']) {
      for (const angle of [0, 1, 15, 35]) {
        // Neither face contains the support line at a convex crest. The ridge itself spans two cells.
        const z = 5 * lanes.length, height = (x: number) => -Math.abs(x) * Math.tan(angle * Math.PI / 180);
        const position: Vec3 = [0, 0, z];
        if (kind === 'mesh') world.addStaticMesh(gridMesh(6, 6, 0.5, height), { position, group: 1 });
        else world.addHeightfield({ rows: 7, columns: 7, size: [3, 3], position, group: 1,
          heights: Float32Array.from({ length: 49 }, (_, i) => height((i % 7 - 3) * 0.5)) });
        lanes.push({ kind, angle, resting: wheel(z - 0.5, 0.495, 0, steered), falling: wheel(z + 0.5, 0.645, -70) });
      }
    }
    world.addStaticMesh(gridMesh(6, 6, 0.5), { position: [0, 0, 40], doubleSided: true, group: 1 });
    const below = wheel(40, -0.495);
    world.step();
    await world.read();
    const list = await world.solver.readContactList();
    const check = (body: Body, sign: number, label: string) => {
      const rows = list.filter(k => k.a === body.index || k.b === body.index);
      assert.equal(rows.length, 2, label);
      assert.ok(rows.every(k => k.rolling && k.normal[1] * (k.a === body.index ? sign : -sign) > 0.9999), label);
      assert.deepEqual(rows.map(k => k.feature & 24).sort(), [0, 8], label);
      assert.ok(Math.abs(rows[0].rA[1] - rows[1].rA[1]) > 0.599, label);
    };
    check(below, -1, 'double-sided underside');
    const flat = lanes[0].falling.position[1];
    assert.ok(flat > 0.47 && flat < 0.52, `CCD height ${flat}`);
    for (const { kind, angle, resting, falling } of lanes) {
      const label = `${kind} ${angle}°`;
      check(resting, 1, label);
      check(falling, 1, label);
      assert.ok(Math.abs(falling.position[1] - flat) < 0.002, label);
    }
  } finally {
    world.destroy();
  }
});

gpuTest('a seven-sided wheel rolls down rotated mesh and heightfield seams at the no-slip rate', async (device) => {
  const hz = 240, seconds = 2;
  const world = await World.create({ device, maxBodies: 8, requireHulls: true, dt: 1 / hz, iterations: 5,
    bodyFrameInertia: true, staticFrictionFloor: true, solidHeightfields: 'columns' });
  try {
    const angle = 5 * Math.PI / 180, s = Math.sin(angle), c = Math.cos(angle), r = 0.25;
    const rotation: Quat = [0, 0, -Math.sin(angle / 2), Math.cos(angle / 2)];
    const wheel = (z: number) => world.addCylinder({ rolling: true, radius: r, halfHeight: 0.3, segments: 7,
      position: [s * (r - world.contactMargin), c * (r - world.contactMargin), z], rotation: alongZ, friction: 0.8 })!;
    const mesh = wheel(-2);
    world.addStaticMesh(gridMesh(24, 8, 0.25, undefined, true), { position: [0, 0, -2], rotation, friction: 0.8 });
    world.addHeightfield({ heights: new Float32Array(9 * 25), rows: 9, columns: 25, size: [6, 2],
      position: [0, 0, 2], rotation, friction: 0.8 });
    const field = wheel(2);
    const lanes = [mesh, field].map(body => ({ body, triangles: new Set<number>() }));
    world.ccd = true;
    for (let i = 1; i <= seconds * hz; i++) {
      world.step();
      if (i % 8 !== 0) continue;
      await world.read();
      const list = await world.solver.readContactList();
      for (const { body, triangles } of lanes) {
        const rows = list.filter(k => k.a === body.index || k.b === body.index);
        assert.equal(rows.length, 2, `step ${i}, wheel ${body.index}`);
        for (const k of rows) {
          assert.ok(k.rolling);
          triangles.add(k.feature >>> 5);
        }
      }
    }
    const h = mesh.hull!;
    const expected = seconds * 9.81 * s / (1 + h.moments[1] / (h.volume * r * r));
    for (const { body, triangles } of lanes) {
      const speed = c * body.velocity[0] - s * body.velocity[1];
      const distance = c * body.position[0] - s * body.position[1];
      console.log(`${body === mesh ? 'mesh' : 'heightfield'}: ${triangles.size} triangles, ${speed.toFixed(4)} m/s, expected ${expected.toFixed(4)}`);
      assert.ok(triangles.size >= 8);
      assert.ok(Math.abs(speed / expected - 1) < 0.04);
      assert.ok(Math.abs(distance / (0.5 * seconds * expected) - 1) < 0.04);
      assert.ok(Math.abs(speed + r * body.angularVelocity[2]) < 0.02);
      assert.ok(Math.abs(body.position[2] - (body === mesh ? -2 : 2)) < 0.01);
    }
    assert.equal((await world.solver.readCounters()).geometryTruncated, 0);
    assert.equal((await world.readContactStorage()).heldSteps, 0);
  } finally {
    world.destroy();
  }
});
