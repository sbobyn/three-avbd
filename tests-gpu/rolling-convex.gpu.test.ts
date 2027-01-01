// STE-4474. Contacts on convex faces, real edges, compound children and paired rollers.
import assert from 'node:assert/strict';
import { convexHull, cylinderHull, World, type Body, type Quat, type Vec3 } from '../src/lib/index.ts';
import { compoundHullKey } from '../src/avbd3d/gpu/compound-keys.ts';
import { SPHERE_FEATURE } from '../src/avbd3d/gpu/layout.ts';
import { rotate, vec3 } from '../src/avbd3d/ref/math.ts';
import { gridMesh } from '../tests/helpers/meshes.ts';
import { gpuTest } from './device.ts';

// Axle along z, halfway between two vertices. A 5 mm overlap is a 33 mm gap for the prism.
const u = Math.SQRT1_2 * Math.cos(Math.PI / 16), v = Math.SQRT1_2 * Math.sin(Math.PI / 16);
const rotation: Quat = [u, v, v, u];
const shape = cylinderHull(0.5, 0.3, 8, { rolling: true });
const part = { shape: 'hull' as const, hull: shape, rotation };
const crest = convexHull([-2, 2].flatMap(z => [-2, -0.6, z, -2, -0.3, z, 0, 0, z, 2, -0.3, z, 2, -0.6, z]))!;
const near = (a: number, b: number) => assert.ok(Math.abs(a - b) < 1e-5, `${a} vs ${b}`);

gpuTest('a convex crest and two round rollers clip to the finite length in either pair order', async device => {
  const world = await World.create({ device, maxBodies: 20, iterations: 0, gravity: [0, 0, 0], requireHulls: true });
  try {
    const wheel = (position: Vec3, q = rotation) => world.addHull({ shape, rotation: q, position, group: 2, collidesWith: 1 })!;
    const first = wheel([0, 0.495, -1.9]);
    const floor = world.addHull({ shape: crest, fixed: true, group: 1 })!;
    const last = wheel([0, 0.495, 1.9]);
    const past = wheel([0, 0.495, 2.31]);
    const plain = world.addCylinder({ radius: 0.5, halfHeight: 0.3, segments: 8, rotation, position: [0, 0.495, 0] })!;
    for (const x of [6, 10, 14]) world.addHull({ shape, rotation, position: [x, 0, 0], fixed: true, group: 1 });
    const parallel = wheel([6, 0.995, 0.1]);
    const crossed = wheel([10, 0.995, 0], [0, 0, -Math.SQRT1_2, Math.SQRT1_2]);
    const separated = wheel([14, 0.995, 0.61]);
    world.step();
    const list = await world.solver.readContactList();
    const hits = (b: Body) => list.filter(k => k.a === b.index || k.b === b.index);
    for (const b of [plain, past, separated]) assert.equal(hits(b).length, 0);
    for (const [wheel, ends] of [[first, [-2, -1.6]], [last, [1.6, 2]]] as const) {
      const z = hits(wheel).map(k => {
        const a = k.a === floor.index;
        assert.ok(k.rolling && k.normal[1] * (a ? -1 : 1) > 0.99999);
        // This hull's symmetric principal frame is axis aligned. Measure on the actual crest.
        return (a ? k.rA : k.rB)[2];
      }).sort((a, b) => a - b);
      assert.equal(z.length, 2);
      z.forEach((x, i) => near(x, ends[i]));
    }
    const overlap = hits(parallel);
    assert.equal(overlap.length, 2);
    const span = overlap.map(k => k.rA[1]).sort((a, b) => a - b);
    near(span[0], -0.3);
    near(span[1], 0.2);
    assert.equal(hits(crossed).length, 1);
    for (const k of [...overlap, ...hits(crossed)]) assert.ok(k.rolling && k.normal[1] > 0.99999);
  } finally { world.destroy(); }
});

gpuTest('a wheel child rolls without native hulls, across compound and terrain pipelines, then with CCD', async device => {
  const world = await World.create({ device, maxBodies: 16, iterations: 0, gravity: [0, 0, 0], dt: 1 / 240 });
  try {
    const floor = world.addCompound({ fixed: true, parts: [
      { shape: 'box', size: [1, 0.4, 1], position: [0, -1, 0] }, { shape: 'hull', hull: crest },
    ] })!;
    world.addStaticMesh(gridMesh(8, 8), { position: [8, 0, 0] });
    world.step();
    await world.read(); // geometry and emit already compiled without rolling
    const pair = world.addCompound({ parts: [-0.7, 0.7].map(z => ({ ...part, position: [0, 0, z] })), position: [0, 0.495, 0] })!;
    const mesh = world.addCompound({ parts: [part], position: [8, 0.495, 0] })!;
    world.addHeightfield({ rows: 5, columns: 5, size: [4, 4], position: [16, 0, 0], heights: new Float32Array(25) });
    const field = world.addCompound({ parts: [part], position: [16, 0.495, 0] })!;
    for (const ccd of [false, true]) {
      if (ccd) {
        world.addCapsule({ radius: 0.1, halfLength: 0.2, position: [100, 3, 0] });
        world.ccd = true;
      }
      world.step();
      const list = await world.solver.readContactList();
      const contact = list.filter(k => k.a === pair.index && k.b === floor.index);
      assert.equal(contact.length, 4);
      assert.equal(new Set(contact.map(k => k.feature)).size, 4);
      const z = contact.map(k => k.rA[2]).sort((a, b) => a - b);
      [-1, -0.4, 0.4, 1].forEach((end, i) => near(z[i], end));
      for (const tire of [mesh, field]) {
        const rows = list.filter(k => k.a === tire.index);
        assert.deepEqual(rows.map(k => k.feature & 31).sort((a, b) => a - b), [1, 9]);
      }
      for (const k of list) assert.ok(k.rolling && k.normal[1] > 0.99999 && k.pen[1] > 0 && !k.stick);
    }
  } finally { world.destroy(); }
});

gpuTest('CCD catches fast rolling treads on a thin hull, a ridge and a roller without stopping near misses', async device => {
  const world = await World.create({ device, maxBodies: 28, dt: 1 / 240, iterations: 6, gravity: [0, 0, 0], requireHulls: true, ccd: true });
  try {
    const plate = convexHull([-2, 2].flatMap(z => [-1, 1].flatMap(x => [x, 0, z, x, -0.08, z])))!;
    const wheels: Body[] = [];
    for (const hull of [plate, crest, shape]) for (const child of [false, true]) {
      const x = 6 * wheels.length;
      const floor = { position: [x, hull === shape ? -0.5 : 0, 0] as Vec3, group: 1, fixed: true };
      const pose = { position: [x, 0.645, 0] as Vec3, velocity: [0, -70, 0] as Vec3, group: 2, collidesWith: 1 };
      const turn = hull === shape ? rotation : undefined;
      if (child) {
        wheels.push(world.addCompound({ ...pose, parts: [part] })!);
        world.addCompound({ ...floor, parts: [{ shape: 'hull', hull, rotation: turn }] });
      } else {
        world.addHull({ ...floor, shape: hull, rotation: turn });
        wheels.push(world.addHull({ ...pose, shape, rotation })!);
      }
    }
    const miss = (position: Vec3, velocity: Vec3) => world.addHull({ shape, rotation, position, velocity, group: 2, collidesWith: 1 })!;
    const past = miss([0, 0.645, 2.35], [0, -70, 0]);
    const across = miss([0, 0.51, 0], [70, 0, 0]);
    const away = miss([0, 0.645, -1.4], [0, 70, 0]);
    // A spinning wheel clears the roller by 1 cm. It crosses the initial
    // tangent plane, but the two circles never intersect.
    const glance = world.addHull({ shape, rotation, position: [24 - 0.15, 0.51, 0], velocity: [70, 0, 0],
      angularVelocity: [0, 0, -140], group: 2, collidesWith: 1 })!;
    world.step();
    await world.read();
    const contacts = await world.solver.readContactList();
    for (const wheel of wheels) {
      const rows = contacts.filter(k => k.a === wheel.index || k.b === wheel.index);
      assert.equal(rows.length, 2);
      assert.ok(rows.every(k => k.rolling && k.normal[1] * (k.a === wheel.index ? 1 : -1) > 0.99999));
      assert.ok(wheel.position[1] > 0.47 && wheel.position[1] < 0.52);
    }
    for (const b of [past, across, away, glance]) assert.ok(!contacts.some(k => k.a === b.index || k.b === b.index));
    near(glance.velocity[1], 0);
    assert.ok(past.position[1] < 0.36 && across.velocity[0] > 69 && away.velocity[1] > 69);
    for (let i = 0; i < 8; i++) world.step();
    await world.read();
    for (const wheel of wheels) assert.ok(wheel.position[1] > 0.46 && wheel.position[1] < 0.54);
  } finally { world.destroy(); }
});

gpuTest('paired compound rollers transmit torque through friction alone and keep distinct ends while spinning', async device => {
  for (const friction of [1, 0]) {
    const world = await World.create({ device, maxBodies: 8, gravity: [0, 0, 0], dt: 1 / 240, iterations: 8,
      bodyFrameInertia: true, sharedFrictionPenalty: true, startAtRestHeldUp: true });
    try {
      const parts = [-0.45, 0.45].map(z => ({ ...part, position: [0, 0, z] as Vec3 }));
      const pin = (y: number) => world.addBox({ position: [0, y, 0], size: [0.01, 0.01, 0.01], fixed: true, collidesWith: 0 })!;
      // Preload the shafts by 0.1 mm past the contact margin.
      const y = 1 - world.contactMargin - 0.0001;
      const p = pin(0), q = pin(y);
      const motor = world.addCompound({ parts, density: 40, friction: 1 })!;
      const free = world.addCompound({ parts, density: 40, friction, position: [0, y, 0] })!;
      world.addJoint(p, motor, { type: 'hinge', axisA: [0, 0, 1], motor: { type: 'velocity', speed: 6, maxTorque: 50 } });
      world.addJoint(q, free, { type: 'hinge', axisA: [0, 0, 1] });
      const expected = new Set([0, 1].flatMap(i => [0, 1].map(end =>
        compoundHullKey(SPHERE_FEATURE | 0x1080 | end, i, i, false))));
      let heldGrip = false;
      for (let i = 1; i <= 300; i++) {
        if (i % 20 === 0) await world.read(); // the contact arms use the step-start rotations
        world.step();
        if (i % 20) continue;
        const rows = await world.solver.readContactList();
        assert.equal(rows.length, 4);
        assert.deepEqual(new Set(rows.map(k => k.feature)), expected);
        for (const k of rows) {
          assert.ok(k.rolling && k.a === free.index && k.b === motor.index);
          // A non-slipping contact can set stick. Its anchors must still move
          // around both rims as the shafts turn, even with manifold reuse on.
          heldGrip ||= k.stick;
          const a = rotate(vec3(), free.rotation, k.rA), b = rotate(vec3(), motor.rotation, k.rB);
          near(a[0], 0); near(a[1], -0.5);
          near(b[0], 0); near(b[1], 0.5);
        }
        if (!friction) assert.ok(rows.every(k => k.lam[1] === 0 && k.lam[2] === 0));
      }
      await world.read();
      if (friction) assert.ok(heldGrip);
      const a = motor.angularVelocity[2], b = free.angularVelocity[2];
      console.log(`roller μ=${friction}: drive ${a.toFixed(4)}, follower ${b.toFixed(4)} rad/s`);
      assert.ok(Math.abs(a - 6) < 0.02);
      assert.ok(Math.abs(b + 6 * friction) < 0.02);
    } finally { world.destroy(); }
  }
});
