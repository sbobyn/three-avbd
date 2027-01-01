// STE-4492. The reference uses both projection limits on every triangle edge
// pair. Check time and contact geometry, not just survival behind a wall.
import assert from 'node:assert/strict';
import { type Body, type CompoundPart, convexHull, cylinderHull, type HullShape, type Vec3, World } from '../src/lib/index.ts';
import { dot, sub3, transform, vec3 } from '../src/avbd3d/ref/math.ts';
import { refBody, refPolySweep } from '../tests/helpers/query-reference.ts';
import { randomRotation, rng } from '../tests/helpers/query-worlds.ts';
import { gpuTest } from './device.ts';

const slab = (x: number, y: number, z: number) =>
  convexHull([-x, x].flatMap(a => [-y, y].flatMap(b => [a, b, -z, a, b, z])))!;

function reference(body: Body, hull: HullShape) {
  return refBody({ shape: 'hull', id: body.index, position: body.position, rotation: body.rotation, size: hull.size, group: 1, hull });
}

gpuTest('convex CCD matches swept projections of irregular hulls, including edges and oblique misses', async device => {
  const n = 128, random = rng(4492);
  const world = await World.create({ device, maxBodies: 2 * n, iterations: 0, gravity: [0, 0, 0], ccd: true, ccdDynamic: true, requireHulls: true });
  try {
    const shapes = [slab(0.29, 0.08, 0.14), convexHull([0, 0.3, 0, -0.2, -0.18, 0.16, 0.29, -0.18, 0.1, -0.12, -0.11, -0.18])!,
      convexHull(Array.from({ length: 30 }, () => 0.5 * random() - 0.25))!];
    const tests = [];
    for (let i = 0; i < n; i++) {
      // Apart at both ends. Independent pairs, separated by 4 m.
      const x = (i % 16 - 8) * 4, z = (Math.floor(i / 16) - 4) * 4;
      const u = shapes[i % 3], v = shapes[Math.floor(i / 3) % 3];
      const moving = i % 2 === 0;
      const b = world.addHull({ shape: u, rotation: randomRotation(random), position: [x - 0.84, random() - 0.5, z],
        velocity: [moving ? 52 : 100, random() * 35 - 17.5, random() * 30 - 15] })!;
      const a = world.addHull({ shape: v, rotation: randomRotation(random), position: [moving ? x + 0.6 : x, 0, z],
        fixed: !moving, velocity: [moving ? -48 : 0, 0, 0] })!;
      const travel = sub3(vec3(), a.velocity, b.velocity).map(d => d / 60);
      const A = reference(a, v), B = reference(b, u);
      tests.push({ A, B, travel, t: refPolySweep(A, B, [travel[0], travel[1], travel[2]]) });
    }
    world.step();
    const list = await world.solver.readContactList();
    let faces = 0, edges = 0, misses = 0, worst = 0;
    for (const { A, B, travel, t } of tests) {
      const rows = list.filter(c => c.a === A.id);
      assert.equal(rows.length > 0, t !== null, `pair ${A.id}, t=${t}, got ${rows.length} rows`);
      if (t === null) { misses++; continue; }
      if ((rows[0].feature >>> 24) === 2) edges++; else faces++;
      for (const k of rows) {
        assert.equal(k.b, B.id);
        const a = transform(vec3(), A.position, A.rotation, k.rA);
        const b = transform(vec3(), B.position, B.rotation, k.rB);
        const separation = sub3(vec3(), a, b);
        assert.ok(dot(k.normal, travel) < 0, 'approaching along the reported normal');
        // At the predicted impact, both surface points must coincide.
        const error = Math.hypot(...separation.map((x, i) => x + travel[i] * t));
        worst = Math.max(worst, error);
        assert.ok(error < 5e-5, `pair ${A.id}, t=${t}, distance at impact ${error}`);
      }
    }
    assert.ok(edges && faces && misses);
    console.log(`convex CCD: ${faces} faces, ${edges} edges, ${misses} misses, worst witness distance ${worst} m`);
    assert.equal((await world.readContactStorage()).overflowSteps, 0);
  } finally { world.destroy(); }
});

const cube = slab(0.075, 0.075, 0.075);

gpuTest('a tilted face lands one edge at a time and its trailing edge can miss the platform', async device => {
  const world = await World.create({ device, maxBodies: 32, gravity: [0, 0, 0], iterations: 0, ccd: { minSpeed: 2 }, requireHulls: true });
  try {
    const shape = slab(0.05, 0.05, 0.05), floor = slab(0.25, 0.05, 0.25);
    const angle = 0.06, c = Math.cos(angle), s = Math.sin(angle);
    // Transform the two bottom edges. Each travels at 3 m/s horizontally
    // until it reaches y = 0. The right edge lands at x = 84.8 mm.
    const landing = [-0.05, 0.05].map(x => x * c + 0.05 * s + (0.082 + x * s - 0.05 * c) * 3 / 3.3);
    const cases: { base: Body; edge: number }[] = [];
    for (const child of [false, true]) for (const fixedHull of [false, true]) for (const first of [false, true]) for (const edge of [0.25, 0.082]) {
      const z = 1.4 * cases.length;
      const fixed = { position: [edge - 0.25, -0.05, z] as Vec3, fixed: true };
      const platform = () => fixedHull ? world.addHull({ ...fixed, shape: floor })! : world.addBox({ ...fixed, size: [0.5, 0.1, 0.5] })!;
      const base = first ? platform() : null;
      const pose = { position: [0, 0.082, z] as Vec3, rotation: [0, 0, Math.sin(angle / 2), Math.cos(angle / 2)] as [number, number, number, number],
        velocity: [3, -3.3, 0] as Vec3 };
      if (child) world.addCompound({ ...pose, parts: [{ shape: 'hull', hull: shape }] });
      else world.addHull({ ...pose, shape });
      cases.push({ base: base ?? platform(), edge });
    }
    world.step();
    const rows = await world.solver.readContactList();
    for (const { base, edge } of cases) {
      const expected = landing.filter(x => x <= edge).flatMap(x => [x, x]);
      const points = rows.filter(k => k.a === base.index || k.b === base.index)
        .map(k => transform(vec3(), base.position, base.rotation, k.a === base.index ? k.rA : k.rB)[0]).sort((a, b) => a - b);
      assert.equal(points.length, expected.length, `platform ${base.index}`);
      points.forEach((x, i) => assert.ok(x <= edge && Math.abs(x - expected[i]) < 1e-5, `landing at ${x}, expected ${expected[i]}`));
    }
  } finally { world.destroy(); }
});

gpuTest('a glancing hull keeps its sideways travel before contact, including a late hit', async device => {
  const world = await World.create({ device, maxBodies: 48, iterations: 10, gravity: [0, 0, 0], ccd: true, requireHulls: true });
  try {
    const wall = slab(0.01, 0.36, 0.36);
    const cases: { body: Body; start: number; friction: number }[] = [];
    for (const child of [false, true]) for (const start of [0.6, 1.66]) for (const friction of [0, 0.045, 0.6]) for (const density of [1, 1000]) {
      const y = cases.length * 2;
      const pose = { position: [-start, y, 0] as Vec3, velocity: [100, 0, 12] as Vec3, friction, density };
      const body = child ? world.addCompound({ ...pose, parts: [{ shape: 'hull', hull: cube }] })! : world.addHull({ ...pose, shape: cube })!;
      world.addHull({ shape: wall, fixed: true, position: [0, y, 0], friction });
      cases.push({ body, start, friction });
    }
    world.step();
    await world.read();
    for (const { body, start, friction } of cases) {
      assert.ok(Math.abs(body.position[0] + 0.075) < 0.001);
      // A sliding patch can shed at most mu times the normal displacement
      // correction. A sticking patch still has the free flight to the plate.
      const free = 12 * (start - 0.075 - 0.01) / 100;
      const correction = 100 / 60 - (start - 0.075);
      const z = body.position[2];
      if (friction === 0) assert.ok(Math.abs(z - 12 / 60) < 1e-5);
      else assert.ok(z >= free && z < 12 / 60 - 1e-4, `body ${body.index} travelled ${z} m, free flight ${free} m`);
      const target = Math.max(free, 12 / 60 - friction * correction);
      assert.ok(Math.abs(z - target) < 0.0003, `body ${body.index} travelled ${z} m, expected ${target} m`);
    }
  } finally { world.destroy(); }
});

gpuTest('convex CCD stops light and dense bodies at a thin plate, in either order, including mixed box/hull impacts', async device => {
  const world = await World.create({ device, maxBodies: 64, iterations: 10, ccd: true, requireHulls: true });
  try {
    const plate = slab(0.01, 0.135, 0.135);
    const cases: Body[] = [];
    for (const mode of ['hulls', 'child', 'box', 'box wall']) for (const first of [true, false]) for (const density of [1, 1000]) {
      // Cross six or more grid cells. Both endpoints lie outside the wall.
      const y = (cases.length - 8) * 3;
      const f = { position: [0, y, 0] as Vec3, fixed: true, friction: 0 };
      const wall = () => mode === 'box wall' ? world.addBox({ size: [0.02, 0.27, 0.27], ...f }) : world.addHull({ shape: plate, ...f });
      const pose = { position: [-5 / 3, y, 0] as Vec3, velocity: [200, 0, 0] as Vec3, density, friction: 0 };
      if (!first) wall();
      cases.push(mode === 'box' ? world.addBox({ ...pose, size: [0.15, 0.15, 0.15] })!
        : mode === 'child' ? world.addCompound({ ...pose, parts: [{ shape: 'hull', hull: cube }] })!
        : world.addHull({ ...pose, shape: cube })!);
      if (first) wall();
    }
    for (let i = 0; i < 6; i++) {
      world.step();
      await world.read();
      if (!i) assert.equal((await world.solver.readContactList()).length, 4 * cases.length);
      if (i === 2) {
        const resting = await world.solver.readContactList();
        assert.equal(resting.length, 4 * cases.length);
        assert.ok(resting.every(k => !k.rolling), 'resting hull patches released their impact arms');
      }
      for (const body of cases) {
        assert.ok(Math.abs(body.position[0] + 0.075) < 0.001, `step ${i}, body ${body.index}, x=${body.position[0]}`);
        assert.ok(Math.hypot(...body.angularVelocity) < 0.1, `spun at ${body.angularVelocity}`);
        if (i > 1) assert.ok(Math.abs(body.velocity[0]) < 0.01, `rebound ${body.velocity[0]}`);
      }
    }
    const stats = await world.readContactStorage();
    assert.equal(stats.overflowSteps, 0);
    assert.equal(stats.heldSteps, 0);
  } finally { world.destroy(); }
});

gpuTest('convex CCD shares the impact across offset children and unequal masses without drift or a second-step rebound', async device => {
  const world = await World.create({ device, maxBodies: 64, iterations: 10, gravity: [0, 0, 0], ccd: true, ccdDynamic: true, requireHulls: true });
  try {
    const cases: { a: Body; b: Body; children: number; ratio: number }[] = [];
    for (const children of [0, 1, 2]) for (const density of [1, 1000]) for (const ratio of [1, 0.1, 10, 100]) {
      const i = cases.length;
      const [a, b] = [-1, 1].map(sign => {
        const pose = { position: [0.6 * sign, 2 * (i % 6 - 3), 2 * (Math.floor(i / 6) - 2)] as Vec3,
          velocity: [-50 * sign, 0, 0] as Vec3, density: sign < 0 ? density : ratio * density, friction: 0 };
        return children === 0 ? world.addHull({ ...pose, shape: cube })! : world.addCompound({ ...pose,
          parts: (children === 1 ? [0] : [-0.12, 0.12]).map(z => ({ shape: 'hull', hull: cube, position: [0, 0, z] as Vec3 })),
        })!;
      });
      cases.push({ a, b, children, ratio });
    }
    for (let step = 0; step < 6; step++) {
      world.step();
      await world.read();
      const contacts = step === 0 || step === 2 ? await world.solver.readContactList() : [];
      if (step === 2) {
        assert.ok(contacts.length >= cases.length);
        assert.ok(contacts.every(k => !k.rolling), 'moving hulls recovered ordinary contact arms');
      }
      for (const { a, b, children, ratio } of cases) {
        if (!step) {
          const hits = contacts.filter(k => k.a === b.index && k.b === a.index);
          assert.equal(hits.length, children === 2 ? 8 : 4);
          assert.equal(new Set(hits.map(k => k.feature)).size, hits.length, 'distinct features for each child');
        }
        const depth = 0.15 + a.position[0] - b.position[0];
        const momentum = (a.velocity[0] + ratio * b.velocity[0] - 50 * (1 - ratio)) / (1 + ratio);
        assert.ok(Math.abs(depth - 0.01) < 0.001, `step ${step}, pair ${b.index}, depth ${depth}`);
        assert.ok(Math.abs(momentum) < 0.04, `centre-of-mass drift ${momentum}`);
        assert.ok(Math.max(Math.hypot(...a.angularVelocity), Math.hypot(...b.angularVelocity)) < 0.001);
        if (step === 5) assert.ok(Math.abs(a.velocity[0] - b.velocity[0]) < 0.005);
      }
    }
    const stats = await world.readContactStorage();
    assert.equal(stats.overflowSteps, 0);
    assert.equal(stats.heldSteps, 0);
  } finally { world.destroy(); }
});

gpuTest('ccdDynamic includes the incoming grid cells, including a coarse mover, with exactly one owner', async device => {
  const world = await World.create({ device, maxBodies: 32, iterations: 0, gravity: [0, 0, 0], ccd: true, ccdDynamic: true,
    requireHulls: true, gridLevels: 'median' });
  try {
    const big = slab(0.32, 0.32, 0.32);
    const add = (shape: HullShape, x: number, y: number, vx: number, fixed = false) =>
      world.addHull({ shape, position: [x, y, 0], velocity: [vx, 0, 0], fixed })!;
    // Fine targets own the cross-level pair, even when the coarse mover
    // starts two coarse cells away. The extra supports set the large cutoff.
    for (const fixed of [true, false]) {
      const y = fixed ? -5 : -10;
      add(cube, 0.99, y, 0, fixed);
      add(big, 2.32, y, -108);
    }
    // 0.260 m cells, 0.51 m travel each. The centres start four cells
    // apart, beyond either walk alone, and finish apart in reverse order.
    add(cube, 0.25, 0, 30.6);
    add(cube, 1.09, 0, -30.6);
    add(cube, 0.25, 5, 0);
    add(cube, 1.09, 5, -30.6);
    for (let i = 0; i < 10; i++) add(big, 0, 8 + 3 * i, 0, true);
    world.step();
    const contacts = await world.solver.readContactList();
    assert.deepEqual(contacts.map(c => c.a).sort(), [1, 1, 1, 1, 3, 3, 3, 3, 5, 5, 5, 5]);
    assert.equal((await world.readContactStorage()).demand?.manifolds, 3);
  } finally { world.destroy(); }
});

gpuTest('all moving compound shape combinations preserve the centre-of-mass velocity at 100 m/s closing speed', async device => {
  const world = await World.create({ device, maxBodies: 40, gravity: [0, 0, 0], ccd: true, ccdDynamic: true, iterations: 10 });
  try {
    const parts: CompoundPart[] = [
      { shape: 'box', size: [0.15, 0.15, 0.15] }, { shape: 'hull', hull: cube },
      { shape: 'sphere', radius: 0.075 }, { shape: 'capsule', radius: 0.075, halfLength: 0.05 },
    ];
    const cases: [Body, Body, boolean][] = [];
    const rolls = (part: CompoundPart) => part.shape === 'sphere' || part.shape === 'capsule';
    for (const left of parts) for (const right of parts) {
      const make = (part: CompoundPart, s: number) => world.addCompound({ position: [0.6 * s, 3 * (cases.length - 8), 0],
        velocity: [-50 * s, 0, 0], friction: 0, parts: [part] })!;
      cases.push([make(left, -1), make(right, 1), rolls(left) || rolls(right)]);
    }
    for (let i = 0; i < 4; i++) {
      world.step();
      await world.read();
      const settled = i === 3 ? await world.solver.readContactList() : [];
      for (const [l, r, rolling] of cases) {
        if (i === 3) {
          const rows = settled.filter(k => k.a === r.index && k.b === l.index);
          assert.ok(rows.length > 0);
          assert.ok(rows.every(k => k.rolling === rolling), `pair ${r.index} restored its own rolling flag`);
        }
        const delta = (l.velocity[0] - 50) * l.mass + (r.velocity[0] + 50) * r.mass;
        assert.ok(Math.abs(delta) / (l.mass + r.mass) < 0.04, `step ${i}, pair ${r.index}, momentum error ${delta}`);
        assert.ok(Math.abs((r.position[0] - l.position[0]) - 0.14) < 0.001);
      }
    }
    assert.equal((await world.readContactStorage()).overflowSteps, 0);
  } finally { world.destroy(); }
});

gpuTest('moving treads, hulls and a fast particle share a step without duplicate pairs or spin-only impacts', async device => {
  const world = await World.create({ device, maxBodies: 32, maxParticles: 4, iterations: 10, particleIterations: 4, particleCcd: true,
    gravity: [0, 0, 0], ccd: true, ccdDynamic: true, requireHulls: true });
  try {
    const disc = cylinderHull(0.15, 0.1, 8, { rolling: true });
    const rotor = (s: number, y: number, child: boolean, speed = 45, spin = 0, hull = disc) => {
      const pose = { position: [s * 0.64, y, 0] as Vec3, velocity: [-s * speed, 0, 0] as Vec3, angularVelocity: [0, spin, 0] as Vec3, friction: 0 };
      if (child) return world.addCompound({ ...pose, parts: [{ shape: 'hull', hull }] })!;
      return world.addHull({ ...pose, shape: hull })!;
    };
    for (const child of [false, true]) {
      for (const sign of [-1, 1]) rotor(sign, child ? 2 : 0, child);
    }
    rotor(-1, 4, false, 0, 720);
    rotor(1, 4, true, 0, -720);
    rotor(-1, 6, false, 70, 0, cube);
    rotor(1, 6, true, 70, 0, cube);
    const floor = world.addBox({ size: [0.8, 0.02, 0.8], position: [0, -2, 0], fixed: true })!;
    world.addParticles({ positions: [0, -1.6, 0], velocities: [0, -30, 0], masses: [1], radius: 0.04 });
    world.step();
    const contacts = await world.solver.readContactList();
    for (const i of [1, 3]) {
      const rows = contacts.filter(k => k.a === i && k.b === i - 1);
      assert.equal(rows.length, 2);
      assert.ok(rows.every(k => k.rolling && k.normal[0] > 0.99999));
    }
    assert.equal(contacts.filter(k => k.a === 7 && k.b === 6).length, 4);
    assert.equal(contacts.filter(k => k.b === floor.index && k.normal[1] > 0.99999).length, 1);
    assert.equal(contacts.length, 9);
    assert.equal((await world.readContactStorage()).heldSteps, 0);
  } finally { world.destroy(); }
});

gpuTest('convex CCD honours the speed threshold, the moving-pair switch and filters after changing modes', async device => {
  for (const ccdDynamic of [false, true]) {
    const world = await World.create({ device, maxBodies: 32, iterations: 0, gravity: [0, 0, 0], ccdDynamic, gridLevels: 'median', requireHulls: true });
    try {
      const big = slab(0.32, 0.32, 0.32);
      const reset: (() => void)[] = [];
      const add = (x: number, y: number, z: number, vx: number, fixed = false, shape = cube, filtered = false) => {
        const pose = { position: [x, y, z] as Vec3, velocity: [vx, 0, 0] as Vec3 };
        const body = world.addHull({ shape, fixed, ...pose, ...(filtered ? { collidesWith: 0 } : {}) })!;
        reset.push(() => body.set(pose));
      };
      add(0.99, -9, 0, 0, true);
      add(2.32, -9, 0, -108, false, big);
      add(-0.6, -6, 0, 50);
      add(0.6, -6, 0, -50);
      add(-0.6, -3, 0, 50);
      add(0.6, -3, 0.151, -50); // a 1 mm miss
      add(-0.6, 0, 0, 100);
      add(0.6, 0, 0, 100); // no relative travel
      add(-1.16, 3, 0, 0);
      add(0, 3, 0, -100, true); // an incoming kinematic body
      add(-1.16, 6, 0, 100);
      add(0, 6, 0, 0, true, cube, true);
      for (let i = 0; i < 12; i++) world.addHull({ shape: big, position: [0, 9 + 3 * i, 0], fixed: true });
      for (const option of [true, null, { minSpeed: 150 }, true] as const) {
        for (const move of reset) move();
        world.ccd = option;
        world.step();
        const hits = await world.solver.readContactList();
        const expected = option === true ? (ccdDynamic ? [1, 3, 9] : [1, 9]) : [];
        assert.equal(hits.length, expected.length * 4);
        for (const i of expected) assert.equal(hits.filter(k => k.a === i && k.b === i - 1).length, 4);
      }
    } finally { world.destroy(); }
  }
});
