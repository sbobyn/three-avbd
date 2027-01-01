// STE-3746. Compare the GPU sweep with independent triangle SAT at
// intermediate poses. A check of the two endpoints would miss these hits.
import assert from 'node:assert/strict';
import { type Body, type Quat, type Vec3, World, convexHull, cylinderHull } from '../src/lib/index.ts';
import { qmul, quat } from '../src/avbd3d/ref/math.ts';
import { refBody, refOverlap, turn } from '../tests/helpers/query-reference.ts';
import { randomRotation, rng } from '../tests/helpers/query-worlds.ts';
import { gpuTest } from './device.ts';

const spin = 120 * Math.tan(0.8);
const zTurn = (a: number): Quat => [0, 0, Math.sin(a / 2), Math.cos(a / 2)];
const angle = (b: Body) => 2 * Math.atan2(b.rotation[2], b.rotation[3]);
const slab = (x: number, y: number, z: number) =>
  convexHull([-x, x].flatMap(i => [-y, y].flatMap(j => [i, j, -z, i, j, z])))!;

function flight(body: Body, p = body.position) {
  const v = body.velocity, q = body.rotation, w = body.angularVelocity;
  const speed = Math.hypot(...w);
  return (t: number): { position: Vec3; rotation: Quat } => {
    const a = t * Math.atan(speed / 120);
    const s = speed ? Math.sin(a) / speed : 0;
    const r = qmul(quat(), [s * w[0], s * w[1], s * w[2], Math.cos(a)], q);
    return { position: [p[0] + t * v[0] / 60, p[1] + t * v[1] / 60, p[2] + t * v[2] / 60],
      rotation: [r[0], r[1], r[2], r[3]] };
  };
}

function firstHit(overlap: (t: number) => boolean): number | null {
  for (let i = 1; i <= 160; i++) {
    if (!overlap(i / 160)) continue;
    let lo = (i - 1) / 160, hi = i / 160;
    for (let j = 0; j < 16; j++) {
      const t = (lo + hi) / 2;
      if (overlap(t)) hi = t;
      else lo = t;
    }
    return hi;
  }
  return null;
}

gpuTest('rotational CCD finds first impact for tumbling hulls and boxes in relative flight', async device => {
  const random = rng(3746), n = 80;
  const world = await World.create({ device, maxBodies: 2 * n, iterations: 0, requireHulls: true,
    gravity: [0, 0, 0], ccd: { minSpeed: 1 }, ccdRotation: true, ccdDynamic: true });
  try {
    const hulls = [slab(0.31, 0.07, 0.12), convexHull([0.1, 0.12, 0, -0.2, -0.18, 0.16, 0.35, -0.18, 0.1, -0.12, -0.11, -0.18])!,
      convexHull(Array.from({ length: 30 }, () => 0.5 * random() - 0.25))!];
    const size: Vec3 = [0.23, 0.16, 0.24];
    const omega = (): Vec3 => [200 * random() - 100, 200 * random() - 100, 200 * random() - 100];
    const pairs = [];
    for (let i = 0; i < n; i++) {
      const x = 4 * (i % 10), z = 4 * Math.floor(i / 10), moving = i % 2 === 0;
      const hull = hulls[i % hulls.length];
      const b = world.addHull({ shape: hull, position: [x - 0.85, 0.9 * random() - 0.45, z],
        rotation: randomRotation(random), angularVelocity: omega(), velocity: [moving ? 48 : 96, 0, 30 * random() - 15] })!;
      const a = world.addBox({ size, position: [moving ? x + 0.75 : x, 0, z], rotation: randomRotation(random),
        fixed: !moving, angularVelocity: moving ? omega() : [0, 0, 0], velocity: [moving ? -48 : 0, 0, 0] })!;
      const A = flight(a), B = flight(b);
      const t = firstHit(u => {
        const target = refBody({ shape: 'hull', id: b.index, ...B(u), size: hull.size, group: 1, hull });
        const pose = A(u);
        return refOverlap(target, { type: 'box', size }, pose.position, pose.rotation);
      });
      pairs.push({ a, b, t, A, B });
    }
    world.step();
    const list = await world.solver.readContactList();
    let hits = 0, timeError = 0, gap = 0;
    for (const { a, b, t, A, B } of pairs) {
      const rows = list.filter(c => c.a === a.index && c.b === b.index);
      assert.equal(rows.length > 0, t !== null, `pair ${a.index}, CPU time ${t}, GPU rows ${rows.length}`);
      if (t === null) continue;
      hits++;
      const p = A(t), q = B(t);
      const error = Math.min(...rows.map(c => {
        assert.ok(c.impactFraction !== undefined, `pair ${a.index} fell back to linear CCD`);
        timeError = Math.max(timeError, Math.abs(c.impactFraction - t));
        const u = turn(p.rotation, c.rA as Vec3), v = turn(q.rotation, c.rB as Vec3);
        return Math.hypot(...p.position.map((x, j) => x - q.position[j] + u[j] - v[j]));
      }));
      gap = Math.max(gap, error);
    }
    console.log(`rotational CCD: ${hits} hits, ${n - hits} misses, worst time error ${timeError}, worst witness gap ${gap} m`);
    assert.ok(hits > 20 && n - hits > 15);
    assert.ok(timeError < 0.0011);
    assert.ok(gap < 0.0001);
  } finally {
    world.destroy();
  }
});

gpuTest('rotational CCD sees a block starting at the local velocity of a spinning blade', async device => {
  // At t=0 the blade surface at the block centre is moving with it.
  // The block continues on a tangent while the blade follows its arc.
  const bladeSize: Vec3 = [2, 0.04, 0.1], loadSize: Vec3 = [0.016, 0.016, 0.016];
  const hull = slab(1, 0.02, 0.05);
  const world = await World.create({ device, maxBodies: 16, gravity: [0, 0, 0], iterations: 0,
    ccd: { minSpeed: 1 }, ccdRotation: true, requireHulls: true });
  try {
    const rows: { blade: Body; block: Body; t: number | null; box: boolean; theta: number }[] = [];
    for (const box of [false, true]) for (const theta of [-0.22, -0.18, -0.14, 0.16]) {
      const x = 0.64 * Math.cos(theta), y = 0.64 * Math.sin(theta), z = rows.length * 3;
      const drive = { position: [0, 0, z] as Vec3, angularVelocity: [0, 0, 240] as Vec3, fixed: true };
      const blade = box ? world.addBox({ ...drive, size: bladeSize })! : world.addHull({ ...drive, shape: hull })!;
      const block = world.addBox({ position: [x, y, z], size: loadSize, velocity: [-240 * y, 240 * x, 0] })!;
      const A = flight(blade), B = flight(block);
      const t = firstHit(u => {
        const target = refBody({ id: blade.index, shape: box ? 'box' : 'hull', group: 1,
          ...A(u), size: bladeSize, hull: box ? null : hull });
        const b = B(u);
        return refOverlap(target, { type: 'box', size: loadSize }, b.position, b.rotation);
      });
      assert.equal(t !== null, theta < 0);
      rows.push({ blade, block, t, box, theta });
    }
    world.step();
    const contacts = await world.solver.readContactList();
    for (const { blade, block, t, box, theta } of rows) {
      const hit = contacts.find(c => c.a === block.index && c.b === blade.index);
      if (t === null) assert.equal(hit, undefined);
      else assert.ok(hit?.impactFraction !== undefined && Math.abs(hit.impactFraction - t) < 0.0011,
        `box=${box}, theta=${theta}, expected ${t}, reported ${hit?.impactFraction}`);
    }
  } finally {
    world.destroy();
  }
});

gpuTest('rotational CCD catches a graze shorter than 3 microseconds at 60 Hz', async device => {
  // Seed 49042, trajectory 357. Neither neighbouring 1/384-step sample
  // intersects the post. Bracket this one with explicit interior poses.
  const world = await World.create({ device, maxBodies: 4, gravity: [0, 0, 0], iterations: 0,
    ccd: { minSpeed: 1 }, ccdRotation: true, requireHulls: true });
  try {
    const hull = slab(0.31, 0.018, 0.087), size: Vec3 = [0.165, 0.105, 0.148];
    const pairs = [];
    for (const offset of [0, 0.0003]) {
      const z = offset ? 3 : 0;
      const blade = world.addHull({ shape: hull, position: [-0.85, 0.21735331 + offset, z],
        rotation: [0.48804597, 0.55015435, -0.15459317, 0.65972894], velocity: [96, 0, 5.660041],
        angularVelocity: [-316.58901, 182.32127, 344.3629] })!;
      const post = world.addBox({ size, fixed: true, position: [0, 0, z],
        rotation: [0.60475199, 0.52132005, 0.58488317, 0.14287097] })!;
      const a = flight(blade), b = flight(post)(0);
      const overlap = (u: number) => refOverlap(refBody({ shape: 'hull', id: blade.index,
        ...a(u), size: hull.size, group: 1, hull }), { type: 'box', size }, b.position, b.rotation);
      assert.deepEqual([0.60242, 0.60251, 0.6026].map(overlap), [false, !offset, false]);
      pairs.push({ blade, post, offset });
    }
    world.step();
    const list = await world.solver.readContactList();
    for (const { blade, post, offset } of pairs) {
      const hit = list.find(c => c.a === post.index && c.b === blade.index);
      if (offset) assert.equal(hit, undefined);
      else assert.ok(hit?.impactFraction !== undefined && Math.abs(hit.impactFraction - 0.60244) < 0.0011);
    }
  } finally {
    world.destroy();
  }
});

gpuTest('rotational CCD stops a free blade on a thin fixed post without pushing a near miss', async device => {
  const world = await World.create({ device, maxBodies: 32, gravity: [0, 0, 0], ccd: { minSpeed: 1 },
    ccdRotation: true, requireHulls: true, contactMargin: 0.001, iterations: 10 });
  try {
    const rows: { blade: Body; peg: Body; z: number; r: number; kind: string }[] = [];
    const hull = slab(1, 0.03, 0.07), post = slab(0.04, 0.03, 0.1);
    const tangent = Math.hypot(1, 0.03) + 0.04;
    for (const kind of ['hull', 'box', 'child']) for (const r of [0.85, tangent - 0.0002, tangent + 0.0002, 1.1]) {
      const z = 3 * rows.length;
      const pose = { position: [0, 0, z] as Vec3, rotation: zTurn(-0.8), angularVelocity: [0, 0, spin] as Vec3, friction: 0 };
      const blade = kind === 'child' ? world.addCompound({ ...pose, parts: [{ shape: 'hull', hull }] })! :
        kind === 'hull' ? world.addHull({ ...pose, shape: hull })! : world.addBox({ ...pose, size: [2, 0.06, 0.14] })!;
      const peg = world.addHull({ shape: post, position: [r, 0, z], fixed: true, friction: 0 })!;
      rows.push({ blade, peg, z, r, kind });
    }
    world.step();
    await world.read();
    const list = await world.solver.readContactList();
    for (const { blade, peg, z, r, kind } of rows) {
      const contacts = list.filter(c => c.a === peg.index && c.b === blade.index);
      assert.equal(contacts.length > 0, r < tangent, `${kind} at ${r}`);
      if (r > tangent) {
        assert.deepEqual(blade.position, [0, 0, z]);
        assert.ok(Math.abs(angle(blade) - 0.8) < 1e-5);
        continue;
      }
      const t = contacts[0].impactFraction;
      assert.ok(t !== undefined && t > 0.4 && t < 0.5, `${kind} at ${r}, time ${t}`);
      if (r === 0.85) {
        const [x, y] = blade.position, a = angle(blade);
        const gap = (-0.03 - y) * Math.cos(a) - (r + 0.04 - x) * Math.sin(a) - 0.03;
        assert.ok(gap >= -0.0012 && gap < 0.002, `${kind} ended ${gap} m from the post`);
      }
    }
  } finally {
    world.destroy();
  }
});

for (const hulls of [false, true]) {
  gpuTest(`rotational CCD carries targets on a two-part ${hulls ? 'hull' : 'box'} rotor in either slot order`, async device => {
    // Near the hub the instantaneous surface speed is below 65 m/s.
    // The tip still exceeds the threshold and sweeps those blocks.
    const world = await World.create({ device, maxBodies: 24, gravity: [0, 0, 0], ccd: { minSpeed: 65 },
      ccdRotation: true, contactMargin: 0.001, iterations: 16, requireHulls: hulls });
    try {
      const rows: { blade: Body; load: Body; r: number; y: number; reverse: boolean }[] = [];
      const hull = slab(0.44, 0.045, 0.08);
      for (const reverse of [false, true]) for (const r of [-0.73, 0.16, 0.65, 1.13]) {
        const z = rows.length * 3;
        const drive = () => world.addCompound({ position: [0, 0, z], fixed: true, rotation: zTurn(-0.8),
          angularVelocity: [0, 0, spin], friction: 0, parts: [-0.56, 0.56].map(x => {
            const position: Vec3 = [x, 0, 0];
            return hulls ? { shape: 'hull', hull, position } : { shape: 'box', size: [0.88, 0.09, 0.16], position };
          }) })!;
        const y = Math.sign(r) * 0.125;
        const target = () => world.addBox({ position: [r, y, z], size: [0.14, 0.16, 0.16], density: 500, friction: 0 })!;
        const [a, b] = reverse ? [target(), drive()] : [drive(), target()];
        rows.push({ blade: reverse ? b : a, load: reverse ? a : b, r, y, reverse });
      }
      world.step();
      await world.read();
      const list = await world.solver.readContactList();
      for (const { blade, load, r, y, reverse } of rows) {
        const contacts = list.filter(c => c.a === Math.max(blade.index, load.index) && c.b === Math.min(blade.index, load.index));
        if (r > 1) {
          assert.equal(contacts.length, 0);
          assert.deepEqual(load.velocity, [0, 0, 0]);
          continue;
        }
        assert.equal(contacts.length, 4);
        assert.equal(new Set(contacts.map(c => c.feature)).size, 4);
        for (const c of contacts) {
          assert.ok(c.impactFraction !== undefined && Math.abs(c.impactFraction - 0.5) < 0.001);
          assert.equal((c.feature >>> (reverse ? 22 : 18)) & 15, r > 0 ? 1 : 0);
        }
        const [x1, y1] = load.position;
        const gap = Math.sign(r) * (y1 * Math.cos(angle(blade)) - x1 * Math.sin(angle(blade))) - Math.abs(y);
        assert.ok(Math.abs(gap + 0.001) < 0.0005, `offset ${r}, gap ${gap}`);
        assert.ok(Math.abs(angle(load) - angle(blade)) < 0.01);
      }
      assert.equal((await world.readContactStorage()).overflowSteps, 0);
    } finally {
      world.destroy();
    }
  });
}

gpuTest('rotational CCD transfers momentum in either order and keeps a moving load ahead of the blade', async device => {
  const world = await World.create({ device, maxBodies: 24, gravity: [0, 0, 0], iterations: 16, ccd: { minSpeed: 1 },
    ccdRotation: true, ccdDynamic: true, requireHulls: true, contactMargin: 0.001 });
  try {
    const rows: { rod: Body; target: Body; r: number; reverse: boolean }[] = [];
    const blade = slab(1, 0.045, 0.08), load = slab(0.065, 0.06, 0.08);
    for (const reverse of [false, true]) for (const r of [0.65, 0.84, 0.97]) {
      const z = rows.length * 3;
      const rod = () => world.addHull({ shape: blade, position: [0, 0, z], density: 250, friction: 0,
        rotation: zTurn(-0.8), angularVelocity: [0, 0, spin] })!;
      const target = () => world.addHull({ shape: load, position: [r, 0, z], density: 500, friction: 0 })!;
      const [a, b] = reverse ? [target(), rod()] : [rod(), target()];
      rows.push({ rod: reverse ? b : a, target: reverse ? a : b, r, reverse });
    }
    for (let step = 0; step < 3; step++) {
      world.step();
      await world.read();
      for (const { rod, target, r, reverse } of rows) {
        const name = `step ${step}, r=${r}, reverse=${reverse}`;
        const dx = target.position[0] - rod.position[0], dy = target.position[1] - rod.position[1];
        const a = angle(rod);
        const vt = target.velocity;
        const drift = Math.hypot(...rod.velocity.map((v, i) => v * rod.mass + vt[i] * target.mass)) / (rod.mass + target.mass);
        assert.ok(drift < 0.04, `${name}, centre-of-mass drift ${drift} m/s`);
        if (step === 0) {
          assert.ok(vt[1] > 15 && vt[1] < 40, `${name}, outgoing velocity ${vt}`);
          const h = angle(target) - a;
          const gap = dy * Math.cos(a) - dx * Math.sin(a) - 0.045 - 0.06 * Math.abs(Math.cos(h)) - 0.065 * Math.abs(Math.sin(h));
          assert.ok(gap >= -0.002 && gap < 0.002, `${name}, signed clearance ${gap}`);
        } else {
          assert.ok(Math.hypot(dx, dy) > 1.13 || dy * Math.cos(a) - dx * Math.sin(a) > 0.1, `${name}, crossed`);
        }
      }
    }
  } finally {
    world.destroy();
  }
});

gpuTest('rotational CCD keeps analytic treads and particle CCD independent', async device => {
  const world = await World.create({ device, maxBodies: 32, maxParticles: 4, particleCcd: true, gravity: [0, 0, 0],
    ccd: { minSpeed: 1 }, ccdRotation: true, requireHulls: true, ccdDynamic: true });
  try {
    const disc = cylinderHull(0.15, 0.1, 8, { rolling: true });
    world.addHull({ shape: disc, position: [-0.35, 0, 0], angularVelocity: [0, 720, 0] });
    world.addCompound({ parts: [{ shape: 'hull', hull: disc }], position: [0.35, 0, 0], angularVelocity: [0, -720, 0] });
    const floor = world.addBox({ size: [0.8, 0.02, 0.8], position: [0, -2, 0], fixed: true })!;
    world.addParticles({ positions: [0, -1.6, 0], velocities: [0, -30, 0], masses: [1], radius: 0.04 });
    const driver = world.addCompound({ fixed: true, rotation: zTurn(-0.8), angularVelocity: [0, 0, spin], position: [0, 0, 3],
      parts: [{ shape: 'hull', hull: slab(1, 0.045, 0.08) }] })!;
    const block = world.addBox({ size: [0.1, 0.1, 0.1], position: [0.7, 0, 3] })!;
    world.step();
    await world.read();
    const list = await world.solver.readContactList();
    assert.equal(list.filter(c => c.b === floor.index && c.impactFraction === undefined).length, 1);
    assert.ok(list.some(c => c.a === block.index && c.b === driver.index && c.impactFraction !== undefined));
    assert.ok(list.every(c => c.b === floor.index || c.a === block.index));
  } finally {
    world.destroy();
  }
});

gpuTest('rotational CCD honours sensors, filters, the threshold, switching off and dynamic opt-in', async device => {
  const world = await World.create({ device, maxBodies: 12, gravity: [0, 0, 0], ccdRotation: true, requireHulls: true });
  try {
    const sensors: Body[] = [];
    const resets: (() => void)[] = [];
    const hull = slab(1, 0.045, 0.08);
    for (const z of [0, 3]) {
      const pose = { position: [0, 0, z] as Vec3, rotation: zTurn(-0.8), angularVelocity: [0, 0, spin] as Vec3 };
      const blade = world.addHull({ ...pose, shape: hull, fixed: z === 0 })!;
      resets.push(() => blade.set(pose));
      sensors.push(world.addBox({ size: [0.1, 0.1, 0.1], position: [0.7, 0, z], sensor: true })!);
      world.addBox({ size: [0.1, 0.1, 0.1], position: [-0.7, 0, z], collidesWith: 0 });
    }
    for (const ccd of [true, null, { minSpeed: 500 }, true] as const) {
      world.ccd = ccd;
      for (const reset of resets) reset();
      world.step();
      await world.read();
      const list = await world.solver.readContactList();
      assert.equal(list.length > 0, ccd === true);
      assert.ok(list.every(c => c.a === 1 && c.b === 0 && c.impactFraction !== undefined));
      for (const sensor of sensors) assert.deepEqual(sensor.velocity, [0, 0, 0]);
    }
  } finally {
    world.destroy();
  }
});

gpuTest('rotational CCD agrees with independent triangle distances for round shapes in relative flight', async device => {
  // Includes shallow edge passes at 607, 742 and 1075 that exhaust a fixed-plane sweep.
  const random = rng(4496), count = 1080;
  const world = await World.create({ device, maxBodies: 2 * count, iterations: 0, requireHulls: true,
    gravity: [0, 0, 0], ccd: { minSpeed: 1 }, ccdRotation: true, ccdDynamic: true });
  try {
    const hull = convexHull([0.1, 0.12, 0, -0.2, -0.18, 0.16, 0.35, -0.18, 0.1, -0.12, -0.11, -0.18])!;
    const size: Vec3 = [0.28, 0.19, 0.25];
    const omega = (): Vec3 => [200 * random() - 100, 200 * random() - 100, 200 * random() - 100];
    const pairs = [];
    for (let i = 0; i < count; i++) {
      const x = 4 * (i % 12), z = 4 * Math.floor(i / 12);
      const move = { position: [x - 0.77, 0.79 * random() - 0.395, z] as Vec3,
        rotation: randomRotation(random), angularVelocity: omega(), velocity: [52, 0, 25 * random() - 12.5] as Vec3 };
      const base = { position: [x + 0.73, 0, z] as Vec3, rotation: randomRotation(random),
        angularVelocity: omega(), velocity: [-43, 0, 0] as Vec3 };
      const shape = i % 4 === 0 && i % 3 !== 2 ? { type: 'sphere', radius: 0.085 } as const
        : { type: 'capsule', radius: 0.055, height: 0.58 } as const;
      const b = shape.type === 'sphere' ? world.addSphere({ ...move, radius: shape.radius })!
        : world.addCapsule({ ...move, radius: shape.radius, halfLength: shape.height / 2 })!;
      const a = i % 3 === 0 ? world.addBox({ ...base, size })! : i % 3 === 1
        ? world.addHull({ ...base, shape: hull })! : world.addSphere({ ...base, radius: 0.11 })!;
      // Compare from the uploaded positions. At 350 m a hull's centre-of-mass
      // shift can otherwise put a grazing trajectory on the wrong side of an ulp.
      const A = flight(a, a.position.map(Math.fround) as Vec3), B = flight(b, b.position.map(Math.fround) as Vec3);
      const t = firstHit(u => {
        const target = refBody({ shape: i % 3 === 0 ? 'box' : i % 3 === 1 ? 'hull' : 'sphere',
          id: a.index, ...A(u), size: a.size, group: 1, hull: a.hull });
        const pose = B(u);
        return refOverlap(target, shape, pose.position, pose.rotation);
      });
      pairs.push({ a, b, t, A, B });
    }
    world.step();
    const list = await world.solver.readContactList();
    let hits = 0, timeError = 0, gap = 0;
    for (const { a, b, t, A, B } of pairs) {
      const rows = list.filter(c => c.a === a.index && c.b === b.index);
      assert.equal(rows.length > 0, t !== null, `pair ${a.index}, CPU time ${t}, GPU rows ${rows.length}`);
      if (t === null) continue;
      hits++;
      const p = A(t), q = B(t);
      for (const c of rows) {
        assert.ok(c.impactFraction !== undefined, `pair ${a.index} fell back to linear CCD`);
        timeError = Math.max(timeError, Math.abs(c.impactFraction - t));
        const u = turn(p.rotation, c.rA as Vec3), v = turn(q.rotation, c.rB as Vec3);
        gap = Math.max(gap, Math.hypot(...p.position.map((x, j) => x - q.position[j] + u[j] - v[j])));
      }
    }
    console.log(`rotational CCD round shapes: ${hits} hits, ${count - hits} misses, worst time error ${timeError}, worst witness gap ${gap} m`);
    assert.ok(hits > 20 && count - hits > 20);
    assert.ok(timeError < 0.0011);
    assert.ok(gap < 0.00005);
  } finally { world.destroy(); }
});
