// STE-4496. Inert endpoints, fast turn. Check both the time of the
// contact and the impulse: a false row need not move the body every time.
import assert from 'node:assert/strict';
import { type Body, type Quat, type Vec3, World, convexHull } from '../src/lib/index.ts';
import { gpuTest } from './device.ts';

const spin = 120 * Math.tan(0.8);
const zTurn = (a: number): Quat => [0, 0, Math.sin(a / 2), Math.cos(a / 2)];
const angle = (b: Body) => 2 * Math.atan2(b.rotation[2], b.rotation[3]);
const options = { ccd: { minSpeed: 1 }, ccdRotation: true, contactMargin: 0.001 };

gpuTest('rotational CCD distinguishes near misses, grazes and post impacts with round rotors', async device => {
  const world = await World.create({ device, ...options, maxBodies: 80, gravity: [0, -9.81, 0], iterations: 12 });
  try {
    const rows: { a: Body; b: Body; body: Body; shape: string; z: number; r: number; tangent: number; reverse: boolean }[] = [];
    for (const shape of ['capsule', 'capsule pair', 'sphere pair']) for (const reverse of [false, true]) {
      const spheres = shape === 'sphere pair';
      const tangent = (spheres ? 0.9 : 1) + 0.04;
      for (const r of [0.85, 1.13, tangent - 0.0002, tangent, tangent + 0.0002, ...(shape === 'capsule' ? [] : [0.55])]) {
        const z = rows.length * 4;
        const pose = { position: [0, 0, z] as Vec3, rotation: zTurn(-0.8), angularVelocity: [0, 0, spin] as Vec3, friction: 0 };
        const rotor = () => shape === 'capsule'
          ? world.addCapsule({ ...pose, rotation: zTurn(-0.8 - Math.PI / 2), radius: 0.03, halfLength: 0.97 })!
          : world.addCompound({ ...pose, parts: [-0.85, 0.85].map(x => {
            const position: Vec3 = [x, 0, 0];
            return spheres ? { shape: 'sphere', radius: 0.05, position }
              : { shape: 'capsule', radius: 0.03, halfLength: 0.12, position, rotation: zTurn(Math.PI / 2) };
          }) })!;
        const post = () => world.addBox({ fixed: true, position: [r, 0, z], size: [0.08, 0.06, 0.12], friction: 0 })!;
        const [a, b] = reverse ? [post(), rotor()] : [rotor(), post()];
        rows.push({ body: reverse ? b : a, a, b, shape, z, r, tangent, reverse });
      }
    }
    world.step();
    await world.read();
    const list = await world.solver.readContactList();
    for (const { body, a, b, shape, z, r, tangent, reverse } of rows) {
      const note = `${shape}, r=${r}, reversed=${reverse}`;
      const hits = list.filter(c => c.a === b.index && c.b === a.index);
      const [x, y, h] = body.position;
      const theta = angle(body) + (shape === 'capsule' ? Math.PI / 2 : 0);
      const displacement = Math.hypot(x, y + 9.81 / 3600, h - z);
      assert.ok(Math.hypot(body.rotation[0], body.rotation[1]) < 1e-4 && Math.abs(h - z) < 1e-5, note);
      if (r > tangent || r === 0.55) {
        assert.equal(hits.length, 0, note);
        assert.ok(displacement < 1e-6 && Math.abs(theta - 0.8) < 1e-5, note);
        continue;
      }
      if (r === tangent) {
        // A tangent may generate a row, but cannot carry a post along the arc.
        assert.ok(displacement < 0.003, `${note}, moved ${displacement}`);
        continue;
      }
      const t = hits[0]?.impactFraction;
      assert.ok(t !== undefined && t > 0.4 && t < 0.5, `${note}, time ${t}`);
      if (shape !== 'capsule') assert.equal((hits[0].feature >>> (reverse ? 22 : 18)) & 15, 1, note);
      if (r !== 0.85) {
        assert.ok(displacement > 0.002 && displacement < 0.03, note);
        continue;
      }
      assert.ok(y < -0.15 && theta > 0 && theta < 0.4, note);
      if (shape === 'sphere pair') {
        assert.ok(y + 0.85 * Math.sin(theta) <= -0.079, note);
      } else {
        // The far corner of the post takes the load as the rotor turns.
        assert.equal(hits.length, 2, note);
        const gap = shape === 'capsule'
          ? (-0.03 - y) * Math.cos(theta) - (r + 0.04 - x) * Math.sin(theta) - 0.03
          : -0.06 - y - 0.97 * Math.sin(theta);
        assert.ok(gap >= -0.0015 && gap < 0.002, `${note}, gap ${gap}`);
      }
    }
  } finally { world.destroy(); }
});

for (const hulls of [false, true]) {
  gpuTest(`rotational CCD transfers a driven round impact in both orders, hulls=${hulls}`, async device => {
    const world = await World.create({ device, ...options, maxBodies: 80, iterations: 16, gravity: [0, 0, 0], requireHulls: hulls });
    try {
      const hull = convexHull([-0.07, 0.07].flatMap(x => [-0.08, 0.08].flatMap(y => [x, y, -0.08, x, y, 0.08])))!;
      const rows: { a: Body; b: Body; body: Body; kind: string; orbit: boolean; y: number; w: number; reverse: boolean }[] = [];
      for (const orbit of [false, true]) for (const reverse of [false, true]) {
        for (const kind of ['box', 'sphere', 'spinning sphere', 'capsule', ...(hulls ? ['hull'] : [])]) {
          const z = 3 * rows.length;
          const pose = { fixed: true, friction: 0, position: [0, 0, z] as Vec3, angularVelocity: [0, 0, spin] as Vec3 };
          const driver = () => orbit
            ? world.addCompound({ ...pose, rotation: zTurn(-0.8), parts: [-0.87, 0.87].map(x =>
              ({ shape: 'sphere', radius: 0.085, position: [x, 0, 0] as Vec3 })) })!
            : world.addCapsule({ ...pose, rotation: zTurn(-0.8 - Math.PI / 2), radius: 0.07, halfLength: 0.93 })!;
          const y = orbit ? 0.165 : 0.15;
          const load = { friction: 0, density: 500, position: [0.87, y, z] as Vec3 };
          const w = kind === 'spinning sphere' ? 260 : 0;
          const target = () => {
            if (kind === 'box') return world.addBox({ ...load, size: [0.14, 0.16, 0.16] })!;
            if (kind === 'hull') return world.addHull({ ...load, shape: hull })!;
            if (kind === 'capsule') return world.addCapsule({ ...load, radius: 0.08, halfLength: 0.05, rotation: zTurn(-Math.PI / 2) })!;
            return world.addSphere({ ...load, radius: 0.08, angularVelocity: [0, 0, w] })!;
          };
          const [a, b] = reverse ? [target(), driver()] : [driver(), target()];
          rows.push({ a, b, body: reverse ? a : b, kind, orbit, y, w, reverse });
        }
      }
      world.step();
      await world.read();
      const list = await world.solver.readContactList();
      for (const { a, b, body, kind, orbit, y, w, reverse } of rows) {
        const hits = list.filter(c => c.a === b.index && c.b === a.index);
        const note = `${kind}, orbit=${orbit}, reversed=${reverse}`;
        const sphere = kind.endsWith('sphere');
        assert.equal(hits.length, orbit || sphere ? 1 : 2, note);
        for (const hit of hits) assert.ok(hit.impactFraction !== undefined && Math.abs(hit.impactFraction - 0.5) < 0.001, note);
        const [x, h] = body.position;
        if (orbit) {
          // At half a step the velocity is vertical, 0.87 * 1.6 metres per step.
          assert.ok(Math.abs(x - 0.87) < 0.0001 && Math.abs(h - y - 0.87 * 0.8 + 0.001) < 0.0005, note);
        } else {
          const gap = h * Math.cos(0.8) - x * Math.sin(0.8) - y;
          assert.ok(Math.abs(gap + 0.001) < 0.0005, `${note}, gap ${gap}`);
        }
        if (sphere) assert.ok(Math.abs(angle(body) - 2 * Math.atan(w / 120)) < 0.0001, note);
      }
      assert.equal((await world.readContactStorage()).overflowSteps, 0);
    } finally { world.destroy(); }
  });
}

gpuTest('two free round bodies share an impact in a translating frame without native hulls', async device => {
  const world = await World.create({ device, ...options, ccdDynamic: true, maxBodies: 32, iterations: 20, gravity: [0, 0, 0] });
  try {
    const velocity: Vec3 = [2.5, -1.5, 0];
    const rows: { a: Body; b: Body; ball: Body; hit: boolean }[] = [];
    for (const orbit of [false, true]) for (const reverse of [false, true]) for (const hit of [false, true]) {
      const z = rows.length * 3;
      const pose = { position: [0, 0, z] as Vec3, angularVelocity: [0, 0, spin] as Vec3, velocity, friction: 0 };
      const rotor = () => orbit
        ? world.addCompound({ ...pose, rotation: zTurn(-0.8), parts: [-0.87, 0.87].map(x =>
          ({ position: [x, 0, 0] as Vec3, shape: 'sphere', radius: 0.085 })) })!
        : world.addCapsule({ ...pose, rotation: zTurn(-0.8 - Math.PI / 2), halfLength: 0.93, radius: 0.07 })!;
      const ball = () => world.addSphere({ position: [hit ? 0.87 : 1.18, orbit ? 0.165 : 0.15, z], radius: 0.08, friction: 0, velocity })!;
      const [a, b] = reverse ? [ball(), rotor()] : [rotor(), ball()];
      rows.push({ a, b, ball: reverse ? a : b, hit });
    }
    world.step();
    await world.read();
    const list = await world.solver.readContactList();
    for (const { a, b, ball, hit } of rows) {
      const pair = list.filter(c => c.a === b.index && c.b === a.index);
      assert.equal(pair.length, hit ? 1 : 0);
      const drift = Math.hypot(...velocity.map((v, j) => (a.mass * a.velocity[j] + b.mass * b.velocity[j]) / (a.mass + b.mass) - v));
      assert.ok(drift < 0.001, `pair ${a.index} centre-of-mass drift ${drift} m/s`);
      if (hit) {
        const t = pair[0].impactFraction;
        assert.ok(t !== undefined && Math.abs(t - 0.5) < 0.001);
        assert.ok(ball.velocity[1] > 20);
      } else {
        assert.ok(Math.hypot(...velocity.map((v, j) => ball.velocity[j] - v)) < 0.0001);
      }
    }
  } finally { world.destroy(); }
});

gpuTest('spin about a symmetry axis cannot reach across a gap', async device => {
  const world = await World.create({ device, ...options, maxBodies: 16, gravity: [0, 0, 0] });
  try {
    for (const fixed of [false, true]) for (const z of [0, 3]) {
      const pose = { fixed, radius: 0.1, angularVelocity: [0, spin, 0] as Vec3, position: [fixed ? 4 : 0, 0, z] as Vec3 };
      if (z) world.addCapsule({ ...pose, halfLength: 0.9 });
      else world.addSphere(pose);
      world.addBox({ fixed: !fixed, position: [pose.position[0] + 0.16, 0, z], size: [0.1, 0.1, 0.1] });
    }
    world.step();
    assert.deepEqual(await world.solver.readContactList(), []);
  } finally { world.destroy(); }
});

gpuTest('all 256 child pairs compete for four slots while ordinary compound pairs still collide', async device => {
  const world = await World.create({ device, ...options, gravity: [0, 0, 0], maxBodies: 16, iterations: 0 });
  try {
    // The last four pairs on the diagonal are the deepest. Slot 255 must
    // participate even if earlier contacts filled all four slots.
    for (const reverse of [false, true]) {
      const y = reverse ? 8 : 0;
      const parts = (slope: number) => Array.from({ length: 16 }, (_, i) => ({
        shape: 'sphere' as const, radius: 0.06, position: [slope * (i - 7.5), 0, 0.25 * (i - 7.5)] as Vec3,
      }));
      const rotor = () => world.addCompound({ parts: parts(0.002), position: [0, y, 0], angularVelocity: [0, 0, 25] });
      const wall = () => world.addCompound({ parts: parts(0), position: [0.095, y, 0], fixed: true });
      if (reverse) { wall(); rotor(); } else { rotor(); wall(); }
    }
    world.addCompound({ fixed: true, position: [0, 16, 0], parts: [{ shape: 'sphere', radius: 0.12, position: [0, 0, 0] }] });
    world.addSphere({ radius: 0.12, position: [0.18, 16, 0] });
    world.step();
    const list = await world.solver.readContactList();
    for (const b of [0, 2]) {
      const hits = list.filter(c => c.a === b + 1 && c.b === b);
      assert.deepEqual(hits.map(c => [(c.feature >>> 22) & 15, (c.feature >>> 18) & 15, c.impactFraction])
        .sort((x, y) => x[0]! - y[0]!), [12, 13, 14, 15].map(i => [i, i, 0]));
    }
    assert.equal(list.length, 9);
    assert.deepEqual(list.filter(c => c.a === 5 && c.b === 4).map(c => c.impactFraction), [undefined]);
    const counters = await world.solver.readCounters();
    assert.equal(counters.geometryTruncated, 2);
    assert.equal(counters.overflow, 0);
  } finally { world.destroy(); }
});
