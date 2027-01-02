// STE-4519. Public World, metres and centimetres. A pair cap must leave both
// early discovery and late, load-bearing contact intact.
import assert from 'node:assert/strict';
import { World, type Body, type ContactEvent, type Vec3 } from '../src/lib/index.ts';
import { FLIGHT_STEPS, G, LIMITS, PHASES, SHAPES, SPEEDS, WallTrace } from '../tools/stability-core.ts';
import { WALL_STORAGE, WORLD } from '../tools/stability-run.ts';
import { sheet } from '../scripts/units-sheet.ts';
import { gpuTest } from './device.ts';

const rigidMarginFraction = 0.005;

gpuTest('rigid margins scale with either body and leave larger pairs and particle caps alone', async device => {
  for (const length of [1, 100]) {
    const world = await World.create({ device, units: { length }, maxBodies: 16, maxParticles: 4, dt: 1 / 60,
      iterations: 10, rigidMarginFraction, particleMarginFraction: 0.05, particlePairMarginFraction: 0.025 });
    try {
      assert.equal(world.contactMargin, 0.01 * length);
      // Alternate which shape is added first. Start at rest just inside the face.
      const sphere = (x: number, r: number) => world.addSphere({ radius: r * length,
        position: [x * length, (r - 0.00001) * length, 0] })!;
      const base = (x: number, h: number) => world.addBox({ fixed: true,
        size: [3 * length, h * length, 3 * length], position: [x * length, -0.5 * h * length, 0] })!;
      base(-8, 0.02);
      const plate = sphere(-8, 0.5);
      const small = sphere(-4, 0.01);
      base(-4, 0.5);
      base(0, 3);
      const large = sphere(0, 1.25);
      base(4, 1);
      const cap = world.addCapsule({ radius: 0.05 * length, halfLength: 0.25 * length,
        position: [4 * length, 0.29999 * length, 0] })!;
      base(8, 1);
      const points = world.addParticles({ radius: 0.02 * length,
        positions: [8 * length, 0.01999 * length, 0] })!;
      const cases = [[plate, 0.5, 0.02], [small, 0.01, 0.02], [large, 1.25, 2.5], [cap, 0.3, 0.1]] as const;
      const peak = cases.map(() => 0);
      let speed = 0;
      for (let step = 1; step <= 600; step++) {
        world.step();
        if (step > 10 && step % 10) continue;
        await world.read();
        if (world.error) throw world.error;
        for (const [i, [b, h, width]] of cases.entries()) {
          peak[i] = Math.max(peak[i], (h - b.position[1] / length) / width);
          if (step >= 550) speed = Math.max(speed, Math.hypot(...b.velocity) / length);
        }
      }
      const depths = cases.map(([b, h]) => h - b.position[1] / length);
      console.log('supports', JSON.stringify({ length, peak, depths, speed, particle: 0.02 - points.positions[1] / length }));
      assert.ok(speed < 0.05);
      for (const [i, [, , width]] of cases.entries()) {
        const target = Math.min(0.01, width * rigidMarginFraction);
        assert.ok(peak[i] <= 0.01, `case ${i} reached ${peak[i]} of its width`);
        assert.ok(Math.abs(depths[i] - target) < target * 0.1, `case ${i}: ${depths[i]} vs ${target}`);
      }
      assert.ok(Math.abs(0.02 - points.positions[1] / length - 0.001) < 5e-5);
      const stats = await world.readContactStorage();
      assert.equal(stats.heldSteps, 0);
      assert.equal(stats.overflowSteps, 0);
    } finally { world.destroy(); }
  }
});

gpuTest('rigid margins keep thin-wall sweeps and defer begin until closure', async device => {
  // First shot starts 5 mm from the wall, inside the original 10 mm margin
  // but far outside the pair cap. The others start well outside either one.
  for (const fraction of [undefined, rigidMarginFraction]) {
    const world = await World.create({ device, maxBodies: 12, dt: 1 / 60, iterations: 10, gravity: [0, 0, 0],
      ccd: { minSpeed: 2 }, ccdInertOpenRows: true, ccdDynamic: true, ccdRotation: true,
      rigidMarginFraction: fraction });
    try {
      // Native sensors have a separate solve variant. Compounds use a separate World below.
      world.addBox({ fixed: true, sensor: true, size: [1, 1, 1], position: [0, 8, 0] });
      const events: ContactEvent[] = [];
      world.onContact(e => events.push(e));
      const cases = [[0.05, 0.02, 5, 0.005], [0.01, 0.02, 50, 0.4], [0.05, 0.01, 200, 2]] as const;
      const shots = cases.map(([radius, width, speed, gap], i) => {
        world.addBox({ fixed: true, size: [width, 1, 1], position: [-width / 2, i * 2, 0] });
        return world.addSphere({ radius, position: [gap + radius, i * 2, 0], velocity: [-speed, 0, 0], reportContacts: true })!;
      });
      const miss = world.addSphere({ radius: 0.05, position: [0.45, 0.6, 0], velocity: [-50, 0, 0], reportContacts: true })!;
      const depths = cases.map(() => -Infinity);
      const impact = cases.map(() => 0);
      const rebound = cases.map(() => 0);
      for (let s = 1; s <= 8; s++) {
        world.step();
        await world.read();
        if (world.error) throw world.error;
        for (const [i, b] of shots.entries()) {
          const [r, width, speed, gap] = cases[i];
          const target = fraction === undefined ? 0.01 : fraction * Math.min(2 * r, width);
          depths[i] = Math.max(depths[i], r - b.position[0]);
          rebound[i] = Math.max(rebound[i], b.velocity[0]);
          assert.ok(b.position[0] > -width / 2, `shot ${i} crossed at step ${s}: ${b.position[0]}`);
          if (s === 1) {
            // Velocity is the displacement over the whole step, including the
            // approach. At the end of this step the sphere should be at the wall.
            impact[i] = r - b.position[0];
            assert.ok(Math.abs(impact[i] - target) < 0.0001, `shot ${i} depth ${impact[i]} vs ${target}`);
            assert.ok(Math.abs(b.velocity[0] + (gap + target) * 60) < 0.01);
          } else assert.ok(Math.abs(b.velocity[0]) < 0.1 * speed, `shot ${i} did not stop: ${b.velocity[0]}`);
        }
        if (s === 1) assert.equal(events.length, 0, 'a speculative row was reported as touching');
      }
      const begins = shots.map(b => events.filter(e => e.type === 'begin' && (e.a === b || e.b === b)));
      console.log('sweeps', JSON.stringify({ fraction, impact, depths, rebound, missSpeed: miss.velocity[0], begins: begins.map(a => a.map(e => [e.step, e.impulse])) }));
      assert.equal(events.some(e => e.a === miss || e.b === miss), false);
      assert.ok(Math.abs(miss.velocity[0] + 50) < 1e-4 && Math.abs(miss.position[0] - (0.45 - 8 * 50 / 60)) < 1e-5);
      assert.ok(rebound.every(v => v <= 0.5));
      for (const [i, hits] of begins.entries()) {
        assert.equal(hits.length, 1);
        assert.equal(hits[0].step, 2);
        assert.ok(hits[0].impulse > 0, `lost approach impulse for shot ${i}`);
        assert.ok(depths[i] < (fraction === undefined ? 0.012 : 0.001));
      }
    } finally { world.destroy(); }
  }
});

gpuTest('rigid margins keep a gravity-balanced stack at zero gap, release it and guard restore', async device => {
  async function make(fraction?: number) {
    const world = await World.create({ device, maxBodies: 4, gravity: [0, -10, 0], iterations: 10, dt: 1 / 60,
      rigidMarginFraction: fraction, gravityWarmStart: true });
    const ground = world.addBox({ fixed: true, size: [2, 0.02, 2], position: [0, -0.01, 0] })!;
    const box = world.addBox({ size: [1, 1, 1], position: [0, 0.5, 0] })!;
    world.addBox({ size: [1, 1, 1], density: 1000, position: [0, 1.5, 0] });
    return { world, box, ground };
  }
  const { world, box, ground } = await make(rigidMarginFraction);
  try {
    for (let i = 0; i < 60; i++) world.step();
    const saved = await world.save();
    await world.read();
    assert.ok(Math.abs(box.position[1] - 0.5) < 1e-6);
    await world.restore(saved);
    for (const other of [undefined, 0.01]) {
      const b = await make(other);
      try { await assert.rejects(b.world.restore(saved), /fingerprint/); }
      finally { b.world.destroy(); }
    }
    ground.remove();
    world.step();
    await world.read();
    assert.ok(box.velocity[1] < -0.15, 'support stayed latched after removal');
  } finally { world.destroy(); }
});

// A speculative normal stores (gap + margin) / (1 - alpha). Restitution
// needs the physical distance to impact, including for an ordinary margin.
gpuTest('restitution at a swept wall uses only the actual remaining flight time', async device => {
  const failures: string[] = [];
  for (const fraction of [undefined, rigidMarginFraction]) {
    const world = await World.create({ device, maxBodies: 8, dt: 1 / 60, iterations: 10, gravity: [0, 0, 0],
      ccd: { minSpeed: 2 }, rigidMarginFraction: fraction });
    try {
      const e = 0.5, radius = 0.05, speed = 50;
      world.addBox({ fixed: true, size: [4, 0.02, 2], position: [0, -0.01, 0], restitution: e });
      const gaps = [0.4, 0.005, 0];
      const shots = gaps.map((gap, i) => world.addSphere({ radius, position: [i - 1, gap + radius, 0],
        velocity: [0, -speed, 0], restitution: e })!);
      world.step();
      await world.read();
      if (world.error) throw world.error;
      const rows = shots.map((b, i) => ({ gap: gaps[i], height: b.position[1], v: b.velocity[1],
        expected: radius + e * (speed * world.dt - gaps[i]) }));
      console.log('bounce', JSON.stringify({ fraction, rows }));
      for (const hit of rows) if (Math.abs(hit.height - hit.expected) > 1e-5 || Math.abs(hit.v - e * speed) > 1e-4) {
        failures.push(JSON.stringify({ fraction, ...hit }));
      }
    } finally { world.destroy(); }
  }
  assert.deepEqual(failures, []);
});

// Exercise every G7 speed and arrival phase against the same 20 mm wall.
// The G7 control's absolute 8 mm minimum would itself exceed this target.
// Keep its two-sided 2 mm tolerance around the requested contact location.
gpuTest('rigid margins preserve early discovery across the 27 thin-wall shots', async device => {
  const target = 0.02 * rigidMarginFraction;
  let deepest = 0, shortfall = 0, outward = 0, stopped = 0;
  for (const shape of SHAPES) for (const speed of SPEEDS) for (const phase of PHASES) {
    const world = await World.create({ ...WORLD, device, gravity: [0, -G, 0], dt: 1 / 60, storage: WALL_STORAGE,
      ccd: { minSpeed: 2 }, restitutionCombine: 'max', rigidMarginFraction });
    try {
      world.addBox({ size: [40, 1, 40], position: [0, -0.5, 0], fixed: true });
      world.addBox({ size: [0.02, 4, 4], position: [0, 2, 0], fixed: true });
      const shot: { position: Vec3; velocity: Vec3 } = { position: [2 + phase * speed / 60, 2, 0], velocity: [-speed, 0, 0] };
      const b = shape === 'sphere' ? world.addSphere({ ...shot, radius: 0.05 })
        : shape === 'box' ? world.addBox({ ...shot, size: [0.1, 0.1, 0.1] })
        : world.addCapsule({ ...shot, radius: 0.05, halfLength: 0.1 });
      assert.ok(b);
      const trace = new WallTrace();
      for (let i = 0; i < FLIGHT_STEPS; i++) {
        world.step();
        await world.read();
        if (world.error) throw world.error;
        trace.add(b, shape, speed);
      }
      const what = `${shape} at ${speed} m/s, phase ${phase}: ${JSON.stringify(trace)}`;
      assert.ok(!trace.crossed && trace.impactGap !== null, what);
      assert.ok(-trace.minGap <= target + LIMITS.shortfall && trace.impactGap + target <= LIMITS.shortfall, what);
      // Check the full contact, including the box's last turning corner
      // after its centre of mass has already started to move out.
      assert.ok(-trace.minGap <= 0.02 * LIMITS.pairFraction, what);
      assert.ok(trace.outward <= LIMITS.outward, what);
      deepest = Math.max(deepest, -trace.minGap);
      shortfall = Math.max(shortfall, trace.impactGap + target);
      outward = Math.max(outward, trace.outward);
      stopped++;
    } finally { world.destroy(); }
  }
  console.log('phase sweeps', JSON.stringify({ target, stopped, deepest, shortfall, outward }));
});

gpuTest('a hull uses its local size while a compound keeps its own margin in the same CCD World', async device => {
  const world = await World.create({ device, maxBodies: 12, maxParticles: 2, dt: 1 / 60, iterations: 10,
    gravity: [0, 0, 0], rigidMarginFraction, particleMarginFraction: 0.01, ccd: true,
    ccdRotation: true, ccdDynamic: true, ccdInertOpenRows: true });
  try {
    // Trigger the native hull and staged compound variants after the initial step.
    world.addBox({ fixed: true, position: [0, -0.01, 0], size: [2, 0.02, 2] });
    world.step();
    const points = Array.from({ length: 8 }, (_, i) =>
      [i & 1 ? 0.5 : -0.5, i & 2 ? 0.01 : -0.01, i & 4 ? 0.25 : -0.25]).flat();
    world.addHull({ fixed: true, points, position: [-2, -0.01, 0] });
    world.addCompound({ fixed: true, position: [2, -0.01, 0], parts: [
      { shape: 'box', size: [0.5, 0.02, 1], position: [-0.4, 0, 0] },
      { shape: 'box', size: [0.5, 0.02, 1], position: [0.4, 0, 0] },
    ] });
    const hits: ContactEvent[] = [];
    world.onContact(e => hits.push(e));
    const shots = [-2, 0, 1.6].map(x => world.addSphere({ radius: 0.05, position: [x, 0.055, 0],
      velocity: [0, -5, 0], reportContacts: true })!);
    world.step();
    await world.read();
    if (world.error) throw world.error;
    assert.equal(hits.length, 0);
    const depths = shots.map(b => 0.05 - b.position[1]);
    console.log('mixed depths', depths);
    for (const [i, target] of [0.0001, 0.0001, 0.01].entries()) assert.ok(Math.abs(depths[i] - target) < 1e-5);
    world.step();
    await world.read();
    if (world.error) throw world.error;
    assert.equal(hits.length, 3);
    assert.ok(hits.every(e => e.type === 'begin' && e.step === 3));
  } finally { world.destroy(); }
});

// Rotational CCD stores *all* its normal offsets in solver units. Even a
// shallow initial overlap has to be decoded before finding the impact time.
gpuTest('rotational CCD restitution handles a touching or slightly embedded sphere', async device => {
  const failures = [];
  for (const fraction of [undefined, 0.25]) {
    const world = await World.create({ device, maxBodies: 8, dt: 1 / 60, iterations: 10, gravity: [0, 0, 0],
      ccd: { minSpeed: 2 }, ccdRotation: true, rigidMarginFraction: fraction });
    try {
      const radius = 0.05, speed = 50, e = 0.5;
      world.addBox({ fixed: true, size: [4, 0.02, 2], position: [0, -0.01, 0], restitution: e });
      const gaps = [-0.001, 0, 0.4];
      const shots = gaps.map((gap, i) => world.addSphere({ radius, position: [i - 1, radius + gap, 0],
        velocity: [0, -speed, 0], angularVelocity: [0, 100, 0], restitution: e })!);
      world.step();
      await world.read();
      if (world.error) throw world.error;
      for (const [i, b] of shots.entries()) {
        const expected = radius + e * (speed * world.dt - gaps[i]);
        if (!(Math.abs(b.position[1] - expected) < 1e-5 && Math.abs(b.velocity[1] - e * speed) < 1e-4)) {
          failures.push({ fraction, gap: gaps[i], height: b.position[1], v: b.velocity[1], expected });
        }
      }
    } finally { world.destroy(); }
  }
  assert.deepEqual(failures, []);
});

// Changing the frame of a swept collision must translate the final pose by
// the commanded motion of the plane as well as shifting the rebound speed.
gpuTest('moving wall restitution follows the plane in either body order', async device => {
  const failures = [];
  for (const fraction of [undefined, rigidMarginFraction]) {
    const world = await World.create({ device, maxBodies: 8, dt: 1 / 60, iterations: 10, gravity: [0, 0, 0],
      ccd: { minSpeed: 2 }, rigidMarginFraction: fraction });
    try {
      const radius = 0.05, speed = 50, gap = 0.4, e = 0.5;
      const shots = [50, -10].map((v, i) => {
        const x = i * 4;
        const floor = () => world.addBox({ fixed: true, size: [2, 0.02, 2], position: [x, -0.01, 0], restitution: e })!;
        const ball = () => world.addSphere({ radius, position: [x, radius + gap, 0],
          velocity: [0, v - speed, 0], restitution: e })!;
        const first = i ? floor() : ball();
        const base = i ? first : floor();
        const shot = i ? ball() : first;
        if (i) base.moveTo([x, -0.01 + v * world.dt, 0]);
        else base.set({ velocity: [0, v, 0] });
        return { v, base, shot };
      });
      world.step();
      await world.read();
      if (world.error) throw world.error;
      for (const { v, base, shot } of shots) {
        const face = base.position[1] + 0.01;
        assert.ok(Math.abs(face - v * world.dt) < 1e-6);
        const expected = face + radius + e * (speed * world.dt - gap);
        if (!(Math.abs(shot.position[1] - expected) < 1e-5 && Math.abs(shot.velocity[1] - (v + e * speed)) < 1e-4)) {
          failures.push({ fraction, face, height: shot.position[1], v: shot.velocity[1], expected });
        }
      }
    } finally { world.destroy(); }
  }
  assert.deepEqual(failures, []);
});

gpuTest('the CCD turn guard ignores sensors added after a solid step', async device => {
  const failures = [];
  for (const fraction of [undefined, rigidMarginFraction]) for (const ccdRotation of [false, true]) {
    const world = await World.create({ device, maxBodies: 4, dt: 1 / 60, gravity: [0, 0, 0],
      ccd: { minSpeed: 0.1 }, ccdRotation, rigidMarginFraction: fraction });
    try {
      world.addBox({ fixed: true, size: [1, 1, 1], position: [0, 8, 0] });
      world.step();
      world.addBox({ fixed: true, sensor: true, size: [4, 0.02, 2], position: [0, -0.01, 0] });
      const box = world.addBox({ size: [1, 1, 1], position: [0, 0.49999, 0], reportContacts: true,
        velocity: [0, -0.3, 0], angularVelocity: [0, 0.6, 0] })!;
      const events: ContactEvent[] = [];
      world.onContact(e => events.push(e));
      for (let step = 1; step <= 4; step++) {
        world.step();
        await world.read();
        if (world.error) throw world.error;
        const expected = 0.49999 - step * 0.3 * world.dt;
        if (!(Math.abs(box.position[1] - expected) < 1e-6 && Math.abs(box.velocity[1] + 0.3) < 1e-5)) {
          failures.push({ fraction, ccdRotation, step, height: box.position[1], v: box.velocity[1], expected });
          break;
        }
      }
      assert.deepEqual(events.map(e => [e.type, e.step, e.impulse]), [['begin', 2, 0]]);
    } finally { world.destroy(); }
  }
  assert.deepEqual(failures, []);
});

// A sphere rolling into a face has a moving material anchor. With no
// friction its support point still lies on the normal through its centre.
gpuTest('rotational CCD restitution is independent of the spin axis on a frictionless sphere', async device => {
  for (const fraction of [undefined, rigidMarginFraction]) {
    const world = await World.create({ device, maxBodies: 10, dt: 1 / 60, iterations: 10, gravity: [0, 0, 0],
      ccd: { minSpeed: 2 }, ccdRotation: true, ccdDynamic: true, exactSpin: true, rigidMarginFraction: fraction });
    try {
      const radius = 0.05, speed = 50, e = 0.5, gap = 0.4;
      const axes: Vec3[] = [[100, 0, 0], [0, 0, -100], [50, -100, 80]];
      const shots = [];
      for (const order of [-1, 1]) {
        const floor = () => world.addBox({ fixed: true, size: [3, 0.02, 1], position: [2 * order, -0.01, 0],
          restitution: e, friction: 0 });
        if (order < 0) floor();
        for (const [j, w] of axes.entries()) {
          const b = world.addSphere({ radius, position: [2 * order + j - 1, radius + gap, 0],
            velocity: [0, -speed, 0], angularVelocity: w, friction: 0, restitution: e })!;
          shots.push({ b, w, order });
        }
        if (order > 0) floor();
      }
      // Same closing speed between two free spheres. Equal masses split
      // the normal impulse and both spins must survive the collision.
      const pair = [-1, 1].map((sign, i) => {
        const w = axes[i];
        const b = world.addSphere({ radius, position: [6, sign * (radius + gap / 2), 0],
          velocity: [0, -sign * speed / 2, 0], angularVelocity: w, friction: 0, restitution: e })!;
        return { b, w, sign };
      });
      world.step();
      await world.read();
      if (world.error) throw world.error;
      const expected = radius + e * (speed * world.dt - gap);
      const results = shots.map(({ b, w, order }) => ({ order, w, height: b.position[1], v: b.velocity[1],
        spinError: Math.hypot(...b.angularVelocity.map((x, i) => x - w[i])) }));
      console.log('spin bounce', JSON.stringify({ fraction, results }));
      for (const r of results) {
        assert.ok(Math.abs(r.height - expected) < 1e-5, JSON.stringify(r));
        assert.ok(Math.abs(r.v - e * speed) < 1e-4, JSON.stringify(r));
        assert.ok(r.spinError < 1e-3, JSON.stringify(r));
      }
      for (const { b, w, sign } of pair) {
        const y = sign * (radius + e * (speed * world.dt - gap) / 2);
        assert.ok(sign * b.position[1] > 0);
        assert.ok(Math.abs(b.position[1] - y) < 1e-5, JSON.stringify({ y: b.position[1], expected: y }));
        assert.ok(Math.abs(b.velocity[1] - sign * e * speed / 2) < 1e-4);
        assert.ok(Math.hypot(...b.angularVelocity.map((x, i) => x - w[i])) < 1e-3);
      }
    } finally { world.destroy(); }
  }
});

// An isolated pair should spend only the time to impact on the incoming
// path. After impact the impulse moves each ball for the remaining time.
// A common drift and gravity must not change the separation or the impulse.
gpuTest('isolated head-on CCD spheres finish their rebound within the step', async device => {
  const failures = [];
  for (const ccdRotation of [false, true]) for (const fraction of [undefined, rigidMarginFraction]) {
    const world = await World.create({ device, maxBodies: 16, dt: 1 / 60, iterations: 10, gravity: [0, -9.81, 0],
      ccd: { minSpeed: 2 }, ccdRotation, ccdDynamic: true, rigidMarginFraction: fraction });
    try {
      const dt = world.dt, radius = 0.05, e = 0.5, u = 50;
      const samples = [];
      // The lower sphere has three times the mass. Reverse which one is created first.
      for (const order of [-1, 1]) for (const [j, gap] of [0, 0.05, 0.4, 0.7].entries()) {
        const drift = order * 8;
        for (const sign of [order, -order]) {
          const density = sign < 0 ? 3 : 1;
          const y = sign * (radius + gap / 2);
          const v = drift - sign * u / 2;
          const dv = sign * (1 + e) * u * (4 - density) / 4;
          const ball = world.addSphere({ density, radius, position: [order * (j + 1) * 2, y, 0],
            velocity: [0, v, 0], friction: 0, restitution: e })!;
          samples.push({ ball, sign, gap, drift, expectedY: y + (v - 0.5 * 9.81 * dt) * dt + dv * (dt - gap / u),
            expectedV: v - 9.81 * dt + dv });
        }
      }
      world.step();
      await world.read();
      if (world.error) throw world.error;
      const results = samples.map(({ ball, ...s }) => ({ ...s, y: ball.position[1], v: ball.velocity[1] }));
      const dy = Math.max(...results.map(r => Math.abs(r.y - r.expectedY)));
      const dv = Math.max(...results.map(r => Math.abs(r.v - r.expectedV)));
      console.log('pair flight', JSON.stringify({ ccdRotation, fraction, dy, dv }));
      const miss = results.find(r => !(Math.abs(r.y - r.expectedY) < 1e-5 && Math.abs(r.v - r.expectedV) < 1e-4));
      if (miss) failures.push({ ccdRotation, fraction, ...miss });
    } finally { world.destroy(); }
  }
  assert.deepEqual(failures, []);
});

// A crossing can be shallower than the requested resting overlap. The
// end-of-step velocity still needs the impact. A gap of the same size on
// the open side, or a sensor, must never cause a premature bounce.
gpuTest('CCD restitution distinguishes late contact from a near miss inside the margin', async device => {
  const failures = [];
  for (const fraction of [undefined, rigidMarginFraction]) for (const ccdRotation of [false, true]) {
    const world = await World.create({ device, maxBodies: 20, dt: 1 / 60, gravity: [0, 0, 0],
      ccd: { minSpeed: 2 }, ccdDynamic: true, ccdRotation, rigidMarginFraction: fraction, restitutionCombine: 'max' });
    try {
      const dt = world.dt, radius = 0.05, u = 50, e = 0.5;
      const samples = [];
      for (const [i, reach] of [-0.005, -0.00004, 0.00004, 0.005, 0.00004].entries()) {
        const sensor = i === 4, x = 2 * i + 1, hit = reach > 0 && !sensor;
        const gap = u * dt - reach;
        world.addBox({ size: [1, 0.02, 1], position: [-x, -0.01, 0], fixed: true, sensor });
        const single = world.addSphere({ radius, position: [-x, radius + gap, 0], velocity: [0, -u, 0], restitution: e })!;
        samples.push({ single, reach, sensor, free: false, hit });
        world.addSphere({ radius, position: [x, -radius - gap / 2, 0], velocity: [0, u / 2, 0], sensor })!;
        const upper = world.addSphere({ radius, position: [x, radius + gap / 2, 0], velocity: [0, -u / 2, 0], restitution: e })!;
        samples.push({ single: upper, reach, sensor, free: true, hit });
      }
      world.step();
      await world.read();
      if (world.error) throw world.error;
      for (const { single, reach, sensor, free, hit } of samples) {
        const factor = (hit ? e : -1) / (free ? 2 : 1);
        const expectedY = radius + factor * reach, expectedV = factor * u;
        const y = single.position[1], v = single.velocity[1];
        if (!(Math.abs(y - expectedY) < 1e-5 && Math.abs(v - expectedV) < 1e-4)) {
          failures.push({ fraction, ccdRotation, reach, sensor, free, y, v, expectedY, expectedV });
        }
      }
    } finally { world.destroy(); }
  }
  assert.deepEqual(failures, []);
});

// The plate, movable ball and two layers must exchange load in one step.
// The bare ball on the same plate controls for drift from rigid contacts.
gpuTest('triangle cloth can move a supported sphere without losing the thin plate margin', async device => {
  const world = await World.create({ device, maxBodies: 128, maxParticles: 512, dt: 1 / 60, iterations: 10,
    rigidMarginFraction, particleMarginFraction: 0.05 });
  try {
    const plate = world.addBox({ fixed: true, position: [2, -0.01, 0], size: [12, 0.02, 5] })!;
    const balls = [0, 4].map(x => world.addSphere({ radius: 0.5, density: 10, position: [x, 0.49999, 0] })!);
    const [loaded, bare] = balls;
    const layers = [1.5, 1.9].map(y => world.addCloth(sheet(1, 6, 1.6, 0.24, y),
      { density: 0.3, selfContact: 'triangles' })!.set);
    let peak = 0, simultaneous = 0, shift = 0;
    for (let i = 1; i <= 60; i++) {
      world.step();
      await world.read();
      if (world.error) throw world.error;
      peak = Math.max(peak, ...balls.map(b => (0.5 - b.position[1]) / 0.02));
      shift = Math.max(shift, Math.hypot(loaded.position[0], loaded.position[2]));
      if (i >= 20 && i % 5 === 0) {
        const rows = (await world.solver.readContactList()).filter(c => c.lam[0] < 0);
        const mesh = rows.some(c => c.feature & (1 << 30));
        const cloth = rows.some(c => c.a >= world.solver.particleBase && c.b === loaded.index);
        const support = rows.some(c => c.a === loaded.index && c.b === plate.index);
        if (mesh && cloth && support) simultaneous++;
      }
    }
    const store = await world.readContactStorage(), mesh = await world.solver.readMeshContactCounters();
    console.log('mixed load', JSON.stringify({ peak, simultaneous, shift, loaded: loaded.position, bare: bare.position, mesh }));
    assert.equal(store.heldSteps, 0);
    assert.equal(store.overflowSteps, 0);
    assert.equal(mesh?.dropped, 0);
    assert.ok(layers.every(layer => layer.positions.every(Number.isFinite)));
    assert.ok(simultaneous > 0);
    assert.ok(shift > 0.001 && Math.hypot(bare.position[0] - 4, bare.position[2]) < 0.0001);
    assert.ok(peak <= 0.01);
    for (const b of balls) assert.ok(Math.abs(b.position[1] - 0.4999) < 0.0001);
    plate.remove();
    world.step();
    await world.read();
    if (world.error) throw world.error;
    for (const b of balls) assert.ok(b.velocity[1] < -0.1, 'removed plate still carrying load');
  } finally { world.destroy(); }
});

// Observe the actual penalty after a fresh and then a loaded step. The
// tighter stability setting must bound the floor as well as the dual ramp.
gpuTest('capped support carries only prior load and honours massPenalty and the stability limit', async device => {
  for (const [massPenalty, cap] of [[true, undefined], [true, 2.5], [false, undefined]] as const) {
    const world = await World.create({ device, maxBodies: 4, rigidMarginFraction, dt: 1 / 60, iterations: 10,
      staticFrictionFloor: true, sleep: false, stability: { contactPenaltyMass: cap } });
    try {
      world.solver.params.massPenalty = massPenalty;
      world.addBox({ fixed: true, position: [0, -0.01, 0], size: [3, 0.02, 3] });
      const ball = world.addSphere({ radius: 0.5, density: 10, position: [0, 0.49999, 0] })!;
      const k = ball.mass * 60 ** 2;
      const penalties: number[] = [];
      for (let step = 1; step <= 2; step++) {
        world.step();
        await world.read();
        if (world.error) throw world.error;
        const rows = await world.solver.readContactList();
        assert.equal(rows.length, 1);
        assert.ok(rows[0].lam[0] < 0);
        penalties.push(rows[0].pen[0] / k);
      }
      const [fresh, loaded] = penalties;
      console.log('support penalties', JSON.stringify({ massPenalty, cap, fresh, loaded }));
      assert.ok(fresh < 1.1, 'fresh impact stiffened');
      if (!massPenalty) assert.ok(loaded < 1);
      else if (cap) assert.ok(Math.abs(loaded - cap) < 1e-5);
      else assert.ok(loaded > 20 && loaded < 33);
    } finally { world.destroy(); }
  }
});

// A separating support can have zero force and still resist the gravity
// update through its old penalty. Four points on a box magnify that error.
gpuTest('capped supports let spheres and boxes lift off at the free-flight speed', async device => {
  for (const [hz, positionPrecision] of [
    [30, 'f32'], [60, 'f32'], [120, 'f32'], [240, 'f32'], [60, 'compensated'], [60, 'displacement'],
  ] as const) {
    const dt = 1 / hz, g = 9.81;
    const world = await World.create({ device, maxBodies: 24, dt, iterations: 10, gravity: [0, -g, 0],
      rigidMarginFraction, sleep: false, positionPrecision });
    try {
      const cases: { body: Body; kick: number }[] = [];
      for (const box of [false, true]) for (const kick of [0.11, g * dt + 0.006, 1, 5]) {
        const x = cases.length * 3 - 10;
        world.addBox({ fixed: true, position: [x, -0.01, 0], size: [2, 0.02, 2] });
        const opts = { density: 10, position: [x, 0.49999, 0] as Vec3 };
        const body = box ? world.addBox({ ...opts, size: [1, 1, 1] })! : world.addSphere({ ...opts, radius: 0.5 })!;
        cases.push({ body, kick });
      }
      for (let i = 0; i < 10; i++) world.step();
      await world.read();
      if (world.error) throw world.error;
      const expected = cases.map(({ body, kick }) => {
        body.applyImpulse([0, kick * body.mass, 0]);
        return Math.max(0, body.velocity[1] + kick - g * dt);
      });
      world.step();
      await world.read();
      if (world.error) throw world.error;
      const errors = cases.map(({ body }, i) => Math.abs(body.velocity[1] - expected[i]));
      console.log('lift off', JSON.stringify({ hz, positionPrecision, maxError: Math.max(...errors) }));
      for (const [i, { body, kick }] of cases.entries()) {
        assert.ok(errors[i] < 0.0005, `${body.shape} at ${hz} Hz, kick ${kick}: ${body.velocity[1]} vs ${expected[i]}`);
        if (expected[i] === 0) assert.ok(Math.abs(body.position[1] - 0.5) < 0.0002);
        else assert.ok(body.position[1] > 0.5);
      }
    } finally { world.destroy(); }
  }
});

// Replay the 100 mm steel bodies against an unobstructed reference with
// exactly the same start velocity. The plate is still there on the way down.
gpuTest('CCD lift-off follows the unimpeded arc and still lands on the thin plate', async device => {
  const world = await World.create({ device, maxBodies: 10, dt: 1 / 60, iterations: 10, rigidMarginFraction,
    ccd: { minSpeed: 0.1 }, sleep: false, gravity: [0, -9.81, 0] });
  try {
    world.addBox({ fixed: true, size: [0.65, 0.02, 0.37], position: [0, -0.01, 0] });
    const bodies = [
      world.addSphere({ position: [-0.08, 0.04999, 0], radius: 0.05, density: 7800 })!,
      world.addBox({ position: [0.08, 0.04999, 0], size: [0.1, 0.1, 0.1], density: 7800 })!,
    ];
    for (let i = 0; i < 20; i++) world.step();
    await world.read();
    if (world.error) throw world.error;
    const free = bodies.map((body, j) => world.addSphere({ radius: 0.05, density: 7800,
      position: [-1 - j, body.position[1], 0], velocity: [0, body.velocity[1] + 1, 0] })!);
    for (const body of bodies) body.applyImpulse([0, body.mass, 0]);
    let error = 0, depth = 0;
    for (let step = 1; step <= 14; step++) {
      world.step();
      await world.read();
      if (world.error) throw world.error;
      for (const [j, body] of bodies.entries()) {
        if (step <= 11) error = Math.max(error, Math.abs(body.position[1] - free[j].position[1]));
        else depth = Math.max(depth, 0.05 - body.position[1]);
      }
    }
    console.log('return flight', JSON.stringify({ error, depth }));
    assert.ok(error < 0.00001);
    assert.ok(depth > 0 && depth < 0.0002);
    for (const body of bodies) assert.ok(Math.abs(body.position[1] - 0.0499) < 0.00005);
  } finally { world.destroy(); }
});
