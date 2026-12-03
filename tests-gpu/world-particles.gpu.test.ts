// Particles, distance constraints, attachments and kinematic targets through the public World API
// only (D1-7, docs/DEFORMABLES_DESIGN.md §9), headless on Dawn: the analytic and D1-6 cases the
// solver-level tests hold (tests-gpu/distance, particle-collision and targets .gpu.test.ts) as a
// user would build them, the lifecycle (slots reused with nothing left behind), contact events,
// the raycast, and the particle-sheet example's scene.

import assert from 'node:assert/strict';
import { buildParticleSheet, at, BLOCK, SHEET, SPHERE, WORLD } from '../examples/particle-sheet-scene.ts';
import { type ContactEvent, type ParticleSet, type Vec3, Body, World } from '../src/lib/index.ts';
import { gpuTest } from './device.ts';

const dist = (a: ArrayLike<number>, b: ArrayLike<number>) => Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);
const particle = (set: ParticleSet, i: number, field: 'positions' | 'velocities' = 'positions'): Vec3 => {
  const all = set[field];
  return [all[3 * i], all[3 * i + 1], all[3 * i + 2]];
};
const steps = (world: World, n: number) => {
  for (let k = 0; k < n; k++) world.step();
};

gpuTest('world particles: a hanging chain of alternating stiffness settles to its analytic extensions', async (device) => {
  // tests-gpu/distance.gpu.test.ts's chain through World: a pinned particle and six of 1 kg below
  // it, 1 m apart, stiffness alternately 1e3 / 1e4 N/m, 10 iterations, g = 10, 20 s
  const world = await World.create({ device, maxBodies: 1, maxParticles: 7, gravity: [0, -10, 0], iterations: 10 });
  const positions = Array.from({ length: 7 }, (_, i) => [0, 10 - i, 0]).flat();
  const chain = world.addParticles({ positions, masses: [0, 1, 1, 1, 1, 1, 1], radius: 0.05 })!;
  const k = [1e3, 1e4, 1e3, 1e4, 1e3, 1e4];
  k.forEach((stiffness, i) => world.addDistanceConstraints(chain, [i, i + 1], { stiffness }));
  steps(world, 1200);
  await world.read();
  let worst = 0;
  for (let i = 0; i < 6; i++) {
    const expected = (10 * (6 - i)) / k[i];
    const ext = dist(particle(chain, i), particle(chain, i + 1)) - 1;
    worst = Math.max(worst, Math.abs(ext - expected) / expected);
  }
  console.log(`World chain: extensions within ${worst.toExponential(2)} (relative) of analytic`);
  // The solver-level test's bound (f32 positions near y = 4..10 hold the stiff extensions to a few 1e-4)
  assert.ok(worst < 5e-4, `extension error ${worst}`);
  assert.deepEqual(particle(chain, 0), [0, 10, 0], 'the pinned particle stays');
  world.destroy();
});

gpuTest('world particles: a hard chain released horizontally keeps its lengths at 5 iterations', async (device) => {
  // The solver-level case (GPU colours' bounds: 0.035 overall, 0.015 in the last 5 s)
  const world = await World.create({ device, maxBodies: 1, maxParticles: 7, iterations: 5 });
  const chain = world.addParticles({ positions: Array.from({ length: 7 }, (_, i) => [i, 10, 0]).flat(), masses: [0, 1, 1, 1, 1, 1, 1], radius: 0.05 })!;
  world.addDistanceConstraints(chain, [[0, 1], [1, 2], [2, 3], [3, 4], [4, 5], [5, 6]], { stiffness: 'hard' });
  let worst = 0;
  let late = 0;
  for (let f = 0; f < 600; f++) {
    world.step();
    await world.read();
    const p = chain.positions;
    assert.ok(p.every(Number.isFinite), `finite at step ${f}`);
    for (let i = 0; i < 6; i++) {
      const err = Math.abs(dist(p.subarray(3 * i), p.subarray(3 * i + 3)) - 1);
      worst = Math.max(worst, err);
      if (f >= 300) late = Math.max(late, err);
    }
  }
  console.log(`World hard chain: largest length error ${worst.toExponential(2)}, ${late.toExponential(2)} in the last 5 s`);
  assert.ok(worst < 0.035, `largest length error ${worst}`);
  assert.ok(late < 0.015, `largest length error in the last 5 s ${late}`);
  world.destroy();
});

gpuTest('world particles: a particle comes to rest on a box, read back with the box from the same step, and slides at μg', async (device) => {
  const world = await World.create({ device, maxBodies: 4, maxParticles: 2 });
  world.addBox({ size: [40, 1, 4], position: [0, -0.5, 0], fixed: true });
  const crate = world.addBox({ size: [0.5, 0.5, 0.5], position: [0, 0.25, 0] })!;
  const resting = world.addParticles({ positions: [0, 0.6, 0], radius: 0.05 })!;
  steps(world, 120);
  await world.read();
  // One readback: the particle and the box it rests on, from the same step
  const gap = particle(resting, 0)[1] - (crate.position[1] + 0.25);
  console.log(`World particle on a box: centre ${gap.toExponential(3)} m above its top (radius 0.05), speed ${Math.hypot(...particle(resting, 0, 'velocities')).toExponential(2)} m/s`);
  assert.ok(Math.abs(gap - 0.05) < 0.01, `rests at its radius less the margin: ${gap}`);
  assert.ok(Math.hypot(...particle(resting, 0, 'velocities')) < 1e-2, 'at rest');
  world.destroy();

  for (const mu of [0.1, 0.3, 0.6]) {
    const w = await World.create({ device, maxBodies: 1, maxParticles: 1 });
    w.addBox({ size: [40, 1, 4], position: [0, -0.5, 0], fixed: true, friction: mu });
    const slider = w.addParticles({ positions: [-15, 0.1, 0], velocities: [4, 0, 0], radius: 0.1, friction: mu })!;
    const pts: number[][] = [];
    for (let s = 1; s <= 90; s++) {
      w.step();
      await w.read();
      const v = particle(slider, 0, 'velocities')[0];
      if (v > 0.3 && v < 3.9) pts.push([s / 60, v]);
    }
    const n = pts.length;
    const [sx, sy, sxx, sxy] = pts.reduce((a, q) => [a[0] + q[0], a[1] + q[1], a[2] + q[0] * q[0], a[3] + q[0] * q[1]], [0, 0, 0, 0]);
    const decel = -(n * sxy - sx * sy) / (n * sxx - sx * sx);
    const g = -w.gravity[1];
    const rel = decel / (mu * g) - 1;
    console.log(`World particle μ ${mu}: deceleration ${decel.toFixed(5)} m/s² over ${n} steps, μg ${(mu * g).toFixed(5)}, relative error ${rel.toExponential(2)}`);
    assert.ok(Math.abs(rel) < 5e-3, `μ ${mu}: ${decel}`);
    w.destroy();
  }
});

gpuTest('world targets: a sheet hard-attached by a corner to a target on a circle tracks it within the D1-6 bound at 2 and 4 steps a frame', async (device) => {
  // A 4 × 4 sheet (0.25 m, 0.1 kg each, hard structural constraints) hangs at rest by a corner
  // (its diagonal vertical) from a target on a 0.5 m circle at one turn a second (π m/s), set once
  // per 60 Hz frame. The D1-6 bound for a hard attachment is 2 cm (measured 1.06 and 1.23 cm on a
  // chain; DEFORMABLES_DESIGN §4)
  for (const dt of [1 / 120, 1 / 240]) {
    const world = await World.create({ device, maxBodies: 1, maxParticles: 16, maxTargets: 1, dt });
    const centre: Vec3 = [0, 6, 0];
    const goal = (time: number): Vec3 => [centre[0] + 0.5 * Math.cos(2 * Math.PI * time), centre[1], centre[2] + 0.5 * Math.sin(2 * Math.PI * time)];
    const positions: number[] = [];
    const h = 0.25 / Math.SQRT2;
    for (let j = 0; j < 4; j++) for (let i = 0; i < 4; i++) positions.push(goal(0)[0] + h * (i - j), 6 - h * (i + j), 0);
    const sheet = world.addParticles({ positions, mass: 0.1, radius: 0.03 })!;
    const pairs: [number, number][] = [];
    for (let j = 0; j < 4; j++) for (let i = 0; i < 4; i++) {
      if (i < 3) pairs.push([4 * j + i, 4 * j + i + 1]);
      if (j < 3) pairs.push([4 * j + i, 4 * j + i + 4]);
    }
    world.addDistanceConstraints(sheet, pairs, { stiffness: 'hard' });
    const target = world.addTarget({ position: goal(0) })!;
    world.attach(sheet, 0, target);
    let lag = 0;
    let swing = 0;
    for (let frame = 1; frame <= 120; frame++) {
      target.set({ position: goal(frame / 60) });
      world.update(1 / 60);
      if (frame % 10) continue;
      await world.read();
      assert.ok(sheet.positions.every(Number.isFinite), 'finite');
      lag = Math.max(lag, dist(particle(sheet, 0), goal(frame / 60)));
      swing = Math.max(swing, dist(particle(sheet, 15), [positions[45], positions[46], positions[47]]));
    }
    const perFrame = Math.round(1 / 60 / dt);
    console.log(`World sheet on a circling target, ${perFrame} steps a frame: lag ${lag.toExponential(3)} m`);
    assert.equal(world.stepCount, 120 * perFrame, 'the frames ran their steps');
    assert.ok(lag < 2e-2, `${perFrame} steps a frame: lag ${lag}`);
    assert.ok(swing > 0.3, `the sheet is carried round (far corner moved ${swing} m)`);
    world.destroy();
  }
});

gpuTest('world targets: target.drive(body) pushes a box as Body.moveTo does', async (device) => {
  const paddleAt = (time: number): Vec3 => [-1 + Math.min(time, 1.5), 0.3, 0];
  const run = async (driven: boolean) => {
    const world = await World.create({ device, maxBodies: 4, maxTargets: 1, dt: 1 / 120 });
    world.addBox({ size: [20, 1, 20], position: [0, -0.5, 0], fixed: true });
    const paddle = world.addBox({ size: [0.3, 0.6, 1], position: paddleAt(0), fixed: true })!;
    const box = world.addBox({ size: [0.5, 0.5, 0.5], position: [0, 0.25, 0] })!;
    const target = world.addTarget({ position: paddleAt(0) })!;
    if (driven) target.drive(paddle);
    for (let frame = 1; frame <= 120; frame++) {
      if (driven) target.set({ position: paddleAt(frame / 60) });
      else paddle.moveTo(paddleAt(frame / 60));
      world.update(1 / 60);
    }
    await world.read();
    const out = { box: box.position, paddle: paddle.position, paddleSpeed: Math.hypot(...paddle.velocity), driven: target.driven };
    world.destroy();
    return out;
  };
  const a = await run(true);
  const b = await run(false);
  const d = dist(a.box, b.box);
  console.log(`World paddle: box at x ${a.box[0].toFixed(4)} (moveTo ${b.box[0].toFixed(4)}), difference ${d.toExponential(2)} m`);
  assert.ok(a.box[0] > 0.4, `the box was pushed (${a.box[0]})`);
  assert.ok(dist(a.paddle, paddleAt(2)) < 1e-5, 'the paddle ends at the target');
  assert.ok(a.paddleSpeed < 1e-3, 'and stops there');
  assert.ok(d < 1e-3, `drive vs moveTo ${d}`);
});

gpuTest('world targets: a teleport moves an attached particle across without a spike; an ordinary set of the same size closes within the step', async (device) => {
  const run = async (teleport: boolean) => {
    const world = await World.create({ device, maxBodies: 1, maxParticles: 1, maxTargets: 1, dt: 1 / 120 });
    const p = world.addParticles({ positions: [0, 4, 0], radius: 0.05 })!;
    const target = world.addTarget({ position: [0, 4, 0] })!;
    world.attach(p, 0, target);
    steps(world, 30);
    target.set({ position: [0.5, 4, 0] }, { teleport });
    let speed = 0;
    let gap = 0;
    for (let s = 0; s < 5; s++) {
      world.step();
      await world.read();
      speed = Math.max(speed, Math.hypot(...particle(p, 0, 'velocities')));
      if (s === 0) gap = dist(particle(p, 0), [0.5, 4, 0]);
    }
    steps(world, 595);
    await world.read();
    const settled = dist(particle(p, 0), [0.5, 4, 0]);
    world.destroy();
    return { speed, gap, settled };
  };
  const jump = await run(true);
  const move = await run(false);
  console.log(`World teleport 0.5 m: peak speed ${jump.speed.toExponential(3)} m/s, gap after the step ${jump.gap.toExponential(3)} m, after 5 s ${jump.settled.toExponential(3)} m; ordinary set: peak speed ${move.speed.toExponential(3)} m/s, gap ${move.gap.toExponential(3)} m`);
  // The D1-6 bounds (measured 0.72 m/s and 1.5 mm after 5 s on the solver)
  assert.ok(jump.speed < 1.5, `teleport: peak speed ${jump.speed}`);
  assert.ok(jump.gap > 0.4, `teleport: not closed in one step (${jump.gap})`);
  assert.ok(jump.settled < 5e-3, `teleport: recovered after 5 s (${jump.settled})`);
  assert.ok(move.gap < 1e-2, `ordinary set: closed within the step (${move.gap})`);
  assert.ok(move.speed > 40, `ordinary set: at the speed of the move (${move.speed})`);
});

gpuTest('world particles lifecycle: removed sets, constraints, attachments and target links leave nothing on reused slots', async (device) => {
  const world = await World.create({ device, maxBodies: 4, maxParticles: 6, maxTargets: 1 });
  // A: three particles on a hard chain from a world point, its end held to a target
  const a = world.addParticles({ positions: [0, 5, 0, 0, 4.5, 0, 0, 4, 0], radius: 0.05 })!;
  const chain = world.addDistanceConstraints(a, [[0, 1], [1, 2]], { stiffness: 'hard' });
  const hook = world.attach(a, 0, [0, 5, 0]);
  const target = world.addTarget({ position: [0, 4, 0] })!;
  const held = world.attach(a, 2, target);
  const b = world.addParticles({ positions: [5, 5, 0, 5, 4.5, 0, 5, 4, 0], radius: 0.05 })!;
  assert.equal(world.addParticles({ positions: [0, 0, 0], radius: 0.05 }), null, 'full');
  steps(world, 30);
  await world.read();
  // Hard rows build their multipliers over steps: 30 steps in, the chain sags millimetres (a fall would be 0.25 m)
  assert.ok(dist(particle(a, 2), [0, 4, 0]) < 2e-2, 'A hangs held');
  a.remove();
  assert.deepEqual([chain.holding, hook.holding, held.holding, target.alive], [false, false, false, true], 'A\'s constraints and attachments went with it; the target stays');
  // C takes A's slots, free: it must fall as nothing holds it, whatever the target does
  const c = world.addParticles({ positions: [10, 5, 0, 10, 4.5, 0, 10, 4, 0], radius: 0.05 })!;
  assert.equal(c.offset, a.offset, 'A\'s slots');
  const n = 30;
  for (let f = 1; f <= n; f++) {
    target.set({ position: [0, 4 + f / 10, 0] });
    world.step();
  }
  await world.read();
  // Implicit Euler from rest: n steps fall g·dt²·n(n+1)/2
  const fall = 9.81 * (1 / 60) ** 2 * (n * (n + 1)) / 2;
  let worst = 0;
  for (let i = 0; i < 3; i++) worst = Math.max(worst, dist(particle(c, i), [10, 5 - 0.5 * i - fall, 0]));
  console.log(`World reused particle slots: free fall within ${worst.toExponential(2)} m`);
  assert.ok(worst < 1e-3, `C falls freely: ${worst}`);
  assert.ok(dist(particle(b, 0), [5, 5, 0]) > 0.5, 'B, never held, falls too');
  // Constraints placed and removed again and again stay within the table
  for (let round = 0; round < 20; round++) {
    const d = world.addDistanceConstraints(c, [[0, 1], [1, 2]], { stiffness: 1e3 });
    world.step();
    d.remove();
  }
  c.remove();
  b.remove();
  const full = world.addParticles({ positions: Array.from({ length: 18 }, () => 0), radius: 0.05 });
  assert.ok(full && full.offset === 0, 'the whole region again');
  world.step();
  world.destroy();
});

gpuTest('world particles lifecycle: removing a body removes the constraints and attachments on it and stops its drive before its slot is reused', async (device) => {
  const world = await World.create({ device, maxBodies: 3, maxParticles: 2, maxTargets: 1 });
  const hook = world.addBox({ size: [0.2, 0.2, 0.2], position: [0, 5, 0], fixed: true })!;
  const ps = world.addParticles({ positions: [0, 4, 0, 1, 4, 0], radius: 0.05 })!;
  const rope = world.addDistanceConstraints([[{ body: hook, anchor: [0, -0.1, 0] }, { set: ps, index: 0 }]], { stiffness: 'hard' });
  const ball = world.attach(ps, 1, hook);
  const paddle = world.addBox({ size: [0.2, 0.2, 0.2], position: [3, 1, 0], fixed: true })!;
  const target = world.addTarget({ position: [3, 1, 0] })!;
  target.drive(paddle);
  steps(world, 30);
  await world.read();
  assert.ok(particle(ps, 0)[1] > 4 - 2e-2 && particle(ps, 1)[1] > 4 - 2e-2, 'held by the hook');
  hook.remove();
  paddle.remove();
  assert.deepEqual([rope.holding, ball.holding, target.driven], [false, false, []]);
  // New fixed boxes take the removed bodies' slots; the target moves on
  const one = world.addBox({ size: [0.2, 0.2, 0.2], position: [-3, 1, 0], fixed: true })!;
  const two = world.addBox({ size: [0.2, 0.2, 0.2], position: [-6, 1, 0], fixed: true })!;
  assert.deepEqual([one.index, two.index].sort(), [hook.index, paddle.index].sort(), 'the slots reused');
  for (let f = 1; f <= 30; f++) {
    target.set({ position: [3 + f / 10, 1, 0] });
    world.step();
  }
  await world.read();
  assert.deepEqual([one.position, two.position], [[-3, 1, 0], [-6, 1, 0]], 'neither driven by the old link');
  assert.ok(particle(ps, 0)[1] < 3.5 && particle(ps, 1)[1] < 3.5, 'the particles fall, held by nothing');
  world.destroy();
});

gpuTest('world particles: contact events report rigid pairs only, never a particle; the raycast passes through particles', async (device) => {
  const world = await World.create({ device, maxBodies: 4, maxParticles: 8 });
  world.addBox({ size: [10, 1, 10], position: [0, -0.5, 0], fixed: true });
  const crate = world.addBox({ size: [1, 1, 1], position: [0, 0.6, 0], reportContacts: true })!;
  const rain = world.addParticles({ positions: Array.from({ length: 8 }, (_, i) => [-0.35 + 0.1 * i, 1.5, 0]).flat(), radius: 0.05 })!;
  const events: ContactEvent[] = [];
  world.onContact((e) => events.push(e));
  steps(world, 90);
  await world.read();
  const on = rain.positions.filter((_, k) => k % 3 === 1).every((y) => y > 1);
  assert.ok(on, 'the particles landed on the reporting crate');
  assert.ok(events.length > 0 && events.every((e) => e.a instanceof Body && e.b instanceof Body), 'events, every one between bodies');
  assert.deepEqual([...new Set(events.map((e) => [e.a, e.b].includes(crate)))], [true]);
  assert.equal(events.filter((e) => e.type === 'begin').length, 1, 'one begin: the crate on the ground');
  // Straight down through a particle onto the crate below it
  const top = particle(rain, 3);
  const hit = await world.raycast([top[0], 3, top[2]], [0, -1, 0]);
  const crateTop = crate.position[1] + 0.5;
  assert.ok(hit && hit.body === crate && Math.abs(hit.distance - (3 - crateTop)) < 2e-3, `the crate's top, not the particle (${hit?.distance}, crate top ${crateTop})`);
  world.destroy();
});

gpuTest('particle-sheet example: its scene runs 600 steps through World, finite, on the shapes and held where it is pinned and attached', async (device) => {
  const world = await World.create({ device, ...WORLD });
  const scene = buildParticleSheet(world);
  const pinned = particle(scene.sheet, at(0, 0));
  const { n, spacing, radius } = SHEET;
  // How far a particle's centre is outside where it would rest on the shape (radius less the 1 cm
  // contact margin): negative is deeper. The block's is the largest axis distance (exact on its faces)
  const rest = radius - 0.01;
  const sphereGap = (q: Vec3) => dist(q, SPHERE.position) - SPHERE.radius - rest;
  const blockGap = (q: Vec3) => Math.max(...[0, 1, 2].map((a) => Math.abs(q[a] - BLOCK.position[a]) - BLOCK.size[a] / 2)) - rest;
  let stretch = 0;
  let lag = 0;
  let below = Infinity;
  let sphere = Infinity;
  let block = Infinity;
  let onBlock = 0;
  for (let frame = 1; frame <= 300; frame++) {
    scene.frame(frame / 60);
    world.update(1 / 60);
    if (frame % 5) continue;
    await world.read();
    const p = scene.sheet.positions;
    assert.ok(p.every(Number.isFinite), `finite at frame ${frame}`);
    assert.deepEqual(particle(scene.sheet, at(0, 0)), pinned, 'the pinned corner stays');
    lag = Math.max(lag, dist(particle(scene.sheet, at(n - 1, 0)), scene.targetAt(frame / 60)));
    onBlock = 0;
    for (let j = 0; j < n; j++) for (let i = 0; i < n; i++) {
      const q = particle(scene.sheet, at(i, j));
      below = Math.min(below, q[1]);
      sphere = Math.min(sphere, sphereGap(q));
      block = Math.min(block, blockGap(q));
      if (blockGap(q) < 1e-2) onBlock++;
      if (i + 1 < n) stretch = Math.max(stretch, dist(q, particle(scene.sheet, at(i + 1, j))) / spacing - 1);
      if (j + 1 < n) stretch = Math.max(stretch, dist(q, particle(scene.sheet, at(i, j + 1))) / spacing - 1);
    }
  }
  console.log(`particle-sheet scene, 600 steps: attached-corner lag ${lag.toExponential(3)} m, largest structural stretch ${(100 * stretch).toFixed(2)}%, lowest particle y ${below.toFixed(4)}, deepest past resting contact: sphere ${(-100 * sphere).toFixed(2)} cm, block ${(-100 * block).toFixed(2)} cm; ${onBlock} particles on the block at the end`);
  assert.equal(world.stepCount, 600);
  assert.ok(lag < 2e-2, `the attached corner follows the target (${lag})`);
  assert.ok(stretch < 0.1, `structural stretch ${stretch}`);
  assert.ok(below > 0, `above the ground (${below})`);
  // Vertex-only contact and no continuous collision: within 2 cm of resting depth, never through
  assert.ok(sphere > -2e-2, `on the sphere, not in it (${sphere})`);
  assert.ok(block > -2e-2, `on the block, not in it (${block})`);
  assert.ok(onBlock > 0, 'some of the sheet lies on the block');
  world.destroy();
});
