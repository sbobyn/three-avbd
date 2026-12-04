// Pins (D2-2, docs/SKELETON_COUPLING_DESIGN.md §5.1 and §9.2 case 7) through the public World API,
// headless on Dawn: a particle attached with `stiffness: 'pin'` has mass 0 and its target moves it,
// so it lies on the target's pose applied to its point at the end of every step (no lag, where a
// hard attachment trails by about a centimetre); a sheet hangs from a row of pins and follows it;
// a teleport moves the pins with no velocity and the sheet with no spike; removing the pin gives
// the particle its mass back and it falls freely; a reused slot is never driven; and pins on a
// target group's members (D2-1) follow its poses.

import assert from 'node:assert/strict';
import { J_RA, JOINT_FLOATS } from '../src/avbd3d/gpu/layout.ts';
import { type ParticleSet, type Target, type Vec3, World } from '../src/lib/index.ts';
import { gpuTest } from './device.ts';

const dist = (a: ArrayLike<number>, b: ArrayLike<number>) => Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);
const particle = (set: ParticleSet, i: number, field: 'positions' | 'velocities' = 'positions'): Vec3 => {
  const all = set[field];
  return [all[3 * i], all[3 * i + 1], all[3 * i + 2]];
};
const steps = (world: World, n: number) => {
  for (let k = 0; k < n; k++) world.step();
};
const f32 = (v: Vec3): Vec3 => [Math.fround(v[0]), Math.fround(v[1]), Math.fround(v[2])];

/** A `cols` × `rows` sheet in the x-y plane, top row at `top` (row 0), spacing `h`, hard structural constraints. */
function sheet(world: World, cols: number, rows: number, top: Vec3, h: number, mass: number): ParticleSet {
  const positions: number[] = [];
  for (let j = 0; j < rows; j++) for (let i = 0; i < cols; i++) positions.push(top[0] + h * i, top[1] - h * j, top[2]);
  const set = world.addParticles({ positions, mass, radius: 0.02 })!;
  const pairs: [number, number][] = [];
  for (let j = 0; j < rows; j++) for (let i = 0; i < cols; i++) {
    if (i < cols - 1) pairs.push([cols * j + i, cols * j + i + 1]);
    if (j < rows - 1) pairs.push([cols * j + i, cols * j + i + cols]);
  }
  world.addDistanceConstraints(set, pairs, { stiffness: 'hard' });
  return set;
}

gpuTest('world pins: a pinned sheet corner on a target circling at π m/s lies on the target every step at 1, 2 and 4 steps a frame', async (device) => {
  // §9.2 case 7 on the D1-7 lag case (tests-gpu/world-particles.gpu.test.ts: a hard attachment
  // trails by 1.1 cm at 2 steps a frame): a 4 × 4 sheet (0.25 m, 0.1 kg each) hangs by a pinned
  // corner from a target on a 0.5 m circle at one turn a second, set once per 60 Hz frame. Every
  // step's readback is compared with the target's pose at that step (the frame's two poses,
  // linear in position at the step's fraction, as f32) applied to the pin's point
  const centre: Vec3 = [0, 3, 0];
  const goal = (time: number): Vec3 => [centre[0] + 0.5 * Math.cos(2 * Math.PI * time), centre[1], centre[2] + 0.5 * Math.sin(2 * Math.PI * time)];
  for (const perFrame of [1, 2, 4]) {
    const world = await World.create({ device, maxBodies: 1, maxParticles: 16, maxTargets: 1, dt: 1 / 60 / perFrame });
    const s = sheet(world, 4, 4, goal(0), 0.25, 0.1);
    const target = world.addTarget({ position: goal(0) })!;
    const pin = world.attach(s, 0, target, { stiffness: 'pin' });
    assert.deepEqual(pin.local, [0, 0, 0], 'held where it is');
    let error = 0;
    let swing = 0;
    for (let frame = 1; frame <= 60; frame++) {
      const from = f32(goal((frame - 1) / 60));
      const to = f32(goal(frame / 60));
      target.set({ position: goal(frame / 60) });
      for (let k = 0; k < perFrame; k++) {
        const t = (k + 1) / perFrame;
        world.step({ targetFraction: t });
        await world.read();
        const expected = [0, 1, 2].map((c) => from[c] + (to[c] - from[c]) * t);
        error = Math.max(error, dist(particle(s, 0), expected));
      }
      assert.ok(s.positions.every(Number.isFinite), 'finite');
      swing = Math.max(swing, dist(particle(s, 15), [0.5 + 0.75, 3 - 0.75, 0]));
    }
    console.log(`World pin on a circling target, ${perFrame} step(s) a frame: largest distance from the target ${error.toExponential(3)} m over ${60 * perFrame} steps`);
    assert.equal(world.stepCount, 60 * perFrame);
    // f32 positions near 3 m are 2.4e-7 apart: the pin is on the target to a few of them
    assert.ok(error < 1e-6, `${perFrame} steps a frame: pin error ${error}`);
    assert.ok(swing > 0.3, `the sheet is carried round (far corner moved ${swing} m)`);
    world.destroy();
  }
});

gpuTest('world pins: a sheet hung from a row of pins (one batch attach) follows its target, carried and turned, and swings about straight below it', async (device) => {
  // An 8 × 8 sheet (0.1 m, 0.02 kg each) hanging from its top row, pinned as one Attachment to a
  // target that moves 1 m along x and turns an eighth of a turn about y over two seconds (smoothly,
  // from rest to rest), then holds still for four. Nothing damps the sheet, so it swings on: it
  // follows if, averaged over the last three seconds (about two swings), it hangs straight below
  const world = await World.create({ device, maxBodies: 1, maxParticles: 64, maxTargets: 1, dt: 1 / 120 });
  const s = sheet(world, 8, 8, [-0.35, 2, 0], 0.1, 0.02);
  const target = world.addTarget({ position: [0, 2, 0] })!;
  const top = Array.from({ length: 8 }, (_, i) => i);
  const row = world.attach(s, top, target, { stiffness: 'pin' });
  assert.equal(row.count, 8);
  steps(world, 120);
  const pose = (time: number) => {
    const x = Math.min(time / 2, 1);
    const u = x * x * x * (10 - 15 * x + 6 * x * x);
    const angle = (Math.PI / 4) * u;
    return { position: [u, 2, 0] as Vec3, rotation: [0, Math.sin(angle), 0, Math.cos(angle)] as [number, number, number, number] };
  };
  const rotate = (q: number[], v: Vec3): Vec3 => {
    // v + 2w (q × v) + 2 q × (q × v)
    const [x, y, z, w] = q;
    const t = [2 * (y * v[2] - z * v[1]), 2 * (z * v[0] - x * v[2]), 2 * (x * v[1] - y * v[0])];
    return [v[0] + w * t[0] + (y * t[2] - z * t[1]), v[1] + w * t[1] + (z * t[0] - x * t[2]), v[2] + w * t[2] + (x * t[1] - y * t[0])];
  };
  let error = 0;
  const mean = new Float64Array(16);
  let frames = 0;
  let swing = 0;
  for (let frame = 1; frame <= 360; frame++) {
    target.set(pose(frame / 60));
    world.update(1 / 60);
    await world.read();
    const p = pose(frame / 60);
    for (const [k, i] of top.entries()) {
      const r = rotate(p.rotation, row.locals[k]);
      error = Math.max(error, dist(particle(s, i), [p.position[0] + r[0], p.position[1] + r[1], p.position[2] + r[2]]));
    }
    if (frame <= 180) continue;
    // Each bottom particle's horizontal offset from its column's pin
    for (let i = 0; i < 8; i++) {
      const a = particle(s, i);
      const b = particle(s, 56 + i);
      mean[2 * i] += b[0] - a[0];
      mean[2 * i + 1] += b[2] - a[2];
      swing = Math.max(swing, Math.hypot(b[0] - a[0], b[2] - a[2]));
    }
    frames++;
  }
  assert.ok(s.positions.every(Number.isFinite), 'finite');
  let hang = 0;
  for (let i = 0; i < 8; i++) hang = Math.max(hang, Math.hypot(mean[2 * i], mean[2 * i + 1]) / frames);
  console.log(`World sheet on a row of pins: pins within ${error.toExponential(3)} m of their points each frame; bottom row swinging up to ${swing.toExponential(3)} m from straight below, ${hang.toExponential(3)} m on average over the last 3 s`);
  assert.ok(error < 1e-6, `pins on the target (${error})`);
  assert.ok(hang < 5e-2, `the sheet hangs below its pins on average (${hang})`);
  world.destroy();
});

gpuTest('world pins: a teleport puts the pins on the new pose at rest and moves the sheet with no velocity spike; an ordinary set of the same move does not', async (device) => {
  const run = async (teleport: boolean) => {
    const world = await World.create({ device, maxBodies: 1, maxParticles: 16, maxTargets: 1, dt: 1 / 120 });
    const s = sheet(world, 4, 4, [-0.375, 4, 0], 0.25, 0.1);
    const target = world.addTarget({ position: [0, 4, 0] })!;
    world.attach(s, [0, 1, 2, 3], target, { stiffness: 'pin' });
    steps(world, 240);
    target.set({ position: [0.5, 4, 0] }, { teleport });
    world.step();
    await world.read();
    const pinGap = Math.max(...[0, 1, 2, 3].map((i) => dist(particle(s, i), [-0.375 + 0.25 * i + 0.5, 4, 0])));
    const pinSpeed = Math.max(...[0, 1, 2, 3].map((i) => Math.hypot(...particle(s, i, 'velocities'))));
    // The sheet's peak speed over the jump's step and the four after it (a spike), and over a second
    let spike = 0;
    let clothSpeed = 0;
    for (let k = 0; k < 120; k++) {
      if (k) {
        world.step();
        await world.read();
      }
      for (let i = 4; i < 16; i++) clothSpeed = Math.max(clothSpeed, Math.hypot(...particle(s, i, 'velocities')));
      if (k < 5) spike = clothSpeed;
    }
    assert.ok(s.positions.every(Number.isFinite), 'finite');
    world.destroy();
    return { pinGap, pinSpeed, spike, clothSpeed };
  };
  const jump = await run(true);
  const move = await run(false);
  console.log(`World pins teleported 0.5 m: pins ${jump.pinGap.toExponential(2)} m from the pose at ${jump.pinSpeed.toExponential(2)} m/s; sheet peak speed ${jump.spike.toExponential(3)} m/s over 5 steps, ${jump.clothSpeed.toExponential(3)} m/s over 1 s. Ordinary set: pins at ${move.pinSpeed.toExponential(3)} m/s, sheet peak ${move.spike.toExponential(3)} m/s over 5 steps`);
  assert.ok(jump.pinGap < 1e-6, `teleport: pins on the new pose (${jump.pinGap})`);
  assert.equal(jump.pinSpeed, 0, 'teleport: pins at rest');
  // The jump is existing error the hard rows recover gradually (DEFORMABLES_DESIGN §4): the sheet is
  // not yanked across in a step (the D1-6 attachment-teleport bound, 1.5 m/s for 0.5 m) ...
  assert.ok(jump.spike < 1.5, `teleport: sheet peak speed over 5 steps ${jump.spike}`);
  // ... and then swings as a pendulum let go 0.5 m aside: no faster than falling the sheet's height (0.75 m)
  assert.ok(jump.clothSpeed < Math.sqrt(2 * 9.81 * 0.75), `teleport: sheet peak speed over 1 s ${jump.clothSpeed}`);
  assert.ok(move.pinSpeed > 50, `ordinary set: the pins move at the jump's speed (${move.pinSpeed})`);
  assert.ok(move.spike > 10 * jump.spike, 'ordinary set: the sheet is yanked');
});

gpuTest('world pins: removing a pin gives the particle its mass back and it falls freely; removing its target does the same', async (device) => {
  const world = await World.create({ device, maxBodies: 1, maxParticles: 2, maxTargets: 2 });
  const ps = world.addParticles({ positions: [0, 5, 0, 2, 5, 0], radius: 0.05 })!;
  const a = world.addTarget({ position: [0, 5, 0] })!;
  const b = world.addTarget({ position: [2, 5, 0] })!;
  const pinA = world.attach(ps, 0, a, { stiffness: 'pin' });
  world.attach(ps, 1, b, { stiffness: 'pin' });
  steps(world, 60);
  await world.read();
  assert.ok(dist(particle(ps, 0), [0, 5, 0]) < 1e-6 && dist(particle(ps, 1), [2, 5, 0]) < 1e-6, 'held against gravity');
  pinA.remove();
  b.remove();
  const n = 30;
  steps(world, n);
  await world.read();
  // Implicit Euler from rest: n steps fall g·dt²·n(n+1)/2 (tests-gpu/world-particles.gpu.test.ts lifecycle)
  const fall = (9.81 * (1 / 60) ** 2 * (n * (n + 1))) / 2;
  const worst = Math.max(dist(particle(ps, 0), [0, 5 - fall, 0]), dist(particle(ps, 1), [2, 5 - fall, 0]));
  console.log(`World unpinned particles: fall ${fall.toFixed(4)} m in ${n} steps, within ${worst.toExponential(2)} m`);
  assert.ok(worst < 1e-3, `free fall: ${worst}`);
  assert.ok(!ps.isPinned(0) && !ps.isPinned(1));
  world.destroy();
});

gpuTest('world pins: a reused particle slot carries no stale pin, whatever its old target does', async (device) => {
  const world = await World.create({ device, maxBodies: 1, maxParticles: 3, maxTargets: 1 });
  const a = world.addParticles({ positions: [0, 5, 0, 0.5, 5, 0, 1, 5, 0], radius: 0.05 })!;
  const target: Target = world.addTarget({ position: [0, 5, 0] })!;
  const pins = world.attach(a, [0, 1, 2], target, { stiffness: 'pin' });
  steps(world, 10);
  a.remove();
  assert.equal(pins.holding, false, 'the pins went with the set');
  const c = world.addParticles({ positions: [10, 5, 0, 10.5, 5, 0, 11, 5, 0], radius: 0.05 })!;
  assert.equal(c.offset, a.offset, 'A\'s slots');
  const n = 30;
  for (let f = 1; f <= n; f++) {
    target.set({ position: [0, 5 + f / 10, 0] });
    world.step();
  }
  await world.read();
  const fall = (9.81 * (1 / 60) ** 2 * (n * (n + 1))) / 2;
  let worst = 0;
  for (let i = 0; i < 3; i++) worst = Math.max(worst, dist(particle(c, i), [10 + 0.5 * i, 5 - fall, 0]));
  console.log(`World reused pinned slots: free fall within ${worst.toExponential(2)} m`);
  assert.ok(worst < 1e-3, `C falls freely: ${worst}`);
  // And a new pin on the reused slots follows the target from where it is
  const again = world.attach(c, 1, target, { stiffness: 'pin' });
  target.set({ position: [0, 9, 0] });
  world.step();
  await world.read();
  const expected = [0 + again.local[0], 9 + again.local[1], again.local[2]];
  assert.ok(dist(particle(c, 1), expected) < 1e-6, 'the new pin holds');
  world.destroy();
});

gpuTest('world pins: pins on the members of a target group (D2-1) follow the group\'s poses', async (device) => {
  const world = await World.create({ device, maxBodies: 1, maxParticles: 4, maxTargets: 2, dt: 1 / 120 });
  const group = world.addTargets(2, [0, 3, 0, 0, 0, 0, 1, 1, 3, 0, 0, 0, 0, 1])!;
  const ps = world.addParticles({ positions: [0, 3, 0, 0, 2.5, 0, 1, 2.5, 0, 1, 2, 0], radius: 0.05 })!;
  world.addDistanceConstraints(ps, [[0, 1], [2, 3]], { stiffness: 'hard' });
  world.attach(ps, 0, group.target(0), { stiffness: 'pin' });
  world.attach(ps, 2, group.target(1), { stiffness: 'pin' });
  let error = 0;
  for (let frame = 1; frame <= 60; frame++) {
    const y = 3 + 0.5 * Math.sin((2 * Math.PI * frame) / 60);
    group.setPoses([0, y, 0, 0, 0, 0, 1, 1, 3, frame / 60, 0, 0, 0, 1]);
    world.update(1 / 60);
    await world.read();
    error = Math.max(error, dist(particle(ps, 0), [0, y, 0]), dist(particle(ps, 2), [1, 2.5, frame / 60]));
  }
  console.log(`World pins on target-group members: within ${error.toExponential(3)} m of their poses each frame`);
  assert.ok(error < 1e-6, `pins on the group's poses (${error})`);
  assert.ok(particle(ps, 1)[1] < particle(ps, 0)[1], 'the particle below hangs from its pin');
  world.destroy();
});

gpuTest('world targets: a pin, a hard anchor and a driven body 0.4 m from a target that turns 4° to 30° a frame while it moves land on its interpolated pose, at 1, 2 and 4 steps a frame', async (device) => {
  // STE-3655: the plain path's interpolated rotation was not normalised (slerp is not exactly unit
  // length on every GPU, and qrotate scales by |q|²), so a point 0.4 m out on a turning target
  // landed ~3.5e-6 m off, above the pins' 1e-6 m bound; their tests had only moved targets. The
  // pose is computed here in f64 from the frame's two poses as written (f32): positions lerped,
  // rotations spherically interpolated, at the step's fraction
  type Q = [number, number, number, number];
  const axis: Vec3 = [1, 2, 3];
  const norm = Math.hypot(...axis);
  const turn = (degrees: number): Q => {
    const s = Math.sin((degrees * Math.PI) / 360) / norm;
    return [axis[0] * s, axis[1] * s, axis[2] * s, Math.cos((degrees * Math.PI) / 360)].map(Math.fround) as Q;
  };
  const qmul = (a: Q, b: Q): Q => [
    a[3] * b[0] + a[0] * b[3] + a[1] * b[2] - a[2] * b[1],
    a[3] * b[1] - a[0] * b[2] + a[1] * b[3] + a[2] * b[0],
    a[3] * b[2] + a[0] * b[1] - a[1] * b[0] + a[2] * b[3],
    a[3] * b[3] - a[0] * b[0] - a[1] * b[1] - a[2] * b[2],
  ];
  const rotate = (q: Q, v: Vec3): Vec3 => qmul(qmul(q, [v[0], v[1], v[2], 0]), [-q[0], -q[1], -q[2], q[3]]).slice(0, 3) as Vec3;
  const slerp = (a: Q, b: Q, t: number): Q => {
    let c = a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3];
    const s = c < 0 ? -1 : 1;
    c = Math.abs(c);
    const angle = Math.acos(Math.min(c, 1));
    const [u, v] = [Math.sin((1 - t) * angle) / Math.sin(angle), (s * Math.sin(t * angle)) / Math.sin(angle)];
    return a.map((x, k) => u * x + v * b[k]) as Q;
  };
  const path = (frame: number, degrees: number): { p: Vec3; q: Q } => ({ p: [0.05 * frame, 0.5 + 0.1 * Math.sin(frame), 0.03 * frame], q: turn(degrees * frame) });
  const kinds = ['pin', 'hard anchor', 'driven body'];
  const offsets: Vec3[] = [[0.4, 0, 0], [0, 0.4, 0], [0, 0, 0.4]];
  const lines: string[] = [];
  const all = [0, 0, 0];
  for (const degrees of [4, 5, 6, 10, 30]) {
    for (const perFrame of [1, 2, 4]) {
      const world = await World.create({ device, maxBodies: 2, maxParticles: 2, maxTargets: 3, dt: 1 / 60 / perFrame });
      const targets = kinds.map((_, k) => world.addTarget({ position: [0, 0.5, 1.2 * k], rotation: turn(0) })!);
      const set = world.addParticles({ positions: [0.4, 0.5, 0, 0, 0.9, 1.2], mass: 1, radius: 0.05 })!;
      const pin = world.attach(set, 0, targets[0], { stiffness: 'pin', local: [0.4, 0, 0] });
      const hard = world.attach(set, 1, targets[1], { local: [0, 0.4, 0] });
      const box = world.addBox({ size: [0.1, 0.1, 0.1], position: [0, 0.5, 2.8], fixed: true })!;
      targets[2].drive(box, { position: [0, 0, 0.4] });
      assert.equal(pin.holding, true);
      const worst = [0, 0, 0];
      for (let frame = 1; frame <= 20; frame++) {
        const [from, to] = [path(frame - 1, degrees), path(frame, degrees)];
        targets.forEach((target, k) => target.set({ position: [to.p[0], to.p[1], 1.2 * k + to.p[2]], rotation: to.q }));
        for (let s = 1; s <= perFrame; s++) {
          const t = s / perFrame;
          world.step({ targetFraction: t });
          await world.read();
          const joints = await world.solver.readJoints();
          const [f, g] = [f32(from.p), f32(to.p)];
          const pose = { p: [0, 1, 2].map((c) => f[c] + (g[c] - f[c]) * t) as Vec3, q: slerp(from.q, to.q, t) };
          const at = (k: number): Vec3 => {
            const r = rotate(pose.q, offsets[k]);
            return [pose.p[0] + r[0], pose.p[1] + r[1], 1.2 * k + pose.p[2] + r[2]];
          };
          worst[0] = Math.max(worst[0], dist(particle(set, 0), at(0)));
          const o = hard.slots[0] * JOINT_FLOATS + J_RA;
          worst[1] = Math.max(worst[1], dist(joints.subarray(o, o + 3), at(1)));
          worst[2] = Math.max(worst[2], dist(box.position, at(2)));
        }
      }
      lines.push(`${degrees}°/frame, ${perFrame} step(s) a frame: ${kinds.map((k, i) => `${k} ${worst[i].toExponential(2)} m`).join(', ')}`);
      worst.forEach((w, k) => (all[k] = Math.max(all[k], w)));
      world.destroy();
    }
  }
  console.log(`World links 0.4 m from a turning target:\n  ${lines.join('\n  ')}`);
  all.forEach((w, k) => assert.ok(w < 1e-6, `${kinds[k]} ${w} m from the interpolated pose`));
});
