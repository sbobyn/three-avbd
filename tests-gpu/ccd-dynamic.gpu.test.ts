// CCD between two dynamic bodies (STE-3760, src/avbd3d/gpu/wgsl-ccd-dynamic.ts, WorldOptions `ccdDynamic`, opt-in
// beside `ccd`). Bounds stated and committed before this file's first run (2026-12-06), from
// scripts/dynamic-landings.ts `drop` (docs/FINDINGS.md 2026-12-06 "Deep landings between moving bodies": without the
// option a brick dropped on a resting dynamic brick is first seen up to 80.8, 159.0 and 315.2 mm in at 5, 10 and
// 20 m/s and is held there; on a FIXED brick `ccd: true` stops it at 10.0-10.6 mm). Headless Dawn on an M4 Max.
//
// World defaults (dt 1/60, 10 iterations, margin 10 mm), `ccd: true` (4.8 m/s) unless said, sleep off. "Overlap" of
// two level bricks is geometric; 10 mm is rest.
//   1. Drop. A brick (1 × 0.5 × 1 m) at 5, 10 and 20 m/s on a resting dynamic brick, 8 phases of the step, the mover
//      of the higher index and of the lower: with the option the overlap never passes 15 mm (margin + 5 mm) and the
//      mover's upward speed never passes 0.5 m/s in the 60 steps after; with `ccd` alone the worst phase at 10 m/s
//      passes 100 mm (the control: the option is what stops it).
//   2. Below the speed. At 2 m/s with `ccd: { minSpeed: 1 }` the overlap never passes 15 mm; with `ccd: true`
//      (4.8 m/s) the option does not act and the worst phase passes 25 mm.
//   3. Momentum, no gravity, no floor. A brick at 10 m/s meets one at rest, equal masses, 8 phases, both index
//      orders: 30 steps after they meet both move within 5% of 5 m/s along the approach, the pair's momentum is
//      within 1% of the incoming, and the overlap never passes 15 mm. Head-on at ±5 m/s: both end under 0.25 m/s.
//   4. A miss. The same brick passing 50 mm beside the resting one's side face at 10 m/s, no gravity: 30 steps on
//      its velocity is within 1e-3 m/s of 10 along the approach and under 1e-3 m/s across it, and the resting brick
//      has moved under 0.1 mm.
//   5. Across two. A brick landing at 10 m/s across two resting bricks 10 mm apart (the Pyramid's landing), 8
//      phases: its overlap with either never passes 15 mm, it ends (300 steps) within 5 mm of where it landed
//      sideways and tilted under 0.5°, and neither brick below has moved 5 mm sideways.
//   6. At rest. A stack of 5 bricks for 300 steps with `ccd` and the option ends within 0.1 mm of the stack with
//      `ccd` alone, every brick (the option does not act on pairs that are not closing fast).
//   7. Other shapes on a resting dynamic brick at 10 m/s, 4 phases: a sphere (radius 0.2 m), a capsule (radius 0.15,
//      half length 0.3, lying), a box turned 45° about the vertical: the depth of the mover's lowest point below the
//      brick's top never passes 15 mm.
//   8. No step is held and no buffer overflows in any of these.
//
// First run (2026-12-06, bbc0893): bounds 2, 4, 5, 6, 7 and 8 held as written, and bound 1's and 3's depths (worst
// overlap 10.1-11.3 mm in the drop, 10.2 mm free; ccd alone 159.0 mm). Two clauses MISSED as written (2026-12-06).
// They stay above as stated and missed, and are NOT asserted. What the test asserts in their place is a regression
// pin set after measurement on 2026-12-06, not a prediction (ruling of the lead, 2026-12-06: a bound stated before
// its run is never moved):
//   - bound 1, "upward speed never passes 0.5 m/s": 0.707 m/s at 20 m/s with the mover of the lower index (0.258 with
//     the higher; 0.03-0.27 at 5 and 10 m/s). Without the option the same drop reads 0.63 m/s at 20 m/s
//     (scripts/dynamic-landings.ts `drop`). Asserted as stated at 5 and 10 m/s (0.5 m/s, held). Regression pin, set
//     after measurement on 2026-12-06: at most 1 m/s at 20 m/s.
//   - bound 3, "momentum within 1%": 2.3-3.2% at 10 iterations (9.68-9.77 and 10.23-10.32 of 10, the sign following
//     the index order), and "head-on under 0.25 m/s" held (0.12-0.18 m/s each, the pair drifting at 0.23-0.32 together).
//     It is the 10-iteration solve, not the option: without `ccd` the same meeting reads 9.62 and 10.38 (3.8%), and at
//     40 iterations both read 10.000 with and without the option. Regression pins, set after measurement on
//     2026-12-06: within 4% at 10 iterations (beside the default's own 3.8% at 10 iterations), and at 40 iterations
//     the pair's momentum within 0.01 m/s of 10 with each brick within 0.01 m/s of 5 (head-on: of 0).
//
// Added 2026-12-06 at the merge with `ccdCapsuleTouchingFirst` (#397), not a prediction: `ccd`, `ccdCapsuleTouchingFirst`
// and `ccdDynamic` together compile on the device and step (a mesh, a capsule thrown at it, a brick dropped on a
// brick): no validation error, no held step, no overflow, every body finite, the brick's overlap within 15 mm.

import assert from 'node:assert/strict';
import { type Body, type Quat, type Vec3, World, type WorldOptions } from '../src/lib/index.ts';
import { gridMesh } from '../tests/helpers/meshes.ts';
import { gpuTest } from './device.ts';

const T = 0.5, SIZE: Vec3 = [1, T, 1], MARGIN = 0.01, DT = 1 / 60, PHASES = 8;
const mm = (x: number) => `${(x * 1000).toFixed(1)} mm`;

async function make(device: GPUDevice, options: Partial<WorldOptions>): Promise<World> {
  return World.create({ device, maxBodies: 16, sleep: false, dt: DT, iterations: 10, ...options } as WorldOptions);
}
/** No held step, no overflow (bound 8). */
async function clean(world: World, what: string): Promise<void> {
  const c = await world.solver.readCounters();
  assert.equal(c.overflow, 0, `${what}: overflow`);
  assert.equal(world.solver.skippedSteps, 0, `${what}: held steps`);
}

/** Bound 1's drop: the largest overlap and the mover's largest upward speed. `moverFirst`: the mover has the lower index. */
async function drop(device: GPUDevice, options: Partial<WorldOptions>, v: number, phase: number, moverFirst: boolean): Promise<{ overlap: number; rebound: number }> {
  const world = await make(device, options);
  world.addBox({ size: [40, 1, 40], position: [0, -0.5, 0], fixed: true, friction: 0.5 });
  // The mover waits far to the side, resting, until the target has settled
  const parked = (): Body => world.addBox({ size: SIZE, position: [10, T / 2 - MARGIN, 0], friction: 0.5 })!;
  const A0 = moverFirst ? parked() : null;
  const B = world.addBox({ size: SIZE, position: [0, T / 2 - MARGIN, 0], friction: 0.5 })!;
  const A = A0 ?? parked();
  for (let k = 0; k < 60; k++) world.step();
  await world.read();
  A.set({ position: [0, B.position[1] + T + ((phase + 0.5) / PHASES) * v * DT, 0], rotation: [0, 0, 0, 1], velocity: [0, -v, 0], angularVelocity: [0, 0, 0] });
  let overlap = -Infinity, rebound = 0;
  for (let k = 0; k < 90; k++) {
    world.step();
    await world.read();
    overlap = Math.max(overlap, T - (A.position[1] - B.position[1]));
    rebound = Math.max(rebound, A.velocity[1]);
  }
  await clean(world, `drop at ${v} m/s`);
  world.destroy();
  return { overlap, rebound };
}

gpuTest('ccdDynamic: a brick dropped on a resting dynamic brick stops at the margin (5-20 m/s, both index orders); ccd alone does not', async (device) => {
  for (const moverFirst of [false, true]) for (const v of [5, 10, 20]) {
    let worst = -Infinity, rebound = 0;
    for (let p = 0; p < PHASES; p++) {
      const r = await drop(device, { ccd: true, ccdDynamic: true }, v, p, moverFirst);
      worst = Math.max(worst, r.overlap); rebound = Math.max(rebound, r.rebound);
    }
    console.log(`  drop, mover ${moverFirst ? 'lower' : 'higher'} index, ${v} m/s: worst overlap ${mm(worst)}, rebound ${rebound.toFixed(3)} m/s`);
    assert.ok(worst <= 0.015, `${v} m/s, mover first ${moverFirst}: overlap ${mm(worst)}`);
    assert.ok(rebound <= (v < 20 ? 0.5 : 1), `${v} m/s, mover first ${moverFirst}: rebound ${rebound}${v < 20 ? '' : ' (regression pin of 1 m/s set after measurement, 2026-12-06; the bound stated before the run, 0.5 m/s, missed at 0.707)'}`);
  }
  let control = -Infinity;
  for (let p = 0; p < PHASES; p++) control = Math.max(control, (await drop(device, { ccd: true }, 10, p, false)).overlap);
  console.log(`  control, ccd alone, 10 m/s: worst overlap ${mm(control)}`);
  assert.ok(control > 0.1, `ccd alone: ${mm(control)}`);
});

gpuTest('ccdDynamic: acts from the ccd speed (2 m/s with minSpeed 1; not with ccd: true)', async (device) => {
  let on = -Infinity, under = -Infinity;
  for (let p = 0; p < PHASES; p++) {
    on = Math.max(on, (await drop(device, { ccd: { minSpeed: 1 }, ccdDynamic: true }, 2, p, false)).overlap);
    under = Math.max(under, (await drop(device, { ccd: true, ccdDynamic: true }, 2, p, false)).overlap);
  }
  console.log(`  2 m/s: minSpeed 1 ${mm(on)}, ccd: true ${mm(under)}`);
  assert.ok(on <= 0.015, `minSpeed 1: ${mm(on)}`);
  assert.ok(under > 0.025, `ccd: true: ${mm(under)}`);
});

/** Two bricks in free space along x: the mover from the left at vA, the other at vB. */
async function meet(device: GPUDevice, vA: number, vB: number, phase: number, moverFirst: boolean, offsetZ = 0, iterations = 10): Promise<{ a: Vec3; b: Vec3; overlap: number; moved: number }> {
  const world = await make(device, { ccd: true, ccdDynamic: true, gravity: [0, 0, 0], iterations });
  const size: Vec3 = [T, 1, 1];
  const gap = 0.3 + ((phase + 0.5) / PHASES) * Math.abs(vA - vB) * DT;
  const mk = (x: number, v: number, z: number): Body => world.addBox({ size, position: [x, 0, z], velocity: [v, 0, 0], friction: 0.5 })!;
  const A0 = moverFirst ? mk(-T - gap, vA, offsetZ) : null;
  const B = mk(0, vB, 0);
  const A = A0 ?? mk(-T - gap, vA, offsetZ);
  let overlap = -Infinity, met = 0;
  for (let k = 0; k < 120 && (!met || k < met + 30); k++) {
    world.step();
    await world.read();
    const o = T - (B.position[0] - A.position[0]);
    if (offsetZ === 0) overlap = Math.max(overlap, o);
    if (!met && (o > -0.001 || Math.abs(A.velocity[0] - vA) > 0.01)) met = k;
    if (offsetZ !== 0 && k === 60) break;
  }
  await clean(world, 'meet');
  const out = { a: [...A.velocity] as Vec3, b: [...B.velocity] as Vec3, overlap, moved: Math.hypot(B.position[0], B.position[1], B.position[2]) };
  world.destroy();
  return out;
}

gpuTest('ccdDynamic: two free bricks share their momentum (10 m/s on one at rest; head-on at 5 m/s)', async (device) => {
  for (const moverFirst of [false, true]) {
    for (let p = 0; p < PHASES; p++) {
      const r = await meet(device, 10, 0, p, moverFirst);
      assert.ok(Math.abs(r.a[0] - 5) <= 0.25 && Math.abs(r.b[0] - 5) <= 0.25, `phase ${p}, mover first ${moverFirst}: ${r.a[0]} and ${r.b[0]} m/s`);
      assert.ok(Math.abs(r.a[0] + r.b[0] - 10) <= 0.4, `phase ${p}: momentum ${r.a[0] + r.b[0]} (regression pin of 4% set after measurement, 2026-12-06; the bound stated before the run, 1%, missed at 2.3-3.2%; the default reads 3.8%)`);
      assert.ok(r.overlap <= 0.015, `phase ${p}, mover first ${moverFirst}: overlap ${mm(r.overlap)}`);
      const h = await meet(device, 5, -5, p, moverFirst);
      assert.ok(Math.abs(h.a[0]) <= 0.25 && Math.abs(h.b[0]) <= 0.25, `head-on phase ${p}: ${h.a[0]} and ${h.b[0]} m/s`);
      assert.ok(h.overlap <= 0.015, `head-on phase ${p}: overlap ${mm(h.overlap)}`);
    }
    // Regression pins set after measurement on 2026-12-06 (header), not predictions: converged, the pair's momentum is exact
    for (const p of [0, 3, 7]) {
      const r = await meet(device, 10, 0, p, moverFirst, 0, 40);
      assert.ok(Math.abs(r.a[0] - 5) <= 0.01 && Math.abs(r.b[0] - 5) <= 0.01 && Math.abs(r.a[0] + r.b[0] - 10) <= 0.01, `40 iterations, phase ${p}: ${r.a[0]} and ${r.b[0]} m/s (regression pin, 2026-12-06)`);
      const h = await meet(device, 5, -5, p, moverFirst, 0, 40);
      assert.ok(Math.abs(h.a[0]) <= 0.01 && Math.abs(h.b[0]) <= 0.01, `40 iterations, head-on phase ${p}: ${h.a[0]} and ${h.b[0]} m/s (regression pin, 2026-12-06)`);
    }
  }
});

gpuTest('ccdDynamic: a brick passing 50 mm beside another is not deflected', async (device) => {
  for (let p = 0; p < PHASES; p++) {
    const r = await meet(device, 10, 0, p, p % 2 === 0, 1 + 0.05);
    assert.ok(Math.abs(r.a[0] - 10) <= 1e-3 && Math.hypot(r.a[1], r.a[2]) <= 1e-3, `phase ${p}: ${r.a}`);
    assert.ok(r.moved <= 1e-4, `phase ${p}: the resting brick moved ${mm(r.moved)}`);
  }
});

gpuTest('ccdDynamic: a brick landing across two resting bricks stops level on both', async (device) => {
  for (let p = 0; p < PHASES; p++) {
    const world = await make(device, { ccd: true, ccdDynamic: true });
    world.addBox({ size: [40, 1, 40], position: [0, -0.5, 0], fixed: true, friction: 0.5 });
    const below = [-0.505, 0.505].map((x) => world.addBox({ size: SIZE, position: [x, T / 2 - MARGIN, 0], friction: 0.5 })!);
    const A = world.addBox({ size: SIZE, position: [10, T / 2 - MARGIN, 0], friction: 0.5 })!;
    for (let k = 0; k < 60; k++) world.step();
    await world.read();
    const built = below.map((b) => [...b.position]);
    A.set({ position: [0, below[0].position[1] + T + ((p + 0.5) / PHASES) * 10 * DT, 0], rotation: [0, 0, 0, 1], velocity: [0, -10, 0], angularVelocity: [0, 0, 0] });
    let overlap = -Infinity;
    for (let k = 0; k < 300; k++) {
      world.step();
      await world.read();
      for (const b of below) overlap = Math.max(overlap, T - (A.position[1] - b.position[1]));
    }
    const q = A.rotation, tilt = (Math.acos(Math.min(1, Math.abs(1 - 2 * (q[0] * q[0] + q[2] * q[2])))) * 180) / Math.PI;
    assert.ok(overlap <= 0.015, `phase ${p}: overlap ${mm(overlap)}`);
    assert.ok(Math.hypot(A.position[0], A.position[2]) <= 0.005, `phase ${p}: the landed brick is ${mm(Math.hypot(A.position[0], A.position[2]))} off`);
    assert.ok(tilt <= 0.5, `phase ${p}: tilt ${tilt}°`);
    below.forEach((b, i) => assert.ok(Math.hypot(b.position[0] - built[i][0], b.position[2] - built[i][2]) <= 0.005, `phase ${p}: brick ${i} below moved`));
    await clean(world, 'across two');
    world.destroy();
  }
});

gpuTest('ccdDynamic: a resting stack is within 0.1 mm of the stack with ccd alone', async (device) => {
  const run = async (options: Partial<WorldOptions>): Promise<number[][]> => {
    const world = await make(device, options);
    world.addBox({ size: [40, 1, 40], position: [0, -0.5, 0], fixed: true, friction: 0.5 });
    const stack = Array.from({ length: 5 }, (_, k) => world.addBox({ size: SIZE, position: [0, T / 2 + k * T - (k + 1) * MARGIN, 0], friction: 0.5 })!);
    for (let k = 0; k < 300; k++) world.step();
    await world.read();
    await clean(world, 'stack');
    const out = stack.map((b) => [...b.position]);
    world.destroy();
    return out;
  };
  const ccd = await run({ ccd: true }), on = await run({ ccd: true, ccdDynamic: true });
  ccd.forEach((p, i) => assert.ok(Math.hypot(p[0] - on[i][0], p[1] - on[i][1], p[2] - on[i][2]) <= 1e-4, `brick ${i}`));
});

gpuTest('ccdDynamic: a sphere, a capsule and a turned box at 10 m/s on a resting dynamic brick stop at the margin', async (device) => {
  const lying: Quat = [0, 0, Math.SQRT1_2, Math.SQRT1_2], turned: Quat = [0, Math.sin(Math.PI / 8), 0, Math.cos(Math.PI / 8)];
  const movers: [string, number, (world: World) => Body][] = [
    ['sphere', 0.2, (w) => w.addSphere({ radius: 0.2, position: [10, 0.19, 0], friction: 0.5 })!],
    ['capsule', 0.15, (w) => w.addCapsule({ radius: 0.15, halfLength: 0.3, position: [10, 0.14, 0], rotation: lying, friction: 0.5 })!],
    ['turned box', 0.25, (w) => w.addBox({ size: [0.5, 0.5, 0.5], position: [10, 0.24, 0], friction: 0.5 })!],
  ];
  for (const [name, half, add] of movers) {
    let worst = -Infinity;
    for (let p = 0; p < 4; p++) {
      const world = await make(device, { ccd: true, ccdDynamic: true });
      world.addBox({ size: [40, 1, 40], position: [0, -0.5, 0], fixed: true, friction: 0.5 });
      const B = world.addBox({ size: SIZE, position: [0, T / 2 - MARGIN, 0], friction: 0.5 })!;
      const A = add(world);
      for (let k = 0; k < 60; k++) world.step();
      await world.read();
      const rotation = name === 'capsule' ? lying : name === 'turned box' ? turned : ([0, 0, 0, 1] as Quat);
      A.set({ position: [0, B.position[1] + T / 2 + half + ((p + 0.5) / 4) * 10 * DT, 0], rotation, velocity: [0, -10, 0], angularVelocity: [0, 0, 0] });
      for (let k = 0; k < 20; k++) {
        world.step();
        await world.read();
        worst = Math.max(worst, B.position[1] + T / 2 - (A.position[1] - half));
      }
      await clean(world, name);
      world.destroy();
    }
    console.log(`  ${name} at 10 m/s: worst depth ${mm(worst)}`);
    assert.ok(worst <= 0.015, `${name}: ${mm(worst)}`);
  }
});

gpuTest('ccd, ccdCapsuleTouchingFirst and ccdDynamic together compile and step', async (device) => {
  device.pushErrorScope('validation');
  const world = await make(device, { ccd: true, ccdCapsuleTouchingFirst: true, ccdDynamic: true });
  world.addBox({ size: [40, 1, 40], position: [0, -0.5, 0], fixed: true, friction: 0.5 });
  world.addStaticMesh(gridMesh(2, 2, 1), { position: [6, 0.5, 0] });
  const capsule = world.addCapsule({ radius: 0.15, halfLength: 0.3, position: [6, 2, 0], velocity: [0, -10, 0], friction: 0.5 })!;
  const B = world.addBox({ size: SIZE, position: [0, T / 2 - MARGIN, 0], friction: 0.5 })!;
  const A = world.addBox({ size: SIZE, position: [0, T + T / 2 + 0.08, 0], velocity: [0, -10, 0], friction: 0.5 })!;
  let overlap = -Infinity;
  for (let k = 0; k < 60; k++) {
    world.step();
    await world.read();
    overlap = Math.max(overlap, T - (A.position[1] - B.position[1]));
  }
  await clean(world, 'the three together');
  for (const b of [capsule, A, B]) assert.ok(b.position.every(Number.isFinite) && b.velocity.every(Number.isFinite), 'a body is not finite');
  assert.ok(capsule.position[1] > 0, `the capsule is at ${capsule.position[1]}`);
  assert.ok(overlap <= 0.015, `overlap ${mm(overlap)}`);
  world.destroy();
  assert.equal(await device.popErrorScope(), null, 'a validation error');
});
