// `ccdInertOpenRows` (STE-3760, 2026-12-08, opt-in; src/avbd3d/gpu/wgsl-ccd-inert.ts): with `ccd` on, a rigid contact
// row that `ccd` padded and that is open at the step's start adds no stiffness to the solve while its normal force is
// 0. It is the script-only variant `inert` of scripts/ccd-heavy-on-light.ts built as an option, narrowed to the rows
// `ccd` padded (C0·(1 − α) over the margin; `inert` tested C0 over the margin, which also takes ordinary rows apart
// at the step's start: that script's `openrows`). The rows behind the rebound are padded ones (`trace2`: A's sweep
// reaches the floor through B). docs/FINDINGS.md 2026-12-08 "A heavy brick on a light one under `ccd`". Headless
// Dawn on an M4 Max only; speeds and depths, no timings.
//
// The case is that script's: World defaults (dt 1/60, 10 iterations, margin 10 mm), sleep off, `ccd: { minSpeed: 1 }`;
// a fixed floor, B a 1 × 0.5 × 1 m brick of density 1 resting on it, A the same brick of density 10 dropped level on
// it at v, 8 phases of the step, 120 steps.
//
// Bounds, stated before this file's first run (2026-12-08), from the script's `variants` part (load 86-150): no `ccd`
// 0.81 and 1.70 m/s (A's largest upward speed at ratio 10, 20 and 30 m/s); `ccd` alone 3.56 and 5.38; `inert` 0.78
// and 1.55, and its 8 mesh-wall shots equal to `ccd` alone's to the digit.
//   U1 the heavy-on-light rebound: with the option A's largest upward speed at most no `ccd`'s + 0.3 m/s (1.11 at
//      20 m/s, 2.00 at 30), and no step's energy above the start's by over 1% of the incoming; `ccd` alone at 30 m/s
//      over 3 m/s (the control: the option is what removes it).
//   U2 `ccd`'s job kept: tests-gpu/ccd-rebound.gpu.test.ts's shots (box and hull, box and mesh wall, with gravity and
//      without, density 1 at 50, 100, 200 m/s and 1000 at 50) under the option, to that test's bound (each stops,
//      none passes, none moves back out at 0.1 m/s or more); a brick at 30 m/s on the fixed floor, 8 phases, at most
//      5 mm past rest (`ccd` alone and `inert`: 3.2 mm).
//   U3 where it has nothing to act on, no bit changes (`clashFallback: 'serial'`, so that a run repeats): the
//      heavy-on-light drop without `ccd`, with the option and without; and a resting stack of 10 boxes (2 s) with
//      `ccd`, with the option and without (no pair sweeps, so no padded row).
//   U4 `ccd`, `ccdDynamic`, `ccdCapsuleTouchingFirst` and the option together compile on the device and step (a
//      mesh and a capsule thrown at it, the heavy brick dropped on the light one at 30 m/s): no validation error, no
//      held step, no overflow, every body finite; the heavy brick's upward speed at most 2 m/s.
//
// First run (2026-12-08, 327c157, load 45-55): U1-U4 held as written. U1 0.78 m/s at 20 and 1.55 at 30 (energy
// never over the start); the control (`ccd` alone) 5.38. U2 the fastest back out 0.031 m/s (ccd-rebound's own bound
// 0.1), the floor brick 3.2 mm past rest.

import assert from 'node:assert/strict';
import { type Body, type Quat, type Vec3, World, type WorldOptions } from '../src/lib/index.ts';
import { gridMesh } from '../tests/helpers/meshes.ts';
import { gpuTest } from './device.ts';

const G = 9.81, T = 0.5, SIZE: Vec3 = [1, T, 1], MARGIN = 0.01, DT = 1 / 60, PHASES = 8;
const CCD = { ccd: { minSpeed: 1 } } as const;
const INERT = { ...CCD, ccdInertOpenRows: true } as const;

async function make(device: GPUDevice, options: Partial<WorldOptions>): Promise<World> {
  return World.create({ device, maxBodies: 16, sleep: false, dt: DT, iterations: 10, gravity: [0, -G, 0], ...options } as WorldOptions);
}
async function clean(world: World, what: string): Promise<void> {
  const c = await world.solver.readCounters();
  assert.equal(c.overflow, 0, `${what}: overflow`);
  assert.equal(world.solver.skippedSteps, 0, `${what}: held steps`);
}

/** The script's drop: A's largest upward speed, the largest energy over the start's as a share of the incoming, and the state at the end. */
async function drop(device: GPUDevice, options: Partial<WorldOptions>, v: number, phase: number) {
  const world = await make(device, options);
  try {
    world.addBox({ size: [40, 1, 40], position: [0, -0.5, 0], fixed: true, friction: 0.5 });
    const B = world.addBox({ size: SIZE, position: [0, T / 2 - MARGIN, 0], friction: 0.5 })!;
    for (let k = 0; k < 60; k++) world.step();
    await world.read();
    const yB0 = B.position[1], yA0 = yB0 + T + ((phase + 0.5) / PHASES) * v * DT, mA = 10 * T, mB = T;
    const A = world.addBox({ size: SIZE, position: [0, yA0, 0], friction: 0.5, density: 10, velocity: [0, -v, 0] })!;
    const e0 = mA * (0.5 * v * v + G * yA0) + mB * G * yB0, keIn = 0.5 * mA * v * v;
    let up = 0, gain = -Infinity;
    for (let k = 0; k < 120; k++) {
      world.step();
      await world.read();
      up = Math.max(up, A.velocity[1]);
      gain = Math.max(gain, (mA * (0.5 * A.velocity[1] ** 2 + G * A.position[1]) + mB * (0.5 * B.velocity[1] ** 2 + G * B.position[1]) - e0) / keIn);
    }
    await clean(world, `drop at ${v} m/s, phase ${phase}`);
    return { up, gain, state: new Uint8Array(await world.solver.readBodies()) };
  } finally {
    world.destroy();
  }
}

gpuTest('ccdInertOpenRows, U1: a heavy brick dropped on a light one at 20 and 30 m/s does not bounce off it; ccd alone does', async (device) => {
  const rows: string[] = [];
  for (const [v, bound] of [[20, 1.11], [30, 2.0]]) {
    let up = 0, gain = -Infinity;
    for (let p = 0; p < PHASES; p++) {
      const r = await drop(device, INERT, v, p);
      up = Math.max(up, r.up);
      gain = Math.max(gain, r.gain);
    }
    rows.push(`${v} m/s: up ${up.toFixed(2)} m/s, energy gain ${(gain * 100).toFixed(2)}%`);
    assert.ok(up <= bound, `${v} m/s: A leaves at ${up} m/s`);
    assert.ok(gain <= 0.01, `${v} m/s: energy ${(gain * 100).toFixed(2)}% of the incoming over the start`);
  }
  let control = 0;
  for (let p = 0; p < PHASES; p++) control = Math.max(control, (await drop(device, CCD, 30, p)).up);
  console.log(`ccdInertOpenRows U1: ${rows.join('; ')}; ccd alone at 30 m/s ${control.toFixed(2)} m/s`);
  assert.ok(control > 3, `ccd alone at 30 m/s: ${control} m/s (the control)`);
});

const R = 0.05, S = Math.SQRT1_2;
const CUBE: number[] = [];
for (let k = 0; k < 8; k++) CUBE.push(k & 1 ? R : -R, k & 2 ? R : -R, k & 4 ? R : -R);

// tests-gpu/ccd-rebound.gpu.test.ts's shot, with the option
async function shot(device: GPUDevice, wall: 'box' | 'mesh', kind: 'box' | 'hull', speed: number, density: number, gravity: boolean) {
  const world = await World.create({ device, maxBodies: 8, ccd: true, ccdInertOpenRows: true, ...(gravity ? {} : { gravity: [0, 0, 0] as Vec3 }) });
  try {
    world.addBox({ size: [40, 1, 40], position: [0, -0.5, 0], fixed: true });
    if (wall === 'box') world.addBox({ size: [0.02, 4, 4], position: [0, 2, 0], fixed: true });
    else world.addStaticMesh(gridMesh(4, 4, 1), { position: [0, 2, 0], rotation: [0, 0, -S, S] as Quat });
    const common = { position: [2 + 0.5 * speed * DT, 2, 0] as Vec3, velocity: [-speed, 0, 0] as Vec3, density };
    const b: Body = kind === 'box' ? world.addBox({ size: [2 * R, 2 * R, 2 * R], ...common })! : world.addHull({ points: CUBE, ...common })!;
    let hit = 0, passed = false, rebound = 0;
    for (let s = 1; hit === 0 ? s <= 12 : s <= hit + 12; s++) {
      world.step();
      await world.read();
      if (b.position[0] < 0) passed = true;
      if (hit === 0 && !passed && Math.abs(b.velocity[0]) < 0.1 * speed) hit = s;
      if (hit > 0) rebound = Math.max(rebound, b.velocity[0]);
    }
    return { hit, passed, rebound };
  } finally {
    world.destroy();
  }
}

gpuTest('ccdInertOpenRows, U2: ccd still stops bullets at a wall without a rebound, and a fast brick on the floor', async (device) => {
  const failed: string[] = [];
  let worst = 0;
  for (const gravity of [true, false]) for (const wall of ['box', 'mesh'] as const) for (const kind of ['box', 'hull'] as const) {
    for (const [density, speed] of [[1, 50], [1, 100], [1, 200], [1000, 50]]) {
      const r = await shot(device, wall, kind, speed, density, gravity);
      worst = Math.max(worst, r.rebound);
      if (r.hit === 0 || r.passed || r.rebound >= 0.1) failed.push(`${kind} at ${speed} m/s, density ${density}, ${wall} wall, gravity ${gravity}: hit at step ${r.hit}, passed ${r.passed}, back out at ${r.rebound} m/s`);
    }
  }
  let deep = 0;
  for (let p = 0; p < PHASES; p++) {
    const world = await make(device, INERT);
    world.addBox({ size: [40, 1, 40], position: [0, -0.5, 0], fixed: true, friction: 0.5 });
    const A = world.addBox({ size: SIZE, position: [0, T / 2 - MARGIN + ((p + 0.5) / PHASES) * 30 * DT, 0], friction: 0.5, velocity: [0, -30, 0] })!;
    for (let k = 0; k < 60; k++) {
      world.step();
      await world.read();
      deep = Math.max(deep, T / 2 - MARGIN - A.position[1]);
    }
    await clean(world, `the floor brick, phase ${p}`);
    world.destroy();
  }
  console.log(`ccdInertOpenRows U2: the fastest back out ${worst.toFixed(3)} m/s; the floor brick ${(deep * 1000).toFixed(1)} mm past rest`);
  assert.deepEqual(failed, []);
  assert.ok(deep <= 0.005, `the floor brick ${(deep * 1000).toFixed(1)} mm past rest`);
});

gpuTest('ccdInertOpenRows, U3: without ccd, and with nothing padded, the option changes no bit', async (device) => {
  const serial = { clashFallback: 'serial' } as const;
  for (let p = 0; p < PHASES; p += 3) {
    const a = await drop(device, { ...serial, ccdInertOpenRows: true }, 30, p), b = await drop(device, serial, 30, p);
    assert.deepEqual(a.state, b.state, `the drop without ccd, phase ${p}`);
  }
  const stack = async (extra: Partial<WorldOptions>) => {
    const world = await make(device, { ...serial, ...CCD, ...extra });
    try {
      world.addBox({ size: [40, 1, 40], position: [0, -0.5, 0], fixed: true });
      for (let i = 0; i < 10; i++) world.addBox({ size: [0.5, 0.5, 0.5], position: [0.01 * (i % 3), 0.25 + 0.5 * i, 0] });
      for (let s = 0; s < 120; s++) world.step();
      await world.read();
      return new Uint8Array(await world.solver.readBodies());
    } finally {
      world.destroy();
    }
  };
  assert.deepEqual(await stack({ ccdInertOpenRows: true }), await stack({}), 'a resting stack with ccd');
});

gpuTest('ccd, ccdDynamic, ccdCapsuleTouchingFirst and ccdInertOpenRows together compile and step', async (device) => {
  device.pushErrorScope('validation');
  const world = await make(device, { ...INERT, ccdDynamic: true, ccdCapsuleTouchingFirst: true });
  world.addBox({ size: [40, 1, 40], position: [0, -0.5, 0], fixed: true, friction: 0.5 });
  world.addStaticMesh(gridMesh(2, 2, 1), { position: [6, 0.5, 0] });
  const capsule = world.addCapsule({ radius: 0.15, halfLength: 0.3, position: [6, 2, 0], velocity: [0, -10, 0], friction: 0.5 })!;
  const B = world.addBox({ size: SIZE, position: [0, T / 2 - MARGIN, 0], friction: 0.5 })!;
  const A = world.addBox({ size: SIZE, position: [0, T + T / 2 + 0.25, 0], density: 10, velocity: [0, -30, 0], friction: 0.5 })!;
  let up = 0;
  for (let k = 0; k < 60; k++) {
    world.step();
    await world.read();
    up = Math.max(up, A.velocity[1]);
  }
  await clean(world, 'the four together');
  for (const b of [capsule, A, B]) assert.ok(b.position.every(Number.isFinite) && b.velocity.every(Number.isFinite), 'a body is not finite');
  assert.ok(capsule.position[1] > 0, `the capsule is at ${capsule.position[1]}`);
  assert.ok(up <= 2, `the heavy brick leaves at ${up} m/s`);
  world.destroy();
  assert.equal(await device.popErrorScope(), null, 'a validation error');
});
