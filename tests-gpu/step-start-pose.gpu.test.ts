// The step-start pose as a contract (2026-12-05, STE-3757; layout.ts B_INITIAL_POS, B_INITIAL_ROT; docs/API.md "The
// step-start pose"): what a body record holds at offsets 8 (xyz; w is the lifecycle flags) and 12 after a step and
// after host writes, for hosts that draw from the body buffer in their own shaders (GpuSolver3D directly) as well as
// for World. Headless Dawn; nothing here draws.
//
// Bounds, stated before the first run (the lead's addition to the STE-3757 slice, 2026-12-05). Bit for bit unless
// said:
//   A completed step: in a World with sleep, contacts, a welded pair, a sphere, a capsule, a compound and a fixed
//     platform slid with moveTo every step, for 600 steps, every enabled slot's step-start pose after step k is its
//     pose after step k − 1. At least one body is asleep by step 600, and each asleep body's step-start pose is its pose.
//   Host writes on GpuSolver3D: addBodies writes the Rigid's initialLin and initialAng (the origin and the identity
//     when the host leaves them; its pose when it sets them); patchBody with position and rotation writes the new
//     pose; after the next step the step-start pose is that written pose.
//   World's Body.reset: the step-start pose is the pose (BodyReset copies it).
//   Cold (World setEnabled(true) after steps disabled): until the next step the step-start pose is from before it was
//     disabled and differs from its pose (recorded as found by reading); after that step it is the pose before it.
//   Disabled: flag 2 set, and the step-start pose not written while it stays disabled (the same after 5 steps).
//   Parked (a removed body's slot): flag 2 set; the step-start position is the origin without `interpolate`, and the
//     parked pose with it, while its position is the park spot.
//   positionPrecision 'compensated', a body sliding at x = 10 km: after each step the step-start position is the f32
//     part of the position before it; the part below its ulp (inertialPos.xyz) is not in it (its size recorded).
//
// Two bounds missed on the first run (2026-12-05); recorded here, the bounds above not moved:
//   A completed step: 615 mismatches in 600 steps, none of them a solver write. 600 are the moveTo platform, on every
//     step: World.arrive() (src/lib/world.ts:4858) runs after the step in which a slide ends, and its patchBody
//     (world.ts:5223) writes the arrival pose into pos, initialPos and inertialPos, so after that step the step-start
//     pose is the end pose. The other 15 are bodies on the step they fell asleep: sleepDecide
//     (src/avbd3d/gpu/sleeping.ts:629) copies the end pose into initialPos and initialRot (up to 6e-5 m from the
//     step's start here; logged, not asserted).
//   Parked: this bound was mine and wrong. World does not disable a removed body's slot: it parks it as a small fixed
//     body at (1e5 + 2 · slot, 1e5, 1e5) (world.ts:2919), written by rewriteBodies (world.ts:5016), so its flags are 1
//     after the flush and 0 after a step, and its step-start position is the origin until its next step without
//     `interpolate`, the park spot with it (world.ts:5254). Only a pool's vacant records are disabled (read, not
//     tested).
// The assertions marked "added 2026-12-05 after the first run" follow from those source lines, not from this run's
// numbers. Not covered: Target.drive (a driven body's step-start pose) and pool vacant records.

import assert from 'node:assert/strict';
import { B_INERTIAL_POS, B_INITIAL_POS, B_INITIAL_ROT, B_POS, B_ROT, BODY_FLOATS } from '../src/avbd3d/gpu/layout.ts';
import { GpuSolver3D } from '../src/avbd3d/gpu/solver.ts';
import { Rigid } from '../src/avbd3d/ref/body.ts';
import { Solver } from '../src/avbd3d/ref/solver.ts';
import { type Body, World } from '../src/lib/index.ts';
import { axisAngle, L_PARTS } from '../tests/helpers/compounds.ts';
import { gpuTest } from './device.ts';

const at = (r: Float32Array, slot: number, field: number, n: number) => [...r.subarray(slot * BODY_FLOATS + field, slot * BODY_FLOATS + field + n)];
const start = (r: Float32Array, slot: number) => [...at(r, slot, B_INITIAL_POS, 3), ...at(r, slot, B_INITIAL_ROT, 4)];
const pose = (r: Float32Array, slot: number) => [...at(r, slot, B_POS, 3), ...at(r, slot, B_ROT, 4)];
const flags = (r: Float32Array, slot: number) => r[slot * BODY_FLOATS + B_INITIAL_POS + 3];

gpuTest('step-start pose: after every completed step, each enabled slot holds the pose it had after the step before (sleep, contacts, a weld, moveTo)', async (device) => {
  const world = await World.create({ device, maxBodies: 32, sleep: true });
  try {
    world.addBox({ size: [40, 1, 40], position: [0, -0.5, 0], fixed: true });
    const bodies: Body[] = [];
    for (let k = 0; k < 6; k++) bodies.push(world.addBox({ size: [0.5, 0.5, 0.5], position: [(k % 3) * 0.6 - 0.6, 0.3 + Math.floor(k / 3) * 0.6, 0], rotation: axisAngle([0, 1, 0], 0.2 * k) })!);
    bodies.push(world.addSphere({ radius: 0.3, position: [3, 2, 0], velocity: [-0.5, 0, 0] })!);
    bodies.push(world.addCapsule({ radius: 0.15, halfLength: 0.4, position: [-3, 1, 0], rotation: axisAngle([0, 0, 1], 1) })!);
    bodies.push(world.addCompound({ parts: L_PARTS, position: [0, 2, 4], rotation: axisAngle([1, 1, 0], 0.5), density: 400 })!);
    const post = world.addBox({ size: [0.4, 0.4, 0.4], position: [6, 1, 0], fixed: true })!;
    const arm = world.addBox({ size: [1, 0.2, 0.2], position: [6.7, 1, 0] })!;
    world.addJoint(post, arm, { type: 'fixed', anchorA: [0.2, 0, 0], anchorB: [-0.5, 0, 0] });
    bodies.push(arm);
    const platform = world.addBox({ size: [1, 0.2, 1], position: [-8, 1, -8], fixed: true })!;
    bodies.push(platform);
    world.flushCommands();
    let prev = await world.solver.readBodies();
    let mismatches = 0, arrivals = 0, fellAsleep = 0, asleepGap = 0;
    const first: string[] = [];
    for (let s = 1; s <= 600; s++) {
      const moved = new Set<Body>([platform]);
      platform.moveTo([-8 + Math.sin(s / 30), 1, -8]);
      world.update(1 / 60);
      const now = await world.solver.readBodies();
      for (const b of bodies) {
        if ((flags(now, b.index) & 2) !== 0) continue;
        if (start(now, b.index).some((x, k) => x !== pose(prev, b.index)[k])) {
          mismatches++;
          if (first.length < 5) first.push(`step ${s}, ${b.shape} slot ${b.index}: start ${start(now, b.index)} against ${pose(prev, b.index)}`);
          // Added 2026-12-05 after the first run: a mismatch only on a step followed by a host patch (a moveTo arrival,
          // world.ts:4858 and 5223) or on the step the body fell asleep (sleeping.ts:629); in each the start is the end pose
          assert.deepEqual(start(now, b.index), pose(now, b.index), `step ${s}, slot ${b.index}: a mismatch whose start pose is not its end pose`);
          if (moved.has(b)) arrivals++;
          else {
            await world.readSleep();
            assert.ok(b.sleeping, `step ${s}, slot ${b.index}: a mismatch on a body neither arriving from moveTo nor asleep`);
            fellAsleep++;
            asleepGap = Math.max(asleepGap, Math.hypot(...[0, 1, 2].map((k) => start(now, b.index)[k] - pose(prev, b.index)[k])));
          }
        }
      }
      prev = now;
    }
    await world.readSleep();
    const asleep = bodies.filter((b) => b.sleeping);
    const final = await world.solver.readBodies();
    for (const b of asleep) assert.deepEqual(start(final, b.index), pose(final, b.index), `asleep slot ${b.index}`);
    console.log(`step-start pose over 600 steps: ${mismatches} mismatches (${arrivals} moveTo arrivals, ${fellAsleep} falling asleep, those up to ${asleepGap.toExponential(1)} m from the step's start)${first.length ? `: ${first.join('; ')}` : ''}; ${asleep.length} of ${bodies.length} asleep at the end`);
    assert.ok(asleep.length >= 1, 'a body asleep by step 600');
  } finally {
    world.destroy();
  }
});

gpuTest('step-start pose: GpuSolver3D host writes (addBodies, patchBody) and the next step', async (device) => {
  const ref = new Solver();
  new Rigid(ref, [20, 20, 1], 0, 0.5, [0, 0, -0.5]);
  const gpu = new GpuSolver3D(device, ref, { spatialSort: false });
  try {
    for (let s = 0; s < 5; s++) gpu.step();
    const scratch = new Solver();
    const plain = new Rigid(scratch, [0.5, 0.5, 0.5], 1, 0.5, [1, 2, 3]);
    plain.positionAng.set(axisAngle([1, 0, 0], 0.4));
    const placed = new Rigid(scratch, [0.5, 0.5, 0.5], 1, 0.5, [-1, 2, 3]);
    placed.positionAng.set(axisAngle([0, 1, 0], 0.7));
    placed.initialLin.set(placed.positionLin);
    placed.initialAng.set(placed.positionAng);
    const first = gpu.addBodies([plain, placed]);
    let r = await gpu.readBodies();
    const f32 = (xs: ArrayLike<number>) => Array.from(xs, Math.fround);
    assert.deepEqual(start(r, first), [0, 0, 0, 0, 0, 0, 1], 'addBodies, initial pose left: the origin and the identity');
    assert.deepEqual(start(r, first + 1), [...f32(placed.positionLin), ...f32(placed.positionAng)], 'addBodies, initial pose set: its pose');
    // A teleport
    const moved = new Rigid(scratch, [0.5, 0.5, 0.5], 1, 0.5, [4, 4, 2]);
    moved.positionAng.set(axisAngle([0, 0, 1], 1.1));
    gpu.patchBody(first, new Set(['position', 'rotation'] as const), moved);
    r = await gpu.readBodies();
    assert.deepEqual(start(r, first), pose(r, first), 'patchBody: the new pose');
    const before = r;
    gpu.step();
    r = await gpu.readBodies();
    for (const slot of [first, first + 1]) assert.deepEqual(start(r, slot), pose(before, slot), `slot ${slot}: after the next step, the written pose`);
  } finally {
    gpu.destroy();
  }
});

gpuTest('step-start pose: World reset, cold, disabled and parked slots', async (device) => {
  for (const interpolate of [false, true]) {
    const world = await World.create({ device, maxBodies: 8, interpolate });
    try {
      world.addBox({ size: [20, 1, 20], position: [0, -0.5, 0], fixed: true });
      const body = world.addBox({ size: [0.5, 0.5, 0.5], position: [0, 3, 0], velocity: [2, 0, 0], angularVelocity: [0, 3, 0] })!;
      const other = world.addBox({ size: [0.5, 0.5, 0.5], position: [2, 3, 0], velocity: [0, 0, 1] })!;
      for (let s = 0; s < 20; s++) world.step();
      // Reset
      body.reset();
      world.flushCommands();
      let r = await world.solver.readBodies();
      assert.deepEqual(start(r, body.index), pose(r, body.index), 'reset: the pose');
      for (let s = 0; s < 10; s++) world.step();
      // Disabled, then cold
      body.setEnabled(false);
      world.flushCommands();
      r = await world.solver.readBodies();
      const held = start(r, body.index);
      assert.ok((flags(r, body.index) & 2) !== 0, 'disabled: flag 2');
      for (let s = 0; s < 5; s++) world.step();
      r = await world.solver.readBodies();
      assert.deepEqual(start(r, body.index), held, 'disabled: not written while disabled');
      body.setEnabled(true);
      world.flushCommands();
      r = await world.solver.readBodies();
      const stale = Math.hypot(...[0, 1, 2].map((k) => start(r, body.index)[k] - pose(r, body.index)[k]));
      assert.ok(stale > 0, 'cold: the step-start pose is from before it was disabled');
      const before = r;
      world.step();
      r = await world.solver.readBodies();
      assert.deepEqual(start(r, body.index), pose(before, body.index), 'cold, after a step: the pose before it');
      // Parked
      other.remove();
      world.flushCommands();
      r = await world.solver.readBodies();
      const slot = other.index;
      // Added 2026-12-05 after the first run, in place of the flag-2 bound that missed: parked as World writes it, a
      // fixed body at the park spot (world.ts:2919) rewritten whole (world.ts:5016), not disabled
      assert.equal(flags(r, slot) & 2, 0, 'parked: not disabled');
      assert.deepEqual(at(r, slot, B_POS, 3), [1e5 + 2 * slot, 1e5, 1e5], 'parked: the park spot');
      if (interpolate) assert.deepEqual(start(r, slot), pose(r, slot), 'parked, interpolate: its parked pose (world.ts:5254)');
      else assert.deepEqual(at(r, slot, B_INITIAL_POS, 3), [0, 0, 0], 'parked: the origin until its next step');
      const parkedStart = at(r, slot, B_INITIAL_POS, 3);
      world.step();
      const q = await world.solver.readBodies();
      assert.deepEqual(start(q, slot), pose(q, slot), 'parked, after a step: the park pose (the warm start of an enabled fixed slot)');
      console.log(`step-start pose (interpolate ${interpolate}): cold slot ${stale.toFixed(4)} m from its pose before its next step; parked slot at ${pose(r, slot).slice(0, 3)} with step-start ${parkedStart}, flags ${flags(r, slot)} then ${flags(q, slot)}`);
    } finally {
      world.destroy();
    }
  }
});

gpuTest('step-start pose: with positionPrecision compensated it holds the f32 part of the position', async (device) => {
  const world = await World.create({ device, maxBodies: 4, gravity: [0, 0, 0], positionPrecision: 'compensated' });
  try {
    const body = world.addBox({ size: [0.5, 0.5, 0.5], position: [10000, 3, 0], velocity: [0.37, 0, 0.011] })!;
    world.flushCommands();
    let prev = await world.solver.readBodies();
    let lowest = 0, steps = 0;
    for (let s = 0; s < 30; s++) {
      world.step();
      const now = await world.solver.readBodies();
      assert.deepEqual(at(now, body.index, B_INITIAL_POS, 3), at(prev, body.index, B_POS, 3), `step ${s + 1}: the f32 part of the position before it`);
      const lo = at(prev, body.index, B_INERTIAL_POS, 3);
      const hi = at(prev, body.index, B_POS, 3);
      const ulp = (x: number) => Math.max(2 ** Math.floor(Math.log2(Math.abs(x) || 2 ** -126)), 2 ** -63) * 2 ** -23;
      if (lo.every((l, k) => Math.abs(l) <= 2 * ulp(hi[k]))) {
        steps++;
        lowest = Math.max(lowest, ...lo.map(Math.abs));
      }
      prev = now;
    }
    console.log(`step-start pose, compensated at x = 10 km: the part below the ulp, not in the step-start pose, up to ${lowest.toExponential(2)} m (${steps} of 30 steps held one)`);
  } finally {
    world.destroy();
  }
});
