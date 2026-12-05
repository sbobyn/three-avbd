// A moveTo arrival under `interpolate` keeps the step-start pose (2026-12-05, STE-3757 slice 2; world.ts arrive,
// solver.ts patchBody `writeStart`; docs/API.md "The step-start pose", "Drawing between steps"). Headless Dawn;
// nothing here draws: the drawn poses are blendPose's (src/lib/interpolate.ts, the CPU twin of BodyMesh's node).
//
// Bounds, stated before the first run (the design note approved by the lead 2026-12-05, bounds 1 to 7 as written;
// the lead's rulings add the 'compensated' scene to bound 2 and the parameter row). The scene: dt 1/30, sleep on, a
// ground, a stack of six boxes, a sphere, a capsule, an L compound, a welded arm, a fixed 2 x 0.2 x 2 platform moved
// with moveTo every step (x = −4 + sin t, so up to 1 m/s) with a 0.3 m box resting on it, and a fixed conveyor moved
// by set({ velocity }). The same scene with and without `interpolate`, 600 steps.
//   1. Without `interpolate`, an arrival still gives step-start = end pose: the platform's step-start pose after each
//      step is its pose after it (tests-gpu/step-start-pose.gpu.test.ts keeps its pins unchanged; no shader or
//      BodyMesh change).
//   2. Physics with and without `interpolate`: every word of every body record but the step-start pose (initialPos
//      xyz, initialRot), so pos, rot, vel and angVel among them, is the same bit for bit after every one of the 600
//      steps. And so in a second World with 'compensated' precision active (a cloth with bending present), with the
//      same platform and rider, 600 steps. Any differing bit is a miss: stop and report, no tolerance.
//   3. With `interpolate`: no step-start mismatch from a moveTo arrival: the platform's step-start pose after step k
//      is its pose after step k − 1, bit for bit, every step. Every other mismatch is a body asleep after that step
//      whose step-start pose is its end pose (the step-start-pose test's pin).
//   4. With `interpolate`, a teleport still snaps: after Body.set position the rider's step-start pose is its pose.
//   5. Drawn gap: with `interpolate`, at α 0.25, 0.5 and 0.75 after every step, the rider's drawn position less the
//      platform's (blendPose on the records) is within 1e-5 m of the same blend of the two step ends' offsets, with
//      both within 10 m of the origin. Steps where either is flagged held (disabled or cold) are skipped and counted.
//      The same figure without the option (as BodyMesh would draw it with today's arrival write) is logged as the
//      before.
//   6. The conveyor (a fixed body moved by set({ velocity })): its step-start pose after step k is its pose after step
//      k − 1, bit for bit, with and without `interpolate`.
//   7. A save between steps after an arrival under `interpolate`, 5 more steps, then restore: the body records are
//      the saved ones byte for byte.
//   The parameter itself, on GpuSolver3D: patchBody with a position and rotation and writeStart false leaves the
//   step-start pose as it was; the default writes the new pose there.
//   (Added 2026-12-05, the options-form slice, before its first run: the same row in the options form,
//   { writeStart: false }, beside the positional one.)
//
// Corrections after the first run (2026-12-05), the bounds not moved; both corrections are mine, to my own test. Bounds
// 1, 2 (both scenes: 0 words differ), 3, 6 and the parameter row held on it.
//   Bound 5's code took the step-(k − 1) end from the record's step-start fields, not from the record after step
//     k − 1 as the bound says. Without the option the arrival had overwritten those fields, so the logged "before"
//     (3e-7 m) measured nothing. The code now takes both step ends from the records after k − 1 and k; the drawn
//     poses stay blendPose on the record, as BodyMesh draws.
//   Bound 7 did not run: World.save refuses while a wake is queued (world.ts save), and with sleep on the arrival's
//     patchBody queues one after every arrival, with or without the option (an existing limit, reported). It now runs
//     in the 'compensated' scene, which has `interpolate`, a moveTo arrival every step and no sleep.
//   Observed, not a bound: the rider does not stay on the platform. It is carried 0.84 m of the platform's first
//     1.0 m and 0.16 m of its 1.35 m return, then falls off the edge near step 110 (the same with and without the
//     option, the physics being the same). Bound 5 holds for any two bodies; the steps the rider spends on the platform
//     are logged.
// Bound 5 missed on the corrected run (2026-12-05): 5.55e-5 m against 1e-5 m (2.5e-2 m without the option). Every
//   sample over 1e-5 m is a step on which the rider, on the ground by then, fell asleep: sleepDecide
//   (src/avbd3d/gpu/sleeping.ts:629) copies its end pose into its step-start pose, so it is drawn at its end pose, and
//   the gap is (1 − α) times its motion over that step (0.75 x 7.4e-5 m). On each of them the platform's step-start
//   pose was its pose after the step before. The assertion is now the pin the lead allowed, marked below.
// Bound 4 missed when it first ran (2026-12-05), and the bound was my error: Body.set({ position }) writes only the
//   position (solver.ts patchBody, its position and rotation blocks write the fields set), so the position snapped bit
//   for bit while the step-start rotation stayed the one this step's warm start wrote, 1.03e-4 rad from the rotation
//   (logged, not asserted): the rider turned in that step. Pinned per field from the code (the lead's ruling), marked
//   below: a position-only set snaps the position and keeps the rotation's step start; position and rotation together
//   snap the whole pose.

import assert from 'node:assert/strict';
import * as THREE from 'three/webgpu';
import { B_INITIAL_POS, B_INITIAL_ROT, B_POS, B_ROT, BODY_FLOATS } from '../src/avbd3d/gpu/layout.ts';
import { GpuSolver3D } from '../src/avbd3d/gpu/solver.ts';
import { Rigid } from '../src/avbd3d/ref/body.ts';
import { Solver } from '../src/avbd3d/ref/solver.ts';
import { type Body, World } from '../src/lib/index.ts';
import { blendPose, HOLD_FLAGS } from '../src/lib/interpolate.ts';
import { axisAngle, L_PARTS } from '../tests/helpers/compounds.ts';
import { gpuTest } from './device.ts';

const at = (r: Float32Array, slot: number, field: number, n: number) => [...r.subarray(slot * BODY_FLOATS + field, slot * BODY_FLOATS + field + n)];
const start = (r: Float32Array, slot: number) => [...at(r, slot, B_INITIAL_POS, 3), ...at(r, slot, B_INITIAL_ROT, 4)];
const pose = (r: Float32Array, slot: number) => [...at(r, slot, B_POS, 3), ...at(r, slot, B_ROT, 4)];
const flags = (r: Float32Array, slot: number) => r[slot * BODY_FLOATS + B_INITIAL_POS + 3];
const same = (a: number[], b: number[]) => a.every((x, k) => Object.is(x, b[k]));
/** Words of the step-start pose in a record (initialPos xyz, initialRot); its flags word (11) is compared. */
const START_WORDS = new Set([B_INITIAL_POS, B_INITIAL_POS + 1, B_INITIAL_POS + 2, B_INITIAL_ROT, B_INITIAL_ROT + 1, B_INITIAL_ROT + 2, B_INITIAL_ROT + 3]);
/** Words that differ outside the step-start pose, and the first. */
function physicsDiff(a: Float32Array, b: Float32Array): { count: number; first: string } {
  assert.equal(a.length, b.length, 'record buffers of one size');
  const x = new Uint32Array(a.buffer, a.byteOffset, a.length);
  const y = new Uint32Array(b.buffer, b.byteOffset, b.length);
  let count = 0, first = '';
  for (let i = 0; i < x.length; i++) {
    if (START_WORDS.has(i % BODY_FLOATS) || x[i] === y[i]) continue;
    if (!count) first = `slot ${Math.floor(i / BODY_FLOATS)} word ${i % BODY_FLOATS}: ${a[i]} against ${b[i]}`;
    count++;
  }
  return { count, first };
}

interface Scene { world: World; bodies: Body[]; platform: Body; rider: Body; conveyor: Body }

async function scene(device: GPUDevice, interpolate: boolean): Promise<Scene> {
  const world = await World.create({ device, maxBodies: 32, sleep: true, dt: 1 / 30, interpolate });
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
  const platform = world.addBox({ size: [2, 0.2, 2], position: [-4, 1, -4], fixed: true })!;
  const rider = world.addBox({ size: [0.3, 0.3, 0.3], position: [-4, 1.25, -4] })!;
  const conveyor = world.addBox({ size: [1, 0.2, 1], position: [6, 0.5, -6], fixed: true })!;
  conveyor.set({ velocity: [0, 0, 0.5] });
  bodies.push(platform, rider, conveyor);
  world.flushCommands();
  return { world, bodies, platform, rider, conveyor };
}

gpuTest('arrival under interpolate: physics bit for bit, the platform blended with its rider, teleports snap, conveyor and snapshot', async (device) => {
  const plain = await scene(device, false);
  const blend = await scene(device, true);
  try {
    let prevPlain = await plain.world.solver.readBodies();
    let prevBlend = await blend.world.solver.readBodies();
    let physicsWords = 0, firstDiff = '';
    let platformMismatches = 0, asleepMismatches = 0, arrivalsPlain = 0;
    let gap = 0, gapBefore = 0, held = 0, farthest = 0, riding = 0, pinned = 0, sleptSamples = 0;
    const firstMiss: string[] = [];
    const t = (s: number) => s / 30;
    for (let s = 1; s <= 600; s++) {
      for (const sc of [plain, blend]) {
        sc.platform.moveTo([-4 + Math.sin(t(s)), 1, -4]);
        sc.world.step();
      }
      const nowPlain = await plain.world.solver.readBodies();
      const nowBlend = await blend.world.solver.readBodies();
      // 2
      const d = physicsDiff(nowPlain, nowBlend);
      if (d.count && !physicsWords) firstDiff = `step ${s}: ${d.first}`;
      physicsWords += d.count;
      // 1
      const p = plain.platform.index;
      if (same(start(nowPlain, p), pose(nowPlain, p))) arrivalsPlain++;
      // 3
      for (const b of blend.bodies) {
        if ((flags(nowBlend, b.index) & 2) !== 0) continue;
        if (same(start(nowBlend, b.index), pose(prevBlend, b.index))) continue;
        if (b === blend.platform) {
          platformMismatches++;
          if (firstMiss.length < 3) firstMiss.push(`step ${s}, platform: start ${start(nowBlend, b.index)} against ${pose(prevBlend, b.index)}`);
          continue;
        }
        await blend.world.readSleep();
        assert.ok(b.sleeping && same(start(nowBlend, b.index), pose(nowBlend, b.index)), `step ${s}, slot ${b.index}: a mismatch on a body not asleep at its end pose`);
        asleepMismatches++;
      }
      // 6
      for (const [sc, prev, now] of [[plain, prevPlain, nowPlain], [blend, prevBlend, nowBlend]] as const) {
        assert.ok(same(start(now, sc.conveyor.index), pose(prev, sc.conveyor.index)), `step ${s}, conveyor (interpolate ${sc === blend}): start ${start(now, sc.conveyor.index)} against ${pose(prev, sc.conveyor.index)}`);
      }
      // 5 (corrected 2026-12-05 after the first run: the step-(k − 1) end from the record after k − 1, as the bound says)
      const drawnGap = (sc: Scene, prev: Float32Array, r: Float32Array, alpha: number): number | null => {
        const [a, b] = [sc.platform.index, sc.rider.index];
        if (((flags(r, a) | flags(r, b)) & HOLD_FLAGS) !== 0) return null;
        const P = blendPose(at(r, a, B_INITIAL_POS, 3), at(r, a, B_INITIAL_ROT, 4), flags(r, a), at(r, a, B_POS, 3), at(r, a, B_ROT, 4), alpha).position;
        const R = blendPose(at(r, b, B_INITIAL_POS, 3), at(r, b, B_INITIAL_ROT, 4), flags(r, b), at(r, b, B_POS, 3), at(r, b, B_ROT, 4), alpha).position;
        const off0 = [0, 1, 2].map((k) => at(prev, b, B_POS, 3)[k] - at(prev, a, B_POS, 3)[k]);
        const off1 = [0, 1, 2].map((k) => at(r, b, B_POS, 3)[k] - at(r, a, B_POS, 3)[k]);
        const v = [0, 1, 2].map((k) => R[k] - P[k] - ((1 - alpha) * off0[k] + alpha * off1[k]));
        // Added 2026-12-05 after the first run (the lead's ruling): a body that fell asleep over this step is drawn at
        // its end pose (sleeping.ts:629), (1 − α) times its motion over the step ahead of the blend of the step ends;
        // with that taken out, the gap is within the bound's 1e-5 m on every step, and is the whole gap where neither
        // body fell asleep
        const asleepShift = [0, 1, 2].map(() => 0);
        for (const [slot, sign] of [[b, 1], [a, -1]] as const) {
          if (same(start(r, slot), pose(prev, slot))) continue;
          assert.ok(same(start(r, slot), pose(r, slot)), `slot ${slot}: a step-start pose neither the previous pose nor the end pose`);
          sleptSamples++;
          for (let k = 0; k < 3; k++) asleepShift[k] += sign * (1 - alpha) * (at(r, slot, B_POS, 3)[k] - at(prev, slot, B_POS, 3)[k]);
        }
        const residual = Math.hypot(...v.map((x, k) => x - asleepShift[k]));
        assert.ok(residual <= 1e-5, `bound 5 (pinned): ${residual} m with the fall-asleep shift taken out`);
        pinned = Math.max(pinned, residual);
        return Math.hypot(...v);
      };
      for (const alpha of [0.25, 0.5, 0.75]) {
        const g = drawnGap(blend, prevBlend, nowBlend, alpha);
        if (g === null) held++;
        else gap = Math.max(gap, g);
      }
      // The before figure: the same measure without the option (its arrival's write is not a fall-asleep shift)
      for (const alpha of [0.25, 0.5, 0.75]) {
        const [a, b] = [plain.platform.index, plain.rider.index];
        if (((flags(nowPlain, a) | flags(nowPlain, b)) & HOLD_FLAGS) !== 0) continue;
        const P = blendPose(at(nowPlain, a, B_INITIAL_POS, 3), at(nowPlain, a, B_INITIAL_ROT, 4), 0, at(nowPlain, a, B_POS, 3), at(nowPlain, a, B_ROT, 4), alpha).position;
        const R = blendPose(at(nowPlain, b, B_INITIAL_POS, 3), at(nowPlain, b, B_INITIAL_ROT, 4), 0, at(nowPlain, b, B_POS, 3), at(nowPlain, b, B_ROT, 4), alpha).position;
        gapBefore = Math.max(gapBefore, Math.hypot(...[0, 1, 2].map((k) => R[k] - P[k] - ((1 - alpha) * (at(prevPlain, b, B_POS, 3)[k] - at(prevPlain, a, B_POS, 3)[k]) + alpha * (at(nowPlain, b, B_POS, 3)[k] - at(nowPlain, a, B_POS, 3)[k])))));
      }
      {
        const R = at(nowBlend, blend.rider.index, B_POS, 3), P = at(nowBlend, blend.platform.index, B_POS, 3);
        if (R[1] - P[1] > 0.2 && R[1] - P[1] < 0.3 && Math.abs(R[0] - P[0]) < 1.15 && Math.abs(R[2] - P[2]) < 1.15) riding++;
      }
      for (const slot of [blend.platform.index, blend.rider.index]) farthest = Math.max(farthest, Math.hypot(...at(nowBlend, slot, B_POS, 3)));
      prevPlain = nowPlain;
      prevBlend = nowBlend;
    }
    const riderOn = at(prevBlend, blend.rider.index, B_POS, 3)[1] - at(prevBlend, blend.platform.index, B_POS, 3)[1];
    console.log(`arrival blend over 600 steps: ${physicsWords} physics words differ${firstDiff ? ` (first ${firstDiff})` : ''}; without the option ${arrivalsPlain} of 600 platform step-start poses at the end pose; with it ${platformMismatches} platform mismatches${firstMiss.length ? `: ${firstMiss.join('; ')}` : ''}, ${asleepMismatches} falling asleep; drawn rider-platform gap within ${gap.toExponential(2)} m (${held} of 1800 samples held; ${sleptSamples} on a fall-asleep step, within ${pinned.toExponential(2)} m with that shift taken out), ${gapBefore.toExponential(2)} m without the option; platform and rider within ${farthest.toFixed(2)} m of the origin, rider on the platform for ${riding} of 600 steps, ${riderOn.toFixed(3)} m above it at the end`);
    assert.equal(physicsWords, 0, `bound 2: ${firstDiff}`);
    assert.equal(arrivalsPlain, 600, 'bound 1: without the option every arrival writes the end pose');
    assert.equal(platformMismatches, 0, `bound 3: ${firstMiss.join('; ')}`);
    assert.ok(farthest <= 10, `bound 5: within 10 m (${farthest})`);
    // (bound 5 as written, gap <= 1e-5 m, missed at 5.55e-5 m; the pinned form is asserted in drawnGap above)

    // (Bound 7 runs in the 'compensated' scene below: with sleep on, World.save refuses after an arrival)

    // 4: a teleport snaps. Bound 4 as written (the whole step-start pose is the pose after a position-only set) missed.
    // Added 2026-12-05 after the first run: per field, as patchBody's position and rotation blocks write them
    const i = blend.rider.index;
    const turnBefore = await blend.world.solver.readBodies();
    blend.rider.set({ position: [-4, 2, -4] });
    blend.world.flushCommands();
    let r = await blend.world.solver.readBodies();
    assert.ok(same(at(r, i, B_INITIAL_POS, 3), at(r, i, B_POS, 3)), 'bound 4 (pinned): a position-only set snaps the position');
    assert.ok(same(at(r, i, B_INITIAL_ROT, 4), at(turnBefore, i, B_INITIAL_ROT, 4)), 'bound 4 (pinned): a position-only set keeps the rotation\'s step-start value');
    const dot = Math.min(1, Math.abs(at(r, i, B_INITIAL_ROT, 4).reduce((acc, x, k) => acc + x * at(r, i, B_ROT, 4)[k], 0)));
    console.log(`bound 4: after a position-only set the rotation's step start is ${(2 * Math.acos(dot)).toExponential(2)} rad from the rotation`);
    blend.rider.set({ position: [-4, 2.5, -4], rotation: [0, 0, 0, 1] });
    blend.world.flushCommands();
    r = await blend.world.solver.readBodies();
    assert.ok(same(start(r, i), pose(r, i)), 'bound 4 (pinned): a set of position and rotation snaps the whole pose');
  } finally {
    plain.world.destroy();
    blend.world.destroy();
  }
});

gpuTest('arrival under interpolate: physics bit for bit with compensated precision (a cloth with bending)', async (device) => {
  const build = async (interpolate: boolean) => {
    const world = await World.create({ device, maxBodies: 16, maxParticles: 64, dt: 1 / 30, interpolate });
    world.addBox({ size: [20, 1, 20], position: [0, -0.5, 0], fixed: true });
    for (let k = 0; k < 3; k++) world.addBox({ size: [0.4, 0.4, 0.4], position: [2, 0.2 + 0.45 * k, 2] });
    const platform = world.addBox({ size: [2, 0.2, 2], position: [-4, 1, -4], fixed: true })!;
    world.addBox({ size: [0.3, 0.3, 0.3], position: [-4, 1.25, -4] });
    const matrix = new THREE.Matrix4().makeTranslation(3, 2, -3).multiply(new THREE.Matrix4().makeRotationX(-Math.PI / 2));
    world.addCloth(new THREE.PlaneGeometry(1, 1, 7, 7), { matrix, stretch: 2e3, pins: [0, 7], bending: 2e-3 });
    world.flushCommands();
    assert.equal(world.solver.positionPrecision, 'compensated');
    return { world, platform };
  };
  const plain = await build(false);
  const blend = await build(true);
  try {
    let words = 0, firstDiff = '';
    for (let s = 1; s <= 600; s++) {
      for (const sc of [plain, blend]) {
        sc.platform.moveTo([-4 + Math.sin(s / 30), 1, -4]);
        sc.world.step();
      }
      const d = physicsDiff(await plain.world.solver.readBodies(), await blend.world.solver.readBodies());
      if (d.count && !words) firstDiff = `step ${s}: ${d.first}`;
      words += d.count;
    }
    console.log(`arrival blend, compensated: ${words} physics words differ over 600 steps${firstDiff ? ` (first ${firstDiff})` : ''}`);
    assert.equal(words, 0, `bound 2, compensated: ${firstDiff}`);

    // 7 (moved here 2026-12-05 after the first run): a save after an arrival, five more steps, restore
    const snap = await blend.world.save();
    const saved = await blend.world.solver.readBodies();
    for (let s = 601; s <= 605; s++) {
      blend.platform.moveTo([-4 + Math.sin(s / 30), 1, -4]);
      blend.world.step();
    }
    await blend.world.restore(snap);
    const back = await blend.world.solver.readBodies();
    assert.deepEqual(new Uint32Array(back.buffer, back.byteOffset, back.length), new Uint32Array(saved.buffer, saved.byteOffset, saved.length), 'bound 7: the records byte for byte');
  } finally {
    plain.world.destroy();
    blend.world.destroy();
  }
});

gpuTest('patchBody writeStart: false keeps the step-start pose, the default writes the new pose there', async (device) => {
  const ref = new Solver();
  new Rigid(ref, [20, 20, 1], 0, 0.5, [0, 0, -0.5]);
  const gpu = new GpuSolver3D(device, ref, { spatialSort: false });
  try {
    const scratch = new Solver();
    const first = gpu.addBodies([new Rigid(scratch, [0.5, 0.5, 0.5], 1, 0.5, [1, 2, 3])]);
    for (let s = 0; s < 5; s++) gpu.step();
    const before = await gpu.readBodies();
    const moved = new Rigid(scratch, [0.5, 0.5, 0.5], 1, 0.5, [4, 4, 2]);
    moved.positionAng.set(axisAngle([0, 0, 1], 1.1));
    gpu.patchBody(first, new Set(['position', 'rotation'] as const), moved, false, true, false);
    let r = await gpu.readBodies();
    assert.ok(same(start(r, first), start(before, first)), 'writeStart false: the step-start pose as it was');
    assert.ok(same(pose(r, first), [...moved.positionLin, ...moved.positionAng].map(Math.fround)), 'writeStart false: the pose written');
    // The options form beside it (2026-12-05)
    const turned = new Rigid(scratch, [0.5, 0.5, 0.5], 1, 0.5, [3, 5, 2]);
    turned.positionAng.set(axisAngle([1, 0, 0], 0.4));
    gpu.patchBody(first, new Set(['position', 'rotation'] as const), turned, { writeStart: false });
    r = await gpu.readBodies();
    assert.ok(same(start(r, first), start(before, first)), 'options form, writeStart false: the step-start pose as it was');
    assert.ok(same(pose(r, first), [...turned.positionLin, ...turned.positionAng].map(Math.fround)), 'options form, writeStart false: the pose written');
    gpu.patchBody(first, new Set(['position', 'rotation'] as const), moved);
    r = await gpu.readBodies();
    assert.ok(same(start(r, first), pose(r, first)), 'default: the new pose as the step-start pose');
  } finally {
    gpu.destroy();
  }
});
