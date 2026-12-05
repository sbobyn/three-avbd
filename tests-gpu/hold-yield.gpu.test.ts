// Hold yield on the GPU (2026-12-04, STE-3753; docs/FINDINGS.md "Hold yield"): joints.holdYield against the reference's
// Solver.holdYield (tests/hold-yield.test.ts), on scripts/plastic-yield-energy.ts's scene (three-destruction's report: a
// beam of 0.2 t on a static cube wall, one fixed joint with a yield torque; tonnes, metres, seconds), the joint put in
// with appendJoints({ yieldTorque }) as three-destruction does. Whether a joint has yielded this step is the record's
// c0Lin.w (layout.ts J_YIELDED_THIS_STEP), which warmStartJoints clears every step.
//
// Bounds, stated before these tests were first run (the reference's, tests/hold-yield.test.ts, plus):
//   (a) load at 3 and 6 substeps: peak bend 1.131 ± 0.02 rad on the 1.2 m and 0.1 m walls; E − E0 up to the peak at
//       most 0.01 kJ, and at most the reference's own rise in the same case plus 0.002 kJ (0.2 % of the plastic work).
//   (b) hit at 3 and 6 substeps, beams 0.06 and 0.5 m thick on both walls: peak bend 0.300 ± 0.015 rad; E − E0 at most
//       0.0015 kJ, and at most the reference's plus 0.0005 kJ (0.3 % of the hit's energy).
//   Seeded single steps match the reference with the option on within 2e-5 in position and quaternion while the joint
//   gives, as the other seeded parity tests (tests-gpu/hinge.gpu.test.ts).
//   Five runs of the same load are bit for bit the same.
//   A World of yielding plastic joints whose arms land on the ground holds no step (heldSteps 0, overflowSteps 0).
//   (g) with the option, tests-gpu/joint-pull.gpu.test.ts's first bounds hold: yieldTorque, breakBend and a pull with
//       breakOnPull, cubes of 0.2 and 1 m.

import assert from 'node:assert/strict';
import { B_ANGVEL, B_POS, B_ROT, B_VEL, BODY_FLOATS, J_REST, J_REST_START, J_YIELDED_THIS_STEP, JOINT_FLOATS } from '../src/avbd3d/gpu/layout.ts';
import { GpuSolver3D } from '../src/avbd3d/gpu/solver.ts';
import { Rigid } from '../src/avbd3d/ref/body.ts';
import { Joint } from '../src/avbd3d/ref/forces.ts';
import { Solver } from '../src/avbd3d/ref/solver.ts';
import { type Joint as WorldJoint, type JointOptions, type Vec3, World } from '../src/lib/index.ts';
import { gpuTest } from './device.ts';

const M = 0.2;
const D = 0.5;
const G = 9.81;
const momentAboutJoint = (t: number) => (M * (4 * D * D + t * t)) / 12 + M * D * D;

interface Case { wall: number; t: number; substeps: number; g: number; yieldTorque: number; omega: number }

/** The bodies in the reference (the joint only with `joint`). */
function scene(c: Case, joint: boolean, on = true): { ref: Solver; joint?: Joint } {
  const ref = new Solver();
  ref.dt = 1 / (60 * c.substeps);
  ref.gravity = -c.g;
  ref.holdYield = on;
  new Rigid(ref, [c.wall, c.wall, c.wall], 0, 0.5, [-c.wall / 2, 0, 4]);
  const beam = new Rigid(ref, [2 * D, c.t, c.t], 1, 0.5, [D, 0, 4]);
  beam.mass = M;
  beam.moment.set([(M * 2 * c.t * c.t) / 12, (M * (4 * D * D + c.t * c.t)) / 12, (M * (4 * D * D + c.t * c.t)) / 12]);
  beam.velocityAng.set([0, c.omega, 0]);
  beam.velocityLin.set([0, 0, -c.omega * D]);
  if (!joint) return { ref };
  const j = new Joint(ref, ref.bodies[0], beam, [c.wall / 2, 0, 0], [-D, 0, 0], Infinity, Infinity, Infinity);
  j.yield = c.yieldTorque / j.torqueArm;
  return { ref, joint: j };
}

/** Kinetic + potential + the yield's work (kJ) from a beam's velocities, height and the joint's bend. */
function energy(c: Case, moment: ArrayLike<number>, v: ArrayLike<number>, w: ArrayLike<number>, z: number, bend: number): number {
  return 0.5 * M * (v[0] ** 2 + v[1] ** 2 + v[2] ** 2) + 0.5 * (moment[0] * w[0] ** 2 + moment[1] * w[1] ** 2 + moment[2] * w[2] ** 2) + M * c.g * z + c.yieldTorque * bend;
}

/** How far a rest has turned from where it started (rad). */
function bendOf(a: ArrayLike<number>, b: ArrayLike<number>): number {
  const [ax, ay, az, aw] = [-a[0], -a[1], -a[2], a[3]];
  const x = aw * b[0] + ax * b[3] + ay * b[2] - az * b[1], y = aw * b[1] - ax * b[2] + ay * b[3] + az * b[0];
  const z = aw * b[2] + ax * b[1] - ay * b[0] + az * b[3], w = aw * b[3] - ax * b[0] - ay * b[1] - az * b[2];
  return 2 * Math.atan2(Math.hypot(x, y, z), Math.abs(w));
}

interface Run { peak: number; rise: number; last: number[] }

/** The reference run: peak bend and the largest E − E0 (kJ) up to it. */
function runRef(c: Case, frames: number): Run {
  const { ref, joint } = scene(c, true);
  const beam = ref.bodies[1];
  const e = () => energy(c, beam.moment, beam.velocityLin, beam.velocityAng, beam.positionLin[2], joint!.bend);
  const e0 = e();
  let peak = 0, rise = 0, riseAtPeak = 0;
  for (let f = 0; f < frames; f++) {
    for (let s = 0; s < c.substeps; s++) ref.step();
    rise = Math.max(rise, e() - e0);
    if (joint!.bend > peak) {
      peak = joint!.bend;
      riseAtPeak = rise;
    }
  }
  return { peak, rise: riseAtPeak, last: [...beam.positionLin, ...beam.positionAng] };
}

/** The GPU run as three-destruction makes it, read back every frame: peak bend, the largest E − E0 (kJ) up to it, and the beam's last state. */
async function runGpu(device: GPUDevice, c: Case, frames: number, on: boolean): Promise<Run> {
  const { ref } = scene(c, false);
  const gpu = new GpuSolver3D(device, ref, { spatialSort: false, ...(on ? { joints: { holdYield: true } } : {}) });
  const b = gpu.gpuIndex(1);
  const [slot] = gpu.appendJoints([{ a: gpu.gpuIndex(0), b, rA: [c.wall / 2, 0, 0], rB: [-D, 0, 0], yieldTorque: c.yieldTorque }]);
  const m = ref.bodies[1].moment;
  let last: number[] = [];
  const read = async (): Promise<number[]> => {
    const bodies = await gpu.readBodies();
    const j = (await gpu.readJoints()).subarray(slot * JOINT_FLOATS);
    const o = b * BODY_FLOATS;
    const bend = bendOf(j.subarray(J_REST_START, J_REST_START + 4), j.subarray(J_REST, J_REST + 4));
    last = [...bodies.subarray(o, o + BODY_FLOATS), ...j.subarray(0, JOINT_FLOATS)];
    return [bend, energy(c, m, bodies.subarray(o + B_VEL, o + B_VEL + 3), bodies.subarray(o + B_ANGVEL, o + B_ANGVEL + 3), bodies[o + B_POS + 2], bend)];
  };
  const [, e0] = await read();
  let peak = 0, rise = 0, riseAtPeak = 0;
  for (let f = 0; f < frames; f++) {
    for (let s = 0; s < c.substeps; s++) gpu.step();
    const [bend, e] = await read();
    rise = Math.max(rise, e - e0);
    if (bend > peak) {
      peak = bend;
      riseAtPeak = rise;
    }
  }
  gpu.destroy();
  return { peak, rise: riseAtPeak, last };
}

gpuTest('hold yield (a): a beam under a sustained overload stops where the plastic work says, on either wall, at 3 and 6 substeps (GPU)', async (device) => {
  const yieldTorque = 0.8 * M * G * D;
  const out: string[] = [];
  for (const substeps of [3, 6]) {
    for (const wall of [1.2, 0.1]) {
      const c = { wall, t: 0.5, substeps, g: G, yieldTorque, omega: 0 };
      const { peak, rise } = await runGpu(device, c, 120, true);
      const ref = runRef(c, 120);
      out.push(`${wall} m at ${substeps}: ${peak.toFixed(3)} rad, E − E0 ${rise.toFixed(4)} kJ (reference ${ref.peak.toFixed(3)}, ${ref.rise.toFixed(4)})`);
      assert.ok(Math.abs(peak - 1.131) <= 0.02, `wall ${wall}, ${substeps} substeps: peak bend ${peak}`);
      assert.ok(rise <= 0.01 && rise <= ref.rise + 0.002, `wall ${wall}, ${substeps} substeps: E − E0 ${rise} kJ (reference ${ref.rise})`);
    }
  }
  const plain = await runGpu(device, { wall: 1.2, t: 0.5, substeps: 6, g: G, yieldTorque, omega: 0 }, 120, false);
  assert.ok(plain.peak > 3, `without the option the 1.2 m wall's beam spins: ${plain.peak}`);
  console.log(`hold yield, load: ${out.join('; ')}; without the option (1.2 m, 6 substeps) ${plain.peak.toFixed(3)} rad`);
});

gpuTest('hold yield (b): a hit bends as far as its energy pays for, on either wall, at 3 and 6 substeps (GPU)', async (device) => {
  const yieldTorque = 0.5;
  const out: string[] = [];
  for (const substeps of [3, 6]) {
    for (const [t, wall] of [[0.06, 0.1], [0.06, 1.2], [0.5, 0.1], [0.5, 1.2]]) {
      const c = { wall, t, substeps, g: 0, yieldTorque, omega: Math.sqrt((2 * yieldTorque * 0.3) / momentAboutJoint(t)) };
      const { peak, rise } = await runGpu(device, c, 90, true);
      const ref = runRef(c, 90);
      out.push(`t ${t} on ${wall} m at ${substeps}: ${peak.toFixed(3)} rad, E − E0 ${rise.toFixed(4)} kJ`);
      assert.ok(Math.abs(peak - 0.3) <= 0.015, `t ${t}, wall ${wall}, ${substeps} substeps: peak bend ${peak}`);
      assert.ok(rise <= 0.0015 && rise <= ref.rise + 0.0005, `t ${t}, wall ${wall}, ${substeps} substeps: E − E0 ${rise} kJ (reference ${ref.rise})`);
    }
  }
  console.log(`hold yield, hit: ${out.join('; ')}`);
});

gpuTest('hold yield: seeded single steps match the reference with the option on, while the joint gives', async (device) => {
  const c = { wall: 1.2, t: 0.5, substeps: 6, g: G, yieldTorque: 0.8 * M * G * D, omega: 0 };
  const { ref, joint } = scene(c, true);
  let step = 0, worst = 0;
  for (const at of [60, 240, 360]) {
    while (step < at) {
      ref.step();
      step++;
    }
    const gpu = new GpuSolver3D(device, ref, { spatialSort: false, joints: { holdYield: true } });
    for (const flag of ['matchNearest', 'faceBias', 'reuseContacts', 'startAtRest', 'massPenalty'] as const) gpu.params[flag] = false;
    gpu.seedFrom(ref);
    gpu.fixedColors = gpu.sequentialColors();
    const before = joint!.bend;
    gpu.step();
    ref.step();
    step++;
    assert.ok(joint!.bend > before, `step ${at}: the joint gives in the step compared (${before} to ${joint!.bend})`);
    const [bodies, joints] = [await gpu.readBodies(), await gpu.readJoints()];
    assert.equal(joints[J_YIELDED_THIS_STEP], 1, `step ${at}: the record says it yielded this step`);
    const o = gpu.gpuIndex(1) * BODY_FLOATS;
    const got = [...bodies.subarray(o + B_POS, o + B_POS + 3), ...bodies.subarray(o + B_ROT, o + B_ROT + 4)];
    const want = [...ref.bodies[1].positionLin, ...ref.bodies[1].positionAng];
    const d = Math.max(...want.map((v, k) => Math.abs(got[k] - v)));
    worst = Math.max(worst, d);
    assert.ok(d < 2e-5, `step ${at}: pose diff ${d}`);
    gpu.destroy();
  }
  console.log(`hold yield, seeded steps at 60, 240, 360: pose ${worst.toExponential(2)}`);
});

gpuTest('hold yield: five runs of the same load are bit for bit the same (GPU)', async (device) => {
  const c = { wall: 1.2, t: 0.5, substeps: 6, g: G, yieldTorque: 0.8 * M * G * D, omega: 0 };
  const runs: Run[] = [];
  for (let k = 0; k < 5; k++) runs.push(await runGpu(device, c, 120, true));
  for (let k = 1; k < 5; k++) {
    assert.equal(runs[k].peak, runs[0].peak, `run ${k}: peak`);
    assert.deepEqual(runs[k].last, runs[0].last, `run ${k}: the beam's and the joint's last records`);
  }
  console.log(`hold yield, five runs: peak ${runs[0].peak} each`);
});

gpuTest('hold yield: a World of yielding plastic joints that touch the ground holds no step', async (device) => {
  // Six 1 m × 0.2 m × 0.2 m arms of 20 kg (y up) welded to fixed posts 0.6 m over the ground, yield 0.6 times their
  // weight torque: each bends until its end lands on the ground (about 0.5 rad), then rests on it, the World made with
  // the default adaptive storage and guard
  const world = await World.create({ device, maxBodies: 16, joints: { holdYield: true } });
  try {
    world.addBox({ size: [20, 1, 20], position: [0, -0.5, 0], fixed: true });
    const joints: WorldJoint[] = [];
    for (let k = 0; k < 6; k++) {
      const z = 2 * k - 5;
      const post = world.addBox({ size: [0.4, 0.4, 0.4], position: [0, 0.6, z], fixed: true })!;
      const arm = world.addBox({ size: [1, 0.2, 0.2], position: [0.7, 0.6, z], massProperties: { mass: 20, moments: [(20 * 0.08) / 12, (20 * 1.04) / 12, (20 * 1.04) / 12] } })!;
      joints.push(world.addJoint(post, arm, { type: 'fixed', anchorA: [0.2, 0, 0], anchorB: [-0.5, 0, 0], yieldTorque: 0.6 * 20 * G * 0.5 }));
    }
    for (let s = 0; s < 300; s++) world.step();
    await world.read();
    const { heldSteps, overflowSteps } = await world.readContactStorage();
    const bends = joints.map((j) => j.bend);
    assert.ok(bends.every((b) => b > 0.1 && b < 1), `every joint yielded, and the ground stopped it: ${bends.map((b) => b.toFixed(3))}`);
    assert.equal(heldSteps ?? 0, 0, 'held steps');
    assert.equal(overflowSteps, 0, 'overflow steps');
    console.log(`hold yield, World of six plastic arms on the ground: bends ${bends.map((b) => b.toFixed(3)).join(', ')} rad; held ${heldSteps ?? 0}, overflow ${overflowSteps}`);
  } finally {
    world.destroy();
  }
});

gpuTest('hold yield (g): a fixed joint with yieldTorque, breakBend and a pull with breakOnPull yields, tears and breaks as without it (cubes of 0.2 and 1 m)', async (device) => {
  // tests-gpu/joint-pull.gpu.test.ts's rig and first bounds: no gravity, a fixed cube and a free one of 1 kg beside it
  const Y = 2, B = 0.5, P = 50;
  const options: JointOptions = { yieldTorque: Y, breakBend: B, breakForce: P, breakOnPull: true };
  const moment = (side: number): number => (side * side) / 6;
  const run = async (side: number, load: (s: number) => { torque?: number; force?: number }, steps: number, stop: (j: WorldJoint) => boolean) => {
    const world = await World.create({ device, maxBodies: 4, gravity: [0, 0, 0], joints: { holdYield: true } });
    try {
      const size: Vec3 = [side, side, side];
      const base = world.addBox({ size, position: [0, 0, 0], fixed: true })!;
      const I = moment(side);
      const cube = world.addBox({ size, position: [side, 0, 0], massProperties: { mass: 1, moments: [I, I, I] } })!;
      const joint = world.addJoint(base, cube, { type: 'fixed', anchorA: [side, 0, 0], anchorB: [0, 0, 0], ...options });
      let before = { bend: 0, linear: 0 };
      for (let s = 0; s < steps; s++) {
        const l = load(s);
        cube.clearForces();
        if (l.torque) cube.applyTorque([0, 0, l.torque]);
        if (l.force) cube.applyForce([l.force, 0, 0]);
        world.step();
        await world.read();
        if (stop(joint)) return { load: l, bend: joint.bend, broken: joint.broken, before };
        before = { bend: joint.bend, linear: joint.force.linear };
      }
      return { load: {}, bend: joint.bend, broken: joint.broken, before };
    } finally {
      world.destroy();
    }
  };
  const within = (x: number, want: number, rel: number, what: string) => assert.ok(Math.abs(x - want) <= rel * want, `${what}: ${x}, want ${want} within ${100 * rel} %`);
  const out: string[] = [];
  for (const side of [0.2, 1]) {
    const y = await run(side, (s) => ({ torque: 0.3 * Y * 1.01 ** s }), 400, (j) => j.bend > 1e-4);
    within(y.load.torque!, Y, 0.03, `${side} m: first bend`);
    assert.equal(y.broken, false);
    const tear = await run(side, () => ({ torque: Y + 3 * moment(side) }), 240, (j) => j.broken);
    assert.ok(tear.broken, `${side} m: tore`);
    assert.ok(tear.bend >= B && tear.bend <= B + 0.04, `${side} m: bend at the tear ${tear.bend}`);
    assert.ok(tear.before.bend <= B, `${side} m: a step before ${tear.before.bend}`);
    const pull = await run(side, (s) => ({ force: 0.1 * P * 1.01 ** s }), 400, (j) => j.broken);
    within(pull.load.force!, P, 0.03, `${side} m: pull at the break`);
    within(pull.before.linear, pull.load.force! / 1.01, 0.03, `${side} m: |λ_lin| a step before`);
    out.push(`${side} m: bends at ${y.load.torque!.toFixed(4)} N·m, tears at ${tear.bend.toFixed(4)} rad, breaks at ${pull.load.force!.toFixed(3)} N`);
  }
  console.log(`hold yield (g): ${out.join('; ')}`);
});
