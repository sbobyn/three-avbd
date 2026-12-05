// Hardening on the GPU (2026-12-05, STE-3664; docs/FINDINGS.md "Hardening"): joints.hardening against the reference's
// Solver.hardening (tests/hardening.test.ts), on scripts/plastic-yield-energy.ts's scene (three-destruction's report: a
// beam of 0.2 t on a static cube wall, one fixed joint with a yield torque; tonnes, metres, seconds), the joint put in
// with appendJoints({ yieldTorque }) as three-destruction does; with holdYield, as the bounds were stated. The portal
// frame's rows are in tests-gpu/portal-frame.gpu.test.ts.
//
// Bounds, stated before these tests were first run (the STE-3753 step 3 reply, accepted by the lead 2026-12-05, plus
// the GPU rows of tests-gpu/hold-yield.gpu.test.ts); h = 2 unless said:
//   (a) load, 6 substeps, both walls: peak bend 0.238 ± 0.02 rad; E − E0 up to the peak at most 0.01 kJ and at most
//       the reference's own rise plus 0.002 kJ.
//   (b) hit, 3 and 6 substeps, all four beam and wall pairs: peak bend 0.242 ± 0.015 rad; E − E0 at most 0.0015 kJ
//       and at most the reference's plus 0.0005 kJ.
//   Seeded single steps match the reference within 2e-5 in position and quaternion while the joint gives (the 1.2 m
//   load at the first three of substeps 12, 24, 36, ... in which the reference's joint gives).
//   Five runs of the 1.2 m load are bit for bit the same.
//   Not changed: with h = 2, joints that never yield (a fixed joint without a yield, one with a yield it never reaches,
//   a hinge and a ball joint, each holding a box under gravity) step bit for bit as without hardening, with and
//   without holdYield. No contacts in that scene: the rewrite touches only the fixed joint's dual (tests/hardening.test.ts
//   checks the module text).
//   breakOnPull (tests-gpu/joint-pull.gpu.test.ts's first bounds, cubes of 0.2 and 1 m): at h = 0.01 all three rows
//   (first bend at the yield within 3 %; a tear at breakBend to breakBend + 0.04 under a constant torque of Y + 3 I;
//   the break at the pull within 3 %). That rig's tear torque is 1 % over Y on the 0.2 m cube, and the hardened yield
//   at breakBend is Y (1 + h·0.5): at h = 2 it is 2 Y, which the rig never reaches (the option working, not a broken
//   tear), so the tear row runs at h = 0.01 (Y·1.005). At h = 2 the first-bend and pull rows, which no bend precedes.

import assert from 'node:assert/strict';
import { B_ANGVEL, B_POS, B_ROT, B_VEL, BODY_FLOATS, J_REST, J_REST_START, JOINT_FLOATS } from '../src/avbd3d/gpu/layout.ts';
import { GpuSolver3D } from '../src/avbd3d/gpu/solver.ts';
import { Rigid } from '../src/avbd3d/ref/body.ts';
import { Joint } from '../src/avbd3d/ref/forces.ts';
import { Solver } from '../src/avbd3d/ref/solver.ts';
import { type Joint as WorldJoint, type JointOptions, type Vec3, World } from '../src/lib/index.ts';
import { gpuTest } from './device.ts';

const M = 0.2;
const D = 0.5;
const G = 9.81;
const H = 2; // 1/rad
const momentAboutJoint = (t: number) => (M * (4 * D * D + t * t)) / 12 + M * D * D;

interface Case { wall: number; t: number; substeps: number; g: number; yieldTorque: number; omega: number }

const load = (wall: number): Case => ({ wall, t: 0.5, substeps: 6, g: G, yieldTorque: 0.8 * M * G * D, omega: 0 });
const hit = (substeps: number, t: number, wall: number): Case => ({ wall, t, substeps, g: 0, yieldTorque: 0.5, omega: Math.sqrt((2 * 0.5 * 0.3) / momentAboutJoint(t)) });

/** The bodies in the reference, with holdYield and hardening h (the joint only with `joint`). */
function scene(c: Case, joint: boolean): { ref: Solver; joint?: Joint } {
  const ref = new Solver();
  ref.dt = 1 / (60 * c.substeps);
  ref.gravity = -c.g;
  ref.holdYield = true;
  ref.hardening = H;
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

/** Kinetic + potential + the hardened yield's work (kJ) from a beam's velocities, height and the joint's bend. */
function energy(c: Case, moment: ArrayLike<number>, v: ArrayLike<number>, w: ArrayLike<number>, z: number, bend: number): number {
  return 0.5 * M * (v[0] ** 2 + v[1] ** 2 + v[2] ** 2) + 0.5 * (moment[0] * w[0] ** 2 + moment[1] * w[1] ** 2 + moment[2] * w[2] ** 2) + M * c.g * z + c.yieldTorque * (bend + (H * bend * bend) / 2);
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
async function runGpu(device: GPUDevice, c: Case, frames: number): Promise<Run> {
  const { ref } = scene(c, false);
  const gpu = new GpuSolver3D(device, ref, { spatialSort: false, joints: { holdYield: true, hardening: H } });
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

gpuTest('hardening (a): a beam under a sustained overload stops where the hardened plastic work says, on either wall (GPU)', async (device) => {
  const out: string[] = [];
  for (const wall of [1.2, 0.1]) {
    const c = load(wall);
    const { peak, rise } = await runGpu(device, c, 120);
    const ref = runRef(c, 120);
    out.push(`${wall} m: ${peak.toFixed(4)} rad, E − E0 ${rise.toFixed(5)} kJ (reference ${ref.peak.toFixed(4)}, ${ref.rise.toFixed(5)})`);
    assert.ok(Math.abs(peak - 0.238) <= 0.02, `wall ${wall}: peak bend ${peak}`);
    assert.ok(rise <= 0.01 && rise <= ref.rise + 0.002, `wall ${wall}: E − E0 ${rise} kJ (reference ${ref.rise})`);
  }
  console.log(`hardening, load (h ${H}): ${out.join('; ')}`);
});

gpuTest('hardening (b): a hit bends as far as its energy pays for against the hardened yield, on either wall, at 3 and 6 substeps (GPU)', async (device) => {
  const out: string[] = [];
  for (const substeps of [3, 6]) {
    for (const [t, wall] of [[0.06, 0.1], [0.06, 1.2], [0.5, 0.1], [0.5, 1.2]]) {
      const c = hit(substeps, t, wall);
      const { peak, rise } = await runGpu(device, c, 90);
      const ref = runRef(c, 90);
      out.push(`t ${t} on ${wall} m at ${substeps}: ${peak.toFixed(4)} rad (reference ${ref.peak.toFixed(4)}), E − E0 ${rise.toFixed(5)} kJ`);
      assert.ok(Math.abs(peak - 0.242) <= 0.015, `t ${t}, wall ${wall}, ${substeps} substeps: peak bend ${peak}`);
      assert.ok(rise <= 0.0015 && rise <= ref.rise + 0.0005, `t ${t}, wall ${wall}, ${substeps} substeps: E − E0 ${rise} kJ (reference ${ref.rise})`);
    }
  }
  console.log(`hardening, hit (h ${H}): ${out.join('; ')}`);
});

gpuTest('hardening: seeded single steps match the reference while the joint gives', async (device) => {
  const { ref, joint } = scene(load(1.2), true);
  let step = 0, worst = 0;
  const compared: number[] = [];
  for (let at = 12; compared.length < 3 && at <= 720; at += 12) {
    while (step < at) {
      ref.step();
      step++;
    }
    const gpu = new GpuSolver3D(device, ref, { spatialSort: false, joints: { holdYield: true, hardening: H } });
    for (const flag of ['matchNearest', 'faceBias', 'reuseContacts', 'startAtRest', 'massPenalty'] as const) gpu.params[flag] = false;
    gpu.seedFrom(ref);
    gpu.fixedColors = gpu.sequentialColors();
    const before = joint!.bend;
    gpu.step();
    ref.step();
    step++;
    if (joint!.bend > before) {
      compared.push(at);
      const bodies = await gpu.readBodies();
      const o = gpu.gpuIndex(1) * BODY_FLOATS;
      const got = [...bodies.subarray(o + B_POS, o + B_POS + 3), ...bodies.subarray(o + B_ROT, o + B_ROT + 4)];
      const want = [...ref.bodies[1].positionLin, ...ref.bodies[1].positionAng];
      const d = Math.max(...want.map((v, k) => Math.abs(got[k] - v)));
      worst = Math.max(worst, d);
      assert.ok(d < 2e-5, `substep ${at}: pose diff ${d}`);
    }
    gpu.destroy();
  }
  assert.equal(compared.length, 3, `three steps in which the joint gives: ${compared.join(', ')}`);
  console.log(`hardening, seeded steps at ${compared.join(', ')}: pose ${worst.toExponential(2)}`);
});

gpuTest('hardening: five runs of the same load are bit for bit the same (GPU)', async (device) => {
  const runs: Run[] = [];
  for (let k = 0; k < 5; k++) runs.push(await runGpu(device, load(1.2), 120));
  for (let k = 1; k < 5; k++) {
    assert.equal(runs[k].peak, runs[0].peak, `run ${k}: peak`);
    assert.deepEqual(runs[k].last, runs[0].last, `run ${k}: the beam's and the joint's last records`);
  }
  console.log(`hardening, five runs: peak ${runs[0].peak} each`);
});

gpuTest('hardening: joints that never yield step bit for bit as without it (fixed, a yield never reached, hinge, ball; with and without holdYield)', async (device) => {
  const run = async (joints: { holdYield?: boolean; hardening?: number }): Promise<number[]> => {
    const world = await World.create({ device, maxBodies: 16, joints });
    try {
      const out: WorldJoint[] = [];
      const boxes = [];
      const kinds: JointOptions[] = [
        { type: 'fixed', anchorA: [0.2, 0, 0], anchorB: [-0.5, 0, 0] },
        { type: 'fixed', anchorA: [0.2, 0, 0], anchorB: [-0.5, 0, 0], yieldTorque: 1e6 },
        { type: 'hinge', anchorA: [0.2, 0, 0], anchorB: [-0.5, 0, 0], axisA: [0, 0, 1] },
        { type: 'ball', anchorA: [0.2, 0, 0], anchorB: [-0.5, 0, 0] },
      ];
      for (const [k, options] of kinds.entries()) {
        const z = 2 * k;
        const post = world.addBox({ size: [0.4, 0.4, 0.4], position: [0, 3, z], fixed: true })!;
        const arm = world.addBox({ size: [1, 0.2, 0.2], position: [0.7, 3, z], massProperties: { mass: 20, moments: [(20 * 0.08) / 12, (20 * 1.04) / 12, (20 * 1.04) / 12] } })!;
        arm.applyImpulse([0, 0, 3]);
        boxes.push(arm);
        out.push(world.addJoint(post, arm, options));
      }
      for (let s = 0; s < 120; s++) world.step();
      await world.read();
      assert.ok(out.every((j) => !j.broken && j.bend < 1e-6), `none yields or breaks: ${out.map((j) => j.bend)}`);
      return [...boxes.flatMap((b) => [...b.position, ...b.rotation, ...b.velocity, ...b.angularVelocity])];
    } finally {
      world.destroy();
    }
  };
  assert.deepEqual(await run({ holdYield: true, hardening: H }), await run({ holdYield: true }), 'with holdYield');
  assert.deepEqual(await run({ hardening: H }), await run({}), 'without holdYield');
});

gpuTest('hardening: a fixed joint with yieldTorque, breakBend and a pull with breakOnPull yields, tears and breaks (cubes of 0.2 and 1 m; h 0.01, and h 2 without the tear)', async (device) => {
  // tests-gpu/joint-pull.gpu.test.ts's rig and first bounds: no gravity, a fixed cube and a free one of 1 kg beside it
  const Y = 2, B = 0.5, P = 50;
  const options: JointOptions = { yieldTorque: Y, breakBend: B, breakForce: P, breakOnPull: true };
  const moment = (side: number): number => (side * side) / 6;
  const run = async (h: number, side: number, load: (s: number) => { torque?: number; force?: number }, steps: number, stop: (j: WorldJoint) => boolean) => {
    const world = await World.create({ device, maxBodies: 4, gravity: [0, 0, 0], joints: { holdYield: true, hardening: h } });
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
  for (const h of [0.01, H]) {
    for (const side of [0.2, 1]) {
      const y = await run(h, side, (s) => ({ torque: 0.3 * Y * 1.01 ** s }), 400, (j) => j.bend > 1e-4);
      within(y.load.torque!, Y, 0.03, `h ${h}, ${side} m: first bend`);
      assert.equal(y.broken, false);
      let tore = '';
      if (h < 1) {
        const tear = await run(h, side, () => ({ torque: Y + 3 * moment(side) }), 240, (j) => j.broken);
        assert.ok(tear.broken, `h ${h}, ${side} m: tore`);
        assert.ok(tear.bend >= B && tear.bend <= B + 0.04, `h ${h}, ${side} m: bend at the tear ${tear.bend}`);
        assert.ok(tear.before.bend <= B, `h ${h}, ${side} m: a step before ${tear.before.bend}`);
        tore = `, tears at ${tear.bend.toFixed(4)} rad`;
      }
      const pull = await run(h, side, (s) => ({ force: 0.1 * P * 1.01 ** s }), 400, (j) => j.broken);
      within(pull.load.force!, P, 0.03, `h ${h}, ${side} m: pull at the break`);
      within(pull.before.linear, pull.load.force! / 1.01, 0.03, `h ${h}, ${side} m: |λ_lin| a step before`);
      out.push(`h ${h}, ${side} m: bends at ${y.load.torque!.toFixed(4)} N·m${tore}, breaks at ${pull.load.force!.toFixed(3)} N`);
    }
  }
  console.log(`hardening, breakOnPull: ${out.join('; ')}`);
});
