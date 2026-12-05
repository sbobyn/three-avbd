// Hold yield (2026-12-04, STE-3753; docs/FINDINGS.md "Hold yield"): the opt-in after which a plastic fixed joint that
// has yielded in a step does not unload in the step's later iterations (Solver.holdYield in the reference; a joint
// tuning of the GPU solve module, joints.holdYield, src/avbd3d/gpu/wgsl-joint-tuning.ts, whose GPU side is in
// tests-gpu/hold-yield.gpu.test.ts).
//
// The scene is scripts/plastic-yield-energy.ts's (three-destruction's report, in tonnes, metres and seconds): a static
// cube wall of side w with its +x face at x = 0, a beam 1 m × t × t of 0.2 t along +x from it, one fixed joint at the
// face's centre with a yield torque. Its torque arm |size_a + size_b|² is 10.62 m² on the 1.2 m wall (t 0.5) and
// 1.93 m² on the 0.1 m wall. Without the option the 1.2 m wall's beam spins under a sustained overload and over-bends
// a hit at 3 substeps (FINDINGS 2026-12-04 "A plastic joint gains energy when its torque arm is large").
//
// Bounds, stated before the option was built (the design round, docs/PLASTIC_SHELL_DESIGN.md); "step" is an engine
// step of 1/60 s:
//   (a) load, 6 substeps: peak bend 1.131 ± 0.02 rad on both walls; E − E0 up to the peak at most 0.01 kJ.
//   (b) hit, 3 and 6 substeps: peak bend 0.300 ± 0.015 rad for all four beam and wall pairs; E − E0 at most 0.0015 kJ.
//   (e) no chatter: with the yield 0.98 and 1.02 times the weight torque, the bend grows less than 1e-4 rad over
//       steps 300 to 600.
//   (f) a load ramped through the yield (gravity 0 to 1.2 g over 200 steps): the bend passes 1e-4 rad at a weight
//       torque within 0.97 to 1.05 times the yield.
//   Every test in tests/joints.test.ts (its plastic and breaking ones among them) passes with the option forced on.
//   A joint that never yields steps bit for bit as without the option.
// Missed, with the option off as well, and not this option's (the joint's slack start, its own issue): below the
// yield nothing gives, (e)'s 1.02 case staying under 1e-4 rad, and the same scene in kilograms.

import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import { test } from 'node:test';
import { checkJointTuning, tuneJointsWGSL } from '../src/avbd3d/gpu/wgsl-joint-tuning.ts';
import { sensorProofSolveWGSL, solveBodyAuxWGSL, solveWGSLFor } from '../src/avbd3d/gpu/wgsl-solve.ts';
import { Rigid } from '../src/avbd3d/ref/body.ts';
import { Joint } from '../src/avbd3d/ref/forces.ts';
import { Solver } from '../src/avbd3d/ref/solver.ts';

const M = 0.2; // t
const D = 0.5; // m, the joint to the beam's centre
const G = 9.81;
const momentAboutJoint = (t: number) => (M * (4 * D * D + t * t)) / 12 + M * D * D;

interface Case { wall: number; t: number; substeps: number; g: number; yieldTorque: number; omega: number }

function scene(c: Case, on: boolean): { ref: Solver; beam: Rigid; joint: Joint } {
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
  const joint = new Joint(ref, ref.bodies[0], beam, [c.wall / 2, 0, 0], [-D, 0, 0], Infinity, Infinity, Infinity);
  joint.yield = c.yieldTorque / joint.torqueArm;
  return { ref, beam, joint };
}

/** Kinetic + potential + the yield's work (kJ); the beam turns about y, so its spin is about its own y. */
function energy(c: Case, beam: Rigid, joint: Joint): number {
  const v = beam.velocityLin, w = beam.velocityAng, m = beam.moment;
  return 0.5 * M * (v[0] ** 2 + v[1] ** 2 + v[2] ** 2) + 0.5 * (m[0] * w[0] ** 2 + m[1] * w[1] ** 2 + m[2] * w[2] ** 2) + M * c.g * beam.positionLin[2] + c.yieldTorque * joint.bend;
}

/** Peak bend and the largest E − E0 up to it, over `frames` steps of 1/60 s. */
function run(c: Case, frames: number, on = true): { peak: number; rise: number } {
  const { ref, beam, joint } = scene(c, on);
  const e0 = energy(c, beam, joint);
  let peak = 0, rise = 0, riseAtPeak = 0;
  for (let f = 0; f < frames; f++) {
    for (let s = 0; s < c.substeps; s++) ref.step();
    rise = Math.max(rise, energy(c, beam, joint) - e0);
    if (joint.bend > peak) {
      peak = joint.bend;
      riseAtPeak = rise;
    }
  }
  return { peak, rise: riseAtPeak };
}

test('hold yield: the option is checked, and rewrites the fixed joint\'s dual in every built-in solve module', () => {
  assert.equal(checkJointTuning({ holdYield: false }, 'x'), null, 'false changes nothing');
  assert.deepEqual({ ...checkJointTuning({ holdYield: true }, 'x') }, { holdYield: true });
  for (const holdYield of [1, 'true', null]) {
    assert.throws(() => checkJointTuning({ holdYield } as never, 'World.create'), /World\.create: joints\.holdYield must be a boolean/, String(holdYield));
  }
  const t = checkJointTuning({ holdYield: true }, 'x');
  for (const code of [solveBodyAuxWGSL, sensorProofSolveWGSL, solveWGSLFor('rigid', false, false), solveWGSLFor('none', true, false), solveWGSLFor('particles', true, true), solveWGSLFor('none', true, false, true)]) {
    const tuned = tuneJointsWGSL(code, t);
    assert.ok(tuned.includes('const JOINT_HOLD_YIELD: bool = true;'));
    assert.equal(tuned.split('} else if (k.c0Lin.w != 0.0 && ').length - 1, 1, 'the held yield, once');
    assert.equal(tuned.split('joints[j].c0Lin = vec4f(k.c0Lin.xyz, 1.0);').length - 1, 1, 'the flag, set once');
    // The step's warm start clears the flag: the default line, unchanged
    assert.ok(tuned.includes('  joints[j].c0Lin = vec4f(jointLinC(k, a, b), 0.0);\n  joints[j].c0Ang = vec4f(jointAngC(k, a, b), k.c0Ang.w);'), 'warmStartJoints clears c0Lin.w');
    assert.equal(tuneJointsWGSL(code, null), code, 'without tuning, the module as it was');
  }
  assert.throws(() => tuneJointsWGSL('fn dualJoint() {}', t), /no longer holds the fixed joint's yield/);
});

test('hold yield (a): a beam under a sustained overload stops where the plastic work says, on either wall (reference)', () => {
  const yieldTorque = 0.8 * M * G * D;
  for (const wall of [1.2, 0.1]) {
    const { peak, rise } = run({ wall, t: 0.5, substeps: 6, g: G, yieldTorque, omega: 0 }, 120);
    assert.ok(Math.abs(peak - 1.131) <= 0.02, `wall ${wall}: peak bend ${peak}`);
    assert.ok(rise <= 0.01, `wall ${wall}: E − E0 ${rise} kJ`);
  }
  assert.ok(run({ wall: 1.2, t: 0.5, substeps: 6, g: G, yieldTorque, omega: 0 }, 120, false).peak > 3, 'without the option the 1.2 m wall\'s beam spins');
});

test('hold yield (b): a hit bends as far as its energy pays for, at 3 and 6 substeps (reference)', () => {
  const yieldTorque = 0.5;
  for (const substeps of [3, 6]) {
    for (const [t, wall] of [[0.06, 0.1], [0.06, 1.2], [0.5, 0.1], [0.5, 1.2]]) {
      const omega = Math.sqrt((2 * yieldTorque * 0.3) / momentAboutJoint(t));
      const { peak, rise } = run({ wall, t, substeps, g: 0, yieldTorque, omega }, 90);
      assert.ok(Math.abs(peak - 0.3) <= 0.015, `${substeps} substeps, t ${t}, wall ${wall}: peak bend ${peak}`);
      assert.ok(rise <= 0.0015, `${substeps} substeps, t ${t}, wall ${wall}: E − E0 ${rise} kJ`);
    }
  }
});

test('hold yield (e): held just above and just below its yield, a joint comes to rest and stays there (reference)', () => {
  for (const wall of [1.2, 0.1]) {
    for (const f of [1.02, 0.98]) {
      const c = { wall, t: 0.5, substeps: 6, g: G, yieldTorque: f * M * G * D, omega: 0 };
      const { ref, joint } = scene(c, true);
      let at300 = 0;
      for (let s = 1; s <= 600; s++) {
        for (let k = 0; k < c.substeps; k++) ref.step();
        if (s === 300) at300 = joint.bend;
      }
      assert.ok(joint.bend - at300 < 1e-4, `wall ${wall}, yield ${f} × the weight torque: bend ${at300} at step 300, ${joint.bend} at 600`);
    }
  }
});

test('hold yield (f): a load ramped slowly through the yield starts the bend at the yield (reference)', () => {
  const yieldTorque = 0.8 * M * G * D;
  for (const wall of [1.2, 0.1]) {
    const c = { wall, t: 0.5, substeps: 6, g: 0, yieldTorque, omega: 0 };
    const { ref, joint } = scene(c, true);
    let onset = 0;
    for (let s = 1; s <= 200 && !onset; s++) {
      ref.gravity = -1.2 * G * (s / 200);
      for (let k = 0; k < c.substeps; k++) ref.step();
      if (joint.bend > 1e-4) onset = s;
    }
    assert.ok(onset > 0, `wall ${wall}: never bent`);
    const ratio = (M * 1.2 * G * (onset / 200) * D) / yieldTorque;
    assert.ok(ratio >= 0.97 && ratio <= 1.05, `wall ${wall}: bend started at step ${onset}, ${ratio} times the yield`);
  }
});

test('hold yield: a joint that never yields (none, or one under its yield) steps bit for bit as without the option (reference)', () => {
  const runPlain = (on: boolean, yieldTorque: number): number[] => {
    const ref = new Solver();
    ref.holdYield = on;
    new Rigid(ref, [1.2, 1.2, 1.2], 0, 0.5, [-0.6, 0, 4]);
    const beam = new Rigid(ref, [1, 0.5, 0.5], 400, 0.5, [0.5, 0, 4]);
    beam.velocityAng.set([0.3, 2, -0.5]);
    const joint = new Joint(ref, ref.bodies[0], beam, [0.6, 0, 0], [-0.5, 0, 0], Infinity, Infinity, Infinity);
    joint.yield = yieldTorque / joint.torqueArm;
    for (let s = 0; s < 240; s++) ref.step();
    assert.equal(joint.bend, 0, 'it never yielded');
    return [...beam.positionLin, ...beam.positionAng, ...beam.velocityLin, ...beam.velocityAng];
  };
  for (const yieldTorque of [Infinity, 1e6]) assert.deepEqual(runPlain(true, yieldTorque), runPlain(false, yieldTorque), `yield ${yieldTorque}`);
});

test('hold yield: every test in tests/joints.test.ts passes with the option forced on (plastic and breaking joints among them)', () => {
  // A child process running the whole file (in itself, not under a --test runner) with tests/helpers/force-hold-yield.ts preloaded, which sets Solver.holdYield on
  // every solver whose joints step. Measured 2026-12-04 (M4 Max): 19 of 19; maxBend 32.33° (33.19° without), the
  // breakBend overload torn 0.0028 rad past its limit (0.0024 without), the Plastic Beam 0.25°, 23.5°, torn at 25 kg.
  const out = spawnSync(process.execPath, ['--experimental-transform-types', '--no-warnings', '--import', './tests/helpers/force-hold-yield.ts', '--test-reporter=tap', 'tests/joints.test.ts'],
    // (Without NODE_TEST_CONTEXT, which this runner sets: with it the child reports to no one)
    { encoding: 'utf8', timeout: 300_000, cwd: new URL('..', import.meta.url), env: { ...process.env, NODE_TEST_CONTEXT: undefined } });
  const failed = out.stdout.split('\n').filter((l) => l.startsWith('not ok'));
  assert.equal(out.status, 0, `exit ${out.status}: ${failed.join('; ')}\n${out.stderr.slice(-2000)}`);
  assert.deepEqual(failed, []);
  const pass = Number(/^# pass (\d+)$/m.exec(out.stdout)?.[1]);
  assert.ok(pass >= 19, `${pass} passed`);
  const forced = Number(/holdYield forced on (\d+) solvers/.exec(out.stderr)?.[1]);
  assert.ok(forced > 0, `the option was forced on (${forced} solvers)`);
});
