// Bounded yield (2026-12-04, STE-3753; docs/FINDINGS.md "Bounded yield"): the opt-in that treats a plastic fixed
// joint's angle lock as a bounded row, in the reference (Solver.boundedYield) and as a joint tuning of the GPU solve
// module (joints.boundedYield, src/avbd3d/gpu/wgsl-joint-tuning.ts). The GPU side is in tests-gpu/bounded-yield.gpu.test.ts.
//
// The scene is scripts/plastic-yield-energy.ts's (three-destruction's report, in tonnes, metres and seconds): a static
// cube wall of side w with its +x face at x = 0, a beam 1 m × t × t of 0.2 t along +x from it, one fixed joint at the
// face's centre with a yield torque. Its torque arm |size_a + size_b|² is 10.62 m² on the 1.2 m wall (t 0.5) and
// 1.93 m² on the 0.1 m wall. Without the option the 1.2 m wall's beam spins under a sustained overload and over-bends
// a hit at 3 substeps (FINDINGS 2026-12-04 "A plastic joint gains energy when its torque arm is large").
//
// Bounds, stated before the option was built (FINDINGS, that entry) or before it was run ((e), (f)); "step" is an
// engine step of 1/60 s:
//   (a) load, 6 substeps: peak bend 1.131 ± 0.02 rad on both walls; E − E0 up to the peak at most 0.01 kJ.
//   (b) hit, 3 and 6 substeps: peak bend 0.300 ± 0.015 rad for all four beam and wall pairs; E − E0 at most 0.0015 kJ.
//   (e) no chatter: with the yield 0.98 and 1.02 times the weight torque, the bend grows less than 1e-4 rad over
//       steps 300 to 600.
//   (f) a load ramped through the yield (gravity 0 to 1.2 g over 200 steps): the bend passes 1e-4 rad at a weight
//       torque within 0.97 to 1.05 times the yield.
// Also: a joint without a yield steps bit for bit as without the option.
// Missed (FINDINGS "Bounded yield", with the option off as well): (c) below the yield nothing gives, (e)'s 1.02 case
// staying under 1e-4 rad, and (i) the same scene in kilograms; they are the joint's slack start, not tested here.

import assert from 'node:assert/strict';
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
  ref.boundedYield = on;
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

test('bounded yield: the option is checked, and rewrites the fixed joint angle lock in every built-in solve module', () => {
  assert.equal(checkJointTuning({ boundedYield: false }, 'x'), null, 'false changes nothing');
  assert.deepEqual({ ...checkJointTuning({ boundedYield: true }, 'x') }, { boundedYield: true });
  for (const boundedYield of [1, 'true', null]) {
    assert.throws(() => checkJointTuning({ boundedYield } as never, 'World.create'), /World\.create: joints\.boundedYield must be a boolean/, String(boundedYield));
  }
  const t = checkJointTuning({ boundedYield: true }, 'x');
  for (const code of [solveBodyAuxWGSL, sensorProofSolveWGSL, solveWGSLFor('rigid', false, false), solveWGSLFor('none', true, false), solveWGSLFor('particles', true, true), solveWGSLFor('none', true, false, true)]) {
    const tuned = tuneJointsWGSL(code, t);
    assert.ok(tuned.includes('const JOINT_BOUNDED_YIELD: bool = true;'));
    assert.equal(tuned.split('pen = vec3f(0.0);').length - 1, 1, 'the clamp, once');
    assert.ok(!tuned.includes('let F = k.penAng.xyz * jointAngRows(k, a, b, alpha) + k.lamAng.xyz;'), 'the default angle lock is replaced');
    assert.equal(tuneJointsWGSL(code, null), code, 'without tuning, the module as it was');
  }
  assert.throws(() => tuneJointsWGSL('fn addJoint() {}', t), /no longer holds addJoint's angle-lock rows/);
});

test('bounded yield (a): a beam under a sustained overload stops where the plastic work says, on either wall (reference)', () => {
  // Measured 2026-12-04 (M4 Max): 1.129 and 1.134 rad, E − E0 0.0000 and 0.0010 kJ; without the option 3.138 (it spins).
  const yieldTorque = 0.8 * M * G * D;
  for (const wall of [1.2, 0.1]) {
    const { peak, rise } = run({ wall, t: 0.5, substeps: 6, g: G, yieldTorque, omega: 0 }, 120);
    assert.ok(Math.abs(peak - 1.131) <= 0.02, `wall ${wall}: peak bend ${peak}`);
    assert.ok(rise <= 0.01, `wall ${wall}: E − E0 ${rise} kJ`);
  }
  assert.ok(run({ wall: 1.2, t: 0.5, substeps: 6, g: G, yieldTorque, omega: 0 }, 120, false).peak > 3, 'without the option the 1.2 m wall\'s beam spins');
});

test('bounded yield (b): a hit bends as far as its energy pays for, at 3 and 6 substeps (reference)', () => {
  // Measured 2026-12-04: 0.292-0.296 rad at 3 substeps, 0.296-0.298 at 6; E − E0 at most 0.0002 kJ. Without the option
  // the 1.2 m wall bends 0.464 (t 0.5) and 0.371 (t 0.06) at 3 substeps.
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

test('bounded yield (e): held just above and just below its yield, a joint comes to rest and stays there (reference)', () => {
  // Measured 2026-12-04: no growth at all over steps 300-600 (bends 0.0877 and 0.3847 rad on the 1.2 m wall, settled
  // by step 300; 0.1786 and 0.4259 on the 0.1 m wall).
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

test('bounded yield (f): a load ramped slowly through the yield starts the bend at the yield (reference)', () => {
  // Measured 2026-12-04: step 133 on both walls, at 0.9975 times the yield (an exact rigid-plastic hinge: about 1.02).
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

test('bounded yield: a fixed joint without a yield steps bit for bit as without the option (reference)', () => {
  const runPlain = (on: boolean): number[] => {
    const ref = new Solver();
    ref.boundedYield = on;
    new Rigid(ref, [1.2, 1.2, 1.2], 0, 0.5, [-0.6, 0, 4]);
    const beam = new Rigid(ref, [1, 0.5, 0.5], 400, 0.5, [0.5, 0, 4]);
    beam.velocityAng.set([0.3, 2, -0.5]);
    new Joint(ref, ref.bodies[0], beam, [0.6, 0, 0], [-0.5, 0, 0], Infinity, Infinity, Infinity);
    for (let s = 0; s < 240; s++) ref.step();
    return [...beam.positionLin, ...beam.positionAng, ...beam.velocityLin, ...beam.velocityAng];
  };
  assert.deepEqual(runPlain(true), runPlain(false));
});
