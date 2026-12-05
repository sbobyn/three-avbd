// Hardening (2026-12-05, STE-3664; docs/FINDINGS.md "Hardening"): the opt-in after which a plastic fixed joint's
// yield grows with its bend, yield·(1 + h·bend), h in 1/rad (Solver.hardening in the reference; a joint tuning of the
// GPU solve module, joints.hardening, src/avbd3d/gpu/wgsl-joint-tuning.ts, whose GPU side is in
// tests-gpu/hardening.gpu.test.ts). The yield has doubled at a bend of 1/h.
//
// The scene is tests/hold-yield.test.ts's (scripts/plastic-yield-energy.ts, three-destruction's report, in tonnes,
// metres and seconds): a static cube wall of side w with its +x face at x = 0, a beam 1 m × t × t of 0.2 t along +x
// from it, one fixed joint at the face's centre with a yield torque Y. Every case runs with holdYield, as the bounds
// were stated (docs/PLASTIC_SHELL_DESIGN.md "The smallest opt-in slice"; the STE-3753 step 3 reply, accepted by the
// lead 2026-12-05). E is kinetic + potential + the plastic work Y·(bend + h·bend²/2).
//
// Bounds, stated before the first run; "step" is an engine step of 1/60 s; h = 2 unless said:
//   (a) load (gravity, Y = 0.8 M g D), 6 substeps, both walls: the work balance sin θ = 0.8 θ (1 + h θ / 2) gives
//       0.238 rad; peak bend 0.238 ± 0.02; E − E0 up to the peak at most 0.01 kJ.
//   (b) hit (no gravity, Y 0.5 kN·m, ½ I ω² = Y × 0.3 rad), 3 and 6 substeps, all four beam and wall pairs: the work
//       balance θ + h θ² / 2 = 0.3 gives 0.242 rad; peak bend 0.242 ± 0.015; E − E0 at most 0.0015 kJ.
//   Monotonic: at h = 0, 0.5, 1 and 2 the peak bend of every (a) and (b) case falls strictly (predicted load 1.131,
//       0.653, 0.425, 0.238; hit 0.300, 0.280, 0.265, 0.242).
//   (e) no growth: with Y 0.98 and 1.02 times the weight torque, both walls, the bend grows less than 1e-4 rad over
//       steps 300 to 600.
//   Not changed: h = 0 set explicitly steps bit for bit as the field left alone (a yielding beam, with and without
//       holdYield); a joint that never yields (none, or one under its yield) steps bit for bit with h = 2 as with 0.
//   Without holdYield, h = 2: one logged load row, no assertion.
//   Module text (no measurement): joints.hardening is checked (finite, >= 0; 0 changes nothing), and h > 0 rewrites
//   the fixed joint's dual in every built-in solve module, alone and with holdYield.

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

function scene(c: Case, h: number | undefined, hold = true): { ref: Solver; beam: Rigid; joint: Joint } {
  const ref = new Solver();
  ref.dt = 1 / (60 * c.substeps);
  ref.gravity = -c.g;
  ref.holdYield = hold;
  if (h !== undefined) ref.hardening = h;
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

/** Kinetic + potential + the hardened yield's work (kJ); the beam turns about y, so its spin is about its own y. */
function energy(c: Case, h: number, beam: Rigid, joint: Joint): number {
  const v = beam.velocityLin, w = beam.velocityAng, m = beam.moment, θ = joint.bend;
  return 0.5 * M * (v[0] ** 2 + v[1] ** 2 + v[2] ** 2) + 0.5 * (m[0] * w[0] ** 2 + m[1] * w[1] ** 2 + m[2] * w[2] ** 2) + M * c.g * beam.positionLin[2] + c.yieldTorque * (θ + (h * θ * θ) / 2);
}

/** Peak bend and the largest E − E0 up to it, over `frames` steps of 1/60 s. */
function run(c: Case, h: number, frames: number, hold = true): { peak: number; rise: number } {
  const { ref, beam, joint } = scene(c, h, hold);
  const e0 = energy(c, h, beam, joint);
  let peak = 0, rise = 0, riseAtPeak = 0;
  for (let f = 0; f < frames; f++) {
    for (let s = 0; s < c.substeps; s++) ref.step();
    rise = Math.max(rise, energy(c, h, beam, joint) - e0);
    if (joint.bend > peak) {
      peak = joint.bend;
      riseAtPeak = rise;
    }
  }
  return { peak, rise: riseAtPeak };
}

const load = (wall: number): Case => ({ wall, t: 0.5, substeps: 6, g: G, yieldTorque: 0.8 * M * G * D, omega: 0 });
const hit = (substeps: number, t: number, wall: number): Case => ({ wall, t, substeps, g: 0, yieldTorque: 0.5, omega: Math.sqrt((2 * 0.5 * 0.3) / momentAboutJoint(t)) });
const PAIRS = [[0.06, 0.1], [0.06, 1.2], [0.5, 0.1], [0.5, 1.2]] as const;

test('hardening (a): a beam under a sustained overload stops where the hardened plastic work says, on either wall, and the bend falls as h rises (reference)', () => {
  for (const wall of [1.2, 0.1]) {
    const peaks = [0, 0.5, 1, 2].map((h) => run(load(wall), h, 120));
    console.log(`hardening (a), wall ${wall}: peak bend at h 0, 0.5, 1, 2: ${peaks.map((p) => p.peak.toFixed(4)).join(', ')} rad; E − E0 at h 2 ${peaks[3].rise.toFixed(5)} kJ`);
    for (let i = 1; i < 4; i++) assert.ok(peaks[i].peak < peaks[i - 1].peak, `wall ${wall}: falls from h index ${i - 1} to ${i}: ${peaks.map((p) => p.peak).join(', ')}`);
    assert.ok(Math.abs(peaks[3].peak - 0.238) <= 0.02, `wall ${wall}: peak bend ${peaks[3].peak}`);
    assert.ok(peaks[3].rise <= 0.01, `wall ${wall}: E − E0 ${peaks[3].rise} kJ`);
  }
  const off = run(load(1.2), 2, 120, false);
  console.log(`hardening (a) without holdYield, wall 1.2, h 2: peak bend ${off.peak.toFixed(4)} rad, E − E0 ${off.rise.toFixed(5)} kJ (logged)`);
});

test('hardening (b): a hit bends as far as its energy pays for against the hardened yield, at 3 and 6 substeps, and less as h rises (reference)', () => {
  for (const substeps of [3, 6]) {
    for (const [t, wall] of PAIRS) {
      const peaks = [0, 0.5, 1, 2].map((h) => run(hit(substeps, t, wall), h, 90));
      console.log(`hardening (b), ${substeps} substeps, t ${t}, wall ${wall}: peak bend at h 0, 0.5, 1, 2: ${peaks.map((p) => p.peak.toFixed(4)).join(', ')} rad; E − E0 at h 2 ${peaks[3].rise.toFixed(6)} kJ`);
      for (let i = 1; i < 4; i++) assert.ok(peaks[i].peak < peaks[i - 1].peak, `${substeps} substeps, t ${t}, wall ${wall}: falls from h index ${i - 1} to ${i}`);
      assert.ok(Math.abs(peaks[3].peak - 0.242) <= 0.015, `${substeps} substeps, t ${t}, wall ${wall}: peak bend ${peaks[3].peak}`);
      assert.ok(peaks[3].rise <= 0.0015, `${substeps} substeps, t ${t}, wall ${wall}: E − E0 ${peaks[3].rise} kJ`);
    }
  }
});

test('hardening (e): held just above and just below its yield, a hardening joint comes to rest and stays there (reference)', () => {
  for (const wall of [1.2, 0.1]) {
    for (const f of [1.02, 0.98]) {
      const c = { ...load(wall), yieldTorque: f * M * G * D };
      const { ref, joint } = scene(c, 2);
      let at300 = 0;
      for (let s = 1; s <= 600; s++) {
        for (let k = 0; k < c.substeps; k++) ref.step();
        if (s === 300) at300 = joint.bend;
      }
      console.log(`hardening (e), wall ${wall}, yield ${f} × the weight torque: bend ${at300.toFixed(6)} at step 300, ${joint.bend.toFixed(6)} at 600`);
      assert.ok(joint.bend - at300 < 1e-4, `wall ${wall}, yield ${f}: bend ${at300} at step 300, ${joint.bend} at 600`);
    }
  }
});

test('hardening: h = 0 is the default bit for bit, and a joint that never yields steps bit for bit with h = 2 (reference)', () => {
  const state = (beam: Rigid, joint: Joint): number[] => [...beam.positionLin, ...beam.positionAng, ...beam.velocityLin, ...beam.velocityAng, ...joint.lambdaAng, joint.bend];
  for (const hold of [true, false]) {
    const runFor = (h: number | undefined): number[] => {
      const { ref, beam, joint } = scene(load(1.2), h, hold);
      for (let s = 0; s < 120 * 6; s++) ref.step();
      assert.ok(joint.bend > 0.1, 'it yielded');
      return state(beam, joint);
    };
    assert.deepEqual(runFor(0), runFor(undefined), `h = 0, holdYield ${hold}`);
  }
  const runPlain = (h: number, yieldTorque: number): number[] => {
    const ref = new Solver();
    ref.holdYield = true;
    ref.hardening = h;
    new Rigid(ref, [1.2, 1.2, 1.2], 0, 0.5, [-0.6, 0, 4]);
    const beam = new Rigid(ref, [1, 0.5, 0.5], 400, 0.5, [0.5, 0, 4]);
    beam.velocityAng.set([0.3, 2, -0.5]);
    const joint = new Joint(ref, ref.bodies[0], beam, [0.6, 0, 0], [-0.5, 0, 0], Infinity, Infinity, Infinity);
    joint.yield = yieldTorque / joint.torqueArm;
    for (let s = 0; s < 240; s++) ref.step();
    assert.equal(joint.bend, 0, 'it never yielded');
    return state(beam, joint);
  };
  for (const yieldTorque of [Infinity, 1e6]) assert.deepEqual(runPlain(2, yieldTorque), runPlain(0, yieldTorque), `yield ${yieldTorque}`);
});

test('hardening: the option is checked, and h > 0 rewrites the fixed joint\'s dual in every built-in solve module, alone and with holdYield', () => {
  assert.equal(checkJointTuning({ hardening: 0 }, 'x'), null, '0 changes nothing');
  assert.deepEqual({ ...checkJointTuning({ hardening: 2 }, 'x') }, { hardening: 2 });
  for (const hardening of [-1, Infinity, NaN, 1e39, '2', null]) {
    assert.throws(() => checkJointTuning({ hardening } as never, 'World.create'), /World\.create: joints\.hardening must be a finite number >= 0/, String(hardening));
  }
  for (const code of [solveBodyAuxWGSL, sensorProofSolveWGSL, solveWGSLFor('rigid', false, false), solveWGSLFor('none', true, false), solveWGSLFor('particles', true, true), solveWGSLFor('none', true, false, true)]) {
    for (const t of [{ hardening: 2 }, { hardening: 2, holdYield: true }]) {
      const tuned = tuneJointsWGSL(code, checkJointTuning(t, 'x'));
      assert.ok(tuned.includes('const JOINT_HARDENING: f32 = 2.0;'));
      assert.equal(tuned.split('let yieldForce = select(k.c0Ang.w, k.c0Ang.w * (1.0 + JOINT_HARDENING * jointBend(k.restStart, k.rest)), k.c0Ang.w < BIG);').length - 1, 1, 'the hardened yield, once');
      assert.equal(tuned.split('lamAng = vec4f(lamAng.xyz * (k.c0Ang.w * (1.0 + JOINT_HARDENING * jointBend(k.restStart, rest))').length - 1, 1, 'the yield at the new bend, once');
      assert.equal(tuned.includes('const JOINT_HOLD_YIELD: bool = true;'), t.holdYield === true);
      // Nothing else changes: undoing the two lines and the header gives the module without hardening
      const without = tuneJointsWGSL(code, checkJointTuning({ ...t, hardening: 0 }, 'x'));
      const undone = tuned
        .replace('let yieldForce = select(k.c0Ang.w, k.c0Ang.w * (1.0 + JOINT_HARDENING * jointBend(k.restStart, k.rest)), k.c0Ang.w < BIG);', 'let yieldForce = k.c0Ang.w;')
        .replace(/ {4}\/\/ hardening: it carries the yield at the bend it now holds\n.*\n/, '')
        .replace(/const JOINT_HARDENING: f32 = 2\.0;\n\/\*\* hardening:[^]*?\n}\n/, '');
      assert.equal(undone.replace('// Joint tuning (wgsl-joint-tuning.ts)\n', ''), without.replace('// Joint tuning (wgsl-joint-tuning.ts)\n', ''), `only the two lines and the header (holdYield ${t.holdYield === true})`);
    }
    assert.equal(tuneJointsWGSL(code, checkJointTuning({ hardening: 0 }, 'x')), code, 'h = 0: the module as it was');
  }
});
