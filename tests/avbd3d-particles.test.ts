// Particles, the distance element and the VBD comparison mode in the 3D reference (D1-1 of
// docs/DEFORMABLES_DESIGN.md). Scenes are built here: the reference scene list is the demo's,
// one to one with tests/fixtures/oracle3d. Measured values are in the comments; tolerances
// leave a margin over them. Z is up, g = 10, dt = 1/60.

import assert from 'node:assert/strict';
import { test } from 'node:test';
import { Particle, Rigid } from '../src/avbd3d/ref/body.ts';
import { DistanceConstraint, Joint } from '../src/avbd3d/ref/forces.ts';
import { length, rotate, sub3, transform, vec3 } from '../src/avbd3d/ref/math.ts';
import { scenes } from '../src/avbd3d/ref/scenes.ts';
import { Solver } from '../src/avbd3d/ref/solver.ts';

function solver(iterations: number, vbd = false): Solver {
  const s = new Solver();
  s.iterations = iterations;
  s.vbd = vbd;
  return s;
}

/** Current distance between the element's anchors. */
function span(e: DistanceConstraint): number {
  const a = e.bodyA ? transform(vec3(), e.bodyA.positionLin, e.bodyA.positionAng, e.rA) : e.rA;
  return length(sub3(vec3(), a, transform(vec3(), e.bodyB.positionLin, e.bodyB.positionAng, e.rB)));
}

/** A vertical chain of particles below a static one, unit rest lengths, started unstretched. */
function particleChain(s: Solver, masses: number[], stiffness: (number | null)[]): DistanceConstraint[] {
  let prev: Particle = new Particle(s, 0, 0.1, [0, 0, 10]);
  return masses.map((m, i) => {
    const p = new Particle(s, m, 0.1, [0, 0, 9 - i]);
    const e = new DistanceConstraint(s, prev, p, [0, 0, 0], [0, 0, 0], stiffness[i], 1);
    prev = p;
    return e;
  });
}

test('particle chain: ramped distance elements stretch by the weight below over k', () => {
  // Six unit particles, stiffness alternating 1e3 / 1e4, 10 iterations, 20 s from unstretched.
  // Measured: largest relative error 6.8e-6 (implicit Euler damping has not quite finished).
  const s = solver(10);
  const k = [1e3, 1e4, 1e3, 1e4, 1e3, 1e4];
  const masses = [1, 1, 1, 1, 1, 1];
  const elements = particleChain(s, masses, k);
  for (let f = 0; f < 1200; f++) s.step();
  elements.forEach((e, i) => {
    const below = masses.slice(i).reduce((a, m) => a + m, 0);
    const expected = (10 * below) / k[i];
    const ext = span(e) - 1;
    assert.ok(Math.abs(ext - expected) < 1e-4 * expected, `element ${i}: extension ${ext}, analytic ${expected}`);
  });
  for (const b of s.bodies) assert.deepEqual([...b.positionAng], [0, 0, 0, 1], 'particles keep the identity rotation');
});

test('hard distance: a particle chain released horizontally keeps its lengths at 5 iterations', () => {
  // Five unit particles at unit spacing along x, top static; they swing down for 10 s.
  // Measured: largest |length - 1| 2.35e-2 (1.5 s in, on the fast swing), 4.5e-3 in the last 5 s.
  // The error halves with each doubling of iterations (1.10e-2 at 10, 4.99e-3 at 20).
  const s = solver(5);
  let prev: Particle = new Particle(s, 0, 0.1, [0, 0, 10]);
  const elements: DistanceConstraint[] = [];
  for (let i = 0; i < 5; i++) {
    const p = new Particle(s, 1, 0.1, [i + 1, 0, 10]);
    elements.push(new DistanceConstraint(s, prev, p, [0, 0, 0], [0, 0, 0], null, 1));
    prev = p;
  }
  let worst = 0;
  let late = 0;
  for (let f = 0; f < 600; f++) {
    s.step();
    for (const e of elements) {
      const err = Math.abs(span(e) - 1);
      worst = Math.max(worst, err);
      if (f >= 300) late = Math.max(late, err);
    }
  }
  assert.ok(worst < 0.035, `largest length error ${worst}`);
  assert.ok(late < 0.006, `largest length error in the last 5 s ${late}`);
  for (const b of s.bodies) assert.ok(b.positionLin.every(Number.isFinite));
});

test('hard distance holds a hanging load like the hard ball joint, on a particle and on a rigid block', () => {
  // A 2 kg block hangs 1 m below a static block for 50 s. The steady residual of a hard row is
  // set by the warm start (λ ← αγλ loses about 1% of the load each step and the dual updates must
  // win it back), so the distance element on a rigid block, the same on a particle, and the demo's
  // hard ball joint should agree. Measured: 1.972e-3 for all three at 5 iterations.
  const s1 = solver(5);
  const top1 = new Rigid(s1, [1, 1, 1], 0, 0.5, [0, 0, 10]);
  const box1 = new Rigid(s1, [1, 1, 1], 2, 0.5, [0, 0, 8]);
  const joint = new Joint(s1, top1, box1, [0, 0, -0.5], [0, 0, 1.5]);

  const s2 = solver(5);
  const top2 = new Rigid(s2, [1, 1, 1], 0, 0.5, [0, 0, 10]);
  const box2 = new Rigid(s2, [1, 1, 1], 2, 0.5, [0, 0, 8]);
  const rigidElement = new DistanceConstraint(s2, top2, box2, [0, 0, -0.5], [0, 0, 0.5], null, 1);

  const s3 = solver(5);
  const top3 = new Particle(s3, 0, 0.1, [0, 0, 10]);
  const particle = new Particle(s3, 2, 0.1, [0, 0, 9]);
  const particleElement = new DistanceConstraint(s3, top3, particle, [0, 0, 0], [0, 0, 0], null, 1);

  for (let f = 0; f < 3000; f++) {
    s1.step();
    s2.step();
    s3.step();
  }
  const jointError = length(joint.evaluateLin(vec3()));
  const rigidError = span(rigidElement) - 1;
  const particleError = span(particleElement) - 1;
  assert.ok(jointError > 1e-3 && jointError < 3e-3, `joint residual ${jointError}`);
  assert.ok(Math.abs(rigidError - jointError) < 1e-6 * jointError, `rigid ${rigidError} vs joint ${jointError}`);
  assert.ok(Math.abs(particleError - jointError) < 1e-6 * jointError, `particle ${particleError} vs joint ${jointError}`);
});

test('stiffness ratio 10,000 (paper Fig. 2): AVBD settles at equilibrium in 5 iterations, VBD sags', () => {
  // Three unit cubes of 1 kg in a vertical line, the top one fixed, joined face to face by unit
  // rest-length elements: k = 100 on top, 1e6 below (the soft element carries the stiff pair).
  // 5 iterations, no substeps, 20 s from unstretched; mean extension over the last second.
  // Analytic: soft 20 / 100 = 0.2, stiff 10 / 1e6 = 1e-5.
  // Measured, AVBD: soft 0.20006, stiff 4.69e-4. VBD (`vbd`): soft 5.735, still oscillating
  // (3.08 at most in the first 5 s), stiff 5.54e-4.
  // AVBD's stiff element does not reach its stiffness: each step decays the penalty by γ (Eq. 19)
  // and the ramp adds only β|C| per iteration (Eq. 16), which balance near k = √(nβW / (1 - γ))
  // = √(5·1e4·10 / 1e-3) ≈ 2.2e4 when its error is W/k ≈ 4.5e-4. Visually nil beside the soft
  // element's error, which is what the paper's figure is about.
  function run(vbd: boolean): [number, number] {
    const s = solver(5, vbd);
    const top = new Rigid(s, [1, 1, 1], 0, 0.5, [0, 0, 10]);
    const mid = new Rigid(s, [1, 1, 1], 1, 0.5, [0, 0, 8]);
    const bottom = new Rigid(s, [1, 1, 1], 1, 0.5, [0, 0, 6]);
    const soft = new DistanceConstraint(s, top, mid, [0, 0, -0.5], [0, 0, 0.5], 100, 1);
    const stiff = new DistanceConstraint(s, mid, bottom, [0, 0, -0.5], [0, 0, 0.5], 1e6, 1);
    let softSum = 0;
    let stiffSum = 0;
    for (let f = 0; f < 1200; f++) {
      s.step();
      if (f < 1140) continue;
      softSum += span(soft) - 1;
      stiffSum += span(stiff) - 1;
    }
    return [softSum / 60, stiffSum / 60];
  }
  const [avbdSoft, avbdStiff] = run(false);
  const [vbdSoft] = run(true);
  assert.ok(Math.abs(avbdSoft - 0.2) < 0.002, `AVBD soft extension ${avbdSoft}, analytic 0.2`);
  assert.ok(Math.abs(avbdStiff - 1e-5) < 1e-3, `AVBD stiff extension ${avbdStiff}, analytic 1e-5`);
  assert.ok(Math.abs(vbdSoft - 0.2) > 2, `VBD soft extension ${vbdSoft}`);
  assert.ok(Math.abs(vbdSoft - 0.2) > 1000 * Math.abs(avbdSoft - 0.2), 'VBD error is far larger than AVBD error');
});

test('stiffness ratio 10,000 across two fixed blocks (paper Fig. 4): AVBD is close at 5 iterations, VBD is not', () => {
  // Ten 1 x 0.75 x 0.75 blocks (0.5625 kg) between two fixed ones, 3 m apart, joined at the faces
  // by elements of rest length 1.5 (stretched from 2), stiffness alternating 100 / 1e6. Heights are
  // the mean over the last second of 20 s, against a reference of AVBD at 100 iterations (not an
  // independent solution: the equilibrium of this chain has no closed form).
  // Measured, largest height difference: AVBD 5 iterations 2.06e-2, AVBD 1 iteration 6.6e-2,
  // VBD 5 iterations 0.732, VBD 100 iterations 0.141, of a 1.52 m sag.
  function run(iterations: number, vbd: boolean): number[] {
    const s = solver(iterations, vbd);
    const N = 12;
    let prev: Rigid | null = null;
    for (let i = 0; i < N; i++) {
      const fixed = i === 0 || i === N - 1;
      const curr: Rigid = new Rigid(s, [1, 0.75, 0.75], fixed ? 0 : 1, 0.5, [(i - (N - 1) * 0.5) * 3, 0, 12]);
      if (prev) new DistanceConstraint(s, prev, curr, [0.5, 0, 0], [-0.5, 0, 0], i % 2 === 0 ? 100 : 1e6, 1.5);
      prev = curr;
    }
    const sum = new Float64Array(N);
    for (let f = 0; f < 1200; f++) {
      s.step();
      if (f >= 1140) s.bodies.forEach((b, j) => (sum[j] += b.positionLin[2] / 60));
    }
    return [...sum];
  }
  const reference = run(100, false);
  const error = (z: number[]): number => Math.max(...z.map((v, j) => Math.abs(v - reference[j])));
  const avbd = error(run(5, false));
  const vbd = error(run(5, true));
  assert.ok(avbd < 0.04, `AVBD largest height error ${avbd}`);
  assert.ok(vbd > 0.4, `VBD largest height error ${vbd}`);
});

test('mixed: a rigid box hangs from a particle chain by an off-centre anchor and turns under it', () => {
  // Two 0.5 kg particles below a static one, then a 2 kg unit cube attached at a top edge
  // (anchor (0.5, 0, 0.5)), all by k = 1000 elements; the cube starts upright, so its anchor
  // is 45° off its vertical. At equilibrium the extensions carry the weight below and the cube
  // has turned until the anchor is straight above its centre: the element's force reaches the
  // rigid side with its torque. The swing is damped only by implicit Euler: 300 s, 10 iterations.
  // Measured: extensions within 5e-9 (relative) of analytic; anchor direction 0.007° from
  // vertical; centre 4.0e-4 m off the vertical through the top particle, from 0.5 m at the start.
  const s = solver(10);
  const top = new Particle(s, 0, 0.1, [0, 0, 10]);
  const p1 = new Particle(s, 0.5, 0.1, [0, 0, 9]);
  const p2 = new Particle(s, 0.5, 0.1, [0, 0, 8]);
  const box = new Rigid(s, [1, 1, 1], 2, 0.5, [-0.5, 0, 6.5]);
  const anchor = [0.5, 0, 0.5];
  const elements = [
    new DistanceConstraint(s, top, p1, [0, 0, 0], [0, 0, 0], 1000, 1),
    new DistanceConstraint(s, p1, p2, [0, 0, 0], [0, 0, 0], 1000, 1),
    new DistanceConstraint(s, p2, box, [0, 0, 0], anchor, 1000, 1),
  ];
  for (let f = 0; f < 18000; f++) s.step();
  const loads = [30, 25, 20];
  elements.forEach((e, i) => {
    const expected = loads[i] / 1000;
    const ext = span(e) - 1;
    assert.ok(Math.abs(ext - expected) < 1e-6 * expected, `element ${i}: extension ${ext}, analytic ${expected}`);
  });
  const up = rotate(vec3(), box.positionAng, anchor);
  const tilt = (Math.acos(up[2] / length(up)) * 180) / Math.PI;
  const offset = Math.hypot(box.positionLin[0], box.positionLin[1]);
  assert.ok(tilt < 0.05, `anchor ${tilt}° from vertical`);
  assert.ok(offset < 3e-3, `centre ${offset} m off the vertical`);
});

test('vbd mode runs every demo scene (joints and contacts as springs) without NaN', () => {
  for (const scene of scenes) {
    const s = solver(10, true);
    scene.build(s);
    for (let f = 0; f < 60; f++) s.step();
    for (const b of s.bodies) assert.ok(b.positionLin.every(Number.isFinite) && b.positionAng.every(Number.isFinite), scene.name);
  }
});
