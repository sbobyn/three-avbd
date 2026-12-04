// The GPU swing-twist limited ball joint (STE-3697): T_SWING_TWIST records in the joint table,
// against the 3D CPU reference's SwingTwist (src/avbd3d/ref/swing-twist.ts), as tests-gpu/hinge.gpu.test.ts
// checks the hinge.
//
// - Seeded single steps with fixed sequential colours: a rod swung into a circular cone under
//   gravity, one swung diagonally into an elliptical cone, one spun about its own axis into a twist
//   limit, one whose rest is turned 3 rad about the axis driven up to a limit by the ±π seam, one
//   into the corner of both limits, and a chain mixing hinges and swing-twist joints.
// - Two consecutive steps from one seed: the multipliers, penalties and the tracked angles carry
//   across steps as the reference's.
// - A short run (60 steps from one seed): the poses stay within the reference's (f32 and f64 drift
//   apart over a long run, so the bound is looser than a step's).
// - Free inside the cone: a limited ball joint whose limits never act moves as an unlimited one
//   (a T_JOINT ball joint), to round-off.

import assert from 'node:assert/strict';
import {
  B_POS, B_ROT, BODY_FLOATS, J_LAM_LIN, J_ST_SWING, J_ST_SWING_LAMBDA, J_ST_SWING_PENALTY, J_ST_TWIST, J_ST_TWIST_LAMBDA, J_ST_TWIST_PENALTY, JOINT_FLOATS,
} from '../src/avbd3d/gpu/layout.ts';
import { GpuSolver3D } from '../src/avbd3d/gpu/solver.ts';
import { Rigid } from '../src/avbd3d/ref/body.ts';
import { Joint } from '../src/avbd3d/ref/forces.ts';
import { Hinge } from '../src/avbd3d/ref/hinge.ts';
import { SwingTwist, swingTwistFrame } from '../src/avbd3d/ref/swing-twist.ts';
import { Solver } from '../src/avbd3d/ref/solver.ts';
import { gpuTest } from './device.ts';

const zTurn = (angle: number): number[] => [0, 0, Math.sin(angle / 2), Math.cos(angle / 2)];

/**
 * A 0.1 x 0.1 x 1 rod (1 kg) hanging along -z from a static block at z = 5, on a ball joint whose
 * twist axis is -z (the rod's), its swing y axis world x; moving at angular velocity `w` (and the
 * matching linear velocity about the pivot).
 */
function rod(ref: Solver, w: number[], top = new Rigid(ref, [0.2, 0.2, 0.2], 0, 0.5, [0, 0, 5])): { st: SwingTwist; body: Rigid } {
  const body = new Rigid(ref, [0.1, 0.1, 1], 100, 0.5, [0, 0, 4.5]);
  body.velocityAng.set(w);
  // v = w × r, r = (0, 0, -0.5) from the pivot
  body.velocityLin.set([-0.5 * w[1], 0.5 * w[0], 0]);
  const frame = swingTwistFrame(rotateInto(top.positionAng, [0, 0, -1]), rotateInto(top.positionAng, [1, 0, 0]));
  const st = new SwingTwist(ref, top, body, [0, 0, 0], [0, 0, 0.5], frame);
  return { st, body };
}

/** v in the frame of rotation q (q⁻¹ v). */
function rotateInto(q: ArrayLike<number>, v: number[]): number[] {
  const [x, y, z, w] = [-q[0], -q[1], -q[2], q[3]];
  const t = [2 * (y * v[2] - z * v[1]), 2 * (z * v[0] - x * v[2]), 2 * (x * v[1] - y * v[0])];
  return [v[0] + w * t[0] + (y * t[2] - z * t[1]), v[1] + w * t[1] + (z * t[0] - x * t[2]), v[2] + w * t[2] + (x * t[1] - y * t[0])];
}

/** Scenes for seeded parity; each returns its reference. Gravity is along -z in the reference. */
export const SCENES: Record<string, () => Solver> = {
  // Swinging at 3 rad/s (tip 3 m/s) into a 0.6 rad circular cone, under gravity
  cone: () => {
    const ref = new Solver();
    const { st } = rod(ref, [3, 0, 0]);
    st.swingY = st.swingZ = 0.6;
    return ref;
  },
  // Diagonally at 3 rad/s into a cone of 0.8 rad about the joint's y and 0.3 about its z, no gravity
  ellipse: () => {
    const ref = new Solver();
    ref.gravity = 0;
    const { st } = rod(ref, [2.1, 2.1, 0]);
    st.swingY = 0.8;
    st.swingZ = 0.3;
    return ref;
  },
  // Spun at 6 rad/s about its own axis into twist limits ±0.5, no gravity
  twist: () => {
    const ref = new Solver();
    ref.gravity = 0;
    const { st } = rod(ref, [0, 0, 6]);
    st.lower = -0.5;
    st.upper = 0.5;
    return ref;
  },
  // The block turned 2.5 rad about z (so the rest is turned -2.5 from it), twist limits ±3.0 by the
  // ±π seam, spun up into the upper one at 4 rad/s
  seam: () => {
    const ref = new Solver();
    ref.gravity = 0;
    const top = new Rigid(ref, [0.2, 0.2, 0.2], 0, 0.5, [0, 0, 5]);
    top.positionAng.set(zTurn(2.5));
    const { st } = rod(ref, [0, 0, -4], top);
    st.lower = -3;
    st.upper = 3;
    return ref;
  },
  // Into the corner of a 0.5 rad cone and twist limits ±0.3, swinging and spinning, under gravity
  corner: () => {
    const ref = new Solver();
    const { st } = rod(ref, [2, 1, -4]);
    st.swingY = st.swingZ = 0.5;
    st.lower = -0.3;
    st.upper = 0.3;
    return ref;
  },
  // A static block, a limited swing-twist shoulder, a limited hinge elbow and a swing-twist wrist
  // with a twist limit only: both variants in one module
  chain: () => {
    const ref = new Solver();
    const top = new Rigid(ref, [0.3, 0.3, 0.3], 0, 0.5, [0, 0, 6]);
    const l1 = new Rigid(ref, [0.15, 0.15, 0.8], 10, 0.5, [0, 0, 5.45]);
    l1.velocityAng.set([1.5, -1, 0]);
    const l2 = new Rigid(ref, [0.12, 0.12, 0.7], 10, 0.5, [0, 0, 4.7]);
    const l3 = new Rigid(ref, [0.1, 0.25, 0.25], 10, 0.5, [0, 0, 4.2]);
    l3.velocityAng.set([0, 0, 3]);
    const s1 = new SwingTwist(ref, top, l1, [0, 0, -0.15], [0, 0, 0.4], swingTwistFrame([0, 0, -1], [1, 0, 0]));
    s1.swingY = 0.7;
    s1.swingZ = 0.4;
    s1.lower = -0.6;
    s1.upper = 0.6;
    const h = new Hinge(ref, l1, l2, [0, 0, -0.4], [0, 0, 0.35], [1, 0, 0]);
    h.lower = -1.5;
    h.upper = 0;
    const s3 = new SwingTwist(ref, l2, l3, [0, 0, -0.35], [0, 0, 0.125], swingTwistFrame([0, 0, -1]));
    s3.lower = -0.4;
    s3.upper = 0.4;
    return ref;
  },
};

/** A solver seeded from `ref` with the reference's exact rules and Gauss-Seidel order. */
function seeded(device: GPUDevice, ref: Solver): GpuSolver3D {
  const gpu = new GpuSolver3D(device, ref, { spatialSort: false });
  gpu.params.matchNearest = false;
  gpu.params.faceBias = false;
  gpu.params.reuseContacts = false;
  gpu.params.startAtRest = false;
  gpu.params.massPenalty = false;
  gpu.seedFrom(ref);
  gpu.fixedColors = gpu.sequentialColors();
  return gpu;
}

/** Largest position and quaternion difference of every body from the reference. */
async function poseDiff(gpu: GpuSolver3D, ref: Solver): Promise<number> {
  const bodies = await gpu.readBodies();
  let worst = 0;
  ref.bodies.forEach((b, i) => {
    const o = gpu.gpuIndex(i) * BODY_FLOATS;
    const got = [...bodies.subarray(o + B_POS, o + B_POS + 3), ...bodies.subarray(o + B_ROT, o + B_ROT + 4)];
    const want = [...b.positionLin, ...b.positionAng];
    worst = Math.max(worst, ...want.map((v, k) => Math.abs(got[k] - v)));
  });
  return worst;
}

const limited = (ref: Solver): SwingTwist[] => ref.forces.filter((f): f is SwingTwist => f instanceof SwingTwist);

gpuTest('swing-twist: seeded single step matches the CPU reference', async (device) => {
  for (const [name, build] of Object.entries(SCENES)) {
    const ref = build();
    let frame = 0;
    let worst = 0;
    let touched = false;
    for (const at of [1, 20, 60, 120]) {
      while (frame < at) {
        ref.step();
        frame++;
        touched ||= limited(ref).some((s) => s.atLimit);
      }
      const gpu = seeded(device, ref);
      assert.ok(gpu.swingTwistCode);
      gpu.step();
      ref.step();
      frame++;
      const d = await poseDiff(gpu, ref);
      worst = Math.max(worst, d);
      assert.ok(d < 2e-5, `${name} frame ${at}: pose diff ${d}`);
      gpu.destroy();
    }
    console.log(`${name}: pose ${worst.toExponential(2)}; swing, twist ${limited(ref).map((s) => `${s.swing.toFixed(3)}, ${s.twist.toFixed(3)}`).join('; ')}; a limit acted ${touched}`);
    assert.ok(touched, `${name}: a limit acted`);
  }
});

gpuTest("swing-twist: multipliers, penalties and the tracked angles carry across steps as the reference's", async (device) => {
  for (const name of Object.keys(SCENES)) {
    const ref = SCENES[name]();
    for (let f = 0; f < 45; f++) ref.step();
    const sts = limited(ref);
    const table = ref.forces.filter((f) => f instanceof SwingTwist || f instanceof Hinge || f instanceof Joint);
    const gpu = seeded(device, ref);
    for (let s = 0; s < 2; s++) {
      gpu.step();
      ref.step();
      const d = await poseDiff(gpu, ref);
      const j = await gpu.readJoints();
      let lambda = 0;
      let penalty = 0;
      let angle = 0;
      const rel = (g: number, w: number) => Math.abs(g - w) / Math.max(1, Math.abs(w));
      for (const st of sts) {
        const o = table.indexOf(st) * JOINT_FLOATS;
        for (let i = 0; i < 3; i++) lambda = Math.max(lambda, rel(j[o + J_LAM_LIN + i], st.lambdaLin[i]));
        lambda = Math.max(lambda, rel(j[o + J_ST_SWING_LAMBDA], st.lambdaSwing), rel(j[o + J_ST_TWIST_LAMBDA], st.lambdaTwist));
        penalty = Math.max(penalty, rel(j[o + J_ST_SWING_PENALTY], st.penaltySwing), rel(j[o + J_ST_TWIST_PENALTY], st.penaltyTwist));
        angle = Math.max(angle, Math.abs(j[o + J_ST_SWING] - st.swing), Math.abs(j[o + J_ST_TWIST] - st.twist));
      }
      console.log(`${name} step ${s + 1}: pose ${d.toExponential(2)}, λ ${lambda.toExponential(2)}, penalty ${penalty.toExponential(2)}, angles ${angle.toExponential(2)} rad`);
      assert.ok(d < 2e-5, `${name} step ${s + 1}: pose diff ${d}`);
      assert.ok(lambda < 2e-3, `${name} step ${s + 1}: λ ${lambda}`);
      assert.ok(penalty < 1e-4, `${name} step ${s + 1}: penalty ${penalty}`);
      assert.ok(angle < 1e-5, `${name} step ${s + 1}: angles ${angle}`);
    }
    gpu.destroy();
  }
});

gpuTest('swing-twist: a 60-step run from one seed stays with the reference', async (device) => {
  for (const name of Object.keys(SCENES)) {
    const ref = SCENES[name]();
    ref.step();
    const gpu = seeded(device, ref);
    let worst = 0;
    for (let s = 0; s < 60; s++) {
      gpu.step();
      ref.step();
      if (s % 10 === 9) worst = Math.max(worst, await poseDiff(gpu, ref));
    }
    console.log(`${name}: 60 steps, pose diff at most ${worst.toExponential(2)} (bound 1e-3)`);
    assert.ok(worst < 1e-3, `${name}: pose diff ${worst}`);
    gpu.destroy();
  }
});

gpuTest('swing-twist: free inside the cone, a limited ball joint moves as an unlimited one', async (device) => {
  // The rod swinging at 1.5 rad/s under gravity reaches about 0.5 rad; limits a 1.2 rad cone and ±1
  // rad of twist never act. Against the same rod on a ball joint (Joint, no angle lock)
  const build = (limit: boolean) => {
    const ref = new Solver();
    const top = new Rigid(ref, [0.2, 0.2, 0.2], 0, 0.5, [0, 0, 5]);
    if (limit) {
      const { st } = rod(ref, [1.5, 0.4, 0.2], top);
      st.swingY = 1.2;
      st.swingZ = 1.0;
      st.lower = -1;
      st.upper = 1;
      return { ref, st };
    }
    const body = new Rigid(ref, [0.1, 0.1, 1], 100, 0.5, [0, 0, 4.5]);
    body.velocityAng.set([1.5, 0.4, 0.2]);
    body.velocityLin.set([-0.2, 0.75, 0]);
    new Joint(ref, top, body, [0, 0, 0], [0, 0, 0.5], Infinity, 0);
    return { ref, st: null };
  };
  // The reference: bit for bit
  {
    const a = build(true);
    const b = build(false);
    for (let s = 0; s < 120; s++) {
      a.ref.step();
      b.ref.step();
      assert.ok(!a.st!.atLimit);
      assert.deepEqual([...a.ref.bodies[1].positionLin, ...a.ref.bodies[1].positionAng], [...b.ref.bodies[1].positionLin, ...b.ref.bodies[1].positionAng], `reference step ${s + 1}`);
    }
  }
  // The GPU, one step from the same state (each solver seeded from its own reference, bit-identical
  // above) every 10th step: within 2 f32 ulps of the rod's 4.5 m height. Two modules compiled apart
  // may round differently, so this is round-off, not bit-identity
  const rodPose = async (gpu: GpuSolver3D) => {
    const p = await gpu.readBodies();
    const o = gpu.gpuIndex(1) * BODY_FLOATS;
    return [B_POS, B_POS + 1, B_POS + 2, B_ROT, B_ROT + 1, B_ROT + 2, B_ROT + 3].map((w) => p[o + w]);
  };
  const differ = (x: number[], y: number[]) => Math.max(...x.map((v, k) => Math.abs(v - y[k])));
  let step = 0;
  let largest = 0;
  {
    const a = build(true);
    const b = build(false);
    for (let s = 1; s <= 120; s++) {
      a.ref.step();
      b.ref.step();
      if (s % 10) continue;
      const [ga, gb] = [seeded(device, a.ref), seeded(device, b.ref)];
      ga.step();
      gb.step();
      step = Math.max(step, differ(await rodPose(ga), await rodPose(gb)));
      const j = await ga.readJoints();
      largest = Math.max(largest, j[J_ST_SWING]);
      assert.equal(j[J_ST_SWING_LAMBDA], 0);
      assert.equal(j[J_ST_TWIST_LAMBDA], 0);
      ga.destroy();
      gb.destroy();
    }
  }
  // Free-running for 120 steps from one seed (logged: the round-off compounds)
  const a = build(true);
  const b = build(false);
  const ga = seeded(device, a.ref);
  const gb = seeded(device, b.ref);
  for (let s = 0; s < 120; s++) {
    ga.step();
    gb.step();
  }
  const run = differ(await rodPose(ga), await rodPose(gb));
  console.log(`free: largest swing ${largest.toFixed(3)} rad (cone 1.0-1.2, twist ±1); one step from the same state differs by at most ${step.toExponential(2)} (bound 1e-6, 2 ulps at 4.5 m), 120 free steps by ${run.toExponential(2)}`);
  assert.ok(largest > 0.3);
  assert.ok(step < 1e-6, `one step differs by ${step}`);
  ga.destroy();
  gb.destroy();
});
