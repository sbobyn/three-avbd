// The GPU hinge (STE-3336 K1, STE-3337 K2 limits, STE-3338 K3 velocity motor): T_HINGE records in
// the joint table, against the 3D CPU reference's Hinge (src/avbd3d/ref/hinge.ts).
//
// - Seeded single steps with fixed sequential colours (the method of distance.gpu.test.ts): a
//   pendulum, a rod stopped by a limit, a motor wheel on a world hinge, a three-link chain with
//   limits and a motor, and a rest turned near π with limits by the seam.
// - Two consecutive steps from one seed: the multipliers, penalties and the tracked angle carry
//   across steps as the reference's.

import assert from 'node:assert/strict';
import {
  B_POS, B_ROT, BODY_FLOATS, J_HINGE_ANGLE, J_HINGE_ANGULAR_VELOCITY, J_HINGE_LIMIT_LAMBDA, J_HINGE_LIMIT_PENALTY, J_HINGE_MOTOR_LAMBDA,
  J_HINGE_MOTOR_PENALTY, J_LAM_ANG, J_LAM_LIN, JOINT_FLOATS,
} from '../src/avbd3d/gpu/layout.ts';
import { GpuSolver3D } from '../src/avbd3d/gpu/solver.ts';
import { Rigid } from '../src/avbd3d/ref/body.ts';
import { Hinge } from '../src/avbd3d/ref/hinge.ts';
import { Solver } from '../src/avbd3d/ref/solver.ts';
import { gpuTest } from './device.ts';

const yTurn = (angle: number): number[] => [0, Math.sin(angle / 2), 0, Math.cos(angle / 2)];

/** Scenes for seeded parity; each returns its reference. Gravity is along -z in the reference. */
const SCENES: Record<string, () => Solver> = {
  // A 1 x 0.1 x 0.1 rod hinged at one end to a static block, about y, released horizontal
  pendulum: () => {
    const ref = new Solver();
    const top = new Rigid(ref, [0.2, 0.2, 0.2], 0, 0.5, [0, 0, 5]);
    const rod = new Rigid(ref, [1, 0.1, 0.1], 100, 0.5, [0.5, 0, 5]);
    new Hinge(ref, top, rod, [0, 0, 0], [-0.5, 0, 0], [0, 1, 0]);
    return ref;
  },
  // The same rod falling onto an upper limit of 0.6 rad (and a lower one of -0.4)
  limit: () => {
    const ref = new Solver();
    const top = new Rigid(ref, [0.2, 0.2, 0.2], 0, 0.5, [0, 0, 5]);
    const rod = new Rigid(ref, [1, 0.1, 0.1], 100, 0.5, [0.5, 0, 5]);
    const h = new Hinge(ref, top, rod, [0, 0, 0], [-0.5, 0, 0], [0, 1, 0]);
    h.lower = -0.4;
    h.upper = 0.6;
    return ref;
  },
  // A wheel on a world hinge about x, driven at 3 rad/s by a motor well under its cap, off-centre mass
  motor: () => {
    const ref = new Solver();
    const wheel = new Rigid(ref, [0.2, 1, 1], 50, 0.5, [0, 0.1, 3]);
    const h = new Hinge(ref, null, wheel, [0, 0, 3], [0, -0.1, 0], [1, 0, 0]);
    h.motorSpeed = 3;
    h.motorMaxTorque = 40;
    return ref;
  },
  // Three links down from a static block, axes y, x, y: the second limited, the third at its motor's cap
  chain: () => {
    const ref = new Solver();
    const top = new Rigid(ref, [0.3, 0.3, 0.3], 0, 0.5, [0, 0, 6]);
    const l1 = new Rigid(ref, [0.2, 0.2, 1], 20, 0.5, [0.3, 0, 5.4]);
    l1.positionAng.set(yTurn(0.6));
    const l2 = new Rigid(ref, [0.2, 0.2, 1], 20, 0.5, [0.6, 0.2, 4.5]);
    const l3 = new Rigid(ref, [0.2, 0.2, 1], 20, 0.5, [0.6, 0.2, 3.5]);
    new Hinge(ref, top, l1, [0, 0, -0.15], [0, 0, 0.5], [0, 1, 0]);
    const h2 = new Hinge(ref, l1, l2, [0, 0, -0.5], [0, 0, 0.5], [1, 0, 0]);
    h2.lower = -0.3;
    h2.upper = 0.2;
    const h3 = new Hinge(ref, l2, l3, [0, 0, -0.5], [0, 0, 0.5], [0, 1, 0]);
    h3.motorSpeed = -4;
    h3.motorMaxTorque = 2;
    return ref;
  },
  // A rod whose angle-0 pose is turned 3 rad about the axis from the block's, limits ±3.0 by the
  // ±π seam, driven into the lower one
  seam: () => {
    const ref = new Solver();
    ref.gravity = 0;
    const top = new Rigid(ref, [0.2, 0.2, 0.2], 0, 0.5, [0, 0, 5]);
    const rod = new Rigid(ref, [1, 0.1, 0.1], 100, 0.5, [0.5, 0, 5]);
    top.positionAng.set(yTurn(-3));
    const h = new Hinge(ref, top, rod, [0, 0, 0], [-0.5, 0, 0], [0, 1, 0]);
    h.lower = -3.0;
    h.upper = 3.0;
    h.motorSpeed = -6;
    h.motorMaxTorque = 50;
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

const hinges = (ref: Solver): Hinge[] => ref.forces.filter((f): f is Hinge => f instanceof Hinge);

gpuTest('hinge: seeded single step matches the CPU reference', async (device) => {
  for (const [name, build] of Object.entries(SCENES)) {
    const ref = build();
    let frame = 0;
    let worst = 0;
    for (const at of [1, 20, 60, 120]) {
      while (frame < at) {
        ref.step();
        frame++;
      }
      const gpu = seeded(device, ref);
      gpu.step();
      ref.step();
      frame++;
      const d = await poseDiff(gpu, ref);
      worst = Math.max(worst, d);
      assert.ok(d < 2e-5, `${name} frame ${at}: pose diff ${d}`);
      gpu.destroy();
    }
    console.log(`${name}: pose ${worst.toExponential(2)}; angles ${hinges(ref).map((h) => h.angle.toFixed(3)).join(', ')}`);
  }
});

gpuTest('hinge: multipliers, penalties and the tracked angle carry across steps as the reference\'s', async (device) => {
  for (const name of Object.keys(SCENES)) {
    const ref = SCENES[name]();
    for (let f = 0; f < 45; f++) ref.step();
    const hs = hinges(ref);
    const table = ref.forces.filter((f) => f instanceof Hinge);
    const gpu = seeded(device, ref);
    for (let s = 0; s < 2; s++) {
      gpu.step();
      ref.step();
      const d = await poseDiff(gpu, ref);
      const j = await gpu.readJoints();
      let lambda = 0;
      let angle = 0;
      let rate = 0;
      let penalty = 0;
      const rel = (g: number, w: number) => Math.abs(g - w) / Math.max(1, Math.abs(w));
      hs.forEach((h) => {
        const o = table.indexOf(h) * JOINT_FLOATS;
        for (let i = 0; i < 3; i++) lambda = Math.max(lambda, rel(j[o + J_LAM_LIN + i], h.lambdaLin[i]));
        for (let i = 0; i < 2; i++) lambda = Math.max(lambda, rel(j[o + J_LAM_ANG + i], h.lambdaAng[i]));
        lambda = Math.max(lambda, rel(j[o + J_HINGE_LIMIT_LAMBDA], h.lambdaLimit), rel(j[o + J_HINGE_MOTOR_LAMBDA], h.lambdaMotor));
        penalty = Math.max(penalty, rel(j[o + J_HINGE_LIMIT_PENALTY], h.penaltyLimit), rel(j[o + J_HINGE_MOTOR_PENALTY], h.penaltyMotor));
        angle = Math.max(angle, Math.abs(j[o + J_HINGE_ANGLE] - h.angle));
        rate = Math.max(rate, Math.abs(j[o + J_HINGE_ANGULAR_VELOCITY] - h.angularVelocity));
      });
      console.log(`${name} step ${s + 1}: pose ${d.toExponential(2)}, λ ${lambda.toExponential(2)}, penalty ${penalty.toExponential(2)}, angle ${angle.toExponential(2)} rad, rate ${rate.toExponential(2)} rad/s`);
      assert.ok(d < 2e-5, `${name} step ${s + 1}: pose diff ${d}`);
      assert.ok(lambda < 2e-3, `${name} step ${s + 1}: λ ${lambda}`);
      assert.ok(penalty < 1e-4, `${name} step ${s + 1}: penalty ${penalty}`);
      assert.ok(angle < 1e-5, `${name} step ${s + 1}: angle ${angle}`);
      assert.ok(rate < 5e-3, `${name} step ${s + 1}: rate ${rate}`);
    }
    gpu.destroy();
  }
});

/** A 1 kg 0.1 x 0.1 x 1 rod hanging along -z from a static block, hinged about its own long axis, spun at w rad/s into ±0.5 rad, no gravity. */
function spunRod(w: number): { ref: Solver; hinge: Hinge } {
  const ref = new Solver();
  ref.gravity = 0;
  const top = new Rigid(ref, [0.2, 0.2, 0.2], 0, 0.5, [0, 0, 5]);
  const rod = new Rigid(ref, [0.1, 0.1, 1], 100, 0.5, [0, 0, 4.5]);
  rod.velocityAng.set([0, 0, w]);
  const hinge = new Hinge(ref, top, rod, [0, 0, 0], [0, 0, 0.5], [0, 0, -1]);
  hinge.lower = -0.5;
  hinge.upper = 0.5;
  return { ref, hinge };
}

gpuTest('hinge: a rod spun about its own long axis holds its limit, and matches the reference at the limit (STE-3697)', async (device) => {
  // Its moment about the axis is 1/50 of the others. Before the fix the limit row flipped between
  // acting and not from one iteration to the next and the rod crept through at about 0.1 rad/s,
  // on the GPU as in the reference. Bound: under 1° past over 4 s.
  for (const w of [2, 6, -6]) {
    const { ref } = spunRod(w);
    const gpu = seeded(device, ref);
    let past = 0;
    for (let s = 0; s < 240; s++) {
      gpu.step();
      if (s % 10 === 9) {
        const angle = (await gpu.readJoints())[J_HINGE_ANGLE];
        past = Math.max(past, angle - 0.5, -0.5 - angle);
      }
    }
    console.log(`spun at ${w} rad/s: ${((past * 180) / Math.PI).toFixed(3)}° past the limit (GPU, 240 steps)`);
    assert.ok(past < Math.PI / 180, `spun at ${w} rad/s: ${(past * 180) / Math.PI}° past the limit`);
    gpu.destroy();
  }
  // Single steps from the reference's state at and after the impact (the row in contact)
  const { ref, hinge } = spunRod(6);
  let frame = 0;
  let worst = 0;
  for (const at of [3, 6, 20, 60, 120]) {
    while (frame < at) {
      ref.step();
      frame++;
    }
    const gpu = seeded(device, ref);
    gpu.step();
    ref.step();
    frame++;
    const d = await poseDiff(gpu, ref);
    worst = Math.max(worst, d);
    assert.ok(d < 2e-5, `spun frame ${at}: pose diff ${d} (angle ${hinge.angle})`);
    gpu.destroy();
  }
  console.log(`spun: pose ${worst.toExponential(2)} over single steps`);
});
