// Bounded yield on the GPU (2026-12-04, STE-3753; docs/FINDINGS.md "Bounded yield"): joints.boundedYield against the
// reference's Solver.boundedYield (tests/bounded-yield.test.ts), on scripts/plastic-yield-energy.ts's scene (a beam of
// 0.2 t on a static cube wall, one fixed joint with a yield torque; tonnes, metres, seconds), the joint put in with
// appendJoints({ yieldTorque }) as three-destruction does.
//
// Bounds (FINDINGS 2026-12-04, stated before the option was built):
//   (a) load, 6 substeps: peak bend 1.131 ± 0.02 rad on the 1.2 m and 0.1 m walls; E − E0 up to the peak at most 0.01 kJ.
//   (b) hit: peak bend 0.300 ± 0.015 rad; E − E0 at most 0.0015 kJ (here the 1.2 m wall's two beams at 3 substeps,
//       where the default misses most, and t 0.5 at 6).
//   Seeded single steps match the reference with the option on within 2e-5 in position and quaternion, as the
//   other seeded parity tests (tests-gpu/hinge.gpu.test.ts).

import assert from 'node:assert/strict';
import { B_ANGVEL, B_POS, B_ROT, B_VEL, BODY_FLOATS, J_REST, J_REST_START, JOINT_FLOATS } from '../src/avbd3d/gpu/layout.ts';
import { GpuSolver3D } from '../src/avbd3d/gpu/solver.ts';
import { Rigid } from '../src/avbd3d/ref/body.ts';
import { Joint } from '../src/avbd3d/ref/forces.ts';
import { Solver } from '../src/avbd3d/ref/solver.ts';
import { gpuTest } from './device.ts';

const M = 0.2;
const D = 0.5;
const G = 9.81;

interface Case { wall: number; t: number; substeps: number; g: number; yieldTorque: number; omega: number }

/** The bodies in the reference (the joint only with `joint`, for the seeded comparison). */
function scene(c: Case, joint: boolean, on = true): Solver {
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
  if (joint) {
    const j = new Joint(ref, ref.bodies[0], beam, [c.wall / 2, 0, 0], [-D, 0, 0], Infinity, Infinity, Infinity);
    j.yield = c.yieldTorque / j.torqueArm;
  }
  return ref;
}

/** How far a rest has turned from where it started (rad). */
function bendOf(a: ArrayLike<number>, b: ArrayLike<number>): number {
  const [ax, ay, az, aw] = [-a[0], -a[1], -a[2], a[3]];
  const x = aw * b[0] + ax * b[3] + ay * b[2] - az * b[1], y = aw * b[1] - ax * b[2] + ay * b[3] + az * b[0];
  const z = aw * b[2] + ax * b[1] - ay * b[0] + az * b[3], w = aw * b[3] - ax * b[0] - ay * b[1] - az * b[2];
  return 2 * Math.atan2(Math.hypot(x, y, z), Math.abs(w));
}

/** The GPU run as three-destruction makes it: peak bend and the largest E − E0 (kJ) up to it. */
async function runGpu(device: GPUDevice, c: Case, frames: number, on: boolean): Promise<{ peak: number; rise: number }> {
  const ref = scene(c, false);
  const gpu = new GpuSolver3D(device, ref, { spatialSort: false, ...(on ? { joints: { boundedYield: true } } : {}) });
  const b = gpu.gpuIndex(1);
  const [slot] = gpu.appendJoints([{ a: gpu.gpuIndex(0), b, rA: [c.wall / 2, 0, 0], rB: [-D, 0, 0], yieldTorque: c.yieldTorque }]);
  const m = ref.bodies[1].moment;
  const read = async (): Promise<{ bend: number; e: number }> => {
    const bodies = await gpu.readBodies();
    const j = (await gpu.readJoints()).subarray(slot * JOINT_FLOATS);
    const o = b * BODY_FLOATS;
    const v = bodies.subarray(o + B_VEL, o + B_VEL + 3), w = bodies.subarray(o + B_ANGVEL, o + B_ANGVEL + 3);
    const bend = bendOf(j.subarray(J_REST_START, J_REST_START + 4), j.subarray(J_REST, J_REST + 4));
    const e = 0.5 * M * (v[0] ** 2 + v[1] ** 2 + v[2] ** 2) + 0.5 * (m[0] * w[0] ** 2 + m[1] * w[1] ** 2 + m[2] * w[2] ** 2) + M * c.g * bodies[o + B_POS + 2] + c.yieldTorque * bend;
    return { bend, e };
  };
  const e0 = (await read()).e;
  let peak = 0, rise = 0, riseAtPeak = 0;
  for (let f = 0; f < frames; f++) {
    for (let s = 0; s < c.substeps; s++) gpu.step();
    const r = await read();
    rise = Math.max(rise, r.e - e0);
    if (r.bend > peak) {
      peak = r.bend;
      riseAtPeak = rise;
    }
  }
  gpu.destroy();
  return { peak, rise: riseAtPeak };
}

gpuTest('bounded yield (a): a beam under a sustained overload stops where the plastic work says, on either wall (GPU)', async (device) => {
  const yieldTorque = 0.8 * M * G * D;
  const out: string[] = [];
  for (const wall of [1.2, 0.1]) {
    const { peak, rise } = await runGpu(device, { wall, t: 0.5, substeps: 6, g: G, yieldTorque, omega: 0 }, 120, true);
    out.push(`wall ${wall}: ${peak.toFixed(3)} rad, E − E0 ${rise.toFixed(4)} kJ`);
    assert.ok(Math.abs(peak - 1.131) <= 0.02, `wall ${wall}: peak bend ${peak}`);
    assert.ok(rise <= 0.01, `wall ${wall}: E − E0 ${rise} kJ`);
  }
  const plain = await runGpu(device, { wall: 1.2, t: 0.5, substeps: 6, g: G, yieldTorque, omega: 0 }, 120, false);
  assert.ok(plain.peak > 3, `without the option the 1.2 m wall's beam spins: ${plain.peak}`);
  console.log(`bounded yield, load: ${out.join('; ')}; without the option (1.2 m) ${plain.peak.toFixed(3)} rad`);
});

gpuTest('bounded yield (b): a hit on the large-arm joint bends as far as its energy pays for (GPU)', async (device) => {
  const yieldTorque = 0.5;
  const out: string[] = [];
  for (const [t, substeps] of [[0.5, 3], [0.06, 3], [0.5, 6]]) {
    const omega = Math.sqrt((2 * yieldTorque * 0.3) / ((M * (4 * D * D + t * t)) / 12 + M * D * D));
    const { peak, rise } = await runGpu(device, { wall: 1.2, t, substeps, g: 0, yieldTorque, omega }, 90, true);
    out.push(`t ${t} at ${substeps}: ${peak.toFixed(3)} rad, E − E0 ${rise.toFixed(4)} kJ`);
    assert.ok(Math.abs(peak - 0.3) <= 0.015, `t ${t}, ${substeps} substeps: peak bend ${peak}`);
    assert.ok(rise <= 0.0015, `t ${t}, ${substeps} substeps: E − E0 ${rise} kJ`);
  }
  console.log(`bounded yield, hit on the 1.2 m wall: ${out.join('; ')}`);
});

gpuTest('bounded yield: seeded single steps match the reference with the option on, while the joint gives', async (device) => {
  const c = { wall: 1.2, t: 0.5, substeps: 6, g: G, yieldTorque: 0.8 * M * G * D, omega: 0 };
  const ref = scene(c, true);
  let step = 0, worst = 0;
  for (const at of [60, 240, 360]) {
    while (step < at) {
      ref.step();
      step++;
    }
    const gpu = new GpuSolver3D(device, ref, { spatialSort: false, joints: { boundedYield: true } });
    gpu.params.matchNearest = false;
    gpu.params.faceBias = false;
    gpu.params.reuseContacts = false;
    gpu.params.startAtRest = false;
    gpu.params.massPenalty = false;
    gpu.seedFrom(ref);
    gpu.fixedColors = gpu.sequentialColors();
    gpu.step();
    ref.step();
    step++;
    const bodies = await gpu.readBodies();
    const o = gpu.gpuIndex(1) * BODY_FLOATS;
    const got = [...bodies.subarray(o + B_POS, o + B_POS + 3), ...bodies.subarray(o + B_ROT, o + B_ROT + 4)];
    const want = [...ref.bodies[1].positionLin, ...ref.bodies[1].positionAng];
    const d = Math.max(...want.map((v, k) => Math.abs(got[k] - v)));
    worst = Math.max(worst, d);
    assert.ok(d < 2e-5, `step ${at}: pose diff ${d}`);
    gpu.destroy();
  }
  console.log(`bounded yield, seeded steps at 60, 240, 360: pose ${worst.toExponential(2)}`);
});
