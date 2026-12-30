// The GPU slider (STE-3339 K4): T_SLIDER records in the joint table, against the 3D CPU reference's Slider
// (src/avbd3d/ref/slider.ts). Seeded steps with fixed sequential colours (the method of hinge.gpu.test.ts): a body on
// a slanted world rail, a strut under a load, a limit, both hard motors, and a free turning pair; two steps from each
// seed, so the multipliers, penalties and the slide carry across steps as the reference's.

import assert from 'node:assert/strict';
import {
  B_POS, B_ROT, BODY_FLOATS, J_LAM_ANG, J_LAM_LIN, J_SLIDER_LIMIT_PENALTY, J_SLIDER_MOTOR_LAMBDA, J_SLIDER_MOTOR_PENALTY, J_SLIDER_POSITION, J_SLIDER_VELOCITY,
} from '../src/avbd3d/gpu/layout.ts';
import { GpuSolver3D } from '../src/avbd3d/gpu/solver.ts';
import { Rigid } from '../src/avbd3d/ref/body.ts';
import { Slider } from '../src/avbd3d/ref/slider.ts';
import { Solver } from '../src/avbd3d/ref/solver.ts';
import { gpuTest } from './device.ts';

const turn = (axis: number, angle: number): number[] => [0, 1, 2].map((i) => (i === axis ? Math.sin(angle / 2) : 0)).concat(Math.cos(angle / 2));

/** Scenes for seeded parity; each returns its reference. Gravity is along -z in the reference. */
const SCENES: Record<string, () => Solver> = {
  // Hung 0.6 m under a rail down a slope
  rail: () => {
    const ref = new Solver();
    const body = new Rigid(ref, [0.4, 0.5, 0.3], 1000, 0.5, [0, 0, 4]);
    new Slider(ref, null, body, [0, 0, 4.6], [0, 0, 0.6], [2, 0.3, -1]);
    return ref;
  },
  // A 20 kg wheel hub on a strut at the corner of a turned free chassis, between its stops
  strut: () => {
    const ref = new Solver();
    const chassis = new Rigid(ref, [1.8, 4, 0.5], 100, 0.5, [0, 0, 3]);
    chassis.positionAng.set(turn(0, 0.3));
    const hub = new Rigid(ref, [0.3, 0.3, 0.3], 740, 0.5, [0.9, 1.2, 2.6]);
    hub.positionAng.set(turn(0, 0.3));
    hub.velocityLin.set([0.4, -0.3, 2]);
    const s = new Slider(ref, chassis, hub, [0.9, 1, -0.2], [0, 0.05, 0], [0, 0, -1]);
    s.motorPosition = true;
    s.motorTarget = 0.4;
    s.motorStiffness = 30000;
    s.motorDamping = 2500;
    s.motorMaxForce = 1e5;
    s.lower = -0.4;
    s.upper = 0.5;
    return ref;
  },
  // Two free boxes of 100 and 12.5 kg turning together as the light one slides out to its stop, and an uneven load
  pair: () => {
    const ref = new Solver();
    ref.gravity = 0;
    const a = new Rigid(ref, [1, 1, 1], 100, 0.5, [0, 0, 4]);
    const b = new Rigid(ref, [0.5, 0.5, 0.5], 100, 0.5, [1, 0, 4]);
    const s = new Slider(ref, a, b, [0, 0, 0], [0, 0, 0.1], [1, 0, 0]);
    s.upper = 1.4;
    for (const x of [a, b]) x.velocityAng.set([0.2, 0, 2]);
    b.velocityLin.set([1, 2, 0]);
    return ref;
  },
  // Driven at 1.5 m/s into its upper stop by a capped velocity motor
  velocity: () => {
    const ref = new Solver();
    const body = new Rigid(ref, [0.4, 0.4, 0.4], 1000, 0.5, [0, 0, 4]);
    const s = new Slider(ref, null, body, [0, 0, 4], [0, 0, 0], [1, 0, 1]);
    s.motorSpeed = 1.5;
    s.motorMaxForce = 900;
    s.lower = -1;
    s.upper = 0.2;
    return ref;
  },
  // A lift held 0.7 m off its rail, sent by a hard position motor to 0.3 m, past its stop at 0.28
  position: () => {
    const ref = new Solver();
    const body = new Rigid(ref, [0.4, 0.4, 0.4], 1000, 0.5, [0.7, 0, 4.25]);
    const s = new Slider(ref, null, body, [0, 0, 4], [-0.7, 0, 0], [0, 0, 1]);
    s.upper = 0.28;
    s.motorPosition = true;
    s.motorTarget = 0.3;
    s.motorMaxForce = 5000;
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

/** The slider's words a step writes, with a scale each is compared by. */
const words = (s: Slider): [string, number, number, number][] => [
  ['slide', J_SLIDER_POSITION, s.position, 1], ['rate', J_SLIDER_VELOCITY, s.velocity, 60],
  ['across u', J_LAM_LIN, s.lambdaAcross[0], 1e4], ['across v', J_LAM_LIN + 1, s.lambdaAcross[1], 1e4], ['limit', J_LAM_LIN + 2, s.lambdaLimit, 1e4],
  ['lock x', J_LAM_ANG, s.lambdaAng[0], 1e4], ['lock y', J_LAM_ANG + 1, s.lambdaAng[1], 1e4], ['lock z', J_LAM_ANG + 2, s.lambdaAng[2], 1e4],
  ['limit penalty', J_SLIDER_LIMIT_PENALTY, s.penaltyLimit, 1e6],
];

gpuTest("slider: one step and two from several seeds match the CPU reference, multipliers and penalties too", async (device) => {
  for (const [name, make] of Object.entries(SCENES)) {
    const worst = { pose: 0, word: 0, what: '' };
    const ref = make();
    let frame = 0;
    for (const at of [1, 7, 30, 60, 120]) {
      for (; frame < at; frame++) ref.step();
      const gpu = seeded(device, ref);
      for (let step = 1; step <= 2; step++) {
        gpu.step();
        ref.step();
        frame++;
        const bodies = await gpu.readBodies();
        const joints = await gpu.readJoints();
        ref.bodies.forEach((b, i) => {
          const o = gpu.gpuIndex(i) * BODY_FLOATS;
          [...b.positionLin].forEach((v, k) => (worst.pose = Math.max(worst.pose, Math.abs(bodies[o + B_POS + k] - v))));
          [...b.positionAng].forEach((v, k) => (worst.pose = Math.max(worst.pose, Math.abs(bodies[o + B_ROT + k] - v))));
        });
        const s = ref.forces.find((f): f is Slider => f instanceof Slider)!;
        const all = words(s);
        if (s.motorStiffness === Infinity && s.motorMaxForce > 0) all.push(['motor', J_SLIDER_MOTOR_LAMBDA, s.lambdaMotor, 1e4], ['motor penalty', J_SLIDER_MOTOR_PENALTY, s.penaltyMotor, 1e6]);
        for (const [what, word, want, scale] of all) {
          const off = Math.abs(joints[word] - want) / scale;
          if (off > worst.word) Object.assign(worst, { word: off, what: `${what}: ${joints[word]}, not ${want}, ${step} after frame ${at}` });
        }
      }
      gpu.destroy();
    }
    console.log(`${name}: pose ${worst.pose.toExponential(1)}, words ${worst.word.toExponential(1)} (${worst.what})`);
    assert.ok(worst.pose < 2e-5, `${name}: pose ${worst.pose}`);
    assert.ok(worst.word < 2e-3, `${name}: ${worst.what}`);
  }
});
