// Hinge position motors (servo; STE-3338, 2026-12-04) on the GPU, headless on Dawn:
// - seeded single steps against the CPU reference (the method of tests-gpu/hinge.gpu.test.ts): hard,
//   soft and saturated servos, a chain mixing a servo, a limit and a velocity motor, a world hinge;
//   and two consecutive steps carrying the servo's words as the reference does;
// - through the World (y-up, gravity 9.81, dt 1/60, 10 iterations), bounds stated first: a hard servo
//   lifting a 2 kg 1 m arm from level to 0.4 rad overshoots by at most 2 % of the step, is within 1e-3
//   rad from step 10 on and gives the static torque m·g·r·cos θ within 1 %; capped 5 % under the
//   static torque it reads its cap within 1e-5 (relative, f32) from the second step on;
// - save and restore carry the motor and its target: the run after a restore repeats the run after
//   the save bit for bit, though the target was changed in between;
// - scale: 1,000 two-link arms (a yaw and a pitch servo each, 2,000 hinges) tracking targets that
//   move every step, within 2e-2 rad after 0.5 s (the yaw arm's inertia changes as it pitches).

import assert from 'node:assert/strict';
import { B_POS, B_ROT, BODY_FLOATS, J_HINGE_ANGLE, J_HINGE_ANGULAR_VELOCITY, J_HINGE_MOTOR_LAMBDA, J_HINGE_MOTOR_PENALTY, J_LAM_ANG, J_LAM_LIN, JOINT_FLOATS } from '../src/avbd3d/gpu/layout.ts';
import { GpuSolver3D } from '../src/avbd3d/gpu/solver.ts';
import { Rigid } from '../src/avbd3d/ref/body.ts';
import { Hinge } from '../src/avbd3d/ref/hinge.ts';
import { Solver } from '../src/avbd3d/ref/solver.ts';
import { type Joint, type Vec3, World } from '../src/lib/index.ts';
import { gpuTest } from './device.ts';

const yTurn = (angle: number): number[] => [0, Math.sin(angle / 2), 0, Math.cos(angle / 2)];

/** The 1 kg 1 m rod of tests/hinge-servo.test.ts, hinged at one end about y (gravity -z), with a position motor. */
function rodScene(target: number, maxTorque: number, stiffness = Infinity, damping = 0): Solver {
  const ref = new Solver();
  const top = new Rigid(ref, [0.2, 0.2, 0.2], 0, 0.5, [0, 0, 5]);
  const rod = new Rigid(ref, [1, 0.1, 0.1], 100, 0.5, [0.5, 0, 5]);
  const h = new Hinge(ref, top, rod, [0, 0, 0], [-0.5, 0, 0], [0, 1, 0]);
  Object.assign(h, { motorPosition: true, motorTarget: target, motorMaxTorque: maxTorque, motorStiffness: stiffness, motorDamping: damping });
  return ref;
}

const SCENES: Record<string, () => Solver> = {
  hard: () => rodScene(0.5, 1000),
  soft: () => rodScene(0.5, 1000, 2000, 60),
  saturated: () => rodScene(0, 4.75),
  // Three links down from a static block, axes y, x, y: a hard servo, a limited soft servo, a velocity motor at its cap
  chain: () => {
    const ref = new Solver();
    const top = new Rigid(ref, [0.3, 0.3, 0.3], 0, 0.5, [0, 0, 6]);
    const l1 = new Rigid(ref, [0.2, 0.2, 1], 20, 0.5, [0.3, 0, 5.4]);
    l1.positionAng.set(yTurn(0.6));
    const l2 = new Rigid(ref, [0.2, 0.2, 1], 20, 0.5, [0.6, 0.2, 4.5]);
    const l3 = new Rigid(ref, [0.2, 0.2, 1], 20, 0.5, [0.6, 0.2, 3.5]);
    const h1 = new Hinge(ref, top, l1, [0, 0, -0.15], [0, 0, 0.5], [0, 1, 0]);
    Object.assign(h1, { motorPosition: true, motorTarget: -0.4, motorMaxTorque: 50 });
    const h2 = new Hinge(ref, l1, l2, [0, 0, -0.5], [0, 0, 0.5], [1, 0, 0]);
    Object.assign(h2, { lower: -0.3, upper: 0.2, motorPosition: true, motorTarget: 0.5, motorMaxTorque: 20, motorStiffness: 80, motorDamping: 4 });
    const h3 = new Hinge(ref, l2, l3, [0, 0, -0.5], [0, 0, 0.5], [0, 1, 0]);
    Object.assign(h3, { motorSpeed: -4, motorMaxTorque: 2 });
    return ref;
  },
  // A wheel on a world hinge about x, off-centre mass, turned to 1 rad by a hard servo
  world: () => {
    const ref = new Solver();
    const wheel = new Rigid(ref, [0.2, 1, 1], 50, 0.5, [0, 0.1, 3]);
    const h = new Hinge(ref, null, wheel, [0, 0, 3], [0, -0.1, 0], [1, 0, 0]);
    Object.assign(h, { motorPosition: true, motorTarget: 1, motorMaxTorque: 40 });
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

gpuTest('servo: seeded single step matches the CPU reference', async (device) => {
  for (const [name, build] of Object.entries(SCENES)) {
    const ref = build();
    let frame = 0;
    let worst = 0;
    for (const at of [1, 3, 20, 60, 120]) {
      while (frame < at) {
        ref.step();
        frame++;
      }
      const gpu = seeded(device, ref);
      assert.ok(gpu.hingeServoCode, `${name}: servo code`);
      gpu.step();
      ref.step();
      frame++;
      const d = await poseDiff(gpu, ref);
      worst = Math.max(worst, d);
      assert.ok(d < 2e-5, `${name} frame ${at}: pose diff ${d}`);
      gpu.destroy();
    }
    console.log(`${name}: pose ${worst.toExponential(2)}; angles ${hinges(ref).map((h) => h.angle.toFixed(3)).join(', ')}; torques ${hinges(ref).map((h) => h.motorTorque.toFixed(3)).join(', ')}`);
  }
});

gpuTest('servo: its multiplier, penalty or gains and the tracked angle carry across steps as the reference\'s', async (device) => {
  for (const name of Object.keys(SCENES)) {
    const ref = SCENES[name]();
    for (let f = 0; f < 45; f++) ref.step();
    const hs = hinges(ref);
    const gpu = seeded(device, ref);
    for (let s = 0; s < 2; s++) {
      gpu.step();
      ref.step();
      const d = await poseDiff(gpu, ref);
      const j = await gpu.readJoints();
      let lambda = 0;
      let penalty = 0;
      let angle = 0;
      let rate = 0;
      const rel = (g: number, w: number) => Math.abs(g - w) / Math.max(1, Math.abs(w));
      hs.forEach((h, k) => {
        const o = k * JOINT_FLOATS;
        for (let i = 0; i < 3; i++) lambda = Math.max(lambda, rel(j[o + J_LAM_LIN + i], h.lambdaLin[i]));
        for (let i = 0; i < 2; i++) lambda = Math.max(lambda, rel(j[o + J_LAM_ANG + i], h.lambdaAng[i]));
        if (h.motorPosition && h.motorStiffness !== Infinity) {
          // A soft servo's words are its gains, kept as written: -k/L², d/L²
          const L2 = h.torqueArm * h.torqueArm;
          penalty = Math.max(penalty, rel(j[o + J_HINGE_MOTOR_PENALTY], -h.motorStiffness / L2), rel(j[o + J_HINGE_MOTOR_LAMBDA], h.motorDamping / L2));
        } else {
          lambda = Math.max(lambda, rel(j[o + J_HINGE_MOTOR_LAMBDA], h.lambdaMotor));
          penalty = Math.max(penalty, rel(j[o + J_HINGE_MOTOR_PENALTY], h.penaltyMotor));
        }
        angle = Math.max(angle, Math.abs(j[o + J_HINGE_ANGLE] - h.angle));
        rate = Math.max(rate, Math.abs(j[o + J_HINGE_ANGULAR_VELOCITY] - h.angularVelocity));
      });
      console.log(`${name} step ${s + 1}: pose ${d.toExponential(2)}, λ ${lambda.toExponential(2)}, penalty/gains ${penalty.toExponential(2)}, angle ${angle.toExponential(2)} rad, rate ${rate.toExponential(2)} rad/s`);
      assert.ok(d < 2e-5, `${name} step ${s + 1}: pose diff ${d}`);
      assert.ok(lambda < 2e-3, `${name} step ${s + 1}: λ ${lambda}`);
      assert.ok(penalty < 1e-4, `${name} step ${s + 1}: penalty ${penalty}`);
      assert.ok(angle < 1e-5, `${name} step ${s + 1}: angle ${angle}`);
      assert.ok(rate < 5e-3, `${name} step ${s + 1}: rate ${rate}`);
    }
    gpu.destroy();
  }
});

const G = 9.81;
const boxMoments = (m: number, s: Vec3): Vec3 => [(m * (s[1] ** 2 + s[2] ** 2)) / 12, (m * (s[0] ** 2 + s[2] ** 2)) / 12, (m * (s[0] ** 2 + s[1] ** 2)) / 12];

/** A World with a 2 kg 1 m arm (along +x) hinged at its end about z to a fixed block, level. */
async function armWorld(device: GPUDevice) {
  const world = await World.create({ device, maxBodies: 4 });
  const base = world.addBox({ size: [0.2, 0.2, 0.2], position: [0, 3, 0], fixed: true })!;
  const size: Vec3 = [1, 0.1, 0.1];
  const arm = world.addBox({ size, position: [0.5, 3, 0], massProperties: { mass: 2, moments: boxMoments(2, size) } })!;
  const hinge = world.addJoint(base, arm, { type: 'hinge', anchorA: [0, 0, 0], anchorB: [-0.5, 0, 0], axisA: [0, 0, 1] });
  return { world, hinge };
}

/** m·g·r of the arm (N·m). */
const MGR = 2 * G * 0.5;

gpuTest('servo (World): holds its arm in a World with sensors too, whichever came first', async (device) => {
  for (const first of [true, false]) {
    const { world, hinge } = await armWorld(device);
    const zone = world.addBox({ size: [1, 1, 1], position: [0, -8, 0], fixed: true })!;
    if (first) zone.setSensor(true);
    hinge.setMotor({ type: 'position', targetAngle: 0.4, maxTorque: 1000 });
    if (!first) zone.setSensor(true);
    for (let s = 0; s < 60; s++) world.step();
    await world.read();
    // The sensor variant of the solve module was built without the position motor's rows: the arm hung at -1.1
    assert.ok(Math.abs(hinge.angle - 0.4) < 2e-3, `${hinge.angle} with the sensor ${first ? 'first' : 'second'}`);
    world.destroy();
  }
});

gpuTest('servo (World): a hard servo lifts an arm to its target and holds it; a capped one gives its cap', async (device) => {
  {
    const { world, hinge } = await armWorld(device);
    hinge.setMotor({ type: 'position', targetAngle: 0.4, maxTorque: 1000 });
    let over = 0;
    let late = 0;
    for (let s = 0; s < 120; s++) {
      world.step();
      await world.read();
      over = Math.max(over, hinge.angle - 0.4);
      if (s >= 9) late = Math.max(late, Math.abs(hinge.angle - 0.4));
    }
    const statics = MGR * Math.cos(hinge.angle);
    console.log(`World hard servo to 0.4 rad: overshoot ${((100 * over) / 0.4).toFixed(2)} % of the step, from step 10 within ${late.toExponential(2)} rad, torque ${hinge.motorTorque.toFixed(4)} N·m (static ${statics.toFixed(4)})`);
    assert.ok(over <= 0.02 * 0.4, `overshoot ${over}`);
    assert.ok(late < 1e-3, `from step 10: ${late}`);
    assert.ok(Math.abs(hinge.motorTorque - statics) < 0.01 * statics, `torque ${hinge.motorTorque}`);
    world.destroy();
  }
  {
    const { world, hinge } = await armWorld(device);
    const cap = 0.95 * MGR;
    hinge.setMotor({ type: 'position', targetAngle: 0, maxTorque: cap });
    let off = 0;
    for (let s = 0; s < 60; s++) {
      world.step();
      await world.read();
      if (s > 0) off = Math.max(off, Math.abs(hinge.motorTorque - cap) / cap);
    }
    console.log(`World servo capped at 0.95 m·g·r: torque off its cap by ${off.toExponential(2)} (relative) from step 2; angle at 1 s ${hinge.angle.toFixed(3)} rad`);
    assert.ok(off < 1e-5, `off the cap ${off}`);
    assert.ok(hinge.angle < -0.1, `fell to ${hinge.angle}`);
    world.destroy();
  }
});

gpuTest('servo (World): save and restore carry the motor and its target', async (device) => {
  const { world, hinge } = await armWorld(device);
  hinge.setMotor({ type: 'position', targetAngle: 0.3, maxTorque: 50, stiffness: 400, damping: 10 });
  const run = async (n: number, retarget?: (s: number) => void): Promise<number[]> => {
    const out: number[] = [];
    for (let s = 0; s < n; s++) {
      retarget?.(s);
      world.step();
      await world.read();
      out.push(hinge.angle, hinge.motorTorque);
    }
    return out;
  };
  await run(20);
  const snapshot = await world.save();
  const first = await run(40);
  hinge.setMotor({ type: 'position', targetAngle: -0.6, maxTorque: 5 });
  const moved = await run(20);
  await world.restore(snapshot);
  assert.deepEqual(hinge.motor, { type: 'position', targetAngle: 0.3, maxTorque: 50, stiffness: 400, damping: 10 });
  const again = await run(40);
  console.log(`snapshot: after the save ${first[78].toFixed(5)} rad, retargeted ${moved[38].toFixed(5)} rad, after the restore ${again[78].toFixed(5)} rad`);
  assert.deepEqual(again, first);
  // A hard servo tracking a target set every step, saved mid-track, repeats too
  hinge.setMotor({ type: 'position', targetAngle: 0, maxTorque: 200 });
  const track = (s: number) => hinge.setMotor({ type: 'position', targetAngle: 0.5 * Math.sin(s / 10), maxTorque: 200 });
  await run(15, track);
  const mid = await world.save();
  const a = await run(30, (s) => track(15 + s));
  await world.restore(mid);
  const b = await run(30, (s) => track(15 + s));
  assert.deepEqual(b, a);
  world.destroy();
});

gpuTest('servo (World): 1,000 two-link arms track moving targets', async (device) => {
  const N = 1000;
  const world = await World.create({ device, maxBodies: 3 * N + 8 });
  const yaw: Joint[] = [];
  const pitch: Joint[] = [];
  const side = Math.ceil(Math.sqrt(N));
  for (let i = 0; i < N; i++) {
    const x = (i % side) * 2.5;
    const z = Math.floor(i / side) * 2.5;
    const base = world.addBox({ size: [0.3, 0.3, 0.3], position: [x, 0.15, z], fixed: true })!;
    const upper = world.addBox({ size: [0.2, 0.6, 0.2], position: [x, 0.6, z], density: 500 })!;
    const fore = world.addBox({ size: [0.8, 0.12, 0.12], position: [x + 0.4, 0.9, z], density: 500 })!;
    yaw.push(world.addJoint(base, upper, { type: 'hinge', anchorA: [0, 0.15, 0], anchorB: [0, -0.3, 0], axisA: [0, 1, 0] }));
    pitch.push(world.addJoint(upper, fore, { type: 'hinge', anchorA: [0, 0.3, 0], anchorB: [-0.4, 0, 0], axisA: [0, 0, 1] }));
  }
  const targets = (s: number, i: number): [number, number] => {
    const t = s / 60 + (i % 17) * 0.1;
    return [0.8 * Math.sin(2 * Math.PI * 0.4 * t), 0.4 * Math.sin(2 * Math.PI * 0.3 * t)];
  };
  const steps = 240;
  let worst = 0;
  const ms: number[] = [];
  for (let s = 0; s < steps; s++) {
    for (let i = 0; i < N; i++) {
      const [ty, tp] = targets(s + 1, i);
      yaw[i].setMotor({ type: 'position', targetAngle: ty, maxTorque: 200 });
      pitch[i].setMotor({ type: 'position', targetAngle: tp, maxTorque: 200 });
    }
    const t0 = performance.now();
    world.step();
    await device.queue.onSubmittedWorkDone();
    ms.push(performance.now() - t0);
    if (s >= 30 && s % 10 === 9) {
      await world.read();
      for (let i = 0; i < N; i++) {
        const [ty, tp] = targets(s + 1, i);
        worst = Math.max(worst, Math.abs(yaw[i].angle - ty), Math.abs(pitch[i].angle - tp));
      }
    }
  }
  ms.sort((a, b) => a - b);
  console.log(`1,000 arms (2,000 servo hinges, 3,000 bodies): worst tracking error ${worst.toExponential(2)} rad after 0.5 s; step + submit-done median ${ms[ms.length >> 1].toFixed(2)} ms, worst ${ms.at(-1)!.toFixed(2)} ms (M4 Max; the gate's machine state, not a quiet-GPU timing)`);
  assert.ok(worst < 2e-2, `tracking ${worst}`);
  world.destroy();
});

