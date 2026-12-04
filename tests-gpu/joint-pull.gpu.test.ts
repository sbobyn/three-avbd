// A fixed joint that bends at a torque, tears after bending and tears on a pull in newtons (STE-3338, 2026-12-04;
// yieldTorque, breakBend, breakForce with breakOnPull; ./src/avbd3d/gpu/wgsl-joint-pull.ts), headless on Dawn.
//
// Rig: no gravity; a cube fixed in place and a free cube of the same side beside it (1 kg, a solid cube's moments
// side²/6, at either size, as tests-gpu/break-torque.gpu.test.ts), held by a fixed joint anchored at the free cube's
// centre, so a torque on it asks the joint no pull and a force at its centre no torque. Cubes of 0.2 m (torque arm
// L 0.48) and 1 m (L 12). Loads are cleared and set again each step, and read every step. Bounds, stated before
// measuring, for the same yieldTorque Y = 2 N·m, breakBend B = 0.5 rad and pull P = 50 N at both sizes:
// - yield: a torque growing 1 % a step first bends each joint at an applied torque within 3 % of Y, and the two
//   within 3 % of each other (the ramp's step and the quasi-static lag, as for yieldTorque alone);
// - tear: under Y plus 3 rad/s² times the cube's moment, each tears in the step its bend passes B: the bend it
//   reads then is from B to B + 0.04 rad (one step's turn at that rate), and the bend it read a step before is at
//   most B;
// - pull: a force at the cube's centre growing 1 % a step from 0.1 P breaks each at an applied force within 3 % of
//   P, and a step before, the joint's |λ_lin| is the applied force within 3 %.
// Ruling out the single word (the pull's newtons in the fracture word, the yield as a force Y / L, no shader change):
// - quasi-static, with a pull threshold of 3 N, the 0.2 m joint breaks at an applied torque within 3 % of 3 N × L
//   (1.44 N·m), 28 % short of its yield, without bending; the 1 m one bends first, within 3 % of Y. With the pull
//   threshold apart, the 0.2 m one bends first too, within 3 % of Y;
// - a sudden jump (held at 0.9 Y for 40 steps, then 1,000 N·m for one step) breaks the 1 m joint and not the 0.2 m
//   one: the size decides. With the pull apart (and no bend limit) neither breaks in that step, and both bend.
// The CPU reference takes the same opt-in (Joint.fracturePull): seeded single steps match it within 2e-5 and break in
// the same step. A World described and loaded from JSON steps bit for bit as the World built by hand.

import assert from 'node:assert/strict';
import { B_POS, B_ROT, BODY_FLOATS, J_PEN_LIN, JOINT_FLOATS } from '../src/avbd3d/gpu/layout.ts';
import { GpuSolver3D } from '../src/avbd3d/gpu/solver.ts';
import { Rigid } from '../src/avbd3d/ref/body.ts';
import { Joint as RefJoint } from '../src/avbd3d/ref/forces.ts';
import { Solver } from '../src/avbd3d/ref/solver.ts';
import { type Joint, type JointOptions, sceneSpecToJSON, type Vec3, World } from '../src/lib/index.ts';
import { gpuTest } from './device.ts';

const Y = 2;
const B = 0.5;
const P = 50;
const THRESHOLDS: JointOptions = { yieldTorque: Y, breakBend: B, breakForce: P, breakOnPull: true };
const arm = (side: number): number => 3 * (2 * side) ** 2;
const moment = (side: number): number => (side * side) / 6;

interface Load {
  torque?: number;
  force?: number;
}

/** Steps the rig with `options`, applying `load(step)`, until `stop` says so or `steps` run out: the step, its load and the joint as read then and a step before. */
async function run(device: GPUDevice, side: number, options: JointOptions, load: (s: number) => Load, steps: number, stop: (j: Joint) => boolean) {
  const world = await World.create({ device, maxBodies: 4, gravity: [0, 0, 0] });
  try {
    const size: Vec3 = [side, side, side];
    const base = world.addBox({ size, position: [0, 0, 0], fixed: true })!;
    const I = moment(side);
    const cube = world.addBox({ size, position: [side, 0, 0], massProperties: { mass: 1, moments: [I, I, I] } })!;
    const joint = world.addJoint(base, cube, { type: 'fixed', anchorA: [side, 0, 0], anchorB: [0, 0, 0], ...options });
    let before = { bend: 0, linear: 0, broken: false };
    for (let s = 0; s < steps; s++) {
      const l = load(s);
      cube.clearForces();
      if (l.torque) cube.applyTorque([0, 0, l.torque]);
      if (l.force) cube.applyForce([l.force, 0, 0]);
      world.step();
      await world.read();
      if (stop(joint)) return { step: s, load: l, bend: joint.bend, broken: joint.broken, before };
      before = { bend: joint.bend, linear: joint.force.linear, broken: joint.broken };
    }
    return { step: steps, load: {} as Load, bend: joint.bend, broken: joint.broken, before };
  } finally {
    world.destroy();
  }
}

const ramp = (from: number, key: keyof Load) => (s: number): Load => ({ [key]: from * 1.01 ** s });
const bent = (j: Joint) => j.bend > 1e-4;
const broken = (j: Joint) => j.broken;
const within = (x: number, want: number, rel: number, what: string) => assert.ok(Math.abs(x - want) <= rel * want, `${what}: ${x}, want ${want} within ${100 * rel} %`);

gpuTest('pull threshold apart: fixed joints of 0.2 m and 1 m with the same yieldTorque, breakBend and pull yield at the same torque, tear at the same bend and break at the same pull', async (device) => {
  const yields: number[] = [];
  for (const side of [0.2, 1]) {
    const y = await run(device, side, THRESHOLDS, ramp(0.3 * Y, 'torque'), 400, bent);
    within(y.load.torque!, Y, 0.03, `${side} m: first bend`);
    assert.equal(y.broken, false);
    yields.push(y.load.torque!);

    const tear = await run(device, side, THRESHOLDS, () => ({ torque: Y + 3 * moment(side) }), 240, broken);
    assert.ok(tear.broken, `${side} m: tore`);
    assert.ok(tear.bend >= B && tear.bend <= B + 0.04, `${side} m: bend at the tear ${tear.bend}`);
    assert.ok(tear.before.bend <= B, `${side} m: a step before ${tear.before.bend}`);

    const pull = await run(device, side, THRESHOLDS, ramp(0.1 * P, 'force'), 400, broken);
    within(pull.load.force!, P, 0.03, `${side} m: pull at the break`);
    const asked = pull.load.force! / 1.01;
    within(pull.before.linear, asked, 0.03, `${side} m: |λ_lin| a step before`);
    console.log(`${side} m: first bend at ${y.load.torque!.toFixed(4)} N·m (Y ${Y}), tore at a bend of ${tear.bend.toFixed(4)} rad (${tear.before.bend.toFixed(4)} a step before; B ${B}), broke at a pull of ${pull.load.force!.toFixed(3)} N (P ${P}; carried ${pull.before.linear.toFixed(3)} of ${asked.toFixed(3)} a step before)`);
  }
  assert.ok(Math.abs(yields[0] - yields[1]) <= 0.03 * Y, `apart ${yields}`);
});

gpuTest('pull threshold apart: the single fracture word cannot hold the pull in newtons beside a torque yield (it breaks at a size-dependent torque)', async (device) => {
  // Quasi-static: a pull threshold of 3 N in the fracture word breaks the small joint at 3 N × L, short of its yield
  const pull = 3;
  const single = (side: number): JointOptions => ({ yieldForce: Y / arm(side), breakForce: pull, breakOnPull: true });
  const apart: JointOptions = { yieldTorque: Y, breakForce: pull, breakOnPull: true };
  const firstOf = (j: Joint) => j.broken || j.bend > 1e-4;
  const small = await run(device, 0.2, single(0.2), ramp(0.3 * Y, 'torque'), 400, firstOf);
  assert.ok(small.broken && small.bend < 1e-4, `the 0.2 m joint broke without bending (bend ${small.bend})`);
  within(small.load.torque!, pull * arm(0.2), 0.03, 'the 0.2 m joint broke at');
  const big = await run(device, 1, single(1), ramp(0.3 * Y, 'torque'), 400, firstOf);
  assert.ok(!big.broken, 'the 1 m joint bent first');
  within(big.load.torque!, Y, 0.03, 'the 1 m joint bent at');
  const smallApart = await run(device, 0.2, apart, ramp(0.3 * Y, 'torque'), 400, firstOf);
  assert.ok(!smallApart.broken, 'apart, the 0.2 m joint bent first');
  within(smallApart.load.torque!, Y, 0.03, 'apart, the 0.2 m joint bent at');
  console.log(`single word, pull ${pull} N: the 0.2 m joint broke unbent at ${small.load.torque!.toFixed(4)} N·m (3 N × L = ${(pull * arm(0.2)).toFixed(2)}), the 1 m one bent at ${big.load.torque!.toFixed(4)}; apart, the 0.2 m one bent at ${smallApart.load.torque!.toFixed(4)} (Y ${Y})`);

  // A sudden jump: held below the yield, then 1,000 N·m for one step
  const jump = (s: number): Load => ({ torque: s < 40 ? 0.9 * Y : 1000 });
  const after = (j: Joint) => j.broken;
  const out: string[] = [];
  for (const side of [0.2, 1]) {
    const one = await run(device, side, { yieldForce: Y / arm(side), breakForce: P, breakOnPull: true }, jump, 41, after);
    // No bend limit here: a 1,000 N·m step spins the cube past any, which tears it as it should
    const two = await run(device, side, { yieldTorque: Y, breakForce: P, breakOnPull: true }, jump, 41, after);
    // run returns at the first broken read, or after the 41st step (the jump's)
    const singleBroke = one.broken && one.step === 40;
    assert.equal(singleBroke, side === 1, `${side} m, single word: broken in the jump's step ${one.broken} (step ${one.step})`);
    assert.ok(!two.broken && two.bend > 1e-3, `${side} m, apart: held and bent (${two.bend})`);
    out.push(`${side} m: single word ${singleBroke ? 'broke' : 'held'}, apart held, bent ${two.bend.toFixed(3)} rad`);
  }
  console.log(`a 1,000 N·m jump from 0.9 Y, pull ${P} N: ${out.join('; ')}`);
});

// ---- The CPU reference, seeded single steps ----

/** A solver seeded from `ref` with the reference's exact rules and Gauss-Seidel order (tests-gpu/hinge-servo.gpu.test.ts). */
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

/**
 * Reference scenes (gravity 10, -z), each with a fixed joint holding a yield (as a force: the torque over the arm),
 * a bend limit and a pull of its own. `arm`: a 10 kg 1 m arm welded level to a block, which bends at its yield
 * (20 N·m, under the weight's 50) and tears at 0.3 rad, its pull (200 N) never reached. `hang`: a 5.5 kg cube
 * hanging from a weld whose pull (50 N) is set once it has settled: it breaks on the pull, its yield never reached.
 */
const SCENES: Record<string, { build: () => Solver; arm: (ref: Solver, frame: number) => void }> = {
  arm: {
    build: () => {
      const ref = new Solver();
      const block = new Rigid(ref, [0.2, 0.2, 0.2], 0, 0.5, [0, 0, 5]);
      const rod = new Rigid(ref, [1, 0.2, 0.2], 250, 0.5, [0.6, 0, 5]);
      const j = new RefJoint(ref, block, rod, [0.1, 0, 0], [-0.5, 0, 0], Infinity, Infinity);
      Object.assign(j, { yield: 20 / j.torqueArm, breakBend: 0.3, fracturePull: 200 });
      return ref;
    },
    arm: () => {},
  },
  hang: {
    build: () => {
      const ref = new Solver();
      const top = new Rigid(ref, [0.2, 0.2, 0.2], 0, 0.5, [0, 0, 5]);
      const cube = new Rigid(ref, [0.2, 0.2, 0.2], 5.5 / 0.008, 0.5, [0, 0, 4.8]);
      const j = new RefJoint(ref, top, cube, [0, 0, -0.1], [0, 0, 0.1], Infinity, Infinity);
      Object.assign(j, { yield: 2 / j.torqueArm, breakBend: 0.5, fracturePull: 1e6 });
      return ref;
    },
    arm: (ref, frame) => {
      if (frame === 60) (ref.forces.find((f) => f instanceof RefJoint) as RefJoint).fracturePull = 50;
    },
  },
};

gpuTest('pull threshold apart: seeded single steps match the CPU reference, and break in the same step', async (device) => {
  for (const [name, scene] of Object.entries(SCENES)) {
    const ref = scene.build();
    const joint = ref.forces.find((f) => f instanceof RefJoint) as RefJoint;
    let worst = 0;
    let compared = 0;
    let brokeAt = -1;
    for (let frame = 0; frame < 150 && brokeAt < 0; frame++) {
      scene.arm(ref, frame);
      // Every step of the arm; the hang's every fifth while it settles, then each
      if (name === 'arm' || frame % 5 === 0 || frame >= 58) {
        const gpu = seeded(device, ref);
        assert.ok(gpu.pullThresholdCode, `${name}: pull code`);
        gpu.step();
        ref.step();
        const d = await poseDiff(gpu, ref);
        const j = await gpu.readJoints();
        const gpuBroken = j[ref.forces.indexOf(joint) * JOINT_FLOATS + J_PEN_LIN + 3] === 0;
        assert.equal(gpuBroken, joint.broken, `${name} frame ${frame}: broken ${gpuBroken} on the GPU, ${joint.broken} on the CPU`);
        assert.ok(d < 2e-5, `${name} frame ${frame}: pose diff ${d}`);
        worst = Math.max(worst, d);
        compared++;
        gpu.destroy();
      } else {
        ref.step();
      }
      if (joint.broken) brokeAt = frame;
    }
    assert.ok(brokeAt >= 0, `${name}: broke`);
    console.log(`${name}: ${compared} seeded steps, pose within ${worst.toExponential(2)}; broke in step ${brokeAt}, on the same step on the GPU; bend then ${joint.bend.toFixed(3)} rad`);
  }
});

gpuTest('pull threshold apart: a World described and loaded from JSON steps bit for bit as the World built by hand', async (device) => {
  const options = { device, dt: 1 / 60, iterations: 10 };
  const joints: Joint[] = [];
  const build = async () => {
    const world = await World.create({ ...options, maxBodies: 8, gravity: [0, 0, 0] });
    for (const [k, side] of [0.2, 1].entries()) {
      const size: Vec3 = [side, side, side];
      const base = world.addBox({ size, position: [0, 3 * k, 0], fixed: true })!;
      const cube = world.addBox({ size, position: [side, 3 * k, 0], density: 1 / side ** 3 })!;
      joints.push(world.addJoint(base, cube, { type: 'fixed', anchorA: [side, 0, 0], anchorB: [0, 0, 0], ...THRESHOLDS, ...(k ? { breakTorque: 40 } : {}) }));
    }
    return world;
  };
  const world = await build();
  try {
    const scene = await World.load(sceneSpecToJSON(world.describe({ name: 'pull' })), options);
    try {
      const cubes = (w: World) => [w.bodies[1], w.bodies[3]];
      const state = async (w: World, js: Joint[]) => {
        await w.read();
        return [...w.bodies.flatMap((b) => [...b.position, ...b.rotation]), ...js.flatMap((j) => [j.broken ? 1 : 0, j.bend])];
      };
      for (let s = 0; s < 180; s++) {
        for (const w of [world, scene.world]) {
          // The small cube turned past its yield until it tears on its bend; the big one pulled until it breaks
          const [small, big] = cubes(w);
          small.clearForces();
          big.clearForces();
          small.applyTorque([0, 0, 2.1 * Y]);
          if (s > 30) big.applyForce([(P * (s - 30)) / 60, 0, 0]);
        }
        scene.step();
        world.step();
      }
      const [a, h] = [await state(scene.world, scene.joints as Joint[]), await state(world, joints)];
      const mismatch = a.findIndex((x, i) => !Object.is(x, h[i]));
      assert.equal(mismatch, -1, `first difference at ${mismatch}: loaded ${a[mismatch]}, by hand ${h[mismatch]}`);
      assert.ok(joints.every((j) => j.broken), `both broke: ${joints.map((j) => j.broken)}`);
      assert.ok(joints[0].bend > B && joints[1].bend === 0, `on the bend, then on the pull: ${joints.map((j) => j.bend)}`);
      console.log(`World.load, pull apart: 180 steps bit for bit; the 0.2 m joint tore at a bend of ${joints[0].bend.toFixed(3)} rad, the 1 m one on its pull`);
    } finally {
      scene.world.destroy();
    }
  } finally {
    world.destroy();
  }
});

gpuTest('pull threshold apart: a snapshot restored into a World whose pulled joint is not placed yet compiles the variant, and the joint breaks at the pull', async (device) => {
  // Bounds, stated first: the World restored into was built as the saved one and never stepped, so its pulled joint
  // waits in the queue and no pull code is compiled (pullThresholdCode false). After the restore the variant is
  // compiled, and under the same pull growing 1 % a step from 0.5 P the restored World steps bit for bit as the
  // saved one did after its save, breaking in the same step, at an applied pull within 3 % of P (0.2 m cube, the rig
  // above). World.restore flushes the queue first, and placing the joint compiles the variant (appendJoints); the
  // restore's own enablePullThreshold line is a second guard (this passes without it, checked 2026-12-04).
  const side = 0.2;
  const build = async () => {
    const world = await World.create({ device, maxBodies: 4, gravity: [0, 0, 0] });
    const size: Vec3 = [side, side, side];
    const base = world.addBox({ size, position: [0, 0, 0], fixed: true })!;
    const I = moment(side);
    const cube = world.addBox({ size, position: [side, 0, 0], massProperties: { mass: 1, moments: [I, I, I] } })!;
    const joint = world.addJoint(base, cube, { type: 'fixed', anchorA: [side, 0, 0], anchorB: [0, 0, 0], ...THRESHOLDS });
    return { world, cube, joint };
  };
  const pullCode = (w: World) => (w as unknown as { solver: GpuSolver3D }).solver.pullThresholdCode;
  /** Steps under a pull growing 1 % a step from 0.5 P until the joint breaks: each step's pose and bend, the step and pull it broke at. */
  const pullUntilBroken = async (r: Awaited<ReturnType<typeof build>>) => {
    const trace: number[] = [];
    for (let s = 0; s < 200; s++) {
      const force = 0.5 * P * 1.01 ** s;
      r.cube.clearForces();
      r.cube.applyForce([force, 0, 0]);
      r.world.step();
      await r.world.read();
      trace.push(...r.cube.position, ...r.cube.rotation, r.joint.bend, r.joint.force.linear);
      if (r.joint.broken) return { trace, step: s, force };
    }
    return { trace, step: -1, force: Infinity };
  };
  const saved = await build();
  const restored = await build();
  try {
    for (let s = 0; s < 20; s++) {
      saved.cube.clearForces();
      saved.cube.applyForce([0.5 * P, 0, 0]);
      saved.world.step();
    }
    await saved.world.read();
    assert.equal(saved.joint.broken, false);
    const snapshot = await saved.world.save();
    const after = await pullUntilBroken(saved);
    assert.ok(after.step >= 0, 'the saved World broke');

    assert.equal(pullCode(restored.world), false, 'the joint waits in the queue: nothing compiled yet');
    await restored.world.restore(snapshot);
    assert.equal(pullCode(restored.world), true, 'the restore compiled the pull variant');
    const again = await pullUntilBroken(restored);
    assert.equal(again.step, after.step, `broke in step ${again.step} after the restore, ${after.step} after the save`);
    const mismatch = again.trace.findIndex((x, i) => !Object.is(x, after.trace[i]));
    assert.equal(mismatch, -1, `first difference at ${mismatch}: restored ${again.trace[mismatch]}, saved ${after.trace[mismatch]}`);
    within(again.force, P, 0.03, 'restored: the pull at the break');
    assert.ok(restored.joint.broken && restored.joint.bend === 0, 'broken on the pull, not the bend');
    console.log(`restore before the pulled joint was placed: the variant compiled at the restore; broke ${again.step + 1} steps on at a pull of ${again.force.toFixed(3)} N (P ${P}), bit for bit with the saved World`);
  } finally {
    saved.world.destroy();
    restored.world.destroy();
  }
});
