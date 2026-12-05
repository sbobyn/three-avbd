// Step-start lever arms on the GPU (STE-3762 slice 2, src/avbd3d/gpu/wgsl-step-start-arms.ts, GpuSolverOptions and
// WorldOptions `stepStartArms`; the reference's Solver.stepStartArms, tests/step-start-arms-ref.test.ts). Bounds fixed
// with the lead before the first run (2026-12-05):
//   1. seeded single step against the reference with Solver.stepStartArms on (the pattern of avbd3d-gpu's parity
//      test): a box and the L landing on an edge and on a corner at 5 m/s, 1/60 and 1/30, 10 iterations, reference
//      defaults; seeded on the step before contact, both take the landing step. Every pose within 1e-5 of the
//      reference's; the GPU without the option is further than 1e-5 from it (the comparison sees the change);
//   2. off, the modules are the default's byte for byte: stepStartArmsWGSL returns its input; the default solve and
//      particle modules hold evalContact's arm block once; with the option, undoing the one replacement gives the
//      default text back;
//   3. the same number of storage bindings in the solve and particle modules with and without; a World with the
//      option and particles steps on a device limited to 8 storage buffers a stage with no validation error;
//   4. a sphere and a capsule rolling on a fixed box step bit for bit with and without the option over 120 steps
//      (every body float): their contacts already take the step-start arms;
//   5. must not get worse with the option: avbd3d-gpu's seeded single step on its parity scenes against the reference
//      with Solver.stepStartArms on, and its stack and pyramid stand, with their own bounds; the cloth pile's page
//      start (8 sheets, 120 Hz, 10 s) with its four bounds. (The compounds page pour of 2,000, no body lost, is in
//      tests-gpu/compounds-page.gpu.test.ts.) The existing tests are unchanged.
//      Missed on the first run (2026-12-05, recorded by the lead's ruling): with `stepStartArms`, GPU-against-reference
//      contact force agreement in Static Friction at frame 300 misses the agreement bound on two symmetric normal rows
//      (1.04e-3 against 1e-3); poses stay within 1e-5 in all ten scenes; the default is at 0.57 there
//      (docs/FINDINGS.md 2026-12-05 "GPU `stepStartArms`").
// Logged, not bounded: the L falling over from 30° at 1/30 (the reference's (f2), scripts/arm-forms-probe.ts) with the
// option on and off, so the known reference miss has its GPU figure.

import assert from 'node:assert/strict';
import { create } from 'webgpu';
import { buildClothPile, closestPair, pileOverBox, START, worldOptions } from '../examples/cloth-pile-scene.ts';
import { B_ANGVEL, B_MOMENT, B_POS, B_ROT, B_SIZE, B_VEL, BODY_FLOATS } from '../src/avbd3d/gpu/layout.ts';
import { GpuSim3D } from '../src/avbd3d/gpu/sim.ts';
import { GpuSolver3D, REF_UP } from '../src/avbd3d/gpu/solver.ts';
import { particleSolveWGSL } from '../src/avbd3d/gpu/wgsl-particles.ts';
import { solveWGSL } from '../src/avbd3d/gpu/wgsl-solve.ts';
import { STEP_START_ARMS_REWRITE, stepStartArmsWGSL } from '../src/avbd3d/gpu/wgsl-step-start-arms.ts';
import { Rigid } from '../src/avbd3d/ref/body.ts';
import type { Compound } from '../src/avbd3d/ref/compound.ts';
import { Manifold } from '../src/avbd3d/ref/manifold.ts';
import { sceneByName } from '../src/avbd3d/ref/scenes.ts';
import { Solver } from '../src/avbd3d/ref/solver.ts';
import { loadReference3D, sceneByName3D, sceneData3D } from '../src/avbd3d/sim.ts';
import { type Quat, World } from '../src/lib/index.ts';
import { axisAngle, L_PARTS, qmul, refCompound, turn } from '../tests/helpers/compounds.ts';
import { gpuTest } from './device.ts';

const MU = 0.6;
type V = number[];

/** A GPU solver with the reference's exact rules (avbd3d-gpu's parity test), seeded from `ref`. */
function seeded(device: GPUDevice, ref: Solver, arms: boolean): GpuSolver3D {
  const gpu = new GpuSolver3D(device, ref, { spatialSort: false, ...(arms ? { stepStartArms: true } : {}) });
  gpu.params.matchNearest = false;
  gpu.params.faceBias = false;
  gpu.params.reuseContacts = false;
  gpu.params.startAtRest = false;
  gpu.params.massPenalty = false;
  gpu.seedFrom(ref);
  gpu.fixedColors = gpu.sequentialColors();
  return gpu;
}

/** The largest difference of any position or rotation float between the GPU's bodies and the reference's. */
function poseDiff(bodies: Float32Array, ref: Solver): number {
  let d = 0;
  ref.bodies.forEach((body, i) => {
    for (let k = 0; k < 3; k++) d = Math.max(d, Math.abs(bodies[i * BODY_FLOATS + k] - body.positionLin[k]));
    for (let k = 0; k < 4; k++) d = Math.max(d, Math.abs(bodies[i * BODY_FLOATS + 4 + k] - body.positionAng[k]));
  });
  return d;
}

type Shaped = Rigid & { shape?: { children: readonly { position: Iterable<number>; rotation: Iterable<number>; size?: Iterable<number> }[] } };
/** The body's corners at pose (p, q): the box's 8, or every child box's 8 (tests/step-start-arms-ref.test.ts). */
function corners(body: Shaped, p: V = [...body.positionLin], q: V = [...body.positionAng]): V[] {
  const boxes = body.shape ? body.shape.children.map((c) => ({ c: [...c.position], r: [...c.rotation], s: [...(c.size ?? [0, 0, 0])] })) : [{ c: [0, 0, 0], r: [0, 0, 0, 1], s: [...body.size] }];
  const out: V[] = [];
  for (const b of boxes) for (let k = 0; k < 8; k++) {
    const l = [(k & 1 ? 0.5 : -0.5) * b.s[0], (k & 2 ? 0.5 : -0.5) * b.s[1], (k & 4 ? 0.5 : -0.5) * b.s[2]];
    const w = turn(q, turn(b.r, l).map((x, a) => x + b.c[a]));
    out.push(w.map((x, a) => x + p[a]));
  }
  return out;
}
const lowest = (b: Shaped, p?: V, q?: V) => Math.min(...corners(b, p, q).map((c) => c[2]));

const POSES: Record<string, V> = { edge: axisAngle([0, 1, 0], Math.PI / 6), corner: qmul(axisAngle([1, 0, 0], (20 * Math.PI) / 180), axisAngle([0, 1, 0], Math.PI / 6)) };

/** The reference (Solver.stepStartArms on, defaults otherwise) one step before a box or the L lands at 5 m/s. */
function beforeLanding(shape: 'box' | 'L', pose: string, dt: number): Solver {
  const s = new Solver();
  s.dt = dt;
  s.stepStartArms = true;
  new Rigid(s, [10, 10, 1], 0, MU, [0, 0, -0.5]);
  const v = 5;
  let body: Shaped;
  if (shape === 'box') {
    body = new Rigid(s, [0.6, 0.2, 0.2], 500, MU, [0, 0, 1], [0, 0, -v]);
    body.positionAng.set(POSES[pose]);
  } else body = refCompound(s, L_PARTS, { density: 500, friction: MU, position: [0, 0, 1], rotation: POSES[pose], velocity: [0, 0, -v] });
  // v·dt/2 above the floor: no contact in step 1, made already deep in step 2 (the landing step)
  body.positionLin[2] += 0.5 * v * dt - lowest(body);
  s.step();
  return s;
}

gpuTest('stepStartArms: seeded landing step matches the reference with Solver.stepStartArms', async (device) => {
  const report: string[] = [];
  for (const shape of ['box', 'L'] as const) for (const pose of ['edge', 'corner']) for (const dt of [1 / 60, 1 / 30]) {
    const where = `${shape} ${pose} 1/${Math.round(1 / dt)}`;
    const diffs: number[] = [];
    for (const arms of [true, false]) {
      const ref = beforeLanding(shape, pose, dt);
      const gpu = seeded(device, ref, arms);
      try {
        gpu.step();
        ref.step();
        assert.ok(ref.forces.some((f) => f instanceof Manifold && f.contacts.length > 0), `${where}: the reference made no contact`);
        const [bodies, counters] = await Promise.all([gpu.readBodies(), gpu.readCounters()]);
        assert.equal(counters.overflow, 0, `${where}: overflow`);
        assert.ok(counters.contacts > 0, `${where}: the GPU made no contact`);
        diffs.push(poseDiff(bodies, ref));
      } finally {
        gpu.destroy();
      }
    }
    report.push(`${where}: pose diff from the reference with the option ${diffs[0].toExponential(2)}; the GPU without it ${diffs[1].toExponential(2)}`);
    assert.ok(diffs[0] < 1e-5, `${where}: pose diff ${diffs[0]}`);
    assert.ok(diffs[1] > 1e-5, `${where}: without the option only ${diffs[1]} from it`);
  }
  console.log(report.join('\n'));
});

gpuTest('stepStartArms off leaves the solve and particle modules byte for byte; on, it replaces the arm block once', async () => {
  const { from, to } = STEP_START_ARMS_REWRITE;
  for (const [name, code] of [['solve', solveWGSL], ['particle', particleSolveWGSL]] as const) {
    assert.equal(stepStartArmsWGSL(code, false), code, `${name}: off returns the input`);
    assert.equal(code.split(from).length, 2, `${name}: evalContact's arm block once`);
    const on = stepStartArmsWGSL(code, true);
    assert.notEqual(on, code);
    assert.equal(on.split(to).length, 2, `${name}: the replacement once`);
    assert.equal(on.split(to).join(from), code, `${name}: on differs from the default only in the arm block`);
    // Bound 3, the text: no binding added
    const storage = (s: string) => s.split('var<storage').length - 1;
    assert.equal(storage(on), storage(code), `${name}: storage bindings`);
  }
  assert.throws(() => stepStartArmsWGSL('fn main() {}', true), /not once/);
});

gpuTest('stepStartArms: a World with the option and particles steps on an 8-storage-buffer device with no validation error', async () => {
  const adapter = await create([]).requestAdapter();
  assert.ok(adapter);
  const device = await adapter.requestDevice({ requiredLimits: { maxStorageBuffersPerShaderStage: 8 } });
  const errors: string[] = [];
  device.onuncapturederror = (e) => errors.push(e.error.message);
  assert.equal(device.limits.maxStorageBuffersPerShaderStage, 8);
  const world = await World.create({ device, maxBodies: 8, maxParticles: 16, stepStartArms: true });
  try {
    world.addBox({ size: [10, 1, 10], position: [0, -0.5, 0], fixed: true });
    world.addBox({ size: [0.6, 0.2, 0.2], position: [0, 0.5, 0], rotation: axisAngle([0, 0, 1], 0.5) as Quat, velocity: [0, -3, 0] });
    world.addParticles({ positions: [1, 0.3, 0, 1.1, 0.3, 0, 1.2, 0.3, 0], radius: 0.05 });
    for (let s = 0; s < 30; s++) world.step();
    await world.read();
    await device.queue.onSubmittedWorkDone();
    assert.equal(world.error, null);
    assert.deepEqual(errors, []);
  } finally {
    world.destroy();
    device.destroy();
  }
});

gpuTest('stepStartArms: a rolling sphere and capsule step bit for bit as without the option', async (device) => {
  const run = async (arms: boolean) => {
    const world = await World.create({ device, maxBodies: 8, ...(arms ? { stepStartArms: true } : {}) });
    try {
      world.addBox({ size: [20, 1, 20], position: [0, -0.5, 0], fixed: true });
      world.addSphere({ radius: 0.3, position: [-3, 0.2995, -2], velocity: [2, 0, 0], angularVelocity: [0, 0, -1], friction: 0.5 });
      // Lying along z (its local y turned onto z), rolling along x
      world.addCapsule({ radius: 0.2, halfLength: 0.4, position: [-3, 0.1995, 2], rotation: axisAngle([1, 0, 0], Math.PI / 2) as Quat, velocity: [2, 0, 0], friction: 0.5 });
      for (let s = 0; s < 120; s++) world.step();
      await world.read();
      return await world.solver.readBodies();
    } finally {
      world.destroy();
    }
  };
  const [on, off] = [await run(true), await run(false)];
  const differ = on.filter((x, i) => !Object.is(x, off[i])).length;
  console.log(`rolling sphere and capsule, 120 steps: ${differ} of ${on.length} body floats differ`);
  assert.equal(differ, 0);
});

// Bound 5: avbd3d-gpu.gpu.test.ts's seeded single step, its scenes and bounds, with the option on both sides
const PARITY_SCENES = ['Ground', 'Dynamic Friction', 'Static Friction', 'Rope', 'Heavy Rope', 'Spring', 'Spring Ratio', 'Stack', 'Stack Ratio', 'Breakable'];
const dist = (x: ArrayLike<number>, y: ArrayLike<number>) => Math.hypot(x[0] - y[0], x[1] - y[1], x[2] - y[2]);

gpuTest('stepStartArms: seeded single step matches the reference with Solver.stepStartArms on the parity scenes (avbd3d-gpu\'s bounds)', async (device) => {
  let tieFrames = 0;
  let worst = 0;
  let loggedRatio = 0;
  for (const scene of PARITY_SCENES) {
    const ref = new Solver();
    ref.stepStartArms = true;
    sceneByName(scene).build(ref);
    let frame = 0;
    for (const at of [60, 120, 300]) {
      while (frame < at) {
        ref.step();
        frame++;
      }
      const gpu = seeded(device, ref, true);
      gpu.step();
      ref.step();
      frame++;
      const where = `${scene} frame ${at}`;
      const [bodies, counters, contacts] = await Promise.all([gpu.readBodies(), gpu.readCounters(), gpu.readContactList()]);
      assert.equal(counters.overflow, 0, `${where}: overflow`);
      let keysMatch = true;
      let expected = 0;
      for (const m of ref.forces) {
        if (!(m instanceof Manifold) || (m.bodyA!.mass <= 0 && m.bodyB.mass <= 0)) continue;
        const a = ref.bodies.indexOf(m.bodyA!);
        const b = ref.bodies.indexOf(m.bodyB);
        for (const c of m.contacts) {
          expected++;
          const g = contacts.find((k) => k.a === a && k.b === b && dist(k.rA, c.rA) < 1e-4 && dist(k.rB, c.rB) < 1e-4);
          assert.ok(g, `${where}: contact ${a}-${b} at ${[...c.rA]} not found on the GPU`);
          if (g.feature !== c.feature >>> 0) keysMatch = false;
          else {
            const scale = Math.max(1, Math.abs(c.lambda[0]));
            // 2026-12-05: not asserted by the lead's ruling: recorded miss, 1.041 of the bound on the first run (logged below)
            if (scene === 'Static Friction' && at === 300) {
              for (let r = 0; r < 3; r++) loggedRatio = Math.max(loggedRatio, Math.abs(g.lam[r] - c.lambda[r]) / (1e-3 * scale));
              continue;
            }
            for (let r = 0; r < 3; r++) assert.ok(Math.abs(g.lam[r] - c.lambda[r]) < 1e-3 * scale, `${where}: contact ${a}-${b} lambda ${g.lam} vs ${[...c.lambda]}`);
          }
        }
      }
      assert.equal(contacts.length, expected, `${where}: contact count`);
      if (!keysMatch) tieFrames++;
      else {
        const d = poseDiff(bodies, ref);
        worst = Math.max(worst, d);
        assert.ok(d < 1e-5, `${where}: pose diff ${d}`);
      }
      gpu.destroy();
    }
  }
  console.log(`parity scenes with stepStartArms: worst pose diff ${worst.toExponential(2)}, ${tieFrames} frames with feature ties`);
  console.log(`Static Friction frame 300 with stepStartArms (λ not asserted, the recorded miss): worst λ ratio to the bound ${loggedRatio.toFixed(3)}`);
  assert.ok(tieFrames <= 2, `${tieFrames} frames with feature ties`);
});

/** createGpuSim3D's construction (src/avbd3d/gpu/sim.ts) with the option. */
function simWithArms(device: GPUDevice, name: string): GpuSim3D {
  const scene = sceneByName3D(name);
  const data = sceneData3D(name);
  const ref = loadReference3D(data);
  const capacity = ref.bodies.length + 4096;
  const solver = new GpuSolver3D(device, ref, { bodyCapacity: capacity, capacity: scene.capacity?.(scene.options ?? {}), stepStartArms: true });
  Object.assign(solver.params, { up: REF_UP });
  return new GpuSim3D(solver, undefined, data.spec, scene.capacity !== undefined);
}
const speed = (b: Float32Array, i: number) => Math.hypot(b[i * BODY_FLOATS + 32], b[i * BODY_FLOATS + 33], b[i * BODY_FLOATS + 34]);

gpuTest('stepStartArms: stack and pyramid stand (avbd3d-gpu\'s bounds)', async (device) => {
  const stack = simWithArms(device, 'Stack');
  for (let i = 0; i < 300; i++) stack.step();
  await stack.sync();
  const b = await stack.solver.readBodies();
  for (let i = 1; i < stack.bodyCount; i++) {
    const p = stack.position(stack.solver.gpuIndex(i));
    assert.ok(Math.abs(p[2] - i) < 0.02 * i, `box ${i} z ${p[2]}`);
    assert.ok(Math.hypot(p[0], p[1]) < 1e-3, `box ${i} drifted`);
    const v = speed(b, stack.solver.gpuIndex(i));
    assert.ok(v < 0.1, `box ${i} speed ${v}`);
  }
  stack.destroy();
  const pyr = simWithArms(device, 'Pyramid');
  for (let i = 0; i < 300; i++) pyr.step();
  await pyr.sync();
  const top = pyr.position(pyr.solver.gpuIndex(pyr.bodyCount - 1));
  console.log(`stepStartArms: pyramid top z ${top[2].toFixed(4)} after 300 frames (the default's bound: 7.523 ± 0.05)`);
  assert.ok(Math.abs(top[2] - 7.523) < 0.05, `top z ${top[2]} (reference 7.523)`);
  const pb = await pyr.solver.readBodies();
  for (let i = 0; i < pyr.bodyCount; i++) assert.ok(speed(pb, i) < 0.1, `brick ${i} speed ${speed(pb, i)}`);
  assert.equal(pyr.stats().clashes, 0);
  pyr.destroy();
});

gpuTest('stepStartArms: the cloth pile\'s 8 sheets settle with no pair closer than a radius, stacked to height (cloth-pile\'s bounds)', async (device) => {
  const world = await World.create({ device, ...worldOptions(START), stepStartArms: true });
  try {
    const pile = buildClothPile(world, START);
    const r = pile.radius;
    let settled = Infinity;
    let finite = true;
    for (let s = 1; s <= 10; s++) {
      for (let k = Math.round(1 / world.dt); k > 0; k--) world.step();
      await world.read();
      const c = closestPair(pile.sheets, 2 * r, r);
      finite &&= c.finite;
      if (s >= 8) settled = Math.min(settled, c.min);
    }
    const counters = await world.solver.readCounters();
    if (world.error) throw world.error;
    const ratios = pileOverBox(pile).ratios.sort((a, b) => a - b);
    const median = ratios[ratios.length >> 1];
    console.log(`stepStartArms: cloth pile ${START} sheets: closest pair 8–10 s ${(1e3 * settled).toFixed(1)} mm (r ${(1e3 * r).toFixed(1)}), ${ratios.length} columns, height median ${median.toFixed(2)}, ${counters.contacts} contacts`);
    assert.ok(finite, 'every particle finite');
    assert.equal(counters.overflow, 0, 'no contact overflow');
    assert.ok(settled >= r, `closest pair ${settled} ≥ r ${r}`);
    assert.ok(ratios.length > 0 && median >= 0.8 && median <= 1.2, `height median ${median}`);
  } finally {
    world.destroy();
  }
});

gpuTest('stepStartArms: the L falling over from 30° at 1/30 on the GPU, on and off (logged, not bounded)', async (device) => {
  const G = 10;
  for (const arms of [false, true]) {
    const ref = new Solver();
    ref.dt = 1 / 30;
    ref.gravity = -G;
    new Rigid(ref, [40, 40, 1], 0, MU, [0, 0, -0.5]);
    const L: Compound = refCompound(ref, L_PARTS, { density: 500, friction: MU, position: [0, 0, 1], rotation: axisAngle([0, 1, 0], Math.PI / 6) });
    L.positionLin[2] += -0.0005 - lowest(L as unknown as Shaped);
    const gpu = new GpuSolver3D(device, ref, arms ? { stepStartArms: true } : {});
    try {
      const i = gpu.refToGpu[1];
      const energy = (b: Float32Array) => {
        const o = i * BODY_FLOATS, m = b[o + B_SIZE + 3];
        const q = [...b.subarray(o + B_ROT, o + B_ROT + 4)], v = [...b.subarray(o + B_VEL, o + B_VEL + 3)], w = [...b.subarray(o + B_ANGVEL, o + B_ANGVEL + 3)];
        const local = turn([-q[0], -q[1], -q[2], q[3]], w);
        return 0.5 * m * (v[0] ** 2 + v[1] ** 2 + v[2] ** 2) + 0.5 * local.reduce((a, x, k) => a + b[o + B_MOMENT + k] * x * x, 0) + m * G * b[o + B_POS + 2];
      };
      const e0 = energy(await gpu.readBodies());
      let rise = 0, deepest = 0, lateSpeed = 0, lateOmega = 0;
      for (let k = 1; k <= 600; k++) {
        gpu.step();
        const b = await gpu.readBodies();
        const o = i * BODY_FLOATS;
        rise = Math.max(rise, energy(b) - e0);
        deepest = Math.min(deepest, lowest(L as unknown as Shaped, [...b.subarray(o + B_POS, o + B_POS + 3)], [...b.subarray(o + B_ROT, o + B_ROT + 4)]));
        if (k > 540) {
          lateSpeed = Math.max(lateSpeed, Math.hypot(b[o + B_VEL], b[o + B_VEL + 1], b[o + B_VEL + 2]));
          lateOmega = Math.max(lateOmega, Math.hypot(b[o + B_ANGVEL], b[o + B_ANGVEL + 1], b[o + B_ANGVEL + 2]));
        }
      }
      console.log(`(f2) on the GPU (its defaults), the L from 30° at 1/30, 10 iterations, stepStartArms ${arms ? 'on' : 'off'}: deepest point ${deepest.toFixed(4)} m, energy rise ${rise.toExponential(2)} J, late speed ${lateSpeed.toFixed(4)} m/s, late |ω| ${lateOmega.toFixed(4)} rad/s`);
      assert.ok([deepest, rise, lateSpeed, lateOmega].every(Number.isFinite));
    } finally {
      gpu.destroy();
    }
  }
});
