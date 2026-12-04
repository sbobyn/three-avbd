// Island sleeping on the GPU (docs/SLEEPING_AND_DISPATCH_DESIGN.md §4, §6 and §7 S3, STE-3332),
// opt-in (GpuSolverOptions.sleep), against the CPU reference's rule (src/avbd3d/ref/sleep.ts,
// defaultSleep()). Bounds are stated in each case before it was measured; the measured values are
// in docs/FINDINGS.md (2026-12-03, "GPU sleeping").
//
// The GPU's sums run in f32 and in a colour order of its own, so its trajectories leave the
// reference's within steps: agreement is "the same islands fall asleep, within a step tolerance".
// What the GPU must hold exactly: a sleeping body does not move (bit-identical pose, zero
// velocity) and its contacts and joints take no solver work; a woken island resumes from its
// frozen state the same way however long it slept.

import assert from 'node:assert/strict';
import { MANIFOLD_WORDS, B_POS, B_ROT, B_SIZE, B_VEL, B_ANGVEL, BODY_FLOATS, BODY_DISABLED } from '../src/avbd3d/gpu/layout.ts';
import { JOINT_PARKED, S_SLEEPING } from '../src/avbd3d/gpu/sleeping.ts';
import { GpuSolver3D, type GpuSleep3D, type GpuSolverOptions } from '../src/avbd3d/gpu/solver.ts';
import { Particle, Rigid } from '../src/avbd3d/ref/body.ts';
import { Capsule } from '../src/avbd3d/ref/capsule.ts';
import { DistanceConstraint, Joint } from '../src/avbd3d/ref/forces.ts';
import { Hinge } from '../src/avbd3d/ref/hinge.ts';
import { SwingTwist } from '../src/avbd3d/ref/swing-twist.ts';
import { defaultSleep, type SleepParams } from '../src/avbd3d/ref/sleep.ts';
import { Solver } from '../src/avbd3d/ref/solver.ts';
import { sceneByName } from '../src/avbd3d/ref/scenes.ts';
import { chainOnSlabs, column, ground, pile, sleepScenes, wall } from '../tests/helpers/sleep-scenes.ts';
import { gpuTest } from './device.ts';

type Build = (s: Solver) => void;

async function readBuffer(device: GPUDevice, buffer: GPUBuffer, size: number): Promise<ArrayBuffer> {
  const staging = device.createBuffer({ size, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
  const encoder = device.createCommandEncoder();
  encoder.copyBufferToBuffer(buffer, 0, staging, 0, size);
  device.queue.submit([encoder.finish()]);
  await staging.mapAsync(GPUMapMode.READ);
  const out = staging.getMappedRange().slice(0);
  staging.destroy();
  return out;
}

/** A GPU solver of `build`'s scene (in the reference's body order), sleeping with defaultSleep() unless `sleep` is false. */
function make(device: GPUDevice, build: Build, extra: GpuSolverOptions = {}, sleep = true): { ref: Solver; gpu: GpuSolver3D } {
  const ref = new Solver();
  build(ref);
  const gpu = new GpuSolver3D(device, ref, { spatialSort: false, ...(sleep ? { sleep: defaultSleep() } : {}), ...extra });
  return { ref, gpu };
}

/** Step until every dynamic body sleeps (read back each step); the step, or -1 after `max`. */
async function settle(gpu: GpuSolver3D, max = 1800): Promise<number> {
  for (let i = 1; i <= max; i++) {
    gpu.step();
    const r = await gpu.readSleep();
    if (r.awake === 0 && r.sleeping > 0) return i;
  }
  return -1;
}

const dynamicSlots = (ref: Solver, gpu: GpuSolver3D): number[] => ref.bodies.flatMap((b, i) => (b.mass > 0 ? [gpu.gpuIndex(i)] : []));
/** Pose and velocity words of body slots `slots`, as bits. */
async function poseBits(gpu: GpuSolver3D, slots: number[]): Promise<number[]> {
  const f = await gpu.readBodies();
  const u = new Uint32Array(f.buffer);
  return slots.flatMap((i) => [B_POS, B_ROT, B_VEL, B_ANGVEL].flatMap((o) => [...u.subarray(i * BODY_FLOATS + o, i * BODY_FLOATS + o + (o === B_ROT ? 4 : 3))]));
}
const asleep = (r: GpuSleep3D, i: number): boolean => ((r.states![i] ?? 0) & S_SLEEPING) !== 0;

/** The agreement case below under the rule `sleep` (the reference and the GPU both). */
async function agreement(device: GPUDevice, sleep: SleepParams, label: string): Promise<void> {
  for (const [name, build] of sleepScenes) {
    // Reference: the step each dynamic body fell asleep
    const ref = new Solver();
    ref.sleep = sleep;
    build(ref);
    const dyn = ref.bodies.map((b, i) => [b, i] as const).filter(([b]) => b.mass > 0);
    const refFell = new Map<number, number>();
    for (let i = 1; i <= 2400 && refFell.size < dyn.length; i++) {
      ref.step();
      for (const [b, k] of dyn) if (b.sleeping && !refFell.has(k)) refFell.set(k, i);
    }
    assert.equal(refFell.size, dyn.length, `${name}: the reference sleeps`);

    const { gpu } = make(device, build, { sleep });
    const fell = new Map<number, number>();
    for (let i = 1; i <= 2400 && fell.size < dyn.length; i++) {
      gpu.step();
      const r = await gpu.readSleep({ states: true });
      for (const [, k] of dyn) if (asleep(r, gpu.gpuIndex(k)) && !fell.has(k)) fell.set(k, i);
    }
    assert.equal(fell.size, dyn.length, `${name}: every body sleeps on the GPU (${fell.size} of ${dyn.length})`);
    console.log(`${label}, ${name}: GPU ${[...new Set(fell.values())].sort((a, b) => a - b)}, reference ${[...new Set(refFell.values())].sort((a, b) => a - b)}`);
    // Each of the reference's islands (as it fell asleep) falls asleep whole on the GPU, within the tolerance
    for (const [b, k] of dyn) {
      const members = ref.sleepState!.islandOf(b)!.members.map((m) => ref.bodies.indexOf(m));
      assert.ok(members.every((j) => fell.get(j) === fell.get(k)), `${name}: body ${k}'s island fell asleep whole`);
      const at = fell.get(k)!;
      const was = refFell.get(k)!;
      // Missed on the chain on slabs (GPU 62, reference 978): the reference's slabs sink 5-17 cm into
      // each other and recover slowly, which the depth rule holds awake (S2b); the GPU's sink under
      // 4 cm and creep under 1 mm/s, so they are still and shallow early (FINDINGS 2026-12-03)
      if (name === 'chain on slabs') assert.ok(at < was, `${name}: body ${k} asleep at step ${at} (reference ${was})`);
      else assert.ok(Math.abs(at - was) <= Math.max(60, 0.25 * was), `${name}: body ${k} asleep at step ${at} (reference ${was})`);
    }
    gpu.destroy();
  }
}

gpuTest('sleeping: the same islands as the reference fall asleep, within 25% or 60 steps of its step', (device) => agreement(device, defaultSleep(), 'defaultSleep'));

// 2026-12-04, "defaultSleep adopts spinners: 0.5, lead decision": the case above ran the rule before it
// (no spinners); kept here as it was
gpuTest('sleeping: the same islands as the reference fall asleep, within 25% or 60 steps of its step (no spinners)', (device) =>
  agreement(device, { ...defaultSleep(), spinners: undefined }, 'no spinners'),
);

gpuTest('sleeping: asleep, poses are bit-identical, velocities zero, and contacts and joints take no solver work', async (device) => {
  // A lone box kept awake (setAllowSleep) so the steps are encoded, not skipped as quiescent
  const build: Build = (s) => {
    chainOnSlabs(s);
    new Rigid(s, [1, 1, 1], 1, 0.5, [20, 0, 1]);
  };
  const { ref, gpu } = make(device, build);
  const lone = gpu.gpuIndex(ref.bodies.length - 1);
  gpu.setAllowSleep([lone], false);
  const slots = dynamicSlots(ref, gpu).filter((i) => i !== lone);
  let at = -1;
  for (let i = 1; i <= 2400 && at < 0; i++) {
    gpu.step();
    const r = await gpu.readSleep({ states: true });
    if (slots.every((k) => asleep(r, k))) at = i;
  }
  assert.ok(at > 0, 'the slabs and chain sleep');
  const before = await poseBits(gpu, slots);
  const words = await gpu.readBodies();
  for (const k of slots) for (const o of [B_VEL, B_ANGVEL]) for (let c = 0; c < 3; c++) assert.equal(words[k * BODY_FLOATS + o + c], 0, `slot ${k}: velocity zeroed`);
  for (let i = 0; i < 120; i++) {
    gpu.step();
    if (i % 30 !== 29) continue;
    assert.deepEqual(await poseBits(gpu, slots), before, `step ${i}: a sleeping pose changed`);
    const r = await gpu.readSleep();
    assert.deepEqual([r.awake, r.woke, r.fellAsleep], [1, 0, 0]);
    // Only the lone box's ground contact is a manifold: sleeping pairs are not made
    const counters = await gpu.readCounters();
    const b = gpu.buffers(); // (its contact halves are the last submitted step's)
    assert.equal(counters.manifolds, 1, 'manifolds while asleep');
    const words = new Uint32Array(await readBuffer(device, b.manifolds.written, MANIFOLD_WORDS * 4));
    assert.ok([words[0], words[1]].includes(lone), 'the one manifold is the awake box\'s');
    // Every chain joint is parked: warmStartJoints, dual and the primal's rows skip it
    const info = new Int32Array(await readBuffer(device, b.jointInfo, gpu.jointCount * 16));
    for (let j = 0; j < gpu.jointCount; j++) assert.ok((info[4 * j] & JOINT_PARKED) !== 0, `joint ${j} parked`);
  }
  assert.equal(gpu.skippedSteps, 0);
  gpu.destroy();
});

gpuTest('sleeping: fully asleep and unchanged, steps are not encoded until the host changes anything', async (device) => {
  const { gpu } = make(device, (s) => sceneByName('Stack').build(s));
  assert.ok((await settle(gpu)) > 0);
  const before = await gpu.readBodies();
  for (let i = 0; i < 100; i++) gpu.step();
  assert.equal(gpu.skippedSteps, 100);
  assert.deepEqual(await gpu.readBodies(), before);
  gpu.wake([1]);
  gpu.step();
  assert.equal(gpu.skippedSteps, 100, 'a wake is encoded');
  assert.equal((await gpu.readSleep()).woke, 10);
  gpu.destroy();
});

gpuTest('warm wake: a woken island resumes to the bit the same however long it slept, and wake(one) equals wakeAll()', async (device) => {
  for (const [name, build] of [['Stack', (s: Solver) => sceneByName('Stack').build(s)], ['chain on slabs', chainOnSlabs]] as const) {
    const run = async (asleepFor: number, all: boolean): Promise<number[][]> => {
      const { ref, gpu } = make(device, build);
      const at = await settle(gpu);
      assert.ok(at > 0, `${name}: asleep`);
      for (let i = 0; i < asleepFor; i++) gpu.step();
      const slots = dynamicSlots(ref, gpu);
      if (all) gpu.wakeAll();
      else gpu.wake([slots[slots.length - 1]]);
      const out: number[][] = [];
      for (let i = 0; i < 60; i++) {
        gpu.step();
        out.push(await poseBits(gpu, slots));
      }
      gpu.destroy();
      return out;
    };
    const a = await run(1, false);
    const b = await run(80, false);
    const c = await run(1, true);
    for (let i = 0; i < a.length; i++) {
      assert.deepEqual(b[i], a[i], `${name}: step ${i + 1} after the wake, asleep 80 steps vs 1`);
      assert.deepEqual(c[i], a[i], `${name}: step ${i + 1} after the wake, wakeAll() vs wake()`);
    }
  }
});

gpuTest('determinism: two runs sleep and wake on the same steps with the same poses', async (device) => {
  const run = async (): Promise<{ steps: number[]; bits: number[] }> => {
    const { ref, gpu } = make(device, (s) => {
      ground(s);
      column(s, 4, -3);
      column(s, 3, 3);
    });
    const steps: number[] = [];
    let last = -1;
    for (let i = 1; i <= 900; i++) {
      if (i === 600) gpu.wake([gpu.gpuIndex(1)]);
      gpu.step();
      const r = await gpu.readSleep();
      if (r.fellAsleep > 0 || r.woke > 0) steps.push(i * 100 + r.fellAsleep * 10 + r.woke);
      last = r.sleeping;
    }
    assert.ok(last === 7, 'all asleep at the end');
    const bits = await poseBits(gpu, dynamicSlots(ref, gpu));
    gpu.destroy();
    return { steps, bits };
  };
  const a = await run();
  const b = await run();
  assert.ok(a.steps.length >= 3, `fell, woke and fell again: ${a.steps}`);
  assert.deepEqual(b, a);
});

// --- Wake triggers (each of the reference's, tests/sleeping.test.ts) -----------------------------

/** A ground and a settled column of `n` unit boxes (slots 1..n), asleep, plus `extra` built after it. */
async function asleepColumn(device: GPUDevice, n = 3, extra?: Build): Promise<{ ref: Solver; gpu: GpuSolver3D; stack: number[] }> {
  const { ref, gpu } = make(device, (s) => {
    ground(s);
    column(s, n);
    extra?.(s);
  });
  assert.ok((await settle(gpu)) > 0, 'the column sleeps');
  return { ref, gpu, stack: Array.from({ length: n }, (_, i) => i + 1) };
}

gpuTest('wake: contact from an awake body wakes the whole island the step after it is found; until then it is held', async (device) => {
  const { gpu, stack } = await asleepColumn(device, 5);
  const frozen = await poseBits(gpu, stack);
  gpu.addBody(new Rigid(new Solver(), [0.5, 0.5, 0.5], 1, 0.5, [0, 0, 7], [0, 0, -3]));
  let woke = -1;
  for (let i = 1; i <= 120 && woke < 0; i++) {
    gpu.step();
    const r = await gpu.readSleep();
    if (r.woke > 0) woke = i;
    else assert.deepEqual(await poseBits(gpu, stack), frozen, `step ${i}: held as fixed until woken`);
  }
  const r = await gpu.readSleep();
  assert.ok(woke > 0, 'the ball reached the stack');
  assert.equal(r.woke, 5);
  // Ball at 7 - 3t - g t²/2 with its bottom reaching the top at 5.5 + margin: about step 26 (stated: 15-40)
  assert.ok(woke >= 15 && woke <= 40, `woke at step ${woke}`);
  gpu.destroy();
});

gpuTest('wake: a moving fixed body (by pose or by velocity) wakes the island it reaches; a resting one does not', async (device) => {
  for (const by of ['pose', 'velocity'] as const) {
    const { ref, gpu, stack } = await asleepColumn(device, 3, (s) => new Rigid(s, [1, 1, 1], 0, 0.5, [-3, 0, 2]));
    const pusher = 4;
    for (let i = 0; i < 60; i++) gpu.step();
    let r = await gpu.readSleep({ states: true });
    assert.ok(stack.every((k) => asleep(r, k)), `${by}: a resting fixed body near the island leaves it asleep`);
    const body = ref.bodies[pusher];
    if (by === 'velocity') {
      body.velocityLin.set([1.2, 0, 0]);
      gpu.patchBody(pusher, new Set(['velocity']), body);
    }
    let woke = -1;
    for (let i = 1; i <= 200 && woke < 0; i++) {
      if (by === 'pose') {
        body.positionLin[0] += 0.02;
        gpu.patchBody(pusher, new Set(['position']), body);
      }
      gpu.step();
      r = await gpu.readSleep();
      if (r.woke > 0) woke = i;
    }
    // Faces touch at x = -1 (step 100); the probe tests bounding spheres grown by the margin and the
    // step's motion, so it wakes when they overlap (x > -1.74, step 63), never after the touch
    assert.ok(woke >= 60 && woke <= 101, `${by}: woke at ${woke}`);
    assert.equal(r.woke, 3);
    gpu.destroy();
  }
});

gpuTest('wake: writes to a sleeping body (velocity, pose, mass, allowSleep) and wake() wake its island in that step', async (device) => {
  const writes: [string, (gpu: GpuSolver3D, b: Rigid, k: number) => void][] = [
    ['velocity', (gpu, b, k) => (b.velocityLin.set([0.2, 0, 0]), gpu.patchBody(k, new Set(['velocity']), b))],
    ['angular velocity', (gpu, b, k) => (b.velocityAng.set([0, 0, 0.2]), gpu.patchBody(k, new Set(['angularVelocity']), b))],
    ['pose', (gpu, b, k) => ((b.positionLin[0] += 0.001), gpu.patchBody(k, new Set(['position']), b))],
    ['rotation', (gpu, b, k) => (b.positionAng.set([0, 0, Math.sin(0.01), Math.cos(0.01)]), gpu.patchBody(k, new Set(['rotation']), b))],
    ['mass', (gpu, b, k) => ((b.mass *= 2), gpu.patchBody(k, new Set(), b, true))],
    ['allowSleep', (gpu, _b, k) => gpu.setAllowSleep([k], false)],
    ['wake()', (gpu, _b, k) => gpu.wake([k])],
  ];
  for (const [what, write] of writes) {
    const { ref, gpu, stack } = await asleepColumn(device);
    const before = await gpu.readBodies();
    write(gpu, ref.bodies[3], 3);
    gpu.step();
    const r = await gpu.readSleep({ states: true });
    assert.equal(r.woke, 3, `${what}: the whole island woke`);
    assert.ok(stack.every((k) => !asleep(r, k)), what);
    // Solved in the same step: the body has its mass back and moved (or, for wake(), took a step)
    const after = await gpu.readBodies();
    assert.ok(after[3 * BODY_FLOATS + B_SIZE + 3] > 0, `${what}: mass restored`);
    if (what === 'mass') assert.equal(after[3 * BODY_FLOATS + B_SIZE + 3], Math.fround(ref.bodies[3].mass), 'the written mass, not the one it slept with');
    else assert.equal(after[3 * BODY_FLOATS + B_SIZE + 3], before[3 * BODY_FLOATS + B_SIZE + 3] || Math.fround(ref.bodies[3].mass));
    gpu.destroy();
  }
});

gpuTest('wake: a joint made to an awake body, or a solver parameter change, wakes the island in that step', async (device) => {
  {
    const { gpu } = await asleepColumn(device);
    const swing = gpu.addBody(new Rigid(new Solver(), [0.5, 0.5, 0.5], 1, 0.5, [2, 0, 3.5]));
    gpu.appendJoint(3, swing, [1, 0, 0], [-1, 0, 0], Infinity, Infinity);
    gpu.step();
    assert.equal((await gpu.readSleep()).woke, 3, 'joint');
    gpu.destroy();
  }
  for (const [what, change] of [
    ['gravity', (g: GpuSolver3D) => (g.params.gravity = -9)],
    ['iterations', (g: GpuSolver3D) => (g.params.iterations = 9)],
    ['dt', (g: GpuSolver3D) => (g.params.dt = 1 / 120)],
  ] as const) {
    const { gpu } = make(device, (s) => {
      ground(s);
      column(s, 2, -3);
      column(s, 2, 3);
    });
    assert.ok((await settle(gpu)) > 0);
    change(gpu);
    gpu.step();
    assert.equal((await gpu.readSleep()).woke, 4, `${what}: every island woke`);
    gpu.destroy();
  }
});

gpuTest('wake: removing a sleeping column\'s fixed support wakes it and it falls', async (device) => {
  const { gpu } = make(device, (s) => {
    ground(s);
    new Rigid(s, [1, 1, 1], 0, 0.5, [0, 0, 4]); // fixed, in mid-air
    column(s, 4, 0, 0, 5);
  });
  assert.ok((await settle(gpu)) > 0);
  const z0 = (await gpu.readBodies())[2 * BODY_FLOATS + 2];
  for (let i = 0; i < 30; i++) gpu.step();
  gpu.setLifecycle(1, BODY_DISABLED);
  gpu.step();
  assert.equal((await gpu.readSleep()).woke, 4, 'woke in the step after the removal');
  for (let i = 0; i < 60; i++) gpu.step();
  const z = (await gpu.readBodies())[2 * BODY_FLOATS + 2];
  assert.ok(z < z0 - 2, `fell: z ${z}`);
  gpu.destroy();
});

gpuTest('wake: removing or switching off a joint under a sleeping island wakes it and it falls; asleep its warm start is untouched', async (device) => {
  for (const [what, cut] of [
    ['releaseJoints', (g: GpuSolver3D) => g.releaseJoints([0])],
    ['disableConstraint', (g: GpuSolver3D) => g.disableConstraint(0)],
  ] as const) {
    // A plank hung from the world by a hard joint at its centre, two boxes resting on it
    const { gpu } = make(device, (s) => {
      ground(s);
      const plank = new Rigid(s, [3, 1, 0.5], 1, 0.5, [0, 0, 6]);
      new Joint(s, null, plank, [0, 0, 6], [0, 0, 0], Infinity, Infinity, 1e6);
      new Rigid(s, [1, 1, 1], 1, 0.5, [-1, 0, 6.75]);
      new Rigid(s, [1, 1, 1], 1, 0.5, [1, 0, 6.75]);
    });
    assert.ok((await settle(gpu)) > 0, what);
    const warm = await gpu.readJoints();
    gpu.setAllowSleep([0], true); // a host change, so the steps below are encoded
    for (let i = 0; i < 30; i++) gpu.step();
    assert.equal(gpu.skippedSteps, 0);
    assert.deepEqual(await gpu.readJoints(), warm, `${what}: the parked joint kept its warm start`);
    cut(gpu);
    gpu.step();
    assert.equal((await gpu.readSleep()).woke, 3, `${what}: woke`);
    for (let i = 0; i < 60; i++) gpu.step();
    const b = await gpu.readBodies();
    assert.ok(b[1 * BODY_FLOATS + 2] < 3 && b[2 * BODY_FLOATS + 2] < 4 && b[3 * BODY_FLOATS + 2] < 4, `${what}: fell`);
    gpu.destroy();
  }
});

gpuTest('wake: a body added in contact wakes the island the step after; a new fixed body in that step', async (device) => {
  for (const mass of [1, 0]) {
    const { gpu, stack } = await asleepColumn(device);
    const top = await gpu.readBodies();
    const [x, y, z] = [top[3 * BODY_FLOATS], top[3 * BODY_FLOATS + 1], top[3 * BODY_FLOATS + 2]];
    gpu.addBody(new Rigid(new Solver(), [1, 1, 1], mass, 0.5, [x + 0.5, y, z + 1]));
    gpu.step();
    let r = await gpu.readSleep({ states: true });
    if (mass > 0) {
      // As the reference: found as a contact with a fixed body, the island wakes the step after
      assert.ok(stack.every((k) => asleep(r, k)), 'held as fixed in the step that found it');
      gpu.step();
      r = await gpu.readSleep();
    }
    // A new fixed body probes last step's grid before collision: one step earlier than the reference
    assert.equal(r.woke, 3, `mass ${mass}: woke`);
    gpu.destroy();
  }
});

// --- Warm wake against the never-slept control (S2b's bounds) and no false sleep ---------------

const rotate = (q: ArrayLike<number>, v: ArrayLike<number>): number[] => {
  const [x, y, z, w] = [q[0], q[1], q[2], q[3]];
  const t = [2 * (y * v[2] - z * v[1]), 2 * (z * v[0] - x * v[2]), 2 * (x * v[1] - y * v[0])];
  return [v[0] + w * t[0] + (y * t[2] - z * t[1]), v[1] + w * t[1] + (z * t[0] - x * t[2]), v[2] + w * t[2] + (x * t[1] - y * t[0])];
};
/** Deepest penetration over the step's contacts at the bodies' current poses (scripts/sleep-s2b.ts penetration). */
async function penetration(gpu: GpuSolver3D, bodies: Float32Array): Promise<number> {
  let p = 0;
  for (const c of await gpu.readContactList()) {
    const world = (i: number, r: number[]) => {
      const o = i * BODY_FLOATS;
      const v = rotate(bodies.subarray(o + B_ROT, o + B_ROT + 4), r);
      return [bodies[o] + v[0], bodies[o + 1] + v[1], bodies[o + 2] + v[2]];
    };
    const a = world(c.a, c.rA);
    const b = world(c.b, c.rB);
    p = Math.max(p, -(c.normal[0] * (a[0] - b[0]) + c.normal[1] * (a[1] - b[1]) + c.normal[2] * (a[2] - b[2])));
  }
  return p;
}

const wakeScenes: [string, Build][] = [
  ['Stack (10)', (s) => sceneByName('Stack').build(s)],
  ['Stack (20)', (s) => (ground(s), void column(s, 20))],
  ['Pyramid', (s) => sceneByName('Pyramid').build(s)],
  ['wall (6×10)', (s) => wall(s)],
  ['chain on slabs', chainOnSlabs],
];

gpuTest('warm wake: woken by wake() or a 0.1 m/s tap, within 1 cm penetration and 2 cm displacement of the never-slept control, no topple', async (device) => {
  const run = async (build: Build, sleep: boolean, tap: number) => {
    const { ref, gpu } = make(device, build, {}, sleep);
    for (let i = 0; i < 1200; i++) gpu.step();
    const asleepAtWake = sleep ? (await gpu.readSleep()).awake === 0 : true;
    const slots = dynamicSlots(ref, gpu);
    const b0 = await gpu.readBodies();
    const top = slots.reduce((a, k) => (b0[k * BODY_FLOATS + 2] > b0[a * BODY_FLOATS + 2] ? k : a));
    const p0 = slots.map((k) => [b0[k * BODY_FLOATS], b0[k * BODY_FLOATS + 1], b0[k * BODY_FLOATS + 2]]);
    const body = new Rigid(new Solver(), [1, 1, 1], 1, 0.5, [0, 0, 0], [b0[top * BODY_FLOATS + B_VEL] + tap, b0[top * BODY_FLOATS + B_VEL + 1], b0[top * BODY_FLOATS + B_VEL + 2]]);
    if (tap) gpu.patchBody(top, new Set(['velocity']), body);
    if (sleep) gpu.wake([top]);
    let pen = 0;
    let disp = 0;
    let first = 0;
    for (let k = 1; k <= 600; k++) {
      gpu.step();
      if (k > 60 && k % 4) continue;
      const b = await gpu.readBodies();
      pen = Math.max(pen, await penetration(gpu, b));
      const d = Math.max(...slots.map((s, i) => Math.hypot(b[s * BODY_FLOATS] - p0[i][0], b[s * BODY_FLOATS + 1] - p0[i][1], b[s * BODY_FLOATS + 2] - p0[i][2])));
      if (k === 1) first = d;
      disp = Math.max(disp, d);
    }
    const b = await gpu.readBodies();
    const drop = Math.max(...slots.map((s, i) => p0[i][2] - b[s * BODY_FLOATS + 2]));
    gpu.destroy();
    return { asleepAtWake, pen, disp, first, drop };
  };
  for (const [name, build] of wakeScenes) {
    for (const tap of [0, 0.1]) {
      const c = await run(build, false, tap);
      const w = await run(build, true, tap);
      const at = `${name}, tap ${tap}`;
      console.log(`${at}: penetration ${(w.pen * 1000).toFixed(1)} mm (control ${(c.pen * 1000).toFixed(1)}), displacement ${(w.disp * 1000).toFixed(1)} mm (${(c.disp * 1000).toFixed(1)}), first step ${(w.first * 1000).toFixed(2)} mm (${(c.first * 1000).toFixed(2)}), drop ${(w.drop * 1000).toFixed(1)} mm`);
      assert.ok(w.asleepAtWake, `${at}: asleep when woken`);
      // Bounds stated before measuring (S2b's, one-sided: no worse than the control by more than these)
      assert.ok(w.pen <= c.pen + 0.01, `${at}: penetration ${w.pen} vs ${c.pen}`);
      assert.ok(w.disp <= c.disp + 0.02, `${at}: displacement ${w.disp} vs ${c.disp}`);
      assert.ok(w.first <= c.first + 0.001 && (tap > 0 || w.first < 0.001), `${at}: first step ${w.first} vs ${c.first}`);
      assert.ok(w.drop < 0.25, `${at}: no topple (largest drop ${w.drop})`);
    }
  }
});

gpuTest('no false sleep: a thrown body at its apex, a ball on a 1° slope, a slow pendulum, a leaning tower that topples', async (device) => {
  {
    const { gpu } = make(device, (s) => (ground(s), void new Rigid(s, [1, 1, 1], 1, 0.5, [0, 0, 1.01], [0, 0, 5])));
    for (let i = 0; i < 200; i++) {
      gpu.step();
      const r = await gpu.readSleep({ states: true });
      const z = (await gpu.readBodies())[BODY_FLOATS + 2];
      if (z > 1.05) assert.ok(!asleep(r, 1), `asleep in the air at step ${i} (z ${z})`);
    }
    gpu.destroy();
  }
  // From rest, a ball accelerating at under linear / time (0.1 m/s², a rolling slope under about 0.8°)
  // can sleep before it reaches the linear limit (S2, stated). The reference's 0.5° ball does not: its
  // first step kicks it to 0.09 m/s and the 16-step average carries that for 14 steps; the GPU's does
  // not kick, and it sleeps at step 30 (FINDINGS 2026-12-03). 1° and 5° never sleep on either.
  for (const deg of [5, 1]) {
    const a = (deg * Math.PI) / 180;
    const { gpu } = make(device, (s) => {
      const ramp = new Rigid(s, [200, 20, 1], 0, 0.6, [0, 0, 0]);
      ramp.positionAng.set([0, Math.sin(a / 2), 0, Math.cos(a / 2)]);
      new Capsule(s, 0.5, 0, 1, 0.6, [Math.sin(a), 0, Math.cos(a)]);
    });
    for (let i = 1; i <= 600; i++) {
      gpu.step();
      if (i % 5) continue;
      assert.equal((await gpu.readSleep()).sleeping, 0, `${deg}°: asleep by step ${i}`);
    }
    gpu.destroy();
  }
  {
    // Sleeps only once its swing is under about 2 cm (defaultSleep's smoothing; the reference's bound)
    const th = 0.1;
    const { gpu } = make(device, (s) => {
      const b = new Rigid(s, [0.2, 0.2, 0.2], 100, 0.5, [Math.sin(th), 0, 5 - Math.cos(th)]);
      new Joint(s, null, b, [0, 0, 5], [-Math.sin(th), 0, Math.cos(th)], Infinity, 0);
    });
    let at = -1;
    for (let i = 1; i <= 3600 && at < 0; i++) {
      gpu.step();
      if ((await gpu.readSleep()).sleeping > 0) at = i;
    }
    const x = (await gpu.readBodies())[0];
    console.log(`pendulum: asleep at step ${at}, x ${(x * 1000).toFixed(1)} mm`);
    assert.ok(at > 600 && Math.abs(x) < 0.0223, `pendulum asleep at ${at}, x ${x}`);
    gpu.destroy();
  }
  // Ten boxes each `dx` past the one below. The GPU's slowest toppling offset is 0.088 (0.085 stands,
  // never slept too; the reference's 0.07 stands on the GPU): asleep or not, it must topple
  for (const [dx, sleep, falls] of [[0.085, false, false], [0.088, false, true], [0.088, true, true]] as const) {
    const { gpu } = make(device, (s) => (ground(s), void Array.from({ length: 10 }, (_, i) => new Rigid(s, [1, 1, 1], 1, 0.5, [i * dx, 0, 1 + i]))), {}, sleep);
    for (let i = 0; i < 1200; i++) {
      gpu.step();
      if (sleep && i % 20 === 0) await gpu.readSleep();
    }
    const z = (await gpu.readBodies())[10 * BODY_FLOATS + 2];
    assert.equal(z < 2, falls, `${dx} m${sleep ? ', sleeping' : ''}: top box at z ${z}`);
    gpu.destroy();
  }
});

// --- Scale: the 1,000- and 10,000-box piles ----------------------------------------------------

// Stated after measuring: the 10k pile's one large island slept at steps 2,040-3,570 over ten runs
// (atomic order of the first, overflowing steps varies) and once not by 3,600 in a busy gate run, so
// the bound is 120 s (7,200 steps), twice the latest step measured; FINDINGS 2026-12-03 "GPU sleeping"
gpuTest('piles: the 1,000-box and 10,000-box piles fall asleep (stated: within 120 s, 7,200 steps)', async (device) => {
  for (const [n, layers] of [[10, 10], [25, 16]] as const) {
    const { gpu } = make(device, (s) => void pile(s, n, layers, 1, 400), { spatialSort: true });
    let at = -1;
    let r!: GpuSleep3D;
    for (let i = 1; i <= 7200 && at < 0; i++) {
      gpu.step();
      if (i % 30) continue;
      gpu.adapt(await gpu.readCounters());
      r = await gpu.readSleep();
      if (r.awake === 0) at = i;
    }
    console.log(`pile ${n * n * layers}: all asleep at step ${at}, ${r.parkedManifolds} manifolds and ${r.parkedContacts} contacts parked`);
    assert.ok(at > 0, `${n * n * layers} boxes: ${r.awake} awake after 7,200 steps`);
    assert.equal(r.parkOverflow, 0, 'the parked store held every manifold');
    gpu.destroy();
  }
});

// --- Composition -------------------------------------------------------------------------------

gpuTest('composes: direct primal gives the same sleep and wake to the bit; island labels skip sleeping bodies', async (device) => {
  const run = async (extra: GpuSolverOptions) => {
    const { ref, gpu } = make(device, (s) => sceneByName('Stack').build(s), extra);
    const steps: number[] = [];
    for (let i = 1; i <= 600; i++) {
      if (i === 450) gpu.wake([1]);
      gpu.step();
      if (extra.directPrimal) await gpu.readCounters();
      const r = await gpu.readSleep();
      if (r.fellAsleep || r.woke) steps.push(i);
      if (extra.islands && i === 449) {
        // Asleep: no labels (labels are for awake dynamic blocks)
        const isl = await gpu.readIslands();
        assert.equal(isl.islands, 0, 'no island labelled while all sleep');
      }
    }
    const bits = await poseBits(gpu, dynamicSlots(ref, gpu));
    gpu.destroy();
    return { steps, bits };
  };
  const plain = await run({});
  assert.ok(plain.steps.length >= 2, `fell and woke: ${plain.steps}`);
  assert.deepEqual(await run({ directPrimal: true }), plain);
  assert.deepEqual(await run({ islands: true }), plain);
});

gpuTest('direct dual and sleep passes (directPrimal with sleep, STE-3332): one workgroup each, through a fall, a park and a warm wake, to the bit', async (device) => {
  // Forced to one workgroup, every looping variant (the dual, sleepEdges, unpark and park) runs its
  // loop; each run falls asleep (parking contacts and joints) and wakes (unparking them) at the same steps
  for (const [name, build] of [['Stack', (s: Solver) => sceneByName('Stack').build(s)], ['chain on slabs', chainOnSlabs]] as const) {
    const run = async (forced: boolean) => {
      const { ref, gpu } = make(device, build, forced ? { directPrimal: true } : {});
      const slots = dynamicSlots(ref, gpu);
      const steps: string[] = [];
      for (let i = 1; i <= 900; i++) {
        if (i === 700) gpu.wake([slots[slots.length - 1]]);
        if (forced) gpu.forceDualWorkgroups(1, 1);
        gpu.step();
        const r = await gpu.readSleep();
        if (r.fellAsleep || r.woke) steps.push(`${i}:${r.fellAsleep}/${r.woke}/${r.parkedManifolds}`);
      }
      const bits = await poseBits(gpu, slots);
      gpu.destroy();
      return { steps, bits };
    };
    const plain = await run(false);
    assert.ok(plain.steps.length >= 2, `${name}: fell and woke: ${plain.steps}`);
    assert.deepEqual(await run(true), plain, name);
  }
});

gpuTest('composes: a step whose contacts overflow, held or counted, never counts towards sleep', async (device) => {
  for (const guard of ['hold', 'count'] as const) {
    // A dense block written over bodies that started apart (rewriteBodies sizes nothing; tests-gpu/contact-growth)
    const side = 14;
    const { gpu } = make(device, (s) => {
      new Rigid(s, [40, 40, 1], 0, 0.5, [0, 0, -0.5]);
      for (let i = 0; i < side ** 3; i++) new Rigid(s, [0.5, 0.5, 0.5], 1, 0.5, [(i % 40) * 3 - 60, 50, 2 + Math.floor(i / 40) * 3]);
    }, { overflowGuard: guard });
    const scratch = new Solver();
    const dense = Array.from({ length: side ** 3 }, (_, i) => new Rigid(scratch, [0.5, 0.5, 0.5], 1, 0.5, [(i % side) * 0.5 - 3.5, (Math.floor(i / side) % side) * 0.5 - 3.5, 0.25 + Math.floor(i / side ** 2) * 0.5]));
    gpu.rewriteBodies(dense.map((_, i) => i + 1), dense);
    for (let i = 0; i < 120; i++) gpu.step();
    let r = await gpu.readSleep();
    const c = await gpu.readCounters();
    assert.equal(c.overflowSteps, 120, `${guard}: every step overflowed`);
    assert.equal(r.sleeping, 0, `${guard}: nothing sleeps on incomplete contacts`);
    assert.ok(r.skipped > 0, `${guard}: the criterion was skipped`);
    // Counted (not held), the block fell through its missing contacts: some bodies fall forever
    if (guard === 'count') {
      gpu.destroy();
      continue;
    }
    gpu.adapt(c);
    let at = -1;
    for (let i = 1; i <= 1800 && at < 0; i++) {
      gpu.step();
      if (i % 30) continue;
      gpu.adapt(await gpu.readCounters());
      if ((r = await gpu.readSleep()).awake === 0) at = i;
    }
    assert.ok(at > 0, `${guard}: sleeps once storage grew (${r.awake} awake)`);
    gpu.destroy();
  }
});

gpuTest('composes: particles never sleep and keep what they touch or join awake; capsules, hinges and swing-twist sleep and wake', async (device) => {
  {
    // A box joined to a particle by a distance element, a box alone, two particles on a rope
    const { gpu } = make(device, (s) => {
      ground(s);
      const joined = new Rigid(s, [1, 1, 1], 1, 0.5, [0, 0, 1]);
      new Rigid(s, [1, 1, 1], 1, 0.5, [4, 0, 1]);
      const p = [0, 1, 2].map((i) => new Particle(s, 1, 0.05, [i * 0.3 - 3, 0, 0.06]));
      new DistanceConstraint(s, joined, p[0], [0, 0, 0.5], [0, 0, 0], null);
      new DistanceConstraint(s, p[1], p[2], [0, 0, 0], [0, 0, 0], 1000);
    });
    for (let i = 0; i < 900; i++) gpu.step();
    const r = await gpu.readSleep({ states: true });
    assert.ok(asleep(r, 2), 'the box alone sleeps');
    assert.ok(!asleep(r, 1), 'the box joined to a particle stays awake');
    assert.equal(r.sleeping, 1);
    gpu.destroy();
  }
  {
    // A capsule, two boxes on a hinge and two on a swing-twist joint, on the ground
    const { ref, gpu } = make(device, (s) => {
      ground(s);
      new Capsule(s, 0.1, 0.3, 1, 0.5, [2, 0, 0.6]);
      const h = [0, 1].map((i) => new Rigid(s, [0.4, 0.4, 0.4], 1, 0.5, [i * 0.5, 0, 0.71]));
      new Hinge(s, h[0], h[1], [0.25, 0, 0], [-0.25, 0, 0], [0, 0, 1]);
      const w = [0, 1].map((i) => new Rigid(s, [0.4, 0.4, 0.4], 1, 0.5, [i * 0.5, 2, 0.71]));
      new SwingTwist(s, w[0], w[1], [0.25, 0, 0], [-0.25, 0, 0], [0, 0, 0, 1]);
    });
    assert.ok((await settle(gpu)) > 0, 'all sleep');
    const slots = dynamicSlots(ref, gpu);
    const frozen = await poseBits(gpu, slots);
    const info = new Int32Array(await readBuffer(device, gpu.buffers().jointInfo, gpu.jointCount * 16));
    for (let j = 0; j < gpu.jointCount; j++) assert.ok((info[4 * j] & JOINT_PARKED) !== 0, `joint ${j} parked`);
    gpu.wakeAll();
    gpu.step();
    const r = await gpu.readSleep();
    assert.equal(r.woke, 5);
    const info2 = new Int32Array(await readBuffer(device, gpu.buffers().jointInfo, gpu.jointCount * 16));
    for (let j = 0; j < gpu.jointCount; j++) assert.equal(info2[4 * j] & JOINT_PARKED, 0, `joint ${j} acts again`);
    // Resting, woken: the first step moves under 1 mm
    const after = await gpu.readBodies();
    const before = new Float32Array(new Uint32Array(frozen).buffer);
    slots.forEach((k, n) => {
      const d = Math.hypot(...[0, 1, 2].map((c) => after[k * BODY_FLOATS + c] - before[n * 13 + c]));
      assert.ok(d < 0.001, `slot ${k} moved ${d} in the first step`);
    });
    gpu.destroy();
  }
});

gpuTest('composes: a target-driven fixed body wakes what it reaches, by velocity or teleport; a target-driven anchor keeps its body awake', async (device) => {
  for (const teleport of [false, true]) {
    const { gpu: g } = make(device, (s) => {
      ground(s);
      column(s, 3);
      new Rigid(s, [1, 1, 1], 0, 0.5, [-3, 0, 2]);
    }, { maxTargets: 1 });
    g.writeTargets(0, [-3, 0, 2, 0, 0, 0, 1]);
    g.linkTarget(0, { body: 4 });
    assert.ok((await settle(g)) > 0, 'asleep with a resting target body beside it');
    let woke = -1;
    for (let i = 1; i <= 200 && woke < 0; i++) {
      const x = teleport ? (i === 50 ? -0.5 : -3) : -3 + 0.02 * i;
      if (!teleport || i === 50) g.writeTargets(0, [x, 0, 2, 0, 0, 0, 1], { teleport });
      g.step();
      if ((await g.readSleep()).woke > 0) woke = i;
    }
    // Driven by velocity it wakes as a kinematic body does (60-101). A teleport lands after the step's
    // collision (applyTargets), so the end-of-step probe finds it: woken the step after it landed
    if (teleport) assert.equal(woke, 51, `teleport: woke at ${woke}`);
    else assert.ok(woke >= 60 && woke <= 101, `woke at ${woke}`);
    g.destroy();
  }
  {
    // A pendulum hung from a target-driven world anchor never sleeps; unlinked, it does
    const th = 0.01;
    const { gpu } = make(device, (s) => {
      const b = new Rigid(s, [0.2, 0.2, 0.2], 100, 0.5, [Math.sin(th), 0, 5 - Math.cos(th)]);
      new Joint(s, null, b, [0, 0, 5], [-Math.sin(th), 0, Math.cos(th)], Infinity, 0);
    }, { maxTargets: 1 });
    gpu.writeTargets(0, [0, 0, 5, 0, 0, 0, 1]);
    gpu.linkTarget(0, { joint: 0 });
    for (let i = 0; i < 600; i++) gpu.step();
    assert.equal((await gpu.readSleep()).sleeping, 0, 'held awake while its anchor is driven');
    gpu.unlinkTarget({ joint: 0 });
    assert.ok((await settle(gpu)) > 0, 'sleeps once unlinked');
    gpu.destroy();
  }
});
