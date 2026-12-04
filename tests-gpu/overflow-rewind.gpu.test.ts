// STE-3729: overflowGuard 'rewind' (src/avbd3d/gpu/overflow-guard.ts; a World's default on adaptive storage without
// sleep since 2026-12-04, lead decision). Which records fit an overflowing step depends on thread timing, and under
// 'hold' a held step leaves the next step its contact half and its colours: a run with a held step diverges from
// another of the same scene at the first held step (the ccd pour at step 41, the compound pile at step 81,
// docs/FINDINGS.md 2026-12-04 "Two chaotic tests made deterministic"), and the penalties and λ its solve ramps against
// the violation its restore puts back carry into the next held step (the pour's rare mass loss). 'rewind' gives both
// back, so such runs repeat bit for bit, and a held step leaves nothing behind.

import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { C_CONTACTS } from '../src/core/gpu-layout.ts';
import { BODY_FLOATS, CONTACT_WORDS, K_LAM, K_PEN } from '../src/avbd3d/gpu/layout.ts';
import { GpuSolver3D, gpuParams3D } from '../src/avbd3d/gpu/solver.ts';
import { Rigid } from '../src/avbd3d/ref/body.ts';
import { defaultSleep } from '../src/avbd3d/ref/sleep.ts';
import { Solver } from '../src/avbd3d/ref/solver.ts';
import { type Body, type Quat, type Vec3, World, type WorldOptions } from '../src/lib/index.ts';
import { axisAngle, DUMBBELL_PARTS, L_PARTS } from '../tests/helpers/compounds.ts';
import { random } from '../tests/helpers/meshes.ts';
import { gpuTest } from './device.ts';

/** The ccd pour of tests-gpu/ccd.gpu.test.ts (4,096 boxes into a closed room) at default storage. */
async function pour(device: GPUDevice, options: Partial<WorldOptions>): Promise<[World, Body[]]> {
  const N = 4096, half = 4;
  const world = await World.create({ device, maxBodies: N + 8, ccd: { minSpeed: 2 }, ...options });
  for (const a of [0, 1, 2]) for (const s of [-1, 1]) {
    const size: Vec3 = [2 * half + 2, 2 * half + 2, 2 * half + 2];
    size[a] = 1;
    const position: Vec3 = [0, 0, 0];
    position[a] = s * (half + 0.5);
    world.addBox({ size, position, fixed: true, friction: 0.4 });
  }
  const bodies: Body[] = [];
  const rand = random(37);
  for (let k = 0; k < N; k++) {
    const i = k % 16, j = Math.floor(k / 16) % 16, l = Math.floor(k / 256);
    const rotation = axisAngle([rand() - 0.5, rand() - 0.5, rand() - 0.5], Math.PI * rand());
    const position: Vec3 = [-1.9 + 0.25 * i + 0.02 * rand(), -1.9 + 0.36 * l, -1.9 + 0.25 * j + 0.02 * rand()];
    const velocity: Vec3 = [3 * (rand() - 0.5), -2, 3 * (rand() - 0.5)];
    bodies.push(world.addBox({ size: [0.12 + 0.08 * rand(), 0.12 + 0.08 * rand(), 0.12 + 0.08 * rand()], position, rotation, velocity, friction: 0.4 })!);
  }
  return [world, bodies];
}

/** The pile of 1,000 compounds of tests-gpu/compounds.gpu.test.ts in its bin at default storage. */
async function pile(device: GPUDevice, options: Partial<WorldOptions>): Promise<[World, Body[]]> {
  const world = await World.create({ device, maxBodies: 1100, ...options });
  world.addBox({ size: [12, 1, 12], position: [0, -0.5, 0], fixed: true });
  for (const [x, z, sx, sz] of [[6.5, 0, 1, 12], [-6.5, 0, 1, 12], [0, 6.5, 12, 1], [0, -6.5, 12, 1]]) world.addBox({ size: [sx, 14, sz], position: [x, 7, z], fixed: true });
  let seed = 29;
  const rand = () => ((seed = (Math.imul(seed, 1103515245) + 12345) >>> 0) / 2 ** 32);
  const bodies: Body[] = [];
  for (let k = 0; k < 1000; k++) {
    const position: Vec3 = [(k % 10) - 4.5 + (rand() - 0.5) * 0.1, 1 + Math.floor(k / 100) * 1.1, (Math.floor(k / 10) % 10) - 4.5 + (rand() - 0.5) * 0.1];
    const rotation = axisAngle([rand() - 0.5, rand() - 0.5, rand() - 0.5], rand() * Math.PI) as Quat;
    bodies.push(world.addCompound({ parts: k % 2 ? DUMBBELL_PARTS : L_PARTS, position, rotation, density: 500 })!);
  }
  return [world, bodies];
}

/** A run of a default World read every 10 steps, as the tests read: the state's hash at each read, and the steps held. */
async function trace(device: GPUDevice, scene: typeof pour, steps: number) {
  const [world, bodies] = await scene(device, {});
  try {
    assert.equal(world.solver.overflowGuard, 'rewind', 'the default');
    const hashes: string[] = [];
    for (let s = 10; s <= steps; s += 10) {
      for (let k = 0; k < 10; k++) world.step();
      await world.read();
      const f = new Float32Array(bodies.flatMap((b) => [...b.position, ...b.rotation, ...b.velocity, ...b.angularVelocity]));
      hashes.push(createHash('sha256').update(new Uint8Array(f.buffer)).digest('hex'));
    }
    return { hashes, storage: await world.readContactStorage() };
  } finally {
    world.destroy();
  }
}

for (const [name, scene, steps] of [['the ccd pour of 4,096 boxes', pour, 300], ['the pile of 1,000 compounds', pile, 200]] as const) {
  gpuTest(`overflow rewind: two runs of ${name} at default storage hold the same steps and stay bit-identical at every read`, async (device) => {
    const a = await trace(device, scene, steps);
    const b = await trace(device, scene, steps);
    const first = a.hashes.findIndex((h, i) => h !== b.hashes[i]);
    console.log(`overflow rewind, ${name}: ${a.storage.heldSteps} and ${b.storage.heldSteps} steps held, capacities ${JSON.stringify(a.storage.capacity)} and ${JSON.stringify(b.storage.capacity)}; ${first < 0 ? 'identical at every read' : `first differs at step ${(first + 1) * 10}`}`);
    assert.ok(a.storage.heldSteps! > 0, 'the scene overflows its starting storage');
    assert.equal(a.storage.heldSteps, a.storage.overflowSteps, 'every overflowing step was held');
    assert.equal(b.storage.heldSteps, a.storage.heldSteps);
    assert.deepEqual(b.storage.capacity, a.storage.capacity);
    assert.equal(first, -1, `the runs differ from step ${(first + 1) * 10}`);
  });
}

/** The dense block of tests-gpu/contact-growth.gpu.test.ts: held `holds` steps, grown, then `after` steps. */
async function block(device: GPUDevice, overflowGuard: 'hold' | 'rewind', holds: number, after: number) {
  const side = 14;
  const ref = new Solver();
  new Rigid(ref, [40, 1, 40], 0, 0.5, [0, -0.5, 0]);
  const apart: Rigid[] = [];
  for (let i = 0; i < side ** 3; i++) apart.push(new Rigid(ref, [0.5, 0.5, 0.5], 1, 0.5, [(i % 40) * 3 - 60, 2 + Math.floor(i / 40) * 3, 50]));
  const solver = new GpuSolver3D(device, ref, { ...gpuParams3D(), spatialSort: false, overflowGuard });
  try {
    const scratch = new Solver();
    const dense = apart.map((_, i) => new Rigid(scratch, [0.5, 0.5, 0.5], 1, 0.5, [(i % side) * 0.5 - 3.5, 0.25 + Math.floor(i / side ** 2) * 0.5, (Math.floor(i / side) % side) * 0.5 - 3.5]));
    solver.rewriteBodies(apart.map((_, i) => solver.gpuIndex(i + 1)), dense);
    for (let s = 0; s < holds; s++) solver.step();
    const held = await solver.readCounters();
    solver.adapt(held);
    for (let s = 0; s < after; s++) solver.step();
    const end = await solver.readCounters();
    const bodies = new Uint32Array((await solver.readBodies()).buffer);
    return { held, end, bodies, capacity: [solver.pairCapacity, solver.manifoldCapacity, solver.contactCapacity] };
  } finally {
    solver.destroy();
  }
}

gpuTest('overflow rewind: a block held for three steps moves on exactly as one held for one (hold: not so)', async (device) => {
  // Pose and velocities (pos, rot, vel.xyz, angVel.xyz of each 40-float record): inertialPos.w holds the step a body last
  // moved past the contact-reuse tolerance, which counts the held steps
  const fields = [0, 1, 2, 3, 4, 5, 6, 7, 32, 33, 34, 36, 37, 38];
  const differing = (a: Uint32Array, b: Uint32Array) => a.reduce((n, v, i) => n + (fields.includes(i % BODY_FLOATS) && v !== b[i] ? 1 : 0), 0);
  const [r1, r3] = [await block(device, 'rewind', 1, 30), await block(device, 'rewind', 3, 30)];
  const [h1, h3] = [await block(device, 'hold', 1, 30), await block(device, 'hold', 3, 30)];
  console.log(`overflow rewind, a block held 1 or 3 steps then stepped 30: rewind ${differing(r1.bodies, r3.bodies)} pose and velocity words differ, hold ${differing(h1.bodies, h3.bodies)}; held ${r1.held.heldSteps}/${r3.held.heldSteps}, capacities ${r1.capacity}/${r3.capacity}`);
  assert.equal(r1.held.heldSteps, 1);
  assert.equal(r3.held.heldSteps, 3);
  assert.equal(r1.held.stepHeld, 1);
  assert.deepEqual(r3.capacity, r1.capacity, 'grown alike from either readback');
  // The collapsing block may overflow again after growth: alike, step for step
  assert.equal(r3.end.heldSteps! - r3.held.heldSteps!, r1.end.heldSteps! - r1.held.heldSteps!, 'the same steps held after growth');
  assert.equal(differing(r1.bodies, r3.bodies), 0, 'poses or velocities differ after the same unheld steps');
  // Under 'hold' the held steps' contacts and colours carry over: the two differ
  assert.ok(differing(h1.bodies, h3.bodies) > 0);
});

/**
 * The pour with storage growth withheld until step `until` (every overflowing step held till then): the largest
 * penalty and |λ| of the live contact records the last step left (the half it wrote, below its contact counter).
 */
async function withheld(device: GPUDevice, contactOverflowGuard: 'hold' | 'rewind', until: number) {
  const [world] = await pour(device, { contactOverflowGuard });
  const solver = world.solver as unknown as { adapt(c: unknown): void; contactCapacity: number; storage: { contactBuffers: GPUBuffer[]; counterBuffer: GPUBuffer; parity: number }; read(b: GPUBuffer, n: number): Promise<ArrayBuffer> };
  try {
    const adapt = solver.adapt.bind(solver);
    let s = 0;
    solver.adapt = (c) => { if (s >= until) adapt(c); };
    for (s = 10; s <= until; s += 10) {
      for (let k = 0; k < 10; k++) world.step();
      await world.read();
    }
    const raw = new Uint32Array(await solver.read(solver.storage.counterBuffer, 64));
    const n = Math.min(raw[C_CONTACTS], solver.contactCapacity);
    const f = new Float32Array(await solver.read(solver.storage.contactBuffers[1 - solver.storage.parity], Math.max(1, n) * CONTACT_WORDS * 4));
    let penalty = 0, lambda = 0;
    for (let i = 0; i < n; i++) {
      penalty = Math.max(penalty, f[i * CONTACT_WORDS + K_PEN]);
      lambda = Math.max(lambda, Math.abs(f[i * CONTACT_WORDS + K_LAM]));
    }
    return { penalty, lambda, held: (await world.readContactStorage()).heldSteps! };
  } finally {
    world.destroy();
  }
}

gpuTest('overflow rewind: held steps do not ramp contact penalties (hold: they do, steadily, while growth is withheld)', async (device) => {
  // Measured (scripts not committed, 3 runs each, growth withheld to step 120): under 'hold' the largest live penalty
  // rose by about 7e3 every 10 held steps (2.2-2.3e4 at step 60, 3.5-3.8e4 at 80, 6.1-6.5e4 at 120); under 'rewind'
  // it stayed at 2.0e3 from the first held step (step 36) on. A normal run of the pour peaks near 2e3 to 8e4, and the
  // rare run-away that lost hundreds of boxes held 2.6e7 (docs/FINDINGS.md 2026-12-04). Bounds at step 80, set from
  // those runs before this test's first run: 'hold' above 2e4, 'rewind' below 5e3.
  const hold = await withheld(device, 'hold', 80);
  const rewind = await withheld(device, 'rewind', 80);
  console.log(`overflow rewind, the pour with growth withheld to step 80: hold ${hold.held} held, penalty ${hold.penalty.toExponential(2)}, |λ| ${hold.lambda.toExponential(2)}; rewind ${rewind.held} held, penalty ${rewind.penalty.toExponential(2)}, |λ| ${rewind.lambda.toExponential(2)}`);
  assert.ok(hold.held >= 30 && rewind.held >= 30, 'growth withheld: most steps from the first overflow held');
  assert.ok(hold.penalty > 2e4, `hold: penalties ramped by held steps (${hold.penalty})`);
  assert.ok(rewind.penalty < 5e3, `rewind: no held step's penalties kept (${rewind.penalty})`);
});

gpuTest("overflow rewind: a World's default without sleep, 'hold' with sleep or asked for, 'count' on fixed storage; 'rewind' refused with fixed storage and with sleep", async (device) => {
  const modes: [Partial<WorldOptions>, string | null][] = [
    [{}, 'rewind'], [{ contactOverflowGuard: true }, 'rewind'], [{ contactOverflowGuard: 'hold' }, 'hold'], [{ sleep: true }, 'hold'],
    [{ sleep: true, contactOverflowGuard: 'hold' }, 'hold'], [{ contactOverflowGuard: false }, null],
    [{ storage: { growth: 'fixed', pairs: 4096, contacts: 8192, manifolds: 4096, joints: 256, hullVec4s: 4096 } }, 'count'],
    [{ storage: { growth: 'fixed', pairs: 4096, contacts: 8192, manifolds: 4096, joints: 256, hullVec4s: 4096 }, contactOverflowGuard: 'hold' }, 'count'],
  ];
  for (const [options, mode] of modes) {
    const world = await World.create({ device, maxBodies: 8, ...options });
    assert.equal(world.solver.overflowGuard, mode, JSON.stringify(options));
    world.destroy();
  }
  const ref = new Solver();
  new Rigid(ref, [1, 1, 1], 1, 0.5, [0, 1, 0]);
  await assert.rejects(World.create({ device, maxBodies: 8, contactOverflowGuard: 'yes' as unknown as boolean }), /true or false \(or 'hold' or 'rewind'\)/);
  assert.throws(() => new GpuSolver3D(device, ref, { overflowGuard: 'rewind', sleep: defaultSleep() }), /'rewind' is refused with sleep/);
  const fixed = { growth: 'fixed', pairs: 64, contacts: 64, manifolds: 64, joints: 8, hullVec4s: 64 } as const;
  await assert.rejects(World.create({ device, maxBodies: 8, contactOverflowGuard: 'rewind', storage: fixed }), /'rewind' needs adaptive storage/);
  await assert.rejects(World.create({ device, maxBodies: 8, contactOverflowGuard: 'rewind', sleep: true }), /'rewind' is refused with sleep/);
  const world = await World.create({ device, maxBodies: 8, contactOverflowGuard: 'rewind' });
  assert.equal(world.solver.overflowGuard, 'rewind');
  world.destroy();
});
