// STE-3695: contact storage on adaptive Worlds must not lose contacts while it grows, and an
// overflow must never be silent. Before the fix (origin/main 8a6532f, M4 Max, headless Dawn):
// - a field of 64 towers built already at rest with maxBodies equal to its 4,049 bodies overflowed
//   pairs and manifolds from the first step (31,006 pairs for 16,196 slots, 9,902 then 18,680
//   manifolds for 4,096): every tower collapsed;
// - a 20,000-body pour stepped 10 at a time between awaits outran the counters readback that grows
//   storage (it landed 20 steps late): 15 bodies left the arena and 26 fell below the floor.
// Neither reported anything. Now the first batch sizes storage from its overlapping pairs, an
// overflowing step is held on the GPU (bodies and joints left as found) until storage grows, and
// world.contactStorage counts both.

import assert from 'node:assert/strict';
import { bodyCount, buildMassRatio, WORLD } from '../examples/showcase-mass-ratio-scene.ts';
import { buildScale, scaleLayout, worldOptions as scaleOptions } from '../examples/showcase-scale-scene.ts';
import { GpuSolver3D, gpuParams3D } from '../src/avbd3d/gpu/solver.ts';
import { Rigid } from '../src/avbd3d/ref/body.ts';
import { Solver } from '../src/avbd3d/ref/solver.ts';
import { World } from '../src/lib/index.ts';
import { gpuTest } from './device.ts';

gpuTest('contact storage: a field built at rest with maxBodies equal to its body count keeps every tower standing', async (device) => {
  const world = await World.create({ device, maxBodies: bodyCount(), ...WORLD });
  const scene = buildMassRatio(world, 10_000);
  for (let step = 1; step <= 120; step++) {
    world.step();
    await device.queue.onSubmittedWorkDone();
  }
  await world.read(scene.slabs);
  const stats = await world.readContactStorage();
  let lost = 0;
  let sink = 0;
  for (const t of scene.towers) {
    const p = t.slab.position;
    sink = Math.max(sink, t.home[1] - p[1]);
    if (t.home[1] - p[1] > 0.12 || Math.hypot(p[0] - t.home[0], p[2] - t.home[2]) > 0.02) lost++;
  }
  console.log(`contact storage: ${scene.light.length + 65} bodies at maxBodies ${world.maxBodies}: ${lost} of 64 towers lost, worst sink ${(sink * 1000).toFixed(1)} mm; ${JSON.stringify(stats)}`);
  assert.equal(world.error, null);
  assert.equal(lost, 0, `${lost} towers gave way`);
  // Sized before the first step: nothing to hold
  assert.equal(stats.overflowSteps, 0);
  assert.ok(stats.demand && stats.demand.manifolds <= stats.capacity.manifolds && stats.demand.contacts <= stats.capacity.contacts && stats.demand.pairs <= stats.capacity.pairs);
  world.destroy();
});

/** The scale showcase's pour, `count` bodies, stepped `steps` times awaiting the GPU every `every` steps. */
async function pour(device: GPUDevice, count: number, steps: number, every: number) {
  const layout = scaleLayout(count);
  const world = await World.create({ device, ...scaleOptions(layout) });
  const scene = buildScale(world, count);
  scene.fill();
  for (let step = 1; step <= steps; step++) {
    world.step();
    if (step % every === 0) await device.queue.onSubmittedWorkDone();
  }
  await world.read();
  const stats = await world.readContactStorage();
  let outside = 0;
  let below = 0;
  let bad = 0;
  for (const b of scene.pile) {
    const p = b.position;
    if (![...p, ...b.rotation, ...b.velocity].every(Number.isFinite)) bad++;
    if (Math.abs(p[0]) >= layout.half || Math.abs(p[2]) >= layout.half) outside++;
    if (p[1] <= 0) below++;
  }
  assert.equal(world.error, null);
  world.destroy();
  return { outside, below, bad, stats };
}

for (const every of [10, 180]) {
  gpuTest(`contact storage: a 20,000-body pour awaited every ${every} steps loses no body, and reports the steps it held`, async (device) => {
    const r = await pour(device, 20_000, 180, every);
    console.log(`contact storage: pour of 20,000 awaited every ${every} steps: ${r.outside} outside the arena, ${r.below} below the floor, ${r.bad} non-finite; ${JSON.stringify(r.stats)}`);
    assert.equal(r.bad, 0);
    assert.equal(r.outside, 0, `${r.outside} bodies left the arena`);
    assert.equal(r.below, 0, `${r.below} bodies fell through the floor`);
    // The pour outgrows the floors before a readback lands: those steps were held, and said so
    assert.ok(r.stats.overflowSteps !== null && r.stats.overflowSteps > 0, 'the pour overflowed the starting storage');
    assert.equal(r.stats.heldSteps, r.stats.overflowSteps, 'every overflowing step was held');
  });
}

// A dense block written over bodies that started apart (rewriteBodies sizes nothing), stepped without adapt
gpuTest('overflow guard: a held step leaves every body record as it found it, and steps resume once storage grows', async (device) => {
  const side = 14;
  const ref = new Solver();
  new Rigid(ref, [40, 1, 40], 0, 0.5, [0, -0.5, 0]);
  const apart: Rigid[] = [];
  for (let i = 0; i < side ** 3; i++) apart.push(new Rigid(ref, [0.5, 0.5, 0.5], 1, 0.5, [(i % 40) * 3 - 60, 2 + Math.floor(i / 40) * 3, 50]));
  const solver = new GpuSolver3D(device, ref, { ...gpuParams3D(), spatialSort: false, overflowGuard: 'hold' });
  const before = { pairs: solver.pairCapacity, manifolds: solver.manifoldCapacity, contacts: solver.contactCapacity };
  const scratch = new Solver();
  const dense = apart.map((_, i) => new Rigid(scratch, [0.5, 0.5, 0.5], 1, 0.5, [(i % side) * 0.5 - 3.5, 0.25 + Math.floor(i / side ** 2) * 0.5, (Math.floor(i / side) % side) * 0.5 - 3.5]));
  solver.rewriteBodies(apart.map((_, i) => solver.gpuIndex(i + 1)), dense);
  solver.step();
  const written = new Uint32Array((await solver.readBodies()).buffer);
  solver.step();
  solver.step();
  const held = new Uint32Array((await solver.readBodies()).buffer);
  const c = await solver.readCounters();
  console.log(`overflow guard: ${side ** 3} boxes in a block, capacities ${JSON.stringify(before)}; counters ${JSON.stringify(c)}`);
  assert.ok(c.overflow !== 0 && c.manifolds > before.manifolds, 'the block overflows the starting storage');
  assert.equal(c.overflowSteps, 3);
  assert.equal(c.heldSteps, 3);
  let changed = 0;
  for (let k = 0; k < held.length; k++) if (held[k] !== written[k]) changed++;
  assert.equal(changed, 0, 'held steps changed body records');
  // Grown from one readback (the share an upstream overflow hid included): the next step is not held
  solver.adapt(c);
  assert.ok(solver.manifoldCapacity >= c.manifolds && solver.contactCapacity > before.contacts);
  solver.step();
  const after = await solver.readCounters();
  assert.equal(after.overflow, 0, `still overflowing after one growth: ${JSON.stringify(after)} for ${solver.pairCapacity}/${solver.manifoldCapacity}/${solver.contactCapacity}`);
  assert.equal(after.heldSteps, 3);
  const moved = new Uint32Array((await solver.readBodies()).buffer);
  assert.ok(moved.some((v, k) => v !== held[k]), 'the step after growth moves the bodies');
  solver.destroy();
});

gpuTest('fixed storage: overflowing steps are counted, never held, and nothing grows', async (device) => {
  const n = bodyCount();
  const plan = { growth: 'fixed', pairs: Math.max(4096, 4 * n), contacts: Math.max(8192, 4 * n), manifolds: Math.max(4096, n), joints: 256, hullVec4s: 4096 } as const;
  const world = await World.create({ device, maxBodies: n, ...WORLD, storage: plan });
  buildMassRatio(world, 100);
  for (let step = 0; step < 5; step++) world.step();
  const stats = await world.readContactStorage();
  console.log(`contact storage, fixed at the floors: ${JSON.stringify(stats)}`);
  assert.equal(stats.growth, 'fixed');
  assert.deepEqual(stats.capacity, { pairs: plan.pairs, manifolds: plan.manifolds, contacts: plan.contacts });
  assert.equal(stats.overflowSteps, 5);
  assert.equal(stats.heldSteps, 0);
  assert.ok(stats.demand!.pairs > plan.pairs || stats.demand!.manifolds > plan.manifolds, 'the demand past capacity is reported');
  world.destroy();
});

// contactOverflowGuard: false makes what origin/main made (tests/capsule-variant.test.ts and
// tests/world-particles.test.ts pin that log); a World that never overflows must step the same bits either way
gpuTest('contactOverflowGuard: a World that never overflows steps bit-identical body and joint data with the guard on and off', async (device) => {
  async function run(contactOverflowGuard: boolean) {
    const layout = scaleLayout(1000);
    const world = await World.create({ device, ...scaleOptions(layout), maxBodies: layout.count + 64, contactOverflowGuard });
    const scene = buildScale(world, 1000);
    scene.fill();
    let prev = world.addBox({ size: [0.4, 0.4, 0.4], position: [0, 12, 0], fixed: true })!;
    for (let k = 1; k <= 8; k++) {
      const b = world.addBox({ size: [0.4, 0.4, 0.4], position: [0.5 * k, 12, 0] })!;
      world.addJoint(prev, b, { anchorA: [0.25, 0, 0], anchorB: [-0.25, 0, 0] });
      prev = b;
    }
    for (let step = 1; step <= 240; step++) {
      world.step();
      await device.queue.onSubmittedWorkDone();
    }
    const bodies = new Uint32Array((await world.solver.readBodies()).buffer);
    const joints = new Uint32Array((await world.solver.readJoints()).buffer);
    const stats = await world.readContactStorage();
    world.destroy();
    return { bodies, joints, stats };
  }
  const on = await run(true);
  const off = await run(false);
  assert.equal(on.stats.overflowSteps, 0, 'nothing overflowed');
  assert.equal(off.stats.overflowSteps, null, 'without the guard nothing is counted');
  assert.equal(off.stats.heldSteps, null);
  assert.deepEqual(off.stats.capacity, on.stats.capacity);
  assert.ok(on.joints.length > 0);
  assert.deepEqual(off.bodies, on.bodies, 'body records');
  assert.deepEqual(off.joints, on.joints, 'joint records');
});

gpuTest('contactOverflowGuard: World.create refuses a value that is not true or false', async (device) => {
  await assert.rejects(World.create({ device, maxBodies: 8, contactOverflowGuard: 'yes' as unknown as boolean }), /contactOverflowGuard must be true or false/);
});
