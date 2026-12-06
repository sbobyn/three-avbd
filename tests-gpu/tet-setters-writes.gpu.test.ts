// What a live material change costs (STE-3658, 2026-12-06, the lead's follow-up on #378): the number of
// queue.writeBuffer calls TetElements.setMaterial and a ParticleSet.friction change make, counted with the device
// queue's writeBuffer wrapped, in the jelly pour scene at 512 cubes (examples/jelly-pour-scene.ts: every wave poured
// and placed with flushCommands, no step; 512 handles of 135 tets and 512 sets of 64 particles).
//
// Before (6a0fb83): one write a changed word, so 3 a tet and 1 a particle: 512 × 135 × 3 = 207,360 for the
// material and 512 × 64 = 32,768 for the friction, each application.
//
// Bound, stated here before the batched setters are written or run (this file is committed first):
// - one setMaterial call on a handle whose tets' slots are consecutive (as a cube's are: placed in one append)
//   makes exactly 1 writeBuffer call; over the scene's 512 cubes, exactly 512;
// - one friction change on a placed set makes at most 1 writeBuffer call (and one command submission); over the
//   512 sets, at most 512;
// - so one application of both to the scene makes at most 1,024 writeBuffer calls.
// - A handle whose slots are not consecutive makes one call a run of consecutive slots: two cubes whose tets were
//   placed interleaved through freed slots are not built here; the run count is asserted on a handle with a hole
//   made by removing another's tets first (its slots are reused in descending order, so its runs are counted from
//   its slots and the calls must equal that count).
// Results must stay bit for bit: tests-gpu/tet-setters.gpu.test.ts (A)–(G) unchanged, with their recorded hashes.
//
// First run on the batched setters (2026-12-06, M4 Max, Dawn; bound committed in 9d3f541, where the test failed as
// meant: 405 calls for one cube's setMaterial, 207,360 for all, 64 and 32,768 for the friction): held. 1 call for one
// setMaterial and 512 for all; 1 and 512 for the friction (its one call is the 16-byte parameters of a compute pass
// that sets the word: the friction shares its vec4 with the position the solver writes, so those records cannot be
// written whole from the host). Time of one application of both to the 512 cubes, median of 5: before 490.10 ms
// in the calls (490.19 ms until the queue was done; load average 14.1), after 37.81 ms (39.12 ms; load 13.2).
// tests-gpu/tet-setters.gpu.test.ts' hashes are the recorded ones. At that first run the second test's scene had
// no handle in two runs (its three handles were one run each, one call each); the scene was then reordered to make
// one, and asserts that it has.
// Second run (the reordered scene): a handle of 135 tets in 2 runs made 2 calls; the time was 108.49 ms in the calls
// at load average 24.2, so the time moves with the machine's load (other workers) by a factor of about 3.
//
// Logged, not asserted (M4 Max, Dawn; other workers share the GPU, so the load is logged with it): the wall time of
// one application to the 512 cubes, the calls themselves and then until the queue has done the work
// (onSubmittedWorkDone), the median of 5.

import assert from 'node:assert/strict';
import os from 'node:os';
import { World } from '../src/lib/index.ts';
import { JellyPour, worldOptions } from '../examples/jelly-pour-scene.ts';
import { gpuTest } from './device.ts';

/** Count queue.writeBuffer calls while `body` runs. */
function counting<T>(device: GPUDevice, body: () => T): { calls: number; result: T } {
  const queue = device.queue;
  const original = queue.writeBuffer;
  let calls = 0;
  queue.writeBuffer = function (this: GPUQueue, ...args: Parameters<GPUQueue['writeBuffer']>) {
    calls++;
    return original.apply(this, args);
  } as GPUQueue['writeBuffer'];
  try {
    return { result: body(), calls };
  } finally {
    queue.writeBuffer = original;
  }
}

const runs = (slots: readonly number[]) => {
  const sorted = [...slots].sort((x, y) => x - y);
  return sorted.reduce((n, s, k) => n + (k === 0 || s !== sorted[k - 1] + 1 ? 1 : 0), 0);
};

gpuTest('setters\' writes: one setMaterial or friction change on a jelly cube is at most one writeBuffer call; 512 cubes at most 1,024', async (device) => {
  const COUNT = 512;
  const world = await World.create({ device, ...worldOptions(COUNT) });
  const pour = new JellyPour(world, COUNT);
  while (pour.remaining > 0) pour.pourWave(pour.top());
  world.flushCommands();
  assert.equal(pour.cubes.length, COUNT);
  assert.ok(pour.cubes.every((c) => c.tets.slots.length === 135 && runs(c.tets.slots) === 1), 'every cube\'s tets are at consecutive slots');

  const one = counting(device, () => pour.cubes[0].tets.setMaterial({ youngs: 5e4 }));
  const oneFriction = counting(device, () => { pour.cubes[0].set.friction = 0.3; });
  const material = counting(device, () => { for (const c of pour.cubes) c.tets.setMaterial({ youngs: 4e4, poisson: 0.35 }); });
  const friction = counting(device, () => { for (const c of pour.cubes) c.set.friction = 0.2; });
  // A change that needs no write at all is free to make none; a real change is what is counted above
  console.log(`setters' writes at ${COUNT} cubes: setMaterial ${one.calls} call on one cube, ${material.calls} on all; friction ${oneFriction.calls} on one set, ${friction.calls} on all`);

  // Wall time of one application of both to every cube: the calls, then until the queue has done them
  const times: { calls: number; done: number }[] = [];
  for (let k = 0; k < 5; k++) {
    const t0 = performance.now();
    for (const c of pour.cubes) {
      c.tets.setMaterial({ youngs: 4e4 + 1e3 * k, poisson: 0.3 });
      c.set.friction = 0.3 + 0.05 * k;
    }
    const t1 = performance.now();
    await device.queue.onSubmittedWorkDone();
    times.push({ calls: t1 - t0, done: performance.now() - t0 });
  }
  const median = (v: number[]) => [...v].sort((x, y) => x - y)[Math.floor(v.length / 2)];
  console.log(`setters' time at ${COUNT} cubes (one application of material and friction to all, median of 5): ${median(times.map((t) => t.calls)).toFixed(2)} ms in the calls, ${median(times.map((t) => t.done)).toFixed(2)} ms until the queue is done; load average ${os.loadavg().map((l) => l.toFixed(1)).join(' ')}`);

  // The World still steps after it
  world.step();
  await world.read();
  assert.ok(pour.cubes[0].set.positions.every(Number.isFinite));

  assert.equal(one.calls, 1, 'one setMaterial, one write');
  assert.ok(oneFriction.calls <= 1, `one friction change, at most one write (${oneFriction.calls})`);
  assert.equal(material.calls, COUNT, 'setMaterial over the scene');
  assert.ok(friction.calls <= COUNT, `friction over the scene (${friction.calls})`);
  assert.ok(material.calls + friction.calls <= 2 * COUNT);
  world.destroy();
});

gpuTest('setters\' writes: a handle whose tets are not at consecutive slots makes one write a run', async (device) => {
  const world = await World.create({ device, ...worldOptions(8) });
  const pour = new JellyPour(world, 8);
  pour.pourWave(0);
  world.flushCommands();
  // Free the first cube's 135 slots; ten tets take the lowest ten of them, and the cube's tets added again take the
  // other 125 and ten new slots past the end: two runs
  const [a, b] = pour.cubes;
  a.tets.remove();
  world.flushCommands();
  const more = world.addTets(b.set, b.tets.tets.subarray(0, 4 * 10), { youngs: 1e5, poisson: 0.3 });
  world.flushCommands();
  const again = world.addTets(a.set, a.tets.tets, { youngs: 1e5, poisson: 0.3 });
  world.flushCommands();
  assert.equal(runs(again.slots), 2, 'the scene has a handle in two runs');
  for (const t of [again, more, b.tets]) {
    const expected = runs(t.slots);
    const { calls } = counting(device, () => t.setMaterial({ youngs: 6e4 }));
    console.log(`setters' writes: a handle of ${t.slots.length} tets in ${expected} run${expected === 1 ? '' : 's'} of slots: ${calls} call${calls === 1 ? '' : 's'}`);
    assert.equal(calls, expected);
  }
  world.destroy();
});
