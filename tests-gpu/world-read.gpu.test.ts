// What an awaited World.read() returns after a run of step() calls that never yields (STE-3332
// follow-up: a 10k-pile loop seemed to read values hundreds of steps old). It does not: `{ step }` is
// the last step submitted before the call, and the data is the GPU's state after every one of them.
// What looked stale was steps the overflow guard held (docs/API.md, contact storage): storage grows
// from a counters readback that lands only when the application yields, so a loop that never yields
// holds every overflowing step, and a held step leaves the bodies as it found them.

import assert from 'node:assert/strict';
import { buildScale, scaleLayout, worldOptions } from '../examples/showcase-scale-scene.ts';
import { World } from '../src/lib/index.ts';
import { gpuTest } from './device.ts';

const bits = (v: ArrayLike<number>) => Array.from(new Uint32Array(Float32Array.from(v).buffer));

gpuTest('World.read after steps that never yield: { step } is the last step submitted, and the data is that step\'s, as in a World that yielded after every step', async (device) => {
  const make = async () => {
    const world = await World.create({ device, maxBodies: 8 });
    world.addBox({ size: [20, 1, 20], position: [0, -0.5, 0], fixed: true });
    const bodies = [world.addBox({ size: [1, 1, 1], position: [0, 3, 0], angularVelocity: [1, 2, 0] })!, world.addSphere({ radius: 0.5, position: [0.3, 6, 0.2] })!];
    return { world, bodies };
  };
  const tight = await make();
  const yielding = await make();
  for (let k = 1; k <= 4; k++) {
    for (let i = 0; i < 50; i++) {
      tight.world.step();
      yielding.world.step();
      await device.queue.onSubmittedWorkDone();
    }
    const a = await tight.world.read();
    const b = await yielding.world.read();
    assert.equal(a.step, 50 * k, 'the last step submitted');
    assert.equal(b.step, 50 * k);
    const state = (bodies: typeof tight.bodies) => bodies.map((x) => bits([...x.position, ...x.rotation, ...x.velocity, ...x.angularVelocity]));
    assert.deepEqual(state(tight.bodies), state(yielding.bodies), `after ${50 * k} steps: the same to the bit`);
  }
  tight.world.destroy();
  yielding.world.destroy();
});

gpuTest('World.read after steps that never yield: an overflowing pour reads unchanged poses exactly when every step since was held', async (device) => {
  const world = await World.create({ device, ...worldOptions(scaleLayout(10_000)) });
  const scene = buildScale(world, 10_000);
  scene.fill();
  let poses = scene.pile.map((b) => bits([...b.position, ...b.rotation]).join());
  let held = 0;
  const batches: string[] = [];
  let sawHeld = false, sawMoved = false;
  for (let k = 1; k <= 4; k++) {
    for (let i = 0; i < 300; i++) world.step();
    const { step } = await world.read();
    const stats = await world.readContactStorage();
    assert.equal(step, 300 * k, 'the last step submitted');
    assert.equal(stats.step, 300 * k);
    const now = scene.pile.map((b) => bits([...b.position, ...b.rotation]).join());
    const moved = now.filter((p, i) => p !== poses[i]).length;
    const heldNow = stats.heldSteps! - held;
    batches.push(`${step}: held ${heldNow}/300, moved ${moved}`);
    // A batch held whole leaves every pose to the bit; one that ran any step moved the falling pile
    if (heldNow === 300) assert.equal(moved, 0, `batch to ${step}: all held, yet ${moved} bodies moved`);
    else assert.ok(moved > 0, `batch to ${step}: ${300 - heldNow} steps ran, nothing moved`);
    sawHeld ||= heldNow === 300;
    sawMoved ||= moved > 0;
    held = stats.heldSteps!;
    poses = now;
  }
  console.log(`10,000-body pour, 300 steps between reads, never yielding within a batch: ${batches.join('; ')}`);
  assert.ok(sawHeld && sawMoved, 'both seen: a batch held whole, and batches that ran');
  world.destroy();
});
