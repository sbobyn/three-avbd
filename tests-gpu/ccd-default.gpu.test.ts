// `ccd` is on by default (STE-3760, 2026-12-06, the owner's decision; off before). Headless Dawn. Stated before the
// first run (2026-12-06):
//   1. a World without `ccd` steps bit for bit (every body float, every 10 steps over 120) as one with `ccd: true`, and
//      `ccd: false`, `null` and `{ minSpeed: 0 }` step bit for bit as each other; the default differs from `ccd: false`
//      on this scene (a 0.2 m box at 60 m/s towards a 2 cm fixed wall), and only with `ccd: false` is the box beyond
//      the wall at the end (the comparison sees CCD);
//   2. snapshots: one saved by a `ccd: false` World (what every World saved before this default was) restores into a
//      World built without `ccd`: it does not throw, `world.ccd` is null afterwards, and the World continues bit for
//      bit as the saved one over 60 more steps. A World built with `ccd: true` still refuses it, and a `ccd: false`
//      World still refuses a snapshot saved with CCD on;
//   3. SDF collisions (where CCD cannot run): a World built without `ccd` steps with them enabled with no error and
//      `world.ccd` null, and has the default back (`{ minSpeed: 4.8 }`) once they are disabled; a World built with
//      `ccd: true` and SDF collisions is refused at the step, as before.
// The text (ccd: false against the default's pinned fingerprints) is tests/ccd-default.test.ts.

import assert from 'node:assert/strict';
import { World, type WorldOptions } from '../src/lib/index.ts';
import { gpuTest } from './device.ts';

function build(world: World) {
  world.addBox({ size: [20, 1, 20], position: [0, -0.5, 0], fixed: true });
  world.addBox({ size: [0.02, 3, 3], position: [3, 1.5, 0], fixed: true });
  const bullet = world.addBox({ size: [0.2, 0.2, 0.2], position: [0, 1, 0], velocity: [60, 0, 0] })!;
  world.addBox({ size: [0.5, 0.5, 0.5], position: [-2, 0.25, 0] });
  world.addSphere({ radius: 0.2, position: [-2, 1.5, 0.1] });
  return bullet;
}

async function run(device: GPUDevice, extra: Partial<WorldOptions>) {
  const world = await World.create({ device, maxBodies: 16, ...extra });
  try {
    const bullet = build(world);
    const frames: Float32Array[] = [];
    for (let s = 1; s <= 120; s++) {
      world.step();
      if (s % 10 === 0) frames.push(await world.solver.readBodies());
    }
    await world.read();
    assert.equal(world.error, null);
    return { frames, x: bullet.position[0] };
  } finally {
    world.destroy();
  }
}
const same = (a: Float32Array[], b: Float32Array[]) => a.length === b.length && a.every((f, k) => f.length === b[k].length && f.every((v, i) => Object.is(v, b[k][i])));

gpuTest('ccd default: a World without ccd steps bit for bit as ccd: true; false, null and minSpeed 0 as each other; only without CCD does the bullet pass the wall', async (device) => {
  const byDefault = await run(device, {});
  const on = await run(device, { ccd: true });
  const off = await run(device, { ccd: false });
  assert.ok(same(byDefault.frames, on.frames), 'the default is ccd: true');
  assert.ok(same((await run(device, { ccd: null })).frames, off.frames), 'null is false');
  assert.ok(same((await run(device, { ccd: { minSpeed: 0 } })).frames, off.frames), 'minSpeed 0 is false');
  assert.ok(!same(byDefault.frames, off.frames), 'the default differs from ccd: false');
  console.log(`ccd default: the bullet ends at x = ${byDefault.x.toFixed(3)} m by default and ${off.x.toFixed(3)} m with ccd: false (wall at 3 m)`);
  assert.ok(byDefault.x < 3, `default: the bullet is before the wall (${byDefault.x})`);
  assert.ok(off.x > 3, `ccd: false: the bullet passed the wall (${off.x})`);
});

gpuTest('ccd default: a snapshot saved with CCD off restores into a World built without ccd, which continues as the saved one; a chosen ccd still refuses', async (device) => {
  const worlds: World[] = [];
  const make = async (extra: Partial<WorldOptions>) => {
    const world = await World.create({ device, maxBodies: 16, ...extra });
    worlds.push(world);
    build(world);
    return world;
  };
  try {
    const saved = await make({ ccd: false });
    for (let s = 0; s < 30; s++) saved.step();
    const snapshot = await saved.save();
    const fresh = await make({});
    assert.deepEqual(fresh.ccd, { minSpeed: 0.08 * 60 });
    await fresh.restore(snapshot);
    assert.equal(fresh.ccd, null, 'the snapshot\'s ccd: off');
    for (let s = 0; s < 60; s++) { saved.step(); fresh.step(); }
    assert.ok(same([await fresh.solver.readBodies()], [await saved.solver.readBodies()]), 'continues bit for bit as the saved World');
    assert.equal(fresh.error, null);
    await assert.rejects((await make({ ccd: true })).restore(snapshot), /saved with ccd off and this World has it on/);
    const withCcd = await make({});
    for (let s = 0; s < 30; s++) withCcd.step();
    await assert.rejects((await make({ ccd: false })).restore(await withCcd.save()), /saved with ccd on and this World has it off/);
  } finally {
    for (const world of worlds) world.destroy();
  }
});

gpuTest('ccd default: with SDF collisions a World built without ccd runs with CCD off and takes the default back after; ccd: true is refused at the step', async (device) => {
  const world = await World.create({ device, maxBodies: 8 });
  const chosen = await World.create({ device, maxBodies: 8, ccd: true });
  try {
    for (const w of [world, chosen]) {
      w.addBox({ size: [8, 0.4, 8], position: [0, -0.2, 0], fixed: true });
      w.addSphere({ radius: 0.4, position: [0, 1, 0] });
    }
    assert.deepEqual(world.ccd, { minSpeed: 0.08 * 60 });
    await world.enableSdfCollisions();
    assert.equal(world.ccd, null);
    for (let s = 0; s < 30; s++) world.step();
    await device.queue.onSubmittedWorkDone();
    assert.equal(world.error, null);
    world.disableSdfCollisions();
    assert.deepEqual(world.ccd, { minSpeed: 0.08 * 60 });
    await chosen.enableSdfCollisions();
    assert.deepEqual(chosen.ccd, { minSpeed: 0.08 * 60 });
    assert.throws(() => chosen.step(), /not a collision backend/);
  } finally {
    world.destroy();
    chosen.destroy();
  }
});
