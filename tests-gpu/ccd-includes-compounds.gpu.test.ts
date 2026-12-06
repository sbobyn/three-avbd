// `ccd` covers compounds (STE-3746, 2026-12-06, the owner's decision): `ccdTurnCompounds` follows `ccd` unless it is
// set (it was opt-in). Headless Dawn. Stated before the first run (2026-12-06):
//   1. with `ccd` off (the library default), a scene with compounds steps bit for bit (every body float, every 10
//      steps over 120) with `ccdTurnCompounds` absent, true and false: the option does nothing without `ccd`;
//   2. with `ccd: true`, the option absent steps bit for bit as `ccdTurnCompounds: true`, on a scene where the compound
//      turn check fires (a spinning L landing on a fixed floor): the default is the opt-in path, nothing else;
//   3. on that scene `ccdTurnCompounds: false` differs from the default (so 2's comparison sees the check), and on the
//      scene of 1 without the compounds (boxes and a hull only) it steps bit for bit as the default with `ccd: true`
//      (tests-gpu/ccd-turn-compounds.gpu.test.ts' bound 6, from the other side);
//   4. a World with `ccd: true`, no `ccdTurnCompounds`, and a box, sphere and hull compound steps on a device limited
//      to 8 storage buffers a stage with no validation error.
// The text is tests/ccd-includes-compounds.test.ts.

import assert from 'node:assert/strict';
import { create } from 'webgpu';
import { type Quat, World, type WorldOptions } from '../src/lib/index.ts';
import { axisAngle, L_PARTS } from '../tests/helpers/compounds.ts';
import { gpuTest } from './device.ts';

const TETRA = [0, 0, 0, 0.3, 0, 0, 0, 0.3, 0, 0, 0, 0.3];

/** Every body float every 10 steps over 120: a floor and a wall, fast turning boxes and a hull, and with `compounds` two Ls. */
async function frames(device: GPUDevice, extra: Partial<WorldOptions>, compounds: boolean): Promise<Float32Array[]> {
  const world = await World.create({ device, maxBodies: 16, ...extra });
  try {
    world.addBox({ size: [10, 1, 10], position: [0, -0.5, 0], fixed: true });
    world.addBox({ size: [0.2, 3, 3], position: [3, 1.5, 0], fixed: true });
    world.addBox({ size: [0.6, 0.2, 0.2], position: [0, 1, 0], rotation: axisAngle([0, 0, 1], 0.7) as Quat, velocity: [30, -2, 0] });
    world.addHull({ points: TETRA, position: [-1, 2, 0], velocity: [0, -12, 0], angularVelocity: [20, 0, 10] });
    world.addBox({ size: [0.3, 0.3, 0.3], position: [-2, 0.5, 1], velocity: [0, -8, 0], angularVelocity: [0, 25, 15] });
    if (compounds) {
      world.addCompound({ parts: L_PARTS, position: [-3, 0.7, -2], rotation: axisAngle([0, 0, 1], 0.4) as Quat, velocity: [0, -6, 0], angularVelocity: [0, 0, 30] });
      world.addCompound({ parts: L_PARTS, position: [1, 0.9, 3], rotation: axisAngle([1, 0, 0], 1.1) as Quat, velocity: [0, -3, 0], angularVelocity: [25, 0, -20] });
    }
    const out: Float32Array[] = [];
    for (let s = 1; s <= 120; s++) {
      world.step();
      if (s % 10 === 0) out.push(await world.solver.readBodies());
    }
    assert.equal(world.error, null);
    return out;
  } finally {
    world.destroy();
  }
}
const same = (a: Float32Array[], b: Float32Array[]) => a.length === b.length && a.every((f, k) => f.length === b[k].length && f.every((v, i) => Object.is(v, b[k][i])));

gpuTest('ccd off: compounds step bit for bit with ccdTurnCompounds absent, true and false', async (device) => {
  // ccd: false: this pins the pre-2026-12-06 default (the lead's ruling of 2026-12-06 on STE-3760; `ccd` is on by default since)
  const absent = await frames(device, { ccd: false }, true);
  for (const value of [true, false]) assert.ok(same(await frames(device, { ccd: false, ccdTurnCompounds: value }, true), absent), `ccdTurnCompounds ${value}`);
});

gpuTest('ccd on: the default steps bit for bit as ccdTurnCompounds: true, differs from false where a compound turns into the floor, and equals false without compounds', async (device) => {
  const absent = await frames(device, { ccd: true }, true);
  assert.ok(same(await frames(device, { ccd: true, ccdTurnCompounds: true }, true), absent), 'the default is ccdTurnCompounds: true');
  assert.ok(!same(await frames(device, { ccd: true, ccdTurnCompounds: false }, true), absent), 'ccdTurnCompounds: false differs: the check fired');
  assert.ok(same(await frames(device, { ccd: true, ccdTurnCompounds: false }, false), await frames(device, { ccd: true }, false)), 'no compounds: bit for bit');
});

gpuTest('ccd on, ccdTurnCompounds absent: a box, sphere and hull compound steps on an 8-storage-buffer device with no validation error', async () => {
  // The instance is kept referenced until the end: collected while its device works, Dawn crashes (exit 139)
  const instance = create([]);
  const adapter = await instance.requestAdapter();
  assert.ok(adapter);
  const device = await adapter.requestDevice({ requiredLimits: { maxStorageBuffersPerShaderStage: 8 } });
  const errors: string[] = [];
  device.onuncapturederror = (e) => errors.push(e.error.message);
  assert.equal(device.limits.maxStorageBuffersPerShaderStage, 8);
  const world = await World.create({ device, maxBodies: 8, ccd: true });
  try {
    world.addBox({ size: [10, 1, 10], position: [0, -0.5, 0], fixed: true });
    world.addCompound({
      parts: [
        { shape: 'box', size: [0.6, 0.2, 0.2] },
        { shape: 'sphere', radius: 0.12, position: [0.4, 0, 0] },
        { shape: 'hull', points: TETRA, position: [0, 0.15, 0] },
      ],
      position: [0, 0.6, 0], rotation: axisAngle([0, 0, 1], 0.4) as Quat, velocity: [0, -6, 0], angularVelocity: [0, 0, 30],
    });
    for (let s = 1; s <= 60; s++) {
      world.step();
      if (s % 10 === 0) await device.queue.onSubmittedWorkDone();
    }
    await world.read();
    await device.queue.onSubmittedWorkDone();
    assert.equal(world.error, null);
    assert.deepEqual(errors, []);
  } finally {
    world.destroy();
    device.destroy();
    assert.ok(instance);
  }
});
