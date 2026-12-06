// `ccd` in scene specs and the `alpha` rule (STE-3760, the lead's rulings of 2026-12-06), on the shared fake device
// (no GPU, no shader compilation):
//   - `World.describe` always writes `ccd`: `true` for the default and for `ccd: true`, `{ minSpeed }` for a chosen
//     speed, `false` when it is off (chosen off, or the default resolved to off);
//   - a spec without `ccd` (written before `ccd` was on by default) loads with CCD off; one with it loads as it says;
//     `World.load`'s own `ccd` option, when given, is used in the spec's place (the checkpoint recipe passes it);
//   - `loadSceneIntoWorld` gives a World whose `ccd` is still the default the spec's, and leaves a chosen one alone;
//   - the spec's `ccd` is validated, takes no version, and is refused in a 2D spec;
//   - `alpha` above 0.999: the default World does not throw, its `ccd` resolves to off and `describe` says so, and it
//     comes back when `alpha` does; a `ccd` the caller chose throws at the step as before.

import assert from 'node:assert/strict';
import { test } from 'node:test';
import { World } from '../src/lib/index.ts';
import { sceneSpecVersion, validateSceneSpec, type BodySpec3D, type SceneSpec3D } from '../src/scene/spec.ts';
import { loadSceneIntoWorld, sceneWorldOptions } from '../src/scene/world3d.ts';
import { fakeDevice } from './helpers/fake-device.ts';

const box = (x: number, mass: number): BodySpec3D => ({
  shape: 'box', size: [1, 1, 1], position: [x, 0, 0.5], rotation: [0, 0, 0, 1], velocity: [0, 0, 0], angularVelocity: [0, 0, 0],
  mass, inertia: mass ? [mass / 6, mass / 6, mass / 6] : [0, 0, 0], friction: 0.5, radius: Math.sqrt(3) / 2,
});
/** A spec as written before 2026-12-06: no `ccd`. */
const old = (): SceneSpec3D => ({ version: 1, dimension: '3d', name: 'boxes', seed: null, up: 'z', gravity: -9.81, hulls: [], bodies: [box(0, 0), box(2, 1)], constraints: [] });

async function described(options: object): Promise<SceneSpec3D> {
  const world = await World.create({ device: fakeDevice(), maxBodies: 4, ...options });
  world.addBox({ size: [1, 1, 1], position: [0, 1, 0] });
  const spec = world.describe();
  world.destroy();
  return spec;
}

test('World.describe always writes ccd: true for the default and ccd: true, the speed for a chosen one, false when off', async () => {
  assert.equal((await described({})).ccd, true);
  assert.equal((await described({ ccd: true })).ccd, true);
  assert.deepEqual((await described({ ccd: { minSpeed: 3 } })).ccd, { minSpeed: 3 });
  assert.equal((await described({ ccd: false })).ccd, false);
  assert.equal((await described({ ccd: null })).ccd, false);
  assert.equal((await described({ ccd: { minSpeed: 0 } })).ccd, false);
  // The key takes no version: a version 1 spec with it is still version 1, and a description's version is the same
  // with ccd on and off
  assert.equal(sceneSpecVersion({ ...old(), ccd: true }), 1);
  assert.equal(sceneSpecVersion(old()), 1);
  assert.equal((await described({})).version, (await described({ ccd: false })).version);
});

test('a spec without ccd loads with CCD off; with it, as it says; World.load\'s own ccd option is used in its place', async () => {
  const load = async (spec: SceneSpec3D, options: object = {}) => {
    const loaded = await World.load(spec, { device: fakeDevice(), ...options });
    const ccd = loaded.world.ccd;
    const again = loaded.world.describe().ccd;
    loaded.world.destroy();
    return { ccd, again };
  };
  assert.deepEqual(await load(old()), { ccd: null, again: false });
  assert.deepEqual(await load(JSON.parse(JSON.stringify(old()))), { ccd: null, again: false });
  assert.deepEqual(await load({ ...old(), ccd: false }), { ccd: null, again: false });
  assert.deepEqual(await load({ ...old(), ccd: true }), { ccd: { minSpeed: 0.08 * 60 }, again: true });
  assert.deepEqual(await load({ ...old(), ccd: { minSpeed: 7 } }), { ccd: { minSpeed: 7 }, again: { minSpeed: 7 } });
  // The option, when given, in the spec's place (either way)
  assert.deepEqual(await load(old(), { ccd: true }), { ccd: { minSpeed: 0.08 * 60 }, again: true });
  assert.deepEqual(await load({ ...old(), ccd: true }, { ccd: null }), { ccd: null, again: false });
  assert.deepEqual(await load({ ...old(), ccd: true }, { ccd: false }), { ccd: null, again: false });
  // A described World loads back as it was
  const world = await World.create({ device: fakeDevice(), maxBodies: 4 });
  world.addBox({ size: [1, 1, 1], position: [0, 1, 0] });
  const spec = world.describe();
  world.destroy();
  assert.deepEqual(await load(spec), { ccd: { minSpeed: 0.08 * 60 }, again: true });
});

test('loadSceneIntoWorld gives a World whose ccd is still the default the spec\'s (off without one) and leaves a chosen ccd alone', async () => {
  const into = async (spec: SceneSpec3D, options: object) => {
    const world = await World.create({ device: fakeDevice(), ...sceneWorldOptions(spec), ...options });
    loadSceneIntoWorld(world, spec);
    const ccd = world.ccd;
    world.destroy();
    return ccd;
  };
  assert.equal(await into(old(), {}), null);
  assert.deepEqual(await into({ ...old(), ccd: { minSpeed: 6 } }, {}), { minSpeed: 6 });
  assert.deepEqual(await into(old(), { ccd: { minSpeed: 5 } }), { minSpeed: 5 });
  assert.equal(await into({ ...old(), ccd: true }, { ccd: false }), null);
});

test('a spec\'s ccd is true, false or { minSpeed } with a finite speed of at least 0, and a 3D spec\'s only', () => {
  for (const ccd of [true, false, { minSpeed: 0 }, { minSpeed: 4.8 }]) assert.doesNotThrow(() => validateSceneSpec({ ...old(), ccd }));
  for (const ccd of [null, 1, 'on', {}, { minSpeed: -1 }, { minSpeed: Infinity }, { minSpeed: '2' }]) {
    assert.throws(() => validateSceneSpec({ ...old(), ccd }), /scene spec: ccd must be true, false or \{ minSpeed \}/, JSON.stringify(ccd));
  }
  assert.throws(() => validateSceneSpec({ ...old(), dimension: '2d', ccd: true }), /scene spec: ccd is a 3D spec's/);
});

test('alpha above 0.999: the default World steps with ccd off and describe says so; a chosen ccd throws as before', async () => {
  const world = await World.create({ device: fakeDevice(), maxBodies: 4 });
  world.addBox({ size: [4, 1, 4], position: [0, -0.5, 0], fixed: true });
  world.addBox({ size: [1, 1, 1], position: [0, 1, 0] });
  assert.deepEqual(world.ccd, { minSpeed: 0.08 * 60 });
  world.solver.params.alpha = 1;
  world.step();
  assert.equal(world.error, null);
  assert.equal(world.ccd, null);
  assert.equal(world.describe().ccd, false);
  // Back at 0.99 the default is on again, following dt
  world.solver.params.alpha = 0.99;
  world.step();
  assert.deepEqual(world.ccd, { minSpeed: 0.08 * 60 });
  assert.equal(world.describe().ccd, true);
  // 0.999 itself is allowed
  world.solver.params.alpha = 0.999;
  world.step();
  assert.deepEqual(world.ccd, { minSpeed: 0.08 * 60 });
  world.destroy();

  for (const ccd of [true, { minSpeed: 2 }] as const) {
    const chosen = await World.create({ device: fakeDevice(), maxBodies: 4, ccd });
    chosen.addBox({ size: [1, 1, 1], position: [0, 1, 0] });
    chosen.solver.params.alpha = 1;
    assert.throws(() => chosen.step(), /ccdMinSpeed needs alpha at most 0\.999 \(the gap is stored over 1 - alpha\), not 1/);
    chosen.destroy();
  }
  // Set after create it is the caller's too
  const set = await World.create({ device: fakeDevice(), maxBodies: 4 });
  set.addBox({ size: [1, 1, 1], position: [0, 1, 0] });
  set.ccd = true;
  set.solver.params.alpha = 0.9995;
  assert.throws(() => set.step(), /ccdMinSpeed needs alpha at most 0\.999/);
  set.destroy();
});
