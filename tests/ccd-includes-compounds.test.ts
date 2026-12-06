// `ccd` covers compounds (STE-3746, 2026-12-06, the owner's decision): `ccdTurnCompounds` follows `ccd` unless it is
// set, where before it was opt-in. On a recording fake device (no GPU, no shader compilation):
//   - with `ccd` off (the library default), a World makes and encodes exactly the same whatever `ccdTurnCompounds` is:
//     the whole log (buffers, writes, modules, layouts, pipelines, bind groups, dispatches) is equal with it absent,
//     true and false, and holds no turn module;
//   - with `ccd` on and the option absent, the turn module is the compound one, the text `ccdTurnCompounds: true`
//     compiles; with `ccdTurnCompounds: false` it is the default text (tests/ccd-turn-compounds-variant.test.ts pins
//     that text's hash), which is what `ccd` compiled before this change;
//   - every other module with `ccd` on is the same with the option absent, true and false;
//   - a GpuSolver3D follows the same default.
// The GPU side is tests-gpu/ccd-includes-compounds.gpu.test.ts.

import assert from 'node:assert/strict';
import { test } from 'node:test';
import { GpuSolver3D } from '../src/avbd3d/gpu/solver.ts';
import { makeCcdTurnWGSL } from '../src/avbd3d/gpu/wgsl-ccd.ts';
import { Solver } from '../src/avbd3d/ref/solver.ts';
import { World, type WorldOptions } from '../src/lib/world.ts';
import { L_PARTS } from './helpers/compounds.ts';
import { fakeDevice } from './helpers/fake-gpu-log.ts';

// ccd: false: this pins the pre-2026-12-06 default (the lead's ruling of 2026-12-06 on STE-3760; `ccd` is on by default since)
const NO_CCD = { ccd: false } as const;

/** Everything a World makes and encodes over three steps with a floor, a fast box and an L compound. */
async function log(extra: Partial<WorldOptions>): Promise<string[]> {
  const f = fakeDevice(8);
  const world = await World.create({ device: f.device, maxBodies: 8, ...extra });
  world.addBox({ size: [10, 1, 10], position: [0, -0.5, 0], fixed: true });
  world.addBox({ size: [0.2, 0.2, 0.2], position: [0, 1, 0], velocity: [0, -30, 0] });
  world.addCompound({ parts: L_PARTS, position: [2, 1, 0] });
  for (let k = 0; k < 3; k++) world.step();
  world.destroy();
  return f.log;
}
const modules = (l: string[]) => l.filter((x) => x.startsWith('module ')).map((x) => x.slice(7));
const isTurn = (code: string) => code.includes('fn ccdTurnCheck(');

test('ccd off: a World makes and encodes the same with ccdTurnCompounds absent, true and false, and no turn module', async () => {
  const absent = await log(NO_CCD);
  assert.ok(modules(absent).length > 0);
  assert.deepEqual(modules(absent).filter(isTurn), []);
  for (const value of [true, false]) assert.deepEqual(await log({ ccdTurnCompounds: value, ...NO_CCD }), absent, `ccdTurnCompounds ${value}`);
  assert.deepEqual(await log({ ccd: null }), absent, 'ccd: null');
});

test('ccd on: the turn module covers compounds unless ccdTurnCompounds is false, and every other module is the same', async () => {
  const warn = console.warn;
  console.warn = () => {};
  try {
    const [absent, on, off] = [modules(await log({ ccd: true })), modules(await log({ ccd: true, ccdTurnCompounds: true })), modules(await log({ ccd: true, ccdTurnCompounds: false }))];
    assert.deepEqual(absent.filter(isTurn), [makeCcdTurnWGSL(false, true)]);
    assert.deepEqual(absent, on);
    assert.deepEqual(off.filter(isTurn), [makeCcdTurnWGSL(false)]);
    assert.deepEqual(absent.filter((m) => !isTurn(m)), off.filter((m) => !isTurn(m)));
    // Turned on after creation too
    const f = fakeDevice(8);
    const world = await World.create({ device: f.device, maxBodies: 8 });
    world.addBox({ size: [10, 1, 10], position: [0, -0.5, 0], fixed: true });
    world.addCompound({ parts: L_PARTS, position: [2, 1, 0] });
    world.step();
    world.ccd = true;
    world.step();
    world.destroy();
    assert.deepEqual(modules(f.log).filter(isTurn), [makeCcdTurnWGSL(false, true)]);
  } finally {
    console.warn = warn;
  }
});

test('GpuSolver3D: ccdTurnCompounds is true unless set false, and a non-boolean is refused', () => {
  const make = (options: object) => new GpuSolver3D(fakeDevice(8).device, new Solver(), options);
  assert.equal(make({}).ccdTurnCompounds, true);
  assert.equal(make({ ccdTurnCompounds: true }).ccdTurnCompounds, true);
  assert.equal(make({ ccdTurnCompounds: false }).ccdTurnCompounds, false);
  assert.throws(() => make({ ccdTurnCompounds: 1 }), /ccdTurnCompounds must be boolean/);
});
