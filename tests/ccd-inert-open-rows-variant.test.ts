// `ccdInertOpenRows` (STE-3760, 2026-12-08, src/avbd3d/gpu/wgsl-ccd-inert.ts, GpuSolverOptions and WorldOptions) on a
// recording fake device (no GPU, no shader compilation). Bounds fixed before the first run (2026-12-08); the GPU
// bounds are tests-gpu/ccd-inert-open-rows.gpu.test.ts:
//   - off or absent, the rewrite returns the module it was given, and a World compiles the same modules in the same
//     order as one without the option, with `ccd` on and off;
//   - on, every built-in solve module takes it, and undoing it (the inserted line out, `rowPen.` back to `k.pen.`)
//     gives the module back exactly; a World with the option compiles the variant for the solve modules only;
//   - with all three options, only the extra dynamic dual combines two rewrites. Undoing the inert
//     rows there recovers exactly the dynamic dual, and all other modules belong to one option each;
//   - a non-boolean is refused, and a solver with a caller's solve module refuses the option.
// No module-text hash is pinned in this file: every check is of text against text made in the same run.

import assert from 'node:assert/strict';
import { test } from 'node:test';
import { sensorProofSolveWGSL, solveBodyAuxWGSL, solveWGSL } from '../src/avbd3d/gpu/wgsl-solve.ts';
import { ccdInertOpenRowsWGSL } from '../src/avbd3d/gpu/wgsl-ccd-inert.ts';
import { GpuSolver3D } from '../src/avbd3d/gpu/solver.ts';
import { Solver } from '../src/avbd3d/ref/solver.ts';
import { World, type WorldOptions } from '../src/lib/world.ts';
import { fakeDevice } from './helpers/fake-gpu-log.ts';
import { gridMesh } from './helpers/meshes.ts';

const SOLVES: [string, string][] = [['solve', solveWGSL], ['solve, body aux', solveBodyAuxWGSL], ['solve, sensor proof', sensorProofSolveWGSL]];
const INSERTED = "    // ccdInertOpenRows (STE-3760, ./wgsl-ccd-inert.ts): a padded row open at the step's start adds no stiffness while it has no force\n    let rowPen = select(k.pen, vec3f(0.0), params.fineGrid.w > 0.0 && k.c0x * (1.0 - params.alpha) > params.contactMargin && ev.F.x == 0.0);\n";
const undo = (code: string): string => {
  assert.equal(code.split(INSERTED).length, 2, 'the inserted line once');
  return code.replace(INSERTED, '').replaceAll('rowPen.', 'k.pen.');
};

test('off, the rewrite returns the module it was given; on, undoing it gives the module back', () => {
  for (const [name, code] of SOLVES) {
    assert.equal(ccdInertOpenRowsWGSL(code, false), code, name);
    const on = ccdInertOpenRowsWGSL(code, true);
    assert.notEqual(on, code, name);
    assert.equal(undo(on), code, name);
  }
  assert.throws(() => ccdInertOpenRowsWGSL('fn nothing() {}', true), /holds the contact rows 0 times/);
});

/** Every module a World compiles over three steps: a floor, a static mesh, a capsule thrown at it, a brick dropped on a brick. */
async function modules(extra: Partial<WorldOptions>): Promise<string[]> {
  const f = fakeDevice(8);
  const world = await World.create({ device: f.device, maxBodies: 8, ...extra });
  world.addBox({ size: [10, 1, 10], position: [0, -0.5, 0], fixed: true });
  world.addStaticMesh(gridMesh(2, 2, 1), { position: [4, 0, 0] });
  world.addCapsule({ radius: 0.2, halfLength: 0.3, position: [4, 1, 0], velocity: [0, -30, 0] });
  world.addBox({ size: [1, 0.5, 1], position: [0, 0.24, 0] });
  world.addBox({ size: [1, 0.5, 1], position: [0, 1.5, 0], velocity: [0, -10, 0] });
  for (let k = 0; k < 3; k++) world.step();
  world.destroy();
  return f.log.filter((l) => l.startsWith('module '));
}

test('a World compiles what it did without the option; with it, only the solve modules differ, each the variant', async () => {
  const warn = console.warn;
  console.warn = () => {};
  try {
    for (const ccd of [{}, { ccd: true }] as Partial<WorldOptions>[]) {
      const base = await modules(ccd);
      assert.deepEqual(await modules({ ...ccd, ccdInertOpenRows: false }), base);
      const on = await modules({ ...ccd, ccdInertOpenRows: true });
      assert.equal(on.length, base.length);
      let changed = 0;
      on.forEach((m, k) => {
        if (m === base[k]) return;
        changed++;
        assert.equal(undo(m), base[k], `module ${k}`);
      });
      assert.ok(changed >= 1, 'a solve module differs');
    }
  } finally {
    console.warn = warn;
  }
});

test('ccd, ccdCapsuleTouchingFirst, ccdDynamic and ccdInertOpenRows together: only the dynamic dual combines rewrites', async () => {
  const warn = console.warn;
  console.warn = () => {};
  try {
    const ccd = await modules({ ccd: true });
    const own = [await modules({ ccd: true, ccdDynamic: true }), await modules({ ccd: true, ccdCapsuleTouchingFirst: true }), await modules({ ccd: true, ccdInertOpenRows: true })];
    const all = await modules({ ccd: true, ccdDynamic: true, ccdCapsuleTouchingFirst: true, ccdInertOpenRows: true });
    // The extra solve module specializes only the dual after CCD is first enabled.
    // Its primal still contains exactly the same open-row guard (STE-4492).
    const dual = (m: string) => m.includes('fn dualManifold(') && m.includes('!sweptPatch');
    const k = own[0].findIndex(dual);
    assert.ok(k >= 0);
    assert.equal(own[0].filter(dual).length, 1);
    assert.equal(all.filter(dual).length, 1);
    assert.equal(all.findIndex(dual), k);
    assert.equal(undo(all[k]), own[0][k]);
    all.splice(k, 1);
    own[0].splice(k, 1);
    assert.equal(all.length, ccd.length);
    for (const o of own) assert.equal(o.length, ccd.length);
    const counts = [0, 0, 0];
    all.forEach((m, k) => {
      const by = own.map((o, j) => (o[k] !== ccd[k] ? j : -1)).filter((j) => j >= 0);
      assert.ok(by.length <= 1, `module ${k} is rewritten by ${by.length} options`);
      assert.equal(m, by.length ? own[by[0]][k] : ccd[k], `module ${k}`);
      if (by.length) counts[by[0]]++;
    });
    assert.ok(counts[0] >= 2 && counts[1] >= 1 && counts[2] >= 1, `modules from each: ${counts.join(', ')}`);
    assert.deepEqual(await modules({ ccd: true, ccdDynamic: true, ccdCapsuleTouchingFirst: true, ccdInertOpenRows: false }), await modules({ ccd: true, ccdDynamic: true, ccdCapsuleTouchingFirst: true }));
  } finally {
    console.warn = warn;
  }
});

test('a non-boolean is refused, and a caller\'s solve module refuses the option', async () => {
  const f = fakeDevice(8);
  await assert.rejects(World.create({ device: f.device, maxBodies: 8, ccdInertOpenRows: 1 as unknown as boolean }), /ccdInertOpenRows must be true or false/);
  assert.throws(() => new GpuSolver3D(f.device, new Solver(), { ccdInertOpenRows: 'yes' as unknown as boolean }), /ccdInertOpenRows must be boolean/);
  assert.throws(() => new GpuSolver3D(f.device, new Solver(), { ccdInertOpenRows: true, shaders: { solve: solveWGSL } }), /ccdInertOpenRows needs the built-in solve shaders/);
});
