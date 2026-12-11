// frictionPenaltyCap (STE-3763, src/avbd3d/gpu/wgsl-friction-reset.ts, World `frictionPenaltyCap`), as text on a
// recording fake device (no GPU, no shader compilation), as tests/friction-reset-variant.test.ts does for the reset:
//   - in every built-in solve module the cap adds its else branch at dualManifold's stick update and nothing else
//     changes; off, the module itself; the reset and the cap together throw; a missing anchor throws;
//   - a World without the option compiles none of it; with it, the same modules with only that branch added, alone
//     and through other variants; no layout changes;
//   - what the option refuses.
// GPU behaviour is tests-gpu/friction-cap.gpu.test.ts.

import assert from 'node:assert/strict';
import { test } from 'node:test';
import { frictionPenaltyResetWGSL } from '../src/avbd3d/gpu/wgsl-friction-reset.ts';
import { sensorProofSolveWGSL, solveBodyAuxWGSL, solveWGSL, solveWGSLFor, type DistanceCode } from '../src/avbd3d/gpu/wgsl-solve.ts';
import { GpuSolver3D } from '../src/avbd3d/gpu/solver.ts';
import { Solver } from '../src/avbd3d/ref/solver.ts';
import { World, type WorldOptions } from '../src/lib/world.ts';
import { fakeDevice } from './helpers/fake-gpu-log.ts';

const count = (code: string, s: string) => code.split(s).length - 1;
const CAP_BRANCH =
  '    } else {\n' +
  '      // Friction penalty cap (./wgsl-friction-reset.ts): a clamped row is no stiffer than mu times its normal row\n' +
  '      let frictionCap = max(PENALTY_MIN, mf.geo.w * pen.x);\n' +
  '      pen.y = min(pen.y, frictionCap);\n' +
  '      pen.z = min(pen.z, frictionCap);\n';
const undo = (code: string) => code.replace(CAP_BRANCH, '');

test('the cap adds only its else branch at the stick update of every solve module', () => {
  const modules: [string, string][] = [['solveWGSL', solveWGSL], ['solveBodyAuxWGSL', solveBodyAuxWGSL], ['sensorProofSolveWGSL', sensorProofSolveWGSL]];
  for (const distance of ['none', 'particles', 'rigid'] as DistanceCode[]) for (const hinge of [false, true]) for (const sensors of [false, true]) for (const swingTwist of [false, true]) {
    modules.push([`solveWGSLFor ${distance} hinge ${hinge} sensors ${sensors} swingTwist ${swingTwist}`, solveWGSLFor(distance, hinge, sensors, swingTwist)]);
  }
  for (const [name, code] of modules) {
    assert.equal(frictionPenaltyResetWGSL(code, false, false), code, `${name}: off is the module itself`);
    const v = frictionPenaltyResetWGSL(code, false, true);
    assert.equal(count(v, CAP_BRANCH), 1, name);
    assert.equal(undo(v), code, `${name}: nothing else changed`);
    assert.ok(!v.includes('Friction penalty reset'), `${name}: not the reset`);
  }
  assert.throws(() => frictionPenaltyResetWGSL(solveWGSL, true, true), /the reset and the cap are one branch; choose one/);
  assert.throws(() => frictionPenaltyResetWGSL('fn main() {}', false, true), /the solve module holds dualManifold's stick update 0 times/);
});

/** A floor and a box given a slide, two steps: what is compiled and bound. */
async function scene(extra: Partial<WorldOptions>) {
  const f = fakeDevice(8);
  const world = await World.create({ device: f.device, maxBodies: 8, ...extra });
  world.addBox({ size: [10, 1, 10], position: [0, -0.5, 0], fixed: true });
  world.addBox({ size: [0.3, 0.3, 0.3], position: [0, 0.15, 0], velocity: [2, 0, 0] });
  world.step();
  world.step();
  world.destroy();
  return { modules: f.log.filter((l) => l.startsWith('module ')).map((l) => l.slice(7)), layouts: f.layouts };
}

test('a World without the option compiles none of it; with it, the same modules with only the branch added', async () => {
  for (const extra of [{}, { exactSpin: true, stability: { contactPenaltyMass: 10 } }] as Partial<WorldOptions>[]) {
    const off = await scene(extra);
    assert.ok(off.modules.every((code) => !code.includes('Friction penalty cap')), 'off: none of it');
    const on = await scene({ ...extra, frictionPenaltyCap: true });
    const changed = on.modules.filter((code) => code.includes(CAP_BRANCH));
    assert.ok(changed.length >= 1, 'the solve module carries it');
    assert.ok(changed.every((code) => count(code, CAP_BRANCH) === 1));
    assert.deepEqual(on.modules.map(undo), off.modules, `${JSON.stringify(extra)}: every module otherwise the default's`);
    assert.deepEqual(on.layouts, off.layouts, 'no layout changes');
  }
});

test('frictionPenaltyCap refuses a non-boolean, a custom solve module, and the reset beside it', async () => {
  const f = fakeDevice(8);
  for (const bad of [1, 'true', null]) {
    await assert.rejects(World.create({ device: f.device, maxBodies: 4, frictionPenaltyCap: bad as never }), /World\.create: frictionPenaltyCap must be true or false/, String(bad));
  }
  await assert.rejects(World.create({ device: f.device, maxBodies: 4, frictionPenaltyCap: true, frictionPenaltyReset: true }), /choose one/);
  assert.throws(() => new GpuSolver3D(f.device, new Solver(), { frictionPenaltyCap: true, shaders: { solve: solveWGSL } }), /frictionPenaltyCap needs the built-in solve shaders/);
  assert.throws(() => new GpuSolver3D(f.device, new Solver(), { frictionPenaltyCap: true, frictionPenaltyReset: true }), /choose one/);
});
