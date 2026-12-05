// frictionPenaltyReset (STE-3763, src/avbd3d/gpu/wgsl-friction-reset.ts, World `frictionPenaltyReset`), as text on a
// recording fake device (no GPU, no shader compilation):
//   - every built-in solve module holds dualManifold's stick update once; the variant adds its else branch there and
//     nothing else changes; off, it returns the module itself; a missing anchor throws;
//   - a World without the option compiles none of it; with it, the same modules with only that branch added, alone
//     and through other variants (stability, exactSpin); no layout changes;
//   - what the option refuses.
// That a default World makes and compiles exactly what main did is held by the module pins and fingerprints this
// change leaves as they were. GPU behaviour is tests-gpu/friction-reset.gpu.test.ts.

import assert from 'node:assert/strict';
import { test } from 'node:test';
import { frictionPenaltyResetWGSL } from '../src/avbd3d/gpu/wgsl-friction-reset.ts';
import { sensorProofSolveWGSL, solveBodyAuxWGSL, solveWGSL, solveWGSLFor, type DistanceCode } from '../src/avbd3d/gpu/wgsl-solve.ts';
import { GpuSolver3D } from '../src/avbd3d/gpu/solver.ts';
import { Solver } from '../src/avbd3d/ref/solver.ts';
import { World, type WorldOptions } from '../src/lib/world.ts';
import { fakeDevice } from './helpers/fake-gpu-log.ts';

const count = (code: string, s: string) => code.split(s).length - 1;
const STICK_END = '      contacts[c].key = (k.key & ~STICK_BIT) | select(0u, STICK_BIT, stick);\n    }\n    contacts[c].pen = pen;\n';
const RESET_BRANCH =
  '    } else {\n' +
  '      // Friction penalty reset (./wgsl-friction-reset.ts): a clamped row carries no stale stiffness\n' +
  '      pen.y = PENALTY_MIN;\n' +
  '      pen.z = PENALTY_MIN;\n';
const undo = (code: string) => code.replace(RESET_BRANCH, '');

test('every solve module holds the stick update once; the variant adds only its else branch there', () => {
  const modules: [string, string][] = [['solveWGSL', solveWGSL], ['solveBodyAuxWGSL', solveBodyAuxWGSL], ['sensorProofSolveWGSL', sensorProofSolveWGSL]];
  for (const distance of ['none', 'particles', 'rigid'] as DistanceCode[]) for (const hinge of [false, true]) for (const sensors of [false, true]) for (const swingTwist of [false, true]) {
    modules.push([`solveWGSLFor ${distance} hinge ${hinge} sensors ${sensors} swingTwist ${swingTwist}`, solveWGSLFor(distance, hinge, sensors, swingTwist)]);
  }
  for (const [name, code] of modules) {
    assert.equal(count(code, STICK_END), 1, name);
    assert.equal(frictionPenaltyResetWGSL(code, false), code, `${name}: off is the module itself`);
    const v = frictionPenaltyResetWGSL(code, true);
    assert.equal(count(v, RESET_BRANCH), 1, name);
    assert.equal(undo(v), code, `${name}: nothing else changed`);
  }
  assert.throws(() => frictionPenaltyResetWGSL('fn main() {}', true), /frictionPenaltyResetWGSL: the solve module holds dualManifold's stick update 0 times/);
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
    assert.ok(off.modules.every((code) => !code.includes('Friction penalty reset')), 'off: none of it');
    const on = await scene({ ...extra, frictionPenaltyReset: true });
    const changed = on.modules.filter((code) => code.includes(RESET_BRANCH));
    assert.ok(changed.length >= 1, 'the solve module carries it');
    assert.ok(changed.every((code) => count(code, RESET_BRANCH) === 1));
    assert.deepEqual(on.modules.map(undo), off.modules, `${JSON.stringify(extra)}: every module otherwise the default's`);
    assert.deepEqual(on.layouts, off.layouts, 'no layout changes');
  }
});

test('frictionPenaltyReset refuses a non-boolean and a custom solve module', async () => {
  const f = fakeDevice(8);
  for (const bad of [1, 'true', null]) {
    await assert.rejects(World.create({ device: f.device, maxBodies: 4, frictionPenaltyReset: bad as never }), /World\.create: frictionPenaltyReset must be true or false/, String(bad));
  }
  assert.throws(() => new GpuSolver3D(f.device, new Solver(), { frictionPenaltyReset: true, shaders: { solve: solveWGSL } }), /frictionPenaltyReset needs the built-in solve shaders/);
});
