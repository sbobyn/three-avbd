// sharedFrictionPenalty (STE-3787, src/avbd3d/gpu/wgsl-shared-friction.ts, World `sharedFrictionPenalty`), as text on a
// recording fake device (no GPU, no shader compilation), as tests/friction-cap-variant.test.ts does for the cap:
//   - in every built-in solve module the option rewrites dualManifold's two tangential ramp lines and nothing else; off,
//     the module itself; a module without those lines throws;
//   - a World without the option compiles none of it; with it, the same modules with only those lines changed, alone and
//     through other variants (one of which replaces the ramp's bound); no layout changes;
//   - what the option refuses.
// GPU behaviour is tests-gpu/shared-friction.gpu.test.ts.
import assert from 'node:assert/strict';
import { test } from 'node:test';
import { GpuSolver3D } from '../src/avbd3d/gpu/solver.ts';
import { sharedFrictionPenaltyWGSL } from '../src/avbd3d/gpu/wgsl-shared-friction.ts';
import { type DistanceCode, sensorProofSolveWGSL, solveBodyAuxWGSL, solveWGSL, solveWGSLFor } from '../src/avbd3d/gpu/wgsl-solve.ts';
import { Solver } from '../src/avbd3d/ref/solver.ts';
import { World, type WorldOptions } from '../src/lib/world.ts';
import { fakeDevice } from './helpers/fake-gpu-log.ts';

const SHARED = /      \/\/ Shared friction penalty [^\n]*\n      pen\.y = min\(max\(pen\.y, pen\.z\) \+ params\.betaLin \* length\(e\.C\.yz\), (\w+)\);\n      pen\.z = pen\.y;\n/g;
const count = (code: string) => [...code.matchAll(SHARED)].length;
const undo = (code: string) => code.replace(SHARED, '      pen.y = min(pen.y + params.betaLin * abs(e.C.y), $1);\n      pen.z = min(pen.z + params.betaLin * abs(e.C.z), $1);\n');

test('the option changes only the tangential ramp of every solve module', () => {
  const modules: [string, string][] = [['solveWGSL', solveWGSL], ['solveBodyAuxWGSL', solveBodyAuxWGSL], ['sensorProofSolveWGSL', sensorProofSolveWGSL]];
  for (const distance of ['none', 'particles', 'rigid'] as DistanceCode[]) for (const hinge of [false, true]) for (const sensors of [false, true]) for (const swingTwist of [false, true]) {
    modules.push([`solveWGSLFor ${distance} hinge ${hinge} sensors ${sensors} swingTwist ${swingTwist}`, solveWGSLFor(distance, hinge, sensors, swingTwist)]);
  }
  for (const [name, code] of modules) {
    assert.equal(sharedFrictionPenaltyWGSL(code, false), code, `${name}: off is the module itself`);
    const v = sharedFrictionPenaltyWGSL(code, true);
    assert.equal(count(v), 1, name);
    assert.equal(undo(v), code, `${name}: nothing else changed`);
  }
  assert.throws(() => sharedFrictionPenaltyWGSL('fn main() {}', true), /the solve module holds dualManifold's tangential ramp 0 times/);
});

/** A floor and a box given a slide, two steps: what is compiled and bound. */
async function scene(extra: Partial<WorldOptions>) {
  const f = fakeDevice(8);
  const world = await World.create({ device: f.device, maxBodies: 8, ...extra });
  world.addBox({ size: [10, 1, 10], position: [0, -0.5, 0], fixed: true });
  world.addBox({ size: [0.3, 0.3, 0.3], position: [0, 0.15, 0], velocity: [2, 0, 1] });
  world.step();
  world.step();
  world.destroy();
  return { modules: f.log.filter((l) => l.startsWith('module ')).map((l) => l.slice(7)), layouts: f.layouts };
}

test('a World without the option compiles none of it; with it, the same modules with only the ramp changed', async () => {
  for (const extra of [{}, { exactSpin: true, bodyFrameInertia: true, stability: { contactPenaltyMass: 10 } }, { frictionPenaltyCap: true }, { stickByForce: true }] as Partial<WorldOptions>[]) {
    const off = await scene(extra), on = await scene({ ...extra, sharedFrictionPenalty: true });
    assert.ok(off.modules.every((code) => count(code) === 0), 'off: none of it');
    assert.ok(on.modules.some((code) => count(code) === 1), 'the solve module carries it');
    assert.deepEqual(on.modules.map(undo), off.modules, `${JSON.stringify(extra)}: every module otherwise the default's`);
    assert.deepEqual(on.layouts, off.layouts, 'no layout changes');
  }
});

test('sharedFrictionPenalty refuses a non-boolean and a custom solve module', async () => {
  const f = fakeDevice(8);
  for (const bad of [1, 'true', null]) {
    await assert.rejects(World.create({ device: f.device, maxBodies: 4, sharedFrictionPenalty: bad as never }), /World\.create: sharedFrictionPenalty must be true or false/, String(bad));
  }
  assert.throws(() => new GpuSolver3D(f.device, new Solver(), { sharedFrictionPenalty: true, shaders: { solve: solveWGSL } }), /sharedFrictionPenalty needs the built-in solve shaders/);
});
