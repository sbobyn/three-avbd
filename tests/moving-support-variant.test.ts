// startAtRestMovingSupport (STE-3761, src/avbd3d/gpu/wgsl-moving-support.ts, World `startAtRestMovingSupport`), as text
// on a recording fake device (no GPU, no shader compilation):
//   - every built-in solve module holding warmStartBodies rewrites its rest test once and adds onMovingSupport, and
//     nothing else changes; a missing anchor throws;
//   - a World without the option compiles and binds none of it; with it, one module more (warmStartBodies' own), the
//     other modules the default's, and warmStartBodies' group holds four storage buffers;
//   - what the option refuses.
// That a default World makes and compiles exactly what main did is held by the module pins and fingerprints this
// change leaves as they were. GPU behaviour is tests-gpu/moving-support.gpu.test.ts.

import assert from 'node:assert/strict';
import { test } from 'node:test';
import { movingSupportWGSL } from '../src/avbd3d/gpu/wgsl-moving-support.ts';
import { sensorProofSolveWGSL, solveBodyAuxWGSL, solveWGSL, solveWGSLFor, type DistanceCode } from '../src/avbd3d/gpu/wgsl-solve.ts';
import { World, type WorldOptions } from '../src/lib/world.ts';
import { fakeDevice } from './helpers/fake-gpu-log.ts';

const count = (code: string, s: string) => code.split(s).length - 1;
const AT_REST = '  let atRest = (params.flags & FLAG_START_AT_REST) != 0u && slow;\n';
const MOVING = '  let atRest = (params.flags & FLAG_START_AT_REST) != 0u && slow && !onMovingSupport(i);\n';

test('every solve module holding warmStartBodies rewrites its rest test once, and nothing else changes', () => {
  const modules: [string, string][] = [['solveWGSL', solveWGSL], ['solveBodyAuxWGSL', solveBodyAuxWGSL], ['sensorProofSolveWGSL', sensorProofSolveWGSL]];
  for (const distance of ['none', 'particles', 'rigid'] as DistanceCode[]) for (const hinge of [false, true]) for (const sensors of [false, true]) for (const swingTwist of [false, true]) {
    modules.push([`solveWGSLFor ${distance} hinge ${hinge} sensors ${sensors} swingTwist ${swingTwist}`, solveWGSLFor(distance, hinge, sensors, swingTwist)]);
  }
  for (const [name, code] of modules) {
    assert.equal(count(code, AT_REST), 1, name);
    assert.ok(!code.includes('onMovingSupport'), `${name}: the default's text`);
    const v = movingSupportWGSL(code);
    assert.equal(count(v, MOVING), 1, name);
    assert.equal(count(v, 'fn onMovingSupport(i: u32) -> bool {'), 1, name);
    const back = v.split('\n// Moving support (./wgsl-moving-support.ts)')[0].replace(MOVING, AT_REST);
    assert.equal(back, code, `${name}: nothing else changed`);
  }
  assert.throws(() => movingSupportWGSL('fn main() {}'), /movingSupportWGSL: the solve module holds warmStartBodies' rest test 0 times/);
});

/** A floor, a fixed platform and a box on it, two steps: what is compiled and bound. */
async function scene(extra: Partial<WorldOptions>) {
  const f = fakeDevice(8);
  const world = await World.create({ device: f.device, maxBodies: 8, ...extra });
  world.addBox({ size: [10, 1, 10], position: [0, -0.5, 0], fixed: true });
  const platform = world.addBox({ size: [2, 0.2, 2], position: [0, 1, 0], fixed: true })!;
  world.addBox({ size: [0.3, 0.3, 0.3], position: [0, 1.25, 0] });
  platform.moveTo([0.1, 1, 0]);
  world.step();
  world.step();
  world.destroy();
  return { modules: f.log.filter((l) => l.startsWith('module ')).map((l) => l.slice(7)), log: f.log, layouts: f.layouts };
}

// Title until 2026-12-08 (STE-3773, moving support default): 'a World without the option compiles and binds none of it; ...'
test('a World with the option off compiles and binds none of it; with it, warmStartBodies has a module and groups of its own', async () => {
  const off = await scene({ startAtRestMovingSupport: false }); // until 2026-12-08 (STE-3773, moving support default): scene({})
  assert.ok(off.modules.every((code) => !code.includes('onMovingSupport')));
  const integrateBinds = (log: string[]) => log.filter((l) => l.startsWith('bind integrate 3d ')).map((l) => l.slice('bind integrate 3d '.length).split(',').length);
  assert.deepEqual(integrateBinds(off.log), [3], 'one group: params, bodies, aux');
  const on = await scene({ startAtRestMovingSupport: true });
  // On by default since 2026-12-08 (STE-3773): a World without the option is the World with it
  assert.deepEqual((await scene({})).log, on.log, 'absent is on');
  const variants = on.modules.filter((code) => code.includes('onMovingSupport'));
  assert.equal(variants.length, 1, 'one module: warmStartBodies');
  assert.deepEqual(on.modules.filter((code) => !code.includes('onMovingSupport')), off.modules, 'the other modules are the default\'s');
  const binds = integrateBinds(on.log);
  assert.ok(binds.length >= 2 && binds.every((n) => n === 5), `its groups, one per contact parity: ${binds}`);
  assert.ok(on.log.some((l) => l === 'group 0 integrate 3d'), 'bound');
  const integrate = on.layouts.filter((l) => l.label === 'integrate 3d');
  assert.equal(integrate.length, 1);
  const storage = integrate[0].entries.filter((e) => e.buffer?.type !== 'uniform');
  assert.deepEqual(storage.map((e) => e.binding).sort((a, b) => a - b), [1, 5, 8, 9], 'bodies, adj, manifolds, aux');
});

test('World.create refuses a startAtRestMovingSupport that is not a boolean', async () => {
  const f = fakeDevice(8);
  for (const bad of [1, 'true', null]) {
    await assert.rejects(World.create({ device: f.device, maxBodies: 4, startAtRestMovingSupport: bad as never }), /World\.create: startAtRestMovingSupport must be true or false/, String(bad));
  }
});
