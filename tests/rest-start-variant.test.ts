// startAtRest as a World option (STE-3773, src/avbd3d/gpu/wgsl-rest-start.ts, World `startAtRest`), as text on a
// recording fake device (no GPU, no shader compilation):
//   - every built-in solve module holding warmStartBodies rewrites its slow test once, and nothing else changes; a
//     missing anchor throws; it composes with the moving-support rewrite in either order;
//   - a World without the option, or with `true` or `false`, compiles exactly the default's modules; `false` clears
//     the solver's startAtRest parameter; `'rigid'` compiles one module more (warmStartBodies' own), the other
//     modules the default's, on the group the default binds;
//   - what the option refuses.
// That a default World makes and compiles exactly what main did is held by the module pins and fingerprints this
// change leaves as they were. GPU behaviour is tests-gpu/rest-start.gpu.test.ts.

import assert from 'node:assert/strict';
import { test } from 'node:test';
import { movingSupportWGSL } from '../src/avbd3d/gpu/wgsl-moving-support.ts';
import { REST_START_RIGID_REWRITE, restStartRigidWGSL } from '../src/avbd3d/gpu/wgsl-rest-start.ts';
import { sensorProofSolveWGSL, solveBodyAuxWGSL, solveWGSL, solveWGSLFor, type DistanceCode } from '../src/avbd3d/gpu/wgsl-solve.ts';
import { World, type WorldOptions } from '../src/lib/world.ts';
import { fakeDevice } from './helpers/fake-gpu-log.ts';

const count = (code: string, s: string) => code.split(s).length - 1;
const { from: SLOW, to: RIGID } = REST_START_RIGID_REWRITE;

test('every solve module holding warmStartBodies rewrites its slow test once, and nothing else changes', () => {
  assert.equal(RIGID, '  let slow = length(vel.xyz) + length(angVel) * bodies[i].moment.w < REST_SPEED && bodies[i].angVel.w != -1.0;\n');
  const modules: [string, string][] = [['solveWGSL', solveWGSL], ['solveBodyAuxWGSL', solveBodyAuxWGSL], ['sensorProofSolveWGSL', sensorProofSolveWGSL]];
  for (const distance of ['none', 'particles', 'rigid'] as DistanceCode[]) for (const hinge of [false, true]) for (const sensors of [false, true]) for (const swingTwist of [false, true]) {
    modules.push([`solveWGSLFor ${distance} hinge ${hinge} sensors ${sensors} swingTwist ${swingTwist}`, solveWGSLFor(distance, hinge, sensors, swingTwist)]);
  }
  for (const [name, code] of modules) {
    assert.equal(count(code, SLOW), 1, name);
    assert.equal(count(code, RIGID), 0, `${name}: the default's text`);
    const v = restStartRigidWGSL(code);
    assert.equal(count(v, RIGID), 1, name);
    assert.equal(v.replace(RIGID, SLOW), code, `${name}: nothing else changed`);
    assert.equal(movingSupportWGSL(v), restStartRigidWGSL(movingSupportWGSL(code)), `${name}: composes with the moving-support rewrite`);
  }
  assert.throws(() => restStartRigidWGSL('fn main() {}'), /restStartRigidWGSL: the solve module holds warmStartBodies' slow test 0 times/);
});

/** A floor, a box and a strip of cloth, two steps: what is compiled and bound, and the solver's parameter. */
async function scene(extra: Partial<WorldOptions>) {
  const f = fakeDevice(8);
  // startAtRestMovingSupport: false pins the pre-2026-12-08 default (STE-3773, moving support default); the arm with both passes true
  const world = await World.create({ device: f.device, maxBodies: 8, maxParticles: 16, startAtRestMovingSupport: false, ...extra });
  world.addBox({ size: [10, 1, 10], position: [0, -0.5, 0], fixed: true });
  world.addBox({ size: [0.3, 0.3, 0.3], position: [0, 1.25, 0] });
  world.addParticles({ positions: [0, 2, 0, 0.1, 2, 0], masses: [0.1, 0.1], radius: 0.02 });
  world.step();
  world.step();
  const startAtRest = world.solver.params.startAtRest;
  world.destroy();
  return { modules: f.log.filter((l) => l.startsWith('module ')).map((l) => l.slice(7)), log: f.log, startAtRest };
}

test("absent, true and false compile the default's modules; 'rigid' gives warmStartBodies a module of its own", async () => {
  const off = await scene({});
  assert.equal(off.startAtRest, true);
  assert.ok(off.modules.every((code) => !code.includes(RIGID)));
  const integrateBinds = (log: string[]) => log.filter((l) => l.startsWith('bind integrate 3d ')).map((l) => l.slice('bind integrate 3d '.length).split(',').length);
  for (const value of [true, false]) {
    const same = await scene({ startAtRest: value });
    assert.deepEqual(same.modules, off.modules, `startAtRest ${value}: the default's modules`);
    assert.equal(same.startAtRest, value);
  }
  const rigid = await scene({ startAtRest: 'rigid' });
  assert.equal(rigid.startAtRest, true, 'the rule stays on for rigid bodies');
  const variants = rigid.modules.filter((code) => code.includes(RIGID));
  assert.equal(variants.length, 1, 'one module: warmStartBodies');
  assert.equal(count(variants[0], SLOW), 0);
  assert.deepEqual(rigid.modules.filter((code) => !code.includes(RIGID)), off.modules, "the other modules are the default's");
  assert.deepEqual(integrateBinds(rigid.log), integrateBinds(off.log), 'the same group');
  // With the moving-support variant: still one warmStartBodies module, holding both rewrites
  const both = await scene({ startAtRest: 'rigid', startAtRestMovingSupport: true });
  const bothVariants = both.modules.filter((code) => code.includes(RIGID));
  assert.equal(bothVariants.length, 1);
  assert.ok(bothVariants[0].includes('onMovingSupport'));
});

test("World.create refuses a startAtRest that is not true, false or 'rigid'", async () => {
  const f = fakeDevice(8);
  for (const bad of [1, 'true', 'particles', null]) {
    await assert.rejects(World.create({ device: f.device, maxBodies: 4, startAtRest: bad as never }), /World\.create: startAtRest must be true, false or 'rigid'/, String(bad));
  }
});
