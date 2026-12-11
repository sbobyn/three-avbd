// particleGuess as a World option (STE-3657, src/avbd3d/gpu/wgsl-particle-guess.ts, World `particleGuess`), as text on a
// recording fake device (no GPU, no shader compilation):
//   - every built-in solve module holding warmStartBodies rewrites after its adaptive weight once, and nothing else
//     changes; a missing anchor throws; it composes with the rest-start and moving-support rewrites in either order;
//   - a World without the option, or with 'adaptive', compiles exactly the default's modules; 'inertial' compiles one
//     module more (warmStartBodies' own), the other modules the default's, on the group the default binds; with the
//     moving-support warm start (the World's default since 2026-12-08), which already has a module of its own, that
//     module gains the line and nothing else changes;
//   - what the option refuses.
// GPU behaviour is tests-gpu/particle-guess.gpu.test.ts.

import assert from 'node:assert/strict';
import { test } from 'node:test';
import { movingSupportWGSL } from '../src/avbd3d/gpu/wgsl-moving-support.ts';
import { INERTIAL_PARTICLE_GUESS_REWRITE, inertialParticleGuessWGSL } from '../src/avbd3d/gpu/wgsl-particle-guess.ts';
import { restStartRigidWGSL } from '../src/avbd3d/gpu/wgsl-rest-start.ts';
import { sensorProofSolveWGSL, solveBodyAuxWGSL, solveWGSL, solveWGSLFor, type DistanceCode } from '../src/avbd3d/gpu/wgsl-solve.ts';
import { World, type WorldOptions } from '../src/lib/world.ts';
import { fakeDevice } from './helpers/fake-gpu-log.ts';

const count = (code: string, s: string) => code.split(s).length - 1;
const { from: WEIGHT, to: INERTIAL } = INERTIAL_PARTICLE_GUESS_REWRITE;
const LINE = '  if (bodies[i].angVel.w == -1.0) { w = 1.0; }\n';

test('every solve module holding warmStartBodies gains the particle line once after its adaptive weight, and nothing else changes', () => {
  assert.equal(INERTIAL, WEIGHT + LINE);
  const modules: [string, string][] = [['solveWGSL', solveWGSL], ['solveBodyAuxWGSL', solveBodyAuxWGSL], ['sensorProofSolveWGSL', sensorProofSolveWGSL]];
  for (const distance of ['none', 'particles', 'rigid'] as DistanceCode[]) for (const hinge of [false, true]) for (const sensors of [false, true]) for (const swingTwist of [false, true]) {
    modules.push([`solveWGSLFor ${distance} hinge ${hinge} sensors ${sensors} swingTwist ${swingTwist}`, solveWGSLFor(distance, hinge, sensors, swingTwist)]);
  }
  for (const [name, code] of modules) {
    assert.equal(count(code, WEIGHT), 1, name);
    assert.equal(count(code, LINE), 0, `${name}: the default's text`);
    const v = inertialParticleGuessWGSL(code);
    assert.equal(count(v, INERTIAL), 1, name);
    assert.equal(v.replace(LINE, ''), code, `${name}: nothing else changed`);
    assert.equal(restStartRigidWGSL(v), inertialParticleGuessWGSL(restStartRigidWGSL(code)), `${name}: composes with the rest-start rewrite`);
    assert.equal(movingSupportWGSL(v), inertialParticleGuessWGSL(movingSupportWGSL(code)), `${name}: composes with the moving-support rewrite`);
  }
  assert.throws(() => inertialParticleGuessWGSL('fn main() {}'), /inertialParticleGuessWGSL: the solve module holds warmStartBodies' adaptive weight 0 times/);
});

/** A floor, a box and two particles, two steps: what is compiled and bound. */
async function scene(extra: Partial<WorldOptions>) {
  const f = fakeDevice(8);
  // startAtRestMovingSupport: false, so warmStartBodies shares the solve module by default (as tests/rest-start-variant.test.ts)
  const world = await World.create({ device: f.device, maxBodies: 8, maxParticles: 16, startAtRestMovingSupport: false, ...extra });
  world.addBox({ size: [10, 1, 10], position: [0, -0.5, 0], fixed: true });
  world.addBox({ size: [0.3, 0.3, 0.3], position: [0, 1.25, 0] });
  world.addParticles({ positions: [0, 2, 0, 0.1, 2, 0], masses: [0.1, 0.1], radius: 0.02 });
  world.step();
  world.step();
  world.destroy();
  return { modules: f.log.filter((l) => l.startsWith('module ')).map((l) => l.slice(7)), log: f.log };
}

test("absent and 'adaptive' compile the default's modules; 'inertial' gives warmStartBodies a module of its own", async () => {
  const off = await scene({});
  assert.ok(off.modules.every((code) => !code.includes(LINE)));
  const integrateBinds = (log: string[]) => log.filter((l) => l.startsWith('bind integrate 3d ')).map((l) => l.slice('bind integrate 3d '.length).split(',').length);
  const same = await scene({ particleGuess: 'adaptive' });
  assert.deepEqual(same.modules, off.modules, "'adaptive': the default's modules");
  const inertial = await scene({ particleGuess: 'inertial' });
  const variants = inertial.modules.filter((code) => code.includes(LINE));
  assert.equal(variants.length, 1, 'one module: warmStartBodies');
  assert.deepEqual(inertial.modules.filter((code) => !code.includes(LINE)), off.modules, "the other modules are the default's");
  assert.deepEqual(integrateBinds(inertial.log), integrateBinds(off.log), 'the same group');
  // With the rigid-only rest start (the hair scene's): still one warmStartBodies module, holding both rewrites
  const both = await scene({ particleGuess: 'inertial', startAtRest: 'rigid' });
  const bothVariants = both.modules.filter((code) => code.includes(LINE));
  assert.equal(bothVariants.length, 1);
  assert.ok(bothVariants[0].includes('bodies[i].angVel.w != -1.0'), 'the rest-start rewrite too');
  // With the World's default moving-support warm start: its module gains the line, nothing else changes
  const moving = await scene({ startAtRestMovingSupport: true });
  const movingInertial = await scene({ startAtRestMovingSupport: true, particleGuess: 'inertial' });
  assert.equal(movingInertial.modules.length, moving.modules.length);
  assert.deepEqual(movingInertial.modules.map((code) => code.replace(LINE, '')), moving.modules, 'only the line is new');
  assert.equal(movingInertial.modules.filter((code) => code.includes(LINE) && code.includes('onMovingSupport')).length, 1);
});

test("World.create refuses a particleGuess that is not 'adaptive' or 'inertial'", async () => {
  const f = fakeDevice(8);
  for (const bad of [1, true, 'full', null]) {
    await assert.rejects(World.create({ device: f.device, maxBodies: 4, particleGuess: bad as never }), /World\.create: particleGuess must be 'adaptive' or 'inertial'/, String(bad));
  }
});
