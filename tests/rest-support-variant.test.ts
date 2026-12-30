// The rest start for held-up bodies only (STE-4395, src/avbd3d/gpu/wgsl-rest-support.ts, World `startAtRestHeldUp`), as
// text on a recording fake device (no GPU, no shader compilation):
//   - every built-in solve module holding warmStartBodies rewrites its rest limit once, and nothing else changes but
//     the function it calls; a missing anchor throws; it composes with the rigid-only and moving-support rewrites;
//   - a World without the option, or with false, compiles exactly the default's modules; true gives warmStartBodies its
//     own module and a group that holds contacts, adj and manifolds, and leaves the other modules the default's;
//   - 'loose' differs from true only inside heldUp: particles, bodies with a joint or an element and weightless bodies
//     answer true there, which is the default's rule;
//   - what the option refuses.
// GPU behaviour is tests-gpu/rest-support.gpu.test.ts.

import assert from 'node:assert/strict';
import { test } from 'node:test';
import { movingSupportWGSL } from '../src/avbd3d/gpu/wgsl-moving-support.ts';
import { restStartRigidWGSL } from '../src/avbd3d/gpu/wgsl-rest-start.ts';
import { REST_SUPPORT_REWRITE, restSupportWGSL } from '../src/avbd3d/gpu/wgsl-rest-support.ts';
import { sensorProofSolveWGSL, solveBodyAuxWGSL, solveWGSL } from '../src/avbd3d/gpu/wgsl-solve.ts';
import { World, type WorldOptions } from '../src/lib/world.ts';
import { fakeDevice } from './helpers/fake-gpu-log.ts';

const count = (code: string, s: string) => code.split(s).length - 1;
const { from: LIMIT, to: HELD } = REST_SUPPORT_REWRITE;

test('every solve module holding warmStartBodies rewrites its rest limit once, and nothing else changes', () => {
  assert.equal(HELD, 'bodies[i].moment.w < REST_SPEED && heldUp(i, g)');
  for (const [name, code] of [['solveWGSL', solveWGSL], ['solveBodyAuxWGSL', solveBodyAuxWGSL], ['sensorProofSolveWGSL', sensorProofSolveWGSL]]) {
    assert.equal(count(code, HELD), 0, `${name}: the default's text`);
    const v = restSupportWGSL(code);
    assert.equal(count(v, HELD), 1, name);
    const added = v.indexOf('\n// Held up (./wgsl-rest-support.ts)');
    assert.equal(v.slice(0, added).replace(HELD, LIMIT), code, `${name}: nothing else changed`);
    assert.equal(count(v.slice(added), 'fn '), 1, `${name}: one function added`);
    const all = movingSupportWGSL(restSupportWGSL(restStartRigidWGSL(code)));
    assert.ok(all.includes(`${HELD} && bodies[i].angVel.w != -1.0;`) && all.includes('!onMovingSupport(i)'), `${name}: composes with the other rest rewrites`);
  }
  assert.throws(() => restSupportWGSL('fn main() {}'), /restSupportWGSL: the solve module holds warmStartBodies' rest limit 0 times/);
});

test("'loose' keeps the default's rule for particles, joints, elements and no gravity, and is otherwise true's text", () => {
  const all = restSupportWGSL(solveWGSL), loose = restSupportWGSL(solveWGSL, true);
  const back = loose
    .replace('if (bodies[i].size.w <= 0.0) { return false; }\n  if (g == 0.0 || bodies[i].angVel.w == -1.0) { return true; }', 'if (bodies[i].size.w <= 0.0 || g == 0.0) { return false; }')
    .replace('if (id < params.jointCount) { return true; }', 'if (id < params.jointCount) { continue; }')
    .replace('if (m >= arrayLength(&manifolds)) { return true; }', 'if (m >= arrayLength(&manifolds)) { continue; }');
  assert.notEqual(loose, all);
  assert.equal(back, all);
});

async function scene(extra: Partial<WorldOptions>) {
  const f = fakeDevice(8);
  const world = await World.create({ device: f.device, maxBodies: 8, ...extra });
  world.addBox({ size: [10, 1, 10], position: [0, -0.5, 0], fixed: true });
  world.addBox({ size: [0.3, 0.3, 0.3], position: [0, 1.25, 0] });
  world.step();
  world.destroy();
  return { modules: f.log.filter((l) => l.startsWith('module ')), log: f.log };
}

test("absent and false compile the default's modules; true changes warmStartBodies' module alone", async () => {
  for (const startAtRestMovingSupport of [false, true]) {
    const off = await scene({ startAtRestMovingSupport });
    assert.ok(off.modules.every((code) => !code.includes(HELD)));
    assert.deepEqual((await scene({ startAtRestMovingSupport, startAtRestHeldUp: false })).log, off.log, 'false: what the default makes');
    const on = await scene({ startAtRestMovingSupport, startAtRestHeldUp: true });
    const own = on.modules.filter((code) => code.includes(HELD));
    assert.equal(own.length, 1, 'one module: warmStartBodies');
    const loose = (await scene({ startAtRestMovingSupport, startAtRestHeldUp: 'loose' })).modules;
    assert.equal(loose.filter((code) => code.includes(HELD) && code.includes('if (id < params.jointCount) { return true; }')).length, 1, "'loose': its own warmStartBodies");
    assert.deepEqual(loose.filter((code) => !code.includes(HELD)), on.modules.filter((code) => !code.includes(HELD)), "'loose': the other modules are the same");
    assert.equal(own[0].includes('!onMovingSupport(i)'), startAtRestMovingSupport);
    assert.deepEqual(on.modules.filter((code) => !code.includes(HELD)), off.modules.filter((code) => !(startAtRestMovingSupport && code.includes('onMovingSupport'))), "the other modules are the default's");
  }
});

test('World.create refuses a startAtRestHeldUp that is not true, false or loose', async () => {
  const f = fakeDevice(8);
  for (const bad of [1, 'true', 'rigid', null]) await assert.rejects(World.create({ device: f.device, maxBodies: 4, startAtRestHeldUp: bad as never }), /World\.create: startAtRestHeldUp must be true, false or 'loose'/, String(bad));
});
