// The contact-stability variants of the solve module (STE-3702, src/avbd3d/gpu/wgsl-stability.ts, docs/API.md
// "Update guard") on a recording fake device (tests/helpers/fake-gpu-log.ts; no GPU, no shader compilation):
//   - a World or GpuSolver3D with `stability` absent, {} or { updateGuard: false } makes, writes, compiles and
//     dispatches exactly what it does without the option (the module-text fingerprint tests elsewhere pin that to
//     origin/main), while layout.ts BODY_UPDATE_GUARD is off;
//   - with updateGuard on, the log differs in solve module texts only, each the default's with the guard's lines added
//     after finishBody's update (or before it with position precision), and nothing else;
//   - what the option refuses.
// GPU behaviour is in tests-gpu/update-guard.gpu.test.ts.

import assert from 'node:assert/strict';
import { test } from 'node:test';
import { BODY_UPDATE_GUARD } from '../src/avbd3d/gpu/layout.ts';
import { checkStability, stabilityWGSL } from '../src/avbd3d/gpu/wgsl-stability.ts';
import { nativeSensorSolveWGSL, sensorProofSolveWGSL, solveBodyAuxWGSL, solveWGSLFor } from '../src/avbd3d/gpu/wgsl-solve.ts';
import { positionPrecisionWGSL } from '../src/avbd3d/gpu/wgsl-position-precision.ts';
import { World, type WorldOptions } from '../src/lib/world.ts';
import { fakeDevice } from './helpers/fake-gpu-log.ts';

/** A World with boxes, a sphere, joints and a hinge, stepped a few times; the whole recorded log. */
async function world(extra: Partial<WorldOptions>): Promise<string[]> {
  const f = fakeDevice();
  const w = await World.create({ device: f.device, maxBodies: 64, ...extra });
  w.addBox({ size: [10, 1, 10], position: [0, -0.5, 0], fixed: true });
  const boxes = [0, 1, 2].map((i) => w.addBox({ size: [0.5, 0.5, 0.5], position: [i * 0.6, 0.3, 0] })!);
  w.addSphere({ radius: 0.2, position: [0, 1, 1] });
  w.addJoint(boxes[0], boxes[1], { anchorA: [0.3, 0, 0], anchorB: [-0.3, 0, 0] });
  w.step();
  w.addJoint(boxes[1], boxes[2], { type: 'hinge', anchorA: [0.3, 0, 0], anchorB: [-0.3, 0, 0], axisA: [0, 0, 1] });
  w.step();
  w.update(2 / 60);
  w.destroy();
  return f.log;
}

const GUARD_LINES = '  if (!saneUpdate(bodies[i].pos.xyz - pos.xyz, bodies[i].rot)) {\n    bodies[i].pos = pos;\n    bodies[i].rot = rot;\n  }\n';

test('stability absent, {} or updateGuard false is the option\'s absence (BODY_UPDATE_GUARD off)', async () => {
  assert.equal(BODY_UPDATE_GUARD, false);
  assert.equal(checkStability(undefined, 't'), null);
  assert.equal(checkStability({}, 't'), null);
  assert.equal(checkStability({ updateGuard: false }, 't'), null);
  for (const code of [solveBodyAuxWGSL, sensorProofSolveWGSL, nativeSensorSolveWGSL, solveWGSLFor('rigid', true, false, true)]) assert.equal(stabilityWGSL(code, null), code);
  const plain = await world({});
  for (const stability of [{}, { updateGuard: false }]) assert.deepEqual(await world({ stability }), plain);
});

test('updateGuard: only the solve module texts change, each by the guard\'s lines after finishBody\'s update', async () => {
  const plain = await world({});
  const guarded = await world({ stability: { updateGuard: true } });
  assert.equal(guarded.length, plain.length);
  let solveModules = 0;
  guarded.forEach((entry, k) => {
    if (entry === plain[k]) return;
    assert.ok(entry.startsWith('module ') && plain[k].startsWith('module '), `entry ${k} is a module: ${entry.slice(0, 60)}`);
    const code = plain[k].slice(7);
    assert.equal(entry.slice(7), stabilityWGSL(code, { updateGuard: true }));
    assert.ok(entry.includes(GUARD_LINES) && entry.includes('fn saneUpdate('));
    // The default text with the guard's lines and its function taken out
    assert.equal(entry.slice(7).replace(GUARD_LINES, '').split('\n// Update guard (wgsl-stability.ts)')[0], code);
    solveModules++;
  });
  assert.ok(solveModules >= 2, `${solveModules} solve modules guarded (rigid, then with the hinge)`);
});

test('updateGuard with position precision tests the update before writing it', () => {
  const code = stabilityWGSL(positionPrecisionWGSL(solveBodyAuxWGSL, 'compensated'), { updateGuard: true });
  assert.ok(code.includes('  // dx = -A⁻¹ rhs (Eq. 4)\n  if (!saneUpdate(vec3f(v1, v2, v3), qadd(rot, -vec3f(w1, w2, w3)))) { return; }\n'));
  assert.ok(!code.includes(GUARD_LINES));
});

test('what stability refuses', async () => {
  assert.throws(() => checkStability(3 as never, 'World.create'), /World.create: stability must be an object/);
  assert.throws(() => checkStability({ updateGuard: 1 as never }, 'World.create'), /stability.updateGuard must be boolean/);
  await assert.rejects(World.create({ device: fakeDevice().device, maxBodies: 8, stability: { updateGuard: 'yes' as never } }), /World.create: stability.updateGuard must be boolean/);
});
