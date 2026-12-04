// The contact-stability variants of the solve module (STE-3702, src/avbd3d/gpu/wgsl-stability.ts, docs/API.md
// "Update guard") on a recording fake device (tests/helpers/fake-gpu-log.ts; no GPU, no shader compilation):
//   - a World or GpuSolver3D with `stability` absent, {} or { updateGuard: false } makes, writes, compiles and
//     dispatches exactly what it does without the option (the module-text fingerprint tests elsewhere pin that to
//     origin/main), while layout.ts BODY_UPDATE_GUARD is off;
//   - with updateGuard on, the log differs in solve module texts only, each the default's with the guard's lines added
//     after finishBody's update (or before it with position precision), and nothing else;
//   - trustRegion and contactPenaltyMass likewise change only the solve module texts: every use of finishBody's update
//     scaled by the trust region's factors (the move's and the turn's), and dualManifold's ramp capped per pair;
//   - what the option refuses.
// GPU behaviour is in tests-gpu/update-guard.gpu.test.ts and tests-gpu/launch.gpu.test.ts.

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

test('trustRegion and contactPenaltyMass: only the solve module texts change, by their rewrites', async () => {
  const plain = await world({});
  for (const stability of [{ trustRegion: { rotation: 0.25, translation: 0.5 } }, { contactPenaltyMass: 10 }, { updateGuard: true, trustRegion: { rotation: 0.25, translation: 0.5 }, contactPenaltyMass: 10 }]) {
    const changed = await world({ stability });
    assert.equal(changed.length, plain.length);
    let solveModules = 0;
    changed.forEach((entry, k) => {
      if (entry === plain[k]) return;
      assert.ok(entry.startsWith('module ') && plain[k].startsWith('module '), `entry ${k} is a module: ${entry.slice(0, 60)}`);
      assert.equal(entry.slice(7), stabilityWGSL(plain[k].slice(7), checkStability(stability, 't')));
      solveModules++;
    });
    assert.ok(solveModules >= 2, `${JSON.stringify(stability)}: ${solveModules} solve modules changed`);
  }
  // Written as before, then read back and rewritten scaled only when over the bound
  const trust = stabilityWGSL(solveBodyAuxWGSL, { trustRegion: { rotation: 0.25, translation: 0.5 } });
  const UPDATE = '  bodies[i].pos = vec4f(pos.xyz - vec3f(v1, v2, v3), pos.w);\n  bodies[i].rot = qadd(rot, -vec3f(w1, w2, w3));\n';
  assert.ok(trust.includes(`${UPDATE}  let moved = bodies[i].pos.xyz - pos.xyz;\n`) && trust.includes('  if (min(trust.x, trust.y) < 1.0) {\n    bodies[i].pos = vec4f(pos.xyz + moved * trust.x, pos.w);\n    bodies[i].rot = normalize(rot + (u - rot) * trust.y);\n  }\n}\n'));
  assert.equal(trust.split('\n// Trust region (wgsl-stability.ts)')[0].replace(/  let moved = [^]*?  }\n(?=}\n)/, ''), solveBodyAuxWGSL);
  assert.ok(trust.includes('min(vec2f(1.0), vec2f(0.5 * radius / max(length(d), 1e-30), 0.25 / max(turn, 1e-30)))'));
  // With the guard too: the trust region's lines, then the guard's
  const both = stabilityWGSL(solveBodyAuxWGSL, { updateGuard: true, trustRegion: { rotation: 0.25, translation: 0.5 } });
  assert.ok(both.includes(`  }\n${GUARD_LINES}}\n`) && both.indexOf('let moved') < both.indexOf('if (!saneUpdate('));
  // With position precision every use of the update in finishBody's tail is scaled
  const precise = stabilityWGSL(positionPrecisionWGSL(solveBodyAuxWGSL, 'compensated'), { trustRegion: { rotation: 0.25, translation: 0.5 } });
  const at = precise.indexOf('  let trust = trustScale(');
  const tail = precise.slice(precise.indexOf('\n', at), precise.indexOf('\n}\n', at));
  for (const [u, k] of [['vec3f(v1, v2, v3)', 'x'], ['vec3f(w1, w2, w3)', 'y']]) {
    assert.ok(tail.split(u).length > 1 && tail.split(u).length === tail.split(`(${u} * trust.${k})`).length, `every ${u} scaled`);
  }
  const capped = stabilityWGSL(solveBodyAuxWGSL, { contactPenaltyMass: 10 });
  assert.equal(capped.split('PENALTY_MAX').length, solveBodyAuxWGSL.split('PENALTY_MAX').length - 3 + 1);
  assert.ok(capped.includes('  let cap = contactPenaltyCap(A.index, B.index);\n') && capped.includes('clamp(10.0 * min(mA, mB) / (params.dt * params.dt), PENALTY_MIN, PENALTY_MAX)'));
});

test('what stability refuses', async () => {
  assert.throws(() => checkStability(3 as never, 'World.create'), /World.create: stability must be an object/);
  assert.throws(() => checkStability({ updateGuard: 1 as never }, 'World.create'), /stability.updateGuard must be boolean/);
  await assert.rejects(World.create({ device: fakeDevice().device, maxBodies: 8, stability: { updateGuard: 'yes' as never } }), /World.create: stability.updateGuard must be boolean/);
  for (const trustRegion of [{ rotation: 0, translation: 1 }, { rotation: 1, translation: Infinity }, { rotation: 1 }, 0.5]) {
    assert.throws(() => checkStability({ trustRegion: trustRegion as never }, 't'), /t: stability.trustRegion must be \{ rotation, translation \}, both finite numbers > 0/);
  }
  for (const contactPenaltyMass of [0, -1, NaN, 1e39, '10']) {
    assert.throws(() => checkStability({ contactPenaltyMass: contactPenaltyMass as never }, 't'), /t: stability.contactPenaltyMass must be a finite number > 0/);
  }
});
