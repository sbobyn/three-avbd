// The contact-stability variants of the solve module (STE-3702, src/avbd3d/gpu/wgsl-stability.ts, docs/API.md
// "Update guard") on a recording fake device (tests/helpers/fake-gpu-log.ts; no GPU, no shader compilation):
//   - layout.ts BODY_UPDATE_GUARD is on (2026-12-04, lead-authorised: update guard and hull vertex contacts on by
//     default, STE-3702): `stability` absent or {} is { updateGuard: true }, and { updateGuard: false } makes, writes,
//     compiles and dispatches what the default did before (the module-text fingerprint tests elsewhere pin that to
//     their old values);
//   - with updateGuard on, the log differs from the opt-out's in solve module texts only, each the default's with the guard's lines added
//     after finishBody's update and at warmStartBodies' end (finishBody's before its update with position precision),
//     and nothing else; in a particle World the particle module too, by its guard's lines after finishParticle's
//     update (STE-3703);
//   - trustRegion and contactPenaltyMass likewise change only the solve module texts: every use of finishBody's update
//     scaled by the trust region's factors (the move's and the turn's), and dualManifold's ramp capped per pair;
//   - what the option refuses.
// GPU behaviour is in tests-gpu/update-guard.gpu.test.ts and tests-gpu/launch.gpu.test.ts.

import assert from 'node:assert/strict';
import { test } from 'node:test';
import { BODY_UPDATE_GUARD } from '../src/avbd3d/gpu/layout.ts';
import { checkStability, stabilityParticlesWGSL, stabilityWGSL } from '../src/avbd3d/gpu/wgsl-stability.ts';
import { nativeSensorSolveWGSL, sensorProofSolveWGSL, solveBodyAuxWGSL, solveWGSLFor } from '../src/avbd3d/gpu/wgsl-solve.ts';
import { positionPrecisionParticlesWGSL, positionPrecisionWGSL } from '../src/avbd3d/gpu/wgsl-position-precision.ts';
import { particleSolveWGSL } from '../src/avbd3d/gpu/wgsl-particles.ts';
import { World, type WorldOptions } from '../src/lib/world.ts';
import { fakeDevice } from './helpers/fake-gpu-log.ts';
import { INDIRECT } from './helpers/dispatch.ts';

/** A World with boxes, a sphere, joints and a hinge, stepped a few times; the whole recorded log. */
async function world(extra: Partial<WorldOptions>): Promise<string[]> {
  const f = fakeDevice();
// startAtRestMovingSupport: false pins the pre-2026-12-08 default (STE-3773, moving support default): the moving-support
  // copy of a solve module is rewritten after every other variant, so it is not stabilityWGSL of its twin's copy;
  // INDIRECT the pre-2026-12-11 dispatch encoding (STE-3690), whose direct variants are appended after the rewrites
  const w = await World.create({ device: f.device, maxBodies: 64, startAtRestMovingSupport: false, ...INDIRECT, ...extra });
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
// warmStartBodies' (STE-3703): the prediction read back, the body put back to its step-start pose and target
const WARM_GUARD_LINES =
  '  if (!saneUpdate(bodies[i].inertialPos.xyz - pos.xyz, bodies[i].inertialRot) || !saneUpdate(bodies[i].pos.xyz - pos.xyz, bodies[i].rot)) {\n' +
  '    bodies[i].pos = pos;\n    bodies[i].rot = rot;\n    bodies[i].inertialPos = vec4f(pos.xyz, bodies[i].inertialPos.w);\n    bodies[i].inertialRot = rot;\n  }\n';

// 2026-12-04, lead-authorised: update guard and hull vertex contacts on by default, STE-3702. This test was
// "stability absent, {} or updateGuard false is the option's absence (BODY_UPDATE_GUARD off)", asserting
// BODY_UPDATE_GUARD false, checkStability(undefined) and checkStability({}) null, and every World below equal to
// world({}); { updateGuard: false } is now what absent was.
test('stability absent or {} is updateGuard on (BODY_UPDATE_GUARD on); updateGuard false is the opt-out', async () => {
  assert.equal(BODY_UPDATE_GUARD, true);
  assert.deepEqual(checkStability(undefined, 't'), { updateGuard: true });
  assert.deepEqual(checkStability({}, 't'), { updateGuard: true });
  assert.equal(checkStability({ updateGuard: false }, 't'), null);
  for (const code of [solveBodyAuxWGSL, sensorProofSolveWGSL, nativeSensorSolveWGSL, solveWGSLFor('rigid', true, false, true)]) assert.equal(stabilityWGSL(code, null), code);
  const guarded = await world({ stability: { updateGuard: true } });
  for (const stability of [undefined, {}]) assert.deepEqual(await world(stability ? { stability } : {}), guarded);
  assert.notDeepEqual(await world({ stability: { updateGuard: false } }), guarded);
});

test('updateGuard: only the solve module texts change, each by the guard\'s lines after finishBody\'s update', async () => {
  // The opt-out against the default (2026-12-04, STE-3702: was world({}) against { updateGuard: true })
  const plain = await world({ stability: { updateGuard: false } });
  const guarded = await world({});
  assert.equal(guarded.length, plain.length);
  let solveModules = 0;
  guarded.forEach((entry, k) => {
    if (entry === plain[k]) return;
    assert.ok(entry.startsWith('module ') && plain[k].startsWith('module '), `entry ${k} is a module: ${entry.slice(0, 60)}`);
    const code = plain[k].slice(7);
    assert.equal(entry.slice(7), stabilityWGSL(code, { updateGuard: true }));
    assert.ok(entry.includes(GUARD_LINES) && entry.includes(`    bodies[i].rot = qadd(rot, angVel * dt);\n  }\n${WARM_GUARD_LINES}}\n`) && entry.includes('fn saneUpdate('));
    // The default text with the guard's lines and its function taken out
    assert.equal(entry.slice(7).replace(GUARD_LINES, '').replace(WARM_GUARD_LINES, '').split('\n// Update guard (wgsl-stability.ts)')[0], code);
    solveModules++;
  });
  assert.ok(solveModules >= 2, `${solveModules} solve modules guarded (rigid, then with the hinge)`);
});

test('updateGuard with position precision tests the update before writing it', () => {
  const code = stabilityWGSL(positionPrecisionWGSL(solveBodyAuxWGSL, 'compensated'), { updateGuard: true });
  assert.ok(code.includes('  // dx = -A⁻¹ rhs (Eq. 4)\n  if (!saneUpdate(vec3f(v1, v2, v3), qadd(rot, -vec3f(w1, w2, w3)))) { return; }\n'));
  assert.ok(!code.includes(GUARD_LINES));
});

test('updateGuard in a particle World: the particle module changes too, by its guard\'s lines after finishParticle\'s update (STE-3703)', async () => {
  const run = async (stability?: object) => {
    const f = fakeDevice();
    // startAtRestMovingSupport: false pins the pre-2026-12-08 default (STE-3773, moving support default): the moving-support
    // copy of a solve module is rewritten after every other variant, so it is not stabilityWGSL of its twin's copy;
    // INDIRECT the pre-2026-12-11 dispatch encoding (STE-3690), whose direct variants are appended after the rewrites
    const w = await World.create({ device: f.device, maxBodies: 16, maxParticles: 16, startAtRestMovingSupport: false, ...INDIRECT, ...(stability ? { stability } : {}) });
    w.addBox({ size: [4, 0.2, 4], position: [0, -0.1, 0], fixed: true });
    const set = w.addParticles({ positions: [0, 1, 0, 0.2, 1, 0, 0.4, 1, 0], radius: 0.05 })!;
    w.addDistanceConstraints(set, [[0, 1], [1, 2]], { stiffness: 1e4 });
    w.step();
    w.step();
    w.destroy();
    return f.log;
  };
  // The opt-out against the default (2026-12-04, STE-3702: was run() against { updateGuard: true })
  const plain = await run({ updateGuard: false });
  const guarded = await run();
  assert.equal(guarded.length, plain.length);
  const PARTICLE_GUARD = '  bodies[i].pos = vec4f(pos.xyz - vec3f(v1, v2, v3), pos.w);\n  if (!saneUpdate(bodies[i].pos.xyz - pos.xyz, vec4f(0.0, 0.0, 0.0, 1.0))) {\n    bodies[i].pos = pos;\n  }\n}\n';
  let particles = 0, solves = 0;
  guarded.forEach((entry, k) => {
    if (entry === plain[k]) return;
    assert.ok(entry.startsWith('module ') && plain[k].startsWith('module '), `entry ${k} is a module: ${entry.slice(0, 60)}`);
    const code = plain[k].slice(7);
    if (code.includes('fn finishParticle(')) {
      assert.equal(entry.slice(7), stabilityParticlesWGSL(code, { updateGuard: true }));
      assert.ok(entry.includes(PARTICLE_GUARD));
      particles++;
    } else {
      assert.equal(entry.slice(7), stabilityWGSL(code, { updateGuard: true }));
      solves++;
    }
  });
  assert.ok(particles >= 1 && solves >= 1, `${particles} particle and ${solves} solve modules guarded`);
  assert.equal(stabilityParticlesWGSL(particleSolveWGSL, null), particleSolveWGSL);
  assert.equal(stabilityParticlesWGSL(particleSolveWGSL, { trustRegion: { rotation: 0.25, translation: 0.25 } }), particleSolveWGSL);
  // With position precision: the particle's update and the body's prediction tested before anything is written
  const precise = stabilityParticlesWGSL(positionPrecisionParticlesWGSL(particleSolveWGSL, 'compensated'), { updateGuard: true });
  assert.ok(precise.includes('  if (!saneUpdate(vec3f(v1, v2, v3), vec4f(0.0, 0.0, 0.0, 1.0))) { return; }\n  let pos = bodies[i].pos;\n  var hi = pos.xyz;\n'));
  const warm = stabilityWGSL(positionPrecisionWGSL(solveBodyAuxWGSL, 'compensated'), { updateGuard: true });
  assert.ok(warm.includes("    bodies[i].inertialPos = vec4f(vec3f(0.0), bodies[i].inertialPos.w);\n  }\n  if (!saneUpdate(select(bodies[i].pos.xyz - pos.xyz, bodies[i].vel.xyz, dynamic), bodies[i].inertialRot)"));
  assert.ok(!warm.includes(WARM_GUARD_LINES));
});

test('trustRegion and contactPenaltyMass: only the solve module texts change, by their rewrites', async () => {
  // Against the guard's opt-out (2026-12-04, STE-3702: was world({})); each stability below has the guard by default
  const plain = await world({ stability: { updateGuard: false } });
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
  assert.ok(both.includes(`  }\n${GUARD_LINES}}\n`) && both.indexOf('let moved') < both.indexOf(GUARD_LINES));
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
