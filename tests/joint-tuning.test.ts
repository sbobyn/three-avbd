// Opt-in joint tuning (STE-3697, src/avbd3d/gpu/wgsl-joint-tuning.ts): the options it takes and
// refuses, and the text of the tuned solve modules: no tuning is the default module byte for byte,
// and each tuning changes exactly the lines it names (undoing them gives the default back). The
// World's side is in tests/world-hinge.test.ts; GPU behaviour in tests-gpu/joint-tuning.gpu.test.ts.

import assert from 'node:assert/strict';
import { test } from 'node:test';
import { checkJointTuning, tuneJointsWGSL } from '../src/avbd3d/gpu/wgsl-joint-tuning.ts';
import { nativeSensorSolveWGSL, sensorProofSolveWGSL, solveBodyAuxWGSL, solveWGSLFor } from '../src/avbd3d/gpu/wgsl-solve.ts';

/** Every built-in solve module a solver may compile (and tune). */
function builtIns(): [string, string][] {
  const out: [string, string][] = [['solveBodyAuxWGSL', solveBodyAuxWGSL], ['sensorProofSolveWGSL', sensorProofSolveWGSL], ['nativeSensorSolveWGSL', nativeSensorSolveWGSL]];
  for (const distance of ['none', 'particles', 'rigid'] as const) {
    for (const hinge of [false, true]) {
      for (const sensorProof of [false, true]) out.push([`solveWGSLFor(${distance}, ${hinge}, ${sensorProof})`, solveWGSLFor(distance, hinge, sensorProof)]);
    }
  }
  return out;
}

const count = (s: string, sub: string): number => s.split(sub).length - 1;

test('joint tuning: what it takes and refuses', () => {
  assert.equal(checkJointTuning(undefined, 'x'), null);
  assert.equal(checkJointTuning(null, 'x'), null);
  assert.equal(checkJointTuning({}, 'x'), null);
  assert.equal(checkJointTuning({ loadPenalty: 0 }, 'x'), null, 'a zero load penalty changes nothing');
  const t = checkJointTuning({ alpha: 0.9, loadPenalty: 2 }, 'x')!;
  assert.deepEqual({ ...t }, { alpha: 0.9, loadPenalty: 2 });
  assert.ok(Object.isFrozen(t));
  assert.deepEqual({ ...checkJointTuning({ alpha: 0 }, 'x') }, { alpha: 0 });
  assert.deepEqual({ ...checkJointTuning({ alpha: 1 }, 'x') }, { alpha: 1 });
  for (const alpha of [-0.01, 1.01, NaN, Infinity, '0.9', null]) {
    assert.throws(() => checkJointTuning({ alpha } as never, 'World.create'), /World\.create: joints\.alpha must be a number in \[0, 1\]/, String(alpha));
  }
  for (const loadPenalty of [-1, NaN, Infinity, 1e39, '1', null]) {
    assert.throws(() => checkJointTuning({ loadPenalty } as never, 'World.create'), /World\.create: joints\.loadPenalty must be a finite number >= 0/, String(loadPenalty));
  }
  assert.throws(() => checkJointTuning(1 as never, 'World.create'), /joints must be an object/);
  // limitFloor (2026-12-04, STE-3702)
  assert.equal(checkJointTuning({ limitFloor: 0 }, 'x'), null, 'a zero limit floor changes nothing');
  assert.deepEqual({ ...checkJointTuning({ limitFloor: 0.25 }, 'x') }, { limitFloor: 0.25 });
  for (const limitFloor of [-1, NaN, Infinity, 1e39, '1', null]) {
    assert.throws(() => checkJointTuning({ limitFloor } as never, 'World.create'), /World\.create: joints\.limitFloor must be a finite number >= 0/, String(limitFloor));
  }
});

test('joint tuning: none is the default module, byte for byte', () => {
  for (const [name, code] of builtIns()) assert.equal(tuneJointsWGSL(code, null), code, name);
});

test('joint tuning: alpha replaces the step α in the joint and hinge rows only', () => {
  const t = checkJointTuning({ alpha: 0.9 }, 'test');
  for (const [name, code] of builtIns()) {
    const tuned = tuneJointsWGSL(code, t);
    assert.ok(tuned.includes('const JOINT_ALPHA: f32 = 0.8999999761581421;'), name);
    assert.equal(count(tuned, 'let decay = params.alpha * params.gamma;'), 0, `${name}: no joint warm start keeps the step α`);
    assert.equal(count(tuned, 'let decay = JOINT_ALPHA * params.gamma;'), code.includes('fn warmStartHinge(') ? 2 : 1, name);
    assert.equal(count(tuned, '  let alpha = JOINT_ALPHA;\n  var penLin'), code.includes('fn dualHinge(') ? 2 : 1, `${name}: dualJoint (and dualHinge)`);
    // Contacts, distance elements and the particle primal keep the step's α
    assert.equal(count(tuned, 'pc.alpha'), count(code, 'pc.alpha') - count(code, '  let alpha = pc.alpha;\n  var penLin'), name);
    assert.equal(count(tuned, 'k.lamLin.x * (params.alpha * params.gamma)'), count(code, 'k.lamLin.x * (params.alpha * params.gamma)'), `${name}: distance warm start`);
    if (code.includes('addDistance(acc, j, alpha, i);')) assert.ok(tuned.includes('addDistance(acc, j, stepAlpha, i);'), `${name}: a distance element in addJoint keeps the step α`);
    // Undoing the rewrites gives the module back
    const undone = tuned
      .replace(/^\/\/ Joint tuning \(wgsl-joint-tuning\.ts\)\nconst JOINT_ALPHA: f32 = [^;]+;\n/, '')
      .split('let decay = JOINT_ALPHA * params.gamma;').join('let decay = params.alpha * params.gamma;')
      .split('  let alpha = JOINT_ALPHA;\n  var penLin').join('  let alpha = pc.alpha;\n  var penLin')
      .split('j: u32, stepAlpha: f32, i: u32) {\n  let t = info[j].x;\n  let alpha = JOINT_ALPHA;\n').join('j: u32, alpha: f32, i: u32) {\n  let t = info[j].x;\n')
      .split('addDistance(acc, j, stepAlpha, i);').join('addDistance(acc, j, alpha, i);');
    assert.equal(undone, code, name);
  }
  // f32 literals whatever the number
  assert.ok(tuneJointsWGSL(solveBodyAuxWGSL, checkJointTuning({ alpha: 1 }, 't')).includes('const JOINT_ALPHA: f32 = 1.0;'));
  assert.ok(tuneJointsWGSL(solveBodyAuxWGSL, checkJointTuning({ alpha: 0 }, 't')).includes('const JOINT_ALPHA: f32 = 0.0;'));
});

test('joint tuning: loadPenalty floors the hard joint and hinge rows at the warm start only', () => {
  const t = checkJointTuning({ loadPenalty: 2 }, 'test');
  for (const [name, code] of builtIns()) {
    const tuned = tuneJointsWGSL(code, t);
    const hinge = code.includes('fn warmStartHinge(');
    assert.ok(tuned.includes('const JOINT_LOAD_PENALTY: f32 = 2.0;'), name);
    assert.equal(count(tuned, 'fn jointLoadFloor('), 1, name);
    // warmStartJoints' two rows, and warmStartHinge's linear and off-axis rows
    assert.equal(count(tuned, 'jointLoadFloor(') - 1, hinge ? 4 : 2, name);
    assert.equal(count(tuned, 'fn dualJoint('), 1);
    const dual = tuned.slice(tuned.indexOf('fn dualJoint('));
    assert.ok(!dual.slice(0, dual.indexOf('\n}\n')).includes('jointLoadFloor'), `${name}: not in the dual update`);
    if (hinge) {
      const dh = tuned.slice(tuned.indexOf('fn dualHinge('));
      assert.ok(!dh.slice(0, dh.indexOf('\n}\n')).includes('jointLoadFloor'), `${name}: not in dualHinge`);
    }
  }
});

test('joint tuning: limitFloor (STE-3702) floors only the hinge limit row, at the warm start; without hinges it changes nothing', () => {
  const t = checkJointTuning({ limitFloor: 0.25 }, 'test');
  for (const [name, code] of builtIns()) {
    const tuned = tuneJointsWGSL(code, t);
    if (!code.includes('fn warmStartHinge(')) {
      assert.equal(tuned, code, `${name}: no hinge rows`);
      continue;
    }
    assert.ok(tuned.includes('const JOINT_LIMIT_FLOOR: f32 = 0.25;'), name);
    assert.equal(count(tuned, 'hingeLimitMassFloor(a, b)'), 2, `${name}: the cold and warm limit penalty`);
    const dual = tuned.slice(tuned.indexOf('fn dualHinge('));
    assert.ok(!dual.slice(0, dual.indexOf('\n}\n')).includes('hingeLimitMassFloor'), `${name}: not in dualHinge`);
    // Undoing the rewrites gives the module back
    const undone = tuned
      .slice(tuned.indexOf('\n}\n', tuned.indexOf('fn hingeLimitMassFloor(')) + 3)
      .split('max(floor, hingeLimitMassFloor(a, b))').join('floor');
    assert.equal(undone, code, name);
  }
});

test('joint tuning: a module without a line it rewrites is refused, not tuned partly', () => {
  assert.throws(() => tuneJointsWGSL('fn main() {}', checkJointTuning({ alpha: 0.5 }, 't')), /no longer holds the joints' warm-start decay/);
  assert.throws(() => tuneJointsWGSL('fn main() {}', checkJointTuning({ loadPenalty: 1 }, 't')), /no longer holds warmStartJoints' linear penalty/);
  assert.throws(() => tuneJointsWGSL('fn warmStartHinge(j: u32) {}', checkJointTuning({ limitFloor: 1 }, 't')), /no longer holds warmStartHinge's cold limit penalty/);
});
