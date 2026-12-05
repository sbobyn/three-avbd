// Aligned hinges (2026-12-04, STE-3745; docs/FINDINGS.md "Aligned hinges"): the opt-in off-axis rows that are 0 only
// when a hinge's axes are aligned, in the reference (Solver.alignHinges) and as a joint tuning of the GPU solve module
// (joints.alignHinges, src/avbd3d/gpu/wgsl-joint-tuning.ts). The GPU side is in tests-gpu/align-hinges.gpu.test.ts.

import assert from 'node:assert/strict';
import { test } from 'node:test';
import { checkJointTuning, tuneJointsWGSL } from '../src/avbd3d/gpu/wgsl-joint-tuning.ts';
import { sensorProofSolveWGSL, solveBodyAuxWGSL, solveWGSLFor } from '../src/avbd3d/gpu/wgsl-solve.ts';
import { Rigid } from '../src/avbd3d/ref/body.ts';
import { Hinge } from '../src/avbd3d/ref/hinge.ts';
import { Solver } from '../src/avbd3d/ref/solver.ts';

const xTurn = (a: number): number[] => [Math.sin(a / 2), 0, 0, Math.cos(a / 2)];
const deg = (r: number): number => (r * 180) / Math.PI;

/** The y axis turned by q: the rod's hinge axis in the world. */
function yOf(q: ArrayLike<number>): number[] {
  const [x, y, z, w] = [q[0], q[1], q[2], q[3]];
  return [2 * (x * y - w * z), 1 - 2 * (x * x + z * z), 2 * (y * z + w * x)];
}

/**
 * The reference's 1 m rod hinged at one end to a static block about y (gravity -z), released level and turned `start`
 * rad about its own length, so that its hinge axis points `start` off the block's. 300 steps: its swing (rad) every 50.
 */
function flippedRod(start: number, align: boolean): number[] {
  const solver = new Solver();
  solver.alignHinges = align;
  const top = new Rigid(solver, [0.2, 0.2, 0.2], 0, 0.5, [0, 0, 5]);
  const rod = new Rigid(solver, [1, 0.1, 0.1], 100, 0.5, [0.5, 0, 5]);
  new Hinge(solver, top, rod, [0, 0, 0], [-0.5, 0, 0], [0, 1, 0]);
  rod.positionAng.set(xTurn(start));
  const swing: number[] = [];
  for (let s = 1; s <= 300; s++) {
    solver.step();
    if (s % 50 === 0) swing.push(Math.acos(Math.max(-1, Math.min(1, yOf(rod.positionAng)[1]))));
  }
  return swing;
}

test('aligned hinges: the option is checked, and compiles nothing into a module without hinges', () => {
  assert.equal(checkJointTuning({ alignHinges: false }, 'x'), null, 'false changes nothing');
  assert.deepEqual({ ...checkJointTuning({ alignHinges: true }, 'x') }, { alignHinges: true });
  for (const alignHinges of [1, 'true', null]) {
    assert.throws(() => checkJointTuning({ alignHinges } as never, 'World.create'), /World\.create: joints\.alignHinges must be a boolean/, String(alignHinges));
  }
  const t = checkJointTuning({ alignHinges: true }, 'x');
  for (const code of [solveBodyAuxWGSL, sensorProofSolveWGSL, solveWGSLFor('rigid', false, false)]) assert.equal(tuneJointsWGSL(code, t), code);
  for (const code of [solveWGSLFor('none', true, false), solveWGSLFor('particles', true, true), solveWGSLFor('none', true, false, true)]) {
    const tuned = tuneJointsWGSL(code, t);
    assert.ok(tuned.includes('const JOINT_ALIGN_HINGES: bool = true;'));
    // The helper, its two uses, and the branches in dualHinge and addHingeRows (the default lines kept as they are)
    assert.equal(tuned.split('hingeAlignedDir(').length - 1, 3);
    assert.ok(tuned.includes('C = hingeAlignedError('), 'dualHinge');
    assert.ok(tuned.includes('addAlignedHingeRows(acc, k, n, '), 'addHingeRows');
    assert.ok(tuned.includes(code.slice(code.indexOf('fn hingeOff('), code.indexOf('}', code.indexOf('fn hingeOff(')) + 1)), 'hingeOff unchanged');
  }
  assert.throws(() => tuneJointsWGSL('fn warmStartHinge(j: u32) {}', t), /no longer holds dualHinge's off-axis error/);
});

test('aligned hinges: a rod started flipped stays flipped by default and comes back to aligned with the option (reference)', () => {
  // Bound (stated before measuring): from 175° and 178°, within 5° of aligned by step 300; the default stays past 170°.
  // Measured 2026-12-04: the default 179.6-179.9° at step 300; the option 4.06° and 4.08° (about 1% a step: the rows'
  // stabilization α = 0.99, as for any joint error).
  for (const start of [175, 178]) {
    const plain = flippedRod((start * Math.PI) / 180, false);
    const aligned = flippedRod((start * Math.PI) / 180, true);
    assert.ok(plain.at(-1)! > (170 * Math.PI) / 180, `default from ${start}°: ${deg(plain.at(-1)!)}°`);
    assert.ok(aligned.at(-1)! < (5 * Math.PI) / 180, `alignHinges from ${start}°: ${aligned.map((s) => deg(s).toFixed(1)).join(', ')}°`);
    // It comes back steadily, not in one jump
    for (let k = 1; k < aligned.length; k++) assert.ok(aligned[k] < aligned[k - 1], `alignHinges from ${start}°: ${aligned.map((s) => deg(s).toFixed(1)).join(', ')}°`);
  }
});

test('aligned hinges: within 90° the reference steps as without the option, bit for bit', () => {
  const run = (align: boolean): number[] => {
    const solver = new Solver();
    solver.alignHinges = align;
    const top = new Rigid(solver, [0.2, 0.2, 0.2], 0, 0.5, [0, 0, 5]);
    const rod = new Rigid(solver, [1, 0.1, 0.1], 100, 0.5, [0.5, 0, 5]);
    const h = new Hinge(solver, top, rod, [0, 0, 0], [-0.5, 0, 0], [0, 1, 0]);
    h.lower = -0.4;
    h.upper = 0.6;
    rod.positionAng.set(xTurn(0.3));
    for (let s = 0; s < 120; s++) solver.step();
    return [...rod.positionLin, ...rod.positionAng, h.angle];
  };
  assert.deepEqual(run(true), run(false));
});
