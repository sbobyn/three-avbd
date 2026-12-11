// Friction combine rule in the 3D CPU reference (STE-3288, Solver.frictionCombine, src/avbd3d/ref/friction-combine.ts).
// Off ('geometric', the default) the ported Math.sqrt(μa · μb) runs: the oracle3d fixtures (tests/avbd3d-ref.test.ts)
// hold it, unedited, and this file checks the default and the combine bit for bit.
//
// Bound, stated before this file first ran (2026-12-10): a 0.3 m box (μ 0.1) set at rest on a fixed 30° ramp (μ 0.4),
// z up, g 9.81, dt 1/60, 20 iterations, slides in 1 s (60 steps) within 5 % of the analytic ½ g (sin θ − μ cos θ) t²,
// μ the rule's combine of 0.1 and 0.4: multiply 0.04 (2.283 m), min 0.1 (2.028 m), geometric 0.2 (1.603 m), average
// 0.25 (1.390 m), max 0.4 (0.753 m). Neighbouring rules differ by 12 % or more, so 5 % tells them apart.

import assert from 'node:assert/strict';
import { test } from 'node:test';
import { Rigid } from '../src/avbd3d/ref/body.ts';
import { combineFriction, checkFrictionCombine, FRICTION_COMBINE_RULES, type FrictionCombine } from '../src/avbd3d/ref/friction-combine.ts';
import { Solver } from '../src/avbd3d/ref/solver.ts';

const G = 9.81, SIDE = 0.3, MU_BOX = 0.1, MU_RAMP = 0.4, THETA = (30 * Math.PI) / 180, T = 1;
const dot = (a: ArrayLike<number>, b: ArrayLike<number>) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];

/** The analytic slide in T from rest, for a combined μ. */
const analyticSlide = (mu: number) => 0.5 * G * (Math.sin(THETA) - mu * Math.cos(THETA)) * T * T;

function slide(rule: FrictionCombine | undefined): number {
  const s = new Solver();
  s.dt = 1 / 60;
  s.gravity = -G;
  s.iterations = 20;
  if (rule !== undefined) s.frictionCombine = rule;
  // The ramp rises along +x (turned -θ about y); down the slope is -dir
  const q = [0, -Math.sin(THETA / 2), 0, Math.cos(THETA / 2)];
  const dir = [Math.cos(THETA), 0, Math.sin(THETA)], normal = [-Math.sin(THETA), 0, Math.cos(THETA)];
  const ramp = new Rigid(s, [30, 4, 1], 0, MU_RAMP, [0, 0, 0]);
  ramp.positionAng.set(q);
  const box = new Rigid(s, [SIDE, SIDE, SIDE], 1, MU_BOX, [0, 1, 2].map((i) => 5 * dir[i] + (0.5 + SIDE / 2) * normal[i]));
  box.positionAng.set(q);
  const start = dot(box.positionLin, dir);
  for (let k = 0; k < Math.round(T / s.dt); k++) s.step();
  return start - dot(box.positionLin, dir);
}

test('Solver.frictionCombine defaults to geometric, which is the ported Math.sqrt(a * b) bit for bit', () => {
  assert.equal(new Solver().frictionCombine, 'geometric');
  const r = new Float64Array(2000);
  for (let i = 0; i < r.length; i++) r[i] = Math.abs(Math.sin(i * 12.9898) * 43758.5453) % 2;
  for (let i = 0; i < r.length; i += 2) assert.ok(Object.is(combineFriction('geometric', r[i], r[i + 1]), Math.sqrt(r[i] * r[i + 1])));
  assert.deepEqual(FRICTION_COMBINE_RULES.map((rule) => combineFriction(rule, 0.1, 0.4)), [Math.sqrt(0.04), 0.1, 0.4, 0.25, 0.1 * 0.4]);
  assert.throws(() => checkFrictionCombine('mean', 'test'), /frictionCombine must be one of 'geometric', 'min', 'max', 'average', 'multiply'/);
});

test('reference: a box sliding down a 30° ramp with mismatched μ goes the analytic distance for each rule (within 5 %)', () => {
  const lines: string[] = [];
  const base = slide(undefined);
  assert.ok(Object.is(base, slide('geometric')), 'the default and an explicit geometric slide identically');
  for (const rule of FRICTION_COMBINE_RULES) {
    const mu = combineFriction(rule, MU_BOX, MU_RAMP), want = analyticSlide(mu), got = slide(rule);
    lines.push(`${rule} μ ${mu.toFixed(3)}: ${got.toFixed(4)} m (analytic ${want.toFixed(4)}, ${((got / want - 1) * 100).toFixed(2)} %)`);
    assert.ok(Math.abs(got / want - 1) <= 0.05, `${rule}: slid ${got} m, analytic ${want} m`);
  }
  console.log(`reference, 30° slide in 1 s: ${lines.join('; ')}`);
});
