// Carried round slip in the 3D CPU reference (STE-3767, Solver.carryRoundSlip, src/avbd3d/ref/solver.ts and
// manifold.ts; docs/FINDINGS.md 2026-12-05 "Stick rules against the creep" (candidate D, measured by a run-time patch,
// scripts/stick-rules-probe.ts) and "Stick by force and carried round slip in the reference"). Off (the default) is the
// demo's code (tests/avbd3d-ref.test.ts; tests/stick-by-force-ref.test.ts checks every reference scene with it off).
// Scene: #364's, a fixed 40 × 40 × 1 box turned 6° about y, μ 0.6, g 10, dt 1/60, 10 iterations, z up.
// Bounds set by the lead on 2026-12-05 after the scratch figures had been seen, and labelled so:
//   - a capsule (r 0.04, half length 0.15, density 500) lying along the fall line holds: at most 0.05 mm downhill per
//     600 steps after step 600 (default 0.70-0.75 mm; scratch −0.014 to −0.001 with it, −0.016 to −0.001 with
//     stickByForce too);
//   - a sphere (a capsule of half length 0) and a capsule lying across the slope still roll: the distance after 300
//     steps within 0.1% of the default's (scratch: within 0.011%).
// Interactions (expectations written 2026-12-05 before this file first ran):
//   - with stepStartArms on: the capsule holds as without it (stepStartArms changes only box pairs' arms; a round pair
//     has step-start arms already), and the box beside it is stepStartArms' alone bit for bit (boxes untouched);
//   - with releaseSlidingAnchors on: the capsule holds (it is far inside the cone, so nothing is released);
//   - in vbd mode: no effect, bit for bit (no dual variable, so no slip is recorded).

import assert from 'node:assert/strict';
import { test } from 'node:test';
import { Rigid } from '../src/avbd3d/ref/body.ts';
import { Capsule } from '../src/avbd3d/ref/capsule.ts';
import { Solver } from '../src/avbd3d/ref/solver.ts';

type V = number[];
type Opts = { stickByForce?: boolean; carryRoundSlip?: boolean; releaseSlidingAnchors?: boolean; stepStartArms?: boolean; vbd?: boolean };
const dot = (a: ArrayLike<number>, b: ArrayLike<number>) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const qmul = (a: V, b: V) => [
  a[3] * b[0] + a[0] * b[3] + a[1] * b[2] - a[2] * b[1],
  a[3] * b[1] - a[0] * b[2] + a[1] * b[3] + a[2] * b[0],
  a[3] * b[2] + a[0] * b[1] - a[1] * b[0] + a[2] * b[3],
  a[3] * b[3] - a[0] * b[0] - a[1] * b[1] - a[2] * b[2],
];
const th = (deg: number) => (deg * Math.PI) / 180;

/** The 6° (or `deg`) scene: the solver, downhill and a point `h` above the surface, `y` across. */
function slope(o: Opts, deg = 6) {
  const s = new Solver();
  s.dt = 1 / 60;
  s.iterations = 10;
  Object.assign(s, o);
  const t = th(deg), tilt = [0, Math.sin(t / 2), 0, Math.cos(t / 2)];
  const up = [Math.sin(t), 0, Math.cos(t)], down = [Math.cos(t), 0, -Math.sin(t)];
  new Rigid(s, [40, 40, 1], 0, 0.6, up.map((u) => -0.5 * u)).positionAng.set(tilt);
  const at = (h: number, y: number) => up.map((u, i) => u * h + (i === 1 ? y : 0));
  return { s, tilt, down, at };
}
/** The capsule along the fall line and a 0.3 m box beside it: downhill per 600 steps over 600-2400 (m), and the box's pose. */
function hold(o: Opts) {
  const { s, tilt, down, at } = slope(o);
  const capsule = new Capsule(s, 0.04, 0.15, 500, 0.6, at(0.041, -2), qmul(tilt, [0, 0, Math.sin(-Math.PI / 4), Math.cos(-Math.PI / 4)]));
  const box = new Rigid(s, [0.3, 0.3, 0.3], 500, 0.6, at(0.151, 2));
  box.positionAng.set(tilt);
  const marks: V[] = [];
  for (let k = 1; k <= 2400; k++) {
    s.step();
    if (k % 600 === 0) marks.push([...capsule.positionLin]);
  }
  return { windows: [1, 2, 3].map((i) => dot(marks[i].map((x, j) => x - marks[i - 1][j]), down)), box: [...box.positionLin, ...box.positionAng], capsule: [...capsule.positionLin, ...capsule.positionAng] };
}
/** A sphere and a capsule across the slope from rest: downhill after 300 steps (m). */
function roll(o: Opts, deg: number) {
  const { s, tilt, down, at } = slope(o, deg);
  const sphere = new Capsule(s, 0.04, 0, 500, 0.6, at(0.04, -2), tilt);
  const capsule = new Capsule(s, 0.04, 0.15, 500, 0.6, at(0.04, 2), tilt);
  const s0 = [...sphere.positionLin], c0 = [...capsule.positionLin];
  for (let k = 0; k < 300; k++) s.step();
  return { sphere: dot(sphere.positionLin.map((x, i) => x - s0[i]), down), capsule: dot(capsule.positionLin.map((x, i) => x - c0[i]), down) };
}
const mm = (xs: number[]) => xs.map((x) => (x * 1000).toFixed(3)).join(', ');

test('carryRoundSlip: a capsule at rest on 6° holds (≤ 0.05 mm per 600 steps after step 600; bound set after the scratch figures)', () => {
  console.log(`6° capsule, default: ${mm(hold({}).windows)} mm per window`);
  for (const o of [{ carryRoundSlip: true }, { carryRoundSlip: true, stickByForce: true }, { carryRoundSlip: true, stepStartArms: true }, { carryRoundSlip: true, releaseSlidingAnchors: true }]) {
    const r = hold(o);
    console.log(`6° capsule, ${Object.keys(o).join(' + ')}: ${mm(r.windows)} mm per window`);
    for (const w of r.windows) assert.ok(Math.abs(w) <= 5e-5, `${Object.keys(o).join(' + ')}: ${w} m`);
  }
});

test('carryRoundSlip: a sphere and a cross-slope capsule roll within 0.1% of the default (bound set after the scratch figures)', () => {
  for (const deg of [6, 2]) {
    const base = roll({}, deg);
    for (const o of [{ carryRoundSlip: true }, { carryRoundSlip: true, stickByForce: true }]) {
      const r = roll(o, deg);
      console.log(`${deg}°, ${Object.keys(o).join(' + ')}: sphere ${(r.sphere * 1000).toFixed(2)} mm (default ${(base.sphere * 1000).toFixed(2)}), capsule ${(r.capsule * 1000).toFixed(2)} (${(base.capsule * 1000).toFixed(2)})`);
      assert.ok(Math.abs(r.sphere / base.sphere - 1) <= 0.001, `${deg}° sphere`);
      assert.ok(Math.abs(r.capsule / base.capsule - 1) <= 0.001, `${deg}° capsule`);
    }
  }
});

test('carryRoundSlip leaves boxes alone: with stepStartArms, the box is stepStartArms alone bit for bit', () => {
  assert.deepEqual(hold({ carryRoundSlip: true, stepStartArms: true }).box, hold({ stepStartArms: true }).box);
  assert.deepEqual(hold({ carryRoundSlip: true }).box, hold({}).box);
});

test('carryRoundSlip and stickByForce do nothing in vbd mode', () => {
  const base = hold({ vbd: true });
  for (const o of [{ carryRoundSlip: true }, { stickByForce: true }]) assert.deepEqual(hold({ ...o, vbd: true }), base, Object.keys(o).join(''));
});
