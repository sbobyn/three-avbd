// Release sliding anchors in the 3D CPU reference (STE-3764, Solver.releaseSlidingAnchors, src/avbd3d/ref/manifold.ts
// `initialize`). Off, the ported code runs: the oracle3d fixtures (tests/avbd3d-ref.test.ts) hold it, unedited.
//
// Bound 7, fixed by the lead on 2026-12-05 and stated before this file first ran (proposed after the scratch run of
// the GPU variant; the reference's own incline figures without it were measured in scratch: it slides back to 36.6 mm
// from where it rested by step 200 at 10 and 40 iterations, 0.01 × C0 / dt as on the GPU):
//   7. With the option, a 0.3 m box of density 1 rested 60 steps on a fixed 20° ramp (μ 0.5, z up, dt 1/60, g 9.81),
//      given 2 m/s up the slope, stops (velocity up the slope ≤ 0 within 200 steps) and then moves at most 10 mm along
//      the slope over the next 300 steps, at 10 and 40 iterations (the 10 mm of tests-gpu/release-sliding-anchors
//      .gpu.test.ts's bound 2: the discrete Coulomb worst case, 8 mm, plus 2 mm). Without it: logged.

import assert from 'node:assert/strict';
import { test } from 'node:test';
import { Rigid } from '../src/avbd3d/ref/body.ts';
import { Solver } from '../src/avbd3d/ref/solver.ts';

const G = 9.81, MU = 0.5, SIDE = 0.3;
const dot = (a: ArrayLike<number>, b: ArrayLike<number>) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];

function slideBack(iterations: number, release: boolean) {
  const s = new Solver();
  s.dt = 1 / 60;
  s.gravity = -G;
  s.iterations = iterations;
  s.releaseSlidingAnchors = release;
  const th = (20 * Math.PI) / 180;
  const q = [0, -Math.sin(th / 2), 0, Math.cos(th / 2)];
  const dir = [Math.cos(th), 0, Math.sin(th)], normal = [-Math.sin(th), 0, Math.cos(th)];
  const ramp = new Rigid(s, [30, 4, 1], 0, MU, [0, 0, 0]);
  ramp.positionAng.set(q);
  const box = new Rigid(s, [SIDE, SIDE, SIDE], 1, MU, [0, 1, 2].map((i) => -5 * dir[i] + (0.5 + SIDE / 2) * normal[i]));
  box.positionAng.set(q);
  for (let k = 0; k < 60; k++) s.step();
  box.velocityLin.set(dir.map((x) => 2 * x));
  let stop = 0;
  for (let k = 1; k <= 200 && !stop; k++) {
    s.step();
    if (dot(box.velocityLin, dir) <= 0) stop = k;
  }
  const p = dot(box.positionLin, dir);
  let worst = 0;
  for (let k = 1; k <= 300; k++) {
    s.step();
    worst = Math.max(worst, Math.abs(dot(box.positionLin, dir) - p));
  }
  return { stop, worst };
}

test('with releaseSlidingAnchors, a box pushed up a 20° slope stops and stays (bound 7)', () => {
  const lines: string[] = [];
  for (const iterations of [10, 40]) {
    const on = slideBack(iterations, true);
    const off = slideBack(iterations, false);
    lines.push(`${iterations} it: with it stop ${on.stop}, then ${(on.worst * 1000).toFixed(2)} mm; without stop ${off.stop}, then ${(off.worst * 1000).toFixed(2)} mm`);
    assert.ok(on.stop > 0, `${iterations} it: stopped`);
    assert.ok(on.worst <= 0.01, `${iterations} it: moved ${on.worst} m after the stop`);
  }
  console.log(`reference, 20° slide-back: ${lines.join('; ')}`);
});
