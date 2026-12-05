// Solver.frictionRescale on the 3D reference (STE-3763, 2026-12-05; src/avbd3d/ref/manifold.ts updatePrimal). The
// default is the ported code, held bit for bit by tests/avbd3d-ref.test.ts against the upstream fixtures. Here, with
// the option, numbers from the formula or from Coulomb, stated before the first run:
//   - Eq. 14: every tangential row the cone clamped, with C ≠ 0 and not capped, stamps a stiffness k with
//     k·|C| = |F − λ| (to 1e-9 relative) and k < its penalty; a capped or C = 0 row stamps its penalty; a row the
//     cone did not clamp stamps its penalty; and some rows are clamped (the scene slides).
//   - Coulomb: a box at rest 60 steps on the ground (dt 1/60, 10 iterations, contact μ 0.5, g 9.81), then given 5 m/s,
//     stops within 5% of v²/(2μg) = 2.548 m (the 2D oracle's Eq. 14 came within 3% of Coulomb, docs/FINDINGS.md Stage 1).

import assert from 'node:assert/strict';
import { test } from 'node:test';
import { Rigid } from '../src/avbd3d/ref/body.ts';
import { Solver, type FrictionRescaleRow } from '../src/avbd3d/ref/solver.ts';

const G = 9.81;

function slider(rescale: boolean) {
  const s = new Solver();
  s.dt = 1 / 60;
  s.gravity = -G;
  s.iterations = 10;
  s.frictionRescale = rescale;
  new Rigid(s, [100, 100, 1], 0, 0.5, [0, 0, 0]);
  const box = new Rigid(s, [1, 1, 1], 1, 0.5, [0, 0, 1]);
  for (let k = 0; k < 60; k++) s.step();
  box.velocityLin.set([5, 0, 0]);
  return { s, box };
}

test('frictionRescale: a clamped tangential row stamps Eq. 14\'s stiffness, capped at its penalty; other rows their penalty', () => {
  const { s } = slider(true);
  const rows: FrictionRescaleRow[] = [];
  s.frictionRescaleProbe = (r) => rows.push(r);
  for (let k = 0; k < 30; k++) s.step();
  const clamped = rows.filter((r) => r.clamped);
  assert.ok(clamped.length > 0, 'some rows clamped while it slides');
  let eq14 = 0;
  for (const r of rows) {
    if (!r.clamped || r.capped || r.C === 0) {
      assert.equal(r.stiffness, r.penalty, JSON.stringify(r));
      continue;
    }
    eq14++;
    assert.ok(r.stiffness < r.penalty, JSON.stringify(r));
    assert.ok(Math.abs(r.stiffness * Math.abs(r.C) - Math.abs(r.F - r.lambda)) <= 1e-9 * Math.max(Math.abs(r.F - r.lambda), 1e-300), JSON.stringify(r));
  }
  assert.ok(eq14 > 0, 'some rows stamped Eq. 14\'s stiffness');
});

test('frictionRescale: a box given 5 m/s on the ground stops within 5% of the Coulomb distance', () => {
  const { s, box } = slider(true);
  const x0 = box.positionLin[0];
  for (let k = 0; k < 600 && box.velocityLin[0] > 1e-3; k++) s.step();
  const d = box.positionLin[0] - x0, coulomb = 25 / (2 * 0.5 * G);
  assert.ok(Math.abs(d - coulomb) <= 0.05 * coulomb, `slid ${d} m, Coulomb ${coulomb} m`);
});
