// Capsules (STE-3340) on the CPU: analytic mass and inertia against an independent slice integration,
// and the opt-in reference support (src/avbd3d/ref/capsule.ts; the reference is z-up). The reference's
// default scenes and tests/fixtures/oracle3d are covered unchanged by tests/avbd3d-ref.test.ts.

import assert from 'node:assert/strict';
import { test } from 'node:test';
import { Rigid } from '../src/avbd3d/ref/body.ts';
import { Capsule, capsuleMassProperties } from '../src/avbd3d/ref/capsule.ts';
import { Solver } from '../src/avbd3d/ref/solver.ts';

/**
 * Mass and moments of the solid of revolution of radius ρ(y) about y, from -h - r to h + r, by
 * composite Simpson's rule over thin discs: dm = ρ_d π ρ² dy, dI_y = dm ρ² / 2, dI_x = dm (ρ² / 4 + y²).
 */
function integrate(r: number, h: number, density: number, n = 20000) {
  const rho2 = (y: number) => (Math.abs(y) <= h ? r * r : Math.max(r * r - (Math.abs(y) - h) ** 2, 0));
  const a = -h - r;
  const step = (2 * (h + r)) / n;
  let mass = 0, axial = 0, across = 0;
  for (let k = 0; k <= n; k++) {
    const y = a + k * step;
    const w = (k === 0 || k === n ? 1 : k % 2 ? 4 : 2) * (step / 3);
    const dm = density * Math.PI * rho2(y);
    mass += w * dm;
    axial += w * dm * rho2(y) / 2;
    across += w * dm * (rho2(y) / 4 + y * y);
  }
  return { mass, moments: [across, axial, across] };
}

test('capsule mass and principal moments match a slice integration of the solid', () => {
  for (const [r, h, density] of [[0.25, 0.5, 1], [0.1, 2, 700], [1, 0, 3], [0.5, 0.05, 1000], [0.02, 0.3, 7800]]) {
    const exact = capsuleMassProperties(r, h, density);
    const sliced = integrate(r, h, density);
    assert.ok(Math.abs(exact.mass / sliced.mass - 1) < 1e-9, `r ${r}, h ${h}: mass ${exact.mass} vs ${sliced.mass}`);
    for (let a = 0; a < 3; a++) assert.ok(Math.abs(exact.moments[a] / sliced.moments[a] - 1) < 1e-8, `r ${r}, h ${h}: moment ${a} ${exact.moments[a]} vs ${sliced.moments[a]}`);
  }
  // A zero-length capsule is a solid sphere: m = 4/3 π r³ ρ, I = 2/5 m r²
  const ball = capsuleMassProperties(0.3, 0, 2);
  assert.ok(Math.abs(ball.mass - (4 / 3) * Math.PI * 0.027 * 2) < 1e-12);
  for (const m of ball.moments) assert.ok(Math.abs(m - 0.4 * ball.mass * 0.09) < 1e-12);
});

test('a reference capsule carries its analytic mass, bounding box and bounding radius', () => {
  const solver = new Solver();
  const cap = new Capsule(solver, 0.2, 0.6, 500, 0.5, [0, 0, 3]);
  const { mass, moments } = capsuleMassProperties(0.2, 0.6, 500);
  assert.equal(cap.mass, mass);
  assert.deepEqual([...cap.moment], moments);
  assert.deepEqual([...cap.size], [0.4, 1.6, 0.4]);
  assert.ok(Math.abs(cap.radius - 0.8) < 1e-15);
  const fixed = new Capsule(solver, 0.2, 0.6, 0, 0.5, [0, 0, 0]);
  assert.equal(fixed.mass, 0);
  assert.deepEqual([...fixed.moment], [0, 0, 0]);
});

const MARGIN = 0.01;
const ALONG_X = [0, 0, -Math.SQRT1_2, Math.SQRT1_2]; // local y onto world x
const UPRIGHT = [Math.SQRT1_2, 0, 0, Math.SQRT1_2]; // local y onto world z (up in the reference)

function settle(build: (solver: Solver) => Rigid[], frames = 300): Rigid[] {
  const solver = new Solver();
  solver.clear();
  new Rigid(solver, [20, 20, 1], 0, 0.5, [0, 0, -0.5]);
  const bodies = build(solver);
  for (let k = 0; k < frames; k++) solver.step();
  return bodies;
}

test('reference capsules rest on a box on their side and on their end, and on each other crossed', () => {
  const [side, end, lower, upper] = settle((s) => [
    new Capsule(s, 0.25, 0.5, 1, 0.5, [-3, 0, 0.3], ALONG_X),
    new Capsule(s, 0.25, 0.5, 1, 0.5, [3, 0, 0.8], UPRIGHT),
    new Capsule(s, 0.2, 1, 1, 0.5, [0, 3, 0.2], ALONG_X),
    new Capsule(s, 0.2, 1, 1, 0.5, [0, 3, 0.62], [0, 0, 0, 1]),
  ]);
  const at = (b: Rigid) => b.positionLin[2];
  assert.ok(Math.abs(at(side) - (0.25 - MARGIN)) < 1e-3, `side ${at(side)}`);
  assert.ok(Math.abs(at(end) - (0.75 - MARGIN)) < 1e-3, `end ${at(end)}`);
  // The upper capsule lies across the lower one (along y) and rests on it, held by its friction
  assert.ok(Math.abs(at(lower) - (0.2 - MARGIN)) < 1e-3, `lower ${at(lower)}`);
  assert.ok(Math.abs(at(upper) - (0.2 - MARGIN) - (0.4 - MARGIN)) < 2e-3, `upper ${at(upper)}`);
  for (const b of [side, end, lower, upper]) assert.ok(Math.hypot(...b.velocityLin) < 1e-2, `at rest: ${[...b.velocityLin]}`);
});
