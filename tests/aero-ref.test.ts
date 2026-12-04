// Aerodynamic triangles, CPU reference (STE-3653 D3-5, docs/CLOTH_DESIGN.md §8.3 "Aero" and the
// rigid-motion row; ../src/avbd3d/ref/aero.ts). Bounds as the design states them:
//   - a flat triangle in wind normal to it: force ½ρC_d A u² within 1e-4 (relative), along the normal;
//   - wind parallel to it: skin friction only (nothing along the normal), 6% of that coefficient;
//   - no wind, at rest: zero force (1e-9) wherever the triangle is placed and turned; turning the
//     triangle and the wind together turns the force (1e-9 relative);
//   - ∂F/∂u against central differences of F within 1e-6 relative, and positive semidefinite (revised
//     after the first run: at n·u = 0, un|un| has a jump in its second derivative and the central
//     difference itself is off by k·h there, 2.16e-8 measured, so that term is added to the bound);
//   - in a reference solver, one element's primal block is the force's: rhs −F/3, lhs ∂F/∂u / (9 dt).

import assert from 'node:assert/strict';
import { test } from 'node:test';
import { Aero, aeroForce, aeroWindAt, AERO_SKIN, type AeroWind } from '../src/avbd3d/ref/aero.ts';
import { Particle } from '../src/avbd3d/ref/body.ts';
import { Solver } from '../src/avbd3d/ref/solver.ts';

const P = 0.72; // ½ρC_d, a flat plate in air
const tri = [[0, 0, 0], [0.3, 0, 0], [0, 0.2, 0]];
const AREA = 0.5 * 0.3 * 0.2;

/** A random rotation matrix (row-major) from a seeded quaternion. */
function rotation(seed: number): number[] {
  let s = seed;
  const r = () => ((s = (s * 16807) % 2147483647) / 2147483647) * 2 - 1;
  const q = [r(), r(), r(), r()];
  const l = Math.hypot(...q);
  const [x, y, z, w] = q.map((v) => v / l);
  return [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w), 2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w), 2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)];
}
const turn = (R: number[], v: ArrayLike<number>) => [0, 1, 2].map((i) => R[3 * i] * v[0] + R[3 * i + 1] * v[1] + R[3 * i + 2] * v[2]);
const norm = (v: ArrayLike<number>) => Math.hypot(v[0], v[1], v[2]);

test('aero: a flat triangle in wind normal to it feels ½ρC_d A u² along its normal; parallel wind, skin friction only', () => {
  for (const u of [0.5, 3, 12]) {
    for (const sign of [1, -1]) {
      const e = aeroForce(tri[0], tri[1], tri[2], [0, 0, sign * u], P, 1)!;
      const expected = P * AREA * u * u;
      assert.ok(Math.abs(norm(e.F) / expected - 1) < 1e-4, `|F| ${norm(e.F)} against ${expected}`);
      assert.ok(Math.abs(e.F[2] - sign * expected) < 1e-4 * expected && Math.abs(e.F[0]) + Math.abs(e.F[1]) < 1e-12, 'along the normal, with the wind');
    }
    const along = aeroForce(tri[0], tri[1], tri[2], [u, 0, 0], P, 1)!;
    assert.ok(Math.abs(along.F[2]) < 1e-12, 'nothing along the normal');
    const skin = AERO_SKIN * P * AREA * u * u;
    assert.ok(Math.abs(along.F[0] / skin - 1) < 1e-4 && Math.abs(along.F[1]) < 1e-12, `skin friction ${along.F[0]} against ${skin}`);
  }
  // drag scales it; a degenerate triangle feels nothing
  assert.ok(Math.abs(aeroForce(tri[0], tri[1], tri[2], [0, 0, 2], P, 2.5)!.F[2] / (2.5 * P * AREA * 4) - 1) < 1e-12);
  assert.equal(aeroForce([0, 0, 0], [1, 0, 0], [2, 0, 0], [0, 0, 1], P, 1), null);
});

test('aero: no force in still air at rest, wherever the triangle is; turning triangle and wind together turns the force', () => {
  for (let seed = 1; seed <= 8; seed++) {
    const R = rotation(seed);
    const shift = [seed * 1.7, -seed * 0.3, 2.1];
    const placed = tri.map((p) => turn(R, p).map((v, k) => v + shift[k]));
    const still = aeroForce(placed[0], placed[1], placed[2], [0, 0, 0], P, 1)!;
    assert.ok(norm(still.F) < 1e-9, 'still air');
    const u = [1.3, -2.2, 0.7];
    const F = aeroForce(tri[0], tri[1], tri[2], u, P, 1)!.F;
    const turned = aeroForce(placed[0], placed[1], placed[2], turn(R, u), P, 1)!.F;
    const RF = turn(R, F);
    assert.ok(norm([turned[0] - RF[0], turned[1] - RF[1], turned[2] - RF[2]]) < 1e-9 * norm(F), `seed ${seed}`);
  }
});

test('aero: ∂F/∂u matches central differences and is positive semidefinite', () => {
  for (const u of [[0.4, -1.1, 2.3], [3, 0.2, -0.05], [0, 0, -5], [2, 1, 0]]) {
    const e = aeroForce(tri[0], tri[1], tri[2], u, P, 1)!;
    const h = 1e-6;
    let worst = 0;
    let scale = 0;
    for (let c = 0; c < 3; c++) {
      const up = [...u];
      const dn = [...u];
      up[c] += h;
      dn[c] -= h;
      const Fp = aeroForce(tri[0], tri[1], tri[2], up, P, 1)!.F;
      const Fm = aeroForce(tri[0], tri[1], tri[2], dn, P, 1)!.F;
      for (let r = 0; r < 3; r++) {
        const fd = (Fp[r] - Fm[r]) / (2 * h);
        worst = Math.max(worst, Math.abs(fd - e.dFdu[3 * r + c]));
        scale = Math.max(scale, Math.abs(e.dFdu[3 * r + c]));
      }
    }
    const kink = Math.abs(u[2]) < h ? P * AREA * h : 0; // the difference's own error where n·u = 0
    assert.ok(worst <= 1e-6 * scale + kink * (1 + 1e-6), `u ${u}: ${worst} against ${scale}`);
    for (let s = 1; s <= 20; s++) {
      const x = turn(rotation(s), [1, 0, 0]);
      const Jx = [0, 1, 2].map((r) => e.dFdu[3 * r] * x[0] + e.dFdu[3 * r + 1] * x[1] + e.dFdu[3 * r + 2] * x[2]);
      assert.ok(x[0] * Jx[0] + x[1] * Jx[1] + x[2] * Jx[2] >= -1e-12, 'PSD');
    }
  }
});

test('aero: the element stamps −F/3 and ∂F/∂u / (9 dt) on each vertex, from the wind less the mean velocity over the step', () => {
  const ref = new Solver();
  const wind: AeroWind = { velocity: [1, -2, 4], pressure: P, gust: 0, up: [0, 0, 1], time: 0 };
  const ps = tri.map((p) => new Particle(ref, 0.01, 0.01, p));
  const aero = new Aero(ref, ps[0], ps[1], ps[2], wind, 1.5);
  // A step's motion: positions moved from where the step began
  ps.forEach((p, k) => {
    p.initialLin.set(p.positionLin);
    p.positionLin[0] += 0.002 * (k + 1);
    p.positionLin[2] -= 0.001;
  });
  const v = [0, 1, 2].map((c) => ps.reduce((s, p) => s + (p.positionLin[c] - p.initialLin[c]), 0) / (3 * ref.dt));
  const u = wind.velocity.map((w, c) => w - v[c]);
  const expected = aeroForce(ps[0].positionLin, ps[1].positionLin, ps[2].positionLin, u, P, 1.5)!;
  const sys = { lhsLin: new Float64Array(9), rhsLin: new Float64Array(3), lhsAng: new Float64Array(9), rhsAng: new Float64Array(3), lhsCross: new Float64Array(9) } as never as Parameters<Aero['updatePrimal']>[2];
  aero.updatePrimal(ps[1], 0, sys);
  for (let k = 0; k < 3; k++) assert.ok(Math.abs(sys.rhsLin[k] + expected.F[k] / 3) < 1e-12);
  for (let k = 0; k < 9; k++) assert.ok(Math.abs(sys.lhsLin[k] - expected.dFdu[k] / (9 * ref.dt)) < 1e-12);
  // Off at drag 0; three different particles
  aero.drag = 0;
  assert.equal(aero.evaluate(), null);
  assert.throws(() => new Aero(ref, ps[0], ps[0], ps[1], wind), /three different particles/);
});

test('aero: gusts average to the wind and stay within their stated size; none at gust 0', () => {
  const wind: AeroWind = { velocity: [6, 0, 0], pressure: P, gust: 0, up: [0, 0, 1], time: 0 };
  const out = [0, 0, 0];
  aeroWindAt(out, [1, 2, 3], wind);
  assert.deepEqual(out, [6, 0, 0]);
  wind.gust = 0.4;
  let mean = 0;
  let worst = 0;
  const N = 4000;
  for (let k = 0; k < N; k++) {
    wind.time = k * 0.05;
    aeroWindAt(out, [0.3 * k, 0, 1], wind);
    mean += out[0] / N;
    worst = Math.max(worst, Math.abs(out[0] - 6) / 6);
  }
  assert.ok(Math.abs(mean / 6 - 1) < 0.05, `mean ${mean}`);
  assert.ok(worst <= 0.4 + 1e-9, `along the wind within gust × speed: ${worst}`);
});
