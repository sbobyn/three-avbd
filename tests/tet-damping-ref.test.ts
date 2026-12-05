// The CPU reference's opt-in strain-rate damping on tets (STE-3658, soft-body roadmap item 2, 2026-12-05;
// src/avbd3d/ref/tet.ts TetElement.damping; docs/SOFT_BODY_DESIGN.md "Roadmap after slice 3"). Nothing on the GPU.
//
// Bounds, stated before the first run (2026-12-05; D1–D7 as approved, D8 the lead's addition):
// (D1) 50 seeded random tets (stretched, compressed, sheared, some inverted), random x⁻, β in [1, 10] ms: the
//      force equals ∂Φ/∂x_i by central differences (h = 1e-7 of the longest edge) within 1e-6 relative; the exact
//      block (signed geometric term) equals the finite difference of the force within 1e-5 relative; the stamped
//      block equals its formula (computed here independently) to 1e-12 relative and is symmetric bit for bit;
//      updatePrimal adds exactly the stamp. The formula until 2026-12-05: |g_iᵀ S′ g_i| in the last term. Since
//      2026-12-05 (the stamp comparison, docs/FINDINGS.md; the bounds below stated before their first run): the
//      last term is max(wγ, −λ_min(P)), w = βV₀/dt, γ = g_iᵀ S′ g_i, P the rest of the block, λ_min found here by
//      bisection on positive definiteness (the class uses Jacobi); the stamped block is positive semi-definite to
//      round-off, its smallest eigenvalue at least −1e-12 of its largest; and where the clamp does not engage
//      (wγ ≥ −λ_min(P) + 1e-9 λ_max(P), off the boundary) the stamp equals the exact block bit for bit.
// (D2) A tet stretched up to 30%, moved over the step by a rotation of up to π about a random axis and a
//      translation of up to 1 m: each corner's damping force at most 1e-9 of the largest the same tet gives for a
//      1% stretch over the step.
// (D3) Random states: |Σ f_i| ≤ 1e-12 Σ|f_i| and |Σ x_i × f_i| ≤ 1e-12 Σ|x_i||f_i|.
// (D4) One tet, three corners fixed, the fourth (10 kg) displaced 1e-6 m along each eigenmode of its block (along
//      g_3: k = V₀(μ + λ)|g_3|²; across it: k = V₀μ|g_3|²), gravity 0, 60 Hz, 20 iterations: the damping ratio the
//      trajectory shows minus the undamped run's equals backward Euler's exact discrete prediction for
//      m ẍ = −kx − βk ẋ to within 0.5% of the predicted added ratio (three figures), β of 2, 5 and 10 ms. The ratio
//      is measured from the trajectory's own one-step recurrence x_{n+1} = a x_n + b x_{n−1} (least squares over
//      100 steps; the eigenvalues of [[a, b], [1, 0]]), the formula the prediction uses; βω/2 printed beside it.
// (D5) A 3³ cube, gravity 0, every particle at (1, −0.5, 0.3) m/s, β = 10 ms, 60 steps at 60 Hz: positions equal
//      the undamped run's to 1e-12 m; linear momentum within 1e-12 relative.
// (D6) An unstretched 3³ cube spinning at 1 rad/s about a seeded random axis through its centroid, gravity 0, 120
//      steps at 60 Hz, 20 iterations: angular momentum about the centroid with β = 10 ms within 1e-3 relative of
//      the undamped run's at every step; linear momentum at most 1e-12 of M ω L. The Gauss–Newton blocks'
//      predicted spin e-folding time (withdrawn) is printed beside it, not built.
// (D7) β = 0 stamps nothing: bit-identical to an element never given the field; β > 0 acts; in the VBD
//      comparison mode β changes nothing (as distance and bending damping).
// (D8) A 3³ cube released at rest from a uniform 30% stretch and from a 30% compression, gravity 0, β = 10 ms,
//      120 steps at 60 Hz, 20 iterations: kinetic plus elastic energy (above rest) never rises from one step to the
//      next by more than 1e-6 of its starting value, and ends below the undamped run's.
// First run (2026-12-05): D1–D5 and D7 met; D6 angular missed (1.43e-2 against 1e-3), D6 linear missed (2.82e-2
// kg·m/s, 0.28 of M ω L, against 1e-12: a bound wrongly stated, since the 20-iteration solve leaks linear momentum
// for a spinning cube undamped too, 2.38e-2), D8 compressed missed (a rise of 1.70e-6 of the start against 1e-6);
// D8 stretched met. Lead's ruling (2026-12-05): the three are recorded as missed, logged with their stated bound
// beside them, not asserted; no threshold chosen from the numbers. The cause, probed: the 20-iteration solve's
// convergence, not the damping force (docs/FINDINGS.md 2026-12-05; the undamped leak is STE-3758).
// Since the stamp became the clamped form (2026-12-05) the three are re-logged with it, their bounds unchanged and still
// not asserted.
// (D9, 2026-12-05, the lead's review of #324) β is finite and at least 0: NaN, ±Infinity and negatives throw a
//      RangeError and leave β as it was; 0 and a positive β are taken.

import assert from 'node:assert/strict';
import { test } from 'node:test';
import { Particle, bodySystem, type Rigid } from '../src/avbd3d/ref/body.ts';
import { Solver } from '../src/avbd3d/ref/solver.ts';
import { latticeTets, snhParameters, TetElement } from '../src/avbd3d/ref/tet.ts';

type P = [number, number, number];

/** A seeded generator (mulberry32). */
function rng(seed: number) {
  return () => {
    seed |= 0;
    seed = (seed + 0x6d2b79f5) | 0;
    let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

const E = 1e5;
const NU = 0.3;
const RHO = 1000;
const MATERIAL = snhParameters(E, NU);
const SIDE = 0.1;
const CELLS = 3;
const HZ = 60;

function solver(): Solver {
  const s = new Solver();
  s.dt = 1 / HZ;
  s.iterations = 20;
  s.gravity = 0;
  return s;
}

const norm = (v: ArrayLike<number>) => Math.hypot(v[0], v[1], v[2]);
const cross = (u: ArrayLike<number>, v: ArrayLike<number>): P => [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]];

/** A random rotation matrix (row-major) of angle up to `max` about a random axis. */
function rotation(r: () => number, max: number): number[] {
  const a = [r() - 0.5, r() - 0.5, r() - 0.5];
  const l = norm(a);
  const [x, y, z] = a.map((v) => v / l);
  const t = max * r();
  const c = Math.cos(t), s = Math.sin(t), C = 1 - c;
  return [c + x * x * C, x * y * C - z * s, x * z * C + y * s, y * x * C + z * s, c + y * y * C, y * z * C - x * s, z * x * C - y * s, z * y * C + x * s, c + z * z * C];
}
const apply = (m: number[], p: ArrayLike<number>): P => [m[0] * p[0] + m[1] * p[1] + m[2] * p[2], m[3] * p[0] + m[4] * p[1] + m[5] * p[2], m[6] * p[0] + m[7] * p[1] + m[8] * p[2]];

/** A tet made at `rest` (four points), then placed with x⁻ = `before` and x = `now`. */
function placedTet(s: Solver, rest: P[], before: P[], now: P[], beta: number): { tet: TetElement; ps: Rigid[] } {
  const ps = rest.map((p) => new Particle(s, 1, 0.01, p));
  const tet = new TetElement(s, ps[0], ps[1], ps[2], ps[3], MATERIAL);
  tet.damping = beta;
  ps.forEach((p, k) => {
    p.initialLin.set(before[k]);
    p.positionLin.set(now[k]);
  });
  return { tet, ps };
}

/** A random positively oriented rest tet near the origin, edges about 0.1 m. */
function randomRest(r: () => number): P[] {
  for (;;) {
    const p = Array.from({ length: 4 }, (_, k): P => [0.1 * (k === 1 ? 1 : 0) + 0.06 * (r() - 0.5), 0.1 * (k === 2 ? 1 : 0) + 0.06 * (r() - 0.5), 0.1 * (k === 3 ? 1 : 0) + 0.06 * (r() - 0.5)]);
    const e = [1, 2, 3].map((k) => [p[k][0] - p[0][0], p[k][1] - p[0][1], p[k][2] - p[0][2]]);
    const c = cross(e[1], e[2]);
    if (e[0][0] * c[0] + e[0][1] * c[1] + e[0][2] * c[2] > 1e-4) return p;
  }
}

/** Points under the linear map m about the first point, then shifted. */
const deform = (p: P[], m: number[], shift: P = [0, 0, 0]): P[] => p.map((q) => {
  const d = apply(m, [q[0] - p[0][0], q[1] - p[0][1], q[2] - p[0][2]]);
  return [p[0][0] + d[0] + shift[0], p[0][1] + d[1] + shift[1], p[0][2] + d[2] + shift[2]];
});

/** A random linear map: rotation × diag(stretches in [lo, hi]) × rotation, optionally with a reflection (inverted). */
function randomMap(r: () => number, lo: number, hi: number, invert = false): number[] {
  const a = rotation(r, Math.PI);
  const b = rotation(r, Math.PI);
  const s = [lo + (hi - lo) * r(), lo + (hi - lo) * r(), (invert ? -1 : 1) * (lo + (hi - lo) * r())];
  const ad = [0, 1, 2].flatMap((i) => [0, 1, 2].map((j) => a[3 * i + j] * s[j]));
  return [0, 1, 2].flatMap((i) => [0, 1, 2].map((j) => ad[3 * i] * b[j] + ad[3 * i + 1] * b[3 + j] + ad[3 * i + 2] * b[6 + j]));
}

/** Whether a symmetric 3×3 (row-major) is positive definite: its leading principal minors all above 0. */
function positiveDefinite(m: number[]): boolean {
  const d1 = m[0];
  const d2 = m[0] * m[4] - m[1] * m[3];
  const d3 = m[0] * (m[4] * m[8] - m[5] * m[7]) - m[1] * (m[3] * m[8] - m[5] * m[6]) + m[2] * (m[3] * m[7] - m[4] * m[6]);
  return d1 > 0 && d2 > 0 && d3 > 0;
}

/** The smallest eigenvalue of a symmetric 3×3 by bisection: m − tI is positive definite exactly when t < λ_min. */
function bisectSmallest(m: number[]): number {
  const radius = Math.max(...[0, 1, 2].map((r) => Math.abs(m[3 * r]) + Math.abs(m[3 * r + 1]) + Math.abs(m[3 * r + 2])));
  let lo = -radius - 1;
  let hi = Math.min(m[0], m[4], m[8]);
  for (let k = 0; k < 400 && lo < hi; k++) {
    const t = 0.5 * (lo + hi);
    if (t === lo || t === hi) break;
    if (positiveDefinite(m.map((v, i) => (i % 4 === 0 ? v - t : v)))) lo = t;
    else hi = t;
  }
  return 0.5 * (lo + hi);
}

/** The stamp, computed here from positions: F, F⁻, ΔE, S′, then the force and block of the class comment. */
function independentStamp(tet: TetElement, corner: number): { force: P; block: number[]; wg: number; pMin: number; pMax: number } {
  const bodies = tet.bodies;
  const B = tet.restInverse;
  const Fof = (pos: (k: number) => ArrayLike<number>) => {
    const e = [1, 2, 3].map((l) => [0, 1, 2].map((c) => pos(l)[c] - pos(0)[c]));
    return [0, 1, 2].map((row) => [0, 1, 2].map((col) => e[0][row] * B[col] + e[1][row] * B[3 + col] + e[2][row] * B[6 + col]));
  };
  const F = Fof((k) => bodies[k].positionLin);
  const Fm = Fof((k) => bodies[k].initialLin);
  const CtC = (M: number[][]) => [0, 1, 2].map((a) => [0, 1, 2].map((b) => M[0][a] * M[0][b] + M[1][a] * M[1][b] + M[2][a] * M[2][b]));
  const C = CtC(F), Cm = CtC(Fm);
  const dE = [0, 1, 2].map((a) => [0, 1, 2].map((b) => 0.5 * (C[a][b] - Cm[a][b])));
  const tr = dE[0][0] + dE[1][1] + dE[2][2];
  const mu = tet.mu, lambdaL = tet.lambda - tet.mu;
  const S = [0, 1, 2].map((a) => [0, 1, 2].map((b) => 2 * mu * dE[a][b] + (a === b ? lambdaL * tr : 0)));
  const g = corner === 0 ? [0, 1, 2].map((k) => -(B[k] + B[3 + k] + B[6 + k])) : [0, 1, 2].map((k) => B[3 * (corner - 1) + k]);
  const Sg = [0, 1, 2].map((a) => S[a][0] * g[0] + S[a][1] * g[1] + S[a][2] * g[2]);
  const w = (tet.damping * tet.restVolume) / tet.solver.dt;
  const force = [0, 1, 2].map((r) => w * (F[r][0] * Sg[0] + F[r][1] * Sg[1] + F[r][2] * Sg[2])) as P;
  const Fg = [0, 1, 2].map((r) => F[r][0] * g[0] + F[r][1] * g[1] + F[r][2] * g[2]);
  const gamma = g[0] * Sg[0] + g[1] * Sg[1] + g[2] * Sg[2];
  const gg = g[0] * g[0] + g[1] * g[1] + g[2] * g[2];
  const P = [0, 1, 2].flatMap((r) => [0, 1, 2].map((c) => {
    const ffT = F[r][0] * F[c][0] + F[r][1] * F[c][1] + F[r][2] * F[c][2];
    return w * (mu * gg * ffT + tet.lambda * Fg[r] * Fg[c]);
  }));
  const pMin = bisectSmallest(P);
  const pMax = -bisectSmallest(P.map((v) => -v));
  const wg = w * gamma;
  const iso = Math.max(wg, -pMin);
  const block = P.map((v, k) => (k % 4 === 0 ? v + iso : v));
  return { force, block, wg, pMin, pMax };
}

const maxAbs = (a: ArrayLike<number>) => Math.max(...Array.from(a, Math.abs));

test('tet damping reference (D1): force = ∂Φ/∂x by finite differences, exact block = ∂force/∂x, stamped block its formula and symmetric, updatePrimal adds the stamp', () => {
  const r = rng(3658);
  let worstForce = 0, worstBlock = 0, worstStamp = 0, worstPsd = Infinity, clamped = 0, free = 0, negative = 0;
  for (let trial = 0; trial < 50; trial++) {
    const s = solver();
    const rest = randomRest(r);
    const before = deform(rest, randomMap(r, 0.8, 1.2));
    const now = deform(rest, randomMap(r, 0.6, 1.4, trial % 10 === 9));
    const beta = 0.001 + 0.009 * r();
    const { tet, ps } = placedTet(s, rest, before, now, beta);
    const longest = Math.max(...[[0, 1], [0, 2], [0, 3], [1, 2], [1, 3], [2, 3]].map(([a, b]) => Math.hypot(now[a][0] - now[b][0], now[a][1] - now[b][1], now[a][2] - now[b][2])));
    const h = 1e-7 * longest;
    for (let corner = 0; corner < 4; corner++) {
      const grad = new Float64Array(3);
      const stamp = new Float64Array(9);
      const exact = new Float64Array(9);
      tet.dampingBlock(corner, grad, stamp);
      const g0: P = [grad[0], grad[1], grad[2]];
      tet.dampingBlock(corner, grad, exact, true);
      const scaleF = Math.max(maxAbs(g0), 1e-30);
      const scaleH = Math.max(maxAbs(exact), 1e-30);
      const x = ps[corner].positionLin;
      for (let c = 0; c < 3; c++) {
        const keep = x[c];
        x[c] = keep + h;
        const up = tet.dissipation();
        const gUp = new Float64Array(3);
        tet.dampingBlock(corner, gUp, new Float64Array(9));
        x[c] = keep - h;
        const down = tet.dissipation();
        const gDown = new Float64Array(3);
        tet.dampingBlock(corner, gDown, new Float64Array(9));
        x[c] = keep;
        const fd = (up - down) / (2 * h);
        worstForce = Math.max(worstForce, Math.abs(fd - g0[c]) / scaleF);
        assert.ok(Math.abs(fd - g0[c]) <= 1e-6 * scaleF, `trial ${trial} corner ${corner}: ∂Φ/∂x_${c} ${fd} against ${g0[c]}`);
        for (let rr = 0; rr < 3; rr++) {
          const fdH = (gUp[rr] - gDown[rr]) / (2 * h);
          worstBlock = Math.max(worstBlock, Math.abs(fdH - exact[3 * rr + c]) / scaleH);
          assert.ok(Math.abs(fdH - exact[3 * rr + c]) <= 1e-5 * scaleH, `trial ${trial} corner ${corner}: block ${rr}${c} ${fdH} against ${exact[3 * rr + c]}`);
        }
      }
      for (let rr = 0; rr < 3; rr++) for (let c = 0; c < 3; c++) assert.equal(stamp[3 * rr + c], stamp[3 * c + rr], 'symmetric bit for bit');
      const mine = independentStamp(tet, corner);
      const scaleS = Math.max(maxAbs(mine.block), 1e-30);
      for (let k = 0; k < 9; k++) {
        worstStamp = Math.max(worstStamp, Math.abs(stamp[k] - mine.block[k]) / scaleS);
        assert.ok(Math.abs(stamp[k] - mine.block[k]) <= 1e-12 * scaleS, `trial ${trial}: stamp ${k}`);
      }
      for (let c = 0; c < 3; c++) assert.ok(Math.abs(g0[c] - mine.force[c]) <= 1e-12 * scaleF, `trial ${trial}: force ${c}`);
      // Positive semi-definite to round-off; where the clamp does not engage, the exact block bit for bit
      const sMin = bisectSmallest(Array.from(stamp));
      const sMax = -bisectSmallest(Array.from(stamp, (v) => -v));
      worstPsd = Math.min(worstPsd, sMin / sMax);
      assert.ok(sMin >= -1e-12 * sMax, `trial ${trial} corner ${corner}: stamp's smallest eigenvalue ${sMin} of ${sMax}`);
      if (mine.wg < 0) negative++;
      if (mine.wg < -mine.pMin) clamped++;
      if (mine.wg >= -mine.pMin + 1e-9 * mine.pMax) {
        free++;
        for (let k = 0; k < 9; k++) assert.equal(stamp[k], exact[k], `trial ${trial} corner ${corner}: unclamped stamp ${k} is the exact block`);
      }
      // updatePrimal adds the energy block and exactly this stamp
      const on = bodySystem();
      const off = bodySystem();
      tet.updatePrimal(ps[corner], 0, on);
      tet.damping = 0;
      tet.updatePrimal(ps[corner], 0, off);
      tet.damping = beta;
      for (let k = 0; k < 9; k++) assert.ok(Math.abs(on.lhsLin[k] - off.lhsLin[k] - stamp[k]) <= 1e-12 * Math.max(maxAbs(off.lhsLin), scaleS), `updatePrimal lhs ${k}`);
      for (let c = 0; c < 3; c++) assert.ok(Math.abs(on.rhsLin[c] - off.rhsLin[c] - g0[c]) <= 1e-12 * Math.max(maxAbs(off.rhsLin), scaleF), `updatePrimal rhs ${c}`);
    }
  }
  console.log(`tet damping D1: worst relative errors: force against ∂Φ/∂x ${worstForce.toExponential(2)} (bound 1e-6), exact block against ∂force/∂x ${worstBlock.toExponential(2)} (1e-5), stamp against its formula ${worstStamp.toExponential(2)} (1e-12); stamp's smallest/largest eigenvalue at worst ${worstPsd.toExponential(2)} (bound −1e-12); of 200 corners γ < 0 at ${negative}, clamp engaged at ${clamped}, ${free} off the boundary and equal to the exact block`);
});

test('tet damping reference (D2, D3): rigid motion of a stretched tet stamps nothing; the forces carry no net force or torque', () => {
  const r = rng(17);
  let worstRigid = 0, worstLin = 0, worstAng = 0;
  for (let trial = 0; trial < 50; trial++) {
    const s = solver();
    const rest = randomRest(r);
    const before = deform(rest, randomMap(r, 0.7, 1.3));
    const R = rotation(r, Math.PI);
    const shift: P = [r() - 0.5, r() - 0.5, r() - 0.5].map((v) => (v * 2) / Math.sqrt(3)) as P;
    const moved = deform(before, R, shift);
    // The rotation about the first point, then the shift: x = R(x⁻ − x⁻_0) + x⁻_0 + t, rigid
    const { tet } = placedTet(s, rest, before, moved, 0.01);
    // The same tet stretched 1% along a random axis over the step
    const a = [r() - 0.5, r() - 0.5, r() - 0.5];
    const l = norm(a);
    const u = a.map((v) => v / l);
    const stretch = [0, 1, 2].flatMap((i) => [0, 1, 2].map((j) => (i === j ? 1 : 0) + 0.01 * u[i] * u[j]));
    const { tet: ref } = placedTet(solver(), rest, before, deform(before, stretch), 0.01);
    let rigid = 0, scale = 0;
    const grad = new Float64Array(3);
    const hess = new Float64Array(9);
    for (let corner = 0; corner < 4; corner++) {
      tet.dampingBlock(corner, grad, hess);
      rigid = Math.max(rigid, norm(grad));
      ref.dampingBlock(corner, grad, hess);
      scale = Math.max(scale, norm(grad));
    }
    worstRigid = Math.max(worstRigid, rigid / scale);
    assert.ok(rigid <= 1e-9 * scale, `trial ${trial}: rigid motion force ${rigid} against ${scale} for a 1% stretch`);
    // D3 on a random deforming state
    const now = deform(rest, randomMap(r, 0.6, 1.4, trial % 10 === 9));
    const { tet: d3, ps } = placedTet(solver(), rest, before, now, 0.01);
    const sum: P = [0, 0, 0];
    const torque: P = [0, 0, 0];
    let sumAbs = 0, torqueAbs = 0;
    for (let corner = 0; corner < 4; corner++) {
      d3.dampingBlock(corner, grad, hess);
      const x = ps[corner].positionLin;
      const t = cross(x, grad);
      for (let c = 0; c < 3; c++) {
        sum[c] += grad[c];
        torque[c] += t[c];
      }
      sumAbs += norm(grad);
      torqueAbs += norm(x) * norm(grad);
    }
    worstLin = Math.max(worstLin, norm(sum) / sumAbs);
    worstAng = Math.max(worstAng, norm(torque) / torqueAbs);
    assert.ok(norm(sum) <= 1e-12 * sumAbs, `trial ${trial}: net force ${norm(sum)} of ${sumAbs}`);
    assert.ok(norm(torque) <= 1e-12 * torqueAbs, `trial ${trial}: net torque ${norm(torque)} of ${torqueAbs}`);
  }
  console.log(`tet damping D2: rigid motion's force at most ${worstRigid.toExponential(2)} of a 1% stretch's (bound 1e-9); D3: net force ${worstLin.toExponential(2)}, net torque ${worstAng.toExponential(2)} of the sums (bound 1e-12)`);
});

/** Backward Euler's damping ratio from its one-step recurrence x_{n+1} = a x_n + b x_{n−1}: the eigenvalues of [[a, b], [1, 0]]. */
function recurrenceZeta(a: number, b: number, h: number): number {
  const disc = a * a + 4 * b;
  assert.ok(disc < 0, 'underdamped');
  const re = a / 2, im = Math.sqrt(-disc) / 2;
  const s = { re: Math.log(Math.hypot(re, im)) / h, im: Math.atan2(im, re) / h };
  return -s.re / Math.hypot(s.re, s.im);
}

/** Backward Euler for m ẍ = −kx − βk ẋ at step h: x_{n+1} (m + βk h + k h²) = (2m + βk h) x_n − m x_{n−1}. */
function eulerZeta(m: number, k: number, beta: number, h: number): number {
  const D = m + beta * k * h + k * h * h;
  return recurrenceZeta((2 * m + beta * k * h) / D, -m / D, h);
}

test('tet damping reference (D4): a one-tet oscillator loses the damping ratio backward Euler predicts for β, to three figures, along and across g', () => {
  const h = 1 / HZ;
  const m = 10;
  const rest: P[] = [[0, 0, 0], [0.1, 0, 0], [0, 0.1, 0], [0, 0, 0.1]];
  const probe = new TetElement(solver(), ...(rest.map((p) => new Particle(solver(), 1, 0.01, p)) as [Rigid, Rigid, Rigid, Rigid]), MATERIAL);
  const B = probe.restInverse;
  const g3 = [B[6], B[7], B[8]];
  const gl = norm(g3);
  const along = g3.map((v) => v / gl);
  const across = cross(along, [1, 0, 0]);
  const al = norm(across);
  const modes = [
    { name: 'along g', dir: along, k: probe.restVolume * (probe.mu + probe.lambda) * gl * gl },
    { name: 'across g', dir: across.map((v) => v / al), k: probe.restVolume * probe.mu * gl * gl },
  ];
  /** The trajectory's own ratio: least squares for (a, b) in x_{n+1} = a x_n + b x_{n−1} over 100 steps. */
  const measure = (dir: number[], beta: number): number => {
    const s = solver();
    const ps = rest.map((p, i) => new Particle(s, i === 3 ? m : 0, 0.01, p));
    const tet = new TetElement(s, ps[0], ps[1], ps[2], ps[3], MATERIAL);
    tet.damping = beta;
    for (let c = 0; c < 3; c++) ps[3].positionLin[c] += 1e-6 * dir[c];
    const x = [1e-6];
    for (let n = 0; n < 100; n++) {
      s.step();
      x.push((ps[3].positionLin[0] - rest[3][0]) * dir[0] + (ps[3].positionLin[1] - rest[3][1]) * dir[1] + (ps[3].positionLin[2] - rest[3][2]) * dir[2]);
    }
    let s11 = 0, s12 = 0, s22 = 0, t1 = 0, t2 = 0;
    for (let n = 1; n + 1 < x.length; n++) {
      s11 += x[n] * x[n];
      s12 += x[n] * x[n - 1];
      s22 += x[n - 1] * x[n - 1];
      t1 += x[n + 1] * x[n];
      t2 += x[n + 1] * x[n - 1];
    }
    const det = s11 * s22 - s12 * s12;
    return recurrenceZeta((t1 * s22 - t2 * s12) / det, (s11 * t2 - s12 * t1) / det, h);
  };
  for (const { name, dir, k } of modes) {
    const omega = Math.sqrt(k / m);
    const z0 = measure(dir, 0);
    const e0 = eulerZeta(m, k, 0, h);
    console.log(`tet oscillator ${name}: m ${m} kg, k ${k.toFixed(1)} N/m (ω ${omega.toFixed(2)} rad/s, ωh ${(omega * h).toFixed(3)}): ζ(0) ${z0.toFixed(6)} measured, ${e0.toFixed(6)} backward Euler`);
    for (const beta of [0.002, 0.005, 0.01]) {
      const added = measure(dir, beta) - z0;
      const predicted = eulerZeta(m, k, beta, h) - e0;
      console.log(`  β ${beta * 1e3} ms: added ζ ${added.toFixed(6)}, backward Euler ${predicted.toFixed(6)} (off by ${((100 * Math.abs(added - predicted)) / predicted).toFixed(3)}%; continuous βω/2 ${((beta * omega) / 2).toFixed(6)})`);
      assert.ok(Math.abs(added - predicted) <= 0.005 * predicted, `${name} β ${beta}: added ζ ${added} against ${predicted}`);
    }
  }
});

interface Cube {
  particles: Rigid[];
  tets: TetElement[];
  mass: number;
}

/** A 3³ lattice cube made at rest, then placed by `place` and given `velocity`. */
function cube(s: Solver, beta: number, place = (p: P): P => p, velocity = (_p: P): P => [0, 0, 0]): Cube {
  const { positions, tets } = latticeTets(CELLS, CELLS, CELLS, SIDE / CELLS);
  const n = positions.length / 3;
  const mass = new Float64Array(n);
  for (let t = 0; t < tets.length; t += 4) {
    const q = [0, 1, 2, 3].map((k) => positions.subarray(3 * tets[t + k], 3 * tets[t + k] + 3));
    const v = TetElement.rest(q[0], q[1], q[2], q[3]).volume;
    for (let k = 0; k < 4; k++) mass[tets[t + k]] += (RHO * v) / 4;
  }
  const particles = Array.from({ length: n }, (_, i) => new Particle(s, mass[i], 0.25 * (SIDE / CELLS), positions.subarray(3 * i, 3 * i + 3)));
  const elements: TetElement[] = [];
  for (let t = 0; t < tets.length; t += 4) {
    const e = new TetElement(s, particles[tets[t]], particles[tets[t + 1]], particles[tets[t + 2]], particles[tets[t + 3]], MATERIAL);
    e.damping = beta;
    elements.push(e);
  }
  for (const p of particles) {
    const x = place([p.positionLin[0], p.positionLin[1], p.positionLin[2]]);
    p.positionLin.set(x);
    p.velocityLin.set(velocity(x));
  }
  return { particles, tets: elements, mass: mass.reduce((a, b) => a + b, 0) };
}

function momentum(b: Cube): { linear: P; angular: P } {
  const c: P = [0, 0, 0];
  const lin: P = [0, 0, 0];
  for (const p of b.particles) for (let k = 0; k < 3; k++) {
    c[k] += (p.mass * p.positionLin[k]) / b.mass;
    lin[k] += p.mass * p.velocityLin[k];
  }
  const ang: P = [0, 0, 0];
  for (const p of b.particles) {
    const t = cross([p.positionLin[0] - c[0], p.positionLin[1] - c[1], p.positionLin[2] - c[2]], p.velocityLin);
    for (let k = 0; k < 3; k++) ang[k] += p.mass * t[k];
  }
  return { linear: lin, angular: ang };
}

const centre = SIDE / 2;

test('tet damping reference (D5, D6): a translating cube moves as the undamped one; a spinning cube keeps its angular momentum', () => {
  // D5
  const v: P = [1, -0.5, 0.3];
  const runs = [0.01, 0].map((beta) => {
    const s = solver();
    const body = cube(s, beta, undefined, () => v);
    const p0 = momentum(body).linear;
    let err = 0;
    for (let n = 0; n < HZ; n++) {
      s.step();
      err = Math.max(err, Math.hypot(...momentum(body).linear.map((q, k) => q - p0[k])) / norm(p0));
    }
    return { body, err };
  });
  const apart = Math.max(...runs[0].body.particles.map((p, i) => Math.hypot(...[0, 1, 2].map((k) => p.positionLin[k] - runs[1].body.particles[i].positionLin[k]))));
  console.log(`tet damping D5: translating cube, damped against undamped positions ${apart.toExponential(2)} m (bound 1e-12), linear momentum off by ${runs[0].err.toExponential(2)} (bound 1e-12)`);
  assert.ok(apart <= 1e-12, `D5 positions ${apart}`);
  assert.ok(runs[0].err <= 1e-12, `D5 momentum ${runs[0].err}`);
  // D6
  const r = rng(6);
  const a = [r() - 0.5, r() - 0.5, r() - 0.5];
  const l = norm(a);
  const w = a.map((q) => q / l); // 1 rad/s
  const spin = (p: P): P => cross(w, [p[0] - centre, p[1] - centre, p[2] - centre]);
  const spun = [0.01, 0].map((beta) => {
    const s = solver();
    const body = cube(s, beta, undefined, spin);
    const L: P[] = [];
    let linear = 0;
    let strain = 0;
    for (let n = 0; n < 2 * HZ; n++) {
      s.step();
      const mo = momentum(body);
      L.push(mo.angular);
      linear = Math.max(linear, norm(mo.linear));
      // The centrifugal transient: the largest |J − 1| over the cube's tets
      strain = Math.max(strain, ...body.tets.map((t) => Math.abs(t.volumeRatio() - 1)));
    }
    return { L, linear, strain, mass: body.mass };
  });
  let worst = 0;
  for (let n = 0; n < spun[0].L.length; n++) worst = Math.max(worst, Math.hypot(...spun[0].L[n].map((q, k) => q - spun[1].L[n][k])) / norm(spun[1].L[n]));
  const scale = spun[0].mass * 1 * SIDE;
  const I = (spun[0].mass * 2 * SIDE * SIDE) / 12;
  const rate = (2 * MATERIAL.mu * SIDE ** 3 * 0.01) / I;
  console.log(`tet damping D6: spinning cube at 1 rad/s, angular momentum damped against undamped ${worst.toExponential(2)} relative at worst (bound 1e-3); undamped |L| ${norm(spun[1].L[0]).toExponential(4)} → ${norm(spun[1].L[spun[1].L.length - 1]).toExponential(4)} over 2 s (backward Euler's own); linear momentum ${(spun[0].linear / scale).toExponential(2)} of M ω L (bound 1e-12); centrifugal transient |J − 1| at most ${spun[0].strain.toExponential(2)} damped, ${spun[1].strain.toExponential(2)} undamped; the withdrawn Gauss–Newton blocks would have damped this spin at ${rate.toFixed(0)} /s (e-folding ${(1e3 / rate).toFixed(2)} ms at β 10 ms)`);
  // Missed on the first run and recorded (lead's ruling, 2026-12-05): logged beside the stated bounds, not asserted
  console.log(`tet damping D6 (recorded as missed): angular ${worst.toExponential(2)} against the stated 1e-3; linear ${(spun[0].linear / scale).toExponential(2)} of M ω L against the stated 1e-12 (undamped ${(spun[1].linear / scale).toExponential(2)})`);
});

test('tet damping reference (D7): β 0 is no damping bit for bit, β acts, and not in the VBD comparison mode', () => {
  const run = (beta: number | null, vbd = false) => {
    const s = solver();
    s.vbd = vbd;
    const body = cube(s, 0, ([x, y, z]) => [1.2 * x, y, z]);
    if (beta !== null) for (const t of body.tets) t.damping = beta;
    const out: number[] = [];
    for (let n = 0; n < 30; n++) {
      s.step();
      for (const p of body.particles) out.push(...p.positionLin);
    }
    return out;
  };
  const plain = run(null);
  assert.deepEqual(run(0), plain, 'β 0 is no damping');
  assert.notDeepEqual(run(0.01), plain, 'it acts');
  assert.deepEqual(run(0.01, true), run(0, true), 'not in VBD mode');
});

test('tet damping reference (D9): β is validated, finite and at least 0', () => {
  const s = solver();
  const ps = ([[0, 0, 0], [0.1, 0, 0], [0, 0.1, 0], [0, 0, 0.1]] as P[]).map((p) => new Particle(s, 1, 0.01, p));
  const tet = new TetElement(s, ps[0], ps[1], ps[2], ps[3], MATERIAL);
  assert.equal(tet.damping, 0, 'off by default');
  tet.damping = 0.01;
  assert.equal(tet.damping, 0.01);
  for (const bad of [Number.NaN, -1e-3, -Infinity, Infinity]) {
    assert.throws(() => {
      tet.damping = bad;
    }, RangeError, `β ${bad}`);
    assert.equal(tet.damping, 0.01, `β ${bad} leaves β as it was`);
  }
  tet.damping = 0;
  assert.equal(tet.damping, 0);
});

test('tet damping reference (D8): released from a 30% stretch or compression, energy never rises and ends below the undamped run\'s', () => {
  const energy = (b: Cube) => {
    let kinetic = 0;
    for (const p of b.particles) kinetic += 0.5 * p.mass * (p.velocityLin[0] ** 2 + p.velocityLin[1] ** 2 + p.velocityLin[2] ** 2);
    // Elastic above rest: the energy is V₀ μ²/(2λ) at F = I
    const elastic = b.tets.reduce((sum, t) => sum + t.energy() - (t.restVolume * t.mu * t.mu) / (2 * t.lambda), 0);
    return kinetic + elastic;
  };
  for (const [name, f] of [['stretched 30%', 1.3], ['compressed 30%', 0.7]] as const) {
    const place = (p: P): P => [centre + f * (p[0] - centre), centre + f * (p[1] - centre), centre + f * (p[2] - centre)];
    const runs = [0.01, 0].map((beta) => {
      const s = solver();
      const body = cube(s, beta, place);
      const e = [energy(body)];
      for (let n = 0; n < 2 * HZ; n++) {
        s.step();
        e.push(energy(body));
      }
      return e;
    });
    const [damped, plain] = runs;
    let rise = 0;
    let at = 0;
    for (let n = 1; n < damped.length; n++) if (damped[n] - damped[n - 1] > rise) [rise, at] = [damped[n] - damped[n - 1], n];
    console.log(`tet damping D8 ${name}: energy ${damped[0].toExponential(4)} J at release; damped ${damped[damped.length - 1].toExponential(4)}, undamped ${plain[plain.length - 1].toExponential(4)} J after 2 s; largest step-to-step rise ${(rise / damped[0]).toExponential(2)} of the start${rise > 0 ? ` (step ${at})` : ''} (bound 1e-6)`);
    // The compressed case's rise was missed on the first run and is recorded (lead's ruling, 2026-12-05): logged
    if (f === 1.3) assert.ok(rise <= 1e-6 * damped[0], `${name}: energy rose by ${rise} at step ${at}`);
    else console.log(`tet damping D8 ${name} (recorded as missed): rise ${(rise / damped[0]).toExponential(2)} of the start against the stated 1e-6`);
    assert.ok(damped[damped.length - 1] < plain[plain.length - 1], `${name}: ends at ${damped[damped.length - 1]}, undamped ${plain[plain.length - 1]}`);
  }
});
