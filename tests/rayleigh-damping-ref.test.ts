// The CPU reference's opt-in Rayleigh damping (STE-3653, D3-6, docs/CLOTH_DESIGN.md §1.4 and §8.3) on
// distance and bending elements: what each stamps against its formula and finite differences of its
// dissipation function, that a rigid translation is not damped, that it is off by default, on hard
// rows and in VBD mode, bit for bit, and the damping ratio of a spring–mass oscillator against the
// parameter. GPU parity and a sheet's first mode are tests-gpu/rayleigh-damping.gpu.test.ts.
//
// Bound stated before measuring (the oscillator): the solver integrates by backward Euler, whose own
// numerical damping ζ0 is large at 60 Hz, so the measured ratio is compared with backward Euler's
// exact discrete prediction for the damped spring (the eigenvalues of its one-step map), within 5% of
// the added damping ζ(β) − ζ(0) for β of 2, 5 and 10 ms; the continuous βω/2 is printed beside it.

import assert from 'node:assert/strict';
import { test } from 'node:test';
import { Particle, bodySystem } from '../src/avbd3d/ref/body.ts';
import { QuadraticBending } from '../src/avbd3d/ref/bending.ts';
import { DistanceConstraint } from '../src/avbd3d/ref/forces.ts';
import { Solver } from '../src/avbd3d/ref/solver.ts';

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

const jitter = (r: () => number, p: ArrayLike<number>, s: number): P => [p[0] + s * (r() - 0.5), p[1] + s * (r() - 0.5), p[2] + s * (r() - 0.5)];

test('damping reference: a distance element stamps (β/dt) k n nᵀ and (β/dt) k n (n·(Δx_a − Δx_b)), signed per end, the gradient of its dissipation, and the geometric term of its force', () => {
  const r = rng(5);
  for (let trial = 0; trial < 20; trial++) {
    const solver = new Solver();
    const a = new Particle(solver, 0.1, 0.01, jitter(r, [0, 0, 0], 0.2));
    const b = new Particle(solver, 0.1, 0.01, jitter(r, [1, 0, 0], 0.2));
    const k = 10 + 100 * r();
    const beta = 0.001 + 0.02 * r();
    const e = new DistanceConstraint(solver, a, b, [0, 0, 0], [0, 0, 0], k, 0.9);
    e.penalty = k;
    // The step started elsewhere: x⁻ a little off x
    a.initialLin.set(jitter(r, a.positionLin, 0.05));
    b.initialLin.set(jitter(r, b.positionLin, 0.05));
    const dt = solver.dt;
    const d = [0, 1, 2].map((i) => a.positionLin[i] - b.positionLin[i]);
    const len = Math.hypot(...d);
    const n = d.map((x) => x / len);
    const rate = [0, 1, 2].reduce((s, i) => s + n[i] * ((a.positionLin[i] - a.initialLin[i]) - (b.positionLin[i] - b.initialLin[i])), 0);
    /** D = (β/2dt) k (n·(Δx_a − Δx_b))², n held: the Rayleigh dissipation over the step. */
    const dissipation = () => {
      const q = [0, 1, 2].reduce((s, i) => s + n[i] * ((a.positionLin[i] - a.initialLin[i]) - (b.positionLin[i] - b.initialLin[i])), 0);
      return ((beta * k) / (2 * dt)) * q * q;
    };
    for (const [body, sg] of [[a, 1], [b, -1]] as const) {
      const off = bodySystem();
      e.updatePrimal(body, solver.alpha, off);
      e.damping = beta;
      const on = bodySystem();
      e.updatePrimal(body, solver.alpha, on);
      e.damping = 0;
      const kd = (beta * k) / dt;
      for (let i = 0; i < 3; i++) {
        const g = on.rhsLin[i] - off.rhsLin[i];
        assert.ok(Math.abs(g - sg * kd * n[i] * rate) <= 1e-12 * Math.max(1, Math.abs(g)), `gradient ${i}`);
        // kd n nᵀ, and on the diagonal the damping force's geometric term |kd rate| ‖(I − n nᵀ) e_i‖ / |d|
        // (a particle's r is 0, so only the linear block P = (I − n nᵀ)/|d| has one)
        for (let j = 0; j < 3; j++) {
          const geometric = i === j ? (Math.abs(kd * rate) * Math.sqrt(1 - n[i] * n[i])) / len : 0;
          assert.ok(Math.abs(on.lhsLin[3 * i + j] - off.lhsLin[3 * i + j] - kd * n[i] * n[j] - geometric) <= 1e-9 * kd, `Hessian ${i}${j}`);
        }
        // Finite differences of D in x (n held)
        const h = 1e-7;
        const x = body.positionLin;
        const keep = x[i];
        x[i] = keep + h;
        const up = dissipation();
        x[i] = keep - h;
        const down = dissipation();
        x[i] = keep;
        assert.ok(Math.abs((up - down) / (2 * h) - g) <= 1e-5 * Math.max(1, Math.abs(g)), `∂D/∂x ${i}: ${(up - down) / (2 * h)} against ${g}`);
      }
      assert.ok(on.lhsAng.every((v, i) => v === off.lhsAng[i]) && on.rhsAng.every((v, i) => v === off.rhsAng[i]), 'nothing angular');
    }
  }
});

test('damping reference: a bending element stamps (β/dt) k c K_i² I and (β/dt) k c K_i Σ K_l Δx_l, exactly the gradient and Hessian of its dissipation', () => {
  const r = rng(9);
  for (let trial = 0; trial < 20; trial++) {
    const solver = new Solver();
    const rest: P[] = [[0, 0, 0], [1, 0, 0], [0.3 + 0.4 * r(), 0.5 + r(), 0], [0.3 + 0.4 * r(), -0.5 - r(), 0]];
    const ps = rest.map((p) => new Particle(solver, 0.01, 0.01, p));
    const k = 0.5 + r();
    const beta = 0.001 + 0.02 * r();
    const e = new QuadraticBending(solver, ps[0], ps[1], ps[2], ps[3], k);
    e.penalty = k;
    ps.forEach((p, i) => {
      p.positionLin.set(jitter(r, rest[i], 0.1));
      p.initialLin.set(jitter(r, p.positionLin, 0.05));
    });
    const dt = solver.dt;
    const dissipation = () => {
      let q = 0;
      for (let c = 0; c < 3; c++) {
        let s = 0;
        for (let l = 0; l < 4; l++) s += e.K[l] * (ps[l].positionLin[c] - ps[l].initialLin[c]);
        q += s * s;
      }
      return ((beta * k * e.c) / (2 * dt)) * q;
    };
    for (let i = 0; i < 4; i++) {
      const off = bodySystem();
      e.updatePrimal(ps[i], solver.alpha, off);
      e.damping = beta;
      const on = bodySystem();
      e.updatePrimal(ps[i], solver.alpha, on);
      const hd = (beta * k * e.c * e.K[i] * e.K[i]) / dt;
      for (let d = 0; d < 3; d++) {
        for (let c = 0; c < 3; c++) assert.ok(Math.abs(on.lhsLin[3 * d + c] - off.lhsLin[3 * d + c] - (c === d ? hd : 0)) <= 1e-9 * hd);
        const g = on.rhsLin[d] - off.rhsLin[d];
        const h = 1e-7;
        const x = ps[i].positionLin;
        const keep = x[d];
        x[d] = keep + h;
        const up = dissipation();
        x[d] = keep - h;
        const down = dissipation();
        x[d] = keep + h;
        const moved = bodySystem();
        e.updatePrimal(ps[i], solver.alpha, moved);
        x[d] = keep;
        assert.ok(Math.abs((up - down) / (2 * h) - g) <= 1e-5 * Math.max(1, Math.abs(g)), `∂D/∂x ${i}.${d}`);
        // The whole gradient (elastic and damping) is linear in x: its finite difference is the stamped diagonal
        const fdH = (moved.rhsLin[d] - on.rhsLin[d]) / h;
        assert.ok(Math.abs(fdH - on.lhsLin[4 * d]) <= 1e-4 * on.lhsLin[4 * d], `Hessian ${i}.${d}: ${fdH} against ${on.lhsLin[4 * d]}`);
      }
      e.damping = 0;
    }
  }
});

test('damping reference: a translation over the step is not damped (edges and bending)', () => {
  const r = rng(13);
  const solver = new Solver();
  const rest: P[] = [[0, 0, 0], [1, 0, 0], [0.5, 0.8, 0], [0.4, -0.7, 0]];
  const ps = rest.map((p) => new Particle(solver, 0.01, 0.01, p));
  const bend = new QuadraticBending(solver, ps[0], ps[1], ps[2], ps[3], 1);
  const edge = new DistanceConstraint(solver, ps[0], ps[2], [0, 0, 0], [0, 0, 0], 50, 0.9);
  bend.penalty = 1;
  edge.penalty = 50;
  ps.forEach((p, i) => p.positionLin.set(jitter(r, rest[i], 0.1)));
  const shift = [0.03, -0.02, 0.05];
  ps.forEach((p) => p.initialLin.set([p.positionLin[0] - shift[0], p.positionLin[1] - shift[1], p.positionLin[2] - shift[2]]));
  for (const f of [bend, edge] as const) {
    for (const p of f === bend ? ps : [ps[0], ps[2]]) {
      const off = bodySystem();
      f.updatePrimal(p, solver.alpha, off);
      f.damping = 0.05;
      const on = bodySystem();
      f.updatePrimal(p, solver.alpha, on);
      f.damping = 0;
      for (let d = 0; d < 3; d++) assert.ok(Math.abs(on.rhsLin[d] - off.rhsLin[d]) <= 1e-12, `${f === bend ? 'bending' : 'edge'}: no force from a translation (${on.rhsLin[d] - off.rhsLin[d]})`);
    }
  }
});

/** A hanging 5 × 5 sheet (soft edges, bending), stepped `steps` times; its particles' positions. */
function hangingSheet(set: (s: Solver, edges: DistanceConstraint[], bends: QuadraticBending[]) => void, steps = 60): Float64Array {
  const solver = new Solver();
  const n = 5;
  const s = 0.1;
  const ps: Particle[][] = [];
  for (let i = 0; i < n; i++) {
    ps.push([]);
    for (let j = 0; j < n; j++) ps[i].push(new Particle(solver, j === 0 && (i === 0 || i === n - 1) ? 0 : 0.002, 0.02, [i * s, 0.02 * Math.sin(i + 2 * j), -j * s]));
  }
  const edges: DistanceConstraint[] = [];
  const bends: QuadraticBending[] = [];
  const edge = (a: Particle, b: Particle) => edges.push(new DistanceConstraint(solver, a, b, [0, 0, 0], [0, 0, 0], 500));
  for (let i = 0; i < n; i++) {
    for (let j = 0; j < n; j++) {
      if (i + 1 < n) edge(ps[i][j], ps[i + 1][j]);
      if (j + 1 < n) edge(ps[i][j], ps[i][j + 1]);
      if (i + 1 < n && j + 1 < n) {
        edge(ps[i][j], ps[i + 1][j + 1]);
        // Interior edges: the diagonal (triangles (i,j),(i+1,j),(i+1,j+1) and (i,j),(i+1,j+1),(i,j+1))
        bends.push(new QuadraticBending(solver, ps[i][j], ps[i + 1][j + 1], ps[i + 1][j], ps[i][j + 1], 1e-3));
      }
    }
  }
  set(solver, edges, bends);
  for (let k = 0; k < steps; k++) solver.step();
  return Float64Array.from(solver.bodies.flatMap((b) => [...b.positionLin]));
}

test('damping reference: off by default, on a hard row and in VBD mode, bit for bit', () => {
  const plain = hangingSheet(() => {});
  assert.deepEqual(hangingSheet((_s, edges, bends) => [...edges, ...bends].forEach((f) => (f.damping = 0))), plain, 'damping 0 is no damping');
  const damped = hangingSheet((_s, edges, bends) => [...edges, ...bends].forEach((f) => (f.damping = 0.01)));
  assert.notDeepEqual(damped, plain, 'it acts');
  // Hard rows: the same sheet with hard edges, damped or not
  const hard = (beta: number) => hangingSheet((_s, edges) => edges.forEach((f) => ((f.stiffness = Infinity), (f.damping = beta))));
  assert.deepEqual(hard(0.01), hard(0), 'a hard row takes none');
  // VBD comparison mode
  const vbd = (beta: number) => hangingSheet((s, edges, bends) => ((s.vbd = true), [...edges, ...bends].forEach((f) => (f.damping = beta))));
  assert.deepEqual(vbd(0.01), vbd(0), 'not in VBD mode');
});

/** Backward Euler's damping ratio for m ẍ = −k x − βk ẋ at step h: from the eigenvalues of its one-step map. */
function eulerZeta(m: number, k: number, beta: number, h: number): number {
  // v1 = (m v0 / h − k x0) / D, x1 = x0 + h v1, D = m/h + βk + k h
  const D = m / h + beta * k + k * h;
  const a = 1 - (h * k) / D, b = m / D, c = -k / D, d = m / (h * D);
  const tr = a + d, det = a * d - b * c;
  const disc = tr * tr - 4 * det;
  assert.ok(disc < 0, 'underdamped');
  const re = tr / 2, im = Math.sqrt(-disc) / 2;
  const s = { re: Math.log(Math.hypot(re, im)) / h, im: Math.atan2(im, re) / h };
  return -s.re / Math.hypot(s.re, s.im);
}

test('damping reference: a spring–mass oscillator loses the damping ratio backward Euler predicts for β, about βω/2 more than without', () => {
  const m = 0.1;
  const k = 10;
  const omega = Math.sqrt(k / m);
  /** The measured ratio: the log decrement between the first and fifth peaks of the oscillation about rest. */
  const measure = (beta: number): number => {
    const solver = new Solver();
    solver.iterations = 20;
    const eq = -1 - (m * 10) / k; // rest under gravity (−z, 10 m/s²)
    const p = new Particle(solver, m, 0.01, [0, 0, eq - 0.05]);
    const e = new DistanceConstraint(solver, null, p, [0, 0, 0], [0, 0, 0], k, 1);
    e.damping = beta;
    const x: number[] = [];
    for (let s = 0; s < 600; s++) {
      solver.step();
      x.push(p.positionLin[2] - eq);
    }
    // Peaks (local maxima of |x| on alternate sides): parabola-refined amplitudes and times
    const peaks: { t: number; a: number }[] = [];
    for (let s = 1; s + 1 < x.length && peaks.length < 6; s++) {
      const [u, v, w] = [Math.abs(x[s - 1]), Math.abs(x[s]), Math.abs(x[s + 1])];
      if (v > u && v >= w && Math.sign(x[s - 1]) === Math.sign(x[s]) && Math.sign(x[s + 1]) === Math.sign(x[s])) {
        const off = (0.5 * (u - w)) / (u - 2 * v + w);
        peaks.push({ t: s + off, a: v - 0.25 * (u - w) * off });
      }
    }
    assert.ok(peaks.length >= 5, `beta ${beta}: ${peaks.length} peaks`);
    // Consecutive peaks alternate sides, π of the damped phase apart: over four, ζ/√(1 − ζ²) = ln(a0/a4)/(4π)
    const q = Math.log(peaks[0].a / peaks[4].a) / (4 * Math.PI);
    return q / Math.sqrt(1 + q * q);
  };
  const z0 = measure(0);
  const e0 = eulerZeta(m, k, 0, 1 / 60);
  console.log(`oscillator m ${m} kg, k ${k} N/m (ω ${omega.toFixed(1)} rad/s, ωh ${(omega / 60).toFixed(3)}): ζ(0) ${z0.toFixed(4)} measured, ${e0.toFixed(4)} backward Euler`);
  for (const beta of [0.002, 0.005, 0.01]) {
    const z = measure(beta);
    const predicted = eulerZeta(m, k, beta, 1 / 60) - e0;
    const added = z - z0;
    console.log(`  β ${beta * 1e3} ms: ζ ${z.toFixed(4)}, added ${added.toFixed(4)} (backward Euler ${predicted.toFixed(4)}, continuous βω/2 ${((beta * omega) / 2).toFixed(4)})`);
    assert.ok(Math.abs(added - predicted) <= 0.05 * predicted, `β ${beta}: added ζ ${added} against ${predicted}`);
  }
});
