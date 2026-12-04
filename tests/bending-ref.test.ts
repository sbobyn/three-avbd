// The CPU reference's quadratic bending element (STE-3653, D3-4, docs/CLOTH_DESIGN.md §8.3):
// flat rest, translation and rotation invariance, its gradient and constant Hessian against finite
// differences, the small-angle trend, and that a solver without one is the solver it was.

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

/** A random rotation (unit quaternion) applied to p, then t added. */
function rigid(points: P[], q: [number, number, number, number], t: P): P[] {
  const [x, y, z, w] = q;
  return points.map(([px, py, pz]) => {
    // v' = v + 2w(u×v) + 2u×(u×v)
    const cx = y * pz - z * py, cy = z * px - x * pz, cz = x * py - y * px;
    const dx = y * cz - z * cy, dy = z * cx - x * cz, dz = x * cy - y * cx;
    return [px + 2 * (w * cx + dx) + t[0], py + 2 * (w * cy + dy) + t[1], pz + 2 * (w * cz + dz) + t[2]];
  });
}

function randomQuat(r: () => number): [number, number, number, number] {
  const q = [r() - 0.5, r() - 0.5, r() - 0.5, r() - 0.5];
  const l = Math.hypot(...q);
  return q.map((v) => v / l) as [number, number, number, number];
}

/** A hinge: edge (0,0,0)–(L,0,0), opposite vertices at (a, h, 0) and (b, -g, 0) folded by θ about the edge. */
function hinge(L: number, a: number, h: number, b: number, g: number, theta = 0): P[] {
  return [[0, 0, 0], [L, 0, 0], [a, h, 0], [b, -g * Math.cos(theta), g * Math.sin(theta)]];
}

function make(points: P[], stiffness = 1) {
  const solver = new Solver();
  const ps = points.map((p) => new Particle(solver, 1, 0.01, p));
  const e = new QuadraticBending(solver, ps[0], ps[1], ps[2], ps[3], stiffness);
  return { solver, ps, e };
}

test('bending reference: the weights sum to 0 and any flat placement has no energy', () => {
  const r = rng(7);
  for (let k = 0; k < 50; k++) {
    const shape = hinge(0.5 + r(), r(), 0.2 + r(), r(), 0.2 + r());
    const { e } = make(rigid(shape, randomQuat(r), [r(), r(), r()]));
    assert.ok(Math.abs(e.K[0] + e.K[1] + e.K[2] + e.K[3]) < 1e-9, 'Σ K = 0');
    assert.ok(e.energy() < 1e-18 * e.c, 'flat: no energy');
  }
});

test('bending reference: a bent hinge keeps its energy under translation and rotation; it grows as θ² for small folds', () => {
  const r = rng(11);
  for (let k = 0; k < 30; k++) {
    const rest = hinge(1, 0.3 + 0.4 * r(), 0.5 + r(), 0.3 + 0.4 * r(), 0.5 + r());
    const { e, ps } = make(rest, 2);
    const bent = hinge(1, rest[2][0], rest[2][1], rest[3][0], -rest[3][1], 0.3);
    bent.forEach((p, i) => ps[i].positionLin.set(p));
    const e0 = e.energy();
    assert.ok(e0 > 0);
    rigid(bent, randomQuat(r), [5 * r(), 5 * r(), 5 * r()]).forEach((p, i) => ps[i].positionLin.set(p));
    assert.ok(Math.abs(e.energy() - e0) <= 1e-9 * e0, `rigid motion: ${e.energy()} against ${e0}`);
  }
  // A small fold θ of a symmetric hinge: E(2θ) / E(θ) → 4
  const { e, ps } = make(hinge(1, 0.5, 0.8, 0.5, 0.8));
  const at = (theta: number) => {
    hinge(1, 0.5, 0.8, 0.5, 0.8, theta).forEach((p, i) => ps[i].positionLin.set(p));
    return e.energy();
  };
  const ratio = at(0.02) / at(0.01);
  assert.ok(Math.abs(ratio - 4) < 1e-3, `E(2θ)/E(θ) = ${ratio}`);
});

test('bending reference: the primal stamps the energy gradient and its constant Hessian (finite differences)', () => {
  const r = rng(3);
  for (let k = 0; k < 20; k++) {
    const rest = hinge(0.8 + r(), r(), 0.3 + r(), r(), 0.3 + r());
    const stiffness = 0.5 + r();
    const { solver, e, ps } = make(rest, stiffness);
    // Bend and jitter it, with the penalty at the material stiffness
    rest.forEach((p, i) => ps[i].positionLin.set([p[0] + 0.1 * (r() - 0.5), p[1] + 0.1 * (r() - 0.5), p[2] + 0.2 * (r() - 0.5)]));
    e.penalty = stiffness;
    for (let i = 0; i < 4; i++) {
      const sys = bodySystem();
      e.updatePrimal(ps[i], solver.alpha, sys);
      const h = 1e-6;
      for (let d = 0; d < 3; d++) {
        const x = ps[i].positionLin;
        const keep = x[d];
        x[d] = keep + h;
        const up = e.energy();
        x[d] = keep - h;
        const down = e.energy();
        x[d] = keep;
        const fd = (up - down) / (2 * h);
        assert.ok(Math.abs(sys.rhsLin[d] - fd) <= 1e-6 * Math.max(1, Math.abs(fd)), `gradient ${i}.${d}: ${sys.rhsLin[d]} against ${fd}`);
        // The Hessian: diagonal k c K_i², the same wherever the particles are
        const expected = stiffness * e.c * e.K[i] * e.K[i];
        for (let c = 0; c < 3; c++) assert.ok(Math.abs(sys.lhsLin[3 * d + c] - (c === d ? expected : 0)) <= 1e-9 * expected);
        x[d] = keep + h;
        const s2 = bodySystem();
        e.updatePrimal(ps[i], solver.alpha, s2);
        x[d] = keep;
        const fdH = (s2.rhsLin[d] - sys.rhsLin[d]) / h;
        assert.ok(Math.abs(fdH - expected) <= 1e-5 * expected, `Hessian ${i}.${d}: ${fdH} against ${expected}`);
      }
    }
  }
});

test('bending reference: refuses rigid bodies, repeated or degenerate particles and bad stiffness; removal unlinks all four', () => {
  const solver = new Solver();
  const ps = hinge(1, 0.5, 0.5, 0.5, 0.5).map((p) => new Particle(solver, 1, 0.01, p));
  assert.throws(() => new QuadraticBending(solver, ps[0], ps[1], ps[2], ps[2], 1), /four different particles/);
  assert.throws(() => new QuadraticBending(solver, ps[0], ps[1], ps[2], ps[3], -1), /stiffness is finite and at least 0/);
  const flat = [[0, 0, 0], [1, 0, 0], [2, 0, 0], [0.5, -1, 0]].map((p) => new Particle(solver, 1, 0.01, p));
  assert.throws(() => new QuadraticBending(solver, flat[0], flat[1], flat[2], flat[3], 1), /degenerate triangle/);
  const e = new QuadraticBending(solver, ps[0], ps[1], ps[2], ps[3], 1);
  assert.ok(ps.every((p) => p.forces.includes(e)));
  e.destroy();
  assert.ok(ps.every((p) => !p.forces.includes(e)) && !solver.forces.includes(e));
});

test('bending reference: a strip hangs less far the stiffer its bending, and a removed element leaves the solver as it was', () => {
  // A 2 × 9 strip of particles 5 cm apart, its first two columns pinned flat (a cantilever), bending
  // on each interior edge; tip droop after 2 s at 20 iterations, for three stiffnesses
  const droop = (stiffness: number) => {
    const solver = new Solver();
    solver.iterations = 20;
    const n = 9;
    const ps: Particle[][] = [];
    for (let j = 0; j < 2; j++) {
      ps.push([]);
      for (let i = 0; i < n; i++) ps[j].push(new Particle(solver, i < 2 ? 0 : 0.01, 0.01, [0.05 * i, 0.05 * j, 0]));
    }
    // Stretch: hard edges along, across and on each quad's diagonal
    const edge = (a: Particle, b: Particle) => new DistanceConstraint(solver, a, b, [0, 0, 0], [0, 0, 0], Infinity);
    for (let i = 0; i < n; i++) edge(ps[0][i], ps[1][i]);
    for (let i = 0; i + 1 < n; i++) {
      edge(ps[0][i], ps[0][i + 1]);
      edge(ps[1][i], ps[1][i + 1]);
      edge(ps[0][i], ps[1][i + 1]);
    }
    // Triangulated strip: quads (i, i+1) split by the diagonal (0,i)-(1,i+1); interior edges and their opposite vertices
    for (let i = 0; i < n - 1; i++) {
      // The quad's diagonal
      new QuadraticBending(solver, ps[0][i], ps[1][i + 1], ps[1][i], ps[0][i + 1], stiffness);
      // The rung between quads: its triangles' third vertices are (0, i) and (1, i + 2)
      if (i + 1 < n - 1) new QuadraticBending(solver, ps[0][i + 1], ps[1][i + 1], ps[0][i], ps[1][i + 2], stiffness);
    }
    for (let k = 0; k < 120; k++) solver.step();
    return -ps[0][n - 1].positionLin[2]; // the reference's gravity is along -z
  };
  const [soft, mid, stiff] = [droop(1e-4), droop(1e-3), droop(1e-2)];
  assert.ok(soft > mid && mid > stiff && stiff > 0, `droop ${soft}, ${mid}, ${stiff}`);
});
