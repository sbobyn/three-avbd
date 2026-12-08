// The CPU reference's Cosserat rod element (STE-3657, docs/RODS_DESIGN.md §3 c, §8; ../src/avbd3d/ref/rod.ts):
// - the closed-form orientation update never raises a segment's local energy (stretch-shear plus both joints);
// - a helix made at rest stays at rest (no artificial strain, the paper's §3.3), to f64 round-off;
// - bend: a horizontal cantilever under gravity droops as Euler-Bernoulli's wL⁴/(8EI);
// - twist: turning the root frame of an L-shaped rod turns its far leg with it (twist carried into position);
// - a solver without a rod has no orientation pass.
// Bounds were stated in this header before the first run:
// - local energy after an update ≤ before (1e-12 relative); helix drift ≤ 1e-9 m and | |q| − 1 | ≤ 1e-12 over 600 steps;
// - cantilever tip droop within 5% of wL⁴/(8EI) at 16 segments (discretisation and the approximate λ included);
// - L rod: tip within 2% of the rod's length of the rigidly turned tip, and every frame's | |q| − 1 | ≤ 1e-9.
// Two of these missed on the first run, and the tests now state what was learned (docs/FINDINGS.md 2026-12-08):
// - the cantilever at 10 iterations drooped 3.56 mm against 4.00 (−10.9%). Euler-Bernoulli is the wrong reference
//   for 16 lumped segments: the chain's own small-angle droop is 4.51 mm (+12.9% over the continuum), and 10
//   iterations had not converged (the tip still crept at 1.2e-4 m/s after 10 s). At 50 iterations it droops 4.518 mm.
//   Restated after the run: at 50 iterations, within 2% of the discrete chain's droop plus the shear droop wL²/(2GA);
//   the 10-iteration droop and the continuum's are printed, not asserted.
// - the L rod after 3 s was mid-swing (61.6° of 90°: undamped, 0.25 g a particle). Restated after the run: the
//   same bound read at 20 s.
// Measured values are printed.

import assert from 'node:assert/strict';
import { test } from 'node:test';
import { Particle, Rigid } from '../src/avbd3d/ref/body.ts';
import { DistanceConstraint } from '../src/avbd3d/ref/forces.ts';
import { CosseratRod } from '../src/avbd3d/ref/rod.ts';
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

/** A fixed (mass 0) box to parent a chain's first frame. */
const anchorBody = (ref: Solver, at: P) => new Rigid(ref, [0.02, 0.02, 0.02], 0, 0.5, at);

/** A rod along `points`: particles (the first pinned), hard distance rows and a chain of rod elements. */
function rod(ref: Solver, points: P[], massPerMetre: number, material: { stretchShear: number; bendTwist: number }, parent: Rigid | null) {
  const n = points.length;
  const seg = (i: number) => Math.hypot(points[i + 1][0] - points[i][0], points[i + 1][1] - points[i][1], points[i + 1][2] - points[i][2]);
  const particles = points.map((p, i) => {
    // Lumped: half of each neighbouring segment's mass
    const m = i === 0 ? 0 : (massPerMetre * (seg(i - 1) + (i + 1 < n ? seg(i) : 0))) / 2;
    return new Particle(ref, m, 0.005, p);
  });
  for (let i = 0; i + 1 < n; i++) new DistanceConstraint(ref, particles[i], particles[i + 1], [0, 0, 0], [0, 0, 0], Infinity);
  const rods = CosseratRod.chain(ref, particles, material, parent);
  return { particles, rods };
}

test('rod: the orientation update never raises a segment’s local energy', () => {
  const r = rng(7);
  let worst = -Infinity;
  for (let trial = 0; trial < 50; trial++) {
    const ref = new Solver();
    const points: P[] = [];
    for (let i = 0; i < 6; i++) points.push([i * 0.05, 0.01 * Math.sin(i), 0.02 * Math.cos(1.3 * i)]);
    const { particles, rods } = rod(ref, points, 0.01, { stretchShear: 50 + 500 * r(), bendTwist: 0.01 + 0.1 * r() }, null);
    // Move the particles off the rest shape so every term is strained
    for (const p of particles) for (let k = 0; k < 3; k++) p.positionLin[k] += 0.01 * (r() - 0.5);
    const i = 1 + Math.floor(r() * 3);
    const local = () => rods[i].stretchShearEnergy() + rods[i].bendTwistEnergy() + rods[i - 1].bendTwistEnergy();
    for (let pass = 0; pass < 3; pass++) {
      const before = local();
      rods[i].orient();
      const after = local();
      worst = Math.max(worst, (after - before) / Math.max(before, 1e-300));
      assert.ok(after <= before * (1 + 1e-12), `trial ${trial}: ${before} -> ${after}`);
    }
  }
  console.log(`  largest relative change of the local energy in an update: ${worst.toExponential(2)}`);
});

test('rod: a helix made at rest stays at rest', () => {
  const ref = new Solver();
  ref.dt = 1 / 120;
  ref.gravity = 0;
  const points: P[] = [];
  for (let i = 0; i <= 24; i++) {
    const t = i * 0.4;
    points.push([0.02 * Math.cos(t), 0.02 * Math.sin(t), 0.01 * t]);
  }
  const parent = anchorBody(ref, points[0]);
  const { particles, rods } = rod(ref, points, 0.01, { stretchShear: 100, bendTwist: 0.01 }, parent);
  const start = particles.map((p) => Float64Array.from(p.positionLin));
  for (let s = 0; s < 600; s++) ref.step();
  let drift = 0;
  particles.forEach((p, i) => (drift = Math.max(drift, Math.hypot(p.positionLin[0] - start[i][0], p.positionLin[1] - start[i][1], p.positionLin[2] - start[i][2]))));
  const norm = Math.max(...rods.map((r) => Math.abs(Math.hypot(...r.q) - 1)));
  console.log(`  helix after 600 steps: drift ${drift.toExponential(2)} m, | |q| - 1 | ${norm.toExponential(2)}`);
  assert.ok(drift <= 1e-9, `drift ${drift}`);
  assert.ok(norm <= 1e-12, `|q| error ${norm}`);
});

/** A horizontal cantilever (root pinned, parented to a fixed body) under gravity: its tip's droop averaged over the last 2 s of 10. */
function cantileverDroop(iterations: number, L: number, N: number, rho: number, EI: number, GA: number, g: number): number {
  const ref = new Solver();
  ref.dt = 1 / 120;
  ref.gravity = -g;
  ref.iterations = iterations;
  const points: P[] = [];
  for (let i = 0; i <= N; i++) points.push([(i * L) / N, 0, 1]);
  const parent = anchorBody(ref, points[0]);
  const { particles } = rod(ref, points, rho, { stretchShear: GA, bendTwist: EI }, parent);
  let window = 0;
  let samples = 0;
  for (let s = 0; s < 1200; s++) {
    ref.step();
    if (s >= 960) {
      window += 1 - particles[N].positionLin[2];
      samples++;
    }
  }
  return window / samples;
}

test('rod: a cantilever droops as the discrete beam it is', () => {
  // L 0.4 m, 16 segments, 0.01 kg/m, EI 0.0785 N·m² (droop about 1% of L), GA 1e4 N
  const L = 0.4, N = 16, rho = 0.01, EI = 0.0785, GA = 1e4, g = 9.81;
  // The chain's small-angle droop: joint j (at particle j; joint 0 the parent's) turns by M_j l / EI, M_j the
  // moment of the lumped masses beyond it; plus the shear's wL²/(2GA)
  const l = L / N;
  const m = (k: number) => (k === N ? (rho * l) / 2 : rho * l);
  let discrete = (rho * g * L * L) / (2 * GA);
  for (let j = 0; j < N; j++) {
    let M = 0;
    for (let k = j + 1; k <= N; k++) M += m(k) * g * (k - j) * l;
    discrete += ((M * l) / EI) * (N - j) * l;
  }
  const continuum = (rho * g * L ** 4) / (8 * EI);
  const converged = cantileverDroop(50, L, N, rho, EI, GA, g);
  const ten = cantileverDroop(10, L, N, rho, EI, GA, g);
  console.log(`  cantilever tip droop at 50 iterations ${(converged * 1000).toFixed(4)} mm, the chain's ${(discrete * 1000).toFixed(4)} mm (${(100 * (converged / discrete - 1)).toFixed(2)}%); at 10 iterations ${(ten * 1000).toFixed(4)} mm; Euler-Bernoulli ${(continuum * 1000).toFixed(4)} mm`);
  assert.ok(Math.abs(converged / discrete - 1) <= 0.02, `droop ${converged} against ${discrete}`);
});

test('rod: turning the root frame turns an L-shaped rod’s far leg', () => {
  // Eight segments along x then eight along y, no gravity; the parent turns 90° about x over 0.5 s, then holds (read at 20 s)
  const ref = new Solver();
  ref.dt = 1 / 120;
  ref.gravity = 0;
  ref.iterations = 10;
  const s = 0.025;
  const points: P[] = [];
  for (let i = 0; i <= 8; i++) points.push([i * s, 0, 1]);
  for (let i = 1; i <= 8; i++) points.push([8 * s, i * s, 1]);
  const parent = anchorBody(ref, points[0]);
  const { particles, rods } = rod(ref, points, 0.01, { stretchShear: 1e3, bendTwist: 0.02 }, parent);
  for (let step = 0; step < 2400; step++) {
    const a = (Math.PI / 2) * Math.min(1, (step + 1) / 60);
    parent.positionAng.set([Math.sin(a / 2), 0, 0, Math.cos(a / 2)]);
    ref.step();
  }
  const tip = particles[16].positionLin;
  // The rigid turn of (8s, 8s, 1) about the x axis through (0, 0, 1): (8s, 0, 1 + 8s)
  const err = Math.hypot(tip[0] - 8 * s, tip[1], tip[2] - (1 + 8 * s));
  const norm = Math.max(...rods.map((r) => Math.abs(Math.hypot(...r.q) - 1)));
  console.log(`  L rod tip ${Array.from(tip, (v) => v.toFixed(4)).join(', ')}: ${(err * 1000).toFixed(3)} mm from the turned tip (${((100 * err) / (16 * s)).toFixed(3)}% of L), | |q| - 1 | ${norm.toExponential(2)}`);
  assert.ok(err <= 0.02 * 16 * s, `tip error ${err}`);
  assert.ok(norm <= 1e-9, `|q| error ${norm}`);
});

test('rod: a solver without a rod has no orientation pass', () => {
  const ref = new Solver();
  new Particle(ref, 1, 0.01, [0, 0, 1]);
  assert.equal(ref.rodOrientation, null);
});
