// The CPU reference's Stable Neo-Hookean tetrahedron (STE-3658, D5 slice 1, docs/SOFT_BODY_DESIGN.md §5.1):
// its per-vertex gradient and Hessian against finite differences, the Hessian's definiteness, rest, recovery
// from stretch, compression and inversion, a drop on a ground plane, and momentum in free flight.
//
// Bounds, stated before the first run (2026-12-04). Material E = 1e5 Pa, ν = 0.3, ρ = 1000 kg/m³ with the
// energy's μ, λ from snhParameters; a 0.1 m cube of 3 × 3 × 3 cells (64 particles, 135 tets, 1 kg); the solver
// at dt 1/120 and 20 iterations, the reference's other defaults; gravity 0 except in (e).
// (a) Over random deformations, including inverted (J < 0), flattened (J = 0), collapsed to a line and to a
//     point: the gradient within 1e-6 of central differences of the energy, relative to V₀(μ + λ)|g_i|, and
//     the Hessian block within 1e-5 of central differences of the gradient, relative to its norm; every
//     Hessian's smallest eigenvalue ≥ −1e-12 of its norm (PSD as derived, not clamped).
// (b) A single tet and the cube at rest, 100 steps: no particle moves more than 1e-10 m.
// (c) The cube stretched to 1.3 along x, and compressed to 0.8 in every direction, released at rest: total
//     volume within 1% of rest at 2 s, and within 2% over the last 0.5 s.
// (d) A single tet with one vertex reflected through the opposite face (J = −1), and one flattened (J = 0),
//     released at rest: after 2 s, J > 0 and |J − 1| ≤ 0.05.
// (e) The cube dropped from 0.05 m onto a frictionless ground plane (ParticlePlane on every particle), gravity
//     −10, 3 s: every particle finite at every step; the fastest particle under 1e-2 m/s over the last 0.25 s;
//     volume loss at most 3%; every tet's J > 0 at the end; no particle more than 1 mm into the plane.
// (f) Free flight, gravity 0, 1 s: translating at rest shape, linear momentum within 1e-12 of its start
//     (relative); spinning at 1 rad/s while moving at 0.5 m/s, starting stretched to 1.1 along x, linear
//     momentum within 1% of its start's magnitude and angular momentum (about the centre of mass) within 5%.
//     First run: the spinning, stretched cube's linear momentum missed (1.16% at 1 s; angular 1.59%, held).
//     Recorded, not moved: it is logged and not asserted, pending the lead's call. It is Gauss–Seidel not
//     converging, not the element: implicit Euler keeps momentum only at convergence, and a scratch run of the
//     same cube (worst |Δp| over the second) read 11.5%, 4.8%, 0.33% and 0.0000% at 10, 20, 50 and 200
//     iterations, nearly all of it from releasing the stretch (spinning alone, 0.60% at 20).
//     Lead's ruling (2026-12-04): (f) stays as stated, recorded as missed and logged, not asserted.
// Since 2026-12-04 (STE-3658 slice 2), stated before these first ran:
// - the element's momentum property, over the 400 tets of (a): the four gradients sum to 0 within 1e-12 of Σ|∇_i E|,
//   and their moments about a random point p (within 1 m of the origin) sum to 0 within 1e-12 of Σ|x_i − p| |∇_i E|;
// - (f)'s spinning, stretched cube at 200 iterations: linear momentum within 1e-5 of its start's magnitude at every
//   step of 1 s (the scratch run's worst over the second read under 5e-7), and angular momentum within 5% at 1 s
//   (implicit Euler's own loss of spin remains when converged; not measured at 200 iterations).
// Also: the lattice mesh is conforming (every face in one or two tets, the boundary's count as a box's), and
// the energy's stress linearises to Hooke's law with the Lamé parameters (Smith et al. 2018 §3.4).

import assert from 'node:assert/strict';
import { test } from 'node:test';
import { Particle, type Rigid } from '../src/avbd3d/ref/body.ts';
import { Solver } from '../src/avbd3d/ref/solver.ts';
import { lame, latticeTets, ParticlePlane, snhParameters, TetElement } from '../src/avbd3d/ref/tet.ts';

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
const HZ = 120;
const ITERATIONS = 20;

function solver(gravity = 0): Solver {
  const s = new Solver();
  s.dt = 1 / HZ;
  s.iterations = ITERATIONS;
  s.gravity = gravity;
  return s;
}

interface Body {
  particles: Rigid[];
  tets: TetElement[];
  restVolume: number;
}

/**
 * A soft body: particles at `rest` (a mass of ρV₀/4 from each tet a corner of), tets made at rest, then the
 * particles moved to `place(rest)` and given `velocity(position)`.
 */
function softBody(s: Solver, rest: Float64Array, tets: Uint32Array, place = (p: P): P => p, velocity = (_p: P): P => [0, 0, 0], radius = 0.25 * (SIDE / CELLS)): Body {
  const n = rest.length / 3;
  const mass = new Float64Array(n);
  for (let t = 0; t < tets.length; t += 4) {
    const q = [0, 1, 2, 3].map((k) => rest.subarray(3 * tets[t + k], 3 * tets[t + k] + 3));
    const v = TetElement.rest(q[0], q[1], q[2], q[3]).volume;
    for (let k = 0; k < 4; k++) mass[tets[t + k]] += (RHO * v) / 4;
  }
  const particles = Array.from({ length: n }, (_, i) => new Particle(s, mass[i], radius, rest.subarray(3 * i, 3 * i + 3)));
  const elements: TetElement[] = [];
  let restVolume = 0;
  for (let t = 0; t < tets.length; t += 4) {
    const e = new TetElement(s, particles[tets[t]], particles[tets[t + 1]], particles[tets[t + 2]], particles[tets[t + 3]], MATERIAL);
    elements.push(e);
    restVolume += e.restVolume;
  }
  for (const p of particles) {
    const x = place([p.positionLin[0], p.positionLin[1], p.positionLin[2]]);
    p.positionLin.set(x);
    p.velocityLin.set(velocity(x));
  }
  return { particles, tets: elements, restVolume };
}

function cube(s: Solver, place?: (p: P) => P, velocity?: (p: P) => P): Body {
  const { positions, tets } = latticeTets(CELLS, CELLS, CELLS, SIDE / CELLS);
  return softBody(s, positions, tets, place, velocity);
}

const volume = (b: Body) => b.tets.reduce((sum, t) => sum + t.restVolume * t.volumeRatio(), 0);

function momentum(b: Body): { linear: P; angular: P } {
  let m = 0;
  const c: P = [0, 0, 0];
  const lin: P = [0, 0, 0];
  for (const p of b.particles) {
    m += p.mass;
    for (let k = 0; k < 3; k++) {
      c[k] += p.mass * p.positionLin[k];
      lin[k] += p.mass * p.velocityLin[k];
    }
  }
  for (let k = 0; k < 3; k++) c[k] /= m;
  const ang: P = [0, 0, 0];
  for (const p of b.particles) {
    const r = [p.positionLin[0] - c[0], p.positionLin[1] - c[1], p.positionLin[2] - c[2]];
    const v = p.velocityLin;
    ang[0] += p.mass * (r[1] * v[2] - r[2] * v[1]);
    ang[1] += p.mass * (r[2] * v[0] - r[0] * v[2]);
    ang[2] += p.mass * (r[0] * v[1] - r[1] * v[0]);
  }
  return { linear: lin, angular: ang };
}

const norm = (v: ArrayLike<number>) => Math.hypot(v[0], v[1], v[2]);
const diff = (a: ArrayLike<number>, b: ArrayLike<number>) => Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);

/** Eigenvalues of a symmetric 3×3 (row-major), by cyclic Jacobi. */
function eigenvalues(h: ArrayLike<number>): number[] {
  const a = [[h[0], h[1], h[2]], [h[3], h[4], h[5]], [h[6], h[7], h[8]]];
  for (let sweep = 0; sweep < 50; sweep++) {
    const off = a[0][1] ** 2 + a[0][2] ** 2 + a[1][2] ** 2;
    if (off <= 1e-300) break;
    for (const [p, q] of [[0, 1], [0, 2], [1, 2]]) {
      if (a[p][q] === 0) continue;
      const theta = (a[q][q] - a[p][p]) / (2 * a[p][q]);
      const t = Math.sign(theta || 1) / (Math.abs(theta) + Math.sqrt(theta * theta + 1));
      const c = 1 / Math.sqrt(t * t + 1);
      const sn = t * c;
      for (let k = 0; k < 3; k++) {
        const akp = a[k][p], akq = a[k][q];
        a[k][p] = c * akp - sn * akq;
        a[k][q] = sn * akp + c * akq;
      }
      for (let k = 0; k < 3; k++) {
        const apk = a[p][k], aqk = a[q][k];
        a[p][k] = c * apk - sn * aqk;
        a[q][k] = sn * apk + c * aqk;
      }
    }
  }
  return [a[0][0], a[1][1], a[2][2]];
}

test('tet lattice: 5 tets a cell, positively oriented, conforming, filling the box', () => {
  const { positions, tets } = latticeTets(CELLS, CELLS, CELLS, SIDE / CELLS);
  assert.equal(positions.length / 3, (CELLS + 1) ** 3);
  assert.equal(tets.length / 4, 5 * CELLS ** 3);
  const faces = new Map<string, number>();
  let total = 0;
  for (let t = 0; t < tets.length; t += 4) {
    const q = [0, 1, 2, 3].map((k) => positions.subarray(3 * tets[t + k], 3 * tets[t + k] + 3));
    total += TetElement.rest(q[0], q[1], q[2], q[3]).volume; // throws if inverted or degenerate
    const v = [tets[t], tets[t + 1], tets[t + 2], tets[t + 3]];
    for (let skip = 0; skip < 4; skip++) {
      const key = v.filter((_, k) => k !== skip).sort((x, y) => x - y).join(',');
      faces.set(key, (faces.get(key) ?? 0) + 1);
    }
  }
  assert.ok(Math.abs(total - SIDE ** 3) <= 1e-15, `volume ${total}`);
  const counts = [...faces.values()];
  assert.ok(counts.every((c) => c === 1 || c === 2), 'every face in one or two tets');
  assert.equal(counts.filter((c) => c === 1).length, 2 * 6 * CELLS * CELLS, 'two boundary triangles a cell face');
  assert.deepEqual([...latticeTets(2, 1, 1, 1).tets].length / 4, 10);
});

test('tet: the energy\'s stress linearises to Hooke\'s law with the Lamé parameters (Smith et al. 2018 §3.4)', () => {
  const s = solver();
  const L = lame(E, NU);
  const ps = [[0, 0, 0], [0.1, 0, 0], [0, 0.1, 0], [0, 0, 0.1]].map((p) => new Particle(s, 1, 0.01, p));
  const tet = new TetElement(s, ps[0], ps[1], ps[2], ps[3], MATERIAL);
  const eps = 1e-6;
  // F = I + εS (S symmetric): P ≈ 2μ_L εS + λ_L tr(εS) I. With D_m = 0.1 I, the force on vertex l (1..3) is
  // V₀ P e_l / 0.1, so P's column l is grad_l · 0.1 / V₀
  const S = [[0.3, 0.1, -0.2], [0.1, -0.5, 0.4], [-0.2, 0.4, 0.7]];
  for (let l = 1; l <= 3; l++) for (let r = 0; r < 3; r++) ps[l].positionLin[r] = 0.1 * ((r === l - 1 ? 1 : 0) + eps * S[r][l - 1]);
  const trace = S[0][0] + S[1][1] + S[2][2];
  const grad = new Float64Array(3);
  const hess = new Float64Array(9);
  for (let l = 1; l <= 3; l++) {
    tet.block(l, grad, hess);
    for (let r = 0; r < 3; r++) {
      const p = (grad[r] * 0.1) / tet.restVolume;
      const hooke = 2 * L.mu * eps * S[r][l - 1] + (r === l - 1 ? L.lambda * eps * trace : 0);
      assert.ok(Math.abs(p - hooke) <= 1e-5 * L.mu * eps, `P[${r}][${l - 1}] ${p} against Hooke ${hooke}`);
    }
  }
});

type Kind = 'random' | 'inverted' | 'flat' | 'line' | 'point';

/**
 * The 400 deformed tets of the finite-difference test (seed 3658), 80 of each kind: random, inverted (J < 0),
 * flattened (J = 0), crushed to a line and to a point. `each` sees each tet at its deformed positions.
 */
function deformedTets(each: (tet: TetElement, kind: Kind, ps: Rigid[]) => void): void {
  const r = rng(3658);
  const s = solver();
  const ps = [0, 1, 2, 3].map(() => new Particle(s, 1, 0.01, [0, 0, 0]));
  for (let trial = 0; trial < 400; trial++) {
    // A rest tet: a random, reasonably shaped one about 0.1 m across
    let rest: P[];
    for (;;) {
      rest = [0, 1, 2, 3].map(() => [0.1 * r(), 0.1 * r(), 0.1 * r()] as P);
      const a = rest[1].map((v, k) => v - rest[0][k]), b = rest[2].map((v, k) => v - rest[0][k]), c = rest[3].map((v, k) => v - rest[0][k]);
      const det = a[0] * (b[1] * c[2] - b[2] * c[1]) - a[1] * (b[0] * c[2] - b[2] * c[0]) + a[2] * (b[0] * c[1] - b[1] * c[0]);
      if (Math.abs(det) < 2e-4) continue;
      if (det < 0) [rest[1], rest[2]] = [rest[2], rest[1]];
      break;
    }
    rest.forEach((p, k) => ps[k].positionLin.set(p));
    const tet = new TetElement(s, ps[0], ps[1], ps[2], ps[3], MATERIAL);
    // A deformation of the chosen kind
    const kind = (['random', 'inverted', 'flat', 'line', 'point'] as const)[trial % 5];
    const x: P[] = rest.map((p) => p.map((v) => v + 0.05 * (r() - 0.5)) as P);
    x.forEach((p, k) => ps[k].positionLin.set(p));
    if (kind === 'inverted' && tet.volumeRatio() > 0) {
      // x3 reflected through the plane of x0, x1, x2 (which flips J's sign)
      const a = x[1].map((v, k) => v - x[0][k]), b = x[2].map((v, k) => v - x[0][k]);
      const n = [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
      const l = Math.hypot(n[0], n[1], n[2]);
      const h = ((x[3][0] - x[0][0]) * n[0] + (x[3][1] - x[0][1]) * n[1] + (x[3][2] - x[0][2]) * n[2]) / (l * l);
      x[3] = x[3].map((v, k) => v - 2 * h * n[k]) as P;
    } else if (kind === 'flat') {
      const w = [r(), r(), r()];
      const sum = w[0] + w[1] + w[2];
      x[3] = [0, 1, 2].map((k) => (w[0] * x[0][k] + w[1] * x[1][k] + w[2] * x[2][k]) / sum) as P;
    } else if (kind === 'line') {
      const dir = [r() - 0.5, r() - 0.5, r() - 0.5];
      for (let v = 1; v < 4; v++) {
        const t = (r() - 0.5) * 0.1;
        x[v] = x[0].map((c, k) => c + t * dir[k]) as P;
      }
    } else if (kind === 'point') {
      for (let v = 1; v < 4; v++) x[v] = [...x[0]] as P;
    }
    x.forEach((p, k) => ps[k].positionLin.set(p));
    const j = tet.volumeRatio();
    if (kind === 'inverted') assert.ok(j < 0, `inverted J ${j}`);
    if (kind !== 'random' && kind !== 'inverted') assert.ok(Math.abs(j) < 1e-9, `${kind} J ${j}`);
    each(tet, kind, ps);
    tet.destroy();
  }
}

test('tet: gradient and Hessian against finite differences, PSD over random, inverted, flat and collapsed tets', () => {
  const grad = new Float64Array(3);
  const hess = new Float64Array(9);
  const gp = new Float64Array(3);
  const gm = new Float64Array(3);
  const kinds = { random: 0, inverted: 0, flat: 0, line: 0, point: 0 };
  let worstGrad = 0;
  let worstHess = 0;
  let worstEig = Infinity;
  deformedTets((tet, kind, ps) => {
    kinds[kind]++;
    for (let corner = 0; corner < 4; corner++) {
      tet.block(corner, grad, hess);
      const g = corner === 0 ? [0, 1, 2].map((k) => -(tet.restInverse[k] + tet.restInverse[3 + k] + tet.restInverse[6 + k])) : [...tet.restInverse.subarray(3 * (corner - 1), 3 * corner)];
      const gradScale = tet.restVolume * (tet.mu + tet.lambda) * norm(g);
      const p = ps[corner].positionLin;
      const h = 1e-5;
      for (let k = 0; k < 3; k++) {
        const x0 = p[k];
        p[k] = x0 + h;
        const ep = tet.energy();
        tet.block(corner, gp, hess.slice());
        p[k] = x0 - h;
        const em = tet.energy();
        tet.block(corner, gm, hess.slice());
        p[k] = x0;
        const fd = (ep - em) / (2 * h);
        worstGrad = Math.max(worstGrad, Math.abs(fd - grad[k]) / gradScale);
        tet.block(corner, grad, hess);
        const hnorm = Math.hypot(...hess);
        for (let row = 0; row < 3; row++) worstHess = Math.max(worstHess, Math.abs((gp[row] - gm[row]) / (2 * h) - hess[row * 3 + k]) / hnorm);
      }
      const hnorm = Math.hypot(...hess);
      for (let a = 0; a < 3; a++) for (let b = 0; b < 3; b++) assert.equal(hess[a * 3 + b], hess[b * 3 + a], 'symmetric');
      worstEig = Math.min(worstEig, Math.min(...eigenvalues(hess)) / hnorm);
    }
  });
  console.log(`tet FD: ${JSON.stringify(kinds)}; worst gradient error ${worstGrad.toExponential(2)}, Hessian ${worstHess.toExponential(2)}, smallest eigenvalue over norm ${worstEig.toExponential(2)}`);
  assert.ok(worstGrad <= 1e-6, `gradient ${worstGrad}`);
  assert.ok(worstHess <= 1e-5, `Hessian ${worstHess}`);
  assert.ok(worstEig >= -1e-12, `smallest eigenvalue over norm ${worstEig}`);
});

test('tet: a single tet and the lattice cube at rest stay at rest to round-off', () => {
  for (const which of ['tet', 'cube'] as const) {
    const s = solver();
    const body = which === 'cube' ? cube(s) : softBody(s, Float64Array.of(0, 0, 0, 0.1, 0, 0, 0, 0.1, 0, 0, 0, 0.1), Uint32Array.of(0, 1, 2, 3));
    const start = body.particles.map((p) => [...p.positionLin]);
    for (let k = 0; k < 100; k++) s.step();
    const moved = Math.max(...body.particles.map((p, i) => diff(p.positionLin, start[i])));
    console.log(`tet rest (${which}): largest move over 100 steps ${moved.toExponential(2)} m`);
    assert.ok(moved <= 1e-10, `${which}: moved ${moved}`);
  }
});

test('tet: a stretched and a compressed cube return to rest volume', () => {
  const cases: [string, (p: P) => P][] = [
    ['stretched 1.3 along x', ([x, y, z]) => [1.3 * x, y, z]],
    ['compressed 0.8', ([x, y, z]) => [0.8 * x, 0.8 * y, 0.8 * z]],
  ];
  for (const [name, place] of cases) {
    const s = solver();
    const body = cube(s, place);
    const start = volume(body) / body.restVolume;
    let tail = 0;
    const steps = 2 * HZ;
    for (let k = 1; k <= steps; k++) {
      s.step();
      if (k > steps - HZ / 2) tail = Math.max(tail, Math.abs(volume(body) / body.restVolume - 1));
    }
    const end = Math.abs(volume(body) / body.restVolume - 1);
    console.log(`tet cube ${name}: volume ${start.toFixed(3)} of rest at release, off by ${(100 * end).toExponential(2)}% at 2 s, at most ${(100 * tail).toExponential(2)}% over the last 0.5 s`);
    assert.ok(end <= 0.01, `${name}: ${end} at 2 s`);
    assert.ok(tail <= 0.02, `${name}: ${tail} over the last 0.5 s`);
  }
});

test('tet: an inverted and a flattened tet recover', () => {
  const cases: [string, number][] = [['inverted', -0.1], ['flattened', 0]];
  for (const [name, z] of cases) {
    const s = solver();
    const body = softBody(s, Float64Array.of(0, 0, 0, 0.1, 0, 0, 0, 0.1, 0, 0, 0, 0.1), Uint32Array.of(0, 1, 2, 3), (p) => (p[2] > 0 ? [p[0], p[1], z] : p));
    const tet = body.tets[0];
    const start = tet.volumeRatio();
    for (let k = 0; k < 2 * HZ; k++) s.step();
    const j = tet.volumeRatio();
    console.log(`tet ${name}: J ${start} at release, ${j.toFixed(5)} after 2 s`);
    assert.ok(j > 0 && Math.abs(j - 1) <= 0.05, `${name}: J ${j}`);
  }
});

test('tet: a cube dropped on a ground plane stays finite and settles, keeping its volume', () => {
  const s = solver(-10);
  const drop = 0.05;
  const body = cube(s, ([x, y, z]) => [x, y, z + drop + 0.25 * (SIDE / CELLS)]);
  for (const p of body.particles) new ParticlePlane(s, p, [0, 0, 1], 0);
  const steps = 3 * HZ;
  let finite = true;
  let tailSpeed = 0;
  let deepest = -Infinity;
  for (let k = 1; k <= steps; k++) {
    s.step();
    for (const p of body.particles) {
      finite &&= p.positionLin.every(Number.isFinite) && p.velocityLin.every(Number.isFinite);
      deepest = Math.max(deepest, p.radius - p.positionLin[2]);
    }
    if (k > steps - HZ / 4) tailSpeed = Math.max(tailSpeed, ...body.particles.map((p) => norm(p.velocityLin)));
  }
  const loss = 1 - volume(body) / body.restVolume;
  // Sag (logged, not bounded): the top layer's mean height over the bottom's against the uniaxial estimate
  // ρgh²/(2E) of a column under its own weight. Particles are numbered x fastest, then y, then z
  const layer = (CELLS + 1) ** 2;
  const meanZ = (from: number) => body.particles.slice(from, from + layer).reduce((sum, p) => sum + p.positionLin[2], 0) / layer;
  const sag = SIDE - (meanZ(CELLS * layer) - meanZ(0));
  console.log(`tet cube drop: sag ${(1e3 * sag).toFixed(3)} mm against ρgh²/(2E) ${((1e3 * RHO * 10 * SIDE * SIDE) / (2 * E)).toFixed(3)} mm`);
  const minJ = Math.min(...body.tets.map((t) => t.volumeRatio()));
  console.log(`tet cube drop: fastest particle over the last 0.25 s ${tailSpeed.toExponential(2)} m/s, volume loss ${(100 * loss).toFixed(3)}%, smallest J ${minJ.toFixed(4)}, deepest into the plane ${(1e3 * deepest).toExponential(2)} mm`);
  assert.ok(finite, 'finite');
  assert.ok(tailSpeed < 1e-2, `speed ${tailSpeed}`);
  assert.ok(loss <= 0.03, `volume loss ${loss}`);
  assert.ok(minJ > 0, `smallest J ${minJ}`);
  assert.ok(deepest <= 1e-3, `${deepest} m into the plane`);
});

test('tet: momentum in free flight', () => {
  {
    const s = solver();
    const body = cube(s, undefined, () => [0.5, -0.2, 0.3]);
    const p0 = momentum(body).linear;
    for (let k = 0; k < HZ; k++) s.step();
    const err = diff(momentum(body).linear, p0) / norm(p0);
    console.log(`tet free flight, translating: linear momentum off by ${err.toExponential(2)}`);
    assert.ok(err <= 1e-12, `translating: ${err}`);
  }
  {
    const s = solver();
    const axis = [0.3, 0.5, 1];
    const l = norm(axis);
    const w = axis.map((v) => v / l); // 1 rad/s
    const c = [0.5 * SIDE * 1.1, 0.5 * SIDE, 0.5 * SIDE];
    const body = cube(s, ([x, y, z]) => [1.1 * x, y, z], (p) => {
      const r = [p[0] - c[0], p[1] - c[1], p[2] - c[2]];
      return [0.5 + w[1] * r[2] - w[2] * r[1], w[2] * r[0] - w[0] * r[2], w[0] * r[1] - w[1] * r[0]];
    });
    const m0 = momentum(body);
    for (let k = 0; k < HZ; k++) s.step();
    const m1 = momentum(body);
    const lin = diff(m1.linear, m0.linear) / norm(m0.linear);
    const ang = diff(m1.angular, m0.angular) / norm(m0.angular);
    console.log(`tet free flight, spinning and stretched: linear momentum off by ${(100 * lin).toFixed(4)}%, angular ${(100 * ang).toFixed(3)}%`);
    // The stated 1% on linear momentum was missed on the first run (see the header); logged, not asserted
    assert.ok(ang <= 0.05, `angular ${ang}`);
  }
});

test('tet: the four gradients sum to zero and so do their moments (linear and angular momentum of the element)', () => {
  const r = rng(3751);
  const grad = new Float64Array(3);
  const hess = new Float64Array(9);
  let worstSum = 0;
  let worstMoment = 0;
  deformedTets((tet, _kind, ps) => {
    const p = [r() * 2 - 1, r() * 2 - 1, r() * 2 - 1].map((v) => v / Math.sqrt(3));
    const sum = [0, 0, 0];
    const moment = [0, 0, 0];
    let sumScale = 0;
    let momentScale = 0;
    for (let corner = 0; corner < 4; corner++) {
      tet.block(corner, grad, hess);
      const x = ps[corner].positionLin;
      const d = [x[0] - p[0], x[1] - p[1], x[2] - p[2]];
      for (let k = 0; k < 3; k++) sum[k] += grad[k];
      moment[0] += d[1] * grad[2] - d[2] * grad[1];
      moment[1] += d[2] * grad[0] - d[0] * grad[2];
      moment[2] += d[0] * grad[1] - d[1] * grad[0];
      sumScale += norm(grad);
      momentScale += norm(d) * norm(grad);
    }
    // A tet crushed to a point has no force at all (F = 0): its sums are then exactly 0
    worstSum = Math.max(worstSum, sumScale > 0 ? norm(sum) / sumScale : norm(sum));
    worstMoment = Math.max(worstMoment, momentScale > 0 ? norm(moment) / momentScale : norm(moment));
  });
  console.log(`tet momentum property: worst |Σ ∇_i E| ${worstSum.toExponential(2)} of Σ|∇_i E|, worst |Σ (x_i − p) × ∇_i E| ${worstMoment.toExponential(2)} of Σ|x_i − p| |∇_i E|`);
  assert.ok(worstSum <= 1e-12, `sum ${worstSum}`);
  assert.ok(worstMoment <= 1e-12, `moment ${worstMoment}`);
});

test('tet: momentum in free flight at 200 iterations (converged)', () => {
  const s = solver();
  s.iterations = 200;
  const axis = [0.3, 0.5, 1];
  const l = norm(axis);
  const w = axis.map((v) => v / l); // 1 rad/s
  const c = [0.5 * SIDE * 1.1, 0.5 * SIDE, 0.5 * SIDE];
  const body = cube(s, ([x, y, z]) => [1.1 * x, y, z], (p) => {
    const r = [p[0] - c[0], p[1] - c[1], p[2] - c[2]];
    return [0.5 + w[1] * r[2] - w[2] * r[1], w[2] * r[0] - w[0] * r[2], w[0] * r[1] - w[1] * r[0]];
  });
  const m0 = momentum(body);
  let lin = 0;
  for (let k = 0; k < HZ; k++) {
    s.step();
    lin = Math.max(lin, diff(momentum(body).linear, m0.linear) / norm(m0.linear));
  }
  const ang = diff(momentum(body).angular, m0.angular) / norm(m0.angular);
  console.log(`tet free flight at 200 iterations, spinning and stretched: linear momentum off by at most ${lin.toExponential(2)} over 1 s, angular ${(100 * ang).toFixed(3)}% at 1 s`);
  assert.ok(lin <= 1e-5, `linear ${lin}`);
  assert.ok(ang <= 0.05, `angular ${ang}`);
});

test('tet: construction checks', () => {
  const s = solver();
  const ps = [[0, 0, 0], [0.1, 0, 0], [0, 0.1, 0], [0, 0, 0.1]].map((p) => new Particle(s, 1, 0.01, p));
  assert.throws(() => new TetElement(s, ps[0], ps[2], ps[1], ps[3], MATERIAL), /inverted or degenerate/);
  assert.throws(() => new TetElement(s, ps[0], ps[1], ps[1], ps[3], MATERIAL), /four different/);
  assert.throws(() => lame(E, 0.5), RangeError);
  const forces = s.forces.length;
  const tet = new TetElement(s, ps[0], ps[1], ps[2], ps[3], MATERIAL);
  assert.ok(ps.every((p) => p.forces.includes(tet)));
  tet.destroy();
  assert.equal(s.forces.length, forces);
  assert.ok(ps.every((p) => !p.forces.includes(tet)));
});
