// STE-3758 leak probe (scratch; lead's request 2026-12-05: where the leak comes from, before any remedy). Nothing in src/.
// Scene (the issue's): a 3³ lattice cube of 0.1 m (64 particles, 135 tets, 1 kg, E 1e5 Pa, ν 0.3), released at rest
// from a uniform stretch s about its centre, gravity 0, 60 Hz, 120 steps (2 s), no damping. Measures: linear momentum
// p (kg·m/s; the cube is 1 kg, so also its centroid speed) and angular momentum L about the centroid (spin ω = I⁻¹L,
// rad/s); per step |Δp|, |ΔL|. Exact answer: p = 0 and L = 0 for all time (released at rest, no external force).
// Configurations: CPU reference at 10, 20, 40, 160 and 1600 iterations; GPU (GpuSolver3D seeded from the reference)
// with sequential colours (the reference's order) and with its own graph colouring, at 10, 20, 40, 160.
// Expectations, stated before the first run (stop on a miss):
// (E1) Mechanism. At the end of every step of every CPU run, the elastic forces sum to zero, |Σ_i ∇_i E| ≤ 1e-9 Σ_i
//      |∇_i E|, and their moment too, |Σ_i (x_i − c) × ∇_i E| ≤ 1e-9 Σ_i |x_i − c||∇_i E| (the energy is invariant to
//      rigid motion). So the step's momentum change Σ m_i (x_i − x̃_i)/h is h Σ_i r_i, r_i = m_i(x_i − x̃_i)/h² + ∇_i E
//      the particle's residual: the leak is the unconverged residual, nothing else. Checked: Δp against h Σ r_i to 1e-9
//      relative of h Σ|r_i|.
// (E2) Convergence, CPU, s = 30%: the end centroid speed and spin both fall strictly from 10 to 20 to 40 to 160
//      iterations; at 20 they are the issue's 0.35 m/s and 1.19 rad/s (to 2 figures); at 160 each is below 5% of its
//      20-iteration value; at 1600 below 1e-4 m/s and 1e-3 rad/s.
// (E3) Within the release step (CPU, s = 30%, the step stopped after k iterations, k = 1..160): |p^(k)| at k = 160 is
//      between 0.01 and 0.2 of its value at k = 20 (the residual fell about 2.2% an iteration between 200 and 400).
// (E4) Strain, CPU, 20 iterations: end centroid speed and spin smaller at s = 2% and 10% than at 30%;
//      speed(10%)/speed(2%) between 3 and 10 (5 if the leak is linear in the strain).
// (E5) Contacts, CPU, s = 30%, gravity −10 (z), the cube's bottom layer resting on a frictionless ParticlePlane
//      (normal z), 120 steps: the horizontal momentum (p_x, p_y) and L_z are conserved exactly by the physics, so any
//      is leak; at 20 iterations the horizontal centroid speed at the end is above 1e-3 m/s (the leak is not a
//      free-body effect) and it falls from 20 to 40 to 160 iterations.
// (E6) GPU, s = 30%: with sequential colours the end centroid speed and spin at 20 iterations are the reference's
//      within 5%; with its own colouring they are within a factor 3 of the reference's at 20 iterations, and both
//      colourings fall from 10 to 20 to 40 to 160.
// (E7) Logged only: the pour's settings (120 Hz, 10 iterations) at s = 2, 10, 30% on the CPU and the GPU (own
//      colouring); the per-step |Δp| of the first 10 steps and the steady rate late in the run; the residual
//      (largest |r_i| over the largest |∇_i E|) per k within the release step.
//
// Results (2026-12-05, M4 Max, CPU reference and headless Dawn; docs/FINDINGS.md 2026-12-05 "The tet solve's momentum
// leak"). Met: E1 at 10, 20 and 40 iterations (Σ∇E 3.1e-13 to 1.2e-11, Δp − hΣr 6.4e-13 to 4.2e-11), E2's monotone fall,
// its issue figures (0.350 m/s, 1.19 rad/s) and its 1600 bound, E2's drift at 160 (4.3% of 20's), E3 (0.044), E4's
// "smaller than 30%", E5, E6's sequential colours (1.0000× the reference's) and both colourings' fall.
// Missed, recorded as stated (lead's ruling 2026-12-05):
//   - E1 at 160 iterations (Δp − hΣr 1.48e-8 against 1e-9) and at 1600 (Σ∇E 0.165, moment 0.079, identity 0.164): the
//     measures are relative to Σ|∇E| and hΣ|r|, which vanish as the converged cube comes to rest.
//     Added after the first run (2026-12-05, arithmetic on the same output, no new threshold): the absolute |Δp| per
//     step, 5.2e-8 kg·m/s late in the run at 160 iterations, 8.4e-15 to 3.4e-17 at 1600 (round-off).
//   - E2: spin at 160 iterations 5.97% of 20's, against below 5%.
//   - E4: speed(10%)/speed(2%) 25.1, against [3, 10]: the leak grows about quadratically with the strain, not linearly.
//   - E6: the GPU's own colouring (8 colours) at 20 iterations drifts at 0.090× the reference's (spin 1.10×), against
//     within a factor 3: the colouring order changes the linear leak by an order of magnitude, not the spin.
//
// Usage: node --experimental-transform-types --no-warnings scripts/tet-momentum-leak.ts [cpu|gpu] (both by default).
// CPU part about a minute (1600 iterations included), GPU part about two (sequential colours at 160 iterations).

import { Particle, type Rigid } from '../src/avbd3d/ref/body.ts';
import { Solver } from '../src/avbd3d/ref/solver.ts';
import { latticeTets, ParticlePlane, snhParameters, TetElement } from '../src/avbd3d/ref/tet.ts';
type P = [number, number, number];
const MATERIAL = snhParameters(1e5, 0.3);
const SIDE = 0.1, CELLS = 3, C = SIDE / 2;
const L = latticeTets(CELLS, CELLS, CELLS, SIDE / CELLS);
const N = L.positions.length / 3;
const MASS = new Float64Array(N);
for (let t = 0; t < L.tets.length; t += 4) { const q = [0, 1, 2, 3].map((k) => L.positions.subarray(3 * L.tets[t + k], 3 * L.tets[t + k] + 3)); const v = TetElement.rest(q[0], q[1], q[2], q[3]).volume; for (let k = 0; k < 4; k++) MASS[L.tets[t + k]] += (1000 * v) / 4; }
const TOTAL = MASS.reduce((a, b) => a + b, 0);
const cross = (u: ArrayLike<number>, v: ArrayLike<number>): P => [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]];
const norm = (v: ArrayLike<number>) => Math.hypot(v[0], v[1], v[2]);
const fmt = (x: number) => x.toExponential(2);

export interface Scene { s: Solver; ps: Rigid[]; tets: TetElement[] }
/** The cube released from stretch `st` about its centre; with `plane`, gravity −10 and its bottom layer on a frictionless plane z = 0. */
export function scene(st: number, iterations: number, hz = 60, plane = false): Scene {
  const s = new Solver();
  s.dt = 1 / hz; s.iterations = iterations; s.gravity = plane ? -10 : 0;
  const r = 0.25 * (SIDE / CELLS);
  const lift = plane ? r - (C - (1 + st) * C) : 0; // bottom layer (z = 0 at rest) at z = r after the stretch
  const ps = Array.from({ length: N }, (_, i) => {
    const p = L.positions.subarray(3 * i, 3 * i + 3);
    return new Particle(s, MASS[i], r, [C + (1 + st) * (p[0] - C), C + (1 + st) * (p[1] - C), C + (1 + st) * (p[2] - C) + lift]);
  });
  // Rest shape: the lattice (TetElement takes rest from the positions at construction), so build at rest, then place
  for (let i = 0; i < N; i++) ps[i].positionLin.set(L.positions.subarray(3 * i, 3 * i + 3));
  const tets: TetElement[] = [];
  for (let t = 0; t < L.tets.length; t += 4) tets.push(new TetElement(s, ps[L.tets[t]], ps[L.tets[t + 1]], ps[L.tets[t + 2]], ps[L.tets[t + 3]], MATERIAL));
  for (let i = 0; i < N; i++) { const p = L.positions.subarray(3 * i, 3 * i + 3); ps[i].positionLin.set([C + (1 + st) * (p[0] - C), C + (1 + st) * (p[1] - C), C + (1 + st) * (p[2] - C) + lift]); }
  if (plane) for (const p of ps) new ParticlePlane(s, p, [0, 0, 1], 0);
  return { s, ps, tets };
}

/** p, L about the centroid, ω = I⁻¹L, from positions x(i) and velocities v(i). */
export function motion(x: (i: number) => ArrayLike<number>, v: (i: number) => ArrayLike<number>) {
  const c = [0, 0, 0], p: P = [0, 0, 0];
  for (let i = 0; i < N; i++) for (let k = 0; k < 3; k++) { c[k] += (MASS[i] * x(i)[k]) / TOTAL; p[k] += MASS[i] * v(i)[k]; }
  const Lc: P = [0, 0, 0]; const I = new Array(9).fill(0);
  for (let i = 0; i < N; i++) {
    const r = [x(i)[0] - c[0], x(i)[1] - c[1], x(i)[2] - c[2]];
    const t = cross(r, v(i)); const rr = r[0] ** 2 + r[1] ** 2 + r[2] ** 2;
    for (let a = 0; a < 3; a++) { Lc[a] += MASS[i] * t[a]; for (let b = 0; b < 3; b++) I[3 * a + b] += MASS[i] * ((a === b ? rr : 0) - r[a] * r[b]); }
  }
  const [a, b, cc, d, e, f, g, h, k] = I;
  const det = a * (e * k - f * h) - b * (d * k - f * g) + cc * (d * h - e * g);
  const inv = [e * k - f * h, cc * h - b * k, b * f - cc * e, f * g - d * k, a * k - cc * g, cc * d - a * f, d * h - e * g, b * g - a * h, a * e - b * d].map((q) => q / det);
  const w: P = [0, 1, 2].map((r) => inv[3 * r] * Lc[0] + inv[3 * r + 1] * Lc[1] + inv[3 * r + 2] * Lc[2]) as P;
  return { p, L: Lc, w, c };
}
const ofScene = (sc: Scene) => motion((i) => sc.ps[i].positionLin, (i) => sc.ps[i].velocityLin);

const grad = new Float64Array(3), hess = new Float64Array(9);
/** E1 at the end of a step: the elastic forces' sum and moment (relative), and Δp against h Σ r (relative). */
function e1(sc: Scene, pBefore: P) {
  const { s, ps, tets } = sc; const h = s.dt;
  const gsum = [0, 0, 0], msum = [0, 0, 0]; let gabs = 0, mabs = 0;
  const gi = ps.map(() => [0, 0, 0]);
  for (const t of tets) t.bodies.forEach((b, corner) => { t.block(corner, grad, hess); const i = ps.indexOf(b); for (let k = 0; k < 3; k++) gi[i][k] += grad[k]; });
  const c = ofScene(sc).c;
  ps.forEach((b, i) => {
    const r = [b.positionLin[0] - c[0], b.positionLin[1] - c[1], b.positionLin[2] - c[2]];
    const m = cross(r, gi[i]);
    for (let k = 0; k < 3; k++) { gsum[k] += gi[i][k]; msum[k] += m[k]; }
    gabs += norm(gi[i]); mabs += norm(r) * norm(gi[i]);
  });
  // residual r_i = m (x − x̃)/h² + ∇E; Δp = Σ m(x − x̃)/h (gravity 0: x̃ = x⁻ + h v⁻ is inertialLin)
  const rs = [0, 0, 0]; let rabs = 0; const dp = [0, 0, 0];
  ps.forEach((b, i) => { for (let k = 0; k < 3; k++) { const mi = b.mass * (b.positionLin[k] - b.inertialLin[k]); dp[k] += mi / h; const rk = mi / (h * h) + gi[i][k]; rs[k] += rk; } rabs += Math.hypot(...[0, 1, 2].map((k) => b.mass * (b.positionLin[k] - b.inertialLin[k]) / (h * h) + gi[i][k])); });
  const p = ofScene(sc).p;
  const dpActual = [p[0] - pBefore[0], p[1] - pBefore[1], p[2] - pBefore[2]];
  return { force: norm(gsum) / gabs, moment: norm(msum) / mabs, identity: norm([dpActual[0] - h * rs[0], dpActual[1] - h * rs[1], dpActual[2] - h * rs[2]]) / (h * rabs), resid: rabs, gmax: Math.max(...gi.map(norm)), rmax: Math.max(...ps.map((b, i) => Math.hypot(...[0, 1, 2].map((k) => b.mass * (b.positionLin[k] - b.inertialLin[k]) / (h * h) + gi[i][k])))) };
}

const misses: string[] = [];
const expect = (ok: boolean, what: string) => { if (!ok) { misses.push(what); console.log(`MISS: ${what}`); } };
const only = process.argv[2];

if (!only || only === 'cpu') {
  // E1, E2: free cube at 30%
  console.log(`=== E1/E2: free cube, s 30%, 60 Hz, 120 steps (CPU)`);
  const end: Record<number, { v: number; w: number }> = {};
  for (const it of [10, 20, 40, 160, 1600]) {
    const sc = scene(0.3, it);
    let worst = { force: 0, moment: 0, identity: 0 };
    const dps: number[] = [], dLs: number[] = [];
    let prev = ofScene(sc);
    for (let n = 0; n < 120; n++) {
      sc.s.step();
      const e = e1(sc, prev.p);
      worst = { force: Math.max(worst.force, e.force), moment: Math.max(worst.moment, e.moment), identity: Math.max(worst.identity, e.identity) };
      const now = ofScene(sc);
      dps.push(norm([now.p[0] - prev.p[0], now.p[1] - prev.p[1], now.p[2] - prev.p[2]]));
      dLs.push(norm([now.L[0] - prev.L[0], now.L[1] - prev.L[1], now.L[2] - prev.L[2]]));
      prev = now;
    }
    const m = ofScene(sc);
    end[it] = { v: norm(m.p) / TOTAL, w: norm(m.w) };
    console.log(`it ${it}: end centroid ${fmt(end[it].v)} m/s, spin ${fmt(end[it].w)} rad/s; |Δp| steps 1-10 ${dps.slice(0, 10).map(fmt).join(' ')}, mean steps 61-120 ${fmt(dps.slice(60).reduce((a, b) => a + b) / 60)}; |ΔL| steps 1-5 ${dLs.slice(0, 5).map(fmt).join(' ')}, mean 61-120 ${fmt(dLs.slice(60).reduce((a, b) => a + b) / 60)}; E1 worst: Σ∇E ${fmt(worst.force)}, moment ${fmt(worst.moment)}, Δp − hΣr ${fmt(worst.identity)}`);
    expect(worst.force <= 1e-9 && worst.moment <= 1e-9, `E1 forces/moment at ${it}: ${worst.force} ${worst.moment}`);
    expect(worst.identity <= 1e-9, `E1 identity at ${it}: ${worst.identity}`);
  }
  const its = [10, 20, 40, 160];
  for (let k = 1; k < its.length; k++) expect(end[its[k]].v < end[its[k - 1]].v && end[its[k]].w < end[its[k - 1]].w, `E2 monotone ${its[k - 1]}→${its[k]}`);
  expect(end[20].v.toPrecision(2) === '0.35' && end[20].w.toPrecision(2) === '1.2', `E2 issue figures at 20: ${end[20].v}, ${end[20].w}`);
  expect(end[160].v < 0.05 * end[20].v && end[160].w < 0.05 * end[20].w, `E2 160 below 5% of 20: ${end[160].v / end[20].v}, ${end[160].w / end[20].w}`);
  expect(end[1600].v < 1e-4 && end[1600].w < 1e-3, `E2 1600: ${end[1600].v}, ${end[1600].w}`);

  // E3: within the release step
  console.log(`=== E3: the release step stopped after k iterations (CPU, s 30%)`);
  const ks = [1, 2, 3, 5, 10, 20, 40, 80, 160];
  const pk: Record<number, number> = {};
  const rows: string[] = [];
  for (const k of ks) {
    const sc = scene(0.3, k);
    const before = ofScene(sc);
    sc.s.step();
    const e = e1(sc, before.p);
    const m = ofScene(sc);
    pk[k] = norm(m.p);
    rows.push(`k ${k}: |p| ${fmt(norm(m.p))}, |L| ${fmt(norm(m.L))}, residual ${fmt(e.rmax / e.gmax)} of the largest elastic force`);
  }
  console.log(rows.join('\n'));
  const ratio = pk[160] / pk[20];
  console.log(`|p| at 160 over 20: ${fmt(ratio)}`);
  expect(ratio >= 0.01 && ratio <= 0.2, `E3 ratio ${ratio}`);

  // E4: strain
  console.log(`=== E4/E7: strain, CPU`);
  const at: Record<string, { v: number; w: number }> = {};
  for (const [hz, it] of [[60, 20], [120, 10]]) for (const st of [0.02, 0.1, 0.3]) {
    const sc = scene(st, it, hz);
    for (let n = 0; n < 2 * hz; n++) sc.s.step();
    const m = ofScene(sc);
    at[`${hz}/${it}/${st}`] = { v: norm(m.p) / TOTAL, w: norm(m.w) };
    console.log(`${hz} Hz, ${it} iterations, s ${st * 100}%: end centroid ${fmt(norm(m.p) / TOTAL)} m/s, spin ${fmt(norm(m.w))} rad/s (2 s)`);
  }
  const a = (st: number) => at[`60/20/${st}`];
  expect(a(0.02).v < a(0.3).v && a(0.1).v < a(0.3).v && a(0.02).w < a(0.3).w && a(0.1).w < a(0.3).w, 'E4 smaller than 30%');
  const r410 = a(0.1).v / a(0.02).v;
  console.log(`speed(10%)/speed(2%) ${r410.toFixed(2)}`);
  expect(r410 >= 3 && r410 <= 10, `E4 ratio ${r410}`);

  // E5: contacts
  console.log(`=== E5: on a frictionless plane, gravity −10, s 30% (CPU)`);
  const h5: Record<number, number> = {};
  for (const it of [20, 40, 160]) {
    const sc = scene(0.3, it, 60, true);
    for (let n = 0; n < 120; n++) sc.s.step();
    const m = ofScene(sc);
    h5[it] = Math.hypot(m.p[0], m.p[1]) / TOTAL;
    const zmin = Math.min(...sc.ps.map((p) => p.positionLin[2]));
    console.log(`it ${it}: horizontal centroid ${fmt(h5[it])} m/s, L_z ${fmt(m.L[2])} (ω_z ${fmt(m.w[2])} rad/s), vertical ${fmt(m.p[2])}, lowest particle z ${fmt(zmin)} m`);
  }
  expect(h5[20] > 1e-3, `E5 present at 20: ${h5[20]}`);
  expect(h5[40] < h5[20] && h5[160] < h5[40], `E5 falls: ${h5[20]} ${h5[40]} ${h5[160]}`);
}

if (!only || only === 'gpu') {
  // E6, E7: the GPU, seeded from the reference's scene, with sequential colours (the reference's order) and with its own
  const { create, globals } = await import('webgpu');
  const { GpuSolver3D } = await import('../src/avbd3d/gpu/solver.ts');
  const { B_POS, B_VEL, BODY_FLOATS } = await import('../src/avbd3d/gpu/layout.ts');
  Object.assign(globalThis, globals);
  const gpu = create([]);
  const adapter = await gpu.requestAdapter();
  if (!adapter) throw new Error('No WebGPU adapter');
  const device = await adapter.requestDevice({ requiredLimits: { maxStorageBufferBindingSize: adapter.limits.maxStorageBufferBindingSize, maxBufferSize: adapter.limits.maxBufferSize, maxStorageBuffersPerShaderStage: adapter.limits.maxStorageBuffersPerShaderStage } });
  (globalThis as { __dawn?: unknown }).__dawn = [gpu, adapter, device];
  console.log(`=== E6/E7: GPU (${adapter.info.description || adapter.info.architecture}), seeded from the reference's scene`);
  /** End drift and spin after `seconds` on the GPU; `sequential`: the reference's order. */
  const run = async (st: number, iterations: number, sequential: boolean, hz = 60) => {
    const sc = scene(st, iterations, hz);
    const g = new GpuSolver3D(device, sc.s, { spatialSort: false });
    g.params.matchNearest = false;
    g.params.faceBias = false;
    g.params.reuseContacts = false;
    g.params.startAtRest = false;
    g.params.massPenalty = false;
    g.seedFrom(sc.s);
    if (sequential) g.fixedColors = g.sequentialColors();
    for (let n = 0; n < 2 * hz; n++) g.step();
    const read = await g.readParticles();
    const counters = await g.readCounters();
    const o = (i: number) => (g.gpuIndex(i) - g.particleBase) * BODY_FLOATS;
    const m = motion((i) => read.subarray(o(i) + B_POS, o(i) + B_POS + 3), (i) => read.subarray(o(i) + B_VEL, o(i) + B_VEL + 3));
    g.destroy();
    return { v: norm(m.p) / TOTAL, w: norm(m.w), colors: counters.colors };
  };
  const ref20 = { v: 0.350, w: 1.19 }; // the reference's at 20 iterations (E2's run; recomputed below)
  {
    const sc = scene(0.3, 20);
    for (let n = 0; n < 120; n++) sc.s.step();
    const m = ofScene(sc);
    ref20.v = norm(m.p) / TOTAL;
    ref20.w = norm(m.w);
  }
  const res: Record<string, { v: number; w: number }> = {};
  for (const sequential of [true, false]) for (const it of [10, 20, 40, 160]) {
    const r = await run(0.3, it, sequential);
    res[`${sequential}/${it}`] = r;
    console.log(`${sequential ? 'sequential colours' : 'own colouring'}, ${it} iterations, s 30%: end centroid ${fmt(r.v)} m/s, spin ${fmt(r.w)} rad/s (${r.colors} colours)`);
  }
  const s20 = res['true/20'], o20 = res['false/20'];
  console.log(`at 20 iterations against the reference (${fmt(ref20.v)} m/s, ${fmt(ref20.w)} rad/s): sequential ${(s20.v / ref20.v).toFixed(4)}×, ${(s20.w / ref20.w).toFixed(4)}×; own colouring ${(o20.v / ref20.v).toFixed(3)}×, ${(o20.w / ref20.w).toFixed(3)}×`);
  expect(Math.abs(s20.v / ref20.v - 1) <= 0.05 && Math.abs(s20.w / ref20.w - 1) <= 0.05, `E6 sequential within 5%: ${s20.v / ref20.v}, ${s20.w / ref20.w}`);
  const f3 = (x: number) => x >= 1 / 3 && x <= 3;
  expect(f3(o20.v / ref20.v) && f3(o20.w / ref20.w), `E6 own colouring within 3×: ${o20.v / ref20.v}, ${o20.w / ref20.w}`);
  for (const sequential of [true, false]) {
    const its = [10, 20, 40, 160];
    for (let k = 1; k < its.length; k++) {
      const [a, b] = [res[`${sequential}/${its[k - 1]}`], res[`${sequential}/${its[k]}`]];
      expect(b.v < a.v && b.w < a.w, `E6 ${sequential ? 'sequential' : 'own'} falls ${its[k - 1]}→${its[k]}: ${a.v}→${b.v}, ${a.w}→${b.w}`);
    }
  }
  for (const st of [0.02, 0.1, 0.3]) {
    const r = await run(st, 10, false, 120);
    console.log(`E7 own colouring, 120 Hz, 10 iterations, s ${st * 100}%: end centroid ${fmt(r.v)} m/s, spin ${fmt(r.w)} rad/s (2 s)`);
  }
}
console.log(misses.length ? `${misses.length} MISSES` : 'no misses');
process.exit(0);
