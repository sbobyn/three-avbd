// Opt-in tet strain-rate damping on the GPU (STE-3658 roadmap item 2; ../src/avbd3d/gpu/wgsl-tet.ts; TetOptions.damping
// and GpuSolver3D.appendTets' `damping`; the CPU reference is TetElement.damping with the clamped stamp D,
// docs/SOFT_BODY_DESIGN.md §8 item 2). The shader texts are tests/tet-damping-variant.test.ts'.
//
// Bounds, stated before the first run (2026-12-05; the approved design note's P′, Q, R1, R2, S, T, U and the lead's
// additions). E = 1e5 Pa, ν = 0.3, ρ = 1000 kg/m³ throughout.
// (P′) Parity: tet.gpu.test.ts' parity scene (a noise-deformed 3³ cube of 0.1 m, one tet inverted, seeded from the
//      reference at frames 0, 3, 15 and 45, fixed sequential colours, 10 iterations, gravity −10, 120 Hz) with β on
//      every tet, 2 ms and 10 ms; the reference's stamp is D: poses within 1e-6 m after one step and 2e-6 m after two
//      (undamped: 3.61e-8 / 3.80e-8 m when the bound was set; a position ulp is at most 5.96e-8 m under 0.5 m and the
//      damping rows' rounding adds under 2 ulps). If missed: stop and report the frame and corner and whether the
//      clamp took a different branch in f32 and f64 there (the lead's ruling), not loosen it.
// (P′ mixed, the lead's addition) The same scene with β 10 ms on the even tets and 0 on the odd ones (one body):
//      the same bounds. And exactly: a World with one particle set of two separate cubes (stretched 20% along x from
//      their rest shape), the first cube's tets added with β 0 and the second's with 10 ms, gravity −10, 120 Hz, 10
//      iterations, 30 steps: the first cube's positions and velocities bit for bit those of the same World with no
//      damping at every step (its tets stamp exactly what an undamped build stamps); the second cube's differ.
//      First run (2026-12-05): missed, as was (S): the β 0 cube's positions 1 ulp off in about a tenth of their words
//      (7.45e-9 m at most) from the first step. Probed (scratch): the damped rows' dot(g, g), shared by the compiler
//      with the elastic rows' dot(g, g), changed how Metal rounds the elastic block; with |g|² written out the β 0
//      tets are bit for bit again (docs/FINDINGS.md). The bounds are unchanged.
// (Q)  Oscillator: D4's single tet (corners at 0 and 0.1 m along each axis, three corners fixed with mass 0, the
//      fourth 10 kg), built from the reference and seeded, gravity 0, 60 Hz, 20 iterations, the fourth corner
//      displaced 1e-3 m along each eigenmode of its block (along g_3 and across it), β 2, 5 and 10 ms: the damping
//      ratio from the trajectory's own recurrence (least squares over 100 steps), minus the undamped run's, within
//      1% of backward Euler's exact discrete prediction for m ẍ = −kx − βk ẋ.
// (R1) Translation: a World 3³ cube moving at (1, −0.5, 0.3) m/s, gravity 0, β 10 ms, 20 iterations, 60 Hz, 60 steps,
//      against the same World undamped: positions within 1e-6 m at every step; the damped cube's linear momentum
//      within 1e-6 relative of its start at every step.
// (R2) Spin: D6's unstretched 3³ cube spinning at 1 rad/s about rng(6)'s axis through its centroid, seeded from the
//      reference, gravity 0, 60 Hz, 120 steps, 20 iterations: the GPU's damped-against-undamped angular momentum
//      difference (relative, worst step) at most max(2× the reference's in the same scene, 1e-4). Logged: the GPU's
//      own spin loss (|L| at the end over the start) damped and undamped, beside the reference's.
//      (R2, 400 iterations, logged) First run (2026-12-05): the same 120 steps at 400 iterations took 215 s with the
//      bound's arm (the seeded solver's sequential colours: 0.87 s a step at 400 iterations), over the 30 s a test
//      may take; it gave 9.13e-4 (logged). Since then, stated before its run: its own test, 12 steps (0.2 s) at 400
//      iterations and at 20, damped and undamped, each difference and spin loss logged, nothing asserted.
// (S)  State, the lead's addition: a World whose first cube's tets are undamped steps once with the undamped
//      variant; its second cube's tets are then added with β 10 ms, compiling the damped one, and it steps 10 more:
//      at every step the state (both cubes' positions and velocities) bit for bit that of a World built damped from
//      the start (GpuSolver3D.enableTetDamping before the first step, β 0 on the first cube's tets).
// (T)  tests-gpu/tet.gpu.test.ts' and tet-contact.gpu.test.ts' state hashes are main's (9b440a5), recorded before any
//      code ran (twenty-three state lines; tet-contact (q) e8ed50fa, tet parity 383581c4): compared in the report, not
//      asserted here.
// (U)  The jelly pour (examples/jelly-pour-scene.ts), headless: 64 cubes in waves as the page pours them (a wave once
//      0.5 s have passed since the last, placed after a readback above the pile), 120 Hz, 10 iterations, 10 s, β 0
//      (the scene as constructed by the page by default) and 2 ms: none lost (every particle inside the box's inner
//      walls and above its floor, each widened by r), every particle finite at every sample (every 6 steps), each
//      cube's volume within 5% of rest at the end. Logged: the settle time (from which the fastest particle stays
//      under 1e-2 m/s), the retained drift (fastest cube centroid) and spin (fastest cube ω, from its L and inertia)
//      at the end, and β 0's state hash, equal to main's for the default scene (recorded on main, 9b440a5's src, before
//      the change: 4eaef2b5, twice). Nobody
//      has seen the page: typecheck and build only; frame time is owed to a quiet GPU, not claimed.
// Each test is run 5 times for repeatability (state hashes printed).

import assert from 'node:assert/strict';
import { B_POS, B_VEL, BODY_FLOATS } from '../src/avbd3d/gpu/layout.ts';
import { GpuSolver3D } from '../src/avbd3d/gpu/solver.ts';
import { Particle, type Rigid } from '../src/avbd3d/ref/body.ts';
import { Solver } from '../src/avbd3d/ref/solver.ts';
import { latticeTets, snhParameters, TetElement } from '../src/avbd3d/ref/tet.ts';
import { World, type ParticleSet } from '../src/lib/index.ts';
import { JellyPour, POUR, RADIUS as JELLY_RADIUS, worldOptions } from '../examples/jelly-pour-scene.ts';
import { gpuTest } from './device.ts';

type P = [number, number, number];

const E = 1e5;
const NU = 0.3;
const RHO = 1000;
const MATERIAL = snhParameters(E, NU);
const SIDE = 0.1;
const CELLS = 3;
const CELL = SIDE / CELLS;
const RADIUS = 0.25 * CELL;
const LATTICE = latticeTets(CELLS, CELLS, CELLS, CELL);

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

/** FNV-1a of float bits. */
function hash(...arrays: Float32Array[]): string {
  let h = 0x811c9dc5;
  for (const a of arrays) for (const x of new Uint32Array(a.buffer, a.byteOffset, a.length)) h = Math.imul(h ^ x, 16777619) >>> 0;
  return h.toString(16).padStart(8, '0');
}

/** Masses ρV₀/4 from each tet a corner of, at rest positions `rest`. */
function masses(rest: ArrayLike<number>, tets: ArrayLike<number>): Float64Array {
  const m = new Float64Array(rest.length / 3);
  const at = (i: number) => [rest[3 * i], rest[3 * i + 1], rest[3 * i + 2]];
  for (let t = 0; t < tets.length; t += 4) {
    const v = TetElement.rest(at(tets[t]), at(tets[t + 1]), at(tets[t + 2]), at(tets[t + 3])).volume;
    for (let k = 0; k < 4; k++) m[tets[t + k]] += (RHO * v) / 4;
  }
  return m;
}
const MASSES = masses(LATTICE.positions, LATTICE.tets);

const norm = (v: ArrayLike<number>) => Math.hypot(v[0], v[1], v[2]);
const cross = (a: ArrayLike<number>, b: ArrayLike<number>): P => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];

function signedVolume(p: ArrayLike<number>, tets: ArrayLike<number>, e: number): number {
  const [i0, i1, i2, i3] = [0, 1, 2, 3].map((k) => 3 * tets[4 * e + k]);
  const a = [p[i1] - p[i0], p[i1 + 1] - p[i0 + 1], p[i1 + 2] - p[i0 + 2]];
  const b = [p[i2] - p[i0], p[i2 + 1] - p[i0 + 1], p[i2 + 2] - p[i0 + 2]];
  const c = [p[i3] - p[i0], p[i3 + 1] - p[i0 + 1], p[i3 + 2] - p[i0 + 2]];
  return (a[0] * (b[1] * c[2] - b[2] * c[1]) - a[1] * (b[0] * c[2] - b[2] * c[0]) + a[2] * (b[0] * c[1] - b[1] * c[0])) / 6;
}
const volume = (p: ArrayLike<number>) => {
  let s = 0;
  for (let e = 0; e < LATTICE.tets.length / 4; e++) s += signedVolume(p, LATTICE.tets, e);
  return s;
};
const REST_VOLUME = volume(LATTICE.positions);

function seeded(device: GPUDevice, ref: Solver): GpuSolver3D {
  const gpu = new GpuSolver3D(device, ref, { spatialSort: false });
  gpu.params.matchNearest = false;
  gpu.params.faceBias = false;
  gpu.params.reuseContacts = false;
  gpu.params.startAtRest = false;
  gpu.params.massPenalty = false;
  gpu.seedFrom(ref);
  gpu.fixedColors = gpu.sequentialColors();
  return gpu;
}

/** The reference's particle i's record (position, velocity) in `particles` (readParticles). */
const recordOf = (gpu: GpuSolver3D, i: number) => (gpu.gpuIndex(i) - gpu.particleBase) * BODY_FLOATS;

// (P′) ---------------------------------------------------------------------------------------------

/** tet.gpu.test.ts' reference cube, deformed as (P) states, with β(e) on tet e; gravity −10 (the reference's z). */
function referenceCube(beta: (e: number) => number): { ref: Solver; particles: Rigid[]; tets: TetElement[] } {
  const ref = new Solver();
  ref.dt = 1 / 120;
  ref.iterations = 10;
  const { positions, tets } = LATTICE;
  const particles = Array.from({ length: MASSES.length }, (_, i) => new Particle(ref, MASSES[i], RADIUS, positions.subarray(3 * i, 3 * i + 3)));
  const elements: TetElement[] = [];
  for (let t = 0; t < tets.length; t += 4) {
    const e = new TetElement(ref, particles[tets[t]], particles[tets[t + 1]], particles[tets[t + 2]], particles[tets[t + 3]], MATERIAL);
    e.damping = beta(t / 4);
    elements.push(e);
  }
  const random = rng(3658);
  for (const p of particles) for (let k = 0; k < 3; k++) p.positionLin[k] += (2 * random() - 1) * 0.1 * CELL;
  particles[0].positionLin.set([0.6 * CELL, 0.6 * CELL, 0.6 * CELL]);
  return { ref, particles, tets: elements };
}

gpuTest('tet damping (P′): seeded single steps of the deformed cube with β on every tet, and on half, match the CPU reference (stamp D)', async (device) => {
  const cases: [string, (e: number) => number][] = [['β 2 ms', () => 0.002], ['β 10 ms', () => 0.01], ['β 10 ms on even tets, 0 on odd', (e) => (e % 2 ? 0 : 0.01)]];
  const states: string[] = [];
  for (const [name, beta] of cases) {
    const { ref, particles, tets } = referenceCube(beta);
    const corner = tets.find((t) => t.bodies.includes(particles[0]))!;
    assert.ok(corner.volumeRatio() < 0, 'the corner tet starts inverted');
    let frame = 0;
    let worstOne = 0;
    let worstTwo = 0;
    let worstUlps = 0;
    const perFrame: string[] = [];
    for (const at of [0, 3, 15, 45]) {
      while (frame < at) {
        ref.step();
        frame++;
      }
      const gpu = seeded(device, ref);
      assert.ok(gpu.tetCode && gpu.tetDampingCode, 'the damped tet variant from the reference');
      let pose = 0;
      const steps: number[] = [];
      for (let s = 0; s < 2; s++) {
        gpu.step();
        ref.step();
        frame++;
        const read = await gpu.readParticles();
        states.push(hash(read));
        let d = 0;
        ref.bodies.forEach((b, i) => {
          const o = recordOf(gpu, i) + B_POS;
          for (let k = 0; k < 3; k++) d = Math.max(d, Math.abs(read[o + k] - b.positionLin[k]));
        });
        pose = Math.max(pose, d);
        steps.push(d);
        if (s === 0) {
          const largest = Math.max(...ref.bodies.map((b) => Math.max(...Array.from(b.positionLin, Math.abs))));
          const ulp = 2 ** (Math.floor(Math.log2(largest)) - 23);
          worstOne = Math.max(worstOne, d);
          worstUlps = Math.max(worstUlps, d / ulp);
          assert.ok(d < 1e-6, `${name}, frame ${at}: single-step pose diff ${d}`);
        }
      }
      perFrame.push(`${at}: ${steps.map((d) => d.toExponential(2)).join(' / ')}`);
      assert.ok(pose < 2e-6, `${name}, frame ${at}: two-step pose diff ${pose}`);
      worstTwo = Math.max(worstTwo, pose);
      gpu.destroy();
    }
    console.log(`tet damping (P′) ${name}: pose ≤ ${worstOne.toExponential(2)} m after one step (${worstUlps.toFixed(2)} position ulps at most; bound 1e-6), ≤ ${worstTwo.toExponential(2)} m over two (bound 2e-6); per frame ${perFrame.join(', ')}`);
  }
  console.log(`tet damping (P′) state ${hash(Float32Array.from(states, (h) => parseInt(h, 16)))}`);
});

// Worlds -------------------------------------------------------------------------------------------

async function world(device: GPUDevice, options: { particles: number; hz?: number; iterations?: number; gravity?: P }): Promise<World> {
  return World.create({ device, maxBodies: 4, maxParticles: options.particles, dt: 1 / (options.hz ?? 120), iterations: options.iterations ?? 10, gravity: options.gravity ?? [0, -10, 0] });
}

/** `n` cubes in one set, cube c's lattice corner at c × 0.3 m along x, placed stretched by `stretch` along x (rest: the lattice). */
function cubes(n: number, stretch = 1, velocity: P = [0, 0, 0]) {
  const count = LATTICE.positions.length / 3;
  const rest = new Float64Array(3 * count * n);
  for (let c = 0; c < n; c++) for (let i = 0; i < 3 * count; i++) rest[3 * count * c + i] = LATTICE.positions[i] + (i % 3 === 0 ? 0.3 * c : i % 3 === 1 ? 0.5 : 0);
  const positions = Float64Array.from(rest, (v, i) => (i % 3 === 0 ? 0.3 * Math.floor(i / (3 * count)) + (v - 0.3 * Math.floor(i / (3 * count))) * stretch : v));
  const tets = (c: number) => Uint32Array.from(LATTICE.tets, (t) => t + count * c);
  const mass = Float64Array.from({ length: count * n }, (_, i) => MASSES[i % count]);
  const velocities = Float64Array.from(positions, (_, i) => velocity[i % 3]);
  return { rest, positions, tets, mass, velocities, count };
}

const bitsEqual = (a: Float32Array, b: Float32Array) => a.length === b.length && Buffer.from(a.buffer, a.byteOffset, a.byteLength).equals(Buffer.from(b.buffer, b.byteOffset, b.byteLength));

gpuTest('tet damping (P′ mixed, exact): in one set, the β 0 tets stamp what an undamped build stamps, bit for bit', async (device) => {
  const scene = cubes(2, 1.2);
  const runs = await Promise.all([false, true].map(async (damped) => {
    const w = await world(device, { particles: 2 * scene.count });
    const set = w.addParticles({ positions: scene.positions, masses: scene.mass, radius: RADIUS })!;
    w.addTets(set, scene.tets(0), { youngs: E, poisson: NU, rest: scene.rest });
    w.addTets(set, scene.tets(1), { youngs: E, poisson: NU, rest: scene.rest, ...(damped ? { damping: 0.01 } : {}) });
    return { w, set };
  }));
  assert.equal(runs[1].w.solver.tetDampingCode, true);
  assert.equal(runs[0].w.solver.tetDampingCode, false);
  const n = 3 * scene.count;
  let firstEqual = true;
  let secondApart = 0;
  for (let k = 1; k <= 30; k++) {
    for (const r of runs) r.w.step();
    await Promise.all(runs.map((r) => r.w.read()));
    const [u, d] = runs.map((r) => r.set);
    firstEqual &&= bitsEqual(u.positions.subarray(0, n), d.positions.subarray(0, n)) && bitsEqual(u.velocities.subarray(0, n), d.velocities.subarray(0, n));
    for (let i = n; i < 2 * n; i++) secondApart = Math.max(secondApart, Math.abs(u.positions[i] - d.positions[i]));
  }
  const state = hash(runs[1].set.positions, runs[1].set.velocities);
  for (const r of runs) r.w.destroy();
  console.log(`tet damping (P′ mixed, exact): the β 0 cube ${firstEqual ? 'bit for bit' : 'NOT bit for bit'} the undamped build's over 30 steps; the β 10 ms cube apart by ${secondApart.toExponential(2)} m at most; state ${state}`);
  assert.ok(firstEqual, 'the β 0 tets stamp exactly what an undamped build stamps');
  assert.ok(secondApart > 0, 'the damped tets act');
});

gpuTest('tet damping (S): the first damped tet added later compiles the damped variant without changing the state simulated', async (device) => {
  const scene = cubes(2, 1.2);
  // Two sets: the first cube's added first, the second's after a step
  const make = async (fromStart: boolean) => {
    const w = await world(device, { particles: 2 * scene.count });
    const n = 3 * scene.count;
    const a = w.addParticles({ positions: scene.positions.subarray(0, n), masses: scene.mass.subarray(0, scene.count), radius: RADIUS })!;
    w.addTets(a, LATTICE.tets, { youngs: E, poisson: NU, rest: scene.rest.subarray(0, n) });
    if (fromStart) w.solver.enableTetDamping();
    return { w, a, b: null as ParticleSet | null };
  };
  const late = await make(false);
  const early = await make(true);
  assert.equal(late.w.solver.tetDampingCode, false);
  assert.equal(early.w.solver.tetDampingCode, true);
  const equal: boolean[] = [];
  const state = () => equal.push(
    bitsEqual(late.a.positions, early.a.positions) && bitsEqual(late.a.velocities, early.a.velocities) &&
    (late.b === null || (bitsEqual(late.b.positions, early.b!.positions) && bitsEqual(late.b.velocities, early.b!.velocities))),
  );
  for (const r of [late, early]) r.w.step();
  await Promise.all([late.w.read(), early.w.read()]);
  state();
  const n = 3 * scene.count;
  for (const r of [late, early]) {
    r.b = r.w.addParticles({ positions: scene.positions.subarray(n), masses: scene.mass.subarray(scene.count), radius: RADIUS })!;
    r.w.addTets(r.b, LATTICE.tets, { youngs: E, poisson: NU, rest: scene.rest.subarray(n), damping: 0.01 });
  }
  assert.equal(late.w.solver.tetDampingCode, true, 'compiled at the first damped tet');
  for (let k = 0; k < 10; k++) {
    for (const r of [late, early]) r.w.step();
    await Promise.all([late.w.read(), early.w.read()]);
    state();
  }
  const hashes = [late, early].map((r) => hash(r.a.positions, r.a.velocities, r.b!.positions, r.b!.velocities));
  for (const r of [late, early]) r.w.destroy();
  console.log(`tet damping (S): built undamped and damped later against damped from the start: ${equal.map((e) => (e ? '=' : '≠')).join('')} (1 step, then 10 with the damped tets); state ${hashes.join(' / ')}`);
  assert.ok(equal.every(Boolean), `state equal at every step: ${equal.join(', ')}`);
});

// (Q) ----------------------------------------------------------------------------------------------

/** The ratio a recurrence x_{n+1} = a x_n + b x_{n−1} at step h shows (tests/tet-damping-ref.test.ts'). */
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

/** Least squares for (a, b) in x_{n+1} = a x_n + b x_{n−1}, as a damping ratio. */
function fitZeta(x: number[], h: number): number {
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
}

gpuTest('tet damping (Q): a one-tet oscillator loses the damping ratio backward Euler predicts for β, within 1%, along and across g', async (device) => {
  const HZ = 60;
  const h = 1 / HZ;
  const m = 10;
  const A = 1e-3;
  const rest: P[] = [[0, 0, 0], [0.1, 0, 0], [0, 0.1, 0], [0, 0, 0.1]];
  const probe = new TetElement(new Solver(), ...(rest.map((p) => new Particle(new Solver(), 1, 0.01, p)) as [Rigid, Rigid, Rigid, Rigid]), MATERIAL);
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
  const states: string[] = [];
  /** The GPU trajectory's ratio (and the reference's, at the same amplitude, logged). */
  const measure = async (dir: number[], beta: number) => {
    const ref = new Solver();
    ref.dt = h;
    ref.iterations = 20;
    ref.gravity = 0;
    const ps = rest.map((p, i) => new Particle(ref, i === 3 ? m : 0, 0.01, p));
    const tet = new TetElement(ref, ps[0], ps[1], ps[2], ps[3], MATERIAL);
    tet.damping = beta;
    for (let c = 0; c < 3; c++) ps[3].positionLin[c] += A * dir[c];
    const gpu = seeded(device, ref);
    const along = (p: ArrayLike<number>, o: number) => (p[o] - rest[3][0]) * dir[0] + (p[o + 1] - rest[3][1]) * dir[1] + (p[o + 2] - rest[3][2]) * dir[2];
    const xg = [A];
    const xr = [A];
    const o = recordOf(gpu, 3) + B_POS;
    for (let n = 0; n < 100; n++) {
      gpu.step();
      ref.step();
      const read = await gpu.readParticles();
      xg.push(along(read, o));
      xr.push(along(ps[3].positionLin, 0));
      if (n === 99) states.push(hash(read));
    }
    gpu.destroy();
    return { gpu: fitZeta(xg, h), ref: fitZeta(xr, h) };
  };
  for (const { name, dir, k } of modes) {
    const omega = Math.sqrt(k / m);
    const z0 = await measure(dir, 0);
    const e0 = eulerZeta(m, k, 0, h);
    console.log(`tet damping (Q) ${name}: k ${k.toFixed(1)} N/m (ω ${omega.toFixed(2)} rad/s, ωh ${(omega * h).toFixed(3)}), amplitude ${A} m: ζ(0) GPU ${z0.gpu.toFixed(6)}, reference ${z0.ref.toFixed(6)}, backward Euler ${e0.toFixed(6)}`);
    for (const beta of [0.002, 0.005, 0.01]) {
      const z = await measure(dir, beta);
      const added = z.gpu - z0.gpu;
      const predicted = eulerZeta(m, k, beta, h) - e0;
      console.log(`  β ${beta * 1e3} ms: added ζ GPU ${added.toFixed(6)}, reference ${(z.ref - z0.ref).toFixed(6)}, backward Euler ${predicted.toFixed(6)} (GPU off by ${((100 * Math.abs(added - predicted)) / predicted).toFixed(3)}%, bound 1%)`);
      assert.ok(Math.abs(added - predicted) <= 0.01 * predicted, `${name} β ${beta}: added ζ ${added} against ${predicted}`);
    }
  }
  console.log(`tet damping (Q) state ${hash(Float32Array.from(states, (s) => parseInt(s, 16)))}`);
});

// (R1, R2) -----------------------------------------------------------------------------------------

gpuTest('tet damping (R1): a translating cube moves as the undamped one, keeping its momentum', async (device) => {
  const v: P = [1, -0.5, 0.3];
  const scene = cubes(1, 1, v);
  const total = scene.mass.reduce((a, b) => a + b, 0);
  const runs = await Promise.all([0.01, 0].map(async (beta) => {
    const w = await world(device, { particles: scene.count, hz: 60, iterations: 20, gravity: [0, 0, 0] });
    const set = w.addParticles({ positions: scene.positions, masses: scene.mass, radius: RADIUS, velocities: scene.velocities })!;
    w.addTets(set, LATTICE.tets, { youngs: E, poisson: NU, ...(beta > 0 ? { damping: beta } : {}) });
    return { w, set, momentum: 0 };
  }));
  const p0 = norm(v) * total;
  let apart = 0;
  for (let k = 1; k <= 60; k++) {
    for (const r of runs) r.w.step();
    await Promise.all(runs.map((r) => r.w.read()));
    for (let i = 0; i < 3 * scene.count; i++) apart = Math.max(apart, Math.abs(runs[0].set.positions[i] - runs[1].set.positions[i]));
    for (const r of runs) {
      const p = [0, 0, 0];
      for (let i = 0; i < scene.count; i++) for (let c = 0; c < 3; c++) p[c] += scene.mass[i] * r.set.velocities[3 * i + c];
      r.momentum = Math.max(r.momentum, Math.hypot(p[0] - total * v[0], p[1] - total * v[1], p[2] - total * v[2]) / p0);
    }
  }
  const state = hash(runs[0].set.positions, runs[0].set.velocities);
  for (const r of runs) r.w.destroy();
  console.log(`tet damping (R1): translating cube, damped against undamped positions ${apart.toExponential(2)} m at worst (bound 1e-6); linear momentum off its start by ${runs[0].momentum.toExponential(2)} relative damped (bound 1e-6), ${runs[1].momentum.toExponential(2)} undamped; state ${state}`);
  assert.ok(apart <= 1e-6, `positions ${apart}`);
  assert.ok(runs[0].momentum <= 1e-6, `momentum ${runs[0].momentum}`);
});

/** D6's spinning cube in a reference (60 Hz, gravity 0, `iterations`), every tet at β. */
function spinningCube(beta: number, iterations: number) {
  const ref = new Solver();
  ref.dt = 1 / 60;
  ref.iterations = iterations;
  ref.gravity = 0;
  const particles = Array.from({ length: MASSES.length }, (_, i) => new Particle(ref, MASSES[i], RADIUS, LATTICE.positions.subarray(3 * i, 3 * i + 3)));
  for (let t = 0; t < LATTICE.tets.length; t += 4) {
    const e = new TetElement(ref, particles[LATTICE.tets[t]], particles[LATTICE.tets[t + 1]], particles[LATTICE.tets[t + 2]], particles[LATTICE.tets[t + 3]], MATERIAL);
    e.damping = beta;
  }
  const r = rng(6);
  const a = [r() - 0.5, r() - 0.5, r() - 0.5];
  const l = norm(a);
  const w = a.map((q) => q / l);
  const c = SIDE / 2;
  for (const p of particles) p.velocityLin.set(cross(w, [p.positionLin[0] - c, p.positionLin[1] - c, p.positionLin[2] - c]));
  return { ref, particles };
}

/** Angular momentum about the centroid of positions `x` and velocities `v` (stride `s`, offsets `px`, `pv`). */
function angular(get: (i: number) => { x: ArrayLike<number>; v: ArrayLike<number> }): P {
  const total = MASSES.reduce((a, b) => a + b, 0);
  const c = [0, 0, 0];
  for (let i = 0; i < MASSES.length; i++) {
    const { x } = get(i);
    for (let k = 0; k < 3; k++) c[k] += (MASSES[i] * x[k]) / total;
  }
  const L: P = [0, 0, 0];
  for (let i = 0; i < MASSES.length; i++) {
    const { x, v } = get(i);
    const t = cross([x[0] - c[0], x[1] - c[1], x[2] - c[2]], v);
    for (let k = 0; k < 3; k++) L[k] += MASSES[i] * t[k];
  }
  return L;
}

/** Spin kept: |L| at the end over |L| after the first step. */
const spinKept = (L: P[]) => norm(L[L.length - 1]) / norm(L[0]);

/** L at every step of `steps`, damped (β 10 ms) and undamped, on the GPU (`iterations`) and, with `reference`, the CPU. */
async function spinRun(device: GPUDevice, iterations: number, steps: number, reference: boolean) {
  const out = await Promise.all([0.01, 0].map(async (beta) => {
    const { ref, particles } = spinningCube(beta, iterations);
    const gpu = seeded(device, ref);
    const gL: P[] = [];
    const rL: P[] = [];
    let state = '';
    for (let n = 0; n < steps; n++) {
      gpu.step();
      if (reference) ref.step();
      const read = await gpu.readParticles();
      gL.push(angular((i) => {
        const o = recordOf(gpu, i);
        return { x: read.subarray(o + B_POS, o + B_POS + 3), v: read.subarray(o + B_VEL, o + B_VEL + 3) };
      }));
      if (reference) rL.push(angular((i) => ({ x: particles[i].positionLin, v: particles[i].velocityLin })));
      if (n === steps - 1) state = hash(read);
    }
    gpu.destroy();
    return { gL, rL, state };
  }));
  const diff = (a: P[], b: P[]) => {
    let worst = 0;
    for (let n = 0; n < a.length; n++) worst = Math.max(worst, Math.hypot(a[n][0] - b[n][0], a[n][1] - b[n][1], a[n][2] - b[n][2]) / norm(b[n]));
    return worst;
  };
  return { out, gpu: diff(out[0].gL, out[1].gL), ref: reference ? diff(out[0].rL, out[1].rL) : NaN };
}

gpuTest('tet damping (R2): a spinning cube keeps its angular momentum as the undamped one, no worse than the reference', async (device) => {
  const at20 = await spinRun(device, 20, 120, true);
  const bound = Math.max(2 * at20.ref, 1e-4);
  const [d20, u20] = at20.out;
  console.log(`tet damping (R2): spinning cube, damped against undamped angular momentum ${at20.gpu.toExponential(2)} relative at worst on the GPU at 20 iterations (bound ${bound.toExponential(2)}: max(2 × the reference's ${at20.ref.toExponential(2)}, 1e-4))`);
  console.log(`tet damping (R2) spin kept over 2 s, |L| end / step 1: GPU damped ${spinKept(d20.gL).toFixed(5)}, undamped ${spinKept(u20.gL).toFixed(5)}; reference damped ${spinKept(d20.rL).toFixed(5)}, undamped ${spinKept(u20.rL).toFixed(5)}; state ${d20.state} ${u20.state}`);
  assert.ok(at20.gpu <= bound, `GPU ${at20.gpu} against ${bound}`);
});

gpuTest('tet damping (R2, 400 iterations, logged): the spinning cube over 12 steps at 400 iterations and at 20', async (device) => {
  const lines: string[] = [];
  for (const iterations of [400, 20]) {
    const r = await spinRun(device, iterations, 12, false);
    lines.push(`${iterations} iterations: damped against undamped ${r.gpu.toExponential(2)} relative at worst, spin kept damped ${spinKept(r.out[0].gL).toFixed(5)}, undamped ${spinKept(r.out[1].gL).toFixed(5)} (state ${r.out[0].state} ${r.out[1].state})`);
  }
  console.log(`tet damping (R2, logged) spinning cube over 12 steps (0.2 s): ${lines.join('; ')}`);
});

// (U) ----------------------------------------------------------------------------------------------

/** The page's pour, headless: waves once POUR.every has passed since the last, after a readback; 10 s; a sample every 6 steps. */
async function jellyPour(device: GPUDevice, damping: number) {
  const COUNT = 64;
  const w = await World.create({ device, ...worldOptions(COUNT) });
  // β 0: the scene exactly as the page constructs it by default
  const pour = damping > 0 ? new JellyPour(w, COUNT, { damping }) : new JellyPour(w, COUNT);
  pour.pourWave(0);
  let lastWave = w.stepCount;
  const N = Math.round(10 / w.dt);
  let finite = true;
  let settledAt: number | null = null;
  let fastestEnd = 0;
  const lastWaveAt: number[] = [];
  for (let k = 1; k <= N; k++) {
    w.step();
    if (pour.remaining > 0 && (w.stepCount - lastWave) * w.dt >= POUR.every) {
      await w.read();
      pour.pourWave(pour.top());
      lastWave = w.stepCount;
      lastWaveAt.push(k);
    }
    if (k % 6 === 0 || k === N) {
      await w.read();
      let fastest = 0;
      for (const { set } of pour.cubes) {
        finite &&= set.positions.every(Number.isFinite) && set.velocities.every(Number.isFinite);
        const v = set.velocities;
        for (let i = 0; i < v.length; i += 3) fastest = Math.max(fastest, Math.hypot(v[i], v[i + 1], v[i + 2]));
      }
      if (pour.remaining === 0 && fastest < 1e-2) settledAt ??= k * w.dt;
      else settledAt = null;
      fastestEnd = fastest;
    }
  }
  const inner = pour.layout.inner;
  let lost = 0;
  let volErr = 0;
  let drift = 0;
  let spin = 0;
  for (const { set } of pour.cubes) {
    const p = set.positions;
    const v = set.velocities;
    for (let i = 0; i < p.length; i += 3) if (!(Math.abs(p[i]) <= inner / 2 + JELLY_RADIUS && Math.abs(p[i + 2]) <= inner / 2 + JELLY_RADIUS && p[i + 1] >= -JELLY_RADIUS)) lost++;
    volErr = Math.max(volErr, Math.abs(volume(p) / REST_VOLUME - 1));
    const { velocity, omega } = rigidMotion(p, v);
    drift = Math.max(drift, norm(velocity));
    spin = Math.max(spin, norm(omega));
  }
  const state = hash(...pour.cubes.map((c) => c.set.positions));
  const held = w.contactStorage.heldSteps ?? 0;
  w.destroy();
  return { finite, lost, volErr, settledAt, fastestEnd, drift, spin, state, held, waves: lastWaveAt, cubes: pour.cubes.length };
}

/** A cube's centroid velocity and rigid angular velocity ω = I⁻¹ L about its centroid (the lattice's masses). */
function rigidMotion(p: ArrayLike<number>, v: ArrayLike<number>): { velocity: P; omega: P } {
  const total = MASSES.reduce((a, b) => a + b, 0);
  const c = [0, 0, 0];
  const velocity: P = [0, 0, 0];
  for (let i = 0; i < MASSES.length; i++) for (let k = 0; k < 3; k++) {
    c[k] += (MASSES[i] * p[3 * i + k]) / total;
    velocity[k] += (MASSES[i] * v[3 * i + k]) / total;
  }
  const L = [0, 0, 0];
  const I = [0, 0, 0, 0, 0, 0, 0, 0, 0];
  for (let i = 0; i < MASSES.length; i++) {
    const r = [p[3 * i] - c[0], p[3 * i + 1] - c[1], p[3 * i + 2] - c[2]];
    const u = [v[3 * i] - velocity[0], v[3 * i + 1] - velocity[1], v[3 * i + 2] - velocity[2]];
    const t = cross(r, u);
    const rr = r[0] * r[0] + r[1] * r[1] + r[2] * r[2];
    for (let a = 0; a < 3; a++) {
      L[a] += MASSES[i] * t[a];
      for (let b = 0; b < 3; b++) I[3 * a + b] += MASSES[i] * ((a === b ? rr : 0) - r[a] * r[b]);
    }
  }
  // ω = I⁻¹ L by the adjugate
  const [a, b, cc, d, e, f, g, h, i] = I;
  const det = a * (e * i - f * h) - b * (d * i - f * g) + cc * (d * h - e * g);
  const inv = [e * i - f * h, cc * h - b * i, b * f - cc * e, f * g - d * i, a * i - cc * g, cc * d - a * f, d * h - e * g, b * g - a * h, a * e - b * d].map((x) => x / det);
  const omega: P = [0, 1, 2].map((r) => inv[3 * r] * L[0] + inv[3 * r + 1] * L[1] + inv[3 * r + 2] * L[2]) as P;
  return { velocity, omega };
}

for (const damping of [0, 0.002]) {
  gpuTest(`tet damping (U): the jelly pour of 64, headless, β ${damping * 1e3} ms`, async (device) => {
    const r = await jellyPour(device, damping);
    console.log(`tet damping (U) β ${damping * 1e3} ms: ${r.cubes} cubes (waves at steps ${r.waves.join(', ')}), ${r.lost} particles lost (bound 0), finite ${r.finite}, largest volume error ${(100 * r.volErr).toFixed(3)}% (bound 5%); settled (fastest under 1e-2 m/s from then on) ${r.settledAt === null ? 'not by 10 s' : `at ${r.settledAt.toFixed(2)} s`}, fastest at the end ${r.fastestEnd.toExponential(2)} m/s; retained drift ${r.drift.toExponential(2)} m/s, spin ${r.spin.toExponential(2)} rad/s (fastest cube); ${r.held} steps held; state ${r.state}`);
    assert.ok(r.finite, 'finite');
    assert.equal(r.lost, 0, 'none lost');
    assert.ok(r.volErr <= 0.05, `volume off by ${r.volErr}`);
  });
}
