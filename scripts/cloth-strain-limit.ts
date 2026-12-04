// The strain limit's measurements on this machine (STE-3653, D3-2, docs/CLOTH_DESIGN.md "D3-2 progress"):
//   stretch  the design's four sheets (§3: 1 m at 5 cm and at 2.5 cm hung by two corners, 1 × 4 m at
//            5 cm hung by two corners and pinned along its top), structural and shear elements 2e4 N/m,
//            bend 5e3, at 10 and 20 iterations and 60 and 120 Hz, without and with a 2% limit on the
//            structural (warp and weft) elements. Per run: the largest structural stretch sampled
//            every 6 frames (§3's figure) and every frame, at the end and over the last second; the
//            specific kinetic energy every frame (settling); in the last second, which limit rows act
//            each frame and how many change state from frame to frame (chatter). Plus the 4 m
//            corner-hung hard sheet (§3.3's one unsettled run) at 10 and 20 iterations, without the
//            limit only (World refuses a limit on a hard element).
//   lock     no locking: a 1 m sheet (2.5 cm) dropped onto a fixed sphere, and a cantilever strip
//            clamped at one end folding under gravity, with and without the limit.
//   cost     interleaved step time (src/avbd2d/gpu/timing.ts) of the deformable bench's hanging
//            sheets (2.5k, 10k, 40k particles) with and without a 2% limit on their structural
//            elements, with GPU time per step and the dispatches of one step (src/avbd3d/dispatch-count.ts).
//
// Strain and energy are deterministic up to the GPU's colouring order. Wall times are tracking numbers,
// on the M4 Max only (nothing here is a claim for an M1 or a GTX 1080), taken while other agents may use
// the GPU: the script records any bench or GPU-test process it sees before and after each cost case.
//
// Run: node --experimental-transform-types --no-warnings scripts/cloth-strain-limit.ts [stretch,lock,cost] [--json <file>]
import { execSync } from 'node:child_process';
import { writeFileSync } from 'node:fs';
import { compare } from '../src/avbd2d/gpu/timing.ts';
import { hangingSheet } from '../src/avbd3d/bench-deformables.ts';
import { dispatchCounter } from '../src/avbd3d/dispatch-count.ts';
import { GpuSolver3D, type StepProfile } from '../src/avbd3d/gpu/solver.ts';
import { DistanceConstraint } from '../src/avbd3d/ref/forces.ts';
import { Solver } from '../src/avbd3d/ref/solver.ts';
import { World } from '../src/lib/world.ts';
import { device, skip } from '../tests-gpu/device.ts';

if (!device) {
  console.log(`skipped: ${skip}`);
  process.exit(0);
}
const gpu: GPUDevice = device;
const args = process.argv.slice(2);
const jsonAt = args.indexOf('--json');
const jsonPath = jsonAt >= 0 ? args.splice(jsonAt, 2)[1] : null;
const parts = (args[0] ?? 'stretch,lock,cost').split(',');
const info = gpu.adapterInfo;
const adapter = [info?.vendor, info?.architecture, info?.description].filter(Boolean).join(' · ') || 'unknown';
console.log(`adapter: ${adapter}`);

/** Other GPU work on the machine (benches, GPU tests), as pgrep sees it. */
function otherGpuWork(): string[] {
  try {
    return execSync('pgrep -fl "bench3d|bench2d|gpu.test|dispatch-isolation|direct-primal-bench|cloth-stretch|scaling"', { encoding: 'utf8' })
      .split('\n').filter((l) => l && !l.startsWith(`${process.pid} `) && /^\d+ \S*node /.test(l)).map((l) => l.slice(0, 160));
  } catch {
    return [];
  }
}

const EPS = 0.02;
const DENSITY = 1; // kg/m², as scripts/cloth-stretch.ts
/** Settled: specific kinetic energy (J/kg) under this by the run's end (rms speed 1.4 mm/s). */
const KE_SETTLED = 1e-6;
const pct = (x: number) => `${(100 * x).toFixed(2)}%`;

type Pair = [number, number];

interface Sheet {
  world: World;
  set: NonNullable<ReturnType<World['addParticles']>>;
  structural: Pair[];
  masses: number[];
  spacing: number;
}

/**
 * A sheet nx × ny at `spacing` in the World, vertex (i, j) at at(i, j); structural and shear elements
 * at `stiffness`, bend elements (two apart) at `bend`; the limit (if any) on the structural ones only
 * (a 2% limit on shear diagonals would hold shear to about 0.04 rad, 2.3°: the long diagonal stretches by half the shear angle).
 */
async function sheet(o: {
  nx: number; ny: number; spacing: number; dt: number; iterations: number; at: (i: number, j: number) => number[];
  pinned: (i: number, j: number) => boolean; stiffness: number | 'hard'; bend: number; limit: number; extraBodies?: number;
  /** Rest lengths from the flat grid (spacing, its diagonal, twice it) instead of the starting positions. */
  flatRest?: boolean;
}): Promise<Sheet> {
  const { nx, ny, spacing } = o;
  const world = await World.create({ device: gpu, maxBodies: 4 + (o.extraBodies ?? 0), maxParticles: nx * ny, dt: o.dt, iterations: o.iterations });
  const positions: number[] = [];
  const masses: number[] = [];
  for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) {
    positions.push(...o.at(i, j));
    masses.push(o.pinned(i, j) ? 0 : DENSITY * spacing * spacing);
  }
  const set = world.addParticles({ positions, masses, radius: spacing / 2, friction: 0.3 })!;
  const id = (i: number, j: number) => j * nx + i;
  const structural: Pair[] = [];
  const shear: Pair[] = [];
  const bend: Pair[] = [];
  for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) {
    const add = (di: number, dj: number, list: Pair[]) => {
      const k = i + di;
      const l = j + dj;
      if (k < 0 || k >= nx || l >= ny) return;
      if (o.pinned(i, j) && o.pinned(k, l)) return;
      list.push([id(i, j), id(k, l)]);
    };
    add(1, 0, structural);
    add(0, 1, structural);
    add(1, 1, shear);
    add(-1, 1, shear);
    add(2, 0, bend);
    add(0, 2, bend);
  }
  const rest = (r: number) => (o.flatRest ? { rest: r } : {});
  world.addDistanceConstraints(set, structural, { stiffness: o.stiffness, ...rest(spacing), ...(o.limit > 0 ? { strainLimit: o.limit } : {}) });
  world.addDistanceConstraints(set, shear, { stiffness: o.stiffness, ...rest(spacing * Math.SQRT2) });
  world.addDistanceConstraints(set, bend, { stiffness: o.bend, ...rest(2 * spacing) });
  return { world, set, structural, masses, spacing };
}

/** Largest and mean structural stretch (fraction of rest), smallest (most compressed), and specific kinetic energy (J/kg). */
function measure(s: Sheet) {
  const p = s.set.positions;
  const v = s.set.velocities;
  let max = 0;
  let min = Infinity;
  let sum = 0;
  for (const [a, b] of s.structural) {
    const d = Math.hypot(p[3 * a] - p[3 * b], p[3 * a + 1] - p[3 * b + 1], p[3 * a + 2] - p[3 * b + 2]) / s.spacing - 1;
    max = Math.max(max, d);
    min = Math.min(min, d);
    sum += d;
  }
  let ke = 0;
  let mass = 0;
  let finite = true;
  for (let k = 0; k < s.masses.length; k++) {
    ke += 0.5 * s.masses[k] * (v[3 * k] ** 2 + v[3 * k + 1] ** 2 + v[3 * k + 2] ** 2);
    mass += s.masses[k];
    if (!Number.isFinite(p[3 * k] + p[3 * k + 1] + p[3 * k + 2] + v[3 * k] + v[3 * k + 1] + v[3 * k + 2])) finite = false;
  }
  return { max, min, mean: sum / s.structural.length, ke: ke / mass, finite };
}

/** Which limited (structural) elements are past their limit, (1 + ε)·spacing, in pair order: the rows that act. */
function activeRows(s: Sheet, limit: number): boolean[] {
  const p = s.set.positions;
  return s.structural.map(([a, b]) => Math.hypot(p[3 * a] - p[3 * b], p[3 * a + 1] - p[3 * b + 1], p[3 * a + 2] - p[3 * b + 2]) > (1 + limit) * s.spacing);
}

// ---------------------------------------------------------------- stretch and settling

interface StretchCase {
  name: string;
  nx: number; ny: number; spacing: number; pin: 'top' | 'corners'; stiffness: number | 'hard'; bend: number;
}

const SHEETS: StretchCase[] = [
  { name: '1 m, 5 cm, corners', nx: 21, ny: 21, spacing: 0.05, pin: 'corners', stiffness: 2e4, bend: 5e3 },
  { name: '1 m, 2.5 cm, corners', nx: 41, ny: 41, spacing: 0.025, pin: 'corners', stiffness: 2e4, bend: 5e3 },
  { name: '1 × 4 m, 5 cm, corners', nx: 21, ny: 81, spacing: 0.05, pin: 'corners', stiffness: 2e4, bend: 5e3 },
  { name: '1 × 4 m, 5 cm, top', nx: 21, ny: 81, spacing: 0.05, pin: 'top', stiffness: 2e4, bend: 5e3 },
];
// §3.3's unsettled run: hard structural and shear elements, bend 500 (cloth-stretch's 'hard' row)
const HARD: StretchCase = { name: '1 × 4 m, 5 cm, corners, hard', nx: 21, ny: 81, spacing: 0.05, pin: 'corners', stiffness: 'hard', bend: 500 };

async function stretchRun(c: StretchCase, iterations: number, steps: number, limit: number, seconds = 6) {
  const dt = 1 / (60 * steps);
  const width = (c.nx - 1) * c.spacing;
  const top = 1 + (c.ny - 1) * c.spacing;
  const pinned = (i: number, j: number) => j === 0 && (c.pin === 'top' || i === 0 || i === c.nx - 1);
  const s = await sheet({ ...c, dt, iterations, limit, at: (i, j) => [-width / 2 + i * c.spacing, top - j * c.spacing, 0], pinned });
  const frames = Math.round(seconds * 60);
  const strain: number[] = [];
  const ke: number[] = [];
  let finite = true;
  let lastSecond: { active: number[]; flips: number[] } | null = null;
  let prev: boolean[] | null = null;
  for (let f = 0; f < frames; f++) {
    for (let k = 0; k < steps; k++) s.world.update(dt);
    await s.world.read();
    const m = measure(s);
    strain.push(m.max);
    ke.push(m.ke);
    finite &&= m.finite;
    if (limit > 0 && f >= frames - 60) {
      const rows = activeRows(s, limit);
      lastSecond ??= { active: [], flips: [] };
      lastSecond.active.push(rows.filter(Boolean).length);
      if (prev) lastSecond.flips.push(rows.reduce((n, a, k) => n + (a !== prev![k] ? 1 : 0), 0));
      prev = rows;
    }
  }
  const end = measure(s);
  const counters = await s.world.solver.readCounters();
  s.world.destroy();
  // §3's figure: the largest of the samples taken every 6 frames
  const peak6 = Math.max(...strain.filter((_, f) => f % 6 === 5));
  const peak = Math.max(...strain);
  const last = strain.slice(-60);
  // Envelope: the largest specific KE in each second; settling: the first time after which it stays under KE_SETTLED
  const envelope = Array.from({ length: Math.floor(frames / 60) }, (_, k) => Math.max(...ke.slice(60 * k, 60 * k + 60)));
  let settledAt: number | null = null;
  for (let f = ke.length - 1; f >= 0 && ke[f] < KE_SETTLED; f--) settledAt = (f + 1) / 60;
  // "Monotonic after the first swings": from the third second on, no second's peak above the one
  // before (5% tolerance), counting only seconds above KE_SETTLED / 100 (below it, f32 round-off)
  const rises = envelope.slice(2).filter((x, k) => x > 1.05 * envelope[k + 1] && x > KE_SETTLED / 100).length;
  return {
    sheet: c.name, stiffness: c.stiffness, iterations, steps, hz: 60 * steps, limit, particles: c.nx * c.ny,
    peakStrain6: peak6, peakStrain: peak, endStrain: end.max, endMeanStrain: end.mean, lastSecondStrain: last.reduce((a, b) => a + b, 0) / last.length,
    lastSecondStrainRange: [Math.min(...last), Math.max(...last)],
    keEnvelope: envelope, endKe: ke[ke.length - 1], settledAt, envelopeRises: rises,
    limitRows: lastSecond ? { activeMin: Math.min(...lastSecond.active), activeMax: Math.max(...lastSecond.active), flipsPerFrame: lastSecond.flips.reduce((a, b) => a + b, 0) / lastSecond.flips.length, flipsMax: Math.max(...lastSecond.flips) } : null,
    overflow: counters.overflow, finite,
  };
}

// ---------------------------------------------------------------- locking

/**
 * A 1 m sheet at 2.5 cm, level, dropped from 0.35 m above the top of a fixed 0.25 m sphere (moved
 * `offset` m along x: the control for how far a fold pattern moves on its own), 6 s at 60 Hz, 20
 * iterations. Measured: the boundary's mean and lowest height.
 */
async function drape(limit: number, offset = 0) {
  const n = 41;
  const sp = 0.025;
  const c = ((n - 1) * sp) / 2;
  const s = await sheet({ nx: n, ny: n, spacing: sp, dt: 1 / 60, iterations: 20, at: (i, j) => [i * sp - c, 1.1, j * sp - c], pinned: () => false, stiffness: 2e4, bend: 500, limit, extraBodies: 1 });
  s.world.addSphere({ radius: 0.25, position: [offset, 0.5, 0], fixed: true, friction: 0.5 });
  for (let f = 0; f < 360; f++) s.world.update(1 / 60);
  await s.world.read();
  const m = measure(s);
  const p = Float32Array.from(s.set.positions);
  const edge: number[] = [];
  for (let j = 0; j < n; j++) for (let i = 0; i < n; i++) if (i === 0 || j === 0 || i === n - 1 || j === n - 1) edge.push(p[3 * (j * n + i) + 1]);
  const active = limit > 0 ? activeRows(s, limit).filter(Boolean).length : 0;
  const counters = await s.world.solver.readCounters();
  s.world.destroy();
  return { positions: p, metric: edge.reduce((a, b) => a + b, 0) / edge.length, lowest: Math.min(...edge), active, ...m, overflow: counters.overflow };
}

/**
 * A fold under gravity: a 1 m sheet at 2.5 cm (rest lengths the flat grid's) pinned along its top row
 * at 2 m and its bottom row 0.5 m lower and 0.1 m out (the bottom row moved `offset` m along x: the
 * control), so 1 m of cloth must fold into a 0.51 m chord. It starts as a circular arc 1 m long through
 * both rows, bulging out in z, its rows equally spaced along the arc, so no element starts stretched
 * (a first version started from a sine bulge whose edges by the pins were 15% long: the limit snapped
 * them in the first frames and the run took another path to another rest shape). 24 s at 60 Hz, 20
 * iterations (the fold still creeps down about 0.35 mm/s, the ramp equilibrium's creep, with or without
 * the limit). Measured: the fold's lowest point, every 2 s, and how far the sheet moved from its start
 * (RMS; a locked sheet would stay near it). (A cantilever strip was tried before that: a
 * mass-spring strip has no linear bending stiffness, so it whips and swings for many seconds with no
 * damping, and a snapshot compares swing phases, not shapes.)
 */
async function fold(limit: number, offset = 0) {
  const n = 41;
  const sp = 0.025;
  // The arc in the (y, z) plane from A = (2, 0) to B = (1.5, 0.1), length L = 1: half-angle x with sin(x)/x = chord/L
  const [ay, az, by, bz] = [2, 0, 1.5, 0.1];
  const chord = Math.hypot(by - ay, bz - az);
  let lo = 1e-6;
  let hi = Math.PI;
  for (let k = 0; k < 100; k++) {
    const x = (lo + hi) / 2;
    if (Math.sin(x) / x > chord) lo = x;
    else hi = x;
  }
  const x = (lo + hi) / 2;
  const radius = 1 / (2 * x);
  const [uy, uz] = [(by - ay) / chord, (bz - az) / chord];
  const [ny, nz] = uz * -1 > 0 ? [-uz, uy] : [uz, -uy]; // the normal with +z
  const [cy, cz] = [(ay + by) / 2 - ny * radius * Math.cos(x), (az + bz) / 2 - nz * radius * Math.cos(x)];
  const mid = Math.atan2(nz, ny);
  const startA = Math.abs(Math.cos(mid - x) * radius + cy - ay) + Math.abs(Math.sin(mid - x) * radius + cz - az) < 1e-9 ? mid - x : mid + x;
  const sweep = startA === mid - x ? 2 * x : -2 * x;
  const at = (i: number, j: number) => {
    const a = startA + (sweep * j) / (n - 1);
    return [i * sp - 0.5 + (j === n - 1 ? offset : 0), cy + radius * Math.cos(a), cz + radius * Math.sin(a)];
  };
  const s = await sheet({ nx: n, ny: n, spacing: sp, dt: 1 / 60, iterations: 20, at, pinned: (_i, j) => j === 0 || j === n - 1, stiffness: 2e4, bend: 500, limit, flatRest: true });
  const start = Float32Array.from(s.set.positions);
  const lows: number[] = [];
  for (let f = 1; f <= 1440; f++) {
    s.world.update(1 / 60);
    if (f % 120) continue;
    await s.world.read();
    let l = Infinity;
    for (let k = 1; k < s.set.positions.length; k += 3) l = Math.min(l, s.set.positions[k]);
    lows.push(l);
  }
  await s.world.read();
  const m = measure(s);
  const p = Float32Array.from(s.set.positions);
  let low = Infinity;
  for (let k = 1; k < p.length; k += 3) low = Math.min(low, p[k]);
  const active = limit > 0 ? activeRows(s, limit).filter(Boolean).length : 0;
  const counters = await s.world.solver.readCounters();
  s.world.destroy();
  return { positions: p, metric: low, lows, moved: rms(start, p), active, ...m, overflow: counters.overflow };
}

function rms(a: Float32Array, b: Float32Array): number {
  let s = 0;
  for (let k = 0; k < a.length; k += 3) s += (a[k] - b[k]) ** 2 + (a[k + 1] - b[k + 1]) ** 2 + (a[k + 2] - b[k + 2]) ** 2;
  return Math.sqrt(s / (a.length / 3));
}

// ---------------------------------------------------------------- cost

/** The bench's hanging sheet (src/avbd3d/bench-deformables.ts), its structural elements (rest = spacing) limited at `limit`. */
function benchSheet(nx: number, top: number, limit: number): Solver {
  const ref = new Solver();
  hangingSheet(ref, nx, nx, top);
  ref.iterations = 10;
  if (limit > 0) for (const f of ref.forces) if (f instanceof DistanceConstraint && Math.abs(f.rest - 0.05) < 1e-6) f.limit = limit;
  return ref;
}

const out: Record<string, unknown> = { script: 'scripts/cloth-strain-limit.ts', started: new Date().toISOString(), adapter, epsilon: EPS, keSettled: KE_SETTLED };
const seen = new Set<string>();

if (parts.includes('stretch')) {
  const rows = [];
  console.log('stretch: peak (every 6 frames) / peak (every frame) / end / last second; KE envelope per second (J/kg); limit rows active and flips per frame in the last second');
  const cases: [StretchCase, number, number][] = [];
  for (const c of SHEETS) for (const iterations of [10, 20]) for (const steps of [1, 2]) cases.push([c, iterations, steps]);
  for (const iterations of [10, 20]) cases.push([HARD, iterations, 1]);
  for (const [c, iterations, steps] of cases) {
    // A hard element takes no limit (World refuses it: it already holds its length)
    for (const limit of c.stiffness === 'hard' ? [0] : [0, EPS]) {
      for (const l of otherGpuWork()) seen.add(l);
      const r = await stretchRun(c, iterations, steps, limit);
      rows.push(r);
      const lr = r.limitRows ? ` rows ${r.limitRows.activeMin}–${r.limitRows.activeMax} flips ${r.limitRows.flipsPerFrame.toFixed(1)}/f (max ${r.limitRows.flipsMax})` : '';
      console.log(
        `${c.name.padEnd(30)} it ${String(iterations).padStart(2)} ${String(60 * steps).padStart(3)} Hz ${limit ? 'ε 2%' : 'none'} peak ${pct(r.peakStrain6).padStart(7)} / ${pct(r.peakStrain).padStart(7)} end ${pct(r.endStrain).padStart(6)} last-s ${pct(r.lastSecondStrain).padStart(6)}` +
          ` KE ${r.keEnvelope.map((x) => x.toExponential(0)).join(' ')} settled ${r.settledAt === null ? 'NO' : `${r.settledAt.toFixed(2)} s`} rises ${r.envelopeRises}${lr}${r.finite ? '' : ' NON-FINITE'}${r.overflow ? ` overflow ${r.overflow}` : ''}`,
      );
    }
  }
  out.stretch = rows;
}

if (parts.some((p) => ['lock', 'drape', 'fold'].includes(p))) {
  // Per scene: without the limit (and two controls, the sphere or bottom row moved ±1 mm, for how far
  // the rest shape moves on its own), with the 2% limit, and with 0.5% (rows that act at rest)
  const lock: Record<string, unknown> = {};
  for (const [name, run, metric] of [['drape', drape, 'boundary mean height'], ['fold', fold, 'lowest point']] as const) {
    if (!parts.includes('lock') && !parts.includes(name)) continue;
    const base = await run(0);
    const controls = [await run(0, 1e-3), await run(0, -1e-3)];
    const row = (r: typeof base) => ({ [metric]: r.metric, ...('lows' in r ? { lowEvery2s: r.lows, movedFromStart: r.moved } : {}), maxStrain: r.max, minStrain: r.min, activeRows: r.active, ke: r.ke, finite: r.finite, overflow: r.overflow, rmsFromBase: rms(base.positions, r.positions) });
    const runs: [number, typeof base][] = [];
    for (const limit of [EPS, 0.005]) runs.push([limit, await run(limit)]);
    const limited = Object.fromEntries(runs.map(([limit, r]) => [String(limit), row(r)]));
    const spread = Math.max(...controls.map((c) => Math.abs(c.metric - base.metric)));
    lock[name] = { metric, without: row(base), controls: controls.map(row), controlSpread: spread, limited };
    const extra = (r: typeof base) => ('lows' in r ? ` every 2 s ${r.lows.map((l) => l.toFixed(4)).join(' ')}, moved ${r.moved.toFixed(4)} m` : '');
    console.log(`${name} (${metric}): without ${base.metric.toFixed(4)} m${extra(base)} (controls ${controls.map((c) => c.metric.toFixed(4)).join(', ')}; rms ${controls.map((c) => rms(base.positions, c.positions).toExponential(1)).join(', ')} m), strain ${pct(base.max)} / ${pct(base.min)}, KE ${base.ke.toExponential(1)}`);
    for (const [limit, r] of runs) {
      console.log(`  ε ${pct(limit)}: ${r.metric.toFixed(4)} m${extra(r)} (Δ ${(r.metric - base.metric).toFixed(4)}, control spread ${spread.toFixed(4)}), rms ${rms(base.positions, r.positions).toExponential(1)} m, strain ${pct(r.max)} / ${pct(r.min)}, ${r.active} rows acting, KE ${r.ke.toExponential(1)}${r.finite ? '' : ' NON-FINITE'}${r.overflow ? ` overflow ${r.overflow}` : ''}`);
    }
  }
  out.lock = lock;
}

if (parts.includes('cost')) {
  const rows = [];
  for (const [label, nx, top] of [['2.5k', 50, 5], ['10k', 100, 8], ['40k', 200, 14]] as const) {
    const before = otherGpuWork();
    const refs = [benchSheet(nx, top, 0), benchSheet(nx, top, EPS)];
    const names = ['none', 'limit 2%'];
    const solvers = refs.map((ref) => new GpuSolver3D(gpu, ref, { maxParticles: ref.bodies.filter((b) => b.particle).length }));
    try {
      for (let i = 0; i < 120; i++) {
        for (const s of solvers) s.step();
        if (i % 30 === 29) for (const s of solvers) s.adapt(await s.readCounters());
      }
      for (const s of solvers) await s.readCounters();
      let which = 0;
      const steps = [0, 0];
      const failures: unknown[] = [];
      const step = () => {
        const s = solvers[which];
        s.step();
        if (++steps[which] % 10 === 0) void s.readCounters().catch((e) => failures.push(e));
      };
      for (let k = 0; k < solvers.length; k++) {
        which = k;
        for (let i = 0; i < 20; i++) step();
      }
      const wallMs = await compare(gpu, step, names.map((name, k) => ({ name, apply: () => (which = k) })), { rounds: 5, batches: 5, perBatch: 10, warmup: 0 });
      await gpu.queue.onSubmittedWorkDone();
      if (failures.length) throw failures[0];
      const gpuMs: Record<string, { total: number; solve: number } | null> = {};
      for (let k = 0; k < solvers.length; k++) {
        const profiles: StepProfile[] = [];
        for (let i = 0; i < 10; i++) {
          solvers[k].profileNextStep((p) => profiles.push(p));
          solvers[k].step();
          await gpu.queue.onSubmittedWorkDone();
          await new Promise((r) => setTimeout(r, 2));
        }
        const median = (key: 'total' | 'solve') => profiles.map((p) => p[key]).sort((a, b) => a - b)[profiles.length >> 1];
        gpuMs[names[k]] = profiles.length ? { total: median('total'), solve: median('solve') } : null;
      }
      const dispatches: Record<string, { total: number; indirect: number; primal: number; dual: number }> = {};
      const counter = dispatchCounter(gpu);
      try {
        for (let k = 0; k < solvers.length; k++) {
          counter.arm();
          solvers[k].step();
          const d = await counter.collect();
          dispatches[names[k]] = { total: d.dispatches, indirect: d.indirect, primal: d.byStage.primal.dispatches, dual: d.byStage.dual.dispatches };
        }
      } finally {
        counter.restore();
      }
      const counters = await Promise.all(solvers.map((s) => s.readCounters()));
      const after = otherGpuWork();
      const row = { sheet: label, particles: nx * nx, iterations: 10, wallMs, gpuMs, dispatches, colors: counters.map((c) => c.colors), overflow: counters.map((c) => c.overflow), otherGpuWork: { before, after } };
      rows.push(row);
      const contaminated = before.length || after.length ? ` [OTHER GPU WORK: ${before.length} before, ${after.length} after]` : '';
      console.log(`cost ${label.padEnd(5)} ${names.map((n) => `${n} ${wallMs[n].toFixed(2)} ms (GPU ${gpuMs[n]?.total.toFixed(2) ?? '—'}, solve ${gpuMs[n]?.solve.toFixed(2) ?? '—'}) [${dispatches[n].total} dispatches]`).join(' | ')} overflow ${JSON.stringify(row.overflow)}${contaminated}`);
    } finally {
      for (const s of solvers) s.destroy();
    }
  }
  out.cost = rows;
}

for (const l of otherGpuWork()) seen.add(l);
out.otherGpuWork = [...seen];
console.log(seen.size ? `other GPU work seen during the run (${seen.size} processes)` : 'no other GPU work seen');
if (jsonPath) {
  writeFileSync(jsonPath, `${JSON.stringify(out, (_k, v) => (v instanceof Float32Array ? undefined : v), 2)}\n`);
  console.log(`wrote ${jsonPath}`);
}
process.exit(0);
