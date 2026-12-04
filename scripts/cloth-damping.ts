// Rayleigh damping (STE-3653, D3-6) and the slow-convergence finding of D3-4 (docs/CLOTH_DESIGN.md
// "D3-3/D3-4 progress note", item 11: a clamped 21 × 21 sheet reaching 13% of its exact droop after
// 20 s at 20 iterations), measured on this machine. Hypotheses and expected trends were written here
// before any run:
//
//   convergence  The D3-4 sweep's sheet (addCloth of a 21 × 21 PlaneGeometry at 5 cm, horizontal at
//                height 0, its first two rows pinned, hard edges, 0.1 kg/m², bending k of 1 and 10 N·m),
//                20 s, its free edge's droop against the exact linear droop of the same elements (a
//                dense solve). Varied one at a time from 20 iterations at 60 Hz: iterations 80 and 320;
//                the penalty ramp off (betaLin 1e30 and gamma 1: every penalty at its stiffness from the
//                first iteration); bending damping β of 10 and 100 ms; 120 Hz at 20 iterations (twice the
//                iterations a simulated second) and, for the same cost, 40 iterations at 60 Hz.
//                Hypothesis: the iteration count is the limiter. A bending element of k = 1 N·m on a
//                particle of 0.25 g at 60 Hz weighs k c K² ≈ 10⁴–10⁵ N/m against an inertia m/dt² ≈
//                0.9 N/m, so Gauss–Seidel moves the sheet's smooth (long-wavelength) shape by a tiny
//                fraction of its remaining error each iteration, and the droop creeps at a rate set by
//                the iterations per simulated second, however settled the kinetic energy reads.
//                Expected: the fraction reached at 20 s rises steeply with iterations (and 120 Hz × 20
//                ≈ 60 Hz × 40); the ramp off changes it by under 1% (the ramp reaches k within the first
//                steps; it would make the sheet droop more, not less, while it runs); damping does not
//                raise it and may lower it (it adds β k/dt to every element's Hessian: a stiffer system
//                for the same iterations).
//   garment      A garment-like cloth at 60 Hz: a 1 × 1 m square at 2.5 cm (41 × 41), 0.2 kg/m² (a
//                cotton shirting), 2e4 N/m stretch with the 2% strain limit, bending 2e-5 N·m, dropped
//                onto a fixed 0.25 m sphere (D3-4's drape), 6 s. Varied: iterations 10, 20, 40 and 80 at
//                60 Hz; 10 and 20 at 120 Hz; damping β of 0, 1 and 10 ms (on its edges and bending);
//                and a reference of 160 iterations at 240 Hz. Recorded: the largest edge strain over
//                the run and at its end, folds (nodes on the ring 0.45 m from the centre) and the
//                drape coefficient against the reference's, the specific kinetic energy at 2, 4 and 6 s,
//                and the wall time of a step. Expected: the strain limit holds (≤ 3%) from 20
//                iterations; the shape near the reference's (same nodes ±1, drape coefficient within
//                0.02) from about 40 iterations at 60 Hz; damping changes the drape little (the visible
//                motion is gravity's: a fold's swing and the fall are not stretch or bend rates).
//
// Revisions after the first run (docs/measurements/cloth-damping-2026-12-04.json holds the first
// run's convergence rows and the rerun's garment rows):
//   1. The first garment run had the damping force out of the distance row's geometric stiffness. Damped
//      edges then made the drape worse, not calmer: 33% peak strain at 20 iterations with β 1 ms (5.1%
//      undamped) and, at the reference's rate with β 10 ms, a sheet that diverged (KE 53, 200 and 470
//      J/kg at 2, 4 and 6 s). A stiff damped edge carries a large force along a direction that turns
//      with the step, and nothing in its Hessian held that turn. Its magnitude now joins the geometric
//      term, in the reference and on the GPU, and the garment rows were rerun. The convergence part was
//      not rerun: its edges are hard (no damping) and the bending rows did not change.
//   2. Rows at the reference's rate with β 1 and 10 ms were added to show that damping is now stable
//      there.
//   3. The note of other GPU work lists a test runner once, not each of its workers.
//
// Wall times are tracking numbers on the M4 Max only (nothing here is a claim for an M1 or a GTX 1080),
// taken while other agents may use the GPU: the script records any bench or GPU-test process it sees.
//
// Run: node --experimental-transform-types --no-warnings scripts/cloth-damping.ts [convergence,garment] [--json <file>]
import { execSync } from 'node:child_process';
import { writeFileSync } from 'node:fs';
import * as THREE from 'three/webgpu';
import { QuadraticBending } from '../src/avbd3d/ref/bending.ts';
import type { Cloth } from '../src/lib/cloth.ts';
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
const parts = (args[0] ?? 'convergence,garment').split(',');
const info = gpu.adapterInfo;
const adapter = [info?.vendor, info?.architecture, info?.description].filter(Boolean).join(' · ') || 'unknown';
console.log(`adapter: ${adapter}`);

/** Other GPU work on the machine (benches, GPU tests), as pgrep sees it. */
function otherGpuWork(): string[] {
  try {
    return execSync('pgrep -fl "bench3d|bench2d|gpu.test|dispatch-isolation|direct-primal-bench|cloth-stretch|cloth-strain|cloth-bending|scaling"', { encoding: 'utf8' })
      // A test runner's worker processes (--test-concurrency=0) are its parent's work, listed once
      .split('\n').filter((l) => l && !l.startsWith(`${process.pid} `) && /^\d+ \S*node /.test(l) && !l.includes('--test-concurrency=0'))
      // File names only: no machine paths in the records
      .map((l) => l.replace(/\S*\/(\S+)/g, '$1').slice(0, 160));
  } catch {
    return [];
  }
}
const seen = new Set<string>();
const note = () => otherGpuWork().forEach((l) => seen.add(l));
const out: Record<string, unknown> = { script: 'scripts/cloth-damping.ts', started: new Date().toISOString(), adapter };

/** Mean ½|v|² over a set's particles (J/kg for equal masses). */
function specificKE(v: Float32Array): number {
  let s = 0;
  for (let k = 0; k < v.length; k += 3) s += 0.5 * (v[k] ** 2 + v[k + 1] ** 2 + v[k + 2] ** 2);
  return s / (v.length / 3);
}
const finite = (a: Float32Array) => a.every(Number.isFinite);

/** A horizontal sheet: PlaneGeometry lies in x–y; rotated so +y becomes -z (rows run along z), at height h. */
const horizontal = (h: number) => new THREE.Matrix4().makeTranslation(0, h, 0).multiply(new THREE.Matrix4().makeRotationX(-Math.PI / 2));

/**
 * The exact static out-of-plane displacement of the discrete model, linearized about the flat start
 * (scripts/cloth-bending.ts' linearDroop): H w = f with H = Σ k c K Kᵀ over the free particles'
 * displacements along gravity and f = m g (dense Cholesky, f64).
 */
function linearDroop(count: number, mass: ArrayLike<number>, g: number, elements: { ids: ArrayLike<number>; K: ArrayLike<number>; c: number; k: number }[]): Float64Array {
  const dof = new Int32Array(count).fill(-1);
  let n = 0;
  for (let i = 0; i < count; i++) if (mass[i] > 0) dof[i] = n++;
  const H = new Float64Array(n * n);
  for (const e of elements) {
    for (let a = 0; a < 4; a++) {
      const r = dof[e.ids[a]];
      if (r < 0) continue;
      for (let b = 0; b < 4; b++) {
        const q = dof[e.ids[b]];
        if (q >= 0) H[r * n + q] += e.k * e.c * e.K[a] * e.K[b];
      }
    }
  }
  const f = new Float64Array(n);
  for (let i = 0; i < count; i++) if (dof[i] >= 0) f[dof[i]] = mass[i] * g;
  for (let j = 0; j < n; j++) {
    let d = H[j * n + j];
    for (let k = 0; k < j; k++) d -= H[j * n + k] ** 2;
    if (!(d > 0)) throw new Error('linearDroop: H is not positive definite');
    const l = Math.sqrt(d);
    H[j * n + j] = l;
    for (let i = j + 1; i < n; i++) {
      let v = H[i * n + j];
      for (let k = 0; k < j; k++) v -= H[i * n + k] * H[j * n + k];
      H[i * n + j] = v / l;
    }
  }
  for (let i = 0; i < n; i++) {
    let v = f[i];
    for (let k = 0; k < i; k++) v -= H[i * n + k] * f[k];
    f[i] = v / H[i * n + i];
  }
  for (let i = n - 1; i >= 0; i--) {
    let v = f[i];
    for (let k = i + 1; k < n; k++) v -= H[k * n + i] * f[k];
    f[i] = v / H[i * n + i];
  }
  const w = new Float64Array(count);
  for (let i = 0; i < count; i++) if (dof[i] >= 0) w[i] = f[dof[i]];
  return w;
}

// ---------------------------------------------------------------- convergence (D3-4 item 11)

if (parts.includes('convergence')) {
  const n = 21;
  const RHO = 0.1;
  const configs: { name: string; hz: number; iterations: number; rampOff?: boolean; damping?: number }[] = [
    { name: '20 it, 60 Hz', hz: 60, iterations: 20 },
    { name: '80 it, 60 Hz', hz: 60, iterations: 80 },
    { name: '320 it, 60 Hz', hz: 60, iterations: 320 },
    { name: '20 it, ramp off', hz: 60, iterations: 20, rampOff: true },
    { name: '20 it, β 10 ms', hz: 60, iterations: 20, damping: 0.01 },
    { name: '20 it, β 100 ms', hz: 60, iterations: 20, damping: 0.1 },
    { name: '20 it, 120 Hz', hz: 120, iterations: 20 },
    { name: '40 it, 60 Hz', hz: 60, iterations: 40 },
  ];
  const rows = [];
  for (const k of [1, 10]) {
    for (const c of configs) {
      note();
      const world = await World.create({ device: gpu, maxBodies: 4, maxParticles: n * n, dt: 1 / c.hz, iterations: c.iterations });
      if (c.rampOff) Object.assign(world.solver.params, { betaLin: 1e30, gamma: 1 });
      const pins = Array.from({ length: 2 * n }, (_, v) => v);
      const cloth = world.addCloth(new THREE.PlaneGeometry(1, 1, n - 1, n - 1), { matrix: horizontal(0), stretch: 'hard', density: RHO, pins, bending: k, ...(c.damping ? { damping: c.damping } : {}) })!;
      const free = Array.from({ length: n }, (_, ix) => cloth.renderToParticle[(n - 1) * n + ix]);
      const t = cloth.topology;
      const pos = t.positions;
      const at = (i: number) => [pos[3 * i], pos[3 * i + 1], pos[3 * i + 2]];
      const mass = Array.from(cloth.masses, (m, i) => (cloth.set.isPinned(i) ? 0 : m));
      const elements = [];
      for (let h = 0; h < t.hinges.length / 4; h++) {
        const ids = t.hinges.subarray(4 * h, 4 * h + 4);
        const { K, c: cw } = QuadraticBending.weights(at(ids[0]), at(ids[1]), at(ids[2]), at(ids[3]));
        elements.push({ ids, K, c: cw, k });
      }
      const w = linearDroop(t.particleCount, mass, Math.hypot(...world.gravity), elements);
      const exact = free.reduce((a, i) => a + w[i], 0) / n;
      const stepsPer2s = Math.round(2 * c.hz);
      const fractions: number[] = [];
      let ke = 0;
      const t0 = performance.now();
      for (let s = 1; s <= 10 * stepsPer2s; s++) {
        world.step();
        if (s % stepsPer2s) continue;
        await world.read();
        const p = cloth.set.positions;
        fractions.push(-free.reduce((a, i) => a + p[3 * i + 1], 0) / n / exact);
        ke = specificKE(cloth.set.velocities);
      }
      const wall = performance.now() - t0;
      const ok = finite(cloth.set.positions);
      world.destroy();
      // Creep: the share of the remaining gap closed over the last 2 s, and the e-folding time it implies
      const [a, b] = [fractions[8], fractions[9]];
      const closed = (b - a) / (1 - a);
      const efold = closed > 0 && closed < 1 ? 2 / -Math.log(1 - closed) : Infinity;
      const row = { k, ...c, exact, fractionsEvery2s: fractions, at20s: b, closedLast2s: closed, efoldSeconds: efold, ke, finite: ok, wallSeconds: wall / 1e3 };
      rows.push(row);
      console.log(`convergence k ${String(k).padEnd(2)} ${c.name.padEnd(16)} exact ${(1e3 * exact).toFixed(2)} mm; reached ${fractions.map((f) => (100 * f).toFixed(1)).join(' ')} % at 2..20 s; last 2 s closed ${(100 * closed).toFixed(2)}% of the gap (e-folding ${Number.isFinite(efold) ? efold.toFixed(0) : '∞'} s); KE ${ke.toExponential(1)} J/kg${ok ? '' : ' NON-FINITE'}; ${(wall / 1e3).toFixed(1)} s wall`);
    }
  }
  out.convergence = { sheet: '21 × 21 at 5 cm, two rows pinned, hard edges, 0.1 kg/m², height 0', rows };
}

// ---------------------------------------------------------------- garment-like drape at 60 Hz

/** Largest edge strain of a cloth (its topology's edges against their rest lengths). */
function worstStrain(cloth: Cloth): number {
  const p = cloth.set.positions;
  const e = cloth.topology.edges;
  const r = cloth.topology.positions;
  let worst = 0;
  for (let k = 0; k < e.length; k += 2) {
    const [a, b] = [e[k], e[k + 1]];
    const now = Math.hypot(p[3 * a] - p[3 * b], p[3 * a + 1] - p[3 * b + 1], p[3 * a + 2] - p[3 * b + 2]);
    const rest = Math.hypot(r[3 * a] - r[3 * b], r[3 * a + 1] - r[3 * b + 1], r[3 * a + 2] - r[3 * b + 2]);
    worst = Math.max(worst, now / rest - 1);
  }
  return worst;
}

if (parts.includes('garment')) {
  const n = 41;
  const CLOTH = { density: 0.2, stretch: 2e4, strainLimit: 0.02, bending: 2e-5 };
  const configs: { name: string; hz: number; iterations: number; damping: number }[] = [
    { name: 'reference 160 it, 240 Hz', hz: 240, iterations: 160, damping: 0 },
    ...[10, 20, 40, 80].map((iterations) => ({ name: `${iterations} it, 60 Hz`, hz: 60, iterations, damping: 0 })),
    ...[10, 20].map((iterations) => ({ name: `${iterations} it, 120 Hz`, hz: 120, iterations, damping: 0 })),
    ...[0.001, 0.01].flatMap((damping) => [20, 40].map((iterations) => ({ name: `${iterations} it, 60 Hz, β ${damping * 1e3} ms`, hz: 60, iterations, damping }))),
    // Added after the first run (see the header): damping at the reference's rate, where it once diverged
    ...[0.001, 0.01].map((damping) => ({ name: `reference, β ${damping * 1e3} ms`, hz: 240, iterations: 160, damping })),
  ];
  const rows: Record<string, unknown>[] = [];
  let reference: { nodes: number; coefficient: number } | null = null;
  for (const c of configs) {
    note();
    const world = await World.create({ device: gpu, maxBodies: 4, maxParticles: n * n, dt: 1 / c.hz, iterations: c.iterations });
    world.addSphere({ radius: 0.25, position: [0, 0.5, 0], fixed: true, friction: 0.5 });
    const cloth = world.addCloth(new THREE.PlaneGeometry(1, 1, n - 1, n - 1), { matrix: horizontal(0.8), ...CLOTH, ...(c.damping ? { damping: c.damping } : {}) })!;
    const rest = cloth.set.positions;
    const ring: { i: number; angle: number }[] = [];
    for (let i = 0; i < rest.length / 3; i++) {
      const d = Math.hypot(rest[3 * i], rest[3 * i + 2]);
      if (Math.abs(d - 0.45) < 0.0125) ring.push({ i, angle: Math.atan2(rest[3 * i + 2], rest[3 * i]) });
    }
    ring.sort((a, b) => a.angle - b.angle);
    const kes: number[] = [];
    let strainMax = 0;
    const per = Math.round(c.hz / 10); // read every 0.1 s
    const steps = 6 * c.hz;
    let busy = 0;
    for (let s = 1; s <= steps; s++) {
      const t = performance.now();
      world.step();
      if (s % 10 === 0 || s % per === 0) await gpu.queue.onSubmittedWorkDone();
      busy += performance.now() - t;
      if (s % per) continue;
      await world.read();
      strainMax = Math.max(strainMax, worstStrain(cloth));
      if (s % (2 * c.hz) === 0) kes.push(specificKE(cloth.set.velocities));
    }
    const p = cloth.set.positions;
    const strainEnd = worstStrain(cloth);
    const counters = await world.solver.readCounters();
    world.destroy();
    // Radial distance around the ring, smoothed over 5 neighbours (circular); nodes are its local maxima (scripts/cloth-bending.ts' drape)
    const r = ring.map(({ i }) => Math.hypot(p[3 * i], p[3 * i + 2]));
    const m = r.length;
    const smooth = r.map((_, j) => [-2, -1, 0, 1, 2].reduce((a, d) => a + r[(j + d + m) % m], 0) / 5);
    let nodes = 0;
    for (let j = 0; j < m; j++) if (smooth[j] > smooth[(j + m - 1) % m] && smooth[j] >= smooth[(j + 1) % m] && smooth[j] - Math.min(...smooth) > 0.005) nodes++;
    const mean = r.reduce((a, b) => a + b, 0) / m;
    const coefficient = (mean ** 2 - 0.25 ** 2) / (0.45 ** 2 - 0.25 ** 2);
    if (!reference) reference = { nodes, coefficient };
    const row = {
      ...c, strainMax, strainEnd, nodes, coefficient, coefficientVsReference: coefficient - reference.coefficient,
      keAt2_4_6s: kes, msPerStep: busy / steps, msPerFrame: (busy / steps) * (c.hz / 60), finite: finite(p), overflow: counters.overflow,
    };
    rows.push(row);
    console.log(`garment ${c.name.padEnd(26)} strain max ${(100 * strainMax).toFixed(2)}% end ${(100 * strainEnd).toFixed(2)}%; nodes ${nodes} (ref ${reference.nodes}); drape ${coefficient.toFixed(3)} (${coefficient - reference.coefficient >= 0 ? '+' : ''}${(coefficient - reference.coefficient).toFixed(3)}); KE ${kes.map((x) => x.toExponential(1)).join(' / ')} J/kg at 2/4/6 s; ${row.msPerFrame.toFixed(2)} ms a 60 Hz frame${row.finite ? '' : ' NON-FINITE'}${counters.overflow ? ` overflow ${counters.overflow}` : ''}`);
  }
  out.garment = { cloth: { ...CLOTH, size: '1 × 1 m at 2.5 cm (41 × 41)', sphere: 0.25 }, rows };
}

out.otherGpuWork = [...seen];
if (seen.size) console.log(`other GPU work seen: ${[...seen].join(' | ')}`);
if (jsonPath) writeFileSync(jsonPath, JSON.stringify(out, null, 2));
