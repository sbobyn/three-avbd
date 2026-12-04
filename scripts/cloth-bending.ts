// Quadratic bending's measurements on this machine (STE-3653, D3-3 and D3-4, docs/CLOTH_DESIGN.md
// "D3-3/D3-4 progress note"). Bounds and expected trends were written here before any run:
//
//   colours    D3-3's acceptance: the §1.6 graphs (Three.js PlaneGeometry 100 × 100 vertices and a welded
//              icosphere of 9,612) built through addCloth with real four-endpoint records (`bending`)
//              colour within ±2 of the same graphs with the cross-spring stand-ins (`bend`), no clashes
//              (gravity off, 300 steps so the colour cap has adapted, as scripts/cloth-colours.ts).
//   cantilever §8.3's cantilever: a 2-particle-wide strip at 5 cm, 0.1 kg/m², hard edges, clamped by its
//              first two columns, free length L ∈ {0.3, 0.4, 0.5} m and k ∈ {1, 3, 10} N·m (tip droop
//              under 5% of L: the linear regime). Bound: δ·k / L⁴ the same within 5% over all nine, on
//              the CPU reference and on the GPU, each at converged iterations (δ moves < 1% from 50 to
//              100); GPU δ within 2% of the reference's.
//   sweep      a sheet clamped along one edge, hanging under gravity (addCloth of a 21 × 21 PlaneGeometry
//              at 5 cm, horizontal (at height 0 since the second run), its first two rows pinned, hard edges, 0.1 kg/m², 20 iterations,
//              60 Hz): free-edge droop for k from 1e-4 to 10 N·m and without bending. Expected: droop
//              falls monotonically with k; near the free length (0.95 m) for small k; and in the linear
//              range (droop < 5% of L) δ·k constant within 10%.
//   drape      §3's drape (a 41 × 41 PlaneGeometry at 2.5 cm, 2e4 N/m edges, 0.1 kg/m², dropped onto a fixed
//              0.25 m sphere, 6 s): folds (nodes) on a ring of particles 0.45 m from the centre, and the
//              ring's drape coefficient, for k from 1e-5 to 1e-2 N·m and without. Expected: no more folds
//              and no smaller drape coefficient as k rises (the textile trend); no non-finite value, no
//              overflow.
//   settling   the sweep and drape runs' specific kinetic energy (J/kg) at their end. Bound: ≤ 1e-6
//              (scripts/cloth-strain-limit.ts's KE_SETTLED) for the clamped sheets at 8 s; the drape
//              reported, not bounded (cloth sliding on a sphere may creep).
//   cost       interleaved step time (src/avbd2d/gpu/timing.ts) of a triangulated hanging sheet (5 cm, top
//              row pinned, 2e4 N/m edges, 10 iterations) of 2.5k, 10k and 40k particles: edges only, edges
//              with cross springs (300 N/m, today's `bend`), and edges with bending (1e-3 N·m); GPU time
//              per step, dispatches of one step (src/avbd3d/dispatch-count.ts) and colours. Expected
//              (design §1.5, not a gate): bending within 1.5× of edges only at 10k and 40k, and the same
//              dispatch count as cross springs when the colour counts are equal.
//
// Revised after the first run (2026-12-04), bounds kept where they still apply; first-run numbers are in
// docs/FINDINGS.md:
//   - cantilever: the CPU reference at these parameters (its adaptive warm start, the oracle's
//     default) is pumped into swinging (tip droop between −0.2 and +0.45 m); the GPU at the
//     reference's parameters does exactly the same, and at its defaults (startAtRest) is stable. So the
//     strip runs on the GPU at its defaults, 100 iterations, 30 s, against the exact linear droop of the
//     same elements (a dense solve), with k ∈ {0.3, 1, 3} so every droop is small; bounds as above, the
//     2% now against the exact droop. (The first run's strip at 50/100 iterations and 10 s was still
//     creeping, too stiff by up to 10× at k = 10.)
//   - cantilever, second run: at height 1 m the strip stopped 3% to 42% short of the exact droop, settled
//     (no change 20→30 s) and independent of iterations, stretch and mass penalty; the same strip
//     (L 0.3, k 1) at heights 0, 1 and 100 m stopped at +1.8%, −14% and −100% of exact: per-step progress
//     fell below f32's resolution of the position (1.2e-7 m at 1 m). So the strip runs at height 0.
//   - third run: the sweep's sheet at height 0 too, after appendBends' colour-cap fix (the second run's
//     sweep at 1e-4 N·m went non-finite: docs/FINDINGS.md); the cost part after a solver built from a
//     reference with bending started at 32 colouring rounds.
//   - sweep and drape: at 20 iterations a sheet with k ≥ 1e-3 N·m creeps for seconds (stiff elements
//     slow Gauss–Seidel; the drape at 1e-3 stayed near flat at 6 s and drapes at 80 iterations), so both
//     run at 20 and 80 iterations, the sweep for 20 s with the exact linear droop beside it.
//
//   - 2026-12-04, STE-3701 (bending Worlds and solvers now default to compensated positions, lead decision):
//     `--height h` lifts the strip (along its up axis), the sweep's sheet and the drape (sphere and cloth) by
//     h; `--precision f32|compensated` passes positionPrecision (absent: the default, compensated with
//     bending). The strip's droop reads pos + lo when compensated. The cost part adds `bending f32` (the
//     same sheet with positionPrecision 'f32') beside `bending` (the default). `flag` and `field` (after the aero
//     work merged): tests-gpu/aero.gpu.test.ts's flag in gusty wind and tests-gpu/flag-field.gpu.test.ts's 16 flags at
//     9 m/s, lifted by h: finite, overflow, largest strain, the centroid downwind and its drop, from 2 s (gusts are
//     chaotic: compared by these statistics, not traces).
//
// Wall times are tracking numbers on the M4 Max only (nothing here is a claim for an M1 or a GTX 1080),
// taken while other agents may use the GPU: the script records any bench or GPU-test process it sees.
//
// Run: node --experimental-transform-types --no-warnings scripts/cloth-bending.ts [colours,cantilever,sweep,drape,cost,flag,field] [--height h] [--precision f32|compensated] [--json <file>]
import { execSync } from 'node:child_process';
import { writeFileSync } from 'node:fs';
import * as THREE from 'three/webgpu';
import { compare } from '../src/avbd2d/gpu/timing.ts';
import { dispatchCounter } from '../src/avbd3d/dispatch-count.ts';
import { B_INERTIAL_POS, B_POS, BODY_FLOATS } from '../src/avbd3d/gpu/layout.ts';
import { GpuSolver3D, type StepProfile } from '../src/avbd3d/gpu/solver.ts';
import { Particle } from '../src/avbd3d/ref/body.ts';
import { QuadraticBending } from '../src/avbd3d/ref/bending.ts';
import { DistanceConstraint } from '../src/avbd3d/ref/forces.ts';
import { Solver } from '../src/avbd3d/ref/solver.ts';
import { CLOTH as FIELD_CLOTH, COUNTS, fieldGeometry, fieldLayout, POLE, WIND, windVelocity, worldOptions } from '../examples/flag-field-scene.ts';
import type { Cloth } from '../src/lib/index.ts';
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
const heightAt = args.indexOf('--height');
const height = heightAt >= 0 ? Number(args.splice(heightAt, 2)[1]) : 0;
const precisionAt = args.indexOf('--precision');
const precision = precisionAt >= 0 ? (args.splice(precisionAt, 2)[1] as 'f32' | 'compensated') : undefined;
const precisionOption = precision ? { positionPrecision: precision } : {};
const parts = (args[0] ?? 'colours,cantilever,sweep,drape,cost').split(',');
const info = gpu.adapterInfo;
const adapter = [info?.vendor, info?.architecture, info?.description].filter(Boolean).join(' · ') || 'unknown';
console.log(`adapter: ${adapter}; height ${height} m; positionPrecision ${precision ?? 'default'}`);

/** Other GPU work on the machine (benches, GPU tests), as pgrep sees it. */
function otherGpuWork(): string[] {
  try {
    return execSync('pgrep -fl "bench3d|bench2d|gpu.test|dispatch-isolation|direct-primal-bench|cloth-stretch|cloth-strain|scaling"', { encoding: 'utf8' })
      .split('\n').filter((l) => l && !l.startsWith(`${process.pid} `) && /^\d+ \S*node /.test(l))
      // File names only: no machine paths in the records
      .map((l) => l.replace(/\S*\/(\S+)/g, '$1').slice(0, 160));
  } catch {
    return [];
  }
}
const seen = new Set<string>();
const note = () => otherGpuWork().forEach((l) => seen.add(l));

const KE_SETTLED = 1e-6;
const out: Record<string, unknown> = { script: 'scripts/cloth-bending.ts', started: new Date().toISOString(), adapter, height, positionPrecision: precision ?? 'default' };

/** Mean ½|v|² over a set's particles (equal masses: J/kg). */
function specificKE(v: Float32Array): number {
  let s = 0;
  for (let k = 0; k < v.length; k += 3) s += 0.5 * (v[k] ** 2 + v[k + 1] ** 2 + v[k + 2] ** 2);
  return s / (v.length / 3);
}
const finite = (a: Float32Array) => a.every(Number.isFinite);

// ---------------------------------------------------------------- colours (D3-3)

if (parts.includes('colours')) {
  const rows = [];
  for (const [name, geometry] of [['plane 100 × 100', new THREE.PlaneGeometry(1, 1, 99, 99)], ['icosphere 9.6k', new THREE.IcosahedronGeometry(1, 30)]] as const) {
    const run = async (option: object) => {
      const world = await World.create({ device: gpu, maxBodies: 4, maxParticles: 10_000, dt: 1 / 60, iterations: 10 });
      world.gravity = [0, 0, 0];
      const cloth = world.addCloth(geometry, { stretch: 2e4, ...option })!;
      for (let k = 0; k < 300; k++) {
        world.update(1 / 60);
        if (k % 10 === 9) await gpu.queue.onSubmittedWorkDone();
      }
      await world.read();
      const c = await world.solver.readCounters();
      const hinges = cloth.topology.hinges.length / 4;
      world.destroy();
      return { colors: c.colors, clashes: c.clashes, hinges, particles: cloth.topology.particleCount };
    };
    note();
    const stand = await run({ bend: 300 });
    const real = await run({ bending: 1e-3 });
    const ok = Math.abs(real.colors - stand.colors) <= 2 && real.clashes === 0 && stand.clashes === 0;
    rows.push({ graph: name, particles: real.particles, hinges: real.hinges, standIn: stand, real, ok });
    console.log(`colours ${name.padEnd(16)} ${real.particles} particles, ${real.hinges} hinges: stand-ins ${stand.colors} (clashes ${stand.clashes}), real records ${real.colors} (clashes ${real.clashes}) ${ok ? 'within ±2' : 'OUT OF BOUND'}`);
  }
  out.colours = rows;
}

// ---------------------------------------------------------------- cantilever (§8.3)

/** Hard distance elements on the triangle edges of an n × m grid (each quad split by its (i, j)–(i+1, j+1) diagonal) and bending k on every interior edge. */
function triangulate(ref: Solver, grid: Particle[][], k: number, stretch = Infinity, cross = 0): void {
  const tris: [Particle, Particle, Particle][] = [];
  for (let i = 0; i + 1 < grid.length; i++) {
    for (let j = 0; j + 1 < grid[i].length; j++) {
      tris.push([grid[i][j], grid[i + 1][j], grid[i + 1][j + 1]]);
      tris.push([grid[i][j], grid[i + 1][j + 1], grid[i][j + 1]]);
    }
  }
  const ids = new Map(ref.bodies.map((b, i) => [b, i]));
  const edges = new Map<string, { a: Particle; b: Particle; opposite: Particle[] }>();
  for (const t of tris) {
    for (let e = 0; e < 3; e++) {
      const [a, b, o] = [t[e], t[(e + 1) % 3], t[(e + 2) % 3]];
      const key = [ids.get(a)!, ids.get(b)!].sort((x, y) => x - y).join(',');
      const edge = edges.get(key) ?? { a, b, opposite: [] };
      edge.opposite.push(o);
      edges.set(key, edge);
    }
  }
  const dist = (a: Particle, b: Particle) => Math.hypot(a.positionLin[0] - b.positionLin[0], a.positionLin[1] - b.positionLin[1], a.positionLin[2] - b.positionLin[2]);
  for (const { a, b } of edges.values()) if (a.mass > 0 || b.mass > 0) new DistanceConstraint(ref, a, b, [0, 0, 0], [0, 0, 0], stretch, dist(a, b));
  if (cross > 0) for (const { opposite } of edges.values()) if (opposite.length === 2) new DistanceConstraint(ref, opposite[0], opposite[1], [0, 0, 0], [0, 0, 0], cross, dist(opposite[0], opposite[1]));
  if (k > 0) for (const { a, b, opposite } of edges.values()) if (opposite.length === 2 && (a.mass > 0 || b.mass > 0 || opposite[0].mass > 0 || opposite[1].mass > 0)) new QuadraticBending(ref, a, b, opposite[0], opposite[1], k);
}

const RHO = 0.1; // kg/m²
const S = 0.05;

/**
 * The strip: 2 particles wide at 5 cm, the first two columns pinned, free length `L` beyond the second,
 * at height 0 (f32 positions near 1 m stall short of equilibrium: see the header).
 */
function strip(L: number, k: number, iterations: number) {
  const ref = new Solver();
  ref.iterations = iterations;
  const n = Math.round(L / S) + 2;
  const grid: Particle[][] = [];
  for (let i = 0; i < n; i++) grid.push([0, 1].map((j) => new Particle(ref, i < 2 ? 0 : (RHO * S * S) / 2, S / 2, [i * S, j * S, height])));
  triangulate(ref, grid, k);
  return { ref, tips: grid[n - 1] };
}

/**
 * The exact static out-of-plane displacement of the discrete model, linearized about the flat start:
 * hard in-plane edges carry no first-order out-of-plane load, so H w = f with H = Σ k c K Kᵀ over the
 * free particles' displacements along gravity and f = m g (dense Cholesky, f64). Any converged
 * solution of these elements at small droop is this one.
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
  // Cholesky H = L Lᵀ in place (lower), then two substitutions
  for (let j = 0; j < n; j++) {
    let d = H[j * n + j];
    for (let k = 0; k < j; k++) d -= H[j * n + k] ** 2;
    if (!(d > 0)) throw new Error('linearDroop: H is not positive definite (a free particle without bending)');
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

if (parts.includes('cantilever')) {
  // The GPU solver at its defaults (startAtRest; the CPU reference's adaptive warm start pumps this
  // light, stiff strip, and the GPU at the reference's parameters does the same: docs/FINDINGS.md), 100
  // iterations, 30 s; against the exact linear droop of the same elements
  const rows: { L: number; k: number; exact: number; gpuEvery10s: number[]; gpu: number; gpuVsExact: number; settled20to30s: number }[] = [];
  for (const L of [0.3, 0.4, 0.5]) {
    for (const k of [0.3, 1, 3]) {
      const { ref, tips } = strip(L, k, 100);
      const bends = ref.forces.filter((f): f is QuadraticBending => f instanceof QuadraticBending);
      const w = linearDroop(ref.bodies.length, ref.bodies.map((b) => b.mass), Math.abs(ref.gravity), bends.map((e) => ({ ids: e.bodies.map((b) => ref.bodies.indexOf(b)), K: e.K, c: e.c, k })));
      const tipIds = tips.map((t) => ref.bodies.indexOf(t));
      const exact = (w[tipIds[0]] + w[tipIds[1]]) / 2;
      note();
      const g = new GpuSolver3D(gpu, ref, { spatialSort: false, ...precisionOption });
      const at: number[] = [];
      for (let s = 1; s <= 1800; s++) {
        g.step();
        if (s % 600 === 0) {
          const p = await g.readParticles();
          // pos, plus with compensated positions the part below its ulp (lo, in inertialPos between steps)
          const z = (i: number) => { const o = (g.gpuIndex(i) - g.particleBase) * BODY_FLOATS; return p[o + B_POS + 2] + (g.positionPrecision === 'compensated' ? p[o + B_INERTIAL_POS + 2] : 0); };
          at.push(height - (z(tipIds[0]) + z(tipIds[1])) / 2);
        }
      }
      g.destroy();
      const row = { L, k, exact, gpuEvery10s: at, gpu: at[2], gpuVsExact: at[2] / exact - 1, settled20to30s: at[2] / at[1] - 1 };
      rows.push(row);
      console.log(`cantilever L ${L} k ${String(k).padEnd(3)} exact ${(1e3 * exact).toFixed(3)} mm, GPU ${at.map((x) => (1e3 * x).toFixed(3)).join(' / ')} mm at 10/20/30 s (${(100 * row.gpuVsExact).toFixed(2)}% of exact; 20→30 s ${(100 * row.settled20to30s).toFixed(2)}%), δ/L ${(100 * at[2] / L).toFixed(2)}%`);
    }
  }
  const spread = (xs: number[]) => Math.max(...xs) / Math.min(...xs) - 1;
  const exactSpread = spread(rows.map((r) => (r.exact * r.k) / r.L ** 4));
  const gpuSpread = spread(rows.map((r) => (r.gpu * r.k) / r.L ** 4));
  const exactK = Math.max(...[0.3, 0.4, 0.5].map((L) => spread(rows.filter((r) => r.L === L).map((r) => r.exact * r.k))));
  const gpuK = Math.max(...[0.3, 0.4, 0.5].map((L) => spread(rows.filter((r) => r.L === L).map((r) => r.gpu * r.k))));
  const worst = Math.max(...rows.map((r) => Math.abs(r.gpuVsExact)));
  console.log(`cantilever δ·k/L⁴ spread over 3 L × 3 k: exact ${(100 * exactSpread).toFixed(2)}%, GPU ${(100 * gpuSpread).toFixed(2)}% (bound 5%: ${gpuSpread <= 0.05 ? 'held' : 'MISSED'}); δ·k at one L: exact ${(100 * exactK).toFixed(2)}%, GPU ${(100 * gpuK).toFixed(2)}%; GPU against exact worst ${(100 * worst).toFixed(2)}% (bound 2%: ${worst <= 0.02 ? 'held' : 'MISSED'})`);
  out.cantilever = { rows, exactSpread, gpuSpread, exactK, gpuK, worst };
}

// ---------------------------------------------------------------- sweep and settling (addCloth)

/** A horizontal sheet: PlaneGeometry lies in x–y; rotated so +y becomes -z (rows run along z), at height h. */
const horizontal = (h: number) => new THREE.Matrix4().makeTranslation(0, h, 0).multiply(new THREE.Matrix4().makeRotationX(-Math.PI / 2));

if (parts.includes('sweep')) {
  const rows: { iterations: number; k: number; droop: number; exact: number | null; droopEvery2s: number[]; keEvery2s: number[]; finite: boolean; overflow: number }[] = [];
  const n = 21;
  const L = (n - 2) * S;
  for (const iterations of [20, 80]) {
    for (const k of [0, 1e-4, 1e-3, 1e-2, 1e-1, 1, 3, 10]) {
      note();
      const world = await World.create({ device: gpu, maxBodies: 4, maxParticles: n * n, dt: 1 / 60, iterations, ...precisionOption });
      // Rows of the geometry: vertex iy * n + ix from y = +0.5 (iy 0); the first two rows pinned (a clamp)
      const pins = Array.from({ length: 2 * n }, (_, v) => v);
      const cloth = world.addCloth(new THREE.PlaneGeometry(1, 1, n - 1, n - 1), { matrix: horizontal(height), stretch: 'hard', density: RHO, pins, ...(k > 0 ? { bending: k } : {}) })!;
      const free = Array.from({ length: n }, (_, ix) => cloth.renderToParticle[(n - 1) * n + ix]);
      // The exact linear droop of the free edge (meaningful while it is small against L)
      let exact: number | null = null;
      if (k > 0) {
        const t = cloth.topology;
        const pos = t.positions;
        const at = (i: number) => [pos[3 * i], pos[3 * i + 1], pos[3 * i + 2]];
        const mass = Array.from(cloth.masses, (m, i) => (cloth.set.isPinned(i) ? 0 : m));
        const elements = [];
        for (let h = 0; h < t.hinges.length / 4; h++) {
          const ids = t.hinges.subarray(4 * h, 4 * h + 4);
          const { K, c } = QuadraticBending.weights(at(ids[0]), at(ids[1]), at(ids[2]), at(ids[3]));
          elements.push({ ids, K, c, k });
        }
        const w = linearDroop(t.particleCount, mass, Math.hypot(...world.gravity), elements);
        exact = free.reduce((a, i) => a + w[i], 0) / n;
      }
      const droops: number[] = [];
      const kes: number[] = [];
      for (let f = 1; f <= 1200; f++) {
        world.update(1 / 60);
        if (f % 120) continue;
        await world.read();
        const p = cloth.set.positions;
        droops.push(height - free.reduce((a, i) => a + p[3 * i + 1], 0) / n);
        kes.push(specificKE(cloth.set.velocities));
      }
      const ok = finite(cloth.set.positions);
      const counters = await world.solver.readCounters();
      world.destroy();
      const end = droops[droops.length - 1];
      rows.push({ iterations, k, droop: end, exact, droopEvery2s: droops, keEvery2s: kes, finite: ok, overflow: counters.overflow });
      console.log(`sweep it ${iterations} k ${String(k).padEnd(6)} droop ${end.toFixed(4)} m (2 s steps: ${droops.map((d) => d.toFixed(3)).join(' ')})${exact === null ? '' : `, exact linear ${exact.toFixed(4)} m (${exact < 0.05 * L ? `${(100 * (end / exact - 1)).toFixed(1)}% off` : 'not small'})`}, KE ${kes[kes.length - 1].toExponential(1)} J/kg ${kes[kes.length - 1] <= KE_SETTLED ? '(≤ 1e-6)' : '(above 1e-6)'}${ok ? '' : ' NON-FINITE'}${counters.overflow ? ` overflow ${counters.overflow}` : ''}`);
    }
  }
  const monotone = (it: number) => {
    const r = rows.filter((x) => x.iterations === it && x.k > 0);
    return r.every((x, i) => i === 0 || x.droop < r[i - 1].droop);
  };
  console.log(`sweep: free length ${L.toFixed(2)} m; droop falls with k at 20 iterations: ${monotone(20)}, at 80: ${monotone(80)}`);
  out.sweep = { freeLength: L, rows, monotone20: monotone(20), monotone80: monotone(80) };
}

// ---------------------------------------------------------------- drape (folds)

if (parts.includes('drape')) {
  const rows = [];
  const n = 41;
  for (const iterations of [20, 80]) {
    for (const k of [0, 1e-5, 1e-4, 1e-3, 1e-2]) {
      note();
      const world = await World.create({ device: gpu, maxBodies: 4, maxParticles: n * n, dt: 1 / 60, iterations, ...precisionOption });
      world.addSphere({ radius: 0.25, position: [0, 0.5 + height, 0], fixed: true, friction: 0.5 });
      const cloth = world.addCloth(new THREE.PlaneGeometry(1, 1, n - 1, n - 1), { matrix: horizontal(0.8 + height), stretch: 2e4, density: RHO, ...(k > 0 ? { bending: k } : {}) })!;
      const rest = cloth.set.positions;
      const ring: { i: number; angle: number }[] = [];
      for (let i = 0; i < rest.length / 3; i++) {
        const d = Math.hypot(rest[3 * i], rest[3 * i + 2]);
        if (Math.abs(d - 0.45) < 0.0125) ring.push({ i, angle: Math.atan2(rest[3 * i + 2], rest[3 * i]) });
      }
      ring.sort((a, b) => a.angle - b.angle);
      const lows: number[] = [];
      for (let f = 1; f <= 600; f++) {
        world.update(1 / 60);
        if (f % 120) continue;
        await world.read();
        const p = cloth.set.positions;
        let lo = Infinity;
        for (let i = 1; i < p.length; i += 3) lo = Math.min(lo, p[i] - height);
        lows.push(lo);
      }
      const p = cloth.set.positions;
      const ke = specificKE(cloth.set.velocities);
      const counters = await world.solver.readCounters();
      world.destroy();
      // Radial distance around the ring, smoothed over 5 neighbours (circular); nodes are its local maxima
      const r = ring.map(({ i }) => Math.hypot(p[3 * i], p[3 * i + 2]));
      const m = r.length;
      const smooth = r.map((_, j) => [-2, -1, 0, 1, 2].reduce((a, d) => a + r[(j + d + m) % m], 0) / 5);
      let nodes = 0;
      for (let j = 0; j < m; j++) if (smooth[j] > smooth[(j + m - 1) % m] && smooth[j] >= smooth[(j + 1) % m] && smooth[j] - Math.min(...smooth) > 0.005) nodes++;
      const mean = r.reduce((a, b) => a + b, 0) / m;
      const R = 0.25;
      const coefficient = (mean ** 2 - R ** 2) / (0.45 ** 2 - R ** 2);
      const ok = finite(p);
      rows.push({ iterations, k, nodes, ringMeanRadius: mean, coefficient, lowestEvery2s: lows, ke, finite: ok, overflow: counters.overflow, ringParticles: m });
      console.log(`drape it ${iterations} k ${String(k).padEnd(6)} nodes ${nodes}, drape coefficient ${coefficient.toFixed(3)}, lowest every 2 s ${lows.map((l) => l.toFixed(3)).join(' ')}, KE ${ke.toExponential(1)} J/kg${ok ? '' : ' NON-FINITE'}${counters.overflow ? ` overflow ${counters.overflow}` : ''}`);
    }
  }
  out.drape = { rows };
}

// ---------------------------------------------------------------- cost

/** A triangulated hanging sheet n × n at 5 cm, its top row pinned, 2e4 N/m edges (as the bench's), with cross springs or bending. */
function costSheet(n: number, variant: 'edges' | 'cross' | 'bending' | 'bending f32'): Solver {
  const ref = new Solver();
  ref.iterations = 10;
  const grid: Particle[][] = [];
  for (let i = 0; i < n; i++) {
    grid.push([]);
    for (let j = 0; j < n; j++) grid[i].push(new Particle(ref, j === 0 ? 0 : RHO * S * S, S / 2, [i * S, 0, 5 - j * S]));
  }
  triangulate(ref, grid, variant.startsWith('bending') ? 1e-3 : 0, 2e4, variant === 'cross' ? 300 : 0);
  return ref;
}

if (parts.includes('cost')) {
  const rows = [];
  const names = ['edges', 'cross', 'bending f32', 'bending'] as const;
  for (const [label, n] of [['2.5k', 50], ['10k', 100], ['40k', 200]] as const) {
    const before = otherGpuWork();
    const solvers = names.map((v) => {
      const ref = costSheet(n, v);
      return new GpuSolver3D(gpu, ref, { maxParticles: ref.bodies.length, ...(v === 'bending f32' ? { positionPrecision: 'f32' as const } : {}) });
    });
    try {
      for (let i = 0; i < 120; i++) {
        for (const s of solvers) s.step();
        if (i % 30 === 29) for (const s of solvers) s.adapt(await s.readCounters());
      }
      for (const s of solvers) await s.readCounters();
      let which = 0;
      const steps = names.map(() => 0);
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
      const joints = solvers.map((s) => s.jointCount);
      const row = { sheet: label, particles: n * n, iterations: 10, joints, wallMs, gpuMs, dispatches, colors: counters.map((c) => c.colors), clashes: counters.map((c) => c.clashes), overflow: counters.map((c) => c.overflow), otherGpuWork: { before, after } };
      rows.push(row);
      const contaminated = before.length || after.length ? ` [OTHER GPU WORK: ${before.length} before, ${after.length} after]` : '';
      console.log(`cost ${label.padEnd(5)} ${names.map((nm, k) => `${nm} ${wallMs[nm].toFixed(2)} ms (GPU ${gpuMs[nm]?.total.toFixed(2) ?? '—'}, solve ${gpuMs[nm]?.solve.toFixed(2) ?? '—'}) [${dispatches[nm].total} dispatches, ${counters[k].colors} colours, ${joints[k]} records]`).join(' | ')}${contaminated}`);
    } finally {
      for (const s of solvers) s.destroy();
    }
  }
  out.cost = rows;
}

// ---------------------------------------------------------------- flag, field (STE-3653 D3-5's aero flags, at --height)

/** Largest stretch-edge strain of a cloth (tests-gpu/aero.gpu.test.ts's measure). */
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
/** Mean over reads from 2 s, and the least, of a cloth's centroid along x (downwind) and its mean height under `top`. */
async function flagRun(world: World, cloth: Cloth, frames: number, top: number, hz: number) {
  let worst = 0;
  let least = Infinity;
  const along: number[] = [];
  const drop: number[] = [];
  let ok = true;
  for (let f = 1; f <= frames; f++) {
    world.update(1 / hz);
    if (f % Math.round(hz / 4)) continue;
    await world.read();
    const p = cloth.set.positions;
    ok &&= finite(p);
    worst = Math.max(worst, worstStrain(cloth));
    if (f >= 2 * hz) {
      let x = 0;
      let y = 0;
      for (let i = 0; i < p.length; i += 3) [x, y] = [x + p[i], y + p[i + 1]];
      along.push(x / (p.length / 3));
      drop.push(top - y / (p.length / 3));
      least = Math.min(least, x / (p.length / 3));
    }
  }
  const mean = (a: number[]) => a.reduce((t, v) => t + v, 0) / a.length;
  const counters = await world.solver.readCounters();
  return { finite: ok, overflow: counters.overflow, worstStrain: worst, centroidDownwindMean: mean(along), centroidDownwindLeast: least, meanDropFromHoistTop: mean(drop) };
}

if (parts.includes('flag')) {
  // tests-gpu/aero.gpu.test.ts's flag in gusty wind: 1.2 × 0.8 m, hoist top and bottom pinned, strainLimit 0.02, 120 Hz, 20 iterations, 10 s; lifted by `height`
  const world = await World.create({ device: gpu, maxBodies: 4, maxParticles: 512, dt: 1 / 120, iterations: 20, ...precisionOption });
  world.wind = { velocity: [12, 0, 1.5], gust: 0.4 };
  const cloth = world.addCloth(new THREE.PlaneGeometry(1.2, 0.8, 24, 16), { matrix: new THREE.Matrix4().makeTranslation(0.6, 1.6 + height, 0), density: 0.15, stretch: 2e4, bending: 1e-4, pins: [0, 16 * 25], aero: true, strainLimit: 0.02 })!;
  note();
  const r = { ...(await flagRun(world, cloth, 600, 2 + height, 60)), solverPrecision: world.solver.positionPrecision };
  world.destroy();
  console.log(`flag (1.2 × 0.8 m, 12 m/s gust 0.4) at +${height} m: finite ${r.finite}, overflow ${r.overflow}, largest strain ${(100 * r.worstStrain).toFixed(2)}%, centroid downwind ${r.centroidDownwindMean.toFixed(3)} m (least ${r.centroidDownwindLeast.toFixed(3)}), mean drop from the hoist's top ${r.meanDropFromHoistTop.toFixed(3)} m, solver ${r.solverPrecision ?? 'f32'}`);
  out.flag = r;
}

if (parts.includes('field')) {
  // tests-gpu/flag-field.gpu.test.ts's start: 16 flags at 9 m/s for 10 s (examples/flag-field-scene.ts), the geometry lifted by `height`
  const count = COUNTS.start;
  const world = await World.create({ device: gpu, ...worldOptions(count), ...precisionOption });
  const { geometry, pins } = fieldGeometry(fieldLayout(count));
  geometry.translate(0, height, 0);
  const cloth = world.addCloth(geometry, { ...FIELD_CLOTH, pins, aero: true })!;
  world.wind = { velocity: windVelocity(WIND.speed), gust: WIND.gust };
  note();
  // The centroid along x is the whole field's (its poles are centred on x = 0)
  const r = { ...(await flagRun(world, cloth, Math.round(10 / world.dt), POLE.height - POLE.below + height, 1 / world.dt)), solverPrecision: world.solver.positionPrecision };
  world.destroy();
  console.log(`field (${count} flags, ${WIND.speed} m/s gust ${WIND.gust}) at +${height} m: finite ${r.finite}, overflow ${r.overflow}, largest strain ${(100 * r.worstStrain).toFixed(2)}%, centroid x ${r.centroidDownwindMean.toFixed(3)} m (least ${r.centroidDownwindLeast.toFixed(3)}), mean drop from the hoists' top ${r.meanDropFromHoistTop.toFixed(3)} m, solver ${r.solverPrecision ?? 'f32'}`);
  out.field = r;
}

note();
out.otherGpuWork = [...seen];
console.log(seen.size ? `other GPU work seen during the run (${seen.size} processes): ${[...seen].join('; ')}` : 'no other GPU work seen');
if (jsonPath) {
  writeFileSync(jsonPath, `${JSON.stringify(out, null, 2)}\n`);
  console.log(`wrote ${jsonPath}`);
}
process.exit(0);
