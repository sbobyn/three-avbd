// What a 3D step costs whatever the scene holds (STE-3757): the dispatches, passes and clears one default step
// encodes, and how they and the step time change with body capacity, iterations, bodies and the readback cadence.
// Solver level (GpuSolver3D, `spatialSort: false`, as three-destruction makes it; no overflow guard, as theirs), dt
// 1/60, headless on Dawn. Scenes:
//   pile        2,000 boxes falling into a pile (src/avbd3d/bench-scenes.ts boxPile 10 × 10 × 20); pile500 and
//               pile8000 the same at 5 × 5 × 20 and 20 × 20 × 20
//   collapse    three-destruction's bench/collapse-building.json (1,909 bodies, 3,954 breakable ball joints; read in
//               place from `--collapse <path>` or COLLAPSE_BUILDING, never copied here), standing: no impulses
// Parts (each solver gets a lead-in of 60 steps, counters read and adapt() every 10, awaited). The solvers of a part
// are built together and timed interleaved (group): rounds of 10 steps of each in turn, so load drift falls on all alike.
//   capacity    bodyCapacity 2048, 4096, 16384, 65536 at 0 and 7 iterations (at 7, also a readback every step)
//   iterations  0, 1, 2, 4, 7, 14 at bodyCapacity 16384: one solver per scene (lead-in at 7), the count rotated every
//               10 steps on the same live state
//   bodies      pile500, pile, pile8000 at 7 iterations, bodyCapacity 16384
//   options     the collapse at 7 iterations: default, directPrimal, directPrimal + directDual (and a readback every step)
//   grid        7 iterations: the default broadphase levels against a fine level from the median moving radius, set
//               from outside the solver (fineFromMedian: a measurement, not a proposed implementation); the pair,
//               manifold and contact counts of both compared step by step, then timed
//   kernels     7 iterations, each dispatch timed in a pass of its own (./dispatch-timer.ts: an upper bound per kernel)
// Each solver prints: dispatches (indirect, empty), compute passes, clears and copies of one step
// (src/avbd3d/dispatch-count.ts) and the workgroups of the dispatches sized by body capacity; ms a step pipelined (the
// median of 30 batches of 10 steps, the GPU waited for every 10, and its ratio to the part's first solver); the GPU time
// of the four phases (profileNextStep, medians of 15 steps; timing splits the step into four passes); with readbacks, ms
// a step with each step waited for, with and without a readback (counters, bodies, joints) and adapt() after every
// step; the reads that showed an overflow bit (no guard: nothing is held, so held steps are 0 by construction); and the
// other work on the machine (GPU jobs, node test runners, load) before and after. Every loop awaits the GPU at least every
// 10 steps. M4 Max numbers under whatever else runs: compare within a part, and none of it is a claim about the M1.
//
//   node --experimental-transform-types --no-warnings scripts/step-fixed-cost.ts [parts] [--collapse <path>]
//   parts: capacity,iterations,bodies,options,grid,kernels (default all)
import { execSync } from 'node:child_process';
import { readFileSync } from 'node:fs';
import { loadavg } from 'node:os';
import { boxPile } from '../src/avbd3d/bench-scenes.ts';
import { dispatchCounter, type DispatchCount } from '../src/avbd3d/dispatch-count.ts';
import { LARGE_FACTOR } from '../src/avbd3d/gpu/radii.ts';
import { GpuSolver3D, type GpuSolverOptions, PHASES, type StepProfile } from '../src/avbd3d/gpu/solver.ts';
import { Solver } from '../src/avbd3d/ref/solver.ts';
import { toReference3D } from '../src/scene/reference3d.ts';
import { type SceneSpec3D, validateSceneSpec } from '../src/scene/spec.ts';
import { device, skip } from '../tests-gpu/device.ts';
import { dispatchTimer } from './dispatch-timer.ts';

if (!device) {
  console.log(`skipped: ${skip}`);
  process.exit(0);
}
const gpu: GPUDevice = device;
const args = process.argv.slice(2);
const at = args.indexOf('--collapse');
const collapsePath = at >= 0 ? args.splice(at, 2)[1] : process.env.COLLAPSE_BUILDING;
const parts = (args[0] ?? 'capacity,iterations,bodies,options,grid,kernels').split(',');
const info = gpu.adapterInfo;
console.log(`adapter: ${[info?.vendor, info?.architecture, info?.description].filter(Boolean).join(' · ') || 'unknown'}; timestamp-query ${gpu.features.has('timestamp-query')}`);

/**
 * Other work on the machine: node processes running GPU tests, benches or scripts (not this one), node test runners
 * (whose command lines need not name their files), and the one-minute load average.
 */
function otherGpuJobs(): string {
  const lines = execSync('ps -axo pid=,comm=,args=', { encoding: 'utf8' }).split('\n');
  const node = lines.filter((l) => {
    const [pid, comm] = l.trim().split(/\s+/);
    return Number(pid) !== process.pid && /(^|\/)node$/.test(comm ?? '');
  });
  const gpuJobs = node.filter((l) => /tests-gpu\/|bench3d|bench2d|_bench\.ts|scripts\/[a-z0-9_-]+\.ts/.test(l)).length;
  const runners = node.filter((l) => / --test(-| |$)/.test(l)).length;
  return `${gpuJobs} GPU jobs, ${runners} test runners, load ${loadavg()[0].toFixed(1)}`;
}

let collapseSpec: SceneSpec3D | null = null;
if (collapsePath) {
  const { destruction: _, ...rest } = JSON.parse(readFileSync(collapsePath, 'utf8'));
  collapseSpec = validateSceneSpec(rest) as SceneSpec3D;
}

function build(scene: string): Solver {
  if (scene === 'collapse') {
    if (!collapseSpec) throw new Error('the collapse scene needs --collapse <collapse-building.json> or COLLAPSE_BUILDING');
    return toReference3D(collapseSpec);
  }
  const s = new Solver();
  const n = scene === 'pile500' ? 5 : scene === 'pile8000' ? 20 : 10;
  boxPile(s, n, 20);
  return s;
}

interface Made { solver: GpuSolver3D; overflowReads: number }

/**
 * Measurement only (the `grid` part), from outside the solver: after its first step (uploadStatics has run), give the
 * broadphase's fine level the bodies up to LARGE_FACTOR × the median moving radius, instead of the largest radius not
 * among the 64 largest (src/avbd3d/gpu/radii.ts largestSmall), with uploadStatics' own formulas for the level's cell,
 * its radius bound and whether a dynamic body sits in the coarse level. The GPU reads all three from the params each
 * step (wgsl-collision.ts levelOf, cellAt, findFixedLarge); nothing recomputes them while no radius changes.
 */
function fineFromMedian(solver: GpuSolver3D): string {
  const s = solver as unknown as { bodies: { radius: number; dynamic: boolean }[]; bodyCount: number; cellSize: number; fineCellSize: number; fineRadius: number; maxSmallRadius: number; coarseDynamic: boolean };
  const bodies = s.bodies.slice(0, s.bodyCount);
  const moving = bodies.filter((b) => b.dynamic).map((b) => b.radius).sort((a, b) => a - b);
  const target = LARGE_FACTOR * moving[moving.length >> 1];
  let fine = 0;
  for (const b of bodies) if (b.radius <= target) fine = Math.max(fine, b.radius);
  let next = Infinity;
  for (const b of bodies) if (b.radius > fine) next = Math.min(next, b.radius);
  const was = `cells ${s.fineCellSize.toFixed(3)} / ${s.cellSize.toFixed(3)} m, fine radius ≤ ${s.fineRadius.toFixed(3)}`;
  if (!(fine > 0 && fine * 2 < s.cellSize / 2)) return `${was} (kept: no useful split)`;
  s.fineCellSize = Math.max(2 * fine * (1 + 1e-4), 1e-3);
  s.fineRadius = (fine + next) / 2;
  s.coarseDynamic = s.fineCellSize < s.cellSize && bodies.some((b) => b.dynamic && b.radius > s.fineRadius && b.radius <= s.maxSmallRadius);
  return `${was} → cells ${s.fineCellSize.toFixed(3)} / ${s.cellSize.toFixed(3)} m, fine radius ≤ ${s.fineRadius.toFixed(3)} (${bodies.filter((b) => b.radius <= s.fineRadius).length} bodies fine), coarse dynamic ${s.coarseDynamic}`;
}

async function make(scene: string, bodyCapacity: number, iterations: number, options: GpuSolverOptions = {}, fine = false): Promise<Made & { grid?: string }> {
  const ref = build(scene);
  const solver = new GpuSolver3D(gpu, ref, { bodyCapacity: Math.max(bodyCapacity, ref.bodies.length), spatialSort: false, ...options });
  Object.assign(solver.params, { dt: 1 / 60, iterations });
  const made: Made & { grid?: string } = { solver, overflowReads: 0 };
  for (let k = 1; k <= 60; k++) {
    solver.step();
    if (k === 1 && fine) made.grid = fineFromMedian(solver);
    if (k % 10 === 0) await readAndAdapt(made, false);
  }
  return made;
}

async function readAndAdapt(m: Made, everything: boolean): Promise<void> {
  const [counters] = await Promise.all([m.solver.readCounters(), everything ? m.solver.readBodies() : null, everything && m.solver.jointCount > 0 ? m.solver.readJoints() : null]);
  if (counters.overflow) m.overflowReads++;
  m.solver.adapt(counters);
}

async function count(m: Made): Promise<DispatchCount> {
  const counter = dispatchCounter(gpu);
  try {
    counter.arm();
    m.solver.step();
    return await counter.collect();
  } finally {
    counter.restore();
  }
}

const median = (a: number[]) => [...a].sort((x, y) => x - y)[a.length >> 1];
const f = (x: number, d = 3) => x.toFixed(d);
const shape = (d: DispatchCount) => `${d.dispatches} dispatches (${d.indirect} indirect, ${d.empty} empty), ${d.computePasses} passes, ${d.clears} clears, ${d.copies} copies, ${d.setBindGroup} setBindGroup`;
/** Workgroups of the dispatches sized by body capacity (the grid and colour-histogram scans, colour count and scatter). */
const sized = (d: DispatchCount) => {
  const w = (name: string) => d.records.filter((r) => r.pipeline === name).reduce((t, r) => t + r.workgroups, 0);
  return `workgroups: scans ${w('scanBlocks') + w('addBlocks')}, colorCount ${w('colorCount')}, colorScatter ${w('colorScatter')}`;
};
const stages = (d: DispatchCount) => Object.entries(d.byStage).filter(([, s]) => s.dispatches > 0).map(([k, s]) => `${k} ${s.dispatches}${s.empty ? `/${s.empty} empty` : ''}`).join(', ');

/** One batch of `n` steps, each waited for; with `read`, counters, bodies and joints read and adapt() run after every step. */
async function batch(m: Made, n: number, mode: 'pipelined' | 'waited' | 'read'): Promise<number> {
  await gpu.queue.onSubmittedWorkDone();
  const t0 = performance.now();
  for (let k = 1; k <= n; k++) {
    m.solver.step();
    if (mode === 'read') await readAndAdapt(m, true);
    else if (mode === 'waited' || k % 10 === 0) await gpu.queue.onSubmittedWorkDone();
  }
  await gpu.queue.onSubmittedWorkDone();
  return (performance.now() - t0) / n;
}

/**
 * The solvers of one comparison, timed interleaved so that load drift falls on all alike: `rounds` rounds, each a batch of
 * 10 steps of every solver in turn (the order rotated each round), the GPU waited for every 10; then one profiled step of
 * every solver a round for 15 rounds (profileNextStep: the step split into its four phases' passes); with `readbacks`,
 * rounds of 10 steps each waited for, with a readback and adapt() after every step against after none (the waited steps'
 * own readback, every 10th, as an engine reading every 10 steps would). Medians throughout.
 */
async function group(title: string, entries: { label: string; make: () => Promise<Made> }[], readbacks = false, rounds = 30): Promise<void> {
  console.log(`\n${title} (other work: ${otherGpuJobs()})`);
  const made: Made[] = [];
  try {
    for (const e of entries) made.push(await e.make());
    for (let i = 0; i < made.length; i++) {
      const m = made[i], d = await count(m), s = m.solver;
      console.log(`${entries[i].label}: ${s.bodyCount} bodies, ${s.jointCount} joints, colour cap ${s.colorCap}, storage ${s.pairCapacity} pairs / ${s.manifoldCapacity} manifolds / ${s.contactCapacity} contacts\n  ${shape(d)}; by stage: ${stages(d)}; ${sized(d)}`);
    }
    const pipe: number[][] = made.map(() => []);
    for (let r = 0; r < rounds; r++) {
      for (let j = 0; j < made.length; j++) {
        const i = (j + r) % made.length;
        pipe[i].push(await batch(made[i], 10, 'pipelined'));
      }
    }
    const prof: StepProfile[][] = made.map(() => []);
    if (gpu.features.has('timestamp-query')) {
      for (let r = 0; r < 15; r++) {
        for (let i = 0; i < made.length; i++) {
          const got = new Promise<StepProfile>((done) => made[i].solver.profileNextStep(done));
          made[i].solver.step();
          prof[i].push(await got);
        }
      }
    }
    const reads: { read: number[]; waited: number[] }[] = made.map(() => ({ read: [], waited: [] }));
    if (readbacks) {
      for (let r = 0; r < 10; r++) {
        for (let i = 0; i < made.length; i++) {
          for (const mode of r % 2 === 0 ? ['read', 'waited'] as const : ['waited', 'read'] as const) {
            reads[i][mode].push(await batch(made[i], 10, mode));
          }
        }
      }
    }
    const base = median(pipe[0]);
    for (let i = 0; i < made.length; i++) {
      const ms = median(pipe[i]);
      const p = prof[i].length ? `; GPU ${PHASES.map((x) => `${x} ${f(median(prof[i].map((q) => q[x])))}`).join(', ')}, total ${f(median(prof[i].map((q) => q.total)))}` : '';
      const rb = readbacks ? `; each step waited ${f(median(reads[i].waited))}, with a readback + adapt every step ${f(median(reads[i].read))} (+${f(median(reads[i].read) - median(reads[i].waited))})` : '';
      console.log(`  ${entries[i].label}: pipelined ${f(ms)} ms/step (${f(ms / base, 2)}×, range ${f(Math.min(...pipe[i]))}-${f(Math.max(...pipe[i]))})${p}${rb}; overflow at ${made[i].overflowReads} reads, 0 held (no guard)`);
    }
    console.log(`  (other work after: ${otherGpuJobs()})`);
  } finally {
    for (const m of made) m.solver.destroy();
  }
  await new Promise((r) => setTimeout(r, 0));
}

const scenes = collapseSpec ? ['pile', 'collapse'] : ['pile'];
if (!collapseSpec) console.log('no --collapse <path>: the pile only');

if (parts.includes('capacity')) {
  for (const scene of scenes) {
    for (const iterations of [0, 7]) {
      await group(`== capacity: ${scene}, ${iterations} iterations`, [2048, 4096, 16384, 65536].map((cap) => ({ label: `bodyCapacity ${cap}`, make: () => make(scene, cap, iterations) })), iterations === 7);
    }
  }
}

if (parts.includes('iterations')) {
  // One live solver per scene, its lead-in at 7 iterations, then the counts rotated batch by batch on the same state (as
  // three-destruction's demo measures them): a solver run at 0 iterations from the start lets the pile fall through the
  // ground, which is not the state the question is about
  const COUNTS = [0, 1, 2, 4, 7, 14];
  for (const scene of scenes) {
    console.log(`\n== iterations: ${scene}, bodyCapacity 16384, one solver, the count rotated every 10 steps (other work: ${otherGpuJobs()})`);
    const m = await make(scene, 16384, 7);
    try {
      const counts: string[] = [];
      for (const n of COUNTS) {
        m.solver.params.iterations = n;
        const d = await count(m);
        counts.push(`${n}: ${d.dispatches} (primal ${d.byStage.primal.dispatches}, dual ${d.byStage.dual.dispatches})`);
      }
      console.log(`  dispatches a step by iterations: ${counts.join('; ')}; colour cap ${m.solver.colorCap}`);
      const pipe: number[][] = COUNTS.map(() => []);
      const prof: StepProfile[][] = COUNTS.map(() => []);
      for (let r = 0; r < 30; r++) {
        for (let j = 0; j < COUNTS.length; j++) {
          const i = (j + r) % COUNTS.length;
          m.solver.params.iterations = COUNTS[i];
          pipe[i].push(await batch(m, 10, 'pipelined'));
          if (r % 2 === 0 && gpu.features.has('timestamp-query')) {
            const got = new Promise<StepProfile>((done) => m.solver.profileNextStep(done));
            m.solver.step();
            prof[i].push(await got);
          }
        }
      }
      const base = median(pipe[0]);
      COUNTS.forEach((n, i) => {
        const ms = median(pipe[i]);
        const p = prof[i].length ? `; GPU ${PHASES.map((x) => `${x} ${f(median(prof[i].map((q) => q[x])))}`).join(', ')}` : '';
        console.log(`  ${n} iterations: pipelined ${f(ms)} ms/step (${f(ms / base, 2)}× 0 iterations, range ${f(Math.min(...pipe[i]))}-${f(Math.max(...pipe[i]))})${p}`);
      });
      console.log(`  overflow at ${m.overflowReads} reads, 0 held (no guard); other work after: ${otherGpuJobs()}`);
    } finally {
      m.solver.destroy();
    }
  }
}

if (parts.includes('bodies')) {
  await group('== bodies: 500, 2,000, 8,000 boxes at 7 iterations, bodyCapacity 16384', ['pile500', 'pile', 'pile8000'].map((scene) => ({ label: scene, make: () => make(scene, 16384, 7) })));
}

if (parts.includes('options') && collapseSpec) {
  await group('== options a user can set today: the collapse at 7 iterations, bodyCapacity 16384', ([['default', {}], ['directPrimal', { directPrimal: true }], ['directPrimal + directDual', { directPrimal: true, directDual: true }]] as const).map(([label, options]) => ({ label, make: () => make('collapse', 16384, 7, options) })), true);
}

if (parts.includes('grid')) {
  for (const scene of scenes) {
    // The same pairs, manifolds and contacts are expected: step both from the same start and compare the counts
    const a = await make(scene, 16384, 7), b = await make(scene, 16384, 7, {}, true);
    console.log(`\n== grid: ${scene}, 7 iterations, bodyCapacity 16384: the default levels against a fine level from the median moving radius (measurement only)\n${b.grid}`);
    let same = 0, differ = 0;
    const shown: string[] = [];
    for (let k = 0; k < 30; k++) {
      a.solver.step();
      b.solver.step();
      const [ca, cb] = await Promise.all([a.solver.readCounters(), b.solver.readCounters()]);
      if (ca.pairs === cb.pairs && ca.manifolds === cb.manifolds && ca.contacts === cb.contacts) same++;
      else differ++;
      if (k % 10 === 9) shown.push(`step ${k + 61}: pairs ${ca.pairs} / ${cb.pairs}, manifolds ${ca.manifolds} / ${cb.manifolds}, contacts ${ca.contacts} / ${cb.contacts}`);
    }
    console.log(`  counts over 30 steps (default / median fine level): equal in ${same}, different in ${differ}; ${shown.join('; ')}`);
    a.solver.destroy();
    b.solver.destroy();
    await group(`== grid timing: ${scene}`, [{ label: 'default levels', make: () => make(scene, 16384, 7) }, { label: 'median fine level', make: () => make(scene, 16384, 7, {}, true) }]);
  }
}

if (parts.includes('kernels') && gpu.features.has('timestamp-query')) {
  for (const scene of scenes) {
    console.log(`\n== kernels: ${scene} at 7 iterations, bodyCapacity 16384, each dispatch in a timed pass of its own (an upper bound)`);
    const m = await make(scene, 16384, 7);
    const timer = dispatchTimer(gpu);
    try {
      const byKernel = new Map<string, { n: number; ms: number }>();
      for (let k = 0; k < 5; k++) {
        // Untimed steps between timed ones keep the clocks up (as the dispatch-isolation entry)
        for (let j = 0; j < 5; j++) m.solver.step();
        await gpu.queue.onSubmittedWorkDone();
        timer.arm();
        m.solver.step();
        for (const t of await timer.collect()) {
          const e = byKernel.get(t.pipeline) ?? { n: 0, ms: 0 };
          e.n += 1 / 5;
          e.ms += t.ms / 5;
          byKernel.set(t.pipeline, e);
        }
      }
      const rows = [...byKernel].sort((a, b) => b[1].ms - a[1].ms);
      const total = rows.reduce((t, [, e]) => t + e.ms, 0);
      console.log(`  sum ${f(total)} ms over ${f(rows.reduce((t, [, e]) => t + e.n, 0), 0)} dispatches a step`);
      for (const [name, e] of rows.slice(0, 14)) console.log(`  ${name.padEnd(22)} ${f(e.n, 0).padStart(4)} × → ${f(e.ms)} ms (${f((1000 * e.ms) / e.n, 1)} µs each)`);
    } finally {
      timer.restore();
      m.solver.destroy();
    }
  }
}
process.exit(0);
