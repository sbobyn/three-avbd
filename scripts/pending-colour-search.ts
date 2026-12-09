// STE-3768: a pending body that found no colour under the cap does not search again in the same step (the SEARCHED
// bit, src/core/wgsl-topology.ts round). Same colouring, word for word; what it costs and saves.
//
// "before" is the shipped topology module with the round put back to origin/main's at 615bfc6, compiled into the
// solver's topology pipelines (script only: `src/` holds one kernel). The script checks the text it rebuilds: the 2D
// module rebuilt that way must have the sha256 of origin/main's 2D module.
//
//   identical  before against after, `clashFallback: 'serial'`, 600 steps, five scenes (two with joints): the body
//              buffers every 100 steps; the whole colour buffer and the counters after every step to 60 and at every
//              100. Counts the steps that left a body pending (the case the change is about).
//   ring       Brick Ring (110k) and (28k), `clashFallback: 'parallel'`: runs a kernel interleaved, wall time a step;
//              then one profiled run a kernel (timestamp queries): colouring and GPU total on steps 11-30.
//   sweep      the benchmark cases, A before, B after, A' before, 'serial'; B/A counts where A'/A is within 1%.
//
// Predictions, committed before the first timed run (M4 Max, headless Dawn):
//   C1 identical: no word differs in any scene, in the bodies, the colour buffer or the counters. Brick Ring (110k)
//      leaves a body pending after at least 3 of its first 60 steps (steps 18-20), so the case is in the run.
//   C2 ring, Brick Ring (110k), profiled, steps 18-20: before, colouring 13.4-13.8 ms and GPU total 24.0-24.4 ms
//      (as measured 2026-12-06); after, colouring 1.8-2.6 ms and GPU total 12.3-13.4 ms. On every other step from 11
//      to 30 the two kernels' colouring agrees within 0.15 ms.
//   C3 ring, Brick Ring (110k), wall: the worst step of 11-600 falls from 26.5-28.6 ms (step 20) to 14-18 ms; steps
//      over 2x the median from 3 to 0; steps over 1.5x from 4-6 to 0-3. The medians agree within 1% where each
//      kernel's own runs do (they did not on 2026-12-06: 2.1% and 5.2%).
//   C4 ring, Brick Ring (28k): the worst step of 11-30 is 4.5-5.8 ms after (5.4-5.8 before): nothing to gain there
//      unless its ball is also left on the last colour, and nothing lost.
//   C5 sweep: B/A is 0.99-1.01 in every case whose A'/A is within 1%, and no word differs between A and B where none
//      differs between A and A' (Settled pile 32k differed on one kernel on 2026-12-06).
//
// First `identical` run (2026-12-06, 17:06-17:09, before the timed parts): bodies, colour buffer and counters differed
// in Brick Ring (110k) (10,322,643 body words) and (28k) (3,065,799), none in the other three scenes. Not the kernel:
// a run of either Brick Ring reading everything back after every step (so each sim's readback, and with it its
// adaptation, landed on the same step) read no word apart over 600 steps, before against after, before against
// before and after against after. The harness let each sim adapt whenever its readback landed; `identical` now
// adapts both on fixed steps and runs before against before too. C1 is judged on that run. The timed run that
// followed (17:16) was stopped after one run and counts for nothing.
//
// `identical` with both sims adapting on fixed steps (2026-12-08): C1 held. Before against after and before against
// before, every scene: 0 body words over 6 checkpoints, 0 colour-buffer and 0 counter words over 66 steps. Steps of
// those left with a body pending: Brick Ring (110k) 7 (most 41), (28k) 1 (12), Jointed Drop (34k) 1 (37).
//
// Timed run (2026-12-08, 11:49-11:54, under the lock; load averages 20-121 from other workers' CPU jobs all through,
// and 13-23 other node GPU-test processes on Brick Ring (110k)'s before runs 2-4 and after runs 2-4: those six runs
// do not count. The profiled phases are GPU timestamp queries, which the load moved little.)
//   C2 MISSED (2026-12-08) on every bound, by little: steps 18-20 before, colouring 13.43-13.89 ms (predicted
//      13.4-13.8) and GPU total 24.51-24.84 (24.0-24.4); after, colouring 1.70-2.36 (1.8-2.6) and total
//      12.65-13.57 (12.3-13.4); other steps of 11-30 apart by at most 0.26 ms (0.15). What it was for held: the
//      colouring on the pending steps falls by 11.3-12.0 ms and the step's GPU total by 11.0-12.0 ms.
//   C3, the runs that count (before 1, 5, 6; after 1, 5, 6): worst step of 11-600 26.77-28.03 ms (step 20) before,
//      14.85-17.83 after (held); over 2x 3 before, 0 after (held); over 1.5x 4-8 before, 2-4 after (MISSED
//      (2026-12-08): predicted 0-3). Medians 9.07-9.47 before (spread 4.4%) and 9.35-9.49 after (1.5%): not within
//      1%, so no ratio counts (MISSED on that).
//   C4 MISSED (2026-12-08): worst of 11-30 6.79-7.84 ms before and 7.04-7.64 after, both over the predicted bounds
//      (step 14 in 11 of 12 runs, under load). Neither kernel left a body pending on steps 11-30 of the profiled runs
//      and the two kernels' colouring there is within 0.20 ms: the change has nothing to do on Brick Ring (28k).
//   C5: no words differ A against B where none differ A against A' (held; Settled pile 32k differs on one kernel
//      again, 924,071 words A against A'). B/A within 0.99-1.01 in 9 of the 11 cases that count; MISSED (2026-12-08)
//      in Brick gables 6.7k (1.015) and Hanging sheet 2.5k (1.021), at load averages 13-27.
//
// Rerun of the sweep for those two and the four whose A'/A did not count (Chain mail 1.6k, Hanging sheet 10k and
// 40k, Draped sheet 10k), `SWEEP_ONLY`, prediction committed before it runs:
//   C6 every case whose A'/A is within 1% reads B/A 0.99-1.01, Brick gables 6.7k and Hanging sheet 2.5k among them:
//      the change adds one AND to a round a body and has nothing else to do where nothing is pending.
//
// C6 not run yet (2026-12-08): the GPU was not free from 12:13 to 14:09 (others' timed scripts held it).
//
// Added 2026-12-08 after #421 merged, before the rerun: `phases`, the same three solvers a case (`SWEEP_ONLY`), each
// step profiled (timestamp queries), 5 rounds of 20 steps a solver interleaved; the median of each phase. Prediction:
//   C7 in Brick gables 6.7k and Hanging sheet 2.5k, B's median of every phase is within 2% or 0.02 ms (the larger)
//      of A's, and B/A of the GPU total within 0.99-1.01: no phase got slower. Neither case leaves a body pending
//      after its lead-in, so the round has nothing more to do than one AND a body a round.
//
// Quiet rerun (2026-12-08, 18:47, under the lock after a 2-hour queue; load averages 15-17 from other workers' CPU
// tests, one of which started during the run; Brick gables 6.7k and Hanging sheet 2.5k only):
//   C6 held for Hanging sheet 2.5k: B/A 1.004, A'/A 1.008 (it read 1.021 on the first run). Brick gables 6.7k:
//      A'/A 0.964, so its B/A (1.013) does not count, again.
//   C7 MISSED (2026-12-08) as framed: the timestamp queries tick in 0.066 ms, coarser than the 0.02 ms bound. Colouring,
//      the phase the change touches, read the same median for A, B and A' in both cases (0.131 ms). Brick gables 6.7k:
//      total 0.983 A, 0.983 B, 1.049 A'; solve 0.393 A, 0.459 B, 0.459 A' (one tick, A against A' too). Hanging sheet
//      2.5k: total 2.949 A, 3.015 B (1.022), 2.687 A' (0.911); solve 2.228, 2.163, 2.032. The two before-solvers
//      differ as much as before and after: no phase got slower that this can see.
//
//   SWEEP_ONLY='name,name' node --experimental-transform-types --no-warnings scripts/pending-colour-search.ts [parts] [runs]

import { createHash } from 'node:crypto';
import { execSync } from 'node:child_process';
import { topologyWGSL } from '../src/avbd2d/gpu/wgsl-topology.ts';
import { BENCH_CASES } from '../src/avbd3d/bench-cases.ts';
import { DEFORMABLE_CASES } from '../src/avbd3d/bench-deformables.ts';
import { createGpuSim3D } from '../src/avbd3d/gpu/sim.ts';
import { type ClashFallback, GpuSolver3D, gpuParams3D, REF_UP } from '../src/avbd3d/gpu/solver.ts';
import { Solver } from '../src/avbd3d/ref/solver.ts';
import { allScenes3D } from '../src/avbd3d/sim.ts';
import { C_CLASHES, COUNTER_WORDS, type StepProfile } from '../src/core/gpu-layout.ts';
import { backendParams3D } from '../src/ui/viewer-ui.ts';
import { device, skip } from '../tests-gpu/device.ts';

if (skip || !device) {
  console.log(`skipped: ${skip}`);
  process.exit(0);
}
const gpu = device;
const PARTS = (process.argv[2] || 'identical,ring,sweep').split(',');
const RUNS = Number(process.argv[3] || 3);
const STEPS = 600;

/** What the change added to the round, and what origin/main had in its place at 615bfc6. */
const CHANGES: [string, string][] = [
  [`//
// A body that beat them and found no colour under the cap is SEARCHED: later rounds of the step
// copy it through. Searching again gave the same answer every round (a body touching hundreds
// of others walked its list twice a round for it: Brick Ring's ball, 12 ms a step,
// docs/FINDINGS.md 2026-12-06): the neighbours it beats stay pending while it does, and a
// settled body keeps its colour through the rounds, so nothing it reads changes. The bit lives
// in the body's colouring state word, beside PENDING; colorCompact and colorMark write the word
// afresh each step and colorCount stores the colour and PENDING alone, so it never leaves the
// rounds.
const SEARCHED = 512u;

fn round(`, 'fn round('],
  ['if ((s & (PENDING | SEARCHED)) != PENDING) { atomicStore(&color[dst + b], s); return; }', 'if ((s & PENDING) == 0u) { atomicStore(&color[dst + b], s); return; }'],
  ['(params.colorCap - 1u) | PENDING | SEARCHED, free >= params.colorCap', '(params.colorCap - 1u) | PENDING, free >= params.colorCap'],
];
const MAIN_2D_SHA256 = '771c2ba3774954a74aa1dac8e592589f614f77b226d4e2c063c7bf7bc8e9f467';
/** A topology module with the round put back to origin/main's. */
function before(code: string): string {
  let s = code;
  for (const [now, was] of CHANGES) {
    if (s.split(now).length !== 2) throw new Error('the topology module no longer holds the round as this script expects');
    s = s.replace(now, () => was);
  }
  return s;
}
const sha = (text: string) => createHash('sha256').update(text).digest('hex');
if (sha(before(topologyWGSL)) !== MAIN_2D_SHA256) throw new Error(`the rebuilt "before" 2D module is not origin/main's: sha256 ${sha(before(topologyWGSL))}`);

type Kernel = 'before' | 'after';
type Inner = {
  topologyBase: string; topology: { recompile(code: string): void }; topologyCode(bending: boolean, aero: boolean, tet: boolean): string;
  bending: boolean; aero: boolean; tet: boolean; bodyCount: number; blockSlots: number;
  read(b: GPUBuffer, size: number, offset?: number): Promise<ArrayBuffer>; storage: { counterBuffer: GPUBuffer; adjBuffer: GPUBuffer; colorBuffer: GPUBuffer; timing: unknown };
  profileNextStep(cb: (p: StepProfile) => void): void;
};
/** Put a solver on the kernel before: its topology text, and the pipelines compiled from it (a later variant compiles from it too). */
function useKernel(solver: GpuSolver3D, kernel: Kernel): void {
  if (kernel === 'after') return;
  const s = solver as unknown as Inner;
  s.topologyBase = before(s.topologyBase);
  s.topology.recompile(s.topologyCode(s.bending, s.aero, s.tet));
}

const load = () => { try { return execSync('uptime').toString().trim().replace(/.*load/, 'load'); } catch { return 'load averages unavailable'; } };
const gpuJobs = () => { try { return Number(execSync("pgrep -f 'node.*(--test|bench|scripts/|tools/)' | wc -l").toString().trim()) - 1; } catch { return NaN; } };
const f2 = (x: number) => x.toFixed(2);
const f3 = (x: number) => x.toFixed(3);
const median = (v: number[]) => (v.length ? [...v].sort((a, b) => a - b)[v.length >> 1] : NaN);
const range = (v: number[], f: (x: number) => string = String) => (v.length === 0 ? '-' : Math.min(...v) === Math.max(...v) ? f(v[0]) : `${f(Math.min(...v))}-${f(Math.max(...v))}`);
/** Words differing between two buffers. */
function differing(a: ArrayBufferView, b: ArrayBufferView): number {
  const x = new Uint32Array(a.buffer, a.byteOffset, a.byteLength >> 2), y = new Uint32Array(b.buffer, b.byteOffset, b.byteLength >> 2);
  let n = x.length === y.length ? 0 : Math.abs(x.length - y.length);
  for (let i = 0; i < Math.min(x.length, y.length); i++) if (x[i] !== y[i]) n++;
  return n;
}

function makeSim(name: string, kernel: Kernel, clashFallback: ClashFallback) {
  const scene = allScenes3D.find((s) => s.name === name);
  if (!scene) throw new Error(`no playground scene named ${name}`);
  const own = typeof scene.params === 'function' ? scene.params(scene.options ?? {}) : scene.params;
  const params = { ...gpuParams3D(), up: REF_UP, ...backendParams3D('gpu'), ...(own ?? {}) };
  const sim = createGpuSim3D(gpu, name, params, undefined, undefined, undefined, { clashFallback });
  useKernel(sim.solver, kernel);
  return { sim, s: sim.solver as unknown as Inner, params };
}

/**
 * A sim that adapts its colour cap and rounds on fixed steps. The sim adapts from a readback that lands whenever the
 * GPU returns it (sim.ts refresh), so two sims of one scene can adapt on different steps and part ways: the first
 * `identical` run (2026-12-06, 17:06) read 10,322,643 body words apart in Brick Ring (110k) that way, and a run
 * reading everything back every step none. Here the sim's own readback is off and both sims adapt, awaited, every
 * 10 steps (the sim's cadence).
 */
async function fixedSim(name: string, kernel: Kernel) {
  const x = makeSim(name, kernel, 'serial');
  x.sim.readbackEvery = Number.MAX_SAFE_INTEGER;
  // The constructor's readback: let it land (and adapt) before the first step
  await x.sim.sync();
  return x;
}

async function identical(): Promise<void> {
  console.log(`\n## identical: before against after (and, as a control, before against before), clashFallback 'serial', ${STEPS} steps, adapting every 10 steps (${load()}, other GPU jobs ${gpuJobs()})`);
  for (const name of ['Brick Ring (110k)', 'Brick Ring (28k)', 'Ragdolls on Cloth (24k)', 'Jointed Drop (34k)', 'Chain Mail (1.6k)']) {
    for (const pair of [['before', 'after'], ['before', 'before']] as [Kernel, Kernel][]) await identicalPair(name, pair);
  }
}

async function identicalPair(name: string, [ka, kb]: [Kernel, Kernel]): Promise<void> {
  {
    const a = await fixedSim(name, ka), b = await fixedSim(name, kb);
    let bodies = 0, colours = 0, counters = 0, bodyChecks = 0, colourChecks = 0, pendingSteps = 0, mostPending = 0;
    for (let n = 1; n <= STEPS; n++) {
      for (const x of [a, b]) { Object.assign(x.sim.params, x.params); x.sim.step(); }
      await gpu.queue.onSubmittedWorkDone();
      if (n % 10 === 0) for (const x of [a, b]) x.sim.solver.adapt(await x.sim.solver.readCounters());
      if (n <= 60 || n % 100 === 0) {
        const [ca, cb] = [new Uint32Array(await a.s.read(a.s.storage.counterBuffer, COUNTER_WORDS * 4)), new Uint32Array(await b.s.read(b.s.storage.counterBuffer, COUNTER_WORDS * 4))];
        counters += differing(ca, cb);
        colours += differing(new Uint32Array(await a.s.read(a.s.storage.colorBuffer, a.s.storage.colorBuffer.size)), new Uint32Array(await b.s.read(b.s.storage.colorBuffer, b.s.storage.colorBuffer.size)));
        colourChecks++;
        if (cb[C_CLASHES] > 0) pendingSteps++;
        mostPending = Math.max(mostPending, cb[C_CLASHES]);
      }
      if (n % 100 === 0) {
        bodies += differing(await a.sim.solver.readBodies(), await b.sim.solver.readBodies());
        bodyChecks++;
      }
    }
    console.log(`${name}, ${ka} against ${kb}: ${b.s.bodyCount} body slots; words differing: bodies ${bodies} over ${bodyChecks} checkpoints, colour buffer ${colours} and counters ${counters} over ${colourChecks} steps; steps of those that left a body pending ${pendingSteps} (most pending ${mostPending})`);
    a.sim.destroy();
    b.sim.destroy();
  }
}

interface Run { kernel: Kernel; ms: number[]; pending: number[]; med: number; load: string; jobs: number; profiles: (StepProfile | undefined)[] }
async function ringRun(name: string, kernel: Kernel, profiled: boolean): Promise<Run> {
  const at = load(), jobs = gpuJobs();
  const { sim, s, params } = makeSim(name, kernel, 'parallel');
  const ms: number[] = [], pending: number[] = [], profiles: (StepProfile | undefined)[] = [];
  for (let n = 1; n <= (profiled ? 30 : STEPS); n++) {
    let landed: Promise<StepProfile | undefined> = Promise.resolve(undefined);
    let restore = () => {};
    if (profiled && s.storage.timing) {
      const own = s.profileNextStep;
      let simCallback: ((p: StepProfile) => void) | null = null;
      landed = new Promise((resolve) => {
        s.profileNextStep.call(s, (p) => { simCallback?.(p); resolve(p); });
        // The sim asks for its own profile every 30 steps: it would replace this one
        (s as { profileNextStep: Inner['profileNextStep'] }).profileNextStep = (cb) => { simCallback = cb; };
        setTimeout(() => resolve(undefined), 5000);
      });
      restore = () => { (s as { profileNextStep: Inner['profileNextStep'] }).profileNextStep = own; };
    }
    await gpu.queue.onSubmittedWorkDone();
    const t = performance.now();
    Object.assign(sim.params, params);
    sim.step();
    await gpu.queue.onSubmittedWorkDone();
    ms.push(performance.now() - t);
    restore();
    pending.push(new Uint32Array(await s.read(s.storage.counterBuffer, COUNTER_WORDS * 4))[C_CLASHES]);
    profiles.push(await landed);
  }
  sim.destroy();
  return { kernel, ms, pending, med: median(ms.slice(10)), load: at, jobs, profiles };
}
const win = (r: Run, a: number, z: number) => r.ms.slice(a - 1, z);
const over = (r: Run, k: number, a = 11, z = STEPS) => win(r, a, z).filter((x) => x > k * r.med).length;

async function ring(): Promise<void> {
  for (const name of ['Brick Ring (110k)', 'Brick Ring (28k)']) {
    console.log(`\n## ring: ${name}, clashFallback 'parallel', ${2 * RUNS} runs a kernel, interleaved, ${STEPS} steps`);
    const runs: Run[] = [];
    for (let k = 0; k < 2 * RUNS; k++) {
      for (const kernel of ['before', 'after'] as Kernel[]) {
        const r = await ringRun(name, kernel, false);
        runs.push(r);
        const worst = Math.max(...win(r, 11, STEPS));
        console.log(`${kernel} run ${k + 1} (${r.load}, other GPU jobs ${r.jobs}): median ${f2(r.med)} ms; steps 11-${STEPS} over 1.5× ${over(r, 1.5)}, 2× ${over(r, 2)}; worst step ${11 + win(r, 11, STEPS).indexOf(worst)} ${f2(worst)} ms; worst of 11-30 ${f2(Math.max(...win(r, 11, 30)))} ms; steps 18-20 ${win(r, 18, 20).map(f2).join(' ')} ms; pending steps after step 10: ${r.pending.slice(10).filter((x) => x > 0).length}`);
      }
    }
    console.log(`\n### ${name}: summary (${2 * RUNS} runs a kernel)`);
    for (const kernel of ['before', 'after'] as Kernel[]) {
      const rs = runs.filter((r) => r.kernel === kernel);
      console.log(`${kernel}: median ${range(rs.map((r) => r.med), f2)} ms (middle ${f2(median(rs.map((r) => r.med)))}; spread ${(100 * (Math.max(...rs.map((r) => r.med)) / Math.min(...rs.map((r) => r.med)) - 1)).toFixed(1)}%); over 1.5× ${range(rs.map((r) => over(r, 1.5)))}, 2× ${range(rs.map((r) => over(r, 2)))}; worst step ${range(rs.map((r) => Math.max(...win(r, 11, STEPS))), f2)} ms; worst of 11-30 ${range(rs.map((r) => Math.max(...win(r, 11, 30))), f2)} ms; steps 18-20 ${range(rs.flatMap((r) => win(r, 18, 20)), f2)} ms`);
    }
    const mid = (k: Kernel) => median(runs.filter((r) => r.kernel === k).map((r) => r.med));
    console.log(`after / before, middle runs' medians: ${f3(mid('after') / mid('before'))}`);
    console.log(`\n### ${name}: profiled, 2 runs a kernel, steps 11-30 (GPU ms from timestamp queries: colouring, total; pending after the step)`);
    const prof: Run[] = [];
    for (let k = 0; k < 2; k++) for (const kernel of ['before', 'after'] as Kernel[]) prof.push(await ringRun(name, kernel, true));
    console.log('step | before colouring | before total | before pending | after colouring | after total | after pending');
    const of = (kernel: Kernel, n: number, f: (p: StepProfile) => number) => prof.filter((r) => r.kernel === kernel).map((r) => r.profiles[n - 1]).filter((p): p is StepProfile => !!p).map(f);
    for (let n = 11; n <= 30; n++) {
      const cell = (kernel: Kernel) => `${range(of(kernel, n, (p) => p.coloring), f2)} | ${range(of(kernel, n, (p) => p.total), f2)} | ${range(prof.filter((r) => r.kernel === kernel).map((r) => r.pending[n - 1]))}`;
      console.log(`${n} | ${cell('before')} | ${cell('after')}`);
    }
    const apart = Array.from({ length: 20 }, (_, i) => i + 11).filter((n) => n < 18 || n > 20).map((n) => Math.abs(median(of('after', n, (p) => p.coloring)) - median(of('before', n, (p) => p.coloring))));
    console.log(`colouring, the kernels apart on the steps other than 18-20: at most ${f2(Math.max(...apart))} ms (${prof.map((r) => `${r.kernel}: ${r.load}`).join('; ')})`);
  }
}

async function sweep(): Promise<void> {
  const ROUNDS = 5, BATCHES = 3, PER = 20;
  console.log(`\n## sweep: A before, B after, A' before; clashFallback 'serial'; ${ROUNDS} rounds of ${BATCHES} batches of ${PER} steps a solver after the case's lead-in`);
  console.log("| case | bodies | A ms/step | B ms/step | B/A | A'/A | counts | words differing A/B, A/A' | load |");
  console.log('|---|---|---|---|---|---|---|---|---|');
  const only = process.env.SWEEP_ONLY?.split(',').map((x) => x.trim());
  for (const c of [...BENCH_CASES, ...DEFORMABLE_CASES]) {
    if (c.tier === 'large' || (only && !only.includes(c.name))) continue;
    const solvers = (['before', 'after', 'before'] as Kernel[]).map((kernel) => {
      const ref = new Solver();
      c.build(ref);
      ref.iterations = c.iterations;
      const particles = ref.bodies.filter((b) => b.particle).length;
      const solver = new GpuSolver3D(gpu, ref, { clashFallback: 'serial', ...(particles ? { maxParticles: particles } : { bodyCapacity: ref.bodies.length + 16 }) });
      useKernel(solver, kernel);
      return solver;
    });
    try {
      // Lockstep through the lead-in, each solver adapting from its own counters as measureCase does
      for (let i = 0; i < c.lead; i++) {
        for (const s of solvers) s.step();
        if (i % 30 === 29) for (const s of solvers) s.adapt(await s.readCounters());
      }
      await gpu.queue.onSubmittedWorkDone();
      const samples: number[][] = solvers.map(() => []);
      for (let r = 0; r < ROUNDS; r++) {
        for (const [k, s] of solvers.entries()) {
          for (let b = 0; b < BATCHES; b++) {
            await gpu.queue.onSubmittedWorkDone();
            const t = performance.now();
            for (let i = 0; i < PER; i++) s.step();
            await gpu.queue.onSubmittedWorkDone();
            samples[k].push((performance.now() - t) / PER);
          }
        }
      }
      const [a, b, a2] = samples.map(median);
      const [p, q, p2] = [await solvers[0].readBodies(), await solvers[1].readBodies(), await solvers[2].readBodies()];
      const aa = a2 / a;
      console.log(`| ${c.name} | ${solvers[0].bodyCount} | ${f3(a)} | ${f3(b)} | ${f3(b / a)} | ${f3(aa)} | ${Math.abs(aa - 1) <= 0.01 ? 'yes' : 'no'} | ${differing(p, q)}, ${differing(p, p2)} | ${load().replace('load averages: ', '')} |`);
    } finally {
      for (const s of solvers) s.destroy();
    }
  }
}

async function phases(): Promise<void> {
  const ROUNDS = 5, PER = 20;
  const only = process.env.SWEEP_ONLY?.split(',').map((x) => x.trim());
  console.log(`\n## phases: A before, B after, A' before; clashFallback 'serial'; ${ROUNDS} rounds of ${PER} profiled steps a solver after the case's lead-in; GPU ms, median of each phase`);
  console.log("| case | solver | collision | adjacency | coloring | solve | total | pending steps | load |");
  console.log('|---|---|---|---|---|---|---|---|---|');
  for (const c of [...BENCH_CASES, ...DEFORMABLE_CASES]) {
    if (c.tier === 'large' || (only && !only.includes(c.name))) continue;
    const solvers = (['before', 'after', 'before'] as Kernel[]).map((kernel) => {
      const ref = new Solver();
      c.build(ref);
      ref.iterations = c.iterations;
      const particles = ref.bodies.filter((b) => b.particle).length;
      const solver = new GpuSolver3D(gpu, ref, { clashFallback: 'serial', ...(particles ? { maxParticles: particles } : { bodyCapacity: ref.bodies.length + 16 }) });
      useKernel(solver, kernel);
      return solver;
    });
    try {
      if (!(solvers[0] as unknown as Inner).storage.timing) throw new Error('no timestamp queries on this device');
      for (let i = 0; i < c.lead; i++) {
        for (const s of solvers) s.step();
        if (i % 30 === 29) for (const s of solvers) s.adapt(await s.readCounters());
      }
      await gpu.queue.onSubmittedWorkDone();
      const got: StepProfile[][] = solvers.map(() => []), pending = solvers.map(() => 0);
      for (let r = 0; r < ROUNDS; r++) {
        for (const [k, s] of solvers.entries()) {
          for (let i = 0; i < PER; i++) {
            const landed = new Promise<StepProfile | undefined>((resolve) => { s.profileNextStep(resolve); setTimeout(() => resolve(undefined), 5000); });
            s.step();
            const p = await landed;
            if (p) got[k].push(p);
            if (new Uint32Array(await (s as unknown as Inner).read((s as unknown as Inner).storage.counterBuffer, COUNTER_WORDS * 4))[C_CLASHES] > 0) pending[k]++;
          }
        }
      }
      const at = load().replace('load averages: ', '');
      for (const [k, label] of ['A', 'B', "A'"].entries()) {
        const med = (f: (p: StepProfile) => number) => f3(median(got[k].map(f)));
        console.log(`| ${c.name} | ${label} (${got[k].length} profiles) | ${med((p) => p.collision)} | ${med((p) => p.adjacency)} | ${med((p) => p.coloring)} | ${med((p) => p.solve)} | ${med((p) => p.total)} | ${pending[k]} | ${at} |`);
      }
    } finally {
      for (const s of solvers) s.destroy();
    }
  }
}

console.log(`M4 Max, headless Dawn; ${load()}, other GPU jobs ${gpuJobs()}`);
if (PARTS.includes('identical')) await identical();
if (PARTS.includes('ring')) await ring();
if (PARTS.includes('sweep')) await sweep();
if (PARTS.includes('phases')) await phases();
console.log(`\nend: ${load()}, other GPU jobs ${gpuJobs()}`);
process.exit(0);
