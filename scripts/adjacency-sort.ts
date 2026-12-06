// What the adjacency sort's long-list path buys and costs (STE-3768, 2026-12-06: sortAdjacency in
// src/core/wgsl-topology.ts merges a list of more than 32 constraints instead of insertion-sorting it whole; a default
// shader change, results unchanged). Headless Dawn on the M4 Max only; nothing here says anything about an M1 or a
// GTX 1080. Nothing runs in a browser.
//
// Two kernels, in one process: "after" is the module as shipped; "before" is the same module with the sort's block put
// back to origin/main's at 4c51811 (BEFORE below, word for word) and the topology pipelines compiled again from it.
// The script checks the text it rebuilds: the 2D module rebuilt that way must have the sha256 of origin/main's 2D
// topology module (MAIN_2D_SHA256, taken from `git show 4c51811:src/core/wgsl-topology.ts`).
//
// Parts:
//   identical  Before against after, bit for bit: Brick Ring (110k), Brick Ring (28k) and Ragdolls on Cloth (24k)
//              through createGpuSim3D at the playground's settings with `clashFallback: 'serial'` (the path that
//              repeats), 600 steps, the body buffers compared word for word every 100 steps; the longest list of any
//              body is printed (so it is known the long-list path ran).
//   ring       Brick Ring (110k) and (28k) with `clashFallback: 'parallel'` (the default since #387, passed
//              explicitly): 3 runs a kernel and its repeat, interleaved (before, after, before, after, ...), 600
//              steps, the GPU awaited after every step. Per run: the median over steps 11-600, the steps over 1.5 and
//              2 times it, the worst step, the means of steps 14-20, 21-30 and 385-410. The A/A is before's runs
//              against each other. Then one profiled run a kernel (timestamp queries, every step): the adjacency
//              phase on the steps where the ball holds at least 100 constraints, and its median.
//   sweep      The benchmark cases (src/avbd3d/bench-cases.ts tiers small, paper and steady, and the deformable
//              cases; `Brick gables 506k` is left out: three solvers of it at once) with `clashFallback: 'serial'` so
//              the three solvers of a case stay in one state: A before, B after, A' before. Lockstep through the
//              case's lead-in, then 5 rounds, each solver in turn, 3 batches of 20 steps with the queue drained before
//              and after; the row is the median batch's ms a step. B/A counts only where A'/A is within 1%. The three
//              body buffers are compared word for word at the end.
//
// Predictions and bounds, committed before the first run (2026-12-06). A miss is recorded with its date.
//   B1 identical: no word differs at any checkpoint in any scene; Brick Ring 110k's longest list is over 700.
//   B2 ring, Brick Ring 110k, profiled: on the steps where the ball holds at least 387 constraints the adjacency
//      phase is 5-17 ms before and under 1.5 ms after; its median over steps 11-600 is within 5% of before's
//      (0.33-0.39 ms on 2026-12-06).
//   B3 ring, Brick Ring 110k: the medians of the two kernels agree within 1% (middle runs); the steps of 21-30 and
//      385-410 over 1.5 times the median number 25-32 before and at most 3 after; the worst step is 36-42 ms before
//      and 20-30 ms after (step 20, where the colouring rounds leave the ball pending: about 13 ms of colouring that
//      this change does not touch).
//   B4 ring, Brick Ring 28k (the ball holds up to 268 constraints): the medians agree within 2%; the worst step of
//      11-30 is 7-8.5 ms before and under 6.5 ms after.
//   B5 sweep: B/A is 0.99-1.01 on every case where the A/A counts, and no case reads over 1.02; the A/A counts on at
//      least 12 of the 15 cases; no word differs between the three solvers of any case.
//
// First timed run (2026-12-06, 15:18-15:23, parts ring,sweep, under the workers' GPU lock; a CPU test run of another
// worker landed on Brick Ring 110k's "after run 3" and "before run 4" (18-19 node test processes, medians 12.93 and
// 12.00 ms): those two runs do not count. The printed load averages, 4-77, are the one-minute figure decaying after
// it. The identical part ran earlier, not timed.)
//   B1 held: no word differs at any of 6 checkpoints in the three scenes; Brick Ring 110k's longest list is 736.
//   B2 The adjacency phase with the ball at 387 constraints or more: 4.52-15.27 ms before (42 steps, mean 9.87),
//      1.31-2.82 ms after (43 steps, mean 1.98). MISSED (2026-12-06) on "under 1.5 ms after". The median over steps
//      11-600 is 0.328 ms before and 0.262 ms after: MISSED (2026-12-06) on "within 5%", on the low side, from one
//      run a kernel.
//   B3 Steps of 21-30 and 385-410 over 1.5 times the median: 30-31 before, 1-2 after (5 runs that count each): held.
//      Worst step 39.0-41.9 ms before and 26.9-28.0 ms after, step 20: held (one "before" run has a 52.8 ms step at
//      584). The medians: 9.40-9.60 ms before, 9.39-9.88 ms after, middle runs 1.001, but neither kernel's runs agree
//      within 1% (2.1% and 5.2%), so that ratio does not count.
//   B4 Worst step of 11-30: 7.77-8.41 ms before, 5.51-5.67 ms after in five runs and 6.90 ms in one: MISSED
//      (2026-12-06) on "under 6.5 ms" in that run. MISSED (2026-12-06) on the medians: after / before 1.063 (3.29-3.47
//      ms before, 3.44-3.68 ms after, "after" the higher in 5 of 6 pairs). Under 'parallel' this scene's cost does not
//      repeat (docs/FINDINGS.md 2026-12-06 "Quiet-GPU reruns": 3.15-3.70 ms from one state), and "before" differs
//      from "after" in one more thing than the kernel: its topology pipelines are compiled a second time. So this run
//      cannot say whether the kernel costs Brick Ring 28k anything. The `control` part below is for that.
//   B5 held on the 14 cases whose A/A counts: B/A 0.992-1.004. Settled pile 32k's A/A is 1.013 and its three solvers
//      differ from each other (924,031 words A against B, 924,101 A against A', the same kernel): that case does not
//      repeat between two solvers on origin/main's kernel, so it is no evidence either way. MISSED (2026-12-06) on
//      "no word differs in any case" for that case.
//
// Added after the first timed run: the `control` part. Brick Ring (28k) and (110k) with `clashFallback: 'serial'`
// (the path that repeats: its A/A was 0.6-0.9% on 2026-12-06) and Brick Ring (28k) with 'parallel', three arms, 4 runs
// each, interleaved: before; after; and "again", the shipped kernel with its topology pipelines compiled a second time
// from their own text, as "before"'s are (the control for the recompile). Predictions, committed before it runs:
//   B6 'serial', both scenes: each arm's 4 medians agree within 1%; after / before and again / before of the middle
//      runs are 0.99-1.01. So the kernel costs a step without a long list nothing, and the 1.063 was not the kernel.
//   B7 Brick Ring 28k 'parallel': no arm's 4 medians agree within 1%, and the three arms' ranges overlap.
//
// Control run (2026-12-06, 15:40-15:45, under the lock; another worker's CPU test run landed on Brick Ring 110k's
// "again run 1" and "before run 2" (21 node test processes; medians 13.04 and 10.75 ms): those two do not count.)
//   B6 MISSED (2026-12-06) on "each arm's medians within 1%": Brick Ring 28k 'serial' spreads 2.7% (before), 1.9%
//      (after) and 2.5% (again); Brick Ring 110k's runs that count spread 1.1%, 1.1% and 0.1%. The ratios held:
//      28k after / before 1.009, again / before 1.007, again / after 0.998; 110k (runs that count) before
//      9.521-9.630, after 9.490-9.590, again 9.488-9.499 ms: after / before 0.998-1.003 (after's two middle runs), again / before 0.997. With A/As of
//      2-3% the 28k ratio is good to no better than that: a cost under about 2% there is not excluded by this part;
//      the sweep (A/A within 1% on 14 cases) reads 0.992-1.004.
//   B7 held: 8.3%, 1.8% and 4.2%; before 3.247-3.516, after 3.259-3.318, again 3.279-3.417 ms; after / before 1.003.
//      The first run's 1.063 was this scene's spread under 'parallel' (in either kernel a run's steps 301-600 read
//      3.2-3.3 ms or 3.5-3.7 ms), not the kernel.
//
// Changed after the timed runs above (2026-12-06, 16:10): the kernel now writes its room's counters back when a
// list is done (n / 2 stores a long list). The full GPU suite found why: `pending-colors.gpu.test.ts` compares the
// whole adjacency buffer between two solvers, and which list got which room differs from run to run. Every figure
// above is of the kernel WITHOUT that loop. A recheck with it, `identical,ring 1` (2 runs a kernel). Predictions,
// committed before it runs:
//   B8 identical: 0 words differ in all three scenes, as B1.
//   B9 Brick Ring 110k, after: the adjacency phase on the steps the ball holds 387 or more constraints is 1.3-3.0 ms
//      (mean 1.9-2.2); steps over 1.5x in 21-30 and 385-410: 1-2; worst step 26.5-28.5 ms; means of steps 21-30
//      12.4-13.4 ms and of 385-410 11.7-12.6 ms. That is: the loop costs under 0.2 ms on the worst step.
//
// Recheck (2026-12-06, 16:05-16:07, under the lock; load average 12 falling to 5, 2 runs a kernel):
//   B8 held: 0 words differ in the three scenes.
//   B9 held but for one figure: adjacency at 387 or more constraints 1.44-2.62 ms (mean 2.02; before 4.39-15.79,
//      mean 9.41); over 1.5x in 21-30 and 385-410: 1 and 1 (before 29-31); means 21-30 12.52-12.57, 385-410
//      11.90-12.02 ms. MISSED (2026-12-06) on the worst step's lower bound: 26.49 and 27.20 ms, predicted 26.5-28.5
//      (before 38.75-40.89). The sweep and the control were not rerun with the loop.
//
//   node --experimental-transform-types --no-warnings scripts/adjacency-sort.ts [parts] [runs]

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

/** The sort's block as origin/main had it at 4c51811, from its doc comment to the colouring's banner. */
const BEFORE = `/**
 * Sort each body's list (insertion sort: a body has a few dozen constraints at most). The
 * atomic fill leaves them in a different order each run, and the primal solve sums them in
 * list order: floating point then rounds differently, and a chaotic pile of bodies amplifies
 * that into a different outcome. Sorted, the same scene steps to the same bits every time.
 */
@compute @workgroup_size(64)
fn sortAdjacency(@builtin(global_invocation_id) gid: vec3u) {
  let b = gid.x;
  if (b >= params.bodyCount) { return; }
  let lo = atomicLoad(&adj[b]);
  let hi = atomicLoad(&adj[b + 1u]);
  let list = params.adjListOffset;
  for (var i = lo + 1u; i < hi; i++) {
    let id = atomicLoad(&adj[list + i]);
    let key = adjKey(b, id);
    var j = i;
    loop {
      if (j <= lo) { break; }
      let prev = atomicLoad(&adj[list + j - 1u]);
      if (!keyLess(key, adjKey(b, prev))) { break; }
      atomicStore(&adj[list + j], prev);
      j--;
    }
    atomicStore(&adj[list + j], id);
  }
}

`;
const MAIN_2D_SHA256 = 'b3f46f20816cab1c7bff4424bedfc070ca87418dd8c8f76017b13f848a04e77e';
const SORT_START = "/**\n * Sort each body's list.";
const SORT_END = '// --- Colouring';
/** A topology module with the sort's block put back to origin/main's. */
function before(code: string): string {
  const a = code.indexOf(SORT_START), z = code.indexOf(SORT_END);
  if (a < 0 || z < a || code.indexOf(SORT_START, a + 1) >= 0) throw new Error('the topology module no longer holds the sort block as this script expects');
  return code.slice(0, a) + BEFORE + code.slice(z);
}
const sha = (text: string) => createHash('sha256').update(text).digest('hex');
if (sha(before(topologyWGSL)) !== MAIN_2D_SHA256) throw new Error(`the rebuilt "before" 2D module is not origin/main's: sha256 ${sha(before(topologyWGSL))}`);

type Kernel = 'before' | 'after' | 'again';
type Inner = {
  topologyBase: string; topology: { recompile(code: string): void }; topologyCode(bending: boolean, aero: boolean, tet: boolean): string;
  bending: boolean; aero: boolean; tet: boolean; bodyCount: number; blockSlots: number; bodies: { dynamic: boolean; sphere: boolean; size: ArrayLike<number> }[];
  read(b: GPUBuffer, size: number, offset?: number): Promise<ArrayBuffer>; storage: { counterBuffer: GPUBuffer; adjBuffer: GPUBuffer; timing: unknown };
  profileNextStep(cb: (p: StepProfile) => void): void;
};
/** Put a solver on the kernel before: its topology text, and the pipelines compiled from it (a later variant compiles from it too). */
function useKernel(solver: GpuSolver3D, kernel: Kernel): void {
  if (kernel === 'after') return;
  const s = solver as unknown as Inner;
  // 'again': the shipped text, compiled a second time as before's is
  if (kernel === 'before') s.topologyBase = before(s.topologyBase);
  s.topology.recompile(s.topologyCode(s.bending, s.aero, s.tet));
}

const load = () => { try { return execSync('uptime').toString().trim().replace(/.*load/, 'load'); } catch { return 'load averages unavailable'; } };
const gpuJobs = () => { try { return Number(execSync("pgrep -f 'node.*(--test|bench|scripts/|tools/)' | wc -l").toString().trim()) - 1; } catch { return NaN; } };
const f2 = (x: number) => x.toFixed(2);
const f3 = (x: number) => x.toFixed(3);
const median = (v: number[]) => (v.length ? [...v].sort((a, b) => a - b)[v.length >> 1] : NaN);
const mean = (v: number[]) => v.reduce((a, b) => a + b, 0) / v.length;
const range = (v: number[], f: (x: number) => string = String) => (Math.min(...v) === Math.max(...v) ? f(v[0]) : `${f(Math.min(...v))}-${f(Math.max(...v))}`);
/** Words differing between two body buffers. */
function differing(a: Float32Array, b: Float32Array): number {
  const x = new Uint32Array(a.buffer, a.byteOffset, a.length), y = new Uint32Array(b.buffer, b.byteOffset, b.length);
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
/** Each slot's constraint-list length after a step (rigid bodies and particles): the longest, and the ball's (the largest dynamic sphere). */
async function lists(s: Inner): Promise<{ most: number; ball: number }> {
  const start = new Uint32Array(await s.read(s.storage.adjBuffer, (s.blockSlots + 1) * 4));
  let most = 0, ball = -1;
  for (let i = 0; i < s.blockSlots; i++) {
    most = Math.max(most, start[i + 1] - start[i]);
    if (i < s.bodyCount && s.bodies[i]?.dynamic && s.bodies[i].sphere && (ball < 0 || s.bodies[i].size[0] > s.bodies[ball].size[0])) ball = i;
  }
  return { most, ball: ball < 0 ? 0 : start[ball + 1] - start[ball] };
}

async function identical(): Promise<void> {
  console.log(`\n## identical: before against after, clashFallback 'serial', ${STEPS} steps, body buffers compared every 100 (${load()}, other GPU jobs ${gpuJobs()})`);
  for (const name of ['Brick Ring (110k)', 'Brick Ring (28k)', 'Ragdolls on Cloth (24k)']) {
    const a = makeSim(name, 'before', 'serial'), b = makeSim(name, 'after', 'serial');
    let most = 0, words = 0, checks = 0;
    for (let n = 1; n <= STEPS; n++) {
      for (const x of [a, b]) { Object.assign(x.sim.params, x.params); x.sim.step(); }
      await gpu.queue.onSubmittedWorkDone();
      most = Math.max(most, (await lists(b.s)).most);
      if (n % 100 === 0) {
        const [p, q] = [await a.sim.solver.readBodies(), await b.sim.solver.readBodies()];
        words += differing(p, q);
        checks++;
      }
    }
    console.log(`${name}: ${b.s.bodyCount} body slots; longest list of any body over the run ${most}; words differing over ${checks} checkpoints: ${words}`);
    a.sim.destroy();
    b.sim.destroy();
  }
}

interface Run { kernel: Kernel; ms: number[]; pending: number[]; med: number; load: string; jobs: number; adjacency?: number[]; ball?: number[] }
async function ringRun(name: string, kernel: Kernel, profiled: boolean, clashFallback: ClashFallback = 'parallel'): Promise<Run> {
  const at = load(), jobs = gpuJobs();
  const { sim, s, params } = makeSim(name, kernel, clashFallback);
  const ms: number[] = [], pending: number[] = [], adjacency: number[] = [], ball: number[] = [];
  for (let n = 1; n <= STEPS; n++) {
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
    if (profiled) {
      adjacency.push((await landed)?.adjacency ?? NaN);
      ball.push((await lists(s)).ball);
    }
  }
  sim.destroy();
  return { kernel, ms, pending, med: median(ms.slice(10)), load: at, jobs, ...(profiled ? { adjacency, ball } : {}) };
}
const win = (r: Run, a: number, z: number) => r.ms.slice(a - 1, z);
const over = (r: Run, k: number, a = 11, z = STEPS) => win(r, a, z).filter((x) => x > k * r.med).length;

async function ring(): Promise<void> {
  for (const name of ['Brick Ring (110k)', 'Brick Ring (28k)']) {
    console.log(`\n## ring: ${name}, clashFallback 'parallel', ${RUNS} runs a kernel and its repeat, interleaved, ${STEPS} steps`);
    const runs: Run[] = [];
    for (let k = 0; k < 2 * RUNS; k++) {
      for (const kernel of ['before', 'after'] as Kernel[]) {
        const r = await ringRun(name, kernel, false);
        runs.push(r);
        const worst = Math.max(...win(r, 11, STEPS));
        console.log(`${kernel} run ${k + 1} (${r.load}, other GPU jobs ${r.jobs}): median ${f2(r.med)} ms; steps 11-${STEPS} over 1.5× ${over(r, 1.5)}, 2× ${over(r, 2)}; in 21-30 and 385-410 over 1.5× ${over(r, 1.5, 21, 30) + over(r, 1.5, 385, 410)}; worst step ${11 + win(r, 11, STEPS).indexOf(worst)} ${f2(worst)} ms; worst of 11-30 ${f2(Math.max(...win(r, 11, 30)))} ms; means: steps 14-20 ${f2(mean(win(r, 14, 20)))}, 21-30 ${f2(mean(win(r, 21, 30)))}, 385-410 ${f2(mean(win(r, 385, 410)))} ms; pending steps after step 10: ${r.pending.slice(10).filter((p) => p > 0).length}`);
      }
    }
    console.log(`\n### ${name}: summary (${2 * RUNS} runs a kernel)`);
    for (const kernel of ['before', 'after'] as Kernel[]) {
      const rs = runs.filter((r) => r.kernel === kernel);
      console.log(`${kernel}: median ${range(rs.map((r) => r.med), f2)} ms (middle ${f2(median(rs.map((r) => r.med)))}; spread ${(100 * (Math.max(...rs.map((r) => r.med)) / Math.min(...rs.map((r) => r.med)) - 1)).toFixed(1)}%; first ${RUNS} against last ${RUNS}, middle runs: ${f3(median(rs.slice(RUNS).map((r) => r.med)) / median(rs.slice(0, RUNS).map((r) => r.med)))}); over 1.5× ${range(rs.map((r) => over(r, 1.5)))}, 2× ${range(rs.map((r) => over(r, 2)))}; in 21-30 and 385-410 over 1.5× ${range(rs.map((r) => over(r, 1.5, 21, 30) + over(r, 1.5, 385, 410)))}; worst step ${range(rs.map((r) => Math.max(...win(r, 11, STEPS))), f2)} ms; worst of 11-30 ${range(rs.map((r) => Math.max(...win(r, 11, 30))), f2)} ms; means: steps 14-20 ${range(rs.map((r) => mean(win(r, 14, 20))), f2)}, 21-30 ${range(rs.map((r) => mean(win(r, 21, 30))), f2)}, 385-410 ${range(rs.map((r) => mean(win(r, 385, 410))), f2)} ms`);
    }
    const mid = (k: Kernel) => median(runs.filter((r) => r.kernel === k).map((r) => r.med));
    console.log(`after / before, middle runs' medians: ${f3(mid('after') / mid('before'))}`);
    console.log(`\n### ${name}: profiled, one run a kernel (the adjacency phase from timestamp queries, ms)`);
    for (const kernel of ['before', 'after'] as Kernel[]) {
      const r = await ringRun(name, kernel, true);
      const adj = r.adjacency!, ball = r.ball!;
      const at = (lo: number, hi = Infinity) => adj.filter((x, i) => i >= 10 && ball[i] >= lo && ball[i] < hi && Number.isFinite(x));
      const band = (lo: number, hi = Infinity) => (at(lo, hi).length ? `${at(lo, hi).length} steps, ${range(at(lo, hi), f2)} (mean ${f2(mean(at(lo, hi)))})` : 'no step');
      console.log(`${kernel} (${r.load}, other GPU jobs ${r.jobs}): profiles landed ${adj.filter(Number.isFinite).length} of ${STEPS}; adjacency median over steps 11-${STEPS} ${f3(median(adj.slice(10).filter(Number.isFinite)))}; the ball's most constraints ${Math.max(...ball)}; by the ball's constraints: under 33: ${band(0, 33)}; 33-99: ${band(33, 100)}; 100-386: ${band(100, 387)}; 387 and over: ${band(387)}`);
      console.log(`  step:constraints:adjacency ms ${[13, 15, 17, 19, 21, 23, 25, 30, 100, 390, 395, 400, 405, 413].map((n) => `${n}:${ball[n - 1]}:${f2(adj[n - 1])}`).join(' ')}`);
    }
  }
}

async function control(): Promise<void> {
  const ARMS: Kernel[] = ['before', 'after', 'again'];
  for (const [name, clashFallback] of [['Brick Ring (28k)', 'serial'], ['Brick Ring (110k)', 'serial'], ['Brick Ring (28k)', 'parallel']] as [string, ClashFallback][]) {
    console.log(`\n## control: ${name}, clashFallback '${clashFallback}', 4 runs an arm, interleaved, ${STEPS} steps`);
    const runs: Run[] = [];
    for (let k = 0; k < 4; k++) {
      for (const kernel of ARMS) {
        const r = await ringRun(name, kernel, false, clashFallback);
        runs.push(r);
        console.log(`${kernel} run ${k + 1} (${r.load}, other GPU jobs ${r.jobs}): median ${f3(r.med)} ms; over steps 11-100 ${f3(median(win(r, 11, 100)))}, 101-300 ${f3(median(win(r, 101, 300)))}, 301-${STEPS} ${f3(median(win(r, 301, STEPS)))} ms; worst of 11-30 ${f2(Math.max(...win(r, 11, 30)))} ms; pending steps after step 10: ${r.pending.slice(10).filter((p) => p > 0).length}`);
      }
    }
    const meds = (k: Kernel) => runs.filter((r) => r.kernel === k).map((r) => r.med);
    for (const kernel of ARMS) console.log(`${kernel}: median ${range(meds(kernel), f3)} ms (middle ${f3(median(meds(kernel)))}; spread ${(100 * (Math.max(...meds(kernel)) / Math.min(...meds(kernel)) - 1)).toFixed(1)}%)`);
    console.log(`middle runs: after / before ${f3(median(meds('after')) / median(meds('before')))}; again / before ${f3(median(meds('again')) / median(meds('before')))}; again / after ${f3(median(meds('again')) / median(meds('after')))}`);
  }
}

async function sweep(): Promise<void> {
  const ROUNDS = 5, BATCHES = 3, PER = 20;
  console.log(`\n## sweep: A before, B after, A' before; clashFallback 'serial'; ${ROUNDS} rounds of ${BATCHES} batches of ${PER} steps a solver after the case's lead-in`);
  console.log("| case | bodies | A ms/step | B ms/step | B/A | A'/A | counts | words differing A/B, A/A' | longest list | load |");
  console.log('|---|---|---|---|---|---|---|---|---|---|');
  for (const c of [...BENCH_CASES, ...DEFORMABLE_CASES]) {
    if (c.tier === 'large') continue;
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
      const most = (await lists(solvers[1] as unknown as Inner)).most;
      const aa = a2 / a;
      console.log(`| ${c.name} | ${solvers[0].bodyCount} | ${f3(a)} | ${f3(b)} | ${f3(b / a)} | ${f3(aa)} | ${Math.abs(aa - 1) <= 0.01 ? 'yes' : 'no'} | ${differing(p, q)}, ${differing(p, p2)} | ${most} | ${load().replace('load averages: ', '')} |`);
    } finally {
      for (const s of solvers) s.destroy();
    }
  }
}

console.log(`M4 Max, headless Dawn; ${load()}, other GPU jobs ${gpuJobs()}`);
if (PARTS.includes('identical')) await identical();
if (PARTS.includes('ring')) await ring();
if (PARTS.includes('sweep')) await sweep();
if (PARTS.includes('control')) await control();
console.log(`\nend: ${load()}, other GPU jobs ${gpuJobs()}`);
process.exit(0);
