// STE-3768: what Brick Ring (110k)'s worst step spends its time on, now that the adjacency sort is not it.
//
// With the adjacency sort of 2026-12-06 the worst step of Brick Ring (110k), `clashFallback: 'parallel'`, is step 20
// at 26.9-28.0 ms against a median of 9.4-9.9 ms (docs/FINDINGS.md 2026-12-06, the adjacency sort). This script
// measures that step and changes nothing in `src/`.
//
//   where   3 runs. Every step from 11 to 30: the four phases from timestamp queries, the wall time, the colour cap
//           and rounds the step ran with, the colours in use and the bodies left pending after it, and the ball's
//           list length, colour and pending bit.
//   rounds  The colouring's cost against its rounds, at step 20 and at step 100 (nothing pending): a fresh run to the
//           step before, then that one step with `colorRounds` set to 0, 4, 8, 16 or 32, profiled. 2 runs a setting.
//           The slope is what a round costs; the intercept is everything else in the phase.
//
// Predictions, committed before the first run (M4 Max, headless Dawn):
//   W1 where, step 20: the GPU total is 24-28 ms: colouring 12-16 ms, solve 7-11 ms, adjacency 2-3 ms, collision
//      under 2 ms. Colouring is the largest phase on steps 18-20 and on no step from 24 to 30.
//   W2 where: the ball is pending after each of steps 18, 19 and 20 and after no step from 22 to 30, holding the
//      last colour under the cap (cap - 1) on those steps: no colour under the cap is free among its neighbours.
//      The cap the step ran with rises from step 19 to 21.
//   W3 rounds, step 20: the colouring phase is a straight line in the rounds (each setting within 10% of the line
//      through 0 and 32); a round costs 0.35-0.50 ms, against under 0.06 ms a round at step 100; with 0 rounds the
//      phase costs under 2 ms at either step.
//
// Run (2026-12-06, 16:52-16:54, under the lock; load average 17-23 from other workers' CPU jobs; the phases are GPU
// timestamp queries and agree between the 3 runs to 3%):
//   W1 MISSED (2026-12-06) on two phases. Step 20: total 24.1-24.3 ms (held), colouring 13.5-13.6 (held), adjacency
//      2.4-2.5 (held), solve 5.2 ms (predicted 7-11), collision 2.9 ms (predicted under 2). Colouring is the largest
//      phase on steps 18-20 and on no other step from 11 to 30 (held).
//   W2 held: the ball is pending after steps 18, 19 and 20 with colour 12 under a cap of 13, and after no later
//      step; the cap is 13 through step 20 and 18 from step 21, where the ball takes colour 13.
//   W3 MISSED (2026-12-06): a round at step 20 costs 0.84 ms, not 0.35-0.50 (the step runs 16 rounds, not the 32 the
//      guess divided by), and 4 rounds read 3.2-3.3 ms, 14-16% under the line (8 rounds 5-6% under, 16 rounds 1-2%).
//      Held: 0.010 ms a round at step 100; with 0 rounds the phase costs 0.46-0.52 ms at step 20 and 0.20-0.26 ms
//      at step 100.
//
//   node --experimental-transform-types --no-warnings scripts/brick-ring-step-20.ts [parts] [runs]

import { execSync } from 'node:child_process';
import { createGpuSim3D } from '../src/avbd3d/gpu/sim.ts';
import { GpuSolver3D, gpuParams3D, REF_UP } from '../src/avbd3d/gpu/solver.ts';
import { allScenes3D } from '../src/avbd3d/sim.ts';
import { C_CLASHES, C_NUM_COLORS, COUNTER_WORDS, PHASES, type StepProfile } from '../src/core/gpu-layout.ts';
import { backendParams3D } from '../src/ui/viewer-ui.ts';
import { device, skip } from '../tests-gpu/device.ts';

if (skip || !device) {
  console.log(`skipped: ${skip}`);
  process.exit(0);
}
const gpu = device;
const PARTS = (process.argv[2] || 'where,rounds').split(',');
const RUNS = Number(process.argv[3] || 3);
const NAME = 'Brick Ring (110k)';
const PENDING = 256;

type Inner = {
  bodyCount: number; blockSlots: number; colorCap: number; colorRounds: number; bodies: { dynamic: boolean; sphere: boolean; size: ArrayLike<number> }[];
  read(b: GPUBuffer, size: number, offset?: number): Promise<ArrayBuffer>; storage: { counterBuffer: GPUBuffer; adjBuffer: GPUBuffer; colorBuffer: GPUBuffer; timing: unknown };
  profileNextStep(cb: (p: StepProfile) => void): void;
};
const load = () => { try { return execSync('uptime').toString().trim().replace(/.*load/, 'load'); } catch { return 'load averages unavailable'; } };
const gpuJobs = () => { try { return Number(execSync("pgrep -f 'node.*(--test|bench|scripts/|tools/)' | wc -l").toString().trim()) - 1; } catch { return NaN; } };
const f2 = (x: number) => x.toFixed(2);
const range = (v: number[], f: (x: number) => string = String) => (Math.min(...v) === Math.max(...v) ? f(v[0]) : `${f(Math.min(...v))}-${f(Math.max(...v))}`);

function makeSim() {
  const scene = allScenes3D.find((s) => s.name === NAME);
  if (!scene) throw new Error(`no playground scene named ${NAME}`);
  const own = typeof scene.params === 'function' ? scene.params(scene.options ?? {}) : scene.params;
  const params = { ...gpuParams3D(), up: REF_UP, ...backendParams3D('gpu'), ...(own ?? {}) };
  const sim = createGpuSim3D(gpu, NAME, params, undefined, undefined, undefined, { clashFallback: 'parallel' });
  const s = sim.solver as unknown as Inner;
  if (!(sim.solver instanceof GpuSolver3D) || !s.storage.timing) throw new Error('no timestamp queries on this device: this script needs them');
  // The ball: the largest dynamic sphere
  let ball = -1;
  for (let i = 0; i < s.bodyCount; i++) if (s.bodies[i]?.dynamic && s.bodies[i].sphere && (ball < 0 || s.bodies[i].size[0] > s.bodies[ball].size[0])) ball = i;
  if (ball < 0) throw new Error('no ball in the scene');
  return { sim, s, params, ball };
}

interface Step { wall: number; profile: StepProfile | undefined; cap: number; rounds: number; colors: number; pending: number; ballList: number; ballColor: number; ballPending: boolean }
/** One step, profiled; `rounds` overrides the colouring rounds for this step alone. */
async function step(m: ReturnType<typeof makeSim>, rounds?: number): Promise<Step> {
  const { sim, s, params, ball } = m;
  const own = s.profileNextStep;
  let simCallback: ((p: StepProfile) => void) | null = null;
  const landed = new Promise<StepProfile | undefined>((resolve) => {
    s.profileNextStep.call(s, (p) => { simCallback?.(p); resolve(p); });
    // The sim asks for its own profile every 30 steps: it would replace this one
    (s as { profileNextStep: Inner['profileNextStep'] }).profileNextStep = (cb) => { simCallback = cb; };
    setTimeout(() => resolve(undefined), 5000);
  });
  await gpu.queue.onSubmittedWorkDone();
  const kept = s.colorRounds;
  if (rounds !== undefined) s.colorRounds = rounds;
  const cap = s.colorCap, ran = s.colorRounds;
  const t = performance.now();
  Object.assign(sim.params, params);
  sim.step();
  if (rounds !== undefined) s.colorRounds = kept;
  await gpu.queue.onSubmittedWorkDone();
  const wall = performance.now() - t;
  (s as { profileNextStep: Inner['profileNextStep'] }).profileNextStep = own;
  const counters = new Uint32Array(await s.read(s.storage.counterBuffer, COUNTER_WORDS * 4));
  const start = new Uint32Array(await s.read(s.storage.adjBuffer, 8, ball * 4));
  const state = new Uint32Array(await s.read(s.storage.colorBuffer, 4, ball * 4))[0];
  return { wall, profile: await landed, cap, rounds: ran, colors: counters[C_NUM_COLORS], pending: counters[C_CLASHES], ballList: start[1] - start[0], ballColor: state & 255, ballPending: (state & PENDING) !== 0 };
}

async function where(): Promise<void> {
  console.log(`\n## where: ${NAME}, clashFallback 'parallel', ${RUNS} runs, steps 11-30 (ms; cap and rounds are what the step ran with; pending and the ball's state are after it)`);
  const runs: Step[][] = [];
  for (let k = 0; k < RUNS; k++) {
    const at = load(), jobs = gpuJobs();
    const m = makeSim();
    const steps: Step[] = [];
    for (let n = 1; n <= 30; n++) steps.push(await step(m));
    m.sim.destroy();
    runs.push(steps);
    console.log(`\nrun ${k + 1} (${at}, other GPU jobs ${jobs})`);
    console.log('step | wall | total | collision | adjacency | coloring | solve | cap | rounds | colours | pending | ball list | ball colour');
    for (let n = 11; n <= 30; n++) {
      const x = steps[n - 1], p = x.profile;
      console.log(`${n} | ${f2(x.wall)} | ${p ? f2(p.total) : '-'} | ${PHASES.map((ph) => (p ? f2(p[ph]) : '-')).join(' | ')} | ${x.cap} | ${x.rounds} | ${x.colors} | ${x.pending} | ${x.ballList} | ${x.ballColor}${x.ballPending ? ' pending' : ''}`);
    }
  }
  console.log(`\n### summary over ${RUNS} runs`);
  for (const n of [17, 18, 19, 20, 21, 22, 25, 30]) {
    const xs = runs.map((r) => r[n - 1]).filter((x) => x.profile);
    console.log(`step ${n}: wall ${range(runs.map((r) => r[n - 1].wall), f2)}; total ${range(xs.map((x) => x.profile!.total), f2)}; ${PHASES.map((ph) => `${ph} ${range(xs.map((x) => x.profile![ph]), f2)}`).join('; ')}; cap ${range(runs.map((r) => r[n - 1].cap))}; rounds ${range(runs.map((r) => r[n - 1].rounds))}; colours ${range(runs.map((r) => r[n - 1].colors))}; pending ${range(runs.map((r) => r[n - 1].pending))}; ball list ${range(runs.map((r) => r[n - 1].ballList))}; ball colour ${runs.map((r) => `${r[n - 1].ballColor}${r[n - 1].ballPending ? 'p' : ''}`).join(',')}`);
  }
}

async function rounds(): Promise<void> {
  const reps = Math.min(RUNS, 2);
  console.log(`\n## rounds: the colouring phase of one step against the rounds it ran, ${reps} runs a setting (${load()}, other GPU jobs ${gpuJobs()})`);
  for (const at of [20, 100]) {
    const rows: { r: number; ms: number[]; solve: number[]; pending: number[] }[] = [];
    let own = NaN;
    for (const r of [0, 4, 8, 16, 32]) {
      const row = { r, ms: [] as number[], solve: [] as number[], pending: [] as number[] };
      for (let k = 0; k < reps; k++) {
        const m = makeSim();
        for (let n = 1; n < at; n++) await step(m);
        own = m.s.colorRounds;
        const x = await step(m, r);
        m.sim.destroy();
        row.ms.push(x.profile?.coloring ?? NaN);
        row.solve.push(x.profile?.solve ?? NaN);
        row.pending.push(x.pending);
      }
      rows.push(row);
    }
    const lo = Math.min(...rows[0].ms), hi = Math.min(...rows[rows.length - 1].ms), slope = (hi - lo) / 32;
    console.log(`\nstep ${at} (its own rounds: ${own}): a round costs ${slope.toFixed(3)} ms (the least of each setting, 0 against 32)`);
    console.log('rounds | coloring ms | on the line | solve ms | pending after');
    for (const row of rows) console.log(`${row.r} | ${range(row.ms, f2)} | ${f2(lo + slope * row.r)} | ${range(row.solve, f2)} | ${range(row.pending)}`);
  }
}

console.log(`M4 Max, headless Dawn; ${load()}, other GPU jobs ${gpuJobs()}`);
if (PARTS.includes('where')) await where();
if (PARTS.includes('rounds')) await rounds();
console.log(`\nend: ${load()}, other GPU jobs ${gpuJobs()}`);
process.exit(0);
