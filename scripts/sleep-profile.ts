// Where a mostly-asleep step's time goes (STE-3332 S6, docs/SLEEPING_AND_DISPATCH_DESIGN.md §4.9): `count`
// unit boxes in columns of 5 (each column its own island, asleep within about 60 steps) on a fixed
// ground, and `k` lone boxes on the same ground kept awake (setAllowSleep false), for k in 1, 10, 100,
// 1,000; against the same scene without sleep (k = 1, every body awake: the "fully awake" step), with
// sleep and nothing allowed to sleep, and with everything asleep but encoded (quiescence cleared).
// Per case: the wall time per step (batches of `per` steps with the queue drained, interleaved over
// `rounds` rounds; median and min-max of the batch means) and the host's share of it (the time step()
// takes to encode and submit); dispatches; and the GPU time per stage from scripts/dispatch-timer.ts
// (each dispatch in a timed pass of its own: an upper bound, for attribution), averaged over 5 steps.
// Wall time on a shared GPU: run alone (pgrep -fl "bench3d|bench2d|tests-gpu" first).
//
//   node --experimental-transform-types --no-warnings scripts/sleep-profile.ts [count] [rounds] [k...]

import { dispatchCounter, type DispatchCount, DISPATCH_STAGES, type DispatchStage } from '../src/avbd3d/dispatch-count.ts';
import { GpuSolver3D, type StepProfile } from '../src/avbd3d/gpu/solver.ts';
import { Rigid } from '../src/avbd3d/ref/body.ts';
import { defaultSleep } from '../src/avbd3d/ref/sleep.ts';
import { Solver } from '../src/avbd3d/ref/solver.ts';
import { device, skip } from '../tests-gpu/device.ts';
import { dispatchTimer } from './dispatch-timer.ts';

if (skip || !device) {
  console.log(`skipped: ${skip}`);
  process.exit(0);
}
const gpu = device;
const count = Number(process.argv[2] ?? 10_000);
const rounds = Number(process.argv[3] ?? 5);
const ks = process.argv.length > 4 ? process.argv.slice(4).map(Number) : [1, 10, 100, 1000];
const per = 30;
/** SLEEP_OPTIONS (JSON) adds GpuSolver options to the solvers made with sleep, e.g. '{"directPrimal":true}'. */
const extra = JSON.parse(process.env.SLEEP_OPTIONS ?? '{}') as Record<string, unknown>;
const COLUMN = 5;

/** Columns of 5 unit boxes 2 m apart, then `k` lone boxes in a strip beyond them; the slots of the lone boxes. */
function scene(k: number): { s: Solver; lone: number[] } {
  const s = new Solver();
  new Rigid(s, [600, 600, 1], 0, 0.5, [0, 0, 0]);
  const columns = Math.ceil(count / COLUMN);
  const side = Math.ceil(Math.sqrt(columns));
  let made = 0;
  for (let c = 0; c < columns; c++) {
    const [x, y] = [(c % side) * 2 - side, Math.floor(c / side) * 2 - side];
    for (let i = 0; i < COLUMN && made < count; i++, made++) new Rigid(s, [1, 1, 1], 1, 0.5, [x, y, 1 + i]);
  }
  const lone: number[] = [];
  for (let i = 0; i < k; i++) {
    lone.push(s.bodies.length);
    new Rigid(s, [1, 1, 1], 1, 0.5, [side + 10 + (i % 25) * 2, (Math.floor(i / 25) - 20) * 2, 1]);
  }
  return { s, lone };
}

interface Case {
  name: string;
  solver: GpuSolver3D;
  prepare?: () => unknown;
}

const quiet = (s: GpuSolver3D) => ((s as unknown as { quietEpoch: number }).quietEpoch = -1);
const cases: Case[] = [];
{
  const { s } = scene(1);
  cases.push({ name: 'off (all awake)', solver: new GpuSolver3D(gpu, s, {}) });
}
{
  const { s } = scene(1);
  const g = new GpuSolver3D(gpu, s, { sleep: defaultSleep(), ...extra });
  g.setAllowSleep(Array.from({ length: g.bodyCount }, (_, i) => i), false);
  cases.push({ name: 'sleep, none allowed', solver: g });
}
for (const k of ks) {
  const { s, lone } = scene(k);
  const g = new GpuSolver3D(gpu, s, { sleep: defaultSleep(), ...extra });
  g.setAllowSleep(lone.map((i) => g.gpuIndex(i)), false);
  cases.push({ name: `${k} awake`, solver: g });
}
{
  const { s } = scene(0);
  const g = new GpuSolver3D(gpu, s, { sleep: defaultSleep(), ...extra });
  cases.push({ name: 'all asleep, encoded', solver: g, prepare: () => quiet(g) });
}

// Settle: the columns sleep within about 60 steps
const t0 = performance.now();
for (let i = 1; i <= 240; i++) {
  for (const c of cases) {
    if (i > 1) await c.prepare?.();
    c.solver.step();
    if (i % 30 === 0) c.solver.adapt(await c.solver.readCounters());
  }
}
console.log(`${count} boxes in columns of ${COLUMN}; settled 240 steps in ${((performance.now() - t0) / 1000).toFixed(1)} s`);
for (const c of cases) {
  if (!c.solver.sleeping) continue;
  const r = await c.solver.readSleep();
  console.log(`${c.name}: ${r.sleeping} asleep, ${r.awake} awake`);
}

// Dispatches, and a pipeline -> stage map from the counter's records
const counter = dispatchCounter(gpu);
const counts: Record<string, DispatchCount> = {};
const stageOf: Record<string, DispatchStage> = {};
for (const c of cases) {
  await c.prepare?.();
  await gpu.queue.onSubmittedWorkDone();
  counter.arm();
  c.solver.step();
  counts[c.name] = await counter.collect();
  for (const r of counts[c.name].records) stageOf[r.pipeline] ??= r.stage;
}
counter.restore();

// GPU time per stage (dispatches timed one by one), mean of 5 steps
const timer = dispatchTimer(gpu);
const gpuByStage: Record<string, Record<string, number>> = {};
const gpuTop: Record<string, [string, number][]> = {};
for (const c of cases) {
  const stage: Record<string, number> = {};
  const byPipe: Record<string, number> = {};
  for (let i = 0; i < 5; i++) {
    await c.prepare?.();
    await gpu.queue.onSubmittedWorkDone();
    timer.arm();
    c.solver.step();
    await gpu.queue.onSubmittedWorkDone();
    for (const d of await timer.collect()) {
      const st = stageOf[d.pipeline] ?? (d.pipeline === 'scanBlocks' || d.pipeline === 'addBlocks' ? 'scan' : 'other');
      stage[st] = (stage[st] ?? 0) + d.ms / 5;
      byPipe[d.pipeline] = (byPipe[d.pipeline] ?? 0) + d.ms / 5;
    }
  }
  gpuByStage[c.name] = stage;
  gpuTop[c.name] = Object.entries(byPipe).sort((a, b) => b[1] - a[1]).slice(0, 8);
}
timer.restore();

// GPU time of the step as encoded (the solver's own timestamps around its four phases), mean of 10
const gpuPhases: Record<string, StepProfile> = {};
for (const c of cases) {
  const sum = { collision: 0, adjacency: 0, coloring: 0, solve: 0, total: 0 } as StepProfile;
  for (let i = 0; i < 10; i++) {
    await c.prepare?.();
    let got: StepProfile | null = null;
    c.solver.profileNextStep((p) => (got = p));
    c.solver.step();
    await gpu.queue.onSubmittedWorkDone();
    while (!got) await new Promise((r) => setTimeout(r, 1));
    for (const k of Object.keys(sum) as (keyof StepProfile)[]) sum[k] += got![k] / 10;
  }
  gpuPhases[c.name] = sum;
}

// Wall time, interleaved; the host's share is the time step() takes
const wall: Record<string, number[]> = Object.fromEntries(cases.map((c) => [c.name, []]));
const host: Record<string, number[]> = Object.fromEntries(cases.map((c) => [c.name, []]));
for (let r = 0; r < rounds; r++) {
  for (const c of cases) {
    for (let b = 0; b < 3; b++) {
      await gpu.queue.onSubmittedWorkDone();
      let h = 0;
      const t = performance.now();
      for (let i = 0; i < per; i++) {
        await c.prepare?.();
        const s = performance.now();
        c.solver.step();
        h += performance.now() - s;
      }
      await gpu.queue.onSubmittedWorkDone();
      wall[c.name].push((performance.now() - t) / per);
      host[c.name].push(h / per);
    }
  }
}
const median = (v: number[]) => [...v].sort((a, b) => a - b)[v.length >> 1];
const base = median(wall['off (all awake)']);
const stages = [...DISPATCH_STAGES, 'scan'].filter((s) => cases.some((c) => (gpuByStage[c.name][s] ?? 0) > 0));
console.log(`\n| ${count} boxes | ms/step | spread | of off | host ms | GPU ms (phases: collision, adjacency, coloring, solve) | dispatches | indirect (empty) | ${stages.map((s) => `GPU ${s}`).join(' | ')} | GPU sum |`);
console.log(`|---|---|---|---|---|---|---|---|${stages.map(() => '---|').join('')}---|`);
for (const c of cases) {
  const v = wall[c.name];
  const d = counts[c.name];
  const g = gpuByStage[c.name];
  const sum = Object.values(g).reduce((a, b) => a + b, 0);
  console.log(`| ${c.name} | ${median(v).toFixed(3)} | ${Math.min(...v).toFixed(3)}-${Math.max(...v).toFixed(3)} | ${(median(v) / base).toFixed(3)} | ${median(host[c.name]).toFixed(3)} | ${gpuPhases[c.name].total.toFixed(3)} (${(['collision', 'adjacency', 'coloring', 'solve'] as const).map((k) => gpuPhases[c.name][k].toFixed(3)).join(', ')}) | ${d.dispatches} | ${d.indirect} (${d.empty}) | ${stages.map((s) => (g[s] ?? 0).toFixed(3)).join(' | ')} | ${sum.toFixed(3)} |`);
}
console.log('');
for (const c of cases) console.log(`${c.name}: top kernels (GPU ms) ${gpuTop[c.name].map(([p, ms]) => `${p} ${ms.toFixed(3)}`).join(', ')}`);
for (const c of cases) c.solver.destroy();
