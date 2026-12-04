// GPU sleeping payoff (docs/SLEEPING_AND_DISPATCH_DESIGN.md §7 S3, STE-3332; FINDINGS 2026-12-03
// "GPU sleeping"): step time and dispatch counts of a settled box pile, sleeping against the same
// pile without sleep. Four solvers of one scene (the seeded pile of tests/helpers/sleep-scenes.ts
// and a lone box far from it), each run to the same step with adapt every 30 steps:
//
//   asleep      sleep on, everything asleep: timed as encoded (quiescence cleared before each
//               batch) and as the solver runs after a readSleep finds it quiescent (not encoded)
//   one awake   sleep on, the lone box kept awake (setAllowSleep false), the pile asleep
//   no sleep    sleep on, nothing allowed to sleep: the stage's cost when nothing sleeps
//   off         made without sleep (the default)
//
// Timing: batches of `per` steps with the queue drained, interleaved across the solvers over
// `rounds` rounds; per solver the median ms per step and the spread (min-max of the batch means).
// Wall time on a shared GPU: run alone (pgrep -fl "bench3d|bench2d|tests-gpu" first).
//
//   node --experimental-transform-types --no-warnings scripts/sleep-gpu.ts [n layers] [rounds]

import { dispatchCounter, type DispatchCount } from '../src/avbd3d/dispatch-count.ts';
import { GpuSolver3D } from '../src/avbd3d/gpu/solver.ts';
import { Rigid } from '../src/avbd3d/ref/body.ts';
import { defaultSleep } from '../src/avbd3d/ref/sleep.ts';
import { Solver } from '../src/avbd3d/ref/solver.ts';
import { device, skip } from '../tests-gpu/device.ts';
import { pile } from '../tests/helpers/sleep-scenes.ts';

if (skip || !device) {
  console.log(`skipped: ${skip}`);
  process.exit(0);
}
const gpu = device;
const [n, layers] = [Number(process.argv[2] ?? 25), Number(process.argv[3] ?? 16)];
const rounds = Number(process.argv[4] ?? 5);
const per = 30;
const lead = 3600;

const scene = (): Solver => {
  const s = new Solver();
  pile(s, n, layers, 1, 400);
  new Rigid(s, [1, 1, 1], 1, 0.5, [-150, -150, 0.5]); // the lone box, far from the pile
  return s;
};
const lone = n * n * layers + 1;

interface Case {
  name: string;
  solver: GpuSolver3D;
  /** Before each timed batch. */
  prepare?: () => unknown;
}
const make = (sleep: boolean) => new GpuSolver3D(gpu, scene(), sleep ? { sleep: defaultSleep() } : {});
const asleep = make(true);
const oneAwake = make(true);
oneAwake.setAllowSleep([oneAwake.gpuIndex(lone)], false);
const noSleep = make(true);
noSleep.setAllowSleep(Array.from({ length: noSleep.bodyCount }, (_, i) => i), false);
const off = make(false);

const t0 = performance.now();
const fell: Record<string, number> = {};
for (let i = 1; i <= lead; i++) {
  for (const [name, s] of [['asleep', asleep], ['one awake', oneAwake], ['no sleep', noSleep], ['off', off]] as const) {
    s.step();
    if (i % 30) continue;
    s.adapt(await s.readCounters());
    if (s.sleeping && fell[name] === undefined) {
      const r = await s.readSleep();
      if (r.sleeping >= n * n * layers) fell[name] = i;
    }
  }
}
const quiet = (s: GpuSolver3D) => ((s as unknown as { quietEpoch: number }).quietEpoch = -1);
console.log(`${n * n * layers} boxes and a lone box, ${lead} steps (${((performance.now() - t0) / 1000).toFixed(1)} s): pile asleep at step ${JSON.stringify(fell)}`);
for (const s of [asleep, oneAwake, noSleep]) console.log(JSON.stringify(await s.readSleep()));
if (fell.asleep === undefined || fell['one awake'] === undefined) throw new Error('the pile did not sleep');

const cases: Case[] = [
  { name: 'off', solver: off },
  { name: 'no sleep (on, nothing sleeps)', solver: noSleep },
  { name: 'one awake (on, a box awake)', solver: oneAwake },
  { name: 'asleep, encoded', solver: asleep, prepare: () => quiet(asleep) },
  { name: 'asleep, skipped', solver: asleep, prepare: () => asleep.readSleep() },
];

// Dispatches of one step each (the skipped case after a readSleep made it quiescent)
const counter = dispatchCounter(gpu);
const counts: Record<string, DispatchCount> = {};
for (const c of cases) {
  await c.prepare?.();
  counter.arm();
  c.solver.step();
  counts[c.name] = await counter.collect();
}
counter.restore();
await asleep.readSleep();

const samples: Record<string, number[]> = Object.fromEntries(cases.map((c) => [c.name, []]));
for (let r = 0; r < rounds; r++) {
  for (const c of cases) {
    for (let b = 0; b < 3; b++) {
      await c.prepare?.();
      await gpu.queue.onSubmittedWorkDone();
      const t = performance.now();
      for (let i = 0; i < per; i++) c.solver.step();
      await gpu.queue.onSubmittedWorkDone();
      samples[c.name].push((performance.now() - t) / per);
    }
  }
}
const median = (v: number[]) => [...v].sort((a, b) => a - b)[v.length >> 1];
const base = median(samples.off);
console.log(`\n| case | ms/step median | spread (min-max) | of off | dispatches | indirect (empty) | passes | sleep stage |`);
console.log(`|---|---|---|---|---|---|---|---|`);
for (const c of cases) {
  const v = samples[c.name];
  const d = counts[c.name];
  console.log(`| ${c.name} | ${median(v).toFixed(3)} | ${Math.min(...v).toFixed(3)}-${Math.max(...v).toFixed(3)} | ${(median(v) / base).toFixed(3)} | ${d.dispatches} | ${d.indirect} (${d.empty}) | ${d.computePasses} | ${d.byStage.sleep.dispatches} |`);
}
console.log(`\nskipped steps on the asleep solver: ${asleep.skippedSteps}`);
for (const s of [asleep, oneAwake, noSleep, off]) s.destroy();
