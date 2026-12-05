// GPU sleeping payoff through the World (docs/SLEEPING_AND_DISPATCH_DESIGN.md §7 S3, STE-3332;
// FINDINGS 2026-12-03 "GPU sleeping through the World"): the step time of a settled box pile made
// with World.create({ sleep: true }) against the same pile without it. Three Worlds of one scene
// (the seeded pile of tests/helpers/sleep-scenes.ts, y up), each stepped by World.step with the
// World's own counter and sleep readbacks every 10 steps:
//
//   off           made without sleep (the default)
//   no sleep      made with sleep, every body allowSleep false: the stage's cost when nothing sleeps
//   asleep        made with sleep, the pile asleep: once the World's sleep read finds it quiescent,
//                 World.step encodes no solver step until something changes
//
// Timing: batches of `per` steps with the queue drained, interleaved across the Worlds over `rounds`
// rounds; per World the median ms per step and the spread (min-max of the batch means). Wall time
// on a shared GPU: run alone (pgrep -fl "bench3d|bench2d|tests-gpu" first).
//
//   node --experimental-transform-types --no-warnings scripts/sleep-world.ts [n layers] [rounds]

import { dispatchCounter, type DispatchCount } from '../src/avbd3d/dispatch-count.ts';
import { type Quat, World } from '../src/lib/index.ts';
import { device, skip } from '../tests-gpu/device.ts';
import { advance, assertFewHeld } from './held-guard.ts';

if (skip || !device) {
  console.log(`skipped: ${skip}`);
  process.exit(0);
}
const gpu = device;
const [n, layers] = [Number(process.argv[2] ?? 25), Number(process.argv[3] ?? 16)];
const rounds = Number(process.argv[4] ?? 5);
const per = 30;
const lead = 3600;
const count = n * n * layers;

/** tests/helpers/sleep-scenes.ts pile(s, n, layers, 1, 400) with y up: the same seeded sizes, places and turns. */
async function make(sleep: boolean): Promise<World> {
  const world = await World.create({ device: gpu, maxBodies: count + 1, ...(sleep ? { sleep: true } : {}) });
  world.addBox({ size: [400, 1, 400], position: [0, 0, 0], fixed: true });
  let state = 1;
  const rnd = (): number => ((state = (state * 1664525 + 1013904223) >>> 0) / 2 ** 32) * 2 - 1;
  for (let k = 0; k < layers; k++) for (let j = 0; j < n; j++) for (let i = 0; i < n; i++) {
    const size: [number, number, number] = [0.8 + 0.2 * rnd(), 0.6, 0.8 + 0.2 * rnd()];
    const position: [number, number, number] = [i * 1.2 + 0.2 * rnd(), 1 + k * 0.9, j * 1.2 + 0.2 * rnd()];
    const a = 0.3 * rnd();
    const rotation: Quat = [0, Math.sin(a / 2), 0, Math.cos(a / 2)];
    world.addBox({ size, position, rotation });
  }
  return world;
}

const off = await make(false);
const noSleep = await make(true);
const asleep = await make(true);
// (Applied at the first step's flush)
for (const b of noSleep.bodies) b.allowSleep = false;

const t0 = performance.now();
let fell = -1;
// In lockstep, waiting for the GPU every 10 steps (scripts/held-guard.ts advance), so the Worlds' counters readbacks
// land and storage grows after the pile is asleep too (STE-3746, 2026-12-04: until then only the sleep check waited);
// the sleep check every 30
for (let i = 30; i <= lead; i += 30) {
  await advance([off, noSleep, asleep], 30);
  if (fell < 0 && (await asleep.readSleep()).awake === 0) fell = i;
}
console.log(`${count} boxes, ${lead} steps (${((performance.now() - t0) / 1000).toFixed(1)} s): the pile asleep at step ${fell}`);
console.log('asleep:', JSON.stringify(await asleep.readSleep()));
console.log('no sleep:', JSON.stringify(await noSleep.readSleep()));
if (fell < 0) throw new Error('the pile did not sleep');

const cases: [string, World][] = [['off', off], ['on, nothing asleep', noSleep], ['on, all asleep', asleep]];

// Dispatches of one step each, ten steps into a batch (past any readback the batch starts with)
const counter = dispatchCounter(gpu);
const counts: Record<string, DispatchCount> = {};
for (const [name, w] of cases) {
  for (let i = 0; i < 10; i++) w.step();
  await gpu.queue.onSubmittedWorkDone();
  counter.arm();
  w.step();
  counts[name] = await counter.collect();
}
counter.restore();

const samples: Record<string, number[]> = Object.fromEntries(cases.map(([name]) => [name, []]));
const skippedBefore = asleep.solver.skippedSteps;
let asleepSteps = 0;
for (let r = 0; r < rounds; r++) {
  for (const [name, w] of cases) {
    for (let b = 0; b < 3; b++) {
      await gpu.queue.onSubmittedWorkDone();
      const t = performance.now();
      for (let i = 0; i < per; i++) w.step();
      await gpu.queue.onSubmittedWorkDone();
      samples[name].push((performance.now() - t) / per);
      if (w === asleep) asleepSteps += per;
    }
  }
}
const median = (v: number[]) => [...v].sort((a, b) => a - b)[v.length >> 1];
const base = median(samples.off);
console.log(`\n| World | ms/step median | spread (min-max) | of off | dispatches | indirect (empty) | passes |`);
console.log(`|---|---|---|---|---|---|---|`);
for (const [name] of cases) {
  const v = samples[name];
  const d = counts[name];
  console.log(`| ${name} | ${median(v).toFixed(3)} | ${Math.min(...v).toFixed(3)}-${Math.max(...v).toFixed(3)} | ${(median(v) / base).toFixed(3)} | ${d.dispatches} | ${d.indirect} (${d.empty}) | ${d.computePasses} |`);
}
console.log(`\nasleep World: ${asleep.solver.skippedSteps - skippedBefore} of ${asleepSteps} timed steps not encoded`);
// Held steps, each World's: more than 1% fails the run (the timings would include them)
for (const [name, w] of cases) {
  const h = await assertFewHeld(w, { share: 0.01, label: name });
  console.log(`${name}: ${h.held} of ${h.step} steps held`);
}
for (const w of [off, noSleep, asleep]) w.destroy();
