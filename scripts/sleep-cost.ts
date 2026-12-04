// What sleeping costs per step when nothing sleeps (STE-3332; docs/FINDINGS.md 2026-12-04 "defaultSleep
// adopts spinners"): the scale showcase's pile (examples/showcase-scale-scene.ts, spheres and boxes),
// settled, in five Worlds of one scene, every body allowSleep false in those made with sleep:
//
//   off               made without sleep (the default)
//   off, events       without sleep, every body reportContacts: the contact-event passes alone
//   sleep, no spin    sleep: defaultSleep() without spinners: the sleep stage when nothing sleeps
//   sleep: true       defaultSleep() (spinners 0.5): the spinner test in sleepTally
//   sleep: true, ev.  and every body reportContacts: with sleep, the contact watch adds S4's held-pairs
//                     pass (holdNote, holdCarry)
//
// Timing: batches of `per` steps with the queue drained, interleaved across the Worlds over `rounds`
// rounds; per World the median ms per step and the spread (min-max of the batch means), and one step's
// dispatches. Wall time on a shared GPU: run alone (pgrep -fl "bench3d|bench2d|tests-gpu" first).
//
//   node --experimental-transform-types --no-warnings scripts/sleep-cost.ts [count] [rounds]

import { dispatchCounter, type DispatchCount } from '../src/avbd3d/dispatch-count.ts';
import { defaultSleep } from '../src/avbd3d/ref/sleep.ts';
import { World, type WorldOptions } from '../src/lib/index.ts';
import { buildScale, scaleLayout, worldOptions } from '../examples/showcase-scale-scene.ts';
import { device, skip } from '../tests-gpu/device.ts';

if (skip || !device) {
  console.log(`skipped: ${skip}`);
  process.exit(0);
}
const gpu = device;
const count = Number(process.argv[2] ?? 1000);
const rounds = Number(process.argv[3] ?? 7);
const per = 30;
const lead = 1200;

async function make(sleep: WorldOptions['sleep'] | undefined, events: boolean): Promise<World> {
  const world = await World.create({ device: gpu, ...worldOptions(scaleLayout(count)), ...(sleep ? { sleep } : {}) });
  const bodies = buildScale(world, count).fill();
  for (const b of bodies) {
    if (sleep) b.allowSleep = false;
    if (events) b.reportContacts = true;
  }
  return world;
}

const cases: [string, World][] = [
  ['off', await make(undefined, false)],
  ['off, events', await make(undefined, true)],
  ['sleep, no spinners', await make({ ...defaultSleep(), spinners: undefined }, false)],
  ['sleep: true', await make(true, false)],
  ['sleep: true, events', await make(true, true)],
];

// Settle (yielding every 10 steps, so contact storage grows and no step is held)
const t0 = performance.now();
for (let i = 1; i <= lead; i++) {
  for (const [, w] of cases) w.step();
  if (i % 10 === 0) await gpu.queue.onSubmittedWorkDone();
}
for (const [name, w] of cases) {
  await w.read();
  if (w.sleepStats) console.log(`${name}: ${JSON.stringify(await w.readSleep())}`);
  if (w.contactStorage.heldSteps) console.log(`${name}: ${w.contactStorage.heldSteps} steps held while settling`);
}
console.log(`${count} bodies, ${lead} steps to settle (${((performance.now() - t0) / 1000).toFixed(1)} s)`);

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
for (let r = 0; r < rounds; r++) {
  for (const [name, w] of cases) {
    for (let b = 0; b < 3; b++) {
      await gpu.queue.onSubmittedWorkDone();
      const t = performance.now();
      for (let i = 0; i < per; i++) w.step();
      await gpu.queue.onSubmittedWorkDone();
      samples[name].push((performance.now() - t) / per);
    }
  }
}
const median = (v: number[]) => [...v].sort((a, b) => a - b)[v.length >> 1];
const base = median(samples.off);
console.log(`\n| World (${count} bodies) | ms/step median | spread (min-max) | of off | dispatches | indirect (empty) | passes |`);
console.log(`|---|---|---|---|---|---|---|`);
for (const [name] of cases) {
  const v = samples[name];
  const d = counts[name];
  console.log(`| ${name} | ${median(v).toFixed(3)} | ${Math.min(...v).toFixed(3)}-${Math.max(...v).toFixed(3)} | ${(median(v) / base).toFixed(3)} | ${d.dispatches} | ${d.indirect} (${d.empty}) | ${d.computePasses} |`);
}
for (const [name, w] of cases) {
  const r = w.sleepStats ? await w.readSleep() : null;
  if (r && r.sleeping) console.log(`${name}: ${r.sleeping} asleep (expected none)`);
  if (w.contactStorage.heldSteps) console.log(`${name}: ${w.contactStorage.heldSteps} steps held in all`);
  w.destroy();
}
