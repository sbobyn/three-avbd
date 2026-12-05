// Colours in use and step time after a sleeping pile wakes, kept colours against colouring afresh (STE-3738,
// docs/FINDINGS.md 2026-12-04). One seeded pile of 10,000 boxes (25 × 25 × 16) on a fixed ground.
// - Baseline: the same pile never asleep, in a World without sleep and in a sleep World with allowSleep off
//   for every body (same modules as the kept-colours World). Colours in use, the cap and the median of the
//   10 steps up to step 3,400 (where the saved state below is taken) and 20-200 steps later.
// - After a wake: the pile settles asleep in a sleep World and is saved 30 steps later. Each round restores it
//   into two sleep Worlds; one keeps the colours the pile fell asleep with (the default since #284), the
//   other's colour words are set to none, which is what a wake coloured afresh starts from (#278's behaviour
//   for the woken bodies: a sleeping body's colour is ignored by its awake neighbours either way). Both are
//   woken and stepped alternately for 500 steps, each step timed to the queue's completion. Reported at 20,
//   50, 100, 200 and 500 steps: colours in use, awake bodies and the median of the 10 steps up to it.
//   `sleep` lets the woken pile fall asleep again; `awake` turns allowSleep off after the restore.
// M4 Max numbers in FINDINGS; nothing here is a claim for an M1 or a GTX 1080. Run alone on the GPU
// (the other GPU test processes are counted at the start and end).
//
//   node --experimental-transform-types --no-warnings scripts/sleep-wake-colours.ts [baseline|wake] [rounds]

import { execSync } from 'node:child_process';
import { NO_COLOR } from '../src/core/gpu-layout.ts';
import { type Quat, World } from '../src/lib/index.ts';
import { device, skip } from '../tests-gpu/device.ts';

if (skip || !device) {
  console.log(`skipped: ${skip}`);
  process.exit(0);
}
const gpu = device;
const only = process.argv[2];
const ROUNDS = Number(process.argv[3] ?? 5);
const N = 25, L = 16, SAVE_AT = 3400, AT = [20, 50, 100, 200, 500];

const make = async (sleep: boolean) => {
  const world = await World.create({ device: gpu, maxBodies: N * N * L + 2, sleep, storage: { growth: 'adaptive', perBody: { pairs: 6, manifolds: 4, contacts: 12 } } });
  world.addBox({ size: [400, 1, 400], position: [0, 0, 0], fixed: true });
  let state = 1;
  const rnd = (): number => ((state = (state * 1664525 + 1013904223) >>> 0) / 2 ** 32) * 2 - 1;
  for (let k = 0; k < L; k++) for (let j = 0; j < N; j++) for (let i = 0; i < N; i++) {
    const a = 0.3 * rnd();
    world.addBox({ size: [0.8 + 0.2 * rnd(), 0.6, 0.8 + 0.2 * rnd()], position: [i * 1.2 + 0.2 * rnd(), 1 + k * 0.9, j * 1.2 + 0.2 * rnd()], rotation: [0, Math.sin(a / 2), 0, Math.cos(a / 2)] as Quat });
  }
  return world;
};
// Yield after every step so the World's readbacks land (its colour adaptation runs on them)
const pause = () => new Promise((r) => setTimeout(r, 0));
const median = (v: number[]) => [...v].sort((a, b) => a - b)[v.length >> 1];
const cap = (w: World) => (w.solver as unknown as { colorCap: number }).colorCap;
const timed = async (w: World) => {
  await gpu.queue.onSubmittedWorkDone();
  const t = performance.now();
  w.step();
  await gpu.queue.onSubmittedWorkDone();
  const ms = performance.now() - t;
  await pause();
  return ms;
};
const others = () => { try { return execSync("pgrep -f 'node.*(--test|bench)' | wc -l").toString().trim(); } catch { return '0'; } };
const all = (w: World) => Array.from({ length: w.solver.bodyCount }, (_, i) => i);

console.log(`other GPU test processes at start: ${others()}`);
if (only !== 'wake') {
  for (const [label, sleep] of [['no sleep', false], ['sleep, allowSleep off', true]] as const) {
    const w = await make(sleep);
    // The bodies reach the solver with the first step
    w.step();
    let steps = 1;
    await pause();
    if (sleep) w.solver.setAllowSleep(all(w), false);
    const row: string[] = [];
    for (const at of [0, ...AT.slice(0, 4)]) {
      while (steps < SAVE_AT + at - 10) { w.step(); steps++; await pause(); }
      const ms: number[] = [];
      for (let s = 0; s < 10; s++) { ms.push(await timed(w)); steps++; }
      const c = await w.solver.readCounters();
      row.push(`+${at}: ${c.colors} colours, cap ${cap(w)}, ${median(ms).toFixed(2)} ms`);
    }
    if (sleep) row.unshift(`awake ${(await w.solver.readSleep()).awake}`);
    console.log(`baseline, ${label} (step ${SAVE_AT} + n): ${row.join('; ')}`);
    w.destroy();
  }
}
if (only !== 'baseline') {
  const K = await make(true);
  let n = 0;
  for (; n < 6000; n++) { K.step(); await pause(); if (n % 10 === 9 && (await K.solver.readSleep()).awake === 0) break; }
  for (let q = 0; q < 30; q++) { K.step(); await pause(); }
  const snap = await K.save();
  const A = await make(true);
  console.log(`asleep whole at step ${n + 1}; saved at step ${n + 31}, cap ${cap(K)}`);
  type Row = { colours: number[]; awake: number[]; ms: number[] };
  for (const mode of ['sleep', 'awake'] as const) {
    const rows: Record<'kept' | 'afresh', Row[]> = { kept: [], afresh: [] };
    for (let r = 0; r < ROUNDS; r++) {
      await K.restore(snap);
      await A.restore(snap);
      gpu.queue.writeBuffer((A.solver as unknown as { storage: { colorBuffer: GPUBuffer } }).storage.colorBuffer, 0, new Uint32Array(A.solver.bodyCount).fill(NO_COLOR));
      K.solver.wakeAll();
      A.solver.wakeAll();
      if (mode === 'awake') { K.solver.setAllowSleep(all(K), false); A.solver.setAllowSleep(all(A), false); }
      const k: number[] = [], a: number[] = [];
      const rk: Row = { colours: [], awake: [], ms: [] }, ra: Row = { colours: [], awake: [], ms: [] };
      for (let s = 1; s <= 500; s++) {
        if ((r + s) % 2 === 0) { k.push(await timed(K)); a.push(await timed(A)); } else { a.push(await timed(A)); k.push(await timed(K)); }
        if (!AT.includes(s)) continue;
        for (const [w, row, t] of [[K, rk, k], [A, ra, a]] as const) {
          row.colours.push((await w.solver.readCounters()).colors);
          row.awake.push((await w.solver.readSleep()).awake);
          row.ms.push(median(t.slice(s - 10, s)));
        }
      }
      rows.kept.push(rk);
      rows.afresh.push(ra);
    }
    for (const key of ['kept', 'afresh'] as const) {
      const line = AT.map((at, i) => {
        const cs = [...new Set(rows[key].map((x) => x.colours[i]))].join('/');
        return `${at}: ${cs} colours, ${median(rows[key].map((x) => x.awake[i]))} awake, ${median(rows[key].map((x) => x.ms[i])).toFixed(2)} ms`;
      }).join('; ');
      console.log(`${mode}, ${key}: ${line}`);
    }
    const ratio = AT.map((at, i) => `${at}: ${median(rows.kept.map((x, r) => x.ms[i] / rows.afresh[r].ms[i])).toFixed(3)}`).join('; ');
    console.log(`${mode}, kept ÷ afresh (median over ${ROUNDS} rounds of the 10-step medians): ${ratio}`);
  }
  K.destroy();
  A.destroy();
}
console.log(`other GPU test processes at end: ${others()}`);
process.exit(0);
