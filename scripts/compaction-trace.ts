// Per-step trace of rotatingCompaction's cost (STE-3748): two copies of each scene of ./compaction-scenes.ts, the
// default (A) and the option (D), or with --control the default twice (A and A', an A/A control under the same
// conditions). The copies settle together, then step interleaved (the order alternating each step) over `rounds`
// windows of `window` steps, each step timed to the queue's completion. Each step records time, colours in use, the
// cap and Jones-Plassmann rounds it ran with, and pending bodies. Per scene: each window's medians and their ratio,
// the worst step of each copy, the steps over 3× the copy's median, and the other GPU processes at the start and end.
// Written for scripts/quiet-slot.ts (docs/FINDINGS.md "Colour compaction with a re-hashed priority" lists the bounds
// it is owed); numbers mean something only on a quiet GPU. M4 Max only; not a claim for an M1 or a GTX 1080.
//
//   node --experimental-transform-types --no-warnings scripts/compaction-trace.ts [--scenes prefix,...] [--rounds 3]
//     [--window 100] [--settle n] [--tiny] [--control] [--json file]
//
// --tiny makes each scene at a few hundred bodies and --settle overrides the settle steps: a dry run, not numbers.

import { execSync } from 'node:child_process';
import { writeFileSync } from 'node:fs';
import type { GpuSolver3D } from '../src/avbd3d/gpu/solver.ts';
import { device, skip } from '../tests-gpu/device.ts';
import { compactionScenes } from './compaction-scenes.ts';

if (skip || !device) {
  console.log(`skipped: ${skip}`);
  process.exit(0);
}
const gpu = device;
const arg = (name: string) => { const i = process.argv.indexOf(name); return i < 0 ? undefined : process.argv[i + 1]; };
const flag = (name: string) => process.argv.includes(name);
const only = arg('--scenes')?.split(',');
const ROUNDS = Number(arg('--rounds') ?? 3);
const WINDOW = Number(arg('--window') ?? 100);
const SETTLE = arg('--settle') === undefined ? undefined : Number(arg('--settle'));
const TINY = flag('--tiny');
const CONTROL = flag('--control');
const JSON_OUT = arg('--json');
const median = (v: number[]) => [...v].sort((a, b) => a - b)[v.length >> 1];
const others = () => { try { return Number(execSync("pgrep -f 'node.*(--test|bench)' | wc -l").toString().trim()); } catch { return NaN; } };
const internals = (s: GpuSolver3D) => s as unknown as { colorRounds: number; colorCap: number };
const second = CONTROL ? "A'" : 'D';

interface Step { ms: number; colours: number; cap: number; rounds: number; pending: number }
const results: object[] = [];
for (const scene of compactionScenes(gpu)) {
  if (only && !only.some((o) => scene.name.startsWith(o))) continue;
  const othersAtStart = others();
  const t0 = performance.now();
  const make = TINY ? scene.tiny : scene.make;
  const sims = [await make(false), await make(!CONTROL)];
  const settle = SETTLE ?? scene.settle;
  let step = 0;
  for (; step < settle; step++) {
    for (const s of sims) s.step();
    for (const s of sims) await s.after(step + 1);
  }
  const steps: Step[][][] = [];
  for (let r = 0; r < ROUNDS; r++) {
    const round: Step[][] = [[], []];
    for (let s = 1; s <= WINDOW; s++) {
      step++;
      for (const k of (s + r) % 2 ? [0, 1] : [1, 0]) {
        const sv = sims[k].solver;
        const cap = internals(sv).colorCap, rounds = internals(sv).colorRounds;
        await gpu.queue.onSubmittedWorkDone();
        const t = performance.now();
        sims[k].step();
        await gpu.queue.onSubmittedWorkDone();
        const ms = performance.now() - t;
        const c = await sv.readCounters();
        round[k].push({ ms, colours: c.colors, cap, rounds, pending: c.clashes });
      }
      for (const sim of sims) await sim.after(step);
    }
    steps.push(round);
  }
  const othersAtEnd = others();
  const copy = (k: number) => {
    const all = steps.flatMap((round) => round[k]);
    const med = median(all.map((x) => x.ms));
    return {
      label: k === 0 ? 'A' : second,
      medianMs: med,
      roundMedianMs: steps.map((round) => median(round[k].map((x) => x.ms))),
      worstMs: Math.max(...all.map((x) => x.ms)),
      spikesOver3xMedian: all.filter((x) => x.ms > 3 * med).length,
      colours: [Math.min(...all.map((x) => x.colours)), Math.max(...all.map((x) => x.colours))],
      stepsWithPending: all.filter((x) => x.pending > 0).length,
      capChanges: all.filter((x, i) => i > 0 && x.cap !== all[i - 1].cap).length,
      roundsChanges: all.filter((x, i) => i > 0 && x.rounds !== all[i - 1].rounds).length,
      steps: all,
    };
  };
  const a = copy(0), b = copy(1);
  const roundRatios = a.roundMedianMs.map((m, i) => b.roundMedianMs[i] / m);
  const row = {
    scene: scene.name, tiny: TINY, control: CONTROL, bodies: sims[0].solver.bodyCount, settle, rounds: ROUNDS, window: WINDOW,
    settleAndWindowsSeconds: (performance.now() - t0) / 1000, othersAtStart, othersAtEnd,
    ratioMedianOfRounds: median(roundRatios), roundRatios, worstRatio: b.worstMs / a.worstMs, copies: [a, b],
  };
  results.push(row);
  console.log(`${scene.name}${TINY ? ' (tiny)' : ''}: ${row.bodies} bodies; ${second} ÷ A ${row.ratioMedianOfRounds.toFixed(3)} (rounds ${roundRatios.map((x) => x.toFixed(3)).join(' ')}); worst A ${a.worstMs.toFixed(2)} ms, ${second} ${b.worstMs.toFixed(2)} ms (${row.worstRatio.toFixed(2)}×); spikes over 3× median A ${a.spikesOver3xMedian}, ${second} ${b.spikesOver3xMedian}; colours A ${a.colours.join('-')}, ${second} ${b.colours.join('-')}; other GPU processes ${othersAtStart}, ${othersAtEnd}`);
  for (const s of sims) s.destroy();
}
if (JSON_OUT) writeFileSync(JSON_OUT, JSON.stringify({ script: 'scripts/compaction-trace.ts', argv: process.argv.slice(2), results }, null, 1));
process.exit(0);
