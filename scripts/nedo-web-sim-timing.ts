// Timing for the NeDO-Web-Sim benchmark scenes on our side (STE-3774; scripts/nedo-web-sim-ball.ts and
// scripts/nedo-web-sim-cloth.ts). Two ways of timing, both after a warm-up that is not timed:
//
//   timeline  The whole timeline in frames of `perFrame` steps, waiting for the GPU after each frame (as a page's
//             animation frame is paced; adaptive contact storage grows only when a counters readback lands, so a
//             frame must end before the next). One sample a frame: its wall time over its steps (ms/step).
//   window    Their timing (NeDO-Web-Sim tests/browser/benchmark.spec.ts at v0.3.0): step(warm-up) and a wait, then
//             `steps` steps in frames of `perFrame` back to back with no wait, then one wait; total over steps.
//
// Wall time with performance.now() on headless Dawn; no readbacks inside a timed span. An optional quiet lock (a file
// that only one GPU timing holds at a time) and a wait until no other node GPU process runs keep other work off the
// GPU; what was running beside is recorded either way. M4 Max only: nothing here is a claim for other machines.

import { execSync } from 'node:child_process';
import { existsSync, unlinkSync, writeFileSync } from 'node:fs';
import type { World } from '../src/lib/index.ts';

export const median = (xs: readonly number[]) => quantile(xs, 0.5);
/** The q-quantile by nearest rank. */
export function quantile(xs: readonly number[], q: number): number {
  if (xs.length === 0) return Number.NaN;
  const s = xs.slice().sort((a, b) => a - b);
  return s[Math.min(s.length - 1, Math.max(0, Math.ceil(q * s.length) - 1))];
}

/**
 * Other node processes that use the GPU (tests, benches, scripts), by script name. Left out: this script's siblings
 * (scripts/nedo-web-sim-*) and any process using under 1% CPU (an idle waiter for the same lock: counting each other,
 * two waiters would wait forever).
 */
export function otherGpuWork(self: string): string[] {
  try {
    return execSync('ps -axo pid=,pcpu=,command=', { encoding: 'utf8' }).split('\n')
      .filter((l) => Number(l.trim().split(/\s+/)[1]) >= 1 && /node( |$)/.test(l) && /gpu\.test|bench[23]d|scripts\/|vitest|playwright/.test(l) && !l.includes(self) && !/scripts\/nedo-web-sim-/.test(l) && Number(l.trim().split(/\s+/)[0]) !== process.pid)
      .map((l) => (l.match(/[\w.-]+\.ts\b/g) ?? []).slice(0, 2).join(' ')).filter(Boolean);
  } catch {
    return [];
  }
}

const sleep = (ms: number) => new Promise((resolve) => setTimeout(resolve, ms));

/**
 * Take the quiet lock at `path` (wait while it exists, then create it) once no other node GPU process runs; returns
 * the release. The lock is removed on exit too.
 */
export async function takeQuietLock(path: string, self: string, log: (line: string) => void = console.log): Promise<() => void> {
  let said = false;
  for (;;) {
    const beside = otherGpuWork(self);
    if (!existsSync(path) && beside.length === 0) {
      try {
        writeFileSync(path, `${process.pid} ${self} ${new Date().toISOString()}\n`, { flag: 'wx' });
        break;
      } catch { /* taken between the check and the write: wait again */ }
    }
    if (!said) { log(`waiting for the GPU: ${existsSync(path) ? 'quiet lock held' : ''} ${beside.join(', ')}`.trim()); said = true; }
    await sleep(2000);
  }
  let held = true;
  const release = () => { if (held) { held = false; try { unlinkSync(path); } catch { /* already gone */ } } };
  process.once('exit', release);
  for (const signal of ['SIGINT', 'SIGTERM'] as const) process.once(signal, () => { release(); process.exit(130); });
  return release;
}

export interface TimelineTiming {
  /** ms/step of each timed frame. */
  samples: number[];
  /** Steps stepped before timing. */
  warmup: number;
  perFrame: number;
}

/** Step `warmup` steps and wait, then time frames of `perFrame` steps up to `total` steps, waiting after each frame. `before(step)` runs before each step (scripted motion). */
export async function timeTimeline(world: World, device: GPUDevice, total: number, options: { warmup: number; perFrame: number; before?: (step: number) => void }): Promise<TimelineTiming> {
  const { warmup, perFrame, before } = options;
  const stepOnce = () => { before?.(world.stepCount); world.step(); };
  for (let k = 0; k < warmup; k++) stepOnce();
  await device.queue.onSubmittedWorkDone();
  const samples: number[] = [];
  while (world.stepCount < total) {
    const n = Math.min(perFrame, total - world.stepCount);
    const t0 = performance.now();
    for (let k = 0; k < n; k++) stepOnce();
    await device.queue.onSubmittedWorkDone();
    samples.push((performance.now() - t0) / n);
  }
  if (world.error) throw world.error;
  return { samples, warmup, perFrame };
}

/** Their window: `warmup` steps and a wait, then `steps` steps in frames of `perFrame` with no wait between, one wait; ms/step. */
export async function timeWindow(world: World, device: GPUDevice, options: { warmup: number; steps: number; perFrame: number }): Promise<number> {
  for (let k = 0; k < options.warmup; k++) world.step();
  await device.queue.onSubmittedWorkDone();
  const t0 = performance.now();
  for (let f = 0; f < options.steps / options.perFrame; f++) for (let k = 0; k < options.perFrame; k++) world.step();
  await device.queue.onSubmittedWorkDone();
  const ms = (performance.now() - t0) / options.steps;
  if (world.error) throw world.error;
  return ms;
}

/** Median and p95 over all samples of all runs, and the per-run medians' range. */
export function summarise(runs: readonly TimelineTiming[]) {
  const all = runs.flatMap((r) => r.samples);
  const medians = runs.map((r) => median(r.samples));
  const round = (v: number) => Number(v.toFixed(3));
  return { runs: runs.length, samples: all.length, median: round(median(all)), p95: round(quantile(all, 0.95)), runMedians: medians.map(round), runMedianRange: [round(Math.min(...medians)), round(Math.max(...medians))] };
}

export function adapterLine(device: GPUDevice): string {
  const info = device.adapterInfo;
  return [info?.vendor, info?.architecture, info?.description].filter(Boolean).join(' · ') || 'unknown';
}
