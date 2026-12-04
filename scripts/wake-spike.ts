// The step on which a large part of a mostly-asleep World wakes (STE-3332, after S6's direct encodings,
// docs/SLEEPING_AND_DISPATCH_DESIGN.md §7). `count` unit boxes fall asleep on a fixed ground, then about
// `n` of them wake at once, either
// - `drop`: n of them form one island (a carpet of boxes side by side; the rest in columns of 5, each
//   column its own island), and a box falling from 30 m from the start (allowSleep false) lands on the
//   carpet's corner at step 143-144: the whole island wakes by contact on the GPU, between the host's readbacks; or
// - `wake`: all are in columns of 5, and the host calls wake() on n of them at step 150.
// Counters are read back and adapted every 10 steps (the World's cadence). Every step is timed to the
// queue's completion (step() then onSubmittedWorkDone); reported: the median step before the wake, the
// worst step after it and where, the mean step from the wake to the next readback (the steps a count
// from before the wake encodes) and the mean of the 60 steps after that. Configurations:
// `indirect` (the default encoding), `direct` (directPrimal with sleep, as a sleep World encodes, its
// gated sleep passes at SLEEP_GATED_WORKGROUPS) and `direct@N` (the gated cap at N workgroups). A hash of
// every body's pose and velocity words at the end shows the configurations agree to the bit.
// Run alone on the GPU (pgrep -fl "bench3d|bench2d|tests-gpu" first).
//
//   node --experimental-transform-types --no-warnings scripts/wake-spike.ts [count] [drop|wake] [n...] [-- cfg...]

import { createHash } from 'node:crypto';
import { GpuSolver3D } from '../src/avbd3d/gpu/solver.ts';
import { Rigid } from '../src/avbd3d/ref/body.ts';
import { defaultSleep } from '../src/avbd3d/ref/sleep.ts';
import { Solver } from '../src/avbd3d/ref/solver.ts';
import { device, skip } from '../tests-gpu/device.ts';

if (skip || !device) {
  console.log(`skipped: ${skip}`);
  process.exit(0);
}
const gpu = device;
const args = process.argv.slice(2);
const split = args.indexOf('--');
const head = split < 0 ? args : args.slice(0, split);
const count = Number(head[0] ?? 100_000);
const mode = (head[1] ?? 'drop') as 'drop' | 'wake';
const ns = head.length > 2 ? head.slice(2).map(Number) : [1, 1000, 50_000];
const cfgs = split < 0 ? ['indirect', 'direct', 'direct@4096'] : args.slice(split + 1);
const COLUMN = 5;
const STEPS = 300;
const WAKE_AT = 150;

function scene(n: number): { s: Solver; columnBodies: number[] } {
  const s = new Solver();
  new Rigid(s, [600, 600, 1], 0, 0.5, [0, 0, 0]);
  const carpet = mode === 'drop' ? n : 0;
  const columns = Math.ceil((count - carpet) / COLUMN);
  const side = Math.ceil(Math.sqrt(columns));
  const columnBodies: number[] = [];
  let made = 0;
  for (let c = 0; c < columns; c++) {
    const [x, y] = [(c % side) * 2 - side, Math.floor(c / side) * 2 - side];
    for (let i = 0; i < COLUMN && made < count - carpet; i++, made++) {
      columnBodies.push(s.bodies.length);
      new Rigid(s, [1, 1, 1], 1, 0.5, [x, y, 1 + i]);
    }
  }
  if (mode === 'drop') {
    // The carpet beyond the columns: boxes side by side (one island), then the box that lands on its corner
    const row = Math.ceil(Math.sqrt(carpet));
    const x0 = side + 10;
    for (let k = 0; k < carpet; k++) new Rigid(s, [1, 1, 1], 1, 0.5, [x0 + (k % row), Math.floor(k / row) - row / 2, 1]);
    new Rigid(s, [1, 1, 1], 1, 0.5, [x0, -row / 2, 30]);
  }
  return { s, columnBodies };
}

interface Result {
  before: number;
  worst: number;
  worstAt: number;
  window: number;
  after: number;
  awake: string;
  hash: string;
}

async function run(cfg: string, n: number): Promise<Result> {
  const { s, columnBodies } = scene(n);
  const direct = cfg.startsWith('direct');
  const g = new GpuSolver3D(gpu, s, { sleep: defaultSleep(), ...(direct ? { directPrimal: true } : {}) });
  const cap = cfg.includes('@') ? Number(cfg.split('@')[1]) : null;
  if (cap !== null) (g as unknown as { sleepStage: { gatedCap: number } }).sleepStage.gatedCap = cap;
  if (mode === 'drop') g.setAllowSleep([g.gpuIndex(s.bodies.length - 1)], false);
  const times: number[] = [];
  const awake: string[] = [];
  for (let i = 1; i <= STEPS; i++) {
    if (mode === 'wake' && i === WAKE_AT) g.wake(columnBodies.slice(0, n).map((k) => g.gpuIndex(k)));
    await gpu.queue.onSubmittedWorkDone();
    const t = performance.now();
    g.step();
    await gpu.queue.onSubmittedWorkDone();
    times.push(performance.now() - t);
    if (i % 10 === 0) {
      g.adapt(await g.readCounters());
      if (i >= 120 && i <= 200) awake.push(`${i}:${(await g.readSleep()).awake}`);
    }
  }
  const words = new Uint32Array((await g.readBodies()).buffer);
  const hash = createHash('sha256').update(words).digest('hex').slice(0, 12);
  g.destroy();
  const quietSteps = times.slice(80, 120).sort((x, y) => x - y);
  const before = quietSteps[quietSteps.length >> 1];
  let worst = 0;
  let worstAt = 0;
  for (let i = 120; i < STEPS; i++) if (times[i] > worst) [worst, worstAt] = [times[i], i + 1];
  // The stale window: from the wake (the box lands at step 143-144; wake() at WAKE_AT) to the next readback
  const [from, to] = mode === 'drop' ? [141, 150] : [WAKE_AT, WAKE_AT + 10];
  const mean = (a: number[]) => a.reduce((x, y) => x + y, 0) / a.length;
  const window = mean(times.slice(from - 1, to));
  const after = mean(times.slice(to, to + 60));
  if (process.env.DUMP) console.log(cfg, times.map((t, i) => `${i + 1}:${t.toFixed(1)}`).filter((_, i) => times[i] > 3 * before).join(' '));
  return { before, worst, worstAt, window, after, awake: awake.join(' '), hash };
}

console.log(`${count} boxes in columns of ${COLUMN}, ${mode}; ms per step to completion, readback every 10 steps\n`);
console.log('| n | config | median step before | worst step after | at step | mean, wake to readback | mean, 60 steps after | awake (step:count) | poses hash |');
console.log('|---|---|---|---|---|---|---|---|---|');
for (const n of ns) {
  for (const cfg of cfgs) {
    const r = await run(cfg, n);
    console.log(`| ${n} | ${cfg} | ${r.before.toFixed(3)} | ${r.worst.toFixed(3)} | ${r.worstAt} | ${r.window.toFixed(3)} | ${r.after.toFixed(3)} | ${r.awake} | ${r.hash} |`);
  }
}
process.exit(0);
