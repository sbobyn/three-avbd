// What the colour chain's empty spare colours cost a step (STE-3757, ranked change 2 of docs/FINDINGS.md 2026-12-05
// "What a 3D step costs whatever the scene holds"): measurement only, no solver change. Each iteration encodes one
// primal dispatch per colour below the colour cap, and the cap keeps spares above the colours in use (adaptColors), so
// a settled scene runs a few empty dispatches every iteration. Change 2 would run the spares as one dispatch instead.
//
// Method: three solvers of the scene, built alike, each with a lead-in of 60 steps (counters read and adapt() every 10),
// then the colour cap raised by 0, 3 and 6 and left there (no adapt while timed). The colouring takes the lowest free
// colour, so a higher cap only adds empty colours: one empty indirect dispatch an iteration each. The solvers are timed
// interleaved (rounds of 10 steps of each in turn, the order rotated, the GPU waited for every 10), then profiled
// (profileNextStep, 15 steps each). At the end their colours in use, clashes and an FNV-1a hash of their bodies and
// joints are compared: equal hashes show the raised caps added nothing but empty dispatches.
// Printed: dispatches a step (primal, empty), ms a step pipelined (medians), GPU solve and total (medians), the cost of
// one empty dispatch (the slope from +0 to +6, and to +3), and the projection below.
//
// Go/no-go, stated before the first run (2026-12-05): change 2 saves (empty primal dispatches an iteration at +0, less
// the one dispatch the spares would still take) × iterations a step. At the measured cost of one empty dispatch,
// that is the projected saving. GO if it is at least 3% of the step (pipelined, or GPU total) on the M4 Max or the
// M1 Pro; otherwise NO-GO on that machine. Within the spread counts as no gain: +6 slower than +0 in fewer than two of
// three rounds (paired: the solvers run next to each other) and the GPU totals within one tick of the timer (65.5 µs).
//
//   node --experimental-transform-types --no-warnings scripts/spare-colours.ts [--collapse <path>] [rounds]
//   The scene is three-destruction's bench/collapse-building.json, standing, 7 iterations, bodyCapacity 16384,
//   `spatialSort: false` (as their engine makes it); read in place from `--collapse <path>` or COLLAPSE_BUILDING, never
//   copied here. rounds: timed rounds of 10 steps (default 30).
import { execSync } from 'node:child_process';
import { readFileSync } from 'node:fs';
import { loadavg } from 'node:os';
import { dispatchCounter, type DispatchCount } from '../src/avbd3d/dispatch-count.ts';
import { GpuSolver3D, type StepProfile } from '../src/avbd3d/gpu/solver.ts';
import { toReference3D } from '../src/scene/reference3d.ts';
import { type SceneSpec3D, validateSceneSpec } from '../src/scene/spec.ts';
import { device, skip } from '../tests-gpu/device.ts';

if (!device) {
  console.log(`skipped: ${skip}`);
  process.exit(0);
}
const gpu: GPUDevice = device;
const args = process.argv.slice(2);
const at = args.indexOf('--collapse');
const collapsePath = at >= 0 ? args.splice(at, 2)[1] : process.env.COLLAPSE_BUILDING;
if (!collapsePath) {
  console.log('needs --collapse <collapse-building.json> or COLLAPSE_BUILDING');
  process.exit(1);
}
const ROUNDS = Number(args[0] ?? 30);
const ITERATIONS = 7;
const EXTRA = [0, 3, 6];
const GO = 0.03;
const info = gpu.adapterInfo;
console.log(`adapter: ${[info?.vendor, info?.architecture, info?.description].filter(Boolean).join(' · ') || 'unknown'}; timestamp-query ${gpu.features.has('timestamp-query')}`);

/** Other work on the machine: node GPU tests, benches or scripts (not this one), node test runners, the load. */
function otherWork(): string {
  const lines = execSync('ps -axo pid=,comm=,args=', { encoding: 'utf8' }).split('\n');
  const node = lines.filter((l) => {
    const [pid, comm] = l.trim().split(/\s+/);
    return Number(pid) !== process.pid && /(^|\/)node$/.test(comm ?? '');
  });
  const jobs = node.filter((l) => /tests-gpu\/|bench3d|bench2d|_bench\.ts|scripts\/[a-z0-9_-]+\.ts/.test(l)).length;
  const runners = node.filter((l) => / --test(-| |$)/.test(l)).length;
  return `${jobs} GPU jobs, ${runners} test runners, load ${loadavg()[0].toFixed(1)}`;
}

const { destruction: _, ...rest } = JSON.parse(readFileSync(collapsePath, 'utf8'));
const spec = validateSceneSpec(rest) as SceneSpec3D;

async function make(): Promise<GpuSolver3D> {
  const ref = toReference3D(spec);
  const solver = new GpuSolver3D(gpu, ref, { bodyCapacity: Math.max(16384, ref.bodies.length), spatialSort: false });
  Object.assign(solver.params, { dt: 1 / 60, iterations: ITERATIONS });
  for (let k = 1; k <= 60; k++) {
    solver.step();
    if (k % 10 === 0) solver.adapt(await solver.readCounters());
  }
  return solver;
}

async function count(s: GpuSolver3D): Promise<DispatchCount> {
  const counter = dispatchCounter(gpu);
  try {
    counter.arm();
    s.step();
    return await counter.collect();
  } finally {
    counter.restore();
  }
}

async function batch(s: GpuSolver3D, n: number): Promise<number> {
  await gpu.queue.onSubmittedWorkDone();
  const t0 = performance.now();
  for (let k = 1; k <= n; k++) {
    s.step();
    if (k % 10 === 0) await gpu.queue.onSubmittedWorkDone();
  }
  await gpu.queue.onSubmittedWorkDone();
  return (performance.now() - t0) / n;
}

function hash(a: Float32Array, h = 0x811c9dc5): number {
  const u = new Uint32Array(a.buffer, a.byteOffset, a.length);
  for (let i = 0; i < u.length; i++) h = Math.imul(h ^ u[i], 0x01000193) >>> 0;
  return h;
}

const median = (a: number[]) => [...a].sort((x, y) => x - y)[a.length >> 1];
const f = (x: number, d = 3) => x.toFixed(d);
const pct = (x: number) => `${(100 * x).toFixed(1)}%`;

console.log(`\n== spare colours: the collapse building, standing, ${ITERATIONS} iterations, the cap +${EXTRA.join(', +')} (other work: ${otherWork()})`);
const solvers: GpuSolver3D[] = [];
try {
  for (let i = 0; i < EXTRA.length; i++) solvers.push(await make());
  const base = solvers[0].colorCap;
  const counts: DispatchCount[] = [];
  for (let i = 0; i < EXTRA.length; i++) {
    solvers[i].colorCap = base + EXTRA[i];
    counts.push(await count(solvers[i]));
  }
  // Every solver has now taken the same steps (lead-in and one counted step): time them interleaved
  const pipe: number[][] = EXTRA.map(() => []);
  for (let r = 0; r < ROUNDS; r++) {
    for (let j = 0; j < EXTRA.length; j++) {
      const i = (j + r) % EXTRA.length;
      pipe[i].push(await batch(solvers[i], 10));
    }
  }
  const prof: StepProfile[][] = EXTRA.map(() => []);
  if (gpu.features.has('timestamp-query')) {
    for (let r = 0; r < 15; r++) {
      for (let i = 0; i < EXTRA.length; i++) {
        const got = new Promise<StepProfile>((done) => solvers[i].profileNextStep(done));
        solvers[i].step();
        prof[i].push(await got);
      }
    }
  }
  const ends: { colors: number; clashes: number; overflow: number; hash: number }[] = [];
  for (const s of solvers) {
    const c = await s.readCounters();
    ends.push({ colors: c.colors, clashes: c.clashes, overflow: c.overflow, hash: hash(await s.readJoints(), hash(await s.readBodies())) });
  }
  const ms = pipe.map(median);
  const solve = prof.map((p) => (p.length ? median(p.map((q) => q.solve)) : NaN));
  const total = prof.map((p) => (p.length ? median(p.map((q) => q.total)) : NaN));
  for (let i = 0; i < EXTRA.length; i++) {
    const d = counts[i], primal = d.byStage.primal;
    console.log(`  cap ${solvers[i].colorCap} (+${EXTRA[i]}): ${d.dispatches} dispatches a step, primal ${primal.dispatches} (${primal.empty} empty); pipelined ${f(ms[i])} ms/step (range ${f(Math.min(...pipe[i]))}-${f(Math.max(...pipe[i]))}); GPU solve ${f(solve[i])}, total ${f(total[i])} ms; at the end ${ends[i].colors} colours in use, ${ends[i].clashes} clashes, overflow ${ends[i].overflow}, state ${ends[i].hash.toString(16)}`);
  }
  const same = ends.every((e) => e.hash === ends[0].hash && e.colors === ends[0].colors);
  console.log(`  states and colours in use ${same ? 'equal: the raised caps added only empty dispatches' : 'DIFFER: a raised cap changed the colouring (the slope is not an empty dispatch alone)'}`);
  // The cost of one empty dispatch: the time each extra colour adds, over the dispatches it adds a step
  const added = (i: number) => counts[i].byStage.primal.dispatches - counts[0].byStage.primal.dispatches;
  const slope = (t: number[], i: number) => (t[i] - t[0]) / added(i);
  // Paired by round (the solvers ran next to each other): how often +6 was slower than +0
  const slower = pipe[2].filter((t, r) => t > pipe[0][r]).length;
  console.log(`  one empty dispatch, pipelined: ${f(1000 * slope(ms, 2), 2)} µs (+0 to +6, ${added(2)} added a step), ${f(1000 * slope(ms, 1), 2)} µs (+0 to +3); GPU total: ${f(1000 * slope(total, 2), 2)} µs, ${f(1000 * slope(total, 1), 2)} µs; GPU solve: ${f(1000 * slope(solve, 2), 2)} µs`);
  // Change 2's projection: the empty primal dispatches at +0, less the one the spares would still take, each iteration
  const emptyPerIteration = counts[0].byStage.primal.empty / ITERATIONS;
  const saved = Math.max(0, emptyPerIteration - 1) * ITERATIONS;
  const share = (t: number[]) => (saved * slope(t, 2)) / t[0];
  const sharePipe = share(ms), shareGpu = share(total);
  const avgPrimal = solve[0] / (counts[0].byStage.primal.dispatches + counts[0].byStage.dual.dispatches);
  console.log(`  change 2 would save ${f(saved, 0)} dispatches a step (${f(emptyPerIteration, 1)} empty an iteration, less 1): ${f(1000 * saved * slope(ms, 2), 0)} µs pipelined (${pct(sharePipe)} of the step), ${f(1000 * saved * slope(total, 2), 0)} µs GPU (${pct(shareGpu)})`);
  console.log(`  for scale: an average solve dispatch at +0 is ${f(1000 * avgPrimal, 1)} µs of GPU solve; if an empty one cost that much, the saving would be ${pct((saved * avgPrimal) / total[0])} of the GPU step (an upper bound)`);
  // Within the spread: +6 slower in fewer than two rounds of three, and the GPU totals within one tick of the timer
  const noise = slower < (2 * ROUNDS) / 3 && Math.abs(total[2] - total[0]) < 0.0655;
  const go = !noise && (sharePipe >= GO || shareGpu >= GO);
  console.log(`  +6 slower than +0 in ${slower} of ${ROUNDS} rounds; verdict on this machine: ${go ? 'GO' : 'NO-GO'} (threshold ${pct(GO)} of the step${noise ? '; the difference is within the spread' : ''})`);
  console.log(`  (other work after: ${otherWork()})`);
} finally {
  for (const s of solvers) s.destroy();
}
process.exit(0);
