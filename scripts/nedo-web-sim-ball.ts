// NeDO-Web-Sim's squishy ball on our side (STE-3774; examples/nedo-web-sim-ball-scene.ts states what is theirs and
// what differs): the time a step takes and the report's tet quality metrics, headless on Dawn. M4 Max only; nothing
// here is a claim for the M1 or the GTX 1080. Their code is not run: their published numbers (THEIRS.published) are
// from an Apple M5 and predate v0.3.0's last commits.
//
// For each iteration count:
//   quality   one run of the 2 s timeline, read back every step: no NaN, inverted tets, volume, the centre's fall at
//             0.15 s against damped free fall, touchdown against the analytic time, deepest point under the plane,
//             most squashed height, the first rebound, the state at 2 s, held steps and overflow.
//   timeline  `--runs` runs (default 5) of the whole timeline after a 10-step warm-up (their warm-up; untimed), frames
//             of 5 steps (one 60 Hz frame at 300 Hz), the GPU waited after each frame: median and p95 ms/step over
//             all frames of all runs, and the runs' medians.
//   window    `--runs` runs of their timed window (10 steps, wait, 60 steps back to back, wait), for their numbers.
// One untimed run first warms the pipeline cache. With --lock <file>, takes the GPU quiet lock first.
//
// Run: node --experimental-transform-types --no-warnings scripts/nedo-web-sim-ball.ts [--iterations 5,10,20]
//      [--runs 5] [--lock <file>] [--json <file>]
import { writeFileSync } from 'node:fs';
import { ballState, buildBall, dampedDrop, MASS, MESH, RADIUS, SECONDS, THEIRS, TOUCHDOWN, WORLD, worldOptions } from '../examples/nedo-web-sim-ball-scene.ts';
import { World } from '../src/lib/index.ts';
import { device, skip } from '../tests-gpu/device.ts';
import { adapterLine, otherGpuWork, summarise, takeQuietLock, timeTimeline, timeWindow, type TimelineTiming } from './nedo-web-sim-timing.ts';

if (!device) {
  console.log(`skipped: ${skip}`);
  process.exit(0);
}
const gpu: GPUDevice = device;
const args = process.argv.slice(2);
const take = (flag: string) => { const at = args.indexOf(flag); return at >= 0 ? args.splice(at, 2)[1] : undefined; };
const jsonPath = take('--json');
const lockPath = take('--lock');
const RUNS = Number(take('--runs') ?? 5);
const ITERATIONS = (take('--iterations') ?? String(WORLD.iterations)).split(',').map(Number);
const STEPS = Math.round(SECONDS / WORLD.dt);
const round = (v: number, digits = 4) => Number(v.toFixed(digits));
console.log(`adapter: ${adapterLine(gpu)}`);
const release = lockPath ? await takeQuietLock(lockPath, 'nedo-web-sim-ball.ts') : () => {};
const besideAtStart = otherGpuWork('nedo-web-sim-ball.ts');

async function make(iterations: number) {
  const world = await World.create({ device: gpu, ...worldOptions(iterations) });
  return { world, ball: buildBall(world) };
}

async function quality(iterations: number) {
  const { world, ball } = await make(iterations);
  try {
    await world.read();
    const start = ballState(ball.set.positions);
    const restHeight = start.high - start.low;
    let finite = true, inverted = 0, volume = [Infinity, -Infinity], fall = NaN, touch = NaN, deepest = Infinity, squash = Infinity;
    let bottomed = false, comPeak = -Infinity, lowPeak = -Infinity, previousVy = 0, previousCom = start.com[1];
    for (let step = 1; step <= STEPS; step++) {
      world.step();
      await world.read();
      const s = ballState(ball.set.positions, ball.set.velocities);
      const t = step * world.dt;
      finite &&= s.finite;
      inverted = Math.max(inverted, s.inverted);
      volume = [Math.min(volume[0], s.volume), Math.max(volume[1], s.volume)];
      if (step === Math.round(0.15 / world.dt)) fall = (start.com[1] - s.com[1]) / dampedDrop(t);
      if (Number.isNaN(touch) && s.low <= RADIUS) touch = t;
      deepest = Math.min(deepest, s.low - RADIUS);
      if (!Number.isNaN(touch)) squash = Math.min(squash, (s.high - s.low) / restHeight);
      // The first rebound: once the centre has started back up, the peaks until it starts down again
      const vy = s.com[1] - previousCom;
      if (!Number.isNaN(touch) && vy > 0) bottomed = true;
      if (bottomed && previousVy > 0 && vy <= 0 && comPeak === -Infinity) { comPeak = previousCom; lowPeak = s.low; }
      previousVy = vy; previousCom = s.com[1];
    }
    const end = ballState(ball.set.positions, ball.set.velocities);
    const counters = await world.solver.readCounters();
    const storage = await world.readContactStorage();
    if (world.error) throw world.error;
    return {
      finite, 'inverted tets (most at once)': inverted, 'volume least / most': volume.map((v) => round(v)),
      'centre fall at 0.15 s over damped free fall': round(fall), 'touchdown s': round(touch, 4), 'touchdown analytic s': round(TOUCHDOWN, 4),
      'touchdown − analytic, steps': round((touch - TOUCHDOWN) / world.dt, 1),
      'deepest vertex surface under the plane mm': round(-1e3 * Math.min(0, deepest), 2), 'most squashed height / rest': round(squash, 3),
      'first rebound: centre peak m / lowest point then m': [round(comPeak), round(lowPeak)],
      'at 2 s: centre y m': round(end.com[1]), 'at 2 s: lowest vertex surface m': round(end.low - RADIUS, 5), 'at 2 s: kinetic J': round(end.kinetic, 6), 'at 2 s: fastest m/s': round(end.speed), 'at 2 s: volume': round(end.volume),
      heldSteps: storage.heldSteps, overflow: counters.overflow,
    };
  } finally { world.destroy(); }
}

async function timeline(iterations: number): Promise<TimelineTiming> {
  const { world } = await make(iterations);
  try { return await timeTimeline(world, gpu, STEPS, { warmup: THEIRS.window.warmup, perFrame: THEIRS.window.perFrame }); } finally { world.destroy(); }
}

async function window(iterations: number): Promise<number> {
  const { world } = await make(iterations);
  try { return await timeWindow(world, gpu, THEIRS.window); } finally { world.destroy(); }
}

const rows: Record<string, unknown>[] = [];
try {
  await timeline(ITERATIONS[0]); // warms the pipeline cache; not recorded
  for (const iterations of ITERATIONS) {
    const q = await quality(iterations);
    const runs: TimelineTiming[] = [];
    for (let r = 0; r < RUNS; r++) runs.push(await timeline(iterations));
    const windows: number[] = [];
    for (let r = 0; r < RUNS; r++) windows.push(await window(iterations));
    const row = {
      scene: 'squishy ball', vertices: MESH.vertexCount, tets: MESH.tetCount, massKg: round(MASS, 4), hz: Math.round(1 / WORLD.dt), iterations, seconds: SECONDS, steps: STEPS,
      timeline: { ...summarise(runs), warmupSteps: THEIRS.window.warmup, stepsPerFrame: THEIRS.window.perFrame },
      theirWindow: { runs: windows.length, msPerStep: windows.map((v) => round(v, 3)), median: round(windows.slice().sort((a, b) => a - b)[windows.length >> 1], 3) },
      quality: q,
    };
    rows.push(row);
    console.log(JSON.stringify(row));
  }
} finally {
  release();
}
const besideAtEnd = otherGpuWork('nedo-web-sim-ball.ts');
if (jsonPath) writeFileSync(jsonPath, JSON.stringify({ date: new Date().toISOString().slice(0, 10), adapter: adapterLine(gpu), runtime: `node ${process.version}, webgpu (Dawn) headless`, quietLock: lockPath ? 'shared lock file' : null, besideAtStart, besideAtEnd, note: 'M4 Max only; wall time, performance.now()', rows }, null, 2) + '\n');
process.exit(0);
