// NeDO-Web-Sim's 10K hanging cloth on our side (STE-3774; examples/nedo-web-sim-cloth-scene.ts states what is theirs,
// what differs and how the material was calibrated): the time a step takes and the report's cloth quality metrics,
// headless on Dawn. M4 Max only; nothing here is a claim for the M1 or the GTX 1080. Their code is not run: their
// published numbers (THEIRS.published) are from an Apple M5 and predate v0.3.0's last commits.
//
// For each contact arm ('off': no self-contact, 2 mm; 'on': vertex self-collision, 5 mm) and iteration count:
//   quality   one run of the 2 s timeline, read back every 5 steps: no NaN, largest and mean edge strain, the pinned
//             corners' drift, lowest particle surface (into the plane under 0), and edges piercing triangles (the
//             same count as the twisting-cloth page, examples/nedo-twist-scene.ts countCrossings) at 1 s and 2 s;
//             held steps and overflow.
//   timeline  `--runs` runs (default 5) of the whole timeline after a 10-step warm-up (untimed), frames of 5 steps, the
//             GPU waited after each: median and p95 ms/step over all frames of all runs, and the runs' medians.
//   window    `--runs` runs of their timed window (10 steps, wait, 60 back to back, wait).
// One untimed run first warms the pipeline cache. With --lock <file>, takes the GPU quiet lock first.
//
// Run: node --experimental-transform-types --no-warnings scripts/nedo-web-sim-cloth.ts [--arms off,on]
//      [--iterations 5,10] [--runs 5] [--lock <file>] [--json <file>]
import { writeFileSync } from 'node:fs';
import { type Arm, ARMS, buildCloth, CALIBRATED, clothState, GRID, SECONDS, THEIRS, WORLD, worldOptions } from '../examples/nedo-web-sim-cloth-scene.ts';
import { countCrossings } from '../examples/nedo-twist-scene.ts';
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
const ARMS_RUN = (take('--arms') ?? 'off,on').split(',') as Arm[];
const STEPS = Math.round(SECONDS / WORLD.dt);
const round = (v: number, digits = 4) => Number(v.toFixed(digits));
const SELF = 'nedo-web-sim-cloth.ts';
console.log(`adapter: ${adapterLine(gpu)}`);
const release = lockPath ? await takeQuietLock(lockPath, SELF) : () => {};
const besideAtStart = otherGpuWork(SELF);

async function make(arm: Arm, iterations: number) {
  const world = await World.create({ device: gpu, ...worldOptions(iterations) });
  return { world, scene: buildCloth(world, arm) };
}

async function quality(arm: Arm, iterations: number) {
  const { world, scene } = await make(arm, iterations);
  const { cloth } = scene;
  const radius = ARMS[arm].thickness;
  try {
    let finite = true, maxStrain = 0, pinDrift = 0, low = Infinity;
    const crossings: Record<string, number> = {};
    for (let step = 5; step <= STEPS; step += 5) {
      for (let k = 0; k < 5; k++) world.step();
      await world.read();
      const s = clothState(cloth, radius);
      finite &&= s.finite; maxStrain = Math.max(maxStrain, s.maxStrain); pinDrift = Math.max(pinDrift, s.pinDrift); low = Math.min(low, s.low);
      if (step === STEPS / 2 || step === STEPS) crossings[`${(step * world.dt).toFixed(0)} s`] = countCrossings(cloth.set.positions, cloth.topology.edges, cloth.topology.triangles);
    }
    const end = clothState(cloth, radius);
    const counters = await world.solver.readCounters();
    const storage = await world.readContactStorage();
    if (world.error) throw world.error;
    return {
      finite, 'largest edge strain ever': round(maxStrain), 'pinned corners drift mm (most)': round(1e3 * pinDrift, 3), 'lowest particle surface m (under 0: into the plane)': round(low, 5),
      'edges piercing triangles': crossings, 'at 2 s: mean edge strain': round(end.meanStrain, 5), 'at 2 s: largest edge strain': round(end.maxStrain), 'at 2 s: centre of mass y m': round(end.comY), 'at 2 s: fastest m/s': round(end.speed, 3),
      heldSteps: storage.heldSteps, overflow: counters.overflow,
    };
  } finally { world.destroy(); }
}

async function timeline(arm: Arm, iterations: number): Promise<TimelineTiming> {
  const { world } = await make(arm, iterations);
  try { return await timeTimeline(world, gpu, STEPS, { warmup: THEIRS.window.warmup, perFrame: THEIRS.window.perFrame }); } finally { world.destroy(); }
}

async function window(arm: Arm, iterations: number): Promise<number> {
  const { world } = await make(arm, iterations);
  try { return await timeWindow(world, gpu, THEIRS.window); } finally { world.destroy(); }
}

const rows: Record<string, unknown>[] = [];
try {
  await timeline(ARMS_RUN[0], ITERATIONS[0]); // warms the pipeline cache; not recorded
  for (const arm of ARMS_RUN) for (const iterations of ITERATIONS) {
    const q = await quality(arm, iterations);
    const runs: TimelineTiming[] = [];
    for (let r = 0; r < RUNS; r++) runs.push(await timeline(arm, iterations));
    const windows: number[] = [];
    for (let r = 0; r < RUNS; r++) windows.push(await window(arm, iterations));
    const row = {
      scene: '10K hanging cloth', arm, ...ARMS[arm], vertices: GRID.vertexCount, triangles: GRID.triangleCount, stretch: CALIBRATED.stretch, bending: CALIBRATED.bending, hz: Math.round(1 / WORLD.dt), iterations, seconds: SECONDS, steps: STEPS,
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
const besideAtEnd = otherGpuWork(SELF);
if (jsonPath) writeFileSync(jsonPath, JSON.stringify({ date: new Date().toISOString().slice(0, 10), adapter: adapterLine(gpu), runtime: `node ${process.version}, webgpu (Dawn) headless`, quietLock: lockPath ? 'shared lock file' : null, besideAtStart, besideAtEnd, note: 'M4 Max only; wall time, performance.now()', rows }, null, 2) + '\n');
process.exit(0);
