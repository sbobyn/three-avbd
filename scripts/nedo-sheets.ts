// Five sheets on a spinning sphere (STE-3691; examples/nedo-sheets-scene.ts, a scene after NeDO's example,
// https://github.com/zhojyu/nedo): the whole 6 s timeline for N spheres at a chosen step and iteration count, read
// every 0.1 s, with the measures of tests-gpu/nedo-sheets.gpu.test.ts (whose header states the bounds) on sphere 0
// and the wall time a 1/60 s frame.
//
// Each 1/60 s frame waits for the GPU after its steps, as a page's animation frame is paced (scripts/cloth-pile.ts
// says why): adaptive contact storage grows only when a counters readback lands. Held steps are recorded.
//
// Wall times are tracking numbers on the M4 Max only, headless Dawn, taken with whatever else used the GPU (listed).
//
// Run: node --experimental-transform-types --no-warnings scripts/nedo-sheets.ts [1,4,9] [--hz 300] [--iterations n]
//      [--particle-iterations n] [--particle-ccd [particles]] [--seconds 6] [--stretch N/m] [--bending N·m]
//      [--strainLimit e] [--friction f] [--page] [--json <file>]
import { execSync } from 'node:child_process';
import { writeFileSync } from 'node:fs';
import { closestPair } from '../examples/cloth-pile-scene.ts';
import { buildNedoSheets, type ClothVariation, depths, DURATION, strains, layerOrder, TIMELINE, TurnTracker, turnSpheres, type Variation, WORLD, worldOptions } from '../examples/nedo-sheets-scene.ts';
import { World } from '../src/lib/index.ts';
import { device, skip } from '../tests-gpu/device.ts';

if (!device) {
  console.log(`skipped: ${skip}`);
  process.exit(0);
}
const gpu: GPUDevice = device;
const args = process.argv.slice(2);
const take = (name: string): string | null => {
  const at = args.indexOf(name);
  return at >= 0 ? args.splice(at, 2)[1] : null;
};
const jsonPath = take('--json');
const HZ = Number(take('--hz') ?? Math.round(1 / WORLD.dt));
const ITERATIONS = Number(take('--iterations') ?? WORLD.iterations);
const particleIterations = take('--particle-iterations');
const SECONDS = Number(take('--seconds') ?? DURATION);
const cloth: ClothVariation = {};
for (const name of ['stretch', 'bending', 'strainLimit', 'friction'] as const) {
  const v = take(`--${name}`);
  if (v !== null) cloth[name] = Number(v);
}
const pccdAt = args.indexOf('--particle-ccd');
const PCCD: boolean | 'particles' = pccdAt < 0 ? false : args[pccdAt + 1] === 'particles' ? (args.splice(pccdAt, 2), 'particles') : (args.splice(pccdAt, 1), true);
const pageAt = args.indexOf('--page');
/** Step as the page does: one turnSpheres and one world.update(1/60) a frame (the move slides across the frame's steps). */
const PAGE = pageAt >= 0 && args.splice(pageAt, 1).length > 0;
const counts = (args[0] ?? '1').split(',').map(Number);
const info = gpu.adapterInfo;
console.log(`adapter: ${[info?.vendor, info?.architecture, info?.description].filter(Boolean).join(' · ') || 'unknown'}`);
function otherGpuWork(): string[] {
  try {
    return execSync('ps -axo pid=,command=', { encoding: 'utf8' }).split('\n')
      .filter((l) => /node( |$)/.test(l) && /gpu\.test|bench[23]d|scripts\//.test(l) && !l.includes('nedo-sheets.ts'))
      .map((l) => (l.match(/[\w.-]+\.ts\b/g) ?? []).slice(0, 2).join(' ')).filter(Boolean);
  } catch {
    return [];
  }
}
const median = (xs: number[]) => xs.slice().sort((a, b) => a - b)[xs.length >> 1] ?? Number.NaN;
const deg = (a: number) => Math.round((a * 180) / Math.PI);
const rows = [];
for (const N of counts) {
  const beside = otherGpuWork();
  const vary: Variation = { dt: 1 / HZ, iterations: ITERATIONS, ...(PCCD ? { particleCcd: PCCD } : {}), ...(particleIterations ? { particleIterations: Number(particleIterations) } : {}) };
  const world = await World.create({ device: gpu, ...worldOptions(N, vary) });
  const scene = buildNedoSheets(world, N, cloth);
  const r = scene.radius;
  const layers = scene.sheets[0];
  const trackers = layers.map((cloth) => new TurnTracker(cloth, scene.centres[0]));
  const stepsPerFrame = Math.round(HZ / 60);
  world.maxSubsteps = stepsPerFrame;
  let finite = true, sphereEver = -Infinity, groundEver = -Infinity, sphereLate = -Infinity, groundLate = -Infinity;
  let closestLate = Infinity, closestEver = Infinity, turnsAtSpinEnd: number[] = [], strainPeak = -Infinity;
  const frameMs: number[] = [];
  const frames = Math.round(SECONDS * 60);
  for (let frame = 1; frame <= frames; frame++) {
    const t0 = performance.now();
    if (PAGE) {
      turnSpheres(scene, frame / 60);
      world.update(1 / 60);
    } else for (let k = 0; k < stepsPerFrame; k++) {
      turnSpheres(scene, (world.stepCount + 1) * world.dt);
      world.step();
    }
    await gpu.queue.onSubmittedWorkDone();
    frameMs.push(performance.now() - t0);
    if (frame % 6 !== 0) continue;
    await world.read();
    const t = frame / 60;
    const d = depths(scene, 0);
    finite &&= d.finite;
    sphereEver = Math.max(sphereEver, d.sphere);
    groundEver = Math.max(groundEver, d.ground);
    if (t >= 1 - 1e-9) { sphereLate = Math.max(sphereLate, d.sphere); groundLate = Math.max(groundLate, d.ground); }
    const c = closestPair(layers, 2 * r, r).min;
    closestEver = Math.min(closestEver, c);
    if (t >= 5 - 1e-9) closestLate = Math.min(closestLate, c);
    for (const tracker of trackers) tracker.update();
    strainPeak = Math.max(strainPeak, strains(scene, 0).max);
    if (frame === Math.round((TIMELINE.settle + TIMELINE.spin) * 60)) turnsAtSpinEnd = trackers.map((x) => x.angle);
  }
  const counters = await world.solver.readCounters();
  const storage = await world.readContactStorage();
  if (world.error) throw world.error;
  const order = layerOrder(scene, 0);
  const row = {
    spheres: N, particles: scene.counts.particles, hz: HZ, iterations: ITERATIONS, particleIterations: particleIterations ? Number(particleIterations) : null, particleCcd: PCCD, cloth, steppedAsThePage: PAGE, steps: world.stepCount,
    radiusMm: 1e3 * r, finite,
    sphereClearanceMm: { ever: -1e3 * sphereEver, from1s: -1e3 * sphereLate }, groundClearanceMm: { ever: -1e3 * groundEver, from1s: -1e3 * groundLate },
    order, turnDegAt4s: turnsAtSpinEnd.map(deg), turnDegAt6s: trackers.map((x) => deg(x.angle)),
    strain: { peak: strainPeak, ...Object.fromEntries(Object.entries(strains(scene, 0)).map(([k, v]) => [`${k}At6s`, v])) },
    closestPairMm: { from5s: 1e3 * closestLate, ever: 1e3 * closestEver },
    heldSteps: storage.heldSteps, overflowBits: counters.overflow, contacts: counters.contacts, demand: storage.demand, capacity: storage.capacity,
    particleCcdReachCapped: counters.particleCcdReachCapped ?? null, particleCcdCapped: counters.particleCcdCapped ?? null,
    frameMs: { median: median(frameMs), p95: frameMs.slice().sort((a, b) => a - b)[Math.floor(0.95 * frameMs.length)], stepsPerFrame },
    beside,
  };
  rows.push(row);
  console.log(JSON.stringify(row));
  world.destroy();
}
if (jsonPath) writeFileSync(jsonPath, `${JSON.stringify({ date: new Date().toISOString(), machine: 'M4 Max, headless Dawn', rows }, null, 2)}\n`);
process.exit(0);
