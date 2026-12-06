// The two NeDO beams (STE-3658; examples/nedo-beams-scene.ts, scenes after NeDO's examples,
// https://github.com/zhojyu/nedo) through the public World on headless Dawn: N pairs at a ratio, step, iteration
// count and damping, with pair 0's hanging stretch (against the bar theory's, hangingStretch) and cantilever tip
// deflection read every 0.25 s, and the wall time a 1/60 s frame (GPU work awaited after each frame).
//
// Wall times are tracking numbers on the M4 Max only, taken with whatever else used the GPU (counted).
//
// Run: node --experimental-transform-types --no-warnings scripts/nedo-beams.ts [pairs,...] [--ratio 100] [--hz 120]
//      [--iterations 30] [--damping s] [--seconds 2] [--start-at-rest] [--json <file>]
import { execSync } from 'node:child_process';
import { writeFileSync } from 'node:fs';
import { buildNedoBeams, DAMPING, deflectionOf, hangingStretch, RATIO, stateOf, stretchOf, WORLD, worldOptions } from '../examples/nedo-beams-scene.ts';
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
const ratio = Number(take('--ratio') ?? RATIO.start);
const HZ = Number(take('--hz') ?? Math.round(1 / WORLD.dt));
const ITERATIONS = Number(take('--iterations') ?? WORLD.iterations);
const damping = Number(take('--damping') ?? DAMPING);
const SECONDS = Number(take('--seconds') ?? 2);
const restAt = args.indexOf('--start-at-rest');
/** Start particles at rest too (the World's default; the scene keeps the rule for rigid bodies only: its header says why). */
const START_AT_REST_ON = restAt >= 0 && args.splice(restAt, 1).length > 0;
const counts = (args[0] ?? '1').split(',').map(Number);
const beside = (() => {
  try {
    return execSync('ps -axo command=', { encoding: 'utf8' }).split('\n').filter((l) => /node( |$)/.test(l) && /gpu\.test|bench[23]d|scripts\//.test(l) && !l.includes('nedo-beams.ts')).length;
  } catch {
    return -1;
  }
})();
const median = (xs: number[]) => xs.slice().sort((a, b) => a - b)[xs.length >> 1] ?? Number.NaN;
const rows = [];
for (const N of counts) {
  const world = await World.create({ device: gpu, ...worldOptions(N, { dt: 1 / HZ, iterations: ITERATIONS, ...(START_AT_REST_ON ? { startAtRest: true } : {}) }) });
  const scene = buildNedoBeams(world, N, ratio, { damping });
  const { mass, stiffness } = scene.pairs[0];
  const stepsPerFrame = Math.max(1, Math.round(HZ / 60));
  const frames = Math.round(SECONDS * 60);
  const frameMs: number[] = [];
  const series: { t: number; stretchMm: number; deflectionMm: number; fastest: [number, number] }[] = [];
  let finite = true;
  for (let frame = 1; frame <= frames; frame++) {
    const t0 = performance.now();
    for (let k = 0; k < stepsPerFrame; k++) world.step();
    await gpu.queue.onSubmittedWorkDone();
    frameMs.push(performance.now() - t0);
    if (frame % 15 !== 0) continue;
    await world.read();
    const a = stateOf(mass), b = stateOf(stiffness);
    finite &&= a.finite && b.finite;
    series.push({ t: frame / 60, stretchMm: 1e3 * stretchOf(mass), deflectionMm: 1e3 * deflectionOf(stiffness), fastest: [a.speed, b.speed] });
  }
  if (world.error) throw world.error;
  const last = (n: number, f: (s: (typeof series)[number]) => number) => series.slice(-n).reduce((sum, s) => sum + f(s), 0) / Math.min(n, series.length);
  const row = {
    pairs: N, particles: scene.counts.particles, tets: scene.counts.tets, ratio, hz: HZ, iterations: ITERATIONS, damping, seconds: SECONDS, startAtRest: START_AT_REST_ON, finite,
    stretchMm: { theory: 1e3 * hangingStretch(ratio), lastHalfSecond: last(2, (s) => s.stretchMm), min: Math.min(...series.map((s) => s.stretchMm)), max: Math.max(...series.map((s) => s.stretchMm)) },
    deflectionMm: { lastSecond: last(4, (s) => s.deflectionMm), min: Math.min(...series.slice(-4).map((s) => s.deflectionMm)), max: Math.max(...series.map((s) => s.deflectionMm)) },
    fastestAtEnd: series[series.length - 1].fastest,
    frameMs: { median: median(frameMs), stepsPerFrame }, beside,
    series,
  };
  rows.push(row);
  const { series: _, ...shown } = row;
  console.log(JSON.stringify(shown));
  if (process.env.SERIES) for (const s of series) console.log(`  t ${s.t.toFixed(2)}: stretch ${s.stretchMm.toFixed(3)} mm, deflection ${s.deflectionMm.toFixed(1)} mm, fastest ${s.fastest.map((v) => v.toExponential(1)).join(', ')} m/s`);
  world.destroy();
}
if (jsonPath) writeFileSync(jsonPath, `${JSON.stringify({ date: new Date().toISOString(), machine: 'M4 Max, headless Dawn', rows }, null, 2)}\n`);
process.exit(0);
