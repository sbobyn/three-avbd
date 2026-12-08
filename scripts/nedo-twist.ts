// The twisting cloth (examples/nedo-twist-scene.ts; a scene after NeDO's example, https://github.com/zhojyu/nedo)
// measured through the public World API, headless on Dawn. M4 Max only (nothing here is a claim for the M1 or the
// GTX 1080); other GPU work on the machine is not controlled, so times are indicative.
//
// One sheet (or `count`), twisted for TWIST.seconds and held 2 s more, read every half second: how many of its edges
// pierce one of its triangles (selfIntersections: 0 for a sheet that has not passed through itself), its largest
// edge strain, its waist (the middle fifth's farthest particle from the axis), its fastest particle; and the time a step takes.
// Run with --no-self for the sheet without self-collision (what a cloth does by default).
//
// Run: node --experimental-transform-types --no-warnings scripts/nedo-twist.ts [count] [--no-self] [--hz N] [--iterations N] [--stretch N] [--radius M] [--strain-limit E] [--seconds S] [--json <file>]
import { writeFileSync } from 'node:fs';
import { buildNedoTwist, selfIntersections, SHEET, sheetState, TWIST, twistAngleAt, WORLD, worldOptions } from '../examples/nedo-twist-scene.ts';
import { World } from '../src/lib/index.ts';
import { device, skip } from '../tests-gpu/device.ts';

if (!device) {
  console.log(`skipped: ${skip}`);
  process.exit(0);
}
const gpu: GPUDevice = device;
const args = process.argv.slice(2);
const take = (flag: string) => { const at = args.indexOf(flag); return at >= 0 ? args.splice(at, 2)[1] : undefined; };
const flag = (name: string) => { const at = args.indexOf(name); return at >= 0 && args.splice(at, 1).length > 0; };
const jsonPath = take('--json') ?? null;
const HZ = Number(take('--hz') ?? Math.round(1 / WORLD.dt));
const ITERATIONS = Number(take('--iterations') ?? WORLD.iterations);
const stretch = Number(take('--stretch') ?? SHEET.stretch);
const radius = Number(take('--radius') ?? SHEET.radius);
const strainLimit = take('--strain-limit');
const SECONDS = Number(take('--seconds') ?? TWIST.seconds + 2);
const self = !flag('--no-self');
const count = Number(args[0] ?? 1);
const round = (v: number, digits = 4) => Number(v.toFixed(digits));

const world = await World.create({ device: gpu, ...worldOptions(count, { dt: 1 / HZ, iterations: ITERATIONS }) });
const scene = buildNedoTwist(world, count, { selfCollision: self, stretch, radius, ...(strainLimit !== undefined ? { strainLimit: Number(strainLimit) } : {}) });
const series: Record<string, unknown>[] = [];
const per = Math.round(HZ / 2);
let wall = 0, steps = 0, finite = true, worst = 0, firstAt = NaN, strain = 0;
for (let read = 1; read * per <= SECONDS * HZ; read++) {
  const t0 = performance.now();
  for (let k = 0; k < per; k += 10) {
    for (let s = 0; s < Math.min(10, per - k); s++) { scene.frame((steps + 1) / HZ); world.step(); steps++; }
    await gpu.queue.onSubmittedWorkDone();
  }
  wall += performance.now() - t0;
  await world.read();
  if (world.error) throw world.error;
  const t = steps / HZ;
  const state = sheetState(scene.sheets[0], scene.centres[0]);
  const crossings = selfIntersections(scene.sheets[0]);
  finite &&= state.finite;
  worst = Math.max(worst, crossings);
  strain = Math.max(strain, state.strain);
  if (Number.isNaN(firstAt) && crossings > 0) firstAt = t;
  const row = { t, turns: round(twistAngleAt(t) / Math.PI, 2), crossings, strain: round(state.strain, 3), reach: round(state.reach, 3), speed: round(state.speed, 3) };
  series.push(row);
  if (process.env.SERIES) console.log(JSON.stringify(row));
}
const counters = await world.solver.readCounters();
const end = series[series.length - 1];
const summary = { sheets: count, particles: scene.counts.particles, selfCollision: self, hz: HZ, iterations: ITERATIONS, stretch, radius, strainLimit: strainLimit ?? null, seconds: SECONDS, finite,
  'first crossing at s (turns between the ends)': Number.isNaN(firstAt) ? null : [firstAt, round(twistAngleAt(firstAt) / Math.PI, 2)], 'most crossings at a read': worst, 'crossings at the end': end.crossings,
  'largest edge strain': round(strain, 3), 'waist at the end m': end.reach, 'fastest at the end m/s': end.speed, 'ms a step': round(wall / steps, 2), overflowSteps: counters.overflowSteps, heldSteps: counters.heldSteps };
console.log(JSON.stringify(summary));
if (jsonPath) writeFileSync(jsonPath, JSON.stringify({ date: new Date().toISOString().slice(0, 10), adapter: gpu.adapterInfo?.description ?? 'unknown', note: 'headless Dawn, M4 Max; other GPU work on the machine not controlled', summary, series }, null, 2) + '\n');
world.destroy();
process.exit(0);
