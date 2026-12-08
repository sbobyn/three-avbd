// The squishy ball (examples/nedo-squishy-scene.ts; a scene after NeDO's example, https://github.com/zhojyu/nedo)
// measured through the public World API, headless on Dawn. M4 Max only (nothing here is a claim for the M1 or the
// GTX 1080); other GPU work on the machine is not controlled, so times are indicative.
//
//   one     One ball, NeDO's drop, 4 s: the centre's drop at 0.25 s over ½gt², when it first touches, how flat it
//           gets (lowest height of its top), how high it comes back (each bounce's peak of its lowest point), the
//           volume's extremes, where it is and how fast at 4 s.
//   pour    `count` balls poured in waves as the page pours them, to 3 s after the last: lost balls (a centre
//           outside the box or under the ground), the closest two balls' centres, the worst volume, the fastest
//           particle at the end, and the time a step takes (wall, GPU waited every 10 steps).
//
// Run: node --experimental-transform-types --no-warnings scripts/nedo-squishy.ts [one|pour] [counts] [--hz N] [--iterations N] [--damping S] [--json <file>]
import { writeFileSync } from 'node:fs';
import { ballState, DAMPING, NedoSquishy, PARTICLES_PER_BALL, POUR, THEIRS, WORLD, worldOptions } from '../examples/nedo-squishy-scene.ts';
import { World } from '../src/lib/index.ts';
import { device, skip } from '../tests-gpu/device.ts';

if (!device) {
  console.log(`skipped: ${skip}`);
  process.exit(0);
}
const gpu: GPUDevice = device;
const args = process.argv.slice(2);
const take = (flag: string) => { const at = args.indexOf(flag); return at >= 0 ? args.splice(at, 2)[1] : undefined; };
const jsonPath = take('--json') ?? null;
const HZ = Number(take('--hz') ?? Math.round(1 / WORLD.dt));
const ITERATIONS = Number(take('--iterations') ?? WORLD.iterations);
const damping = Number(take('--damping') ?? DAMPING);
const part = args[0] ?? 'one';
const counts = (args[1] ?? (part === 'one' ? '1' : '16,64,256')).split(',').map(Number);
const rows: Record<string, unknown>[] = [];
const note = (row: Record<string, unknown>) => { rows.push(row); console.log(JSON.stringify(row)); };
const round = (v: number, digits = 4) => Number(v.toFixed(digits));
const vary = { dt: 1 / HZ, iterations: ITERATIONS };

async function one() {
  const world = await World.create({ device: gpu, ...worldOptions(1, vary) });
  try {
    const scene = new NedoSquishy(world, 1, { damping });
    scene.pourWave(0);
    await world.read();
    const start = ballState(scene.balls[0]);
    const per = Math.max(1, Math.round(HZ / 120));
    let touch = NaN, flattest = Infinity, fall = NaN, least = Infinity, most = 0, finite = true;
    const peaks: number[] = [];
    let rising = false, previous = start.low, lowestEver = Infinity;
    for (let read = 1; read * per <= THEIRS.seconds * HZ; read++) {
      for (let k = 0; k < per; k++) world.step();
      await world.read();
      const s = ballState(scene.balls[0]);
      const t = (read * per) / HZ;
      finite &&= s.finite;
      if (Math.abs(t - 0.25) < 0.5 / 120) fall = (start.centre[1] - s.centre[1]) / (0.5 * 9.81 * t * t);
      if (Number.isNaN(touch) && s.low <= 0.01) touch = t;
      if (!Number.isNaN(touch)) flattest = Math.min(flattest, s.high);
      least = Math.min(least, s.volume); most = Math.max(most, s.volume); lowestEver = Math.min(lowestEver, s.low);
      if (!Number.isNaN(touch)) {
        if (s.low > previous) rising = true;
        else if (rising && s.low < previous) { if (previous > 0.005) peaks.push(round(previous, 3)); rising = false; }
      }
      previous = s.low;
    }
    if (world.error) throw world.error;
    const end = ballState(scene.balls[0]);
    note({ part: 'one', hz: HZ, iterations: ITERATIONS, damping, finite, 'drop over ½gt² at 0.25 s': round(fall), 'first touch s (free fall 0.319)': round(touch, 3),
      'flattest: top m (0.3 at rest)': round(flattest, 3), 'lowest point ever m': round(lowestEver), 'bounce peaks of the lowest point m': peaks.slice(0, 6), 'volume least / most': [round(least, 3), round(most, 3)],
      'at 4 s: centre y m': round(end.centre[1]), 'sideways m': round(Math.hypot(end.centre[0], end.centre[2])), 'top m': round(end.high), 'fastest m/s': round(end.speed), 'volume': round(end.volume, 3) });
  } finally { world.destroy(); }
}

async function pour(count: number) {
  const world = await World.create({ device: gpu, ...worldOptions(count, vary) });
  try {
    const scene = new NedoSquishy(world, count, { damping });
    const per = Math.round(POUR.every * HZ);
    let above = 0, steps = 0, wall = 0;
    const run = async (n: number) => {
      const t = performance.now();
      for (let k = 0; k < n; k += 10) {
        for (let s = 0; s < Math.min(10, n - k); s++) world.step();
        await gpu.queue.onSubmittedWorkDone();
      }
      wall += performance.now() - t; steps += n;
      await world.read();
      if (world.error) throw world.error;
    };
    while (scene.remaining > 0) {
      scene.pourWave(above);
      await run(per);
      above = scene.top();
    }
    wall = 0; steps = 0;
    await run(3 * HZ);
    const states = scene.balls.map(ballState);
    const half = scene.layout.inner / 2;
    const lost = states.filter((s) => !s.finite || s.centre[1] < 0 || Math.abs(s.centre[0]) > half || Math.abs(s.centre[2]) > half).length;
    let closest = Infinity;
    for (let i = 0; i < states.length; i++) for (let j = i + 1; j < states.length; j++) closest = Math.min(closest, Math.hypot(states[i].centre[0] - states[j].centre[0], states[i].centre[1] - states[j].centre[1], states[i].centre[2] - states[j].centre[2]));
    const counters = await world.solver.readCounters();
    note({ part: 'pour', balls: count, particles: count * PARTICLES_PER_BALL, hz: HZ, iterations: ITERATIONS, damping, lost, 'closest centres m (0.3 across)': round(closest, 3),
      'volume least / most': [round(Math.min(...states.map((s) => s.volume)), 3), round(Math.max(...states.map((s) => s.volume)), 3)], 'heap top m': round(scene.top(), 3), 'fastest m/s at the end': round(Math.max(...states.map((s) => s.speed)), 3),
      'ms a step, settled 3 s': round(wall / steps, 2), 'steps a 60 Hz frame needs': HZ / 60, counters: JSON.stringify(counters).slice(0, 200) });
  } finally { world.destroy(); }
}

if (part === 'one') await one();
else for (const count of counts) await pour(count);
if (jsonPath) writeFileSync(jsonPath, JSON.stringify({ date: new Date().toISOString().slice(0, 10), adapter: gpu.adapterInfo?.description ?? 'unknown', note: 'headless Dawn, M4 Max; other GPU work on the machine not controlled', rows }, null, 2) + '\n');
process.exit(0);
