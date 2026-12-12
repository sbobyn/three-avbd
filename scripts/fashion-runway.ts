// The fashion runway (STE-3785; examples/fashion-runway-scene.ts) measured headless on this machine's GPU
// through Dawn: every outfit, at the page's settings (dt 1/120, 10 iterations, walking pace 0, no wind).
//
//   check   10 s of walking a loop (1,200 steps, two laps of the turns), read every `--every` steps (default
//           2): non-finite state; the outfit's largest edge stretch ratio; free cloth particle centres
//           inside a body proxy (most at one readback, and the deepest); the farthest cloth particle from
//           the hips bone (an outfit that fell off would be metres away); the chains' largest link stretch
//           and the purse's farthest from the strap's pinned end. Reported per outfit, nothing hidden.
//   time    GPU wall time a step: 120 warm-up steps, then 600 steps with no readback, the queue drained
//           every 30 steps (onSubmittedWorkDone), wall time over steps. Includes encoding and submission on
//           the host. M4 Max only: no claim for an M1 or a GTX 1080. Take the shared GPU lock first.
//
// Options: --fabric silk|cotton|denim|wool (default silk), --method off|vertex|triangles (default off),
// --wind <m/s> (default 0), --pace <p> (default 0), --accessories purse,necklace,earrings|none (default all),
// --outfits dress,cape,... (default all), --seconds <s> (default 10), --json <file>.
//
// Run: node --experimental-transform-types --no-warnings --import ./scripts/use-source.ts scripts/fashion-runway.ts [check,time] [options]
import { writeFileSync } from 'node:fs';
import { type AccessoryName, buildRunway, DEFAULTS, type FabricName, type Method, OUTFITS, type OutfitName, type RunwayOptions, WORLD, worldOptions } from '../examples/fashion-runway-scene.ts';
import { World } from '../src/lib/index.ts';
import { device, skip } from '../tests-gpu/device.ts';
import { check, worstStart } from '../tests-gpu/fashion-runway-check.ts';

if (!device) {
  console.log(`skipped: ${skip}`);
  process.exit(0);
}
const gpu: GPUDevice = device;
const args = process.argv.slice(2);
const option = (name: string, fallback: string) => {
  const at = args.indexOf(`--${name}`);
  return at >= 0 ? args.splice(at, 2)[1] : fallback;
};
const fabric = option('fabric', DEFAULTS.fabric) as FabricName;
const method = option('method', DEFAULTS.method) as Method;
const wind = Number(option('wind', '0'));
const pace = Number(option('pace', '0'));
const every = Number(option('every', '2'));
const seconds = Number(option('seconds', '10'));
const accessoryList = option('accessories', DEFAULTS.accessories.join(','));
const accessories = (accessoryList === 'none' ? [] : accessoryList.split(',')) as AccessoryName[];
const outfits = option('outfits', Object.keys(OUTFITS).join(',')).split(',') as OutfitName[];
const jsonPath = option('json', '');
const parts = (args[0] ?? 'check,time').split(',');
const info = gpu.adapterInfo;
console.log(`adapter: ${[info?.vendor, info?.architecture, info?.description].filter(Boolean).join(' · ') || 'unknown'}`);
console.log(`fabric ${fabric}, method ${method}, wind ${wind} m/s, pace ${pace}, accessories ${accessories.join(', ') || 'none'}`);

async function make(outfit: OutfitName) {
  const options: RunwayOptions = { outfit, fabric, method, accessories };
  const world = await World.create({ device: gpu, ...worldOptions(options) });
  const run = buildRunway(world, options);
  run.setPace(pace);
  if (wind > 0) world.wind = { velocity: [wind, 0, 0], gust: 0.3 };
  return { world, run };
}

const results: Record<string, unknown>[] = [];
for (const outfit of outfits) {
  const row: Record<string, unknown> = { outfit, fabric, method, wind, pace, accessories };
  if (parts.includes('check')) {
    const { world, run } = await make(outfit);
    try {
      const worst = worstStart();
      await world.read();
      check(run, worst);
      const built = { ...worst, chain: { ...worst.chain } };
      const steps = Math.round(seconds / WORLD.dt);
      for (let s = 1; s <= steps; s++) {
        run.frame(WORLD.dt);
        world.update(WORLD.dt);
        if (s % every === 0 || s === steps) {
          await world.read();
          check(run, worst);
        }
      }
      const storage = await world.readContactStorage();
      Object.assign(row, {
        particles: run.counts.clothParticles, accessoryParticles: run.counts.accessoryParticles, triangles: run.counts.triangles,
        error: world.error ? String(world.error) : null, bad: worst.bad, stretch: worst.stretch, inside: worst.inside, deepest: worst.deepest,
        insideAsBuilt: built.inside, farthest: worst.farthest, chain: worst.chain, purse: worst.purse, samples: worst.samples,
        overflowSteps: storage.overflowSteps, walked: run.walker.distance,
      });
      console.log(`${outfit.padEnd(9)} ${run.counts.clothParticles} cloth + ${run.counts.accessoryParticles} chain particles, ${seconds} s (${run.walker.distance.toFixed(1)} m walked), ${worst.samples} reads: ` +
        `non-finite ${worst.bad}; max edge stretch ${worst.stretch.toFixed(4)}; inside a proxy: most ${worst.inside} at once (as built ${built.inside}), deepest ${(100 * worst.deepest).toFixed(2)} cm; ` +
        `farthest from hips ${worst.farthest.toFixed(2)} m; chain stretch ${Object.entries(worst.chain).map(([k, x]) => `${k} ${x.toFixed(4)}`).join(', ') || 'none'}, purse ${worst.purse.toFixed(3)} m from strap pin; overflow ${storage.overflowSteps}${world.error ? `; ERROR ${world.error}` : ''}`);
    } finally {
      world.destroy();
    }
  }
  if (parts.includes('time')) {
    const { world, run } = await make(outfit);
    try {
      for (let s = 0; s < 120; s++) { run.frame(WORLD.dt); world.update(WORLD.dt); }
      await world.read();
      await gpu.queue.onSubmittedWorkDone();
      const t0 = performance.now();
      const n = 600;
      for (let s = 1; s <= n; s++) {
        run.frame(WORLD.dt);
        world.update(WORLD.dt);
        if (s % 30 === 0) await gpu.queue.onSubmittedWorkDone();
      }
      await gpu.queue.onSubmittedWorkDone();
      const ms = (performance.now() - t0) / n;
      row.msPerStep = ms;
      console.log(`${outfit.padEnd(9)} ${ms.toFixed(2)} ms a step (wall, ${n} steps, no readback)`);
    } finally {
      world.destroy();
    }
  }
  results.push(row);
}
if (jsonPath) writeFileSync(jsonPath, JSON.stringify({ date: new Date().toISOString(), adapter: info?.description ?? null, fabric, method, wind, pace, accessories, results }, null, 2) + '\n');
