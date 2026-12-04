// The garment crowd (STE-3653 D3-10, docs/CLOTH_DESIGN.md §7 row 3; examples/garment-crowd-scene.ts)
// measured on this machine, beside the cape crowd it upgrades (examples/cape-crowd-scene.ts). Bounds
// were stated before any run (§7 row 3, with D2-8's for depth):
//
//   acceptance  Running at 1/120 (the page's step, 10 iterations, speculative distance sized to the
//               gait): 16 walking figures for 4 s and 16 running for 2 s (four skirts each), read every
//               5 frames. Bounds: largest edge strain of every garment (warp, weft and diagonal) ≤ 3%
//               (D2-8 measured 12% on today's capes); pinned collar and waistband particles within
//               1e-6 m of their linear-blend skin; no free particle centre inside a proxy and the
//               deepest within 5 mm (walk) and 1 cm (run) of resting contact (D2-8's bounds); nothing
//               non-finite; no contact overflow. Also run with positions not compensated
//               (positionPrecision off) to show what it buys here.
//   cost        Step time at 16, 64, 256 and 640 figures, the garment crowd against the cape crowd
//               at the same particle count (160 a figure in both). Bound: within 15% of the capes.
//               Expected: over it. Quadratic bending costs more than cross springs on the flag field
//               (docs/FINDINGS.md, D3-5: 1.3×) and compensated positions add their own; the bound may
//               not hold, and is then recorded with the measured ratio, not moved.
//
// Revisions after the first run: the skirt began at the hips (waist radius 0.24 m, 2 cm under the hips
// bone, hem 0.36 m, 0.42 m long) and read 7.98% strain and particles 4.2 cm deep walking: the
// forearms, which hang at the hips' width, swung through its upper rings. It now starts below the
// hips proxy (0.21 m, 13 cm under the bone; hem 0.33 m, 0.34 m long), and every number in the JSON is
// from after that change. The step-time split (positions not compensated, no bending) was added
// after the first cost run, which other agents' GPU work had disturbed (that run is not kept).
//
// Wall times are tracking numbers on the M4 Max only (nothing here is a claim for an M1 or a GTX
// 1080); the script records any bench or GPU test it sees running beside it.
//
// Run: node --experimental-transform-types --no-warnings scripts/garment-crowd.ts [acceptance,cost] [--json <file>]
import { execSync } from 'node:child_process';
import { writeFileSync } from 'node:fs';
import { buildCrowd, worldOptions as capeOptions } from '../examples/cape-crowd-scene.ts';
import type { Gait } from '../examples/cape-crowd-scene.ts';
import { buildGarmentCrowd, GAITS, worldOptions } from '../examples/garment-crowd-scene.ts';
import { World } from '../src/lib/index.ts';
import { device, skip } from '../tests-gpu/device.ts';
import { check, pinLocals, worstStart } from '../tests-gpu/garment-crowd-check.ts';

if (!device) {
  console.log(`skipped: ${skip}`);
  process.exit(0);
}
const gpu: GPUDevice = device;
const args = process.argv.slice(2);
const jsonAt = args.indexOf('--json');
const jsonPath = jsonAt >= 0 ? args.splice(jsonAt, 2)[1] : null;
const parts = (args[0] ?? 'acceptance,cost').split(',');
const info = gpu.adapterInfo;
const adapter = [info?.vendor, info?.architecture, info?.description].filter(Boolean).join(' · ') || 'unknown';
console.log(`adapter: ${adapter}`);

/** Other GPU work on the machine (benches, GPU tests), as pgrep sees it; a test runner's workers are its own. */
function otherGpuWork(): string[] {
  try {
    return execSync('pgrep -fl "bench3d|bench2d|gpu.test|cloth-|crowd|scaling"', { encoding: 'utf8' })
      .split('\n').filter((l) => l && !l.startsWith(`${process.pid} `) && /^\d+ \S*node /.test(l) && !l.includes('--test-concurrency=0'))
      .map((l) => l.replace(/\S*\/(\S+)/g, '$1').slice(0, 160));
  } catch {
    return [];
  }
}
const seen = new Set<string>();
const note = () => otherGpuWork().forEach((l) => seen.add(l));
const out: Record<string, unknown> = { script: 'scripts/garment-crowd.ts', started: new Date().toISOString(), adapter };

async function acceptance(count: number, gait: Gait, seconds: number, compensated: boolean) {
  note();
  const options = worldOptions(count, gait);
  const world = await World.create({ device: gpu, ...options, ...(compensated ? {} : { positionPrecision: undefined }) });
  const crowd = buildGarmentCrowd(world, count, gait);
  const pins = pinLocals(crowd);
  const worst = worstStart();
  for (let frame = 1; frame <= 60 * seconds; frame++) {
    crowd.frame(frame / 60);
    world.update(1 / 60);
    if (frame % 5) continue;
    await world.read();
    check(crowd, pins, worst);
  }
  const { overflowSteps, heldSteps } = await world.readContactStorage();
  const error = world.error;
  world.destroy();
  return { count, gait: gait === GAITS.walk ? 'walk' : gait === GAITS.run ? 'run' : 'other', seconds, compensated, counts: crowd.counts, ...worst, overflowSteps, heldSteps, error: error ? String(error) : null };
}

if (parts.includes('acceptance')) {
  const rows = [];
  for (const compensated of [true, false]) {
    for (const [gait, seconds] of [[GAITS.walk, 4], [GAITS.run, 2]] as const) {
      const r = await acceptance(16, gait, seconds, compensated);
      rows.push(r);
      console.log(`acceptance 16 ${r.gait} ${seconds} s ${compensated ? 'compensated' : 'f32      '}: strain capes ${(100 * r.capeStrain).toFixed(2)}% skirts ${(100 * r.skirtStrain).toFixed(2)}%; pins ${r.pin.toExponential(2)} m; deepest ${(100 * r.depth).toFixed(2)} cm, inside ${r.inside} (skirts ${(100 * r.skirtDepth).toFixed(2)} cm, ${r.skirtInside}); lowest ${r.lowest.toFixed(3)} m; bad ${r.bad}; overflow ${r.overflowSteps}/${r.heldSteps}${r.error ? ` error ${r.error}` : ''}`);
    }
  }
  out.acceptance = rows;
}

const AWAIT = 10;
/** 'garment-f32': positions not compensated; 'garment-nobend': no bending elements (both only to split the cost). */
async function stepTime(kind: 'garment' | 'cape' | 'garment-f32' | 'garment-nobend', count: number) {
  note();
  const options = kind === 'cape' ? capeOptions(count) : { ...worldOptions(count), ...(kind === 'garment-f32' ? { positionPrecision: undefined } : {}) };
  const world = await World.create({ device: gpu, ...options });
  const crowd = kind === 'cape' ? buildCrowd(world, count) : buildGarmentCrowd(world, count, 'walk', kind === 'garment-nobend' ? { bending: 0 } : {});
  let timed = 0;
  let steps = 0;
  for (let frame = 0; frame < 120; frame++) {
    if (frame === 60) {
      await gpu.queue.onSubmittedWorkDone();
      timed = performance.now();
      steps = world.stepCount;
    }
    crowd.frame((frame + 1) / 60);
    world.update(1 / 60);
    if (world.stepCount % AWAIT === 0) await gpu.queue.onSubmittedWorkDone();
  }
  await gpu.queue.onSubmittedWorkDone();
  const ms = (performance.now() - timed) / (world.stepCount - steps);
  const error = world.error;
  world.destroy();
  return { ms, error: error ? String(error) : null };
}

if (parts.includes('cost')) {
  const rows = [];
  for (const count of [16, 64, 256, 640]) {
    // Alternate the two twice and keep each one's faster run (less disturbed by other work)
    const g: number[] = [];
    const c: number[] = [];
    for (let rep = 0; rep < 2; rep++) {
      c.push((await stepTime('cape', count)).ms);
      g.push((await stepTime('garment', count)).ms);
    }
    // The split (one run each): positions not compensated, and no bending
    const f32 = (await stepTime('garment-f32', count)).ms;
    const nobend = (await stepTime('garment-nobend', count)).ms;
    const row = { count, particles: count * 160, capeMs: Math.min(...c), garmentMs: Math.min(...g), capeRuns: c, garmentRuns: g, ratio: Math.min(...g) / Math.min(...c), garmentF32Ms: f32, garmentNoBendingMs: nobend };
    rows.push(row);
    console.log(`cost ${String(count).padStart(4)} figures (${row.particles} particles): capes ${row.capeMs.toFixed(2)} ms a step, garments ${row.garmentMs.toFixed(2)} ms (${row.ratio.toFixed(2)}×); runs ${c.map((x) => x.toFixed(2)).join('/')} and ${g.map((x) => x.toFixed(2)).join('/')}; garments with f32 positions ${f32.toFixed(2)} ms, without bending ${nobend.toFixed(2)} ms`);
  }
  out.cost = rows;
}

out.otherGpuWork = [...seen];
if (seen.size) console.log(`other GPU work seen: ${[...seen].join(' | ')}`);
if (jsonPath) writeFileSync(jsonPath, JSON.stringify(out, null, 2));
