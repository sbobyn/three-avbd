// The marble collapse page's scene (STE-3785; examples/marble-collapse-scene.ts), headless on Dawn, for each break-up
// and piece count:
//
//   cut      ms to cut the block (Voronoi cells and their hulls; bricks need none), corners per cell, cells simplified
//   rest     2 s from rest: the farthest any piece moved and the fastest piece at the end (a block that stands still
//            stays under a few cm and a few cm/s)
//   timing   ms a step at rest and while collapsing: blocks of 10 steps encoded without waiting, timed to the queue's
//            completion (GPU time plus encoding; nothing drawn); the median and the least of the blocks (the least is
//            the nearest to an unshared GPU when other work shares it)
//   impact   one ball thrown at the block's front, a third of the way up, then 6 s: pieces that moved more than 0.25 m,
//            the fastest piece at the end, pieces lost (non-finite, or their centre under the floor's top) and, glued,
//            the joints broken
//
// Wall times on a shared GPU: take the GPU lock first, and the GPU's utilisation before each row is recorded (ioreg,
// macOS). M4 Max numbers only; nothing here is a claim for the M1 or GTX 1080.
//
// Run: node --experimental-transform-types --import ./scripts/use-source.ts --no-warnings scripts/marble-collapse-page.ts
//      [1000,4000,10000] [--modes loose,glued,bricks] [--json <file>]
import { execSync } from 'node:child_process';
import { writeFileSync } from 'node:fs';
import { World } from 'three-avbd';
import { BLOCK, buildMarble, cutBlock, type Cut, type Mode, MODES, worldOptions } from '../examples/marble-collapse-scene.ts';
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
const modes = (take('--modes') ?? MODES.join(',')).split(',') as Mode[];
for (const m of modes) if (!MODES.includes(m)) throw new Error(`--modes: ${MODES.join(', ')}, not ${m}`);
const counts = (args[0] ?? '1000,4000,10000').split(',').map(Number);
const info = gpu.adapterInfo;
const adapter = [info?.vendor, info?.architecture, info?.description].filter(Boolean).join(' · ') || 'unknown';
console.log(`adapter: ${adapter}`);

function gpuBusy(): number | null {
  try {
    const m = /"Device Utilization %"=(\d+)/.exec(execSync('ioreg -r -d 1 -c IOAccelerator', { encoding: 'utf8' }));
    return m ? Number(m[1]) : null;
  } catch {
    return null;
  }
}
const sorted = (xs: number[]) => xs.slice().sort((a, b) => a - b);
const median = (xs: number[]) => sorted(xs)[xs.length >> 1] ?? Number.NaN;
const round = (x: number, d = 2) => Number(x.toFixed(d));
const BLOCK_STEPS = 10;

/** Step `blocks` blocks of 10, each timed to the queue's completion; ms a step of each. */
async function timed(world: World, blocks: number): Promise<number[]> {
  const out: number[] = [];
  for (let b = 0; b < blocks; b++) {
    await gpu.queue.onSubmittedWorkDone();
    const t = performance.now();
    for (let s = 0; s < BLOCK_STEPS; s++) world.step();
    await gpu.queue.onSubmittedWorkDone();
    out.push((performance.now() - t) / BLOCK_STEPS);
  }
  return out;
}

const rows = [];
for (const count of counts) {
  let cut: Cut | null = null;
  for (const mode of modes) {
    if (mode !== 'bricks' && !cut) cut = cutBlock(count);
    const busyBefore = gpuBusy();
    const world = await World.create({ device: gpu, ...worldOptions(count) });
    const t0 = performance.now();
    const scene = buildMarble(world, mode, count, cut);
    const buildMs = performance.now() - t0;
    const start = scene.pieces.map(b => b.position);
    const hz = Math.round(1 / world.dt);
    // Settle: 2 s, waiting every 10 steps (as a page's frames do)
    for (let s = 1; s <= 2 * hz; s++) {
      world.step();
      if (s % 10 === 0) await gpu.queue.onSubmittedWorkDone();
    }
    await world.read();
    const moved = (i: number) => Math.hypot(...scene.pieces[i].position.map((p, a) => p - start[i][a]));
    const rest = {
      farthest: round(Math.max(...scene.pieces.map((_, i) => moved(i))), 3),
      fastest: round(Math.max(...scene.pieces.map(b => Math.hypot(...b.velocity))), 3),
    };
    // Keep the same time before the throw as the original 100 steps at 60 Hz.
    const atRest = await timed(world, 10 * hz / 60);
    // Throw a ball at the front face, a third of the way up
    const to: [number, number, number] = [0, BLOCK[1] / 3, BLOCK[2] / 2];
    scene.fire([to[0], to[1] + 1, to[2] + 10], to);
    const collapse: number[] = [];
    for (let r = 0; r < 6; r++) {
      collapse.push(...await timed(world, hz / BLOCK_STEPS));
      await world.read();
    }
    if (world.error) throw world.error;
    const lost = scene.pieces.filter(b => !b.position.every(Number.isFinite) || !b.rotation.every(Number.isFinite) || b.position[1] < 0).length;
    const after = scene.pieces.map((_, i) => moved(i));
    const storage = await world.readContactStorage();
    const row = {
      count: scene.pieces.length, mode, joints: scene.joints.length, hz, iterations: world.iterations, margin: world.contactMargin,
      cutMs: mode === 'bricks' ? 0 : round(cut!.ms, 0), buildMs: round(buildMs, 0),
      corners: mode === 'bricks' ? null : { mean: round(cut!.corners.reduce((a, b) => a + b, 0) / cut!.corners.length, 1), max: Math.max(...cut!.corners), simplified: cut!.simplified },
      rest,
      msPerStep: { rest: round(median(atRest)), restMin: round(Math.min(...atRest)), collapse: round(median(collapse)), collapseMin: round(Math.min(...collapse)), collapseMax: round(Math.max(...collapse)) },
      impact: {
        moved: after.filter(d => d > 0.25).length,
        fastest: round(Math.max(...scene.pieces.map(b => Math.hypot(...b.velocity))), 2),
        lost,
        broken: scene.joints.filter(j => j.broken).length,
      },
      heldSteps: storage.heldSteps, overflowSteps: storage.overflowSteps, gpuBusyBefore: busyBefore,
    };
    rows.push(row);
    console.log(JSON.stringify(row));
    world.destroy();
  }
}
if (jsonPath) writeFileSync(jsonPath, `${JSON.stringify({ date: new Date().toISOString(), adapter, note: 'M4 Max, headless Dawn, wall time to queue completion, nothing drawn', rows }, null, 2)}\n`);
process.exit(0);
