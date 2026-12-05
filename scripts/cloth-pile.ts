// The cloth pile (STE-3653 D3-11, docs/CLOTH_DESIGN.md §7 row 4; examples/cloth-pile-scene.ts): S self-colliding
// 32 × 32 sheets dropped in a column onto a fixed sphere and box, S = 4, 8, 16, 32 and 64, 10 s at the page's
// settings (dt 1/120, 10 iterations; `--hz 60 --iterations 20` gives the first runs' 1/60 and 20), read every 0.5 s.
//
// Bounds stated before this script's first run (§7 row 4, read as follows):
//   - "No two non-excluded particles closer than r after settling": the closest pair that no edge joins and that is
//     not a hinge's two opposite vertices, over the samples from 8 to 10 s, at least r. The worst over the whole run
//     is recorded against r − margin − 1 mm (the self-collision test's bound) and not bounded here.
//   - "No NaN": every particle finite at every sample; and no contact overflow.
//   - "Pile height within 20% of the stacked thickness bound": over the box's top, column by column (pileOverBox),
//     the top layer's height against the stacked height of the layers in that column; the median column's ratio at
//     10 s within 0.8 to 1.2. (The tallest particle against S × (2r − margin), the C1 measurement's reading, is
//     recorded beside it: the sphere and box prop the pile up, so it is not a stacked height.)
// Also recorded: kinetic energy per kilogram at 10 s, contacts, colours, wall time a 1/60 s frame with the reads (one
// step at 60 Hz, two at 120 Hz).
//
// Each 1/60 s frame waits for the GPU after its update, as a page's animation frame is paced (STE-3728): the World
// grows contact storage when its own counter readback resolves, which needs the GPU to reach it and the event loop to
// turn, and until then the overflow guard holds the steps. Without the wait (the script before STE-3728, `--no-yield`),
// 30 frames were queued back to back between reads and a quarter of a 60 Hz run's steps were held; yielding to the
// event loop alone (setImmediate) left the GPU queue behind and held nearly as many. Held steps are recorded.
//
// `--particle-ccd` turns on World `particleCcd` (STE-3728, speculative contacts for moving particle pairs;
// `--particle-ccd particles`: its particle-pair scope, `particleCcd: 'particles'`); the counts
// of its two bounds (sweeps cut short, pairs dropped past the cap; cumulative) are recorded, and with it or without,
// the pairs found at each 0.5 s sample (the peak, and at 10 s). With `--profile`, one step after each sample is
// profiled as well (its GPU time summed over the phases: the peak, during the landing).
//
// Wall times are tracking numbers on the M4 Max only, taken with whatever else used the GPU (recorded).
//
// Run: node --experimental-transform-types --no-warnings scripts/cloth-pile.ts [4,8,16,32,64] [--hz 60] [--iterations n] [--no-yield] [--particle-ccd [particles]] [--profile] [--json <file>]
import { execSync } from 'node:child_process';
import { writeFileSync } from 'node:fs';
import { buildClothPile, closestPair, MARGIN, pileOverBox, SHEET_PARTICLES, WORLD, worldOptions } from '../examples/cloth-pile-scene.ts';
import { World } from '../src/lib/index.ts';
import { device, skip } from '../tests-gpu/device.ts';

if (!device) {
  console.log(`skipped: ${skip}`);
  process.exit(0);
}
const gpu: GPUDevice = device;
const args = process.argv.slice(2);
const jsonAt = args.indexOf('--json');
const jsonPath = jsonAt >= 0 ? args.splice(jsonAt, 2)[1] : null;
const hzAt = args.indexOf('--hz');
const HZ = hzAt >= 0 ? Number(args.splice(hzAt, 2)[1]) : Math.round(1 / WORLD.dt);
const itAt = args.indexOf('--iterations');
const ITERATIONS = itAt >= 0 ? Number(args.splice(itAt, 2)[1]) : WORLD.iterations;
const noYieldAt = args.indexOf('--no-yield');
const YIELD = !(noYieldAt >= 0 && args.splice(noYieldAt, 1).length > 0);
const profileAt = args.indexOf('--profile');
const PROFILE = profileAt >= 0 && args.splice(profileAt, 1).length > 0;
const pccdAt = args.indexOf('--particle-ccd');
/** World particleCcd: off, true, or 'particles' (`--particle-ccd particles`, the particle-pair scope). */
const PCCD: boolean | 'particles' = pccdAt < 0 ? false : args[pccdAt + 1] === 'particles' ? (args.splice(pccdAt, 2), 'particles') : (args.splice(pccdAt, 1), true);
const counts = (args[0] ?? '4,8,16,32,64').split(',').map(Number);
const info = gpu.adapterInfo;
const adapter = [info?.vendor, info?.architecture, info?.description].filter(Boolean).join(' · ') || 'unknown';
console.log(`adapter: ${adapter}`);
function otherGpuWork(): string[] {
  try {
    return execSync('ps -axo pid=,command=', { encoding: 'utf8' }).split('\n')
      .filter((l) => /node( |$)/.test(l) && /gpu\.test|bench[23]d|scripts\//.test(l) && !l.includes('cloth-pile.ts') && !l.includes('--test-concurrency=0'))
      .map((l) => l.trim().replace(/\S*\/(\S+)/g, '$1').slice(0, 140));
  } catch {
    return [];
  }
}
const median = (xs: number[]) => {
  const s = xs.slice().sort((a, b) => a - b);
  return s.length ? s[s.length >> 1] : Number.NaN;
};
const rows = [];
for (const S of counts) {
  const beside = otherGpuWork();
  const world = await World.create({ device: gpu, ...worldOptions(S), dt: 1 / HZ, iterations: ITERATIONS, ...(PCCD ? { particleCcd: PCCD } : {}) });
  const pile = buildClothPile(world, S);
  const r = pile.radius;
  let finite = true;
  let worst = Infinity;
  let settled = Infinity;
  const t0 = performance.now();
  const seconds = 10;
  const pairs: number[] = [];
  const stepMs: number[] = [];
  let profiled: Promise<number | null> | null = null;
  for (let f = 1; f <= seconds * 60; f++) {
    world.update(1 / 60);
    if (YIELD) await gpu.queue.onSubmittedWorkDone();
    if (profiled) {
      const ms = await profiled;
      if (ms !== null) stepMs.push(ms);
      profiled = null;
    }
    if (f % 30) continue;
    await world.read();
    pairs.push((await world.solver.readCounters()).pairs);
    // The next frame's first step, its GPU total (none if the timer is busy)
    if (PROFILE) profiled = Promise.race([new Promise<number>((resolve) => world.solver.profileNextStep((p) => resolve(p.total))), new Promise<null>((resolve) => setTimeout(() => resolve(null), 2000))]);
    const c = closestPair(pile.sheets, 2 * r, r);
    finite &&= c.finite;
    worst = Math.min(worst, c.min);
    if (f >= 8 * 60) settled = Math.min(settled, c.min);
  }
  const wallMs = (performance.now() - t0) / (seconds * 60);
  const column = pileOverBox(pile);
  let top = -Infinity;
  let ke = 0;
  for (const s of pile.sheets) {
    const p = s.set.positions;
    const v = s.set.velocities;
    for (let i = 1; i < p.length; i += 3) top = Math.max(top, p[i]);
    for (let i = 0; i < v.length; i++) ke += 0.5 * v[i] * v[i];
  }
  ke /= S * SHEET_PARTICLES;
  const counters = await world.solver.readCounters();
  const landingMs = stepMs;
  const storage = await world.readContactStorage();
  if (world.error) throw world.error;
  // --profile: after the 10 s, each phase's GPU time over 8 single profiled steps (median), and wall time a 1/60 s
  // frame with no readback (what the page runs), over 120 frames
  let profile: Record<string, number> | null = null;
  let unreadMs: number | null = null;
  if (PROFILE) {
    const steps: Record<string, number>[] = [];
    for (let k = 0; k < 8; k++) {
      const got = new Promise<Record<string, number>>((resolve) => world.solver.profileNextStep((p) => resolve({ ...p })));
      world.step();
      await gpu.queue.onSubmittedWorkDone();
      steps.push(await Promise.race([got, new Promise<Record<string, number>>((_, reject) => setTimeout(() => reject(new Error('no timestamp-query profile')), 5000))]));
    }
    profile = Object.fromEntries(Object.keys(steps[0]).map((k) => [k, median(steps.map((p) => p[k]))]));
    await gpu.queue.onSubmittedWorkDone();
    const u0 = performance.now();
    for (let f = 0; f < 120; f++) world.update(1 / 60);
    await gpu.queue.onSubmittedWorkDone();
    unreadMs = (performance.now() - u0) / 120;
  }
  world.destroy();
  const ratio = median(column.ratios);
  const held = { settled: settled >= r, finite, overflow: !counters.overflow, height: ratio >= 0.8 && ratio <= 1.2 };
  const row = { hz: HZ, iterations: world.iterations, sheets: S, particles: S * SHEET_PARTICLES, r, worst, settled, finite, overflow: counters.overflow, columns: column.ratios.length, medianRatio: ratio, minRatio: Math.min(...column.ratios), maxRatio: Math.max(...column.ratios), medianLayers: median(column.layers), maxLayers: Math.max(...column.layers), top, stackedAll: S * (2 * r - MARGIN), keJPerKg: ke, contacts: counters.contacts, colors: counters.colors, yieldEachFrame: YIELD, particleCcd: PCCD, pairsAt10s: pairs[pairs.length - 1], peakPairs: Math.max(...pairs), pairSamples: pairs, particleCcdReachCapped: counters.particleCcdReachCapped ?? null, particleCcdCapped: counters.particleCcdCapped ?? null, ...(PROFILE ? { sampledStepGpuMs: landingMs, peakSampledStepGpuMs: Math.max(...landingMs) } : {}), heldSteps: storage.heldSteps, overflowSteps: storage.overflowSteps, steps: world.stepCount, wallMsPerFrame: wallMs, ...(PROFILE ? { gpuMsPerStep: profile, unreadMsPerFrame: unreadMs } : {}), held, beside: [...new Set([...beside, ...otherGpuWork()])] };
  rows.push(row);
  console.log(`pile ${String(S).padStart(2)} sheets at ${HZ} Hz, ${row.iterations} it (${row.particles} particles, r ${(1e3 * r).toFixed(1)} mm): closest pair 8–10 s ${(1e3 * settled).toFixed(1)} mm (bound r), worst ${(1e3 * worst).toFixed(1)} mm (r − margin − 1 mm ${(1e3 * (r - MARGIN - 1e-3)).toFixed(1)}); over the box ${row.columns} columns of 2+ layers (median ${row.medianLayers}, most ${row.maxLayers}): height / stacked median ${ratio.toFixed(2)} (${row.minRatio.toFixed(2)}–${row.maxRatio.toFixed(2)}); tallest ${(1e3 * top).toFixed(0)} mm (S × (2r − margin) ${(1e3 * row.stackedAll).toFixed(0)}); KE ${ke.toExponential(1)} J/kg; ${counters.contacts} contacts, ${counters.colors} colours; pairs ${row.pairsAt10s} at 10 s, peak ${row.peakPairs}${PCCD ? `; particleCcd${PCCD === 'particles' ? " 'particles'" : ''}: sweeps cut short ${counters.particleCcdReachCapped}, pairs capped ${counters.particleCcdCapped}` : ''}${PROFILE && landingMs.length ? `; sampled step GPU ms peak ${row.peakSampledStepGpuMs!.toFixed(2)}` : ''}; ${storage.heldSteps ?? 'no'} of ${world.stepCount} steps held${YIELD ? '' : ' (no yield)'}; ${wallMs.toFixed(1)} ms a 1/60 s frame with reads${finite ? '' : ' NON-FINITE'}${counters.overflow ? ` OVERFLOW ${counters.overflow}` : ''}; held: ${Object.entries(held).map(([k, v]) => `${k} ${v ? 'yes' : 'NO'}`).join(', ')}${profile ? `; GPU ms a step ${Object.entries(profile).map(([k, v]) => `${k} ${v.toFixed(2)}`).join(', ')}; ${unreadMs!.toFixed(1)} ms a frame unread` : ''}${row.beside.length ? `; beside: ${row.beside.join(' | ')}` : ''}`);
}
if (jsonPath) writeFileSync(jsonPath, JSON.stringify({ script: 'scripts/cloth-pile.ts', started: new Date().toISOString(), adapter, rows }, null, 1));
