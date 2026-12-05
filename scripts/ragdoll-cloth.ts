// Ragdolls on a cloth (STE-3653 D3-11, docs/CLOTH_DESIGN.md §7 row 5; examples/ragdoll-cloth-scene.ts): N capsule
// ragdolls (11 bodies each) dropped in layers onto a pinned 100 × 100 cloth, N = 10 to 450 (110 to 4,950 bodies),
// 10 s at the page's settings (lying, dt 1/120, 30 iterations, particleMarginFraction 0.1; the first runs were standing at
// dt 1/60 and 10 iterations, `--hz 60 --iterations 10 --scene '{"pose":"standing"}'`), read every 0.5 s.
//
// Bounds stated before this script's first run (§7 row 5, "bounded like the loaded-sheet bench; no body through
// the cloth"):
//   - The loaded-sheet bench's: every body and particle finite at every read and none farther than 50 m from the
//     origin (src/avbd3d/bench-deformables.ts' bound); and no contact overflow.
//   - No body through the cloth at any read (throughCloth: a body centre over the cloth's plan below its surface less
//     a particle radius).
// Recorded, not bounded: bodies over the rim (off the cloth's plan), the lowest body centre against the surface
// under it, the cloth's lowest particle (its sag), the fastest ragdoll body at the end, contacts,
// colours, and wall time a frame with the reads.
//
// Options: --ccd <minSpeed> (World ccd on), --fraction <f|off> (particleMarginFraction; off: the World's margin),
// --hz <n> and --iterations <n> (in place of the page's), --particle-iterations <n> (World particleIterations: the
// cloth's iteration count apart from the ragdolls', STE-3653), --scene '<json>' (buildRagdollCloth's measurement options).
// --particle-ccd: World particleCcd on (STE-3728, speculative contacts for moving particle pairs; its two counts recorded);
// --particle-ccd particles: its particle-pair scope (`particleCcd: 'particles'`).
// --time: after the run, 120 more steps unread, timed with the queue drained (the settled step's cost).
// Wall times are tracking numbers on the M4 Max only, taken with whatever else used the GPU (recorded).
//
// Run: node --experimental-transform-types --no-warnings scripts/ragdoll-cloth.ts [10,50,100,200,450] [--ccd v] [--fraction f|off] [--hz n] [--iterations n] [--particle-iterations n] [--particle-ccd [particles]] [--seconds s] [--time] [--json <file>]
import { execSync } from 'node:child_process';
import { writeFileSync } from 'node:fs';
import { buildRagdollCloth, throughCloth, worldOptions } from '../examples/ragdoll-cloth-scene.ts';
import { World, type WorldOptions } from '../src/lib/index.ts';
import { device, skip } from '../tests-gpu/device.ts';

if (!device) {
  console.log(`skipped: ${skip}`);
  process.exit(0);
}
const gpu: GPUDevice = device;
const args = process.argv.slice(2);
const option = (name: string): string | null => {
  const at = args.indexOf(name);
  return at >= 0 ? args.splice(at, 2)[1] : null;
};
const jsonPath = option('--json');
const ccdArg = option('--ccd');
const fractionArg = option('--fraction');
const SECONDS = Number(option('--seconds') ?? 10);
const hzArg = option('--hz');
const itArg = option('--iterations');
const particleItArg = option('--particle-iterations');
const sceneArg = option('--scene');
const pccdAt = args.indexOf('--particle-ccd');
/** World particleCcd: off, true, or 'particles' (`--particle-ccd particles`, the particle-pair scope). */
const PCCD: boolean | 'particles' = pccdAt < 0 ? false : args[pccdAt + 1] === 'particles' ? (args.splice(pccdAt, 2), 'particles') : (args.splice(pccdAt, 1), true);
const timeAt = args.indexOf('--time');
const timeSteps = timeAt >= 0 && args.splice(timeAt, 1).length > 0;
const sceneOptions = sceneArg ? JSON.parse(sceneArg) : {};
const counts = (args[0] ?? '10,50,100,200,450').split(',').map(Number);
const info = gpu.adapterInfo;
const adapter = [info?.vendor, info?.architecture, info?.description].filter(Boolean).join(' · ') || 'unknown';
console.log(`adapter: ${adapter}`);
function otherGpuWork(): string[] {
  try {
    return execSync('ps -axo pid=,command=', { encoding: 'utf8' }).split('\n')
      .filter((l) => /node( |$)/.test(l) && /gpu\.test|bench[23]d|scripts\//.test(l) && !l.includes('ragdoll-cloth.ts') && !l.includes('--test-concurrency=0'))
      .map((l) => l.trim().replace(/\S*\/(\S+)/g, '$1').slice(0, 140));
  } catch {
    return [];
  }
}
const rows = [];
for (const N of counts) {
  const beside = otherGpuWork();
  const options: Omit<WorldOptions, 'device' | 'renderer'> = { ...worldOptions(N) };
  if (fractionArg === 'off') options.particleMarginFraction = undefined;
  else if (fractionArg !== null) options.particleMarginFraction = Number(fractionArg);
  if (ccdArg !== null) options.ccd = { minSpeed: Number(ccdArg) };
  if (hzArg !== null) options.dt = 1 / Number(hzArg);
  if (itArg !== null) options.iterations = Number(itArg);
  if (particleItArg !== null) options.particleIterations = Number(particleItArg);
  if (PCCD) options.particleCcd = PCCD;
  const world = await World.create({ device: gpu, ...options });
  const scene = buildRagdollCloth(world, N, sceneOptions);
  let through = 0;
  let firstThrough: number | null = null;
  let lowest = Infinity;
  let off = 0;
  let finite = true;
  let farthest = 0;
  let sag = Infinity;
  const t0 = performance.now();
  const frames = Math.round(SECONDS * 60);
  for (let f = 1; f <= frames; f++) {
    world.update(1 / 60);
    if (f % 30) continue;
    await world.read();
    const c = throughCloth(scene);
    if (c.through && firstThrough === null) firstThrough = f / 60;
    through = Math.max(through, c.through);
    lowest = Math.min(lowest, c.lowest);
    off = c.off;
    finite &&= c.finite;
    farthest = Math.max(farthest, c.farthest);
    const p = scene.cloth.set.positions;
    for (let i = 1; i < p.length; i += 3) sag = Math.min(sag, p[i]);
  }
  const wallMs = (performance.now() - t0) / frames;
  // Step time settled: 120 more steps after the run, unread, the queue drained before and after (--time)
  let stepMs: number | null = null;
  if (timeSteps) {
    await gpu.queue.onSubmittedWorkDone();
    const s0 = performance.now();
    for (let s = 0; s < 120; s++) {
      world.step();
      if (s % 10 === 9) await gpu.queue.onSubmittedWorkDone();
    }
    await gpu.queue.onSubmittedWorkDone();
    stepMs = (performance.now() - s0) / 120;
  }
  let fastest = 0;
  for (const b of scene.bodies) fastest = Math.max(fastest, Math.hypot(...b.velocity));
  const counters = await world.solver.readCounters();
  if (world.error) throw world.error;
  world.destroy();
  const held = { finite, within50m: farthest <= 50, overflow: !counters.overflow, noneThrough: through === 0 };
  const row = {
    ragdolls: N, bodies: scene.counts.bodies, particles: scene.counts.particles, radius: scene.cloth.set.radius,
    scene: sceneOptions, hz: Math.round(1 / world.dt), iterations: world.iterations, particleIterations: world.particleIterations, particleMarginFraction: options.particleMarginFraction ?? null, ccd: options.ccd ?? null, particleCcd: PCCD, particleCcdReachCapped: counters.particleCcdReachCapped ?? null, particleCcdCapped: counters.particleCcdCapped ?? null, seconds: SECONDS,
    through, firstThrough, off, lowest, sagLowestParticle: sag, finite, farthest, fastestAt10s: fastest,
    contacts: counters.contacts, colors: counters.colors, overflow: counters.overflow, wallMsPerFrame: wallMs, stepMsSettled: stepMs, held,
    beside: [...new Set([...beside, ...otherGpuWork()])],
  };
  rows.push(row);
  console.log(`ragdolls on cloth ${String(N).padStart(3)} (${row.bodies} bodies, ${sceneArg ?? ''} ${row.hz} Hz, ${row.iterations} it${row.particleIterations !== null ? ` (particles ${row.particleIterations})` : ''}, margin fraction ${row.particleMarginFraction ?? 'off'}, ccd ${row.ccd === true ? 'true' : row.ccd ? row.ccd.minSpeed : 'off'}${PCCD ? `, particleCcd${PCCD === 'particles' ? " 'particles'" : ''}` : ''}): through ${through}${firstThrough !== null ? ` (first at ${firstThrough} s)` : ''}; over the rim ${off}; lowest centre − surface ${(1e3 * lowest).toFixed(1)} mm; cloth low point y ${sag.toFixed(3)} m; farthest ${farthest.toFixed(1)} m; fastest body at the end ${fastest.toFixed(3)} m/s; ${counters.contacts} contacts, ${counters.colors} colours${PCCD ? `; particleCcd: sweeps cut short ${counters.particleCcdReachCapped}, pairs capped ${counters.particleCcdCapped}` : ''}; ${wallMs.toFixed(1)} ms a frame with reads${stepMs !== null ? `, ${stepMs.toFixed(2)} ms a step settled` : ''}${finite ? '' : ' NON-FINITE'}${counters.overflow ? ` OVERFLOW ${counters.overflow}` : ''}; held: ${Object.entries(held).map(([k, v]) => `${k} ${v ? 'yes' : 'NO'}`).join(', ')}${row.beside.length ? `; beside: ${row.beside.join(' | ')}` : ''}`);
}
if (jsonPath) writeFileSync(jsonPath, JSON.stringify({ script: 'scripts/ragdoll-cloth.ts', started: new Date().toISOString(), adapter, rows }, null, 1));
