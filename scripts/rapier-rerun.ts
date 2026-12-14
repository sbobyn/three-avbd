// Rapier comparison rerun on current main (STE-3288): the comparison runner's cases and quality metrics
// (src/comparison/run.ts runOne: timed batches, then a replay that checks every step and must reproduce the timed
// final state), one process per engine and run, under the GPU quiet lock. Rapier is @dimforge/rapier3d-compat 0.21.0
// (the pinned package: the non-SIMD build, single-threaded WASM on Node's main thread); three-avbd is the GPU solver as
// the runner builds it (avbd-gpu-3d: fixed capacity, clashFallback 'serial'), on headless Dawn.
//
// Per (case, variant), `--runs` processes (5 by default; 1 for the outcome-only groups), the variants' order reversed
// on every other run. Each process: a warm-up run (pile-100, 20 steps, same options), then one runOne, then for AVBD a
// GPU-time pass (the same lead-in, then the measured steps in batches of 10 with a timestamp pair on every compute
// pass: Σ in-pass time / steps). Contact-events jobs instead time frames of one step: without events, then with
// every body watched and the events read each frame.
//
// Variants: rapier, rapier-sleep (Rapier's sleeping on), rapier-ccd; avbd (defaults: margin 0.01), avbd-m0.001,
// avbd-direct (GpuSolverOptions.directPrimal, sized by one counters readback before the measured steps, as a World's
// readbacks would), avbd-sleep (defaultSleep() with directPrimal, as a World made with sleep; encoded every step: the
// solver has no World to skip a quiescent step), avbd-ccd (ccd at true's speed with ccdDynamic).
// A run during which another node GPU process was busy (seen before or after it) is rerun, up to 3 attempts; one still
// disturbed after that is kept and listed in `otherGpuWorkSeen`.
// `name@N` sets that engine's iteration count. M4 Max only: no claim for the M1 or the GTX 1080.
//
// Run: node --experimental-transform-types --no-warnings scripts/rapier-rerun.ts [--groups rest,hcp,...] [--cases ring-110k,...] [--variants avbd,...]
//      [--runs N] [--lock <file>] [--json <file>]
import { spawn } from 'node:child_process';
import { existsSync, readFileSync, unlinkSync, writeFileSync } from 'node:fs';
import { cpus, platform, release } from 'node:os';
import { fileURLToPath } from 'node:url';
import { create, globals } from 'webgpu';
import { createAdapter, initializeRapier, type Engine } from '../src/comparison/adapters.ts';
import { DEFAULTS, runOne, type Options, type Result } from '../src/comparison/run.ts';
import { makeScene, SCENE_VALIDITY, type CaseName } from '../src/comparison/scenes.ts';
import { STATE_SIZE } from '../src/comparison/quality.ts';
import { gitProvenance } from './git-provenance.ts';
import { otherGpuWork, quantile } from './nedo-web-sim-timing.ts';

const SELF = 'rapier-rerun.ts';
const BASES: Record<string, { engine: Engine; options: Partial<Options> }> = {
  rapier: { engine: 'rapier', options: {} },
  'rapier-sleep': { engine: 'rapier', options: { rapierSleeping: true } },
  'rapier-ccd': { engine: 'rapier', options: { rapierCcd: true } },
  avbd: { engine: 'avbd', options: {} },
  'avbd-m0.001': { engine: 'avbd', options: { avbdMargin: 0.001 } },
  'avbd-direct': { engine: 'avbd', options: { avbdDirectPrimal: true } },
  // as a World made with sleep: directPrimal on by default (CHANGELOG 0.4.0-rc.1, STE-3332)
  'avbd-sleep': { engine: 'avbd', options: { avbdSleep: true, avbdDirectPrimal: true } },
  'avbd-ccd': { engine: 'avbd', options: { avbdCcd: true } },
};
interface Job { group: string; case: CaseName; iterations: number; lead: number; steps: number; variants: string[]; mode?: 'events'; runs?: number }
const SWEEP = ['rapier@4', 'rapier@16', 'rapier@64', 'avbd@4', 'avbd@10', 'avbd@16', 'avbd@32'];
const ALL_REST = ['rapier', 'rapier-sleep', 'avbd', 'avbd-m0.001', 'avbd-direct', 'avbd-sleep'];
const CCD = ['rapier', 'rapier-ccd', 'avbd', 'avbd-ccd'];
export const JOBS: Job[] = [
  // Small and 10k resting grids (Rapier won rest-grid-1k on 2026-11-01); 10 s measured, for the resting target
  ...(['rest-grid-100', 'rest-grid-1k', 'rest-grid-10k'] as const).map((c) => ({ group: 'rest', case: c, iterations: 4, lead: 120, steps: 600, variants: ALL_REST })),
  // The close-packed sphere stack (Rapier 4-5× faster on 2026-11-02, both meeting the target at margin 0.001)
  ...[4, 10].map((iterations) => ({ group: 'hcp', case: 'sphere-pile-hcp-100' as const, iterations, lead: 120, steps: 600, variants: ['rapier', 'avbd', 'avbd-m0.001', 'avbd-direct'] })),
  // Piles at rest: the final-window protocol (40 s lead, 600 measured, last 60)
  { group: 'pile', case: 'pile-1k-settled', iterations: 4, lead: 2400, steps: 600, variants: ALL_REST },
  { group: 'pile', case: 'pile-1k-settled', iterations: 10, lead: 2400, steps: 600, variants: ['rapier', 'avbd-m0.001'] },
  { group: 'pile', case: 'pile-10k-settled', iterations: 4, lead: 2400, steps: 600, variants: ALL_REST },
  { group: 'pile', case: 'pile-10k-settled', iterations: 10, lead: 2400, steps: 600, variants: ['rapier', 'avbd-m0.001'] },
  // Scale
  { group: 'scale', case: 'ring-9k', iterations: 4, lead: 60, steps: 120, variants: ['rapier', 'rapier-sleep', 'avbd', 'avbd-direct'] },
  { group: 'scale', case: 'ring-110k', iterations: 4, lead: 30, steps: 60, variants: ['rapier', 'avbd', 'avbd-direct'] },
  // Analytic trajectories (Rapier ahead in October 2026): outcome only
  ...(['free-fall', 'slide', 'spin'] as const).map((c) => ({ group: 'analytic', case: c, iterations: 10, lead: 0, steps: 120, variants: ['rapier', 'avbd'], runs: 1 })),
  // Small jointed systems and stacks: an iteration sweep on each engine, to match accuracy
  ...(['chain-20', 'chain-heavy', 'stack-50', 'stack-heavy'] as const).map((c) => ({ group: 'joints', case: c, iterations: 4, lead: 0, steps: 600, variants: SWEEP })),
  // CCD: outcome only
  ...(['impact-1', 'impact-100', 'impact-1000'] as const).map((c) => ({ group: 'ccd', case: c, iterations: 4, lead: 0, steps: 15, variants: CCD, runs: 1 })),
  { group: 'ccd', case: 'impact-rotate', iterations: 4, lead: 0, steps: 1, variants: CCD, runs: 1 },
  { group: 'ccd', case: 'impact-graze', iterations: 4, lead: 0, steps: 30, variants: CCD, runs: 1 },
  { group: 'ccd', case: 'impact-train', iterations: 4, lead: 0, steps: 600, variants: CCD, runs: 1 },
  // Contact-events cost: frames of one step, without and with events
  { group: 'events', case: 'sphere-pile-hcp-100', iterations: 4, lead: 120, steps: 300, variants: ['rapier', 'avbd'], mode: 'events' },
  { group: 'events', case: 'pile-1k-settled', iterations: 4, lead: 120, steps: 300, variants: ['rapier', 'avbd'], mode: 'events' },
];

function variantOptions(variant: string, job: Job): { engine: Engine; options: Options } {
  const [base, at] = variant.split('@');
  const v = BASES[base];
  if (!v) throw new Error(`unknown variant ${variant}`);
  const iterations = at ? Number(at) : job.iterations;
  return { engine: v.engine, options: { ...DEFAULTS, ...v.options, lead: job.lead, steps: job.steps, repeats: 1, timeoutMs: 3_600_000,
    avbdIterations: iterations, rapierIterations: iterations } };
}

// ---------------------------------------------------------------------------------------------------------------
// Worker

interface WorkerSpec { job: Job; variant: string; run: number }

async function gpuDevice() {
  Object.assign(globalThis, globals);
  const gpu = create([]);
  const adapter = await gpu.requestAdapter();
  if (!adapter) throw new Error('no WebGPU adapter');
  // tests-gpu/device.ts's request
  const device = await adapter.requestDevice({
    requiredFeatures: (['timestamp-query'] as GPUFeatureName[]).filter((f) => adapter.features.has(f)),
    requiredLimits: { maxStorageBufferBindingSize: adapter.limits.maxStorageBufferBindingSize, maxBufferSize: adapter.limits.maxBufferSize, maxStorageBuffersPerShaderStage: adapter.limits.maxStorageBuffersPerShaderStage },
  });
  (globalThis as { __dawn?: unknown }).__dawn = [gpu, adapter, device];
  const errors: string[] = [];
  device.onuncapturederror = (e) => { errors.push(e.error.message); };
  const info = adapter.info;
  return { device, errors, adapter: [info.vendor, info.architecture, info.description].filter(Boolean).join(' · ') };
}

/** Pass timestamps on every compute pass begun while armed; harvest gives Σ(end − begin) in ms. */
function passTimer(device: GPUDevice) {
  const CAP = 4096;
  const querySet = device.createQuerySet({ type: 'timestamp', count: CAP });
  const resolveBuffer = device.createBuffer({ size: CAP * 8, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC });
  const readback = device.createBuffer({ size: CAP * 8, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
  let next = 0, armed = false, alreadyTimed = 0, overCap = 0;
  const begin = GPUCommandEncoder.prototype.beginComputePass;
  GPUCommandEncoder.prototype.beginComputePass = function (this: GPUCommandEncoder, descriptor?: GPUComputePassDescriptor) {
    if (armed) {
      if (descriptor?.timestampWrites) alreadyTimed++;
      else if (next + 2 > CAP) overCap++;
      else { descriptor = { ...descriptor, timestampWrites: { querySet, beginningOfPassWriteIndex: next, endOfPassWriteIndex: next + 1 } }; next += 2; }
    }
    return begin.call(this, descriptor);
  };
  return {
    arm(on: boolean) { armed = on; },
    get alreadyTimed() { return alreadyTimed; },
    get overCap() { return overCap; },
    async harvest(): Promise<{ ms: number; passes: number }> {
      const n = next;
      next = 0;
      if (n === 0) return { ms: 0, passes: 0 };
      const encoder = device.createCommandEncoder();
      encoder.resolveQuerySet(querySet, 0, n, resolveBuffer, 0);
      encoder.copyBufferToBuffer(resolveBuffer, 0, readback, 0, n * 8);
      device.queue.submit([encoder.finish()]);
      await readback.mapAsync(GPUMapMode.READ, 0, n * 8);
      const t = new BigUint64Array(readback.getMappedRange(0, n * 8).slice(0));
      readback.unmap();
      let sum = 0n;
      for (let i = 0; i < n; i += 2) sum += t[i + 1] - t[i];
      return { ms: Number(sum) / 1e6, passes: n / 2 };
    },
  };
}

/** What a CCD case's endpoint says: whether the sphere got past the brick, or was hit at all. */
function impactOutcome(name: string, r: Result) {
  const e = r.endpointStates;
  if (!e) return null;
  const at = (s: number[], body: number, k: number) => s[body * STATE_SIZE + k];
  if (name === 'impact-rotate') return { sphereSpeedAfter: Math.hypot(at(e.final, 2, 7), at(e.final, 2, 8), at(e.final, 2, 9)), hit: Math.hypot(at(e.final, 2, 7), at(e.final, 2, 8), at(e.final, 2, 9)) > 1e-6 };
  if (name.startsWith('impact-') && /\d$/.test(name)) {
    // bodies: ground, brick (y = 0), sphere (from y = −6 at +30 m/s)
    const sphereY = at(e.final, 2, 1), brickY = at(e.final, 1, 1);
    return { sphereY, brickY, brickVy: at(e.final, 1, 8), sphereVy: at(e.final, 2, 8), tunnelled: sphereY > brickY };
  }
  return null;
}

async function worker(spec: WorkerSpec) {
  const { job, variant } = spec;
  const { engine, options } = variantOptions(variant, job);
  const rapierVersion = await initializeRapier();
  const gpu = engine === 'avbd' ? await gpuDevice() : null;
  const device = gpu?.device as GPUDevice;
  const timer = gpu ? passTimer(device) : null;
  const scene = makeScene(job.case);
  const guard = () => { if (gpu?.errors.length) throw new Error(gpu.errors.join('; ')); };
  const warm = await runOne(engine, makeScene('pile-100'), -1, { ...options, lead: 0, steps: 20 }, device, guard);
  if (warm.status !== 'completed') throw new Error(`warm-up: ${warm.error ?? warm.status}`);
  const out: Record<string, unknown> = { rapierVersion, adapter: gpu?.adapter ?? null };

  if (job.mode === 'events') {
    const frames = async (watch: boolean) => {
      const a = await createAdapter(engine, scene, options, device);
      try {
        for (let i = 0; i < job.lead; i++) { a.step(); if (i % 10 === 9) await a.complete(); }
        await a.complete();
        if (watch) { a.watchContacts!(); await a.readContactEvents!(); }
        const ms: number[] = [];
        let events = 0;
        for (let f = 0; f < job.steps; f++) {
          const t0 = performance.now();
          a.step();
          await a.complete();
          if (watch) events += await a.readContactEvents!();
          ms.push(performance.now() - t0);
          guard();
        }
        return { ms, events };
      } finally { a.destroy(); }
    };
    const plain = await frames(false), watched = await frames(true);
    out.events = { framesMs: plain.ms, framesWithEventsMs: watched.ms, events: watched.events };
  } else {
    const result = await runOne(engine, scene, spec.run, options, device, guard);
    const { qualitySamples: _q, endpointStates: _e, ...kept } = result;
    out.result = kept;
    out.impact = impactOutcome(job.case, result);
    // A failed run (a replay that did not reproduce the timed state, a timeout) is reported as such, not timed further
    if (timer && result.status === 'completed') {
      const a = await createAdapter(engine, scene, options, device);
      try {
        for (let i = 0; i < job.lead; i++) { a.step(); if (i % 10 === 9) await a.complete(); }
        await a.complete();
        await a.prepare?.();
        const perStep: number[] = [];
        let passes = 0;
        for (let done = 0; done < job.steps;) {
          const n = Math.min(10, job.steps - done);
          timer.arm(true);
          for (let k = 0; k < n; k++) a.step();
          timer.arm(false);
          await a.complete();
          const h = await timer.harvest();
          perStep.push(h.ms / n); passes = h.passes / n;
          done += n;
        }
        guard();
        out.gpu = { perStepMs: perStep, passesPerStep: passes, alreadyTimed: timer.alreadyTimed, overCap: timer.overCap };
      } finally { a.destroy(); }
    }
  }
  if (gpu?.errors.length) throw new Error(`${gpu.errors.length} uncaptured GPU errors; the first: ${gpu.errors[0]}`);
  return out;
}

// ---------------------------------------------------------------------------------------------------------------
// Orchestrator

const sleep = (ms: number) => new Promise((resolve) => setTimeout(resolve, ms));
let heldLock: string | null = null;
process.on('exit', () => { if (heldLock) try { unlinkSync(heldLock); } catch { /* gone */ } });
for (const signal of ['SIGINT', 'SIGTERM'] as const) process.on(signal, () => process.exit(130));
/** Wait while the lock exists or another node GPU process is busy (idle waiters ignored), then create it. */
async function lock(path: string): Promise<void> {
  for (;;) {
    if (!existsSync(path) && otherGpuWork(SELF).length === 0) {
      try { writeFileSync(path, `${process.pid} ${SELF} ${new Date().toISOString()}\n`, { flag: 'wx' }); heldLock = path; return; } catch { /* raced */ }
    }
    await sleep(2000);
  }
}
function unlock(): void { if (heldLock) { try { unlinkSync(heldLock); } catch { /* gone */ } heldLock = null; } }

function runWorker(spec: WorkerSpec): Promise<Record<string, unknown>> {
  return new Promise((done, fail) => {
    const child = spawn(process.execPath, ['--experimental-transform-types', '--no-warnings', fileURLToPath(import.meta.url), '--worker', JSON.stringify(spec)], { stdio: ['ignore', 'pipe', 'pipe'] });
    let out = '', err = '';
    child.stdout.on('data', (c) => { out += c; });
    child.stderr.on('data', (c) => { err += c; });
    child.on('error', fail);
    child.on('close', (code) => {
      const line = out.split('\n').find((l) => l.startsWith('RESULT '));
      if (code !== 0 || !line) fail(new Error(`exit ${code}: ${(err || out).slice(-3000)}`));
      else done(JSON.parse(line.slice(7)));
    });
  });
}

const r3 = (v: number | null | undefined, d = 3) => (v === null || v === undefined || !Number.isFinite(v) ? null : Number(v.toFixed(d)));

function summarise(job: Job, variant: string, rows: Record<string, unknown>[]) {
  const { engine, options } = variantOptions(variant, job);
  const iterations = engine === 'rapier' ? options.rapierIterations : options.avbdIterations;
  const base = { group: job.group, case: job.case, validity: SCENE_VALIDITY[job.case] ?? null, variant, engine, iterations, lead: job.lead, steps: job.steps, runs: rows.length };
  if (job.mode === 'events') {
    const ev = rows.map((r) => r.events as { framesMs: number[]; framesWithEventsMs: number[]; events: number });
    const plain = ev.flatMap((e) => e.framesMs), watched = ev.flatMap((e) => e.framesWithEventsMs);
    return { ...base, frameMs: { p50: r3(quantile(plain, 0.5)), p95: r3(quantile(plain, 0.95)) }, frameWithEventsMs: { p50: r3(quantile(watched, 0.5)), p95: r3(quantile(watched, 0.95)) },
      eventCostMsP50: r3(quantile(watched, 0.5) - quantile(plain, 0.5)), eventsPerRun: ev.map((e) => e.events) };
  }
  const failures = rows.map((r) => (r.failed as string | undefined) ?? ((r.result as Result).status !== 'completed' ? `${(r.result as Result).status}: ${(r.result as Result).error}` : null)).filter((f): f is string => f !== null);
  const results = rows.filter((r) => !r.failed && (r.result as Result).status === 'completed').map((r) => r.result as Result);
  if (!results.length) return { ...base, failures };
  const samples = results.flatMap((r) => r.samplesMs);
  const gpu = rows.map((r) => r.gpu as { perStepMs: number[]; passesPerStep: number; alreadyTimed: number; overCap: number } | undefined).filter((g) => g);
  const first = results[0];
  const fw = first.finalWindow;
  const sameQuality = results.every((r) => JSON.stringify(r.finalQuality) === JSON.stringify(first.finalQuality));
  return {
    ...base, failures,
    msPerStep: { median: r3(quantile(samples, 0.5)), p95: r3(quantile(samples, 0.95)), mean: r3(results.reduce((s, r) => s + r.meanMs!, 0) / results.length), runMedians: results.map((r) => r3(r.medianMs)) },
    gpuMsPerStep: gpu.length ? { p50: r3(quantile(gpu.flatMap((g) => g!.perStepMs), 0.5)), p95: r3(quantile(gpu.flatMap((g) => g!.perStepMs), 0.95)), passesPerStep: gpu[0]!.passesPerStep, alreadyTimed: gpu.map((g) => g!.alreadyTimed), overCap: gpu.map((g) => g!.overCap) } : null,
    buildMs: r3(quantile(results.map((r) => r.buildMs), 0.5), 1),
    replayMatches: results.every((r) => r.replayMatches), qualityIdenticalAcrossRuns: sameQuality,
    quality: {
      worstFloorMm: r3(1e3 * first.worstQuality!.maxFloorPenetration, 2), worstPairMm: first.maxContactDepth === undefined ? null : r3(1e3 * first.maxContactDepth, 2),
      contactTargetMet: first.contactTargetMet ?? null, restingTargetMet: first.restingTargetMet ?? null,
      finalMaxSpeed: r3((first.finalQuality as unknown as { maxSpeed?: number })?.maxSpeed, 4),
      finalWindow: fw ? { floorMaxMm: r3(1e3 * fw.maxFloorPenetration, 2), pairMaxMm: fw.maxContactDepth === null ? null : r3(1e3 * fw.maxContactDepth, 2), maxSpeed: r3(fw.maxSpeed, 4), restFraction: r3(fw.restFraction, 4), contactTargetMet: fw.contactTargetMet, settled: fw.settled } : null,
      physical: first.physical ? { maxJointErrorMm: r3(1e3 * first.physical.maxJointError, 3), maxTrajectoryErrorM: r3(first.physical.maxTrajectoryError, 5), maxVelocityError: r3(first.physical.maxVelocityError, 5),
        maxAngularErrorRad: r3(first.physical.maxAngularError, 5), finalRelativeEnergyChange: r3(first.physical.final.relativeEnergyChange, 4) } : null,
      impact: rows[0].impact ?? null,
    },
    settings: first.settings,
  };
}

async function orchestrate(args: string[]) {
  const take = (flag: string) => { const at = args.indexOf(flag); return at >= 0 ? args.splice(at, 2)[1] : undefined; };
  const groups = take('--groups')?.split(',');
  const cases = take('--cases')?.split(',');
  const variants = take('--variants')?.split(',');
  const runsOverride = take('--runs');
  const lockPath = take('--lock');
  const jsonPath = take('--json');
  const jobs = JOBS.filter((j) => (!groups || groups.includes(j.group)) && (!cases || cases.includes(j.case)))
    .map((j) => (variants ? { ...j, variants: j.variants.filter((v) => variants.includes(v)) } : j)).filter((j) => j.variants.length);
  const rows: Record<string, unknown>[] = [];
  const beside: string[] = [];
  const started = Date.now();
  for (const job of jobs) {
    const runs = runsOverride ? Number(runsOverride) : job.runs ?? 5;
    const per = new Map<string, Record<string, unknown>[]>(job.variants.map((v) => [v, []]));
    for (let run = 0; run < runs; run++) {
      for (const variant of run % 2 === 0 ? job.variants : [...job.variants].reverse()) {
        for (let attempt = 1; ; attempt++) {
        if (lockPath) await lock(lockPath);
        const before = otherGpuWork(SELF);
        try {
          const t0 = performance.now();
          const row = await runWorker({ job, variant, run }).catch((e: Error): Record<string, unknown> => ({ failed: e.message }));
          const after = otherGpuWork(SELF);
          if (before.length || after.length) {
            const seen = `${job.case} it${job.iterations} ${variant} #${run + 1} attempt ${attempt}: ${[...new Set([...before, ...after])].join(', ')}`;
            if (attempt < 3) { console.log(`disturbed, rerunning: ${seen}`); continue; }
            beside.push(seen);
          }
          per.get(variant)!.push(row);
          const r = row.result as Result | undefined;
          console.log(`${job.case} it${job.iterations} ${variant} #${run + 1}: ${'failed' in row ? `FAILED ${String(row.failed).slice(0, 300)}` : r ? `${r.status}, median ${r3(r.medianMs)} ms/step${r.error ? ` ${r.error}` : ''}` : 'events'} (${((performance.now() - t0) / 1000).toFixed(0)} s)`);
        } finally { unlock(); }
        break;
        }
      }
    }
    for (const variant of job.variants) {
      const s = summarise(job, variant, per.get(variant)!);
      rows.push(s);
      console.log(JSON.stringify({ case: s.case, variant, iterations: s.iterations, ms: (s as { msPerStep?: unknown }).msPerStep ?? (s as { frameMs?: unknown }).frameMs, gpu: (s as { gpuMsPerStep?: unknown }).gpuMsPerStep ?? null }));
    }
    if (jsonPath) writeFileSync(`${jsonPath}.partial`, JSON.stringify(rows, null, 2) + '\n');
  }
  const git = gitProvenance(fileURLToPath(new URL('..', import.meta.url)));
  const report = {
    date: new Date().toISOString().slice(0, 10),
    machine: 'Apple M4 Max (dev machine); no claim for the M1 or the GTX 1080',
    environment: { node: process.version, os: `${platform()} ${release()}`, cpu: cpus()[0]?.model, logicalCpus: cpus().length,
      webgpu: JSON.parse(readFileSync(fileURLToPath(new URL('../node_modules/webgpu/package.json', import.meta.url)), 'utf8')).version,
      rapier: { package: '@dimforge/rapier3d-compat', version: JSON.parse(readFileSync(fileURLToPath(new URL('../node_modules/@dimforge/rapier3d-compat/package.json', import.meta.url)), 'utf8')).version, threads: 1, build: 'compat: WASM inlined as base64, non-SIMD, single-threaded; runs on the Node main thread' } },
    source: { head: git.head, dirty: git.dirty },
    timing: 'runOne: batches of 10 steps waited for completion; ms/step median and p95 are over every batch of every run (batch averages), mean is step-weighted per run then averaged. GPU: Σ in-pass timestamp time over each batch / steps, a separate run with the same lead-in',
    quietLock: lockPath ? 'shared lock file' : null, otherGpuWorkSeen: beside, minutes: Math.round((Date.now() - started) / 60000),
    rows,
  };
  if (jsonPath) { writeFileSync(jsonPath, JSON.stringify(report, null, 2) + '\n'); try { unlinkSync(`${jsonPath}.partial`); } catch { /* none */ } }
}

if (process.argv[1] === fileURLToPath(import.meta.url)) {
  const args = process.argv.slice(2);
  if (args[0] === '--worker') {
    const result = await worker(JSON.parse(args[1]) as WorkerSpec);
    process.stdout.write(`RESULT ${JSON.stringify(result)}\n`, () => process.exit(0));
  } else {
    await orchestrate(args);
    process.exit(0);
  }
}
