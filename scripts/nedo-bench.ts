// Side-by-side benchmark of NeDO-Web-Sim and this library on the same scenes (STE-3774), headless on Node + Dawn.
// Their code is not part of this repository: it is imported unmodified from a local clone you give with --nedo,
// which must be tag v0.3.0 (444eb5381fad94e91637a2be6efe8b451920290c, Apache-2.0,
// https://github.com/scottstts/NeDO-Web-Sim) with no tracked file changed and weights matching their manifest's
// SHA-256s. The only shim: their shaders are Vite `?raw` imports, served here as the file's text by a module hook
// (registered in their worker only). Nothing of theirs is installed, built or copied.
//
// Scenes (theirs as in their tests/browser/benchmark.spec.ts; ours from examples/nedo-web-sim-*-scene.ts):
//   ball   their createTetSphere ball (1,331 v, 6,000 tets), rubber, a plane at y = 0, dt 1/300 s.
//          Theirs at fp32 and f16 with self-contact (their headline row), and fp32 without (their "no-self" row);
//          ours (no self-contact; the plane is a box).
//   cloth  their 10K cloth (10,201 v, 20,000 triangles), corners 0 and 100 pinned, cotton, a plane at y = 0.
//          Theirs at fp32 and f16 with self-contact (their row), and fp32 without; ours with vertex self-collision
//          ('on') and without ('off'), springs and Bergou bending calibrated to their membrane and dihedral.
// Their world: contact { dat: true, selfContact: true, queryRadius: 0.015 } (their benchWorkload default), the
// per-body selfContact for the no-self arms. Both at `--iterations` (default 5, theirs). An iteration is not the same
// unit on both sides.
//
// One library per process: each (scene, arm) runs in its own Node process with the same device request: this
// repository's test device (tests-gpu/device.ts: timestamp-query and the adapter's storage limits) plus shader-f16.
// The adapter, its features, and the precision their world reports are recorded per process. Arms run in passes
// (`--passes`, default 2), the order reversed on every other pass, with the GPU quiet lock held throughout and the
// other node GPU processes logged before and after each process.
//
// Per process, after one untimed run that warms the pipeline cache, `--runs` (default 5) fresh worlds for each of:
//   pipelined    their method (benchmark.spec.ts): 10 steps and a wait (ours: 10 steps and a read, so storage that
//                grows on readbacks has grown), then 12 frames of 5 steps with no wait, one wait; total / 60.
//   frame-paced  the same warm-up, then the rest of the 2 s timeline (118 frames of 5 steps), waiting for the GPU
//                after each frame: ms/step per frame (p50, p95), and the CPU time of each frame's step calls (encode).
//   GPU          the same timeline with a timestamp pair on every compute pass either library begins (a wrapper on
//                beginComputePass that adds timestampWrites when a pass has none; passes that already had their own
//                are counted, not timed), harvested after each frame: Σ(end − begin) / 5 (in-pass time, not the gaps
//                between passes or copies outside them). Apple's timestamps are quantised: use the p50.
// And on the first pass, one quality run of the 2 s timeline, positions and velocities read back (ball: every step;
// cloth: every 5 steps), the metrics computed by one CPU implementation for both (scripts/nedo-bench-quality.ts).
//
// Read with care: Node inflates the CPU cost of each WebGPU call (about 1.7 µs, against far less in a browser), and
// the two libraries make different numbers of calls, so encode and frame-paced times are not browser numbers.
// Pipelined and GPU times are the robust ones. M4 Max only: no claim for the M1 or the GTX 1080.
//
// Run: node --experimental-transform-types --no-warnings scripts/nedo-bench.ts --nedo <clone> [--scenes ball,cloth]
//      [--arms <label,...>] [--passes 2] [--runs 5] [--iterations 5] [--lock <file>] [--json <file>]
import { execFileSync, spawn } from 'node:child_process';
import { createHash } from 'node:crypto';
import { readFileSync, writeFileSync } from 'node:fs';
import { registerHooks } from 'node:module';
import { join, resolve } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { create, globals } from 'webgpu';
import { BallTrack, ClothTrack } from './nedo-bench-quality.ts';
import { otherGpuWork, quantile, takeQuietLock } from './nedo-web-sim-timing.ts';

/** The release the harness is pinned to. */
export const PIN = {
  repository: 'https://github.com/scottstts/NeDO-Web-Sim', tag: 'v0.3.0', commit: '444eb5381fad94e91637a2be6efe8b451920290c',
  manifest: 'assets/weights/nedo-2026-12-05.manifest.json',
} as const;

type Scene = 'ball' | 'cloth';
type Lib = 'theirs' | 'ours';
interface ArmSpec { scene: Scene; label: string; lib: Lib; precision: 'fp32' | 'f16'; selfContact: boolean }
export const ARM_SPECS: readonly ArmSpec[] = [
  { scene: 'ball', label: 'theirs fp32', lib: 'theirs', precision: 'fp32', selfContact: true },
  { scene: 'ball', label: 'theirs f16', lib: 'theirs', precision: 'f16', selfContact: true },
  { scene: 'ball', label: 'theirs fp32 no-self', lib: 'theirs', precision: 'fp32', selfContact: false },
  { scene: 'ball', label: 'ours', lib: 'ours', precision: 'fp32', selfContact: false },
  { scene: 'cloth', label: 'theirs fp32', lib: 'theirs', precision: 'fp32', selfContact: true },
  { scene: 'cloth', label: 'theirs f16', lib: 'theirs', precision: 'f16', selfContact: true },
  { scene: 'cloth', label: 'theirs fp32 no-self', lib: 'theirs', precision: 'fp32', selfContact: false },
  { scene: 'cloth', label: 'ours on', lib: 'ours', precision: 'fp32', selfContact: true },
  { scene: 'cloth', label: 'ours off', lib: 'ours', precision: 'fp32', selfContact: false },
];

const DT = 1 / 300;
const WARMUP = 10;
const PER_FRAME = 5;
const WINDOW_FRAMES = 12;
const TOTAL_STEPS = 600; // 2 s
const TIMELINE_FRAMES = (TOTAL_STEPS - WARMUP) / PER_FRAME;
const SELF = 'nedo-bench.ts';
const round = (v: number, digits = 3) => Number(v.toFixed(digits));
const git = (dir: string, ...args: string[]) => execFileSync('git', ['-C', dir, ...args], { encoding: 'utf8' }).trim();

/** Check the clone at `dir` is the pinned release, unmodified, with the manifest's weights; throws on any mismatch. */
export function verifyClone(dir: string) {
  const problems: string[] = [];
  const commit = git(dir, 'rev-parse', 'HEAD');
  if (commit !== PIN.commit) problems.push(`HEAD is ${commit}, not ${PIN.commit}`);
  const tags = git(dir, 'tag', '--points-at', 'HEAD').split('\n').filter(Boolean);
  if (!tags.includes(PIN.tag)) problems.push(`tag ${PIN.tag} does not point at HEAD (tags: ${tags.join(', ') || 'none'})`);
  const changed = git(dir, 'status', '--porcelain', '--untracked-files=no');
  if (changed) problems.push(`tracked files changed:\n${changed}`);
  const manifest = JSON.parse(readFileSync(join(dir, PIN.manifest), 'utf8')) as { license: string; artifacts: Record<string, { file: string; byteLength: number; sha256: string }> };
  const weights: Record<string, { file: string; sha256: string; byteLength: number }> = {};
  for (const [name, a] of Object.entries(manifest.artifacts)) {
    const bytes = readFileSync(join(dir, 'assets/weights', a.file));
    const sha256 = createHash('sha256').update(bytes).digest('hex');
    if (sha256 !== a.sha256) problems.push(`${a.file}: SHA-256 ${sha256}, manifest ${a.sha256}`);
    if (bytes.length !== a.byteLength) problems.push(`${a.file}: ${bytes.length} B, manifest ${a.byteLength}`);
    weights[name] = { file: a.file, sha256, byteLength: bytes.length };
  }
  if (problems.length) throw new Error(`--nedo ${dir} is not NeDO-Web-Sim ${PIN.tag} as pinned:\n- ${problems.join('\n- ')}`);
  return { commit, tag: PIN.tag, unmodified: true, license: manifest.license, weights };
}

// ---------------------------------------------------------------------------------------------------------------
// Worker: one arm in this process.

interface WorkerSpec { arm: ArmSpec; nedo: string; iterations: number; runs: number; quality: boolean }
interface Sim {
  precision: string;
  warm(): Promise<void>;
  /** One frame: 5 steps, encoded and submitted, not waited. */
  frame(): void;
  step(n: number): void;
  read(): Promise<{ positions: ArrayLike<number>; velocities: ArrayLike<number> }>;
  diagnostics(): Promise<Record<string, unknown>>;
  dispose(): void;
}

async function worker(spec: WorkerSpec): Promise<Record<string, unknown>> {
  const { arm, iterations, runs } = spec;
  Object.assign(globalThis, globals);
  const gpu = create([]);
  const adapter = await gpu.requestAdapter();
  if (!adapter) throw new Error('no WebGPU adapter');
  // tests-gpu/device.ts's request, plus shader-f16 for their f16 arm (on both sides, so the devices match)
  const requiredFeatures = (['timestamp-query', 'shader-f16'] as GPUFeatureName[]).filter((f) => adapter.features.has(f));
  const requiredLimits = {
    maxStorageBufferBindingSize: adapter.limits.maxStorageBufferBindingSize,
    maxBufferSize: adapter.limits.maxBufferSize,
    maxStorageBuffersPerShaderStage: adapter.limits.maxStorageBuffersPerShaderStage,
  };
  const device = await adapter.requestDevice({ requiredFeatures, requiredLimits });
  (globalThis as { __dawn?: unknown }).__dawn = [gpu, adapter, device];
  const errors: string[] = [];
  device.onuncapturederror = (e) => { errors.push(e.error.message); };
  const drain = () => device.queue.onSubmittedWorkDone();

  // Pass timestamps, armed only around the GPU-timed frames (4,096: the largest query set WebGPU allows)
  const CAP = 4096;
  const timestamps = device.features.has('timestamp-query');
  const querySet = timestamps ? device.createQuerySet({ type: 'timestamp', count: CAP }) : null;
  const resolveBuffer = device.createBuffer({ size: CAP * 8, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC });
  const readback = device.createBuffer({ size: CAP * 8, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
  let next = 0, armed = false, alreadyTimed = 0, overCap = 0;
  const begin = GPUCommandEncoder.prototype.beginComputePass;
  GPUCommandEncoder.prototype.beginComputePass = function (this: GPUCommandEncoder, descriptor?: GPUComputePassDescriptor) {
    if (armed && querySet) {
      if (descriptor?.timestampWrites) alreadyTimed++;
      else if (next + 2 > CAP) overCap++;
      else { descriptor = { ...descriptor, timestampWrites: { querySet, beginningOfPassWriteIndex: next, endOfPassWriteIndex: next + 1 } }; next += 2; }
    }
    return begin.call(this, descriptor);
  };
  async function harvest(): Promise<{ sum: number; span: number; passes: number }> {
    const n = next;
    next = 0;
    if (n === 0 || !querySet) return { sum: 0, span: 0, passes: 0 };
    const encoder = device.createCommandEncoder();
    encoder.resolveQuerySet(querySet, 0, n, resolveBuffer, 0);
    encoder.copyBufferToBuffer(resolveBuffer, 0, readback, 0, n * 8);
    device.queue.submit([encoder.finish()]);
    await readback.mapAsync(GPUMapMode.READ, 0, n * 8);
    const t = new BigUint64Array(readback.getMappedRange(0, n * 8).slice(0));
    readback.unmap();
    let sum = 0n, lo = t[0], hi = t[1];
    for (let i = 0; i < n; i += 2) { sum += t[i + 1] - t[i]; if (t[i] < lo) lo = t[i]; if (t[i + 1] > hi) hi = t[i + 1]; }
    return { sum: Number(sum) / 1e6, span: Number(hi - lo) / 1e6, passes: n / 2 };
  }

  let make: () => Promise<Sim>;
  let meshMatchesOurs: Record<string, boolean> | null = null;
  if (arm.lib === 'theirs') {
    // Their shaders are Vite `?raw` imports: serve each as a module whose default export is the file's text
    registerHooks({
      resolve(specifier, context, nextResolve) {
        if (specifier.endsWith('?raw')) return { url: new URL(specifier, context.parentURL).href, format: 'module', shortCircuit: true };
        return nextResolve(specifier, context);
      },
      load(url, context, nextLoad) {
        if (url.endsWith('?raw')) return { format: 'module', source: `export default ${JSON.stringify(readFileSync(fileURLToPath(url.slice(0, -4)), 'utf8'))};`, shortCircuit: true };
        return nextLoad(url, context);
      },
    });
    const Nedo: any = await import(pathToFileURL(join(spec.nedo, 'src/index.ts')).href);
    const weights = new Uint8Array(readFileSync(join(spec.nedo, 'assets/weights', arm.precision === 'f16' ? 'nedo-2026-12-05.fp16.nedw' : 'nedo-2026-12-05.fp32.nedw')));
    const { BENCH_MESHES, clothGrid, tetSphere } = await import('../examples/nedo-web-sim-meshes.ts');
    const same = (a: ArrayBufferView, b: ArrayBufferView) => Buffer.from(a.buffer, a.byteOffset, a.byteLength).equals(Buffer.from(b.buffer, b.byteOffset, b.byteLength));
    if (arm.scene === 'ball') {
      const theirs = Nedo.createTetSphere(BENCH_MESHES.ball), ours = tetSphere(BENCH_MESHES.ball);
      meshMatchesOurs = { positions: same(theirs.positions, ours.positions), tetrahedra: same(Uint32Array.from(theirs.tetrahedra), ours.tetrahedra) };
    } else {
      const theirs = Nedo.createClothGrid(BENCH_MESHES.cloth10k), ours = clothGrid(BENCH_MESHES.cloth10k);
      meshMatchesOurs = { positions: same(theirs.positions, ours.positions), triangles: same(Uint32Array.from(theirs.triangles), ours.triangles) };
    }
    make = async () => {
      const w = await Nedo.createWorld({ device, weights, precision: arm.precision, fixedDt: DT, solverIterations: iterations, contact: { dat: true, selfContact: true, queryRadius: 0.015 } });
      let body;
      if (arm.scene === 'ball') {
        const s = Nedo.createTetSphere(BENCH_MESHES.ball);
        body = w.addSoftBody({ positions: s.positions, tetrahedra: s.tetrahedra, material: Nedo.SoftBodyPresets.rubber, ...(arm.selfContact ? {} : { selfContact: false }) });
      } else {
        const g = Nedo.createClothGrid(BENCH_MESHES.cloth10k);
        body = w.addCloth({ positions: g.positions, triangles: g.triangles, material: Nedo.ClothPresets.cotton, pinnedVertices: [0, 100], ...(arm.selfContact ? {} : { selfContact: false }) });
      }
      w.addCollider({ type: 'plane', normal: [0, 1, 0], offset: 0 });
      return {
        precision: w.precision,
        warm: async () => { w.step(WARMUP); await drain(); },
        frame: () => w.step(PER_FRAME),
        step: (n) => w.step(n),
        read: async () => ({ positions: await body.readPositions(), velocities: await body.readVelocities() }),
        diagnostics: async () => {
          const d = await w.readDiagnostics();
          return { nanDetected: d.nanDetected, invertedTetCount: d.invertedTetCount, activeVtPairs: d.activeVtPairs, activeEePairs: d.activeEePairs, vtOverflow: d.vtOverflow, eeOverflow: d.eeOverflow, contactOverflowCount: d.contactOverflowCount };
        },
        dispose: () => w.dispose(),
      };
    };
  } else {
    const { World } = await import('../src/lib/index.ts');
    const ball = await import('../examples/nedo-web-sim-ball-scene.ts');
    const cloth = await import('../examples/nedo-web-sim-cloth-scene.ts');
    make = async () => {
      const world = await World.create({ device, ...(arm.scene === 'ball' ? ball.worldOptions(iterations) : cloth.worldOptions(iterations)) });
      const set = arm.scene === 'ball' ? ball.buildBall(world).set : cloth.buildCloth(world, arm.selfContact ? 'on' : 'off').cloth.set;
      const steps = (n: number) => { for (let k = 0; k < n; k++) world.step(); };
      return {
        precision: 'fp32',
        // storage that grows on readbacks grows only when one lands: read after the warm-up, untimed
        warm: async () => { steps(WARMUP); await world.read(); },
        frame: () => steps(PER_FRAME),
        step: steps,
        read: async () => { await world.read(); return { positions: set.positions, velocities: set.velocities }; },
        diagnostics: async () => {
          const counters = await world.solver.readCounters();
          const storage = await world.readContactStorage();
          if (world.error) throw world.error;
          return { overflow: counters.overflow, heldSteps: storage.heldSteps };
        },
        dispose: () => world.destroy(),
      };
    };
  }

  async function pipelined(): Promise<number> {
    const sim = await make();
    try {
      await sim.warm();
      const t0 = performance.now();
      for (let f = 0; f < WINDOW_FRAMES; f++) sim.frame();
      await drain();
      return (performance.now() - t0) / (WINDOW_FRAMES * PER_FRAME);
    } finally { sim.dispose(); }
  }
  async function framePaced(): Promise<{ frames: number[]; encode: number[] }> {
    const sim = await make();
    const frames: number[] = [], encode: number[] = [];
    try {
      await sim.warm();
      for (let f = 0; f < TIMELINE_FRAMES; f++) {
        const t0 = performance.now();
        sim.frame();
        encode.push(performance.now() - t0);
        await drain();
        frames.push((performance.now() - t0) / PER_FRAME);
      }
      return { frames, encode };
    } finally { sim.dispose(); }
  }
  async function gpuTimed(): Promise<{ sum: number[]; span: number[]; passes: number }> {
    const sim = await make();
    const sum: number[] = [], span: number[] = [];
    let passes = 0;
    try {
      await sim.warm();
      for (let f = 0; f < TIMELINE_FRAMES; f++) {
        armed = true; sim.frame(); armed = false;
        await drain();
        const h = await harvest();
        sum.push(h.sum / PER_FRAME); span.push(h.span / PER_FRAME); passes = h.passes;
      }
      return { sum, span, passes };
    } finally { armed = false; sim.dispose(); }
  }
  async function quality() {
    const sim = await make();
    try {
      const every = arm.scene === 'ball' ? 1 : 5;
      const radius = arm.lib === 'theirs' ? 0.002 : arm.selfContact ? 0.005 : 0.002; // their bodyContactRadius; our ARMS thickness
      const track = arm.scene === 'ball' ? new BallTrack(DT) : new ClothTrack(DT, radius, [TOTAL_STEPS / 2, TOTAL_STEPS]);
      if (arm.scene === 'ball') { const r = await sim.read(); track.add(0, r.positions, r.velocities); }
      for (let step = every; step <= TOTAL_STEPS; step += every) {
        sim.step(every);
        const r = await sim.read();
        track.add(step, r.positions, r.velocities);
      }
      return { readEvery: every, contactRadius: radius, ...track.result(), diagnostics: await sim.diagnostics() };
    } finally { sim.dispose(); }
  }

  let precision = '';
  { const sim = await make(); precision = sim.precision; sim.dispose(); }
  await pipelined(); // warms the pipeline cache; not recorded
  const pipe: number[] = [], frames: number[] = [], encode: number[] = [], gpuSum: number[] = [], gpuSpan: number[] = [];
  let passesPerFrame = 0;
  for (let r = 0; r < runs; r++) pipe.push(await pipelined());
  for (let r = 0; r < runs; r++) { const t = await framePaced(); frames.push(...t.frames); encode.push(...t.encode); }
  if (timestamps) for (let r = 0; r < runs; r++) { const t = await gpuTimed(); gpuSum.push(...t.sum); gpuSpan.push(...t.span); passesPerFrame = t.passes; }
  const q = spec.quality ? await quality() : null;
  await drain();
  // A frame with an invalid command buffer did no work: its numbers would be wrong, so fail rather than report them
  if (errors.length) throw new Error(`${errors.length} uncaptured GPU errors; the first:\n${errors[0]}`);
  const info = adapter.info;
  return {
    adapter: [info.vendor, info.architecture, info.description].filter(Boolean).join(' · '),
    deviceFeatures: [...device.features].sort(), precision, meshMatchesOurs,
    pipelined: pipe, framePaced: frames, encode, gpuSum, gpuSpan, passesPerFrame, alreadyTimedPasses: alreadyTimed, passesOverCap: overCap,
    quality: q, gpuErrors: errors,
  };
}

// ---------------------------------------------------------------------------------------------------------------
// Orchestrator: verify, lock, run every arm in its own process, alternate the order, summarise.

function runWorker(spec: WorkerSpec): Promise<Record<string, unknown>> {
  return new Promise((done, fail) => {
    const child = spawn(process.execPath, ['--experimental-transform-types', '--no-warnings', fileURLToPath(import.meta.url), '--worker', JSON.stringify(spec)], { stdio: ['ignore', 'pipe', 'inherit'] });
    let out = '';
    child.stdout.on('data', (chunk) => { out += chunk; });
    child.on('error', fail);
    child.on('close', (code) => {
      const line = out.split('\n').find((l) => l.startsWith('RESULT '));
      if (code !== 0 || !line) fail(new Error(`${spec.arm.scene} ${spec.arm.label}: exit ${code}\n${out.slice(-4000)}`));
      else done(JSON.parse(line.slice(7)));
    });
  });
}

function summarise(arm: ArmSpec, rows: Record<string, unknown>[]) {
  const all = (key: string) => rows.flatMap((r) => r[key] as number[]);
  const p = (xs: number[], q: number) => round(quantile(xs, q));
  const precisions = [...new Set(rows.map((r) => r.precision))];
  return {
    scene: arm.scene, arm: arm.label, library: arm.lib, selfContact: arm.selfContact, precisionAsked: arm.precision, precisionRan: precisions.join(', '),
    processes: rows.length,
    pipelinedMsPerStep: { runs: all('pipelined').length, median: p(all('pipelined'), 0.5), min: round(Math.min(...all('pipelined'))), max: round(Math.max(...all('pipelined'))), perPassMedian: rows.map((r) => p(r.pipelined as number[], 0.5)) },
    framePacedMsPerStep: { frames: all('framePaced').length, p50: p(all('framePaced'), 0.5), p95: p(all('framePaced'), 0.95), perPassP50: rows.map((r) => p(r.framePaced as number[], 0.5)) },
    gpuMsPerStep: { frames: all('gpuSum').length, p50: p(all('gpuSum'), 0.5), p95: p(all('gpuSum'), 0.95), spanP50: p(all('gpuSpan'), 0.5), perPassP50: rows.map((r) => p(r.gpuSum as number[], 0.5)), passesPerFrame: rows[0].passesPerFrame, alreadyTimedPasses: rows.map((r) => r.alreadyTimedPasses), passesOverCap: rows.map((r) => r.passesOverCap) },
    encodeMsPerFrame: { p50: p(all('encode'), 0.5), p95: p(all('encode'), 0.95) },
    meshMatchesOurs: rows[0].meshMatchesOurs,
    quality: rows.find((r) => r.quality)?.quality ?? null,
    gpuErrors: rows.flatMap((r) => r.gpuErrors as string[]),
    besideBefore: rows.map((r) => r.besideBefore), besideAfter: rows.map((r) => r.besideAfter),
  };
}

async function orchestrate(args: string[]) {
  const take = (flag: string) => { const at = args.indexOf(flag); return at >= 0 ? args.splice(at, 2)[1] : undefined; };
  const nedoArg = take('--nedo');
  if (!nedoArg) throw new Error('--nedo <local clone of NeDO-Web-Sim at v0.3.0> is required');
  const nedo = resolve(nedoArg);
  const scenes = (take('--scenes') ?? 'ball,cloth').split(',') as Scene[];
  const labels = take('--arms')?.split(',');
  const passes = Number(take('--passes') ?? 2);
  const runs = Number(take('--runs') ?? 5);
  const iterations = Number(take('--iterations') ?? 5);
  const lockPath = take('--lock');
  const jsonPath = take('--json');
  const clone = verifyClone(nedo);
  console.log(`NeDO-Web-Sim ${clone.tag} ${clone.commit}: unmodified, weights match the manifest`);
  const arms = ARM_SPECS.filter((a) => scenes.includes(a.scene) && (!labels || labels.includes(a.label)));
  const release = lockPath ? await takeQuietLock(lockPath, SELF) : () => {};
  const results = new Map<ArmSpec, Record<string, unknown>[]>(arms.map((a) => [a, []]));
  const order: string[][] = [];
  try {
    for (let pass = 0; pass < passes; pass++) {
      const list = pass % 2 === 0 ? arms : [...arms].reverse();
      order.push(list.map((a) => `${a.scene} ${a.label}`));
      for (const arm of list) {
        const besideBefore = otherGpuWork(SELF);
        const t0 = performance.now();
        const row = await runWorker({ arm, nedo, iterations, runs, quality: pass === 0 });
        const besideAfter = otherGpuWork(SELF);
        results.get(arm)!.push({ ...row, besideBefore, besideAfter });
        console.log(`pass ${pass + 1} ${arm.scene} ${arm.label}: pipelined ${round(quantile(row.pipelined as number[], 0.5))} ms/step, frame-paced p50 ${round(quantile(row.framePaced as number[], 0.5))}, GPU p50 ${round(quantile(row.gpuSum as number[], 0.5))}, precision ${row.precision} (${((performance.now() - t0) / 1000).toFixed(0)} s)${besideBefore.length + besideAfter.length ? `; beside: ${[...besideBefore, ...besideAfter].join(', ')}` : ''}`);
      }
    }
  } finally {
    release();
  }
  const rows = arms.map((a) => summarise(a, results.get(a)!));
  const ours = git(fileURLToPath(new URL('..', import.meta.url)), 'rev-parse', 'HEAD');
  const report = {
    date: new Date().toISOString().slice(0, 10),
    adapter: results.get(arms[0])![0].adapter,
    deviceFeatures: results.get(arms[0])![0].deviceFeatures,
    runtime: `node ${process.version}, webgpu ${JSON.parse(readFileSync(fileURLToPath(new URL('../node_modules/webgpu/package.json', import.meta.url)), 'utf8')).version} (Dawn) headless, one process per arm`,
    theirs: { repository: PIN.repository, ...clone },
    ours: { commit: ours },
    settings: { dt: DT, iterations, warmupSteps: WARMUP, stepsPerFrame: PER_FRAME, pipelinedFrames: WINDOW_FRAMES, timelineSteps: TOTAL_STEPS, timelineFrames: TIMELINE_FRAMES, runsPerProcess: runs, passes },
    order, quietLock: lockPath ? 'shared lock file' : null,
    notes: [
      'M4 Max only: no claim for the M1 or the GTX 1080.',
      'Node inflates the CPU cost of each WebGPU call (about 1.7 µs, docs/FINDINGS.md), and the libraries make different numbers of calls: encode and frame-paced times are not browser numbers. Pipelined and GPU times are the robust ones.',
      'An iteration is not the same unit on both sides (a learned optimizer against AVBD).',
      'GPU time is the sum of in-pass time per frame over 5 steps; copies and gaps between passes are not in it.',
    ],
    rows,
  };
  if (jsonPath) writeFileSync(jsonPath, JSON.stringify(report, null, 2) + '\n');
  for (const r of rows) console.log(JSON.stringify({ scene: r.scene, arm: r.arm, precision: r.precisionRan, pipelined: r.pipelinedMsPerStep.median, framePaced: [r.framePacedMsPerStep.p50, r.framePacedMsPerStep.p95], gpu: [r.gpuMsPerStep.p50, r.gpuMsPerStep.p95], encode: r.encodeMsPerFrame.p50, errors: r.gpuErrors.length }));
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
