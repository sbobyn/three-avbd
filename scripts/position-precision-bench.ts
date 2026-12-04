// Measures the cost of opt-in position precision (2026-12-04, GpuSolverOptions.positionPrecision, docs/FINDINGS.md
// "f32 position precision away from the origin"), headless through Dawn, with the method of
// scripts/body-frame-inertia-bench.ts: per bench case one solver per variant (default, compensated, displacement)
// from the same scene, the bench's lead-in (readCounters and adapt every 30
// steps), then step times interleaved (src/avbd2d/gpu/timing.ts), each solver firing a counters readback
// every 10 steps as World does; then the GPU time per phase (timestamp queries, median of 10 isolated steps) and
// one step's dispatches (src/avbd3d/dispatch-count.ts).
// Other GPU processes are looked for before and after each case; a case that overlapped one is marked.
// Usage: node --experimental-transform-types --no-warnings scripts/position-precision-bench.ts
//   [tier,tier,...|case name,...] [--wait]   (default: 'Brick ring 9k,Box columns 100k')
import { execSync } from 'node:child_process';
import { compare } from '../src/avbd2d/gpu/timing.ts';
import { BENCH_CASES } from '../src/avbd3d/bench-cases.ts';
import { dispatchCounter } from '../src/avbd3d/dispatch-count.ts';
import { GpuSolver3D, type StepProfile } from '../src/avbd3d/gpu/solver.ts';
import type { PositionPrecision } from '../src/avbd3d/gpu/wgsl-position-precision.ts';
import { Solver } from '../src/avbd3d/ref/solver.ts';
import { device, skip } from '../tests-gpu/device.ts';

if (!device) {
  console.log(`skipped: ${skip}`);
  process.exit(0);
}
const gpu: GPUDevice = device;
const args = process.argv.slice(2);
const waitAt = args.indexOf('--wait');
const wait = waitAt >= 0 && args.splice(waitAt, 1).length > 0;
const only = (args[0] ?? 'Brick ring 9k,Box columns 100k').split(',');
const info = gpu.adapterInfo;
console.log(`adapter: ${[info?.vendor, info?.architecture, info?.device, info?.description].filter(Boolean).join(' · ') || 'unknown adapter'}`);

/** Other GPU work on this machine (benches, GPU tests), not this process. */
function otherGpuWork(): string[] {
  try {
    return execSync('pgrep -fl "bench3d|bench2d|gpu.test|dispatch-isolation|direct-primal-bench|body-frame-inertia-bench|position-precision-bench|f32-origin|scaling"', { encoding: 'utf8' })
      .split('\n').filter((l) => l && !l.startsWith(`${process.pid} `) && /^\d+ \S*node /.test(l)).map((l) => l.slice(0, 160));
  } catch {
    return [];
  }
}

const variants: { name: string; positionPrecision?: PositionPrecision }[] = [{ name: 'default' }, { name: 'compensated', positionPrecision: 'compensated' }, { name: 'displacement', positionPrecision: 'displacement' }];
for (const c of BENCH_CASES) {
  if (!only.includes(c.tier) && !only.includes(c.name)) continue;
  let waited = 0;
  while (wait && otherGpuWork().length && waited < 600) {
    await new Promise((r) => setTimeout(r, 10_000));
    waited += 10;
  }
  const before = otherGpuWork();
  const ref = new Solver();
  c.build(ref);
  ref.iterations = c.iterations;
  const n = ref.bodies.length;
  const solvers = variants.map((v) => new GpuSolver3D(gpu, ref, { bodyCapacity: n + 16, ...(v.positionPrecision ? { positionPrecision: v.positionPrecision } : {}) }));
  try {
    for (let i = 0; i < c.lead; i++) {
      for (const s of solvers) s.step();
      if (i % 30 === 29) for (const s of solvers) s.adapt(await s.readCounters());
    }
    const steps = solvers.map(() => 0);
    let which = 0;
    const failures: unknown[] = [];
    const step = () => {
      solvers[which].step();
      if (++steps[which] % 10 === 0) void solvers[which].readCounters().catch((e) => failures.push(e));
    };
    for (let k = 0; k < solvers.length; k++) {
      which = k;
      for (let i = 0; i < 20; i++) step();
    }
    const wallMs = await compare(gpu, step, variants.map((v, k) => ({ name: v.name, apply: () => (which = k) })), { rounds: 3, batches: 5, perBatch: 10, warmup: 0 });
    await gpu.queue.onSubmittedWorkDone();
    if (failures.length) throw failures[0];
    const gpuMs: Record<string, { total: number; solve: number } | null> = {};
    for (let k = 0; k < solvers.length; k++) {
      const profiles: StepProfile[] = [];
      for (let i = 0; i < 10; i++) {
        solvers[k].profileNextStep((p) => profiles.push(p));
        solvers[k].step();
        await gpu.queue.onSubmittedWorkDone();
        await new Promise((r) => setTimeout(r, 2));
      }
      const median = (key: 'total' | 'solve') => profiles.map((p) => p[key]).sort((a, b) => a - b)[profiles.length >> 1];
      gpuMs[variants[k].name] = profiles.length ? { total: median('total'), solve: median('solve') } : null;
    }
    const dispatches: Record<string, number> = {};
    const counter = dispatchCounter(gpu);
    try {
      for (let k = 0; k < solvers.length; k++) {
        counter.arm();
        solvers[k].step();
        dispatches[variants[k].name] = (await counter.collect()).dispatches;
      }
    } finally {
      counter.restore();
    }
    const counters = await Promise.all(solvers.map((s) => s.readCounters()));
    const after = otherGpuWork();
    const contaminated = before.length || after.length ? ` [OTHER GPU WORK: ${before.length} process(es) before, ${after.length} after]` : '';
    console.log(
      `${c.name.padEnd(30)} ${n} bodies, ${c.iterations} iterations: ` +
        variants.map((v) => `${v.name} ${wallMs[v.name].toFixed(3)} ms (GPU ${gpuMs[v.name]?.total.toFixed(3) ?? '—'}, solve ${gpuMs[v.name]?.solve.toFixed(3) ?? '—'}, ${dispatches[v.name]} dispatches)`).join(' | ') +
        ` | overflow ${JSON.stringify(counters.map((x) => x.overflow))}${contaminated}`,
    );
  } finally {
    for (const s of solvers) s.destroy();
  }
}
