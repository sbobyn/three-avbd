// Measures the opt-in dispatch reductions of STE-3690 (docs/SLEEPING_AND_DISPATCH_DESIGN.md §7):
// D1, the direct primal (GpuSolverOptions.directPrimal), and D2, no rigid primal in a particle
// solver whose rigid bodies have no mass (skipRigidPrimal), headless through Dawn. Per bench case,
// one solver per variant is built from the same scene and run through the bench's lead-in
// (readCounters and adapt every 30 steps); then they are timed interleaved with the repository's
// method (src/avbd2d/gpu/timing.ts), each solver firing a counters readback every 10 steps without
// waiting for it, as World does, so the direct counts follow the scene. After timing one more step
// of each is counted (src/avbd3d/dispatch-count.ts), and every variant's body, joint and particle
// records are compared word for word with the default solver's: all have taken the same steps.
// Other GPU processes are looked for before and after each case; a case that overlapped one is
// marked. The bench's adaptive capacities are used, so an overflowing step would make the
// comparison meaningless: overflow is reported with it.
// Usage: node --experimental-transform-types --no-warnings scripts/direct-primal-bench.ts
//   [tier,tier,...|case name,...] [--json file] [--bound] [--wait] [--dual]
//   (default tiers small,paper,deformable; --bound adds, for particle cases, the isolation
//   experiment's over-provisioned direct count, for every colour, as a measurement-only variant;
//   --dual adds `direct+dual`, directPrimal with directDual: the dual encoded directly too, STE-3690)
import { execSync } from 'node:child_process';
import { writeFileSync } from 'node:fs';
import { compare } from '../src/avbd2d/gpu/timing.ts';
import { MAX_COLORS } from '../src/core/gpu-layout.ts';
import { BENCH_CASES } from '../src/avbd3d/bench-cases.ts';
import { DEFORMABLE_CASES } from '../src/avbd3d/bench-deformables.ts';
import { dispatchCounter, type DispatchCount } from '../src/avbd3d/dispatch-count.ts';
import { GpuSolver3D, type GpuSolverOptions, type StepProfile } from '../src/avbd3d/gpu/solver.ts';
import { Solver } from '../src/avbd3d/ref/solver.ts';
import { device, skip } from '../tests-gpu/device.ts';

if (!device) {
  console.log(`skipped: ${skip}`);
  process.exit(0);
}
const gpu: GPUDevice = device;
const args = process.argv.slice(2);
const jsonAt = args.indexOf('--json');
const jsonPath = jsonAt >= 0 ? args.splice(jsonAt, 2)[1] : undefined;
const waitAt = args.indexOf('--wait');
/** Before each case, wait (up to 10 minutes) until no other GPU process is seen. */
const wait = waitAt >= 0 && args.splice(waitAt, 1).length > 0;
const boundAt = args.indexOf('--bound');
const bound = boundAt >= 0 && args.splice(boundAt, 1).length > 0;
const dualAt = args.indexOf('--dual');
const dual = dualAt >= 0 && args.splice(dualAt, 1).length > 0;
const only = (args[0] ?? 'small,paper,deformable').split(',');
const info = gpu.adapterInfo;
const adapter = [info?.vendor, info?.architecture, info?.device, info?.description].filter(Boolean).join(' · ') || 'unknown adapter';
console.log(`adapter: ${adapter}`);

/** Other GPU work on this machine (benches, GPU tests, isolation scripts), not this process. */
function otherGpuWork(): string[] {
  try {
    return execSync('pgrep -fl "bench3d|bench2d|gpu.test|dispatch-isolation|direct-primal-bench|scaling"', { encoding: 'utf8' })
      // Processes that run on the GPU are node; shells that merely mention the names are not
      .split('\n').filter((l) => l && !l.startsWith(`${process.pid} `) && /^\d+ \S*node /.test(l)).map((l) => l.slice(0, 160));
  } catch {
    return [];
  }
}

interface Variant {
  name: string;
  options: GpuSolverOptions;
  /** Measurement only: force this many workgroups for every colour, never refreshed. */
  forced?: number;
}

const summary = (d: DispatchCount) => {
  const primal = d.records.filter((r) => r.stage === 'primal');
  return {
    total: d.dispatches, indirect: d.indirect, empty: d.empty,
    primal: primal.length, primalIndirect: primal.filter((r) => r.indirect).length, primalWorkgroups: primal.reduce((a, r) => a + r.workgroups, 0),
  };
};

const rows: unknown[] = [];
for (const c of [...BENCH_CASES, ...DEFORMABLE_CASES]) {
  if (!only.includes(c.tier) && !only.includes(c.name)) continue;
  let waitedS = 0;
  while (wait && otherGpuWork().length && waitedS < 600) {
    await new Promise((r) => setTimeout(r, 10_000));
    waitedS += 10;
  }
  const before = otherGpuWork();
  const ref = new Solver();
  c.build(ref);
  ref.iterations = c.iterations;
  const particles = ref.bodies.filter((b) => b.particle).length;
  const n = ref.bodies.length;
  const variants: Variant[] = [{ name: 'default', options: {} }, { name: 'direct', options: { directPrimal: true } }];
  if (dual) variants.push({ name: 'direct+dual', options: { directPrimal: true, directDual: true } });
  if (particles) {
    variants.push({ name: 'skipRigid', options: { skipRigidPrimal: true } }, { name: 'direct+skipRigid', options: { directPrimal: true, skipRigidPrimal: true } });
    if (bound) {
      // The isolation experiment's bound (design §2.4): the most threads one colour's primal can launch over n blocks
      const maxThreads = Math.max(Math.min(n, 4095) * 8, Math.min(n, 32767) * 4, n * 2);
      variants.push({ name: 'direct, experiment bound', options: { directPrimal: true }, forced: Math.ceil(maxThreads / 64) });
    }
  }
  const solvers = variants.map((v) => new GpuSolver3D(gpu, ref, particles ? { maxParticles: particles, ...v.options } : { bodyCapacity: n + 16, ...v.options }));
  try {
    for (let i = 0; i < c.lead; i++) {
      for (const s of solvers) s.step();
      if (i % 30 === 29) for (const s of solvers) s.adapt(await s.readCounters());
    }
    // Arm the direct counts, then (measurement-only variants) force theirs
    for (const s of solvers) await s.readCounters();
    variants.forEach((v, k) => v.forced && solvers[k].forceDirectWorkgroups(new Array(2 * MAX_COLORS).fill(v.forced)));
    const steps = solvers.map(() => 0);
    let which = 0;
    const failures: unknown[] = [];
    const step = () => {
      const s = solvers[which];
      s.step();
      // As World does (every 10 steps, not waited for); not for a forced variant, whose counts a readback would replace
      if (++steps[which] % 10 === 0 && !variants[which].forced) void s.readCounters().catch((e) => failures.push(e));
    };
    // Equal warm-up per variant (compare's own warm-up would go to one variant only)
    for (let k = 0; k < solvers.length; k++) {
      which = k;
      for (let i = 0; i < 20; i++) step();
    }
    const wallMs = await compare(gpu, step, variants.map((v, k) => ({ name: v.name, apply: () => (which = k) })), { rounds: 3, batches: 5, perBatch: 10, warmup: 0 });
    await gpu.queue.onSubmittedWorkDone();
    if (failures.length) throw failures[0];
    // GPU time per phase (timestamp queries, one pass per phase), median of 10 isolated steps each:
    // tells GPU work apart from what the host and Dawn spend encoding and validating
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
    const counts: Record<string, ReturnType<typeof summary>> = {};
    const counter = dispatchCounter(gpu);
    try {
      for (let k = 0; k < solvers.length; k++) {
        counter.arm();
        solvers[k].step();
        counts[variants[k].name] = summary(await counter.collect());
      }
    } finally {
      counter.restore();
    }
    // Bit-identity with the default solver after the same steps
    const words = async (s: GpuSolver3D) => [new Uint32Array((await s.readBodies()).buffer), new Uint32Array((await s.readJoints()).buffer), ...(particles ? [new Uint32Array((await s.readParticles()).buffer)] : [])];
    const base = await words(solvers[0]);
    const differing: Record<string, number> = {};
    for (let k = 1; k < solvers.length; k++) {
      const w = await words(solvers[k]);
      let d = 0;
      w.forEach((a, j) => a.forEach((x, i) => (d += x === base[j][i] ? 0 : 1)));
      differing[variants[k].name] = d;
    }
    const counters = await Promise.all(solvers.map((s) => s.readCounters()));
    const after = otherGpuWork();
    const row = {
      scene: c.name, tier: c.tier, iterations: c.iterations, blocks: n, particles, colorCap: solvers[0].colorCap, colors: counters[0].colors,
      clashes: counters.map((x) => x.clashes), overflow: counters.map((x) => x.overflow), stepsCompared: c.lead + steps[0] + 10 + 1,
      wallMs, gpuMs, dispatches: counts, differingWords: differing,
      otherGpuWork: { before, after, waitedS },
    };
    rows.push(row);
    const contaminated = before.length || after.length ? ` [OTHER GPU WORK: ${before.length} process(es) before, ${after.length} after]` : '';
    console.log(
      `${c.name.padEnd(30)} ${variants.map((v) => `${v.name} ${wallMs[v.name].toFixed(2)} ms (GPU ${gpuMs[v.name]?.total.toFixed(2) ?? '—'}, solve ${gpuMs[v.name]?.solve.toFixed(2) ?? '—'}) [${counts[v.name].total} disp, ${counts[v.name].indirect} indirect, primal ${counts[v.name].primal} (${counts[v.name].primalIndirect} indirect, ${counts[v.name].primalWorkgroups} wg)]`).join(' | ')}` +
        ` | differing words ${JSON.stringify(differing)} after ${row.stepsCompared} steps, overflow ${JSON.stringify(row.overflow)}${contaminated}`,
    );
  } finally {
    for (const s of solvers) s.destroy();
  }
}
if (jsonPath) {
  writeFileSync(jsonPath, `${JSON.stringify({ adapter, date: new Date().toISOString().slice(0, 10), source: `headless: Node ${process.version}, Dawn (webgpu package)`, rows }, null, 1)}\n`);
  console.log(`wrote ${jsonPath}`);
}
