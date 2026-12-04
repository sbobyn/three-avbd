// Diagnostic for docs/SLEEPING_AND_DISPATCH_DESIGN.md (STE-3332, STE-3690): separates the cost of
// encoded dispatches from the work they do, headless through Dawn. Three parts:
//   1. a micro-benchmark: K trivial dispatches in one submit (direct with one workgroup, indirect
//      with none, indirect with one, one pass each), so the cost of one dispatch is the slope;
//   2. the solver at iterations 0, 1, 5 and 10 on the same resting scene (gravity switched off
//      after settling, so the contacts stay the same whatever the iterations), at about 1k, 10k
//      and 100k bodies, in two scenes: settled box columns, and a floating lattice with no contacts;
//   3. existing flags on the settled columns: manifold reuse (no broadphase and narrowphase) and
//      one compute pass per phase (splitPasses);
//   4. what the indirect primal dispatches cost in the step: the same scene encoded with each
//      primal and primalParticles dispatch made direct over a host upper bound (those kernels read
//      their colour's size from the colour starts and exit past it, so extra workgroups do nothing;
//      only a clashing colour, solved serially by one workgroup, would be wrong, so a case with
//      clashes is refused). Two solvers from the same scene step together, one with the rewrite;
//      their body records must stay bit-identical, then they are timed interleaved. An experiment
//      on the encoding from outside the solver, not a proposed implementation.
// Every configuration is also counted (src/avbd3d/dispatch-count.ts). Nothing here changes the
// solver; it only sets public fields (params.iterations, params.gravity, splitPasses) on its own
// instances. Usage: node --experimental-transform-types --no-warnings scripts/dispatch-isolation.ts
//   [--json file] [--quick] [--direct-only]   (--quick: 1k and 10k only; --direct-only: part 4 only)
import { writeFileSync } from 'node:fs';
import { compare } from '../src/avbd2d/gpu/timing.ts';
import { BENCH_CASES, type BenchCase } from '../src/avbd3d/bench-cases.ts';
import { DEFORMABLE_CASES } from '../src/avbd3d/bench-deformables.ts';
import { boxColumns } from '../src/avbd3d/bench-scenes.ts';
import { dispatchCounter, type DispatchCount } from '../src/avbd3d/dispatch-count.ts';
import { GpuSolver3D } from '../src/avbd3d/gpu/solver.ts';
import { Rigid } from '../src/avbd3d/ref/body.ts';
import { Solver } from '../src/avbd3d/ref/solver.ts';
import { device, skip } from '../tests-gpu/device.ts';

if (!device) {
  console.log(`skipped: ${skip}`);
  process.exit(0);
}
const gpu: GPUDevice = device;
const args = process.argv.slice(2);
const jsonAt = args.indexOf('--json');
const jsonPath = jsonAt >= 0 ? args[jsonAt + 1] : undefined;
const quick = args.includes('--quick');
/** Part 4 only. */
const directOnly = args.includes('--direct-only');
const info = device.adapterInfo;
const adapter = [info?.vendor, info?.architecture, info?.device, info?.description].filter(Boolean).join(' · ') || 'unknown adapter';
console.log(`adapter: ${adapter}`);
const report: Record<string, unknown> = { adapter, date: new Date().toISOString().slice(0, 10), source: `headless: Node ${process.version}, Dawn (webgpu package)` };

// --- 1. Micro-benchmark ---------------------------------------------------------------------------

const microWGSL = /* wgsl */ `
@group(0) @binding(0) var<storage, read_write> data: array<atomic<u32>>;
@compute @workgroup_size(64)
fn touch(@builtin(global_invocation_id) g: vec3u) {
  if (g.x == 0u) { atomicAdd(&data[0], 1u); }
}
`;
const data = device.createBuffer({ size: 256, usage: GPUBufferUsage.STORAGE });
const indirect = device.createBuffer({ size: 32, usage: GPUBufferUsage.INDIRECT | GPUBufferUsage.COPY_DST });
device.queue.writeBuffer(indirect, 0, new Uint32Array([0, 1, 1, 0, 1, 1, 1, 0]));
const pipeline = device.createComputePipeline({ layout: 'auto', compute: { module: device.createShaderModule({ code: microWGSL }), entryPoint: 'touch' } });
const group = device.createBindGroup({ layout: pipeline.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: data } }] });
type Kind = 'direct 1 wg' | 'indirect 0 wg' | 'indirect 1 wg' | 'pass each, direct 1 wg';
const submitMicro = (kind: Kind, k: number) => {
  const encoder = gpu.createCommandEncoder();
  let pass = encoder.beginComputePass();
  pass.setPipeline(pipeline);
  pass.setBindGroup(0, group);
  for (let i = 0; i < k; i++) {
    if (kind === 'pass each, direct 1 wg' && i > 0) {
      pass.end();
      pass = encoder.beginComputePass();
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, group);
    }
    if (kind === 'indirect 0 wg') pass.dispatchWorkgroupsIndirect(indirect, 0);
    else if (kind === 'indirect 1 wg') pass.dispatchWorkgroupsIndirect(indirect, 12);
    else pass.dispatchWorkgroups(1);
  }
  pass.end();
  gpu.queue.submit([encoder.finish()]);
};
const micro: Record<string, { perSubmitMs: Record<number, number>; perDispatchUs: number }> = {};
const KS = [1, 100, 300, 1000];
for (const kind of directOnly ? [] : ['direct 1 wg', 'indirect 0 wg', 'indirect 1 wg', 'pass each, direct 1 wg'] as Kind[]) {
  let k = KS[0];
  const t = await compare(device, () => submitMicro(kind, k), KS.map((v) => ({ name: String(v), apply: () => (k = v) })), { rounds: 5, batches: 7, perBatch: 10, warmup: 20 });
  const perSubmitMs = Object.fromEntries(KS.map((v) => [v, t[String(v)]]));
  const perDispatchUs = ((t['1000'] - t['1']) / 999) * 1000;
  micro[kind] = { perSubmitMs, perDispatchUs };
  console.log(`micro ${kind.padEnd(24)} ${KS.map((v) => `${v}: ${t[String(v)].toFixed(3)} ms`).join('  ')}  -> ${perDispatchUs.toFixed(2)} µs per dispatch`);
}
report.micro = micro;
data.destroy();
indirect.destroy();

// --- 2 and 3. The solver --------------------------------------------------------------------------

/** n³-ish lattice of unit boxes 2 m apart with no floor and no gravity: no contact, no joint. */
function floatingLattice(solver: Solver, n: number, h: number): void {
  solver.clear();
  solver.gravity = 0;
  for (let x = 0; x < n; x++) for (let y = 0; y < n; y++) for (let z = 0; z < h; z++) new Rigid(solver, [1, 1, 1], 1, 0.5, [x * 2, y * 2, z * 2]);
}

interface Scene {
  name: string;
  build: (s: Solver) => void;
}
const sizes: Array<[string, number, number]> = [['1k', 10, 10], ['10k', 32, 10], ['100k', 100, 10]];
const scenes: Scene[] = [];
for (const [label, n, h] of directOnly ? [] : quick ? sizes.slice(0, 2) : sizes) {
  scenes.push({ name: `Box columns ${label}`, build: (s) => boxColumns(s, n, h) });
  scenes.push({ name: `Floating lattice ${label}`, build: (s) => floatingLattice(s, n, h) });
}

const counter = dispatchCounter(device);
async function count(step: () => void): Promise<DispatchCount> {
  counter.arm();
  step();
  return counter.collect();
}
const brief = (c: DispatchCount) => ({
  total: c.dispatches, empty: c.empty, passes: c.computePasses,
  byStage: Object.fromEntries(Object.entries(c.byStage).filter(([, v]) => v.dispatches > 0).map(([k, v]) => [k, v.dispatches])),
});

const ITERATIONS = [0, 1, 5, 10];
const solverRows: unknown[] = [];
for (const scene of scenes) {
  const ref = new Solver();
  scene.build(ref);
  ref.iterations = 4;
  const solver = new GpuSolver3D(device, ref, { bodyCapacity: ref.bodies.length + 16 });
  // Settle with gravity at 4 iterations, adapting the colour cap as the bench does
  for (let i = 0; i < 180; i++) {
    solver.step();
    if (i % 30 === 29) solver.adapt(await solver.readCounters());
  }
  solver.params.gravity = 0;
  for (let i = 0; i < 30; i++) solver.step();
  solver.adapt(await solver.readCounters());
  const counters = await solver.readCounters();
  const counts: Record<string, unknown> = {};
  for (const k of ITERATIONS) {
    solver.params.iterations = k;
    counts[k] = brief(await count(() => solver.step()));
  }
  const times = await compare(device, () => solver.step(), ITERATIONS.map((k) => ({ name: String(k), apply: () => (solver.params.iterations = k) })), { rounds: 5, batches: 7, perBatch: 10, warmup: 10 });
  // Least-squares line through (iterations, ms)
  const xs = ITERATIONS;
  const ys = xs.map((k) => times[String(k)]);
  const mx = xs.reduce((a, b) => a + b) / xs.length;
  const my = ys.reduce((a, b) => a + b) / ys.length;
  const slope = xs.reduce((a, x, i) => a + (x - mx) * (ys[i] - my), 0) / xs.reduce((a, x) => a + (x - mx) ** 2, 0);
  const intercept = my - slope * mx;
  const row: Record<string, unknown> = {
    scene: scene.name, bodies: ref.bodies.length, contacts: counters.contacts, colors: counters.colors, colorCap: solver.colorCap,
    wallMs: Object.fromEntries(ITERATIONS.map((k) => [k, times[String(k)]])), perIterationMs: slope, zeroIterationFitMs: intercept, counts,
  };
  console.log(`${scene.name.padEnd(22)} ${String(ref.bodies.length).padStart(6)} bodies ${String(counters.contacts).padStart(7)} contacts ${counters.colors} colours (cap ${solver.colorCap}): ` +
    ITERATIONS.map((k) => `${k} it ${times[String(k)].toFixed(2)} ms [${(counts[k] as { total: number }).total} disp]`).join(', ') +
    ` | fit ${intercept.toFixed(2)} + ${slope.toFixed(3)}·it ms`);

  if (scene.name.startsWith('Box columns')) {
    // 3. Existing flags at 4 iterations: manifold reuse, and one pass per phase
    solver.params.iterations = 4;
    let reuse = false;
    const reuseCount = brief(await count(() => solver.step({ reuseManifolds: true })));
    const flags = await compare(device, () => solver.step({ reuseManifolds: reuse }), [
      { name: 'detect', apply: () => { reuse = false; solver.splitPasses = false; } },
      { name: 'reuseManifolds', apply: () => { reuse = true; solver.splitPasses = false; } },
      { name: 'splitPasses', apply: () => { reuse = false; solver.splitPasses = true; } },
    ], { rounds: 5, batches: 7, perBatch: 10, warmup: 10 });
    solver.splitPasses = false;
    row.flags = { wallMs: flags, reuseCount };
    console.log(`  flags at 4 it: detect ${flags.detect.toFixed(2)} ms, reuseManifolds ${flags.reuseManifolds.toFixed(2)} ms [${reuseCount.total} disp], splitPasses ${flags.splitPasses.toFixed(2)} ms`);
  }
  solverRows.push(row);
  solver.destroy();
}
counter.restore();
report.solver = solverRows;

// --- 4. Direct primal dispatches ------------------------------------------------------------------

/** The most threads one colour's primal can launch over n blocks (lanesFor: 8 below 4096, 4 below 32768, then 2). */
const maxThreads = (n: number) => Math.max(Math.min(n, 4095) * 8, Math.min(n, 32767) * 4, n * 2);
let directBound = 0;
let directOn = false;
const createEncoder = device.createCommandEncoder;
device.createCommandEncoder = (descriptor?: GPUCommandEncoderDescriptor) => {
  const encoder = createEncoder.call(gpu, descriptor);
  if (!directOn) return encoder;
  return new Proxy(encoder, {
    get(target, key) {
      if (key === 'beginComputePass') {
        return (d?: GPUComputePassDescriptor) => {
          const pass = target.beginComputePass(d);
          let label = '';
          return new Proxy(pass, {
            get(p, k) {
              if (k === 'setPipeline') return (pipe: GPUComputePipeline) => { label = pipe.label; p.setPipeline(pipe); };
              if (k === 'dispatchWorkgroupsIndirect') {
                return (buffer: GPUBuffer, offset: number) => (label === 'primal' || label === 'primalParticles' ? p.dispatchWorkgroups(directBound) : p.dispatchWorkgroupsIndirect(buffer, offset));
              }
              const value = Reflect.get(p, k);
              return typeof value === 'function' ? value.bind(p) : value;
            },
          });
        };
      }
      const value = Reflect.get(target, key);
      return typeof value === 'function' ? value.bind(target) : value;
    },
  });
};
const directCases: BenchCase[] = [...DEFORMABLE_CASES, ...BENCH_CASES].filter((c) => ['Hanging sheet 2.5k', 'Hanging sheet 10k', 'Hanging sheet 40k', 'Jointed drop 6k', 'Wall smash 2k', 'Brick ring 9k'].includes(c.name));
const directRows: unknown[] = [];
for (const c of directCases) {
  const make = () => {
    const ref = new Solver();
    c.build(ref);
    ref.iterations = c.iterations;
    const particles = ref.bodies.filter((b) => b.particle).length;
    // Fixed capacities and no adapt: what tools/determinism.ts needs for bit-identical runs (FINDINGS, Stage 8o)
    const n = ref.bodies.length;
    const capacity = { pairs: 16 * n, manifolds: 8 * n, contacts: 32 * n, colors: 24 };
    return { solver: new GpuSolver3D(gpu, ref, particles ? { maxParticles: particles, capacity } : { bodyCapacity: n + 16, capacity }), blocks: n };
  };
  const a = make();
  const b = make();
  // The control: a second solver encoded exactly as `a`
  const control = make();
  directBound = Math.ceil(maxThreads(a.blocks) / 64);
  // The lead-in encodes both alike (the first steps' colourings leave bodies pending: a clashing
  // colour, solved by one workgroup, which an over-provisioned dispatch would break). Then `b` is
  // rewritten for WINDOW steps, each checked for clashes, the control encoded as `a`.
  const WINDOW = 60;
  for (let i = 0; i < c.lead; i++) {
    a.solver.step();
    b.solver.step();
    control.solver.step();
  }
  let clashSteps = 0;
  for (let i = 0; i < WINDOW; i++) {
    a.solver.step();
    directOn = true;
    b.solver.step();
    directOn = false;
    control.solver.step();
    if ((await a.solver.readCounters()).clashes > 0) clashSteps++;
  }
  const differing = async (x: GpuSolver3D, y: GpuSolver3D) => {
    let words = 0;
    const reads = [async (s: GpuSolver3D) => new Uint32Array((await s.readBodies()).buffer), ...(x.particleCount > 0 ? [async (s: GpuSolver3D) => new Uint32Array((await s.readParticles()).buffer)] : [])];
    for (const read of reads) {
      const [rx, ry] = [await read(x), await read(y)];
      for (let i = 0; i < rx.length; i++) if (rx[i] !== ry[i]) words++;
    }
    return words;
  };
  const counters = await a.solver.readCounters();
  const controlWords = await differing(a.solver, control.solver);
  const directWords = await differing(a.solver, b.solver);
  control.solver.destroy();
  const row: Record<string, unknown> = { scene: c.name, iterations: c.iterations, blocks: a.blocks, clashSteps, overflow: counters.overflow, colorCap: a.solver.colorCap, directWorkgroups: directBound, controlDifferingWords: controlWords, directDifferingWords: directWords };
  if (clashSteps === 0 && controlWords === 0 && directWords === 0) {
    // Time each solver on its own encoding, interleaved: a alone (indirect), b alone (direct)
    let which: 'indirect' | 'direct' = 'indirect';
    const times = await compare(gpu, () => {
      directOn = which === 'direct';
      (which === 'direct' ? b : a).solver.step();
      directOn = false;
    }, [
      { name: 'indirect', apply: () => (which = 'indirect') },
      { name: 'direct', apply: () => (which = 'direct') },
    ], { rounds: 5, batches: 7, perBatch: 10, warmup: 10 });
    row.wallMs = times;
    console.log(`direct primal: ${c.name.padEnd(28)} ${a.blocks} blocks, cap ${a.solver.colorCap}, ${c.iterations} it, ${directBound} workgroups per direct dispatch: indirect ${times.indirect.toFixed(2)} ms, direct ${times.direct.toFixed(2)} ms (bit-identical over ${WINDOW} rewritten steps after a ${c.lead}-step lead-in)`);
  } else {
    console.log(`direct primal: ${c.name}: not timed (steps with clashes ${clashSteps}, overflow ${counters.overflow}; differing words after ${WINDOW} rewritten steps: control ${controlWords}, direct ${directWords})`);
  }
  directRows.push(row);
  a.solver.destroy();
  b.solver.destroy();
}
device.createCommandEncoder = createEncoder;
report.directPrimal = directRows;
if (jsonPath) {
  writeFileSync(jsonPath, `${JSON.stringify(report, null, 1)}\n`);
  console.log(`wrote ${jsonPath}`);
}
