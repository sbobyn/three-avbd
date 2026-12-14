// clashFallback 'parallel' (STE-3768, src/avbd3d/gpu/wgsl-clash-parallel.ts) on a device: a colour holding pending
// bodies is launched and solved like any other, with ordered chunks for small conflicting rigid buckets. The fixtures force pending bodies (a round budget
// too small for a priority path, 65 joined bodies under 64 colours, a colour cap of 2 on a particle lattice, the wall
// smash's first step), as tests-gpu/pending-colors.gpu.test.ts, particles.gpu.test.ts and direct-primal.gpu.test.ts do.
//   - the clashing colours get their bucket's ordinary arguments and every state stays finite over many steps;
//   - where no two clashing neighbours can sit in different workgroups (one chunk, or independent chunks), and
//     where nothing is pending, the result matches the serial fallback bit for bit;
//   - the particle colours and the direct primal (forced counts) with pending bodies stay finite.
// What the option gives up (repeatability of clashing bodies across workgroups) is not asserted: it is a race.
import assert from 'node:assert/strict';
import { C_CLASHES, IA_COLOR, MAX_COLORS } from '../src/core/gpu-layout.ts';
import { BENCH_CASES } from '../src/avbd3d/bench-cases.ts';
import { B_POS, BODY_FLOATS, C_CLASHING_COLORS, IA_PCOLOR } from '../src/avbd3d/gpu/layout.ts';
import { GpuSolver3D, type GpuSolverOptions } from '../src/avbd3d/gpu/solver.ts';
import { Particle, Rigid } from '../src/avbd3d/ref/body.ts';
import { Joint, Spring } from '../src/avbd3d/ref/forces.ts';
import { Solver } from '../src/avbd3d/ref/solver.ts';
import { gpuTest } from './device.ts';

const PARALLEL = { clashFallback: 'parallel' } as const;
interface Buffers { colorBuffer: GPUBuffer; argsBuffer: GPUBuffer; counterBuffer: GPUBuffer }
interface Fixture { count: number; rounds: number; cap: number; edges: [number, number][] }
const bits = (a: Float32Array) => new Uint32Array(a.buffer, a.byteOffset, a.length);

function priority(i: number): number {
  let x = (i + 0x9e3779b9) >>> 0;
  x ^= x >>> 16; x = Math.imul(x, 0x7feb352d); x ^= x >>> 15; x = Math.imul(x, 0x846ca68b);
  return (x ^ (x >>> 16)) >>> 0;
}
// One local maximum settles per round along this monotone-priority path (pending-colors.gpu.test.ts)
function chain(count: number, rounds: number, cap = 64, offset = 0): Fixture {
  const order = Array.from({ length: count }, (_, i) => offset + i).sort((a, b) => priority(b) - priority(a) || b - a);
  return { count, rounds, cap, edges: order.slice(1).map((b, i) => [order[i], b]) };
}
function clique(): Fixture {
  const edges: [number, number][] = [];
  for (let a = 0; a < 65; a++) for (let b = a + 1; b < 65; b++) edges.push([a, b]);
  return { count: 65, rounds: 128, cap: 64, edges };
}
function make(device: GPUDevice, f: Fixture, options: GpuSolverOptions = {}): GpuSolver3D {
  const ref = new Solver(); ref.gravity = 0; ref.dt = 1 / 120; ref.iterations = 7;
  const bodies = Array.from({ length: f.count }, (_, i) => new Rigid(ref, [0.5, 0.6, 0.7], 1, 0.4, [i * 2, (i % 3) / 32, (i % 5) / 64]));
  for (const [a, b] of f.edges) new Joint(ref, bodies[a], bodies[b], [0, 0, 0], [0.125, 0.0625, 0], 1000, 0);
  const gpu = new GpuSolver3D(device, ref, { bodyCapacity: 256, spatialSort: false, colorRounds: f.rounds, ...options });
  gpu.colorCap = f.cap;
  gpu.setFilters(Array.from({ length: f.count }, (_, i) => i), Array(f.count).fill(1), Array(f.count).fill(0));
  return gpu;
}
async function words(device: GPUDevice, buffer: GPUBuffer): Promise<Uint32Array> {
  const staging = device.createBuffer({ size: buffer.size, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
  try {
    const encoder = device.createCommandEncoder(); encoder.copyBufferToBuffer(buffer, 0, staging, 0, buffer.size);
    device.queue.submit([encoder.finish()]); await staging.mapAsync(GPUMapMode.READ);
    return new Uint32Array(staging.getMappedRange().slice(0));
  } finally { staging.destroy(); }
}
const storage = (gpu: GpuSolver3D) => (gpu as unknown as { storage: Buffers }).storage;
const marked = (counters: Uint32Array, c: number) => (counters[C_CLASHING_COLORS + (c >>> 5)] & (1 << (c & 31))) !== 0;
const lanes = (gpu: GpuSolver3D, n: number) => (n >= gpu.primalLanes[0] ? 1 : n >= gpu.primalLanes[1] ? 2 : n >= gpu.primalLanes[2] ? 4 : 8);
const finite = (a: Float32Array) => a.every(Number.isFinite);

for (const [name, f] of [['round budget', chain(96, 4)], ['64-colour exhaustion', clique()], ['a cap of 8', chain(96, 4, 8)]] as const) {
  gpuTest(`clashFallback parallel: a clashing colour gets its bucket's arguments and stays finite: ${name}`, async (device) => {
    const gpu = make(device, f, PARALLEL);
    try {
      assert.equal(gpu.clashFallback, 'parallel');
      gpu.step();
      const counters = await words(device, storage(gpu).counterBuffer), color = await words(device, storage(gpu).colorBuffer), args = await words(device, storage(gpu).argsBuffer);
      assert.ok(counters[C_CLASHES] > 0, 'the fixture leaves bodies pending');
      const starts = 2 * gpu.bodyCapacity;
      let clashing = 0;
      for (let c = 0; c < gpu.colorCap; c++) {
        const n = color[starts + c + 1] - color[starts + c];
        assert.equal(args[IA_COLOR + 3 * c], Math.ceil((n * lanes(gpu, n)) / 64), `colour ${c}: its bucket's workgroups, clashing or not`);
        if (marked(counters, c)) clashing++;
      }
      assert.ok(clashing > 0, 'the mask still names the clashing colours');
      for (let k = 0; k < 59; k++) gpu.step();
      const body = await gpu.readBodies();
      assert.ok(finite(body), 'bodies finite after 60 steps');
      assert.ok(finite(await gpu.readJoints()), 'joints finite after 60 steps');
      let moved = 0;
      for (let i = 0; i < f.count; i++) if (body[i * BODY_FLOATS + B_POS] !== i * 2) moved++;
      assert.equal(moved, f.count, 'every body was solved');
    } finally { gpu.destroy(); }
  });
}

gpuTest('clashFallback parallel equals serial where clashing neighbours share a chunk or nothing is pending', async (device) => {
  // pending-colors.gpu.test.ts' fixtures for "the old within-chunk Jacobi": each colour in one workgroup, and two
  // independent chains whose pending bodies never share a constraint across workgroups; then proper colourings
  const two = { count: 24, rounds: 4, cap: 64, edges: [...chain(12, 4).edges, ...chain(12, 4, 64, 12).edges] };
  const cases: [string, Fixture, boolean][] = [['one workgroup', chain(10, 4, 8), true], ['two independent workgroups', two, true], ['proper colouring', chain(12, 16), false], ['no joints', { count: 24, rounds: 4, cap: 64, edges: [] }, false]];
  for (const [name, f, pending] of cases) {
    const a = make(device, f, { clashFallback: 'serial' }), b = make(device, f, PARALLEL);
    try {
      assert.equal(a.clashFallback, 'serial');
      assert.equal(b.clashFallback, 'parallel');
      a.step(); b.step();
      const counters = await words(device, storage(a).counterBuffer);
      assert.equal(counters[C_CLASHES] > 0, pending, `${name}: pending bodies`);
      assert.deepEqual(bits(await b.readBodies()), bits(await a.readBodies()), `${name}: bodies`);
      assert.deepEqual(bits(await b.readJoints()), bits(await a.readJoints()), `${name}: joints`);
      assert.deepEqual(await words(device, storage(b).colorBuffer), await words(device, storage(a).colorBuffer), `${name}: colours`);
      assert.deepEqual(await words(device, storage(b).counterBuffer), counters, `${name}: counters`);
    } finally { a.destroy(); b.destroy(); }
  }
});

gpuTest('clashFallback parallel: clashing particle colours get their ordinary arguments and stay finite', async (device) => {
  // The lattice of tests-gpu/particles.gpu.test.ts under a colour cap of 2
  const ref = new Solver();
  new Rigid(ref, [40, 40, 1], 0, 0.5, [0, 0, -0.5]);
  const boxes: Rigid[] = [];
  for (let x = 0; x < 6; x++) {
    const b = new Rigid(ref, [0.4, 0.4, 0.4], 1, 0.5, [x, 0, 6]);
    new Joint(ref, null, b, [x, 0, 6.2], [0, 0, 0.2], Infinity, 0);
    boxes.push(b);
  }
  const grid: Particle[][] = [];
  for (let x = 0; x < 6; x++) {
    grid.push([]);
    for (let z = 0; z < 8; z++) {
      const p = new Particle(ref, 0.1, 0.05, [x, 0, 5.5 - 0.5 * z]);
      grid[x].push(p);
      if (z === 0) new Joint(ref, boxes[x], p, [0, 0, -0.5], [0, 0, 0], Infinity, 0);
      else new Spring(ref, grid[x][z - 1], p, [0, 0, 0], [0, 0, 0], 500, 0.5);
      if (x > 0) new Spring(ref, grid[x - 1][z], p, [0, 0, 0], [0, 0, 0], 500, 1);
    }
  }
  for (const direct of [false, true]) {
    const gpu = new GpuSolver3D(device, ref, { ...PARALLEL, ...(direct ? { directPrimal: true } : {}) });
    gpu.colorCap = 2;
    try {
      if (direct) gpu.forceDirectWorkgroups(new Array(2 * MAX_COLORS).fill(3));
      gpu.step();
      const counters = await words(device, storage(gpu).counterBuffer), args = await words(device, storage(gpu).argsBuffer);
      assert.ok(counters[C_CLASHES] > 0, 'pending bodies under a cap of 2');
      const perColour = [0, 1].map((c) => args[IA_PCOLOR + 3 * c]);
      assert.ok(perColour.every((n, c) => !marked(counters, c) || n >= 1), 'clashing particle colours are launched');
      // 48 particles over 2 colours at 8 lanes: more than one workgroup in some colour, which serial would launch as 1
      assert.ok(perColour.some((n, c) => marked(counters, c) && n > 1), `a clashing particle colour launches its bucket's workgroups (${perColour.join(', ')})`);
      for (let k = 0; k < 59; k++) gpu.step();
      assert.ok(finite(await gpu.readParticles()), `${direct ? 'direct' : 'indirect'}: particles finite after 60 steps`);
      assert.ok(finite(await gpu.readBodies()), `${direct ? 'direct' : 'indirect'}: bodies finite after 60 steps`);
    } finally { gpu.destroy(); }
  }
});

gpuTest('clashFallback parallel: the wall smash (176 bodies pending at step 1) stays finite, indirect and direct', async (device) => {
  const c = BENCH_CASES.find((x) => x.name === 'Wall smash 2k')!;
  let ordered: Uint32Array | undefined;
  for (const direct of [false, true]) {
    const ref = new Solver();
    c.build(ref);
    ref.iterations = c.iterations;
    const n = ref.bodies.length;
    const gpu = new GpuSolver3D(device, ref, { bodyCapacity: n + 64, capacity: { pairs: 16 * n, manifolds: 8 * n, contacts: 32 * n, colors: 24 }, ...PARALLEL, ...(direct ? { directPrimal: true } : {}) });
    try {
      if (direct) gpu.forceDirectWorkgroups(new Array(2 * MAX_COLORS).fill(300));
      gpu.step();
      const first = await gpu.readCounters();
      assert.ok(first.clashes > 0, 'step 1 has pending bodies');
      // The first colour conflict spans multiple workgroups. The ordered control
      // must agree before impact, even with an oversized direct launch.
      const serial = new GpuSolver3D(device, ref, { bodyCapacity: n + 64, capacity: { pairs: 16 * n, manifolds: 8 * n, contacts: 32 * n, colors: 24 }, clashFallback: 'serial' });
      try {
        serial.step();
        const expected = bits(await serial.readBodies());
        assert.deepEqual(bits(await gpu.readBodies()), expected, 'ordered first step');
      } finally { serial.destroy(); }
      for (let i = 1; i < 120; i++) {
        gpu.step();
        if (i % 10 === 9) gpu.adapt(await gpu.readCounters());
      }
      const body = await gpu.readBodies();
      assert.ok(finite(body), `${direct ? 'direct' : 'indirect'}: bodies finite after 120 steps`);
      let low = 0;
      for (let i = 0; i < gpu.bodyCount; i++) if (body[i * BODY_FLOATS + B_POS + 2] < -1) low++;
      assert.equal(low, 0, `${direct ? 'direct' : 'indirect'}: no body a metre under the floor`);
      if (ordered) assert.deepEqual(bits(body), ordered, 'same trajectory endpoint for direct and indirect');
      else ordered = bits(body);
    } finally { gpu.destroy(); }
  }
});
