// clashFallback 'chunks' (STE-3768, src/avbd3d/gpu/wgsl-clash-chunks.ts) on the pending fixtures: with the option a
// clashing colour runs its dirty chunks in one workgroup in order and its clean chunks in parallel; every bit of the
// state must be the present fallback's (the option absent). Fixtures: the chain and clique fixtures of
// pending-colors.gpu.test.ts (copied: that file stays as it is), Wall Smash 2k step 1 (176 pending in one colour), a
// particle sheet held at cap 2, and two independent chains. Each: body, joint and particle words, the colour words
// before the bitmap, the adjacency, the counters and every argument triple but the clashing colours' (which launch one
// workgroup more than their chunks by design) compared word for word; the invariant the fallback rests on checked on
// the CPU (./clash-chunks-check.ts); two runs with the option bit-equal; no body word not finite. (The adjacency is
// compared by its starts and fill counts: its lists hold contact ids in the order the narrowphase's atomics append
// them, which differs from run to run in the default solver too; the topology sorts each list by its own key.)
import assert from 'node:assert/strict';
import { ARGS_WORDS, C_CLASHES, IA_COLOR, MAX_COLORS } from '../src/core/gpu-layout.ts';
import { BENCH_CASES, type BenchCase } from '../src/avbd3d/bench-cases.ts';
import { DEFORMABLE_CASES } from '../src/avbd3d/bench-deformables.ts';
import { C_CLASHING_COLORS, IA_PCOLOR } from '../src/avbd3d/gpu/layout.ts';
import { GpuSolver3D, type GpuSolverOptions } from '../src/avbd3d/gpu/solver.ts';
import { Rigid } from '../src/avbd3d/ref/body.ts';
import { Joint } from '../src/avbd3d/ref/forces.ts';
import { Solver } from '../src/avbd3d/ref/solver.ts';
import { checkClashInvariant, words } from './clash-chunks-check.ts';
import { gpuTest } from './device.ts';

const CHUNKS: GpuSolverOptions = { clashFallback: 'chunks' };
interface Fixture { count: number; rounds: number; cap: number; edges: [number, number][] }

function priority(i: number): number {
  let x = (i + 0x9e3779b9) >>> 0;
  x ^= x >>> 16; x = Math.imul(x, 0x7feb352d); x ^= x >>> 15; x = Math.imul(x, 0x846ca68b);
  return (x ^ (x >>> 16)) >>> 0;
}
// (As pending-colors.gpu.test.ts) one local maximum settles per round along this monotone-priority path
function chain(count: number, rounds: number, cap = 64): Fixture {
  const order = Array.from({ length: count }, (_, i) => i).sort((a, b) => priority(b) - priority(a) || b - a);
  return { count, rounds, cap, edges: order.slice(1).map((b, i) => [order[i], b]) };
}
function clique(): Fixture {
  const edges: [number, number][] = [];
  for (let a = 0; a < 65; a++) for (let b = a + 1; b < 65; b++) edges.push([a, b]);
  return { count: 65, rounds: 128, cap: 64, edges };
}
function independentChains(): Fixture {
  const edges: [number, number][] = [];
  for (const offset of [0, 12]) {
    const order = Array.from({ length: 12 }, (_, i) => offset + i).sort((a, b) => priority(b) - priority(a) || b - a);
    for (let i = 1; i < order.length; i++) edges.push([order[i - 1], order[i]]);
  }
  return { count: 24, rounds: 4, cap: 64, edges };
}
// One clique of 5 among `n` cliques of 4, at cap 4: the 5-clique's last body finds no free colour and stays pending
// in colour 3 beside that clique's own colour-3 body, which is not pending; every 4-clique puts one body in colour 3
// too, none pending. The 5-clique's members are spread through the index range, so the two lie in different chunks
// of colour 3's bucket with clean chunks around them: a chunk is dirty only through the marking of a pending body's
// neighbours. (The other fixtures' same-colour edges mostly join two pending bodies, or lie in chunks a pending body
// makes dirty anyway.)
function sparseClash(n: number): Fixture {
  const count = 4 * n + 5, spread = Math.floor(count / 5);
  const five = [0, 1, 2, 3, 4].map((k) => k * spread);
  const rest = Array.from({ length: count }, (_, i) => i).filter((i) => !five.includes(i));
  const edges: [number, number][] = [];
  const clique = (m: number[]) => m.forEach((a, i) => m.slice(i + 1).forEach((b) => edges.push([a, b])));
  clique(five);
  for (let q = 0; q < n; q++) clique(rest.slice(4 * q, 4 * q + 4));
  return { count, rounds: 16, cap: 4, edges };
}
function makeFixture(device: GPUDevice, f: Fixture, options: GpuSolverOptions = {}): GpuSolver3D {
  const ref = new Solver(); ref.gravity = 0; ref.dt = 1 / 120; ref.iterations = 7;
  const bodies = Array.from({ length: f.count }, (_, i) => new Rigid(ref, [0.5, 0.6, 0.7], 1, 0.4, [i * 2, (i % 3) / 32, (i % 5) / 64]));
  for (const [a, b] of f.edges) new Joint(ref, bodies[a], bodies[b], [0, 0, 0], [0.125, 0.0625, 0], 1000, 0);
  const gpu = new GpuSolver3D(device, ref, { bodyCapacity: 256, spatialSort: false, colorRounds: f.rounds, ...options });
  gpu.colorCap = f.cap;
  gpu.setFilters(Array.from({ length: f.count }, (_, i) => i), Array(f.count).fill(1), Array(f.count).fill(0));
  return gpu;
}

const byName = (name: string): BenchCase => [...BENCH_CASES, ...DEFORMABLE_CASES].find((c) => c.name === name)!;
function makeCase(device: GPUDevice, name: string, options: GpuSolverOptions = {}): GpuSolver3D {
  const c = byName(name);
  const ref = new Solver();
  c.build(ref);
  ref.iterations = c.iterations;
  const particles = ref.bodies.filter((b) => b.particle).length;
  const n = ref.bodies.length;
  const capacity = { pairs: 16 * n, manifolds: 8 * n, contacts: 32 * n, colors: 24 };
  return new GpuSolver3D(device, ref, { ...(particles ? { maxParticles: particles } : { bodyCapacity: n + 64 }), capacity, ...options });
}

type Internal = { storage: { colorBuffer: GPUBuffer; adjBuffer: GPUBuffer; counterBuffer: GPUBuffer; argsBuffer: GPUBuffer } };
async function state(device: GPUDevice, gpu: GpuSolver3D) {
  const s = (gpu as unknown as Internal).storage;
  return {
    body: new Uint32Array((await gpu.readBodies()).buffer), joint: new Uint32Array((await gpu.readJoints()).buffer),
    particle: gpu.particleCount > 0 ? new Uint32Array((await gpu.readParticles()).buffer) : new Uint32Array(0),
    // The adjacency's starts and fill counts (its lists hold contact ids, whose order is the narrowphase's atomics')
    color: await words(device, s.colorBuffer), adj: (await words(device, s.adjBuffer)).slice(0, 2 * gpu.bodyCapacity + 1), counters: await words(device, s.counterBuffer), args: await words(device, s.argsBuffer),
  };
}
type State = Awaited<ReturnType<typeof state>>;
const clashing = (st: State, c: number) => ((st.counters[C_CLASHING_COLORS + (c >>> 5)] >>> (c & 31)) & 1) === 1;

/** `on` (the option) against `off` (the present fallback), word for word; returns the clashing colours. */
function assertSameState(off: State, on: State, what: string): number[] {
  for (const key of ['body', 'joint', 'particle', 'adj', 'counters'] as const) {
    const a = off[key], b = on[key];
    assert.equal(b.length, a.length, `${what}: ${key} length`);
    const first = a.findIndex((x, i) => x !== b[i]);
    assert.equal(first, -1, `${what}: ${key} word ${first} differs (${a[first]} off, ${b[first]} on)`);
  }
  assert.ok(on.color.length > off.color.length, `${what}: the bitmap follows the colour words`);
  const firstColour = off.color.findIndex((x, i) => x !== on.color[i]);
  assert.equal(firstColour, -1, `${what}: colour word ${firstColour} differs`);
  assert.equal(on.args.length, off.args.length, `${what}: args length`);
  const colours: number[] = [];
  for (let c = 0; c < MAX_COLORS; c++) {
    const triples = [IA_COLOR + 3 * c, ...(off.args.length > ARGS_WORDS + 3 ? [IA_PCOLOR + 3 * c] : [])];
    if (clashing(off, c)) {
      colours.push(c);
      for (const t of triples) {
        // Present fallback: one workgroup (none for an empty particle part); chunks: one more than the part's chunks
        if (off.args[t] === 0) assert.equal(on.args[t], 0, `${what}: colour ${c} args @${t}`);
        else assert.ok(off.args[t] === 1 && on.args[t] >= 1, `${what}: colour ${c} args @${t}: ${off.args[t]} off, ${on.args[t]} on`);
      }
      continue;
    }
    for (const t of triples) assert.deepEqual([...on.args.slice(t, t + 3)], [...off.args.slice(t, t + 3)], `${what}: colour ${c} args`);
  }
  for (let t = 0; t < IA_COLOR; t++) assert.equal(on.args[t], off.args[t], `${what}: args word ${t}`);
  for (let t = ARGS_WORDS; t < ARGS_WORDS + 3; t++) assert.equal(on.args[t], off.args[t], `${what}: sparse args word ${t}`);
  const f = new Float32Array(on.body.buffer);
  assert.ok(f.every(Number.isFinite), `${what}: every body word finite`);
  return colours;
}

/** Step all three `steps` times in lockstep (the same steps), comparing after each; the pending steps and colours. */
async function lockstep(device: GPUDevice, off: GpuSolver3D, on: GpuSolver3D, again: GpuSolver3D, steps: number, what: string, setup?: (g: GpuSolver3D) => void) {
  let pendingSteps = 0, dirtyChunks = 0, chunks = 0, splitEdges = 0;
  for (let n = 1; n <= steps; n++) {
    for (const g of [off, on, again]) { setup?.(g); g.step(); }
    const [a, b, c] = [await state(device, off), await state(device, on), await state(device, again)];
    const colours = assertSameState(a, b, `${what}, step ${n}`);
    for (const key of ['body', 'joint', 'particle', 'color', 'adj', 'counters', 'args'] as const) assert.deepEqual(c[key], b[key], `${what}, step ${n}: two runs with the option, ${key}`);
    const check = await checkClashInvariant(device, on);
    await checkClashInvariant(device, off, false);
    if (a.counters[C_CLASHES] > 0 || check.pending > 0) {
      pendingSteps++;
      dirtyChunks += check.dirtyChunks;
      splitEdges += check.splitEdges;
      chunks += check.chunks;
      assert.ok(colours.length > 0, `${what}, step ${n}: pending bodies make a clashing colour`);
    } else assert.equal(check.dirtyChunks, 0, `${what}, step ${n}: no pending body, no dirty chunk`);
  }
  return { pendingSteps, dirtyChunks, chunks, splitEdges };
}

for (const [name, f, steps] of [
  ['round budget chain', chain(96, 4), 6],
  ['chain at cap 8', chain(96, 4, 8), 6],
  ['64-colour clique', clique(), 3],
  ['two independent chains', independentChains(), 6],
  ['one workgroup chain', chain(10, 4, 8), 6],
  ['a sparse clash at cap 4', sparseClash(60), 6],
] as const) {
  gpuTest(`clashFallback chunks: bit-identical to the present fallback, ${name}`, async (device) => {
    const off = makeFixture(device, f), on = makeFixture(device, f, CHUNKS), again = makeFixture(device, f, CHUNKS);
    try {
      const r = await lockstep(device, off, on, again, steps, name);
      assert.ok(r.pendingSteps > 0, `${name}: the fixture leaves bodies pending`);
      if (name.startsWith('a sparse')) assert.ok(r.splitEdges > 0, `${name}: same-colour edges with one pending end across two chunks`);
    } finally { off.destroy(); on.destroy(); again.destroy(); }
  });
}

gpuTest('clashFallback chunks: Wall smash 2k step 1 and on, bit-identical, with clean chunks beside the dirty ones', async (device) => {
  const off = makeCase(device, 'Wall smash 2k'), on = makeCase(device, 'Wall smash 2k', CHUNKS), again = makeCase(device, 'Wall smash 2k', CHUNKS);
  try {
    const first = await lockstep(device, off, on, again, 1, 'Wall smash 2k');
    assert.equal(first.pendingSteps, 1, 'step 1 leaves bodies pending');
    assert.ok(first.dirtyChunks > 0 && first.dirtyChunks < first.chunks, `some chunks dirty, not all (${first.dirtyChunks} of ${first.chunks})`);
    await lockstep(device, off, on, again, 9, 'Wall smash 2k, steps 2-10');
  } finally { off.destroy(); on.destroy(); again.destroy(); }
});

gpuTest('clashFallback chunks: a particle sheet held at cap 2 clashes in its particle parts, bit-identical', async (device) => {
  const name = 'Hanging sheet 2.5k';
  const off = makeCase(device, name), on = makeCase(device, name, CHUNKS), again = makeCase(device, name, CHUNKS);
  try {
    const r = await lockstep(device, off, on, again, 8, `${name} at cap 2`, (g) => { g.colorCap = 2; });
    assert.ok(r.pendingSteps > 0, 'cap 2 leaves particles pending');
    assert.ok(r.dirtyChunks < r.chunks, `not every chunk dirty (${r.dirtyChunks} of ${r.chunks})`);
  } finally { off.destroy(); on.destroy(); again.destroy(); }
});

gpuTest('clashFallback chunks: refused with a custom solve module and with the direct primal', async (device) => {
  const ref = new Solver();
  new Rigid(ref, [1, 1, 1], 1, 0.5, [0, 0, 1]);
  assert.throws(() => new GpuSolver3D(device, ref, { clashFallback: 'chunks', directPrimal: true }), /clashFallback 'chunks' is not yet built for directPrimal/);
  assert.throws(() => new GpuSolver3D(device, ref, { clashFallback: 'chunks', shaders: { solve: 'fn primalChunks() {}' } }), /clashFallback needs the built-in solve shaders/);
});
