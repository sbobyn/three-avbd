// Static colours, greedy colours and the block primal (GpuSolverOptions.staticColors / greedyColors / blockPrimal,
// STE-3288, 2026-12-10): opt-in encodings for a particle solver whose constraint graph does not change from step to
// step (no rigid body with mass, so a contact joins a particle to something that never moves in the solve).
//
// - staticColors: once a clash-free readback freezes the colouring, a step encodes no colouring pass and no empty
//   colour. On these scenes (default compaction, at its fixed point long before the freeze) every bit of the state
//   stays the default's. A change to the graph thaws it, and it freezes again.
// - greedyColors: the host's slot-order colouring is the one frozen; the GPU's own colouring accepts it (no clash)
//   and it uses no more colours than Jones-Plassmann's. Another valid Gauss-Seidel order: positions stay within a
//   stated distance of the default's on a sheet at rest.
// - blockPrimal: one primal dispatch per block colour and iteration; the same check as greedyColors.
// - With a rigid body that has mass, nothing freezes.
import assert from 'node:assert/strict';
import { type BenchCase } from '../src/avbd3d/bench-cases.ts';
import { DEFORMABLE_CASES } from '../src/avbd3d/bench-deformables.ts';
import { dispatchCounter, type DispatchCount } from '../src/avbd3d/dispatch-count.ts';
import { GpuSolver3D, type GpuSolverOptions } from '../src/avbd3d/gpu/solver.ts';
import { Solver } from '../src/avbd3d/ref/solver.ts';
import { gpuTest } from './device.ts';

const byName = (name: string): BenchCase => DEFORMABLE_CASES.find((c) => c.name === name)!;
const DIRECT = { directPrimal: true, skipRigidPrimal: true } as const;

function build(device: GPUDevice, c: BenchCase, options: GpuSolverOptions = {}): GpuSolver3D {
  const ref = new Solver();
  c.build(ref);
  ref.iterations = c.iterations;
  const particles = ref.bodies.filter((b) => b.particle).length;
  const n = ref.bodies.length;
  // clashFallback: 'serial': these are exact-equality tests, and with the default 'parallel' two DEFAULT solvers on the
  // draped sheet differ in 4 of 18 runs on a busy GPU, from the steps its contacts arrive (frozen against frozen the
  // same; 'serial' 0 of 54. M4 Max, 2026-12-11; docs/FINDINGS.md 2026-12-09). tests-gpu/direct-primal.gpu.test.ts pins it too
  return new GpuSolver3D(device, ref, { clashFallback: 'serial', maxParticles: particles, capacity: { pairs: 16 * n, manifolds: 8 * n, contacts: 32 * n, colors: 24 }, ...options });
}

/** Step every solver `steps` times; every 10 steps each reads its counters and adapts (the World's pattern). */
async function run(solvers: GpuSolver3D[], steps: number): Promise<void> {
  for (let i = 0; i < steps; i++) {
    for (const s of solvers) s.step();
    if (i % 10 === 9) for (const s of solvers) s.adapt(await s.readCounters());
  }
}

async function countStep(device: GPUDevice, s: GpuSolver3D): Promise<DispatchCount> {
  const counter = dispatchCounter(device);
  try {
    counter.arm();
    s.step();
    return await counter.collect();
  } finally {
    counter.restore();
  }
}
const stage = (c: DispatchCount, name: string) => c.records.filter((r) => r.stage === name);

async function differing(a: GpuSolver3D, b: GpuSolver3D): Promise<number> {
  const [x, y] = [new Uint32Array((await a.readParticles()).buffer), new Uint32Array((await b.readParticles()).buffer)];
  let n = 0;
  for (let i = 0; i < x.length; i++) if (x[i] !== y[i]) n++;
  return n;
}

/** The farthest a particle of `b` is from the same particle of `a`, in metres; every position finite. */
async function farthest(a: GpuSolver3D, b: GpuSolver3D): Promise<number> {
  const [x, y] = [await a.readParticles(), await b.readParticles()];
  const floats = x.length / a.particleCount;
  let far = 0;
  for (let i = 0; i < a.particleCount; i++) {
    const o = i * floats;
    for (let k = 0; k < 3; k++) assert.ok(Number.isFinite(y[o + k]), `particle ${i}: finite`);
    far = Math.max(far, Math.hypot(x[o] - y[o], x[o + 1] - y[o + 1], x[o + 2] - y[o + 2]));
  }
  return far;
}

gpuTest('staticColors: a frozen step encodes no colouring and no empty colour, bit-identically; a change to the graph thaws it', async (device) => {
  for (const name of ['Hanging sheet 2.5k', 'Draped sheet 10k']) {
    const c = byName(name);
    const a = build(device, c, DIRECT);
    const b = build(device, c, { ...DIRECT, staticColors: true });
    try {
      await run([a, b], 60);
      const [da, db] = [await countStep(device, a), await countStep(device, b)];
      assert.ok(stage(da, 'coloring').length > 0, `${name}: the default colours every step`);
      assert.equal(stage(db, 'coloring').length, 0, `${name}: no colouring pass while frozen`);
      const colors = (await b.readCounters()).colors;
      // (colors is the highest colour in use plus one; the colours below it may be empty, and those encode nothing)
      assert.equal(stage(db, 'primal').length % c.iterations, 0, `${name}: the same primal dispatches every iteration`);
      assert.ok(stage(db, 'primal').length <= c.iterations * colors, `${name}: at most one primal dispatch per colour and iteration`);
      assert.ok(stage(db, 'primal').every((r) => !r.indirect && r.workgroups! > 0), `${name}: direct, none empty`);
      assert.ok(stage(db, 'primal').length < stage(da, 'primal').length, `${name}: fewer primal dispatches than the default (${stage(db, 'primal').length} of ${stage(da, 'primal').length})`);
      await run([a, b], 59);
      assert.equal(await differing(a, b), 0, `${name}: particle words differing after 120 steps`);

      // The graph changes (a weak spring between two particles of the sheet): the next step colours again, then it freezes again
      for (const s of [a, b]) s.appendDistances([{ a: s.particleBase + 510, b: s.particleBase + 513, rA: [0, 0, 0], rB: [0, 0, 0], stiffness: 100, rest: 0.15 }]);
      assert.ok(stage(await countStep(device, b), 'coloring').length > 0, `${name}: thawed by a host change`);
      a.step();
      await run([a, b], 39);
      assert.equal(stage(await countStep(device, b), 'coloring').length, 0, `${name}: frozen again`);
      a.step();
      assert.equal(await differing(a, b), 0, `${name}: particle words differing after the thaw`);
      console.log(`${name}: ${colors} colours; primal dispatches a step ${stage(da, 'primal').length} -> ${stage(db, 'primal').length}; all dispatches ${da.dispatches} -> ${db.dispatches}`);
    } finally {
      a.destroy();
      b.destroy();
    }
  }
});

gpuTest('greedyColors and blockPrimal: the GPU accepts the host colouring, with fewer dispatches; the sheet stays where the default leaves it', async (device) => {
  const c = byName('Hanging sheet 2.5k');
  const a = build(device, c, DIRECT);
  const g = build(device, c, { ...DIRECT, staticColors: true, greedyColors: true });
  const k = build(device, c, { ...DIRECT, staticColors: true, greedyColors: true, blockPrimal: true });
  try {
    await run([a, g, k], 60);
    const [da, dg, dk] = [await countStep(device, a), await countStep(device, g), await countStep(device, k)];
    const [ca, cg] = [await a.readCounters(), await g.readCounters()];
    assert.equal(stage(dg, 'coloring').length, 0, 'greedy: frozen (the GPU colouring found no clash in the host colouring)');
    assert.ok(cg.colors <= ca.colors, `greedy: ${cg.colors} colours, Jones-Plassmann ${ca.colors}`);
    assert.equal(stage(dg, 'primal').length, c.iterations * cg.colors, 'greedy: every colour up to the highest is in use');
    // Blocks: one dispatch per block colour and iteration, fewer than the colours
    const blocks = stage(dk, 'primal');
    assert.ok(blocks.every((r) => r.pipeline === 'primalParticlesBlocks'), 'block primal: its own kernel');
    assert.equal(blocks.length % c.iterations, 0);
    assert.ok(blocks.length < stage(dg, 'primal').length, `block primal: ${blocks.length} primal dispatches a step, ${stage(dg, 'primal').length} without`);
    await run([a, g, k], 239);
    // Other valid Gauss-Seidel orders of the same solve. Measured 2026-12-10 (M4 Max, Dawn), 300 steps of the hanging
    // sheet (2.45 m square, at rest from the start): greedy 5.2e-5 m from the default at the farthest particle, blocks 4.9e-5 m
    const [fg, fk] = [await farthest(a, g), await farthest(a, k)];
    console.log(`Hanging sheet 2.5k: colours ${ca.colors} -> ${cg.colors}; primal dispatches a step ${stage(da, 'primal').length} -> ${stage(dg, 'primal').length} (greedy) -> ${blocks.length} (blocks); farthest from the default after 300 steps: greedy ${fg.toExponential(2)} m, blocks ${fk.toExponential(2)} m`);
    assert.ok(fg < 0.001, `greedy: ${fg} m from the default`);
    assert.ok(fk < 0.001, `blocks: ${fk} m from the default`);
  } finally {
    a.destroy();
    g.destroy();
    k.destroy();
  }
});

gpuTest('staticColors: nothing freezes while a rigid body has mass', async (device) => {
  const c = byName('Loaded sheet 10k + 2.6k boxes');
  const a = build(device, c, { directPrimal: true });
  const b = build(device, c, { directPrimal: true, staticColors: true, greedyColors: true, blockPrimal: true });
  try {
    await run([a, b], 40);
    const [da, db] = [await countStep(device, a), await countStep(device, b)];
    assert.ok(stage(db, 'coloring').length > 0, 'the colouring runs every step');
    assert.equal(db.dispatches, da.dispatches);
    assert.deepEqual(await b.readCounters(), await a.readCounters());
  } finally {
    a.destroy();
    b.destroy();
  }
});

gpuTest('staticColors, greedyColors and blockPrimal are refused where they cannot hold', async (device) => {
  const ref = new Solver();
  byName('Hanging sheet 2.5k').build(ref);
  const particles = ref.bodies.filter((b) => b.particle).length;
  assert.throws(() => new GpuSolver3D(device, ref, { maxParticles: particles, staticColors: true }), /staticColors needs directPrimal/);
  assert.throws(() => new GpuSolver3D(device, ref, { maxParticles: particles, directPrimal: true, blockPrimal: true }), /blockPrimal needs staticColors/);
  assert.throws(() => new GpuSolver3D(device, ref, { maxParticles: particles, directPrimal: true, greedyColors: true }), /greedyColors needs staticColors/);
  assert.throws(() => new GpuSolver3D(device, new Solver(), { directPrimal: true, staticColors: true }), /staticColors needs a particle region/);
});
