// Opt-in dispatch reductions (STE-3690, docs/SLEEPING_AND_DISPATCH_DESIGN.md §7): D1, the direct
// primal (GpuSolverOptions.directPrimal), and D2, no rigid primal in a particle solver with no
// rigid body that has mass (skipRigidPrimal). Each must leave every bit of the state as the
// default encoding does: a solver with the options steps beside one without, built from the same
// scene with fixed capacities (what bit-identical runs need, FINDINGS Stage 8o), both reading
// their counters and adapting at the same steps, and their body, particle and joint records are
// compared word for word. The dispatch counter shows which encoding each step used.
import assert from 'node:assert/strict';
import { MAX_COLORS } from '../src/core/gpu-layout.ts';
import { BENCH_CASES, type BenchCase } from '../src/avbd3d/bench-cases.ts';
import { DEFORMABLE_CASES } from '../src/avbd3d/bench-deformables.ts';
import { dispatchCounter, type DispatchCount } from '../src/avbd3d/dispatch-count.ts';
import { GpuSolver3D, type GpuSolverOptions } from '../src/avbd3d/gpu/solver.ts';
import { Rigid } from '../src/avbd3d/ref/body.ts';
import { Joint } from '../src/avbd3d/ref/forces.ts';
import { Solver } from '../src/avbd3d/ref/solver.ts';
import { defaultSleep } from '../src/avbd3d/ref/sleep.ts';
import { gpuTest } from './device.ts';

const byName = (name: string): BenchCase => [...BENCH_CASES, ...DEFORMABLE_CASES].find((c) => c.name === name)!;

function build(device: GPUDevice, c: BenchCase, options: GpuSolverOptions = {}): GpuSolver3D {
  const ref = new Solver();
  c.build(ref);
  ref.iterations = c.iterations;
  const particles = ref.bodies.filter((b) => b.particle).length;
  const n = ref.bodies.length;
  const capacity = { pairs: 16 * n, manifolds: 8 * n, contacts: 32 * n, colors: 24 };
  // clashFallback: 'serial': this is an exact-equality test over scenes that leave bodies pending; it pins the serial path (lead's ruling, 2026-12-06, STE-3768)
  return new GpuSolver3D(device, ref, { clashFallback: 'serial', ...(particles ? { maxParticles: particles } : { bodyCapacity: n + 64 }), capacity, ...options });
}

async function words(s: GpuSolver3D): Promise<Uint32Array[]> {
  const out = [new Uint32Array((await s.readBodies()).buffer), new Uint32Array((await s.readJoints()).buffer)];
  if (s.particleCount > 0) out.push(new Uint32Array((await s.readParticles()).buffer));
  return out;
}

async function assertSame(a: GpuSolver3D, b: GpuSolver3D, what: string): Promise<void> {
  const [x, y] = [await words(a), await words(b)];
  for (let k = 0; k < x.length; k++) {
    assert.equal(x[k].length, y[k].length, `${what}: record count`);
    let differing = 0;
    for (let i = 0; i < x[k].length; i++) if (x[k][i] !== y[k][i]) differing++;
    assert.equal(differing, 0, `${what}: ${['body', 'joint', 'particle'][k]} words differing`);
  }
}

/** Both step `steps` times; every `every` steps both read their counters and adapt (the World's pattern). */
async function run(a: GpuSolver3D, b: GpuSolver3D, steps: number, every = 10): Promise<void> {
  for (let i = 0; i < steps; i++) {
    a.step();
    b.step();
    if (i % every === every - 1) {
      const [ca, cb] = [await a.readCounters(), await b.readCounters()];
      assert.deepEqual(cb, ca, `counters after step ${i + 1}`);
      a.adapt(ca);
      b.adapt(cb);
    }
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
const primalKinds = (c: DispatchCount) => ({
  indirect: c.records.filter((r) => r.stage === 'primal' && r.indirect).length,
  direct: c.records.filter((r) => r.stage === 'primal' && !r.indirect).length,
});

gpuTest('direct primal is bit-identical to the indirect encoding on bench cases, and used once sizes are read', async (device) => {
  for (const name of ['Wall smash 2k', 'Chain mail 1.6k', 'Jointed drop 6k', 'Hanging sheet 2.5k', 'Flag 1.5k on a jointed pole', 'Loaded sheet 10k + 2.6k boxes']) {
    const c = byName(name);
    const a = build(device, c);
    const b = build(device, c, { directPrimal: true });
    try {
      // Before any readback: the default encoding exactly (indirect primal)
      const first = [await countStep(device, a), await countStep(device, b)];
      assert.deepEqual(first[1].records.map((r) => [r.pipeline, r.indirect, r.workgroups]), first[0].records.map((r) => [r.pipeline, r.indirect, r.workgroups]), `${name}: first step encodes as the default`);
      await run(a, b, 79);
      await assertSame(a, b, `${name} after 80 steps`);
      // A readback with no pending body arms the direct encoding for the next steps
      const counters = await b.readCounters();
      await a.readCounters();
      const [da, db] = [await countStep(device, a), await countStep(device, b)];
      if (counters.clashes === 0) {
        assert.equal(primalKinds(db).indirect, 0, `${name}: every primal direct`);
        assert.equal(primalKinds(db).direct, primalKinds(da).indirect, `${name}: as many primal dispatches as the indirect encoding`);
      } else {
        assert.equal(primalKinds(db).direct, 0, `${name}: pending bodies at the readback keep the indirect encoding`);
      }
      await run(a, b, 20);
      await assertSame(a, b, `${name} after 102 steps`);
    } finally {
      a.destroy();
      b.destroy();
    }
  }
});

gpuTest('direct primal kernels stay exact with clashing colours whatever they launch (wall smash step 1 regression)', async (device) => {
  // Step 1 of the wall smash leaves 176 bodies pending in one clashing colour (design §2.4); the
  // experiment that launched extra workgroups for every colour diverged there. The forced counts
  // over- and under-provision every colour of the rigid and particle passes.
  for (const [name, counts] of [['Wall smash 2k', [300, 1]], ['Hanging sheet 2.5k', [400, 1]]] as const) {
    for (const w of counts) {
      const c = byName(name);
      const a = build(device, c);
      const b = build(device, c, { directPrimal: true });
      try {
        b.forceDirectWorkgroups(new Array(2 * MAX_COLORS).fill(w));
        const d = await countStep(device, b);
        assert.ok(primalKinds(d).direct > 0 && primalKinds(d).indirect === 0, 'forced direct');
        a.step();
        const counters = await a.readCounters();
        if (name === 'Wall smash 2k') assert.ok(counters.clashes > 0, 'step 1 has pending bodies');
        await assertSame(a, b, `${name}, ${w} workgroups per colour, step 1`);
        for (let i = 0; i < 9; i++) {
          a.step();
          b.step();
        }
        await assertSame(a, b, `${name}, ${w} workgroups per colour, step 10`);
      } finally {
        a.destroy();
        b.destroy();
      }
    }
  }
});

gpuTest('direct dual and sleep passes (directPrimal with sleep, STE-3332) stay exact whatever they launch', async (device) => {
  // dualDirect loops over every constraint, so one workgroup (fewer than the contacts need) and many
  // (more) both leave every bit as the indirect dual does; the counts are forced, as a stale readback's.
  // (2026-12-04: the primal tail this case also forced is removed, STE-3332: a wake between readbacks
  // filled its one workgroup; docs/FINDINGS.md "A wake between readbacks")
  for (const w of [1, 300]) {
    const c = byName('Wall smash 2k');
    const a = build(device, c, { sleep: defaultSleep() });
    const b = build(device, c, { sleep: defaultSleep(), directPrimal: true });
    try {
      b.forceDualWorkgroups(w);
      b.forceDirectWorkgroups(new Array(2 * MAX_COLORS).fill(w));
      const d = await countStep(device, b);
      const primal = d.records.filter((r) => r.stage === 'primal');
      assert.ok(primal.length > 0 && primal.every((r) => !r.indirect && r.pipeline === 'primalDirect'), 'forced direct primal');
      const dual = d.records.filter((r) => r.stage === 'dual');
      assert.ok(dual.length > 0 && dual.every((r) => r.pipeline === 'dualDirect' && !r.indirect && r.workgroups === w), `forced direct dual: ${w} workgroups`);
      const sleep = d.records.filter((r) => r.stage === 'sleep');
      assert.ok(sleep.some((r) => r.pipeline === 'sleepEdgesDirect') && sleep.every((r) => !r.indirect), 'the sleep stage\'s passes direct');
      a.step();
      await assertSame(a, b, `${w} dual workgroups, step 1`);
      for (let i = 0; i < 9; i++) {
        a.step();
        b.step();
      }
      await assertSame(a, b, `${w} dual workgroups, step 10`);
    } finally {
      a.destroy();
      b.destroy();
    }
  }
});

gpuTest('direct dual without sleep (directDual, opt-in, STE-3690) stays exact whatever it launches', async (device) => {
  for (const w of [1, 300]) {
    const c = byName('Wall smash 2k');
    const a = build(device, c, {});
    const b = build(device, c, { directPrimal: true, directDual: true });
    try {
      b.forceDualWorkgroups(w);
      const d = await countStep(device, b);
      const dual = d.records.filter((r) => r.stage === 'dual');
      assert.ok(dual.length > 0 && dual.every((r) => r.pipeline === 'dualDirect' && !r.indirect && r.workgroups === w), `forced direct dual: ${w} workgroups`);
      assert.ok(!d.records.some((r) => r.stage === 'sleep'), 'no sleep stage');
      a.step();
      await assertSame(a, b, `no sleep, ${w} dual workgroups, step 1`);
      for (let i = 0; i < 9; i++) {
        a.step();
        b.step();
      }
      await assertSame(a, b, `no sleep, ${w} dual workgroups, step 10`);
    } finally {
      a.destroy();
      b.destroy();
    }
  }
});

gpuTest('direct primal and dual with sleep launch at least 64 workgroups after a readback, so an island waking between readbacks is not left to a few (STE-3332)', async (device) => {
  const c = byName('Chain mail 1.6k');
  const b = build(device, c, { sleep: defaultSleep(), directPrimal: true });
  try {
    // Until a readback with no pending bodies sizes the direct passes
    for (let i = 0; i < 300; i++) {
      b.step();
      if (i % 10 === 9) {
        const counters = await b.readCounters();
        b.adapt(counters);
        if (i > 30 && counters.clashes === 0) break;
      }
    }
    const d = await countStep(device, b);
    const direct = d.records.filter((r) => r.pipeline === 'primalDirect' || r.pipeline === 'dualDirect');
    assert.ok(direct.some((r) => r.pipeline === 'primalDirect') && direct.some((r) => r.pipeline === 'dualDirect'), 'the step is direct');
    assert.ok(direct.every((r) => r.workgroups >= 64), `every direct primal and dual dispatch launches at least 64 workgroups: ${Math.min(...direct.map((r) => r.workgroups))}`);
  } finally {
    b.destroy();
  }
});

gpuTest("direct primal and dual while the sleep stage watches (GpuSleepParams.watch) launch what a solver without sleep does: no floor, nothing being asleep (STE-3332)", async (device) => {
  const c = byName('Chain mail 1.6k');
  const a = build(device, c, { directPrimal: true, directDual: true });
  const b = build(device, c, { sleep: { ...defaultSleep(), watch: 8 }, directPrimal: true });
  try {
    for (let i = 0; i < 300; i++) {
      a.step();
      b.step();
      if (i % 10 === 9) {
        const [ca, cb] = await Promise.all([a.readCounters(), b.readCounters()]);
        a.adapt(ca);
        b.adapt(cb);
        await b.readSleep();
        if (i > 30 && ca.clashes === 0 && cb.clashes === 0) break;
      }
    }
    assert.equal((b as unknown as { sleepStage: { mode: string } }).sleepStage.mode, 'watch');
    const sizes = (d: DispatchCount) => d.records.filter((r) => r.pipeline === 'primalDirect' || r.pipeline === 'dualDirect').map((r) => `${r.pipeline} ${r.workgroups}`);
    const [da, db] = [await countStep(device, a), await countStep(device, b)];
    assert.ok(sizes(db).some((r) => r.startsWith('primalDirect')) && sizes(db).some((r) => r.startsWith('dualDirect')), 'the step is direct');
    assert.ok(sizes(db).some((r) => Number(r.split(' ')[1]) < 64), `some dispatch under the floor: ${sizes(db).join(', ')}`);
    assert.deepEqual(sizes(db), sizes(da));
  } finally {
    a.destroy();
    b.destroy();
  }
});

gpuTest('direct primal with a colour that clashes every step (65 joined bodies, cap 64)', async (device) => {
  const make = (direct: boolean) => {
    const ref = new Solver();
    ref.gravity = 0;
    ref.iterations = 5;
    const bodies = Array.from({ length: 65 }, (_, i) => new Rigid(ref, [0.5, 0.6, 0.7], 1, 0.4, [i * 2, (i % 3) / 32, (i % 5) / 64]));
    for (let x = 0; x < 65; x++) for (let y = x + 1; y < 65; y++) new Joint(ref, bodies[x], bodies[y], [0, 0, 0], [0.125, 0.0625, 0], 1000, 0);
    const gpu = new GpuSolver3D(device, ref, { bodyCapacity: 256, spatialSort: false, colorRounds: 128, ...(direct ? { directPrimal: true } : {}) });
    gpu.colorCap = 64;
    gpu.setFilters(Array.from({ length: 65 }, (_, i) => i), Array(65).fill(1), Array(65).fill(0));
    return gpu;
  };
  const a = make(false);
  const b = make(true);
  try {
    for (let step = 0; step < 12; step++) {
      if (step === 2) b.forceDirectWorkgroups(new Array(2 * MAX_COLORS).fill(3));
      a.step();
      b.step();
    }
    assert.ok((await a.readCounters()).clashes > 0, 'a colour still clashes');
    await assertSame(a, b, 'clique after 12 steps');
    // The readback reported pending bodies: the direct counts are dropped
    await b.readCounters();
    assert.equal(primalKinds(await countStep(device, b)).direct, 0, 'pending bodies: indirect again');
  } finally {
    a.destroy();
    b.destroy();
  }
});

gpuTest('direct primal falls back after bodies, joints, storage growth or a cap change, and stays bit-identical', async (device) => {
  const c = byName('Jointed drop 6k');
  const a = build(device, c);
  const b = build(device, c, { directPrimal: true });
  const armed = async () => {
    await a.readCounters();
    return (await b.readCounters()).clashes === 0;
  };
  const primal = async () => {
    a.step();
    const d = primalKinds(await countStep(device, b));
    return d.direct > 0 ? 'direct' : 'indirect';
  };
  try {
    await run(a, b, 60);
    const box = () => new Rigid(new Solver(), [0.3, 0.3, 0.3], 1, 0.5, [0, 30, 0]);
    const edits: Array<[string, (s: GpuSolver3D) => void]> = [
      ['bodies added', (s) => s.addBodies([box(), box()])],
      // Springs of no stiffness: constraints the colouring sees, past the joint storage (it grows)
      ['joints added past the joint storage', (s) => {
        s.appendSprings(Array.from({ length: 300 }, (_, k) => ({ a: k, b: k + 1, rA: [0, 0, 0], rB: [0, 0, 0], stiffness: 0, rest: 0 })));
      }],
      ['joints released', (s) => s.releaseJoints([0, 1, 2, 3])],
      ['a body disabled', (s) => s.setLifecycle(5, 2)],
    ];
    for (const [what, edit] of edits) {
      if (!(await armed())) continue;
      assert.equal(await primal(), 'direct', `${what}: direct before the edit`);
      edit(a);
      edit(b);
      assert.equal(await primal(), 'indirect', `${what}: indirect after the edit`);
      await run(a, b, 9);
      await assertSame(a, b, what);
    }
    // A colour-cap change since the readback
    if (await armed()) {
      a.colorCap = b.colorCap = b.colorCap + 1;
      assert.equal(await primal(), 'indirect', 'cap change: indirect');
    }
    // And a primalLanes change
    if (await armed()) {
      a.primalLanes = [2 ** 31, 2 ** 14, 2 ** 11];
      b.primalLanes = [2 ** 31, 2 ** 14, 2 ** 11];
      assert.equal(await primal(), 'indirect', 'lanes change: indirect');
    }
    await run(a, b, 10);
    await assertSame(a, b, 'after the edits');
  } finally {
    a.destroy();
    b.destroy();
  }
});

gpuTest('skipRigidPrimal leaves out the rigid primal of a particle solver with no rigid body that has mass, bit-identically', async (device) => {
  for (const name of ['Hanging sheet 2.5k', 'Draped sheet 10k']) {
    const c = byName(name);
    const a = build(device, c);
    const b = build(device, c, { skipRigidPrimal: true });
    const both = build(device, c, { skipRigidPrimal: true, directPrimal: true });
    try {
      const [da, db] = [await countStep(device, a), await countStep(device, b)];
      both.step();
      const rigid = (d: DispatchCount) => d.records.filter((r) => r.pipeline === 'primal' || r.pipeline === 'primalDirect').length;
      assert.ok(rigid(da) > 0, `${name}: the default encodes rigid primal dispatches`);
      assert.equal(rigid(db), 0, `${name}: none with skipRigidPrimal`);
      assert.equal(db.dispatches, da.dispatches - rigid(da));
      for (let i = 0; i < 60; i++) {
        for (const s of [a, b, both]) s.step();
        if (i % 10 === 9) for (const s of [a, b, both]) s.adapt(await s.readCounters());
      }
      await assertSame(a, b, `${name}: skipRigidPrimal`);
      await assertSame(a, both, `${name}: skipRigidPrimal and directPrimal`);
    } finally {
      a.destroy();
      b.destroy();
      both.destroy();
    }
  }
  // With a rigid body that has mass the rigid primal stays; giving the last one none removes it
  const c = byName('Loaded sheet 10k + 2.6k boxes');
  const s = build(device, c, { skipRigidPrimal: true });
  try {
    const rigid = (d: DispatchCount) => d.records.filter((r) => r.pipeline === 'primal').length;
    assert.ok(rigid(await countStep(device, s)) > 0, 'boxes with mass: rigid primal encoded');
  } finally {
    s.destroy();
  }
});
