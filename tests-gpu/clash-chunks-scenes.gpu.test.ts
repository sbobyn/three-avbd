// clashFallback 'chunks' (STE-3768, src/avbd3d/gpu/wgsl-clash-chunks.ts) on whole scenes, against the present
// fallback (the option absent), each pair stepped in lockstep with the GPU awaited after every step so both read their
// counters back and adapt at the same steps:
// - Bound 2: every pipeline, the bending, aero and tet variants too, made on a device with 8 storage buffers a stage,
//   with no validation error.
// - Bound 3: scenes with no or few pending bodies (Box Pile 4k, Flag in the Wind, compounds 250, cape crowd), 600
//   steps: body, joint and particle words and the contacts (as a set: their order is the narrowphase's atomics')
//   bit-identical.
// - Bound 4: Brick Ring 28k through step 231 (pending bodies at steps the rounds leave them, step 231 among them in
//   the STE-3766 counts), every step's body words compared; a wake from sleep (woken bodies have no colour and are
//   pending in the cap's last colour), with a body added and one removed.
// - Bound 8: the invariant (./clash-chunks-check.ts) on every pending step of Brick Ring 28k and of the dense landing
//   (scripts/colour-clash.ts' pour: a block of 1,024 boxes and 2,304 landing on it).
// - Bound 9: snapshots. A snapshot is the same with the option on or off (the colour section leaves out the bitmap,
//   which every step rebuilds) and restores into a World with either; the dense landing's pending steps replay after
//   a cross restore (off's snapshot into on, on's into off).
import assert from 'node:assert/strict';
import { buildCompounds, pileLayout as compoundLayout, worldOptions as compoundOptions } from '../examples/compounds-scene.ts';
import { buildCrowd, worldOptions as capeOptions } from '../examples/cape-crowd-scene.ts';
import { BENCH_CASES } from '../src/avbd3d/bench-cases.ts';
import { DEFORMABLE_CASES } from '../src/avbd3d/bench-deformables.ts';
import { BODY_FLOATS, C_MANIFOLDS, CONTACT_WORDS, MANIFOLD_WORDS } from '../src/avbd3d/gpu/layout.ts';
import { createGpuSim3D } from '../src/avbd3d/gpu/sim.ts';
import { GpuSolver3D, gpuParams3D, type GpuSolverOptions, REF_UP } from '../src/avbd3d/gpu/solver.ts';
import { Solver } from '../src/avbd3d/ref/solver.ts';
import { allScenes3D } from '../src/avbd3d/sim.ts';
import { C_CLASHES } from '../src/core/gpu-layout.ts';
import { backendParams3D } from '../src/ui/viewer-ui.ts';
import { type Quat, World, type WorldOptions } from '../src/lib/index.ts';
import { checkClashInvariant, words } from './clash-chunks-check.ts';
import { createGpu, gpuTest } from './device.ts';

const CHUNKS = { clashFallback: 'chunks' } as const;
const settleGpu = async (device: GPUDevice) => {
  await device.queue.onSubmittedWorkDone();
  await new Promise((r) => setTimeout(r, 0));
};

async function records(s: GpuSolver3D): Promise<{ name: string; words: Uint32Array }[]> {
  const out = [{ name: 'body', words: new Uint32Array((await s.readBodies()).buffer) }, { name: 'joint', words: new Uint32Array((await s.readJoints()).buffer) }];
  if (s.particleCount > 0) out.push({ name: 'particle', words: new Uint32Array((await s.readParticles()).buffer) });
  return out;
}

/** The step's contacts as a sorted set: each manifold's ids (bodies, count) and normal with its contacts' words inline. */
async function contactSet(device: GPUDevice, s: GpuSolver3D): Promise<string[]> {
  const counters = await words(device, s.buffers().counters);
  const m = await words(device, s.buffers().manifolds.written), c = await words(device, s.buffers().contacts.written);
  const out: string[] = [];
  for (let k = 0; k < Math.min(counters[C_MANIFOLDS], m.length / MANIFOLD_WORDS); k++) {
    const r = m.subarray(k * MANIFOLD_WORDS, (k + 1) * MANIFOLD_WORDS), n = r[3] & 15;
    out.push([r[0], r[1], r[3], ...r.subarray(4), ...c.subarray(r[2] * CONTACT_WORDS, (r[2] + n) * CONTACT_WORDS)].join(','));
  }
  return out.sort();
}

/** `on` against `off`, word for word; the first differing record (buffer, body and word) in the message. */
async function assertSame(off: GpuSolver3D, on: GpuSolver3D, what: string): Promise<void> {
  const [a, b] = [await records(off), await records(on)];
  for (let k = 0; k < a.length; k++) {
    assert.equal(b[k].words.length, a[k].words.length, `${what}: ${a[k].name} length`);
    const first = a[k].words.findIndex((x, i) => x !== b[k].words[i]);
    const per = a[k].name === 'joint' ? a[k].words.length / Math.max(1, off.jointCount) : BODY_FLOATS;
    assert.equal(first, -1, `${what}: ${a[k].name} buffer, record ${Math.floor(first / per)} word ${first % per} differs (${a[k].words[first]} off, ${b[k].words[first]} on)`);
  }
}

/** Both step together `steps` times (each `frame` makes a page's frame); compare every `every` steps; the steps with pending bodies. */
async function lockstep(device: GPUDevice, off: GpuSolver3D, on: GpuSolver3D, frames: [() => void, () => void], steps: number, what: string, options: { every?: number; from?: number; check?: boolean; contacts?: boolean; uncoloured?: number[] } = {}): Promise<number[]> {
  const pending: number[] = [];
  const from = options.from ?? 1;
  for (let n = from; n < from + steps; n++) {
    frames[0]();
    frames[1]();
    await settleGpu(device);
    const clashes = (await words(device, on.buffers().counters))[C_CLASHES];
    const last = n === from + steps - 1;
    if (n % (options.every ?? 1) === 0 || last || clashes > 0) await assertSame(off, on, `${what}, step ${n}`);
    if (options.contacts && (n % (options.every ?? 1) === 0 || last)) assert.deepEqual(await contactSet(device, on), await contactSet(device, off), `${what}, step ${n}: contacts`);
    if (options.check !== false) {
      const check = await checkClashInvariant(device, on);
      if (check.uncoloured > 0) options.uncoloured?.push(n);
      if (check.pending > 0) pending.push(n);
      else assert.equal(check.dirtyChunks, 0, `${what}, step ${n}: no pending body, no dirty chunk`);
    }
  }
  return pending;
}

// --- Bound 2 ---------------------------------------------------------------------------------

gpuTest('clashFallback chunks: every pipeline is made on an 8-storage-buffer device without a validation error', async () => {
  const adapter = await createGpu().requestAdapter();
  assert.ok(adapter);
  const device = await adapter.requestDevice({ requiredLimits: { maxStorageBuffersPerShaderStage: 8 } });
  const errors: string[] = [];
  device.onuncapturederror = (e) => errors.push(e.error.message);
  try {
    assert.equal(device.limits.maxStorageBuffersPerShaderStage, 8);
    for (const name of ['Wall smash 2k', 'Hanging sheet 2.5k']) {
      const c = [...BENCH_CASES, ...DEFORMABLE_CASES].find((x) => x.name === name)!;
      const ref = new Solver();
      c.build(ref);
      ref.iterations = c.iterations;
      const particles = ref.bodies.filter((b) => b.particle).length;
      device.pushErrorScope('validation');
      const gpu = new GpuSolver3D(device, ref, { ...(particles ? { maxParticles: particles } : { bodyCapacity: ref.bodies.length + 64 }), ...CHUNKS });
      gpu.step();
      // The four-endpoint (bending), aero and tet topology and primal variants, the chunk fallback applied after them
      if (particles) { gpu.enableAero(); gpu.enableTets(true); gpu.step(); }
      await device.queue.onSubmittedWorkDone();
      const error = await device.popErrorScope();
      assert.equal(error, null, `${name}: ${error?.message}`);
      gpu.destroy();
    }
    const world = await World.create({ device, maxBodies: 64, ...CHUNKS });
    world.addBox({ size: [10, 1, 10], position: [0, -0.5, 0], fixed: true });
    for (let i = 0; i < 8; i++) world.addBox({ size: [0.5, 0.5, 0.5], position: [0, 0.3 + 0.55 * i, 0] });
    for (let i = 0; i < 5; i++) world.step();
    await device.queue.onSubmittedWorkDone();
    world.destroy();
    assert.deepEqual(errors, []);
  } finally {
    device.destroy();
  }
});

// --- Bound 3 ---------------------------------------------------------------------------------

function playground(device: GPUDevice, name: string, solverOptions: GpuSolverOptions = {}) {
  const scene = allScenes3D.find((s) => s.name === name)!;
  assert.ok(scene, name);
  const opts = scene.options ?? {};
  const own = typeof scene.params === 'function' ? scene.params(opts) : scene.params;
  const params = { ...gpuParams3D(), up: REF_UP, ...backendParams3D('gpu'), ...(own ?? {}) };
  const sim = createGpuSim3D(device, scene.name, params, undefined, undefined, undefined, solverOptions);
  return { sim, frame: () => { Object.assign(sim.params, params); sim.step(); } };
}

for (const name of ['Box Pile (4k)', 'Flag in the Wind (1.5k)']) {
  gpuTest(`clashFallback chunks: ${name} steps 600 steps bit-identical to the present fallback`, async (device) => {
    const off = playground(device, name), on = playground(device, name, CHUNKS);
    try {
      const pending = await lockstep(device, off.sim.solver, on.sim.solver, [off.frame, on.frame], 600, name, { every: 50, contacts: true });
      console.log(`${name}: steps with pending bodies ${pending.length ? pending.join(' ') : 'none'}`);
    } finally { off.sim.destroy(); on.sim.destroy(); }
  });
}

gpuTest('clashFallback chunks: the compounds page (250) and the cape crowd step 600 steps bit-identical to the present fallback', async (device) => {
  const compounds = async (extra: Partial<WorldOptions>) => {
    const world = await World.create({ device, ...compoundOptions(compoundLayout(250)), ...extra });
    const pour = buildCompounds(world, 250);
    while (pour.remaining > 0) pour.fill(1000);
    return { world, frame: () => world.step() };
  };
  const cape = async (extra: Partial<WorldOptions>) => {
    const world = await World.create({ device, ...capeOptions(16), ...extra });
    const crowd = buildCrowd(world, 16);
    let time = 0;
    return { world, frame: () => { time += world.dt; crowd.frame(time); world.step(); } };
  };
  for (const [name, make] of [['compounds 250', compounds], ['cape crowd 16', cape]] as const) {
    const off = await make({}), on = await make(CHUNKS);
    try {
      const pending = await lockstep(device, off.world.solver, on.world.solver, [off.frame, on.frame], 600, name, { every: 50, contacts: true });
      console.log(`${name}: steps with pending bodies ${pending.length ? pending.join(' ') : 'none'}`);
    } finally { off.world.destroy(); on.world.destroy(); }
  }
});

// --- Bounds 4 and 8: Brick Ring 28k ----------------------------------------------------------

gpuTest('clashFallback chunks: Brick Ring 28k through step 231, every step bit-identical, the invariant on every pending step', async (device) => {
  const name = 'Brick Ring (28k)';
  const off = playground(device, name), on = playground(device, name, CHUNKS);
  try {
    const pending = await lockstep(device, off.sim.solver, on.sim.solver, [off.frame, on.frame], 231, name);
    console.log(`${name}: steps with pending bodies ${pending.join(' ')}`);
    assert.ok(pending.length > 0, 'some step leaves bodies pending');
  } finally { off.sim.destroy(); on.sim.destroy(); }
});

// --- Bounds 4 and 9: a wake from sleep, with a body added and one removed ----------------------

gpuTest('clashFallback chunks: a wake from sleep (uncoloured woken bodies), an add and a removal, bit-identical', async (device) => {
  const make = async (extra: Partial<WorldOptions>) => {
    const world = await World.create({ device, maxBodies: 512, sleep: true, dispatch: { directPrimal: false }, ...extra });
    world.addBox({ size: [40, 1, 40], position: [0, -0.5, 0], fixed: true });
    const boxes = [];
    for (let i = 0; i < 12; i++) for (let j = 0; j < 12; j++) for (let k = 0; k < 3; k++) boxes.push(world.addBox({ size: [0.5, 0.5, 0.5], position: [(i - 5.5) * 0.52, 0.25 + 0.5 * k, (j - 5.5) * 0.52] })!);
    return { world, boxes };
  };
  const off = await make({}), on = await make(CHUNKS);
  try {
    let asleep = 0;
    for (let n = 1; n <= 1200 && !asleep; n++) {
      off.world.step();
      on.world.step();
      await settleGpu(device);
      if (n % 10 === 0) {
        const [a, b] = [await off.world.readSleep(), await on.world.readSleep()];
        assert.deepEqual(b, a, `sleep counts at step ${n}`);
        if (a.awake === 0) asleep = n;
      }
    }
    assert.ok(asleep > 0, 'the pile falls asleep');
    await assertSame(off.world.solver, on.world.solver, `asleep at step ${asleep}`);
    // Wake the middle of the pile, add a box falling on it and remove one at its edge. The cap drops to 2 and the
    // rounds to 1 first (as a shrink while asleep would; the adaptation grows them back): a woken body's kept colour at
    // or over the cap counts as none, so the woken bodies are coloured afresh, those the one round leaves stay pending
    // with no colour, and those that find no free colour under the cap stay pending in its last colour
    for (const w of [off, on]) {
      w.world.solver.colorCap = 2;
      w.world.solver.colorRounds = 1;
      for (let k = 60; k < 80; k++) w.boxes[k].applyImpulse([0, 0.4, 0.2]);
      w.world.addBox({ size: [0.5, 0.5, 0.5], position: [0, 3, 0] });
      w.boxes[0].remove();
    }
    const uncoloured: number[] = [];
    const pending = await lockstep(device, off.world.solver, on.world.solver, [() => off.world.step(), () => on.world.step()], 60, 'after the wake', { from: asleep + 1, uncoloured });
    console.log(`wake: asleep at step ${asleep}; steps with pending bodies after the wake ${pending.join(' ')}; with uncoloured ones ${uncoloured.join(' ')}`);
    assert.ok(uncoloured.length > 0, 'the wake leaves bodies pending with no colour');
  } finally { off.world.destroy(); on.world.destroy(); }
});

// --- Bounds 8 and 9: the dense landing, saved and restored across the option --------------------

const random = (seed: number) => {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
};
const axisAngle = (axis: number[], a: number): Quat => {
  const l = Math.hypot(axis[0], axis[1], axis[2]) || 1, s = Math.sin(a / 2) / l;
  return [axis[0] * s, axis[1] * s, axis[2] * s, Math.cos(a / 2)];
};

/** scripts/colour-clash.ts' pour: a resting block of 1,024 boxes and 2,304 boxes falling onto it together. */
async function pour(device: GPUDevice, extra: Partial<WorldOptions>): Promise<World> {
  const world = await World.create({ device, maxBodies: 1024 + 2304 + 1, storage: { growth: 'adaptive', perBody: { pairs: 8, manifolds: 6, contacts: 24 } }, ...extra });
  world.addBox({ size: [30, 1, 30], position: [0, -0.5, 0], fixed: true, friction: 0.5 });
  for (let k = 0; k < 4; k++) for (let j = 0; j < 16; j++) for (let i = 0; i < 16; i++) {
    world.addBox({ size: [0.3, 0.3, 0.3], position: [(i - 7.5) * 0.302, 0.151 + k * 0.301, (j - 7.5) * 0.302], friction: 0.5 });
  }
  const rand = random(3766);
  for (let l = 0; l < 16; l++) for (let j = 0; j < 12; j++) for (let i = 0; i < 12; i++) {
    const s = () => 0.25 * (0.9 + 0.2 * rand());
    const turn = axisAngle([rand() - 0.5, rand() - 0.5, rand() - 0.5], 0.3 * rand());
    world.addBox({ size: [s(), s(), s()], position: [(i - 5.5) * 0.4, 7.4 + l * 0.4, (j - 5.5) * 0.4], rotation: turn, friction: 0.5 });
  }
  return world;
}

gpuTest('clashFallback chunks: the dense landing, its pending steps checked, saved and restored across the option', async (device) => {
  const off = await pour(device, {}), on = await pour(device, CHUNKS);
  const frames: [() => void, () => void] = [() => off.step(), () => on.step()];
  try {
    await lockstep(device, off.solver, on.solver, frames, 60, 'dense landing', { every: 10 });
    const [savedOff, savedOn] = [await off.save(), await on.save()];
    // The same snapshot either way: every section, the colours' too (the bitmap is left out)
    assert.deepEqual(Object.keys(savedOn.sections), Object.keys(savedOff.sections));
    for (const k of Object.keys(savedOff.sections)) {
      assert.equal(savedOn.sections[k].byteLength, savedOff.sections[k].byteLength, `section ${k} length`);
      // The state sections word for word (the grid, pairs, contacts, manifolds and adjacency hold records in the
      // order the broad and narrow phases' atomics write them, which differs from run to run without the option too)
      if (['bodies', 'filters', 'bodyAux', 'refs', 'statics', 'joints', 'jointInfo', 'colors', 'counters'].includes(k)) assert.deepEqual(savedOn.sections[k], savedOff.sections[k], `section ${k}`);
    }
    const first = await lockstep(device, off.solver, on.solver, frames, 30, 'dense landing', { from: 61 });
    console.log(`dense landing: steps with pending bodies (61-90) ${first.join(' ')}`);
    assert.ok(first.length > 0, 'the landing leaves bodies pending');
    // Cross restore: on's snapshot into the World without the option, off's into the one with it
    await off.restore(savedOn);
    await on.restore(savedOff);
    const again = await lockstep(device, off.solver, on.solver, frames, 30, 'dense landing after restore', { from: 61 });
    console.log(`dense landing after the cross restore: steps with pending bodies (61-90) ${again.join(' ')}`);
    assert.ok(again.length > 0, 'pending steps after the restore');
  } finally { off.destroy(); on.destroy(); }
});

gpuTest('clashFallback chunks: World.create refuses it with the direct primal (a World with sleep by default)', async (device) => {
  await assert.rejects(World.create({ device, maxBodies: 8, sleep: true, ...CHUNKS }), /clashFallback 'chunks' is not yet built for the direct primal/);
  await assert.rejects(World.create({ device, maxBodies: 8, dispatch: { directPrimal: true }, ...CHUNKS }), /not yet built for the direct primal/);
  await assert.rejects(World.create({ device, maxBodies: 8, clashFallback: 'tail' as never }), /clashFallback must be 'chunks' or absent/);
});
