// Opt-in tet strain-rate damping on the GPU (STE-3658 roadmap item 2, ../src/avbd3d/gpu/wgsl-tet.ts; the CPU reference
// is TetElement.damping, stamp D) on a recording fake device (the pattern of tests/particle-margin-variant.test.ts;
// no GPU, no shader compilation). GPU behaviour is in tests-gpu/tet-damping.gpu.test.ts.
//
// Bounds (S), stated before the first run (2026-12-05, the approved design note and the lead's additions):
//   - every module a World or reference-built solver without damped tets makes is the text it was on main: the
//     sequences' hashes below were recorded on main at 9b440a5 before the change (as particle-margin-variant's pin);
//     tests/particle-margin-variant.test.ts' pin 123bfc116e57465d stays as it is (that test is unchanged);
//   - the distance and bending damping variant (wgsl-damping.ts) beside undamped tets is the text it was (in the
//     pinned sequence: a World with damped distance and bending elements on a tet body);
//   - with damped tets, every particle primal module holds the damping rows once (and the precision rewrite of
//     tetStep), and is its undamped text with lines inserted, the same lines in every one; every other module is the
//     text the same World makes without damping;
//   - a World with undamped tets compiles no damped module; adding the first damped tet later compiles the damped
//     particle primal from that step (the state is the GPU test's);
//   - refusals: TetOptions.damping (World.addTets) and appendTets' spec damping, one validation function
//     (checkRayleighDamping), one test for each entry point; seedFrom refuses damped tets a solver lacks.

import { beforeProjection } from './helpers/contact-text.ts';
import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { test } from 'node:test';
import { GpuSolver3D } from '../src/avbd3d/gpu/solver.ts';
import { Particle } from '../src/avbd3d/ref/body.ts';
import { Solver } from '../src/avbd3d/ref/solver.ts';
import { latticeTets, snhParameters, TetElement } from '../src/avbd3d/ref/tet.ts';
import { World } from '../src/lib/world.ts';
import { INDIRECT } from './helpers/dispatch.ts';

type Any = any; // eslint-disable-line @typescript-eslint/no-explicit-any

const g = globalThis as Any;
g.GPUBufferUsage ??= { MAP_READ: 1, MAP_WRITE: 2, COPY_SRC: 4, COPY_DST: 8, INDEX: 16, VERTEX: 32, UNIFORM: 64, STORAGE: 128, INDIRECT: 256, QUERY_RESOLVE: 512 };
g.GPUShaderStage ??= { VERTEX: 1, FRAGMENT: 2, COMPUTE: 4 };
g.GPUMapMode ??= { READ: 1, WRITE: 2 };

const LIMITS = { maxBufferSize: 2 ** 30, maxStorageBufferBindingSize: 2 ** 30, maxComputeWorkgroupsPerDimension: 65535, minUniformBufferOffsetAlignment: 256, maxUniformBufferBindingSize: 65536 };

/** The fake device of tests/particle-margin-variant.test.ts, recording every module's code. */
function fakeDevice(storage = 9) {
  const modules: string[] = [];
  const device: Any = {
    limits: { maxStorageBuffersPerShaderStage: storage, ...LIMITS },
    features: new Set<string>(),
    lost: new Promise(() => undefined),
    queue: { writeBuffer() {}, submit() {}, onSubmittedWorkDone: () => Promise.resolve() },
    createBuffer(desc: GPUBufferDescriptor) {
      return { label: desc.label ?? '', size: desc.size, usage: desc.usage, destroy() {}, getMappedRange: () => new ArrayBuffer(desc.size), unmap() {}, mapAsync: () => new Promise(() => undefined) };
    },
    createBindGroupLayout(desc: GPUBindGroupLayoutDescriptor) { return { label: desc.label, entries: [...desc.entries] }; },
    createPipelineLayout(desc: GPUPipelineLayoutDescriptor) { return { bindGroupLayouts: [...desc.bindGroupLayouts] }; },
    createShaderModule(desc: GPUShaderModuleDescriptor) { modules.push(desc.code); return { code: desc.code }; },
    createComputePipeline(desc: Any) { return { label: desc.label, layout: desc.layout, module: desc.compute.module, entryPoint: desc.compute.entryPoint }; },
    createBindGroup(desc: Any) { return { label: desc.label, layout: desc.layout, entries: desc.entries }; },
    createQuerySet() { return { destroy() {} }; },
    createCommandEncoder() {
      return {
        clearBuffer() {}, copyBufferToBuffer() {}, resolveQuerySet() {}, finish: () => ({}),
        beginComputePass() {
          return { setPipeline() {}, setBindGroup() {}, dispatchWorkgroups() {}, dispatchWorkgroupsIndirect() {}, end() {} };
        },
      };
    },
    pushErrorScope() {},
    popErrorScope: () => Promise.resolve(null),
  };
  return { device: device as GPUDevice, modules };
}

const sha = (modules: string[]) => {
  const h = createHash('sha256');
  for (const m of modules) h.update(beforeProjection(m)).update('\0');
  return h.digest('hex').slice(0, 16);
};
const count = (code: string, part: string) => code.split(part).length - 1;
const LATTICE = latticeTets(1, 1, 1, 0.1);
const TET = { youngs: 1e5, poisson: 0.3 };
const ROWS = 'let beta = k.restStart.z;';
const JACOBI = 'fn tetSmallestEigenvalue(';
const PRECISE_STEP = '  return opaque3(bodies[t].pos.xyz - bodies[t].initialPos.xyz) + loMoved(t);\n';

/** A cube of one cell (8 particles, 5 or 6 tets) with its lattice corner at `at`. */
function addCube(world: World, at: [number, number, number]) {
  const set = world.addParticles({ positions: Float64Array.from(LATTICE.positions, (v, i) => v + at[i % 3]), radius: 0.02 })!;
  assert.ok(set);
  return set;
}

/**
 * The World scenes, each on its own device: `tets` a tet body, a step, a colliding second body, a step; `rayleigh`
 * a tet body with damped distance and bending elements on its particles. `damping`: β on the tets (s), and `late`
 * puts it on the second body only (the first added undamped and stepped).
 */
async function worldModules(scene: 'tets' | 'rayleigh', damping = 0, late = false) {
  const f = fakeDevice();
  // clashFallback: 'serial': this pins the pre-2026-12-06 default (lead's ruling, 2026-12-06, STE-3768); INDIRECT the
  // pre-2026-12-11 dispatch encoding (STE-3690: the direct variants would add modules)
  const world = await World.create({ clashFallback: 'serial', device: f.device, maxBodies: 8, maxParticles: 64, ...INDIRECT });
  world.addBox({ size: [10, 1, 10], position: [0, -0.5, 0], fixed: true });
  const a = addCube(world, [0, 0.5, 0]);
  world.addTets(a, LATTICE.tets, { ...TET, ...(damping > 0 && !late ? { damping } : {}) });
  world.step();
  const before = f.modules.length;
  if (scene === 'tets') {
    const b = addCube(world, [0.5, 0.5, 0]);
    world.addTets(b, LATTICE.tets, { ...TET, collide: true, ...(damping > 0 ? { damping } : {}) });
  } else {
    world.addDistanceConstraints(a, [[0, 7], [1, 6]], { stiffness: 1e3, damping: 0.01 });
    world.addBending(a, [[0, 1, 2, 3]], { stiffness: 1e-3, damping: 0.01 });
  }
  world.step();
  world.destroy();
  return { modules: f.modules, before };
}

/** A reference with one cube of tets (β on each), and a solver made from it on a fake device, stepped once. */
function referenceModules(damping = 0) {
  const f = fakeDevice();
  const ref = new Solver();
  const particles = Array.from({ length: LATTICE.positions.length / 3 }, (_, i) => new Particle(ref, 0.1, 0.02, LATTICE.positions.subarray(3 * i, 3 * i + 3)));
  const material = snhParameters(TET.youngs, TET.poisson);
  for (let t = 0; t < LATTICE.tets.length; t += 4) {
    const e = new TetElement(ref, particles[LATTICE.tets[t]], particles[LATTICE.tets[t + 1]], particles[LATTICE.tets[t + 2]], particles[LATTICE.tets[t + 3]], material);
    e.damping = damping;
  }
  // clashFallback: 'serial': this pins the pre-2026-12-06 default (lead's ruling, 2026-12-06, STE-3768)
  const gpu = new GpuSolver3D(f.device, ref, { clashFallback: 'serial', spatialSort: false });
  gpu.step();
  return { modules: f.modules, gpu, ref };
}

/** Whether `inner`'s lines are a subsequence of `outer`'s (outer is inner with lines inserted), and the inserted lines. */
function inserted(inner: string, outer: string): string[] | null {
  const a = inner.split('\n');
  const extra: string[] = [];
  let i = 0;
  for (const line of outer.split('\n')) {
    if (i < a.length && line === a[i]) i++;
    else extra.push(line);
  }
  return i === a.length ? extra : null;
}

// Recorded on main at 9b440a5 (2026-12-05), before the change: each scene's module sequence, sha256 of the texts.
const MAIN = { tets: 'cf576af82860f2f7', rayleigh: '9da34d93032b140c', reference: '28d9bca686a3eec8' }; // until 2026-12-30 (STE-3003, scan pipelines once per device): 216b1fb1861fdadf and 566e37a06113fa06 and 3f6fee2e10065bf1 // until 2026-12-08 (STE-3773, moving support default): tets 701f53eb6bf30814, rayleigh fba3cb555f834be4 (reference, a GpuSolver3D, unchanged) // until 2026-12-08 (STE-3768, pending colour search): 52844fa7c7619e49 (of 52844fa7c7619e492230f64c55005ece24687457b458e0ff7140a0d76eede35e), 8ba7c149ab4b6424 (of 8ba7c149ab4b6424b5c7629f960c1163360d412e333b39f8bbba0269aff8a2fa), b7740e55956072b0 (of b7740e55956072b0c5938b15f5caa96938b3cceb3c50f1be97fe3504eef8e1d6) // until 2026-12-06 (STE-3768, adjacency sort): f526f99edeeb965c (of f526f99edeeb965ccc9fd7235de1d3e7ffa3e45cc79885bd430179f8bea89602), ed60fa5fced4bc0c (of ed60fa5fced4bc0cba8963bc26056f13c265c7b9896c3dee47498426207128d3), a8f7459a3932ae15 (of a8f7459a3932ae15b78b8df5df20588f454803320b94450ca831dbaee833f64b)

test('(S) without damped tets every module is the text it was on main (pinned)', async () => {
  const tets = await worldModules('tets');
  const rayleigh = await worldModules('rayleigh');
  const reference = referenceModules();
  console.log(`tet damping (S) pins: tets ${sha(tets.modules)} (${tets.modules.length} modules), rayleigh ${sha(rayleigh.modules)} (${rayleigh.modules.length}), reference ${sha(reference.modules)} (${reference.modules.length})`);
  assert.equal(sha(tets.modules), MAIN.tets);
  assert.equal(sha(rayleigh.modules), MAIN.rayleigh);
  assert.equal(sha(reference.modules), MAIN.reference);
  for (const m of [...tets.modules, ...rayleigh.modules, ...reference.modules]) assert.ok(!m.includes(ROWS) && !m.includes(JACOBI), 'no damped tet rows');
  assert.ok(tets.modules.some((m) => m.includes('fn addTetRows(')), 'the scene compiles the tet rows');
  assert.ok(rayleigh.modules.some((m) => m.includes('fn dampStep(')), 'the scene compiles the distance and bending damping rows');
});

test('(S) damped tets: the particle primal holds the rows, inserted; every other module the same', async () => {
  const runs = [
    [await worldModules('tets'), await worldModules('tets', 0.002)],
    [referenceModules(), referenceModules(0.002)],
  ] as const;
  let added: string | null = null;
  let damped = 0;
  for (const [plain, withRows] of runs) {
    assert.equal(withRows.modules.length, plain.modules.length, 'the same modules, in the same order');
    plain.modules.forEach((p, k) => {
      const d = withRows.modules[k];
      if (!p.includes('fn addTetRows(')) {
        assert.equal(d, p, `module ${k} unchanged`);
        return;
      }
      damped++;
      assert.equal(count(d, ROWS), 1);
      assert.equal(count(d, JACOBI), 1);
      assert.equal(count(d, PRECISE_STEP), 1, "tetStep's precision rewrite (positionPrecision is on with tets)");
      const extra = inserted(p, d);
      assert.ok(extra, `module ${k}: the undamped text with lines inserted`);
      const joined = extra.join('\n');
      added ??= joined;
      assert.equal(joined, added, 'the same lines in every damped module');
    });
  }
  assert.ok(damped >= 2, `damped particle modules: ${damped}`);
  console.log(`tet damping (S): ${damped} particle primal modules with the rows, ${added!.split('\n').length} lines inserted in each`);
});

test('(S) a World with undamped tets compiles no damped module; the first damped tet later compiles it', async () => {
  const late = await worldModules('tets', 0.002, true);
  const early = late.modules.slice(0, late.before);
  assert.ok(early.every((m) => !m.includes(ROWS)), 'nothing damped before the first damped tet');
  const after = late.modules.slice(late.before);
  assert.ok(after.some((m) => m.includes(ROWS) && m.includes('fn addTetRows(')), 'the damped particle primal after it');
  // The undamped part is main's text: the same as the undamped scene's first modules
  const plain = await worldModules('tets');
  assert.deepEqual(early, plain.modules.slice(0, plain.before));
});

test('(S) refusals: World.addTets damping', async () => {
  const f = fakeDevice();
  const world = await World.create({ device: f.device, maxBodies: 4, maxParticles: 64 });
  const set = addCube(world, [0, 1, 0]);
  for (const bad of [-1, -1e-9, NaN, Infinity, 1e39, '0.01']) {
    assert.throws(() => world.addTets(set, LATTICE.tets, { ...TET, damping: bad as number }), /addTets: damping is a finite time of at least 0 s \(0: none\), not /, String(bad));
  }
  assert.equal(world.solver.tetDampingCode, false, 'a refusal compiles nothing');
  assert.equal(world.addTets(set, LATTICE.tets, { ...TET, damping: 0 }).damping, 0);
  assert.equal(world.solver.tetDampingCode, false, 'β = 0 compiles nothing');
  assert.equal(world.addTets(set, LATTICE.tets, { ...TET, damping: 0.002 }).damping, 0.002);
  assert.equal(world.solver.tetDampingCode, true);
  world.destroy();
});

test('(S) refusals: GpuSolver3D.appendTets damping, and seedFrom without the variant', () => {
  const plain = referenceModules();
  const gpu = plain.gpu;
  const slots = Array.from({ length: 4 }, (_, i) => gpu.particleBase + i);
  const spec = { x: slots, inverse: [10, 0, 0, 0, 10, 0, 0, 0, 10], edges: [0.1, 0, 0, 0, 0.1, 0, 0, 0, 0.1], volume: 1e-3 / 6, mu: 1e4, lambda: 1e4 };
  for (const bad of [-1, NaN, Infinity, 1e39]) {
    assert.throws(() => gpu.appendTets([{ ...spec, damping: bad }]), /appendTets: spec 0: damping is a finite time of at least 0 s \(0: none\), not /, String(bad));
  }
  assert.equal(gpu.tetDampingCode, false);
  const { ref } = referenceModules(0.002);
  assert.throws(() => gpu.seedFrom(ref), /seedFrom: the reference has damped tets this solver was not made with/);
  assert.equal(referenceModules(0.002).gpu.tetDampingCode, true, 'from a damped reference');
});
