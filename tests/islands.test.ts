// Island labels' host side (docs/SLEEPING_AND_DISPATCH_DESIGN.md §4.2 and §7 S1, STE-3332), on a
// recording fake device (the pattern of tests/particle-collision.test.ts; no GPU, no shader
// compilation):
//   - a solver made without `islands` (or with `islands: false`) makes, writes, compiles, binds and
//     dispatches exactly what origin/main (a1a6557) did: SHA-256 fingerprints of the whole recorded
//     log of two scenarios, taken there;
//   - with `islands: true`, the same log plus the island passes' own buffer, module, layout,
//     pipelines, bind groups and dispatches, and nothing else changed or moved; no layout of the
//     solver's past eight storage buffers;
//   - the CPU union-find (src/avbd3d/ref/islands.ts) on small graphs, and what `islands` refuses.
// GPU behaviour is in tests-gpu/islands.gpu.test.ts.

import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { test } from 'node:test';
import { GpuSolver3D, type GpuSolverOptions } from '../src/avbd3d/gpu/solver.ts';
import { Particle, Rigid } from '../src/avbd3d/ref/body.ts';
import { DistanceConstraint, Joint, Spring } from '../src/avbd3d/ref/forces.ts';
import { Solver } from '../src/avbd3d/ref/solver.ts';
import { sphere } from '../src/avbd3d/shapes.ts';
import { ISLAND_NONE } from '../src/avbd3d/gpu/islands.ts';
import { resolveFixedStorage } from '../src/avbd3d/gpu/storage-budget.ts';
import { islandLabels, NO_ISLAND } from '../src/avbd3d/ref/islands.ts';

type Any = any; // eslint-disable-line @typescript-eslint/no-explicit-any

const g = globalThis as Any;
g.GPUBufferUsage ??= { MAP_READ: 1, MAP_WRITE: 2, COPY_SRC: 4, COPY_DST: 8, INDEX: 16, VERTEX: 32, UNIFORM: 64, STORAGE: 128, INDIRECT: 256, QUERY_RESOLVE: 512 };
g.GPUShaderStage ??= { VERTEX: 1, FRAGMENT: 2, COMPUTE: 4 };
g.GPUMapMode ??= { READ: 1, WRITE: 2 };

const LIMITS = { maxBufferSize: 2 ** 30, maxStorageBufferBindingSize: 2 ** 30, maxComputeWorkgroupsPerDimension: 65535, minUniformBufferOffsetAlignment: 256, maxUniformBufferBindingSize: 65536 };
const sha = (text: string): string => createHash('sha256').update(text).digest('hex');

/** Logs every buffer, write (with its bytes), module, layout, pipeline, bind group (its layout and buffers), clear and dispatch. */
function fakeDevice(storage = 8) {
  const log: string[] = [];
  const layouts: { label: string; entries: GPUBindGroupLayoutEntry[] }[] = [];
  const bytes = (data: Any, dOff = 0, size?: number) => {
    const unit = ArrayBuffer.isView(data) ? (data as Any).BYTES_PER_ELEMENT ?? 1 : 1;
    const u = ArrayBuffer.isView(data) ? new Uint8Array(data.buffer, data.byteOffset, data.byteLength) : new Uint8Array(data);
    return u.slice(dOff * unit, size === undefined ? undefined : (dOff + size) * unit);
  };
  const pass = {
    setPipeline: (p: Any) => log.push(`pipe ${p.entryPoint}`),
    setBindGroup: (i: number, group: Any) => log.push(`group ${i} ${group.label}`),
    dispatchWorkgroups: (x: number) => log.push(`d ${x}`),
    dispatchWorkgroupsIndirect: (_b: unknown, o: number) => log.push(`i ${o}`),
    writeTimestamp() {},
    end() {},
  };
  const device: Any = {
    limits: { maxStorageBuffersPerShaderStage: storage, ...LIMITS },
    features: new Set<string>(),
    lost: new Promise(() => undefined),
    queue: {
      writeBuffer(b: Any, off: number, data: Any, dOff?: number, size?: number) {
        log.push(`w ${b.label} @${off} ${[...bytes(data, dOff, size)].join(',')}`);
      },
      submit() {},
      onSubmittedWorkDone: () => Promise.resolve(),
    },
    createBuffer(d: GPUBufferDescriptor) {
      log.push(`buf ${d.label} ${d.size} ${d.usage}`);
      return { label: d.label ?? '', size: d.size, usage: d.usage, destroy() {}, getMappedRange: () => new ArrayBuffer(d.size), unmap() {}, mapAsync: () => new Promise(() => undefined) };
    },
    createBindGroupLayout: (d: Any) => {
      log.push(`layout ${d.label} ${JSON.stringify(d.entries)}`);
      const l = { label: d.label ?? '', entries: [...d.entries] };
      layouts.push(l);
      return l;
    },
    createPipelineLayout: (d: Any) => ({ bindGroupLayouts: [...d.bindGroupLayouts] }),
    createShaderModule: (d: Any) => (log.push(`module ${d.code}`), { code: d.code }),
    createComputePipeline: (d: Any) => {
      log.push(`pipeline ${d.label} ${d.compute.entryPoint}`);
      return { label: d.label, entryPoint: d.compute.entryPoint, module: d.compute.module, getBindGroupLayout: () => ({ label: 'auto' }) };
    },
    createBindGroup: (d: Any) => {
      const label = d.layout?.label ?? '';
      log.push(`bind ${label} ${d.entries.map((e: Any) => e.resource?.buffer?.label ?? '?').join(',')}`);
      return { label };
    },
    createQuerySet: () => ({ destroy() {} }),
    createCommandEncoder: () => ({
      clearBuffer: (b: Any, o?: number, s?: number) => log.push(`clear ${b.label} ${o} ${s}`),
      copyBufferToBuffer() {},
      resolveQuerySet() {},
      finish: () => ({}),
      beginComputePass: (d: Any) => (log.push(`begin ${d?.label}`), pass),
    }),
    pushErrorScope() {},
    popErrorScope: () => Promise.resolve(null),
  };
  return { device: device as GPUDevice, log, layouts };
}

/** Rigid bodies: a ground, three boxes, a sphere, a joint, a spring and a world joint. */
function rigidScene(): Solver {
  const ref = new Solver();
  new Rigid(ref, [10, 10, 1], 0, 0.5, [0, 0, -0.5]);
  const bs = [0, 1, 2].map((i) => new Rigid(ref, [0.5, 0.5, 0.5], 1, 0.5, [i * 0.6, 0, 0.3]));
  sphere(ref, 0.2, 1, 0.5, [0, 1, 0.2]);
  new Joint(ref, bs[0], bs[1], [0.3, 0, 0], [-0.3, 0, 0]);
  new Spring(ref, bs[1], bs[2], [0, 0, 0], [0, 0, 0], 100);
  new Joint(ref, null, bs[2], [1.2, 0, 1], [0, 0, 0], Infinity, 0);
  return ref;
}

/** The rigid scene with three particles, one on a distance element to a box, two on one between them. */
function particleScene(): Solver {
  const ref = rigidScene();
  const p = [0, 1, 2].map((i) => new Particle(ref, 1, 0.05, [i * 0.3, -1, 0.2]));
  new DistanceConstraint(ref, ref.bodies[1], p[0], [0, 0, 0], [0, 0, 0], null);
  new DistanceConstraint(ref, p[1], p[2], [0, 0, 0], [0, 0, 0], 1000);
  return ref;
}

/** Each scenario's whole recorded log, with `extra` solver options. */
const scenarios: Record<string, (extra: GpuSolverOptions) => string[]> = {
  // Steps through the dense colours, a body and a joint added, a disabled body, manifold reuse and fixed colours
  rigid: (extra) => {
    const f = fakeDevice(8);
    // clashFallback: 'serial': this pins the pre-2026-12-06 default (lead's ruling, 2026-12-06, STE-3768)
    const gpu = new GpuSolver3D(f.device, rigidScene(), { clashFallback: 'serial', spatialSort: false, ...extra });
    gpu.step();
    gpu.addBody(new Rigid(new Solver(), [0.5, 0.5, 0.5], 1, 0.5, [0, 0, 2]));
    gpu.appendJoint(4, 5, [0, 0, 0.3], [0, 0, -0.3], Infinity, Infinity);
    gpu.step();
    gpu.setLifecycle(2, 2);
    gpu.step({ reuseManifolds: true });
    gpu.fixedColors = gpu.sequentialColors();
    gpu.step();
    return f.log;
  },
  // A particle region with distance elements, at 9 storage buffers (the hull narrowphase)
  particles: (extra) => {
    const f = fakeDevice(9);
    // clashFallback: 'serial': this pins the pre-2026-12-06 default (lead's ruling, 2026-12-06, STE-3768)
    const gpu = new GpuSolver3D(f.device, particleScene(), { clashFallback: 'serial', spatialSort: false, hulls: true, ...extra });
    gpu.step();
    gpu.step();
    return f.log;
  },
};

/** SHA-256 of each scenario's log joined by newlines, and its length, taken on origin/main at a1a6557. */
const MAIN_FINGERPRINTS: Record<string, [string, number]> = {
  rigid: ['5b131396504a32aa5f3ce8875e15750ca083cc4957e8bed6f34d7eba0b48d5e9', 1386], // until 2026-12-30 (STE-3003, scan pipelines once per device): 355dce059b53740eb03c66985040ffee8e0abd2e5bedc5335317523593da465f, 1406 // until 2026-12-08 (STE-3768, pending colour search): 5f6fc26a7b786151cae6dce9b14c69a3eba1c504a9d7a291f8c2c5e24819fa40 // until 2026-12-06 (STE-3768, adjacency sort): 9a505c13a0ab64eb161bcb33b56672ec1f662796772b23dc70211a12253d693c
  particles: ['bb077d558f9ae326770c1382b97d98218731b3901e5e063c4efc6d6b5e78d8de', 1295], // until 2026-12-30 (STE-3003, scan pipelines once per device): 4fe46b0eeda58aa97b71041741cd1a0bdfaa36e52e721d8917a17a3fd2ca2466, 1307 // until 2026-12-08 (STE-3768, pending colour search): 014caf02c797d3ca95caa3f414a469a64023127ab930c8bc5ce9833b5724f6d5 // until 2026-12-06 (STE-3768, adjacency sort): 31a234b8b6b00e05a4bfeefc3f32dce8fc6b46cd8f6a185f8f979e189b65b020
};

/**
 * 2026-12-04, lead-authorised: update guard and hull vertex contacts on by default, STE-3702. MAIN_FINGERPRINTS are
 * now those of the update guard's and hull vertex contacts' opt-outs (OPT_OUT, asserted to reproduce them exactly);
 * these are the default solver's, whose solve and particle modules hold the guard's lines.
 */
const OPT_OUT: GpuSolverOptions = { stability: { updateGuard: false }, hullVertexContacts: false };
const DEFAULT_FINGERPRINTS: Record<string, [string, number]> = {
  rigid: ['4a9ee914ca9b615f677fee74ee6de458572428cd697f2402a0227163c40f774f', 1386], // until 2026-12-30 (STE-3003, scan pipelines once per device): e531c505ea10c0e8b3a557aa2c8ec0d0cd79a37a1790ac468efa2ed1390ba0c8, 1406 // until 2026-12-08 (STE-3768, pending colour search): d940aba935d658a1d9ace1ac2de23737db424183a83f30fa7ab979e5de328040 // until 2026-12-06 (STE-3768, adjacency sort): 6291f680a626dbad9555f4cf9d052f33b150fc1ea5a489b87cd9dfb99151e565
  particles: ['fd7dccf0d079bfc187f332503961135f3bc361cc4cbd213838fc38c4df066196', 1295], // until 2026-12-30 (STE-3003, scan pipelines once per device): c42ee848f4f9048063f63503f5fadf51d0d9e1f6a576804fd355c706532298a7, 1307 // until 2026-12-08 (STE-3768, pending colour search): c1e19502f4517a7d9730ceb2f6fc14df4a8ce17d2b9b23762da4afa2f06f33af // until 2026-12-06 (STE-3768, adjacency sort): 53d97e0a82decc33e3a0c36e7a9146f613f0997702f00452ccbde761957473cc
};

test('a solver without islands makes, writes, compiles, binds and dispatches what origin/main did', () => {
  for (const [name, run] of Object.entries(scenarios)) {
    for (const extra of [{}, { islands: false }] as GpuSolverOptions[]) {
      const log = run({ ...extra, ...OPT_OUT });
      assert.deepEqual(run({ ...extra, ...OPT_OUT }), log, `${name}: deterministic`);
      assert.deepEqual([sha(log.join('\n')), log.length], MAIN_FINGERPRINTS[name], `${name} ${JSON.stringify(extra)}`);
      const plain = run(extra);
      assert.deepEqual(run(extra), plain, `${name}, default: deterministic`);
      assert.deepEqual([sha(plain.join('\n')), plain.length], DEFAULT_FINGERPRINTS[name], `${name} ${JSON.stringify(extra)}, default`);
    }
  }
});

/** Whether a log line is the island stage's own (its buffer, layout, module, pipelines, bind groups). */
const islandSetup = (l: string): boolean =>
  l.startsWith('buf island labels ') || l.startsWith('layout islands 3d ') || l.startsWith('bind islands 3d ') || /^pipeline island(Init|Hook|Flatten) /.test(l) || (l.startsWith('module ') && l.includes('fn islandHook('));

/** The log without the island stage's lines: its setup, and each island dispatch (pipeline, group, dispatch). */
function withoutIslands(log: string[]): { rest: string[]; dispatches: string[] } {
  const rest: string[] = [];
  const dispatches: string[] = [];
  for (let i = 0; i < log.length; i++) {
    if (islandSetup(log[i])) continue;
    if (/^pipe island/.test(log[i])) {
      assert.equal(log[i + 1], 'group 0 islands 3d', 'the island passes bind their own group');
      dispatches.push(`${log[i].slice(5)} ${log[i + 2]}`);
      i += 2;
      continue;
    }
    rest.push(log[i]);
  }
  return { rest, dispatches };
}

test('with islands, the same log plus the island stage, encoded last in each step', () => {
  for (const [name, run] of Object.entries(scenarios)) {
    const plain = run({});
    const log = run({ islands: true });
    const { rest, dispatches } = withoutIslands(log);
    assert.deepEqual(rest, plain, `${name}: nothing else made, written, bound or dispatched differently`);
    const steps = plain.filter((l) => l.startsWith('begin ')).length;
    // Three per step: init and flatten over the block slots, the hook over the constraint arguments
    assert.equal(dispatches.length, 3 * steps, name);
    for (let s = 0; s < steps; s++) {
      assert.match(dispatches[3 * s], /^islandInit d \d+$/);
      assert.equal(dispatches[3 * s + 1], 'islandHook i 36', 'IA_CONSTRAINTS (word 9)');
      assert.match(dispatches[3 * s + 2], /^islandFlatten d \d+$/);
    }
    // Each step's island dispatches come right after its last solve dispatch (updateVelocities)
    const at = log.flatMap((l, i) => (l === 'pipe islandInit' ? [i] : []));
    for (const i of at) assert.equal(log.slice(0, i).filter((l) => l.startsWith('pipe ')).at(-1), 'pipe updateVelocities', name);
    assert.equal(log.filter((l) => l.startsWith('module ') && l.includes('fn islandHook(')).length, 1, 'one island module');
    assert.ok(!plain.some(islandSetup) && !plain.some((l) => l.includes('island')), `${name}: no island text without the option`);
  }
});

test('the island layout is its own, within eight storage buffers; no solver layout changes', () => {
  const plain = fakeDevice(8);
  new GpuSolver3D(plain.device, rigidScene(), { spatialSort: false }).destroy();
  const on = fakeDevice(8);
  new GpuSolver3D(on.device, rigidScene(), { spatialSort: false, islands: true }).destroy();
  const own = on.layouts.filter((l) => l.label === 'islands 3d');
  assert.equal(own.length, 1);
  assert.ok(own[0].entries.filter((e) => e.buffer?.type !== 'uniform').length <= 8);
  assert.deepEqual(on.layouts.filter((l) => l.label !== 'islands 3d'), plain.layouts);
});

test('islands: refused with fixed storage and when not a boolean', () => {
  const plan = resolveFixedStorage({ maxBodies: 64 }, { growth: 'fixed', pairs: 4096, contacts: 8192, manifolds: 4096, joints: 256, hullVec4s: 4096 }, LIMITS);
  assert.throws(() => new GpuSolver3D(fakeDevice(8).device, rigidScene(), { fixed: plan, islands: true }), /fixed storage budgets no island labels/);
  // Without islands the same plan builds (the refusal is the option's, not the plan's)
  new GpuSolver3D(fakeDevice(8).device, rigidScene(), { fixed: plan }).destroy();
  assert.throws(() => new GpuSolver3D(fakeDevice(8).device, rigidScene(), { islands: 1 as unknown as boolean }), /islands is true or false/);
});

test('CPU union-find: fixed and out-of-range endpoints join nothing; labels are each island\'s smallest slot', () => {
  const dynamic = [true, true, false, true, true, true, false];
  const labels = islandLabels(7, (i) => dynamic[i], [[5, 3], [1, 2], [2, 3], [4, 4], [-1, 0], [6, 5], [0, 9]]);
  assert.deepEqual([...labels], [0, 1, NO_ISLAND, 3, 4, 3, NO_ISLAND]);
  // A chain given back to front: one island labelled 0
  const chain = islandLabels(6, () => true, [[5, 4], [4, 3], [3, 2], [2, 1], [1, 0]]);
  assert.deepEqual([...chain], [0, 0, 0, 0, 0, 0]);
  assert.equal(ISLAND_NONE, NO_ISLAND);
});
