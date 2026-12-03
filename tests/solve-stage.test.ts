// The solve stage (docs/SOLVER_SPLIT.md PR 5, docs/DEFORMABLES_DESIGN.md §6) on a recording fake
// device (the pattern of tests/gravity-scale.test.ts; no GPU, no shader compilation):
//   - the binding budget: the solve, integrate and every pre-pass layout bind at most eight
//     storage buffers (read-only and read-write count, uniforms do not), and the topology layout
//     binds eight, so a block kind that needs a ninth binding fails here rather than on a device;
//   - the encoding is driven by two lists: a pass added to the front of the pre-passes and a second
//     entry in the primal list are encoded without any change to the stage.

import assert from 'node:assert/strict';
import { test } from 'node:test';
import { ARGS_WORDS, IA_COLOR, IA_CONSTRAINTS } from '../src/core/gpu-layout.ts';
import { GpuSolver3D } from '../src/avbd3d/gpu/solver.ts';
import { Rigid } from '../src/avbd3d/ref/body.ts';
import { Solver } from '../src/avbd3d/ref/solver.ts';
import { solveWGSL } from '../src/avbd3d/gpu/wgsl-solve.ts';
import type { StorageLimits } from '../src/avbd3d/gpu/storage-budget.ts';
import type { PrePass } from '../src/avbd3d/gpu/solve-stage.ts';

type Any = any; // eslint-disable-line @typescript-eslint/no-explicit-any

const g = globalThis as Any;
g.GPUBufferUsage ??= { MAP_READ: 1, MAP_WRITE: 2, COPY_SRC: 4, COPY_DST: 8, INDEX: 16, VERTEX: 32, UNIFORM: 64, STORAGE: 128, INDIRECT: 256, QUERY_RESOLVE: 512 };
g.GPUShaderStage ??= { VERTEX: 1, FRAGMENT: 2, COMPUTE: 4 };
g.GPUMapMode ??= { READ: 1, WRITE: 2 };

const LIMITS: StorageLimits = { maxBufferSize: 2 ** 30, maxStorageBufferBindingSize: 2 ** 30, maxComputeWorkgroupsPerDimension: 65535, minUniformBufferOffsetAlignment: 256, maxUniformBufferBindingSize: 65536 };

type Call = ['pipeline', Any] | ['group', number, Any] | ['dispatch'] | ['indirect', number];

/** tests/gravity-scale.test.ts's fake device, recording the indirect dispatch's byte offset too. */
function fakeDevice(options: { storage?: number } = {}) {
  const layouts: Any[] = [];
  const pipelines: Any[] = [];
  const passes: Call[][] = [];
  const device: Any = {
    limits: { maxStorageBuffersPerShaderStage: options.storage ?? 8, ...LIMITS },
    features: new Set<string>(),
    lost: new Promise(() => undefined),
    queue: { writeBuffer() {}, submit() {}, onSubmittedWorkDone: () => Promise.resolve() },
    createBuffer(desc: GPUBufferDescriptor) {
      const b: Any = { label: desc.label ?? '', size: desc.size, usage: desc.usage, destroy() {}, getMappedRange: () => new ArrayBuffer(desc.size), unmap() {}, mapAsync: () => new Promise(() => undefined) };
      return b;
    },
    createBindGroupLayout(desc: GPUBindGroupLayoutDescriptor) { const l = { label: desc.label, entries: [...desc.entries] }; layouts.push(l); return l; },
    createPipelineLayout(desc: GPUPipelineLayoutDescriptor) { return { bindGroupLayouts: [...desc.bindGroupLayouts] }; },
    createShaderModule(desc: GPUShaderModuleDescriptor) { return { code: desc.code }; },
    createComputePipeline(desc: Any) {
      const p = { label: desc.label, layout: desc.layout, module: desc.compute.module, entryPoint: desc.compute.entryPoint };
      pipelines.push(p);
      return p;
    },
    createBindGroup(desc: Any) { return { label: desc.label, layout: desc.layout, entries: desc.entries }; },
    createQuerySet() { return { destroy() {} }; },
    createCommandEncoder() {
      return {
        clearBuffer() {}, copyBufferToBuffer() {}, resolveQuerySet() {}, finish: () => ({}),
        beginComputePass() {
          const calls: Call[] = [];
          passes.push(calls);
          return {
            setPipeline(p: Any) { calls.push(['pipeline', p]); },
            setBindGroup(i: number, group: Any) { calls.push(['group', i, group]); },
            dispatchWorkgroups() { calls.push(['dispatch']); },
            dispatchWorkgroupsIndirect(_buffer: Any, offset: number) { calls.push(['indirect', offset]); },
            end() {},
          };
        },
      };
    },
    pushErrorScope() {},
    popErrorScope: () => Promise.resolve(null),
  };
  return { device: device as GPUDevice, layouts, pipelines, passes };
}

function scene(): Solver {
  const ref = new Solver();
  new Rigid(ref, [10, 1, 10], 0, 0.5, [0, -0.5, 0]);
  for (let i = 0; i < 3; i++) new Rigid(ref, [0.5, 0.5, 0.5], 1, 0.5, [i * 2, 2, 0]);
  return ref;
}

/** Storage buffers a layout binds: read-only and read-write count, uniforms do not. */
const storageBuffers = (layout: Any): number => layout.entries.filter((e: Any) => e.buffer && e.buffer.type !== 'uniform').length;

test('binding budget: solve, integrate and every pre-pass layout bind at most eight storage buffers; topology binds eight', () => {
  for (const custom of [false, true]) {
    for (const storage of [8, 9]) {
      const fake = fakeDevice({ storage });
      const gpu = new GpuSolver3D(fake.device, scene(), { bodyCapacity: 8, ...(custom ? { shaders: { solve: solveWGSL } } : {}) });
      const stage = (gpu as Any).solve;
      assert.equal(storageBuffers(stage.solveLayout), 8, 'solve 3d');
      assert.equal(storageBuffers(stage.integrateLayout), 2, 'integrate 3d');
      assert.equal(storageBuffers(stage.passLayout), 0, 'pass');
      const prePasses: PrePass[] = stage.prePasses;
      assert.deepEqual(prePasses.map((p) => p.label), ['warmStartJoints', 'prepareWorldAnchors', 'warmStartBodies']);
      for (const p of prePasses) assert.ok(storageBuffers(p.layout) <= 8, `${p.label}: ${storageBuffers(p.layout)} storage buffers`);
      for (const l of [stage.solveLayout, stage.integrateLayout]) assert.ok(storageBuffers(l) <= 8, String(l.label));
      // The topology layout is at the limit too: its eight are recorded, not just bounded
      const topology = fake.layouts.find((l) => l.label === 'topology 3d');
      assert.equal(storageBuffers(topology), 8, 'topology 3d');
      gpu.destroy();
    }
  }
});

test('pre-passes: today\'s three on their layouts; one added at the front is encoded first, without changing the stage', () => {
  const fake = fakeDevice();
  const gpu = new GpuSolver3D(fake.device, scene(), { bodyCapacity: 8, spatialSort: false });
  const stage = (gpu as Any).solve;
  gpu.appendJoints([{ a: 1, b: 2, rA: [1, 0, 0], rB: [-1, 0, 0] }]);
  assert.deepEqual(stage.prePasses.map((p: PrePass) => p.layout.label), ['solve 3d', 'solve 3d', 'integrate 3d']);
  const named = (calls: Call[]) => calls.filter((c) => c[0] === 'pipeline').map((c) => (c[1] as Any).label);
  gpu.step();
  const before = named(fake.passes.at(-1)!);
  assert.deepEqual(before.slice(before.indexOf('warmStartJoints'), before.indexOf('warmStartBodies') + 1), ['warmStartJoints', 'warmStartBodies']);

  // A pass of its own on the integrate layout: its group and pass entry 0, then the solve group again
  const pipeline = { label: 'applyTargets' };
  const group = { label: 'targets' };
  stage.prePasses.unshift({ label: 'applyTargets', pipeline, layout: stage.integrateLayout, group, rebind: true, workgroups: () => 1 } as Any);
  fake.passes.length = 0;
  gpu.step();
  const calls = fake.passes.at(-1)!;
  const at = calls.findIndex((c) => c[0] === 'pipeline' && c[1] === pipeline);
  assert.ok(at > 0);
  assert.equal(named(calls.slice(0, at)).includes('warmStartJoints'), false, 'before warmStartJoints');
  assert.deepEqual(calls.slice(at + 1, at + 4).map((c) => c[0]), ['group', 'group', 'dispatch'], 'its group 0, pass entry 0, dispatch');
  assert.equal((calls[at + 1] as Any)[2], group);
  assert.deepEqual(named(calls.slice(at + 1)).slice(0, 2), ['warmStartJoints', 'warmStartBodies']);
  gpu.destroy();
});

test('primal list: one entry today at IA_COLOR + 3c; a second entry is dispatched per colour on its own slot', () => {
  const fake = fakeDevice();
  const gpu = new GpuSolver3D(fake.device, scene(), { bodyCapacity: 8, spatialSort: false });
  const stage = (gpu as Any).solve;
  gpu.params.iterations = 2;
  assert.equal(stage.primalPasses.length, 1);
  assert.equal(stage.primalPasses[0].pipeline.label, 'primal');
  assert.equal(stage.primalPasses[0].argsSlot, IA_COLOR);
  const colors = (gpu as Any).colorCap;
  const trace = (calls: Call[]): (string | number)[] => calls.flatMap((c): (string | number)[] => (c[0] === 'pipeline' ? [(c[1] as Any).label as string] : c[0] === 'indirect' ? [c[1]] : []));
  gpu.step();
  const one = trace(fake.passes.at(-1)!);
  const iteration = ['primal', ...Array.from({ length: colors }, (_, c) => (IA_COLOR + 3 * c) * 4), 'dual', IA_CONSTRAINTS * 4];
  const from = one.indexOf('primal');
  assert.deepEqual(one.slice(from, from + iteration.length), iteration, 'one pipeline set, then a dispatch per colour');

  const particles = { label: 'primalParticles' };
  const slot = ARGS_WORDS; // any slot other than IA_COLOR (the sparse tail's, unused here)
  stage.primalPasses.push({ pipeline: particles, argsSlot: slot });
  fake.passes.length = 0;
  gpu.step();
  const two = trace(fake.passes.at(-1)!);
  const first = two.indexOf('primal');
  const expected: (string | number)[] = ['primal'];
  for (let c = 0; c < colors; c++) expected.push(...(c > 0 ? ['primal'] : []), (IA_COLOR + 3 * c) * 4, 'primalParticles', (slot + 3 * c) * 4);
  assert.deepEqual(two.slice(first, first + expected.length), expected, 'per colour: rigid, then the second kind; the pipeline is set when it changes');
  gpu.destroy();
});

test('binding budget with kinematic targets: applyTargets first and moveTargetAnchors after warmStartJoints, on their own layout of four storage buffers', () => {
  for (const custom of [false, true]) {
    for (const storage of [8, 9]) {
      const fake = fakeDevice({ storage });
      const gpu = new GpuSolver3D(fake.device, scene(), { bodyCapacity: 8, maxTargets: 2, ...(custom ? { shaders: { solve: solveWGSL } } : {}) });
      const stage = (gpu as Any).solve;
      const prePasses: PrePass[] = stage.prePasses;
      assert.deepEqual(prePasses.map((p) => p.label), ['applyTargets', 'warmStartJoints', 'moveTargetAnchors', 'prepareWorldAnchors', 'warmStartBodies']);
      const targets = prePasses[0].layout as Any;
      assert.equal(prePasses[2].layout, targets, 'one layout for both');
      assert.equal(targets.label, 'targets 3d');
      assert.equal(storageBuffers(targets), 4, 'targets 3d: bodies, joints, targets, links');
      for (const k of [0, 2]) assert.ok(prePasses[k].rebind && prePasses[k].group, `${prePasses[k].label}: its own group, bound and restored`);
      for (const p of prePasses) assert.ok(storageBuffers(p.layout) <= 8, `${p.label}: ${storageBuffers(p.layout)} storage buffers`);
      // Every other layout is as without targets
      assert.equal(storageBuffers(stage.solveLayout), 8, 'solve 3d');
      assert.equal(storageBuffers(stage.integrateLayout), 2, 'integrate 3d');
      assert.equal(storageBuffers(fake.layouts.find((l) => l.label === 'topology 3d')), 8, 'topology 3d');
      for (const label of ['applyTargets', 'moveTargetAnchors']) {
        const pipeline = fake.pipelines.find((p) => p.label === label);
        assert.deepEqual(pipeline.layout.bindGroupLayouts, [targets, stage.passLayout], label);
      }
      gpu.destroy();
    }
  }
});
