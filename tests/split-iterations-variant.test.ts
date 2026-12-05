// Separate particle and rigid iteration counts (STE-3653, World `particleIterations`, GpuSolver3D.particleIterations,
// ../src/avbd3d/gpu/wgsl-split-iterations.ts) on a recording fake device (the pattern of
// tests/particle-margin-variant.test.ts; no GPU, no shader compilation): the modules made and every call a step
// encodes into the compute pass (pipelines by entry point, dispatches, bind groups and dynamic offsets):
//   - absent, null, or equal to `iterations`: the same modules and the same calls, step for step;
//   - more particle iterations: the rigid primal and the sparse tail `iterations` times, the particle primal and a
//     dual every iteration, `dualParticleRows` in the iterations past `iterations`; fewer: the reverse, with
//     `dualRigidRows`; the split module made once, and back to the default calls when the counts are equal again;
//   - what the option refuses.
// GPU behaviour is in tests-gpu/split-iterations.gpu.test.ts.

import assert from 'node:assert/strict';
import { test } from 'node:test';
import { World } from '../src/lib/world.ts';

type Any = any; // eslint-disable-line @typescript-eslint/no-explicit-any

const g = globalThis as Any;
g.GPUBufferUsage ??= { MAP_READ: 1, MAP_WRITE: 2, COPY_SRC: 4, COPY_DST: 8, INDEX: 16, VERTEX: 32, UNIFORM: 64, STORAGE: 128, INDIRECT: 256, QUERY_RESOLVE: 512 };
g.GPUShaderStage ??= { VERTEX: 1, FRAGMENT: 2, COMPUTE: 4 };
g.GPUMapMode ??= { READ: 1, WRITE: 2 };

const LIMITS = { maxBufferSize: 2 ** 30, maxStorageBufferBindingSize: 2 ** 30, maxComputeWorkgroupsPerDimension: 65535, minUniformBufferOffsetAlignment: 256, maxUniformBufferBindingSize: 65536 };
const MARK = 'fn dualParticleRows(';

/** The fake device of tests/particle-margin-variant.test.ts, also recording every compute-pass call. */
function fakeDevice() {
  const modules: string[] = [];
  const calls: string[] = [];
  const device: Any = {
    limits: { maxStorageBuffersPerShaderStage: 9, ...LIMITS },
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
          let bound = '';
          return {
            setPipeline(p: Any) { bound = p.entryPoint; calls.push(`pipeline ${p.entryPoint}`); },
            setBindGroup(i: number, group: Any, offsets?: Uint32Array) { calls.push(`group ${i} ${group?.label ?? ''} ${offsets ? [...offsets].join(',') : ''}`); },
            dispatchWorkgroups(x: number) { calls.push(`dispatch ${bound} ${x}`); },
            dispatchWorkgroupsIndirect(_b: Any, offset: number) { calls.push(`dispatch ${bound} indirect ${offset}`); },
            end() {},
          };
        },
      };
    },
    pushErrorScope() {},
    popErrorScope: () => Promise.resolve(null),
  };
  return { device: device as GPUDevice, modules, calls };
}

/** A box on a floor and a few particles joined by distance constraints, `steps` steps; the modules and calls. */
async function run(options: { iterations?: number; particleIterations?: number }, set?: (world: World) => void, steps = 3) {
  const f = fakeDevice();
  const world = await World.create({ device: f.device, maxBodies: 16, maxParticles: 16, ...options });
  world.addBox({ size: [10, 1, 10], position: [0, -0.5, 0], fixed: true });
  world.addBox({ size: [0.5, 0.5, 0.5], position: [0, 1, 0] });
  const set3 = world.addParticles({ positions: [0, 2, 0, 0.1, 2, 0, 0.2, 2, 0], radius: 0.02 })!;
  world.addDistanceConstraints(set3, [0, 1, 1, 2], { stiffness: 1000 });
  set?.(world);
  for (let k = 0; k < steps; k++) world.step();
  world.destroy();
  return f;
}

/** Dispatches of entry point `entry`. */
const tally = (calls: string[], entry: string) => calls.filter((c) => c.startsWith(`dispatch ${entry} `)).length;

test('particleIterations absent, null or equal to iterations: the same modules and the same encoded calls', async () => {
  const base = await run({ iterations: 10 });
  assert.ok(base.calls.length > 0 && tally(base.calls, 'dual') === 30, 'three steps of ten duals');
  for (const same of [await run({ iterations: 10, particleIterations: 10 }), await run({ iterations: 10 }, (w) => { w.particleIterations = 10; }), await run({ iterations: 10 }, (w) => { w.particleIterations = null; })]) {
    assert.deepEqual(same.modules, base.modules);
    assert.deepEqual(same.calls, base.calls);
  }
  assert.deepEqual(base.modules.filter((m) => m.includes(MARK)), []);
});

test('more particle iterations: rigid primal for iterations, particle primal and a dual for every iteration, dualParticleRows past iterations', async () => {
  const base = await run({ iterations: 4 }, undefined, 1);
  const split = await run({ iterations: 4, particleIterations: 7 }, undefined, 1);
  assert.equal(tally(split.calls, 'dual'), 4);
  assert.equal(tally(split.calls, 'dualParticleRows'), 3);
  assert.equal(tally(split.calls, 'dualRigidRows'), 0);
  assert.equal(tally(split.calls, 'primalSparse'), tally(base.calls, 'primalSparse'));
  assert.equal(tally(split.calls, 'primal'), tally(base.calls, 'primal'), 'rigid primal only in the first 4');
  assert.equal(tally(split.calls, 'primalParticles') * 4, tally(base.calls, 'primalParticles') * 7, 'particle primal in all 7');
  // The split module: the solve module's text with the two duals appended, made once
  const splitModules = split.modules.filter((m) => m.includes(MARK));
  assert.equal(splitModules.length, 1);
  assert.ok(splitModules[0].includes('fn dualRigidRows(') && splitModules[0].includes('fn dual(@builtin'));
  // Everything before the split module is what the default World made
  assert.deepEqual(split.modules.filter((m) => !m.includes(MARK)), base.modules);
});

test('fewer particle iterations: the particle primal for particleIterations, dualRigidRows past them', async () => {
  const base = await run({ iterations: 6 }, undefined, 1);
  const split = await run({ iterations: 6, particleIterations: 2 }, undefined, 1);
  assert.equal(tally(split.calls, 'dual'), 2);
  assert.equal(tally(split.calls, 'dualRigidRows'), 4);
  assert.equal(tally(split.calls, 'dualParticleRows'), 0);
  assert.equal(tally(split.calls, 'primal'), tally(base.calls, 'primal'));
  assert.equal(tally(split.calls, 'primalParticles') * 6, tally(base.calls, 'primalParticles') * 2, 'particle primal in the first 2');
});

test('split for a step, then null: the next step encodes the default calls, and the split module is made once', async () => {
  const stepCalls = async (split: boolean) => {
    const f = fakeDevice();
    const world = await World.create({ device: f.device, maxBodies: 16, maxParticles: 16, iterations: 6 });
    world.addBox({ size: [10, 1, 10], position: [0, -0.5, 0], fixed: true });
    world.addBox({ size: [0.5, 0.5, 0.5], position: [0, 1, 0] });
    world.addParticles({ positions: [0, 2, 0, 0.1, 2, 0], radius: 0.02 });
    if (split) world.particleIterations = 2;
    world.step();
    world.step();
    world.particleIterations = null;
    const from = f.calls.length;
    world.step();
    world.destroy();
    return { last: f.calls.slice(from), modules: f.modules };
  };
  const base = await stepCalls(false);
  const split = await stepCalls(true);
  assert.deepEqual(split.last, base.last);
  assert.equal(split.modules.filter((m) => m.includes(MARK)).length, 1);
});

test('particleIterations refuses a negative or fractional count and a World without particles', async () => {
  const f = fakeDevice();
  await assert.rejects(World.create({ device: f.device, maxBodies: 4, particleIterations: 12 }), /particleIterations needs maxParticles/);
  await assert.rejects(World.create({ device: f.device, maxBodies: 4, maxParticles: 4, particleIterations: -1 }), /particleIterations must be a nonnegative integer/);
  const world = await World.create({ device: f.device, maxBodies: 4, maxParticles: 4 });
  assert.equal(world.particleIterations, null);
  assert.throws(() => { world.particleIterations = 2.5; }, /particleIterations must be a nonnegative integer/);
  world.particleIterations = 20;
  assert.equal(world.particleIterations, 20);
  world.destroy();
  const rigid = await World.create({ device: f.device, maxBodies: 4 });
  assert.throws(() => { rigid.particleIterations = 20; }, /needs maxParticles/);
  rigid.destroy();
});
