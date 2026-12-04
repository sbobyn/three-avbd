// Hull vertex contacts (STE-3702, ../src/avbd3d/gpu/wgsl-hull-vertices.ts) on a recording fake device (the pattern
// of tests/box-witness-variant.test.ts; no GPU, no shader compilation):
//   - on by default since 2026-12-04 (lead-authorised: update guard and hull vertex contacts on by default,
//     STE-3702; layout.ts HULL_VERTEX_CONTACTS): absent is true where the contact shaders are built in; with
//     `hullVertexContacts: false` no module a solver makes holds the variant, and every hull contacts module is the
//     export it was (box-witness-variant.test.ts pins those exports' hashes);
//   - with it, every contacts module that holds the hull narrowphase (plain, native-sensor, witness, particle and
//     capsule variants) holds the variant once, and a solver compiles it when its first hull arrives;
//   - what the option refuses.
// GPU behaviour is in tests-gpu/hull-vertices.gpu.test.ts.

import assert from 'node:assert/strict';
import { test } from 'node:test';
import { GpuSolver3D } from '../src/avbd3d/gpu/solver.ts';
import { Rigid } from '../src/avbd3d/ref/body.ts';
import { Solver } from '../src/avbd3d/ref/solver.ts';
import { convexHull, hull } from '../src/avbd3d/shapes.ts';
import {
  contactsHullWGSL, contactsWGSL, makeBoxWitnessContactsWGSL, makeCapsuleContactsWGSL, makeParticleContactsWGSL, nativeSensorContactsHullWGSL,
} from '../src/avbd3d/gpu/wgsl-collision.ts';
import { hullVertexContactsWGSL } from '../src/avbd3d/gpu/wgsl-hull-vertices.ts';
import { HULL_VERTEX_CONTACTS } from '../src/avbd3d/gpu/layout.ts';
import { World } from '../src/lib/world.ts';

type Any = any; // eslint-disable-line @typescript-eslint/no-explicit-any

const g = globalThis as Any;
g.GPUBufferUsage ??= { MAP_READ: 1, MAP_WRITE: 2, COPY_SRC: 4, COPY_DST: 8, INDEX: 16, VERTEX: 32, UNIFORM: 64, STORAGE: 128, INDIRECT: 256, QUERY_RESOLVE: 512 };
g.GPUShaderStage ??= { VERTEX: 1, FRAGMENT: 2, COMPUTE: 4 };
g.GPUMapMode ??= { READ: 1, WRITE: 2 };

const LIMITS = { maxBufferSize: 2 ** 30, maxStorageBufferBindingSize: 2 ** 30, maxComputeWorkgroupsPerDimension: 65535, minUniformBufferOffsetAlignment: 256, maxUniformBufferBindingSize: 65536 };
const MARK = 'Hull vertex contacts (wgsl-hull-vertices.ts)';

/** The fake device of tests/box-witness-variant.test.ts, recording every module's code. */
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

function scene(): Solver {
  const ref = new Solver();
  new Rigid(ref, [10, 1, 10], 0, 0.5, [0, -0.5, 0]);
  new Rigid(ref, [0.5, 0.5, 0.5], 1, 0.5, [0, 2, 0]);
  return ref;
}
const tetra = () => convexHull(new Float32Array([0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1]))!;
const count = (code: string, part: string) => code.split(part).length - 1;
const narrowphase = (gpu: GpuSolver3D): string => (gpu as Any).collision.pipes.narrowphase.module.code;
const base = { spatialSort: false, bodyCapacity: 8, hulls: true } as const;

// 2026-12-04, lead-authorised: update guard and hull vertex contacts on by default, STE-3702. This test was "off: no
// module holds the variant, and the hull contacts modules are the exports", the run below made without the option;
// `hullVertexContacts: false` now reproduces it exactly, and absent compiles what true does.
test('off (hullVertexContacts: false): no module holds the variant, and the hull contacts modules are the exports; absent is on', async () => {
  assert.equal(HULL_VERTEX_CONTACTS, true);
  for (const code of [contactsWGSL, contactsHullWGSL, nativeSensorContactsHullWGSL]) assert.equal(count(code, MARK), 0);
  assert.equal(hullVertexContactsWGSL(contactsHullWGSL, false), contactsHullWGSL);
  const run = (options: object) => {
    const f = fakeDevice();
    const ref = scene();
    hull(ref, tetra(), 1, 0.5, [2, 2, 0]);
    const gpu = new GpuSolver3D(f.device, ref, { ...base, ...options });
    gpu.step();
    gpu.addBody(hull(new Solver(), tetra(), 1, 0.5, [0, 4, 0]));
    gpu.ensureNativeSensors();
    gpu.params.deepestBoxWitness = true;
    gpu.step();
    const on = gpu.hullVertexContacts;
    gpu.destroy();
    return { modules: f.modules, on };
  };
  const off = run({ hullVertexContacts: false });
  assert.equal(off.on, false);
  assert.deepEqual(off.modules.filter((m) => m.includes(MARK)), []);
  assert.ok(off.modules.includes(contactsHullWGSL) && off.modules.includes(nativeSensorContactsHullWGSL));
  const absent = run({});
  assert.equal(absent.on, true);
  assert.deepEqual(absent.modules, run({ hullVertexContacts: true }).modules);
  assert.ok(absent.modules.filter((m) => m.includes(MARK)).length >= 3);
  // A caller's contacts module: absent is off (not refused); a World passes false through and absent as absent
  const custom = new GpuSolver3D(fakeDevice().device, scene(), { ...base, shaders: { contacts: contactsWGSL } });
  assert.equal(custom.hullVertexContacts, false);
  custom.destroy();
  const world = async (options: object) => {
    const f = fakeDevice();
    const w = await World.create({ device: f.device, maxBodies: 8, ...options });
    w.addHull({ points: [0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1], position: [0, 1, 0] });
    w.step();
    w.destroy();
    return f.modules.filter((m) => m.includes(MARK)).length;
  };
  assert.equal(await world({ hullVertexContacts: false }), 0);
  assert.ok(await world({}) > 0);
});

test('on: every contacts module with the hull narrowphase holds the variant once, and only those', () => {
  const hullModules = [
    contactsHullWGSL, nativeSensorContactsHullWGSL, makeBoxWitnessContactsWGSL(true, false), makeBoxWitnessContactsWGSL(true, true),
    makeParticleContactsWGSL(true, false, false), makeParticleContactsWGSL(true, false, false, true),
    makeCapsuleContactsWGSL(true, false, false, false), makeCapsuleContactsWGSL(true, true, true, true),
  ];
  for (const code of hullModules) {
    const on = hullVertexContactsWGSL(code, true);
    assert.equal(count(on, MARK), 1);
    assert.equal(count(on, 'index[keep] = 128u + v;'), 1);
    assert.equal(on.length > code.length, true);
  }
  // A module without the hull narrowphase has nothing to extend: refused rather than silently unchanged
  assert.throws(() => hullVertexContactsWGSL(contactsWGSL, true), /no longer holds hullFaceContact's kept points \(0 found, 1 expected\)/);
});

test('on: a solver compiles the variant with its first hull, into every hull module it makes', () => {
  // A hull from the start
  {
    const f = fakeDevice();
    const ref = scene();
    hull(ref, tetra(), 1, 0.5, [2, 2, 0]);
    const gpu = new GpuSolver3D(f.device, ref, { ...base, hullVertexContacts: true });
    assert.equal(gpu.hullVertexContacts, true);
    assert.equal(narrowphase(gpu), hullVertexContactsWGSL(contactsHullWGSL, true));
    gpu.ensureNativeSensors();
    assert.equal(narrowphase(gpu), hullVertexContactsWGSL(nativeSensorContactsHullWGSL, true));
    gpu.params.deepestBoxWitness = true;
    gpu.step();
    assert.equal(narrowphase(gpu), hullVertexContactsWGSL(makeBoxWitnessContactsWGSL(true, true), true));
    gpu.destroy();
  }
  // Boxes only until a hull arrives: the box modules are the default's
  {
    const f = fakeDevice();
    const gpu = new GpuSolver3D(f.device, scene(), { ...base, hullVertexContacts: true });
    gpu.step();
    assert.equal(narrowphase(gpu), contactsWGSL);
    assert.deepEqual(f.modules.filter((m) => m.includes(MARK)), []);
    gpu.addBody(hull(new Solver(), tetra(), 1, 0.5, [0, 4, 0]));
    assert.equal(narrowphase(gpu), hullVertexContactsWGSL(contactsHullWGSL, true));
    gpu.destroy();
  }
  // Without the ninth storage buffer there is no hull narrowphase (hulls collide as boxes): nothing to extend
  {
    const f = fakeDevice(8);
    const ref = scene();
    hull(ref, tetra(), 1, 0.5, [2, 2, 0]);
    const gpu = new GpuSolver3D(f.device, ref, { spatialSort: false, bodyCapacity: 8, hullVertexContacts: true });
    gpu.step();
    assert.deepEqual(f.modules.filter((m) => m.includes(MARK)), []);
    gpu.destroy();
  }
});

test('refusals: not a boolean, or a custom contacts module', async () => {
  const f = fakeDevice();
  assert.throws(() => new GpuSolver3D(f.device, scene(), { ...base, hullVertexContacts: 1 as Any }), /hullVertexContacts must be boolean/);
  assert.throws(() => new GpuSolver3D(f.device, scene(), { ...base, hullVertexContacts: true, shaders: { contacts: contactsWGSL } }), /hullVertexContacts needs the built-in contact shaders/);
  await assert.rejects(World.create({ device: f.device, maxBodies: 4, hullVertexContacts: 'yes' as Any }), /hullVertexContacts must be true or false/);
});
