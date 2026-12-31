// The deepest-box witness is a separate contacts module (STE-3649), compiled on the first enable, on a
// recording fake device (the pattern of tests/solve-stage.test.ts; no GPU, no shader compilation):
//   - with the witness off, every contacts module's text is what `main` produced (hashes taken from
//     origin/main at 90745a7) and no module made by a default solver mentions the witness;
//   - on: one extra narrowphase pipeline, switched back and forth without recompiling, for the plain,
//     hull and native-sensor modules, at 8 and 9 storage buffers; a failure leaves the stage as it was.

import assert from 'node:assert/strict';
import { beforeContactFixes } from './helpers/contact-text.ts';
import { createHash } from 'node:crypto';
import { test } from 'node:test';
import { hullVertexContactsWGSL } from '../src/avbd3d/gpu/wgsl-hull-vertices.ts';
import { GpuSolver3D } from '../src/avbd3d/gpu/solver.ts';
import { Rigid } from '../src/avbd3d/ref/body.ts';
import { Solver } from '../src/avbd3d/ref/solver.ts';
import { convexHull, hull } from '../src/avbd3d/shapes.ts';
import { PRELUDE_3D } from '../src/avbd3d/gpu/layout.ts';
import {
  contactsHullWGSL, contactsWGSL, makeBoxWitnessContactsWGSL, nativeSensorContactsHullWGSL, nativeSensorContactsWGSL, sensorProofContactsWGSL,
} from '../src/avbd3d/gpu/wgsl-collision.ts';
import type { StorageLimits } from '../src/avbd3d/gpu/storage-budget.ts';

type Any = any; // eslint-disable-line @typescript-eslint/no-explicit-any

const g = globalThis as Any;
g.GPUBufferUsage ??= { MAP_READ: 1, MAP_WRITE: 2, COPY_SRC: 4, COPY_DST: 8, INDEX: 16, VERTEX: 32, UNIFORM: 64, STORAGE: 128, INDIRECT: 256, QUERY_RESOLVE: 512 };
g.GPUShaderStage ??= { VERTEX: 1, FRAGMENT: 2, COMPUTE: 4 };
g.GPUMapMode ??= { READ: 1, WRITE: 2 };

const LIMITS: StorageLimits = { maxBufferSize: 2 ** 30, maxStorageBufferBindingSize: 2 ** 30, maxComputeWorkgroupsPerDimension: 65535, minUniformBufferOffsetAlignment: 256, maxUniformBufferBindingSize: 65536 };
const MARK = 'BOX_DEPTH_WITNESS_FEATURE';

/** The fake device of tests/solve-stage.test.ts; `refuse` makes pipeline creation throw for a module's code. */
function fakeDevice(options: { storage?: number } = {}) {
  const layouts: Any[] = [];
  const pipelines: Any[] = [];
  const modules: string[] = [];
  const state = { refuse: (_code: string): boolean => false };
  const device: Any = {
    limits: { maxStorageBuffersPerShaderStage: options.storage ?? 8, ...LIMITS },
    features: new Set<string>(),
    lost: new Promise(() => undefined),
    queue: { writeBuffer() {}, submit() {}, onSubmittedWorkDone: () => Promise.resolve() },
    createBuffer(desc: GPUBufferDescriptor) {
      return { label: desc.label ?? '', size: desc.size, usage: desc.usage, destroy() {}, getMappedRange: () => new ArrayBuffer(desc.size), unmap() {}, mapAsync: () => new Promise(() => undefined) };
    },
    createBindGroupLayout(desc: GPUBindGroupLayoutDescriptor) { const l = { label: desc.label, entries: [...desc.entries] }; layouts.push(l); return l; },
    createPipelineLayout(desc: GPUPipelineLayoutDescriptor) { return { bindGroupLayouts: [...desc.bindGroupLayouts] }; },
    createShaderModule(desc: GPUShaderModuleDescriptor) { modules.push(desc.code); return { code: desc.code }; },
    createComputePipeline(desc: Any) {
      if (state.refuse(desc.compute.module.code)) throw new Error('fake: pipeline refused');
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
          return { setPipeline() {}, setBindGroup() {}, dispatchWorkgroups() {}, dispatchWorkgroupsIndirect() {}, end() {} };
        },
      };
    },
    pushErrorScope() {},
    popErrorScope: () => Promise.resolve(null),
  };
  return { device: device as GPUDevice, layouts, pipelines, modules, state };
}

function scene(): Solver {
  const ref = new Solver();
  new Rigid(ref, [10, 1, 10], 0, 0.5, [0, -0.5, 0]);
  for (let i = 0; i < 3; i++) new Rigid(ref, [0.5, 0.5, 0.5], 1, 0.5, [i * 2, 2, 0]);
  return ref;
}
const tetra = () => {
  const shape = convexHull(new Float32Array([0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1]));
  assert.ok(shape);
  return shape;
};
const sha = (code: string): string => createHash('sha256').update(beforeContactFixes(code)).digest('hex');
const narrowphase = (gpu: GpuSolver3D): Any => (gpu as Any).collision.pipes.narrowphase;
const storageBuffers = (layout: Any): number => layout.entries.filter((e: Any) => e.buffer.type !== 'uniform').length;
const base = { spatialSort: false, bodyCapacity: 8 } as const;

test('witness off: every contacts module is what main produced, and the witness code is only in its own builder', () => {
  // Hashes of origin/main (90745a7) exports; the first two are also pinned by sensor-preparation.test.ts
  const main: [string, string][] = [
    [contactsWGSL, '5fc12264dd42870a6a55dec9201a4966c7f0824c1048c7b01a585ca87e3ac68f'],
    [contactsHullWGSL, 'e5e7bc50e5e2a4012337ab9789d3b4226d8e85da5ea9edf2599f1ab6c76432f9'],
    [sensorProofContactsWGSL, '288a58d694f6f24c8ec5641f440f0c316cd315325640d6b8a54e558da262110e'],
    [nativeSensorContactsWGSL, '288a58d694f6f24c8ec5641f440f0c316cd315325640d6b8a54e558da262110e'],
    [nativeSensorContactsHullWGSL, '64cbca4dde4b1c560235d4db7778210177fd24567894e559b4b2ae1da2b5dd14'],
  ];
  for (const [code, hash] of main) {
    assert.equal(sha(code), hash);
    assert.ok(!code.includes(MARK) && !code.includes('depthWitness'));
  }
  assert.ok(!PRELUDE_3D.includes(MARK), 'not in the prelude every module includes');
  for (const hulls of [false, true]) for (const sensors of [false, true]) {
    const code = makeBoxWitnessContactsWGSL(hulls, sensors);
    assert.ok(code.includes(MARK) && code.includes('depthWitness'));
    assert.ok(!code.includes('FLAG_DEEPEST_BOX_WITNESS'), 'the shader does not read the Params flag');
    assert.equal(code.includes('fn collidePoly('), hulls);
    assert.equal(code.includes('~(STICK_BIT | 0x04000000u)'), sensors);
  }
});

test('a default solver, stepped with hulls and native sensors, never makes a witness module', () => {
  const f = fakeDevice({ storage: 9 });
  const gpu = new GpuSolver3D(f.device, scene(), { ...base, hulls: true });
  gpu.step();
  gpu.addBody(hull(new Solver(), tetra(), 1, 0.5, [0, 3, 0]));
  gpu.ensureNativeSensors();
  gpu.step();
  assert.deepEqual(f.modules.filter((m) => m.includes(MARK)), []);
  gpu.destroy();
});

test('witness on: one narrowphase pipeline of the witness module, built once, at 8 and 9 storage buffers', () => {
  for (const storage of [8, 9]) {
    const f = fakeDevice({ storage });
    const gpu = new GpuSolver3D(f.device, scene(), { ...base, hulls: storage === 9 });
    const stage = (gpu as Any).collision;
    const plain = narrowphase(gpu);
    const reuse = stage.pipes.reuseManifolds;
    const contacts = f.layouts.find((l) => l.label === 'contacts 3d');
    assert.equal(storageBuffers(contacts), storage === 9 ? 9 : 8);
    gpu.step();
    const before = f.pipelines.length;
    gpu.params.deepestBoxWitness = true;
    gpu.step({ reuseManifolds: true });
    assert.equal(f.pipelines.length, before + 1, 'one new pipeline');
    const on = narrowphase(gpu);
    assert.notEqual(on, plain);
    assert.equal(on.entryPoint, 'narrowphase');
    assert.equal(on.module.code, makeBoxWitnessContactsWGSL(false, false));
    assert.equal(on.layout.bindGroupLayouts[0], stage.layouts.contacts, 'the contacts layout, no ninth binding added');
    assert.equal(stage.pipes.reuseManifolds, reuse, 'reuse and hash insert are the plain module\'s');
    // Off, on, off: switched, never recompiled
    gpu.params.deepestBoxWitness = false;
    gpu.step();
    assert.equal(narrowphase(gpu), plain);
    gpu.params.deepestBoxWitness = true;
    gpu.step();
    assert.equal(narrowphase(gpu), on);
    gpu.params.deepestBoxWitness = false;
    gpu.step();
    assert.equal(f.pipelines.length, before + 1);
    gpu.destroy();
  }
});

// 2026-12-04, lead-authorised: update guard and hull vertex contacts on by default, STE-3702. This test ran without
// the option; `hullVertexContacts: false` reproduces its module texts exactly, and the default's hull modules are
// those texts' hull vertex contacts variants (box modules unchanged).
test('witness on: the hull module, whether hulls arrive before or after the enable, and native sensors in either order', () => {
  const shape = tetra();
  const code = (gpu: GpuSolver3D): string => narrowphase(gpu).module.code;
  for (const vertices of [false, true]) {
    const opts = vertices ? {} : { hullVertexContacts: false };
    const hv = (c: string, hulls = true) => (vertices && hulls ? hullVertexContactsWGSL(c, true) : c);
    // Enabled, then a hull arrives (the witness hull module replaces the witness box module)
    {
      const f = fakeDevice({ storage: 9 });
      const gpu = new GpuSolver3D(f.device, scene(), { ...base, hulls: true, ...opts });
      gpu.params.deepestBoxWitness = true;
      gpu.step();
      assert.equal(code(gpu), makeBoxWitnessContactsWGSL(false, false));
      gpu.addBody(hull(new Solver(), shape, 1, 0.5, [0, 3, 0]));
      assert.equal(code(gpu), hv(makeBoxWitnessContactsWGSL(true, false)));
      gpu.params.deepestBoxWitness = false;
      gpu.step();
      assert.equal(code(gpu), hv(contactsHullWGSL), 'off: the plain hull module');
      gpu.destroy();
    }
    // A hull first, off while it arrives, then enabled: the witness is made over the hull module
    {
      const f = fakeDevice({ storage: 9 });
      const gpu = new GpuSolver3D(f.device, scene(), { ...base, hulls: true, ...opts });
      gpu.addBody(hull(new Solver(), shape, 1, 0.5, [0, 3, 0]));
      assert.equal(code(gpu), hv(contactsHullWGSL));
      gpu.params.deepestBoxWitness = true;
      gpu.step();
      assert.equal(code(gpu), hv(makeBoxWitnessContactsWGSL(true, false)));
      gpu.destroy();
    }
    // Native sensors, with and without hulls, activated before and after the enable
    for (const early of [true, false]) for (const hulls of [false, true]) {
      const f = fakeDevice({ storage: hulls ? 9 : 8 });
      const ref = scene();
      if (hulls) hull(ref, shape, 1, 0.5, [0, 3, 0]);
      const gpu = new GpuSolver3D(f.device, ref, { ...base, hulls, ...opts });
      if (!early) gpu.ensureNativeSensors();
      gpu.params.deepestBoxWitness = true;
      gpu.step();
      if (early) gpu.ensureNativeSensors();
      assert.equal(code(gpu), hv(makeBoxWitnessContactsWGSL(hulls, true), hulls), `${early ? 'enabled first' : 'sensors first'}, hulls ${hulls}`);
      gpu.params.deepestBoxWitness = false;
      gpu.step();
      assert.equal(code(gpu), hulls ? hv(nativeSensorContactsHullWGSL) : nativeSensorContactsWGSL, 'off: the plain native module');
      gpu.destroy();
    }
  }
});

test('witness on with the sensor proof compiles the proof contact key into the witness module', () => {
  const f = fakeDevice();
  const gpu = new GpuSolver3D(f.device, scene(), { ...base, sensorProof: true, hulls: false });
  gpu.params.deepestBoxWitness = true;
  gpu.step();
  assert.equal(narrowphase(gpu).module.code, makeBoxWitnessContactsWGSL(false, true));
  gpu.destroy();
});

// 2026-12-04, STE-3702 (as above): with `hullVertexContacts: false` the module texts this test made without the option;
// by default the hull witness module is its hull vertex contacts variant.
test('a failed witness build, or a caller\'s contacts module, refuses the step and leaves the solver as it was', () => {
  for (const vertices of [false, true]) {
    const f = fakeDevice({ storage: 9 });
    const gpu = new GpuSolver3D(f.device, scene(), { ...base, hulls: true, ...(vertices ? {} : { hullVertexContacts: false }) });
    const stage = (gpu as Any).collision;
    const plain = narrowphase(gpu);
    gpu.step();
    f.state.refuse = (code) => code.includes(MARK);
    gpu.params.deepestBoxWitness = true;
    assert.throws(() => gpu.step(), /refused/);
    assert.equal(narrowphase(gpu), plain);
    assert.equal(stage.witness, false);
    // A hull arriving while the witness is off is unaffected by the refusal
    gpu.params.deepestBoxWitness = false;
    gpu.addBody(hull(new Solver(), tetra(), 1, 0.5, [0, 3, 0]));
    // Once the device accepts it, the next enabled step succeeds
    f.state.refuse = () => false;
    gpu.params.deepestBoxWitness = true;
    gpu.step();
    assert.equal(narrowphase(gpu).module.code, vertices ? hullVertexContactsWGSL(makeBoxWitnessContactsWGSL(true, false), true) : makeBoxWitnessContactsWGSL(true, false));
    // A failure while a hull or native module replaces the active witness one leaves the active pipeline alone
    const active = narrowphase(gpu);
    f.state.refuse = (code) => code.includes(MARK) && code.includes('0x04000000u');
    assert.throws(() => gpu.ensureNativeSensors(), /refused/);
    assert.equal(narrowphase(gpu), active);
    gpu.destroy();
  }

  const custom = new GpuSolver3D(fakeDevice().device, scene(), { ...base, hulls: false, shaders: { contacts: contactsWGSL } });
  custom.params.deepestBoxWitness = true;
  assert.throws(() => custom.step(), /requires built-in contact shaders/);
  custom.params.deepestBoxWitness = false;
  custom.step();
  custom.destroy();
});
