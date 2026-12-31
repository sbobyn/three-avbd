// Opt-in particle contact margin (STE-3723, ../src/avbd3d/gpu/wgsl-particle-margin.ts) on a recording fake device
// (the pattern of tests/hull-vertices-variant.test.ts; no GPU, no shader compilation):
//   - the rewrite: absent, the code unchanged; on, every particle contacts variant (plain, hull, sensors, witness,
//     speculative, capsule) and both emitStaged variants have no default margin left and the pair margin instead;
//   - without the option no module a particle World makes holds the variant (the default Worlds' logs are pinned by
//     tests/capsule-variant.test.ts and the other variant tests);
//   - with it, every module that writes contacts holds it, through hulls, capsules, meshes, compounds, the witness
//     and speculative contacts;
//   - what the option refuses.
//   - the pair variant (particlePairMarginFraction, STE-3658 D5 slice 3, 2026-12-04): particleMarginFraction alone
//     is the text it was on main at fa8b99e (a pinned hash); pair alone, and both, hold their constants; a World
//     with it has every contacts writer with the pair margin and its other modules unchanged; its refusals.
// GPU behaviour is in tests-gpu/particle-margin.gpu.test.ts.

import assert from 'node:assert/strict';
import { beforeContactFixes } from './helpers/contact-text.ts';
import { test } from 'node:test';
import { GpuSolver3D } from '../src/avbd3d/gpu/solver.ts';
import { Particle, Rigid } from '../src/avbd3d/ref/body.ts';
import { Solver } from '../src/avbd3d/ref/solver.ts';
import { contactsWGSL, makeCapsuleContactsWGSL, makeParticleContactsWGSL } from '../src/avbd3d/gpu/wgsl-collision.ts';
import { makeEmitStagedWGSL } from '../src/avbd3d/gpu/wgsl-geometry.ts';
import { createHash } from 'node:crypto';
import { checkParticleMarginFraction, checkParticlePairMarginFraction, particleMarginWGSL } from '../src/avbd3d/gpu/wgsl-particle-margin.ts';
import { World } from '../src/lib/world.ts';
import { L_PARTS } from './helpers/compounds.ts';
import { gridMesh } from './helpers/meshes.ts';
import { beforeCapsuleHull } from './helpers/capsule-hull-text.ts';

type Any = any; // eslint-disable-line @typescript-eslint/no-explicit-any

const g = globalThis as Any;
g.GPUBufferUsage ??= { MAP_READ: 1, MAP_WRITE: 2, COPY_SRC: 4, COPY_DST: 8, INDEX: 16, VERTEX: 32, UNIFORM: 64, STORAGE: 128, INDIRECT: 256, QUERY_RESOLVE: 512 };
g.GPUShaderStage ??= { VERTEX: 1, FRAGMENT: 2, COMPUTE: 4 };
g.GPUMapMode ??= { READ: 1, WRITE: 2 };

const LIMITS = { maxBufferSize: 2 ** 30, maxStorageBufferBindingSize: 2 ** 30, maxComputeWorkgroupsPerDimension: 65535, minUniformBufferOffsetAlignment: 256, maxUniformBufferBindingSize: 65536 };
const MARK = 'fn particlePairMargin(';
const DEFAULT = '+ params.contactMargin';

/** The fake device of tests/hull-vertices-variant.test.ts, recording every module's code. */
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

const count = (code: string, part: string) => code.split(part).length - 1;
/** Modules that write contacts' C(x-): the contacts modules and emitStaged. */
const writesContacts = (code: string) => code.includes('fn narrowphase(') || code.includes('fn emitStaged(');

test('the rewrite: absent leaves the code, on replaces every default margin of every particle variant and emitStaged', () => {
  const variants: [string, number][] = [];
  for (const hulls of [false, true]) for (const sensors of [false, true]) for (const witness of [false, true]) for (const speculative of [false, true]) {
    variants.push([makeParticleContactsWGSL(hulls, sensors, witness, speculative), 2], [makeCapsuleContactsWGSL(hulls, sensors, witness, true, speculative), 2]);
  }
  variants.push([makeEmitStagedWGSL(false), 1], [makeEmitStagedWGSL(true), 1]);
  for (const [code, sites] of variants) {
    assert.equal(particleMarginWGSL(code, undefined, sites), code);
    assert.equal(count(code, DEFAULT), sites);
    const on = particleMarginWGSL(code, 0.1, sites);
    assert.equal(count(on, DEFAULT), 0);
    assert.equal(count(on, '+ particlePairMargin(a, b)'), sites);
    assert.equal(count(on, MARK), 1);
    assert.ok(on.includes('const PARTICLE_MARGIN_FRACTION = 0.10000000149011612;'));
  }
  assert.ok(particleMarginWGSL(makeEmitStagedWGSL(false), 1, 1).includes('const PARTICLE_MARGIN_FRACTION = 1.0;'));
  assert.throws(() => particleMarginWGSL(makeEmitStagedWGSL(false), 0.1, 2), /holds "\+ params.contactMargin" 1 times, 2 expected/);
});

/** Particle Worlds through the witness and speculative contacts, with a hull, a capsule, or a mesh and a compound (each refuses the others for now). */
async function particleWorld(options: { particleMarginFraction?: number; particlePairMarginFraction?: number }) {
  const f = fakeDevice();
  for (const kind of ['hull', 'capsule', 'mesh'] as const) {
    const world = await World.create({ device: f.device, maxBodies: 64, maxParticles: 16, ...options });
    world.addBox({ size: [10, 1, 10], position: [0, -0.5, 0], fixed: true });
    world.addBox({ size: [0.5, 0.5, 0.5], position: [0, 1, 0] });
    world.addParticles({ positions: [0, 2, 0, 0.1, 2, 0], radius: 0.02 });
    world.step();
    if (kind === 'capsule') world.addCapsule({ radius: 0.1, halfLength: 0.3, position: [1, 1, 0] });
    if (kind === 'hull') world.addHull({ points: [0, 0, 0, 0.4, 0, 0, 0, 0.4, 0, 0, 0, 0.4], position: [2, 1, 0] });
    world.step();
    world.solver.params.deepestBoxWitness = true;
    world.step();
    world.solver.params.deepestBoxWitness = false;
    world.particleContactDistance = 0.02;
    world.step();
    if (kind === 'mesh') {
      world.addStaticMesh(gridMesh(2, 2, 1), { position: [4, 0, 0] });
      world.step();
      world.addCompound({ parts: L_PARTS, position: [-2, 1, 0] });
      world.step();
    }
    world.destroy();
  }
  return f.modules;
}

test('off: a particle World compiles no module with the variant; on: every module that writes contacts holds it', async () => {
  const off = await particleWorld({});
  assert.deepEqual(off.filter((m) => m.includes(MARK)), []);
  const on = await particleWorld({ particleMarginFraction: 0.1 });
  const writers = on.filter(writesContacts);
  // The plain, hull, capsule, witness and speculative contacts modules, and emitStaged with and without compounds
  assert.ok(writers.length >= 6, `${writers.length} modules write contacts`);
  for (const code of writers) {
    assert.equal(count(code, DEFAULT), 0, 'no default margin left');
    assert.equal(count(code, MARK), 1);
  }
  assert.ok(writers.some((m) => m.includes('fn emitStaged(')), 'emitStaged was compiled');
  assert.ok(writers.some((m) => m.includes('fn capsulePair(')), 'a capsule contacts module was compiled');
  // The same Worlds' other modules are the same
  assert.deepEqual(on.filter((m) => !writesContacts(m)), off.filter((m) => !writesContacts(m)));
});

test('refusals: out of range, without particles, or with a custom contacts module', async () => {
  for (const bad of [0, -0.1, 1.5, Number.NaN, Infinity, '0.1']) {
    assert.throws(() => checkParticleMarginFraction(bad, 'x'), /particleMarginFraction is a number in \(0, 1\]/);
  }
  assert.equal(checkParticleMarginFraction(undefined, 'x'), undefined);
  assert.equal(checkParticleMarginFraction(1, 'x'), 1);
  const f = fakeDevice();
  await assert.rejects(World.create({ device: f.device, maxBodies: 4, particleMarginFraction: 0.1 }), /particleMarginFraction needs maxParticles/);
  await assert.rejects(World.create({ device: f.device, maxBodies: 4, maxParticles: 4, particleMarginFraction: 2 }), /World.create: particleMarginFraction is a number/);
  const ref = new Solver();
  new Rigid(ref, [10, 1, 10], 0, 0.5, [0, -0.5, 0]);
  assert.throws(() => new GpuSolver3D(f.device, ref, { spatialSort: false, bodyCapacity: 8, particleMarginFraction: 0.1 }), /particleMarginFraction needs a particle region/);
  new Particle(ref, 0.01, 0.01, [0, 1, 0]);
  assert.throws(() => new GpuSolver3D(f.device, ref, { spatialSort: false, bodyCapacity: 8, particleMarginFraction: 0.1, shaders: { contacts: contactsWGSL } }), /particleMarginFraction needs the built-in contact shaders/);
});

test('pair variant: particleMarginFraction alone matches its pinned shader text; pair alone and both', () => {
  const sites: [string, number][] = [[makeParticleContactsWGSL(false, false, false, false), 2], [makeCapsuleContactsWGSL(true, true, true, true, true), 2], [makeEmitStagedWGSL(true), 1]];
  const h = createHash('sha256');
  // (With the capsule code the module had before capsules met hulls, STE-4440)
  for (const [code, n] of sites) for (const f of [0.1, 0.5]) h.update(beforeContactFixes(beforeCapsuleHull(particleMarginWGSL(code, f, n))));
  // STE-4444, 2026-12-31. Compound emitStaged uses the shape origin for carried points. At aee7da8b: bf3d574a, 327a6100: e6264670.
  // Before storing the gap at 71731ee7: 93758eef.
  // Before that split (eb97b219, guarded reuse and local anchors): d236ef644f5160ab. At 7923f257: 123bfc11.
  assert.equal(h.digest('hex').slice(0, 16), 'd1cf91ea6ed697c8');
  for (const [code, n] of sites) {
    assert.equal(particleMarginWGSL(code, undefined, n, undefined), code);
    const pair = particleMarginWGSL(code, undefined, n, 0.1);
    assert.equal(count(pair, DEFAULT), 0);
    assert.equal(count(pair, '+ particlePairMargin(a, b)'), n);
    assert.equal(count(pair, MARK), 1);
    assert.ok(pair.includes('const PARTICLE_PAIR_MARGIN_FRACTION = 0.10000000149011612;'));
    assert.ok(!pair.includes('PARTICLE_MARGIN_FRACTION ='), 'pair alone: particle–rigid pairs keep contactMargin');
    const both = particleMarginWGSL(code, 0.5, n, 0.1);
    assert.equal(count(both, MARK), 1);
    assert.ok(both.includes('const PARTICLE_PAIR_MARGIN_FRACTION = 0.10000000149011612;') && both.includes('const PARTICLE_MARGIN_FRACTION = 0.5;'));
  }
});

test('pair variant in a World: every contacts writer holds it, every other module is the same; refusals', async () => {
  const off = await particleWorld({});
  const on = await particleWorld({ particlePairMarginFraction: 0.1 });
  const writers = on.filter(writesContacts);
  assert.ok(writers.length >= 6, `${writers.length} modules write contacts`);
  for (const code of writers) {
    assert.equal(count(code, DEFAULT), 0, 'no default margin left');
    assert.ok(code.includes('PARTICLE_PAIR_MARGIN_FRACTION'));
  }
  assert.deepEqual(on.filter((m) => !writesContacts(m)), off.filter((m) => !writesContacts(m)));
  for (const bad of [0, -0.1, 1.5, Number.NaN, '0.1']) assert.throws(() => checkParticlePairMarginFraction(bad, 'x'), /particlePairMarginFraction is a number in \(0, 1\]/);
  const f = fakeDevice();
  await assert.rejects(World.create({ device: f.device, maxBodies: 4, particlePairMarginFraction: 0.1 }), /particlePairMarginFraction needs maxParticles/);
  await assert.rejects(World.create({ device: f.device, maxBodies: 4, maxParticles: 4, particlePairMarginFraction: 2 }), /World.create: particlePairMarginFraction is a number/);
});
