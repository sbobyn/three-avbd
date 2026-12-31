// Particle collision's host side (docs/DEFORMABLES_DESIGN.md §5, D1-5), on a recording fake device
// (the pattern of tests/gpu-particles.test.ts; no GPU, no shader compilation):
//   - a solver without a particle region makes, writes, compiles and dispatches exactly what
//     origin/main (1ec39b9) did: SHA-256 fingerprints of the whole recorded log, taken there;
//   - with a region: the particle variants of the broadphase, contacts (plain, hull, native-sensor,
//     box-witness) and particle primal modules, the collision dispatch over the block slots, and
//     no layout past eight storage buffers (nine for the hull contacts path, as before).
// GPU behaviour is in tests-gpu/particle-collision.gpu.test.ts.

import assert from 'node:assert/strict';
import { beforeContactFixes } from './helpers/contact-text.ts';
import { createHash } from 'node:crypto';
import { test } from 'node:test';
import { GpuSolver3D, type GpuSolverOptions } from '../src/avbd3d/gpu/solver.ts';
import { hullVertexContactsWGSL } from '../src/avbd3d/gpu/wgsl-hull-vertices.ts';
import { stabilityParticlesWGSL } from '../src/avbd3d/gpu/wgsl-stability.ts';
import {
  broadphaseWGSL, contactsHullWGSL, contactsWGSL, makeBoxWitnessContactsWGSL, makeBroadphaseWGSL, makeParticleContactsWGSL, nativeSensorContactsHullWGSL, nativeSensorContactsWGSL, sensorProofContactsWGSL,
} from '../src/avbd3d/gpu/wgsl-collision.ts';
import { makeParticleSolveWGSL, particleSolveWGSL } from '../src/avbd3d/gpu/wgsl-particles.ts';
import { Particle, Rigid } from '../src/avbd3d/ref/body.ts';
import { DistanceConstraint, Joint, Spring } from '../src/avbd3d/ref/forces.ts';
import { Solver } from '../src/avbd3d/ref/solver.ts';
import { convexHull, hull, sphere } from '../src/avbd3d/shapes.ts';

type Any = any; // eslint-disable-line @typescript-eslint/no-explicit-any

const g = globalThis as Any;
g.GPUBufferUsage ??= { MAP_READ: 1, MAP_WRITE: 2, COPY_SRC: 4, COPY_DST: 8, INDEX: 16, VERTEX: 32, UNIFORM: 64, STORAGE: 128, INDIRECT: 256, QUERY_RESOLVE: 512 };
g.GPUShaderStage ??= { VERTEX: 1, FRAGMENT: 2, COMPUTE: 4 };
g.GPUMapMode ??= { READ: 1, WRITE: 2 };

const LIMITS = { maxBufferSize: 2 ** 30, maxStorageBufferBindingSize: 2 ** 30, maxComputeWorkgroupsPerDimension: 65535, minUniformBufferOffsetAlignment: 256, maxUniformBufferBindingSize: 65536 };

/** Logs every buffer, write (with its bytes), module, layout, pipeline, clear and dispatch. */
function fakeDevice(storage = 8) {
  const log: string[] = [];
  const layouts: { label: string; entries: GPUBindGroupLayoutEntry[] }[] = [];
  const pipelines: { entryPoint: string; code: string; layouts: unknown[] }[] = [];
  const state = { refuse: (_code: string): boolean => false };
  const bytes = (data: Any, dOff = 0, size?: number) => {
    const unit = ArrayBuffer.isView(data) ? (data as Any).BYTES_PER_ELEMENT ?? 1 : 1;
    const u = ArrayBuffer.isView(data) ? new Uint8Array(data.buffer, data.byteOffset, data.byteLength) : new Uint8Array(data);
    return u.slice(dOff * unit, size === undefined ? undefined : (dOff + size) * unit);
  };
  const pass = {
    setPipeline: (p: Any) => log.push(`pipe ${p.entryPoint}`),
    setBindGroup: (i: number) => log.push(`group ${i}`),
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
      if (state.refuse(d.compute.module.code)) throw new Error('fake: pipeline refused');
      log.push(`pipeline ${d.label} ${d.compute.entryPoint}`);
      pipelines.push({ entryPoint: d.compute.entryPoint, code: d.compute.module.code, layouts: d.layout?.bindGroupLayouts ?? [] });
      return { label: d.label, entryPoint: d.compute.entryPoint, module: d.compute.module, getBindGroupLayout: () => ({}) };
    },
    createBindGroup: () => ({}),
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
  return { device: device as GPUDevice, log, layouts, pipelines, state };
}

const sha = (text: string): string => createHash('sha256').update(beforeContactFixes(text)).digest('hex');
const tetra = () => convexHull(new Float32Array([0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1]))!;

/** Rigid bodies only: a ground, three boxes, a sphere, a joint, a spring and a world joint. */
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

/** Each rigid-only scenario's whole recorded log: what origin/main made, wrote, compiled and dispatched. */
const rigidScenarios: Record<string, (extra?: GpuSolverOptions) => string[]> = {
  // 8 storage buffers: no hull narrowphase; three steps through the dense colours, the sparse tail and fixed colours
  plain: (extra = {}) => {
    const f = fakeDevice(8);
    // clashFallback: 'serial': this pins the pre-2026-12-06 default (lead's ruling, 2026-12-06, STE-3768)
    const gpu = new GpuSolver3D(f.device, rigidScene(), { clashFallback: 'serial', spatialSort: false, ...extra });
    gpu.step();
    gpu.fuseSparseColors = true;
    gpu.colorCap = 20;
    gpu.step();
    gpu.fixedColors = gpu.sequentialColors();
    gpu.step({ reuseManifolds: true });
    return f.log;
  },
  // 9 storage buffers: a hull arrives, then native sensors, then the box witness on and off
  variants: (extra = {}) => {
    const f = fakeDevice(9);
    // clashFallback: 'serial': this pins the pre-2026-12-06 default (lead's ruling, 2026-12-06, STE-3768)
    const gpu = new GpuSolver3D(f.device, rigidScene(), { clashFallback: 'serial', spatialSort: false, hulls: true, ...extra });
    gpu.step();
    gpu.addBody(hull(new Solver(), tetra(), 1, 0.5, [0, 3, 0]));
    gpu.step();
    gpu.ensureNativeSensors();
    gpu.step();
    gpu.params.deepestBoxWitness = true;
    gpu.step();
    gpu.params.deepestBoxWitness = false;
    gpu.step();
    return f.log;
  },
  // A distance element between two rigid bodies (no particle): the D1-4 rigid variant
  distance: (extra = {}) => {
    const ref = rigidScene();
    new DistanceConstraint(ref, ref.bodies[1], ref.bodies[3], [0, 0, 0], [0, 0, 0], 500);
    const f = fakeDevice(8);
    // clashFallback: 'serial': this pins the pre-2026-12-06 default (lead's ruling, 2026-12-06, STE-3768)
    const gpu = new GpuSolver3D(f.device, ref, { clashFallback: 'serial', spatialSort: false, ...extra });
    gpu.step();
    gpu.step();
    return f.log;
  },
};

/** SHA-256 of each scenario's log joined by newlines, and its length, taken on origin/main at 1ec39b9. */
const MAIN_FINGERPRINTS: Record<string, [string, number]> = {
  plain: ['520f50735454308d293957a430664806165cdd0ae7582287e2c9f8bc92c3e8b1', 1150], // until 2026-12-30 (STE-3003, scan pipelines once per device): 21d32d59a89e5a28e9be22bf821bd5ac3a6783f2ef6ca3be60197e7117175952, 1162 // until 2026-12-08 (STE-3768, pending colour search): 5583dd8768834320bfda432547d1142aa26d89b7722f485aca8d0a91187c05ec // until 2026-12-06 (STE-3768, adjacency sort): 95b20a8a543290594c22a325f70b7e17798f098b313b3275b46f37106693cbb8
  variants: ['3c176014408ca147ee8ba691143720a22730f2cbb015d8dfb2b07b14f7791c50', 1835], // until 2026-12-30 (STE-3003, scan pipelines once per device): c59e36b92c8188fbbf2ca902693963fb4e634384b5cccaaf6c8f007abf8186b6, 1851 // until 2026-12-08 (STE-3768, pending colour search): b8efe2b16a65a169d4629589f9aed0ce064e90aa8d748d444e93d481a4ad9cd1 // until 2026-12-06 (STE-3768, adjacency sort): 2c5ca21ed14ca5b1b9e1d125726a44f6e48ef99b7cc1df583f9095d892f3fa30
  distance: ['231087511f0704f91ebdd29df52b9f38d8bc7425da2a8620e5054f4af0a96f6a', 784], // until 2026-12-30 (STE-3003, scan pipelines once per device): 0d6907b6f01aaa9d8f2605e28e45539ab69d95d996d6af601b4e5f5a25490cf6, 796 // until 2026-12-08 (STE-3768, pending colour search): ee8de5db28c23ca4404e975453455a821299107ae433a6fb30dc155d1c6b5c8f // until 2026-12-06 (STE-3768, adjacency sort): 50e383d47c76e2e3f22c4c5f1372e35aa5588823335dc4e6af0d3250cc6bca54
};

/**
 * 2026-12-04, lead-authorised: update guard and hull vertex contacts on by default, STE-3702. MAIN_FINGERPRINTS are
 * now those of the update guard's and hull vertex contacts' opt-outs (OPT_OUT, asserted to reproduce them exactly);
 * these are the default solver's, whose solve modules hold the guard's lines and whose hull contacts modules the
 * vertex rows. The two module-text tests below assert the opt-out's texts as before and the default's as their
 * variants (stabilityParticlesWGSL, hullVertexContactsWGSL).
 */
const OPT_OUT: GpuSolverOptions = { stability: { updateGuard: false }, hullVertexContacts: false };
const DEFAULT_FINGERPRINTS: Record<string, [string, number]> = {
  plain: ['f85757b7323c95d18a6c778b2ffad4feb340d0d578b3362137d76a791aba4ed8', 1150], // until 2026-12-30 (STE-3003, scan pipelines once per device): 33a26baa336bf2b3c1f3c38b807fd878b4d5e438faa5610aa2318c9d91940d0b, 1162 // until 2026-12-08 (STE-3768, pending colour search): 448a03328e22aaf562cae14e09e581655bed9d5802c31827c0b0fc3602bd1a9c // until 2026-12-06 (STE-3768, adjacency sort): 08ae5d01cac2fd964826c25578ec05f6c1d2192a7f6e09de88f0767cb178b1ff
  variants: ['97779cf5cf3d93d80de9aa43ff1224868ef634c9920bdbc04fa636e68e961c0e', 1835], // until 2026-12-30 (STE-3003, scan pipelines once per device): 2aa08707d6e26cb85b1a8679675b24569a148a444501b6952596c6fbb2010ab4, 1851 // until 2026-12-08 (STE-3768, pending colour search): 7668023b3adfa0618b0d79436d9d262171dbc019f04c8f6167455182b8d3c814 // until 2026-12-06 (STE-3768, adjacency sort): 1babc3fbe88cdf7c86a8e8ebc1044f10f877c3452ad0fdfd986a80355dba0038
  distance: ['073b43855838727cf0c6c50e304c714bc106e0da20a94ffd1b0c4a838e91479b', 784], // until 2026-12-30 (STE-3003, scan pipelines once per device): 05acb0fbe91aaa36393db808214c4a2fb444ff541087af21d8e6d700cb2fa5b1, 796 // until 2026-12-08 (STE-3768, pending colour search): 5ed79361f77f61aff9498533bdc67667a52de5e11b5e42ce6511d6e31a6404f5 // until 2026-12-06 (STE-3768, adjacency sort): 2d60dbd1eec2fe228457536f71ebd4cc8b2190f9c41502cf7689672f705bc285
};

test('a solver without a particle region makes, writes, compiles and dispatches what origin/main did', () => {
  for (const [name, run] of Object.entries(rigidScenarios)) {
    const log = run(OPT_OUT);
    assert.deepEqual(run(OPT_OUT), log, `${name}: deterministic`);
    assert.deepEqual([sha(log.join('\n')), log.length], MAIN_FINGERPRINTS[name], name);
    assert.ok(!log.some((l) => l.includes('SHAPE_PARTICLE')), `${name}: no particle code in any module`);
    const plain = run();
    assert.deepEqual(run(), plain, `${name}, default: deterministic`);
    assert.deepEqual([sha(plain.join('\n')), plain.length], DEFAULT_FINGERPRINTS[name], `${name}, default`);
    assert.ok(!plain.some((l) => l.includes('SHAPE_PARTICLE')), `${name}, default: no particle code in any module`);
  }
});

/** The rigid scene with three particles above the ground, one on an element to a box. */
function particleScene(): Solver {
  const ref = rigidScene();
  const p = [0, 1, 2].map((i) => new Particle(ref, 1, 0.05, [i * 0.3, -1, 0.2]));
  new DistanceConstraint(ref, ref.bodies[1], p[0], [0, 0, 0], [0, 0, 0], null);
  return ref;
}

const narrowphase = (gpu: GpuSolver3D): Any => (gpu as Any).collision.pipes.narrowphase;
const code = (gpu: GpuSolver3D, entry: string): string => {
  const pipeline = entry === 'primalParticles' ? (gpu as Any).solve.primalPasses[1].pipeline : (gpu as Any).collision.pipes[entry];
  return pipeline.module.code;
};

test('the particle variants are text added to the default modules, never in them', () => {
  // Rigid-only text is what main had (hashes pinned in sensor-preparation and box-witness-variant tests)
  assert.ok(![broadphaseWGSL, contactsWGSL, contactsHullWGSL, nativeSensorContactsWGSL, nativeSensorContactsHullWGSL, sensorProofContactsWGSL].some((c) => c.includes('SHAPE_PARTICLE')));
  assert.equal(makeBroadphaseWGSL(false), broadphaseWGSL);
  const broad = makeBroadphaseWGSL(true);
  assert.match(broad, /s\.sphere = bodies\[i\]\.angVel\.w == SHAPE_SPHERE \|\| bodies\[i\]\.angVel\.w == SHAPE_PARTICLE;/);
  assert.match(broad, /if \(bodies\[j\]\.angVel\.w == SHAPE_PARTICLE && bodies\[P\.index\]\.angVel\.w == SHAPE_PARTICLE\) \{ return; \}/);
  // Every combination of the other variants: the default text plus the particle shape test
  for (const hulls of [false, true]) for (const sensors of [false, true]) for (const witness of [false, true]) {
    const particle = makeParticleContactsWGSL(hulls, sensors, witness);
    const plain = witness ? makeBoxWitnessContactsWGSL(hulls, sensors) : hulls ? (sensors ? nativeSensorContactsHullWGSL : contactsHullWGSL) : sensors ? nativeSensorContactsWGSL : contactsWGSL;
    const stripped = particle
      .replace('\nconst SHAPE_PARTICLE = -1.0;', '')
      .replaceAll(/ \|\| bodies\[[ab]\]\.angVel\.w == SHAPE_PARTICLE/g, '');
    assert.equal(stripped, plain, `hulls ${hulls}, sensors ${sensors}, witness ${witness}`);
    assert.equal(particle.split('SHAPE_PARTICLE').length - 1, 3, 'the constant and the two shape tests');
  }
  // The particle primal: the sensor guard only in its sensor variant
  assert.equal(particleSolveWGSL, makeParticleSolveWGSL(false));
  assert.ok(!particleSolveWGSL.includes('0x04000000u'));
  assert.ok(makeParticleSolveWGSL(true).includes('(contacts[mf.ids.z].key & 0x04000000u) != 0u'));
  for (const c of [particleSolveWGSL, makeParticleSolveWGSL(true)]) assert.ok(c.includes('fn addParticleContacts(') && c.includes('fn evalContact('));
});

test('a particle solver compiles the particle variant of every collision module it uses, at 8 and 9 storage buffers', () => {
  // With OPT_OUT the texts this test asserted before 2026-12-04 (STE-3702, above); by default their variants
  for (const optOut of [true, false]) {
    const sp = (c: string) => (optOut ? c : stabilityParticlesWGSL(c, { updateGuard: true }));
    const hv = (c: string, hull: boolean) => (optOut || !hull ? c : hullVertexContactsWGSL(c, true));
    for (const storage of [8, 9]) {
      const hulls = storage === 9;
      const f = fakeDevice(storage);
      // clashFallback: 'serial': this pins the pre-2026-12-06 default (lead's ruling, 2026-12-06, STE-3768)
      const gpu = new GpuSolver3D(f.device, particleScene(), { clashFallback: 'serial', spatialSort: false, hulls, ...(optOut ? OPT_OUT : {}) });
      assert.equal(code(gpu, 'findPairs'), makeBroadphaseWGSL(true));
      assert.equal(code(gpu, 'narrowphase'), makeParticleContactsWGSL(false, false, false));
      assert.equal(code(gpu, 'reuseManifolds'), makeParticleContactsWGSL(false, false, false));
      assert.equal(code(gpu, 'primalParticles'), sp(particleSolveWGSL));
      gpu.step();
      if (hulls) {
        gpu.addBody(hull(new Solver(), tetra(), 1, 0.5, [0, 3, 0]));
        assert.equal(code(gpu, 'narrowphase'), hv(makeParticleContactsWGSL(true, false, false), true), 'the hull narrowphase');
      }
      gpu.params.deepestBoxWitness = true;
      gpu.step();
      assert.equal(code(gpu, 'narrowphase'), hv(makeParticleContactsWGSL(hulls, false, true), hulls), 'the witness');
      gpu.ensureNativeSensors();
      assert.equal(code(gpu, 'narrowphase'), hv(makeParticleContactsWGSL(hulls, true, true), hulls), 'native sensors with the witness');
      assert.equal(code(gpu, 'primalParticles'), sp(makeParticleSolveWGSL(true)), 'the sensor particle primal');
      gpu.params.deepestBoxWitness = false;
      gpu.step();
      assert.equal(code(gpu, 'narrowphase'), hv(makeParticleContactsWGSL(hulls, true, false), hulls), 'native sensors');
      // No rigid-only collision module among the ones a particle solver made
      const modules = f.log.filter((l) => l.startsWith('module ')).map((l) => l.slice(7));
      assert.ok(!modules.includes(broadphaseWGSL) && !modules.includes(contactsWGSL) && !modules.includes(contactsHullWGSL));
      for (const l of f.layouts) {
        const n = l.entries.filter((e) => e.buffer && e.buffer.type !== 'uniform').length;
        assert.ok(n <= 8 || (l.label === 'contacts 3d' && hulls && n === 9), `${l.label}: ${n} storage buffers`);
      }
      gpu.destroy();
    }
    // The sensor proof (no hulls): its contact key in the contacts module and the guard in primalParticles
    // clashFallback: 'serial': this pins the pre-2026-12-06 default (lead's ruling, 2026-12-06, STE-3768)
    const proof = new GpuSolver3D(fakeDevice(8).device, particleScene(), { clashFallback: 'serial', spatialSort: false, hulls: false, sensorProof: true, ...(optOut ? OPT_OUT : {}) });
    assert.equal(code(proof, 'narrowphase'), makeParticleContactsWGSL(false, true, false));
    assert.equal(code(proof, 'primalParticles'), sp(makeParticleSolveWGSL(true)));
    proof.destroy();
  }
});

test('a particle solver dispatches collision over every block slot', () => {
  const f = fakeDevice(8);
  const gpu = new GpuSolver3D(f.device, particleScene(), { spatialSort: false });
  f.log.length = 0;
  gpu.step();
  const groups = Math.ceil(gpu.blockSlots / 64);
  assert.ok(groups > Math.ceil(gpu.bodyCount / 64));
  for (const entry of ['updateRefs', 'gridCount', 'gridScatter', 'findPairs']) {
    const at = f.log.indexOf(`pipe ${entry}`);
    assert.ok(at >= 0, entry);
    assert.equal(f.log[at + 2], `d ${groups}`, entry);
  }
  gpu.destroy();
});

test('particles: failed variant builds leave the solver as it was; a caller\'s contacts module or a collision backend is refused', () => {
  // With OPT_OUT the texts this test asserted before 2026-12-04 (STE-3702, above); by default the particle primal's variant
  for (const optOut of [true, false]) {
    const f = fakeDevice(9);
    // clashFallback: 'serial': this pins the pre-2026-12-06 default (lead's ruling, 2026-12-06, STE-3768)
    const gpu = new GpuSolver3D(f.device, particleScene(), { clashFallback: 'serial', spatialSort: false, hulls: true, ...(optOut ? OPT_OUT : {}) });
    const plain = narrowphase(gpu);
    const particlePrimal = (gpu as Any).solve.primalPasses[1].pipeline;
    gpu.step();
    // The witness module refused: the step throws, the plain particle narrowphase stays
    f.state.refuse = (c) => c.includes('BOX_DEPTH_WITNESS_FEATURE');
    gpu.params.deepestBoxWitness = true;
    assert.throws(() => gpu.step(), /refused/);
    assert.equal(narrowphase(gpu), plain);
    gpu.params.deepestBoxWitness = false;
    // The sensor particle primal refused: native sensors are not activated, nothing is adopted
    f.state.refuse = (c) => c.includes('fn primalParticles(') && c.includes('0x04000000u');
    assert.throws(() => gpu.ensureNativeSensors(), /refused/);
    assert.equal(gpu.nativeSensorsActive, false);
    assert.equal(narrowphase(gpu), plain);
    assert.equal((gpu as Any).solve.primalPasses[1].pipeline, particlePrimal);
    // Once accepted, both work
    f.state.refuse = () => false;
    gpu.ensureNativeSensors();
    assert.equal(code(gpu, 'primalParticles'), optOut ? makeParticleSolveWGSL(true) : stabilityParticlesWGSL(makeParticleSolveWGSL(true), { updateGuard: true }));
    gpu.params.deepestBoxWitness = true;
    gpu.step();
    assert.equal(code(gpu, 'narrowphase'), makeParticleContactsWGSL(false, true, true));
    gpu.destroy();
  }

  const device = fakeDevice(8).device;
  assert.throws(() => new GpuSolver3D(device, particleScene(), { shaders: { contacts: contactsWGSL } }), /custom contacts module \(shaders\.contacts\) does not collide particles/);
  const solver = new GpuSolver3D(device, particleScene());
  assert.throws(() => solver.setCollisionBackend({ prepare() {}, encode() {}, destroy() {} } as Any), /collision backends are refused with a particle region/);
  solver.destroy();
});
