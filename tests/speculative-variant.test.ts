// Speculative particle contacts (STE-3655, D2-5, docs/SKELETON_COUPLING_DESIGN.md §3.4) on a recording fake
// device (the pattern of tests/capsule-variant.test.ts; no GPU, no shader compilation):
//   - a World or solver that never sets particleContactDistance (or sets it to 0) makes, writes, compiles
//     and dispatches exactly what origin/main (caf203c) did: SHA-256 fingerprints of the whole recorded log
//     of particle scenarios with capsules, kinematic proxies, targets and pins, taken there before any
//     speculative code existed;
//   - the speculative broadphase and contacts variants are compiled only when the distance is set above 0
//     in a solver with particles, carry the distance in Params.up.w, pad the grid cells, and add no binding;
//   - what the option refuses.
// GPU behaviour is in tests-gpu/speculative-particles.gpu.test.ts.

import { beforeProjection } from './helpers/contact-text.ts';
import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { test } from 'node:test';
import { GpuSolver3D } from '../src/avbd3d/gpu/solver.ts';
import { makeBroadphaseWGSL, makeCapsuleContactsWGSL, makeParticleContactsWGSL } from '../src/avbd3d/gpu/wgsl-collision.ts';
import { Particle, Rigid } from '../src/avbd3d/ref/body.ts';
import { Capsule } from '../src/avbd3d/ref/capsule.ts';
import { Solver } from '../src/avbd3d/ref/solver.ts';
import { World, type WorldOptions } from '../src/lib/world.ts';
import { INDIRECT } from './helpers/dispatch.ts';

type Any = any; // eslint-disable-line @typescript-eslint/no-explicit-any

const g = globalThis as Any;
g.GPUBufferUsage ??= { MAP_READ: 1, MAP_WRITE: 2, COPY_SRC: 4, COPY_DST: 8, INDEX: 16, VERTEX: 32, UNIFORM: 64, STORAGE: 128, INDIRECT: 256, QUERY_RESOLVE: 512 };
g.GPUShaderStage ??= { VERTEX: 1, FRAGMENT: 2, COMPUTE: 4 };
g.GPUMapMode ??= { READ: 1, WRITE: 2 };

const LIMITS = { maxBufferSize: 2 ** 30, maxStorageBufferBindingSize: 2 ** 30, maxComputeWorkgroupsPerDimension: 65535, minUniformBufferOffsetAlignment: 256, maxUniformBufferBindingSize: 65536 };
const sha = (text: string): string => createHash('sha256').update(beforeProjection(text)).digest('hex');

/** Logs every buffer, write (with its bytes), module, layout, pipeline, bind group, clear and dispatch. */
function fakeDevice(storage = 8) {
  const log: string[] = [];
  const modules: string[] = [];
  const writes: { label: string; offset: number; bytes: Uint8Array }[] = [];
  const bytes = (data: Any, dOff = 0, size?: number) => {
    const unit = ArrayBuffer.isView(data) ? (data as Any).BYTES_PER_ELEMENT ?? 1 : 1;
    const u = ArrayBuffer.isView(data) ? new Uint8Array(data.buffer, data.byteOffset, data.byteLength) : new Uint8Array(data);
    return u.slice(dOff * unit, size === undefined ? undefined : (dOff + size) * unit);
  };
  const pass = {
    setPipeline: (p: Any) => log.push(`pipe ${p.entryPoint}`),
    setBindGroup: (i: number) => log.push(`group ${i}`),
    dispatchWorkgroups: (x: number, y?: number) => log.push(`d ${x}${y === undefined ? '' : ` ${y}`}`),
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
        const written = bytes(data, dOff, size);
        writes.push({ label: b.label, offset: off, bytes: written });
        log.push(`w ${b.label} @${off} ${[...written].join(',')}`);
      },
      submit() {},
      onSubmittedWorkDone: () => Promise.resolve(),
    },
    createBuffer(d: GPUBufferDescriptor) {
      log.push(`buf ${d.label} ${d.size} ${d.usage}`);
      return { label: d.label ?? '', size: d.size, usage: d.usage, destroy() {}, getMappedRange: () => new ArrayBuffer(d.size), unmap() {}, mapAsync: () => new Promise(() => undefined) };
    },
    createBindGroupLayout: (d: Any) => (log.push(`layout ${d.label} ${JSON.stringify(d.entries)}`), { label: d.label ?? '', entries: [...d.entries] }),
    createPipelineLayout: (d: Any) => ({ bindGroupLayouts: [...d.bindGroupLayouts] }),
    createShaderModule: (d: Any) => (log.push(`module ${d.code}`), modules.push(d.code), { code: d.code }),
    createComputePipeline: (d: Any) => {
      log.push(`pipeline ${d.label} ${d.compute.entryPoint}`);
      return { label: d.label, entryPoint: d.compute.entryPoint, module: d.compute.module, getBindGroupLayout: () => ({}) };
    },
    createBindGroup: (d: Any) => (log.push(`bind ${d.label ?? ''}`), {}),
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
  return { device: device as GPUDevice, log, modules, writes };
}

/** A 4 x 4 sheet in the x-y plane at z, 5 cm apart, flat x, y, z. */
const sheet = (z: number) => {
  const out: number[] = [];
  for (let j = 0; j < 4; j++) for (let i = 0; i < 4; i++) out.push(i * 0.05, 1 + j * 0.05, z);
  return out;
};

/**
 * A particle World's life with fast proxies and no speculative distance: a ground box, a fixed capsule
 * driven by a target, a fixed box moved by moveTo, a hanging sheet with distance constraints and a pinned
 * row, sweeps through it at 3 m/s, reusing and plain steps, a removal and a reuse of its slot.
 */
async function sweptSheetWorld(storage: number, extra: Partial<WorldOptions>) {
  const f = fakeDevice(storage);
  // clashFallback: 'serial': this pins the pre-2026-12-06 default (lead's ruling, 2026-12-06, STE-3768)
  const world = await World.create({ clashFallback: 'serial', device: f.device, maxBodies: 32, maxParticles: 64, maxTargets: 4, ...extra });
  world.addBox({ size: [10, 1, 10], position: [0, -0.5, 0], fixed: true });
  const capsule = world.addCapsule({ radius: 0.04, halfLength: 0.15, position: [0.075, 1.075, -0.5], fixed: true })!;
  const paddle = world.addBox({ size: [0.1, 0.4, 0.1], position: [0.075, 1.075, 0.5], fixed: true })!;
  const target = world.addTarget({ position: [0.075, 1.075, -0.5] })!;
  target.drive(capsule);
  const set = world.addParticles({ positions: sheet(0), radius: 0.01 })!;
  const edges: [number, number][] = [];
  for (let j = 0; j < 4; j++) for (let i = 0; i < 4; i++) {
    if (i < 3) edges.push([4 * j + i, 4 * j + i + 1]);
    if (j < 3) edges.push([4 * j + i, 4 * j + i + 4]);
  }
  world.addDistanceConstraints(set, edges, { stiffness: 'hard' });
  const hook = world.addTarget({ position: [0, 1.15, 0] })!;
  world.attach(set, [12, 13, 14, 15], hook, { stiffness: 'pin' });
  world.step();
  for (let k = 1; k <= 4; k++) {
    target.set({ position: [0.075, 1.075, -0.5 + 0.05 * k] });
    paddle.moveTo([0.075, 1.075, 0.5 - 0.05 * k]);
    world.update(1 / 60);
  }
  world.update(3 / 60);
  world.step({ reuseManifolds: true });
  paddle.remove();
  world.addBox({ size: [0.1, 0.1, 0.1], position: [0, 2, 0] });
  world.update(2 / 60);
  world.destroy();
  return f;
}

/** The same through the solver alone: a reference scene (z-up) with a capsule, a box, a sphere and particles. */
function sweptSheetSolver(storage: number, extra: object = {}) {
  const f = fakeDevice(storage);
  const ref = new Solver();
  new Rigid(ref, [10, 10, 1], 0, 0.5, [0, 0, -0.5]);
  new Capsule(ref, 0.04, 0.15, 0, 0.5, [0, -0.3, 1]);
  new Rigid(ref, [0.1, 0.1, 0.4], 0, 0.5, [0, 0.3, 1]);
  new Rigid(ref, [0.2, 0.2, 0.2], 1, 0.5, [1, 0, 0.1]);
  for (let i = 0; i < 8; i++) new Particle(ref, 0.01, 0.01, [i * 0.03, 0, 1], [0, 0, 0], 0.4);
  // clashFallback: 'serial': this pins the pre-2026-12-06 default (lead's ruling, 2026-12-06, STE-3768)
  const gpu = new GpuSolver3D(f.device, ref, { clashFallback: 'serial', spatialSort: false, ...extra });
  for (let k = 0; k < 3; k++) gpu.step();
  gpu.step({ reuseManifolds: true });
  gpu.destroy();
  return f;
}

const WORLDS: Record<string, [number, Partial<WorldOptions>]> = {
  'swept sheet, 8 storage buffers': [8, {}],
  'swept sheet, 9 storage buffers (native hulls)': [9, {}],
};

/**
 * SHA-256 of each scenario's log joined by newlines, and its length, taken on origin/main at 2027347 (this
 * file run against main's code, without the option's changes). First pinned at caf203c; main's contact
 * overflow guard (STE-3695, on by default) then changed what a default World makes and dispatches, so the
 * World rows were taken again from main when it was merged in (caf203c: 000fc6fc…17aa and db79aefd…34ea,
 * 6677 each). The solver row is the same at both.
 */
const MAIN_FINGERPRINTS: Record<string, [string, number]> = {
  'swept sheet, 8 storage buffers': ['4c7df398fe79baeca2fdc720650faf09b5909b6cdec56e75c1df7c12ac8fd07b', 6804], // until 2026-12-30 (STE-3003, scan pipelines once per device): 6ab99e1ca3a5b45d096ed5922eccfa01236f4cbc2c9577e7316e94302b12bd9a, 6824 // until 2026-12-08 (STE-3773, moving support default): 7268fb80ac98cc613088ea3af5cee3ee66cbcb7eef116c870ad13d2d182cdbc9, 6820 // until 2026-12-08 (STE-3768, pending colour search): b9b88ace562f8a34f16f9a11ed1e3c582d24029c01dd2654264482533d2bab09 // until 2026-12-06 (STE-3768, adjacency sort): 41dadcaee91529ec6150aae9e20af54b248975acda4a3eb39cb9a694990e5c64
  'swept sheet, 9 storage buffers (native hulls)': ['366e41a98901a71f7fa47df0e2b762b7dbe6ebc22197bfcdb3a71111e90704b0', 6804], // until 2026-12-30 (STE-3003, scan pipelines once per device): f490148d076ea4089a7dbaf5bdf4bce088314b2d0cf8b5e47d22461450688cfc, 6824 // until 2026-12-08 (STE-3773, moving support default): cc981b30affd8ee577a3695ba10bf6c86f20021c81bcaf664f5b2c6a0d753016, 6820 // until 2026-12-08 (STE-3768, pending colour search): 5f356352d8a6a402370430df477525c01adf562c93b3bebcb6fec3445f34fd30 // until 2026-12-06 (STE-3768, adjacency sort): 39a66c06764aa29c71bad9152737e35a8b3c6b6f82698f5d89d3c0ac96892244
  'solver with particles, 8 storage buffers': ['fc48a644bcfcec0a1fdae80143a9018915fb3fcd8053de51a9d36603019def06', 2374], // until 2026-12-30 (STE-3003, scan pipelines once per device): 65ee7ef6e0ba79b01d836b1511604187479cff19ada83d1cbbbf08b4a39e52d4, 2382 // until 2026-12-08 (STE-3768, pending colour search): 62d2cb6d5895c53ff32066080e744711211aeec4238a8b1f71028393cc8f07dd // until 2026-12-06 (STE-3768, adjacency sort): 250ab37285b12e7699cf474e1138389656478e222532d0cac3c78a15429436ea
};

/**
 * 2026-12-04, lead-authorised: update guard and hull vertex contacts on by default, STE-3702. MAIN_FINGERPRINTS are
 * now those of the update guard's and hull vertex contacts' opt-outs (OPT_OUT, asserted to reproduce them exactly);
 * these are the default World's and solver's, whose solve and particle modules hold the guard's lines.
 */
const OPT_OUT = { stability: { updateGuard: false }, hullVertexContacts: false };
const DEFAULT_FINGERPRINTS: Record<string, [string, number]> = {
  'swept sheet, 8 storage buffers': ['c151816cfb823716c6d7c8aa131e8ba0ead2cc0df94cf9ddfe43a7b6805be662', 6804], // until 2026-12-30 (STE-3003, scan pipelines once per device): e82a8370ff423d0094187d12c2cc1bbdc7d99f99033e64ae9b8e7e4d16a1593d, 6824 // until 2026-12-08 (STE-3773, moving support default): 28b9c18d700478a0dbf62790c9d55c3c6e17865c0351e9ca07d00623477f165d, 6820 // until 2026-12-08 (STE-3768, pending colour search): b105073ecbfdcb738dd82cf32f0c40663779bbef96b66756e26e876de12f4f05 // until 2026-12-06 (STE-3768, adjacency sort): 6e268b40f7dabdcfdab1eb18513639a8b2905a0c0b618b246a257249b242306c
  'swept sheet, 9 storage buffers (native hulls)': ['2ce3fae3e6dd04e2359e38a2ecde772748590b72f5206b730b2c8481235ec24c', 6804], // until 2026-12-30 (STE-3003, scan pipelines once per device): bd6c9238b9c17cb63f0c61e1fd07c4dfa030e7dba3967aaf1fe1e86109657463, 6824 // until 2026-12-08 (STE-3773, moving support default): ab9c9a5317eaca13bcbf6d3fe0f660aa34b53d42063bf42488188fb8aeb49e83, 6820 // until 2026-12-08 (STE-3768, pending colour search): 3524fd9780795518bf29da09e6d1cf8d9273a18d340ef855f6cddc6911af2b30 // until 2026-12-06 (STE-3768, adjacency sort): 9af99e85c5e4c7f88b13e253d12de6969ea1fcdba91057bab9289abcf888dd2a
  'solver with particles, 8 storage buffers': ['8fa24c068dec4d7ce4686c7bff0e386969186ef2681616a35247b1e0bf620087', 2374], // until 2026-12-30 (STE-3003, scan pipelines once per device): b80d4e0d7b4961b72bfbff7845457ea6fd837945f06c4b1ab19ea8a652db94d5, 2382 // until 2026-12-08 (STE-3768, pending colour search): b72da439bd2143eb5e214b7ad85337b872b3a20acfc5218e5ae8dccf88358f01 // until 2026-12-06 (STE-3768, adjacency sort): afa701c20122780c6daeaa72ee1f39607923423ad1b3d29725617d156db8bfff
};

/**
 * 2026-12-04, lead-authorised: overflow guard 'rewind' by default (adaptive storage without sleep), STE-3729. The
 * World rows of MAIN_FINGERPRINTS and DEFAULT_FINGERPRINTS are now those of its opt-out (HOLD, asserted to reproduce
 * them exactly); these are the default World's, whose guard also rewinds colours and contacts. A GpuSolver3D has no
 * guard unless asked: its row is DEFAULT_FINGERPRINTS'.
 */
const HOLD = { contactOverflowGuard: 'hold' } as const;
const REWIND_FINGERPRINTS: Record<string, [string, number]> = {
  'swept sheet, 8 storage buffers': ['7b6260dc6fab7419fb59dde15e81e120560ecd378437ef0fd876b7792dd77c76', 6845], // until 2026-12-30 (STE-3003, scan pipelines once per device): ee8d53a4035d6c50fdea18d30a29dc33b112649327b07ec08094b795fe004dc4, 6865 // until 2026-12-08 (STE-3773, moving support default): f4f88893377c3236d2ec36cbaf6e2310d73490e6b8c5bc8f127054342beea1a7, 6861 // until 2026-12-08 (STE-3768, pending colour search): f632fe61e777f684d9fdc33c3b9be318ea08cfa91e7705d06757dc422edfa88e // until 2026-12-06 (STE-3768, adjacency sort): 01b03bbf7891f0a257219299365bacb893adbbad33fb94240530100f92afc724
  'swept sheet, 9 storage buffers (native hulls)': ['d89a1b92c5850bf2bdce11fad93b8a9a7a8d5ac80032f475f577d28b3702492b', 6845], // until 2026-12-30 (STE-3003, scan pipelines once per device): 28ab299a473efcae129e9d5140fcb3928ad549c8143573f11e1b863a2349b62a, 6865 // until 2026-12-08 (STE-3773, moving support default): 59ad4a8da8c9546b8d415276a7422495c6d34f46b577dc7c7631351ab14286db, 6861 // until 2026-12-08 (STE-3768, pending colour search): e37a45007737aa6381ec070c6170081e259d28cbb3257105d26df667622e21f9 // until 2026-12-06 (STE-3768, adjacency sort): 1d185c33142b53c18b7f633e698e3e4ed5d1759803e12839a11555dcbd677282
  'solver with particles, 8 storage buffers': ['8fa24c068dec4d7ce4686c7bff0e386969186ef2681616a35247b1e0bf620087', 2374], // until 2026-12-30 (STE-3003, scan pipelines once per device): b80d4e0d7b4961b72bfbff7845457ea6fd837945f06c4b1ab19ea8a652db94d5, 2382 // until 2026-12-08 (STE-3768, pending colour search): b72da439bd2143eb5e214b7ad85337b872b3a20acfc5218e5ae8dccf88358f01 // until 2026-12-06 (STE-3768, adjacency sort): afa701c20122780c6daeaa72ee1f39607923423ad1b3d29725617d156db8bfff
};

test('a World or solver without particleContactDistance makes, writes, compiles and dispatches what origin/main did', async () => {
  for (const [pins, options, guard] of [[MAIN_FINGERPRINTS, OPT_OUT, HOLD], [DEFAULT_FINGERPRINTS, {}, HOLD], [REWIND_FINGERPRINTS, {}, {}]] as const) {
    const got: Record<string, [string, number]> = {};
    for (const [name, [storage, extra]] of Object.entries(WORLDS)) {
      const { log } = await sweptSheetWorld(storage, { ...INDIRECT, ...extra, ...options, ...guard });
      assert.deepEqual((await sweptSheetWorld(storage, { ...INDIRECT, ...extra, ...options, ...guard })).log, log, `${name}: deterministic`);
      got[name] = [sha(log.join('\n')), log.length];
    }
    const { log } = sweptSheetSolver(8, options);
    assert.deepEqual(sweptSheetSolver(8, options).log, log, 'solver: deterministic');
    got['solver with particles, 8 storage buffers'] = [sha(log.join('\n')), log.length];
    for (const name of Object.keys(pins)) assert.deepEqual(got[name], pins[name], `${name}${pins === MAIN_FINGERPRINTS ? '' : pins === DEFAULT_FINGERPRINTS ? ', hold' : ', default'}`);
  }
});

test('particleContactDistance set to 0 (at create or after) is the same as not setting it', async () => {
  const { log } = await sweptSheetWorld(8, { particleContactDistance: 0, ...OPT_OUT, ...HOLD, ...INDIRECT });
  assert.deepEqual([sha(log.join('\n')), log.length], MAIN_FINGERPRINTS['swept sheet, 8 storage buffers']);
  const { log: held } = await sweptSheetWorld(8, { particleContactDistance: 0, ...HOLD, ...INDIRECT });
  assert.deepEqual([sha(held.join('\n')), held.length], DEFAULT_FINGERPRINTS['swept sheet, 8 storage buffers']);
  const { log: plain } = await sweptSheetWorld(8, { particleContactDistance: 0, ...INDIRECT });
  assert.deepEqual([sha(plain.join('\n')), plain.length], REWIND_FINGERPRINTS['swept sheet, 8 storage buffers']);
  const f = fakeDevice(8);
  const world = await World.create({ device: f.device, maxBodies: 8, maxParticles: 8 });
  world.particleContactDistance = 0;
  world.addParticles({ positions: [0, 1, 0], radius: 0.01 });
  world.step();
  assert.ok(!f.modules.some((code) => code.includes(SPECULATIVE_CODE)));
  assert.equal(world.solver.hasSpeculativeParticles, false);
  world.destroy();
});

const SPECULATIVE_CODE = 'fn speculativeParticle(';
const BROADPHASE_CODE = 'fn speculativePad(';
/** The most storage buffers any logged bind group layout declares. */
const widestLayout = (log: string[]) => Math.max(...log.filter((l) => l.startsWith('layout ')).map((l) => (JSON.parse(l.slice(l.indexOf('['))) as Any[]).filter((e) => e.buffer && e.buffer.type !== 'uniform').length));
/** Params words as f32 from each write of the params uniform. */
const paramWrites = (writes: { label: string; bytes: Uint8Array }[]) => writes.filter((w) => w.label === 'params 3d').map((w) => new Float32Array(w.bytes.slice().buffer));

test('the speculative variants compile from the first step with the distance on, carry it in Params.up.w and add no binding', async () => {
  for (const storage of [8, 9]) {
    const f = fakeDevice(storage);
    const world = await World.create({ device: f.device, maxBodies: 16, maxParticles: 32, particleContactDistance: 0.05 });
    world.addBox({ size: [10, 1, 10], position: [0, -0.5, 0], fixed: true });
    world.addParticles({ positions: sheet(0), radius: 0.01 });
    assert.ok(!f.modules.some((code) => code.includes(SPECULATIVE_CODE) || code.includes(BROADPHASE_CODE)), 'nothing before the first step');
    world.step();
    assert.ok(f.modules.includes(makeBroadphaseWGSL(true, true)), 'the speculative broadphase');
    assert.ok(f.modules.includes(makeParticleContactsWGSL(false, false, false, true)), 'the speculative contacts module');
    assert.equal(world.solver.hasSpeculativeParticles, true);
    assert.equal(paramWrites(f.writes).at(-1)![43], Math.fround(0.05), 'up.w');
    // A capsule, then the witness: their modules are the speculative ones
    world.addCapsule({ radius: 0.04, halfLength: 0.1, position: [0, 1, -0.5], fixed: true });
    world.step();
    assert.ok(f.modules.includes(makeCapsuleContactsWGSL(false, false, false, true, true)));
    world.solver.params.deepestBoxWitness = true;
    world.step();
    assert.ok(f.modules.includes(makeCapsuleContactsWGSL(false, false, true, true, true)));
    world.solver.params.deepestBoxWitness = false;
    // Back to 0: the variants stay, up.w is 0
    const compiled = f.modules.length;
    world.particleContactDistance = 0;
    world.step();
    assert.equal(paramWrites(f.writes).at(-1)![43], 0);
    world.particleContactDistance = 0.1;
    world.step();
    assert.equal(f.modules.length, compiled, 'compiled once');
    assert.equal(paramWrites(f.writes).at(-1)![43], Math.fround(0.1));
    assert.ok(widestLayout(f.log) <= storage, `at most ${storage} storage buffers per layout`);
    // The variant texts differ from the plain ones only where speculative (the plain ones are pinned above)
    assert.equal(makeBroadphaseWGSL(true, false), makeBroadphaseWGSL(true));
    assert.equal(makeParticleContactsWGSL(false, false, false, false), makeParticleContactsWGSL(false, false, false));
    world.destroy();
  }
});

test('the grid cells grow by the distance only while a small fixed rigid body is in the grid', async () => {
  const cells = async (s: number, smallFixed: boolean) => {
    const f = fakeDevice(8);
    const world = await World.create({ device: f.device, maxBodies: 16, maxParticles: 32, particleContactDistance: s });
    // Large: the ground (far above twice the median particle radius); small: a 2 cm cube
    world.addBox({ size: [10, 1, 10], position: [0, -0.5, 0], fixed: true });
    if (smallFixed) world.addBox({ size: [0.02, 0.02, 0.02], position: [0, 1, -0.5], fixed: true });
    world.addParticles({ positions: sheet(0), radius: 0.01 });
    world.step();
    const p = paramWrites(f.writes).at(-1)!;
    world.destroy();
    return [p[10], p[44]];
  };
  const [plain, plainFine] = await cells(0, true);
  const [padded, paddedFine] = await cells(0.05, true);
  assert.ok(Math.abs(padded - plain - 0.05) < 1e-6 && Math.abs(paddedFine - plainFine - 0.05) < 1e-6, `${plain} ${padded} ${plainFine} ${paddedFine}`);
  assert.deepEqual(await cells(0.05, false), await cells(0, false), 'large fixed bodies only: no pad');
});

test('particleContactDistance refusals', async () => {
  const device = fakeDevice(8).device;
  for (const bad of [-0.1, NaN, Infinity, 1e39]) {
    await assert.rejects(World.create({ device, maxBodies: 4, maxParticles: 4, particleContactDistance: bad }), RangeError, String(bad));
  }
  await assert.rejects(World.create({ device, maxBodies: 4, particleContactDistance: 0.05 }), /no particle region/);
  const rigid = await World.create({ device, maxBodies: 4 });
  assert.throws(() => { rigid.particleContactDistance = 0.05; }, /no particle region/);
  rigid.particleContactDistance = 0;
  rigid.destroy();
  const world = await World.create({ device, maxBodies: 4, maxParticles: 4 });
  assert.throws(() => { world.particleContactDistance = -1; }, RangeError);
  world.particleContactDistance = 0.05;
  world.solver.params.alpha = 0.9995;
  assert.throws(() => world.step(), /alpha at most 0.999/);
  assert.equal(world.solver.hasSpeculativeParticles, false, 'refused before compiling');
  world.solver.params.alpha = 0.99;
  world.step();
  world.destroy();
  // A solver without particles ignores it
  const f = fakeDevice(8);
  const ref = new Solver();
  new Rigid(ref, [1, 1, 1], 1, 0.5, [0, 0, 1]);
  const gpu = new GpuSolver3D(f.device, ref, { spatialSort: false });
  gpu.params.particleContactDistance = 0.05;
  gpu.step();
  assert.equal(gpu.hasSpeculativeParticles, false);
  assert.equal(paramWrites(f.writes).at(-1)![43], 0);
  gpu.params.particleContactDistance = NaN;
  assert.throws(() => gpu.step(), RangeError);
  gpu.destroy();
});
