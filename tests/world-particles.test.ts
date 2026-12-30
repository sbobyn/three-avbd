// World particles, distance constraints, attachments and kinematic targets' host side (D1-7,
// docs/DEFORMABLES_DESIGN.md §9), on a recording fake device (the pattern of
// tests/particle-collision.test.ts; no GPU, no shader compilation):
//   - a World made without maxParticles and maxTargets (or with both 0) makes, writes, compiles
//     and dispatches exactly what origin/main (b42e0d5) did: SHA-256 fingerprints of the whole
//     recorded log of two scenarios (adaptive and fixed storage), taken there;
//   - what World.create, the capabilities and the new calls refuse, and where;
//   - the particle region's slot allocation and the target records' reuse;
//   - (D2-2, 2026-12-03) a World with particles and targets but no pins makes, writes and
//     dispatches what origin/main (46a00a8) did apart from the targets module's text; batch
//     attach; pins' mass writes, links and refusals;
//   - (D2-3, 2026-12-03) attach to a skin: influences, normalised weights and default locals, the
//     records at the step, refusals, cleanup with any target, the group or the set; and a World
//     without a skinned link compiles the D2-2 targets module text.
//   - (STE-3690, 2026-12-03) the opt-in dispatch options: off they are their absence; directPrimal
//     adds only its own modules and pipelines while no readback has given sizes (the fake device's
//     maps never resolve); skipRigidPrimal leaves out only the rigid primal's encoding.
// GPU behaviour is in tests-gpu/world-particles.gpu.test.ts and tests-gpu/world-pins.gpu.test.ts.

import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { test } from 'node:test';
import { B_SIZE, B_VEL, BODY_FLOATS, J_RA, JOINT_FLOATS, LINK_ATTACHMENT, LINK_INFLUENCE, LINK_PARTICLE, LINK_SKINNED_ANCHOR, LINK_SKINNED_PIN, TARGET_LINK_WORDS, TL_IDS, TL_LOCAL } from '../src/avbd3d/gpu/layout.ts';
import { targetsWGSL } from '../src/avbd3d/gpu/wgsl-targets.ts';
import { deviceCapabilities, worldCapabilities } from '../src/lib/capabilities.ts';
import * as lib from '../src/lib/index.ts';
import { World, type WorldOptions } from '../src/lib/world.ts';
import { INDIRECT } from './helpers/dispatch.ts';

type Any = any; // eslint-disable-line @typescript-eslint/no-explicit-any

const g = globalThis as Any;
g.GPUBufferUsage ??= { MAP_READ: 1, MAP_WRITE: 2, COPY_SRC: 4, COPY_DST: 8, INDEX: 16, VERTEX: 32, UNIFORM: 64, STORAGE: 128, INDIRECT: 256, QUERY_RESOLVE: 512 };
g.GPUShaderStage ??= { VERTEX: 1, FRAGMENT: 2, COMPUTE: 4 };
g.GPUMapMode ??= { READ: 1, WRITE: 2 };

const LIMITS = { maxBufferSize: 2 ** 30, maxStorageBufferBindingSize: 2 ** 30, maxComputeWorkgroupsPerDimension: 65535, minUniformBufferOffsetAlignment: 256, maxUniformBufferBindingSize: 65536 };
const sha = (text: string): string => createHash('sha256').update(text).digest('hex');

/** Logs every buffer, write (with its bytes), module, layout, pipeline, bind group, clear and dispatch. */
function fakeDevice(storage = 8) {
  const log: string[] = [];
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
    createBindGroupLayout: (d: Any) => (log.push(`layout ${d.label} ${JSON.stringify(d.entries)}`), { label: d.label ?? '', entries: [...d.entries] }),
    createPipelineLayout: (d: Any) => ({ bindGroupLayouts: [...d.bindGroupLayouts] }),
    createShaderModule: (d: Any) => (log.push(`module ${d.code}`), { code: d.code }),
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
  return { device: device as GPUDevice, log };
}

const FIXED = { growth: 'fixed', pairs: 4096, contacts: 8192, manifolds: 4096, joints: 256, hullVec4s: 4096 } as const;

/**
 * A rigid World's life: bodies, a joint, a spring, a world joint, a reporting body, a kinematic
 * move, bare and reusing steps, an update, a removal and a reuse of its slot, then destroy.
 */
async function rigidWorld(extra: Partial<WorldOptions>): Promise<string[]> {
  const f = fakeDevice();
  // clashFallback: 'serial': this pins the pre-2026-12-06 default (lead's ruling, 2026-12-06, STE-3768)
  const world = await World.create({ clashFallback: 'serial', device: f.device, maxBodies: 300, ...extra });
  world.addBox({ size: [10, 1, 10], position: [0, -0.5, 0], fixed: true });
  const boxes = [0, 1, 2].map((i) => world.addBox({ size: [0.5, 0.5, 0.5], position: [i * 0.6, 0.3, 0], reportContacts: i === 0 })!);
  const ball = world.addSphere({ radius: 0.2, position: [0, 1, 1] })!;
  world.addJoint(boxes[0], boxes[1], { anchorA: [0.3, 0, 0], anchorB: [-0.3, 0, 0] });
  world.addSpring(boxes[1], boxes[2], { stiffness: 100 });
  world.addWorldJoint(ball, { anchorWorld: [0, 2, 1] });
  const paddle = world.addBox({ size: [1, 0.2, 1], position: [3, 0.1, 0], fixed: true })!;
  world.step();
  paddle.moveTo([3.5, 0.1, 0]);
  world.update(3 / 60);
  boxes[2].set({ velocity: [1, 0, 0] });
  boxes[1].applyImpulse([0, 1, 0]);
  world.step({ reuseManifolds: true });
  boxes[2].remove();
  world.addBox({ size: [0.5, 0.5, 0.5], position: [0, 2, 0] });
  world.update(2 / 60);
  world.destroy();
  return f.log;
}

/**
 * SHA-256 of each scenario's log joined by newlines, and its length, taken on origin/main at b42e0d5 (and 5241a95, the same).
 * 2026-12-30, STE-3003: every fingerprint in this file is of the old log without its repeated prefix-scan module, layout
 * and two pipelines, which are now made once per device. All other lines, and their order, were compared and are the same.
 */
const MAIN_FINGERPRINTS: Record<string, [string, number]> = {
  adaptive: ['5a40898514ec0ea855c20b615312b95854e2e6c7d241a3357389470280d115e5', 2659], // until 2026-12-30 (STE-3003, scan pipelines once per device): aedc3e4113acad72ffe14fd8d7e9042e3ad6d35edf71237f4317932f88b322bf, 2675 // until 2026-12-08 (STE-3773, moving support default): 5bc58485d790907fc1913951fbed9dfac215bd7c25f68a8a3a4b85acbd72c0a2, 2671 // until 2026-12-08 (STE-3768, pending colour search): f2bd663f2e226fbde08de8657f825963480e585021034401a6d8bf513c7e228a // until 2026-12-06 (STE-3768, adjacency sort): ff51f63f845be44f5f67979536bda215b467075425d8bdaf7f49d70b87be8080
  fixed: ['2c430c849306aee948146a05dc2823b37e2fe30e7a5d9f8f59b3d71b345ce037', 2650], // until 2026-12-30 (STE-3003, scan pipelines once per device): 09dced1e6887af26ef76c2c683728e5b8b34082f840ab1ab92ef4206076668bf, 2658 // until 2026-12-08 (STE-3773, moving support default): 8e9a041702fadb22452dd0337dde02fce468be4b2b64a7f94bb7a3faae680f61, 2656 // until 2026-12-08 (STE-3768, pending colour search): 61cacbb446b1fbd35c35d47aac73086bf87a1882d2733f1644bf207217763309 // until 2026-12-06 (STE-3768, adjacency sort): 24dd4b8dee0d217fca3149ba5cfe7770bda4763d99459b1dcee3deab0d7c33e4
};

/**
 * 2026-12-03, STE-3695: a default World's log now includes the contact overflow guard (its module,
 * layout, pipelines, held copies, bind group and passes); with contactOverflowGuard: false it still
 * equals the origin/main baseline above, asserted beside these. Recorded on the STE-3695 branch.
 */
const GUARDED_FINGERPRINTS: Record<string, [string, number]> = {
  adaptive: ['4ee9f73a2d5693bff9618fd81c77a7e0c3b8cba70df8147c139103f35de2f455', 2754], // until 2026-12-30 (STE-3003, scan pipelines once per device): fbfcf9d5d0b94f7dcfddadc8956aa3475d2fab96d4b70bf11c9e78d2f5ed4e71, 2770 // until 2026-12-08 (STE-3773, moving support default): f005dec41de7d4af180041504051de2b7b5616b6e90b78bb9eaa6aad671be490, 2766 // until 2026-12-08 (STE-3768, pending colour search): 93e3e82bc9954ed497d21b4a0ad2acb13970b83202c038f1d21481b8a09eead6 // until 2026-12-06 (STE-3768, adjacency sort): 65b3a0d033ce7d5341c5753c3f6d3ab237649465f8e23754acde0389db28afcc
  fixed: ['609de64a245b3f0897a0ded7e60aa0ceca72c6997b543a956c8b248af93b844b', 2675], // until 2026-12-30 (STE-3003, scan pipelines once per device): a4feaddc77d4ab0644d8087490d840d8fb669ee3f1cd35f8cb4490599ddabcab, 2683 // until 2026-12-08 (STE-3773, moving support default): 7af662c823629bef5082888515dadd29885c79e672b6f2aa33f81cc237339a05, 2681 // until 2026-12-08 (STE-3768, pending colour search): c54d9a11e6ff9a921e102cc2c0baada916f2b0350b47809aadb637102e8b2120 // until 2026-12-06 (STE-3768, adjacency sort): b6eead95c53fc92645f331bcadd1f8a89bb61b432b6b6a739c056b3525ee74b9
};

/**
 * 2026-12-04, lead-authorised: update guard and hull vertex contacts on by default, STE-3702. MAIN_FINGERPRINTS and
 * GUARDED_FINGERPRINTS (and the particle World's two below) are now those of the update guard's and hull vertex
 * contacts' opt-outs (OPT_OUT, asserted to reproduce them exactly); these are the default World's, whose solve (and
 * particle) modules hold the guard's lines.
 */
const OPT_OUT = { stability: { updateGuard: false }, hullVertexContacts: false };
const DEFAULT_FINGERPRINTS: Record<string, [string, number]> = {
  adaptive: ['f27028318a9e3d3260ed66992908fde1eff51d4552596ded9c9e4a29dcb76128', 2754], // until 2026-12-30 (STE-3003, scan pipelines once per device): 81f1d50f7b5fd729d4ea55caf9103ed6f1422ab7af10fc9d890475c85c58dc79, 2770 // until 2026-12-08 (STE-3773, moving support default): 7847072f2d60922966c862a67831584d912a15950e1c9bce13b282aaa3659e32, 2766 // until 2026-12-08 (STE-3768, pending colour search): a8bed55257216d6fb5630b186e64e5fca634f00d6cd7adcbcb419caeb750031a // until 2026-12-06 (STE-3768, adjacency sort): cc57a354a1cfd4a7c24b5d8cc09d92ad3dde1074d8f9cf932bfae66b8cb0ff32
  fixed: ['3b52bde991e09f9433aeb2a3baac08c68501c8add584783f390df4d865e5f9a2', 2675], // until 2026-12-30 (STE-3003, scan pipelines once per device): 520e2cf55e5e4db46d68f140a8f7b701248fbb51319d53ab57e30b2fccf013f3, 2683 // until 2026-12-08 (STE-3773, moving support default): 3287c5da7a6c247f9be43823b456f81f474bfc8ef16f3da18ee93b5af2484eac, 2681 // until 2026-12-08 (STE-3768, pending colour search): 0320bea67f37e6c6664b976477bc88e5cea8f7e4afd67363bd30370c1852ffa4 // until 2026-12-06 (STE-3768, adjacency sort): 19c3d0b1f96d57a483da943ebc480aab250d912f1468dcf4a853b7294660f620
  particles: ['e76799251c7d4705d9f6c2d858e0a1852a87fbbe207eb733027cc5d0f404bfc3', 7379], // until 2026-12-30 (STE-3003, scan pipelines once per device): 06dc07be6521c85bfab0051250b4931fe6cc45304a29192bbb94885d90aae351, 7403 // until 2026-12-08 (STE-3773, moving support default): dfbed24bf890943e8c30c42eea656ecbd1e42c36efa75b1e63eb75f3ef44647d, 7399 // until 2026-12-08 (STE-3768, pending colour search): 7a5f9a63128fd949b969cbdc5d21043819cf20fa0a3b96a1c27c1cddc50ea578 // until 2026-12-06 (STE-3768, adjacency sort): d5916b73f9984efd286a99a3a6d32a3bb67ea93f660bcedb9c6b693966dea607
};

/**
 * 2026-12-04, lead-authorised: overflow guard 'rewind' by default (adaptive storage without sleep), STE-3729.
 * GUARDED_FINGERPRINTS and DEFAULT_FINGERPRINTS (and the particle World's guarded value below) are now those of its
 * opt-out (HOLD, asserted to reproduce them exactly); these are the default World's, whose guard also rewinds colours
 * and contacts (fixed storage counts as before: its pin is unchanged).
 */
const HOLD = { contactOverflowGuard: 'hold' } as const;
const REWIND_FINGERPRINTS: Record<string, [string, number]> = {
  adaptive: ['2a2965c7c94201bcfb91bc24826141f0fdbbe42aa3850a6d9938bdbdf55b2ead', 2783], // until 2026-12-30 (STE-3003, scan pipelines once per device): 881113db7224b7ac5ed212cf56447680fd22df218925df8cf8e2fb8670d82dfb, 2799 // until 2026-12-08 (STE-3773, moving support default): 985df36963ba62b213b1214f3123d77f2f9e496e05f4cdf1279d3a5efb0870ca, 2795 // until 2026-12-08 (STE-3768, pending colour search): ffbdd1711017df79790fc40ee12bf3b9496f04b4676bb602d14c20677146575d // until 2026-12-06 (STE-3768, adjacency sort): f1f0998af5b4983268e91f98030c8cea1dd6b86f87ee2b848ad7017df57fea7c
  fixed: ['3b52bde991e09f9433aeb2a3baac08c68501c8add584783f390df4d865e5f9a2', 2675], // until 2026-12-30 (STE-3003, scan pipelines once per device): 520e2cf55e5e4db46d68f140a8f7b701248fbb51319d53ab57e30b2fccf013f3, 2683 // until 2026-12-08 (STE-3773, moving support default): 3287c5da7a6c247f9be43823b456f81f474bfc8ef16f3da18ee93b5af2484eac, 2681 // until 2026-12-08 (STE-3768, pending colour search): 0320bea67f37e6c6664b976477bc88e5cea8f7e4afd67363bd30370c1852ffa4 // until 2026-12-06 (STE-3768, adjacency sort): 19c3d0b1f96d57a483da943ebc480aab250d912f1468dcf4a853b7294660f620
  particles: ['e6c4ebb8ec78e403da9eb803efa7c39f567c596a03f2a9d8fcd51ef512d931c2', 7423], // until 2026-12-30 (STE-3003, scan pipelines once per device): b6e4c87935d6bc37a3e6076276a30ad035f7dd4bbc16cd075e48a89731e6b55f, 7447 // until 2026-12-08 (STE-3773, moving support default): 2c930f12c0c4858c5d1e2bdcae8d26a3e572f916bfebbebef27b75018fbbf104, 7443 // until 2026-12-08 (STE-3768, pending colour search): bd46ad506daa28c419cfc22aeecd38e28d96198b8290c1ee8223e0e2167069c8 // until 2026-12-06 (STE-3768, adjacency sort): e08f955805ba6671cbb288435ff07a210dc28df469ef50d7e14308b30a987365
};

test('a World without particles or targets makes, writes, compiles and dispatches what origin/main did', async () => {
  for (const [name, storage] of [['adaptive', {}], ['fixed', { storage: FIXED }]] as const) {
    // Without the overflow guard: origin/main's log exactly
    const off = { ...storage, contactOverflowGuard: false, ...OPT_OUT, ...INDIRECT };
    const log = await rigidWorld(off);
    assert.deepEqual(await rigidWorld(off), log, `${name}: deterministic`);
    assert.deepEqual([sha(log.join('\n')), log.length], MAIN_FINGERPRINTS[name], name);
    assert.deepEqual(await rigidWorld({ ...off, maxParticles: 0, maxTargets: 0 }), log, `${name}: maxParticles and maxTargets 0 are their absence`);
    // The guard holding (the default before 2026-12-04): the same, with the guard
    const guarded = await rigidWorld({ ...storage, ...OPT_OUT, ...HOLD, ...INDIRECT });
    assert.deepEqual(await rigidWorld({ ...storage, ...OPT_OUT, ...HOLD, ...INDIRECT }), guarded, `${name}, guarded: deterministic`);
    assert.deepEqual([sha(guarded.join('\n')), guarded.length], GUARDED_FINGERPRINTS[name], `${name}, guarded`);
    assert.deepEqual(await rigidWorld({ ...storage, ...OPT_OUT, ...HOLD, ...INDIRECT, maxParticles: 0, maxTargets: 0 }), guarded, `${name}, guarded: maxParticles and maxTargets 0 are their absence`);
    // The same, with the update guard too
    const held = await rigidWorld({ ...storage, ...HOLD, ...INDIRECT });
    assert.deepEqual([sha(held.join('\n')), held.length], DEFAULT_FINGERPRINTS[name], `${name}, hold`);
    // The default World: the same, with the guard rewinding
    const plain = await rigidWorld({ ...storage, ...INDIRECT });
    assert.deepEqual(await rigidWorld({ ...storage, ...INDIRECT }), plain, `${name}, default: deterministic`);
    assert.deepEqual([sha(plain.join('\n')), plain.length], REWIND_FINGERPRINTS[name], `${name}, default`);
    assert.deepEqual(await rigidWorld({ ...storage, maxParticles: 0, maxTargets: 0, ...INDIRECT }), plain, `${name}, default: maxParticles and maxTargets 0 are their absence`);
  }
});

test('World.create refuses particles and targets on fixed storage, and counts that are not nonnegative integers', async () => {
  for (const extra of [{ maxParticles: 8 }, { maxTargets: 2 }]) {
    await assert.rejects(World.create({ device: fakeDevice().device, maxBodies: 8, storage: FIXED, ...extra }), /need adaptive storage: storage.growth 'fixed' budgets neither/);
  }
  for (const key of ['maxParticles', 'maxTargets']) {
    for (const n of [-1, 1.5, NaN, Infinity]) {
      await assert.rejects(World.create({ device: fakeDevice().device, maxBodies: 8, [key]: n }), new RegExp(`World.create: ${key} must be a nonnegative safe integer`));
    }
  }
});

test('a World without a particle region or targets refuses the calls that need them, naming the option', async () => {
  const world = await World.create({ device: fakeDevice().device, maxBodies: 8 });
  assert.throws(() => world.addParticles({ positions: [0, 0, 0], radius: 0.1 }), /no particle region: create it with maxParticles/);
  assert.throws(() => world.addDistanceConstraints([[{ point: [0, 0, 0] }, { point: [1, 0, 0] }]], { stiffness: 'hard' }), /no particle region: create it with maxParticles/);
  assert.throws(() => world.addTarget({ position: [0, 0, 0] }), /no kinematic targets: create it with maxTargets/);
  assert.deepEqual([world.particleSets, world.targets], [[], []]);
  world.destroy();
});

test('capabilities report particles and targets for a World made with them, and refuse them where the solver does', async () => {
  const device = deviceCapabilities(fakeDevice().device);
  const plain = await World.create({ device: fakeDevice().device, maxBodies: 8 });
  assert.deepEqual([plain.capabilities.particles, plain.capabilities.targets], [false, false]);
  plain.destroy();
  const fixed = await World.create({ device: fakeDevice().device, maxBodies: 8, storage: FIXED });
  assert.deepEqual([fixed.capabilities.particles, fixed.capabilities.targets], [false, false]);
  fixed.destroy();
  const both = await World.create({ device: fakeDevice().device, maxBodies: 8, maxParticles: 16, maxTargets: 2 });
  assert.deepEqual([both.capabilities.particles, both.capabilities.targets], [true, true]);
  // SDF collisions are refused before anything is prepared
  await assert.rejects(both.enableSdfCollisions(), /not available in a World with particles \(maxParticles\) or kinematic targets \(maxTargets\)/);
  assert.equal(both.capabilities.backend, 'standard');
  both.destroy();
  const targetsOnly = await World.create({ device: fakeDevice().device, maxBodies: 8, maxTargets: 1 });
  assert.deepEqual([targetsOnly.capabilities.particles, targetsOnly.capabilities.targets], [false, true]);
  await assert.rejects(targetsOnly.enableSdfCollisions(), /not available in a World with particles/);
  targetsOnly.destroy();
  // The pure decision: requested, and only on the standard backend, built-in shaders and adaptive storage
  for (const [backend, custom, fixedStorage, expected] of [['standard', false, false, true], ['sdf', false, false, false], ['custom', false, false, false], ['standard', true, false, false], ['standard', false, true, false]] as const) {
    const caps = worldCapabilities(device, backend, true, custom, fixedStorage, !custom, !custom, true, true);
    assert.deepEqual([caps.particles, caps.targets], [expected, expected], `${backend} custom=${custom} fixed=${fixedStorage}`);
  }
  assert.deepEqual([worldCapabilities(device, 'standard', true).particles, worldCapabilities(device, 'standard', true).targets], [false, false]);
});

test('particle sets take first-fitting runs of the region, give them back at removal, and are null when none fits', async () => {
  const world = await World.create({ device: fakeDevice().device, maxBodies: 300, maxParticles: 10 });
  // The region starts at the first multiple of 256 at or above maxBodies
  assert.equal(world.solver.particleBase, 512);
  assert.equal(world.solver.bodyCapacity, 522);
  const line = (n: number) => Array.from({ length: 3 * n }, (_, k) => (k % 3 === 0 ? k / 3 : 0));
  const a = world.addParticles({ positions: line(4), radius: 0.05 })!;
  const b = world.addParticles({ positions: line(3), radius: 0.05, mass: 0.5 })!;
  const c = world.addParticles({ positions: line(3), radius: 0.05, masses: [1, 0, 2] })!;
  assert.deepEqual([a.offset, b.offset, c.offset], [0, 4, 7]);
  assert.deepEqual([a.slot(0), c.slot(2)], [512, 521]);
  assert.equal(world.addParticles({ positions: line(1), radius: 0.05 }), null, 'full: null, as addBox');
  assert.deepEqual([c.isPinned(1), c.isPinned(0)], [true, false]);
  assert.throws(() => c.unpin(1), /added with mass 0: give it a mass/);
  world.step();
  assert.equal(world.solver.particleCount, 10);
  b.remove();
  assert.equal(b.alive, false);
  assert.deepEqual(world.particleSets, [a, c]);
  assert.equal(world.addParticles({ positions: line(4), radius: 0.05 }), null, 'a hole of 3 does not hold 4');
  const d = world.addParticles({ positions: line(2), radius: 0.05 })!;
  assert.equal(d.offset, 4, 'first fit into the hole');
  c.remove();
  world.step();
  assert.equal(world.solver.particleCount, 6, 'a run freed at the top lowers it');
  d.remove();
  a.remove();
  world.step();
  assert.equal(world.solver.particleCount, 0);
  assert.equal(world.addParticles({ positions: line(10), radius: 0.05 })!.offset, 0, 'every run merged back');
  assert.throws(() => a.pin(0), /the particle set was removed/);
  assert.deepEqual(Array.from(a.positions), line(4), 'a removed set keeps its last known state');
  world.destroy();
});

test('addParticles, addDistanceConstraints and attach check their inputs before taking anything', async () => {
  const world = await World.create({ device: fakeDevice().device, maxBodies: 8, maxParticles: 8, maxTargets: 1 });
  assert.throws(() => world.addParticles({ positions: [], radius: 0.1 }), /at least one particle/);
  assert.throws(() => world.addParticles({ positions: [0, 0], radius: 0.1 }), /positions/);
  assert.throws(() => world.addParticles({ positions: [0, 0, 0], radius: 0.1, masses: [-1] }), /masses must be finite and at least 0/);
  assert.throws(() => world.addParticles({ positions: [0, 0, 0], radius: 0.1, mass: NaN }), /mass must be finite/);
  assert.throws(() => world.addParticles({ positions: [0, 0, 0], radius: 0 }), /radius/);
  assert.throws(() => world.addParticles({ positions: [0, 0, 0, 1, 0, 0], radius: 0.1, velocities: [0, 0, 0] }), /velocities/);
  const set = world.addParticles({ positions: [0, 0, 0, 1, 0, 0, 2, 0, 0], radius: 0.1 })!;
  assert.equal(set.offset, 0, 'nothing taken by the refusals');
  const box = world.addBox({ size: [1, 1, 1], position: [0, 3, 0] })!;
  assert.throws(() => world.addDistanceConstraints(set, [0, 0], { stiffness: 'hard' }), /a particle to itself/);
  assert.throws(() => world.addDistanceConstraints(set, [0, 3], { stiffness: 'hard' }), /particle 3 is not one of the set's 3/);
  assert.throws(() => world.addDistanceConstraints(set, [0, 1, 2], { stiffness: 'hard' }), /two indices each/);
  assert.throws(() => world.addDistanceConstraints(set, [0, 1], { stiffness: 0 }), /stiffness/);
  assert.throws(() => world.addDistanceConstraints(set, [0, 1], { stiffness: 'hard', rest: -1 }), /rest is a finite length/);
  assert.throws(() => world.addDistanceConstraints(set, [0, 1, 1, 2], { stiffness: 'hard', rest: [1] }), /one per pair/);
  assert.throws(() => world.addDistanceConstraints([[{ body: box }, { point: [0, 0, 0] }]], { stiffness: 'hard' }), /at least one end is a particle/);
  const d = world.addDistanceConstraints(set, [[0, 1], [1, 2]], { stiffness: 'hard' });
  assert.deepEqual([d.count, Array.from(d.rest)], [2, [1, 1]], 'rest defaults to the ends\' distance');
  const e = world.addDistanceConstraints([[{ set, index: 2 }, { body: box, anchor: [0, -0.5, 0] }], [{ point: [0, 1, 0] }, { set, index: 0 }]], { stiffness: 1e4, rest: 0.5 });
  assert.deepEqual(Array.from(e.rest), [0.5, 0.5]);
  assert.throws(() => world.attach(set, 0, [0, 0, 0], { local: [0, 0, 0] }), /a world point takes no local/);
  assert.throws(() => world.attach(set, 0, box, { stiffness: -1 }), /stiffness/);
  const target = world.addTarget({ position: [0, 1, 0] })!;
  const held = world.attach(set, 0, target);
  assert.deepEqual(held.local, [0, -1, 0], 'local defaults to where the particle is in the target\'s frame');
  world.step();
  assert.ok(d.slots.length === 2 && e.slots.length === 2 && held.slot >= 0, 'placed at the step');
  world.destroy();
});

test('targets reuse freed records, are null when every record is in use, and refuse bodies that are not fixed or already driven', async () => {
  const world = await World.create({ device: fakeDevice().device, maxBodies: 8, maxTargets: 2 });
  const t0 = world.addTarget({ position: [0, 0, 0] })!;
  const t1 = world.addTarget({ position: [1, 0, 0], rotation: [0, 0, 0, 1] })!;
  assert.equal(world.addTarget({ position: [0, 0, 0] }), null);
  const box = world.addBox({ size: [1, 1, 1], position: [0, 0, 0] })!;
  assert.throws(() => t0.drive(box), /drives a fixed body/);
  const paddle = world.addBox({ size: [1, 1, 1], position: [0, 0, 0], fixed: true })!;
  t0.drive(paddle);
  assert.throws(() => t1.drive(paddle), /already driven by a target/);
  assert.throws(() => paddle.moveTo([1, 0, 0]), /driven by a target \(Target.drive\): release it first/);
  assert.throws(() => t1.release(paddle), /not driven by this target/);
  assert.throws(() => t0.set({ position: [NaN, 0, 0] }), /Target.set/);
  world.step();
  t0.remove();
  assert.deepEqual([t0.alive, world.targets], [false, [t1]]);
  paddle.moveTo([1, 0, 0]);
  assert.throws(() => t0.set({ position: [0, 0, 0] }), /the target was removed/);
  assert.equal(world.addTarget({ position: [2, 0, 0] })!.index, t0.index, 'the freed record');
  world.destroy();
});

/**
 * A World with particles and targets, without pins: distance constraints, hard, ramped and
 * world-point attachments, a target's ordinary and teleporting sets, a drive, pin and unpin, and
 * removals, over adds, steps and updates.
 */
async function particleWorld(contactOverflowGuard?: boolean, extra: Partial<WorldOptions> = {}): Promise<string[]> {
  const f = fakeDevice();
  // clashFallback: 'serial': this pins the pre-2026-12-06 default (lead's ruling, 2026-12-06, STE-3768)
  const world = await World.create({ clashFallback: 'serial', device: f.device, maxBodies: 8, maxParticles: 8, maxTargets: 2, dt: 1 / 120, ...(contactOverflowGuard === undefined ? {} : { contactOverflowGuard }), ...extra });
  world.addBox({ size: [10, 1, 10], position: [0, -0.5, 0], fixed: true });
  const hook = world.addBox({ size: [0.2, 0.2, 0.2], position: [1, 3, 0], fixed: true })!;
  const paddle = world.addBox({ size: [0.5, 0.5, 0.5], position: [3, 0.3, 0], fixed: true })!;
  const sheet = world.addParticles({ positions: [0, 2, 0, 0.25, 2, 0, 0.5, 2, 0, 0.75, 2, 0, 1, 2, 0], mass: 0.1, radius: 0.03 })!;
  world.addDistanceConstraints(sheet, [[0, 1], [1, 2], [2, 3], [3, 4]], { stiffness: 'hard' });
  const target = world.addTarget({ position: [0, 2, 0] })!;
  const held = world.attach(sheet, 0, target);
  world.attach(sheet, 4, hook, { stiffness: 1e3 });
  world.attach(sheet, 2, [0.5, 2.5, 0]);
  world.step();
  target.set({ position: [0.1, 2, 0], rotation: [0, 0, 0.1, 1] });
  world.update(2 / 60);
  sheet.pin(3);
  const second = world.addTarget({ position: [3, 0.3, 0] })!;
  second.drive(paddle);
  world.attach(sheet, 1, target, { local: [0.25, 0, 0] });
  target.set({ position: [0.2, 2.1, 0] }, { teleport: true });
  second.set({ position: [3.2, 0.3, 0] });
  world.update(2 / 60);
  held.remove();
  sheet.unpin(3);
  world.step();
  target.remove();
  world.step();
  sheet.remove();
  world.addParticles({ positions: [0, 1, 0, 1, 1, 0], radius: 0.05 });
  world.step();
  world.destroy();
  // The targets module's text gains the pin branch (D2-2); it is compiled only in a World with targets
  return f.log.map((l) => (l.startsWith('module ') && l.includes('fn applyTargets') ? 'module <targets>' : l));
}

test('a World with particles and targets but no pins makes, writes and dispatches what origin/main (46a00a8) did, apart from the targets module text', async () => {
  // Without the overflow guard: origin/main's log exactly
  const log = await particleWorld(false, { ...OPT_OUT, ...INDIRECT });
  assert.deepEqual(await particleWorld(false, { ...OPT_OUT, ...INDIRECT }), log, 'deterministic');
  assert.equal(log.filter((l) => l === 'module <targets>').length, 1);
  // Taken on origin/main at 46a00a8 with the same scenario
  assert.deepEqual([sha(log.join('\n')), log.length], ['d600ee8cbf6aa858b481b182feaae7b68302f7bd21cd462cf74da45c4b105e8f', 7224]); // until 2026-12-30 (STE-3003, scan pipelines once per device): a851bc9aad0818fa78ba082521f8ff915645ac8e1680bee057010184f7ce2769, 7248 // until 2026-12-08 (STE-3773, moving support default): 389fa04dd725262b06eb22bfa67c2e01fdf99f6b1322fc5b401f54cfb33c426e, 7244 // until 2026-12-08 (STE-3768, pending colour search): 01eeb592a8a9067830629bdc0bb8cf3e97eda6ccf913cfe0856070c5b4b905d3 // until 2026-12-06 (STE-3768, adjacency sort): 14ac37f6dfb17bbea795e84a867e552c85d07979cabc204fe146fbf00dc435fa
  // 2026-12-03, STE-3695: the default World's log now includes the contact overflow guard; without
  // it (above) it still equals the origin/main baseline. Recorded on the STE-3695 branch.
  const guarded = await particleWorld(undefined, { ...OPT_OUT, ...HOLD, ...INDIRECT });
  assert.deepEqual(await particleWorld(undefined, { ...OPT_OUT, ...HOLD, ...INDIRECT }), guarded, 'guarded: deterministic');
  assert.deepEqual([sha(guarded.join('\n')), guarded.length], ['020025f86914844d79aa889db0328608c4cbed3e07cb209f3de3da92aba3ca8f', 7379]); // until 2026-12-30 (STE-3003, scan pipelines once per device): 59414651115f8adf886cbee5c381cad7d810f69a681c557d91f512a45f226f82, 7403 // until 2026-12-08 (STE-3773, moving support default): 990f90eb4834a2493c5201be50292ea6cd8bc0062202a44b2f5d9218e75e9f12, 7399 // until 2026-12-08 (STE-3768, pending colour search): 7fdeda0357b92e8afa66be6e6437c81a3961ea9c05f70d66a834bed4a6a63012 // until 2026-12-06 (STE-3768, adjacency sort): e12e28d57b97a1dc0eff23f99d58280462215f0d3e49cfbbff00d6a8eb4448c9
  // With the update guard too (DEFAULT_FINGERPRINTS above), under the rewinding guard's opt-out
  const held = await particleWorld(undefined, { ...HOLD, ...INDIRECT });
  assert.deepEqual([sha(held.join('\n')), held.length], DEFAULT_FINGERPRINTS.particles);
  // The default World (REWIND_FINGERPRINTS above): the same, with the guard rewinding
  const plain = await particleWorld(undefined, INDIRECT);
  assert.deepEqual(await particleWorld(undefined, INDIRECT), plain, 'default: deterministic');
  assert.deepEqual([sha(plain.join('\n')), plain.length], REWIND_FINGERPRINTS.particles);
});

/** The `w <label> @<offset> <bytes>` lines of the log for one buffer, as offsets and 32-bit words. */
function writesTo(log: string[], label: string) {
  const out: { offset: number; f: Float32Array; i: Int32Array }[] = [];
  for (const l of log) {
    if (!l.startsWith(`w ${label} @`)) continue;
    const rest = l.slice(`w ${label} @`.length);
    const space = rest.indexOf(' ');
    const bytes = Uint8Array.from(rest.slice(space + 1).split(',').map(Number));
    if (bytes.length % 4) continue;
    out.push({ offset: Number(rest.slice(0, space)), f: new Float32Array(bytes.buffer), i: new Int32Array(bytes.buffer) });
  }
  return out;
}

/** The link records in use after the log's writes to the target links buffer (each record: index, kind, target, item, local xyz). */
function linkRecords(log: string[]) {
  const words = new Int32Array(1 << 12);
  for (const w of writesTo(log, 'target links')) words.set(w.i, w.offset / 4);
  const f = new Float32Array(words.buffer);
  const out: number[][] = [];
  for (let o = 0; o < words.length; o += TARGET_LINK_WORDS) if (words[o + TL_IDS]) out.push([o / TARGET_LINK_WORDS, words[o + TL_IDS], words[o + TL_IDS + 1], words[o + TL_IDS + 2], ...f.slice(o + TL_LOCAL, o + TL_LOCAL + 3)]);
  return out;
}

test('attach takes a list of particles as one Attachment: points one per particle (listed or flat) or where each is, checked before anything is taken', async () => {
  const f = fakeDevice();
  const world = await World.create({ device: f.device, maxBodies: 8, maxParticles: 8, maxTargets: 1 });
  const set = world.addParticles({ positions: [0, 0, 0, 1, 0, 0, 2, 0, 0, 3, 0, 0], radius: 0.1 })!;
  const box = world.addBox({ size: [1, 1, 1], position: [0, 3, 0], fixed: true })!;
  const target = world.addTarget({ position: [0, 1, 0] })!;
  // Refused
  assert.throws(() => world.attach(set, [], target), /a list of at least one/);
  assert.throws(() => world.attach(set, [0, 4], target), /particle 4 is not one of the set's 4/);
  assert.throws(() => world.attach(set, [1, 0, 1], target), /a particle is listed twice/);
  assert.throws(() => world.attach(set, [0, 1], target, { local: [0, 0, 0] }), /per particle \(2\)/);
  assert.throws(() => world.attach(set, [0, 1], target, { local: [[0, 0, 0]] }), /one per particle/);
  assert.throws(() => world.attach(set, [0, 1], target, { local: [[0, 0, 0], [0, NaN, 0]] }), /finite/);
  assert.throws(() => world.attach(set, [0, 1], [0, 0, 0], { local: [[0, 0, 0], [0, 0, 0]] }), /a world point takes no local/);
  assert.throws(() => world.attach(set, [0, 1], box, { stiffness: 0 }), /stiffness/);
  world.step();
  assert.equal(world.solver.jointCount, 0, 'nothing taken by the refusals');

  // Each where it is in the target's frame by default; listed points or a flat list
  const a = world.attach(set, [2, 0], target);
  assert.deepEqual([a.count, a.indices, a.index], [2, [2, 0], 2]);
  assert.deepEqual(a.locals, [[2, -1, 0], [0, -1, 0]]);
  assert.deepEqual(a.local, [2, -1, 0], 'local: the first particle\'s');
  const b = world.attach(set, Uint32Array.of(1, 3), box, { local: [0, 0, 0, 0, -0.5, 0], stiffness: 1e3 });
  assert.deepEqual(b.locals, [[0, 0, 0], [0, -0.5, 0]]);
  const c = world.attach(set, [1, 3], [5, 5, 5]);
  assert.deepEqual(c.locals, [[5, 5, 5], [5, 5, 5]], 'a world point for each');
  const d = world.attach(set, [3], target, { local: [[0.5, 0, 0]] });
  assert.deepEqual([d.count, d.locals], [1, [[0.5, 0, 0]]]);
  assert.equal(a.slot, -1, 'placed at the step');
  f.log.length = 0;
  world.step();
  // One ball joint per particle, in the order attached; the target's anchors linked one each
  assert.equal(world.solver.jointCount, 7);
  assert.deepEqual([a.slots, b.slots, c.slots, d.slots], [[0, 1], [2, 3], [4, 5], [6]]);
  assert.equal(a.slot, 0);
  assert.deepEqual(linkRecords(f.log), [[0, LINK_ATTACHMENT, 0, 0, 2, -1, 0], [1, LINK_ATTACHMENT, 0, 1, 0, -1, 0], [2, LINK_ATTACHMENT, 0, 6, 0.5, 0, 0]]);
  // Removing the handle releases all its joints and links
  a.remove();
  assert.equal(a.holding, false);
  world.step();
  assert.equal(world.attach(set, [0, 2], box).slots.length, 0);
  world.step();
  assert.deepEqual(world.solver.jointCount, 7, 'the freed slots reused');
  world.destroy();
});

test('pins: mass 0 and a particle link (no joint) at the step, the mass back and the link freed on removal; refused for anything but a target and for a particle already pinned', async () => {
  const f = fakeDevice();
  const world = await World.create({ device: f.device, maxBodies: 8, maxParticles: 8, maxTargets: 2 });
  const box = world.addBox({ size: [1, 1, 1], position: [0, 3, 0], fixed: true })!;
  const sheet = world.addParticles({ positions: [0, 2, 0, 1, 2, 0, 2, 2, 0, 3, 2, 0], masses: [0.5, 0.25, 2, 1], radius: 0.05 })!;
  const target = world.addTarget({ position: [0, 3, 0] })!;
  world.step();
  const base = world.solver.particleBase + sheet.offset;
  const massAt = (i: number) => (base + i) * BODY_FLOATS + B_SIZE + 3;
  const masses = () => new Map(writesTo(f.log, 'bodies 3d').filter((w) => (w.offset / 4 - B_SIZE - 3) % BODY_FLOATS === 0 && w.f.length === 1).map((w) => [(w.offset / 4 - B_SIZE - 3) / BODY_FLOATS - base, w.f[0]]));
  // Refused, before anything changes
  assert.throws(() => world.attach(sheet, 0, box, { stiffness: 'pin' }), /a pin is held by a target/);
  assert.throws(() => world.attach(sheet, 0, [0, 0, 0], { stiffness: 'pin' }), /a pin is held by a target/);
  assert.throws(() => world.attach(sheet, 0, target, { stiffness: 'pinned' as Any }), /stiffness/);
  const pins = world.attach(sheet, [1, 3], target, { stiffness: 'pin' });
  assert.deepEqual([pins.stiffness, pins.locals], ['pin', [[1, -1, 0], [3, -1, 0]]]);
  assert.throws(() => world.attach(sheet, [0, 3], target, { stiffness: 'pin' }), /particle 3 is already held by a pin/);
  const other = world.addTarget({ position: [0, 0, 0] })!;
  assert.throws(() => world.attach(sheet, 1, other, { stiffness: 'pin' }), /particle 1 is already held by a pin/);
  // A pinned particle may still hold hard attachments
  const extra = world.attach(sheet, 3, other);
  world.step();
  assert.deepEqual(pins.slots, [], 'no joint for a pin');
  assert.equal(extra.slot, 0, 'the hard attachment\'s joint');
  assert.equal(world.solver.jointCount, 1);
  let m = masses();
  assert.deepEqual([m.get(1), m.get(3), m.has(0), m.has(2)], [0, 0, false, false], 'the pinned two at mass 0');
  assert.deepEqual(linkRecords(f.log), [
    [0, LINK_ATTACHMENT, other.index, 0, 3, 2, 0],
    [1, LINK_PARTICLE, target.index, base + 1, 1, -1, 0],
    [2, LINK_PARTICLE, target.index, base + 3, 3, -1, 0],
  ]);
  assert.equal(sheet.isPinned(1), false, 'isPinned is the set\'s own pin');

  // The set's own pin and unpin leave a held particle at mass 0
  sheet.pin(1);
  sheet.unpin(1);
  world.step();
  assert.equal(masses().get(1), 0, 'unpinned but still held: mass 0');

  // Removal: each link freed and its particle stopped, then its mass back from the next step
  const mark = f.log.length;
  pins.remove();
  assert.deepEqual(linkRecords(f.log).map((r) => r[0]), [0], 'only the hard attachment\'s link is left');
  const stopped = writesTo(f.log.slice(mark), 'bodies 3d').map((w) => [w.offset, [...w.f]]);
  assert.deepEqual(stopped, [[((base + 1) * BODY_FLOATS + B_VEL) * 4, [0, 0, 0]], [((base + 3) * BODY_FLOATS + B_VEL) * 4, [0, 0, 0]]]);
  world.step();
  m = masses();
  assert.deepEqual([m.get(1), m.get(3)], [0.25, 1], 'their masses as added');
  assert.ok(f.log.some((l) => l.startsWith(`w bodies 3d @${massAt(1) * 4} `)));
  // Pinned again, a removed target lets go of its pins too; a set's own pin survives a pin's removal
  sheet.pin(0);
  const again = world.attach(sheet, [0, 2], target, { stiffness: 'pin' });
  world.step();
  target.remove();
  assert.equal(again.holding, false);
  world.step();
  m = masses();
  assert.deepEqual([m.get(0), m.get(2)], [0, 2], 'the set\'s own pin stays; the other gets its mass back');
  // A pin removed before its step leaves nothing behind
  const t2 = world.addTarget({ position: [0, 0, 0] })!;
  const pending = world.attach(sheet, 2, t2, { stiffness: 'pin' });
  const before = f.log.length;
  pending.remove();
  world.step();
  assert.ok(!writesTo(f.log.slice(before), 'target links').length, 'never linked');
  world.attach(sheet, 2, t2, { stiffness: 'pin' });
  // Removing the set removes its pins with it
  sheet.remove();
  assert.deepEqual(linkRecords(f.log), [], 'no link left');
  world.step();
  world.destroy();
});

test('a World with particles, targets and attachments but no skinned link compiles the D2-2 targets module, text for text', async () => {
  const f = fakeDevice();
  const world = await World.create({ device: f.device, maxBodies: 4, maxParticles: 4, maxTargets: 2 });
  const set = world.addParticles({ positions: [0, 1, 0, 1, 1, 0], radius: 0.05 })!;
  const t = world.addTarget({ position: [0, 2, 0] })!;
  world.attach(set, 0, t, { stiffness: 'pin' });
  world.attach(set, 1, t);
  world.step();
  world.destroy();
  const modules = f.log.filter((l) => l.startsWith('module ') && l.includes('fn applyTargets'));
  assert.deepEqual(modules, [`module ${targetsWGSL}`]);
});

test('skin attach (D2-3): Three.js-style bones and weights four per particle or shared targets; weights normalised, zero weights left out, locals where each particle is; a head and influence records at the step', async () => {
  const f = fakeDevice();
  const world = await World.create({ device: f.device, maxBodies: 4, maxParticles: 8, maxTargets: 4 });
  const set = world.addParticles({ positions: [0, 1, 0, 1, 1, 0, 2, 1, 0, 3, 1, 0], masses: [0.5, 0.25, 2, 1], radius: 0.05 })!;
  const bones = world.addTargets(3, [0, 2, 0, 0, 0, 0, 1, 1, 2, 0, 0, 0, 0, 1, 2, 2, 0, 0, Math.SQRT1_2, 0, Math.SQRT1_2])!;
  const loose = world.addTarget({ position: [5, 0, 0] })!;
  world.step();
  const base = world.solver.particleBase + set.offset;
  // Refused, before anything is taken
  const skin = { targets: bones, bones: [0, 1, 0, 0, 2, 0, 0, 0], weights: [1, 3, 0, 0, 2, 0, 0, 0] };
  assert.throws(() => world.attach(set, [0, 1], { ...skin, weights: [1, 3, 0, 0, 0, 0, 0, 0] }), /particle 1's skin weights sum to 0/);
  assert.throws(() => world.attach(set, [0, 1], { ...skin, weights: [1, -3, 0, 0, 2, 0, 0, 0] }), /particle 0's skin weights are finite numbers at least 0/);
  assert.throws(() => world.attach(set, [0, 1], { ...skin, bones: [0, 3, 0, 0, 2, 0, 0, 0] }), /particle 0's bone 3 is not an index into the skin's 3 targets/);
  assert.throws(() => world.attach(set, [0, 1], { ...skin, bones: [0, 1, 0, 0] }), /4 indices into its targets per particle \(8\)/);
  assert.throws(() => world.attach(set, [0, 1], { ...skin, weights: [1, 3, 0, 0] }), /4 per particle \(8\)/);
  assert.throws(() => world.attach(set, 0, { targets: [bones.target(0), bones.target(1), bones.target(2), loose, loose], weights: [1, 1, 1, 1, 1] }), /1 to 4 targets/);
  assert.throws(() => world.attach(set, 0, { targets: [bones.target(0)], weights: [1, 1] }), /one per target \(1\)/);
  assert.throws(() => world.attach(set, 0, { targets: [], weights: [] }), /a TargetGroup or a list of at least one Target/);
  assert.throws(() => world.attach(set, [0, 1], skin, { local: [0, 0, 0] }), /3 slots|4 slots per particle/);
  assert.throws(() => world.attach(set, [0, 1], skin, { stiffness: 0 }), /stiffness/);
  world.step();
  assert.equal(world.solver.jointCount, 0, 'nothing taken by the refusals');

  // Pins with bones (Three.js skinIndex / skinWeight): particle 0 on bones 0 and 1 (1 : 3), particle 1 on bone 2 alone
  const pins = world.attach(set, [0, 1], skin, { stiffness: 'pin' });
  assert.equal(pins.to, null);
  assert.deepEqual(pins.skin!.targets, bones.targets);
  const near = (a: ArrayLike<number>, b: ArrayLike<number>) => Math.max(...[0, 1, 2].map((c) => Math.abs(a[c] - b[c]))) < 1e-12;
  const [p0, p1] = pins.skin!.influences;
  assert.deepEqual(p0.map((i) => [i.target, i.weight]), [[0, 0.25], [1, 0.75]]);
  assert.ok(near(p0[0].local, [0, -1, 0]) && near(p0[1].local, [-1, -1, 0]), 'where particle 0 is in bones 0 and 1');
  assert.deepEqual(p1.map((i) => [i.target, i.weight]), [[2, 1]]);
  // Bone 2 is turned a quarter about y: particle 1 at (1, 1, 0) is (0, -1, 1) from (2, 2, 0) turned back
  assert.ok(near(p1[0].local, [0, -1, -1]), `particle 1 in bone 2: ${p1[0].local}`);
  assert.ok(near(pins.locals[0], [0, 1, 0]) && near(pins.locals[1], [1, 1, 0]), 'the blend starts on each particle');
  // A soft follow on shared targets with given points (3 per target), ramped
  const follow = world.attach(set, 2, { targets: [bones.target(1), loose], weights: [1, 1] }, { stiffness: 2e3, local: [0, 0, 0, 0, 1, 0] });
  assert.deepEqual(follow.skin!.influences[0].map((i) => [i.target, i.weight, [...i.local]]), [[0, 0.5, [0, 0, 0]], [1, 0.5, [0, 1, 0]]]);
  assert.deepEqual(follow.locals, [[3, 1.5, 0]], 'its blend: midway between (1, 2, 0) and (5, 1, 0)');
  f.log.length = 0;
  world.step();
  assert.deepEqual([pins.slots, follow.slots], [[], [0]], 'a joint for the follow, none for the pins');
  const masses = new Map(writesTo(f.log, 'bodies 3d').filter((w) => (w.offset / 4 - B_SIZE - 3) % BODY_FLOATS === 0 && w.f.length === 1).map((w) => [(w.offset / 4 - B_SIZE - 3) / BODY_FLOATS - base, w.f[0]]));
  assert.deepEqual([masses.get(0), masses.get(1), masses.has(2)], [0, 0, false]);
  // The records: the follow's anchor first (joints are linked before pins), then each pin
  const words = new Int32Array(1 << 12);
  for (const w of writesTo(f.log, 'target links')) words.set(w.i, w.offset / 4);
  const fl = new Float32Array(words.buffer);
  const rec = (r: number) => [...words.slice(r * TARGET_LINK_WORDS, r * TARGET_LINK_WORDS + 4)];
  const W = TARGET_LINK_WORDS;
  assert.deepEqual([rec(0), rec(1)], [[LINK_SKINNED_ANCHOR, 1, 0, 2], [LINK_INFLUENCE, bones.first + 1, loose.index, 0]]);
  assert.deepEqual([rec(2), rec(3)], [[LINK_SKINNED_PIN, 3, base, 2], [LINK_INFLUENCE, bones.first, bones.first + 1, 0]]);
  assert.deepEqual([...fl.slice(3 * W + 4, 4 * W)].map((x) => Math.round(x * 1e6) / 1e6), [0, -1, 0, 0.25, -1, -1, 0, 0.75]);
  assert.deepEqual([rec(4), rec(5)], [[LINK_SKINNED_PIN, 5, base + 1, 1], [LINK_INFLUENCE, bones.first + 2, 0, 0]]);
  // The follow's world joint starts on its blend at the step's start
  const joint = writesTo(f.log, 'joints 3d').find((w) => w.offset === 0 && w.f.length >= JOINT_FLOATS)!;
  assert.deepEqual([...joint.f.slice(J_RA, J_RA + 3)], [3, 1.5, 0]);
  assert.ok(f.log.some((l) => l.startsWith('module ') && l.includes('fn skinPoint')), 'the skinned variant compiled');
  assert.ok(world.attach(set, 3, bones.target(0), { stiffness: 'pin' }));
  assert.throws(() => world.attach(set, 0, { targets: [loose], weights: [1] }, { stiffness: 'pin' }), /particle 0 is already held by a pin/);
  world.destroy();
});

test('skin attach (D2-3): removing any target it uses, its group or its set removes it, frees its records and gives pins their mass back', async () => {
  const f = fakeDevice();
  const world = await World.create({ device: f.device, maxBodies: 4, maxParticles: 8, maxTargets: 6 });
  const set = world.addParticles({ positions: [0, 1, 0, 1, 1, 0, 2, 1, 0, 3, 1, 0], masses: [0.5, 0.25, 2, 1], radius: 0.05 })!;
  const group = world.addTargets(3)!;
  const [a, b] = [world.addTarget({ position: [0, 3, 0] })!, world.addTarget({ position: [1, 3, 0] })!];
  const base = world.solver.particleBase + set.offset;
  const masses = () => new Map(writesTo(f.log, 'bodies 3d').filter((w) => (w.offset / 4 - B_SIZE - 3) % BODY_FLOATS === 0 && w.f.length === 1).map((w) => [(w.offset / 4 - B_SIZE - 3) / BODY_FLOATS - base, w.f[0]]));
  const inUse = () => {
    const words = new Int32Array(1 << 12);
    for (const w of writesTo(f.log, 'target links')) words.set(w.i, w.offset / 4);
    return Array.from({ length: 16 }, (_, r) => words[r * TARGET_LINK_WORDS]).filter((k) => k !== 0).length;
  };
  // Bone 2 of the group carries no weight for either particle
  const onGroup = world.attach(set, [0, 1], { targets: group, bones: [0, 1, 2, 0, 1, 0, 0, 0], weights: [0.5, 0.5, 0, 0, 1, 0, 0, 0] }, { stiffness: 'pin' });
  const onTwo = world.attach(set, 2, { targets: [a, b], weights: [0.3, 0.7] }, { stiffness: 'pin' });
  const anchor = world.attach(set, 3, { targets: [a, b], weights: [1, 1] });
  world.step();
  assert.equal(inUse(), 2 + 2 + 2 + 2, 'three pins and an anchor, a head and one influence record each');
  assert.deepEqual([0, 1, 2, 3].map((i) => masses().get(i)), [0, 0, 0, undefined]);
  b.remove();
  assert.deepEqual([onTwo.holding, anchor.holding, onGroup.holding], [false, false, true], 'removing b removes both skins that use it');
  world.step();
  assert.equal(inUse(), 4);
  assert.equal(masses().get(2), 2, 'its mass back');
  assert.equal(world.solver.jointCount > 0 && anchor.slots.length, 1);
  group.remove();
  assert.equal(onGroup.holding, false);
  world.step();
  assert.equal(inUse(), 0, 'no record left');
  assert.deepEqual([masses().get(0), masses().get(1)], [0.5, 0.25]);
  // The set's removal removes a skin too; one removed before its step never links
  const g2 = world.addTargets(2)!;
  const late = world.attach(set, 0, { targets: g2, weights: [1, 1] }, { stiffness: 'pin' });
  const mark = f.log.length;
  late.remove();
  world.step();
  assert.equal(writesTo(f.log.slice(mark), 'target links').length, 0, 'never linked');
  const last = world.attach(set, [0, 1], { targets: [a, g2.target(1)], weights: [1, 2] });
  world.step();
  assert.equal(inUse(), 4);
  set.remove();
  assert.equal(last.holding, false);
  world.step();
  assert.equal(inUse(), 0);
  world.destroy();
});

test('the public entry exports the particle, constraint, target, target group, skeleton binding and mesh classes beside the rigid ones', () => {
  // SkeletonBinding added by D2-6 (2026-12-03, STE-3655); Cloth and ClothMesh by D3-1 (2026-12-03, STE-3653); the scene
  // spec API (SCENE_SPEC_VERSION*, sceneHash, sceneSpecFromJSON, sceneSpecToJSON, sceneSpecVersion, validateSceneSpec) by STE-3346 (2026-12-04),
  // SCENE_SPEC_VERSION_WORLD, SceneAssetError and sceneAssetHash by STE-3733 (2026-12-04)
  // latticeTets and snhParameters by STE-3658 slice 2 (2026-12-04; World.addTets' mesher and material, decision 5)
  // TetMesh by STE-3658 (2026-12-05; tet bodies' boundary surfaces drawn from the particles, soft-body roadmap item 1)
  // TET_ATTRIBUTES by STE-3658 (2026-12-06; the attribute names a TetMesh's geometry carries, for a page's own attributes)
  assert.deepEqual(Object.keys(lib).sort(), ['Attachment', 'Body', 'BodyDisabledError', 'BodyLifecycleError', 'BodyMesh', 'CharacterController', 'Cloth', 'ClothMesh', 'DebugColliders', 'DistanceConstraints', 'Joint', 'ParticleMesh', 'ParticleSet', 'QuerySnapshot', 'QuerySnapshotDisposedError', 'QuerySnapshotStaleError', 'SCENE_SPEC_VERSION', 'SCENE_SPEC_VERSION_DEFORMABLES', 'SCENE_SPEC_VERSION_SKELETON', 'SCENE_SPEC_VERSION_WORLD', 'STORAGE_FLOORS', 'SceneAssetError', 'SkeletonBinding', 'StorageCapacityError', 'StorageLimitError', 'TET_ATTRIBUTES', 'Target', 'TargetGroup', 'TetMesh', 'UnsupportedLifecycleError', 'World', 'WorldJoint', 'coneHull', 'convexHull', 'createHairDeformer', 'createHairMesh', 'cylinderHull', 'deviceCapabilities', 'hullGeometry', 'latticeTets', 'recommendedLimits', 'sceneAssetHash', 'sceneHash', 'sceneSpecFromJSON', 'sceneSpecToJSON', 'sceneSpecVersion', 'snhParameters', 'validateSceneSpec']);
});

test('STE-3690: dispatch options off are their absence; directPrimal before a readback adds only its modules and pipelines', async () => {
  const direct = (l: string) => (l.startsWith('module ') && /fn primal(Particles)?Direct\(/.test(l)) || /^pipeline primal(Particles)?Direct /.test(l);
  // The counters readback's staging buffer (MAP_READ | COPY_DST) also holds the colours' dispatch
  // arguments: counters (16 words), then words IA_COLOR (12) to ARGS_WORDS (204), or with particles
  // to IA_PCOLOR + 192 (399)
  const counters = (l: string[], words: number) => l.map((x) => (x === `buf undefined ${4 * (16 + words)} 9` ? 'buf undefined 64 9' : x));
  for (const storage of [{}, { storage: FIXED }]) {
    // Without directPrimal (the default until 2026-12-11; explicit since)
    const log = await rigidWorld({ ...storage, ...INDIRECT });
    for (const dispatch of [{ directPrimal: false, skipRigidPrimal: false }]) assert.deepEqual(await rigidWorld({ ...storage, dispatch }), log);
    // A rigid World: skipRigidPrimal changes nothing
    assert.deepEqual(await rigidWorld({ ...storage, dispatch: { directPrimal: false, skipRigidPrimal: true } }), log);
    const on = await rigidWorld({ ...storage, dispatch: { directPrimal: true, directDual: false } });
    assert.equal(on.filter(direct).length, 2, 'one direct module and pipeline');
    assert.deepEqual(counters(on.filter((l) => !direct(l)), 204 - 12), log);
    assert.deepEqual(await rigidWorld({ ...storage, dispatch: { directDual: false } }), on, 'directPrimal is the default (2026-12-11)');
  }
  const log = await particleWorld(undefined, INDIRECT);
  for (const dispatch of [{ directPrimal: false, skipRigidPrimal: false }]) assert.deepEqual(await particleWorld(undefined, { dispatch }), log);
  const on = await particleWorld(undefined, { dispatch: { directPrimal: true, directDual: false, skipRigidPrimal: false } });
  assert.equal(on.filter(direct).length, 4, 'direct modules and pipelines for the rigid and particle primal');
  assert.deepEqual(counters(on.filter((l) => !direct(l)), 399 - 12), log);
  assert.deepEqual(await particleWorld(undefined, { dispatch: { directDual: false, skipRigidPrimal: false } }), on, 'directPrimal is the default (2026-12-11)');
});

test('STE-3690: dispatch.directDual (2026-12-04; default since 2026-12-11): ignored without directPrimal, on by default, and on adds only the direct dual module and pipeline before a readback', async () => {
  const dual = (l: string) => (l.startsWith('module ') && /fn dualDirect\(/.test(l)) || /^pipeline dualDirect /.test(l);
  const log = await rigidWorld(INDIRECT);
  assert.deepEqual(await rigidWorld({ dispatch: { directPrimal: false, directDual: true } }), log);
  const direct = await rigidWorld({ dispatch: { directPrimal: true, directDual: false } });
  const on = await rigidWorld({ dispatch: { directPrimal: true, directDual: true } });
  for (const dispatch of [undefined, { directPrimal: true }]) assert.deepEqual(await rigidWorld(dispatch ? { dispatch } : {}), on, 'the direct dual is the default (2026-12-11)');
  assert.equal(on.filter(dual).length, 2, 'one direct dual module and pipeline');
  assert.deepEqual(on.filter((l) => !dual(l)), direct);
  await assert.rejects(World.create({ device: fakeDevice().device, maxBodies: 8, dispatch: { directDual: 1 } as Any }), /World.create: dispatch.directDual must be boolean/);
});

test('STE-3690: skipRigidPrimal in a World whose rigid bodies are all fixed encodes no rigid primal, and nothing else changes', async () => {
  const log = await particleWorld(undefined, INDIRECT);
  const skip = await particleWorld(undefined, { dispatch: { directPrimal: false, skipRigidPrimal: true } });
  // The default since 2026-12-11
  assert.ok(!(await particleWorld()).includes('pipe primal'), 'the default World encodes no rigid primal here');
  assert.ok(log.includes('pipe primal'), 'the default encodes the rigid primal');
  assert.ok(!skip.includes('pipe primal') && skip.includes('pipe primalParticles'));
  // Buffers, writes, modules, pipelines and groups made are the same; only the pass commands differ
  const made = (l: string[]) => l.filter((x) => !/^(pipe|group|i|d) /.test(x));
  assert.deepEqual(made(skip), made(log));
  assert.ok(skip.filter((x) => x.startsWith('i ')).length < log.filter((x) => x.startsWith('i ')).length);
});

test('STE-3690: dispatch options are checked at World.create, and directPrimal refuses a custom solve module', async () => {
  for (const dispatch of [null, 'on', 1]) {
    await assert.rejects(World.create({ device: fakeDevice().device, maxBodies: 8, dispatch: dispatch as Any }), /World.create: dispatch must be an object/);
  }
  for (const key of ['directPrimal', 'skipRigidPrimal']) {
    await assert.rejects(World.create({ device: fakeDevice().device, maxBodies: 8, dispatch: { [key]: 1 } as Any }), new RegExp(`World.create: dispatch.${key} must be boolean`));
  }
  const { GpuSolver3D } = await import('../src/avbd3d/gpu/solver.ts');
  const { Solver } = await import('../src/avbd3d/ref/solver.ts');
  const { solveWGSL } = await import('../src/avbd3d/gpu/wgsl-solve.ts');
  assert.throws(() => new GpuSolver3D(fakeDevice().device, new Solver(), { directPrimal: true, shaders: { solve: solveWGSL } }), /directPrimal needs the built-in solve shaders/);
  assert.throws(() => new GpuSolver3D(fakeDevice().device, new Solver(), { skipRigidPrimal: 'yes' as Any }), /skipRigidPrimal must be boolean/);
});
