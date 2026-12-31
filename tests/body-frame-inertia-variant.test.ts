// Body-frame inertia (STE-3696, docs/API.md "Body-frame inertia") on a recording fake device (the pattern of
// tests/capsule-variant.test.ts; no GPU, no shader compilation):
//   - a World or GpuSolver3D without the option (or with it false) makes, writes, compiles and dispatches
//     exactly what origin/main (9c8c62b) did: SHA-256 fingerprints of the whole recorded log of scenarios
//     with hinges, swing-twist limits, joint tuning, capsules, hulls, particles, rigid distance elements and
//     the direct primal, and of every built-in solve module text, taken there before any body-frame
//     inertia code existed;
//   - with the option on, the log differs from the default's in solve module texts only (no buffer, write,
//     layout, binding, pipeline or dispatch added), and every solve module compiled (native-sensor, hinge,
//     swing-twist, tuned and direct variants included) holds the rewritten lines; particle modules none;
//   - what the option refuses.
// GPU behaviour is in tests-gpu/body-frame-inertia.gpu.test.ts, the reference's in tests/body-frame-inertia-ref.test.ts.

import assert from 'node:assert/strict';
import { beforeContactFixes } from './helpers/contact-text.ts';
import { createHash } from 'node:crypto';
import { test } from 'node:test';
import { GpuSolver3D } from '../src/avbd3d/gpu/solver.ts';
import { bodyFrameInertiaWGSL } from '../src/avbd3d/gpu/wgsl-body-inertia.ts';
import { tuneJointsWGSL } from '../src/avbd3d/gpu/wgsl-joint-tuning.ts';
import { DIRECT_PRIMAL_WGSL, nativeSensorSolveWGSL, sensorProofSolveWGSL, solveBodyAuxWGSL, solveWGSL, solveWGSLFor } from '../src/avbd3d/gpu/wgsl-solve.ts';
import { Particle, Rigid } from '../src/avbd3d/ref/body.ts';
import { DistanceConstraint, Joint } from '../src/avbd3d/ref/forces.ts';
import { Solver } from '../src/avbd3d/ref/solver.ts';
import { World, type WorldOptions } from '../src/lib/world.ts';
import { INDIRECT } from './helpers/dispatch.ts';

type Any = any; // eslint-disable-line @typescript-eslint/no-explicit-any

const g = globalThis as Any;
g.GPUBufferUsage ??= { MAP_READ: 1, MAP_WRITE: 2, COPY_SRC: 4, COPY_DST: 8, INDEX: 16, VERTEX: 32, UNIFORM: 64, STORAGE: 128, INDIRECT: 256, QUERY_RESOLVE: 512 };
g.GPUShaderStage ??= { VERTEX: 1, FRAGMENT: 2, COMPUTE: 4 };
g.GPUMapMode ??= { READ: 1, WRITE: 2 };

const LIMITS = { maxBufferSize: 2 ** 30, maxStorageBufferBindingSize: 2 ** 30, maxComputeWorkgroupsPerDimension: 65535, minUniformBufferOffsetAlignment: 256, maxUniformBufferBindingSize: 65536 };
const sha = (text: string): string => createHash('sha256').update(beforeContactFixes(text)).digest('hex');

/** Logs every buffer, write (with its bytes), module, layout, pipeline, bind group, clear and dispatch. */
function fakeDevice(storage = 8) {
  const log: string[] = [];
  const modules: string[] = [];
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
  return { device: device as GPUDevice, log, modules };
}

const FIXED = { growth: 'fixed', pairs: 4096, contacts: 8192, manifolds: 4096, joints: 256, hullVec4s: 4096 } as const;

/**
 * A World with every rotation-bearing feature the option touches: boxes, a sphere, a hull or a capsule,
 * a ball joint, a hinge with limits, a ball joint with swing-twist limits, particles with distance
 * elements to a body when it has a region, raycasts, bare and reusing steps, a removal and a reuse.
 */
async function world(storage: number, extra: Partial<WorldOptions>) {
  const f = fakeDevice(storage);
  // clashFallback: 'serial': this pins the pre-2026-12-06 default (lead's ruling, 2026-12-06, STE-3768)
  const w = await World.create({ clashFallback: 'serial', device: f.device, maxBodies: 64, ...extra });
  w.addBox({ size: [10, 1, 10], position: [0, -0.5, 0], fixed: true });
  const boxes = [0, 1, 2, 3].map((i) => w.addBox({ size: [0.2, 0.2, 0.8], position: [i * 0.6, 0.5, 0], rotation: [0, Math.sin(0.3), 0, Math.cos(0.3)] })!);
  w.addSphere({ radius: 0.2, position: [0, 1, 1] });
  if (storage === 9) w.addHull({ points: [0, 0, 0, 0.4, 0, 0, 0, 0.4, 0, 0, 0, 0.4], position: [2, 1, 0] });
  else w.addCapsule({ radius: 0.1, halfLength: 0.3, position: [2, 1, 0] });
  w.addJoint(boxes[0], boxes[1], { anchorA: [0.3, 0, 0], anchorB: [-0.3, 0, 0] });
  w.addJoint(boxes[1], boxes[2], { type: 'hinge', axisA: [0, 0, 1], anchorA: [0.3, 0, 0], anchorB: [-0.3, 0, 0], limits: [-1, 1] });
  w.addJoint(boxes[2], boxes[3], { type: 'ball', anchorA: [0.3, 0, 0], anchorB: [-0.3, 0, 0], swingTwist: { axisA: [1, 0, 0], swing: 0.6, twist: [-0.4, 0.4] } });
  if (extra.maxParticles) {
    const set = w.addParticles({ positions: [0, 2, 0, 0.1, 2, 0], radius: 0.02 })!;
    w.addDistanceConstraints([[{ set, index: 0 }, { body: boxes[3], anchor: [0, 0, 0.4] }]], { stiffness: 'hard' });
  }
  w.step();
  void w.raycasts([{ origin: [0, 5, 0], direction: [0, -1, 0] }]);
  w.update(3 / 60);
  w.step({ reuseManifolds: true });
  boxes[0].remove();
  w.addBox({ size: [0.5, 0.5, 0.5], position: [0, 2, 0] });
  w.update(2 / 60);
  w.destroy();
  return f;
}

const WORLDS: Record<string, [number, Partial<WorldOptions>]> = {
  'joints and capsule, 8 storage buffers': [8, {}],
  'joint tuning and native hull, fixed storage, 9 storage buffers': [9, { storage: FIXED, joints: { alpha: 0.9, loadPenalty: 1 } }],
  'particles and direct primal, 8 storage buffers': [8, { maxParticles: 16, dispatch: { directPrimal: true, directDual: false } }], // directDual: false since 2026-12-11 (STE-3690: the pin is the indirect dual's)
};

/** A GpuSolver3D over a reference scene with a rigid distance element and a joint, stepped twice. */
function solverLog(bodyFrameInertia?: boolean, options: object = {}) {
  const f = fakeDevice(8);
  const scene = new Solver();
  const ground = new Rigid(scene, [10, 10, 1], 0, 0.5, [0, 0, -0.5]);
  const a = new Rigid(scene, [0.2, 0.8, 0.2], 1, 0.5, [0, 0, 1]);
  const b = new Rigid(scene, [0.8, 0.2, 0.2], 1, 0.5, [1, 0, 1]);
  new Joint(scene, ground, a, [0, 0, 2], [0, 0.4, 0]);
  new DistanceConstraint(scene, a, b, [0, -0.4, 0], [0.4, 0, 0], Infinity);
  new Particle(scene, 0.1, 0.05, [0, 2, 2]);
  // clashFallback: 'serial': this pins the pre-2026-12-06 default (lead's ruling, 2026-12-06, STE-3768)
  const gpu = new GpuSolver3D(f.device, scene, { clashFallback: 'serial', spatialSort: false, bodyCapacity: 512, hulls: false, directPrimal: true, ...(bodyFrameInertia === undefined ? {} : { bodyFrameInertia }), ...options });
  gpu.step();
  gpu.step();
  gpu.destroy();
  return f;
}

/** Every built-in solve module's text, as named. */
function solveModules(): [string, string][] {
  const out: [string, string][] = [
    ['solveWGSL', solveWGSL],
    ['solveBodyAuxWGSL', solveBodyAuxWGSL],
    ['sensorProofSolveWGSL', sensorProofSolveWGSL],
    ['nativeSensorSolveWGSL', nativeSensorSolveWGSL],
    ['DIRECT_PRIMAL_WGSL', DIRECT_PRIMAL_WGSL],
  ];
  for (const distance of ['none', 'particles', 'rigid'] as const) {
    for (const sensorProof of [false, true]) {
      for (const hinge of [false, true]) {
        for (const swingTwist of [false, true]) {
          const code = solveWGSLFor(distance, hinge, sensorProof, swingTwist);
          out.push([`solveWGSLFor(${distance}, ${hinge}, ${sensorProof}, ${swingTwist})`, code]);
          out.push([`tuned ${distance} ${hinge} ${sensorProof} ${swingTwist}`, tuneJointsWGSL(code, { alpha: 0.9, loadPenalty: 1 })]);
        }
      }
    }
  }
  return out;
}

/**
 * SHA-256 of each log joined by newlines and its length; of the solve modules, named and joined, and their count. Taken on
 * origin/main at 9c8c62b. Re-recorded once by the lead (2026-12-03, STE-3697) for the three Worlds and the module list,
 * which all hold a hinge: the hinge-limit creep fix changed the hinge code in wgsl-solve.ts on purpose. With main's
 * wgsl-solve.ts the 9c8c62b values below still hold (checked before re-recording); `solver`, which has no hinge, is unchanged.
 * 9c8c62b values: joints and capsule fbf9cb10…deef47; joint tuning and native hull 1cda664a…b4c054; particles and direct
 * primal 3cd9b790…f78ca5; modules db279830…7dad91.
 */
const MAIN_FINGERPRINTS: Record<string, [string, number]> = {
  'joints and capsule, 8 storage buffers': ['b04f88019f03e347a9d86bfd369815eb7ca8ee4f3c3374a4ef61ef9477106ab3', 2633], // until 2026-12-30 (STE-3003, scan pipelines once per device): 66d2620d596349c8e61304e736c52b7e3b03a65007edbcd70aa62e212b91e9d8, 2649 // until 2026-12-08 (STE-3773, moving support default): 4c1dcf1b903ee36b06b4283048b9b4988988f76b69ec193fe163341e378748bb, 2643 // until 2026-12-08 (STE-3768, pending colour search): ccc8f6c64a4711156ecdd4ce2d07d1d9272c17537e31121b070827a20bb84b5e // until 2026-12-06 (STE-3768, adjacency sort): 8abf1fb6cabe71d601e37fb76932e475658bff728b3e7e47faaea40ab71fb144
  'joint tuning and native hull, fixed storage, 9 storage buffers': ['a80e1131f899e06e32d809ee58d4e09f914229f709b8b2898a9349302b535aea', 2575], // until 2026-12-30 (STE-3003, scan pipelines once per device): 8deaa4e71cc4ebe0aa08a7b7e5d016f06c1a104429e90bf5ceb9f7bb9820a4b5, 2583 // until 2026-12-08 (STE-3773, moving support default): 710b1886701213910841284daae4cda65282eb464c5b0a0f7d6a721cc56af035, 2579 // until 2026-12-08 (STE-3768, pending colour search): 42af68dae17d3165f2fb5bb730a9fba72f4bdaee2e3fe16ea262ebac3dd6b89b // until 2026-12-06 (STE-3768, adjacency sort): c38fc62a6e8cd8d2c8433e5e57a933528db92f5b1e4cd5f31afacc34d8b55930
  'particles and direct primal, 8 storage buffers': ['c1008db49fa2bbc4abee3c7e66a7d63af8fdfecebc9d4c329d5ebd0b46f411a3', 4288], // until 2026-12-30 (STE-3003, scan pipelines once per device): c9d324ebaf10f7bb2552c0511861b5c7e944281ab40d41548b70de8215991ff7, 4308 // until 2026-12-08 (STE-3773, moving support default): 2c15f521f4de2d0fff7dafc7741d983b81823d404b6a49d4df24cc7d9bc7bc2d, 4302 // until 2026-12-08 (STE-3768, pending colour search): 25ef593ce79e2a69115fbfd7cd5548a2ef806fdbc9191c19f14934d72e1da9f7 // until 2026-12-06 (STE-3768, adjacency sort): 6c792e0364971c7c8173c2115e1530f9817631c7aaa492a6e90b15c70512a0c4
  solver: ['aae2bdbb73c20792e60ef1360c644fd49870c5105655934ec0049c6f14ef4233', 1273], // until 2026-12-30 (STE-3003, scan pipelines once per device): d3f0ec7f51d6b11a98bfab167301436d3e0106f2463396b126c2b5690509e90b, 1285 // until 2026-12-08 (STE-3768, pending colour search): 8e9c69e59776bb36d33b09f4619280fe39406f73f0b4a8bde62390f48bddfbc0 // until 2026-12-06 (STE-3768, adjacency sort): 63cfc79cb34196f9349e3508d85762fda9f7ae64529ae4f10de36e5f172d7b7e
  modules: ['3a271a18be31ac2e2b6e273e3cb9c7d3dfc735ee089cf3415d1babc403354879', 53],
};


/**
 * 2026-12-04, lead-authorised: update guard and hull vertex contacts on by default, STE-3702. MAIN_FINGERPRINTS (the
 * Worlds and the solver) are now those of their opt-outs (OPT_OUT, asserted to reproduce them exactly); these are the
 * defaults', whose solve and particle modules hold the guard's lines and whose hull contacts modules the vertex rows.
 */
const OPT_OUT = { stability: { updateGuard: false }, hullVertexContacts: false };
const DEFAULT_FINGERPRINTS: Record<string, [string, number]> = {
  'joints and capsule, 8 storage buffers': ['943046234ed465e8e5996d591c862a886128adf537cfd62b0c7a90cacad840fe', 2633], // until 2026-12-30 (STE-3003, scan pipelines once per device): 421c41e459209bb2262989dcaad4d767cee1e239c97c6bac7496449f01d9a1a7, 2649 // until 2026-12-08 (STE-3773, moving support default): bba03be7668ead78698d3033c0fa71d791d5ccb114f903a4d62e7903506d36d2, 2643 // until 2026-12-08 (STE-3768, pending colour search): e64e361f1500b6498c96da0ff4315761f1c5249fbbb4c12590d06eeddce058c9 // until 2026-12-06 (STE-3768, adjacency sort): a24eac2b27491a13ff9acf69d72ce8fd5051f46c211b40227acc10592a6fa153
  'joint tuning and native hull, fixed storage, 9 storage buffers': ['4b540daa20649da59ac05fd89f91ff8b91f17dd65b64e0d2ce9b578542a694dd', 2575], // until 2026-12-30 (STE-3003, scan pipelines once per device): 54c46650963c951f5a7cdbfb00a4c006b7763cdcf52b283e5ab6af6d7474356d, 2583 // until 2026-12-08 (STE-3773, moving support default): dd8ca02b28f312a9c191c8f51a1c182e15dc84262f03c97cea1f1b9b94c9032d, 2579 // until 2026-12-08 (STE-3768, pending colour search): cef5b9921a6353120da116f7d0b38d36a965984175ba57c7f6f81c8b51fe31db // until 2026-12-06 (STE-3768, adjacency sort): 1cec627c58b344d1cea6f039b69c5c5ad1b562097b60aeebaaac5326f6d8c971
  'particles and direct primal, 8 storage buffers': ['0caf968d21f8cb6195ed8b5a5fa743d224a973fbf5908a4b772fdb1976f52a34', 4288], // until 2026-12-30 (STE-3003, scan pipelines once per device): 245b726fcd958e7129d8217e9318341348e01a5463fa301c239a7db536fd5395, 4308 // until 2026-12-08 (STE-3773, moving support default): 00e716115e9fdc3132be40900fea278108985b5db68a6dd8b53ea066516624e8, 4302 // until 2026-12-08 (STE-3768, pending colour search): 7cabf391e251ac91d7ed20cafbea81f005c2828f34c9aeb682094c5e6f80b651 // until 2026-12-06 (STE-3768, adjacency sort): 93df634190ffc9938e098634156f80ddb7db0dc5ae5a38bbd4b5ff84598ae55c
  solver: ['b48294562b4913008df69574dc094edf0d79d05b7d9e1e32cb44b0b805f798c9', 1273], // until 2026-12-30 (STE-3003, scan pipelines once per device): 6a4e9b0481053f5982066a91d44b02bd7e39b103e11ad5ae3bfd8961add6ce22, 1285 // until 2026-12-08 (STE-3768, pending colour search): 5f0f421f809eb3c2ddef462c383aeb275dc76f7f5152fd26b85f67fcf60c7287 // until 2026-12-06 (STE-3768, adjacency sort): 7f5c3650ef72340db428e082d7621694a8a72a1df7f9618ea749afbde2f704f7
};

/**
 * 2026-12-04, lead-authorised: overflow guard 'rewind' by default (adaptive storage without sleep), STE-3729. The
 * Worlds' MAIN_FINGERPRINTS and DEFAULT_FINGERPRINTS are now those of its opt-out (HOLD, asserted to reproduce them
 * exactly); these are the default Worlds', whose guard also rewinds colours and contacts (fixed storage counts as
 * before, and a GpuSolver3D has no guard unless asked: their pins are unchanged).
 */
const HOLD = { contactOverflowGuard: 'hold' } as const;
const REWIND_FINGERPRINTS: Record<string, [string, number]> = {
  'joints and capsule, 8 storage buffers': ['df34d29fe2501280274de94a59bfb1cbb1024199434dc9c97e1d77627a3688aa', 2662], // until 2026-12-30 (STE-3003, scan pipelines once per device): 82549c1b0083417111706da30c54b8d835f0f6464951fdac89987c66a5203d24, 2678 // until 2026-12-08 (STE-3773, moving support default): a48860b46b501d71cab94afaef098225fd9cd644e7cb72fc0b97ff0cf8e65c82, 2672 // until 2026-12-08 (STE-3768, pending colour search): 7fbcc25a8a16a3fcdcb127e2d5774fefe6e147a817cf65f0960e88958d2a3d20 // until 2026-12-06 (STE-3768, adjacency sort): ab68357274e01c442d61760ed1439083d8055f1e81189fd6b8c53b408237d5fc
  'joint tuning and native hull, fixed storage, 9 storage buffers': ['4b540daa20649da59ac05fd89f91ff8b91f17dd65b64e0d2ce9b578542a694dd', 2575], // until 2026-12-30 (STE-3003, scan pipelines once per device): 54c46650963c951f5a7cdbfb00a4c006b7763cdcf52b283e5ab6af6d7474356d, 2583 // until 2026-12-08 (STE-3773, moving support default): dd8ca02b28f312a9c191c8f51a1c182e15dc84262f03c97cea1f1b9b94c9032d, 2579 // until 2026-12-08 (STE-3768, pending colour search): cef5b9921a6353120da116f7d0b38d36a965984175ba57c7f6f81c8b51fe31db // until 2026-12-06 (STE-3768, adjacency sort): 1cec627c58b344d1cea6f039b69c5c5ad1b562097b60aeebaaac5326f6d8c971
  'particles and direct primal, 8 storage buffers': ['f84338d05a7ad9e9b24d02ae765e6392cbdfca2b81f13ffe29a73f8900d25f4e', 4317], // until 2026-12-30 (STE-3003, scan pipelines once per device): 86cfe3d4b9a64b3f46f9a2c2b7b9c6ac49f2250b2a889f0c407fa952d19478c3, 4337 // until 2026-12-08 (STE-3773, moving support default): 5dd2e1fb56d4a5dd8663a0e9d198dd06f35e47ac170d6d1097f8be8a97231e2e, 4331 // until 2026-12-08 (STE-3768, pending colour search): d2da17ee955407eb78a33782fa8239e9556bc4c3219da590387c5f4ac863ac34 // until 2026-12-06 (STE-3768, adjacency sort): 3671710cbe0fac691c73c8ea8d7318492b23eb4a277ae602a5263da4a0b60dd4
};

const fingerprint = (log: string[]): [string, number] => [sha(log.join('\n')), log.length];

test('without bodyFrameInertia (absent or false) a World and a GpuSolver3D do exactly what origin/main did', async () => {
  for (const [name, [storage, defaults]] of Object.entries(WORLDS)) {
    const extra = { ...INDIRECT, ...defaults, ...OPT_OUT, ...HOLD };
    const { log, modules } = await world(storage, extra);
    assert.deepEqual((await world(storage, extra)).log, log, `${name}: deterministic`);
    assert.deepEqual(fingerprint(log), MAIN_FINGERPRINTS[name], name);
    assert.deepEqual(fingerprint((await world(storage, { ...extra, bodyFrameInertia: false })).log), MAIN_FINGERPRINTS[name], `${name}, false`);
    assert.ok(!modules.some((code) => code.includes('worldInertia')), `${name}: no body-frame inertia code`);
    assert.deepEqual(fingerprint((await world(storage, { ...INDIRECT, ...defaults, ...HOLD })).log), DEFAULT_FINGERPRINTS[name], `${name}, hold`);
    assert.deepEqual(fingerprint((await world(storage, { ...INDIRECT, ...defaults, ...HOLD, bodyFrameInertia: false })).log), DEFAULT_FINGERPRINTS[name], `${name}, hold, false`);
    const { log: plain, modules: plainModules } = await world(storage, { ...INDIRECT, ...defaults });
    assert.deepEqual(fingerprint(plain), REWIND_FINGERPRINTS[name], `${name}, default`);
    assert.deepEqual(fingerprint((await world(storage, { ...INDIRECT, ...defaults, bodyFrameInertia: false })).log), REWIND_FINGERPRINTS[name], `${name}, default, false`);
    assert.ok(!plainModules.some((code) => code.includes('worldInertia')), `${name}, default: no body-frame inertia code`);
  }
  assert.deepEqual(fingerprint(solverLog(undefined, OPT_OUT).log), MAIN_FINGERPRINTS.solver);
  assert.deepEqual(fingerprint(solverLog(false, OPT_OUT).log), MAIN_FINGERPRINTS.solver);
  assert.deepEqual(fingerprint(solverLog().log), DEFAULT_FINGERPRINTS.solver);
  assert.deepEqual(fingerprint(solverLog(false).log), DEFAULT_FINGERPRINTS.solver);
  const mods = solveModules();
  assert.deepEqual([sha(mods.map(([n, c]) => `${n}\n${c}`).join('\n')), mods.length], MAIN_FINGERPRINTS.modules);
  for (const [name, code] of mods) assert.equal(bodyFrameInertiaWGSL(code, false), code, name);
});

const INERTIA_CODE = 'fn worldInertia(';
/** The log with every module's text replaced by whether it holds the body-frame inertia code. */
const shape = (log: string[]) => log.map((l) => (l.startsWith('module ') ? `module ${l.includes(INERTIA_CODE)}` : l));
const solveModule = (code: string) => code.includes('fn updateVelocities(');

test('with bodyFrameInertia the log differs in solve module texts only, and every solve module holds the variant', async () => {
  const scenarios: [string, () => Promise<ReturnType<typeof fakeDevice>>, () => Promise<ReturnType<typeof fakeDevice>>][] = [
    ...Object.entries(WORLDS).map(([name, [storage, extra]]) => [name, () => world(storage, extra), () => world(storage, { ...extra, bodyFrameInertia: true })] as [string, () => Promise<ReturnType<typeof fakeDevice>>, () => Promise<ReturnType<typeof fakeDevice>>]),
    ['solver', async () => solverLog(), async () => solverLog(true)],
  ];
  for (const [name, off, on] of scenarios) {
    const a = await off();
    const b = await on();
    // The same lines but for the module texts: solve modules now hold the variant, nothing else does
    const offShape = shape(a.log);
    const onShape = shape(b.log);
    assert.equal(onShape.length, offShape.length, name);
    for (let k = 0; k < offShape.length; k++) {
      if (offShape[k].startsWith('module ')) continue;
      assert.equal(onShape[k], offShape[k], `${name}: line ${k}`);
    }
    const offModules = a.modules;
    const onModules = b.modules;
    assert.equal(onModules.length, offModules.length, name);
    let solves = 0;
    for (const [k, code] of onModules.entries()) {
      if (solveModule(offModules[k])) {
        solves++;
        // The variant of exactly the module the default World compiled there
        const base = offModules[k].endsWith(DIRECT_PRIMAL_WGSL) ? offModules[k].slice(0, -DIRECT_PRIMAL_WGSL.length) : offModules[k];
        const expected = bodyFrameInertiaWGSL(base, true) + (base === offModules[k] ? '' : DIRECT_PRIMAL_WGSL);
        assert.equal(code, expected, `${name}: solve module ${k}`);
        assert.equal(code.split(INERTIA_CODE).length, 2, `${name}: module ${k} holds worldInertia once`);
        assert.equal(code.split('worldInertia(bodies[i].initialRot, I)').length, 2);
        assert.equal(code.split('gyroscopicSpin(rot, bodies[i].moment.xyz, angVel, dt, dynamic)').length, 2);
      } else {
        assert.equal(code, offModules[k], `${name}: module ${k} (not a solve module) is unchanged`);
      }
    }
    assert.ok(solves >= 2, `${name}: ${solves} solve modules`);
  }
});

test('the variant rewrites every built-in solve module, tuned and direct ones included, and refuses one it cannot', () => {
  for (const [name, code] of solveModules()) {
    if (!solveModule(code)) continue;
    const on = bodyFrameInertiaWGSL(code, true);
    assert.ok(on.startsWith('// Body-frame inertia (wgsl-body-inertia.ts)'), name);
    assert.equal(on.split('qadd(rot, spin * dt)').length, 3, `${name}: inertial target and warm start`);
    assert.equal(on.split('qadd(rot, angVel * dt)').length, 2, `${name}: a kinematic body keeps its own spin`);
    assert.equal(on.split('acc.ang = worldInertia(').length, 2, name);
    assert.equal(on.split('fn gyroscopicSpin(').length, 2, name);
  }
  // Applied after joint tuning, as the solver does, it composes with it
  const tuned = tuneJointsWGSL(solveWGSLFor('rigid', true, true, true), { alpha: 0.9, loadPenalty: 1 });
  assert.ok(bodyFrameInertiaWGSL(tuned, true).includes('JOINT_ALPHA'));
  assert.throws(() => bodyFrameInertiaWGSL(solveBodyAuxWGSL.replace('  bodies[i].inertialRot = qadd(rot, angVel * dt);\n', ''), true), /no longer holds warmStartBodies' inertial rotation/);
  assert.throws(() => bodyFrameInertiaWGSL(solveBodyAuxWGSL.replace('    acc.rAng = I * qsub(rot, bodies[i].inertialRot);\n', ''), true), /no longer holds accumulate's inertial rows/);
});

test('bodyFrameInertia refusals', async () => {
  const scene = new Solver();
  new Rigid(scene, [1, 1, 1], 1, 0.5, [0, 0, 0]);
  assert.throws(() => new GpuSolver3D(fakeDevice().device, scene, { spatialSort: false, bodyCapacity: 8, hulls: false, bodyFrameInertia: 1 as Any }), /bodyFrameInertia must be boolean/);
  assert.throws(() => new GpuSolver3D(fakeDevice().device, scene, { spatialSort: false, bodyCapacity: 8, hulls: false, bodyFrameInertia: true, shaders: { solve: solveWGSL } }), /bodyFrameInertia needs the built-in solve shaders/);
  await assert.rejects(World.create({ device: fakeDevice().device, maxBodies: 8, bodyFrameInertia: 'yes' as Any }), /bodyFrameInertia must be true or false/);
  const gpu = new GpuSolver3D(fakeDevice().device, scene, { spatialSort: false, bodyCapacity: 8, hulls: false, bodyFrameInertia: true });
  assert.equal(gpu.bodyFrameInertia, true);
  gpu.destroy();
});
