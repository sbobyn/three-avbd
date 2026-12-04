// Static triangle meshes (STE-3343, docs/WORLD_COLLIDERS_DESIGN.md §10 WC-3/WC-4, "Case 11") on a recording fake
// device (the pattern of tests/capsule-variant.test.ts; no GPU, no shader compilation):
//   - a World or solver with no geometry body makes, writes, compiles and dispatches exactly what origin/main
//     (9c8c62b) did: SHA-256 fingerprints of the whole recorded log of five scenarios (rigid bodies, native hulls,
//     fixed storage, particles, capsules), taken there before any mesh code existed.
// GPU behaviour is in tests-gpu/mesh-traversal.gpu.test.ts (and the mesh contacts tests).

import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { test } from 'node:test';
import { World, type WorldOptions } from '../src/lib/world.ts';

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

/**
 * A World's life without geometry: boxes, a sphere, a hull, a joint, a kinematic move, raycasts (module and
 * dispatches; the fake device never resolves the readback), bare and reusing steps, the box witness on and off,
 * a removal and a reuse of its slot, particles when the World has a region, a capsule when asked.
 */
async function noMeshWorld(storage: number, extra: Partial<WorldOptions>, capsule: boolean) {
  const f = fakeDevice(storage);
  const world = await World.create({ device: f.device, maxBodies: 64, ...extra });
  world.addBox({ size: [10, 1, 10], position: [0, -0.5, 0], fixed: true });
  const boxes = [0, 1, 2].map((i) => world.addBox({ size: [0.5, 0.5, 0.5], position: [i * 0.6, 0.3, 0] })!);
  world.addSphere({ radius: 0.2, position: [0, 1, 1] });
  if (capsule) world.addCapsule({ radius: 0.1, halfLength: 0.3, position: [-2, 1, 0] });
  else world.addHull({ points: [0, 0, 0, 0.4, 0, 0, 0, 0.4, 0, 0, 0, 0.4], position: [2, 1, 0] });
  world.addJoint(boxes[0], boxes[1], { anchorA: [0.3, 0, 0], anchorB: [-0.3, 0, 0] });
  const paddle = world.addBox({ size: [1, 0.2, 1], position: [3, 0.1, 0], fixed: true })!;
  if (extra.maxParticles) world.addParticles({ positions: [0, 2, 0, 0.1, 2, 0], radius: 0.02 });
  world.step();
  void world.raycasts([{ origin: [0, 5, 0], direction: [0, -1, 0] }, { origin: [3, 5, 0], direction: [0, -1, 0], maxDistance: 2 }]);
  paddle.moveTo([3.5, 0.1, 0]);
  world.update(3 / 60);
  world.step({ reuseManifolds: true });
  world.solver.params.deepestBoxWitness = true;
  world.step();
  world.solver.params.deepestBoxWitness = false;
  boxes[2].remove();
  world.addBox({ size: [0.5, 0.5, 0.5], position: [0, 2, 0] });
  world.update(2 / 60);
  void world.raycast([0, 5, 0], [0, -1, 0]);
  world.destroy();
  return f;
}

const SCENARIOS: Record<string, [number, Partial<WorldOptions>, boolean]> = {
  'adaptive, 8 storage buffers': [8, {}, false],
  'adaptive, 9 storage buffers (native hulls)': [9, {}, false],
  'fixed storage, 9 storage buffers': [9, { storage: { growth: 'fixed', pairs: 4096, contacts: 8192, manifolds: 4096, joints: 256, hullVec4s: 4096 } }, false],
  'particles, 8 storage buffers': [8, { maxParticles: 16 }, false],
  'capsules and particles, 8 storage buffers': [8, { maxParticles: 16 }, true],
};

/** SHA-256 of each scenario's log joined by newlines, and its length, taken on origin/main at 9c8c62b. */
const MAIN_FINGERPRINTS: Record<string, [string, number]> = {
  'adaptive, 8 storage buffers': ['54167d1c1e0e0ec43bfca0dd8ea54fc76d62dab8756b088a6c3d94eb206f3c3b', 3020],
  'adaptive, 9 storage buffers (native hulls)': ['56af9cd221a8bedb150d00f004b54d0dcd6f7c905c4f3980e74b94c39dc9e17e', 3025],
  'fixed storage, 9 storage buffers': ['6c0232238f29e268f7b3fc6add1c1070fa21872cbfdb8550a3446de85fd943b3', 2964],
  'particles, 8 storage buffers': ['a3b2a27dd3172f522f6ba9711458d88e922c6ac7e08bfea78fa63ee8cbb32369', 4907],
  'capsules and particles, 8 storage buffers': ['c804b2ded8d7140175966f43d9176bfdf2db588747b46e9eedd152fa506dd7f9', 4911],
};

test('a World with no geometry body makes, writes, compiles and dispatches what origin/main did (case 11)', async () => {
  const got: Record<string, [string, number]> = {};
  for (const [name, [storage, extra, capsule]] of Object.entries(SCENARIOS)) {
    const { log } = await noMeshWorld(storage, extra, capsule);
    assert.deepEqual((await noMeshWorld(storage, extra, capsule)).log, log, `${name}: deterministic`);
    got[name] = [sha(log.join('\n')), log.length];
  }
  assert.deepEqual(got, MAIN_FINGERPRINTS);
});
