// Static triangle meshes (STE-3343, docs/WORLD_COLLIDERS_DESIGN.md §10 WC-3/WC-4, "Case 11") on a recording fake
// device (the pattern of tests/capsule-variant.test.ts; no GPU, no shader compilation):
//   - a World or solver with no geometry body makes, writes, compiles and dispatches exactly what origin/main
//     (9c8c62b) did: SHA-256 fingerprints of the whole recorded log of five scenarios (rigid bodies, native hulls,
//     fixed storage, particles, capsules), taken there before any mesh code existed.
//   - the first static mesh (WC-4) compiles the routing broadphase, geometryContacts, the geometry args kernels,
//     emitStaged and (on the next raycast) the geometry raycast variant, and nothing else: the contacts module is
//     not recompiled, the new layouts bind 5 and 2 storage buffers, no layout grows, and a detecting step
//     dispatches geometryPairArgs, then argsPairs and the narrowphase, then geometryContacts, stagedArgs and emitStaged;
//   - capsules (WC-5): without one, the geometry modules are WC-4's byte for byte (SHA-256 pinned from origin/main at
//     6eafcf6); with one, in either order, only geometryContacts changes (its capsule variant) and no layout is added;
//   - the refusals (fixed storage, custom contact shaders, a collision backend, SDF, sensors, mass options,
//     moving or freeing a mesh) and capabilities.staticMeshes.
// GPU behaviour is in tests-gpu/mesh-traversal.gpu.test.ts and tests-gpu/static-mesh.gpu.test.ts.

import assert from 'node:assert/strict';
import { beforeContactFixes } from './helpers/contact-text.ts';
import { createHash } from 'node:crypto';
import { test } from 'node:test';
import { World, type WorldOptions } from '../src/lib/world.ts';
import { makeRaycastWGSL } from '../src/avbd3d/gpu/raycast.ts';
import { makeBroadphaseWGSL, makeCapsuleContactsWGSL, makeParticleContactsWGSL } from '../src/avbd3d/gpu/wgsl-collision.ts';
import { emitStagedWGSL, geometryArgsWGSL, geometryContactsWGSL, makeGeometryContactsWGSL } from '../src/avbd3d/gpu/wgsl-geometry.ts';
import { GpuSolver3D } from '../src/avbd3d/gpu/solver.ts';
import { contactsWGSL } from '../src/avbd3d/gpu/wgsl-collision.ts';
import { Rigid } from '../src/avbd3d/ref/body.ts';
import { Solver } from '../src/avbd3d/ref/solver.ts';
import { gridMesh } from './helpers/meshes.ts';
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

/**
 * A World's life without geometry: boxes, a sphere, a hull, a joint, a kinematic move, raycasts (module and
 * dispatches; the fake device never resolves the readback), bare and reusing steps, the box witness on and off,
 * a removal and a reuse of its slot, particles when the World has a region, a capsule when asked.
 */
async function noMeshWorld(storage: number, extra: Partial<WorldOptions>, capsule: boolean) {
  const f = fakeDevice(storage);
  // clashFallback: 'serial': this pins the pre-2026-12-06 default (lead's ruling, 2026-12-06, STE-3768)
  const world = await World.create({ clashFallback: 'serial', device: f.device, maxBodies: 64, ...extra });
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
  'adaptive, 8 storage buffers': ['8602d4ebc000dfb034a90ac511d96fce731fa4cd6271ee2221fd5f9aa8a95e88', 3010], // until 2026-12-30 (STE-3003, scan pipelines once per device): f7f21978989b6f0cf337869c7dc6ee3dbe64dacfde0131c865c1b41895bbddde, 3022 // until 2026-12-08 (STE-3773, moving support default): fdcc0d7c5cc2bec8284f26249ae189c2af9169572d2c395a6edaf2a238ad107a, 3020 // until 2026-12-08 (STE-3768, pending colour search): 52d525124b984905bf9935b415b71cea0f4b65b908c90f1bef19c6dfecf91975 // until 2026-12-06 (STE-3768, adjacency sort): 54167d1c1e0e0ec43bfca0dd8ea54fc76d62dab8756b088a6c3d94eb206f3c3b
  'adaptive, 9 storage buffers (native hulls)': ['77b1070c04cf3639f83b72f2f2f57460a242c78c3ffc5a33197fd018343b9815', 3015], // until 2026-12-30 (STE-3003, scan pipelines once per device): b41f5fed4e9bec166aff6d32172c721ab21e458c896d63ad5efe4c62dd155e9a, 3027 // until 2026-12-08 (STE-3773, moving support default): fbd24e8d818d299d98585a351ec19d277f274f380ff4a3d9d0e4aafcd84283d9, 3025 // until 2026-12-08 (STE-3768, pending colour search): 2127e046b57ff3c559d156c8453c0a43237e4cd5adb5cf218403c6369a088931 // until 2026-12-06 (STE-3768, adjacency sort): 56af9cd221a8bedb150d00f004b54d0dcd6f7c905c4f3980e74b94c39dc9e17e
  'fixed storage, 9 storage buffers': ['f21ada8cbe3f51b1aa6954524547d683eda9812831b4f139dbce688cd6493917', 2958], // until 2026-12-30 (STE-3003, scan pipelines once per device): b444addf8e20a13f938d973c1a3bd51bd68ff1dedc86ce81b94d4e450fb65bc8, 2966 // until 2026-12-08 (STE-3773, moving support default): 923eb7dbb09a38fc79be944e792609a82b9920f39f7b3a0bf74d41c32ae6b84d, 2964 // until 2026-12-08 (STE-3768, pending colour search): 05e5b5495d14966e2cd1a43800cea5f4cbdb71ea3b9f0eb888482c534e6ef38c // until 2026-12-06 (STE-3768, adjacency sort): 6c0232238f29e268f7b3fc6add1c1070fa21872cbfdb8550a3446de85fd943b3
  'particles, 8 storage buffers': ['de5bb58a06d8940aaaccf01f2872b2dc306424082bf9d63362e7d4aba6be512a', 4893], // until 2026-12-30 (STE-3003, scan pipelines once per device): 0ea87be82a670401140319cb87547c3e8ab073bad89f5b86c021d56c9ed1ddd2, 4909 // until 2026-12-08 (STE-3773, moving support default): 86f868eb38cb0b25d94b3dc34a3981507179508db2804381056a9e30da78f019, 4907 // until 2026-12-08 (STE-3768, pending colour search): 7566b2c574a97a04a74f5a137f70dee02be986d811c68d17a5b7ea556d1bb8eb // until 2026-12-06 (STE-3768, adjacency sort): a3b2a27dd3172f522f6ba9711458d88e922c6ac7e08bfea78fa63ee8cbb32369
  'capsules and particles, 8 storage buffers': ['6919372bca2f5c32fcf76bbe6849acc3156f4c60ff7d5b5ef2b16dc77c550aea', 4897], // until 2026-12-30 (STE-3003, scan pipelines once per device): 9ef164eb8bf08a2bbc71cd87f9f340145156b5c4f780f2084c4e0f02e7bf3595, 4913 // until 2026-12-08 (STE-3773, moving support default): 09c8c8edf2399662aa1b33c0978bfb4aaaa3dd6cf534be8941108a8056682b5a, 4911 // until 2026-12-08 (STE-3768, pending colour search): b9487391f651d9a2797675a995f03c76a8245a5e3d84e0697335f6ad6cc4a9b2 // until 2026-12-06 (STE-3768, adjacency sort): c804b2ded8d7140175966f43d9176bfdf2db588747b46e9eedd152fa506dd7f9
};

/**
 * 2026-12-04, lead-authorised: update guard and hull vertex contacts on by default, STE-3702. MAIN_FINGERPRINTS are
 * now those of the update guard's and hull vertex contacts' opt-outs (OPT_OUT, asserted to reproduce them exactly);
 * these are the default World's, whose solve and particle modules hold the guard's lines and whose hull contacts
 * modules (native hulls) the vertex rows.
 */
const OPT_OUT = { stability: { updateGuard: false }, hullVertexContacts: false };
const DEFAULT_FINGERPRINTS: Record<string, [string, number]> = {
  'adaptive, 8 storage buffers': ['bc9c8dc0777e13afea961c14ea5af590d2d13282e8e9c372a1df5232a7c25a66', 3010], // until 2026-12-30 (STE-3003, scan pipelines once per device): bd289f34c8aa54c42ed2816d424da125ab90d3b85fd02e51dd3c1794e21cfaa5, 3022 // until 2026-12-08 (STE-3773, moving support default): b22313aa13a7f4dcf3d5388dd14c8a397fbb4a86e837e0e0b9455181e3f15d29, 3020 // until 2026-12-08 (STE-3768, pending colour search): aed508148793419b371a19c51cf7a156c23e399ef8b918af22b66746997e6bd5 // until 2026-12-06 (STE-3768, adjacency sort): e5d92cf4140a5e6f34990b01ed0ee9b515cde5e22869ee4593a97f43dc266921
  'adaptive, 9 storage buffers (native hulls)': ['b753e622660cab934429751ae06aca4b79565540e3d52c4419929b1d415467f2', 3015], // until 2026-12-30 (STE-3003, scan pipelines once per device): 43f7e9895036d119fafa3577ef16e92978f327c8d0683dc17fe81fcb8a7f8e95, 3027 // until 2026-12-08 (STE-3773, moving support default): f33bed57ad029483a67cd2774b21e7c893c0e8139dc618d6869844e77417e4db, 3025 // until 2026-12-08 (STE-3768, pending colour search): a302adb91988a9d12dcd4ec5335b0a5dfee6de2ac8ee448b2670e01e711bb57b // until 2026-12-06 (STE-3768, adjacency sort): e65b576b71ae08b96753cfe90a4de2acc9ce6948e524f9b74892a3e0e79c113b
  'fixed storage, 9 storage buffers': ['0df767c40bfa4c731f36ebd98d0ca811dfaeecd3efdee1c438da69c8d7350b7e', 2958], // until 2026-12-30 (STE-3003, scan pipelines once per device): 0dfeff25a4f366cd7553ec2a62e9577c1ccd359e229e6c46e0ca61c50b137af2, 2966 // until 2026-12-08 (STE-3773, moving support default): c683c2769de6e5766dbaa6e4ab3b04e61ecda11523b17d3b6056daea4e6ba3aa, 2964 // until 2026-12-08 (STE-3768, pending colour search): 2ade197401ab8239f3611866a09668a97b8bf9ebf8c6122c2594a9a0341abf77 // until 2026-12-06 (STE-3768, adjacency sort): 432d85d2faa894393f06a3003950716d807d5990132c4c3e7560ac1f96f0db99
  'particles, 8 storage buffers': ['e26beb983ec7814d099a2fd6689309ab2ff74eb42d62de5f5bd15ed41440e155', 4893], // until 2026-12-30 (STE-3003, scan pipelines once per device): 9d45960f3ad965e8c56b25cb7250a9d71d0718098d5fabecc2727468d0a9222c, 4909 // until 2026-12-08 (STE-3773, moving support default): dc35f02cc9cd31323422f483e9a8631801e256bf83e4611cbda7069c8077046b, 4907 // until 2026-12-08 (STE-3768, pending colour search): d3c19e3c4bd8448247cb24670dc63a3e22a13663517791718d020925a1e27568 // until 2026-12-06 (STE-3768, adjacency sort): 28420fe43a60863d262fc12c81aa7562308e9b6162bf83e5a62306d536f5ac26
  'capsules and particles, 8 storage buffers': ['2142318b2c2ef4dacba42850d95961e0517d8a7bae51ee611e5919d3c54ddd30', 4897], // until 2026-12-30 (STE-3003, scan pipelines once per device): de7e3aa7a0e427402217e08577fc3b69c53e4ed77711559d1dc06fa4ec7cd46b, 4913 // until 2026-12-08 (STE-3773, moving support default): e6ee0a4a7d146abd8017890d06f937aadbde29b1b319f331b1d82230294b5c70, 4911 // until 2026-12-08 (STE-3768, pending colour search): 2f7e052bd1c43c0d8f899360ffc3cbfa0381c2b422a5b46acd24bb4c8f3c926c // until 2026-12-06 (STE-3768, adjacency sort): b58d1a060efde8598e7f37064b713701ac504f5bd96209ac0737b616087cf587
};

/**
 * 2026-12-04, lead-authorised: overflow guard 'rewind' by default (adaptive storage without sleep), STE-3729.
 * MAIN_FINGERPRINTS and DEFAULT_FINGERPRINTS are now those of its opt-out (HOLD, asserted to reproduce them exactly);
 * these are the default World's, whose guard also rewinds colours and contacts (fixed storage counts as before: its
 * pin is unchanged).
 */
const HOLD = { contactOverflowGuard: 'hold' } as const;
const REWIND_FINGERPRINTS: Record<string, [string, number]> = {
  'adaptive, 8 storage buffers': ['831f6f46673d15dbff0aa781b475ae7a99241703fdf0c44fe31a9a15c77483f5', 3042], // until 2026-12-30 (STE-3003, scan pipelines once per device): b3554cd4edebc3b5648c21d9beb5211aaf5b61ed32a17918fbb8454c0bf41ce7, 3054 // until 2026-12-08 (STE-3773, moving support default): 79e2074e4725de5005f73b40e03e21b49b52f48d1f87f36a5ec1321c4e51e3df, 3052 // until 2026-12-08 (STE-3768, pending colour search): 8a4d4a7d361b78375d59febeb7398afe1993eefa27c77162ec8bc6696b029be1 // until 2026-12-06 (STE-3768, adjacency sort): 33d6902aab7a8dff1e998b1e944a33dde12f95dbb250d517ccc980e4978bc259
  'adaptive, 9 storage buffers (native hulls)': ['50392355ed65e7e40e5ab168349a873c0305958def0aa7f0d7c221a102baf081', 3047], // until 2026-12-30 (STE-3003, scan pipelines once per device): fa0b46898fd780af3b154c6762755bd047b117593804a9ad2cec223b2ada67f5, 3059 // until 2026-12-08 (STE-3773, moving support default): b0e9857641eab0db010ac230fb1104a8b1a5e5d6ba2901b10bb6f077b7103e51, 3057 // until 2026-12-08 (STE-3768, pending colour search): 8f5d622436982c394d1f4158cf43b5cba3ce2fe232defee4013d711a47e52e8b // until 2026-12-06 (STE-3768, adjacency sort): 4b62c3b9a3e313e800aba923d014c2f688f5f5fadd24a945f6099db08d7cb04e
  'fixed storage, 9 storage buffers': ['0df767c40bfa4c731f36ebd98d0ca811dfaeecd3efdee1c438da69c8d7350b7e', 2958], // until 2026-12-30 (STE-3003, scan pipelines once per device): 0dfeff25a4f366cd7553ec2a62e9577c1ccd359e229e6c46e0ca61c50b137af2, 2966 // until 2026-12-08 (STE-3773, moving support default): c683c2769de6e5766dbaa6e4ab3b04e61ecda11523b17d3b6056daea4e6ba3aa, 2964 // until 2026-12-08 (STE-3768, pending colour search): 2ade197401ab8239f3611866a09668a97b8bf9ebf8c6122c2594a9a0341abf77 // until 2026-12-06 (STE-3768, adjacency sort): 432d85d2faa894393f06a3003950716d807d5990132c4c3e7560ac1f96f0db99
  'particles, 8 storage buffers': ['2b6c81e054310ab7ab512aca655944c4efe063b4ee90e9ba4784455071b3520a', 4925], // until 2026-12-30 (STE-3003, scan pipelines once per device): 0b8bf654d736f746bda562c70dd65c40dc4c757caa7a4866eba336960e56b1e7, 4941 // until 2026-12-08 (STE-3773, moving support default): 25fd5e357b75b4fa55875b789d7fb4de3dbf6805fda510b761e2efbbec15ca9e, 4939 // until 2026-12-08 (STE-3768, pending colour search): 351cc91cdd3099d890bbe8e53c397d5245c665faf18ffaed5de547f122d9eed0 // until 2026-12-06 (STE-3768, adjacency sort): 8b35dd2c0375d9d250040e51340912c2af54d7179be8c2d99a6d82b167fc4f97
  'capsules and particles, 8 storage buffers': ['dd29466de1445ad95e1168709a14c0b4d09fd81fce11415cef9c0897762f650d', 4929], // until 2026-12-30 (STE-3003, scan pipelines once per device): 092d9aaa636ae976881fc44d307061d744e3b5f265fa36973356e32c075f6ba8, 4945 // until 2026-12-08 (STE-3773, moving support default): 081f219606b4f29e2a7a5a70c3c7b8b0786aecd8ffcb73fdd347e3e1e087cc19, 4943 // until 2026-12-08 (STE-3768, pending colour search): ec5e0bae4158a13cc4e787237b88194262e1e49c079311a50e1ac76c38c253db // until 2026-12-06 (STE-3768, adjacency sort): e75cb0663e4e59384e7fd4563fd3825367a58136c31d721b18af2a7cd208a9e9
};

test('a World with no geometry body makes, writes, compiles and dispatches what origin/main did (case 11)', async () => {
  const got: Record<string, [string, number]> = {};
  for (const [name, [storage, extra, capsule]] of Object.entries(SCENARIOS)) {
    const { log } = await noMeshWorld(storage, { ...INDIRECT, ...extra, ...OPT_OUT, ...HOLD }, capsule);
    assert.deepEqual((await noMeshWorld(storage, { ...INDIRECT, ...extra, ...OPT_OUT, ...HOLD }, capsule)).log, log, `${name}: deterministic`);
    got[name] = [sha(log.join('\n')), log.length];
  }
  assert.deepEqual(got, MAIN_FINGERPRINTS);
  for (const [name, [storage, extra, capsule]] of Object.entries(SCENARIOS)) {
    const { log: held } = await noMeshWorld(storage, { ...INDIRECT, ...extra, ...HOLD }, capsule);
    assert.deepEqual([sha(held.join('\n')), held.length], DEFAULT_FINGERPRINTS[name], `${name}, hold`);
    const { log } = await noMeshWorld(storage, { ...INDIRECT, ...extra }, capsule);
    assert.deepEqual((await noMeshWorld(storage, { ...INDIRECT, ...extra }, capsule)).log, log, `${name}, default: deterministic`);
    assert.deepEqual([sha(log.join('\n')), log.length], REWIND_FINGERPRINTS[name], `${name}, default`);
  }
});

/** Storage buffers (not uniforms) of the widest layout logged. */
const widestLayout = (log: string[]) => Math.max(...log.filter((l) => l.startsWith('layout ')).map((l) => (JSON.parse(l.slice(l.indexOf('['))) as Any[]).filter((e) => e.buffer && e.buffer.type !== 'uniform').length));
const storageOf = (log: string[], label: string) => {
  const line = log.find((l) => l.startsWith(`layout ${label} [`))!;
  return (JSON.parse(line.slice(line.indexOf('['))) as Any[]).filter((e) => e.buffer.type !== 'uniform').length;
};
const traceModules = (modules: string[]) => modules.filter((code) => code.includes('fn trace('));
const floor = () => gridMesh(4, 4, 1);
/** The geometryContacts modules among those compiled (a new dynamic body also compiles unrelated ones, such as the colouring scan). */
const geometryModules = (modules: string[]) => modules.filter((code) => code.includes('fn geometryContacts('));

test('the geometry variants are compiled only once a static mesh arrives, with no layout grown (case 11)', async () => {
  for (const [storage, extra] of [[8, {}], [9, {}], [8, { maxParticles: 16 }]] as [number, Partial<WorldOptions>][]) {
    const particles = Boolean(extra.maxParticles);
    const f = fakeDevice(storage);
    const world = await World.create({ device: f.device, maxBodies: 32, ...extra });
    world.addBox({ size: [10, 1, 10], position: [0, -0.5, 0], fixed: true });
    world.addSphere({ radius: 0.2, position: [0, 1, 0] });
    world.step();
    void world.raycast([0, 5, 0], [0, -1, 0]);
    assert.equal(world.capabilities.staticMeshes, true);
    assert.ok(!f.modules.some((code) => code.includes('geometryContacts') || code.includes('C_GEOMETRY_PAIRS')), 'no geometry code before a mesh');
    const before = f.modules.length;
    const logBefore = f.log.length;
    const mesh = world.addStaticMesh(floor(), { position: [0, 0.01, 0] })!;
    assert.equal(mesh.shape, 'mesh');
    assert.equal(mesh.fixed, true);
    assert.equal(mesh.cook!.triangles, 32);
    const added = f.modules.slice(before);
    assert.deepEqual(added, [makeBroadphaseWGSL(particles, false, true), geometryArgsWGSL, geometryContactsWGSL, emitStagedWGSL], 'the four geometry modules, and no contacts module');
    assert.ok(!added.some((code) => code === contactsWGSL || code === makeParticleContactsWGSL(false, false, false)), 'the contacts module is not recompiled');
    assert.equal(storageOf(f.log, 'geometry contacts 3d'), 5);
    assert.equal(storageOf(f.log, 'geometry args 3d'), 2);
    assert.ok(widestLayout(f.log) <= storage, `at most ${storage} storage buffers per layout`);
    assert.ok(f.log.slice(logBefore).some((l) => l.startsWith('buf geometry staging 3d ')), 'the staging buffer');
    world.step();
    const step = f.log.slice(f.log.lastIndexOf('begin avbd3d step')).filter((l) => l.startsWith('pipe '));
    const order = ['geometryPairArgs', 'argsPairs', 'narrowphase', 'geometryContacts', 'stagedArgs', 'emitStaged', 'argsContacts'].map((e) => step.indexOf(`pipe ${e}`));
    assert.ok(order.every((k, i) => k >= 0 && (i === 0 || k > order[i - 1])), `dispatch order ${order}`);
    void world.raycast([0, 5, 0], [0, -1, 0]);
    assert.deepEqual(traceModules(f.modules), [makeRaycastWGSL(false), makeRaycastWGSL(false, true)]);
    // A second mesh compiles nothing; removing both keeps the variants (sticky, as capsules')
    const settled = f.modules.length;
    const second = world.addStaticMesh(floor(), { position: [0, -2, 0], doubleSided: true })!;
    world.step();
    void world.raycast([0, 5, 0], [0, -1, 0]);
    // (An appended body rescans adjacency, as any body does)
    assert.ok(!f.modules.slice(settled).some((code) => code.includes('C_GEOMETRY_PAIRS') || code.includes('fn trace(')), 'no geometry or raycast module again');
    mesh.remove();
    second.remove();
    world.step();
    world.destroy();
  }
});

/** SHA-256 of the geometry modules (and the routing broadphase) on origin/main at 6eafcf6 (WC-4), before WC-5. */
const MAIN_GEOMETRY_MODULES: Record<string, string> = {
  geometryContacts: '695ce559a7739e2de015ee141c361c21426e2556d40eaebe035be2938e09dfb7',
  // STE-4444, 2026-12-31. emitStaged carries the triangle gap and reprojects sticking points relative to the shape.
  // Before storing the gap at 71731ee7: 68c0a1aa.
  // Previous at 7923f257 in test order: 9c79f4a9.
  emitStaged: 'be04fd61f38419f0ba5749e83276e463a9a30fdbd2054cf1e60f6d2f79d130ee',
  geometryArgs: 'dfdaecbd539375bc6029cbef5bb2901ec25c8de3024b2fbd8964f7f348222a6b',
  broadphase: '83429116ce5b23de2c8552cbaf499d13740495f566f783938dc7c37fc0e1a54f',
  broadphaseParticles: 'e3c297cbcb22bf166963554299a2a512952f486c5c3078eb796bd24064e3f653',
};

test('capsules (WC-5): a mesh World without them compiles WC-4\'s geometry modules; with them only geometryContacts changes, in either order', async () => {
  assert.deepEqual({
    geometryContacts: sha(geometryContactsWGSL), emitStaged: sha(emitStagedWGSL), geometryArgs: sha(geometryArgsWGSL),
    broadphase: sha(makeBroadphaseWGSL(false, false, true)), broadphaseParticles: sha(makeBroadphaseWGSL(true, false, true)),
  }, MAIN_GEOMETRY_MODULES);
  assert.equal(makeGeometryContactsWGSL(false), geometryContactsWGSL);
  const capsuleGeometry = makeGeometryContactsWGSL(true);
  assert.ok(capsuleGeometry.includes('fn capsuleContacts(') && !geometryContactsWGSL.includes('fn capsuleContacts('));
  const layouts = (log: string[]) => log.filter((l) => l.startsWith('layout ')).length;
  const warnings: string[] = [];
  const warn = console.warn;
  console.warn = (message: string) => void warnings.push(message);
  try {
    for (const [storage, extra] of [[8, {}], [9, {}], [8, { maxParticles: 16 }]] as [number, Partial<WorldOptions>][]) {
      const particles = Boolean(extra.maxParticles);
      // A mesh, then a capsule: the capsule narrowphase and geometryContacts' capsule variant, no layout
      const f = fakeDevice(storage);
      const world = await World.create({ device: f.device, maxBodies: 32, ...extra });
      world.addSphere({ radius: 0.2, position: [0, 1, 0] });
      world.addStaticMesh(floor());
      world.step();
      const before = f.modules.length;
      const layoutsBefore = layouts(f.log);
      world.addCapsule({ radius: 0.1, halfLength: 0.3, position: [1, 1, 0] });
      assert.deepEqual(f.modules.slice(before), [makeCapsuleContactsWGSL(false, false, false, particles), capsuleGeometry], `${storage}, ${JSON.stringify(extra)}: mesh then capsule`);
      assert.equal(layouts(f.log), layoutsBefore, 'no layout added');
      world.step();
      void world.raycast([0, 5, 0], [0, -1, 0]);
      assert.deepEqual(traceModules(f.modules), [makeRaycastWGSL(true, true)]);
      assert.equal(warnings.length, 0, `no pass-through warning for capsules: ${warnings}`);
      // (Until WC-6 a dynamic box passed through and was warned of once; now it collides: the box variant, no warning)
      const boxesBefore = f.modules.length;
      world.addBox({ size: [0.3, 0.3, 0.3], position: [2, 1, 0] });
      world.addBox({ size: [0.3, 0.3, 0.3], position: [3, 1, 0] });
      world.step();
      assert.deepEqual(geometryModules(f.modules.slice(boxesBefore)), [makeGeometryContactsWGSL(true, false, true, false)], 'the box variant over the capsule one');
      assert.equal(warnings.length, 0);
      world.destroy();

      // A capsule, then a mesh: the geometry modules with the capsule variant in place of the plain one
      const g = fakeDevice(storage);
      const other = await World.create({ device: g.device, maxBodies: 32, ...extra });
      other.addCapsule({ radius: 0.1, halfLength: 0.3, position: [1, 1, 0] });
      other.step();
      const settled = g.modules.length;
      other.addStaticMesh(floor());
      assert.deepEqual(g.modules.slice(settled), [makeBroadphaseWGSL(particles, false, true), geometryArgsWGSL, capsuleGeometry, emitStagedWGSL], `${storage}, ${JSON.stringify(extra)}: capsule then mesh`);
      assert.ok(widestLayout(g.log) <= storage, `at most ${storage} storage buffers per layout`);
      assert.equal(storageOf(g.log, 'geometry contacts 3d'), 5);
      other.step();
      assert.equal(warnings.length, 0);
      other.destroy();
    }
  } finally {
    console.warn = warn;
  }
});

test('boxes and hulls (WC-6): only a dynamic one with a mesh compiles their geometryContacts variant, in either order, with no layout added', async () => {
  assert.equal(makeGeometryContactsWGSL(false, false, false, false), geometryContactsWGSL);
  const boxes = makeGeometryContactsWGSL(false, false, true, false);
  const both = makeGeometryContactsWGSL(false, false, true, true);
  assert.ok(boxes.includes('fn polyContacts(') && !boxes.includes('geometry[P.vs + v]') && both.includes('geometry[P.vs + v]'));
  assert.ok(!geometryContactsWGSL.includes('fn polyContacts(') && !makeGeometryContactsWGSL(true).includes('fn polyContacts('));
  // (Labelled layouts: a new dynamic body also makes the colouring scan's unlabelled ones)
  const layouts = (log: string[]) => log.filter((l) => l.startsWith('layout ') && !l.startsWith('layout undefined ')).length;
  const warnings: string[] = [];
  const warn = console.warn;
  console.warn = (message: string) => void warnings.push(message);
  const hull = { points: [0, 0, 0, 0.4, 0, 0, 0, 0.4, 0, 0, 0, 0.4] };
  try {
    for (const [storage, extra] of [[8, {}], [9, {}], [8, { maxParticles: 16 }]] as [number, Partial<WorldOptions>][]) {
      const particles = Boolean(extra.maxParticles);
      const native = storage >= 9;
      const label = `${storage}, ${JSON.stringify(extra)}`;
      // A mesh with a fixed box: the plain module; a dynamic box: its variant; a hull: the hull variant where hulls are native
      const f = fakeDevice(storage);
      const world = await World.create({ device: f.device, maxBodies: 32, ...extra });
      world.addBox({ size: [10, 1, 10], position: [0, -2, 0], fixed: true });
      world.addStaticMesh(floor());
      world.step();
      assert.ok(f.modules.includes(geometryContactsWGSL), `${label}: plain with a fixed box`);
      const layoutsBefore = layouts(f.log);
      let before = f.modules.length;
      const box = world.addBox({ size: [0.3, 0.3, 0.3], position: [1, 1, 0] })!;
      world.step();
      assert.deepEqual(geometryModules(f.modules.slice(before)), [boxes], `${label}: mesh then box`);
      before = f.modules.length;
      world.addBox({ size: [0.3, 0.3, 0.3], position: [2, 1, 0] });
      box.remove();
      world.step();
      assert.deepEqual(geometryModules(f.modules.slice(before)), [], `${label}: a second box compiles no geometry module`);
      world.addHull({ ...hull, position: [3, 1, 0] });
      world.step();
      assert.deepEqual(geometryModules(f.modules.slice(before)), native ? [both] : [], `${label}: a hull`);
      assert.equal(layouts(f.log), layoutsBefore, 'no layout added');
      assert.ok(widestLayout(f.log) <= storage, `at most ${storage} storage buffers per layout`);
      world.destroy();

      // A box, then a mesh: the geometry modules with the box variant in place of the plain one
      const g = fakeDevice(storage);
      const other = await World.create({ device: g.device, maxBodies: 32, ...extra });
      other.addBox({ size: [0.3, 0.3, 0.3], position: [1, 1, 0] });
      other.step();
      const settled = g.modules.length;
      other.addStaticMesh(floor());
      assert.deepEqual(g.modules.slice(settled), [makeBroadphaseWGSL(particles, false, true), geometryArgsWGSL, boxes, emitStagedWGSL], `${label}: box then mesh`);
      assert.equal(storageOf(g.log, 'geometry contacts 3d'), 5);
      other.destroy();

      // A fixed box made dynamic beside a mesh, and a hull alone (no box)
      const h = fakeDevice(storage);
      const third = await World.create({ device: h.device, maxBodies: 32, ...extra });
      const crate = third.addBox({ size: [0.3, 0.3, 0.3], position: [1, 1, 0], fixed: true })!;
      third.addStaticMesh(floor());
      third.step();
      before = h.modules.length;
      crate.setFixed(false);
      third.step();
      assert.deepEqual(geometryModules(h.modules.slice(before)), [boxes], `${label}: setFixed(false)`);
      third.destroy();
      if (native) {
        const k = fakeDevice(storage);
        const fourth = await World.create({ device: k.device, maxBodies: 32, ...extra });
        fourth.addHull({ ...hull, position: [3, 1, 0] });
        fourth.step();
        const settledHull = k.modules.length;
        fourth.addStaticMesh(floor());
        assert.deepEqual(geometryModules(k.modules.slice(settledHull)), [makeGeometryContactsWGSL(false, false, false, true)], `${label}: hull then mesh`);
        fourth.destroy();
      }
    }
    // (8-buffer devices warn that hulls collide as boxes there, as before)
    assert.deepEqual(warnings.filter((w) => !/bounding-box hull collisions/.test(w)), [], 'no mesh warning');
  } finally {
    console.warn = warn;
  }
});

test('static meshes are refused with fixed storage, custom contact shaders, a collision backend, SDF and sensors', async () => {
  const fixed = await World.create({ device: fakeDevice(9).device, maxBodies: 16, storage: { growth: 'fixed', pairs: 4096, contacts: 8192, manifolds: 4096, joints: 256, hullVec4s: 4096 } });
  assert.equal(fixed.capabilities.staticMeshes, false);
  assert.throws(() => fixed.addStaticMesh(floor()), /adaptive storage/);
  fixed.destroy();

  const backend = { prepare() {}, encode() {}, destroy() {} } as Any;
  const world = await World.create({ device: fakeDevice(8).device, maxBodies: 16 });
  world.addStaticMesh(floor());
  world.step();
  assert.throws(() => world.solver.setCollisionBackend(backend), /static meshes/);
  await assert.rejects(world.enableSdfCollisions(), /static meshes/);
  world.destroy();

  const other = await World.create({ device: fakeDevice(8).device, maxBodies: 16 });
  other.solver.setCollisionBackend(backend);
  assert.throws(() => other.addStaticMesh(floor()), /collision backend/);
  assert.equal(other.capabilities.staticMeshes, false);
  other.destroy();

  const scene = new Solver();
  new Rigid(scene, [1, 1, 1], 1, 0.5, [0, 0, 0]);
  const custom = new GpuSolver3D(fakeDevice().device, scene, { spatialSort: false, bodyCapacity: 8, hulls: false, shaders: { contacts: contactsWGSL } });
  assert.throws(() => custom.prepareGeometry(), /built-in contact shaders/);
  custom.destroy();

  const sensing = await World.create({ device: fakeDevice(8).device, maxBodies: 16 });
  sensing.addSphere({ radius: 0.2, sensor: true });
  sensing.step();
  assert.throws(() => sensing.addStaticMesh(floor()), /sensors/);
  sensing.destroy();
});

test('addStaticMesh checks its geometry and options, changing nothing, and a mesh moves (WC-11) but refuses release and sensing', async () => {
  const world = await World.create({ device: fakeDevice(8).device, maxBodies: 16 });
  assert.throws(() => world.addStaticMesh({ positions: [0, 0, 0, 1, 0, 0, 0, 0, NaN], indices: [0, 1, 2] }), /finite/);
  assert.throws(() => world.addStaticMesh({ positions: [0, 0, 0, 1, 0, 0, 2, 0, 0], indices: [0, 1, 2] }), /triangle/);
  assert.throws(() => world.addStaticMesh(null as Any), TypeError);
  for (const bad of [{ sensor: true }, { density: 1 }, { velocity: [1, 0, 0] }, { fixed: false }]) assert.throws(() => world.addStaticMesh(floor(), bad as Any), Error, JSON.stringify(bad));
  assert.throws(() => world.addStaticMesh(floor(), { edgeAngle: -1 }), RangeError);
  assert.throws(() => world.addStaticMesh(floor(), { weld: NaN }), RangeError);
  assert.equal(world.bodies.length, 0, 'nothing was added');
  assert.equal(world.solver.hasGeometry, false, 'nothing was compiled');
  const mesh = world.addStaticMesh(floor(), { position: [1, 2, 3] })!;
  // Its body sits at its box's centre: the grid's centre is its origin
  assert.deepEqual(mesh.position, [1, 2, 3]);
  // A mesh moves as a fixed body does (WC-11: tests-gpu/kinematic-mesh.gpu.test.ts)
  mesh.moveTo([1, 2, 4]);
  assert.throws(() => mesh.setFixed(false), /fixed/);
  assert.throws(() => mesh.setSensor(true), /never sensors/);
  // A three.js-like BufferGeometry (position attribute with getX/Y/Z, an index)
  const g = floor();
  const geometry = {
    getAttribute: () => ({ count: g.positions.length / 3, getX: (i: number) => g.positions[3 * i], getY: (i: number) => g.positions[3 * i + 1], getZ: (i: number) => g.positions[3 * i + 2] }),
    index: { count: g.indices.length, getX: (i: number) => g.indices[i] },
  };
  assert.deepEqual(world.addStaticMesh(geometry)!.cook, mesh.cook);
  world.destroy();
});
