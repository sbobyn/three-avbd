// Capsules (STE-3340, docs/SKELETON_COUPLING_DESIGN.md §3.3) on a recording fake device (the pattern of
// tests/world-particles.test.ts; no GPU, no shader compilation):
//   - a World that never adds a capsule makes, writes, compiles and dispatches exactly what origin/main
//     (46a00a8) did, raycasts included: SHA-256 fingerprints of the whole recorded log of four
//     scenarios, taken there before any capsule code existed;
//   - the capsule variants of the contacts and raycast modules are compiled only when a capsule arrives.
// GPU behaviour is in tests-gpu/capsules.gpu.test.ts.

import assert from 'node:assert/strict';
import { beforeContactFixes } from './helpers/contact-text.ts';
import { createHash } from 'node:crypto';
import { test } from 'node:test';
import { makeRaycastWGSL } from '../src/avbd3d/gpu/raycast.ts';
import { GpuSolver3D } from '../src/avbd3d/gpu/solver.ts';
import { contactsWGSL, makeCapsuleContactsWGSL } from '../src/avbd3d/gpu/wgsl-collision.ts';
import { Rigid } from '../src/avbd3d/ref/body.ts';
import { Capsule } from '../src/avbd3d/ref/capsule.ts';
import { Solver } from '../src/avbd3d/ref/solver.ts';
import { convexHull } from '../src/avbd3d/shapes.ts';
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

/**
 * A World's life without capsules: boxes, a sphere, a hull, a joint, a kinematic move, raycasts (their
 * module and dispatches; the fake device never resolves the readback), bare and reusing steps, the box
 * witness on and off, a removal and a reuse of its slot, and particles when the World has a region.
 */
async function noCapsuleWorld(storage: number, extra: Partial<WorldOptions>) {
  const f = fakeDevice(storage);
  // clashFallback: 'serial': this pins the pre-2026-12-06 default (lead's ruling, 2026-12-06, STE-3768)
  const world = await World.create({ clashFallback: 'serial', device: f.device, maxBodies: 64, ...extra });
  world.addBox({ size: [10, 1, 10], position: [0, -0.5, 0], fixed: true });
  const boxes = [0, 1, 2].map((i) => world.addBox({ size: [0.5, 0.5, 0.5], position: [i * 0.6, 0.3, 0] })!);
  world.addSphere({ radius: 0.2, position: [0, 1, 1] });
  world.addHull({ points: [0, 0, 0, 0.4, 0, 0, 0, 0.4, 0, 0, 0, 0.4], position: [2, 1, 0] });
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

const SCENARIOS: Record<string, [number, Partial<WorldOptions>]> = {
  'adaptive, 8 storage buffers': [8, {}],
  'adaptive, 9 storage buffers (native hulls)': [9, {}],
  'fixed storage, 9 storage buffers': [9, { storage: { growth: 'fixed', pairs: 4096, contacts: 8192, manifolds: 4096, joints: 256, hullVec4s: 4096 } }],
  'particles, 8 storage buffers': [8, { maxParticles: 16 }],
};

/** SHA-256 of each scenario's log joined by newlines, and its length, taken on origin/main at 46a00a8. */
const MAIN_FINGERPRINTS: Record<string, [string, number]> = {
  'adaptive, 8 storage buffers': ['a48fa5a58363ed3b1f11bfe8d3768113231c49d8640cda6ddeaa5a0c983f5b2d', 2903], // until 2026-12-30 (STE-3003, scan pipelines once per device): b055c37532df8b8c0573beaa67b07d981f7117e96e6b1f486f2b22020ceb4cdb, 2915 // until 2026-12-08 (STE-3773, moving support default): fb4b90d2a912b2e0f7f1fb1c3ed4a9bd357de501423f83e313edca69ead7d8a3, 2913 // until 2026-12-08 (STE-3768, pending colour search): 8eb0d794e5d8381fb163bdab555a159faf044e0fad722a55eec63d25e7e651b3 // until 2026-12-06 (STE-3768, adjacency sort): adde7dbe3cd2892ad2ac8ab46584608951d7c067d2035f1eb2bca3258d36ac1e
  'adaptive, 9 storage buffers (native hulls)': ['6138c9fcef19ebd0a7d3c2b53225a5501b8d7e215d32d76de1c4a404ae0214f3', 2908], // until 2026-12-30 (STE-3003, scan pipelines once per device): 23bab240cb3808b6b288705bad49d11752b41557462e4ed1f70680f91f160429, 2920 // until 2026-12-08 (STE-3773, moving support default): a29181d27566abced16773d67d0d5d57b61f9a91f58610e3cac715ea1d1d3ed1, 2918 // until 2026-12-08 (STE-3768, pending colour search): 9e7b2983eddcab32b6cd3730e922b9a8a7dd0697de38984da155c36ba4803066 // until 2026-12-06 (STE-3768, adjacency sort): bc9cdbc8d1acb4bbc994defe338c4a4787c42cd4aef84076883dcc172ed1d686
  'fixed storage, 9 storage buffers': ['30e0f666c7b60aff5164a21886a73d7758fb904199831a3b624de86ec5f6cb3d', 2930], // until 2026-12-30 (STE-3003, scan pipelines once per device): bfdaa113f808ffba94032f1f4e8468bc4f648cfd5a783723ac9fce84880d5d4d, 2938 // until 2026-12-08 (STE-3773, moving support default): 75730c1ddaf18daea44fd9741a95d3a47adc7ffed1a1d66f37d13dedfe4aa31b, 2936 // until 2026-12-08 (STE-3768, pending colour search): 16a573279bd2cea43f45b32e428f6cd94691664cc70ba9ccbbf0bb43a73edbc6 // until 2026-12-06 (STE-3768, adjacency sort): ec7f3b3d0dc084b96bf19de1c361a89571fcc7e474b2744c770e5be4d4a793f4
  'particles, 8 storage buffers': ['eca89bfce90d5ae4ab74faaf7030ab5b0258c05090228efc17dc85cc281dc402', 4786], // until 2026-12-30 (STE-3003, scan pipelines once per device): 6b3a44d75f74435214c995242761628e728cce63385c8ea8eb4445c1b75e5074, 4802 // until 2026-12-08 (STE-3773, moving support default): 1f819be423742dc9cf7414c362a1ce5c5d3fff20cac4c4dd567c110cc79a81e5, 4800 // until 2026-12-08 (STE-3768, pending colour search): 221199137452148b1351cf7c1a40fb88d53b70f959d3abed34ccde5e001831e5 // until 2026-12-06 (STE-3768, adjacency sort): 51ecf07335b0989e9336b1c516482a44b4592fb2592d43f9a0e303e349c365c5
};

/**
 * 2026-12-03, STE-3695: a default World's log now includes the contact overflow guard (its module,
 * layout, pipelines, held copies, bind group and passes); with contactOverflowGuard: false it still
 * equals the origin/main baseline above, asserted beside these. Recorded on the STE-3695 branch.
 */
const GUARDED_FINGERPRINTS: Record<string, [string, number]> = {
  'adaptive, 8 storage buffers': ['8602d4ebc000dfb034a90ac511d96fce731fa4cd6271ee2221fd5f9aa8a95e88', 3010], // until 2026-12-30 (STE-3003, scan pipelines once per device): f7f21978989b6f0cf337869c7dc6ee3dbe64dacfde0131c865c1b41895bbddde, 3022 // until 2026-12-08 (STE-3773, moving support default): fdcc0d7c5cc2bec8284f26249ae189c2af9169572d2c395a6edaf2a238ad107a, 3020 // until 2026-12-08 (STE-3768, pending colour search): 52d525124b984905bf9935b415b71cea0f4b65b908c90f1bef19c6dfecf91975 // until 2026-12-06 (STE-3768, adjacency sort): 54167d1c1e0e0ec43bfca0dd8ea54fc76d62dab8756b088a6c3d94eb206f3c3b
  'adaptive, 9 storage buffers (native hulls)': ['77b1070c04cf3639f83b72f2f2f57460a242c78c3ffc5a33197fd018343b9815', 3015], // until 2026-12-30 (STE-3003, scan pipelines once per device): b41f5fed4e9bec166aff6d32172c721ab21e458c896d63ad5efe4c62dd155e9a, 3027 // until 2026-12-08 (STE-3773, moving support default): fbd24e8d818d299d98585a351ec19d277f274f380ff4a3d9d0e4aafcd84283d9, 3025 // until 2026-12-08 (STE-3768, pending colour search): 2127e046b57ff3c559d156c8453c0a43237e4cd5adb5cf218403c6369a088931 // until 2026-12-06 (STE-3768, adjacency sort): 56af9cd221a8bedb150d00f004b54d0dcd6f7c905c4f3980e74b94c39dc9e17e
  'fixed storage, 9 storage buffers': ['f21ada8cbe3f51b1aa6954524547d683eda9812831b4f139dbce688cd6493917', 2958], // until 2026-12-30 (STE-3003, scan pipelines once per device): b444addf8e20a13f938d973c1a3bd51bd68ff1dedc86ce81b94d4e450fb65bc8, 2966 // until 2026-12-08 (STE-3773, moving support default): 923eb7dbb09a38fc79be944e792609a82b9920f39f7b3a0bf74d41c32ae6b84d, 2964 // until 2026-12-08 (STE-3768, pending colour search): 05e5b5495d14966e2cd1a43800cea5f4cbdb71ea3b9f0eb888482c534e6ef38c // until 2026-12-06 (STE-3768, adjacency sort): 6c0232238f29e268f7b3fc6add1c1070fa21872cbfdb8550a3446de85fd943b3
  'particles, 8 storage buffers': ['de5bb58a06d8940aaaccf01f2872b2dc306424082bf9d63362e7d4aba6be512a', 4893], // until 2026-12-30 (STE-3003, scan pipelines once per device): 0ea87be82a670401140319cb87547c3e8ab073bad89f5b86c021d56c9ed1ddd2, 4909 // until 2026-12-08 (STE-3773, moving support default): 86f868eb38cb0b25d94b3dc34a3981507179508db2804381056a9e30da78f019, 4907 // until 2026-12-08 (STE-3768, pending colour search): 7566b2c574a97a04a74f5a137f70dee02be986d811c68d17a5b7ea556d1bb8eb // until 2026-12-06 (STE-3768, adjacency sort): a3b2a27dd3172f522f6ba9711458d88e922c6ac7e08bfea78fa63ee8cbb32369
};

/**
 * 2026-12-04, lead-authorised: update guard and hull vertex contacts on by default, STE-3702. MAIN_FINGERPRINTS and
 * GUARDED_FINGERPRINTS are now those of the update guard's and hull vertex contacts' opt-outs (OPT_OUT, asserted to
 * reproduce them exactly); these are the default World's, whose solve modules hold the guard's lines (and the
 * native-hull Worlds' hull contacts modules the vertex rows, when a hull is made).
 */
const OPT_OUT = { stability: { updateGuard: false }, hullVertexContacts: false };
const DEFAULT_FINGERPRINTS: Record<string, [string, number]> = {
  'adaptive, 8 storage buffers': ['bc9c8dc0777e13afea961c14ea5af590d2d13282e8e9c372a1df5232a7c25a66', 3010], // until 2026-12-30 (STE-3003, scan pipelines once per device): bd289f34c8aa54c42ed2816d424da125ab90d3b85fd02e51dd3c1794e21cfaa5, 3022 // until 2026-12-08 (STE-3773, moving support default): b22313aa13a7f4dcf3d5388dd14c8a397fbb4a86e837e0e0b9455181e3f15d29, 3020 // until 2026-12-08 (STE-3768, pending colour search): aed508148793419b371a19c51cf7a156c23e399ef8b918af22b66746997e6bd5 // until 2026-12-06 (STE-3768, adjacency sort): e5d92cf4140a5e6f34990b01ed0ee9b515cde5e22869ee4593a97f43dc266921
  'adaptive, 9 storage buffers (native hulls)': ['b753e622660cab934429751ae06aca4b79565540e3d52c4419929b1d415467f2', 3015], // until 2026-12-30 (STE-3003, scan pipelines once per device): 43f7e9895036d119fafa3577ef16e92978f327c8d0683dc17fe81fcb8a7f8e95, 3027 // until 2026-12-08 (STE-3773, moving support default): f33bed57ad029483a67cd2774b21e7c893c0e8139dc618d6869844e77417e4db, 3025 // until 2026-12-08 (STE-3768, pending colour search): a302adb91988a9d12dcd4ec5335b0a5dfee6de2ac8ee448b2670e01e711bb57b // until 2026-12-06 (STE-3768, adjacency sort): e65b576b71ae08b96753cfe90a4de2acc9ce6948e524f9b74892a3e0e79c113b
  'fixed storage, 9 storage buffers': ['0df767c40bfa4c731f36ebd98d0ca811dfaeecd3efdee1c438da69c8d7350b7e', 2958], // until 2026-12-30 (STE-3003, scan pipelines once per device): 0dfeff25a4f366cd7553ec2a62e9577c1ccd359e229e6c46e0ca61c50b137af2, 2966 // until 2026-12-08 (STE-3773, moving support default): c683c2769de6e5766dbaa6e4ab3b04e61ecda11523b17d3b6056daea4e6ba3aa, 2964 // until 2026-12-08 (STE-3768, pending colour search): 2ade197401ab8239f3611866a09668a97b8bf9ebf8c6122c2594a9a0341abf77 // until 2026-12-06 (STE-3768, adjacency sort): 432d85d2faa894393f06a3003950716d807d5990132c4c3e7560ac1f96f0db99
  'particles, 8 storage buffers': ['e26beb983ec7814d099a2fd6689309ab2ff74eb42d62de5f5bd15ed41440e155', 4893], // until 2026-12-30 (STE-3003, scan pipelines once per device): 9d45960f3ad965e8c56b25cb7250a9d71d0718098d5fabecc2727468d0a9222c, 4909 // until 2026-12-08 (STE-3773, moving support default): dc35f02cc9cd31323422f483e9a8631801e256bf83e4611cbda7069c8077046b, 4907 // until 2026-12-08 (STE-3768, pending colour search): d3c19e3c4bd8448247cb24670dc63a3e22a13663517791718d020925a1e27568 // until 2026-12-06 (STE-3768, adjacency sort): 28420fe43a60863d262fc12c81aa7562308e9b6162bf83e5a62306d536f5ac26
};

/**
 * 2026-12-04, lead-authorised: overflow guard 'rewind' by default (adaptive storage without sleep), STE-3729.
 * DEFAULT_FINGERPRINTS are now those of its opt-out (contactOverflowGuard: 'hold', asserted to reproduce them
 * exactly); these are the default World's, whose guard also rewinds colours and contacts (fixed storage counts as
 * before: its pin is unchanged).
 */
const HOLD = { contactOverflowGuard: 'hold' } as const;
const REWIND_FINGERPRINTS: Record<string, [string, number]> = {
  'adaptive, 8 storage buffers': ['831f6f46673d15dbff0aa781b475ae7a99241703fdf0c44fe31a9a15c77483f5', 3042], // until 2026-12-30 (STE-3003, scan pipelines once per device): b3554cd4edebc3b5648c21d9beb5211aaf5b61ed32a17918fbb8454c0bf41ce7, 3054 // until 2026-12-08 (STE-3773, moving support default): 79e2074e4725de5005f73b40e03e21b49b52f48d1f87f36a5ec1321c4e51e3df, 3052 // until 2026-12-08 (STE-3768, pending colour search): 8a4d4a7d361b78375d59febeb7398afe1993eefa27c77162ec8bc6696b029be1 // until 2026-12-06 (STE-3768, adjacency sort): 33d6902aab7a8dff1e998b1e944a33dde12f95dbb250d517ccc980e4978bc259
  'adaptive, 9 storage buffers (native hulls)': ['50392355ed65e7e40e5ab168349a873c0305958def0aa7f0d7c221a102baf081', 3047], // until 2026-12-30 (STE-3003, scan pipelines once per device): fa0b46898fd780af3b154c6762755bd047b117593804a9ad2cec223b2ada67f5, 3059 // until 2026-12-08 (STE-3773, moving support default): b0e9857641eab0db010ac230fb1104a8b1a5e5d6ba2901b10bb6f077b7103e51, 3057 // until 2026-12-08 (STE-3768, pending colour search): 8f5d622436982c394d1f4158cf43b5cba3ce2fe232defee4013d711a47e52e8b // until 2026-12-06 (STE-3768, adjacency sort): 4b62c3b9a3e313e800aba923d014c2f688f5f5fadd24a945f6099db08d7cb04e
  'fixed storage, 9 storage buffers': ['0df767c40bfa4c731f36ebd98d0ca811dfaeecd3efdee1c438da69c8d7350b7e', 2958], // until 2026-12-30 (STE-3003, scan pipelines once per device): 0dfeff25a4f366cd7553ec2a62e9577c1ccd359e229e6c46e0ca61c50b137af2, 2966 // until 2026-12-08 (STE-3773, moving support default): c683c2769de6e5766dbaa6e4ab3b04e61ecda11523b17d3b6056daea4e6ba3aa, 2964 // until 2026-12-08 (STE-3768, pending colour search): 2ade197401ab8239f3611866a09668a97b8bf9ebf8c6122c2594a9a0341abf77 // until 2026-12-06 (STE-3768, adjacency sort): 432d85d2faa894393f06a3003950716d807d5990132c4c3e7560ac1f96f0db99
  'particles, 8 storage buffers': ['2b6c81e054310ab7ab512aca655944c4efe063b4ee90e9ba4784455071b3520a', 4925], // until 2026-12-30 (STE-3003, scan pipelines once per device): 0b8bf654d736f746bda562c70dd65c40dc4c757caa7a4866eba336960e56b1e7, 4941 // until 2026-12-08 (STE-3773, moving support default): 25fd5e357b75b4fa55875b789d7fb4de3dbf6805fda510b761e2efbbec15ca9e, 4939 // until 2026-12-08 (STE-3768, pending colour search): 351cc91cdd3099d890bbe8e53c397d5245c665faf18ffaed5de547f122d9eed0 // until 2026-12-06 (STE-3768, adjacency sort): 8b35dd2c0375d9d250040e51340912c2af54d7179be8c2d99a6d82b167fc4f97
};

test('a World that never adds a capsule makes, writes, compiles and dispatches what origin/main did', async () => {
  for (const [name, [storage, extra]] of Object.entries(SCENARIOS)) {
    // Without the overflow guard: origin/main's log exactly
    const { log } = await noCapsuleWorld(storage, { ...INDIRECT, ...extra, contactOverflowGuard: false, ...OPT_OUT });
    assert.deepEqual((await noCapsuleWorld(storage, { ...INDIRECT, ...extra, contactOverflowGuard: false, ...OPT_OUT })).log, log, `${name}: deterministic`);
    assert.deepEqual([sha(log.join('\n')), log.length], MAIN_FINGERPRINTS[name], name);
    assert.ok(log.some((line) => line.startsWith('module ') && line.includes('fn trace(')), `${name}: the raycast module is in the log`);
    // The guard holding (the default before 2026-12-04): the same, with the guard
    const guarded = (await noCapsuleWorld(storage, { ...INDIRECT, ...extra, ...OPT_OUT, ...HOLD })).log;
    assert.deepEqual((await noCapsuleWorld(storage, { ...INDIRECT, ...extra, ...OPT_OUT, ...HOLD })).log, guarded, `${name}, guarded: deterministic`);
    assert.deepEqual([sha(guarded.join('\n')), guarded.length], GUARDED_FINGERPRINTS[name], `${name}, guarded`);
    // The default World before the rewinding guard, under its opt-out: the same, with the update guard and hull vertex contacts too
    const held = (await noCapsuleWorld(storage, { ...INDIRECT, ...extra, ...HOLD })).log;
    assert.deepEqual((await noCapsuleWorld(storage, { ...INDIRECT, ...extra, ...HOLD })).log, held, `${name}, hold: deterministic`);
    assert.deepEqual([sha(held.join('\n')), held.length], DEFAULT_FINGERPRINTS[name], `${name}, hold`);
    // The default World: the same, with the guard rewinding (fixed storage: counting, as before)
    const plain = (await noCapsuleWorld(storage, { ...INDIRECT, ...extra })).log;
    assert.deepEqual((await noCapsuleWorld(storage, { ...INDIRECT, ...extra })).log, plain, `${name}, default: deterministic`);
    assert.deepEqual([sha(plain.join('\n')), plain.length], REWIND_FINGERPRINTS[name], `${name}, default`);
  }
});

const CAPSULE_CODE = 'fn capsulePair(';
const traceModules = (modules: string[]) => modules.filter((code) => code.includes('fn trace('));
/** The most storage buffers any logged bind group layout declares. */
const widestLayout = (log: string[]) => Math.max(...log.filter((l) => l.startsWith('layout ')).map((l) => (JSON.parse(l.slice(l.indexOf('['))) as Any[]).filter((e) => e.buffer && e.buffer.type !== 'uniform').length));

test('the capsule contacts and raycast modules are compiled only once a capsule arrives', async () => {
  for (const [storage, extra] of [[8, {}], [9, {}], [8, { maxParticles: 16 }]] as [number, Partial<WorldOptions>][]) {
    const f = fakeDevice(storage);
    const world = await World.create({ device: f.device, maxBodies: 32, ...extra });
    world.addBox({ size: [10, 1, 10], position: [0, -0.5, 0], fixed: true });
    world.addSphere({ radius: 0.2, position: [0, 1, 0] });
    world.step();
    void world.raycast([0, 5, 0], [0, -1, 0]);
    assert.ok(!f.modules.some((code) => code.includes(CAPSULE_CODE)), 'no capsule code before a capsule');
    assert.deepEqual(traceModules(f.modules), [makeRaycastWGSL(false)]);

    const before = f.modules.length;
    world.addCapsule({ radius: 0.1, halfLength: 0.3, position: [1, 1, 0] });
    const added = f.modules.slice(before);
    assert.equal(added.filter((code) => code.includes(CAPSULE_CODE)).length, 1, 'one capsule narrowphase on arrival');
    assert.ok(added.includes(makeCapsuleContactsWGSL(false, false, false, Boolean(extra.maxParticles))), 'the plain capsule narrowphase (no hull body, so no hull module)');
    world.step();
    world.solver.params.deepestBoxWitness = true;
    world.step();
    world.solver.params.deepestBoxWitness = false;
    assert.ok(f.modules.slice(before).includes(makeCapsuleContactsWGSL(false, false, true, Boolean(extra.maxParticles))), 'the witness capsule narrowphase');
    void world.raycast([0, 5, 0], [0, -1, 0]);
    assert.deepEqual(traceModules(f.modules), [makeRaycastWGSL(false), makeRaycastWGSL(true)]);
    // A second capsule compiles no other capsule module; no binding is added
    const settled = f.modules.length;
    world.addCapsule({ radius: 0.1, halfLength: 0, position: [2, 1, 0] });
    world.step();
    void world.raycast([0, 5, 0], [0, -1, 0]);
    assert.ok(!f.modules.slice(settled).some((code) => code.includes(CAPSULE_CODE) || code.includes('fn trace(')));
    assert.ok(widestLayout(f.log) <= storage, `at most ${storage} storage buffers per layout`);
    assert.equal(world.capabilities.capsules, true);
    world.destroy();
  }
});

test('capsules and native hulls share a World in either order (STE-4440; refused until 2026-12-30), and the contacts module collides them', async () => {
  const points = [0, 0, 0, 0.4, 0, 0, 0, 0.4, 0, 0, 0, 0.4];
  for (const first of ['hull', 'capsule']) {
    const f = fakeDevice(9);
    const world = await World.create({ device: f.device, maxBodies: 16 });
    assert.equal(world.solver.hulls, true);
    assert.equal(world.capabilities.capsuleHullCollisions, true);
    if (first === 'hull') world.addHull({ points });
    assert.ok(world.addCapsule({ radius: 0.1, halfLength: 0.2 }));
    if (first === 'capsule') assert.ok(world.addHull({ points }));
    world.step();
    assert.ok(f.modules.some((code) => code.includes('fn narrowphase(') && code.includes('hit = capsuleHull(segmentOf(C), polyOf(o));')), `${first} first`);
    world.destroy();
  }
  // The same for pool reservations (fixed storage)
  const fixed = await World.create({ device: fakeDevice(9).device, maxBodies: 16, storage: { growth: 'fixed', pairs: 4096, contacts: 8192, manifolds: 4096, joints: 256, hullVec4s: 4096 } });
  const reserved = fixed.reserveBodies(2, convexHull(points)) as Any;
  assert.equal(typeof reserved, 'object');
  assert.ok(fixed.addCapsule({ radius: 0.1, halfLength: 0.2 }));
  fixed.destroy();
  const pooled = await World.create({ device: fakeDevice(9).device, maxBodies: 16, storage: { growth: 'fixed', pairs: 4096, contacts: 8192, manifolds: 4096, joints: 256, hullVec4s: 4096 } });
  pooled.addCapsule({ radius: 0.1, halfLength: 0.2 });
  assert.equal(typeof pooled.reserveBodies(2, convexHull(points)), 'object');
  pooled.destroy();
  // Without native hulls (8 storage buffers) a hull collides as its bounding box, and capsules join it
  const boxed = await World.create({ device: fakeDevice(8).device, maxBodies: 16 });
  assert.equal(boxed.solver.hulls, false);
  assert.equal(boxed.capabilities.capsuleHullCollisions, false);
  boxed.addHull({ points });
  boxed.addCapsule({ radius: 0.1, halfLength: 0.2 });
  boxed.step();
  boxed.destroy();
});

test('capsules are refused with a collision backend, with custom contact shaders and with SDF collisions', async () => {
  const backend = { prepare() {}, encode() {}, destroy() {} } as Any;
  const world = await World.create({ device: fakeDevice(8).device, maxBodies: 16 });
  world.addCapsule({ radius: 0.1, halfLength: 0.2 });
  world.step();
  assert.throws(() => world.solver.setCollisionBackend(backend), /capsule/i);
  await assert.rejects(world.enableSdfCollisions(), /capsule/i);
  world.destroy();

  const other = await World.create({ device: fakeDevice(8).device, maxBodies: 16 });
  other.solver.setCollisionBackend(backend);
  assert.throws(() => other.addCapsule({ radius: 0.1, halfLength: 0.2 }), /collision backend/);
  assert.equal(other.capabilities.capsules, false);
  other.destroy();

  const scene = new Solver();
  new Rigid(scene, [1, 1, 1], 1, 0.5, [0, 0, 0]);
  const custom = new GpuSolver3D(fakeDevice().device, scene, { spatialSort: false, bodyCapacity: 8, hulls: false, shaders: { contacts: contactsWGSL } });
  assert.throws(() => custom.prepareCapsules(), /built-in contact shaders/);
  custom.destroy();
  new Capsule(scene, 0.1, 0.2, 1, 0.5, [0, 0, 2]);
  assert.throws(() => new GpuSolver3D(fakeDevice().device, scene, { spatialSort: false, bodyCapacity: 8, hulls: false, shaders: { contacts: contactsWGSL } }), /built-in contact shaders/);
});

test('addCapsule validates its radius and half length', async () => {
  const world = await World.create({ device: fakeDevice(8).device, maxBodies: 16 });
  for (const radius of [0, -1, NaN, Infinity, 3.5e38]) assert.throws(() => world.addCapsule({ radius, halfLength: 0.2 }), RangeError, `radius ${radius}`);
  for (const halfLength of [-0.1, NaN, Infinity, 2e38]) assert.throws(() => world.addCapsule({ radius: 0.1, halfLength }), RangeError, `halfLength ${halfLength}`);
  assert.equal(world.bodies.length, 0, 'nothing was added');
  const capsule = world.addCapsule({ radius: 0.1, halfLength: 0, position: [0, 1, 0] })!;
  assert.equal(capsule.shape, 'capsule');
  assert.deepEqual(capsule.size, [0.2, 0.2, 0.2]);
  world.destroy();
});
