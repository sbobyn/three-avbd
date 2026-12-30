// Distance elements' opt-in strain limit (STE-3653, D3-2, docs/CLOTH_DESIGN.md §1.2 E), host side, on
// a recording fake device (the pattern of tests/world-hinge.test.ts; no GPU, no shader compilation):
//   - without the option, a World or solver with distance elements makes, writes, compiles and
//     dispatches exactly what origin/main (21b1526) did: SHA-256 fingerprints of the whole recorded
//     log of each scenario below, taken there before any source change of this work, and
//     strainLimit 0 is the option's absence;
//   - the variant: the rewrites of the solve and particle modules, compiled by a World at its first
//     limited element (with direct dispatch and joint tuning too) and kept through a hinge;
//   - refusals, and the records a solver writes from a reference with limits.
// GPU behaviour is in tests-gpu/strain-limit.gpu.test.ts.

import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { test } from 'node:test';
import { Particle, Rigid } from '../src/avbd3d/ref/body.ts';
import { DistanceConstraint } from '../src/avbd3d/ref/forces.ts';
import { Solver } from '../src/avbd3d/ref/solver.ts';
import { GpuSolver3D } from '../src/avbd3d/gpu/solver.ts';
import { World, type WorldOptions } from '../src/lib/world.ts';
import { JOINT_FLOATS, J_DIST_LIMIT, J_DIST_LIMIT_PENALTY, J_LAM_LIN } from '../src/avbd3d/gpu/layout.ts';
import { bodyFrameInertiaWGSL } from '../src/avbd3d/gpu/wgsl-body-inertia.ts';
import { checkJointTuning, tuneJointsWGSL } from '../src/avbd3d/gpu/wgsl-joint-tuning.ts';
import { makeParticleSolveWGSL } from '../src/avbd3d/gpu/wgsl-particles.ts';
import { solveBodyAuxWGSL, solveWGSLFor } from '../src/avbd3d/gpu/wgsl-solve.ts';
import { stabilityParticlesWGSL, stabilityWGSL } from '../src/avbd3d/gpu/wgsl-stability.ts';
import { limitParticlesWGSL, limitSolveWGSL } from '../src/avbd3d/gpu/wgsl-strain-limit.ts';
import { INDIRECT } from './helpers/dispatch.ts';

type Any = any; // eslint-disable-line @typescript-eslint/no-explicit-any

const g = globalThis as Any;
g.GPUBufferUsage ??= { MAP_READ: 1, MAP_WRITE: 2, COPY_SRC: 4, COPY_DST: 8, INDEX: 16, VERTEX: 32, UNIFORM: 64, STORAGE: 128, INDIRECT: 256, QUERY_RESOLVE: 512 };
g.GPUShaderStage ??= { VERTEX: 1, FRAGMENT: 2, COMPUTE: 4 };
g.GPUMapMode ??= { READ: 1, WRITE: 2 };

const LIMITS = { maxBufferSize: 2 ** 30, maxStorageBufferBindingSize: 2 ** 30, maxComputeWorkgroupsPerDimension: 65535, minUniformBufferOffsetAlignment: 256, maxUniformBufferBindingSize: 65536 };

const sha = (text: string): string => createHash('sha256').update(text).digest('hex');
const modules = (log: string[]): string[] => log.filter((l) => l.startsWith('module ')).map((l) => l.slice(7));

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

/** A 6 × 6 sheet's structural, shear and bend pairs (flat index pairs). */
function sheetPairs(n: number) {
  const id = (i: number, j: number) => i * n + j;
  const structural: number[] = [], other: number[] = [];
  for (let i = 0; i < n; i++) {
    for (let j = 0; j < n; j++) {
      if (i + 1 < n) structural.push(id(i, j), id(i + 1, j));
      if (j + 1 < n) structural.push(id(i, j), id(i, j + 1));
      if (i + 1 < n && j + 1 < n) other.push(id(i, j), id(i + 1, j + 1), id(i + 1, j), id(i, j + 1));
      if (i + 2 < n) other.push(id(i, j), id(i + 2, j));
    }
  }
  return { structural, other };
}

/**
 * A World with a particle sheet (ramped structural, hard shear and bend), a box under it, a hard
 * attachment to a body, a pin to a target and a world-point element; stepped, then constraints
 * disabled and re-enabled (with `hinge`, a hinge added between), more added, stepped again. `extra` are World options (dispatch, joints)
 * and `limit` DistanceOptions added to every addDistanceConstraints call (none on main).
 */
async function worldScenario(extra: Partial<WorldOptions>, limit: object = {}, hinge = false): Promise<string[]> {
  const f = fakeDevice();
  // clashFallback: 'serial': this pins the pre-2026-12-06 default (lead's ruling, 2026-12-06, STE-3768)
  const world = await World.create({ clashFallback: 'serial', device: f.device, maxBodies: 8, maxParticles: 64, maxTargets: 4, ...extra });
  world.addBox({ size: [4, 0.2, 4], position: [0, -1, 0], fixed: true });
  const box = world.addBox({ size: [0.2, 0.2, 0.2], position: [0, 1, 0] })!;
  const n = 6;
  const positions: number[] = [];
  for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) positions.push(i * 0.1, 0.5, j * 0.1);
  const set = world.addParticles({ positions, radius: 0.04, mass: 0.01 })!;
  const { structural, other } = sheetPairs(n);
  const s = world.addDistanceConstraints(set, structural, { stiffness: 2e4, ...limit });
  world.addDistanceConstraints(set, other, { stiffness: 'hard', ...limit });
  const target = world.addTarget({ position: [0, 0.5, 0] })!;
  world.attach(set, 0, target, { stiffness: 'pin' });
  world.attach(set, n - 1, box, { stiffness: 'hard' });
  world.addDistanceConstraints([[{ set, index: n * n - 1 }, { point: [0.5, 0.6, 0.5] }]], { stiffness: 500, ...limit });
  world.step();
  world.step();
  if (hinge) world.addJoint(box, world.addBox({ size: [0.2, 0.2, 0.2], position: [0.3, 1, 0] })!, { type: 'hinge', axisA: [0, 0, 1] });
  s.setEnabled(false);
  world.step();
  s.setEnabled(true);
  world.addDistanceConstraints(set, [0, n + 1], { stiffness: 1e3, rest: 0.12, ...limit });
  target.set({ position: [0.1, 0.5, 0] });
  world.step();
  world.step();
  world.destroy();
  return f.log;
}

/** A GpuSolver3D made from a reference holding a particle sheet with ramped and hard distance elements, a particle on a box, stepped. */
function solverScenario(rigidEnd: boolean, options: object = {}): string[] {
  const f = fakeDevice();
  const ref = new Solver();
  new Rigid(ref, [4, 0.2, 4], 0, 0.5, [0, 0, -1]);
  const box = new Rigid(ref, [0.2, 0.2, 0.2], 1, 0.5, [0, 0, 1]);
  const n = 4;
  const ps: Particle[] = [];
  for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) ps.push(new Particle(ref, i === 0 && j === 0 ? 0 : 0.01, 0.04, [i * 0.1, j * 0.1, 0.5]));
  const { structural, other } = sheetPairs(n);
  for (let k = 0; k < structural.length; k += 2) new DistanceConstraint(ref, ps[structural[k]], ps[structural[k + 1]], [0, 0, 0], [0, 0, 0], 2e4);
  for (let k = 0; k < other.length; k += 2) new DistanceConstraint(ref, ps[other[k]], ps[other[k + 1]], [0, 0, 0], [0, 0, 0], null);
  new DistanceConstraint(ref, null, ps[n * n - 1], [0.5, 0.5, 0.6], [0, 0, 0], 500);
  if (rigidEnd) new DistanceConstraint(ref, box, ps[n - 1], [0, 0, 0.1], [0, 0, 0], 1e3);
  for (let k = 0; k < 3; k++) ref.step();
  // clashFallback: 'serial': this pins the pre-2026-12-06 default (lead's ruling, 2026-12-06, STE-3768)
  const gpu = new GpuSolver3D(f.device, ref, { clashFallback: 'serial', ...options });
  gpu.step();
  gpu.step();
  gpu.fixedColors = gpu.sequentialColors();
  gpu.step();
  gpu.destroy();
  return f.log;
}

// Taken on origin/main (21b1526) before any source change of STE-3653 D3-2. worldHinge retaken on
// origin/main at 4815b92 (the hinge limit creep fix, STE-3697, changed the hinge module's text on main);
// the other four are unchanged there.
const MAIN = {
  worldAdaptive: '55eb68dc8c5a294033a3f10d51a4b9b8df0458afce74f3a89bbec41ac5c3082b', // until 2026-12-30 (STE-3003, scan pipelines once per device): 58c26770ef3dd741e10d3b40fd19d4b532e8c3e3510f274450f86d80e679384e // until 2026-12-08 (STE-3773, moving support default): 33bc0d7d6aaca868b374fb2552d9b6d3a33a133f433ad05a3f97567eb42bede1 // until 2026-12-08 (STE-3768, pending colour search): cc0731d545b7f20ad9a221eac755a70f95d8f45244369dccdacb40b6bf5fa5ae // until 2026-12-06 (STE-3768, adjacency sort): 82cb2b2c7febaba333998bc0f793749c63e8996a43613e9fe848dd963469a5ea
  worldHinge: '41f63ec1b431b41235db24bd4a14752108edc036b58015763ed69fb9474a5a08', // until 2026-12-30 (STE-3003, scan pipelines once per device): b6ab59ff0a6255b3af05d438db93740ec03e190fc5d9033f9ef0ca339a0f194d // until 2026-12-08 (STE-3773, moving support default): db7eaed61414db784215e91da8e3af538b6d37308d79df55c1106cb72740a5c4 // until 2026-12-08 (STE-3768, pending colour search): d5248228435803e3f6e51f19d1db492627002100e0e5c22b571be46ee2affbe4 // until 2026-12-06 (STE-3768, adjacency sort): 1973e1cc9f55c8b0a693f46eb00aacc96512fc3ce33e41917260ee28094df2ca
  worldDirect: '0e9227e13818a3fcd23b35b8a6cce469525ec0fd21192cab2bb29a511b6692c4', // until 2026-12-30 (STE-3003, scan pipelines once per device): 4c76dea832ec1455c316d41d901a5df06e0f3cd975c6a3b3b32abd0faf47be49 // until 2026-12-08 (STE-3773, moving support default): 5ee17fc7db56e33d892aa4b2baee2d3457626ae02576e8a332e4ce1ddc1e2546 // until 2026-12-08 (STE-3768, pending colour search): b6faaf5581fb084ef36f9152b66379a2fd3474419e5f00eda0932716366d71e9 // until 2026-12-06 (STE-3768, adjacency sort): 61c1cab6ac1c9a7f38ada479250bc9235a7692c9032448f89147d13c889b0faa
  solverParticles: '5234d0acf1a2df14f06c8b2ac8831152b329293ef85de295712ca079e4b2d217', // until 2026-12-30 (STE-3003, scan pipelines once per device): 865446f3a56fdc5b8d0645f2e36f373a11dc3d830abbe3e81ea147887455747c // until 2026-12-08 (STE-3768, pending colour search): 46198ff1790ca3e0aac2cfc0c6bcd82baff911c2cac3c08defb359aa6bb22780 // until 2026-12-06 (STE-3768, adjacency sort): a87ace700cf07b8c9d2c081c63c6004de54365c72a33bdfefa47650546b9e8e4
  solverRigid: 'e1a6cd4b43501b70c4b3e68796f6312af0197d8320cf12696cc66521c970775a', // until 2026-12-30 (STE-3003, scan pipelines once per device): d18f93b0c814a254bdf8699622863e927cd5e2a71faf2e50c843196b693aa8ad // until 2026-12-08 (STE-3768, pending colour search): 3c65ef6f4c4353fa40091c53ed300d2075d9d196feabeb8b1e9427698e2a78c8 // until 2026-12-06 (STE-3768, adjacency sort): eb4b27fe649b764e9fffa00afd98e4f38878f5b361129c50f95ed2b6f59fae3a
};

// 2026-12-04, lead-authorised: update guard and hull vertex contacts on by default, STE-3702. MAIN is now the
// opt-outs' (OPT_OUT, asserted to reproduce it exactly); DEFAULT is the default World's and solver's, whose solve and
// particle modules hold the guard's lines. The first-use test asserts the opt-out's module texts as before and the
// default's as their guarded variants.
const OPT_OUT = { stability: { updateGuard: false }, hullVertexContacts: false };
const DEFAULT = {
  worldAdaptive: 'd487cd4828343ef1a91fc8c8eeb57954c2bce71062549da8cee19d5f7ed25245', // until 2026-12-30 (STE-3003, scan pipelines once per device): ce0155400ef59b4ed08ac144c081b261b26c9afce723b8ca75e22838a67c5ac7 // until 2026-12-08 (STE-3773, moving support default): 7e14cc20c15e4bf28ca3f765f3861b3064d4955feb8169ed9e3732443bdeef9c // until 2026-12-08 (STE-3768, pending colour search): bca61ad9cdf58f1f88582466ef81afc0ac24479e8e8d30227613c8266032b9b9 // until 2026-12-06 (STE-3768, adjacency sort): 5aa708be2aa1716265b61b517ce256b597b0231a95c22abe4124321be19c8719
  worldHinge: '83474566daea6712fec72af67726582300402ecdbc276c1ccae2058e497a62a0', // until 2026-12-30 (STE-3003, scan pipelines once per device): 6c2e12f6b00a0ffa5fbc529ddba21a651d63579979fabf8cea09d76961bc18e1 // until 2026-12-08 (STE-3773, moving support default): 7632c46e920587e96aa0c5330a65e0b609e3bab4b3021f4b00ac34b0d8a3d770 // until 2026-12-08 (STE-3768, pending colour search): e9755af493ede9ae4aa72a2ce05692df5f5df8ebc15b4e89c88fccec2be16994 // until 2026-12-06 (STE-3768, adjacency sort): 9ea9d5c92e25770b00047a1f739041704e12ff564552589d3381dad27fc0a4c8
  worldDirect: 'c0735fe673eac0635053d82f611332170a49a6dfbd1ad62484a217715b42dd09', // until 2026-12-30 (STE-3003, scan pipelines once per device): 4be5c4a9dbbbd07d02c890e7d3ac07dc95f3ef186015246cc2077d7b2a55f920 // until 2026-12-08 (STE-3773, moving support default): 0e43076935bd5b3fbe5138aaa1aa6fb20f811c46ab860a63a826869e31988f3b // until 2026-12-08 (STE-3768, pending colour search): b185c365820b374ebbd56ab5ba6e512650cda3d80a6ccbba256a158ee4d93a0b // until 2026-12-06 (STE-3768, adjacency sort): ef7796a496444cef593de50c74661a7f7769b001a175858121de62a738c95c8f
  solverParticles: 'bbc4a6d9bd4a0e577149504bacef88e43a08c304a4422d11be0af75a4772f180', // until 2026-12-30 (STE-3003, scan pipelines once per device): 5347d1f88d43db6d8b89d0f14846775442b7600853ff87aae2f6f4a52d24f560 // until 2026-12-08 (STE-3768, pending colour search): 5a4f89927b790454e86e38c57ac1d8772229ae45a7c062a140d859462eed8383 // until 2026-12-06 (STE-3768, adjacency sort): 7022a42b8a1ff44b0954cde8c44d9cbc3068348796ba511cb5ed855bbbb16e7a
  solverRigid: '4ff5102c57e1e926d45400ae73b1eadfa215362d2c7aed8278ef9e4bd66270f5', // until 2026-12-30 (STE-3003, scan pipelines once per device): d7a5c45cc5596d7256520bb00f86376762083a732e93921adc2311d68aff4f4a // until 2026-12-08 (STE-3768, pending colour search): a869ffb4a748d88435cbbf416eb80042c08e5e18fe9ffdf4efeee14c1f77e643 // until 2026-12-06 (STE-3768, adjacency sort): c33625134375abbb568162753bd9e9647a162d0f7f1eefc70a3db9ed79257807
};

// 2026-12-04, lead-authorised: overflow guard 'rewind' by default (adaptive storage without sleep), STE-3729. The
// World values of MAIN and DEFAULT are now those of its opt-out (HOLD, asserted to reproduce them exactly); REWIND's
// are the default World's, whose guard also rewinds colours and contacts. A GpuSolver3D has no guard unless asked:
// its values are DEFAULT's.
const HOLD = { contactOverflowGuard: 'hold' } as const;
const REWIND = {
  worldAdaptive: '3a6446941b5e00bad65aeab61a8cf815987668ded100b2625cd7f79b0d420a72', // until 2026-12-30 (STE-3003, scan pipelines once per device): 49efd405fbad697468877d3b26468a6378936bc515eff9c2b05529feb3de60c9 // until 2026-12-08 (STE-3773, moving support default): 89259869b9a478cde8b1d7b2c41de5ccaadafb5e51b4707e1bfe2eb6b464e867 // until 2026-12-08 (STE-3768, pending colour search): 134666e085edf7915add0275b2a7d44355bc694a9321167a920c2b85d9c15f92 // until 2026-12-06 (STE-3768, adjacency sort): 981a23a102759263ed2524fd75878c0706b6fa1c2429f4ff45b728e3522ee6da
  worldHinge: '255235dae1b6284602e9c46fbdefd24c19e54df6e3bde60cdfe8dca7985511cb', // until 2026-12-30 (STE-3003, scan pipelines once per device): c8a6a1c33af2bac922a078142f74c749909bf4478c79000d4978d8411da633ea // until 2026-12-08 (STE-3773, moving support default): 6155fe59a04bc10fb339604323c7b1d7a1fca4f4809562f30f66fccad958de76 // until 2026-12-08 (STE-3768, pending colour search): 42a659103ca6055e4a78130927dc0fd7c637fc41ac1eb7c3bf684b23ca3608b4 // until 2026-12-06 (STE-3768, adjacency sort): 0f469a124b27513c1be375abbef3530ce446e71fc98b72d227da66ccc0208782
  worldDirect: 'e440a2c065b4c6f88959c7c4cf72359aef46e3d3380accde71cbc1dab7896b28', // until 2026-12-30 (STE-3003, scan pipelines once per device): d2c6d7f0a41de1879655da75d3a06735b456da24a9eb67dccd94fa845b6c1202 // until 2026-12-08 (STE-3773, moving support default): 47975054b987de94e354afd3e8ec33008dd53ae8de7976e18ea46bc804e7856f // until 2026-12-08 (STE-3768, pending colour search): 1c91b63b26e5f4d40776ca6ec164c51e5a5b1becf79fcca9146c8eab017f06d8 // until 2026-12-06 (STE-3768, adjacency sort): f8f84b9e2f5d667a37d23cd81bf9bd7ef9405b1ad4aa234b62bc70cf1bb03bfe
  solverParticles: DEFAULT.solverParticles,
  solverRigid: DEFAULT.solverRigid,
};

test('without a strain limit, Worlds and solvers with distance elements make, write, compile and dispatch what origin/main did', async () => {
  const fingerprints = async (o: object, guard: object = {}) => ({
    worldAdaptive: sha((await worldScenario({ ...INDIRECT, ...o, ...guard })).join('\n')),
    worldHinge: sha((await worldScenario({ joints: { alpha: 0.95 }, ...INDIRECT, ...o, ...guard }, {}, true)).join('\n')),
    worldDirect: sha((await worldScenario({ dispatch: { directPrimal: true, directDual: false, skipRigidPrimal: true }, ...o, ...guard })).join('\n')),
    solverParticles: sha(solverScenario(false, o).join('\n')),
    solverRigid: sha(solverScenario(true, o).join('\n')),
  });
  const got = await fingerprints(OPT_OUT, HOLD);
  const held = await fingerprints({}, HOLD);
  const plain = await fingerprints({});
  if (process.env.PRINT_FINGERPRINTS) console.log(JSON.stringify({ got, held, plain }, null, 2));
  assert.deepEqual(got, MAIN);
  assert.deepEqual(held, DEFAULT);
  assert.deepEqual(plain, REWIND);
});

test('strainLimit 0 is the option\'s absence: the same fingerprints as origin/main', async () => {
  assert.equal(sha((await worldScenario({ ...OPT_OUT, ...HOLD, ...INDIRECT }, { strainLimit: 0 })).join('\n')), MAIN.worldAdaptive);
  assert.equal(sha((await worldScenario({ joints: { alpha: 0.95 }, ...OPT_OUT, ...HOLD, ...INDIRECT }, { strainLimit: 0 }, true)).join('\n')), MAIN.worldHinge);
  assert.equal(sha((await worldScenario({ ...HOLD, ...INDIRECT }, { strainLimit: 0 })).join('\n')), DEFAULT.worldAdaptive);
  assert.equal(sha((await worldScenario({ joints: { alpha: 0.95 }, ...HOLD, ...INDIRECT }, { strainLimit: 0 }, true)).join('\n')), DEFAULT.worldHinge);
  assert.equal(sha((await worldScenario(INDIRECT, { strainLimit: 0 })).join('\n')), REWIND.worldAdaptive);
  assert.equal(sha((await worldScenario({ joints: { alpha: 0.95 }, ...INDIRECT }, { strainLimit: 0 }, true)).join('\n')), REWIND.worldHinge);
});

test('the strain limit is a variant: the default modules hold none of it; the rewrites apply once to every distance module', () => {
  assert.ok(!solveBodyAuxWGSL.includes('limitForce'));
  for (const distance of ['particles', 'rigid'] as const) {
    for (const hinge of [false, true]) {
      for (const sensorProof of [false, true]) {
        const base = solveWGSLFor(distance, hinge, sensorProof);
        assert.ok(!base.includes('limitForce'));
        const on = limitSolveWGSL(base);
        for (const fn of ['fn limitC(', 'fn limitForce(', 'fn limitPenalty(', 'limitPenalty(k, length(']) assert.ok(on.includes(fn), `${distance} ${hinge} ${sensorProof}: ${fn}`);
        // Joint tuning still applies on top (its rewrites touch joint rows only)
        assert.ok(tuneJointsWGSL(on, checkJointTuning({ alpha: 0.9, loadPenalty: 1 }, 't')).includes('JOINT_ALPHA'));
        // and body-frame inertia (merged from main with it; its rewrites touch the rigid accumulate only)
        const both = bodyFrameInertiaWGSL(tuneJointsWGSL(on, null), true);
        assert.ok(both.includes('fn limitPenalty(') && both !== on);
      }
    }
  }
  for (const sensors of [false, true]) {
    const base = makeParticleSolveWGSL(sensors);
    assert.ok(!base.includes('limitForce'));
    const on = limitParticlesWGSL(base);
    assert.ok(on.includes('let fl = limitForce(k, len);') && on.includes(')) * af;'));
  }
  // A module without the distance code has nothing to rewrite: refused loudly
  assert.throws(() => limitSolveWGSL(solveBodyAuxWGSL), /strain limit: the module holds/);
});

/** A World with an unlimited sheet, stepped; then a limited element added, stepped; then a hinge and another limited element, stepped. */
async function firstUse(extra: Partial<WorldOptions>) {
  const f = fakeDevice();
  // clashFallback: 'serial': this pins the pre-2026-12-06 default (lead's ruling, 2026-12-06, STE-3768); INDIRECT the
  // pre-2026-12-11 dispatch encoding (STE-3690; `extra.dispatch` asks for the direct variants)
  const world = await World.create({ clashFallback: 'serial', device: f.device, maxBodies: 8, maxParticles: 64, ...INDIRECT, ...extra });
  const a = world.addBox({ size: [0.2, 0.2, 0.2], position: [0, 1, 0], fixed: true })!;
  const b = world.addBox({ size: [0.2, 0.2, 0.2], position: [0.3, 1, 0] })!;
  const positions: number[] = [];
  for (let i = 0; i < 9; i++) positions.push(i * 0.1, 0.5, 0);
  const set = world.addParticles({ positions, radius: 0.04, mass: 0.01 })!;
  world.addDistanceConstraints(set, [0, 1, 1, 2, 2, 3], { stiffness: 2e4 });
  world.step();
  const marks = [f.log.length];
  const limited = world.addDistanceConstraints(set, [3, 4, 4, 5], { stiffness: 2e4, strainLimit: 0.02 });
  world.step();
  marks.push(f.log.length);
  world.addJoint(a, b, { type: 'hinge', axisA: [0, 0, 1] });
  world.addDistanceConstraints([[{ set, index: 8 }, { point: [1, 1, 0] }]], { stiffness: 300, strainLimit: 0.1 });
  limited.setEnabled(false);
  world.step();
  world.destroy();
  return { before: f.log.slice(0, marks[0]), first: f.log.slice(marks[0], marks[1]), after: f.log.slice(marks[1]), limited };
}

test('a World compiles the strain-limit modules only at its first limited element, and keeps them through a hinge', async () => {
  // With OPT_OUT the module texts this test asserted before 2026-12-04 (STE-3702, above); by default their guarded variants
  for (const optOut of [true, false]) for (const extra of [{}, { dispatch: { directPrimal: true, directDual: false } }, { joints: { alpha: 0.95 } }] as Partial<WorldOptions>[]) {
    const guard = (code: string) => (optOut ? code : stabilityWGSL(code, { updateGuard: true }));
    const { before, first, after, limited } = await firstUse(optOut ? { ...extra, ...OPT_OUT } : extra);
    assert.equal(limited.strainLimit, 0.02);
    const tuning = checkJointTuning((extra as { joints?: object }).joints as never, 't');
    assert.ok(modules(before).every((m) => !m.includes('limitForce')));
    const solve = guard(tuneJointsWGSL(limitSolveWGSL(solveWGSLFor('rigid', false)), tuning));
    const particles = optOut ? limitParticlesWGSL(makeParticleSolveWGSL(false)) : stabilityParticlesWGSL(limitParticlesWGSL(makeParticleSolveWGSL(false)), { updateGuard: true });
    const limitModules = modules(first).filter((m) => m.includes('limitForce'));
    assert.ok(limitModules.includes(solve), 'the limit solve module');
    assert.ok(limitModules.includes(particles), 'the limit particle module');
    assert.equal(limitModules.length, extra.dispatch ? 5 : 3, 'solve and particle modules (and their direct variants)'); // until 2026-12-08 (STE-3773, moving support default): extra.dispatch ? 4 : 2 (the new third is the moving-support warm-start copy of the solve module)
    const pipelines = first.filter((l) => l.startsWith('pipeline ')).map((l) => l.split(' ').at(-1));
    for (const entry of ['warmStartJoints', 'warmStartBodies', 'primal', 'dual', 'updateVelocities', 'primalParticles']) assert.ok(pipelines.includes(entry), `${entry} rebuilt`);
    // The hinge recompiles the solve module with the limit kept; the particle module is not remade
    const hinged = modules(after).filter((m) => m.includes('T_HINGE'));
    assert.ok(hinged.includes(guard(tuneJointsWGSL(limitSolveWGSL(solveWGSLFor('rigid', true)), tuning))) && hinged.every((m) => m.includes('limitForce')));
    assert.ok(!modules(after).some((m) => m.includes('fn primalParticles')));
    // Disabling a limited set zeroes its penalties, the limit's (lane y) with the element's, and its λ, as on main
    const zeros = (bytes: number) => after.filter((l) => l.startsWith('w joints 3d @') && l.split(' ')[4] === new Array(bytes).fill(0).join(',')).length;
    assert.ok(zeros(16) >= 2 && zeros(4) >= 2, 'penalties and λ cleared');
  }
});

test('strainLimit: refused unless a finite fraction >= 0, and on a rigid-body end; GpuSolver3D refuses one on a rigid body', async () => {
  const f = fakeDevice();
  const world = await World.create({ device: f.device, maxBodies: 8, maxParticles: 16 });
  const box = world.addBox({ size: [0.2, 0.2, 0.2], position: [0, 1, 0] })!;
  const set = world.addParticles({ positions: [0, 0, 0, 0.1, 0, 0], radius: 0.04 })!;
  for (const bad of [-0.01, NaN, Infinity, 1e39, '0.02']) {
    assert.throws(() => world.addDistanceConstraints(set, [0, 1], { stiffness: 100, strainLimit: bad as never }), /strainLimit is a finite fraction of at least 0/, String(bad));
  }
  assert.throws(() => world.addDistanceConstraints([[{ set, index: 0 }, { body: box }]], { stiffness: 100, strainLimit: 0.02 }), /strainLimit needs particles or world points/);
  // A hard element already holds its length (its limit would be ignored): refused
  assert.throws(() => world.addDistanceConstraints(set, [0, 1], { stiffness: 'hard', strainLimit: 0.02 }), /strainLimit is for finite stiffness/);
  world.addDistanceConstraints(set, [0, 1], { stiffness: 'hard', strainLimit: 0 });
  // ...without a limit the same pair is fine; a world point end is fine with one
  world.addDistanceConstraints([[{ set, index: 0 }, { body: box }]], { stiffness: 100 });
  world.addDistanceConstraints([[{ set, index: 1 }, { point: [0, 1, 0] }]], { stiffness: 100, strainLimit: 0.02 });
  world.step();
  assert.equal(world.solver.strainLimitCode, true);
  assert.throws(() => world.solver.appendDistances([{ a: box.index, b: world.solver.particleBase, rA: [0, 0, 0], rB: [0, 0, 0], stiffness: 100, rest: 1, limit: 0.1 }]), /strain limit needs particles or a world point/);
  assert.throws(() => world.solver.appendDistances([{ a: -1, b: world.solver.particleBase, rA: [0, 0, 0], rB: [0, 0, 0], stiffness: 100, rest: 1, limit: -1 }]), /strainLimit is a finite fraction/);
  world.destroy();
  const ref = new Solver();
  const r = new Rigid(ref, [0.2, 0.2, 0.2], 1, 0.5, [0, 0, 1]);
  const p = new Particle(ref, 0.01, 0.04, [0, 0, 0.5]);
  new DistanceConstraint(ref, r, p, [0, 0, 0], [0, 0, 0], 100).limit = 0.02;
  assert.throws(() => new GpuSolver3D(fakeDevice().device, ref), /strain limit needs particles or a world point at its ends, not a rigid body/);
});

test('GpuSolver3D from a reference: a limited element\'s record holds ε and its penalty in lane y (λ stays 0); other records are unchanged', () => {
  const f = fakeDevice();
  const ref = new Solver();
  const a = new Particle(ref, 0, 0.04, [0, 0, 1]);
  const b = new Particle(ref, 0.01, 0.04, [0, 0, 0.8]);
  const c = new Particle(ref, 0.01, 0.04, [0, 0, 0.6]);
  const plain = new DistanceConstraint(ref, a, b, [0, 0, 0], [0, 0, 0], 2e4);
  const limited = new DistanceConstraint(ref, b, c, [0, 0, 0], [0, 0, 0], 2e4);
  limited.limit = 0.05;
  limited.penaltyLimit = 123;
  const gpu = new GpuSolver3D(f.device, ref);
  assert.equal(gpu.strainLimitCode, true);
  // The last write of each slot's whole record
  const rec = (k: number) => {
    const line = f.log.filter((l) => l.startsWith(`w joints 3d @${k * JOINT_FLOATS * 4} `)).map((l) => l.split(' ')[4].split(',').map(Number)).filter((b) => b.length === JOINT_FLOATS * 4).at(-1)!;
    return new Float32Array(new Uint8Array(line).buffer);
  };
  assert.deepEqual([rec(1)[J_DIST_LIMIT], rec(1)[J_DIST_LIMIT_PENALTY], rec(1)[J_LAM_LIN + 1]], [Math.fround(0.05), 123, 0]);
  assert.deepEqual([rec(0)[J_DIST_LIMIT], rec(0)[J_DIST_LIMIT_PENALTY], rec(0)[J_LAM_LIN + 1]], [0, 0, 0]);
  assert.equal(plain.limit, 0);
  gpu.destroy();
});

/** A CPU-reference sheet n × n hung by its two top corners, structural elements at `k` with strain limit `limit`, shear at k, bend at k/4. */
function refSheet(n: number, k: number, limit: number, iterations = 10) {
  const ref = new Solver();
  ref.iterations = iterations;
  const s = 0.05;
  const grid: Particle[][] = [];
  for (let i = 0; i < n; i++) {
    grid.push([]);
    for (let j = 0; j < n; j++) grid[i].push(new Particle(ref, j === 0 && (i === 0 || i === n - 1) ? 0 : s * s, s / 2, [i * s, 0, 1 - j * s]));
  }
  const structural: DistanceConstraint[] = [];
  const link = (i: number, j: number, di: number, dj: number, stiffness: number, list?: DistanceConstraint[]) => {
    const b = grid[i + di]?.[j + dj];
    if (!b) return;
    const e = new DistanceConstraint(ref, grid[i][j], b, [0, 0, 0], [0, 0, 0], stiffness);
    if (list) {
      e.limit = limit;
      list.push(e);
    }
  };
  for (let i = 0; i < n; i++) {
    for (let j = 0; j < n; j++) {
      link(i, j, 1, 0, k, structural);
      link(i, j, 0, 1, k, structural);
      link(i, j, 1, 1, k);
      link(i, j, 1, -1, k);
      link(i, j, 2, 0, k / 4);
      link(i, j, 0, 2, k / 4);
    }
  }
  return { ref, structural, particles: grid.flat() };
}

const strainOf = (e: DistanceConstraint) => Math.hypot(e.bodyA!.positionLin[0] - e.bodyB.positionLin[0], e.bodyA!.positionLin[1] - e.bodyB.positionLin[1], e.bodyA!.positionLin[2] - e.bodyB.positionLin[2]) / e.rest - 1;

test('reference: a limit that never acts changes nothing, bit for bit', () => {
  const plain = refSheet(6, 2e4, 0);
  const loose = refSheet(6, 2e4, 10); // 1000%: never reached
  for (let f = 0; f < 120; f++) {
    plain.ref.step();
    loose.ref.step();
  }
  plain.particles.forEach((p, i) => assert.deepEqual([...loose.particles[i].positionLin], [...p.positionLin], `particle ${i}`));
  // Its penalty never ramped: each warm start leaves it at PENALTY_MIN
  assert.ok(loose.structural.every((e) => e.penaltyLimit === 1));
});

test('reference: a heavy strip of soft elements rests at its limit, and the limit only pulls', () => {
  // CLOTH_DESIGN §8.3: material 2e3 N/m, limit 2%. A 12-particle column of 0.05 kg each at 5 cm,
  // pinned at the top: unlimited, the top element would rest 27% stretched (0.55 kg × g / (2e3 N/m × 5 cm)).
  // Bound (stated before measuring): largest strain at rest (the last 100 steps) <= 2% + 0.2%. The
  // limit row only pulls: its force k_l·C is applied only while C > 0, so the lower elements, which
  // carry less than the material holds at 2%, rest below the limit while the top ones are at it.
  const ref = new Solver();
  ref.iterations = 20;
  let prev = new Particle(ref, 0, 0.02, [0, 0, 1]);
  const column: DistanceConstraint[] = [];
  for (let i = 1; i <= 12; i++) {
    const p = new Particle(ref, 0.05, 0.02, [0, 0, 1 - 0.05 * i]);
    const e = new DistanceConstraint(ref, prev, p, [0, 0, 0], [0, 0, 0], 2e3, 0.05);
    e.limit = 0.02;
    column.push(e);
    prev = p;
  }
  let worst = 0;
  for (let f = 0; f < 600; f++) {
    ref.step();
    if (f >= 500) worst = Math.max(worst, ...column.map(strainOf));
  }
  const atLimit = column.filter((e) => strainOf(e) > 0.0199).length;
  console.log(`heavy strip at rest: largest strain ${(100 * worst).toFixed(3)}%, ${atLimit} of ${column.length} elements at the limit; limit penalties ${column.map((e) => e.penaltyLimit.toExponential(1)).join(' ')}`);
  assert.ok(worst <= 0.022, `largest strain ${worst}`);
  assert.ok(atLimit > 0, 'the top elements rest at the limit');
  // The lowest element carries one particle (0.49 N, 0.5% at 2e3 N/m): slack, so its limit row adds
  // nothing, although its penalty ramped while the strip first fell (and decays by γ a step)
  const last = column[column.length - 1];
  assert.ok(strainOf(last) < 0.02, `the lowest element: strain ${strainOf(last)}`);
});
