// Distance elements' opt-in strain limit (STE-3653, D3-2, docs/CLOTH_DESIGN.md §1.2 E), host side, on
// a recording fake device (the pattern of tests/world-hinge.test.ts; no GPU, no shader compilation):
//   - without the option, a World or solver with distance elements makes, writes, compiles and
//     dispatches exactly what origin/main (21b1526) did: SHA-256 fingerprints of the whole recorded
//     log of each scenario below, taken there before any source change of this work.
// GPU behaviour is in tests-gpu/strain-limit.gpu.test.ts.

import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { test } from 'node:test';
import { Particle, Rigid } from '../src/avbd3d/ref/body.ts';
import { DistanceConstraint } from '../src/avbd3d/ref/forces.ts';
import { Solver } from '../src/avbd3d/ref/solver.ts';
import { GpuSolver3D } from '../src/avbd3d/gpu/solver.ts';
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
  const world = await World.create({ device: f.device, maxBodies: 8, maxParticles: 64, maxTargets: 4, ...extra });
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
function solverScenario(rigidEnd: boolean): string[] {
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
  const gpu = new GpuSolver3D(f.device, ref);
  gpu.step();
  gpu.step();
  gpu.fixedColors = gpu.sequentialColors();
  gpu.step();
  gpu.destroy();
  return f.log;
}

// Taken on origin/main (21b1526) before any source change of STE-3653 D3-2.
const MAIN = {
  worldAdaptive: '82cb2b2c7febaba333998bc0f793749c63e8996a43613e9fe848dd963469a5ea',
  worldHinge: '070369d8534953fc65f32a949dcca33e099444495f56d2aa1ee2bc2f9650c4fb',
  worldDirect: '61c1cab6ac1c9a7f38ada479250bc9235a7692c9032448f89147d13c889b0faa',
  solverParticles: 'a87ace700cf07b8c9d2c081c63c6004de54365c72a33bdfefa47650546b9e8e4',
  solverRigid: 'eb4b27fe649b764e9fffa00afd98e4f38878f5b361129c50f95ed2b6f59fae3a',
};

test('without a strain limit, Worlds and solvers with distance elements make, write, compile and dispatch what origin/main did', async () => {
  const got = {
    worldAdaptive: sha((await worldScenario({})).join('\n')),
    worldHinge: sha((await worldScenario({ joints: { alpha: 0.95 } }, {}, true)).join('\n')),
    worldDirect: sha((await worldScenario({ dispatch: { directPrimal: true, skipRigidPrimal: true } })).join('\n')),
    solverParticles: sha(solverScenario(false).join('\n')),
    solverRigid: sha(solverScenario(true).join('\n')),
  };
  if (process.env.PRINT_FINGERPRINTS) console.log(JSON.stringify(got, null, 2));
  assert.deepEqual(got, MAIN);
});
