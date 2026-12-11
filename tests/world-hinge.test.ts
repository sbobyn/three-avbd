// Hinges' host side (STE-3336), on the recording fake device of tests/world-particles.test.ts (no
// GPU, no shader compilation):
//   - the hinge rows are a solve variant: the default modules hold none of them, and a World
//     compiles the hinge module only when its first hinge is added (a World without hinges is
//     pinned to origin/main by tests/world-particles.test.ts's fingerprints);
//   - what refuses hinges: SDF collisions, in either order;
//   - (STE-3697) opt-in joint tuning (WorldOptions.joints): absent or changing nothing, the World's
//     log is the default's; set, it differs only in its solve modules, each the default's tuned
//     (the first and the hinge module alike); bad values are refused before the device is touched.
// GPU behaviour is in tests-gpu/hinge.gpu.test.ts and tests-gpu/world-hinge.gpu.test.ts.

import assert from 'node:assert/strict';
import { test } from 'node:test';
import { World } from '../src/lib/world.ts';
import { movingSupportWGSL } from '../src/avbd3d/gpu/wgsl-moving-support.ts';
import { solveBodyAuxWGSL, solveWGSLFor } from '../src/avbd3d/gpu/wgsl-solve.ts';
import { checkJointTuning, tuneJointsWGSL } from '../src/avbd3d/gpu/wgsl-joint-tuning.ts';
import { stabilityWGSL } from '../src/avbd3d/gpu/wgsl-stability.ts';
import { INDIRECT } from './helpers/dispatch.ts';

type Any = any; // eslint-disable-line @typescript-eslint/no-explicit-any

const g = globalThis as Any;
g.GPUBufferUsage ??= { MAP_READ: 1, MAP_WRITE: 2, COPY_SRC: 4, COPY_DST: 8, INDEX: 16, VERTEX: 32, UNIFORM: 64, STORAGE: 128, INDIRECT: 256, QUERY_RESOLVE: 512 };
g.GPUShaderStage ??= { VERTEX: 1, FRAGMENT: 2, COMPUTE: 4 };
g.GPUMapMode ??= { READ: 1, WRITE: 2 };

const LIMITS = { maxBufferSize: 2 ** 30, maxStorageBufferBindingSize: 2 ** 30, maxComputeWorkgroupsPerDimension: 65535, minUniformBufferOffsetAlignment: 256, maxUniformBufferBindingSize: 65536 };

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

const modules = (log: string[]): string[] => log.filter((l) => l.startsWith('module ')).map((l) => l.slice(7));

test('the hinge rows are a variant: absent from the default solve module, inserted whole when enabled', () => {
  assert.equal(solveWGSLFor('none', false), solveBodyAuxWGSL);
  assert.ok(!solveBodyAuxWGSL.includes('T_HINGE'));
  const hinge = solveWGSLFor('none', true);
  for (const fn of ['fn warmStartHinge', 'fn addHingeRows', 'fn dualHinge', 'fn hingeTwist']) assert.ok(hinge.includes(fn), fn);
  // Without the hinge text and its three dispatches, the hinge module is the default one
  for (const distance of ['none', 'particles', 'rigid'] as const) {
    for (const sensorProof of [false, true]) {
      const on = solveWGSLFor(distance, true, sensorProof);
      const off = solveWGSLFor(distance, false, sensorProof);
      assert.ok(on.length > off.length && !off.includes('T_HINGE'), `${distance} ${sensorProof}`);
    }
  }
});

/** A World with a ball joint, stepped, then a second joint (a hinge or, as control, a ball), stepped, then a hinge, stepped. */
async function scenario(second: 'hinge' | 'ball', extra: object) {
  const f = fakeDevice();
  // clashFallback: 'serial': this pins the pre-2026-12-06 default (lead's ruling, 2026-12-06, STE-3768); INDIRECT the
  // pre-2026-12-11 dispatch encoding (STE-3690: the direct variants would add modules; `extra.dispatch` replaces it)
  const world = await World.create({ clashFallback: 'serial', device: f.device, maxBodies: 8, ...INDIRECT, ...extra });
  const a = world.addBox({ size: [1, 1, 1], position: [0, 0, 0], fixed: true })!;
  const b = world.addBox({ size: [1, 1, 1], position: [1, 0, 0] })!;
  const c = world.addBox({ size: [1, 1, 1], position: [2, 0, 0] })!;
  world.addJoint(a, b, { type: 'ball' });
  world.step();
  const marks = [f.log.length];
  assert.equal(world.capabilities.hinges, true);
  world.addJoint(b, c, second === 'hinge' ? { type: 'hinge', axisA: [0, 0, 1], limits: [-1, 1], motor: { type: 'velocity', speed: 1, maxTorque: 2 } } : { type: 'ball' });
  world.step();
  marks.push(f.log.length);
  world.addJoint(a, c, { type: 'hinge', axisA: [0, 1, 0] });
  world.step();
  world.destroy();
  return [f.log.slice(0, marks[0]), f.log.slice(marks[0], marks[1]), f.log.slice(marks[1])];
}

// 2026-12-04, lead-authorised: update guard and hull vertex contacts on by default, STE-3702. Each test below
// asserts, with the opt-outs (OPT_OUT), the module texts it asserted before, and by default their guarded variants.
const OPT_OUT = { stability: { updateGuard: false }, hullVertexContacts: false };
const guarded = (code: string) => stabilityWGSL(code, { updateGuard: true });
test('a World compiles the hinge module only once its first hinge is added', async () => {
  for (const optOut of [true, false]) for (const defaults of [{}, { storage: FIXED }]) {
    const guard = optOut ? (code: string) => code : guarded;
    const hinge = guard(solveWGSLFor('none', true));
    const storage = optOut ? { ...defaults, ...OPT_OUT } : defaults;
    const [before, first, second] = await scenario('hinge', storage);
    const [, controlFirst, controlSecond] = await scenario('ball', storage);
    assert.ok(modules(before).includes(guard(solveBodyAuxWGSL)) && modules(before).every((m) => !m.includes('T_HINGE')));
    // The first hinge compiles the hinge module, once, and rebuilds the solve pipelines on it
    assert.deepEqual(modules(first).filter((m) => m.includes('T_HINGE')), [hinge, movingSupportWGSL(hinge)]); // until 2026-12-08 (STE-3773, moving support default): [hinge]
    assert.deepEqual(modules(second).filter((m) => m.includes('T_HINGE')), []);
    assert.deepEqual(modules(controlSecond).filter((m) => m.includes('T_HINGE')), [hinge, movingSupportWGSL(hinge)], 'control: at its first hinge'); // until 2026-12-08 (STE-3773, moving support default): [hinge]
    const pipelines = first.filter((l) => l.startsWith('pipeline ')).map((l) => l.split(' ').at(-1));
    for (const entry of ['warmStartJoints', 'warmStartBodies', 'primal', 'dual', 'updateVelocities']) assert.ok(pipelines.includes(entry), `${entry} rebuilt`);
    // Every other module is what the same World with a ball joint there compiles
    const others = (log: string[]) => modules(log).filter((m) => !m.includes('T_HINGE'));
    assert.deepEqual(others([...first, ...second]), others([...controlFirst, ...controlSecond]));
  }
});

test('SDF collisions refuse hinges, and hinges refuse SDF collisions', async () => {
  const f = fakeDevice();
  const world = await World.create({ device: f.device, maxBodies: 8 });
  const a = world.addBox({ size: [1, 1, 1], position: [0, 0, 0] })!;
  const b = world.addBox({ size: [1, 1, 1], position: [1, 0, 0] })!;
  world.addJoint(a, b, { type: 'hinge', axisA: [0, 0, 1] });
  await assert.rejects(world.enableSdfCollisions(), /SDF collisions do not support hinges/);
  world.destroy();
});

test('joint tuning: a World without it, or with one changing nothing, does what it did; with it, only its solve modules differ', async () => {
  for (const storage of [{}, { storage: FIXED }]) {
    const [b0, f0, s0] = await scenario('hinge', storage);
    const base = [...b0, ...f0, ...s0];
    for (const none of [{ joints: {} }, { joints: { loadPenalty: 0 } }]) {
      const [b, f, s] = await scenario('hinge', { ...storage, ...none });
      assert.deepEqual([...b, ...f, ...s], base, JSON.stringify(none));
    }
    for (const joints of [{ alpha: 0.9 }, { loadPenalty: 2 }, { alpha: 0.8, loadPenalty: 1 }]) {
      const tuning = checkJointTuning(joints, 'test');
      const [b, f, s] = await scenario('hinge', { ...storage, joints });
      const log = [...b, ...f, ...s];
      // The default World's log with every solve module (the one with warmStartJoints) tuned
      const expected = base.map((l) => (l.startsWith('module ') && l.includes('fn warmStartJoints(') ? `module ${tuneJointsWGSL(l.slice(7), tuning)}` : l));
      assert.deepEqual(log, expected, JSON.stringify(joints));
      assert.equal(modules(log).filter((m) => m.startsWith('// Joint tuning')).length, 4, 'the first solve module and the hinge module'); // until 2026-12-08 (STE-3773, moving support default): 2 (each now with its moving-support warmStartBodies copy)
    }
  }
});

test('joint tuning: World.create refuses bad values before touching the device', async () => {
  for (const joints of [{ alpha: 1.5 }, { alpha: -0.1 }, { alpha: NaN }, { loadPenalty: -1 }, { loadPenalty: Infinity }, 1]) {
    const f = fakeDevice();
    await assert.rejects(World.create({ device: f.device, maxBodies: 8, joints: joints as never }), /World\.create: joints/, JSON.stringify(joints));
    assert.deepEqual(f.log, [], 'nothing made');
  }
});
