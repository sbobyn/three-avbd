// A fixed joint's pull threshold of its own (STE-3338, 2026-12-04; ./src/avbd3d/gpu/wgsl-joint-pull.ts): yieldTorque,
// breakBend and a pull in newtons (breakForce with breakOnPull) together, with no change to the joint record. On a
// recording fake device (no GPU, no shader compilation) and the CPU reference:
// - the variant is a rewrite of every built-in solve module, compiled only at the first joint that has a pull
//   threshold of its own; a World without one compiles the modules it did, and neither adds a buffer or a binding;
// - the record: the pull in J_PULL (rA.w) as given, the yield over the torque arm, the fracture word BIG (or the
//   break torque over the arm), never the pull's sign;
// - what is accepted and refused (docs/API.md has the table);
// - the CPU reference Joint's `fracturePull` breaks on the pull alone, beside a yield it does not break;
// - scene spec version 4 holds the combination: validation, and describe → World.load → describe.
// On Dawn, the sizes and the seeded single steps: tests-gpu/joint-pull.gpu.test.ts.

import assert from 'node:assert/strict';
import { test } from 'node:test';
import { J_BREAK_BEND, J_LAM_ANG, J_LAM_LIN, J_PULL, J_YIELD, JOINT_FLOATS } from '../src/avbd3d/gpu/layout.ts';
import { GpuSolver3D } from '../src/avbd3d/gpu/solver.ts';
import { pullSolveWGSL } from '../src/avbd3d/gpu/wgsl-joint-pull.ts';
import { movingSupportWGSL } from '../src/avbd3d/gpu/wgsl-moving-support.ts';
import { sensorProofSolveWGSL, solveBodyAuxWGSL, solveWGSLFor } from '../src/avbd3d/gpu/wgsl-solve.ts';
import { Rigid } from '../src/avbd3d/ref/body.ts';
import { Joint as RefJoint } from '../src/avbd3d/ref/forces.ts';
import { Solver } from '../src/avbd3d/ref/solver.ts';
import { BIG } from '../src/core/gpu-layout.ts';
import { type JointOptions, World } from '../src/lib/world.ts';
import { validateSceneSpec, type JointSpec3D } from '../src/scene/spec.ts';
import { INDIRECT } from './helpers/dispatch.ts';

type Any = any; // eslint-disable-line @typescript-eslint/no-explicit-any

const g = globalThis as Any;
g.GPUBufferUsage ??= { MAP_READ: 1, MAP_WRITE: 2, COPY_SRC: 4, COPY_DST: 8, INDEX: 16, VERTEX: 32, UNIFORM: 64, STORAGE: 128, INDIRECT: 256, QUERY_RESOLVE: 512 };
g.GPUShaderStage ??= { VERTEX: 1, FRAGMENT: 2, COMPUTE: 4 };
g.GPUMapMode ??= { READ: 1, WRITE: 2 };

const LIMITS = { maxBufferSize: 2 ** 30, maxStorageBufferBindingSize: 2 ** 30, maxComputeWorkgroupsPerDimension: 65535, minUniformBufferOffsetAlignment: 256, maxUniformBufferBindingSize: 65536 };

/** Logs every buffer, module and layout made, and keeps what is written to the joint buffer, as floats by byte offset. */
function fakeDevice() {
  const log: string[] = [];
  const joints = new Map<number, number>();
  const pass = { setPipeline() {}, setBindGroup() {}, dispatchWorkgroups() {}, dispatchWorkgroupsIndirect() {}, writeTimestamp() {}, end() {} };
  const device: Any = {
    limits: { maxStorageBuffersPerShaderStage: 8, ...LIMITS },
    features: new Set<string>(),
    lost: new Promise(() => undefined),
    queue: {
      writeBuffer(b: Any, off: number, data: Any, dOff = 0, size?: number) {
        if (b.label !== 'joints 3d') return;
        const unit = ArrayBuffer.isView(data) ? (data as Any).BYTES_PER_ELEMENT ?? 1 : 1;
        const bytes = ArrayBuffer.isView(data) ? new Uint8Array(data.buffer, data.byteOffset, data.byteLength) : new Uint8Array(data);
        const slice = bytes.slice(dOff * unit, size === undefined ? undefined : (dOff + size) * unit);
        new Float32Array(slice.buffer, slice.byteOffset, slice.byteLength >> 2).forEach((v, i) => joints.set(off + 4 * i, v));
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
    createComputePipeline: (d: Any) => ({ label: d.label, entryPoint: d.compute.entryPoint, getBindGroupLayout: () => ({}) }),
    createBindGroup: () => ({}),
    createQuerySet: () => ({ destroy() {} }),
    createCommandEncoder: () => ({ clearBuffer() {}, copyBufferToBuffer() {}, resolveQuerySet() {}, finish: () => ({}), beginComputePass: () => pass }),
    pushErrorScope() {},
    popErrorScope: () => Promise.resolve(null),
  };
  return { device: device as GPUDevice, log, joints };
}

const modules = (log: string[]): string[] => log.filter((l) => l.startsWith('module ')).map((l) => l.slice(7));
const PULL = 'let pull = k.rA.w;';

/** Two cubes of side `side` (one fixed) joined face to face with `options`, stepped twice; the device's log and joint writes. */
async function pair(side: number, options: JointOptions | null, later: JointOptions | null = null) {
  const f = fakeDevice();
  // INDIRECT: the pre-2026-12-11 dispatch encoding (STE-3690: the direct primal variant would add a pulled module)
  const world = await World.create({ device: f.device, maxBodies: 8, ...INDIRECT });
  const size: [number, number, number] = [side, side, side];
  const a = world.addBox({ size, position: [0, 0, 0], fixed: true })!;
  const b = world.addBox({ size, position: [side, 0, 0] })!;
  const c = world.addBox({ size, position: [2 * side, 0, 0] })!;
  const first = options ? world.addJoint(a, b, { type: 'fixed', anchorA: [side / 2, 0, 0], anchorB: [-side / 2, 0, 0], ...options }) : null;
  const plain = world.addJoint(b, c, { type: 'fixed', anchorA: [side / 2, 0, 0], anchorB: [-side / 2, 0, 0], breakForce: 40 });
  world.step();
  const mark = f.log.length;
  const second = later ? world.addJoint(a, c, { type: 'fixed', anchorA: [side, 0, 0], anchorB: [-side, 0, 0], ...later }) : null;
  world.step();
  const word = (slot: number, k: number) => f.joints.get((slot * JOINT_FLOATS + k) * 4)!;
  return { f, world, first, second, plain, word, before: f.log.slice(0, mark), after: f.log.slice(mark) };
}

const THRESHOLDS: JointOptions = { yieldTorque: 2, breakBend: 0.5, breakForce: 50, breakOnPull: true };

test('pull threshold (host): a rewrite of every built-in solve module, compiled only at the first joint with one; no buffer or binding added', async () => {
  const plain = solveWGSLFor('none', false);
  const pulled = pullSolveWGSL(plain);
  assert.notEqual(pulled, plain);
  assert.ok(pulled.includes(PULL) && !plain.includes(PULL));
  for (const distance of ['none', 'particles', 'rigid'] as const) for (const hinge of [false, true]) for (const sensorProof of [false, true]) for (const swingTwist of [false, true]) {
    assert.ok(pullSolveWGSL(solveWGSLFor(distance, hinge, sensorProof, swingTwist)).includes(PULL));
  }
  for (const code of [solveBodyAuxWGSL, sensorProofSolveWGSL]) assert.ok(pullSolveWGSL(code).includes(PULL));
  assert.throws(() => pullSolveWGSL(pulled), /joint pull: the module holds the fixed joint's fracture test 0 times/);

  // A World whose joints have none (yieldTorque, breakTorque, breakForce, breakOnPull as before) compiles no pull code
  const control = await pair(1, { yieldTorque: 2, breakTorque: 6, breakBend: 0.5 });
  const pullBefore = await pair(1, THRESHOLDS);
  const pullLater = await pair(1, null, THRESHOLDS);
  try {
    const all = (r: typeof control) => modules([...r.before, ...r.after]);
    assert.ok(all(control).every((m) => !m.includes(PULL)));
    for (const forms of [{ breakForce: 9, breakOnPull: true }, { yieldForce: 1, breakForce: 9, breakOnPull: true }, { breakTorque: 3 }] as JointOptions[]) {
      const r = await pair(1, forms);
      assert.ok(all(r).every((m) => !m.includes(PULL)), JSON.stringify(forms));
      r.world.destroy();
    }
    // The variant is the control's solve module with the rewrite: once, at the first such joint, nothing at a later one
    const solve = modules(control.before).find((m) => m.includes('fn dualJoint'))!;
    assert.deepEqual(modules(pullBefore.before).filter((m) => m.includes(PULL)), [pullSolveWGSL(solve), movingSupportWGSL(pullSolveWGSL(solve))]); // until 2026-12-08 (STE-3773, moving support default): [pullSolveWGSL(solve)]
    assert.deepEqual(modules(pullLater.before).filter((m) => m.includes(PULL)), []);
    assert.deepEqual(modules(pullLater.after).filter((m) => m.includes(PULL)), [pullSolveWGSL(solve), movingSupportWGSL(pullSolveWGSL(solve))]); // until 2026-12-08 (STE-3773, moving support default): [pullSolveWGSL(solve)]
    // No buffer, layout or binding added: 8 storage buffers at most, as the control
    const layouts = (log: string[]) => log.filter((l) => l.startsWith('layout '));
    assert.deepEqual(layouts(pullBefore.before), layouts(control.before));
    for (const l of layouts(pullBefore.before)) assert.ok((l.match(/"storage"|"read-only-storage"/g) ?? []).length <= 8, l);
    assert.deepEqual(pullBefore.before.filter((l) => l.startsWith('buf ')), control.before.filter((l) => l.startsWith('buf ')));
    assert.equal((control.world as Any).solver.pullThresholdCode, false);
    assert.equal((pullBefore.world as Any).solver.pullThresholdCode, true);
  } finally {
    for (const r of [control, pullBefore, pullLater]) r.world.destroy();
  }
});

test('pull threshold (host): the record holds the pull in J_PULL as given, the torques over the arm, and a fracture word that is not the pull', async () => {
  for (const side of [0.2, 1]) {
    const r = await pair(side, THRESHOLDS, { ...THRESHOLDS, breakTorque: 7 });
    try {
      const L = Math.fround(3 * (2 * side) ** 2);
      for (const [j, fracture] of [[r.first!, Math.fround(BIG)], [r.second!, null]] as const) {
        const arm = r.word(j.slot, J_LAM_ANG + 3);
        if (j === r.first) assert.equal(arm, L);
        assert.equal(r.word(j.slot, J_PULL), 50, 'the pull, in newtons, whatever the size');
        assert.equal(r.word(j.slot, J_YIELD), Math.fround(2 / arm));
        assert.equal(r.word(j.slot, J_BREAK_BEND), Math.fround(0.5));
        // Positive: the fracture word limits the angular force alone (BIG: none; else the break torque over the arm)
        assert.equal(r.word(j.slot, J_LAM_LIN + 3), fracture ?? Math.fround(7 / arm));
      }
      // The joint without one keeps rA.w at 0 and its fracture word as before
      assert.equal(r.word(r.plain.slot, J_PULL), 0);
      assert.equal(r.word(r.plain.slot, J_LAM_LIN + 3), 40);
      assert.deepEqual([r.first!.breakForce, r.first!.breakOnPull, r.first!.yieldTorque, r.first!.breakTorque], [50, true, 2, Infinity]);
    } finally {
      r.world.destroy();
    }
  }
});

test('pull threshold: what is accepted and refused', async () => {
  const f = fakeDevice();
  const world = await World.create({ device: f.device, maxBodies: 8 });
  try {
    const a = world.addBox({ size: [1, 1, 1], position: [0, 0, 0], fixed: true })!;
    const b = world.addBox({ size: [1, 1, 1], position: [1, 0, 0] })!;
    const swingTwist = { axisA: [1, 0, 0] as [number, number, number], swing: 0.5 };
    // Accepted on a fixed joint: a torque threshold (yieldTorque, breakTorque or both) with breakForce and breakOnPull
    for (const ok of [THRESHOLDS, { breakTorque: 6, breakForce: 50, breakOnPull: true }, { ...THRESHOLDS, breakTorque: 6 }, { yieldTorque: 2, breakForce: 50, breakOnPull: true }] as JointOptions[]) {
      world.addJoint(a, b, ok);
    }
    const bad: [JointOptions, RegExp][] = [
      // A pull in newtons is a force above 0
      [{ ...THRESHOLDS, breakForce: 0 }, /a force above 0 \(N\), not 0/],
      // Without breakOnPull, a breakForce beside a torque is the old mix of units
      [{ yieldTorque: 2, breakForce: 50 }, /mixes units/],
      [{ breakTorque: 2, breakForce: 50 }, /set the same limit/],
      // breakOnPull beside a torque with no breakForce: nothing to break the pull at
      [{ breakTorque: 2, breakOnPull: true }, /cannot break on the pull/],
      // The torque and force forms of one limit stay exclusive
      [{ ...THRESHOLDS, yieldForce: 1 }, /set the same limit/],
      // Hinges and ball joints hold one threshold: refused as before
      [{ type: 'hinge', axisA: [0, 0, 1], breakTorque: 2, breakForce: 50, breakOnPull: true }, /set the same limit/],
      [{ type: 'ball', swingTwist, breakTorque: 2, breakForce: 50, breakOnPull: true }, /set the same limit/],
      [{ type: 'ball', yieldTorque: 2, breakForce: 50, breakOnPull: true }, /mixes units/],
    ];
    for (const [options, message] of bad) assert.throws(() => world.addJoint(a, b, options), message, JSON.stringify(options));
  } finally {
    world.destroy();
  }
  // The solver's own spec field
  const ref = new Solver();
  new Rigid(ref, [1, 1, 1], 0, 0.5, [0, 0, 0]);
  new Rigid(ref, [1, 1, 1], 1, 0.5, [1, 0, 0]);
  const solver = new GpuSolver3D(fakeDevice().device, ref);
  const at = { a: 0, b: 1, rA: [0.5, 0, 0], rB: [-0.5, 0, 0] };
  for (const [spec, message] of [
    [{ breakPull: 0 }, /breakPull is a force above 0 \(N\), not 0/],
    [{ breakPull: NaN }, /breakPull is a force above 0/],
    [{ breakPull: -1 }, /breakPull is a force above 0/],
    [{ breakPull: 5, linear: true }, /breakPull and linear both limit the pull/],
    [{ breakPull: 5, angular: 0 }, /breakPull is for fixed joints/],
  ] as const) assert.throws(() => solver.appendJoints([{ ...at, ...spec }]), message, JSON.stringify(spec));
  assert.equal(solver.pullThresholdCode, false, 'a refused spec compiles nothing');
  // Infinity is none: no variant, rA.w stays 0
  solver.appendJoints([{ ...at, breakPull: Infinity, yieldTorque: 1 }]);
  assert.equal(solver.pullThresholdCode, false);
  solver.appendJoints([{ ...at, breakPull: 5, fracture: 3 }]);
  assert.equal(solver.pullThresholdCode, true);
  solver.destroy();
});

/**
 * A 0.2 m cube under a static one, joined face to face by a fixed reference Joint, `mass` kg (reference gravity 10,
 * -z), settled for 1 s before `setup` (a joint placed slack rings to 1.7 times the weight while its penalty ramps:
 * FINDINGS 2026-12-04, STE-3664).
 */
function hanging(mass: number, setup: (j: RefJoint) => void) {
  const solver = new Solver();
  const top = new Rigid(solver, [0.2, 0.2, 0.2], 0, 0.5, [0, 0, 5]);
  const cube = new Rigid(solver, [0.2, 0.2, 0.2], mass / 0.008, 0.5, [0, 0, 4.8]);
  const joint = new RefJoint(solver, top, cube, [0, 0, -0.1], [0, 0, 0.1], Infinity, Infinity);
  for (let s = 0; s < 60; s++) solver.step();
  setup(joint);
  return { solver, joint };
}

test('pull threshold (reference): fracturePull breaks on the pull alone, at its own newtons; Infinity (the default) never', () => {
  // Bounds, stated first: a 0.2 m cube hanging from a settled fixed joint given fracturePull P = 50 N holds 4.5 kg
  // (45 N) for 2 s and its |λ_lin| reads the weight within 1 %; 5.5 kg (55 N) breaks it within 1 s. The yield (1 N·m over the arm)
  // and fracture (BIG) words beside it do not change that, and the same joint with no fracturePull holds 55 N.
  const P = 50;
  const setup = (pull: number) => (j: RefJoint) => {
    j.fracturePull = pull;
    j.yield = 1 / j.torqueArm;
    j.breakBend = 0.5;
  };
  const light = hanging(4.5, setup(P));
  for (let s = 0; s < 120; s++) light.solver.step();
  const carried = Math.hypot(...light.joint.lambdaLin);
  console.log(`reference, fracturePull ${P} N: 4.5 kg holds, carrying ${carried.toFixed(3)} N`);
  assert.equal(light.joint.broken, false);
  assert.ok(Math.abs(carried - 45) < 0.01 * 45, `carried ${carried}`);
  const heavy = hanging(5.5, setup(P));
  let at = -1;
  for (let s = 0; s < 60 && at < 0; s++) {
    heavy.solver.step();
    if (heavy.joint.broken) at = s;
  }
  console.log(`reference, fracturePull ${P} N: 5.5 kg breaks it at step ${at}`);
  assert.ok(at >= 0, 'broke');
  const none = hanging(5.5, setup(Infinity));
  for (let s = 0; s < 120; s++) none.solver.step();
  assert.equal(none.joint.broken, false);
  assert.equal(new RefJoint(new Solver(), null, new Rigid(new Solver(), [1, 1, 1], 1, 0.5, [0, 0, 0]), [0, 0, 0], [0, 0, 0]).fracturePull, Infinity);
});

/** A version 4 spec of two cubes on a fixed joint: the combination (fracture with fractureLinear beside the torques). */
function specWith(joint: Partial<JointSpec3D>) {
  return async () => {
    const f = fakeDevice();
    const world = await World.create({ device: f.device, maxBodies: 8 });
    try {
      const a = world.addBox({ size: [0.2, 0.2, 0.2], position: [0, 0, 0], fixed: true })!;
      const b = world.addBox({ size: [0.2, 0.2, 0.2], position: [0.2, 0, 0] })!;
      world.addJoint(a, b, { type: 'fixed', anchorA: [0.1, 0, 0], anchorB: [-0.1, 0, 0], ...THRESHOLDS, breakTorque: 6 });
      const spec = world.describe({ name: 'pull' });
      Object.assign(spec.constraints[0], joint);
      return spec;
    } finally {
      world.destroy();
    }
  };
}

test('pull threshold (scene spec version 4): the combination validates, describes and loads; describe → load → describe is the same document', async () => {
  const spec = await specWith({})();
  assert.equal(spec.version, 4);
  const [j] = spec.constraints as JointSpec3D[];
  assert.deepEqual([j.fracture, j.fractureLinear, j.fractureTorque, j.yield, j.yieldTorque, j.breakBend], [50, true, 6, null, 2, 0.5]);
  validateSceneSpec(spec);
  const f = fakeDevice();
  const scene = await World.load(JSON.parse(JSON.stringify(spec)), { device: f.device });
  try {
    assert.deepEqual(scene.world.describe({ name: 'pull' }), spec);
    scene.step();
    assert.equal((scene.world as Any).solver.pullThresholdCode, true, 'the loaded joint compiles the variant at its flush');
  } finally {
    scene.world.destroy();
  }
  // Refused: the pull is a force above 0; without fractureLinear the mix of units; on a ball joint or a hinge
  const refuse = async (joint: Partial<JointSpec3D>, message: RegExp) => assert.throws(() => validateSceneSpec(JSON.parse(JSON.stringify(Object.assign(spec, { constraints: [{ ...j, ...joint }] })))), message, JSON.stringify(joint));
  await refuse({ fracture: 0 }, /constraints\[0\]\.fracture with fractureLinear beside a torque threshold is the pull that breaks the joint, a force above 0/);
  await refuse({ fractureLinear: false }, /constraints\[0\]\.fractureTorque replaces fracture/);
  await refuse({ fractureLinear: false, fractureTorque: undefined }, /constraints\[0\]\.yieldTorque replaces yield/);
  await refuse({ stiffnessAng: 0, yieldTorque: undefined, breakBend: null, swingTwist: { axisA: [1, 0, 0], swing: [0.5, 0.5] } } as Any, /constraints\[0\]\.fractureTorque replaces fracture/);
  // Without a torque, fracture with fractureLinear is the one threshold for both, as in every version
  const plain = { ...j, fractureTorque: undefined, yieldTorque: undefined, yield: null, breakBend: null };
  validateSceneSpec(JSON.parse(JSON.stringify({ ...spec, constraints: [plain] })));
});
