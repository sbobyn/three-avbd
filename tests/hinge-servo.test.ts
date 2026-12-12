// Hinge position motors (servo; STE-3338, 2026-12-04): the CPU reference against the acceptance
// bounds, and the host side on the recording fake device of tests/world-hinge.test.ts (no GPU, no
// shader compilation). GPU parity and the World on Dawn are in tests-gpu/hinge-servo.gpu.test.ts.
//
// Bounds, stated before measuring, on a 1 kg 1 m rod hinged at one end (static torque at angle θ
// m·g·r·cos θ = 5 cos θ N·m, reference gravity 10), at the default 10 iterations and dt 1/60:
// - a hard servo told to go from level to 0.5 rad with ample torque (1,000 N·m) overshoots by at most
//   2 % of the step, is within 1e-3 rad of the target from step 10 (1/6 s) on and within 1e-4 rad
//   after 4 s, holding against gravity; it tracks a 0.6 rad 0.5 Hz sine set every step within 1e-3 rad;
// - a soft (PD) servo, k 2,000 N·m/rad, d 60 N·m·s/rad, settles at the analytic sag m·g·r·cos θ / k
//   within 2 % and never goes past its settled angle by more than 1 % of the step;
// - a hard servo told to hold the rod level with a cap 5 % under the static torque gives exactly its
//   cap (to 1e-9 relative) from the second step on (its multiplier starts at 0 and reaches the cap
//   within the first step's iterations only in part) and the rod swings down past the angle where the
//   static torque equals the cap, acos 0.95; with 5 % over, it holds it level within 1e-3 rad after
//   2 s, and its torque is the static torque within 1 %.

import assert from 'node:assert/strict';
import { test } from 'node:test';
import { servoSolveWGSL } from '../src/avbd3d/gpu/wgsl-hinge-servo.ts';
import { movingSupportWGSL } from '../src/avbd3d/gpu/wgsl-moving-support.ts';
import { solveBodyAuxWGSL, solveWGSLFor } from '../src/avbd3d/gpu/wgsl-solve.ts';
import { stabilityWGSL } from '../src/avbd3d/gpu/wgsl-stability.ts';
import { Rigid } from '../src/avbd3d/ref/body.ts';
import { Hinge } from '../src/avbd3d/ref/hinge.ts';
import { Solver } from '../src/avbd3d/ref/solver.ts';
import { type HingeMotor, World } from '../src/lib/world.ts';
import { specFromSolver3D } from '../src/scene/reference3d.ts';
import { INDIRECT } from './helpers/dispatch.ts';

type Any = any; // eslint-disable-line @typescript-eslint/no-explicit-any

/** A 1 kg 1 m rod hinged at one end to a static block about y (gravity -z), level, its hinge given a position motor. */
function rod(target: number, maxTorque: number, stiffness = Infinity, damping = 0) {
  const solver = new Solver();
  const top = new Rigid(solver, [0.2, 0.2, 0.2], 0, 0.5, [0, 0, 5]);
  const body = new Rigid(solver, [1, 0.1, 0.1], 100, 0.5, [0.5, 0, 5]);
  const hinge = new Hinge(solver, top, body, [0, 0, 0], [-0.5, 0, 0], [0, 1, 0]);
  hinge.motorPosition = true;
  hinge.motorTarget = target;
  hinge.motorMaxTorque = maxTorque;
  hinge.motorStiffness = stiffness;
  hinge.motorDamping = damping;
  return { solver, hinge };
}

/** m·g·r of the rod: its static torque level (N·m). */
const MGR = 1 * 10 * 0.5;

test('servo (reference): a hard servo reaches and holds its target under gravity, and tracks one that moves', () => {
  for (const target of [0.5, -0.5]) {
    const { solver, hinge } = rod(target, 1000);
    let over = 0;
    let late = 0;
    for (let s = 0; s < 240; s++) {
      solver.step();
      over = Math.max(over, Math.sign(target) * (hinge.angle - target));
      if (s >= 9) late = Math.max(late, Math.abs(hinge.angle - target));
    }
    const final = Math.abs(hinge.angle - target);
    console.log(`hard servo to ${target}: overshoot ${(100 * over / Math.abs(target)).toFixed(2)} % of the step, from step 10 within ${late.toExponential(2)} rad, at 4 s ${final.toExponential(2)} rad, torque ${hinge.motorTorque.toFixed(4)} N·m (static ${(MGR * Math.cos(target)).toFixed(4)})`);
    assert.ok(over <= 0.02 * Math.abs(target), `overshoot ${over}`);
    assert.ok(late < 1e-3, `from step 10: ${late}`);
    assert.ok(final < 1e-4, `at 4 s: ${final}`);
    assert.ok(Math.abs(-hinge.motorTorque - MGR * Math.cos(hinge.angle)) < 0.01 * MGR, `torque ${hinge.motorTorque}`);
  }
  const { solver, hinge } = rod(0, 1000);
  let worst = 0;
  for (let s = 0; s < 240; s++) {
    hinge.motorTarget = 0.6 * Math.sin(Math.PI * (s + 1) / 60);
    solver.step();
    if (s >= 30) worst = Math.max(worst, Math.abs(hinge.angle - hinge.motorTarget));
  }
  console.log(`hard servo tracking a 0.6 rad 0.5 Hz sine: worst ${worst.toExponential(2)} rad after 0.5 s`);
  assert.ok(worst < 1e-3, `tracking ${worst}`);
});

test('servo (reference): a soft servo settles at the analytic sag without overshoot', () => {
  const k = 2000;
  const { solver, hinge } = rod(0.5, 1000, k, 60);
  let peak = -Infinity;
  for (let s = 0; s < 240; s++) {
    solver.step();
    peak = Math.max(peak, hinge.angle);
  }
  const sag = hinge.angle - 0.5;
  const analytic = (MGR * Math.cos(hinge.angle)) / k;
  console.log(`soft servo k ${k}: sag ${sag.toExponential(4)} rad, analytic ${analytic.toExponential(4)}; peak past settled ${(peak - hinge.angle).toExponential(2)} rad`);
  assert.ok(Math.abs(sag - analytic) < 0.02 * analytic, `sag ${sag} vs ${analytic}`);
  assert.ok(peak - hinge.angle <= 0.01 * 0.5, `peak ${peak}`);
  assert.ok(Math.abs(-hinge.motorTorque - MGR * Math.cos(hinge.angle)) < 0.01 * MGR, `torque ${hinge.motorTorque}`);
});

test('servo (reference): a torque-limited servo saturates at its cap, measured against the static torque', () => {
  const under = rod(0, 0.95 * MGR);
  let off = 0;
  let first = 0;
  let peak = 0;
  for (let s = 0; s < 120; s++) {
    under.solver.step();
    if (s === 0) first = -under.hinge.motorTorque;
    else off = Math.max(off, Math.abs(Math.abs(under.hinge.motorTorque) - 0.95 * MGR) / (0.95 * MGR));
    peak = Math.max(peak, under.hinge.angle);
  }
  console.log(`servo capped at 0.95 m·g·r: first step ${first.toFixed(4)} N·m, then off its cap ${(0.95 * MGR).toFixed(4)} by ${off.toExponential(2)} (relative) over 2 s; swung down to ${peak.toFixed(3)} rad (static torque = cap at ${Math.acos(0.95).toFixed(3)})`);
  assert.ok(off < 1e-9, `off the cap ${off}`);
  assert.ok(peak > Math.acos(0.95), `swung to ${peak}`);
  const over = rod(0, 1.05 * MGR);
  for (let s = 0; s < 120; s++) over.solver.step();
  console.log(`servo capped at 1.05 m·g·r: at 2 s ${over.hinge.angle.toExponential(2)} rad, torque ${over.hinge.motorTorque.toFixed(5)} N·m (static ${MGR})`);
  assert.ok(Math.abs(over.hinge.angle) < 1e-3, `held at ${over.hinge.angle}`);
  assert.ok(Math.abs(-over.hinge.motorTorque - MGR) < 0.01 * MGR, `torque ${over.hinge.motorTorque}`);
});

// ---- Host side, on a recording fake device ----

const g = globalThis as Any;
g.GPUBufferUsage ??= { MAP_READ: 1, MAP_WRITE: 2, COPY_SRC: 4, COPY_DST: 8, INDEX: 16, VERTEX: 32, UNIFORM: 64, STORAGE: 128, INDIRECT: 256, QUERY_RESOLVE: 512 };
g.GPUShaderStage ??= { VERTEX: 1, FRAGMENT: 2, COMPUTE: 4 };
g.GPUMapMode ??= { READ: 1, WRITE: 2 };

const LIMITS = { maxBufferSize: 2 ** 30, maxStorageBufferBindingSize: 2 ** 30, maxComputeWorkgroupsPerDimension: 65535, minUniformBufferOffsetAlignment: 256, maxUniformBufferBindingSize: 65536 };

/** Logs every buffer, module, layout, pipeline and bind group (writes and dispatches as markers). */
function fakeDevice(storage = 8) {
  const log: string[] = [];
  const pass = { setPipeline() {}, setBindGroup() {}, dispatchWorkgroups() {}, dispatchWorkgroupsIndirect() {}, writeTimestamp() {}, end() {} };
  const device: Any = {
    limits: { maxStorageBuffersPerShaderStage: storage, ...LIMITS },
    features: new Set<string>(),
    lost: new Promise(() => undefined),
    queue: { writeBuffer() {}, submit() {}, onSubmittedWorkDone: () => Promise.resolve() },
    createBuffer(d: GPUBufferDescriptor) {
      log.push(`buf ${d.label} ${d.size} ${d.usage}`);
      return { label: d.label ?? '', size: d.size, usage: d.usage, destroy() {}, getMappedRange: () => new ArrayBuffer(d.size), unmap() {}, mapAsync: () => new Promise(() => undefined) };
    },
    createBindGroupLayout: (d: Any) => (log.push(`layout ${d.label} ${JSON.stringify(d.entries)}`), { label: d.label ?? '', entries: [...d.entries] }),
    createPipelineLayout: (d: Any) => ({ bindGroupLayouts: [...d.bindGroupLayouts] }),
    createShaderModule: (d: Any) => (log.push(`module ${d.code}`), { code: d.code }),
    createComputePipeline: (d: Any) => (log.push(`pipeline ${d.label} ${d.compute.entryPoint}`), { label: d.label, entryPoint: d.compute.entryPoint, getBindGroupLayout: () => ({}) }),
    createBindGroup: (d: Any) => (log.push(`bind ${d.label ?? ''}`), {}),
    createQuerySet: () => ({ destroy() {} }),
    createCommandEncoder: () => ({ clearBuffer() {}, copyBufferToBuffer() {}, resolveQuerySet() {}, finish: () => ({}), beginComputePass: () => pass }),
    pushErrorScope() {},
    popErrorScope: () => Promise.resolve(null),
  };
  return { device: device as GPUDevice, log };
}

const modules = (log: string[]): string[] => log.filter((l) => l.startsWith('module ')).map((l) => l.slice(7));
const layouts = (log: string[]): string[] => log.filter((l) => l.startsWith('layout '));

/** A World with two hinges, the second with `motor`, stepped; then the first's motor set to `later`, stepped. */
async function scenario(motor: HingeMotor | undefined, later: HingeMotor | null, extra: object = {}) {
  const f = fakeDevice();
  // clashFallback: 'serial': this pins the pre-2026-12-06 default (lead's ruling, 2026-12-06, STE-3768); INDIRECT the
  // pre-2026-12-11 dispatch encoding (STE-3690: the direct primal variant would add a servoed module)
  const world = await World.create({ clashFallback: 'serial', device: f.device, maxBodies: 8, ...INDIRECT, ...extra });
  const a = world.addBox({ size: [1, 1, 1], position: [0, 0, 0], fixed: true })!;
  const b = world.addBox({ size: [1, 1, 1], position: [1, 0, 0] })!;
  const c = world.addBox({ size: [1, 1, 1], position: [2, 0, 0] })!;
  const first = world.addJoint(a, b, { type: 'hinge', axisA: [0, 0, 1], motor: { type: 'velocity', speed: 1, maxTorque: 2 } });
  world.addJoint(b, c, { type: 'hinge', axisA: [0, 0, 1], motor });
  world.step();
  const mark = f.log.length;
  first.setMotor(later);
  world.step();
  world.destroy();
  return { before: f.log.slice(0, mark), after: f.log.slice(mark) };
}

test('servo (host): the position-motor rows are a variant, compiled only with the first position motor; layouts unchanged', async () => {
  const hinge = solveWGSLFor('none', true);
  const servo = servoSolveWGSL(hinge);
  assert.notEqual(servo, hinge);
  for (const fn of ['fn servoRow', 'abs(k.c0Ang.z)']) assert.ok(servo.includes(fn) && !hinge.includes(fn), fn);
  // Every hinge module takes the rewrite; one without hinge rows is refused, not silently passed
  for (const distance of ['none', 'particles', 'rigid'] as const) for (const sensorProof of [false, true]) for (const swingTwist of [false, true]) servoSolveWGSL(solveWGSLFor(distance, true, sensorProof, swingTwist));
  assert.throws(() => servoSolveWGSL(solveBodyAuxWGSL), /hinge servo/);

  // 2026-12-04, lead-authorised: update guard and hull vertex contacts on by default, STE-3702.
  // With the guard's opt-out the module texts this test asserted before; by default the servoed module's guarded variant
  for (const optOut of [true, false]) {
    const extra = optOut ? { stability: { updateGuard: false }, hullVertexContacts: false } : {};
    const expected = optOut ? servo : stabilityWGSL(servo, { updateGuard: true });
    const control = await scenario(undefined, { type: 'velocity', speed: 2, maxTorque: 3 }, extra);
    const built = await scenario({ type: 'position', targetAngle: 0.3, maxTorque: 5 }, null, extra);
    const later = await scenario(undefined, { type: 'position', targetAngle: 0.3, maxTorque: 5, stiffness: 100, damping: 1 }, extra);
    // Velocity motors only: no servo code at all
    assert.ok(modules([...control.before, ...control.after]).every((m) => !m.includes('fn servoRow')));
    // A position motor at the build: the hinge module comes servoed, once; setMotor later compiles nothing
    assert.deepEqual(modules(built.before).filter((m) => m.includes('fn servoRow')), [expected, movingSupportWGSL(expected)]); // until 2026-12-08 (STE-3773, moving support default): [expected]
    assert.deepEqual(modules(built.after), []);
    // The first position motor set later: the servoed module, once, at that setMotor
    assert.deepEqual(modules(later.before).filter((m) => m.includes('fn servoRow')), []);
    assert.deepEqual(modules(later.after).filter((m) => m.includes('fn servoRow')), [expected, movingSupportWGSL(expected)]); // until 2026-12-08 (STE-3773, moving support default): [expected]
    // No buffer, layout or binding added: the bind group layouts are the control's, 8 storage buffers at most
    assert.deepEqual(layouts(built.before), layouts(control.before));
    for (const l of layouts(built.before)) assert.ok((l.match(/"storage"|"read-only-storage"/g) ?? []).length <= 8, l);
    assert.deepEqual(built.before.filter((l) => l.startsWith('buf ')), control.before.filter((l) => l.startsWith('buf ')));
  }
});

test('servo (host): what a position motor refuses', async () => {
  const f = fakeDevice();
  const world = await World.create({ device: f.device, maxBodies: 8 });
  const a = world.addBox({ size: [1, 1, 1], position: [0, 0, 0], fixed: true })!;
  const b = world.addBox({ size: [1, 1, 1], position: [1, 0, 0] })!;
  const bad: [object, RegExp][] = [
    [{ type: 'position', targetAngle: NaN, maxTorque: 1 }, /targetAngle/],
    [{ type: 'position', targetAngle: 0, maxTorque: 0 }, /maxTorque/],
    [{ type: 'position', targetAngle: 0, maxTorque: Infinity }, /maxTorque/],
    [{ type: 'position', targetAngle: 0, maxTorque: 1, stiffness: 0 }, /stiffness/],
    [{ type: 'position', targetAngle: 0, maxTorque: 1, stiffness: 1, damping: -1 }, /damping/],
    [{ type: 'position', targetAngle: 0, maxTorque: 1, damping: 1 }, /damping/],
    [{ type: 'spring', speed: 1, maxTorque: 1 }, /'velocity' or 'position'/],
  ];
  for (const [motor, message] of bad) assert.throws(() => world.addJoint(a, b, { type: 'hinge', axisA: [0, 0, 1], motor: motor as HingeMotor }), message, JSON.stringify(motor));
  const j = world.addJoint(a, b, { type: 'hinge', axisA: [0, 0, 1] });
  for (const [motor, message] of bad) assert.throws(() => j.setMotor(motor as HingeMotor), message, JSON.stringify(motor));
  j.setMotor({ type: 'position', targetAngle: 1, maxTorque: 2, stiffness: 3 });
  assert.deepEqual(j.motor, { type: 'position', targetAngle: 1, maxTorque: 2, stiffness: 3 });
  world.destroy();
});

test('servo: a scene spec has no position motor, so exporting a reference hinge with one is refused', () => {
  const { solver, hinge } = rod(0.5, 10);
  assert.throws(() => specFromSolver3D(solver, 'servo'), /position motor/);
  hinge.motorPosition = false;
  assert.equal(specFromSolver3D(solver, 'servo').constraints.length, 1);
});
