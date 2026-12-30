// Sliders' host side (STE-3339) on the recording fake device: the slider rows are a variant a World compiles only
// once its first slider is added (a World without one is pinned by tests/world-particles.test.ts's fingerprints), it
// goes with every other solve variant, and what addJoint and setMotor refuse. GPU behaviour: tests-gpu/slider.gpu.test.ts
// and tests-gpu/world-slider.gpu.test.ts.

import assert from 'node:assert/strict';
import { test } from 'node:test';
import { sliderSolveWGSL } from '../src/avbd3d/gpu/wgsl-slider.ts';
import { solveBodyAuxWGSL } from '../src/avbd3d/gpu/wgsl-solve.ts';
import { World, type JointOptions, type WorldOptions } from '../src/lib/world.ts';
import { fakeDevice } from './helpers/fake-gpu-log.ts';

const modules = (log: string[]): string[] => log.filter((l) => l.startsWith('module ')).map((l) => l.slice(7));
const rail: JointOptions = { type: 'slider', axisA: [1, 0, 0] };

async function pair(extra: Partial<WorldOptions> = {}) {
  const f = fakeDevice(8);
  const world = await World.create({ device: f.device, maxBodies: 8, ...extra });
  const a = world.addBox({ size: [1, 1, 1], position: [0, 0, 0], fixed: true })!;
  const b = world.addBox({ size: [1, 1, 1], position: [1, 0, 0] })!;
  return { ...f, world, a, b };
}

test('the slider rows are added whole to the solve module, which is otherwise the same', () => {
  const on = sliderSolveWGSL(solveBodyAuxWGSL);
  assert.ok(!solveBodyAuxWGSL.includes('Slider'));
  for (const fn of ['fn warmStartSlider', 'fn addSliderRows', 'fn dualSlider']) assert.equal(on.split(fn).length, 2, fn);
  const added = on.split('\n').length - solveBodyAuxWGSL.split('\n').length;
  let i = 0;
  for (const line of on.split('\n')) if (line === solveBodyAuxWGSL.split('\n')[i]) i++;
  assert.equal(i, solveBodyAuxWGSL.split('\n').length, `only lines added (${added})`);
  assert.throws(() => sliderSolveWGSL(''), /slider: the module holds/);
});

test('a World compiles the slider rows once, at its first slider, with every other variant it uses', async () => {
  for (const extra of [{}, { bodyFrameInertia: true, sharedFrictionPenalty: true, startAtRestHeldUp: true }, { joints: { alpha: 0.9, loadPenalty: 1 } }, { exactSpin: true, positionPrecision: 'compensated', stepStartArms: true }] as Partial<WorldOptions>[]) {
    const { world, log, a, b } = await pair(extra);
    world.addJoint(a, b, { type: 'hinge', axisA: [0, 1, 0], motor: { type: 'position', targetAngle: 0, maxTorque: 1 } });
    world.step();
    assert.ok(modules(log).every((m) => !m.includes('T_SLIDER')), 'none before');
    const mark = log.length;
    world.addJoint(a, b, rail);
    world.step();
    const made = modules(log.slice(mark));
    assert.ok(made.length > 0 && made.filter((m) => m.includes('fn addJoint(')).every((m) => m.includes('fn addSliderRows(') && m.includes('fn servoRow(')), JSON.stringify(extra));
    if (extra.joints) assert.ok(made.some((m) => m.includes('let alpha = JOINT_ALPHA;\n  let axes')));
    const after = log.length;
    world.addJoint(a, b, rail);
    world.step();
    assert.deepEqual(modules(log.slice(after)).filter((m) => m.includes('fn addJoint(')), [], 'a second slider compiles no solve module');
    world.destroy();
  }
});

test('addJoint and setMotor refuse what a slider cannot be', async () => {
  const { world, a, b } = await pair();
  const bad: [Partial<JointOptions>, RegExp][] = [
    [{ axisA: undefined }, /axisA/], [{ axisA: [0, 0, 0] }, /axisA/], [{ axisB: [1, 0, 0] }, /axisA/], [{ limits: [1, 0] }, /lower <= upper/], [{ limits: [NaN, 1] }, /limits/],
    [{ yieldForce: 1 }, /neither yields nor bends/], [{ breakForce: -1 }, /breakForce/],
    [{ motor: { type: 'velocity', speed: 1, maxTorque: 5 } }, /maxForce \(N\), not a maxTorque/],
    [{ motor: { type: 'velocity', speed: NaN, maxForce: 5 } }, /finite speed/], [{ motor: { type: 'velocity', speed: 1, maxForce: 0 } }, /maxForce above 0/],
    [{ motor: { type: 'position', targetPosition: 0, maxForce: 5, stiffness: 0 } }, /stiffness is finite and above 0/], [{ motor: { type: 'position', targetPosition: 0, maxForce: 5, damping: 1 } }, /needs a stiffness/],
  ];
  for (const [options, message] of bad) assert.throws(() => world.addJoint(a, b, { ...rail, ...options }), message, JSON.stringify(options));
  assert.throws(() => world.addJoint(a, b, { type: 'ball', limits: [0, 1] }), /hinges and sliders/);
  const joint = world.addJoint(a, b, { ...rail, limits: [-1, 40], motor: { type: 'velocity', speed: 1, maxForce: 5 } });
  assert.deepEqual([joint.type, joint.limits, joint.motor, joint.sliderMotor], ['slider', [-1, 40], null, { type: 'velocity', speed: 1, maxForce: 5 }]);
  joint.setMotor({ type: 'position', targetPosition: 2, maxForce: 5, stiffness: 10, damping: 1 });
  assert.equal(joint.sliderMotor?.type, 'position');
  joint.setMotor(null);
  assert.equal(joint.sliderMotor, null);
  assert.equal(world.capabilities.sliders, true);
  await assert.rejects(world.enableSdfCollisions(), /do not support sliders/);
  world.destroy();
});
