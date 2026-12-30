// With a sensor in the World the solve kernels are the native-sensor variant (SolveStage3D.makeNativeSensorPipelines).
// It is built apart from the module a World without sensors runs, so each row variant has to be carried over by hand:
// hinge position motors, pull thresholds and inert open rows were not (found 2026-12-29: a servo let go of its arm as
// soon as anything in the World was a sensor). Host side, on the recording fake device.

import assert from 'node:assert/strict';
import { test } from 'node:test';
import { World, type WorldOptions } from '../src/lib/world.ts';
import { fakeDevice } from './helpers/fake-gpu-log.ts';

const solveModules = (log: string[]): string[] => log.filter((l) => l.startsWith('module ') && l.includes('fn addJoint(') && l.includes('fn dual(')).map((l) => l.slice(7));

/** The solve module before and after the World's first sensor, with a servo hinge and a joint with a pull threshold. */
async function modules(extra: Partial<WorldOptions>, motors: boolean, sensorFirst: boolean): Promise<{ plain: string; native: string }> {
  const run = async (sensor: boolean) => {
    const f = fakeDevice(9);
    const world = await World.create({ device: f.device, maxBodies: 8, ...extra });
    const a = world.addBox({ size: [1, 1, 1], position: [0, 0, 0], fixed: true })!;
    const b = world.addBox({ size: [1, 1, 1], position: [1, 0, 0] })!;
    const zone = world.addBox({ size: [1, 1, 1], position: [5, 0, 0], fixed: true })!;
    if (sensor && sensorFirst) zone.setSensor(true);
    if (motors) {
      world.addJoint(a, b, { type: 'hinge', axisA: [0, 1, 0], motor: { type: 'position', targetAngle: 0, maxTorque: 1 } });
      world.addJoint(a, b, { type: 'fixed', breakForce: 100, breakOnPull: true, breakTorque: 5 });
    }
    if (sensor && !sensorFirst) zone.setSensor(true);
    world.step();
    const last = solveModules(f.log).at(-1)!;
    world.destroy();
    return last;
  };
  return { plain: await run(false), native: await run(true) };
}

test('the solve module of a World with sensors holds every row variant the one without does', async () => {
  // What the native module words differently whatever the World holds
  const own = await modules({}, false, false);
  assert.notEqual(own.native, own.plain, 'a native module was compiled');
  const lines = (code: string) => new Set(code.split('\n'));
  const missing = ({ plain, native }: { plain: string; native: string }) => [...lines(plain)].filter((l) => !lines(native).has(l));
  const usual = new Set(missing(own));
  for (const sensorFirst of [false, true]) {
    for (const extra of [{}, { ccd: true, ccdInertOpenRows: true }, { bodyFrameInertia: true, sharedFrictionPenalty: true, stepStartArms: true, exactSpin: true }] as Partial<WorldOptions>[]) {
      const got = await modules(extra, true, sensorFirst);
      assert.ok(got.plain.includes('let pull = k.rA.w;') && got.native.includes('let pull = k.rA.w;'), 'the pull threshold');
      assert.deepEqual(missing(got).filter((l) => !usual.has(l)), [], `${JSON.stringify(extra)}, the sensor ${sensorFirst ? 'first' : 'last'}`);
    }
  }
});
