import assert from 'node:assert/strict';
import { World } from 'three-avbd';
import { buildTactilePad, tactilePadOptions } from '../examples/tactile-pad.ts';
import { gpuTest } from './device.ts';

gpuTest('offset one kilogram load on the tactile pad', async device => {
  const world = await World.create({ device, ...tactilePadOptions });
  try {
    const { sample } = buildTactilePad(world);
    for (let i = 0; i < 240; i++) world.step();
    const result = await sample();
    const { readout } = result;
    assert.ok(readout, result.reason);
    console.log(readout.normalLoadN, readout.centerOfPressureM);
    assert.ok(Math.abs(readout.normalLoadN - 9.81) < .5);
    assert.ok(readout.centerOfPressureM);
    const [x,z] = readout.centerOfPressureM;
    assert.ok(Math.hypot(x-.025,z+.018) < .01);
  } finally { world.destroy(); }
});
