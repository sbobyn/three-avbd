import assert from 'node:assert/strict';
import { World } from '../src/lib/index.ts';
import { buildReach, reachOptions } from '../examples/reach-scene.ts';
import { gpuTest } from './device.ts';

gpuTest('two servo links reach three targets under gravity using measured tip position', async device => {
  const world = await World.create({device, ...reachOptions});
  try {
    const arm = buildReach(world);
    assert.throws(() => arm.advance(2, 2), /workspace/);
    assert.equal(world.stepCount, 0);
    for (const [x,y] of [[.45,.5],[.25,.28],[.5,.22]]) {
      let worst = 0;
      for (let i = 1; i <= 240; i++) {
        arm.advance(x,y);
        if (i % 12) continue;
        await world.read();
        assert.ok(Number.isFinite(arm.error(x,y)));
        assert.ok(Math.abs(arm.shoulder.motorTorque) <= 20.001 && Math.abs(arm.elbow.motorTorque) <= 10.001);
        if (i >= 180) worst = Math.max(worst, arm.error(x,y));
      }
      console.log({x,y,worst});
      assert.ok(worst < .01, 'tip stays within 1 cm at sampled holds');
    }
  } finally { world.destroy(); }
});
