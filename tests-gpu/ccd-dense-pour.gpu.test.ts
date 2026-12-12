// STE-3760. The initial impact window of scripts/deep-arrivals.ts variants ccd.
// At 30 Hz the unprotected pour lost a box on step 80. Check every slot, since
// a change in order can send a different box through the slab.
import assert from 'node:assert/strict';
import { World } from '../src/lib/index.ts';
import { B_POS, BODY_FLOATS } from '../src/avbd3d/gpu/layout.ts';
import { boxSpecs, HALF_FLOOR, lowest, SPACING } from '../tests/helpers/deep-arrivals.ts';
import { gpuTest } from './device.ts';

gpuTest('ccd: the 2,000-box high pour penetrates the floor by at most 25 cm', async device => {
  const world = await World.create({ device, maxBodies: 2100, dt: 1 / 30, sleep: true, ccd: true });
  try {
    world.addBox({ size: [2 * HALF_FLOOR, 1, 2 * HALF_FLOOR], position: [0, -0.5, 0], fixed: true });
    const slots = boxSpecs().map(s => world.addBox({
      size: s.size, rotation: s.rotation, position: [s.x, 2 + s.layer * SPACING, s.z],
    })!.index);
    assert.equal(slots.length, 2000);
    let deepest = 0;
    for (let step = 1; step <= 120; step++) {
      world.step();
      if (step % 10 === 0) await world.readSleep();
      const bodies = await world.solver.readBodies();
      for (const slot of slots) {
        const offset = slot * BODY_FLOATS + B_POS;
        const x = Math.abs(bodies[offset]), z = Math.abs(bodies[offset + 2]);
        const y = lowest(bodies, slot);
        if (!Number.isFinite(x + y + z)) assert.fail(`non-finite box ${slot} at step ${step}`);
        if (x > HALF_FLOOR || z > HALF_FLOOR) continue;
        if (y < -0.25) assert.fail(`box ${slot} reached y=${y} at step ${step}`);
        deepest = Math.max(deepest, -y);
      }
    }
    assert.ok(deepest > 0, 'the pour reached the floor');
    const counters = await world.solver.readCounters();
    assert.equal(counters.heldSteps, 0);
    assert.equal(counters.overflowSteps, 0);
  } finally {
    world.destroy();
  }
});
