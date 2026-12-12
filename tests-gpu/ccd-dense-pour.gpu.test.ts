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

// STE-3760: one held-out layout from the 60 Hz support comparison. Preserve
// the separate 30 Hz default-CCD check above. Count box-steps, not boxes.
gpuTest('dense pour: dynamic CCD with bounded recovery reduces deep box-step samples at 60 Hz', async device => {
  async function observe(combined: boolean) {
    const world = await World.create({
      device, maxBodies: 2100, dt: 1 / 60, sleep: true, ccd: true,
      storage: { growth: 'adaptive', perBody: { pairs: 8, manifolds: 4, contacts: 8, staged: 1 } },
      ...(combined ? { ccdDynamic: true, deepContacts: { alpha: .9, depth: .01, speed: 1 } } : {}),
    });
    try {
      world.addBox({ size: [2 * HALF_FLOOR, 1, 2 * HALF_FLOOR], position: [0, -.5, 0], fixed: true });
      const slots = boxSpecs(12350).map(s => world.addBox({
        size: s.size, rotation: s.rotation, position: [s.x, 2 + s.layer * SPACING, s.z],
      })!.index);
      let peak = 0, deep = 0;
      for (let step = 1; step <= 240; step++) {
        world.step();
        if (step % 20 === 0) await world.readSleep();
        const b = await world.solver.readBodies();
        for (const i of slots) {
          const o = i * BODY_FLOATS + B_POS;
          const depth = -lowest(b, i);
          if (!Number.isFinite(b[o] + depth + b[o + 2])) assert.fail('non-finite box');
          if (Math.abs(b[o]) > HALF_FLOOR || Math.abs(b[o + 2]) > HALF_FLOOR) continue;
          if (b[o + 1] < -1) assert.fail('box below slab');
          if (depth > .05) deep++;
          peak = Math.max(peak, depth);
        }
      }
      const c = await world.readContactStorage();
      assert.equal(c.heldSteps, 0);
      assert.equal(c.overflowSteps, 0);
      assert.ok(peak > 0);
      return { peak, deep };
    } finally {
      world.destroy();
    }
  }
  const base = await observe(false);
  const profile = await observe(true);
  assert.ok(profile.peak < .10, `peak depth ${profile.peak} m`);
  assert.ok(profile.deep < base.deep, `${profile.deep} against ${base.deep} deep samples`);
});
