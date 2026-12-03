import assert from 'node:assert/strict';
import { gpuTest } from './device.ts';
import { createGpuSim3D } from '../src/avbd3d/gpu/sim.ts';
import { avbdGpu3D } from '../src/harness/backend.ts';
import { ball, box, Interaction3D } from '../src/harness/interaction.ts';
import { sceneDef } from '../src/harness/scenes.ts';
import type { SceneSpec3D } from '../src/scene/spec.ts';

const SETTINGS = { dt: 1 / 60, iterations: 10 };
const spec3D = (id: string, options?: Record<string, number>): SceneSpec3D => {
  const spec = sceneDef(id).spec(options);
  if (spec.dimension !== '3d') throw new Error('expected a 3D scene');
  return spec;
};
const unit = (d: number[]) => d.map((x) => x / Math.hypot(...d));

gpuTest('the helper picks on the GPU backend what the playground\'s GPU sim picks', async (device) => {
  const sim = createGpuSim3D(device, 'Pyramid');
  const b = await avbdGpu3D.create(spec3D('playground/3d/pyramid'), SETTINGS, { device });
  try {
    await sim.sync();
    const hand = new Interaction3D(b, spec3D('playground/3d/pyramid'));
    await hand.refresh();
    const slots = b.capabilities.bodySlots!;
    let hits = 0;
    for (let a = -10; a <= 10; a++) {
      for (let e = -4; e <= 4; e++) {
        // The pyramid stands in the x-z plane: look at it along -y
        const origin = [0, 30, 6], dir = unit([a * 0.03, -1, e * 0.04 - 0.05]);
        const expected = sim.pick(origin, dir), got = hand.pick(origin, dir);
        assert.equal(got === null, expected === null, `ray ${a}, ${e}`);
        if (!got || !expected) continue;
        hits++;
        // Same body (the GPU sim counts in buffer order), same point to round-off
        assert.equal(slots[got.body], expected.body);
        assert.ok(Math.abs(got.t - expected.t) < 1e-9, `t ${got.t} vs ${expected.t}`);
        for (let k = 0; k < 3; k++) assert.ok(Math.abs(got.local[k] - expected.local[k]) < 1e-9);
      }
    }
    assert.ok(hits > 20, `only ${hits} hits`);
  } finally {
    sim.destroy();
    b.dispose();
  }
});

gpuTest('the helper drags a body and shoots a ball on the GPU backend', async (device) => {
  const spec = spec3D('playground/3d/pyramid');
  const full = await avbdGpu3D.create(spec, SETTINGS, { device });
  // Without headroom there is no room for a ball
  assert.equal(new Interaction3D(full, spec).add(ball(0.5, 10, 0.5, [20, 0, 3], [-30, 0, 0])), null);
  full.dispose();
  const b = await avbdGpu3D.create(spec, { ...SETTINGS, headroom: 4 }, { device });
  try {
    const hand = new Interaction3D(b, spec);
    await hand.refresh();
    const hit = hand.pick([30, 0, 8], unit([-1, 0, -0.1]));
    assert.ok(hit);
    const z0 = hand.state[hit.body * 13 + 2];
    const target = [0, 0, z0 + 3];
    hand.grab(hit.body, hit.local, target);
    assert.equal(hand.grabbed, hit.body);
    for (let step = 0; step < 60; step++) b.step();
    await hand.refresh();
    assert.ok(hand.state[hit.body * 13 + 2] > z0 + 1.5, `lifted to ${hand.state[hit.body * 13 + 2]} from ${z0}`);
    hand.release();
    // A ball shot along y, clear of the pyramid
    const n = b.bodyCount;
    assert.equal(hand.add(ball(0.5, 10, 0.5, [0, 30, 20], [0, -20, 0])), n);
    for (let step = 0; step < 30; step++) b.step();
    await hand.refresh();
    const s = hand.state;
    assert.equal(s.length, (n + 1) * 13);
    assert.ok(s.every(Number.isFinite));
    assert.ok(s[n * 13 + 1] < 30 - 5, `ball at y ${s[n * 13 + 1]}`);
    assert.equal(hand.pick([s[n * 13], s[n * 13 + 1], 40], [0, 0, -1])?.body, n);
  } finally {
    b.dispose();
  }
});

gpuTest('bodies added on the GPU backend keep their place among the spec\'s spawns', async (device) => {
  const spec = spec3D('playground/3d/starry-night-20k', { bodies: 300 });
  const [first, second] = spec.spawns!;
  const b = await avbdGpu3D.create(spec, { ...SETTINGS, headroom: 2 }, { device });
  try {
    const hand = new Interaction3D(b, spec);
    for (let step = 0; step <= first.step; step++) b.step();
    const at = hand.add(box([1, 1, 1], 1, 0.5, [500, 500, 1], [0, 0, 0]));
    assert.equal(at, first.first + first.count);
    for (let step = first.step + 1; step <= second.step; step++) b.step();
    await b.complete();
    assert.equal(b.bodyCount, second.first + second.count + 1);
    const s = await b.snapshot();
    // The added box where it was put, and the second spawn's first body (one place later than
    // its spec index) near where the spec put it
    assert.ok(Math.abs(s[at! * 13] - 500) < 1e-3 && Math.abs(s[at! * 13 + 1] - 500) < 1e-3);
    const k = second.first, where = spec.bodies[k].position;
    for (let a = 0; a < 2; a++) assert.ok(Math.abs(s[(k + 1) * 13 + a] - where[a]) < 0.05, `spawned body axis ${a}`);
  } finally {
    b.dispose();
  }
});
