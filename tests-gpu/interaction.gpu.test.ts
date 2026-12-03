import assert from 'node:assert/strict';
import { gpuTest } from './device.ts';
import { B_POS, B_ROT, BODY_FLOATS } from '../src/avbd3d/gpu/layout.ts';
import { createGpuSim3D, type GpuSim3D } from '../src/avbd3d/gpu/sim.ts';
import { Solver } from '../src/avbd3d/ref/solver.ts';
import { sphere } from '../src/avbd3d/shapes.ts';
import { CANNONBALL } from '../src/avbd3d/sim.ts';
import { avbdGpu3D } from '../src/harness/backend.ts';
import { BackendInteraction3D } from '../src/harness/interaction.ts';
import { sceneDef } from '../src/harness/scenes.ts';
import { ball, box, Interaction3D, type PickHit3D } from '../src/interaction/interaction3d.ts';
import type { SceneSpec3D } from '../src/scene/spec.ts';

const SETTINGS = { dt: 1 / 60, iterations: 10 };
const spec3D = (id: string, options?: Record<string, number>): SceneSpec3D => {
  const spec = sceneDef(id).spec(options);
  if (spec.dimension !== '3d') throw new Error('expected a 3D scene');
  return spec;
};
const unit = (d: number[]) => d.map((x) => x / Math.hypot(...d));

/** The playground GPU sim's own pick before it used the helper (GpuSim3D.pick, removed 2026-12-03), kept as the oracle. */
function formerPick(sim: GpuSim3D, origin: ArrayLike<number>, dir: ArrayLike<number>): PickHit3D | null {
  const rotate = (q: ArrayLike<number>, v: ArrayLike<number>): number[] => {
    const [x, y, z, w] = [q[0], q[1], q[2], q[3]];
    const tx = 2 * (y * v[2] - z * v[1]), ty = 2 * (z * v[0] - x * v[2]), tz = 2 * (x * v[1] - y * v[0]);
    return [v[0] + w * tx + (y * tz - z * ty), v[1] + w * ty + (z * tx - x * tz), v[2] + w * tz + (x * ty - y * tx)];
  };
  let best: PickHit3D | null = null;
  const b = sim.poses();
  for (let i = Math.min(sim.bodyCount, b.length / BODY_FLOATS) - 1; i >= 0; i--) {
    const info = sim.solver.bodies[i];
    if (!info.dynamic) continue;
    const p = b.subarray(i * BODY_FLOATS + B_POS, i * BODY_FLOATS + B_POS + 3), q = b.subarray(i * BODY_FLOATS + B_ROT, i * BODY_FLOATS + B_ROT + 4);
    const inv = [-q[0], -q[1], -q[2], q[3]];
    const o = rotate(inv, [origin[0] - p[0], origin[1] - p[1], origin[2] - p[2]]);
    const d = rotate(inv, dir);
    let tEnter = 0;
    let tExit = Infinity;
    for (let k = 0; k < 3 && tEnter <= tExit; k++) {
      const half = info.size[k] * 0.5;
      if (Math.abs(d[k]) < 1e-6) {
        if (Math.abs(o[k]) > half) tEnter = Infinity;
        continue;
      }
      const t0 = (-half - o[k]) / d[k], t1 = (half - o[k]) / d[k];
      tEnter = Math.max(tEnter, Math.min(t0, t1));
      tExit = Math.min(tExit, Math.max(t0, t1));
    }
    if (tEnter > tExit) continue;
    if (!best || tEnter < best.t) best = { body: i, local: [o[0] + d[0] * tEnter, o[1] + d[1] * tEnter, o[2] + d[2] * tEnter], t: tEnter };
  }
  return best;
}

/** Same body, same point and distance to round-off (the oracle rotates with other arithmetic). */
function samePick(got: PickHit3D | null, expected: PickHit3D | null, what: string): boolean {
  assert.equal(got === null, expected === null, what);
  if (!got || !expected) return false;
  assert.equal(got.body, expected.body, what);
  assert.ok(Math.abs(got.t - expected.t) < 1e-9, `${what}: t ${got.t} vs ${expected.t}`);
  for (let k = 0; k < 3; k++) assert.ok(Math.abs(got.local[k] - expected.local[k]) < 1e-9, what);
  return true;
}

gpuTest('the playground\'s GPU sim picks through the helper as it picked before, and as the helper over the GPU backend', async (device) => {
  for (const name of ['Pyramid', 'Wall Smash (2k)']) {
    const sim = createGpuSim3D(device, name);
    try {
      const live = new Interaction3D(sim);
      let hits = 0;
      for (let step = 0; step < 3; step++) {
        for (let k = 0; k < 15; k++) sim.step();
        await sim.sync();
        for (let a = -10; a <= 10; a++) {
          for (let e = -4; e <= 4; e++) {
            // The pyramid stands in the x-z plane: look at it along -y
            const origin = [0, 30, 6], dir = unit([a * 0.03, -1, e * 0.04 - 0.05]);
            if (samePick(live.pick(origin, dir), formerPick(sim, origin, dir), `${name} step ${15 * (step + 1)} ray ${a}, ${e}`)) hits++;
          }
        }
      }
      assert.ok(hits > 60, `${name}: only ${hits} hits`);
    } finally {
      sim.destroy();
    }
  }
  // Before either steps, the backend's helper picks the same bodies (it counts in spec order)
  const sim = createGpuSim3D(device, 'Pyramid');
  const b = await avbdGpu3D.create(spec3D('playground/3d/pyramid'), SETTINGS, { device });
  try {
    await sim.sync();
    const live = new Interaction3D(sim);
    const hand = new BackendInteraction3D(b, spec3D('playground/3d/pyramid'));
    await hand.refresh();
    const slots = b.capabilities.bodySlots!;
    let hits = 0;
    for (let a = -10; a <= 10; a++) {
      for (let e = -4; e <= 4; e++) {
        const origin = [0, 30, 6], dir = unit([a * 0.03, -1, e * 0.04 - 0.05]);
        const got = hand.pick(origin, dir);
        if (got) got.body = slots[got.body];
        if (samePick(got, live.pick(origin, dir), `backend ray ${a}, ${e}`)) hits++;
      }
    }
    assert.ok(hits > 20, `only ${hits} hits`);
  } finally {
    sim.destroy();
    b.dispose();
  }
});

// The oracle is what the playground's GPU sim did itself before: a soft world joint appended,
// moved and disabled, and a sphere built in a scratch solver and added
gpuTest('dragging and shooting through the helper step the playground\'s GPU sim bit for bit as before', async (device) => {
  const sim = createGpuSim3D(device, 'Pyramid'), old = createGpuSim3D(device, 'Pyramid');
  try {
    for (let step = 0; step < 10; step++) { sim.step(); old.step(); }
    await sim.sync();
    const live = new Interaction3D(sim);
    const hit = live.pick([0, 30, 6], unit([0.05, -1, -0.05]));
    assert.ok(hit);
    const target = [0, 20, 8];
    live.grab(hit.body, hit.local, target);
    const slot = old.solver.appendJoint(-1, hit.body, target, hit.local, 5000, 0);
    for (let step = 0; step < 40; step++) {
      target[2] += 0.05;
      live.move(target);
      old.solver.setWorldAnchor(slot, target);
      sim.step();
      old.step();
    }
    live.release();
    old.solver.disableConstraint(slot);
    assert.equal(live.grabbed, -1);
    const [radius, mass] = [0.7, 43];
    const at = live.add(ball(radius, mass, 0.5, [20, 0, 3], [-45, 0, 0]));
    assert.ok(at !== null);
    sim.setVisual(at, CANNONBALL);
    const scratch = new Solver();
    assert.equal(old.solver.addBody(sphere(scratch, radius, mass / ((4 / 3) * Math.PI * radius ** 3), 0.5, [20, 0, 3], [-45, 0, 0])), at);
    assert.ok(sim.isSphere(at) && sim.visual(at) === CANNONBALL);
    for (let step = 0; step < 40; step++) { sim.step(); old.step(); }
    assert.deepEqual(await sim.solver.readBodies(), await old.solver.readBodies());
  } finally {
    sim.destroy();
    old.destroy();
  }
});

gpuTest('the helper drags a body and shoots a ball on the GPU backend', async (device) => {
  const spec = spec3D('playground/3d/pyramid');
  const full = await avbdGpu3D.create(spec, SETTINGS, { device });
  // Without headroom there is no room for a ball
  assert.equal(new BackendInteraction3D(full, spec).add(ball(0.5, 10, 0.5, [20, 0, 3], [-30, 0, 0])), null);
  full.dispose();
  const b = await avbdGpu3D.create(spec, { ...SETTINGS, headroom: 4 }, { device });
  try {
    const hand = new BackendInteraction3D(b, spec);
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
    const hand = new BackendInteraction3D(b, spec);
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
