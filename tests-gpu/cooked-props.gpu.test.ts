// The cooked props page's scene (examples/cooked-props-scene.ts) through the public World API and three-avbd/cook,
// headless on Dawn: nine code-made models, each cooked once into a box, a sphere, a capsule or a convex hull, poured
// into a walled yard. The page itself has not been seen in a browser.
//
// Bounds, written before the first run (2026-12-06, STE-3770):
//  1. None lost. At the page's start (2,000 props, 10 s) and at its largest (10,000, 3 s), at every level, no prop has
//     a non-finite pose, is outside the walls, or has its centre under the floor's top, at any read (every 60 steps).
//  2. It comes to rest. At the start count after 10 s, the props still faster than 0.5 m/s are at most 2% of the pour
//     as boxes and as hulls, and at most 10% as spheres and as capsules (nothing here resists rolling, so round
//     colliders are given more room; a miss is reported, not tuned away).
//  3. One cooked shape serves every body of its model: with every model a hull, the bodies hold 9 distinct hull
//     objects, whatever the count.
//  4. Every step that overflowed contact storage was held, and pour again puts every prop back at rest.
//  5. A body pool takes a cooked hull as its template (three-avbd/pool): 64 pooled rocks settle on the floor, none lost.
// Step times are printed (M4 Max, wall clock, a GPU shared with other work), not bounded.
//
// The loop waits for the GPU only every AWAIT steps (as tests-gpu/compounds-page.gpu.test.ts), so the World's own
// counter readback lands and contact storage grows.

import assert from 'node:assert/strict';
import { buildModels, buildProps, cookModels, COUNTS, LEVELS, MODEL_NAMES, pileLayout, uniformLevels, worldOptions, YARD } from '../examples/cooked-props-scene.ts';
import { bodyPose, cookCollider, poolTemplate, type CookLevel } from '../src/lib/cook.ts';
import { World } from '../src/lib/index.ts';
import { BodyPool } from '../src/lib/pool.ts';
import { gpuTest } from './device.ts';

const AWAIT = 10; // steps submitted between waits for the GPU
const READ = 60; // steps between reads for lost props
const TIMED = 120; // the last steps, timed
const MOVING = 0.5; // m/s
const AT_REST: Record<CookLevel, number> = { box: 0.02, hull: 0.02, sphere: 0.1, capsule: 0.1 };

const models = buildModels();

async function run(device: GPUDevice, level: CookLevel, count: number, steps: number) {
  const cooked = cookModels(models, uniformLevels(level), { samples: 16 });
  const world = await World.create({ device, ...worldOptions(pileLayout(count)) });
  try {
    const scene = buildProps(world, count, cooked);
    scene.fill();
    assert.equal(scene.pile.length, count);
    const lost = new Set<number>();
    const check = () => {
      for (const b of scene.pile) {
        const p = b.position;
        if (!p.every(Number.isFinite) || !b.rotation.every(Number.isFinite) || Math.abs(p[0]) > scene.half || Math.abs(p[2]) > scene.half || p[1] < 0) lost.add(b.index);
      }
    };
    let timed = 0;
    for (let step = 1; step <= steps; step++) {
      if (step === steps - TIMED + 1) {
        await device.queue.onSubmittedWorkDone();
        timed = -performance.now();
      }
      world.step();
      if (step % AWAIT === 0) await device.queue.onSubmittedWorkDone();
      if (step % READ === 0) {
        await world.read();
        check();
      }
    }
    await device.queue.onSubmittedWorkDone();
    timed += performance.now();
    await world.read();
    check();
    assert.equal(world.error, null);
    let moving = 0, fastest = 0, highest = 0;
    for (const b of scene.pile) {
      const v = Math.hypot(...b.velocity);
      if (v > MOVING) moving++;
      fastest = Math.max(fastest, v);
      highest = Math.max(highest, b.position[1]);
    }
    const hulls = new Set(scene.pile.map((b) => b.hull).filter(Boolean)).size;
    const { heldSteps, overflowSteps } = await world.readContactStorage();
    const counters = await world.solver.readCounters();
    scene.restack();
    await world.read();
    const restacked = scene.pile.filter((b) => Math.hypot(...b.velocity) === 0 && b.position[1] > YARD.drop - 1e-3).length;
    return { lost: lost.size, moving, fastest, highest, ms: timed / TIMED, hulls, heldSteps, overflowSteps, counters, restacked };
  } finally {
    world.destroy();
  }
}

for (const level of LEVELS) {
  gpuTest(`cooked props as ${level === 'box' ? 'boxes' : `${level}s`}: ${COUNTS.start.toLocaleString('en-US')} (the page's start) poured for 10 s and ${COUNTS.max.toLocaleString('en-US')} (its largest) for 3 s, none lost, at rest by the bound, and pour again restacks them`, async (device) => {
    for (const [count, steps] of [[COUNTS.start, 600], [COUNTS.max, 180]] as const) {
      const s = await run(device, level, count, steps);
      const c = s.counters;
      console.log(`cooked props ${level} ${count} for ${steps / 60} s: lost ${s.lost}, ${s.moving} faster than ${MOVING} m/s at the end (${(100 * s.moving / count).toFixed(2)}%, fastest ${s.fastest.toFixed(2)} m/s), highest centre ${s.highest.toFixed(2)} m, ${s.ms.toFixed(2)} ms a step over the last ${TIMED} (with a wait for the GPU every ${AWAIT}); distinct hull shapes ${s.hulls}; manifolds ${c.manifolds}, contacts ${c.contacts}, overflow ${c.overflow}; overflowing steps ${s.overflowSteps} (held ${s.heldSteps}); restacked ${s.restacked} of ${count}`);
      assert.equal(s.lost, 0, `${level} ${count}: lost ${s.lost}`);
      if (count === COUNTS.start) assert.ok(s.moving <= AT_REST[level] * count, `${level} ${count}: ${s.moving} still moving after ${steps / 60} s (bound ${AT_REST[level] * count})`);
      assert.equal(s.hulls, level === 'hull' ? MODEL_NAMES.length : 0, `${level} ${count}: one hull shape a model`);
      assert.ok(s.heldSteps !== null && s.heldSteps === s.overflowSteps, `${level} ${count}: every overflowing step held`);
      assert.equal(s.restacked, count, `${level} ${count}: restacked`);
    }
  });
}

gpuTest('cooked props: a body pool takes a cooked hull as its template, and 64 pooled rocks land on a floor with the mesh\'s mass', async (device) => {
  const rock = cookCollider(models[0], { level: 'hull', samples: 16 });
  const world = await World.create({ device, maxBodies: 80, dt: 1 / 60, storage: { growth: 'fixed', pairs: 4096, contacts: 8192, manifolds: 4096, joints: 256, hullVec4s: 4096 } });
  try {
    const floor = world.addBox({ size: [40, 1, 40], position: [0, -0.5, 0], fixed: true, friction: 0.6 });
    assert.ok(floor);
    const made = await BodyPool.create(world, { capacity: 64, template: poolTemplate(rock, { density: 500, friction: 0.6 }) });
    assert.ok(made.ok, made.ok ? '' : made.reason);
    if (!made.ok) return;
    const bodies = [];
    for (let k = 0; k < 64; k++) {
      // The mesh's frame placed on an 8 × 8 grid; the body spawns where its collider's centre then is
      const got = made.pool.tryAcquire(bodyPose(rock, { position: [(k % 8 - 3.5) * 2.2, 1.2, (Math.floor(k / 8) - 3.5) * 2.2], rotation: [0.2 * (k % 3), 0.1, 0.3 * (k % 2), 1] }));
      assert.ok(got.ok, got.ok ? '' : got.reason);
      if (got.ok) bodies.push(got.body);
    }
    assert.equal(new Set(bodies.map((b) => b.massProperties!.mass)).size, 1);
    assert.ok(Math.abs(bodies[0].massProperties!.mass / (500 * rock.mass!.volume) - 1) < 1e-12);
    for (let step = 1; step <= 300; step++) {
      world.step();
      if (step % AWAIT === 0) await device.queue.onSubmittedWorkDone();
    }
    await world.read();
    assert.equal(world.error, null);
    let moving = 0;
    for (const b of bodies) {
      assert.ok(b.position.every(Number.isFinite) && b.position[1] > 0 && b.position[1] < 1, `pooled rock ${b.index} at y ${b.position[1]}`);
      if (Math.hypot(...b.velocity) > MOVING) moving++;
    }
    console.log(`cooked props pool: 64 pooled hull rocks after 5 s, ${moving} faster than ${MOVING} m/s`);
    assert.equal(moving, 0);
    made.pool.dispose();
  } finally {
    world.destroy();
  }
});
