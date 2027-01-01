// The cloth pile's scene (examples/cloth-pile-scene.ts) through the public World API, headless on Dawn (STE-3653
// D3-11, docs/CLOTH_DESIGN.md §7 row 4). This runs the page's World setup (worldOptions, buildClothPile) without
// a renderer. For the browser reset and replay checks, see docs/FINDINGS.md, "The same landing twice".
//
// Bounds, from §7 row 4, stated before scripts/cloth-pile.ts first ran (it measures 4 to 64 sheets;
// docs/measurements/cloth-pile-2026-12-04.json): the page's start (8 sheets) at the page's settings (dt 1/120, 10
// iterations), 10 s: no two particles that selfCollision does not exclude closer than a particle radius over the
// reads from 8 to 10 s; every particle finite at every read; no contact overflow; over the box's top, the median
// column's top layer within 0.8 to 1.2 of its stacked height (pileOverBox). The script read 22.1 mm (r 16.1 mm) and
// 0.93 at 8 sheets.
//
// Since STE-3737 (2026-12-04), stated before these first ran:
// - the page's 60 Hz rate (20 iterations, particleCcd 'particles') at 8 sheets, 10 s: the same four bounds, and no
//   sweep cut short (particleCcd's count). scripts/cloth-pile.ts held them at 32 and 64 sheets at that rate
//   (docs/FINDINGS.md, "The particle-pair scope"); 8 sheets there was not measured. First run: all held (19.2 mm,
//   r 16.1 mm; height median 1.10; overflow 0; 0 cut short), but in 47 s, over the 30 s a GPU test may take. It runs
//   at 4 sheets here, with the same bounds, stated before that first ran.
// - the page's self-collision toggle (setPileSelfCollision, the public World.setSelfCollision): 4 sheets at 120 Hz
//   turned off at 0.25 s (before the first lands) pass through each other: within 2 s some pair the option would keep
//   apart is closer than r − margin − 1 mm; turned on again, every sheet reads self-colliding and 1 s more stays
//   finite with no contact overflow. First run (STE-3737): missed, read as every step after turning it on again
//   overflowing manifold storage and held. The cause (STE-3749, docs/FINDINGS.md "Re-enabling self-collision"): the
//   test stepped that second in one synchronous loop, so no counters readback landed and adaptive storage, which
//   grows only from a landed readback, held all 120 steps (manifold demand about 12,259 against 4,352). The 17,408
//   it read was the capacity after the final readback grew it, and World.contactStorage's overflowSteps counts since
//   creation (not per readback), so a scratch run misread one burst as every step. No library bug.
//   Since STE-3749 the test steps that second as the page does, two steps a frame with the GPU work awaited after
//   each frame (so readbacks land between frames), and holds the stated bound. Stated before that first ran: the
//   last step overflows nothing, every particle finite, and at most 30 steps (a quarter second; the World reads its
//   counters every 10 steps) held after turning it on again.
//
// Since STE-3751 (2026-12-04): the 60 Hz test read a height median of 1.24 in one of the lead's gates (1.09 to 1.12 in
// the others) on unchanged code. Until STE-3752 that run did not repeat: particleCcd's cap kept the first 8 padded pairs a probe
// walked over, and the order of particles within a grid cell depends on thread timing, so two runs kept different pairs
// from step 14 on (docs/FINDINGS.md, "The 60 Hz cloth pile does not repeat"). The page's adaptive storage also held
// 105 steps there while it grew, and each held step re-rolls the run. That test now starts with storage sized for
// the pile (STORAGE_60), so it holds no step and drops about 1,660 padded pairs, all in the first second, where it
// dropped about 10,000. Over 60 runs sized, the height median read 1.039 to 1.139 (mean 1.072) and the closest pair
// at least 19.9 mm. The four bounds are unchanged. Stated before this version first ran: no step held. The
// 120 Hz and toggle tests repeat bit for bit run to run (no particleCcd) and are unchanged.

import assert from 'node:assert/strict';
import { Box3, Triangle, Vector3 } from 'three/webgpu';
import { BOX, buildClothPile, closestPair, MARGIN, pileOverBox, REPLAY, setPileSelfCollision, SPHERE, START, worldOptions } from '../examples/cloth-pile-scene.ts';
import { World } from '../src/lib/index.ts';
import { gpuTest } from './device.ts';

gpuTest('cloth pile: the page\'s 8 sheets settle on the sphere and box with no pair closer than a radius, stacked to height', async (device) => {
  const world = await World.create({ device, ...worldOptions(START) });
  try {
    const pile = buildClothPile(world, START);
    const r = pile.radius;
    let settled = Infinity;
    let finite = true;
    for (let s = 1; s <= 10; s++) {
      for (let k = Math.round(1 / world.dt); k > 0; k--) world.step();
      await world.read();
      const c = closestPair(pile.sheets, 2 * r, r);
      finite &&= c.finite;
      if (s >= 8) settled = Math.min(settled, c.min);
    }
    const counters = await world.solver.readCounters();
    if (world.error) throw world.error;
    const ratios = pileOverBox(pile).ratios.sort((a, b) => a - b);
    const median = ratios[ratios.length >> 1];
    console.log(`cloth pile ${START} sheets: closest pair 8–10 s ${(1e3 * settled).toFixed(1)} mm (r ${(1e3 * r).toFixed(1)}), ${ratios.length} columns, height median ${median.toFixed(2)}, ${counters.contacts} contacts`);
    assert.ok(finite, 'every particle finite');
    assert.equal(counters.overflow, 0, 'no contact overflow');
    assert.ok(settled >= r, `closest pair ${settled} ≥ r ${r}`);
    assert.ok(ratios.length > 0 && median >= 0.8 && median <= 1.2, `height median ${median}`);
  } finally {
    world.destroy();
  }
});

const AT_60 = 4;
/**
 * Starting storage for the 60 Hz test (STE-3751): the page's adaptive storage grew from 4,352 to about 10,600 manifolds
 * there and held 105 steps meanwhile; at this size no step was held in 60 runs.
 */
const STORAGE_60 = REPLAY.options.storage;

// A particle-centre check misses triangles straddling a sharp edge. Test the
// actual triangles in every frame of the first second, including the first fold.
gpuTest('cloth pile replay: no triangle cuts the sphere or the box during landing', async device => {
  const world = await World.create({ device, ...worldOptions(REPLAY.count, REPLAY.rate), ...REPLAY.options });
  const pile = buildClothPile(world, REPLAY.count, REPLAY.thickness);
  try {
    const box = new Box3().setFromCenterAndSize(new Vector3(...BOX.position), new Vector3().setScalar(BOX.size));
    const centre = new Vector3(...SPHERE.position);
    const tri = new Triangle(), closest = new Vector3();
    let sphereGap = Infinity, boxGap = Infinity;
    for (let step = 1; step <= 60; step++) {
      world.step();
      await world.read();
      for (const sheet of pile.sheets) {
        const p = sheet.set.positions, indices = sheet.topology.triangles;
        for (let k = 0; k < indices.length; k += 3) {
          tri.a.fromArray(p, 3 * indices[k]);
          tri.b.fromArray(p, 3 * indices[k + 1]);
          tri.c.fromArray(p, 3 * indices[k + 2]);
          if (box.intersectsTriangle(tri)) assert.fail(`box intersection at step ${step}, triangle ${k / 3}`);
          sphereGap = Math.min(sphereGap, tri.closestPointToPoint(centre, closest).distanceTo(centre) - SPHERE.radius);
          boxGap = Math.min(boxGap, box.distanceToPoint(tri.a), box.distanceToPoint(tri.b), box.distanceToPoint(tri.c));
        }
      }
    }
    if (world.error) throw world.error;
    assert.equal((await world.readContactStorage()).overflowSteps, 0);
    assert.ok(sphereGap > 0 && sphereGap < pile.radius, `sphere gap ${sphereGap}`);
    assert.ok(boxGap > 0 && boxGap < pile.radius, `box gap ${boxGap}`);
    // A batch with no yields must match the per-step reads above, including the first fold.
    const landed = await world.solver.readParticles();
    const again = await World.create({ device, ...worldOptions(REPLAY.count, REPLAY.rate), ...REPLAY.options });
    const second = buildClothPile(again, REPLAY.count, REPLAY.thickness);
    try {
      for (let step = 0; step < 60; step++) again.step();
      const batch = await again.solver.readParticles();
      assert.equal((await again.readContactStorage()).overflowSteps, 0);
      if (again.error) throw again.error;
      assertSameParticles(landed, batch, 60);
    } finally {
      second.geometry.dispose();
      again.destroy();
    }
  } finally {
    pile.geometry.dispose();
    world.destroy();
  }
});

function assertSameParticles(a: Float32Array, b: Float32Array, step: number) {
  const x = new Uint32Array(a.buffer, a.byteOffset, a.length);
  const y = new Uint32Array(b.buffer, b.byteOffset, b.length);
  assert.equal(x.length, y.length);
  assert.equal(x.findIndex((word, k) => word !== y[k]), -1, `first differing word at step ${step}`);
}

// The default throughput policy can race on clashing colours even before the cap
// binds. Keep its physical bounds below, and check replay with ordered solves.
gpuTest('cloth pile at 60 Hz: capped particleCcd replays bit for bit with ordered colour clashes', async (device) => {
  async function drop(late: boolean) {
    const world = await World.create({ device, ...worldOptions(AT_60, 'hz60'), storage: STORAGE_60, clashFallback: 'serial' });
    const pile = buildClothPile(world, AT_60);
    try {
      const samples: Float32Array[] = [];
      const emptyCap = world.solver.colorCap;
      let countersAtImpact: Awaited<ReturnType<typeof world.solver.readCounters>> | undefined;
      for (let step = 1; step <= 600; step++) {
        world.step();
        // Force the original eight-colour budget after the sheets have been
        // uploaded so this stress case still exercises the serial fallback.
        if (step === 1) world.solver.colorCap = emptyCap;
        // Deliver the same counter sample on opposite sides of step 21.
        // A late reply used to change the colouring on exactly this step.
        if (step === 20) {
          countersAtImpact = await world.solver.readCounters();
          assert.ok(countersAtImpact.clashes > 0, 'exercise ordered clashes');
        }
        if (countersAtImpact && step === (late ? 21 : 20)) world.solver.adaptColors(countersAtImpact);
        if (step === 21 || step % 60 === 0) {
          samples.push(await world.solver.readParticles());
        }
      }
      if (world.error) throw world.error;
      const counters = await world.solver.readCounters();
      assert.equal((await world.readContactStorage()).overflowSteps, 0);
      assert.ok(counters.particleCcdCapped! > 0, 'exercise the eight-pair cap');
      return { samples, capped: counters.particleCcdCapped };
    } finally {
      pile.geometry.dispose();
      world.destroy();
    }
  }
  const a = await drop(false), b = await drop(true);
  assert.equal(a.capped, b.capped);
  for (const [i, state] of a.samples.entries()) {
    assertSameParticles(state, b.samples[i], i ? 60 * i : 21);
  }
});

gpuTest('cloth pile at the page\'s 60 Hz rate (particleCcd \'particles\'): 4 sheets settle with no pair closer than a radius, stacked to height', async (device) => {
  const world = await World.create({ device, ...worldOptions(AT_60, 'hz60'), storage: STORAGE_60 });
  try {
    const pile = buildClothPile(world, AT_60);
    const r = pile.radius;
    let settled = Infinity;
    let finite = true;
    for (let s = 1; s <= 10; s++) {
      for (let k = Math.round(1 / world.dt); k > 0; k--) world.step();
      await world.read();
      const c = closestPair(pile.sheets, 2 * r, r);
      finite &&= c.finite;
      if (s >= 8) settled = Math.min(settled, c.min);
    }
    const counters = await world.solver.readCounters();
    const held = (await world.readContactStorage()).heldSteps;
    if (world.error) throw world.error;
    const ratios = pileOverBox(pile).ratios.sort((a, b) => a - b);
    const median = ratios[ratios.length >> 1];
    console.log(`cloth pile ${AT_60} sheets at 60 Hz, particleCcd 'particles': closest pair 8–10 s ${(1e3 * settled).toFixed(1)} mm (r ${(1e3 * r).toFixed(1)}), ${ratios.length} columns, height median ${median.toFixed(3)}, sweeps cut short ${counters.particleCcdReachCapped}, pairs capped ${counters.particleCcdCapped}, steps held ${held}`);
    assert.ok(finite, 'every particle finite');
    assert.equal(counters.overflow, 0, 'no contact overflow');
    assert.equal(held, 0, 'no step held (STORAGE_60)');
    assert.equal(counters.particleCcdReachCapped, 0, 'no sweep cut short');
    assert.ok(settled >= r, `closest pair ${settled} ≥ r ${r}`);
    assert.ok(ratios.length > 0 && median >= 0.8 && median <= 1.2, `height median ${median}`);
  } finally {
    world.destroy();
  }
});

gpuTest('cloth pile: the page\'s self-collision toggle (public World.setSelfCollision) lets sheets pass through, and turns back on', async (device) => {
  const world = await World.create({ device, ...worldOptions(4) });
  try {
    const pile = buildClothPile(world, 4);
    const r = pile.radius;
    const perSecond = Math.round(1 / world.dt);
    for (let k = perSecond / 4; k > 0; k--) world.step();
    assert.equal(setPileSelfCollision(world, pile, false), false);
    assert.ok(pile.sheets.every((sheet) => !world.isSelfColliding(sheet.set)));
    let closest = Infinity;
    for (let s = 1; s <= 8; s++) {
      for (let k = perSecond / 4; k > 0; k--) world.step();
      await world.read();
      closest = Math.min(closest, closestPair(pile.sheets, 2 * r, r).min);
    }
    assert.ok(closest < r - MARGIN - 1e-3, `off: closest pair ${closest} < r − margin − 1 mm`);
    const heldBefore = (await world.readContactStorage()).heldSteps!;
    assert.equal(setPileSelfCollision(world, pile, true), true);
    // As the page steps (world.update in its frame loop): two steps a frame, and the frame's GPU work done before the
    // next, so the World's counters readback (every 10 steps) lands and adaptive storage grows to the new demand
    for (let frame = perSecond / 2; frame > 0; frame--) {
      world.step();
      world.step();
      await device.queue.onSubmittedWorkDone();
    }
    await world.read();
    const counters = await world.solver.readCounters();
    const storage = await world.readContactStorage();
    if (world.error) throw world.error;
    const after = closestPair(pile.sheets, 2 * r, r);
    const held = storage.heldSteps! - heldBefore;
    console.log(`cloth pile toggle: off from 0.25 s, closest pair ${(1e3 * closest).toFixed(1)} mm (r ${(1e3 * r).toFixed(1)}); on again for 1 s: closest ${(1e3 * after.min).toFixed(1)} mm, ${held} steps held then, last step's overflow bits ${counters.overflow}, manifolds ${storage.demand?.manifolds} of ${storage.capacity.manifolds}`);
    assert.ok(after.finite, 'finite after turning it on again');
    assert.equal(counters.overflow, 0, 'no contact overflow');
    assert.ok(held <= 30, `${held} steps held after turning it on again`);
  } finally {
    world.destroy();
  }
});
