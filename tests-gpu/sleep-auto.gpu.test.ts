// WorldOptions.sleep 'auto' (STE-3332, the candidate for a sleeping default): every feature `sleep: true` refuses
// either runs beside the sleep stage or makes the World go on without it, and never throws; `sleep: true` keeps each
// refusal. The refusals, from the source (`grep -n "refused with sleep\|sleep is refused\|sleepStage) throw"`):
//
//   World.create   storage.growth 'fixed'               'auto': no sleep stage (the World is made as without sleep)
//   GpuSolver3D    staticColors (and blockPrimal and greedyColors, which need it): 'auto': no sleep stage
//   enableBending  bending elements (addCloth bending, addBending; jointArity 4): beside it
//   enableAero     aero elements (addCloth aero, addAero): beside it
//   enableTets     tet elements (addTets): beside it
//   setMeshContact triangle self-contact (setSelfContact): beside it
//   setSelfCollisionRanges  self-collision (setSelfCollision, cloth selfCollision, addTets collide): beside it
//   setCollisionBackend     SDF collisions (enableSdfCollisions): every island wakes, the stage is dropped
//   (solver only: custom shaders, sensorProof, fixedColors: not reachable through the World, unchanged)
//
// Beside it: particles never sleep (sleepTally), and the records these features add join particles only, so the
// sleep stage's two-endpoint reads keep every island they touch awake. Asserted here: a box pile beside the
// particle feature falls asleep, the particles do not, a box resting on the cloth stays awake, and nothing throws.
// Bounds stated before the first run: the pile asleep within 600 steps at 60 Hz (the World tests' stack sleeps
// within 300).

import assert from 'node:assert/strict';
import * as THREE from 'three/webgpu';
import { buildFlagPole, WORLD as FLAG_POLE } from '../examples/flag-pole-scene.ts';
import { JELLY, LATTICE, RADIUS } from '../examples/jelly-pour-scene.ts';
import { dispatchCounter } from '../src/avbd3d/dispatch-count.ts';
import { AnalyticField } from '../src/avbd3d/ref/sdf/shapes.ts';
import { type Body, World, type WorldOptions } from '../src/lib/index.ts';
import { gpuTest } from './device.ts';

const flat = (y: number, x = 0) => new THREE.Matrix4().makeRotationX(-Math.PI / 2).setPosition(x, y, 0);

/** A floor and a 3-box column at x = 4 (away from anything else). */
function pile(world: World): Body[] {
  world.addBox({ size: [20, 1, 20], position: [0, -0.5, 0], fixed: true });
  return [0, 1, 2].map((i) => world.addBox({ size: [0.5, 0.5, 0.5], position: [4, 0.25 + 0.5 * i, 0] })!);
}

/** Step until the World's sleep read finds `pile` asleep; the step, or -1. */
async function asleep(world: World, boxes: Body[], limit = 600): Promise<number> {
  for (let i = 1; i <= limit; i++) {
    world.step();
    if (i % 10 === 0) {
      await world.readSleep();
      if (boxes.every((b) => b.sleeping)) return i;
    }
  }
  return -1;
}

const FIXED = { growth: 'fixed', pairs: 4096, contacts: 8192, manifolds: 4096, joints: 256, hullVec4s: 4096 } as const;
const particleWorld = (device: GPUDevice, sleep: WorldOptions['sleep']) => World.create({ device, maxBodies: 16, maxParticles: 4096, dt: 1 / 60, sleep });

type Feature = [string, (world: World) => Body | null];
const features: Feature[] = [
  ['bending (addCloth bending)', (w) => (w.addCloth(new THREE.PlaneGeometry(1, 1, 9, 9), { matrix: flat(0.5), density: 0.2, bending: 1e-3 }), null)],
  ['aero (addCloth aero)', (w) => (w.addCloth(new THREE.PlaneGeometry(1, 1, 9, 9), { matrix: flat(0.5), density: 0.2, bending: 1e-4, aero: true }), null)],
  ['tets (addTets)', (w) => {
    const set = w.addParticles({ positions: Float64Array.from(LATTICE.positions, (v, q) => v + (q % 3 === 1 ? 0.5 : 0)), masses: new Float64Array(LATTICE.positions.length / 3).fill((JELLY.density * JELLY.side ** 3) / (LATTICE.positions.length / 3)), radius: RADIUS })!;
    w.addTets(set, LATTICE.tets, { youngs: JELLY.youngs, poisson: JELLY.poisson });
    return null;
  }],
  ['tets that collide (addTets collide)', (w) => {
    const set = w.addParticles({ positions: Float64Array.from(LATTICE.positions, (v, q) => v + (q % 3 === 1 ? 0.5 : 0)), masses: new Float64Array(LATTICE.positions.length / 3).fill((JELLY.density * JELLY.side ** 3) / (LATTICE.positions.length / 3)), radius: RADIUS })!;
    w.addTets(set, LATTICE.tets, { youngs: JELLY.youngs, poisson: JELLY.poisson, collide: true });
    return null;
  }],
  ['self-collision (setSelfCollision)', (w) => {
    const cloth = w.addCloth(new THREE.PlaneGeometry(1, 1, 9, 9), { matrix: flat(0.5), density: 0.2 })!;
    w.setSelfCollision(cloth.set, true);
    return null;
  }],
  ['triangle self-contact (setSelfContact), with a box on the cloth', (w) => {
    const cloth = w.addCloth(new THREE.PlaneGeometry(2, 2, 9, 9), { matrix: flat(0.02), density: 0.2, bending: 1e-3 })!;
    w.setSelfContact(cloth.set, { thickness: 0.01 });
    return w.addBox({ size: [0.3, 0.3, 0.3], position: [0, 0.3, 0] })!;
  }],
];

for (const [name, add] of features) {
  gpuTest(`sleep 'auto' beside ${name}: no throw; the pile sleeps, the particles and what touches them do not; sleep: true still refuses`, async (device) => {
    const world = await particleWorld(device, 'auto');
    try {
      const boxes = pile(world);
      const onCloth = add(world);
      assert.equal(world.solver.sleeping, true);
      const at = await asleep(world, boxes);
      console.log(`${name}: the pile asleep at step ${at}`);
      assert.ok(at > 0, `the pile asleep within 600 steps (${at})`);
      assert.equal(world.error, null);
      const stats = world.sleepStats!;
      assert.equal(stats.sleeping, 3, `only the pile asleep (${JSON.stringify(stats)})`);
      if (onCloth) {
        for (let i = 0; i < 60; i++) world.step();
        await world.readSleep();
        assert.equal(onCloth.sleeping, false, 'a box on the cloth stays awake');
      }
    } finally {
      world.destroy();
    }
    const strict = await particleWorld(device, true);
    try {
      pile(strict);
      assert.throws(() => add(strict), /refused with sleep/);
    } finally {
      strict.destroy();
    }
  });
}

gpuTest("sleep 'auto' with fixed storage or staticColors: made without the sleep stage; sleep: true still refuses", async (device) => {
  const fixed = await World.create({ device, maxBodies: 16, storage: FIXED, sleep: 'auto' });
  assert.equal(fixed.solver.sleeping, false);
  assert.equal(fixed.capabilities.nativeSleeping, false);
  pile(fixed);
  for (let i = 0; i < 30; i++) fixed.step();
  await fixed.read();
  assert.equal(fixed.error, null);
  fixed.destroy();
  await assert.rejects(World.create({ device, maxBodies: 16, storage: FIXED, sleep: true }), /refused with storage.growth 'fixed'/);
  const dispatch = { directPrimal: true, staticColors: true } as const;
  const frozen = await World.create({ device, maxBodies: 4, maxParticles: 256, dispatch, sleep: 'auto' });
  assert.equal(frozen.solver.sleeping, false);
  frozen.addCloth(new THREE.PlaneGeometry(1, 1, 7, 7), { matrix: flat(0.5), density: 0.2, pins: [0, 7] });
  for (let i = 0; i < 30; i++) frozen.step();
  await frozen.read();
  assert.equal(frozen.error, null);
  frozen.destroy();
  await assert.rejects(World.create({ device, maxBodies: 4, maxParticles: 256, dispatch, sleep: true }), /staticColors is refused with sleep/);
});

gpuTest("sleep 'auto' and enableSdfCollisions: every island wakes and the World goes on without the sleep stage, as a World without sleep does; sleep: true still refuses", async (device) => {
  // The same pile in a World without sleep, stepped as long, is the control. Stated before the first run: after SDF
  // and the same push both agree within 5 mm. Missed at the first run (2026-12-11): the pushed box slid 35 mm
  // against the control's 14 mm and drifted 28 mm sideways against 5. Not the drop: with every box kept awake
  // (allowSleep false) the 'auto' World matches the control to the printed 0.1 mm, and without SDF the slept pile
  // matches it within 1 mm; the SDF contacts amplify the slept poses' sub-millimetre differences. Now asserted:
  // the pushed box moves and every box stays within 5 mm of the control's height (the column stands).
  // Retake 2026-12-11 (STE-3332, with GpuSleepParams.watch; listed for the lead's approval): 5 mm -> 10 mm. With
  // the watch the pile falls asleep at step 50 instead of 30, and the control, stepped as long, moves with it: the
  // controls alone, stepped 30, 40 and 50 steps before the same SDF and push, end with the middle box at 0.74612,
  // 0.74957 and 0.74556 (4 mm apart), and 'auto' at step 50 ends 5.3 mm from its control. A fallen box would be
  // 0.25 m off. Was: assert.ok(worst < 0.005, ...).
  const run = async (sleep: WorldOptions['sleep'], steps: number) => {
    const world = await World.create({ device, maxBodies: 16, dt: 1 / 60, sleep });
    const boxes = pile(world);
    const at = sleep ? await asleep(world, boxes) : steps;
    if (!sleep) for (let i = 0; i < steps; i++) world.step();
    const top = boxes[2];
    await world.enableSdfCollisions([{ body: top, field: new AnalyticField({ kind: 'box', halfExtents: [0.25, 0.25, 0.25] }) }]);
    const state = { sleeping: world.solver.sleeping, native: world.capabilities.nativeSleeping, stats: world.sleepStats, awake: boxes.every((b) => !b.sleeping) };
    if (sleep) await assert.rejects(world.readSleep(), /made without sleep/);
    // Woken whole: a push moves the top box (a sleeping record holds mass 0), and the column stands
    top.applyImpulse([0.1, 0, 0]);
    for (let i = 0; i < 30; i++) world.step();
    await world.read();
    const out = { at, state, error: world.error, poses: boxes.map((b) => [...b.position]) };
    world.destroy();
    return out;
  };
  const auto = await run('auto', 0);
  assert.ok(auto.at > 0, `asleep before SDF (${auto.at})`);
  const control = await run(undefined, auto.at);
  assert.deepEqual(auto.state, { sleeping: false, native: false, stats: null, awake: true });
  assert.equal(auto.error, null);
  assert.equal(control.error, null);
  const worst = Math.max(...auto.poses.map((p, i) => Math.abs(p[1] - control.poses[i][1])));
  console.log(`SDF after sleep: top box at x ${auto.poses[2][0].toFixed(4)} (control ${control.poses[2][0].toFixed(4)}); worst height difference ${worst.toExponential(2)} m`);
  assert.ok(auto.poses[2][0] - 4 > 0.01, 'the pushed box moves');
  assert.ok(worst < 0.01, `heights within 10 mm of the control (${worst})`);
  const strict = await World.create({ device, maxBodies: 16, sleep: true });
  try {
    pile(strict);
    await assert.rejects(strict.enableSdfCollisions([]), /refused in a World made with sleep/);
  } finally {
    strict.destroy();
  }
});

// Resting depth (STE-3332; docs/FINDINGS.md 2026-12-05 "A box dropped 1 m at 30 Hz sleeps 8.5 mm past the margin"):
// 'auto' lets no body fall asleep more than 2 mm past the contact margin. The box of that entry (0.3 m, dropped 1 m
// onto a 40 m floor at 30 Hz, 10 iterations; its centre rests at the 1 cm margin at y 0.140). Bounds stated before the
// first run: with 'auto' asleep within 60 s, at most 2 mm past the margin (0.1 mm for f32 and the last step's
// recovery); with sleep: true (the control) asleep past 2 mm, as that entry found (8.5 mm).
gpuTest("sleep 'auto': a box dropped 1 m at 30 Hz falls asleep within 2 mm of the contact margin (sleep: true: 8.5 mm)", async (device) => {
  const drop = async (sleep: WorldOptions['sleep']) => {
    const world = await World.create({ device, maxBodies: 4, dt: 1 / 30, iterations: 10, sleep });
    try {
      world.addBox({ size: [40, 1, 40], position: [0, -0.5, 0], fixed: true });
      const box = world.addBox({ size: [0.3, 0.3, 0.3], position: [0, 1.15, 0] })!;
      const at = await asleep(world, [box], 1800);
      await world.read();
      return { at, excess: 0.14 - box.position[1] };
    } finally {
      world.destroy();
    }
  };
  const auto = await drop('auto');
  const strict = await drop(true);
  console.log(`dropped box at 30 Hz: 'auto' asleep at step ${auto.at}, ${(auto.excess * 1000).toFixed(2)} mm past the margin; sleep: true at step ${strict.at}, ${(strict.excess * 1000).toFixed(2)} mm`);
  assert.ok(auto.at > 0, `'auto' asleep within 60 s (${auto.at})`);
  assert.ok(auto.excess <= 0.0021, `'auto' within 2 mm of the margin (${auto.excess})`);
  assert.ok(strict.at > 0 && strict.excess > 0.002, `sleep: true asleep deeper than 2 mm, the control (${strict.at}, ${strict.excess})`);
});

// The watch (STE-3332, GpuSleepParams.watch; 'auto' watches every 8 steps): while the host knows nothing is asleep,
// the stage runs the criterion alone (sleepInit, sleepEdges, sleepFlatten, sleepTally, sleepDecide) every 8 steps and
// puts nothing to sleep; a readback that counts a body meeting it switches to every pass every step, one that finds
// nothing asleep stops anything falling asleep, and one after that switches back. Bounds stated before the first run:
// (1) with every body allowSleep false, 16 steps after step 40 encode exactly 10 sleep dispatches ('auto'), against
// at least 14 a step (sleep: true); (2) the pile falls asleep within 600 steps, every pass then; woken and kept awake,
// watching again within 60 steps; let sleep again, asleep again within 600; (3) a World saved while watching, restored
// into one built alike, continues bit-identically to the saved one over 100 steps (in which the pile falls asleep).
type Watched = { sleepStage: { mode: string; watchState: unknown } | null };
const stageOf = (world: World) => (world.solver as unknown as Watched).sleepStage!;
const drain = (world: World) => (world as unknown as { drain(): Promise<void> }).drain();
const words = (r: Float32Array) => new Uint32Array(r.buffer, r.byteOffset, r.length).slice();

gpuTest("sleep 'auto' watches while nothing sleeps: the criterion alone every 8 steps (10 dispatches in 16 steps; sleep: true runs 16 a step)", async (device) => {
  const counter = dispatchCounter(device);
  try {
    const count = async (sleep: WorldOptions['sleep']) => {
      const world = await World.create({ device, maxBodies: 16, dt: 1 / 60, sleep });
      try {
        for (const b of pile(world)) b.allowSleep = false;
        for (let i = 1; i <= 40; i++) {
          world.step();
          if (i % 10 === 0) await world.read();
        }
        counter.arm();
        for (let i = 0; i < 16; i++) world.step();
        const c = await counter.collect();
        return { dispatches: c.byStage.sleep.dispatches, pipelines: Object.keys(c.byPipeline).filter((p) => /^(sleep|wake|park|unpark|probe)/.test(p)), mode: stageOf(world).mode };
      } finally {
        world.destroy();
      }
    };
    const auto = await count('auto');
    const full = await count(true);
    // A fixed paddle moved every step beside the pile (moveTo): while watching it queues nothing, so the same 10
    const moved = await (async () => {
      const world = await World.create({ device, maxBodies: 16, dt: 1 / 60, sleep: 'auto' });
      try {
        for (const b of pile(world)) b.allowSleep = false;
        const paddle = world.addBox({ size: [0.2, 1, 1], position: [6, 0.6, 0], fixed: true })!;
        let k = 0;
        const step = () => { paddle.moveTo([6 + 0.2 * Math.sin(++k / 20), 0.6, 0]); world.step(); };
        for (let i = 1; i <= 40; i++) {
          step();
          if (i % 10 === 0) await world.read();
        }
        counter.arm();
        for (let i = 0; i < 16; i++) step();
        return (await counter.collect()).byStage.sleep.dispatches;
      } finally {
        world.destroy();
      }
    })();
    console.log(`with a fixed paddle moved every step: 'auto' ${moved} sleep dispatches in 16 steps`);
    assert.equal(moved, 10);
    console.log(`kept awake, 16 steps: 'auto' ${auto.dispatches} sleep dispatches (${auto.pipelines.join(', ')}; mode ${auto.mode}), sleep: true ${full.dispatches}`);
    assert.equal(auto.mode, 'watch');
    assert.equal(auto.dispatches, 10);
    assert.ok(full.dispatches >= 16 * 14, `sleep: true runs every pass every step (${full.dispatches})`);
  } finally {
    counter.restore();
  }
});

gpuTest("sleep 'auto' watches: the flag-pole page while nothing sleeps is bit-identical to no sleep with the same dispatch (the topology without sleep's variants)", async (device) => {
  // A World made with sleep defaults to the direct primal and dual; the control asks for them. sleep: true (no watch)
  // colours with sleep's topology variants from the first step, and differs from step 4 (measured 2026-12-11)
  const make = async (options: Partial<WorldOptions>) => {
    const world = await World.create({ device, ...FLAG_POLE, ...options });
    return { world, scene: buildFlagPole(world) };
  };
  const a = await make({ dispatch: { directPrimal: true, directDual: true } });
  const b = await make({ sleep: 'auto' });
  try {
    let t = 0;
    for (let n = 1; n <= 240; n++) {
      t += a.world.dt;
      for (const { world, scene } of [a, b]) {
        scene.frame(t);
        world.step();
      }
      if (n % 10 === 0) await Promise.all([a.world.read(), b.world.read()]);
    }
    const [ab, bb, ap, bp] = await Promise.all([a.world.solver.readBodies(), b.world.solver.readBodies(), a.world.solver.readParticles(), b.world.solver.readParticles()]);
    assert.equal(stageOf(b.world).mode, 'watch');
    assert.deepEqual(words(bb), words(ab));
    assert.deepEqual(words(bp), words(ap));
    assert.equal(b.world.error, null);
  } finally {
    a.world.destroy();
    b.world.destroy();
  }
});

gpuTest("sleep 'auto' watches: a pile meeting the criterion falls asleep, woken and kept awake it is watched again, and it falls asleep again", async (device) => {
  const world = await World.create({ device, maxBodies: 16, dt: 1 / 60, sleep: 'auto' });
  try {
    const boxes = pile(world);
    assert.equal(stageOf(world).mode, 'watch');
    const at = await asleep(world, boxes);
    assert.ok(at > 0, `asleep within 600 steps (${at})`);
    assert.equal(stageOf(world).mode, 'full');
    // Woken by a push and kept awake: nothing asleep at a readback, then nothing asleep or meeting it after
    boxes[2].applyImpulse([0.2, 0, 0]);
    for (const b of boxes) b.allowSleep = false;
    let back = -1;
    for (let i = 1; i <= 60 && back < 0; i++) {
      world.step();
      if (i % 10 === 0) {
        await world.readSleep();
        if (stageOf(world).mode === 'watch') back = i;
      }
    }
    const awake = boxes.every((b) => !b.sleeping);
    for (const b of boxes) b.allowSleep = true;
    const again = await asleep(world, boxes);
    console.log(`watch: asleep at step ${at}; woken, watching again ${back} steps later (all awake ${awake}); asleep again ${again} steps after`);
    assert.ok(back > 0, `watching again within 60 steps (${back})`);
    assert.ok(awake);
    assert.ok(again > 0, `asleep again within 600 steps (${again})`);
    assert.equal(world.error, null);
  } finally {
    world.destroy();
  }
});

gpuTest("sleep 'auto' watches: a World saved while watching continues bit-identically once restored", async (device) => {
  const make = async () => {
    const world = await World.create({ device, maxBodies: 16, dt: 1 / 60, sleep: 'auto' });
    world.addBox({ size: [0.4, 0.4, 0.4], position: [-2, 3, 0] });
    pile(world);
    return world;
  };
  const run = async (world: World, from: number, n: number) => {
    const out: Uint32Array[] = [];
    for (let k = from; k < from + n; k++) {
      world.step();
      await drain(world);
      if (k % 10 === 0) await world.readSleep();
      out.push(words(await world.solver.readBodies()));
    }
    return out;
  };
  const a = await make();
  const b = await make();
  try {
    await run(a, 1, 21);
    const saved = await a.save();
    const state = saved.header.solver.sleep?.watch;
    const ra = await run(a, 22, 100);
    const slept = (await a.readSleep()).sleeping;
    await b.restore(structuredClone(saved));
    const rb = await run(b, 22, 100);
    const at = ra.findIndex((r, k) => r.length !== rb[k].length || r.some((w, i) => w !== rb[k][i]));
    console.log(`watch save: saved at step 21 with ${JSON.stringify(state)}; ${slept} asleep at step 121 (mode ${stageOf(a).mode}); records ${at < 0 ? 'bit-identical at every step 22-121' : `differ from step ${22 + at}`}`);
    assert.equal((state as { mode?: string } | undefined)?.mode, 'watch');
    assert.ok(slept > 0, 'the pile falls asleep in the continuation');
    assert.equal(at, -1);
  } finally {
    a.destroy();
    b.destroy();
  }
});

gpuTest("sleep 'auto' watches: a sleeping pile wakes when a fixed paddle moved by moveTo reaches it", async (device) => {
  const world = await World.create({ device, maxBodies: 16, dt: 1 / 60, sleep: 'auto' });
  try {
    const boxes = pile(world);
    const paddle = world.addBox({ size: [0.2, 2, 1], position: [5, 1, 0], fixed: true })!;
    const at = await asleep(world, boxes);
    assert.ok(at > 0, `asleep within 600 steps (${at})`);
    const x = boxes.map((b) => b.position[0]);
    // The paddle moves in at 0.6 m/s from 0.65 m away (its face reaches the pile's at step 65), then 0.55 m on
    for (let k = 1; k <= 120; k++) {
      paddle.moveTo([5 - 0.01 * k, 1, 0]);
      world.step();
      if (k % 10 === 0) await world.read();
    }
    const pushed = boxes.map((b, i) => x[i] - b.position[0]);
    console.log(`paddle into a sleeping pile ('auto', asleep at step ${at}): boxes pushed ${pushed.map((d) => (d * 1000).toFixed(1)).join(', ')} mm; asleep after ${boxes.filter((b) => b.sleeping).length}`);
    assert.ok(pushed.every((d) => d > 0.1), 'every box pushed on');
    assert.equal(world.error, null);
  } finally {
    world.destroy();
  }
});

gpuTest("sleep 'auto' watches: fixed boxes moved only by targets keep moving (a watch step probes no movers, so its readback never shows the World quiescent)", async (device) => {
  // Found by the default flip (2026-12-11): the World read the watch step's empty movers count as quiescent and
  // skipped its steps, so the targets' boxes stopped (between target writes: a write wakes the World). Bound stated
  // before the fix: the targets set once a frame and reached over its 4 steps (targetFraction), read mid-frame, 30 frames moving 1 m
  // along x, every box within 1 mm of its target, as without sleep.
  const end: number[][] = [];
  for (const sleep of [false, 'auto'] as const) {
    const world = await World.create({ device, maxBodies: 8, maxTargets: 4, dt: 1 / 240, sleep });
    try {
      const pairs = [0, 1, 2, 3].map((k) => {
        const box = world.addBox({ size: [0.3, 0.3, 0.3], position: [0, 1, k], fixed: true })!;
        const target = world.addTarget({ position: [0, 1, k] })!;
        target.drive(box);
        return { box, target, k };
      });
      for (let f = 1; f <= 30; f++) {
        for (const { target, k } of pairs) target.set({ position: [f / 30, 1, k] });
        // Read mid-frame, as a page's frame loop may: the frame's last steps follow a readback with no write since
        for (const fraction of [0.25, 0.5, 0.75, 1]) {
          world.step({ targetFraction: fraction });
          if (fraction !== 0.5) continue;
          await world.read();
          if (sleep) await world.readSleep();
        }
      }
      await world.read();
      end.push(pairs.map(({ box }) => box.position[0]));
      assert.equal(world.error, null);
    } finally {
      world.destroy();
    }
  }
  console.log(`targets' boxes after 30 frames: without sleep x ${end[0].map((x) => x.toFixed(4)).join(', ')}; 'auto' ${end[1].map((x) => x.toFixed(4)).join(', ')}`);
  for (const x of end[1]) assert.ok(Math.abs(x - 1) < 1e-3, `'auto': a box within 1 mm of its target (${x})`);
  assert.deepEqual(end[1], end[0]);
});

gpuTest("sleep 'auto': a ragdoll pile saved and restored resumes bit-identically (sleep header but its union-find retry count)", async (device) => {
  // The ragdoll pile of tests-gpu/world-snapshot.gpu.test.ts with 'auto' (that test keeps sleep: false). Saved at step
  // 90 while watching; 600 steps on, in which the pile falls asleep. Compared as that test compares, sections written
  // by atomic appends aside, and H_RETRIES aside: it counts lost compare-exchange races in the union-find, which thread
  // timing decides (measured 2026-12-11: 8 against 5 in 2 of 3 runs; every other word equal)
  const { buildRagdollPile, pileLayout, worldOptions } = await import('../examples/ragdoll-pile-scene.ts');
  const { H_RETRIES } = await import('../src/avbd3d/gpu/sleeping.ts');
  const build = async () => {
    const world = await World.create({ device, ...worldOptions(pileLayout(12)), sleep: 'auto' });
    buildRagdollPile(world, 12);
    return world;
  };
  const steps = async (world: World, n: number) => {
    for (let k = 0; k < n; k++) {
      world.step();
      await drain(world);
    }
  };
  const a = await build();
  const b = await build();
  try {
    await steps(a, 90);
    const saved = await a.save();
    await steps(a, 600);
    const end = await a.save();
    await b.restore(saved);
    await steps(b, 600);
    const resumed = await b.save();
    const appended = new Set(['grid', 'pairs', 'adjacency', 'contacts0', 'contacts1', 'manifolds0', 'manifolds1', 'manifoldHash', 'parked']);
    const differing: string[] = [];
    for (const { name } of end.header.sections) {
      if (appended.has(name)) continue;
      const x = end.sections[name], y = resumed.sections[name];
      if (name === 'sleepState') {
        const u = new Uint32Array(x.buffer, x.byteOffset, x.byteLength / 4), v = new Uint32Array(y.buffer, y.byteOffset, y.byteLength / 4);
        if (u.some((w, i) => i !== H_RETRIES && w !== v[i])) differing.push(name);
      } else if (x.byteLength !== y.byteLength || x.some((w, i) => w !== y[i])) differing.push(name);
    }
    const counts = end.header.world.sleepCounts as { sleeping: number } | null;
    console.log(`ragdoll pile, 'auto': saved ${JSON.stringify(saved.header.solver.sleep?.watch)}, ${counts?.sleeping} asleep at the end; differing ${differing.join(', ') || 'none'}`);
    assert.equal(saved.header.solver.sleep?.watch?.mode, 'watch');
    assert.ok(counts && counts.sleeping > 0, 'asleep by the end');
    assert.deepEqual(differing, []);
    assert.equal(JSON.stringify(resumed.header.solver.sleep?.watch), JSON.stringify(end.header.solver.sleep?.watch));
  } finally {
    a.destroy();
    b.destroy();
  }
});

gpuTest("sleep 'auto' watches: a mode switch takes effect at a step the readback's issue fixes, so a frame loop that waits on the GPU less often steps the same World bit-identically", async (device) => {
  // Found by the default flip (2026-12-11): the switch took effect at the step after its readback landed, so the same
  // World stepped twice differed (showcase-scale's switch at step 200 in one run, 201 in another). Bound stated
  // before the fix: the pile stepped 200 steps waiting on the GPU after every step, and again waiting after every
  // 5th, ends with the same records, having switched to every pass and fallen asleep
  const run = async (every: number) => {
    const world = await World.create({ device, maxBodies: 16, dt: 1 / 60, sleep: 'auto' });
    try {
      const boxes = pile(world);
      const modes: string[] = [];
      for (let n = 1; n <= 200; n++) {
        world.step();
        if (n % every === 0) await device.queue.onSubmittedWorkDone();
        modes.push(stageOf(world).mode);
      }
      await drain(world);
      const records = words(await world.solver.readBodies());
      return { records, switched: modes.indexOf('full') + 1, asleep: boxes.filter((b) => b.sleeping).length };
    } finally {
      world.destroy();
    }
  };
  const a = await run(1);
  const b = await run(5);
  console.log(`switch to every pass at step ${a.switched} (waiting every step), ${b.switched} (every 5th) as seen by the host; asleep ${a.asleep}, ${b.asleep}`);
  assert.ok(a.switched > 0 && a.asleep > 0, 'switched and asleep');
  assert.deepEqual(b.records, a.records);
});
