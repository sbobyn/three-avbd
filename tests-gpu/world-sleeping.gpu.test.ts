// Island sleeping through the World (STE-3332 S3 part 2, docs/SLEEPING_AND_DISPATCH_DESIGN.md §5):
// WorldOptions.sleep, Body.sleeping / wake / allowSleep, capabilities.nativeSleeping, World.readSleep and
// the sleep read folded into the counters readback, a wake on every World command that changes what a
// sleeping body rests on or is tied to, what read() and querySnapshot() show, static meshes, particles
// and cloth, capsules on a static mesh, and contact and sensor events across sleep (S4). Bounds are stated
// before measuring, for the M4 Max only (docs/FINDINGS.md 2026-12-03 "GPU sleeping through the World" and
// "Contact and sensor events across sleep").

import assert from 'node:assert/strict';
import * as THREE from 'three/webgpu';
import { type Body, type ContactEvent, World, type WorldOptions } from '../src/lib/index.ts';
import { buildScale, scaleLayout, worldOptions } from '../examples/showcase-scale-scene.ts';
import { NO_COLOR } from '../src/core/gpu-layout.ts';
import { defaultSleep } from '../src/avbd3d/ref/sleep.ts';
import { gridMesh } from '../tests/helpers/meshes.ts';
import { gpuTest } from './device.ts';

const steps = (world: World, n: number) => {
  for (let k = 0; k < n; k++) world.step();
};
const bits = (v: ArrayLike<number>) => Array.from(new Uint32Array(Float32Array.from(v).buffer));
const dist = (a: ArrayLike<number>, b: ArrayLike<number>) => Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);

/** Step until the World's own sleep read (every 10 steps) finds nothing awake; the step, or -1. */
async function settle(world: World, limit = 1200): Promise<number> {
  for (let i = 1; i <= limit; i++) {
    world.step();
    if (i % 10 === 0 && (await world.readSleep()).awake === 0) return i;
  }
  return -1;
}

/** A ground box and a column of n unit boxes on it (y up). */
function column(world: World, n = 5, x = 0): Body[] {
  return Array.from({ length: n }, (_, i) => world.addBox({ size: [1, 1, 1], position: [x, 0.5 + i, 0] })!);
}
async function stackWorld(device: GPUDevice, extra: Partial<WorldOptions> = {}): Promise<{ world: World; ground: Body; boxes: Body[] }> {
  const world = await World.create({ device, maxBodies: 64, sleep: true, ...extra });
  const ground = world.addBox({ size: [20, 1, 20], position: [0, -0.5, 0], fixed: true })!;
  return { world, ground, boxes: column(world) };
}

gpuTest('World sleep: a stack falls asleep, Body.sleeping says so, poses freeze and the World stops encoding steps', async (device) => {
  const { world, boxes } = await stackWorld(device);
  assert.equal(world.capabilities.nativeSleeping, true);
  assert.equal(world.sleepStats, null);
  assert.ok(boxes.every((b) => !b.sleeping), 'nothing read yet');
  const at = await settle(world);
  console.log(`stack of 5 (World defaults): asleep at step ${at}`);
  assert.ok(at > 0 && at <= 300, `asleep at ${at} (stated: within 300 steps)`);
  assert.ok(boxes.every((b) => b.sleeping));
  assert.equal(world.sleepStats!.sleeping, 5);
  const before = await world.read();
  const poses = boxes.map((b) => [...bits(b.position), ...bits(b.rotation)]);
  const skipped = world.solver.skippedSteps;
  steps(world, 60);
  const after = await world.read();
  assert.equal(after.step, before.step + 60);
  // Asleep, every pose is the same to the bit, every velocity zero; the steps were not encoded
  assert.deepEqual(boxes.map((b) => [...bits(b.position), ...bits(b.rotation)]), poses);
  assert.ok(boxes.every((b) => b.velocity.every((v) => v === 0) && b.angularVelocity.every((v) => v === 0)));
  assert.ok(world.solver.skippedSteps - skipped >= 50, `skipped ${world.solver.skippedSteps - skipped} of 60`);
  // A query snapshot sees the sleeping bodies where they sleep, as read() does
  const snapshot = await world.querySnapshot();
  const hit = snapshot.raycast({ origin: [0, 10, 0], direction: [0, -1, 0] });
  assert.equal(hit?.body, boxes[4]);
  assert.ok(Math.abs(hit!.distance - (10 - boxes[4].position[1] - 0.5)) < 1e-5);
  assert.deepEqual(snapshot.overlap({ type: 'sphere', radius: 0.1 }, { position: boxes[2].position }).hits.map((h) => h.body), [boxes[2]]);
  snapshot.dispose();
  world.destroy();
});

gpuTest('World sleep: a World made without sleep compiles what it did, and the sleep API is harmless on it', async (device) => {
  const world = await World.create({ device, maxBodies: 8 });
  const box = world.addBox({ size: [1, 1, 1], position: [0, 0.5, 0] })!;
  assert.equal(world.capabilities.nativeSleeping, false);
  assert.equal(world.solver.sleeping, false);
  box.wake();
  box.allowSleep = false;
  assert.equal(box.allowSleep, false);
  steps(world, 20);
  assert.equal(box.sleeping, false);
  assert.equal(world.sleepStats, null);
  await assert.rejects(world.readSleep(), /made without sleep/);
  world.destroy();
});

gpuTest('World sleep: refused with fixed storage and SDF collisions, bad thresholds refused before anything is made', async (device) => {
  const fixed = { growth: 'fixed', pairs: 4096, contacts: 8192, manifolds: 4096, joints: 64, hullVec4s: 4096 } as const;
  await assert.rejects(World.create({ device, maxBodies: 8, sleep: true, storage: fixed }), /sleep is refused with storage.growth 'fixed'/);
  for (const bad of [{ linear: -1, angular: 0.05, time: 0.5 }, { linear: 0.05, angular: 0.05 }, { linear: 0.05, angular: 0.05, time: 0.5, quorum: 2 }, 'yes', 1]) {
    await assert.rejects(World.create({ device, maxBodies: 8, sleep: bad as never }), /sleep/, JSON.stringify(bad));
  }
  const world = await World.create({ device, maxBodies: 8, sleep: { linear: 0.05, angular: 0.05, time: 0.5 } });
  assert.deepEqual(world.solver.sleepParams, { linear: 0.05, angular: 0.05, time: 0.5, smooth: undefined, depth: undefined, quorum: undefined, warm: undefined });
  await assert.rejects(world.enableSdfCollisions(), /SDF collisions are refused in a World made with sleep/);
  world.destroy();
});

// --- Wakes -------------------------------------------------------------------------------------

/**
 * Every World command that changes what a sleeping body rests on, is tied to or carries: on a sleeping
 * stack, the command, then two steps (the island wakes at the step's start), then a sleep read: the
 * island is awake, and `effect` checks the command took (an impulse is not lost to the zero mass a
 * sleeping record holds).
 */
gpuTest('World sleep: every World command that changes a sleeping island wakes it, and takes effect', async (device) => {
  const cases: [string, (w: { world: World; ground: Body; boxes: Body[] }) => unknown, (w: { world: World; ground: Body; boxes: Body[] }) => void][] = [
    ['Body.wake', ({ boxes }) => boxes[2].wake(), () => {}],
    ['applyImpulse', ({ boxes }) => boxes[4].applyImpulse([2, 0, 0]), ({ boxes }) => assert.ok(boxes[4].velocity[0] > 1, `vx ${boxes[4].velocity[0]}`)],
    ['applyAngularImpulse', ({ boxes }) => boxes[4].applyAngularImpulse([0, 1, 0]), ({ boxes }) => assert.ok(Math.abs(boxes[4].angularVelocity[1]) > 0.5, `wy ${boxes[4].angularVelocity[1]}`)],
    ['applyForce', ({ boxes }) => boxes[4].applyForce([0, 200, 0]), ({ boxes }) => assert.ok(boxes[4].velocity[1] > 1, `vy ${boxes[4].velocity[1]}`)],
    ['set velocity', ({ boxes }) => boxes[4].set({ velocity: [0, 3, 0] }), ({ boxes }) => assert.ok(boxes[4].velocity[1] > 2, `vy ${boxes[4].velocity[1]}`)],
    ['set position', ({ boxes }) => boxes[4].set({ position: [0, 8, 0] }), ({ boxes }) => assert.ok(boxes[4].position[1] > 7.5)],
    ['reset', ({ boxes }) => boxes[3].reset({ velocity: [1, 0, 0] }), ({ boxes }) => assert.ok(boxes[3].velocity[0] > 0.5)],
    ['remove the bottom box', ({ boxes }) => boxes[0].remove(), ({ boxes }) => assert.ok(boxes[1].velocity[1] < -0.1, `vy ${boxes[1].velocity[1]}`)],
    ['disable the bottom box', ({ boxes }) => boxes[0].setEnabled(false), ({ boxes }) => assert.ok(boxes[1].velocity[1] < -0.1)],
    ['the ground stops colliding', ({ ground }) => ground.setCollisionGroups(2, 2), ({ boxes }) => assert.ok(boxes[0].velocity[1] < -0.1)],
    ['the ground removed', ({ ground }) => ground.remove(), ({ boxes }) => assert.ok(boxes[0].velocity[1] < -0.1)],
    ['the ground set elsewhere', ({ ground }) => ground.set({ position: [0, -0.5, 30] }), ({ boxes }) => assert.ok(boxes[0].velocity[1] < -0.1)],
    ['setFixed false on the ground', ({ ground }) => ground.setFixed(false), ({ ground }) => assert.ok(ground.velocity[1] < -0.1)],
    ['setGravityScale', ({ boxes }) => boxes[4].setGravityScale(-1), ({ boxes }) => assert.ok(boxes[4].velocity[1] > 0.1)],
    ['setDamping', ({ boxes }) => boxes[4].setDamping({ linear: 1, angular: 1 }), () => {}],
    ['setSensor on the bottom box', ({ boxes }) => boxes[0].setSensor(true), ({ boxes }) => assert.ok(boxes[1].velocity[1] < -0.1)],
    ['reportContacts', ({ boxes }) => (boxes[4].reportContacts = true), () => {}],
    ['reportContacts on the ground', ({ ground }) => (ground.reportContacts = true), () => {}],
    ['Body.wake on the ground', ({ ground }) => ground.wake(), () => {}],
    ['allowSleep false', ({ boxes }) => (boxes[1].allowSleep = false), () => {}],
    ['a joint to a sleeping box', ({ world, boxes }) => world.addJoint(boxes[4], world.addBox({ size: [1, 1, 1], position: [1, 4.5, 0] })!, { anchorA: [0.5, 0, 0], anchorB: [-0.5, 0, 0] }), ({ boxes }) => assert.ok(Math.abs(boxes[4].velocity[1]) > 0.01)],
    ['a world joint on a sleeping box', ({ world, boxes }) => world.addWorldJoint(boxes[4], { anchorWorld: [0, 7, 0] }), ({ boxes }) => assert.ok(boxes[4].velocity[1] > 0.01)],
    ['gravity changed', ({ world }) => (world.gravity = [0, 9.81, 0]), ({ boxes }) => assert.ok(boxes[4].velocity[1] > 0.1)],
    ['a fixed paddle moved into it', ({ world }) => {
      const paddle = world.addBox({ size: [1, 1, 1], position: [-3, 0.5, 0], fixed: true })!;
      return paddle;
    }, () => {}],
    ['a box dropped on it', ({ world }) => world.addBox({ size: [1, 1, 1], position: [0, 6.2, 0], velocity: [0, -3, 0] }), () => {}],
  ];
  for (const [name, command, effect] of cases) {
    const w = await stackWorld(device);
    // The paddle (fixed) is added before the stack sleeps, then moved into it
    const paddle = name.startsWith('a fixed paddle') ? (command(w) as Body) : null;
    const at = await settle(w.world);
    assert.ok(at > 0, `${name}: the stack slept`);
    steps(w.world, 20); // and stayed asleep, the World quiescent
    if (paddle) paddle.moveTo([-0.9, 0.5, 0]);
    else command(w);
    // A box dropped from 0.7 m above the stack's top reaches it in about 12 steps (and then wakes it)
    steps(w.world, name.startsWith('a box dropped') ? 20 : paddle ? 8 : 2);
    const r = await w.world.readSleep();
    await w.world.read();
    const live = w.boxes.filter((b) => b.alive && b.enabled);
    assert.ok(live.some((b) => !b.sleeping), `${name}: awake (${r.awake} awake, ${r.sleeping} asleep)`);
    assert.ok(live.every((b) => !b.sleeping), `${name}: the whole island awake`);
    effect(w);
    if (name === 'allowSleep false') {
      steps(w.world, 240);
      await w.world.readSleep();
      assert.ok(w.boxes.every((b) => !b.sleeping), 'allowSleep false: still awake 4 s later');
      w.boxes[1].allowSleep = true;
      assert.ok((await settle(w.world)) > 0, 'allowSleep true again: asleep');
    }
    w.world.destroy();
  }
});

gpuTest('World sleep: a wake leaves other islands asleep, and a woken stack falls asleep again', async (device) => {
  const world = await World.create({ device, maxBodies: 64, sleep: true });
  world.addBox({ size: [40, 1, 40], position: [0, -0.5, 0], fixed: true });
  const left = column(world, 4, -5);
  const right = column(world, 4, 5);
  assert.ok((await settle(world)) > 0);
  left[3].applyImpulse([0, 0, 0.5]);
  steps(world, 2);
  await world.readSleep();
  assert.ok(left.every((b) => !b.sleeping) && right.every((b) => b.sleeping));
  assert.ok((await settle(world)) > 0, 'asleep again');
  assert.ok([...left, ...right].every((b) => b.sleeping));
  world.destroy();
});

gpuTest('World sleep: Body.sleeping is the last read, and a body added since reads false', async (device) => {
  const { world, boxes } = await stackWorld(device);
  assert.ok((await settle(world)) > 0);
  boxes[0].wake();
  steps(world, 2);
  assert.equal(boxes[0].sleeping, true, 'the last read: still asleep there');
  await world.readSleep();
  assert.equal(boxes[0].sleeping, false);
  // Removed, and its slot reused by a new body: the new one reads false until a read covers it
  assert.ok((await settle(world)) > 0);
  const slot = boxes[2].index;
  boxes[2].remove();
  const added = world.addBox({ size: [0.2, 0.2, 0.2], position: [8, 0.1, 8] })!;
  assert.equal(added.index, slot);
  assert.equal(added.sleeping, false);
  assert.equal(boxes[2].sleeping, false, 'a removed body reads false');
  world.destroy();
});

// --- Warm wake and determinism through the World -------------------------------------------------

gpuTest('World sleep: woken after 1 or 40 asleep steps, the stack resumes the same to the bit; two Worlds agree', async (device) => {
  const run = async (asleepFor: number) => {
    const { world, boxes } = await stackWorld(device);
    const at = await settle(world);
    steps(world, asleepFor);
    boxes[4].applyImpulse([0.5, 0, 0]);
    steps(world, 90);
    await world.read();
    const out = { at, poses: boxes.map((b) => [...bits(b.position), ...bits(b.rotation)]) };
    world.destroy();
    return out;
  };
  const a = await run(1);
  const b = await run(40);
  const c = await run(40);
  assert.equal(a.at, b.at);
  assert.deepEqual(b, c, 'two Worlds of the same commands: same sleep step and poses');
  assert.deepEqual(a.poses, b.poses, 'woken after 1 or 40 asleep steps: the same trajectory');
});

/** A pile of n × n × layers flat boxes on a ground box (y up), seeded. */
async function pileWorld(device: GPUDevice, n = 4, layers = 4): Promise<{ world: World; boxes: Body[] }> {
  const world = await World.create({ device, maxBodies: n * n * layers + 2, sleep: true });
  world.addBox({ size: [40, 1, 40], position: [0, -0.5, 0], fixed: true });
  let state = 1;
  const rnd = (): number => ((state = (state * 1664525 + 1013904223) >>> 0) / 2 ** 32) * 2 - 1;
  const boxes: Body[] = [];
  for (let k = 0; k < layers; k++) for (let j = 0; j < n; j++) for (let i = 0; i < n; i++) {
    const a = 0.3 * rnd();
    boxes.push(world.addBox({ size: [0.8 + 0.2 * rnd(), 0.6, 0.8 + 0.2 * rnd()], position: [i * 0.9 + 0.1 * rnd(), 0.5 + k * 0.7, j * 0.9 + 0.1 * rnd()], rotation: [0, Math.sin(a / 2), 0, Math.cos(a / 2)] })!);
  }
  return { world, boxes };
}

// STE-3738: the colour cap adapts to counters readbacks, and a readback taken while the pile sleeps whole finds no
// body coloured. Three of them shrank the cap to its spare (3), and a wake then coloured the pile under that cap
// until the next readback (10 steps) raised it: on the 10,000-box pile 22 ms a step against 3 ms after
// (docs/FINDINGS.md 2026-12-04). Whether those readbacks landed depended on whether the host yielded while the pile
// slept, so the trajectory after the wake did too. A sleep World now ignores a readback with no body coloured.
gpuTest('World sleep (STE-3738): readbacks landing while a pile sleeps leave its colour cap, so its trajectory after a wake does not depend on whether the host yielded', async (device) => {
  const run = async (yieldAsleep: boolean) => {
    const { world, boxes } = await pileWorld(device);
    const at = await settle(world);
    const asleep = world.solver.colorCap;
    for (let k = 0; k < 40; k++) {
      world.step();
      if (yieldAsleep) await world.readSleep();
    }
    const atWake = world.solver.colorCap;
    boxes[boxes.length - 1].applyImpulse([0.5, 0, 0]);
    steps(world, 30);
    await world.read();
    const out = { at, asleep, atWake, poses: boxes.map((b) => [...bits(b.position), ...bits(b.rotation)]) };
    world.destroy();
    return out;
  };
  const burst = await run(false);
  const yielded = await run(true);
  assert.deepEqual(await run(true), yielded, 'each run repeats to the bit');
  assert.ok(burst.at > 0 && burst.at === yielded.at, `asleep whole at step ${burst.at} and ${yielded.at}`);
  assert.ok(burst.asleep > 3 && burst.asleep === yielded.asleep, `cap ${burst.asleep} as the pile fell asleep`);
  assert.equal(burst.atWake, burst.asleep, 'no readback landed while it slept: the cap it fell asleep with');
  // 2026-12-04, lead-authorised (STE-3738 fixed): these two asserted the open issue, that the cap at the wake was
  // 3 after yielding ('readbacks landed while it slept: the cap shrank to its spare') and that the two runs' poses
  // differed 30 steps after the wake ('so the two trajectories after the wake differ'); the title read "(STE-3738,
  // open): readbacks landing while a pile sleeps shrink its colour cap, so its trajectory after a wake depends on
  // whether the host yielded"
  assert.equal(yielded.atWake, burst.atWake, 'readbacks landed while it slept: the cap it fell asleep with');
  assert.deepEqual(yielded.poses, burst.poses, 'so the two trajectories after the wake agree to the bit');
});

// STE-3738: a woken body not yet coloured used to keep the cap's last colour, so the first readback after every wake
// found the cap full and grew it by 5 (17, 22, 27, 32, 37 on the 10,000-box pile, docs/FINDINGS.md 2026-12-04). Bound
// stated before measuring: through 10 wakes, each left 20 steps and let fall asleep again with readbacks landing, the
// cap stays within 5 of the cap the pile fell asleep with.
gpuTest('World sleep (STE-3738): through 10 wakes with readbacks landing, the colour cap stays within 5 of the cap the pile fell asleep with', async (device) => {
  const { world } = await pileWorld(device);
  const yielded = async (n: number) => {
    for (let k = 0; k < n; k++) {
      world.step();
      await world.readSleep();
    }
  };
  assert.ok((await settle(world)) > 0, 'asleep whole');
  const fell = world.solver.colorCap;
  const caps: number[] = [];
  for (let wake = 0; wake < 10; wake++) {
    world.solver.wakeAll();
    await yielded(20);
    assert.ok((await settle(world)) > 0, `asleep whole again after wake ${wake}`);
    await yielded(30);
    caps.push(world.solver.colorCap);
  }
  assert.ok(Math.max(...caps) <= fell + 5, `cap ${fell} as it fell asleep; after each wake ${caps.join(' ')}`);
  world.destroy();
});

/** The solver's colour words (each body slot's colour state first). */
async function colourWords(device: GPUDevice, world: World): Promise<Uint32Array> {
  const buffer = (world.solver as unknown as { storage: { colorBuffer: GPUBuffer } }).storage.colorBuffer;
  const staging = device.createBuffer({ size: buffer.size, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
  const encoder = device.createCommandEncoder();
  encoder.copyBufferToBuffer(buffer, 0, staging, 0, buffer.size);
  device.queue.submit([encoder.finish()]);
  await staging.mapAsync(GPUMapMode.READ);
  const out = new Uint32Array(staging.getMappedRange().slice(0));
  staging.destroy();
  return out;
}

// STE-3738: a sleeping body keeps its colour, so a wake does not colour the pile afresh. Colours at or above the cap
// are never dispatched, so a kept colour the cap has since dropped below must count as none, or the body would not be
// solved. Here the cap is forced below the colours the pile slept with.
gpuTest('World sleep (STE-3738): a sleeping body keeps its colour, and one kept at or above a cap lowered since counts as none on waking', async (device) => {
  const { world, boxes } = await pileWorld(device);
  assert.ok((await settle(world)) > 0, 'asleep whole');
  const n = world.solver.bodyCount;
  const kept = (await colourWords(device, world)).slice(0, n).map((w) => w & 0xff);
  const coloured = kept.filter((c) => c !== NO_COLOR);
  assert.equal(coloured.length, boxes.length, 'every box asleep with its colour');
  assert.ok(Math.max(...coloured) >= 2, `kept colours up to ${Math.max(...coloured)}`);
  world.solver.colorCap = 2;
  world.solver.wakeAll();
  world.step();
  const after = (await colourWords(device, world)).slice(0, n).map((w) => w & 0xff);
  const over = [...after].filter((c) => c !== NO_COLOR && c >= 2);
  assert.deepEqual(over, [], 'no woken body kept a colour at or above the cap');
  world.destroy();
});

// --- Static meshes -----------------------------------------------------------------------------

/** Spheres resting on a triangulated floor (a static mesh), each alone, and a box column. */
async function meshWorld(device: GPUDevice, sleep: boolean) {
  const world = await World.create({ device, maxBodies: 32, sleep });
  world.addStaticMesh(gridMesh(20, 20, 0.5, () => 0, true), { friction: 0.6 });
  const balls = [-2, 0, 2].map((x) => world.addSphere({ radius: 0.25, position: [x, 0.24, 0], friction: 0.6 })!);
  if (!sleep) for (const b of balls) b.allowSleep = false;
  return { world, balls };
}

gpuTest('World sleep on a static mesh: spheres resting on it sleep, stay frozen, warm-wake and wake on contact', async (device) => {
  const { world, balls } = await meshWorld(device, true);
  const at = await settle(world, 1200);
  console.log(`spheres on a static mesh: asleep at step ${at}, ${world.sleepStats!.parkedManifolds} manifolds parked`);
  assert.ok(at > 0, 'asleep');
  assert.ok(world.sleepStats!.parkedManifolds >= 3, 'their mesh manifolds parked (warm wake)');
  await world.read();
  const slept = balls.map((b) => b.position);
  steps(world, 60);
  await world.read();
  assert.deepEqual(balls.map((b) => bits(b.position)), slept.map(bits), 'frozen on the mesh');
  // Warm wake: the middle ball woken (wake) and left alone stays where it slept (no sink, no jolt)
  balls[1].wake();
  steps(world, 60);
  await world.read();
  const moved = dist(balls[1].position, slept[1]);
  console.log(`woken on the mesh: moved ${(moved * 1000).toFixed(3)} mm in 60 steps, height ${balls[1].position[1].toFixed(5)}`);
  assert.ok(moved < 0.002, `woken ball moved ${moved} (stated: under 2 mm)`);
  // Contact: a ball dropped onto the left one wakes it
  assert.ok((await settle(world)) > 0, 'asleep again');
  world.addSphere({ radius: 0.25, position: [-2, 1.2, 0], velocity: [0, -2, 0] });
  steps(world, 12);
  await world.readSleep();
  assert.equal(balls[0].sleeping, false, 'woken by the dropped ball');
  assert.equal(balls[2].sleeping, true, 'the far ball sleeps on');
  world.destroy();
});

gpuTest('World sleep on a static mesh: woken after 1 or 40 asleep steps, a rolled sphere follows the same path to the bit', async (device) => {
  const run = async (asleepFor: number) => {
    const { world, balls } = await meshWorld(device, true);
    const at = await settle(world);
    steps(world, asleepFor);
    balls[1].applyImpulse([0.3, 0, 0.1]);
    steps(world, 120);
    await world.read();
    const out = { at, pose: [...bits(balls[1].position), ...bits(balls[1].rotation)] };
    world.destroy();
    return out;
  };
  const a = await run(1);
  const b = await run(40);
  assert.ok(a.at > 0);
  assert.deepEqual(a.pose, b.pose);
});

gpuTest('World sleep on a static mesh: capsules resting on it (lying across seams, along a seam, standing) sleep, stay frozen, warm-wake and wake on contact', async (device) => {
  const world = await World.create({ device, maxBodies: 32, sleep: true });
  world.addStaticMesh(gridMesh(20, 20, 0.5, () => 0, true), { friction: 0.6 });
  const s = Math.SQRT1_2;
  const lying: [number, number, number, number] = [0, 0, s, s];
  // At their rest heights (the radius less the 0.01 m margin): lying across seams (turned 0.7 about y),
  // lying along x on the seam z = 0, standing on its end
  const yaw = [0, Math.sin(0.35), 0, Math.cos(0.35)];
  const across: [number, number, number, number] = [
    yaw[3] * lying[0] + yaw[0] * lying[3] + yaw[1] * lying[2] - yaw[2] * lying[1],
    yaw[3] * lying[1] - yaw[0] * lying[2] + yaw[1] * lying[3] + yaw[2] * lying[0],
    yaw[3] * lying[2] + yaw[0] * lying[1] - yaw[1] * lying[0] + yaw[2] * lying[3],
    yaw[3] * lying[3] - yaw[0] * lying[0] - yaw[1] * lying[1] - yaw[2] * lying[2],
  ];
  const caps = [
    world.addCapsule({ radius: 0.2, halfLength: 0.4, position: [-2, 0.19, 0.1], rotation: across, friction: 0.6 })!,
    world.addCapsule({ radius: 0.2, halfLength: 0.4, position: [0, 0.19, 0], rotation: lying, friction: 0.6 })!,
    world.addCapsule({ radius: 0.2, halfLength: 0.4, position: [2, 0.59, 0], friction: 0.6 })!,
  ];
  const at = await settle(world, 1200);
  console.log(`capsules on a static mesh: asleep at step ${at}, ${world.sleepStats!.parkedManifolds} manifolds parked`);
  assert.ok(at > 0, 'asleep');
  assert.ok(world.sleepStats!.parkedManifolds >= 3, 'their mesh manifolds parked (warm wake)');
  await world.read();
  const slept = caps.map((b) => [...b.position, ...b.rotation]);
  steps(world, 60);
  await world.read();
  assert.deepEqual(caps.map((b) => bits([...b.position, ...b.rotation])), slept.map(bits), 'frozen on the mesh');
  // Warm wake: the capsule lying along the seam, woken and left alone, stays where it slept (no sink, no jolt)
  caps[1].wake();
  steps(world, 60);
  await world.read();
  const moved = dist(caps[1].position, slept[1]);
  console.log(`woken capsule on the mesh: moved ${(moved * 1000).toFixed(3)} mm in 60 steps, height ${caps[1].position[1].toFixed(5)}`);
  assert.ok(moved < 0.002, `woken capsule moved ${moved} (stated: under 2 mm, as the spheres)`);
  // Contact: a capsule dropped onto the standing one wakes it; the far one sleeps on
  assert.ok((await settle(world)) > 0, 'asleep again');
  world.addCapsule({ radius: 0.1, halfLength: 0.2, position: [2, 1.6, 0], rotation: lying, velocity: [0, -2, 0] });
  steps(world, 12);
  await world.readSleep();
  assert.equal(caps[2].sleeping, false, 'woken by the dropped capsule');
  assert.equal(caps[0].sleeping, true, 'the far capsule sleeps on');
  world.destroy();
});

// --- Heightfields ------------------------------------------------------------------------------

/** A flat heightfield floor (41 × 41 samples over 20 m, cells 0.5 m split into triangles; World.addHeightfield, WC-8). */
async function heightfieldWorld(device: GPUDevice): Promise<World> {
  const world = await World.create({ device, maxBodies: 32, sleep: true });
  world.addHeightfield({ heights: new Array(41 * 41).fill(0), rows: 41, columns: 41, size: [20, 20], friction: 0.6 });
  return world;
}

gpuTest('World sleep on a heightfield: spheres resting on it (mid-cell, on a vertex, on an edge) sleep, stay frozen, warm-wake and wake on contact', async (device) => {
  const world = await heightfieldWorld(device);
  const balls = [[-2.1, 0.15], [0, 0], [2, 0.25]].map(([x, z]) => world.addSphere({ radius: 0.25, position: [x, 0.24, z], friction: 0.6 })!);
  const at = await settle(world, 1200);
  console.log(`spheres on a heightfield: asleep at step ${at}, ${world.sleepStats!.parkedManifolds} manifolds parked`);
  assert.ok(at > 0, 'asleep');
  assert.ok(world.sleepStats!.parkedManifolds >= 3, 'their heightfield manifolds parked (warm wake)');
  await world.read();
  const slept = balls.map((b) => b.position);
  steps(world, 60);
  await world.read();
  assert.deepEqual(balls.map((b) => bits(b.position)), slept.map(bits), 'frozen on the heightfield');
  // Warm wake: the ball on the vertex, woken and left alone, stays where it slept (no sink, no jolt)
  balls[1].wake();
  steps(world, 60);
  await world.read();
  const moved = dist(balls[1].position, slept[1]);
  console.log(`woken on the heightfield: moved ${(moved * 1000).toFixed(3)} mm in 60 steps, height ${balls[1].position[1].toFixed(5)}`);
  assert.ok(moved < 0.002, `woken ball moved ${moved} (stated: under 2 mm, as on a static mesh)`);
  // Contact: a ball dropped onto the left one wakes it; the far one sleeps on
  assert.ok((await settle(world)) > 0, 'asleep again');
  world.addSphere({ radius: 0.25, position: [-2.1, 1.2, 0.15], velocity: [0, -2, 0] });
  steps(world, 12);
  await world.readSleep();
  assert.equal(balls[0].sleeping, false, 'woken by the dropped ball');
  assert.equal(balls[2].sleeping, true, 'the far ball sleeps on');
  world.destroy();
});

gpuTest('World sleep on a heightfield: capsules resting on it (lying across cells, along a grid line, standing) sleep, stay frozen, warm-wake and wake on contact', async (device) => {
  const world = await heightfieldWorld(device);
  const s = Math.SQRT1_2;
  const lying: [number, number, number, number] = [0, 0, s, s];
  // Lying turned 0.7 about y (across cell edges and diagonals): yaw ∘ lying
  const [c, n] = [Math.cos(0.35), Math.sin(0.35)];
  const across: [number, number, number, number] = [n * s, n * s, c * s, c * s];
  // At their rest heights (the radius less the 0.01 m margin)
  const caps = [
    world.addCapsule({ radius: 0.2, halfLength: 0.4, position: [-2, 0.19, 0.1], rotation: across, friction: 0.6 })!,
    world.addCapsule({ radius: 0.2, halfLength: 0.4, position: [0, 0.19, 0], rotation: lying, friction: 0.6 })!,
    world.addCapsule({ radius: 0.2, halfLength: 0.4, position: [2, 0.59, 0], friction: 0.6 })!,
  ];
  const at = await settle(world, 1200);
  console.log(`capsules on a heightfield: asleep at step ${at}, ${world.sleepStats!.parkedManifolds} manifolds parked`);
  assert.ok(at > 0, 'asleep');
  assert.ok(world.sleepStats!.parkedManifolds >= 3, 'their heightfield manifolds parked (warm wake)');
  await world.read();
  const slept = caps.map((b) => [...b.position, ...b.rotation]);
  steps(world, 60);
  await world.read();
  assert.deepEqual(caps.map((b) => bits([...b.position, ...b.rotation])), slept.map(bits), 'frozen on the heightfield');
  // Warm wake: the capsule lying along the grid line z = 0, woken and left alone, stays where it slept
  caps[1].wake();
  steps(world, 60);
  await world.read();
  const moved = dist(caps[1].position, slept[1]);
  console.log(`woken capsule on the heightfield: moved ${(moved * 1000).toFixed(3)} mm in 60 steps, height ${caps[1].position[1].toFixed(5)}`);
  assert.ok(moved < 0.002, `woken capsule moved ${moved} (stated: under 2 mm, as on a static mesh)`);
  // Contact: a capsule dropped onto the standing one wakes it; the far one sleeps on
  assert.ok((await settle(world)) > 0, 'asleep again');
  world.addCapsule({ radius: 0.1, halfLength: 0.2, position: [2, 1.6, 0], rotation: lying, velocity: [0, -2, 0] });
  steps(world, 12);
  await world.readSleep();
  assert.equal(caps[2].sleeping, false, 'woken by the dropped capsule');
  assert.equal(caps[0].sleeping, true, 'the far capsule sleeps on');
  world.destroy();
});

// --- Mostly asleep, direct primal (S6) -----------------------------------------------------------

gpuTest('World sleep, mostly asleep: dispatch.directPrimal gives the same poses and sleep counts to the bit, through a wake by contact between readbacks', async (device) => {
  // 40 columns of 3 asleep, a lone box kept awake; at step 150 a box dropped on one column wakes it on
  // the GPU, so its colours grow past the direct primal's counts from the last readback (every 10 steps)
  // 2026-12-04, "sleep Worlds default to directPrimal, lead decision": `false` was the default and is
  // now the opt-out; `true` is the default, which also launches the direct dual (its contacts grow past
  // its count from the last readback the same way)
  const run = async (direct: boolean) => {
    const world = await World.create({ device, maxBodies: 160, sleep: true, dispatch: { directPrimal: direct } });
    world.addBox({ size: [60, 1, 60], position: [0, -0.5, 0], fixed: true });
    const all: Body[] = [];
    for (let c = 0; c < 40; c++) for (let k = 0; k < 3; k++) all.push(world.addBox({ size: [1, 1, 1], position: [(c % 8) * 2.5 - 10, 0.5 + k, Math.floor(c / 8) * 2.5 - 5] })!);
    const lone = world.addBox({ size: [1, 1, 1], position: [20, 0.5, 20] })!;
    lone.allowSleep = false;
    all.push(lone);
    const trace: string[] = [];
    for (let i = 1; i <= 400; i++) {
      if (i === 150) all.push(world.addBox({ size: [1, 1, 1], position: [-10, 5, -5], velocity: [0, -3, 0] })!);
      world.step();
      if (i % 10 === 0) {
        const r = await world.readSleep();
        trace.push(`${i}:${r.sleeping}/${r.awake}`);
      }
    }
    await world.read();
    const out = { trace, bits: all.flatMap((b) => bits([...b.position, ...b.rotation])) };
    world.destroy();
    return out;
  };
  const plain = await run(false);
  const direct = await run(true);
  console.log(`mostly asleep: ${plain.trace.filter((_, i) => i % 5 === 4).join(' ')}`);
  assert.ok(plain.trace.some((t) => t.endsWith('/1')) && plain.trace.some((t) => !t.endsWith('/1')), 'asleep but the lone box, and woken by the drop');
  assert.deepEqual(direct.trace, plain.trace, 'the same sleep counts at every read');
  assert.deepEqual(direct.bits, plain.bits, 'the same poses to the bit');
});

// --- Particles and cloth -----------------------------------------------------------------------

gpuTest('World sleep with particles and cloth: they never sleep, and keep what they rest on awake; other islands sleep', async (device) => {
  const world = await World.create({ device, maxBodies: 16, maxParticles: 512, sleep: true });
  world.addBox({ size: [40, 1, 40], position: [0, -0.5, 0], fixed: true });
  const under = world.addBox({ size: [1, 1, 1], position: [-4, 0.5, 0] })!;
  const draped = world.addBox({ size: [1.5, 1, 1.5], position: [4, 0.5, 0] })!;
  const alone = world.addBox({ size: [1, 1, 1], position: [0, 0.5, 6] })!;
  world.addParticles({ positions: [-4, 1.06, 0], radius: 0.05 });
  const sheet = new THREE.PlaneGeometry(1, 1, 8, 8);
  sheet.rotateX(-Math.PI / 2);
  sheet.translate(4, 1.1, 0);
  world.addCloth(sheet, { stretch: 1e3, density: 0.2, thickness: 0.01 });
  steps(world, 600);
  const r = await world.readSleep();
  console.log(`particles and cloth: ${r.awake} awake, ${r.sleeping} asleep after 600 steps`);
  assert.equal(alone.sleeping, true, 'the box alone sleeps');
  assert.equal(under.sleeping, false, 'a particle rests on it: awake');
  assert.equal(draped.sleeping, false, 'cloth drapes it: awake');
  world.destroy();
});

// --- Contact and sensor events across sleep (S4) -------------------------------------------------
//
// The contract (S4 replaces S3 part 2's interim pin, where a pair ended when its island fell asleep and
// began again on a wake): a pair touching when its island falls asleep stays touching while asleep (no
// end), and a warm wake still touching begins nothing; it ends when it stops touching. A sensor
// overlapping a sleeping body holds the overlap the same way. A body entering a sleeping body begins
// and wakes it (a real contact); a dynamic sensor entering it begins and leaves it asleep. A moving
// fixed sensor wakes a sleeping body it reaches (the mover probe does not tell sensors apart, and a
// sleeping body, fixed-like, would make no pair with a fixed one), and then begins.

const pairs = (events: ContactEvent[]) => events.map((e) => `${e.type} ${ids(e.a, e.b)}`);
const ids = (a: Body, b: Body) => [a.id, b.id].sort((x, y) => x - y).join('-');
const pair = (type: string, a: Body, b: Body) => `${type} ${ids(a, b)}`;
const of = (events: ContactEvent[], a: Body, b: Body) => pairs(events).filter((e) => e.split(' ')[1] === ids(a, b));

gpuTest('World sleep, contact events (S4): pairs touching when their island falls asleep stay touching; a warm wake begins nothing; leaving ends', async (device) => {
  const world = await World.create({ device, maxBodies: 8, sleep: true });
  const ground = world.addBox({ size: [20, 1, 20], position: [0, -0.5, 0], fixed: true, reportContacts: true })!;
  const box = world.addBox({ size: [1, 1, 1], position: [0, 0.6, 0], reportContacts: true })!;
  const top = world.addBox({ size: [1, 1, 1], position: [0, 1.7, 0] })!;
  const events: ContactEvent[] = [];
  world.onContact((e) => events.push(e));
  assert.ok((await settle(world)) > 0);
  await world.read();
  const landed = [pair('begin', ground, box), pair('begin', box, top)];
  assert.deepEqual(pairs(events).sort(), landed.sort(), 'the landings begin; falling asleep ends nothing');
  steps(world, 60);
  await world.read();
  assert.ok(box.sleeping && top.sleeping);
  assert.equal(events.length, 2, 'held while asleep (60 steps, not encoded)');
  // Warm wake, still touching: nothing begins
  box.wake();
  steps(world, 30);
  await world.read();
  assert.equal(events.length, 2, `woken, still touching: ${pairs(events.slice(2))}`);
  // Asleep again, then the top box lifted off: its pair ends (and only it)
  assert.ok((await settle(world)) > 0, 'asleep again');
  await world.read();
  assert.equal(events.length, 2, 'asleep again: nothing');
  top.set({ position: [5, 3, 0] });
  steps(world, 3);
  await world.read();
  assert.deepEqual(pairs(events.slice(2)), [pair('end', box, top)], 'lifted off: its pair ends');
  world.destroy();
});

gpuTest('World sleep, contact events (S4): a body landing on a sleeping one begins and wakes it; a removed sleeping body\'s pair ends', async (device) => {
  const world = await World.create({ device, maxBodies: 8, sleep: true });
  const ground = world.addBox({ size: [20, 1, 20], position: [0, -0.5, 0], fixed: true })!;
  const box = world.addBox({ size: [1, 1, 1], position: [0, 0.6, 0], reportContacts: true })!;
  const events: ContactEvent[] = [];
  world.onContact((e) => events.push(e));
  assert.ok((await settle(world)) > 0);
  await world.read();
  assert.deepEqual(pairs(events), [pair('begin', ground, box)]);
  const dropped = world.addBox({ size: [0.5, 0.5, 0.5], position: [0, 1.6, 0], velocity: [0, -2, 0] })!;
  steps(world, 20);
  await world.read();
  await world.readSleep();
  assert.deepEqual(pairs(events.slice(1)), [pair('begin', box, dropped)], 'it begins');
  assert.equal(box.sleeping, false, 'and wakes it (a real contact)');
  // Both asleep again; the sleeping box removed: its pairs end (its ID no longer holds the slot)
  assert.ok((await settle(world)) > 0, 'asleep again');
  await world.read();
  assert.equal(events.length, 2, 'asleep again: nothing more');
  world.removeBody(box);
  steps(world, 3);
  await world.read();
  assert.deepEqual(pairs(events.slice(2)).sort(), [pair('end', ground, box), pair('end', box, dropped)].sort());
  world.destroy();
});

gpuTest('World sleep, sensor events (S4): a sensor holds its overlap with a body asleep in it; a dynamic sensor passing through a sleeping body begins and ends without waking it', async (device) => {
  const world = await World.create({ device, maxBodies: 8, sleep: true });
  world.addBox({ size: [20, 1, 20], position: [0, -0.5, 0], fixed: true });
  const zone = world.addBox({ size: [3, 2, 3], position: [0, 1, 0], fixed: true, sensor: true, reportContacts: true })!;
  const box = world.addBox({ size: [1, 1, 1], position: [0, 0.6, 0] })!;
  const other = world.addBox({ size: [1, 1, 1], position: [6, 0.6, 0], reportContacts: true })!;
  const events: ContactEvent[] = [];
  world.onContact((e) => events.push(e));
  assert.ok((await settle(world)) > 0);
  await world.read();
  const begins = pairs(events);
  assert.ok(begins.includes(pair('begin', zone, box)), `the box in the zone begins: ${begins}`);
  assert.ok(!pairs(events).some((e) => e.startsWith('end')), 'falling asleep ends nothing');
  steps(world, 60);
  box.wake();
  steps(world, 30);
  await world.read();
  assert.deepEqual(of(events, zone, box), [pair('begin', zone, box)], 'held asleep and across a warm wake: one begin, no end');
  // A dynamic sensor dropped through the sleeping box on the right: it begins and ends; the box sleeps on
  assert.ok((await settle(world)) > 0, 'asleep again');
  await world.read();
  const n = events.length;
  const ghost = world.addBox({ size: [0.4, 0.4, 0.4], position: [6, 2, 0], velocity: [0, -4, 0], sensor: true, gravityScale: 0 })!;
  for (let k = 0; k < 6; k++) {
    steps(world, 10);
    await world.readSleep();
    if (k < 3) assert.equal(other.sleeping, true, `the sensor leaves the box asleep (after ${10 * (k + 1)} steps)`);
  }
  await world.read();
  assert.ok(ghost.position[1] < 0, `the sensor passed through (at ${ghost.position[1]})`);
  assert.deepEqual(of(events.slice(n), other, ghost), [pair('begin', other, ghost), pair('end', other, ghost)], `the sensor passing through: ${pairs(events.slice(n))}`);
  assert.equal(other.sleeping, true, 'still asleep');
  world.destroy();
});

gpuTest('World sleep, sensor events (S4): a moving fixed sensor reaching a sleeping body wakes it, then begins', async (device) => {
  const world = await World.create({ device, maxBodies: 8, sleep: true });
  world.addBox({ size: [20, 1, 20], position: [0, -0.5, 0], fixed: true });
  const box = world.addBox({ size: [1, 1, 1], position: [0, 0.6, 0] })!;
  const hand = world.addBox({ size: [1, 1, 1], position: [-4, 0.6, 0], fixed: true, sensor: true, reportContacts: true })!;
  const events: ContactEvent[] = [];
  world.onContact((e) => events.push(e));
  assert.ok((await settle(world)) > 0);
  await world.read();
  assert.deepEqual(events, [], 'apart: nothing');
  for (let k = 1; k <= 40; k++) {
    hand.moveTo([-4 + 0.1 * k, 0.6, 0]);
    world.step();
  }
  await world.read();
  await world.readSleep();
  assert.deepEqual(pairs(events), [pair('begin', box, hand)], 'it begins');
  assert.equal(box.sleeping, false, 'woken (the mover probe)');
  world.destroy();
});

// --- Spinners (sleep payoff) ---------------------------------------------------------------------
//
// SleepParams.spinners (with a quorum): a member under the linear limit and over the angular one by at
// most the cap counts against the quorum instead of keeping its island awake (tests/sleeping-spinners.test.ts
// is the reference). Nothing in the model slows a sphere spinning about its contact normal, so without it a
// few such spheres keep a pile awake for good (docs/FINDINGS.md 2026-12-04 "Why piles do not sleep").

/** A 5 × 5 slab of unit boxes overlapping 1 mm (one island) and a sphere on the middle one spun about y. */
async function spinningSlab(device: GPUDevice, sleep: unknown, n: number, spin: number, limit = 300): Promise<number> {
  const world = await World.create({ device, maxBodies: 40, sleep: sleep as WorldOptions['sleep'] });
  world.addBox({ size: [40, 1, 40], position: [0, -0.5, 0], fixed: true });
  for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) world.addBox({ size: [1, 1, 1], position: [(i - (n - 1) / 2) * 0.999, 0.5, (j - (n - 1) / 2) * 0.999] });
  world.addSphere({ radius: 0.3, position: [0, 1.29, 0], angularVelocity: [0, spin, 0] });
  const at = await settle(world, limit);
  world.destroy();
  return at;
}

gpuTest('World sleep, spinners: a spinning sphere keeps its 26-body island awake without them; with them it sleeps as if still; over the cap or under 20 members it does not', async (device) => {
  const spinners = { ...defaultSleep(), spinners: 0.5 };
  // 2026-12-04, "defaultSleep adopts spinners: 0.5, lead decision": the baseline was `true`; it is now
  // defaultSleep() without spinners (the rule `true` was, with the same values)
  const noSpinners = { ...defaultSleep(), spinners: undefined };
  const still = await spinningSlab(device, noSpinners, 5, 0);
  const without = await spinningSlab(device, noSpinners, 5, 0.3);
  const spun = await spinningSlab(device, spinners, 5, 0.3);
  const over = await spinningSlab(device, spinners, 5, 0.8);
  const small = await spinningSlab(device, spinners, 3, 0.3);
  console.log(`spinning slab: not spun asleep at ${still}; spun 0.3 rad/s: ${without} without spinners, ${spun} with; 0.8 rad/s: ${over}; 3 × 3: ${small}`);
  assert.ok(still > 0 && without === -1, 'not spun it sleeps; spun, the rule without spinners keeps it awake 300 steps');
  assert.ok(spun > 0 && spun <= still + 10, `with spinners asleep at ${spun} (stated: within 10 steps of the not-spun ${still})`);
  assert.equal(over, -1, 'over the cap');
  assert.equal(small, -1, '10 members: none excused');
});

gpuTest('World sleep, spinners: the 1,000-body showcase pile sleeps with them, not without (yielding every 10 steps)', async (device) => {
  const run = async (sleep: unknown, limit: number) => {
    const world = await World.create({ device, ...worldOptions(scaleLayout(1_000)), sleep: sleep as WorldOptions['sleep'] });
    buildScale(world, 1_000).fill();
    let at = -1, asleep = 0;
    for (let k = 1; k <= limit / 10 && at < 0; k++) {
      for (let i = 0; i < 10; i++) world.step();
      asleep = (await world.readSleep()).sleeping;
      if (asleep >= 990) at = world.stepCount;
    }
    world.destroy();
    return { at, asleep };
  };
  const spun = await run({ ...defaultSleep(), spinners: 0.5 }, 2400);
  // Since 2026-12-04 (lead decision) `true` is defaultSleep() with spinners 0.5: the same rule
  const viaTrue = await run(true, 2400);
  // 2026-12-04, "defaultSleep adopts spinners: 0.5, lead decision": was `true`, now its old rule
  const plain = await run({ ...defaultSleep(), spinners: undefined }, 2400);
  console.log(`1,000-body showcase pile: 99% asleep at ${spun.at} with spinners 0.5, ${viaTrue.at} through sleep: true; without spinners ${plain.asleep} asleep at step 2,400`);
  assert.ok(viaTrue.at > 0 && viaTrue.at <= 2400, `sleep: true: 99% asleep at ${viaTrue.at} (stated: by 2,400)`);
  assert.ok(spun.at > 0 && spun.at <= 2400, `with spinners: 99% asleep at ${spun.at} (stated: by 2,400; measured 1,090 before)`);
  assert.ok(plain.asleep < 100, `without spinners: ${plain.asleep} asleep at 2,400`);
});

gpuTest('World sleep, spinners: refused unless a finite number at least 0', async (device) => {
  for (const spinners of [-1, Number.NaN, Infinity, '0.5']) {
    await assert.rejects(World.create({ device, maxBodies: 4, sleep: { ...defaultSleep(), spinners } as unknown as WorldOptions['sleep'] }), /sleep\.spinners/);
  }
});
