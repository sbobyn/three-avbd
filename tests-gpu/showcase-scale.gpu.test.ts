// The scale showcase's scene (examples/showcase-scale-scene.ts) through the public World API, headless
// on Dawn: a lattice of boxes and spheres poured into a walled arena. At a small and a medium count, and
// at the slider's largest the device allows, every run checks that everything stays finite and inside the
// arena; a ball fired into the pile must set bodies moving where a run without it leaves them at rest.
//
// The loop waits for the GPU only every AWAIT steps. The solver grows its contact storage from a counters
// readback that lands only when the loop yields; until then a step that overflows storage is held (its
// bodies left as found) rather than solved with contacts missing, which before STE-3695 let a few bodies
// leave the arena at 20,000. Held steps pause the pour, so each run reports them.

import assert from 'node:assert/strict';
import { buildScale, clampCount, COUNTS, scaleLayout, type ScaleScene, worldOptions } from '../examples/showcase-scale-scene.ts';
import { type Vec3, World } from '../src/lib/index.ts';
import { gpuTest } from './device.ts';

const SETTLE = 180; // steps (3 s) for the pour to land and settle
const AFTER = 120; // steps (2 s) after the shot
const LOOK = SETTLE + 75; // the step at which the pile is read for the ball's effect: about 20 steps after it lands
const NEAR = 6; // m from where the ball is aimed
const FAST = 1; // m/s
const AWAIT = 10; // steps submitted between waits for the GPU

interface Summary {
  count: number;
  /** Pile bodies' final positions, three floats each. */
  positions: Float32Array;
  /** Most distant any pile body is from the middle of the arena in x and z (m), and its lowest and highest y. */
  reach: number;
  lowest: number;
  /** Bodies with a non-finite pose or velocity. */
  bad: number;
  /** Mean ms of a step including the wait for the GPU, over the settled steps. */
  stepMs: number;
  ball: Vec3 | null;
  half: number;
  /** Bodies within NEAR m of the aim moving faster than FAST at step LOOK (a pile at rest has none). */
  stirred: number;
  /** Steps held while contact storage grew (world.contactStorage). */
  held: number;
}

async function run(device: GPUDevice, count: number, steps: number, shoot: boolean): Promise<Summary> {
  const layout = scaleLayout(count);
  const world = await World.create({ device, ...worldOptions(layout) });
  const scene: ScaleScene = buildScale(world, count);
  scene.fill();
  assert.equal(scene.pile.length, count);
  let settled = 0;
  let ball: Vec3 | null = null;
  const aim: Vec3 = [0, layout.latticeHeight * 0.25, 0];
  let stirred = 0;
  for (let step = 1; step <= steps; step++) {
    if (shoot && step === SETTLE + 1) {
      // From above the wall on one side, at the pile's middle a quarter of the way up the lattice
      const b = scene.fire([0, layout.wallHeight + 6, layout.half * 0.7], aim);
      assert.ok(b, 'a ball is fired');
    }
    // Timed over whole blocks of AWAIT steps, each ending with the wait for the GPU
    if (step % AWAIT === 1 && step > SETTLE - 60 && step <= SETTLE) settled -= performance.now();
    world.step();
    if (step % AWAIT === 0) {
      await device.queue.onSubmittedWorkDone();
      if (step > SETTLE - 60 && step <= SETTLE) settled += performance.now();
    }
    if (step === LOOK) {
      await world.read();
      for (const b of scene.pile) {
        const p = b.position;
        if (Math.hypot(p[0] - aim[0], p[1] - aim[1], p[2] - aim[2]) < NEAR && Math.hypot(...b.velocity) > FAST) stirred++;
      }
    }
  }
  await world.read();
  assert.equal(world.error, null);
  const positions = new Float32Array(3 * count);
  let reach = 0, lowest = Infinity, bad = 0;
  scene.pile.forEach((b, k) => {
    const p = b.position;
    positions.set(p, 3 * k);
    if (![...p, ...b.rotation, ...b.velocity].every(Number.isFinite)) bad++;
    reach = Math.max(reach, Math.abs(p[0]), Math.abs(p[2]));
    lowest = Math.min(lowest, p[1]);
  });
  if (scene.balls[0]) ball = [...scene.balls[0].position];
  const { heldSteps: held, overflowSteps } = await world.readContactStorage();
  assert.ok(held !== null && held === overflowSteps, 'every overflowing step was held');
  const summary: Summary = { count, positions, reach, lowest, bad, stepMs: settled / 60, ball, half: layout.half, stirred, held };
  world.destroy();
  return summary;
}

function invariants(s: Summary, what: string): void {
  assert.equal(s.bad, 0, `${what}: bodies with non-finite state`);
  // Inside the walls (the arena's inner faces are at ±half) and above the floor (its top face is y = 0)
  assert.ok(s.reach < s.half, `${what}: a body is ${s.reach.toFixed(2)} m from the middle, arena half-width ${s.half.toFixed(2)} m`);
  assert.ok(s.lowest > 0, `${what}: a body is at y = ${s.lowest}`);
}

for (const count of [COUNTS.min, 100_000]) {
  gpuTest(`showcase-scale: ${count.toLocaleString('en-US')} bodies poured into the arena stay finite and inside it, and a fired ball moves the pile`, async (device) => {
    const quiet = await run(device, count, SETTLE + AFTER, false);
    const shot = await run(device, count, SETTLE + AFTER, true);
    for (const [name, s] of [['no ball', quiet], ['ball fired', shot]] as const) {
      console.log(`showcase-scale ${count}, ${name}: farthest ${s.reach.toFixed(2)} of ${s.half.toFixed(2)} m, lowest y ${s.lowest.toFixed(3)}, ${s.stepMs.toFixed(2)} ms a step (with a wait for the GPU every ${AWAIT}), ${s.held} steps held`);
      invariants(s, `${count} ${name}`);
    }
    console.log(`showcase-scale ${count}: bodies within ${NEAR} m of the aim moving faster than ${FAST} m/s ${LOOK - SETTLE} steps after the shot: ${shot.stirred} with a ball, ${quiet.stirred} without`);
    assert.ok(shot.ball && shot.ball[1] > 0, 'the ball is in the world');
    assert.ok(shot.stirred >= 20 && shot.stirred > 10 * Math.max(quiet.stirred, 1), `the ball stirred ${shot.stirred} bodies against ${quiet.stirred} without it`);
  });
}

gpuTest("showcase-scale: the slider's largest count, as this device allows it, builds and runs", async (device) => {
  const clamp = clampCount(COUNTS.max, device.limits);
  console.log(`showcase-scale: ${COUNTS.max.toLocaleString('en-US')} asked, ${clamp.count.toLocaleString('en-US')} built${clamp.reason ? ` (${clamp.reason})` : ''}`);
  const s = await run(device, clamp.count, SETTLE, false);
  console.log(`showcase-scale ${clamp.count}: farthest ${s.reach.toFixed(2)} of ${s.half.toFixed(2)} m, lowest y ${s.lowest.toFixed(3)}, ${s.stepMs.toFixed(1)} ms a step (with a wait for the GPU every ${AWAIT}), ${s.held} steps held`);
  invariants(s, `${clamp.count}`);
});
