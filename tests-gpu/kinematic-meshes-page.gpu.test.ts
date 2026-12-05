// The kinematic meshes page's scene (examples/kinematic-meshes-scene.ts) through the public World API, headless on
// Dawn: a walled tray shuttled by moveTo and a rimmed dish spun by set({ angularVelocity }), both static meshes,
// carrying columns of 0.5 m boxes, half in each. The page itself has not been seen in a browser.
//
// Bounds, stated before this file's first run (after a scratch run of the same scene: 0 lost of 2,000 and of
// 10,000 over 20 s each):
// - At the page's starting count (2,000) and its largest (10,000), each for 20 s (two and a half shuttles; the spin
//   at full speed from 6 s): no box through either pan (first found, at a read every 30 steps, 0.5 m under the pan's
//   surface while 1.5 m or more inside its outline), and at most 1 in 1,000 off a pan (found under its surface
//   nearer the edge: over the wall). Every step that overflowed contact storage was held, and the World has no error.
// - The tray ends where its shuttle puts it (to 1 mm) and the dish has turned as its spin integrates (to 0.01 rad).
// - Restack puts both pans back at rest where they started and every box back at rest where it started.
// - Step time is printed (M4 Max, wall clock, the last 120 steps), not bounded.
//
// The loop waits for the GPU every AWAIT steps (as tests-gpu/compounds-page.gpu.test.ts), so the World's own counter
// readback (every 10 steps) lands and contact storage grows.

import assert from 'node:assert/strict';
import { buildPans, COUNTS, PAN, panHeight, panLayout, type Pan, shuttleAt, spinAt, SPIN, worldOptions } from '../examples/kinematic-meshes-scene.ts';
import { type Quat, type Vec3, World } from '../src/lib/index.ts';
import { gpuTest } from './device.ts';

const AWAIT = 10; // steps submitted between waits for the GPU
const READ = 30; // steps between reads for lost boxes
const TIMED = 120; // the last steps, timed
const STEPS = 1200; // 20 s
const UNDER = 0.5; // m under a pan's surface: lost
const EDGE = 1.5; // m inside a pan's outline: through rather than off
const OFF = 1 / 1000; // the bound on boxes off a pan, of the count

const conj = (q: Quat): Quat => [-q[0], -q[1], -q[2], q[3]];
function rotate(q: Quat, v: Vec3): Vec3 {
  const [x, y, z, w] = q;
  const t = [2 * (y * v[2] - z * v[1]), 2 * (z * v[0] - x * v[2]), 2 * (x * v[1] - y * v[0])];
  return [v[0] + w * t[0] + y * t[2] - z * t[1], v[1] + w * t[1] + z * t[0] - x * t[2], v[2] + w * t[2] + x * t[1] - y * t[0]];
}

async function run(device: GPUDevice, count: number) {
  const world = await World.create({ device, ...worldOptions(panLayout(count)) });
  try {
    const scene = buildPans(world, count);
    scene.fill();
    assert.equal(scene.boxes.length, count);
    const { half } = scene.layout;
    const starts = { tray: scene.pans.tray.position, dish: scene.pans.dish.position };
    const boxStarts = scene.boxes.map((b) => b.position);
    const through = new Set<number>(), off = new Set<number>();
    const check = () => {
      for (const pan of ['tray', 'dish'] as Pan[]) {
        const body = scene.pans[pan], q = conj(body.rotation), c = scene.centers[pan], p = body.position;
        scene.boxes.forEach((b, k) => {
          if (scene.homes[k] !== pan || through.has(k) || off.has(k)) return;
          const l = rotate(q, [b.position[0] - p[0], b.position[1] - p[1], b.position[2] - p[2]]);
          const x = l[0] + c[0], y = l[1] + c[1], z = l[2] + c[2];
          if (!b.position.every(Number.isFinite)) { through.add(k); return; }
          if (y >= panHeight(pan, half, x, z) - UNDER) return;
          (Math.max(Math.abs(x), Math.abs(z)) <= half + PAN.wall - EDGE ? through : off).add(k);
        });
      }
    };
    let timed = 0;
    for (let step = 1; step <= STEPS; step++) {
      if (step === STEPS - TIMED + 1) {
        await device.queue.onSubmittedWorkDone();
        timed = -performance.now();
      }
      scene.drive(step);
      world.step();
      if (step % AWAIT === 0) await device.queue.onSubmittedWorkDone();
      if (step % READ === 0) {
        await world.read();
        check();
      }
    }
    timed += performance.now();
    await world.read();
    check();
    assert.equal(world.error, null);
    const { heldSteps, overflowSteps } = await world.readContactStorage();
    // Where the drives put the pans: the shuttle's offset, and the spin integrated step by step
    const tray = scene.pans.tray.position[2] - starts.tray[2] - shuttleAt(STEPS * world.dt);
    let turned = 0;
    for (let s = 1; s <= STEPS; s++) turned += spinAt(Math.min(s * world.dt, SPIN.ramp + world.dt)) * world.dt;
    const q = scene.pans.dish.rotation;
    const angle = 2 * Math.atan2(q[1], q[3]);
    const wrapped = Math.atan2(Math.sin(angle - turned), Math.cos(angle - turned));
    // Restack: everything back at rest where it started
    scene.restack();
    await world.read();
    const still = (v: readonly number[]) => v.every((x) => x === 0);
    const pansBack = (['tray', 'dish'] as Pan[]).every((pan) => scene.pans[pan].position.every((v, a) => Math.abs(v - starts[pan][a]) < 1e-6) && still(scene.pans[pan].velocity) && still(scene.pans[pan].angularVelocity));
    const boxesBack = scene.boxes.filter((b, k) => still(b.velocity) && still(b.angularVelocity) && b.position.every((v, a) => Math.abs(v - boxStarts[k][a]) < 1e-6)).length;
    return { through: through.size, off: off.size, ms: timed / TIMED, heldSteps, overflowSteps, tray, wrapped, turned, pansBack, boxesBack };
  } finally {
    world.destroy();
  }
}

gpuTest(`kinematic meshes page: ${COUNTS.start.toLocaleString('en-US')} boxes (the page's start) and ${COUNTS.max.toLocaleString('en-US')} (its largest) ride the shuttled tray and the spun dish for 20 s, none through a pan, and restack puts everything back`, async (device) => {
  for (const count of [COUNTS.start, COUNTS.max]) {
    const s = await run(device, count);
    console.log(`kinematic meshes ${count} for 20 s: through ${s.through}, off ${s.off}, ${s.ms.toFixed(2)} ms a step over the last ${TIMED} (M4 Max, wall clock), overflowed ${s.overflowSteps} steps (held ${s.heldSteps}); tray ${(s.tray * 1000).toFixed(3)} mm from its shuttle, dish ${s.wrapped.toExponential(2)} rad from its spin (turned ${s.turned.toFixed(3)} rad); restacked: pans ${s.pansBack}, boxes at rest ${s.boxesBack}`);
    assert.equal(s.through, 0, `${count}: through a pan`);
    assert.ok(s.off <= count * OFF, `${count}: off a pan ${s.off}`);
    assert.equal(s.heldSteps, s.overflowSteps, `${count}: every overflowing step held`);
    assert.ok(Math.abs(s.tray) < 1e-3, `${count}: tray ${s.tray} m from its shuttle`);
    assert.ok(Math.abs(s.wrapped) < 0.01, `${count}: dish ${s.wrapped} rad from its spin`);
    assert.ok(s.pansBack, `${count}: pans restacked`);
    assert.equal(s.boxesBack, count, `${count}: boxes restacked at rest`);
  }
});
