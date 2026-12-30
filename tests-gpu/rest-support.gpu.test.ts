// World `startAtRestHeldUp` (2026-12-29, STE-4395; src/avbd3d/gpu/wgsl-rest-support.ts; docs/FINDINGS.md 2026-12-29
// "Touching boxes hang in the air"): a slow body starts at rest only while its contacts carry half its weight. Headless
// on Dawn, M4 Max only.
//
// Bounds, set 2026-12-29 after the probes in FINDINGS had been read (the ring 0.98-1.00 of free fall with it and from
// 0.01 without; the tall ring standing 30 s):
//   1. A ring of 144 touching 1 m boxes, six courses, let go in empty space for 2 s at 240 Hz on Earth and at 60 Hz on
//      the Moon: every box falls within 3% of g·t²/2.
//   2. The same with the default: some box falls under half of it. This is the defect, pinned so that a change of the
//      default shows here.
//   3. A stack of eight boxes on a floor, Earth at 60 and 240 Hz and the Moon at 60 Hz, 4 iterations, 10 s: no box
//      moves over 1 cm sideways.
//   4. What the rest start is for: a 40-course ring of 9,840 bricks at 4 iterations has none moved over 0.5 m at step
//      600 (with the rest start off 6,142 are: FINDINGS 2026-12-08).
//   5. 'loose' (2026-12-30) meets 1, 3 and 4 with the same bounds, and a chain hanging from ball joints, which no
//      contact touches, moves exactly as with the default, bit for bit, while `true` moves it elsewhere.

import assert from 'node:assert/strict';
import { BODY_FLOATS, B_SIZE } from '../src/avbd3d/gpu/layout.ts';
import { GpuSolver3D } from '../src/avbd3d/gpu/solver.ts';
import { brickRing } from '../src/avbd3d/bench-scenes.ts';
import { Solver } from '../src/avbd3d/ref/solver.ts';
import { World } from '../src/lib/index.ts';
import { gpuTest } from './device.ts';

const CASES = [[9.81, 240], [1.62, 60]] as const;

/** The least and greatest fall of the ring's boxes in 2 s, as shares of g·t²/2. */
async function ringFall(device: GPUDevice, g: number, hz: number, startAtRestHeldUp: boolean | 'loose'): Promise<[number, number]> {
  const world = await World.create({ device, maxBodies: 160, dt: 1 / hz, gravity: [0, -g, 0], startAtRestHeldUp });
  try {
    const boxes = [];
    for (let y = 0; y < 6; y++) for (let j = 0; j < 24; j++) {
      const a = (y / 2 + j) * Math.PI / 12;
      boxes.push(world.addBox({ size: [1, 1, 1], position: [4.96 * Math.sin(a), y, 4.96 * Math.cos(a)], rotation: [0, Math.sin(a / 2), 0, Math.cos(a / 2)] })!);
    }
    const start = boxes.map((b) => b.position[1]);
    for (let s = 1; s <= 2 * hz; s++) { world.step(); if (s % 8 === 0) await world.read(); }
    await world.read();
    if (world.error) throw world.error;
    const fell = boxes.map((b, i) => (start[i] - b.position[1]) / (0.5 * g * 4));
    return [Math.min(...fell), Math.max(...fell)];
  } finally {
    world.destroy();
  }
}

for (const [g, hz] of CASES) {
  gpuTest(`touching boxes let go fall freely with startAtRestHeldUp, g ${g} at ${hz} Hz`, async (device) => {
    const [least, most] = await ringFall(device, g, hz, true);
    const [held] = await ringFall(device, g, hz, false);
    const loose = await ringFall(device, g, hz, 'loose');
    assert.ok(loose[0] > 0.97 && loose[1] < 1.03, `'loose': ${loose}`);
    console.log(`g ${g}, ${hz} Hz: ${least.toFixed(3)}-${most.toFixed(3)} of free fall, loose ${loose[0].toFixed(3)}-${loose[1].toFixed(3)}; default's least ${held.toFixed(3)}`);
    assert.ok(least > 0.97 && most < 1.03, `${least}-${most}`);
    assert.ok(held < 0.5, `the default holds a box up: ${held}`);
  });
}

gpuTest('a resting stack stands with startAtRestHeldUp', async (device) => {
  for (const startAtRestHeldUp of [true, 'loose'] as const) for (const [g, hz] of [[9.81, 60], ...CASES] as const) {
    const world = await World.create({ device, maxBodies: 16, dt: 1 / hz, gravity: [0, -g, 0], iterations: 4, startAtRestHeldUp });
    try {
      world.addBox({ size: [20, 1, 20], position: [0, -0.5, 0], fixed: true });
      const boxes = Array.from({ length: 8 }, (_, y) => world.addBox({ size: [1, 1, 1], position: [0, y + 0.5, 0] })!);
      for (let s = 1; s <= 10 * hz; s++) { world.step(); if (s % 16 === 0) await world.read(); }
      await world.read();
      if (world.error) throw world.error;
      const sideways = Math.max(...boxes.map((b) => Math.hypot(b.position[0], b.position[2])));
      console.log(`stack of eight, ${startAtRestHeldUp}, g ${g}, ${hz} Hz, 4 iterations: ${(1000 * sideways).toFixed(3)} mm sideways after 10 s, top at ${boxes[7].position[1].toFixed(3)} m`);
      assert.ok(sideways < 0.01 && boxes[7].position[1] > 7.3, `${sideways}`);
    } finally {
      world.destroy();
    }
  }
});

gpuTest("'loose' leaves what hangs from joints alone", async (device) => {
  const hang = async (startAtRestHeldUp: boolean | 'loose') => {
    const world = await World.create({ device, maxBodies: 16, startAtRestHeldUp });
    try {
      let above = world.addBox({ size: [0.2, 0.2, 0.2], position: [0, 6, 0], fixed: true })!;
      const links = Array.from({ length: 6 }, (_, k) => {
        const link = world.addBox({ size: [0.5, 0.1, 0.1], position: [0.25 + 0.5 * k, 6, 0] })!;
        world.addJoint(above, link, { type: 'ball', anchorA: [k ? 0.25 : 0, 0, 0], anchorB: [-0.25, 0, 0] });
        return above = link;
      });
      for (let s = 1; s <= 900; s++) { world.step(); if (s % 16 === 0) await world.read(); }
      await world.read();
      if (world.error) throw world.error;
      return links.flatMap((l) => [...l.position]);
    } finally {
      world.destroy();
    }
  };
  const plain = await hang(false);
  assert.ok(plain.every(Number.isFinite));
  assert.deepEqual(await hang('loose'), plain);
  assert.notDeepEqual(await hang(true), plain);
});

for (const startAtRestHeldUp of [true, 'loose'] as const) gpuTest(`a 40-course ring stands at 4 iterations with startAtRestHeldUp ${startAtRestHeldUp}`, async (device) => {
  const ref = new Solver();
  brickRing(ref, 40, 40, 4, 1);
  const ball = ref.bodies[ref.bodies.length - 1];
  ball.velocityLin.fill(0);
  ball.velocityAng.fill(0);
  ball.positionLin[0] += 1000;
  ball.initialLin[0] += 1000;
  const solver = new GpuSolver3D(device, ref, { startAtRestHeldUp });
  solver.params.iterations = 4;
  try {
    const start = await solver.readBodies();
    for (let s = 1; s <= 600; s++) {
      solver.step();
      if (s % 10 === 0) solver.adapt(await solver.readCounters());
    }
    const end = await solver.readBodies();
    let bricks = 0, down = 0;
    for (let o = 0; o < ref.bodies.length * BODY_FLOATS; o += BODY_FLOATS) {
      if (!(start[o + B_SIZE + 3] > 0) || Math.abs(start[o]) > 500) continue;
      bricks++;
      if (!(Math.hypot(end[o] - start[o], end[o + 1] - start[o + 1]) <= 0.5)) down++;
    }
    console.log(`40-course ring, ${startAtRestHeldUp}: ${down} of ${bricks} bricks moved over 0.5 m by step 600`);
    assert.equal(bricks, 9840);
    assert.equal(down, 0);
  } finally {
    solver.destroy();
  }
});
