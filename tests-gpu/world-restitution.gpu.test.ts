import assert from 'node:assert/strict';
import { World, type RestitutionCombine } from '../src/lib/index.ts';
import { gpuTest } from './device.ts';

gpuTest('World combines both coefficients, including the average default', async device => {
  const cases: [RestitutionCombine | undefined, number][] = [[undefined, 0.6], ['min', 0.4], ['multiply', 0.32], ['max', 0.8]];
  for (const [restitutionCombine, e] of cases) {
    const w = await World.create({ device, maxBodies: 2, gravity: [0, 0, 0], restitutionCombine });
    try {
      w.addBox({ size: [10, 1, 10], fixed: true, restitution: 0.4 });
      const ball = w.addSphere({ radius: 0.5, position: [0, 1, 0], velocity: [0, -4, 0], restitution: 0.8 })!;
      w.step();
      await w.read();
      assert.ok(Math.abs(ball.velocity[1] - 4 * e) < 1e-5, `${restitutionCombine}: ${ball.velocity[1]}`);
    } finally { w.destroy(); }
  }
});

gpuTest('ten touching boxes are as quiet as the zero control, sleeping off', async device => {
  async function stack(restitution: number) {
    const w = await World.create({ device, maxBodies: 11 });
    try {
      w.addBox({ size: [20, 1, 20], position: [0, -0.5, 0], fixed: true, restitution });
      const boxes = Array.from({ length: 10 }, (_, i) => w.addBox({ size: [1, 1, 1], position: [0, i + 0.5, 0], restitution })!);
      let peak = 0;
      for (let step = 1; step <= 600; step++) {
        w.step();
        if (step > 480 || step % 20 === 0) await w.read();
        if (step > 480) for (const b of boxes) peak = Math.max(peak, Math.hypot(...b.velocity, ...b.angularVelocity));
      }
      assert.ok(boxes[9].position[1] > 9);
      return peak;
    } finally { w.destroy(); }
  }
  const base = await stack(0), bounce = await stack(0.5);
  console.log('stack', { base, bounce });
  assert.ok(bounce <= base);
});

gpuTest('a ball that meets a sleeping row passes its speed on to the last one', async device => {
  // The row hangs still and falls asleep; a sleeping body stands as if fixed in the step that touches it, and the ball
  // must not bounce off it as off a wall
  const w = await World.create({ device, maxBodies: 4, gravity: [0, 0, 0], sleep: true });
  try {
    const balls = [-8, 0, 1, 2].map((x, i) => w.addSphere({ radius: 0.5, position: [x, 0, 0], friction: 0, restitution: 1, velocity: [i ? 0 : 4, 0, 0] })!);
    for (let i = 0; i < 95; i++) w.step();
    await w.readSleep();
    assert.deepEqual(balls.map((b) => b.sleeping), [false, true, true, true]);
    for (let i = 0; i < 25; i++) w.step();
    await w.read();
    const speeds = balls.map((b) => b.velocity[0]);
    console.log('sleeping row', speeds);
    assert.ok(speeds.slice(0, 3).every((v) => Math.abs(v) < 0.04) && Math.abs(speeds[3] - 4) < 0.04);
  } finally { w.destroy(); }
});

gpuTest('200 falling boxes with restitution 0.5 sleep', async device => {
  const w = await World.create({ device, maxBodies: 201, sleep: true });
  try {
    w.addBox({ size: [40, 1, 40], position: [0, -0.5, 0], fixed: true, restitution: 0.5 });
    let seed = 1;
    const rnd = () => ((seed = (seed * 1664525 + 1013904223) >>> 0) / 2 ** 32) * 2 - 1;
    for (let i = 0; i < 200; i++) {
      const a = 0.3 * rnd();
      w.addBox({
        size: [0.8 + 0.2 * rnd(), 0.6, 0.8 + 0.2 * rnd()],
        position: [i % 5 * 0.9 + 0.1 * rnd(), 0.5 + Math.floor(i / 25) * 0.7, Math.floor(i / 5) % 5 * 0.9 + 0.1 * rnd()],
        rotation: [0, Math.sin(a / 2), 0, Math.cos(a / 2)], restitution: 0.5,
      });
    }
    for (let i = 1; i <= 1200; i++) {
      w.step();
      if (i % 10 === 0 && (await w.readSleep()).awake === 0) {
        console.log('200 asleep at', i);
        return;
      }
    }
    assert.fail(JSON.stringify(w.sleepStats));
  } finally { w.destroy(); }
});
