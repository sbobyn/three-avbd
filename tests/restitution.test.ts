import assert from 'node:assert/strict';
import { test } from 'node:test';
import { Rigid } from '../src/avbd3d/ref/body.ts';
import { Capsule } from '../src/avbd3d/ref/capsule.ts';
import { Joint } from '../src/avbd3d/ref/forces.ts';
import { defaultSleep } from '../src/avbd3d/ref/sleep.ts';
import { Solver } from '../src/avbd3d/ref/solver.ts';
import { energy, tiltedPlank } from './helpers/plank.ts';

function scene(e: number, hz = 60) {
  const s = new Solver();
  s.dt = 1 / hz;
  s.gravity = -9.81;
  new Rigid(s, [40, 40, 1], 0, 0.5, [0, 0, -0.5]).restitution = e;
  return s;
}

const ball = (s: Solver, x: number, z: number) => new Capsule(s, 0.5, 0, 1, 0.5, [x, 0, z]);

for (const shape of ['sphere', 'box']) test(shape + ' drops and ten elastic bounces', () => {
  let worst = 0, peak = 0;
  const failures = [];
  for (const hz of [60, 120]) for (const h of [0.5, 1, 2, 5]) for (const e of [0, 0.3, 0.5, 0.7, 0.9, 1]) {
    const s = scene(e, hz);
    const b = shape === 'sphere' ? ball(s, 0, h + 0.5) : new Rigid(s, [1, 1, 1], 1, 0.5, [0, 0, h + 0.5]);
    b.restitution = e;
    let apex = -Infinity, hits = 0, maxEnergy = 0;
    for (let i = 0; i < hz * (e === 1 ? 25 : 3); i++) {
      const before = b.velocityLin[2];
      s.step();
      const z = b.positionLin[2] - 0.5, v = b.velocityLin[2];
      const kinetic = b.velocityLin.reduce((sum, x, k) => sum + x*x + b.moment[k] / b.mass * b.velocityAng[k] ** 2, 0);
      maxEnergy = Math.max(maxEnergy, (z + kinetic / 19.62) / h);
      if (before < 0 && v > 0) hits++;
      if (hits === 1) apex = Math.max(apex, z);
      if (hits >= (e === 1 ? 10 : 1) && v <= 0) break;
    }
    const error = e ? Math.abs(apex / (e * e * h) - 1) : Math.max(0, apex);
    worst = Math.max(worst, error);
    if (e === 1) peak = Math.max(peak, maxEnergy);
    if (!(error <= (e ? 0.05 : 0)) || (e === 1 && !(maxEnergy <= 1.01 && hits >= 10))) failures.push({ hz, h, e, hits, apex, maxEnergy });
  }
  console.log(shape, { worst, peak });
  assert.deepEqual(failures, []);
});

test('equal free spheres swap velocities and conserve momentum', () => {
  const s = new Solver();
  s.gravity = 0;
  const a = ball(s, 0, 0), b = ball(s, 1, 0);
  a.velocityLin[0] = 3; b.velocityLin[0] = -1;
  a.restitution = b.restitution = 1;
  s.step();
  const x = a.velocityLin[0], y = b.velocityLin[0];
  console.log('head on', x, y);
  assert.ok(Math.abs(x + 1) < 1e-9 && Math.abs(y - 3) < 1e-9 && Math.abs(x + y - 2) <= 0.002);
});

test('one in and one out through five suspended balls', () => {
  const s = new Solver();
  const balls = Array.from({ length: 5 }, (_, i) => {
    const b = ball(s, i, 0);
    b.restitution = 1;
    new Joint(s, null, b, [i, 0, 4], [0, 0, 4]);
    return b;
  });
  balls[0].velocityLin[0] = 4;
  balls[0].velocityAng[1] = -1;
  s.step();
  const speeds = balls.map(b => Math.hypot(...b.velocityLin) / 4);
  console.log('cradle', speeds);
  assert.ok(balls[4].velocityLin[0] >= 3.6 && speeds.slice(0, 4).every(v => v < 0.1));
});

test('ten touching boxes settle as quietly as the zero control without sleep', () => {
  function stack(e: number) {
    const s = scene(e);
    const boxes = Array.from({ length: 10 }, (_, i) => new Rigid(s, [1, 1, 1], 1, 0.5, [0, 0, i + 0.5]));
    for (const b of boxes) b.restitution = e;
    let peak = 0;
    for (let i = 0; i < 600; i++) {
      s.step();
      if (i >= 480) for (const b of boxes) peak = Math.max(peak, Math.hypot(...b.velocityLin, ...b.velocityAng));
    }
    assert.ok(boxes[9].positionLin[2] > 9);
    return peak;
  }
  const base = stack(0), bounce = stack(0.5);
  console.log('stack', base, bounce);
  assert.ok(bounce <= base);
});

test('a ball that meets a sleeping row passes its speed on to the last one', () => {
  const s = scene(1);
  s.gravity = 0;
  s.sleep = defaultSleep();
  const balls = [-8, 0, 1, 2].map((x) => new Capsule(s, 0.5, 0, 1, 0, [x, 0, 10]));
  for (const b of balls) b.restitution = 1;
  balls[0].velocityLin[0] = 4;
  for (let i = 0; i < 95; i++) s.step();
  assert.ok(balls.slice(1).every((b) => b.sleeping), 'the row is asleep when it comes');
  for (let i = 0; i < 25; i++) s.step();
  const speeds = balls.map((b) => b.velocityLin[0]);
  console.log('sleeping row', speeds);
  assert.ok(speeds.slice(0, 3).every((v) => Math.abs(v) < 0.04) && Math.abs(speeds[3] - 4) < 0.04);
});

test('a seeded falling pile of 200 bouncy boxes sleeps', () => {
  const s = scene(0.5);
  s.sleep = defaultSleep();
  let seed = 1;
  const rnd = () => ((seed = (seed * 1664525 + 1013904223) >>> 0) / 2 ** 32) * 2 - 1;
  const boxes = Array.from({ length: 200 }, (_, i) => {
    const a = 0.3 * rnd();
    const b = new Rigid(s, [0.8 + 0.2 * rnd(), 0.8 + 0.2 * rnd(), 0.6], 1, 0.5, [i % 5 * 0.9 + 0.1 * rnd(), Math.floor(i / 5) % 5 * 0.9 + 0.1 * rnd(), 0.5 + Math.floor(i / 25) * 0.7]);
    b.positionAng.set([0, 0, Math.sin(a / 2), Math.cos(a / 2)]);
    b.restitution = 0.5;
    return b;
  });
  let step = 0;
  while (step < 1200 && !boxes.every(b => b.sleeping)) { s.step(); step++; }
  console.log('pile', step, boxes.filter(b => b.sleeping).length);
  assert.ok(boxes.every(b => b.sleeping));
});

test('a tilted plank keeps its energy in an elastic hit, with the moments about its own axes', () => {
  for (const bodyFrameInertia of [true, false]) {
    const s = scene(1);
    s.gravity = 0;
    s.bodyFrameInertia = bodyFrameInertia;
    s.bodies[0].friction = 0;
    const plank = tiltedPlank(s);
    const before = energy(plank);
    for (let i = 0; i < 60 && !(plank.velocityLin[2] > -3.9); i++) s.step();
    const kept = energy(plank) / before;
    console.log('plank', { bodyFrameInertia, kept, spin: Math.hypot(...plank.velocityAng) });
    assert.ok(Math.hypot(...plank.velocityAng) > 1, 'it hit, and turns');
    // World axes (the solver's default) hold the energy only for a cube or a sphere: the reason for bodyFrameInertia
    if (bodyFrameInertia) assert.ok(Math.abs(kept - 1) < 0.01, String(kept));
  }
});

test('a tumbling plank bouncing for 10 s at 60 Hz never builds up energy', () => {
  for (const mu of [0, 0.5]) for (let k = 0; k < 3; k++) {
    const s = scene(1);
    s.bodyFrameInertia = true;
    s.bodies[0].friction = mu;
    const plank = tiltedPlank(s);
    plank.friction = mu;
    plank.positionLin[2] = 2 + 0.17 * k;
    const total = () => energy(plank) + plank.mass * 9.81 * plank.positionLin[2];
    const start = total();
    let peak = 0;
    for (let i = 0; i < 600; i++) { s.step(); peak = Math.max(peak, total() / start); }
    console.log('tumbling', { mu, k, peak, left: total() / start });
    assert.ok(peak < 1 + 1e-9, `${mu} ${k}: ${peak}`);
  }
});
