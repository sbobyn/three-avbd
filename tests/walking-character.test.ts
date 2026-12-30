// The walking character (STE-3787, src/lib/character.ts) against scenes whose answers are known: level ground, seams, slopes,
// stairs, walls, jumps, moving platforms, loose bodies, and random clutter it must never enter. CPU only.

import assert from 'node:assert/strict';
import { test } from 'node:test';
import { WalkingWorld, about, type V } from './helpers/walking-worlds.ts';
import { rng } from './helpers/query-worlds.ts';

const DEG = Math.PI / 180;
const SKIN = 0.02;
const near = (a: number, b: number, by: number, what: string) => assert.ok(Math.abs(a - b) <= by, `${what}: ${a}, wanted ${b} within ${by}`);

test('level ground: it covers the speed asked for, at one height, on one box, on tiles and on triangles', () => {
  const grounds: Record<string, (w: WalkingWorld) => void> = {
    box: (w) => w.box([40, 1, 40], [0, -0.5, 0]),
    tiles: (w) => { for (let x = -3; x < 10; x++) for (let z = -3; z < 10; z++) w.box([1, 1, 1], [x, -0.5, z]); },
    triangles: (w) => {
      const p: number[] = [], t: number[] = [], n = 26;
      for (let i = 0; i <= n; i++) for (let j = 0; j <= n; j++) p.push(i * 0.5 - 3, 0, j * 0.5 - 3);
      for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) { const a = i * (n + 1) + j; t.push(a, a + 1, a + n + 2, a, a + n + 2, a + n + 1); }
      w.mesh(p, t);
    },
  };
  for (const [name, ground] of Object.entries(grounds)) {
    const w = new WalkingWorld();
    ground(w);
    const who = w.walker();
    let low = Infinity, high = -Infinity;
    w.run(who, 120, { walk: [3, 0, 1] }, () => { low = Math.min(low, who.position[1]); high = Math.max(high, who.position[1]); assert.equal(who.ground, 'ground', name); });
    near(who.position[0], 6, 0.06, `${name}: x`);
    near(who.position[2], 2, 0.02, `${name}: z`);
    assert.ok(high - low < 1e-3 && Math.abs(low - SKIN) < 2e-3, `${name}: heights ${low} to ${high}`);
  }
});

test('slopes: up and down at the speed asked for, still when told to stand, a wall past the limit, a slide when dropped on one', () => {
  for (const angle of [15, 30, 45]) for (const way of [1, -1]) {
    const w = new WalkingWorld();
    w.box([60, 1, 20], [0, 0, 0], about(2, angle * DEG));
    const top = (x: number) => x * Math.tan(angle * DEG) + 0.5 / Math.cos(angle * DEG);
    const lift = 0.3 / Math.cos(angle * DEG) - 0.3 + SKIN / Math.cos(angle * DEG);
    const who = w.walker({ position: [0, top(0) + lift + 0.005, 0] });
    w.run(who, 10);
    const from = who.position;
    w.run(who, 60, { walk: [2 * way, 0, 0] }, () => assert.equal(who.ground, 'ground', `${angle} ${way}`));
    const gone = Math.hypot(...who.position.map((v, a) => v - from[a]));
    near(gone, 2, 0.05, `${angle}° ${way > 0 ? 'up' : 'down'}: along the slope`);
    near(who.position[2], from[2], 1e-3, 'sideways');
    const rest = who.position;
    w.run(who, 120);
    assert.ok(Math.hypot(...who.position.map((v, a) => v - rest[a])) < 1e-3, `${angle}°: standing still`);
  }
  // 60 degrees: walked into from level ground, then dropped onto
  const w = new WalkingWorld();
  w.box([40, 1, 20], [-20, -0.5, 0]);
  w.box([40, 1, 20], [Math.cos(60 * DEG) * 20 + Math.sin(60 * DEG) * 0.5, Math.sin(60 * DEG) * 20 - Math.cos(60 * DEG) * 0.5, 0], about(2, 60 * DEG));
  const who = w.walker({ position: [-2, SKIN, 0] });
  w.run(who, 240, { walk: [3, 0, 0] });
  assert.ok(who.position[1] < 0.1, `60°: it climbed to ${who.position[1]}`);
  who.teleport([3, 8, 0]);
  let steep = 0;
  w.run(who, 240, { walk: [3, 0, 0] }, () => { if (who.ground === 'steep') steep++; });
  assert.ok(steep > 10, `it slid for ${steep} steps`);
  near(who.position[1], SKIN, 0.03, '60°: back down on the level');
});

test('stairs: up and down without leaving the ground or slowing by more than a tenth; a step too high stops it', () => {
  const flight = (rise: number, tread: number) => {
    const w = new WalkingWorld();
    w.box([20, 1, 6], [-10, -0.5, 0]);
    for (let k = 1; k <= 10; k++) w.box([tread, k * rise, 6], [(k - 0.5) * tread, (k * rise) / 2, 0]);
    w.box([20, 10 * rise, 6], [10 * tread + 10, 5 * rise, 0]);
    return w;
  };
  for (const [rise, tread] of [[0.17, 0.29], [0.3, 0.4], [0.33, 0.25]]) {
    const w = flight(rise, tread);
    const who = w.walker({ position: [-1, SKIN, 0] });
    const long = 10 * tread + 2;
    const lost: number[] = [];
    let steps = 0;
    w.run(who, 600, () => (who.position[0] < long - 1 ? { walk: [2, 0, 0] } : {}), (k) => { if (who.position[0] < long - 1) steps = k + 1; if (who.ground !== 'ground') lost.push(k); });
    near(who.position[1], 10 * rise + SKIN, 0.01, `${rise} m steps: at the top`);
    assert.equal(lost.length, 0, `${rise} m steps up: off the ground at ${lost.slice(0, 5)}`);
    const slower = (steps * w.dt * 2) / long;
    assert.ok(slower < 1.1, `${rise} m steps up take ${slower.toFixed(3)} times as long as level ground`);
    w.run(who, 600, () => (who.position[0] > -1 ? { walk: [-2, 0, 0] } : {}), (k) => { if (who.ground !== 'ground') lost.push(k); });
    near(who.position[1], SKIN, 0.01, `${rise} m steps: back at the bottom`);
    assert.equal(lost.length, 0, `${rise} m steps down: off the ground at ${lost.slice(0, 5)}`);
  }
  const w = flight(0.45, 0.4);
  const who = w.walker({ position: [-1, SKIN, 0] });
  w.run(who, 240, { walk: [3, 0, 0] });
  assert.ok(who.position[1] < 0.05, `0.45 m steps: it climbed to ${who.position[1]}`);
});

test('walls: along one at the speed left, still in a corner, and never up a step with no headroom', () => {
  const w = new WalkingWorld();
  w.box([40, 1, 40], [0, -0.5, 0]);
  w.box([1, 4, 40], [2.5, 2, 0]);
  w.box([40, 4, 1], [0, 2, 8.5]);
  const who = w.walker();
  w.run(who, 60, { walk: [3, 0, 3] });
  const z = who.position[2];
  w.run(who, 60, { walk: [3, 0, 3] });
  near(who.position[2] - z, 3, 0.05, 'along the wall');
  near(who.position[0], 2 - 0.3 - SKIN, 2e-3, 'its gap from the wall');
  w.run(who, 120, { walk: [3, 0, 3] });
  let moved = 0;
  let last = who.position;
  w.run(who, 60, { walk: [3, 0, 2] }, () => { moved = Math.max(moved, Math.hypot(...who.position.map((v, a) => v - last[a]))); last = who.position; });
  assert.ok(moved < 1e-4, `in the corner it moves ${moved} m a step`);

  const low = new WalkingWorld();
  low.box([40, 1, 40], [0, -0.5, 0]);
  low.box([10, 0.3, 10], [6, 0.15, 0]);
  low.box([10, 1, 10], [6, 2.5, 0]);
  const tall = low.walker({ height: 1.8 });
  low.run(tall, 120, { walk: [2, 0, 0] });
  assert.ok(tall.position[0] < 1 && tall.position[1] < 0.05, `under a 1.7 m gap: ${tall.position}`);
});

test('jumping: the height of a thrown ball, the speed of what it left, and a ceiling stops it', () => {
  const w = new WalkingWorld();
  w.box([80, 1, 40], [0, -0.5, 0]);
  const who = w.walker();
  w.run(who, 5, { walk: [2, 0, 0] });
  let top = 0;
  const x = who.position[0];
  w.run(who, 90, (k) => ({ walk: [2, 0, 0], jump: k === 0 ? 5 : 0 }), () => { top = Math.max(top, who.position[1]); });
  near(top - SKIN, 25 / (2 * 9.81), 0.05, 'the top of the jump');
  near(who.position[0] - x, 3, 0.03, 'level speed through the jump');
  assert.equal(who.ground, 'ground');
  w.box([80, 1, 40], [0, 2.5, 0]);
  top = 0;
  w.run(who, 60, (k) => ({ jump: k === 0 ? 5 : 0 }), () => { top = Math.max(top, who.position[1]); });
  near(top, 0.2 - SKIN, 5e-3, 'under a 2 m ceiling');
  near(who.position[1], SKIN, 5e-3, 'and down again');
});

test('platforms: carried along, up, down and round, and off with their speed', () => {
  const w = new WalkingWorld();
  const deck = w.box([4, 0.5, 4], [0, -0.25, 0]);
  const who = w.walker({ position: [1, SKIN, 0] });
  const at = (t: number): V => [2 * Math.sin(t), -0.25 + 0.8 * Math.sin(1.3 * t), 1.5 * t];
  let turned = 0;
  let worst = 0;
  w.run(who, 180, {}, (k) => {
    turned += who.turned;
    const t = k * w.dt, p = at(t), a = 0.5 * t;
    const want = [p[0] + Math.cos(a), p[1] + 0.25 + SKIN, p[2] - Math.sin(a)];
    worst = Math.max(worst, Math.hypot(...who.position.map((v, i) => v - want[i])));
    assert.equal(who.ground, 'ground', `step ${k}`);
  }, (k) => { deck.position = at(k * w.dt); deck.rotation = about(1, 0.5 * k * w.dt); });
  assert.ok(worst < 0.01, `farthest from its place on the deck: ${worst}`);
  near(turned, 0.5 * 179 * w.dt, 1e-6, 'turned with it');
  const z = who.position[2];
  w.run(who, 30, (k) => ({ jump: k === 0 ? 4 : 0 }), undefined, (k) => { deck.position = k ? [0, -50, 0] : at(180 * w.dt); });
  near(who.position[2] - z, 0.75, 0.05, 'its speed after leaving');
});

test('loose bodies: it pushes with the force it has and no faster than it walks, and weighs on what it stands on', () => {
  const w = new WalkingWorld();
  w.box([40, 1, 40], [0, -0.5, 0]);
  const crate = w.box([1, 1, 1], [0.84, 0.5, 0], [0, 0, 0, 1], 200);
  const who = w.walker();
  w.run(who, 10, { walk: [2, 0, 0] });
  const pushes = crate.impulses.length;
  assert.ok(pushes > 5);
  near(crate.impulses[0].impulse[0], 500 / 60, 1e-6, 'its push');
  near(Math.hypot(crate.impulses[0].impulse[1], crate.impulses[0].impulse[2]), 0, 1e-9, 'level and straight');
  (crate.body as unknown as { velocity: V }).velocity = [2, 0, 0];
  w.run(who, 1, { walk: [2, 0, 0] });
  assert.equal(crate.impulses.length, pushes, 'none once it moves as fast');
  const plank = w.box([1, 0.1, 1], [-5, 0.05, 0], [0, 0, 0, 1], 40);
  const feather = w.box([1, 0.1, 1], [-8, 0.05, 0], [0, 0, 0, 1], 1);
  who.teleport([-5, 0.1 + SKIN, 0]);
  w.run(who, 3);
  near(plank.impulses.at(-1)!.impulse[1], (-75 * 9.81) / 60, 1e-6, 'its weight');
  who.teleport([-8, 0.1 + SKIN, 0]);
  w.run(who, 3);
  near(feather.impulses.at(-1)!.impulse[1], (-10 * 9.81) / 60, 1e-6, 'ten times the weight of something light');
});

test('clutter: 20 walks through random boxes never end inside one, and none is thrown', () => {
  let deepest = 0, fastest = 0, steps = 0, time = 0;
  for (let seed = 1; seed <= 20; seed++) {
    const r = rng(seed);
    const w = new WalkingWorld();
    w.box([60, 1, 60], [0, -0.5, 0]);
    for (let k = 0; k < 120; k++) w.box([0.2 + r() * 2, 0.1 + r() * 1.5, 0.2 + r() * 2], [(r() - 0.5) * 16, r() * 1.2, (r() - 0.5) * 16], (() => { const q = [r() - 0.5, r() - 0.5, r() - 0.5, r()]; const l = Math.hypot(...q); return q.map((v) => v / l) as [number, number, number, number]; })());
    const who = w.walker({ position: [0, 4, 0] });
    const s = w.snapshot();
    let a = 0;
    for (let k = 0; k < 600; k++) {
      if (k % 40 === 0) a = r() * 2 * Math.PI;
      const from = who.position;
      const t0 = performance.now();
      who.step(s, w.dt, { walk: [4 * Math.cos(a), 0, 4 * Math.sin(a)], jump: k % 90 === 0 ? 5 : 0 });
      time += performance.now() - t0;
      steps++;
      const c = who.position;
      const [hit] = s.contacts({ type: 'capsule', radius: 0.3, height: 1.2 }, { position: [c[0], c[1] + 0.9, c[2]] }, 0).hits;
      if (k > 60) {
        deepest = Math.min(deepest, hit?.distance ?? 0);
        fastest = Math.max(fastest, Math.hypot(...c.map((v, i) => v - from[i])) / w.dt);
      }
    }
  }
  console.log('clutter', { deepest, fastest, msPerStep: time / steps });
  assert.ok(deepest > -0.005, `inside a box by ${-deepest} m`);
  assert.ok(fastest < 25, `moved at ${fastest} m/s`);
});
