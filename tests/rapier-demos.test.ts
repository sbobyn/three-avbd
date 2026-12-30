// The Rapier demo page's CPU side (examples/rapier-demos-scenes.ts, -rapier.ts, -pace.ts): each scene has the bodies and
// joints of Rapier's demo at its own size, and Rapier runs it. Both engines together: tests-gpu/rapier-demos.gpu.test.ts.
import assert from 'node:assert/strict';
import { test } from 'node:test';
import { Pace } from '../examples/rapier-demos-pace.ts';
import { RapierSide } from '../examples/rapier-demos-rapier.ts';
import { demo, DEMOS } from '../examples/rapier-demos-scenes.ts';
import { ENTRIES } from '../src/gallery/catalog.ts';

// [bodies that move, joints] at Rapier's own size, worked out from the loops of its examples3d sources at 475caa3
const sum = (n: number, f: (i: number) => number) => Array.from({ length: n }, (_, i) => f(i)).reduce((a, b) => a + b, 0);
const sheetJoints = (n: number) => 2 * n * (n - 1);
const KEVA = sum(5, i => { const level = i + 1; return level * [0, 9, 13, 17, 21, 41][level] * (3 * level + 1) + level * level * 4; });
const OWN: Record<string, [number, number]> = {
  keva: [KEVA, 0], platform: [6 ** 3, 0], compound: [15 * 64, 0], groups: [4 * 64, 0], damping: [10, 0], friction: [1, 0],
  restitution: [22, 0], cradle: [5, 5], 'heavy-chain': [16, 16], 'heavy-cube': [4 * 4 + 1, 0],
  'joint-ball': [100 ** 2 - 26, sheetJoints(100)], 'joint-fixed': [500 * (25 - 2), 500 * sheetJoints(5)], 'joint-hinge': [4 * 50 * 40, 4 * 50 * 40],
  'joint-slider': [64 * 50 * 5, 64 * 50 * 5], ropes: [64 * 60, 64 * 60], ragdolls: [125 * 10, 125 * 9], boxes: [1000, 0], balls: [20 * 20 * 19, 0], capsules: [47 * 64, 0],
  stacks: [4 * sum(12, i => (12 - i) ** 2) + 3 * sum(12, i => 12 - i) + 8 * 24, 0], pyramid: [sum(50, i => (50 - i) ** 2), 0],
  'many-pyramids': [40 * 210, 0], washer: [8000, 0], 'joint-grid': [100 * 99, sheetJoints(100)],
};

test('rapier demos: every scene has the bodies and joints of Rapier\'s own demo', () => {
  for (const d of DEMOS) {
    assert.ok(d.counts.includes(d.own) && d.counts.every((c, i) => i === 0 || c > d.counts[i - 1]), `${d.id}: sizes`);
    const stage = d.build(d.own), moving = stage.bodies.filter(b => (b.type ?? 'dynamic') === 'dynamic').length;
    // Domino leaves gaps where a lap closes, so its count comes from the spiral
    if (d.id === 'domino') assert.ok(moving > 3900 && moving < 4000, `domino: ${moving}`);
    else assert.deepEqual([moving, stage.joints.length], OWN[d.id], d.id);
    for (const j of stage.joints) assert.ok(j.a !== j.b && stage.bodies[j.a] && stage.bodies[j.b], `${d.id}: joint ends`);
    for (const j of stage.joints) if (j.type !== 'hinge') {
      // Anchors meet at the start (no scene turns a ball or fixed joint's bodies)
      const [a, b] = [stage.bodies[j.a].at, stage.bodies[j.b].at];
      assert.ok(Math.hypot(...a.map((x, k) => x + j.anchorA[k] - b[k] - j.anchorB[k])) < 1e-6, `${d.id}: anchors apart`);
    }
  }
});

test('rapier demos: Rapier runs every scene at its smallest size', async () => {
  for (const d of DEMOS) {
    const stage = d.build(d.counts[0]), side = await RapierSide.create(stage, { dt: 1 / 60, sleep: true });
    for (let i = 0; i < 20; i++) side.step();
    const poses = new Float32Array(stage.bodies.length * 8);
    side.poses(poses);
    side.destroy();
    assert.ok(poses.every(Number.isFinite), `${d.id}: finite`);
  }
});

test('rapier demos: a side keeps real time while it can, and lets time go when it cannot', () => {
  const pace = new Pace(0.01);
  pace.restart(0);
  assert.equal(pace.due(5), 0);
  assert.equal(pace.due(30), 3);
  for (let i = 0; i < 3; i++) pace.stepped(2, 30);
  assert.equal(pace.due(35), 0);
  assert.equal(pace.ms, 2);
  // A second late: only a tenth of a second is still owed
  assert.equal(pace.due(1030), 10);
  assert.equal(pace.due(1030), 10);
});

test('rapier demos: unknown names are refused', () => { assert.throws(() => demo('nothing')); });

test('rapier demos: the gallery links every one of them', () => {
  const items = ENTRIES.find(e => e.id === 'rapier-demos')!.items!;
  assert.deepEqual(items.map(i => [i.label, i.href]), DEMOS.map(d => [d.name, `./rapier-demos.html?demo=${d.id}`]));
});
