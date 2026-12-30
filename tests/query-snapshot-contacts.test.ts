// QuerySnapshot.contacts and poseOf (STE-3787): every near solid with its gap, point and direction, against the brute-force
// reference, and a box made of triangles answering as the box does from outside. CPU only.

import assert from 'node:assert/strict';
import { test } from 'node:test';
import { rng, randomWorld, randomRotation } from './helpers/query-worlds.ts';
import { capsuleWorld } from './helpers/capsule-worlds.ts';
import { oracleOverlap, oraclePoint } from './helpers/capsule-reference.ts';
import { WalkingWorld } from './helpers/walking-worlds.ts';
import { boxMesh } from '../src/queries/scene.ts';
import type { Vec3 } from './helpers/query-reference.ts';

const dist = (a: ArrayLike<number>, b: ArrayLike<number>) => Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);

test('a sphere finds exactly the solids within its margin, with their gaps, points and directions', () => {
  let found = 0, inside = 0;
  for (const seed of [3, 7, 19, 31]) {
    const w = capsuleWorld(seed, { capsules: 20, others: 30 });
    const s = w.snapshot();
    const r = rng(seed);
    for (let k = 0; k < 160; k++) {
      const position: Vec3 = [(r() - 0.5) * 11, (r() - 0.5) * 11, (r() - 0.5) * 11];
      const radius = 0.1 + r() * 0.6, margin = r() * 1.2;
      const { hits, complete } = s.contacts({ type: 'sphere', radius }, { position }, margin);
      assert.ok(complete);
      const want = w.bodies.map((b) => ({ id: b.id, gap: oraclePoint(b, position).distance - radius })).filter((e) => e.gap <= margin);
      assert.deepEqual(new Set(hits.map((h) => h.bodyId)), new Set(want.map((e) => e.id)), `seed ${seed} query ${k}`);
      hits.forEach((h, i) => {
        found++;
        assert.ok(i === 0 || hits[i - 1].distance <= h.distance, 'nearest first');
        assert.ok(Math.abs(Math.hypot(...h.normal) - 1) < 1e-9);
        const { gap } = want.find((e) => e.id === h.bodyId)!;
        // Its centre inside a box or a hull: at least the radius deep. A capsule's own core is its axis, so its depth stays exact
        if (gap <= -radius + 1e-9) { inside++; assert.ok(h.distance <= -radius + 1e-6); return; }
        assert.ok(Math.abs(h.distance - gap) < 1e-7, `gap ${h.distance}, wanted ${gap}`);
        assert.ok(dist(position, [0, 1, 2].map((a) => h.point[a] + h.normal[a] * (h.distance + radius))) < 1e-6, 'the point, the direction and the gap meet at the centre');
      });
    }
  }
  assert.ok(found > 500 && inside > 5, `${found} contacts, ${inside} from inside`);
});

test('a capsule finds what it overlaps at no margin, honours filters and the capacity, and poseOf gives each body back', () => {
  for (const seed of [5, 13]) {
    const w = randomWorld(seed);
    const s = w.snapshot();
    const r = rng(seed);
    for (let k = 0; k < 60; k++) {
      const shape = { type: 'capsule' as const, radius: 0.2 + r() * 0.5, height: r() * 1.5 };
      const pose = { position: [(r() - 0.5) * 12, (r() - 0.5) * 12, (r() - 0.5) * 12] as Vec3, rotation: randomRotation(r) };
      const want = w.bodies.filter((b) => (b.group & 3) !== 0 && b.id !== 4 && oracleOverlap(b, shape, pose.position, pose.rotation).hit).map((b) => b.id);
      const options = { collidesWith: 3, ignore: [w.handles[3]] };
      assert.deepEqual(new Set(s.contacts(shape, pose, 0, options).hits.map((h) => h.bodyId)), new Set(want));
      const one = s.contacts(shape, pose, 5, { ...options, maxResults: 1 });
      assert.ok(one.hits.length === 1 && !one.complete);
    }
    w.handles.forEach((b, i) => {
      const p = s.poseOf(b)!;
      assert.ok(dist(p.position, w.pose.slice(7 * i, 7 * i + 3)) === 0);
    });
    assert.equal(s.poseOf({} as never), null);
    assert.throws(() => s.contacts({ type: 'box', size: [1, 1, 1] } as never, { position: [0, 0, 0] }, 0), RangeError);
    assert.throws(() => s.contacts({ type: 'sphere', radius: 1 }, { position: [0, 0, 0] }, -1), RangeError);
    s.dispose();
    assert.throws(() => s.poseOf(w.handles[0]));
  }
});

test('a box of triangles answers as the box does from outside, and only its front sides', () => {
  const solid = new WalkingWorld(), skin = new WalkingWorld();
  solid.box([2, 1, 3], [0, 0, 0]);
  const m = boxMesh([2, 1, 3]);
  skin.mesh([...m.positions], [...m.indices!]);
  const a = solid.snapshot(), b = skin.snapshot(), r = rng(9);
  let n = 0;
  for (let k = 0; k < 400; k++) {
    const shape = { type: 'capsule' as const, radius: 0.3, height: 1 }, pose = { position: [(r() - 0.5) * 5, (r() - 0.5) * 4, (r() - 0.5) * 6] as Vec3, rotation: randomRotation(r) };
    const [p] = a.contacts(shape, pose, 0.5).hits, [q] = b.contacts(shape, pose, 0.5).hits;
    if (p && p.distance > -0.299) { n++; assert.ok(q && Math.abs(p.distance - q.distance) < 1e-6 && dist(p.normal, q.normal) < 1e-5, `${p.distance} ${q?.distance}`); }
    if (!p) assert.equal(q, undefined);
  }
  assert.ok(n > 60, String(n));
  // From inside, near a face: nothing to stand on
  assert.equal(b.contacts({ type: 'sphere', radius: 0.1 }, { position: [0, 0.3, 0] }, 0.3).hits.length, 0);
});
