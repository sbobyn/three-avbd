// QuerySnapshot (STE-3344): every query kind against the brute-force reference in
// tests/helpers/query-reference.ts on random worlds of boxes, spheres and hulls, and the contract
// around it (staleness, capacity, handles, filters). CPU only: the GPU side is in
// tests-gpu/query-snapshot.gpu.test.ts.

import assert from 'node:assert/strict';
import { test } from 'node:test';
import { QuerySnapshot, QuerySnapshotDisposedError, QuerySnapshotStaleError, type QueryShape } from '../src/lib/query-snapshot.ts';
import type { Body } from '../src/lib/world.ts';
import { randomRotation, randomUnit, randomWorld, rng, type Quat4 } from './helpers/query-worlds.ts';
import { pointSegmentDistance, refOverlap, refPointDistance, refRay, refSweep, shapeCenters, turn, type RefBody, type RefShape, type Vec3 } from './helpers/query-reference.ts';

const SEEDS = [11, 23, 37, 41, 59, 61, 73, 89];
const add = (a: Vec3, b: Vec3): Vec3 => [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
const mul = (a: Vec3, s: number): Vec3 => [a[0] * s, a[1] * s, a[2] * s];
const dist = (a: ArrayLike<number>, b: ArrayLike<number>) => Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);
const dot = (a: ArrayLike<number>, b: ArrayLike<number>) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];

// A hull's face planes are f32-built and sit up to ~5e-8 off its vertices (the reference intersects the
// vertices' triangles, the snapshot, like the GPU, the planes)
const RAY_TOLERANCE = 1e-8;
const HULL_RAY_TOLERANCE = 5e-7;
const rayTolerance = (b: RefBody) => (b.shape === 'hull' ? HULL_RAY_TOLERANCE : RAY_TOLERANCE);
const CLOSEST_TOLERANCE = 1e-8;
const SWEEP_TOLERANCE = 1e-6;

function randomPoint(r: () => number, spread = 9): Vec3 {
  return [(r() * 2 - 1) * spread, (r() * 2 - 1) * spread, (r() * 2 - 1) * spread];
}

function randomShape(r: () => number, kinds: Array<'sphere' | 'box' | 'capsule'>): RefShape {
  const kind = kinds[Math.floor(r() * kinds.length)];
  if (kind === 'sphere') return { type: 'sphere', radius: 0.2 + r() * 1.6 };
  if (kind === 'box') return { type: 'box', size: [0.4 + r() * 2.5, 0.4 + r() * 2.5, 0.4 + r() * 2.5] };
  return { type: 'capsule', radius: 0.2 + r() * 0.8, height: 0.4 + r() * 2.5 };
}

const filterOf = (mask: number) => (b: RefBody) => (b.group & mask) !== 0;

test('raycast and raycastAll equal brute force on random worlds of boxes, spheres and hulls', () => {
  let rays = 0;
  let hits = 0;
  let inside = 0;
  for (const seed of SEEDS) {
    const w = randomWorld(seed);
    const snap = w.snapshot();
    const r = rng(seed * 7);
    for (let k = 0; k < 200; k++) {
      // Half the rays are aimed at a body, so most of them hit something
      const origin = randomPoint(r, 11);
      const aim = k % 2 ? w.bodies[Math.floor(r() * w.bodies.length)].position : randomPoint(r);
      const toward = [aim[0] - origin[0], aim[1] - origin[1], aim[2] - origin[2]];
      const l = Math.hypot(...toward);
      const dir: Vec3 = l > 1e-6 ? [toward[0] / l, toward[1] / l, toward[2] / l] : randomUnit(r);
      const maxDistance = k % 5 === 0 ? 3 + r() * 6 : undefined;
      const mask = k % 7 === 0 ? 2 : 0xffffffff;
      const reference = w.bodies
        .filter(filterOf(mask))
        .map((b) => ({ b, h: refRay(b, origin, dir, maxDistance ?? Infinity) }))
        .filter((e) => e.h !== null)
        .sort((x, y) => x.h!.t - y.h!.t || x.b.id - y.b.id);
      const hit = snap.raycast({ origin, direction: dir.map((v) => v * 3) as Vec3, maxDistance }, { collidesWith: mask });
      rays++;
      if (!reference.length) {
        assert.equal(hit, null, `seed ${seed} ray ${k}: no hit expected`);
        continue;
      }
      hits++;
      assert.ok(hit, `seed ${seed} ray ${k}: a hit`);
      assert.ok(Math.abs(hit.distance - reference[0].h!.t) <= rayTolerance(reference[0].b), `seed ${seed} ray ${k}: ${hit.distance} vs ${reference[0].h!.t}`);
      const tie = reference.length > 1 && reference[1].h!.t - reference[0].h!.t < 1e-6;
      if (!tie) assert.equal(hit.bodyId, reference[0].b.id);
      if (reference[0].h!.t === 0) {
        inside++;
        assert.ok(dist(hit.normal, [-dir[0], -dir[1], -dir[2]]) < 1e-12, 'inside: normal is -direction');
      } else if (!tie) {
        assert.ok(dot(hit.normal, reference[0].h!.normal) > 1 - 1e-9, `seed ${seed} ray ${k}: normal ${hit.normal} vs ${reference[0].h!.normal}`);
        assert.ok(dist(hit.point, add(origin, mul(dir, hit.distance))) < 1e-9);
      }
      assert.equal(hit.step, snap.step);
      assert.equal(hit.body, w.handles[hit.bodyId - 1]);
      // The list: the same bodies at the same distances, nearest first
      const all = snap.raycastAll({ origin, direction: dir, maxDistance }, { collidesWith: mask });
      assert.equal(all.complete, true);
      assert.equal(all.hits.length, reference.length, `seed ${seed} ray ${k}: all hits`);
      // Hits are sorted by distance: compare each with the reference's, and the sets of bodies
      all.hits.forEach((h, j) => assert.ok(Math.abs(h.distance - reference[j].h!.t) <= HULL_RAY_TOLERANCE));
      assert.deepEqual([...all.hits.map((h) => h.bodyId)].sort((a, b) => a - b), reference.map((e) => e.b.id).sort((a, b) => a - b));
    }
  }
  assert.ok(hits > rays * 0.5 && inside > 5, `${rays} rays, ${hits} hits, ${inside} from inside`);
  console.log(`# raycast: ${rays} rays over ${SEEDS.length} worlds of 64 bodies, ${hits} hits (${inside} from inside), agreement to ${RAY_TOLERANCE} (${HULL_RAY_TOLERANCE} for hulls)`);
});

test('overlap equals brute force for sphere, box and capsule query shapes', () => {
  const counts = { sphere: 0, box: 0, capsule: 0 };
  let positives = 0;
  for (const seed of SEEDS) {
    const w = randomWorld(seed);
    const snap = w.snapshot();
    const r = rng(seed * 13);
    for (let k = 0; k < 150; k++) {
      const shape = randomShape(r, ['sphere', 'box', 'capsule']);
      const position = randomPoint(r, 8);
      const rotation = randomRotation(r);
      const mask = k % 6 === 0 ? 4 : 0xffffffff;
      const expected = w.bodies.filter(filterOf(mask)).filter((b) => refOverlap(b, shape, position, rotation)).map((b) => b.id);
      const got = snap.overlap(shape as QueryShape, { position, rotation }, { collidesWith: mask });
      assert.equal(got.complete, true);
      assert.deepEqual(got.hits.map((h) => h.bodyId), expected, `seed ${seed} ${shape.type} ${k}`);
      for (const h of got.hits) {
        assert.equal(h.body, w.handles[h.bodyId - 1]);
        assert.equal(h.step, snap.step);
      }
      counts[shape.type]++;
      positives += expected.length;
    }
  }
  assert.ok(positives > 500, `${positives} overlaps found`);
  console.log(`# overlap: ${JSON.stringify(counts)} queries, ${positives} overlapping pairs, exact set agreement`);
});

test('sweeps of spheres and capsules agree with the reference first touch, point and normal', () => {
  let swept = 0;
  let hits = 0;
  let started = 0;
  let worst = 0;
  for (const seed of SEEDS) {
    const w = randomWorld(seed, { bodies: 48 });
    const snap = w.snapshot();
    const r = rng(seed * 17);
    for (let k = 0; k < 30; k++) {
      const shape = randomShape(r, ['sphere', 'capsule']) as Exclude<RefShape, { type: 'box' }>;
      const position = randomPoint(r, 9);
      const rotation = randomRotation(r);
      const dir = randomUnit(r);
      const maxDistance = 4 + r() * 10;
      const mask = k % 5 === 0 ? 1 : 0xffffffff;
      const reference = w.bodies
        .filter(filterOf(mask))
        .map((b) => ({ b, t: refSweep(b, shape, position, rotation, dir, maxDistance) }))
        .filter((e) => e.t !== null)
        .sort((x, y) => x.t! - y.t! || x.b.id - y.b.id);
      const hit = snap.sweep(shape as QueryShape & { type: 'sphere' | 'capsule' }, { position, rotation }, dir.map((v) => v * 2) as Vec3, maxDistance, { collidesWith: mask });
      swept++;
      if (!reference.length) {
        assert.equal(hit, null, `seed ${seed} sweep ${k} (${shape.type}): miss expected`);
        continue;
      }
      hits++;
      assert.ok(hit, `seed ${seed} sweep ${k} (${shape.type}): a hit at ${reference[0].t}`);
      const error = Math.abs(hit.distance - reference[0].t!);
      worst = Math.max(worst, error);
      assert.ok(error <= SWEEP_TOLERANCE, `seed ${seed} sweep ${k} (${shape.type}): ${hit.distance} vs ${reference[0].t}`);
      if (!(reference.length > 1 && reference[1].t! - reference[0].t! < 1e-5)) assert.equal(hit.bodyId, reference[0].b.id);
      assert.ok(Math.abs(hit.fraction - hit.distance / maxDistance) < 1e-12);
      if (hit.startedOverlapping) {
        started++;
        assert.equal(reference[0].t, 0);
        continue;
      }
      // The touch: the point is on the body and on the swept shape, and the normal runs from one to the other
      const body = w.bodies[hit.bodyId - 1];
      const at = add(position, mul(dir, hit.distance));
      assert.ok(refPointDistance(body, hit.point) < 1e-5, `seed ${seed} sweep ${k}: point on the body: ${refPointDistance(body, hit.point)}`);
      const [c0, c1] = shapeCenters(shape, at, rotation);
      const along = pointSegmentDistance(hit.point, c0, c1);
      assert.ok(Math.abs(along - shape.radius) < 1e-5, `seed ${seed} sweep ${k}: point on the shape: ${along} vs ${shape.radius}`);
      // From the point toward the shape's axis
      const ab = [c1[0] - c0[0], c1[1] - c0[1], c1[2] - c0[2]];
      const l2 = dot(ab, ab);
      const s = l2 === 0 ? 0 : Math.max(0, Math.min(1, dot([hit.point[0] - c0[0], hit.point[1] - c0[1], hit.point[2] - c0[2]], ab) / l2));
      const axisPoint = [c0[0] + ab[0] * s, c0[1] + ab[1] * s, c0[2] + ab[2] * s];
      const toward = [axisPoint[0] - hit.point[0], axisPoint[1] - hit.point[1], axisPoint[2] - hit.point[2]];
      assert.ok(dot(hit.normal, toward) / Math.hypot(...toward) > 1 - 1e-4, `seed ${seed} sweep ${k}: normal`);
    }
  }
  assert.ok(hits > swept * 0.3 && hits - started > 30, `${swept} sweeps, ${hits} hits, ${started} starting in contact`);
  console.log(`# sweep: ${swept} sweeps (sphere and capsule), ${hits} hits (${started} starting in contact), worst time-of-impact error ${worst.toExponential(2)}, tolerance ${SWEEP_TOLERANCE}`);
});

test('closestPoint equals the nearest body by brute force, with points inside bodies too', () => {
  let queries = 0;
  let inside = 0;
  for (const seed of SEEDS) {
    const w = randomWorld(seed);
    const snap = w.snapshot();
    const r = rng(seed * 19);
    for (let k = 0; k < 150; k++) {
      // Half the points are near a body's centre (many inside it), the rest anywhere
      const around = w.bodies[Math.floor(r() * w.bodies.length)].position;
      const point: Vec3 = k % 2 ? [around[0] + (r() - 0.5), around[1] + (r() - 0.5), around[2] + (r() - 0.5)] : randomPoint(r, 11);
      const mask = k % 6 === 0 ? 2 : 0xffffffff;
      const reference = w.bodies.filter(filterOf(mask)).map((b) => ({ b, d: refPointDistance(b, point) })).sort((x, y) => x.d - y.d || x.b.id - y.b.id);
      const hit = snap.closestPoint(point, { collidesWith: mask });
      queries++;
      assert.ok(hit, 'some body is nearest');
      assert.ok(Math.abs(hit.distance - reference[0].d) <= CLOSEST_TOLERANCE, `seed ${seed} point ${k}: ${hit.distance} vs ${reference[0].d}`);
      const tie = reference.length > 1 && reference[1].d - reference[0].d < 1e-9;
      if (!tie) assert.equal(hit.bodyId, reference[0].b.id);
      const body = w.bodies[hit.bodyId - 1];
      assert.equal(hit.inside, refPointDistance(body, point) === 0);
      if (hit.inside) {
        inside++;
        assert.deepEqual([...hit.point], point);
        assert.ok(Math.abs(Math.hypot(...hit.normal) - 1) < 1e-9);
      } else {
        assert.ok(refPointDistance(body, hit.point) < 1e-7, 'the point is on the body');
        assert.ok(Math.abs(dist(hit.point, point) - hit.distance) < 1e-7, 'at the stated distance');
        const out = [point[0] - hit.point[0], point[1] - hit.point[1], point[2] - hit.point[2]];
        assert.ok(dot(hit.normal, out) / hit.distance > 1 - 1e-7, 'the normal runs from the body to the point');
      }
      // Within reach only
      const near = snap.closestPoint(point, { collidesWith: mask, maxDistance: reference[0].d + 1e-6 });
      assert.equal(near?.bodyId === hit.bodyId || tie, true);
      if (reference[0].d > 1e-3) assert.equal(snap.closestPoint(point, { collidesWith: mask, maxDistance: reference[0].d - 1e-3 }), null);
    }
  }
  assert.ok(inside > 20, `${inside} of ${queries} points inside a body`);
  console.log(`# closestPoint: ${queries} points (${inside} inside a body), agreement to ${CLOSEST_TOLERANCE}`);
});

test('a larger world (1,500 bodies) agrees too: the hierarchy loses no body', () => {
  const w = randomWorld(5, { bodies: 1500, spread: 25 });
  const snap = w.snapshot();
  const r = rng(99);
  for (let k = 0; k < 120; k++) {
    const origin = randomPoint(r, 30);
    const dir = randomUnit(r);
    const best = w.bodies.map((b) => ({ b, h: refRay(b, origin, dir, Infinity) })).filter((e) => e.h).sort((x, y) => x.h!.t - y.h!.t)[0];
    const hit = snap.raycast({ origin, direction: dir });
    assert.equal(hit?.bodyId, best?.b.id);
    const shape: RefShape = k % 2 ? { type: 'sphere', radius: 1 + r() * 3 } : { type: 'capsule', radius: 0.5, height: 2 };
    const rot: Quat4 = randomRotation(r);
    const position = randomPoint(r, 25);
    assert.deepEqual(snap.overlap(shape as QueryShape, { position, rotation: rot }, { maxResults: 256 }).hits.map((h) => h.bodyId), w.bodies.filter((b) => refOverlap(b, shape, position, rot)).map((b) => b.id).slice(0, 256));
    const nearest = w.bodies.map((b) => ({ b, d: refPointDistance(b, position) })).sort((x, y) => x.d - y.d)[0];
    assert.ok(Math.abs(snap.closestPoint(position)!.distance - nearest.d) < 1e-8);
  }
});

test('a ray that starts inside a body hits it at distance 0 with the normal -direction', () => {
  const w = randomWorld(3, { bodies: 1, kinds: ['box'] });
  const snap = w.snapshot();
  const p = w.bodies[0].position;
  const hit = snap.raycast({ origin: p, direction: [0, 2, 0] })!;
  assert.equal(hit.distance, 0);
  assert.ok(dist(hit.normal, [0, -1, 0]) < 1e-12);
  assert.deepEqual([...hit.point], [...p]);
});

test('capacity: overlaps and ray lists past maxResults report complete: false with real hits', () => {
  const w = randomWorld(8, { bodies: 120, spread: 3 });
  const snap = w.snapshot({ maxResults: 8 });
  const big: RefShape = { type: 'sphere', radius: 50 };
  const all = w.bodies.filter((b) => refOverlap(b, big, [0, 0, 0], [0, 0, 0, 1]));
  assert.equal(all.length, 120);
  const some = snap.overlap(big as QueryShape, { position: [0, 0, 0] });
  assert.equal(some.complete, false);
  assert.equal(some.hits.length, 8);
  assert.equal(new Set(some.hits.map((h) => h.bodyId)).size, 8);
  assert.ok(Object.isFrozen(some) && Object.isFrozen(some.hits) && Object.isFrozen(some.hits[0]));
  // A smaller per-call cap; a larger one than the snapshot's is refused
  assert.equal(snap.overlap(big as QueryShape, { position: [0, 0, 0] }, { maxResults: 3 }).hits.length, 3);
  assert.throws(() => snap.overlap(big as QueryShape, { position: [0, 0, 0] }, { maxResults: 9 }), RangeError);
  // Rays: the nearest eight, in order
  const ray = { origin: [-20, 0.1, 0.2] as Vec3, direction: [1, 0, 0] as Vec3 };
  const reference = w.bodies.map((b) => refRay(b, ray.origin, ray.direction, Infinity)).filter((h) => h).map((h) => h!.t).sort((a, b) => a - b);
  assert.ok(reference.length > 8, `${reference.length} bodies along the ray`);
  const list = snap.raycastAll(ray);
  assert.equal(list.complete, false);
  assert.equal(list.hits.length, 8);
  list.hits.forEach((h, k) => assert.ok(Math.abs(h.distance - reference[k]) < 1e-8));
  assert.equal(snap.raycastAll(ray, { maxResults: 1 }).hits[0].distance, list.hits[0].distance);
  // With room, complete
  assert.equal(w.snapshot({ maxResults: 256 }).raycastAll(ray).complete, true);
  assert.throws(() => w.snapshot({ maxResults: 0 }), RangeError);
});

test('an over-age snapshot throws; age counts steps since its own', () => {
  const w = randomWorld(2, { bodies: 4 });
  const snap = w.snapshot({ maxAge: 2 }, 100);
  assert.equal(snap.step, 100);
  assert.equal(snap.age(w.world), 0);
  w.world.stepCount = 102;
  assert.equal(snap.age(w.world), 2);
  assert.ok(snap.closestPoint([0, 0, 0]), 'at the limit it still answers');
  w.world.stepCount = 103;
  assert.equal(snap.age(w.world), 3);
  const probes: Array<() => unknown> = [
    () => snap.raycast({ origin: [0, 0, 0], direction: [1, 0, 0] }),
    () => snap.raycastAll({ origin: [0, 0, 0], direction: [1, 0, 0] }),
    () => snap.overlap({ type: 'sphere', radius: 1 }, { position: [0, 0, 0] }),
    () => snap.sweep({ type: 'sphere', radius: 1 }, { position: [0, 0, 0] }, [1, 0, 0], 1),
    () => snap.closestPoint([0, 0, 0]),
  ];
  for (const probe of probes) assert.throws(probe, (e) => e instanceof QuerySnapshotStaleError && e.age === 3 && e.maxAge === 2);
  assert.throws(() => snap.age({ stepCount: 103 }), /another World/);
  // Without a limit it answers at any age
  assert.ok(w.snapshot({}, 0).closestPoint([0, 0, 0]));
  assert.throws(() => w.snapshot({ maxAge: -1 }), RangeError);
  assert.throws(() => w.snapshot({ maxAge: NaN }), RangeError);
});

test('dispose frees the snapshot: later queries throw, dispose again is harmless', () => {
  const w = randomWorld(2, { bodies: 4 });
  const snap = w.snapshot();
  assert.equal(snap.disposed, false);
  snap.dispose();
  snap.dispose();
  assert.equal(snap.disposed, true);
  assert.throws(() => snap.raycast({ origin: [0, 0, 0], direction: [1, 0, 0] }), QuerySnapshotDisposedError);
  assert.throws(() => snap.closestPoint([0, 0, 0]), QuerySnapshotDisposedError);
  assert.equal(snap.step, 100);
});

test('results keep the captured handles, also once a body is removed', () => {
  const w = randomWorld(4, { bodies: 6, kinds: ['sphere'] });
  const snap = w.snapshot();
  const target = w.bodies[2];
  const before = snap.raycast({ origin: [target.position[0], target.position[1] + 10, target.position[2]], direction: [0, -1, 0] })!;
  const handle = w.handles[target.id - 1] as unknown as { alive: boolean };
  handle.alive = false;
  const after = snap.closestPoint(target.position)!;
  assert.equal(after.body, w.handles[after.bodyId - 1]);
  assert.equal(before.body, w.handles[before.bodyId - 1]);
  const found = snap.overlap({ type: 'sphere', radius: 0.01 }, { position: target.position }).hits.find((h) => h.bodyId === target.id)!;
  assert.equal(found.body, w.handles[target.id - 1]);
  assert.equal(found.body.alive, false, 'the caller can see it was removed');
});

test('collision groups and ignore filter every query', () => {
  const w = randomWorld(6, { bodies: 120, spread: 3 });
  const snap = w.snapshot();
  const origin: Vec3 = [-15, 0.3, 0.2];
  const direction: Vec3 = [1, 0, 0];
  const all = snap.raycastAll({ origin, direction }).hits;
  assert.ok(all.length > 3);
  const first = all[0].body;
  assert.equal(snap.raycastAll({ origin, direction }, { ignore: [first] }).hits.length, all.length - 1);
  assert.notEqual(snap.raycast({ origin, direction }, { ignore: [first] })?.bodyId, first.id);
  for (const mask of [1, 2, 4, 3]) {
    const expected = all.filter((h) => (w.bodies[h.bodyId - 1].group & mask) !== 0).map((h) => h.bodyId);
    assert.deepEqual(snap.raycastAll({ origin, direction }, { collidesWith: mask }).hits.map((h) => h.bodyId), expected);
    assert.ok(snap.overlap({ type: 'sphere', radius: 100 }, { position: [0, 0, 0] }, { collidesWith: mask }).hits.every((h) => (w.bodies[h.bodyId - 1].group & mask) !== 0));
  }
  assert.equal(snap.raycast({ origin, direction }, { collidesWith: 0 }), null);
  // A handle of another world is refused
  const other = randomWorld(7, { bodies: 2 });
  assert.throws(() => snap.raycast({ origin, direction }, { ignore: [other.handles[0]] }), /snapshot's World/);
  assert.throws(() => snap.raycast({ origin, direction }, { collidesWith: -1 }), RangeError);
});

test('hulls without hull collisions are their bounding box, as the GPU collides them', () => {
  const w = randomWorld(9, { bodies: 12, kinds: ['hull'] });
  const snap = w.snapshot(undefined, 100, false);
  // A ray down the y axis through a body's centre meets the box top, not the hull's
  const b = w.bodies[0];
  const up = turn(b.rotation, [0, 1, 0]);
  const hit = snap.raycast({ origin: [b.position[0] + up[0] * 20, b.position[1] + up[1] * 20, b.position[2] + up[2] * 20], direction: [-up[0], -up[1], -up[2]] }, { ignore: w.handles.filter((h) => h.id !== b.id) })!;
  assert.ok(Math.abs(hit.distance - (20 - b.size[1] / 2)) < 1e-9, `${hit.distance} vs ${20 - b.size[1] / 2}`);
});

test('a body whose shape has no kernel is refused, not skipped', () => {
  const w = randomWorld(2, { bodies: 2 });
  const odd = { id: 99, shape: 'capsule', size: [1, 2, 1], hull: null, group: 1, world: w.world } as unknown as Body;
  assert.throws(
    () => QuerySnapshot.create({ source: w.world, step: 1, handles: [...w.handles, odd], pose: [...w.pose, 0, 0, 0, 0, 0, 0, 1], hullsCollide: true }),
    /no query kernel for the 'capsule' shape/,
  );
});

test('bad arguments throw instead of answering', () => {
  const w = randomWorld(2, { bodies: 3 });
  const snap = w.snapshot();
  const origin: Vec3 = [0, 0, 0];
  assert.throws(() => snap.raycast({ origin, direction: [0, 0, 0] }), RangeError);
  assert.throws(() => snap.raycast({ origin, direction: [NaN, 0, 1] }), RangeError);
  assert.throws(() => snap.raycast({ origin: [Infinity, 0, 0], direction: [1, 0, 0] }), RangeError);
  assert.throws(() => snap.raycast({ origin, direction: [1, 0, 0], maxDistance: -1 }), RangeError);
  assert.throws(() => snap.overlap({ type: 'sphere', radius: -1 }, { position: origin }), RangeError);
  assert.throws(() => snap.overlap({ type: 'sphere', radius: 1 }, { position: [0, NaN, 0] }), RangeError);
  assert.throws(() => snap.overlap({ type: 'capsule', radius: 1, height: Infinity }, { position: origin }), RangeError);
  assert.throws(() => snap.overlap({ type: 'box', size: [1, 1] }, { position: origin }), RangeError);
  assert.throws(() => snap.overlap({ type: 'cone' } as never, { position: origin }), RangeError);
  assert.throws(() => snap.overlap({ type: 'sphere', radius: 1 }, { position: origin, rotation: [0, 0, 0, 0] }), RangeError);
  assert.throws(() => snap.sweep({ type: 'box', size: [1, 1, 1] } as never, { position: origin }, [1, 0, 0], 1), RangeError);
  assert.throws(() => snap.sweep({ type: 'sphere', radius: 1 }, { position: origin }, [0, 0, 0], 1), RangeError);
  assert.throws(() => snap.sweep({ type: 'sphere', radius: 1 }, { position: origin }, [1, 0, 0], Infinity), RangeError);
  assert.throws(() => snap.closestPoint([0, 0]), RangeError);
  assert.throws(() => snap.closestPoint([0, 0, NaN]), RangeError);
});

test('an empty snapshot answers with nothing', () => {
  const w = randomWorld(1, { bodies: 0 });
  const snap = w.snapshot();
  assert.equal(snap.bodyCount, 0);
  assert.equal(snap.raycast({ origin: [0, 0, 0], direction: [1, 0, 0] }), null);
  assert.deepEqual(snap.overlap({ type: 'box', size: [1, 1, 1] }, { position: [0, 0, 0] }), { hits: [], complete: true });
  assert.equal(snap.sweep({ type: 'sphere', radius: 1 }, { position: [0, 0, 0] }, [1, 0, 0], 5), null);
  assert.equal(snap.closestPoint([0, 0, 0]), null);
});
