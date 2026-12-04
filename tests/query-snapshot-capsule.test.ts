// The capsule kernel of the query snapshot (STE-3344): every query kind against the f64 oracles of
// tests/helpers/capsule-reference.ts (segment and swept-sphere maths, no GJK, no hierarchy), on
// random mixed worlds of capsules, boxes, spheres and hulls, and on the degenerate poses that break
// capsule code: no straight part (h = 0), rays along the axis, from inside, tangent, parallel
// capsules. CPU only; the same bodies through a real World are in tests-gpu/query-snapshot.gpu.test.ts.
//
// Bounds, fixed before the first measurement (the measured worst values are printed by each test):
//   BOUNDS_PAD    the world box of a capsule is within 2e-9 of the exact one (the snapshot pads 1e-9 a side)
//   RAY           a ray's distance within 1e-8 of the oracle's, its normal within 1e-9 (dot >= 1 - 1e-9);
//                 where the ray passes within 1e-6 of tangent, 1e-6 and no normal check; a hull body 5e-7 (as its own tests)
//   CLOSEST       distance within 1e-8, the nearest point on the capsule within 1e-7
//   SWEEP         time of impact within 1e-6 (as the sweeps of the other shapes); touch point within 1e-5
//                 of both surfaces, normal dot >= 1 - 1e-6 with the body's outward normal there
//   OVERLAP       the exact set
// A query is not compared where the oracle's own answer is within 1e-9 of flipping (tangent, touching
// exactly): the tests count those, and they stay a small share.

import assert from 'node:assert/strict';
import { test } from 'node:test';
import type { QueryShape } from '../src/lib/query-snapshot.ts';
import { capsuleHandle, capsuleWorld, type CapsuleWorld } from './helpers/capsule-worlds.ts';
import {
  axisOf, convexMin, nearestOnSegment, oracleOverlap, oraclePoint, oracleRay, oracleSweep, pointBox, pointSegment, rayCapsule, refCapsule, segmentBox, segmentSegment,
  type AnyBody, type RefCapsule,
} from './helpers/capsule-reference.ts';
import { QuerySnapshot } from '../src/lib/query-snapshot.ts';
import { randomRotation, randomUnit, rng, type Quat4 } from './helpers/query-worlds.ts';
import { turn, type RefShape, type Vec3 } from './helpers/query-reference.ts';

const SEEDS = [101, 113, 127, 131, 149, 151];
const BOUNDS_PAD = 2e-9;
const RAY = 1e-8;
const RAY_TANGENT = 1e-6;
/** The existing bound for a hull's planes, which are f32-built and sit off its vertices. */
const HULL_RAY = 5e-7;
const RAY_NORMAL = 1e-9;
const CLOSEST = 1e-8;
const CLOSEST_ON = 1e-7;
const SWEEP = 1e-6;
const SWEEP_ON = 1e-5;
const SWEEP_NORMAL = 1e-6;
const AMBIGUOUS = 1e-9;
const TANGENT_BAND = 1e-6;

const add = (a: ArrayLike<number>, b: ArrayLike<number>): Vec3 => [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
const sub = (a: ArrayLike<number>, b: ArrayLike<number>): Vec3 => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const mul = (a: ArrayLike<number>, s: number): Vec3 => [a[0] * s, a[1] * s, a[2] * s];
const dot = (a: ArrayLike<number>, b: ArrayLike<number>) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const len = (a: ArrayLike<number>) => Math.sqrt(dot(a, a));
const cross = (a: ArrayLike<number>, b: ArrayLike<number>): Vec3 => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const unit = (a: ArrayLike<number>): Vec3 => mul(a, 1 / len(a));
const ID: Quat4 = [0, 0, 0, 1];

function randomPoint(r: () => number, spread = 8): Vec3 {
  return [(r() * 2 - 1) * spread, (r() * 2 - 1) * spread, (r() * 2 - 1) * spread];
}
const capsulesOf = (w: CapsuleWorld) => w.bodies.filter((b): b is RefCapsule => b.shape === 'capsule');
const filterOf = (mask: number) => (b: AnyBody) => (b.group & mask) !== 0;

function randomShape(r: () => number, kinds: Array<'sphere' | 'box' | 'capsule'>): RefShape {
  const kind = kinds[Math.floor(r() * kinds.length)];
  if (kind === 'sphere') return { type: 'sphere', radius: 0.1 + r() * 1.4 };
  if (kind === 'box') return { type: 'box', size: [0.3 + r() * 2.2, 0.3 + r() * 2.2, 0.3 + r() * 2.2] };
  // A fifth of the capsules have no straight part
  return { type: 'capsule', radius: 0.1 + r() * 0.8, height: r() < 0.2 ? 0 : 0.3 + r() * 2.2 };
}

/** A unit vector perpendicular to u. */
function perpendicular(u: Vec3, r: () => number): Vec3 {
  for (;;) {
    const c = cross(u, randomUnit(r));
    if (len(c) > 0.1) return unit(c);
  }
}

// --- The oracle itself ---------------------------------------------------------------------------------

test('the oracles agree with dense sampling and with closed forms', () => {
  const r = rng(7);
  let worst = 0;
  for (let k = 0; k < 400; k++) {
    // Two segments (a fifth of them parallel, a tenth of them points) against the sampled least of the point-to-segment distance
    const a = randomPoint(r, 3);
    const b = k % 10 === 0 ? a : add(a, mul(randomUnit(r), 0.5 + r() * 2));
    const c = randomPoint(r, 3);
    const d = k % 5 === 1 ? add(c, sub(b, a)) : add(c, mul(randomUnit(r), 0.1 + r() * 2));
    let best = Infinity;
    const steps = 4000;
    for (let i = 0; i <= steps; i++) best = Math.min(best, pointSegment(add(a, mul(sub(b, a), i / steps)), c, d));
    const exact = segmentSegment(a, b, c, d);
    worst = Math.max(worst, Math.abs(exact - best));
    assert.ok(exact <= best + 1e-12 && best - exact < 1e-3, `segments ${k}: ${exact} vs sampled ${best}`);
    // The segment against a box, by sampling
    const q = randomRotation(r);
    const h: Vec3 = [0.2 + r(), 0.2 + r(), 0.2 + r()];
    let bestBox = Infinity;
    for (let i = 0; i <= steps; i++) bestBox = Math.min(bestBox, pointBox(add(a, mul(sub(b, a), i / steps)), c, q, h));
    const box = segmentBox(a, b, c, q, h);
    assert.ok(box <= bestBox + 1e-12 && bestBox - box < 1e-3, `box ${k}: ${box} vs sampled ${bestBox}`);
  }
  assert.ok(worst < 1e-3);
  // A ray along the axis of a capsule: into the cap at the stated distance
  const cap = refCapsule(1, [1, 2, 3], ID, 0.5, 1, 1);
  assert.ok(Math.abs(rayCapsule(cap, [1, 10, 3], [0, -1, 0], Infinity).hit!.t - (10 - (2 + 1 + 0.5))) < 1e-12);
  assert.equal(rayCapsule(cap, [1.6, 10, 3], [0, -1, 0], Infinity).hit, null);
  assert.ok(convexMin((t) => (t - 0.3) ** 2, 0, 1).value < 1e-15);
  console.log(`# oracle: segment-segment and segment-box within ${worst.toExponential(2)} of 4001-sample minima (the samples bound it from above)`);
});

// --- Bounds in the hierarchy ---------------------------------------------------------------------------

test('a capsule\'s world box is the exact one at any orientation, not its turned bounding box', () => {
  const r = rng(3);
  let worst = 0;
  let looser = 0;
  const n = 500;
  const handles = [];
  const pose: number[] = [];
  const caps: RefCapsule[] = [];
  const world = { stepCount: 1 };
  for (let i = 0; i < n; i++) {
    const rotation = i % 50 === 0 ? ID : randomRotation(r);
    const radius = 0.1 + r() * 0.8;
    const half = i % 7 === 0 ? 0 : 0.1 + r() * 2;
    const position = randomPoint(r, 9);
    caps.push(refCapsule(i + 1, position, rotation, radius, half, 1));
    handles.push(capsuleHandle(i + 1, radius, half, 1, world));
    pose.push(...position, ...rotation);
  }
  const snap = QuerySnapshot.create({ source: world, step: 1, handles, pose, hullsCollide: true });
  const boxes = (snap as unknown as { boxes: Float64Array }).boxes;
  caps.forEach((c, i) => {
    for (let k = 0; k < 3; k++) {
      // The extreme of the capsule along axis k is its segment's farther end plus the radius
      const lo = Math.min(c.a[k], c.b[k]) - c.radius;
      const hi = Math.max(c.a[k], c.b[k]) + c.radius;
      assert.ok(boxes[6 * i + k] <= lo, `capsule ${i} contains its extreme (min, axis ${k})`);
      assert.ok(boxes[6 * i + 3 + k] >= hi, `capsule ${i} contains its extreme (max, axis ${k})`);
      worst = Math.max(worst, lo - boxes[6 * i + k], boxes[6 * i + 3 + k] - hi);
    }
    // What the turned cylinder box would give: looser whenever the capsule leans
    const R = (() => {
      const e = [1, 0, 0].map((_, j) => turn(c.rotation, [j === 0 ? 1 : 0, j === 1 ? 1 : 0, j === 2 ? 1 : 0]));
      return e; // columns
    })();
    for (let k = 0; k < 3; k++) {
      const turned = Math.abs(R[0][k]) * c.radius + Math.abs(R[1][k]) * (c.half + c.radius) + Math.abs(R[2][k]) * c.radius;
      if (turned - (c.radius + Math.abs(R[1][k]) * c.half) > 1e-3) looser++;
    }
  });
  assert.ok(worst <= BOUNDS_PAD, `worst slack ${worst}`);
  assert.ok(looser > n, `the turned bounding box would be looser on ${looser} of ${3 * n} axes`);
  console.log(`# capsule bounds: ${n} capsules, worst slack over the exact box ${worst.toExponential(2)} (bound ${BOUNDS_PAD}); a turned bounding box would be >1e-3 looser on ${looser} of ${3 * n} axes`);
});

// --- Rays ----------------------------------------------------------------------------------------------

interface RayCase { origin: Vec3; direction: Vec3; maxDistance?: number; kind: string }

/** Random rays and the degenerate ones aimed at the world's capsules. */
function rayCases(w: CapsuleWorld, r: () => number, count: number): RayCase[] {
  const caps = capsulesOf(w);
  const out: RayCase[] = [];
  for (let k = 0; k < count; k++) {
    const c = caps[Math.floor(r() * caps.length)];
    const axis = unit(sub(c.a, c.b).every((v) => v === 0) ? [0, 1, 0] : sub(c.a, c.b));
    const kind = k % 6;
    if (kind === 0) {
      // Random, half of them aimed at a body
      const origin = randomPoint(r, 11);
      const aim = k % 12 === 0 ? c.position : randomPoint(r);
      const d = sub(aim, origin);
      out.push({ origin, direction: len(d) > 1e-6 ? unit(d) : randomUnit(r), maxDistance: k % 5 === 0 ? 3 + r() * 6 : undefined, kind: 'random' });
    } else if (kind === 1) {
      // Along the axis, from either end, on it or off it by less or more than the radius
      const side = r() < 0.5 ? 1 : -1;
      const off = [0, 0.5 * c.radius, 0.999 * c.radius, 1.001 * c.radius, 2 * c.radius][Math.floor(r() * 5)];
      const lateral = mul(perpendicular(axis, r), off);
      const origin = add(add(c.position, mul(axis, side * (c.half + c.radius + 1 + r() * 4))), lateral);
      out.push({ origin, direction: mul(axis, -side), kind: 'axis' });
    } else if (kind === 2) {
      // From inside: on the axis, or just under the surface
      const inside = add(c.position, add(mul(axis, (r() * 2 - 1) * c.half), mul(perpendicular(axis, r), c.radius * 0.999 * r())));
      out.push({ origin: inside, direction: randomUnit(r), kind: 'inside' });
    } else if (kind === 3) {
      // Tangent to the cylinder (or the cap ball at h = 0), just inside or outside
      const u = perpendicular(axis, r);
      const w2 = unit(cross(axis, u));
      const eps = [-1e-4, -1e-7, 1e-7, 1e-4][Math.floor(r() * 4)];
      const y = (r() * 2 - 1) * c.half;
      const origin = add(add(add(c.position, mul(axis, y)), mul(u, c.radius * (1 - eps))), mul(w2, -4 - r() * 3));
      out.push({ origin, direction: w2, kind: 'tangent' });
    } else if (kind === 4) {
      // At the junction of the straight part and a cap, from the side
      const end = r() < 0.5 ? c.a : c.b;
      const u = perpendicular(axis, r);
      const origin = add(add(end, mul(u, 3 + r() * 3)), mul(randomUnit(r), 0.3 * c.radius));
      out.push({ origin, direction: unit(sub(add(end, mul(randomUnit(r), 0.9 * c.radius)), origin)), kind: 'junction' });
    } else {
      // Perpendicular to the axis through its middle, off by up to the radius
      const u = perpendicular(axis, r);
      const w2 = unit(cross(axis, u));
      const origin = add(add(c.position, mul(u, (r() * 2 - 1) * c.radius * 1.2)), mul(w2, -5));
      out.push({ origin, direction: w2, kind: 'side' });
    }
  }
  return out;
}

test('raycast and raycastAll agree with the oracle on mixed worlds, including the degenerate rays', () => {
  const counts: Record<string, number> = {};
  let rays = 0;
  let hits = 0;
  let skipped = 0;
  let capsuleHits = 0;
  let worstDistance = 0;
  let worstTangent = 0;
  let worstHull = 0;
  let nearTangent = 0;
  let worstNormal = 0;
  for (const seed of SEEDS) {
    const w = capsuleWorld(seed);
    const snap = w.snapshot();
    const r = rng(seed * 3);
    for (const [k, ray] of rayCases(w, r, 120).entries()) {
      const mask = k % 7 === 0 ? 2 : 0xffffffff;
      const max = ray.maxDistance ?? Infinity;
      const per = w.bodies.filter(filterOf(mask)).map((b) => ({ b, ...oracleRay(b, ray.origin, ray.direction, max) }));
      if (per.some((e) => Math.abs(e.margin) < AMBIGUOUS)) {
        skipped++;
        continue;
      }
      const found = per.filter((e) => e.hit).sort((x, y) => x.hit!.t - y.hit!.t || x.b.id - y.b.id);
      const got = snap.raycast({ origin: ray.origin, direction: mul(ray.direction, 3), maxDistance: ray.maxDistance }, { collidesWith: mask });
      rays++;
      counts[ray.kind] = (counts[ray.kind] ?? 0) + 1;
      if (!found.length) {
        assert.equal(got, null, `seed ${seed} ${ray.kind} ${k}: no hit expected`);
        continue;
      }
      hits++;
      assert.ok(got, `seed ${seed} ${ray.kind} ${k}: a hit at ${found[0].hit!.t}`);
      const first = found[0];
      const tangent = first.b.shape === 'capsule' && first.margin < TANGENT_BAND;
      const error = Math.abs(got.distance - first.hit!.t);
      if (tangent) nearTangent++;
      if (first.b.shape === 'hull') worstHull = Math.max(worstHull, error);
      else if (tangent) worstTangent = Math.max(worstTangent, error);
      else worstDistance = Math.max(worstDistance, error);
      assert.ok(error <= (first.b.shape === 'hull' ? HULL_RAY : tangent ? RAY_TANGENT : RAY), `seed ${seed} ${ray.kind} ${k}: ${got.distance} vs ${first.hit!.t}`);
      const tie = found.length > 1 && found[1].hit!.t - first.hit!.t < 1e-6;
      if (!tie) assert.equal(got.bodyId, first.b.id, `seed ${seed} ${ray.kind} ${k}: which body`);
      if (!tie && first.b.shape === 'capsule') capsuleHits++;
      if (first.hit!.t === 0) {
        assert.ok(len(sub(got.normal, mul(ray.direction, -1))) < 1e-12, 'from inside the normal is -direction');
      } else if (!tie && !tangent) {
        const miss = 1 - dot(got.normal, first.hit!.normal);
        worstNormal = Math.max(worstNormal, miss);
        assert.ok(miss <= RAY_NORMAL, `seed ${seed} ${ray.kind} ${k}: normal ${got.normal} vs ${first.hit!.normal}`);
        assert.ok(len(sub(got.point, add(ray.origin, mul(ray.direction, got.distance)))) < 1e-9);
      }
      // The list: the same bodies at the same distances, nearest first
      const all = snap.raycastAll({ origin: ray.origin, direction: ray.direction, maxDistance: ray.maxDistance }, { collidesWith: mask });
      assert.equal(all.complete, true);
      assert.deepEqual([...all.hits.map((h) => h.bodyId)].sort((a, b) => a - b), found.map((e) => e.b.id).sort((a, b) => a - b), `seed ${seed} ${ray.kind} ${k}: all hits`);
      all.hits.forEach((h, j) => assert.ok(Math.abs(h.distance - found[j].hit!.t) <= HULL_RAY));
    }
  }
  assert.ok(rays >= 600 && capsuleHits >= 300, `${rays} rays, ${capsuleHits} nearest hits on capsules`);
  assert.ok(skipped < rays * 0.02, `${skipped} ambiguous rays skipped`);
  for (const kind of ['random', 'axis', 'inside', 'tangent', 'junction', 'side']) assert.ok((counts[kind] ?? 0) >= 50, `${kind} rays: ${counts[kind]}`);
  console.log(`# capsule raycast: ${rays} rays (${JSON.stringify(counts)}), ${hits} hits (${capsuleHits} nearest on a capsule, ${nearTangent} within ${TANGENT_BAND} of tangent), ${skipped} ambiguous skipped; worst distance error ${worstDistance.toExponential(2)} (bound ${RAY}), tangent ${worstTangent.toExponential(2)} (bound ${RAY_TANGENT}), a hull's ${worstHull.toExponential(2)} (bound ${HULL_RAY}), worst normal 1-dot ${worstNormal.toExponential(2)} (bound ${RAY_NORMAL})`);
});

test('rays on the capsule\'s own axis, inside, tangent and at the junction match closed forms', () => {
  const r = 0.5;
  const h = 1;
  const w = capsuleWorld(1, { capsules: 0, others: 0 });
  const handles = [capsuleHandle(1, r, h, 1, w.world)];
  const turned = (q: Quat4, p: Vec3) => turn(q, p);
  // Tilted 90° about z: the axis lies along x (the +y end at -x)
  const q: Quat4 = [0, 0, Math.SQRT1_2, Math.SQRT1_2];
  const snap = QuerySnapshot.create({ source: w.world, step: 1, handles, pose: [2, 3, 4, ...q], hullsCollide: true });
  const axis = turned(q, [0, 1, 0]);
  assert.ok(len(sub(axis, [-1, 0, 0])) < 1e-12);
  const c: Vec3 = [2, 3, 4];
  const ray = (origin: Vec3, direction: Vec3, maxDistance?: number) => snap.raycast({ origin, direction, maxDistance });
  // Down the axis from +x: the cap's tip at x = 2 + h + r
  assert.ok(Math.abs(ray([12, 3, 4], [-1, 0, 0])!.distance - (10 - h - r)) < 1e-12);
  assert.ok(len(sub(ray([12, 3, 4], [-1, 0, 0])!.normal, [1, 0, 0])) < 1e-12);
  // Parallel to the axis, off it by less than the radius: onto the cap sphere
  const off = 0.3;
  const onto = ray([12, 3 + off, 4], [-1, 0, 0])!;
  assert.ok(Math.abs(onto.distance - (10 - h - Math.sqrt(r * r - off * off))) < 1e-12);
  // Off it by more than the radius: a miss; by exactly less: a hit
  assert.equal(ray([12, 3 + r + 1e-9, 4], [-1, 0, 0]), null);
  assert.ok(ray([12, 3 + r - 1e-9, 4], [-1, 0, 0]));
  // Perpendicular to the straight part: its side at the radius, normal across
  const side = ray([2.7, 9, 4], [0, -1, 0])!;
  assert.ok(Math.abs(side.distance - (6 - r)) < 1e-12 && len(sub(side.normal, [0, 1, 0])) < 1e-12);
  // Past the end of the straight part the ray meets the cap ball: the junction at x = c + h
  const junction = ray([3, 9, 4], [0, -1, 0])!;
  assert.ok(Math.abs(junction.distance - (6 - r)) < 1e-12);
  const beyond = ray([3.2, 9, 4], [0, -1, 0])!;
  assert.ok(Math.abs(beyond.distance - (6 - Math.sqrt(r * r - 0.2 * 0.2))) < 1e-12);
  assert.equal(ray([3 + r + 1e-9, 9, 4], [0, -1, 0]), null);
  // From inside: distance 0 and the normal is -direction; from the surface too
  for (const d of [[0, 1, 0], [-1, 0, 0], [0.6, 0, 0.8]] as Vec3[]) {
    const hit = ray(c, d)!;
    assert.equal(hit.distance, 0);
    assert.ok(len(sub(hit.normal, mul(d, -1))) < 1e-12);
  }
  assert.equal(ray([2, 3 + r, 4], [0, -1, 0])!.distance, 0);
  // Tangent to the side from outside, a hair in and a hair out
  assert.equal(ray([2 - 0.5, 3 + r + 1e-7, 8], [0, 0, -1]), null);
  const grazing = ray([2 - 0.5, 3 + r - 1e-7, 8], [0, 0, -1])!;
  assert.ok(Math.abs(grazing.distance - (4 - Math.sqrt(r * r - (r - 1e-7) ** 2))) < 1e-9, `${grazing.distance}`);
  // maxDistance cuts the hit
  assert.equal(ray([12, 3, 4], [-1, 0, 0], 8.4), null);
  assert.ok(ray([12, 3, 4], [-1, 0, 0], 8.6));
});

test('a capsule with no straight part (h = 0) answers every query as the sphere of its radius', () => {
  const r = rng(77);
  const world = { stepCount: 1 };
  const handles = [];
  const pose: number[] = [];
  const spheres = [];
  const n = 40;
  for (let i = 0; i < n; i++) {
    const position = randomPoint(r, 5);
    const rotation = randomRotation(r);
    const radius = 0.2 + r();
    handles.push(capsuleHandle(i + 1, radius, 0, 1, world));
    spheres.push({ id: i + 1, shape: 'sphere', size: [2 * radius, 2 * radius, 2 * radius], hull: null, group: 1, alive: true, world });
    pose.push(...position, ...rotation);
  }
  const caps = QuerySnapshot.create({ source: world, step: 1, handles, pose, hullsCollide: true });
  const balls = QuerySnapshot.create({ source: world, step: 1, handles: spheres as never, pose, hullsCollide: true });
  let compared = 0;
  for (let k = 0; k < 300; k++) {
    const origin = randomPoint(r, 9);
    const direction = randomUnit(r);
    const a = caps.raycast({ origin, direction });
    const b = balls.raycast({ origin, direction });
    assert.equal(a?.bodyId, b?.bodyId);
    if (a && b) {
      assert.ok(Math.abs(a.distance - b.distance) < 1e-12);
      assert.ok(len(sub(a.normal, b.normal)) < 1e-9);
      compared++;
    }
    const p = randomPoint(r, 7);
    const ca = caps.closestPoint(p)!;
    const cb = balls.closestPoint(p)!;
    assert.equal(ca.bodyId, cb.bodyId);
    assert.ok(Math.abs(ca.distance - cb.distance) < 1e-12 && ca.inside === cb.inside);
    if (ca.inside) assert.ok(Math.abs(len(ca.normal) - 1) < 1e-9);
    else assert.ok(len(sub(ca.point, cb.point)) < 1e-9);
    const shape: QueryShape = { type: 'capsule', radius: 0.3 + r(), height: r() * 2 };
    const pos = randomPoint(r, 6);
    const rot = randomRotation(r);
    assert.deepEqual(caps.overlap(shape, { position: pos, rotation: rot }).hits.map((h) => h.bodyId), balls.overlap(shape, { position: pos, rotation: rot }).hits.map((h) => h.bodyId));
    const dir = randomUnit(r);
    const sa = caps.sweep(shape as never, { position: pos, rotation: rot }, dir, 6);
    const sb = balls.sweep(shape as never, { position: pos, rotation: rot }, dir, 6);
    assert.equal(sa?.bodyId, sb?.bodyId);
    if (sa && sb) assert.ok(Math.abs(sa.distance - sb.distance) < 1e-9);
  }
  assert.ok(compared > 30, `${compared} rays hit`);
});

// --- Overlaps ------------------------------------------------------------------------------------------

test('overlap with sphere, box and capsule query shapes equals the oracle on mixed worlds, parallel capsules included', () => {
  const counts = { sphere: 0, box: 0, capsule: 0 };
  let positives = 0;
  let capsulePositives = 0;
  let skipped = 0;
  let parallel = 0;
  for (const seed of SEEDS) {
    const w = capsuleWorld(seed, { capsules: 30, others: 8 });
    const snap = w.snapshot();
    const r = rng(seed * 5);
    const caps = capsulesOf(w);
    for (let k = 0; k < 210; k++) {
      let shape = randomShape(r, ['sphere', 'box', 'capsule']);
      let position = randomPoint(r, 6);
      let rotation = randomRotation(r);
      if (k % 10 === 0) {
        // A capsule parallel to a body's, at a gap about the radius sum (touching to within 1e-7 either way)
        const c = caps[Math.floor(r() * caps.length)];
        const radius = 0.1 + r() * 0.5;
        shape = { type: 'capsule', radius, height: r() < 0.5 ? 2 * c.half : 0.2 + r() * 2 };
        rotation = r() < 0.5 ? c.rotation : [-c.rotation[0], -c.rotation[1], -c.rotation[2], -c.rotation[3]];
        const side = perpendicular(unit(sub(c.a, c.b).every((v) => v === 0) ? [0, 1, 0] : sub(c.a, c.b)), r);
        const slide = turn(c.rotation, [0, (r() * 2 - 1) * c.half, 0]);
        position = add(add(c.position, slide), mul(side, c.radius + radius + [-1e-7, 1e-7, -0.05, 0.05][Math.floor(r() * 4)]));
        parallel++;
      }
      const mask = k % 6 === 0 ? 4 : 0xffffffff;
      const per = w.bodies.filter(filterOf(mask)).map((b) => ({ b, ...oracleOverlap(b, shape, position, rotation) }));
      if (per.some((e) => e.margin < AMBIGUOUS)) {
        skipped++;
        continue;
      }
      const expected = per.filter((e) => e.hit).map((e) => e.b.id);
      const got = snap.overlap(shape as QueryShape, { position, rotation }, { collidesWith: mask });
      assert.equal(got.complete, true);
      assert.deepEqual(got.hits.map((h) => h.bodyId), expected, `seed ${seed} ${shape.type} ${k}`);
      counts[shape.type]++;
      positives += expected.length;
      capsulePositives += per.filter((e) => e.hit && e.b.shape === 'capsule').length;
    }
  }
  for (const kind of ['sphere', 'box', 'capsule'] as const) assert.ok(counts[kind] >= 300, `${kind} queries: ${counts[kind]}`);
  assert.ok(capsulePositives >= 300 && skipped < 25, `${capsulePositives} overlapping capsules, ${skipped} skipped`);
  console.log(`# capsule overlap: ${JSON.stringify(counts)} queries (${parallel} parallel to a capsule), ${positives} overlaps (${capsulePositives} with capsules), ${skipped} within 1e-9 of touching skipped; exact set agreement`);
});

// --- Sweeps --------------------------------------------------------------------------------------------

test('sweeps of spheres and capsules against capsule bodies match the first touch, point and normal', () => {
  const counts = { sphere: 0, capsule: 0 };
  let hits = 0;
  let started = 0;
  let capsuleFirst = 0;
  let skipped = 0;
  let worst = 0;
  let worstPoint = 0;
  let worstNormal = 0;
  for (const seed of SEEDS) {
    const w = capsuleWorld(seed, { capsules: 30, others: 6, spread: 6 });
    const snap = w.snapshot();
    const r = rng(seed * 11);
    const caps = capsulesOf(w);
    for (let k = 0; k < 130; k++) {
      let shape = randomShape(r, ['sphere', 'capsule']) as Exclude<RefShape, { type: 'box' }>;
      let position = randomPoint(r, 8);
      let rotation = randomRotation(r);
      let dir = randomUnit(r);
      const maxDistance = 4 + r() * 10;
      if (k % 6 === 0) {
        // Parallel to a body's capsule, travelling across the gap (or along the axis: end to end)
        const c = caps[Math.floor(r() * caps.length)];
        const axis = unit(sub(c.a, c.b).every((v) => v === 0) ? [0, 1, 0] : sub(c.a, c.b));
        const side = perpendicular(axis, r);
        shape = { type: 'capsule', radius: 0.1 + r() * 0.4, height: r() < 0.5 ? 2 * c.half : 0.3 + r() * 1.5 };
        rotation = c.rotation;
        if (k % 12 === 0) {
          dir = mul(axis, r() < 0.5 ? 1 : -1);
          position = add(c.position, mul(dir, -(c.half + c.radius + shape.height / 2 + shape.radius + 1 + r() * 3)));
        } else {
          dir = mul(side, -1);
          position = add(add(c.position, mul(side, c.radius + shape.radius + 1 + r() * 4)), mul(axis, (r() * 2 - 1) * c.half));
        }
      }
      const mask = k % 5 === 0 ? 1 : 0xffffffff;
      const per = w.bodies.filter(filterOf(mask)).map((b) => ({ b, ...oracleSweep(b, shape, position, rotation, dir, maxDistance) }));
      if (per.some((e) => e.margin < AMBIGUOUS || (e.t !== null && Math.abs(e.t - maxDistance) < AMBIGUOUS))) {
        skipped++;
        continue;
      }
      const found = per.filter((e) => e.t !== null).sort((x, y) => x.t! - y.t! || x.b.id - y.b.id);
      const hit = snap.sweep(shape as never, { position, rotation }, mul(dir, 2), maxDistance, { collidesWith: mask });
      counts[shape.type]++;
      if (!found.length) {
        assert.equal(hit, null, `seed ${seed} sweep ${k} (${shape.type}): miss expected`);
        continue;
      }
      hits++;
      assert.ok(hit, `seed ${seed} sweep ${k} (${shape.type}): a hit at ${found[0].t}`);
      const error = Math.abs(hit.distance - found[0].t!);
      worst = Math.max(worst, error);
      assert.ok(error <= SWEEP, `seed ${seed} sweep ${k} (${shape.type}): ${hit.distance} vs ${found[0].t}`);
      const tie = found.length > 1 && found[1].t! - found[0].t! < 1e-5;
      if (!tie) assert.equal(hit.bodyId, found[0].b.id);
      if (!tie && found[0].b.shape === 'capsule') capsuleFirst++;
      assert.ok(Math.abs(hit.fraction - hit.distance / maxDistance) < 1e-12);
      if (hit.startedOverlapping) {
        started++;
        assert.equal(found[0].t, 0);
        continue;
      }
      if (tie || found[0].b.shape !== 'capsule') continue;
      const body = found[0].b as RefCapsule;
      // The point is on the body's surface and on the swept shape's, and the normal is the body's outward one there
      const onBody = Math.abs(pointSegment(hit.point, body.a, body.b) - body.radius);
      const at = add(position, mul(dir, hit.distance));
      const [qa, qb] = axisOf(shape, at, rotation);
      const onShape = Math.abs(pointSegment(hit.point, qa, qb) - shape.radius);
      worstPoint = Math.max(worstPoint, onBody, onShape);
      assert.ok(onBody < SWEEP_ON && onShape < SWEEP_ON, `seed ${seed} sweep ${k}: point on the body ${onBody}, on the shape ${onShape}`);
      const out = unit(sub(hit.point, nearestOnSegment(hit.point, body.a, body.b)));
      const miss = 1 - dot(hit.normal, out);
      worstNormal = Math.max(worstNormal, miss);
      assert.ok(miss <= SWEEP_NORMAL, `seed ${seed} sweep ${k}: normal ${hit.normal} vs ${out}`);
    }
  }
  for (const kind of ['sphere', 'capsule'] as const) assert.ok(counts[kind] >= 300, `${kind} sweeps: ${counts[kind]}`);
  assert.ok(capsuleFirst >= 100 && hits - started > 100 && skipped < 25, `${hits} hits, ${capsuleFirst} first on a capsule, ${started} starting in contact, ${skipped} skipped`);
  console.log(`# capsule sweep: ${JSON.stringify(counts)} sweeps, ${hits} hits (${capsuleFirst} first on a capsule, ${started} starting in contact), ${skipped} skipped; worst time-of-impact error ${worst.toExponential(2)} (bound ${SWEEP}), touch point off a surface ${worstPoint.toExponential(2)} (bound ${SWEEP_ON}), normal 1-dot ${worstNormal.toExponential(2)} (bound ${SWEEP_NORMAL})`);
});

test('parallel and collinear capsules: closed-form gaps for overlap and sweep', () => {
  const r = 0.4;
  const h = 1;
  const world = { stepCount: 1 };
  // A capsule along y at the origin
  const snap = QuerySnapshot.create({ source: world, step: 1, handles: [capsuleHandle(1, r, h, 1, world)], pose: [0, 0, 0, 0, 0, 0, 1], hullsCollide: true });
  const shape = { type: 'capsule' as const, radius: 0.25, height: 2 };
  const gap = 0.7;
  // Side by side: gap between the surfaces
  const near = (x: number) => snap.overlap(shape, { position: [x, 0.3, 0] }).hits.length;
  assert.equal(near(r + 0.25 + 1e-7), 0);
  assert.equal(near(r + 0.25 - 1e-7), 1);
  const across = snap.sweep(shape, { position: [r + 0.25 + gap, 0.3, 0] }, [-1, 0, 0], 5)!;
  assert.ok(Math.abs(across.distance - gap) < 1e-9, `${across.distance}`);
  assert.ok(Math.abs(across.normal[0] - 1) < 1e-9 && Math.abs(across.point[0] - r) < 1e-9);
  // Collinear, end to end, along the shared axis: the caps meet
  const along = snap.sweep(shape, { position: [0, h + r + 0.25 + 1 + gap, 0] }, [0, -1, 0], 6)!;
  assert.ok(Math.abs(along.distance - gap) < 1e-9, `${along.distance}`);
  assert.ok(Math.abs(along.normal[1] - 1) < 1e-9);
  // Skew by a right angle (a cross): the gap is the axes' distance less the radii
  const cross90 = snap.sweep(shape, { position: [0, 0.2, 1.5], rotation: [0, 0, Math.SQRT1_2, Math.SQRT1_2] }, [0, 0, -1], 5)!;
  assert.ok(Math.abs(cross90.distance - (1.5 - r - 0.25)) < 1e-9, `${cross90.distance}`);
  // Already overlapping, collinear: a hit at 0
  const inside = snap.sweep(shape, { position: [0, 2.2, 0] }, [1, 0, 0], 5)!;
  assert.equal(inside.distance, 0);
  assert.equal(inside.startedOverlapping, true);
  // Moving away misses
  assert.equal(snap.sweep(shape, { position: [r + 0.25 + gap, 0.3, 0] }, [1, 0, 0], 5), null);
  // Closest point on the axis' line past the end: the cap's tip
  const tip = snap.closestPoint([0, h + r + 0.5, 0])!;
  assert.ok(Math.abs(tip.distance - 0.5) < 1e-12 && Math.abs(tip.point[1] - (h + r)) < 1e-12 && tip.inside === false);
  const side = snap.closestPoint([1, 0.4, 0.2])!;
  assert.ok(Math.abs(side.distance - (Math.hypot(1, 0.2) - r)) < 1e-12);
});

// --- Closest points ------------------------------------------------------------------------------------

test('closestPoint equals the nearest body by the oracle, with points inside capsules and on the axis', () => {
  let queries = 0;
  let inside = 0;
  let skipped = 0;
  let worst = 0;
  let worstOn = 0;
  for (const seed of SEEDS) {
    const w = capsuleWorld(seed);
    const snap = w.snapshot();
    const r = rng(seed * 19);
    const caps = capsulesOf(w);
    for (let k = 0; k < 130; k++) {
      // A third of the points are within a capsule's radius or on its axis, the rest anywhere
      let point: Vec3;
      if (k % 3 === 0) {
        const c = caps[Math.floor(r() * caps.length)];
        point = k % 9 === 0 ? add(c.position, mul(unit(sub(c.a, c.b).every((v) => v === 0) ? [0, 1, 0] : sub(c.a, c.b)), (r() * 2 - 1) * c.half)) : add(c.position, mul(randomUnit(r), r() * (c.half + c.radius)));
      } else point = randomPoint(r, 10);
      const mask = k % 6 === 0 ? 2 : 0xffffffff;
      const per = w.bodies.filter(filterOf(mask)).map((b) => ({ b, ...oraclePoint(b, point) })).sort((x, y) => x.distance - y.distance || x.b.id - y.b.id);
      if (per.some((e) => e.margin < AMBIGUOUS && e.b.shape === 'capsule')) {
        skipped++;
        continue;
      }
      const hit = snap.closestPoint(point, { collidesWith: mask })!;
      queries++;
      const error = Math.abs(hit.distance - per[0].distance);
      worst = Math.max(worst, error);
      assert.ok(error <= CLOSEST, `seed ${seed} point ${k}: ${hit.distance} vs ${per[0].distance}`);
      const tie = per.length > 1 && per[1].distance - per[0].distance < 1e-9;
      if (!tie) assert.equal(hit.bodyId, per[0].b.id);
      const body = w.bodies.find((b) => b.id === hit.bodyId)!;
      if (body.shape === 'capsule') {
        assert.equal(hit.inside, pointSegment(point, body.a, body.b) <= body.radius);
        if (hit.inside) {
          inside++;
          assert.deepEqual([...hit.point], point);
          assert.equal(hit.distance, 0);
          // The outward normal of the nearest surface: away from the segment
          const away = sub(point, nearestOnSegment(point, body.a, body.b));
          if (len(away) > 1e-9) assert.ok(dot(hit.normal, unit(away)) > 1 - 1e-9, `inside normal ${hit.normal} vs ${away}`);
          assert.ok(Math.abs(len(hit.normal) - 1) < 1e-9);
        } else {
          const on = Math.abs(pointSegment(hit.point, body.a, body.b) - body.radius);
          worstOn = Math.max(worstOn, on);
          assert.ok(on < CLOSEST_ON, `the point is on the capsule: ${on}`);
          assert.ok(Math.abs(len(sub(hit.point, point)) - hit.distance) < CLOSEST_ON, 'at the stated distance');
          assert.ok(dot(hit.normal, unit(sub(point, hit.point))) > 1 - 1e-7, 'the normal runs from the body to the point');
        }
      }
      // Within reach only
      assert.ok(snap.closestPoint(point, { collidesWith: mask, maxDistance: per[0].distance + 1e-6 }));
      if (per[0].distance > 1e-3) assert.equal(snap.closestPoint(point, { collidesWith: mask, maxDistance: per[0].distance - 1e-3 }), null);
    }
  }
  assert.ok(queries >= 600 && inside >= 60, `${queries} points, ${inside} inside a capsule`);
  console.log(`# capsule closestPoint: ${queries} points (${inside} inside a capsule, ${skipped} skipped); worst distance error ${worst.toExponential(2)} (bound ${CLOSEST}), nearest point off the capsule ${worstOn.toExponential(2)} (bound ${CLOSEST_ON})`);
});

// --- The hierarchy and the contract ---------------------------------------------------------------------

test('a larger world (1,500 bodies, mostly capsules) agrees too: the hierarchy loses no capsule', () => {
  const w = capsuleWorld(5, { capsules: 1350, others: 150, spread: 25 });
  const snap = w.snapshot();
  const r = rng(99);
  let checked = 0;
  for (let k = 0; k < 60; k++) {
    const origin = randomPoint(r, 30);
    const dir = randomUnit(r);
    const per = w.bodies.map((b) => ({ b, ...oracleRay(b, origin, dir, Infinity) })).filter((e) => e.hit);
    if (per.some((e) => Math.abs(e.margin) < AMBIGUOUS)) continue;
    const best = per.sort((x, y) => x.hit!.t - y.hit!.t)[0];
    const hit = snap.raycast({ origin, direction: dir });
    if (best && per.length > 1 && per[1].hit!.t - best.hit!.t < 1e-6) continue;
    assert.equal(hit?.bodyId, best?.b.id);
    checked++;
    const shape: RefShape = k % 2 ? { type: 'sphere', radius: 1 + r() * 3 } : { type: 'capsule', radius: 0.5, height: 2 };
    const rot: Quat4 = randomRotation(r);
    const position = randomPoint(r, 25);
    const expected = w.bodies.map((b) => ({ b, ...oracleOverlap(b, shape, position, rot) }));
    if (expected.some((e) => e.margin < AMBIGUOUS)) continue;
    assert.deepEqual(snap.overlap(shape as QueryShape, { position, rotation: rot }, { maxResults: 256 }).hits.map((h) => h.bodyId), expected.filter((e) => e.hit).map((e) => e.b.id).slice(0, 256));
    const nearest = w.bodies.map((b) => oraclePoint(b, position)).sort((x, y) => x.distance - y.distance)[0];
    assert.ok(Math.abs(snap.closestPoint(position)!.distance - nearest.distance) < 1e-8);
  }
  assert.ok(checked > 40, `${checked} rays compared`);
});

test('collision groups and ignore filter capsule bodies like the others', () => {
  const w = capsuleWorld(6, { capsules: 150, others: 10, spread: 2.5 });
  const snap = w.snapshot();
  const origin: Vec3 = [-15, 0.3, 0.2];
  const direction: Vec3 = [1, 0, 0];
  const all = snap.raycastAll({ origin, direction }).hits;
  assert.ok(all.some((h) => h.bodyId > 10) && all.length > 3);
  for (const mask of [1, 2, 4, 3]) {
    const expected = all.filter((h) => (w.bodies[h.bodyId - 1].group & mask) !== 0).map((h) => h.bodyId);
    assert.deepEqual(snap.raycastAll({ origin, direction }, { collidesWith: mask }).hits.map((h) => h.bodyId), expected);
  }
  const first = all[0].body;
  assert.equal(snap.raycastAll({ origin, direction }, { ignore: [first] }).hits.length, all.length - 1);
});
