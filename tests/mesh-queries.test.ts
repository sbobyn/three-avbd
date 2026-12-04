// Cooked triangle meshes in the query snapshot (STE-3343 WC-7; docs/WORLD_COLLIDERS_DESIGN.md §6, case 10
// "meshes"): rays, overlaps, sweeps and closest points against an independent f64 brute force over every
// triangle (tests/helpers/mesh-reference.ts), on generated meshes (flat grid, bumpy terrain, closed room,
// rough sphere, and the sphere double-sided) at three rigid poses (none, translated, turned and 480 m away),
// and in a snapshot mixed with boxes, spheres, capsules and hulls. CPU only.
//
// Bounds, stated before the first run (they follow those of the box, sphere and capsule kernels in
// query-snapshot.test.ts: ray and closest distances 1e-8, sweep time 1e-6, overlap sets exact):
//   ray        distance within [loose, strict] reference +- 1e-9; a miss only if the strict reference misses, a hit only if the loose hits;
//              the point on its ray (1e-9) and on the triangle it names (1e-8); a unit normal facing the ray
//   overlap    the set is exact except where a triangle is within 1e-7 of touching (counted, never failed)
//   sweep      the travel within 1e-6 of the reference first touch (window [grazing, robust] as for rays), the touch point on the
//              mesh and on the swept shape (1e-6), the normal toward the shape's axis (cosine > 1 - 1e-4)
//   closest    distance within 1e-9, the point within 1e-8 where the nearest triangle is unique, the normal along point to query
// "Strict" and "loose" are two acceptance rules of the reference (barycentric slack 0 and 1e-7, parallel
// threshold 1e-9 and 1e-15 of the triangle's size): a ray through an edge or a vertex has a window of
// right answers there, and the kernel's rule (slack 1e-9, threshold 1e-14) lies between them.

import assert from 'node:assert/strict';
import { test } from 'node:test';
import { QuerySnapshot, type QueryShape } from '../src/lib/query-snapshot.ts';
import { cookTriangleMesh, type CookedMesh } from '../src/queries/mesh-cook.ts';
import { cookedMeshPose } from '../src/queries/snapshot/mesh.ts';
import type { Body } from '../src/lib/world.ts';
import { boxSurface, gridMesh, meshHandle, roughSphere, terrainMesh, type RawMesh } from './helpers/mesh-worlds.ts';
import {
  nearestOnTriangle, pointTriangleDistance, refMesh, refMeshClosest, refMeshOverlap, refMeshRay, refMeshSweepTriangles, shapeMargin,
  type MeshShape, type Quat, type RefMesh,
} from './helpers/mesh-reference.ts';
import { randomRotation, randomUnit, rng } from './helpers/query-worlds.ts';
import { turn, type Vec3 } from './helpers/query-reference.ts';

const add = (a: ArrayLike<number>, b: ArrayLike<number>): Vec3 => [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
const sub = (a: ArrayLike<number>, b: ArrayLike<number>): Vec3 => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const mul = (a: ArrayLike<number>, s: number): Vec3 => [a[0] * s, a[1] * s, a[2] * s];
const dot = (a: ArrayLike<number>, b: ArrayLike<number>) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const len = (a: ArrayLike<number>) => Math.sqrt(dot(a, a));
const dist = (a: ArrayLike<number>, b: ArrayLike<number>) => len(sub(a, b));

const RAY = 1e-9;
const ON_TRIANGLE = 1e-8;
const CLOSEST = 1e-9;
const CLOSEST_POINT = 1e-8;
const SWEEP = 1e-6;
const BAND = 1e-7;
const PER_KIND = 300;
/** Per pose: 3 poses make 300 a kind and mesh (the reference sweep is the slow one). */
const SWEEPS_PER_POSE = 100;

interface MeshCase { name: string; raw: RawMesh; doubleSided?: boolean; leafSize?: number }
const CASES: MeshCase[] = [
  { name: 'flat grid', raw: gridMesh(20, 10) },
  { name: 'bumpy terrain', raw: terrainMesh(24, 12) },
  { name: 'closed room', raw: boxSurface([6, 3, 5], 8, true) },
  { name: 'rough sphere', raw: roughSphere(4, 3) },
  { name: 'rough sphere, double-sided', raw: roughSphere(4, 3), doubleSided: true },
];
const POSES: Array<{ name: string; origin: Vec3; rotation: Quat | 'random' }> = [
  { name: 'at rest', origin: [0, 0, 0], rotation: [0, 0, 0, 1] },
  { name: 'translated', origin: [37, -12.5, 8], rotation: [0, 0, 0, 1] },
  { name: 'turned, 480 m away', origin: [480, -210, 95], rotation: 'random' },
];

interface Setup { cook: CookedMesh; ref: RefMesh; snap: QuerySnapshot; world: { stepCount: number }; handle: Body; reach: number; centre: Vec3; bySource: Map<number, number> }

const cooks = new Map<string, CookedMesh>();
function cookOf(c: MeshCase): CookedMesh {
  const key = c.name + (c.leafSize ?? '');
  let m = cooks.get(key);
  if (!m) {
    m = cookTriangleMesh(c.raw, { doubleSided: c.doubleSided, leafSize: c.leafSize });
    cooks.set(key, m);
  }
  return m;
}

function setup(c: MeshCase, poseIndex: number, seed: number): Setup {
  const cook = cookOf(c);
  const p = POSES[poseIndex];
  const rotation = p.rotation === 'random' ? randomRotation(rng(seed)) : p.rotation;
  const ref = refMesh(cook, p.origin, rotation);
  const world = { stepCount: 100 };
  const handle = meshHandle(1, cook, 1, world);
  const snap = QuerySnapshot.create({ source: world, step: 100, handles: [handle], pose: ref.pose, hullsCollide: true });
  let reach = 0;
  for (const t of ref.triangles) for (const q of t.p) reach = Math.max(reach, dist(q, ref.position));
  const bySource = new Map<number, number>();
  ref.triangles.forEach((t, k) => bySource.set(t.source, k));
  return { cook, ref, snap, world, handle, reach, centre: ref.position, bySource };
}

/** A point on a random triangle, and a random offset off it. */
function nearPoint(r: () => number, s: Setup, spread: number): { point: Vec3; on: Vec3; tri: number } {
  const k = Math.floor(r() * s.ref.triangles.length);
  const t = s.ref.triangles[k];
  let a = r();
  let b = r();
  if (a + b > 1) { a = 1 - a; b = 1 - b; }
  const on = add(add(mul(t.p[0], 1 - a - b), mul(t.p[1], a)), mul(t.p[2], b)) as Vec3;
  const off = mul(randomUnit(r), r() * spread);
  return { point: add(on, off), on, tri: k };
}

function triangleOf(s: Setup, source: number) {
  const k = s.bySource.get(source);
  assert.ok(k !== undefined, `subshape ${source} is an input triangle of the cooked mesh`);
  return s.ref.triangles[k];
}

// --- Rays -------------------------------------------------------------------------------------------

test('rays, including through vertices, along edges, in a face plane and from inside, equal brute force', () => {
  const tally = { rays: 0, hits: 0, throughVertex: 0, alongEdge: 0, inPlane: 0, inside: 0, windowed: 0, nearParallel: 0 };
  let worst = 0;
  for (const c of CASES) {
    for (let pi = 0; pi < POSES.length; pi++) {
      const s = setup(c, pi, 17 + pi);
      const r = rng(1000 * pi + c.name.length);
      for (let k = 0; k < PER_KIND; k++) {
        const target = nearPoint(r, s, 0);
        const tri = s.ref.triangles[target.tri];
        let aim = target.on;
        let d = randomUnit(r);
        const kind = k % 6;
        if (kind === 1) { aim = tri.p[Math.floor(r() * 3)]; tally.throughVertex++; }
        else if (kind === 2) { const e = Math.floor(r() * 3); aim = mul(add(tri.p[e], tri.p[(e + 1) % 3]), 0.5); }
        else if (kind === 3) { // along an edge, from the extension of its line
          const e = Math.floor(r() * 3);
          d = sub(tri.p[(e + 1) % 3], tri.p[e]);
          d = mul(d, 1 / len(d));
          aim = tri.p[e];
          tally.alongEdge++;
        } else if (kind === 4) { // in the plane of the face (a ray parallel to it)
          d = sub(tri.p[1], tri.p[0]);
          d = mul(d, 1 / len(d));
          aim = r() < 0.5 ? add(target.on, mul(tri.n, 0.0)) : add(target.on, mul(tri.n, 0.3));
          tally.inPlane++;
        } else if (kind === 5) { // from inside the bounding sphere, any direction
          aim = target.on;
        }
        const distance = kind === 5 ? r() * 2 : 0.5 + r() * 6;
        const origin = sub(aim, mul(d, distance));
        const maxDistance = k % 7 === 0 ? distance * (0.4 + r()) : undefined;
        // A ray within 1e-9 radians of a face's plane (but not exactly in it) is decided by the rounding of the
        // inputs (480 m from the origin they are good to 1e-13): the two frames disagree, and so may any answer.
        if (s.ref.triangles.some((t) => { const a = Math.abs(dot(d, t.n)); return a > 1e-15 && a < 1e-9; })) { tally.nearParallel++; continue; }
        const strict = refMeshRay(s.ref, origin, d, maxDistance ?? Infinity, false);
        const loose = refMeshRay(s.ref, origin, d, maxDistance ?? Infinity, true);
        const direction = mul(d, 2.5);
        const hit = s.snap.raycast({ origin, direction, maxDistance });
        tally.rays++;
        if (kind === 5) tally.inside++;
        if (!hit) {
          assert.equal(strict, null, `${c.name} ${POSES[pi].name} ray ${k} (${kind}): a hit at ${strict?.t} expected`);
          const all = s.snap.raycastAll({ origin, direction, maxDistance });
          assert.equal(all.hits.length, 0);
          continue;
        }
        tally.hits++;
        assert.ok(loose, `${c.name} ${POSES[pi].name} ray ${k} (${kind}): no hit expected, got ${hit.distance}`);
        const hi = (strict?.t ?? Infinity) + RAY;
        assert.ok(hit.distance >= loose.t - RAY && hit.distance <= hi, `${c.name} ${POSES[pi].name} ray ${k} (${kind}): ${hit.distance} outside [${loose.t}, ${strict?.t}]`);
        if (!strict || Math.abs(strict.t - loose.t) > RAY) tally.windowed++;
        else worst = Math.max(worst, Math.abs(hit.distance - strict.t));
        assert.ok(dist(hit.point, add(origin, mul(d, hit.distance))) < RAY, 'the point is on the ray');
        const named = triangleOf(s, hit.subshape!);
        assert.ok(pointTriangleDistance(hit.point, named) < ON_TRIANGLE, `${c.name} ray ${k}: the point is on triangle ${hit.subshape}: ${pointTriangleDistance(hit.point, named)}`);
        assert.ok(Math.abs(len(hit.normal) - 1) < 1e-12);
        assert.ok(dot(hit.normal, d) <= 1e-9, 'the normal faces the ray');
        assert.ok(dot(hit.normal, named.n) > 1 - 1e-9 || (named.double && dot(hit.normal, named.n) < -1 + 1e-9), 'the normal is the face normal (flipped toward the ray on a double-sided face)');
        if (strict && Math.abs(strict.t - hit.distance) < 1e-12 && strict.source === hit.subshape) assert.ok(dot(hit.normal, strict.normal) > 1 - 1e-9);
        assert.equal(hit.bodyId, 1);
        assert.equal(hit.body, s.handle);
        const all = s.snap.raycastAll({ origin, direction, maxDistance });
        assert.equal(all.hits.length, 1);
        assert.equal(all.hits[0].distance, hit.distance);
        assert.equal(all.hits[0].subshape, hit.subshape);
      }
    }
  }
  assert.ok(tally.hits > tally.rays * 0.4, JSON.stringify(tally));
  console.log(`# mesh rays: ${JSON.stringify(tally)} over ${CASES.length} meshes x ${POSES.length} poses x ${PER_KIND}; worst distance error where the window is a point ${worst.toExponential(2)}, bound ${RAY}`);
});

test('a ray through any vertex or edge midpoint of a closed or open surface hits it (no seams), at the expected height', () => {
  let rays = 0;
  for (const [name, raw, down] of [['grid', gridMesh(12, 6), true], ['terrain', terrainMesh(12, 6), true]] as Array<[string, RawMesh, boolean]>) {
    const cook = cookTriangleMesh(raw);
    for (const rotation of [[0, 0, 0, 1], randomRotation(rng(5))] as Quat[]) {
      const ref = refMesh(cook, [3, 4, -5], rotation);
      const world = { stepCount: 1 };
      const snap = QuerySnapshot.create({ source: world, step: 1, handles: [meshHandle(1, cook, 1, world)], pose: ref.pose, hullsCollide: true });
      const up = turn(rotation, [0, 1, 0]);
      const targets: Vec3[] = [];
      for (const t of ref.triangles) {
        for (let e = 0; e < 3; e++) {
          targets.push(t.p[e], mul(add(t.p[e], t.p[(e + 1) % 3]), 0.5));
        }
      }
      for (const aim of targets) {
        // From above along the mesh's own up (the heightfield's vertical): every point of a heightfield is hit exactly once, at the target
        const origin = add(aim, mul(up, 4));
        const hit = snap.raycast({ origin, direction: mul(up, -1) });
        rays++;
        assert.ok(hit, `${name}: a ray through ${aim} hits`);
        assert.ok(Math.abs(hit.distance - 4) < 1e-6, `${name}: ${hit.distance} vs 4`);
        assert.ok(down);
      }
    }
  }
  console.log(`# mesh rays through vertices and edge midpoints: ${rays} rays, none leaked through a seam`);
});

test('sides: a ray hits a front face only, double-sided cooks hit both with the normal facing the ray', () => {
  const raw = gridMesh(4, 2);
  const one = cookTriangleMesh(raw);
  const two = cookTriangleMesh(raw, { doubleSided: true });
  const make = (cook: CookedMesh) => {
    const world = { stepCount: 1 };
    return QuerySnapshot.create({ source: world, step: 1, handles: [meshHandle(1, cook, 1, world)], pose: cookedMeshPose(cook), hullsCollide: true });
  };
  const a = make(one);
  const b = make(two);
  const down = a.raycast({ origin: [0.3, 2, 0.4], direction: [0, -1, 0] });
  assert.ok(down && Math.abs(down.distance - 2) < 1e-12);
  assert.deepEqual([...down!.normal].map((v) => Math.abs(v - 0) < 1e-12 ? 0 : v), [0, 1, 0]);
  assert.equal(a.raycast({ origin: [0.3, -2, 0.4], direction: [0, 1, 0] }), null, 'from behind: through');
  const up = b.raycast({ origin: [0.3, -2, 0.4], direction: [0, 1, 0] });
  assert.ok(up && Math.abs(up.distance - 2) < 1e-12 && up.normal[1] === -1);
  const down2 = b.raycast({ origin: [0.3, 2, 0.4], direction: [0, -1, 0] });
  assert.ok(down2 && down2.normal[1] === 1);
  // In the plane of the surface: through
  assert.equal(a.raycast({ origin: [-5, 0, 0.4], direction: [1, 0, 0] }), null);
  // Starting on the surface: distance 0, the face normal (not -direction: a mesh has no inside)
  const on = a.raycast({ origin: [0.3, 0, 0.4], direction: [0, -1, 0.0001] });
  assert.ok(on && on.distance === 0 && Math.abs(on.normal[1] - 1) < 1e-12, 'on the surface, heading into its back: a front face at 0');
  const on2 = a.raycast({ origin: [0.3, 0, 0.4], direction: [0, 1, 0] });
  assert.equal(on2, null, 'on the surface and leaving it by the front: its back face is not hit');
  const on3 = a.raycast({ origin: [0.3, 1e-12, 0.4], direction: [0, -1, 0] });
  assert.ok(on3 && on3.distance <= 1e-9 + 1e-12 && on3.normal[1] === 1);
  // Closed room (normals inward): from inside it hits the wall, from outside it passes
  const room = cookTriangleMesh(boxSurface([5, 5, 5], 4, true));
  const w = { stepCount: 1 };
  const rs = QuerySnapshot.create({ source: w, step: 1, handles: [meshHandle(1, room, 1, w)], pose: cookedMeshPose(room), hullsCollide: true });
  const wall = rs.raycast({ origin: [0.1, 0.2, 0.3], direction: [1, 0, 0] });
  assert.ok(wall && Math.abs(wall.distance - 4.9) < 1e-6 && Math.abs(wall.normal[0] + 1) < 1e-12);
  // From outside the near wall's back is passed through, the far wall's front (seen through the room) is hit
  const far = rs.raycast({ origin: [20, 0.2, 0.3], direction: [-1, 0, 0] });
  assert.ok(far && Math.abs(far.distance - 25) < 1e-6 && Math.abs(far.normal[0] - 1) < 1e-12);
  assert.equal(rs.raycast({ origin: [20, 0.2, 0.3], direction: [-1, 0, 0], maxDistance: 20 }), null, 'the near wall alone, from outside: its back');
});

// --- Overlaps ---------------------------------------------------------------------------------------

function randomShape(r: () => number, kind: 'sphere' | 'box' | 'capsule'): MeshShape {
  if (kind === 'sphere') return { type: 'sphere', radius: 0.15 + r() * 1.2 };
  if (kind === 'box') return { type: 'box', size: [0.3 + r() * 2, 0.3 + r() * 2, 0.3 + r() * 2] };
  return { type: 'capsule', radius: 0.15 + r() * 0.7, height: 0.3 + r() * 2 };
}

test('overlaps of spheres, boxes and capsules equal brute force, from either side of a triangle', () => {
  const tally = { sphere: 0, box: 0, capsule: 0, hits: 0, unsure: 0 };
  for (const c of CASES) {
    for (let pi = 0; pi < POSES.length; pi++) {
      const s = setup(c, pi, 31 + pi);
      const r = rng(7000 + 13 * pi + c.name.length);
      for (const kind of ['sphere', 'box', 'capsule'] as const) {
        for (let k = 0; k < PER_KIND; k++) {
          const shape = randomShape(r, kind);
          const near = nearPoint(r, s, 1.5);
          const rotation = randomRotation(r);
          const expected = refMeshOverlap(s.ref, shape, near.point, rotation, BAND);
          const got = s.snap.overlap(shape as QueryShape, { position: near.point, rotation });
          tally[kind]++;
          assert.equal(got.complete, true);
          if (expected.verdict === 'unsure') { tally.unsure++; assert.ok(got.hits.length <= 1); }
          else {
            assert.equal(got.hits.length, expected.verdict === 'hit' ? 1 : 0, `${c.name} ${POSES[pi].name} ${kind} ${k}: margin ${expected.margin}`);
          }
          if (got.hits.length) {
            tally.hits++;
            const h = got.hits[0];
            assert.equal(h.bodyId, 1);
            const t = triangleOf(s, h.subshape!);
            assert.ok(shapeMargin(shape, near.point, rotation, t) <= BAND, `${c.name} ${kind} ${k}: triangle ${h.subshape} is touched`);
          }
        }
      }
    }
  }
  assert.ok(tally.hits > 0.3 * 3 * PER_KIND * CASES.length * POSES.length * 0.5, JSON.stringify(tally));
  console.log(`# mesh overlaps: ${JSON.stringify(tally)}, sets exact outside a ${BAND} touching band`);
});

test('touching counts as overlapping, from either side; a hair apart does not', () => {
  const cook = cookTriangleMesh(gridMesh(8, 4));
  const world = { stepCount: 1 };
  const snap = QuerySnapshot.create({ source: world, step: 1, handles: [meshHandle(1, cook, 1, world)], pose: cookedMeshPose(cook), hullsCollide: true });
  const n = (position: Vec3, shape: QueryShape) => snap.overlap(shape, { position }).hits.length;
  for (const side of [1, -1]) {
    assert.equal(n([0.3, 0.5 * side, 0.2], { type: 'sphere', radius: 0.5 }), 1, 'touching');
    assert.equal(n([0.3, (0.5 + 1e-6) * side, 0.2], { type: 'sphere', radius: 0.5 }), 0, 'a hair apart');
    assert.equal(n([0.3, 0.25 * side, 0.2], { type: 'box', size: [1, 0.5, 1] }), 1, 'a box face on the surface');
    assert.equal(n([0.3, (0.25 + 1e-6) * side, 0.2], { type: 'box', size: [1, 0.5, 1] }), 0);
    assert.equal(n([0.3, 0.75 * side, 0.2], { type: 'capsule', radius: 0.25, height: 1 }), 1, 'a capsule end ball touching');
    assert.equal(n([0.3, (0.75 + 1e-6) * side, 0.2], { type: 'capsule', radius: 0.25, height: 1 }), 0);
  }
});

// --- Sweeps -----------------------------------------------------------------------------------------

test('sphere and capsule sweeps equal brute force first touch, culling the faces they leave or cross from behind', () => {
  const tally = { sphere: 0, capsule: 0, hits: 0, started: 0, windowed: 0 };
  let worst = 0;
  let worstError = 0;
  for (const c of CASES) {
    for (let pi = 0; pi < POSES.length; pi++) {
      const s = setup(c, pi, 41 + pi);
      const r = rng(9000 + 7 * pi + c.name.length);
      for (const kind of ['sphere', 'capsule'] as const) {
        for (let k = 0; k < SWEEPS_PER_POSE; k++) {
          const shape = randomShape(r, kind) as Exclude<MeshShape, { type: 'box' }>;
          const near = nearPoint(r, s, 3);
          const rotation = randomRotation(r);
          // Half the sweeps aim at the surface, half are random
          let dir = randomUnit(r);
          if (k % 2 === 0) {
            const target = nearPoint(r, s, 0).on;
            const toward = sub(target, near.point);
            if (len(toward) > 0.05) dir = mul(toward, 1 / len(toward));
          }
          if (k % 11 === 0) dir = mul(s.ref.triangles[near.tri].n, k % 22 === 0 ? -1 : 1);
          const maxDistance = 0.5 + r() * 7;
          const list = refMeshSweepTriangles(s.ref, shape, near.point, rotation, dir, maxDistance);
          let robust = Infinity;
          let loose = Infinity;
          for (const e of list) {
            if (e.least <= -BAND) robust = Math.min(robust, e.t);
            loose = Math.min(loose, e.t);
          }
          const hit = s.snap.sweep(shape as never, { position: near.point, rotation }, mul(dir, 3), maxDistance);
          tally[kind]++;
          if (!hit) {
            assert.equal(robust, Infinity, `${c.name} ${POSES[pi].name} ${kind} sweep ${k}: a hit at ${robust} expected`);
            continue;
          }
          tally.hits++;
          assert.ok(loose < Infinity, `${c.name} ${POSES[pi].name} ${kind} sweep ${k}: no hit expected, got ${hit.distance}`);
          const lo = loose - SWEEP;
          const up = robust + SWEEP;
          worst = Math.max(worst, Math.max(lo - hit.distance, hit.distance - up, 0));
          assert.ok(hit.distance >= lo && hit.distance <= up, `${c.name} ${POSES[pi].name} ${kind} sweep ${k}: ${hit.distance} outside [${loose}, ${robust}]`);
          if (Math.abs(robust - loose) > SWEEP) tally.windowed++;
          else worstError = Math.max(worstError, Math.abs(hit.distance - robust));
          assert.ok(Math.abs(hit.fraction - hit.distance / maxDistance) < 1e-12);
          const named = triangleOf(s, hit.subshape!);
          assert.ok(list.some((e) => e.source === hit.subshape && Math.abs(e.t - hit.distance) < 1e-5), `${c.name} sweep ${k}: triangle ${hit.subshape} is one the reference touches at ${hit.distance}`);
          if (robust === 0) assert.ok(hit.startedOverlapping && hit.distance === 0);
          if (hit.startedOverlapping) { tally.started++; continue; }
          // The touch: on the triangle, on the swept shape, the normal from the one to the other
          const at = add(near.point, mul(dir, hit.distance));
          assert.ok(pointTriangleDistance(hit.point, named) < SWEEP, `${c.name} sweep ${k}: the point is on triangle ${hit.subshape}`);
          const ends: [Vec3, Vec3] = shape.type === 'capsule' ? [add(at, turn(rotation, [0, shape.height / 2, 0])), sub(at, turn(rotation, [0, shape.height / 2, 0]))] : [at, at];
          const ab = sub(ends[1], ends[0]);
          const l2 = dot(ab, ab);
          const along = l2 === 0 ? 0 : Math.max(0, Math.min(1, dot(sub(hit.point, ends[0]), ab) / l2));
          const axisPoint = add(ends[0], mul(ab, along));
          assert.ok(Math.abs(dist(hit.point, axisPoint) - shape.radius) < SWEEP, `${c.name} sweep ${k}: the point is on the shape`);
          const toward = sub(axisPoint, hit.point);
          assert.ok(dot(hit.normal, toward) / len(toward) > 1 - 1e-4, `${c.name} sweep ${k}: normal ${hit.normal} toward ${toward}`);
        }
      }
    }
  }
  assert.ok(tally.hits > 0.25 * (tally.sphere + tally.capsule), JSON.stringify(tally));
  console.log(`# mesh sweeps: ${JSON.stringify(tally)}, worst excess over the reference window ${worst.toExponential(2)}, worst time-of-impact error where the window is a point ${worstError.toExponential(2)}, tolerance ${SWEEP}`);
});

test('sweeps are one-sided in motion: leaving a face or crossing it from behind hits nothing, reaching it hits', () => {
  const cook = cookTriangleMesh(gridMesh(8, 4));
  const world = { stepCount: 1 };
  const snap = QuerySnapshot.create({ source: world, step: 1, handles: [meshHandle(1, cook, 1, world)], pose: cookedMeshPose(cook), hullsCollide: true });
  const sphere = { type: 'sphere', radius: 0.5 } as const;
  const down = snap.sweep(sphere, { position: [0.3, 3, 0.2] }, [0, -1, 0], 10);
  assert.ok(down && Math.abs(down.distance - 2.5) < 1e-9 && !down.startedOverlapping && Math.abs(down.normal[1] - 1) < 1e-9);
  assert.equal(snap.sweep(sphere, { position: [0.3, -3, 0.2] }, [0, 1, 0], 10), null, 'from behind, up through it');
  assert.equal(snap.sweep(sphere, { position: [0.3, 3, 0.2] }, [0, 1, 0], 10), null, 'leaving it');
  // Resting on it: touching counts for moving into it and along it, not for moving away
  const rest = { position: [0.3, 0.5, 0.2] };
  const into = snap.sweep(sphere, rest, [0, -1, 0], 1);
  assert.ok(into && into.startedOverlapping && into.distance === 0);
  const along = snap.sweep(sphere, rest, [1, 0, 0], 1);
  assert.ok(along && along.startedOverlapping && along.distance === 0);
  assert.equal(snap.sweep(sphere, rest, [0, 1, 0], 1), null);
  const double = cookTriangleMesh(gridMesh(8, 4), { doubleSided: true });
  const w2 = { stepCount: 1 };
  const snap2 = QuerySnapshot.create({ source: w2, step: 1, handles: [meshHandle(1, double, 1, w2)], pose: cookedMeshPose(double), hullsCollide: true });
  const through = snap2.sweep(sphere, { position: [0.3, -3, 0.2] }, [0, 1, 0], 10);
  assert.ok(through && Math.abs(through.distance - 2.5) < 1e-9 && Math.abs(through.normal[1] + 1) < 1e-9);
});

// --- Closest points ---------------------------------------------------------------------------------

test('closest points equal brute force: distance, point, normal and triangle, from either side, with maxDistance', () => {
  const tally = { queries: 0, onSurface: 0, limited: 0 };
  let worstDistance = 0;
  let worstPoint = 0;
  for (const c of CASES) {
    for (let pi = 0; pi < POSES.length; pi++) {
      const s = setup(c, pi, 53 + pi);
      const r = rng(11000 + 5 * pi + c.name.length);
      for (let k = 0; k < PER_KIND; k++) {
        const near = nearPoint(r, s, k % 4 === 0 ? 20 : 2.5);
        const p = k % 25 === 0 ? near.on : near.point;
        const want = refMeshClosest(s.ref, p);
        const hit = s.snap.closestPoint(p);
        tally.queries++;
        assert.ok(hit, 'a closest point');
        assert.ok(Math.abs(hit.distance - want.distance) <= CLOSEST, `${c.name} ${POSES[pi].name} closest ${k}: ${hit.distance} vs ${want.distance}`);
        assert.equal(hit.inside, false);
        assert.equal(hit.bodyId, 1);
        worstDistance = Math.max(worstDistance, Math.abs(hit.distance - want.distance));
        const unique = want.second - want.distance > 1e-6;
        if (unique) {
          worstPoint = Math.max(worstPoint, dist(hit.point, want.point));
          assert.ok(dist(hit.point, want.point) <= CLOSEST_POINT, `${c.name} closest ${k}: point`);
          assert.equal(hit.subshape, want.source);
        } else assert.ok(Math.abs(pointTriangleDistance(p, triangleOf(s, hit.subshape!)) - want.distance) <= CLOSEST);
        assert.ok(Math.abs(len(hit.normal) - 1) < 1e-9);
        if (want.distance > 1e-6) assert.ok(dot(hit.normal, mul(sub(p, hit.point), 1 / want.distance)) > 1 - 1e-8, `${c.name} closest ${k}: normal`);
        else { tally.onSurface++; assert.ok(Math.abs(dot(hit.normal, triangleOf(s, hit.subshape!).n)) > 1 - 1e-9); }
        if (k % 3 === 0 && want.distance > 1e-4) {
          tally.limited++;
          assert.equal(s.snap.closestPoint(p, { maxDistance: want.distance * 0.99 - 1e-6 }), null);
          const within = s.snap.closestPoint(p, { maxDistance: want.distance + 1e-6 });
          assert.ok(within && Math.abs(within.distance - want.distance) <= CLOSEST);
        }
      }
    }
  }
  console.log(`# mesh closest points: ${JSON.stringify(tally)}, worst distance error ${worstDistance.toExponential(2)} (bound ${CLOSEST}), worst point error ${worstPoint.toExponential(2)} (bound ${CLOSEST_POINT})`);
});

// --- Poses, filters and the shared cook -----------------------------------------------------------

test('cookedMeshPose puts the geometry origin where it was asked: the cook\'s vertices land on the input\'s, turned and moved', () => {
  const raw = terrainMesh(10, 5);
  const cook = cookTriangleMesh(raw, { weld: 0 });
  const rotation = randomRotation(rng(3));
  const origin: Vec3 = [-20, 7, 33];
  const pose = cookedMeshPose(cook, origin, rotation);
  assert.ok(Math.abs(Math.hypot(pose[3], pose[4], pose[5], pose[6]) - 1) < 1e-15);
  let worst = 0;
  for (let t = 0; t < cook.triangleCount; t++) {
    const source = cook.sourceTriangle[t];
    for (let c = 0; c < 3; c++) {
      const v = cook.triangles[4 * t + c];
      const local: Vec3 = [cook.vertices[4 * v], cook.vertices[4 * v + 1], cook.vertices[4 * v + 2]];
      const world = add(turn(rotation, local), pose);
      const input = raw.indices[3 * source + c];
      const expected = add(turn(rotation, [raw.positions[3 * input], raw.positions[3 * input + 1], raw.positions[3 * input + 2]]), origin);
      worst = Math.max(worst, dist(world, expected));
    }
  }
  // The only loss is the f32 rounding of the box-centre-relative vertices (about 6e-8 at 10 m)
  assert.ok(worst < 2e-6, `worst vertex error ${worst}`);
  assert.throws(() => cookedMeshPose(cook, origin, [0, 0, 0, 0]), RangeError);
  console.log(`# cookedMeshPose: vertices land within ${worst.toExponential(2)} of the input's, turned and moved`);
});

test('groups, ignore and maxResults filter a mesh body like any other; one cook serves many snapshots and bodies', () => {
  const cook = cookOf(CASES[0]);
  const world = { stepCount: 5 };
  const a = meshHandle(1, cook, 2, world);
  const b = meshHandle(2, cook, 4, world);
  (a as unknown as { world: unknown }).world = world;
  const poseA = cookedMeshPose(cook, [0, 0, 0]);
  const poseB = cookedMeshPose(cook, [0, 3, 0]);
  const snap = QuerySnapshot.create({ source: world, step: 5, handles: [a, b], pose: [...poseA, ...poseB], hullsCollide: true });
  const ray = { origin: [0.2, 9, 0.3], direction: [0, -1, 0] };
  const both = snap.raycastAll(ray);
  assert.deepEqual(both.hits.map((h) => h.bodyId), [2, 1]);
  assert.ok(Math.abs(both.hits[0].distance - 6) < 1e-9 && Math.abs(both.hits[1].distance - 9) < 1e-9);
  assert.equal(snap.raycast(ray, { collidesWith: 2 })!.bodyId, 1);
  assert.equal(snap.raycastAll(ray, { maxResults: 1 }).complete, false);
  const shape = { type: 'sphere', radius: 0.5 } as const;
  assert.deepEqual(snap.overlap(shape, { position: [0, 3.2, 0] }).hits.map((h) => h.bodyId), [2]);
  assert.deepEqual(snap.overlap(shape, { position: [0, 3.2, 0] }, { collidesWith: 2 }).hits.map((h) => h.bodyId), []);
  assert.deepEqual(snap.overlap(shape, { position: [0, 0.3, 0] }).hits.map((h) => [h.bodyId, h.subshape !== undefined]), [[1, true]]);
  assert.deepEqual(snap.overlap(shape, { position: [0, 1.6, 0] }).hits, []);
  assert.equal(snap.closestPoint([0, 1, 0])!.bodyId, 1);
  assert.equal(snap.closestPoint([0, 2, 0])!.bodyId, 2);
  // A tie between the two bodies goes to the lower slot
  assert.equal(snap.closestPoint([0, 1.5, 0])!.bodyId, 1);
  const hit = snap.sweep(shape, { position: [0.2, 9, 0.3] }, [0, -1, 0], 20)!;
  assert.equal(hit.bodyId, 2);
  assert.ok(Math.abs(hit.distance - 5.5) < 1e-9);
  snap.dispose();
  assert.throws(() => snap.raycast(ray));
  // A mesh body must carry its cook
  assert.throws(() => QuerySnapshot.create({ source: world, step: 5, handles: [{ ...a, mesh: null } as unknown as Body], pose: poseA, hullsCollide: true }), /without its cooked mesh/);
});

test('the BVH leaf size does not change an answer', () => {
  const sphere = roughSphere(4, 3);
  const results: string[][] = [];
  for (const leafSize of [1, 4, 16]) {
    const cook = cookTriangleMesh(sphere, { leafSize, doubleSided: true });
    const world = { stepCount: 1 };
    const pose = cookedMeshPose(cook, [1, 2, 3], [0.1, 0.2, 0.3, 0.9]);
    const snap = QuerySnapshot.create({ source: world, step: 1, handles: [meshHandle(1, cook, 1, world)], pose, hullsCollide: true });
    const r = rng(77);
    const out: string[] = [];
    for (let k = 0; k < 150; k++) {
      const p: Vec3 = [(r() * 2 - 1) * 8, (r() * 2 - 1) * 8, (r() * 2 - 1) * 8];
      const d = randomUnit(r);
      const ray = snap.raycast({ origin: p, direction: d });
      const cp = snap.closestPoint(p);
      const sw = snap.sweep({ type: 'capsule', radius: 0.3, height: 0.8 }, { position: p, rotation: randomRotation(r) }, d, 6);
      const ov = snap.overlap({ type: 'box', size: [1, 2, 1] }, { position: p, rotation: randomRotation(r) });
      out.push(JSON.stringify([ray && [ray.distance, ray.subshape], cp && [cp.distance, cp.subshape], sw && [sw.distance, sw.subshape], ov.hits.length > 0]));
    }
    results.push(out);
  }
  // Triangle ids on a tie may differ, distances and verdicts may not
  const strip = (e: string) => (JSON.parse(e) as Array<unknown>).map((x) => (Array.isArray(x) ? x[0] : x));
  for (let i = 0; i < results[0].length; i++) {
    const [a, b, c] = results.map((r) => strip(r[i]));
    assert.deepEqual(a, b, `query ${i}: leaf 1 vs 4`);
    assert.deepEqual(a, c, `query ${i}: leaf 1 vs 16`);
  }
});

void nearestOnTriangle;
