// A snapshot holding boxes, spheres, capsules, hulls and a cooked mesh at once (STE-3343 WC-7, case 10 and
// acceptance 5): every query kind returns the nearest across the kinds, against the existing per-shape
// references (query-reference.ts, capsule-reference.ts) beside the mesh reference (mesh-reference.ts).
// Bounds as in tests/mesh-queries.test.ts (and the rest of the snapshot's): ray and closest distance 1e-8,
// sweep time 1e-6, overlap sets exact where no body is within 1e-7 of touching (sure hits must be there,
// sure misses must not; the rest are counted).

import assert from 'node:assert/strict';
import { test } from 'node:test';
import { QuerySnapshot, type QueryShape } from '../src/lib/query-snapshot.ts';
import { cookTriangleMesh } from '../src/queries/mesh-cook.ts';
import { oracleOverlap, oraclePoint, oracleRay, oracleSweep, type AnyBody } from './helpers/capsule-reference.ts';
import { capsuleWorld } from './helpers/capsule-worlds.ts';
import { boxSurface, meshHandle, roughSphere, terrainMesh, type RawMesh } from './helpers/mesh-worlds.ts';
import { refMesh, refMeshClosest, refMeshOverlap, refMeshRay, refMeshSweepTriangles, type MeshShape, type Quat } from './helpers/mesh-reference.ts';
import { randomRotation, randomUnit, rng } from './helpers/query-worlds.ts';
import type { RefShape, Vec3 } from './helpers/query-reference.ts';
import type { Body } from '../src/lib/world.ts';

const sub = (a: ArrayLike<number>, b: ArrayLike<number>): Vec3 => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const mul = (a: ArrayLike<number>, s: number): Vec3 => [a[0] * s, a[1] * s, a[2] * s];
const dot = (a: ArrayLike<number>, b: ArrayLike<number>) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];

const RAY = 1e-8;
const CLOSEST = 1e-8;
const SWEEP = 1e-6;
const BAND = 1e-7;
const HULL_RAY = 5e-7; // a hull's face planes are f32-built (as in query-snapshot.test.ts)

const MESHES: Array<{ name: string; raw: RawMesh; origin: Vec3; rotation: Quat | 'random' }> = [
  { name: 'terrain', raw: terrainMesh(24, 12), origin: [0, -1, 0], rotation: [0, 0, 0, 1] },
  { name: 'room', raw: boxSurface([7, 5, 6], 8, true), origin: [1, 0, -1], rotation: 'random' },
  { name: 'rough sphere', raw: roughSphere(4, 3), origin: [-1, 0.5, 1], rotation: 'random' },
  { name: 'terrain, turned', raw: terrainMesh(24, 12), origin: [3, 2, -2], rotation: 'random' },
];

interface Mixed { snap: QuerySnapshot; others: AnyBody[]; mesh: ReturnType<typeof refMesh>; handles: Body[]; meshId: number }

function mixed(seed: number, c: (typeof MESHES)[number]): Mixed {
  const cw = capsuleWorld(seed, { capsules: 10, others: 18, spread: 6 });
  const cook = cookTriangleMesh(c.raw);
  const rotation = c.rotation === 'random' ? randomRotation(rng(seed + 3)) : c.rotation;
  const mesh = refMesh(cook, c.origin, rotation);
  const meshId = cw.handles.length + 1;
  const handles = [...cw.handles, meshHandle(meshId, cook, 7, cw.world)];
  const pose = [...cw.pose, ...mesh.pose];
  const snap = QuerySnapshot.create({ source: cw.world, step: cw.world.stepCount, handles, pose, hullsCollide: true });
  return { snap, others: cw.bodies, mesh, handles, meshId };
}

const point = (r: () => number, spread = 9): Vec3 => [(r() * 2 - 1) * spread, (r() * 2 - 1) * spread, (r() * 2 - 1) * spread];

test('mixed snapshot: the nearest ray hit across boxes, spheres, capsules, hulls and a mesh', () => {
  const tally = { rays: 0, hits: 0, meshNearest: 0, otherNearest: 0, ambiguous: 0 };
  for (const c of MESHES) {
    for (const seed of [11, 23, 37]) {
      const w = mixed(seed, c);
      const r = rng(seed * 5 + c.name.length);
      for (let k = 0; k < 100 / 3 + 1; k++) {
        const origin = point(r, 11);
        let d = randomUnit(r);
        if (k % 2) {
          const aim = point(r, 6);
          const l = Math.hypot(...sub(aim, origin));
          if (l > 1e-3) d = mul(sub(aim, origin), 1 / l);
        }
        if (w.mesh.triangles.some((t) => { const a = Math.abs(dot(d, t.n)); return a > 1e-15 && a < 1e-9; })) { tally.ambiguous++; continue; }
        const maxDistance = k % 5 === 0 ? 3 + r() * 8 : Infinity;
        let tOther = Infinity;
        let idOther = -1;
        let tangent = false;
        for (const b of w.others) {
          const o = oracleRay(b, origin, d, maxDistance);
          if (Math.abs(o.margin) < 1e-6) tangent = true;
          if (o.hit && (o.hit.t < tOther || (o.hit.t === tOther && b.id < idOther))) { tOther = o.hit.t; idOther = b.id; }
        }
        if (tangent) { tally.ambiguous++; continue; }
        const strict = refMeshRay(w.mesh, origin, d, maxDistance, false);
        const loose = refMeshRay(w.mesh, origin, d, maxDistance, true);
        const hit = w.snap.raycast({ origin, direction: mul(d, 2), maxDistance: maxDistance === Infinity ? undefined : maxDistance });
        tally.rays++;
        const lo = Math.min(tOther, loose?.t ?? Infinity);
        const hi = Math.min(tOther, strict?.t ?? Infinity);
        if (!hit) { assert.equal(hi, Infinity, `${c.name} seed ${seed} ray ${k}: a hit at ${hi} expected`); continue; }
        tally.hits++;
        assert.ok(lo < Infinity, `${c.name} seed ${seed} ray ${k}: no hit expected`);
        const slack = hit.bodyId === w.meshId ? RAY : HULL_RAY;
        assert.ok(hit.distance >= lo - slack && hit.distance <= hi + slack, `${c.name} seed ${seed} ray ${k}: ${hit.distance} outside [${lo}, ${hi}]`);
        const meshT = strict?.t ?? Infinity;
        if (meshT + 1e-6 < tOther) { assert.equal(hit.bodyId, w.meshId); tally.meshNearest++; assert.ok(hit.subshape !== undefined); }
        else if (tOther + 1e-6 < (loose?.t ?? Infinity)) { assert.equal(hit.bodyId, idOther); tally.otherNearest++; assert.equal(hit.subshape, undefined); }
        // The list has each body once, nearest first, and starts with the nearest
        const all = w.snap.raycastAll({ origin, direction: mul(d, 2), maxDistance: maxDistance === Infinity ? undefined : maxDistance });
        assert.equal(all.hits[0].bodyId, hit.bodyId);
        for (let j = 1; j < all.hits.length; j++) assert.ok(all.hits[j].distance >= all.hits[j - 1].distance);
        assert.equal(new Set(all.hits.map((h) => h.bodyId)).size, all.hits.length);
      }
    }
  }
  assert.ok(tally.meshNearest > 20 && tally.otherNearest > 20, JSON.stringify(tally));
  console.log(`# mixed rays: ${JSON.stringify(tally)}`);
});

test('mixed snapshot: overlaps return every body of every kind that touches the shape, once', () => {
  const tally = { queries: 0, sure: 0, unsure: 0, meshHits: 0 };
  for (const c of MESHES) {
    for (const seed of [11, 23, 37]) {
      const w = mixed(seed, c);
      const r = rng(seed * 3 + c.name.length);
      for (let k = 0; k < 100; k++) {
        const kind = (['sphere', 'box', 'capsule'] as const)[k % 3];
        const shape: RefShape = kind === 'sphere' ? { type: 'sphere', radius: 0.2 + r() * 1.5 } : kind === 'box' ? { type: 'box', size: [0.4 + r() * 2.5, 0.4 + r() * 2.5, 0.4 + r() * 2.5] } : { type: 'capsule', radius: 0.2 + r() * 0.8, height: 0.4 + r() * 2.5 };
        const position = point(r, 8);
        const rotation = randomRotation(r);
        const sure = new Set<number>();
        const possible = new Set<number>();
        for (const b of w.others) {
          const o = oracleOverlap(b, shape, position, rotation);
          if (o.margin < BAND) possible.add(b.id);
          else if (o.hit) { sure.add(b.id); possible.add(b.id); }
        }
        const m = refMeshOverlap(w.mesh, shape as MeshShape, position, rotation, BAND);
        if (m.verdict === 'hit') { sure.add(w.meshId); possible.add(w.meshId); } else if (m.verdict === 'unsure') possible.add(w.meshId);
        const got = w.snap.overlap(shape as QueryShape, { position, rotation });
        tally.queries++;
        const ids = got.hits.map((h) => h.bodyId);
        assert.equal(new Set(ids).size, ids.length);
        assert.deepEqual(ids, [...ids].sort((a, b) => a - b), 'in slot order');
        for (const id of sure) assert.ok(ids.includes(id), `${c.name} seed ${seed} overlap ${k} (${kind}): body ${id} touches`);
        for (const id of ids) assert.ok(possible.has(id), `${c.name} seed ${seed} overlap ${k} (${kind}): body ${id} does not touch`);
        tally.sure += sure.size;
        tally.unsure += possible.size - sure.size;
        if (ids.includes(w.meshId)) {
          tally.meshHits++;
          assert.ok(got.hits.find((h) => h.bodyId === w.meshId)!.subshape !== undefined);
        }
      }
    }
  }
  assert.ok(tally.meshHits > 30 && tally.sure > 200, JSON.stringify(tally));
  console.log(`# mixed overlaps: ${JSON.stringify(tally)}`);
});

test('mixed snapshot: the first sweep touch across the kinds, and the closest point of the nearest body', () => {
  const tally = { sweeps: 0, hits: 0, meshFirst: 0, otherFirst: 0, closest: 0, meshClosest: 0, otherClosest: 0 };
  for (const c of MESHES) {
    for (const seed of [11, 23, 37]) {
      const w = mixed(seed, c);
      const r = rng(seed * 9 + c.name.length);
      for (let k = 0; k < 100; k++) {
        // Sweeps: sphere and capsule
        const shape: RefShape = k % 2 ? { type: 'sphere', radius: 0.2 + r() * 1.2 } : { type: 'capsule', radius: 0.2 + r() * 0.7, height: 0.4 + r() * 2 };
        const position = point(r, 9);
        const rotation = randomRotation(r);
        let dir = randomUnit(r);
        if (k % 3) {
          const aim = point(r, 5);
          const l = Math.hypot(...sub(aim, position));
          if (l > 1e-3) dir = mul(sub(aim, position), 1 / l);
        }
        const maxDistance = 1 + r() * 9;
        let tOther = Infinity;
        let idOther = -1;
        for (const b of w.others) {
          const o = oracleSweep(b, shape as Exclude<RefShape, { type: 'box' }>, position, rotation, dir, maxDistance);
          if (o.t !== null && (o.t < tOther || (o.t === tOther && b.id < idOther))) { tOther = o.t; idOther = b.id; }
        }
        const list = refMeshSweepTriangles(w.mesh, shape as Exclude<MeshShape, { type: 'box' }>, position, rotation, dir, maxDistance);
        let robust = Infinity;
        let loose = Infinity;
        for (const e of list) {
          if (e.least <= -BAND) robust = Math.min(robust, e.t);
          loose = Math.min(loose, e.t);
        }
        const hit = w.snap.sweep(shape as never, { position, rotation }, mul(dir, 2), maxDistance);
        tally.sweeps++;
        const lo = Math.min(tOther, loose) - SWEEP;
        const hi = Math.min(tOther, robust) + SWEEP;
        if (!hit) { assert.ok(!(Math.min(tOther, robust) < Infinity), `${c.name} seed ${seed} sweep ${k}: a hit at ${Math.min(tOther, robust)} expected`); }
        else {
          tally.hits++;
          assert.ok(hit.distance >= lo && hit.distance <= hi, `${c.name} seed ${seed} sweep ${k}: ${hit.distance} outside [${lo}, ${hi}]`);
          if (robust + 1e-5 < tOther) { assert.equal(hit.bodyId, w.meshId); tally.meshFirst++; }
          else if (tOther + 1e-5 < loose) { assert.equal(hit.bodyId, idOther); tally.otherFirst++; }
        }
        // Closest point
        const p = point(r, 9);
        let dOther = Infinity;
        let nearest = -1;
        for (const b of w.others) {
          const o = oraclePoint(b, p);
          if (o.distance < dOther) { dOther = o.distance; nearest = b.id; }
        }
        const m = refMeshClosest(w.mesh, p);
        const best = Math.min(dOther, m.distance);
        const cp = w.snap.closestPoint(p);
        tally.closest++;
        assert.ok(cp);
        assert.ok(Math.abs(cp.distance - best) <= CLOSEST, `${c.name} seed ${seed} closest ${k}: ${cp.distance} vs ${best}`);
        if (m.distance + 1e-6 < dOther) { assert.equal(cp.bodyId, w.meshId); tally.meshClosest++; assert.equal(cp.inside, false); assert.ok(cp.subshape !== undefined); }
        else if (dOther + 1e-6 < m.distance) { assert.equal(cp.bodyId, nearest); tally.otherClosest++; }
      }
    }
  }
  assert.ok(tally.meshFirst > 15 && tally.otherFirst > 15 && tally.meshClosest > 20 && tally.otherClosest > 20, JSON.stringify(tally));
  console.log(`# mixed sweeps and closest points: ${JSON.stringify(tally)}`);
});
