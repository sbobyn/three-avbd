// Compounds in the query snapshot (STE-3343 WC-10 slice 3b): a compound is one entry per part (a box, sphere or
// capsule at the part's world pose), so every query on a world of compounds must answer as the same query on a world
// where each part is a body of its own (whose kernels tests/query-snapshot*.test.ts check against brute force),
// with the parts mapped back to their compound: the nearest part for rays, sweeps and closest points, a compound
// listed once (at its nearest part) in raycastAll and once in overlap, `subshape` its part, `ignore` and the
// collision group applying to every part, and `complete` counting compounds, not parts. CPU only; through a real
// World in tests-gpu/compound-draw.gpu.test.ts.
//
// The split world's part poses are composed with the snapshot's own arithmetic, so both run the same kernels on the
// same numbers. Bounds, fixed before the first run: distances within 1e-12, normals and points within 1e-9. (The first
// run composed the split poses in another order and missed by 1.9e-12 on a grazing ray at 17 m; the composition was
// made the same, the bounds were not changed.)

import assert from 'node:assert/strict';
import { test } from 'node:test';
import { compoundShape, type CompoundChild } from '../src/avbd3d/ref/compound.ts';
import { QuerySnapshot, type QueryShape } from '../src/lib/query-snapshot.ts';
import type { Body } from '../src/lib/world.ts';
import { qmul, turn } from './helpers/compounds.ts';
import { randomRotation, randomUnit, rng } from './helpers/query-worlds.ts';

type V3 = [number, number, number];
const SEEDS = [3, 17, 29, 43];
const DISTANCE = 1e-12;
const VECTOR = 1e-9;
const dist = (a: ArrayLike<number>, b: ArrayLike<number>) => Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);

interface Worlds {
  compound: QuerySnapshot;
  split: QuerySnapshot;
  /** Split body id → [compound body id, part] (part -1 for a body that is not a compound). */
  owner: Map<number, [number, number]>;
  /** Every compound part's world centre. */
  partCentres: V3[];
  bodies: number;
}

function randomChild(r: () => number): CompoundChild {
  const kind = r();
  const position: V3 = [(r() * 2 - 1) * 0.9, (r() * 2 - 1) * 0.9, (r() * 2 - 1) * 0.9];
  const rotation = randomRotation(r);
  if (kind < 0.4) return { shape: 'box', position, rotation, size: [0.2 + r(), 0.2 + r(), 0.2 + r()], friction: 0.5 };
  if (kind < 0.7) {
    const d = 0.2 + r();
    return { shape: 'sphere', position, rotation, size: [d, d, d], friction: 0.5 };
  }
  const radius = 0.1 + r() * 0.4;
  const half = r() < 0.2 ? 0 : 0.1 + r() * 0.8;
  return { shape: 'capsule', position, rotation, size: [2 * radius, 2 * (half + radius), 2 * radius], friction: 0.5 };
}

/** 24 compounds of 1 to 5 parts and 12 boxes and spheres, interleaved, in a cube of half width 4. */
function worlds(seed: number): Worlds {
  const r = rng(seed);
  const source = { stepCount: 50 };
  const handles: Body[] = [];
  const pose: number[] = [];
  const splitHandles: Body[] = [];
  const splitPose: number[] = [];
  const owner = new Map<number, [number, number]>();
  const partCentres: V3[] = [];
  let nextSplit = 1000;
  for (let k = 0; k < 36; k++) {
    const id = k + 1;
    const group = 1 << Math.floor(r() * 3);
    const position: V3 = [(r() * 2 - 1) * 4, (r() * 2 - 1) * 4, (r() * 2 - 1) * 4];
    const rotation = randomRotation(r);
    if (k % 3 === 2) {
      const d = 0.3 + r() * 1.5;
      const box = r() < 0.5;
      const size: V3 = box ? [0.3 + r() * 1.5, 0.3 + r() * 1.5, 0.3 + r() * 1.5] : [d, d, d];
      const h = { id, shape: box ? 'box' : 'sphere', size, hull: null, group, alive: true, world: source, compound: null } as unknown as Body;
      handles.push(h);
      pose.push(...position, ...rotation);
      splitHandles.push(h);
      splitPose.push(...position, ...rotation);
      owner.set(id, [id, -1]);
      continue;
    }
    const children = Array.from({ length: 1 + Math.floor(r() * 5) }, () => randomChild(r));
    const shape = compoundShape(children);
    const h = { id, shape: 'compound', size: [...shape.size], hull: null, group, alive: true, world: source, compound: { shape, mass: 1, moments: [1, 1, 1] } } as unknown as Body;
    handles.push(h);
    pose.push(...position, ...rotation);
    // Composed as the snapshot composes them (the body's turn normalised first), so the poses are the same numbers
    const l = Math.hypot(...rotation);
    const unit = rotation.map((v) => v / l);
    shape.children.forEach((c, part) => {
      const sid = nextSplit++;
      const at = turn(unit, [...c.position]);
      splitHandles.push({ id: sid, shape: c.shape, size: [...c.size], hull: null, group, alive: true, world: source, compound: null } as unknown as Body);
      splitPose.push(position[0] + at[0], position[1] + at[1], position[2] + at[2], ...qmul(unit, [...c.rotation]));
      partCentres.push([position[0] + at[0], position[1] + at[1], position[2] + at[2]]);
      owner.set(sid, [id, part]);
    });
  }
  return {
    compound: QuerySnapshot.create({ source, step: 50, handles, pose, hullsCollide: true }),
    split: QuerySnapshot.create({ source, step: 50, handles: splitHandles, pose: splitPose, hullsCollide: true }),
    owner,
    partCentres,
    bodies: handles.length,
  };
}

function randomShape(r: () => number): QueryShape {
  const kind = r();
  if (kind < 0.35) return { type: 'sphere', radius: 0.1 + r() * 1.2 };
  if (kind < 0.7) return { type: 'box', size: [0.2 + r() * 2, 0.2 + r() * 2, 0.2 + r() * 2] };
  return { type: 'capsule', radius: 0.1 + r() * 0.7, height: r() * 2 };
}

/** A compound's part as the split world names it: [compound id, part], part undefined for other bodies. */
function expected(w: Worlds, splitId: number): [number, number | undefined] {
  const [id, part] = w.owner.get(splitId)!;
  return [id, part >= 0 ? part : undefined];
}

test('a snapshot of compounds answers as one of their parts as separate bodies', () => {
  const counts = { rays: 0, hits: 0, compoundHits: 0, lists: 0, folded: 0, overlaps: 0, sweeps: 0, closest: 0, inside: 0 };
  for (const seed of SEEDS) {
    const w = worlds(seed);
    assert.equal(w.compound.bodyCount, w.bodies, 'bodyCount counts a compound once');
    const r = rng(seed * 31);
    for (let k = 0; k < 300; k++) {
      // Rays: half aimed at a compound's part
      const origin: V3 = [(r() * 2 - 1) * 9, (r() * 2 - 1) * 9, (r() * 2 - 1) * 9];
      const aimAt = k % 2 ? w.partCentres[Math.floor(r() * w.partCentres.length)] : null;
      let direction = randomUnit(r);
      if (aimAt) {
        // At its centre, nudged
        const p = aimAt;
        const to = [p[0] - origin[0] + (r() - 0.5) * 0.4, p[1] - origin[1] + (r() - 0.5) * 0.4, p[2] - origin[2] + (r() - 0.5) * 0.4];
        const l = Math.hypot(to[0], to[1], to[2]);
        direction = [to[0] / l, to[1] / l, to[2] / l];
      }
      const mask = k % 7 === 0 ? 2 : 0xffffffff;
      const ray = { origin, direction };
      const a = w.compound.raycast(ray, { collidesWith: mask });
      const b = w.split.raycast(ray, { collidesWith: mask });
      counts.rays++;
      assert.equal(a === null, b === null, `seed ${seed} ray ${k}: hit or miss`);
      if (a && b) {
        counts.hits++;
        const [id, part] = expected(w, b.bodyId);
        if (part !== undefined) counts.compoundHits++;
        assert.ok(Math.abs(a.distance - b.distance) <= DISTANCE, `seed ${seed} ray ${k}: ${a.distance} vs ${b.distance}`);
        assert.equal(a.bodyId, id);
        assert.equal(a.subshape, part);
        assert.ok(dist(a.normal, b.normal) <= VECTOR && dist(a.point, b.point) <= VECTOR);
      }

      // raycastAll: the split list with each compound kept at its nearest part
      const all = w.compound.raycastAll(ray, { collidesWith: mask });
      const splitAll = w.split.raycastAll(ray, { collidesWith: mask });
      const seen = new Set<number>();
      const want = splitAll.hits.filter((h) => {
        const [id] = expected(w, h.bodyId);
        if (seen.has(id)) return false;
        seen.add(id);
        return true;
      });
      if (want.length < splitAll.hits.length) counts.folded++;
      counts.lists++;
      assert.equal(all.complete, true);
      assert.deepEqual(all.hits.map((h) => [h.bodyId, h.subshape]), want.map((h) => expected(w, h.bodyId)), `seed ${seed} ray ${k}: raycastAll`);
      all.hits.forEach((h, n) => assert.ok(Math.abs(h.distance - want[n].distance) <= DISTANCE));
      // Capacity counts compounds: two kept of the deduplicated list, complete only when it had two or fewer
      if (want.length) {
        const two = w.compound.raycastAll(ray, { collidesWith: mask, maxResults: 2 });
        assert.deepEqual(two.hits.map((h) => h.bodyId), want.slice(0, 2).map((h) => expected(w, h.bodyId)[0]));
        assert.equal(two.complete, want.length <= 2);
      }

      // Overlaps: the compounds any of whose parts the shape touches, each once, `subshape` one of those parts
      const shape = randomShape(r);
      const pose = { position: [(r() * 2 - 1) * 4.5, (r() * 2 - 1) * 4.5, (r() * 2 - 1) * 4.5], rotation: randomRotation(r) };
      const over = w.compound.overlap(shape, pose, { collidesWith: mask });
      const splitOver = w.split.overlap(shape, pose, { collidesWith: mask });
      const touched = new Map<number, Set<number | undefined>>();
      for (const h of splitOver.hits) {
        const [id, part] = expected(w, h.bodyId);
        if (!touched.has(id)) touched.set(id, new Set());
        touched.get(id)!.add(part);
      }
      counts.overlaps += over.hits.length;
      assert.deepEqual(over.hits.map((h) => h.bodyId).sort((x, y) => x - y), [...touched.keys()].sort((x, y) => x - y), `seed ${seed} overlap ${k}`);
      for (const h of over.hits) assert.ok(touched.get(h.bodyId)!.has(h.subshape), `seed ${seed} overlap ${k}: subshape ${h.subshape} touches`);
      assert.equal(new Set(over.hits.map((h) => h.bodyId)).size, over.hits.length, 'a compound overlaps once');
      if (touched.size > 1) {
        const one = w.compound.overlap(shape, pose, { collidesWith: mask, maxResults: 1 });
        assert.equal(one.hits.length, 1);
        assert.equal(one.complete, false);
      }
      if (touched.size === 1) assert.equal(w.compound.overlap(shape, pose, { collidesWith: mask, maxResults: 1 }).complete, true);

      // Sweeps
      if (shape.type !== 'box') {
        const dir = randomUnit(r);
        const s = w.compound.sweep(shape, pose, dir, 6, { collidesWith: mask });
        const t = w.split.sweep(shape, pose, dir, 6, { collidesWith: mask });
        assert.equal(s === null, t === null, `seed ${seed} sweep ${k}`);
        if (s && t) {
          counts.sweeps++;
          const [id, part] = expected(w, t.bodyId);
          assert.ok(Math.abs(s.distance - t.distance) <= DISTANCE);
          assert.equal(s.bodyId, id);
          assert.equal(s.subshape, part);
          assert.equal(s.startedOverlapping, t.startedOverlapping);
          assert.ok(dist(s.point, t.point) <= VECTOR && dist(s.normal, t.normal) <= VECTOR);
        }
      }

      // Closest points
      const c = w.compound.closestPoint(pose.position, { collidesWith: mask, maxDistance: k % 3 ? undefined : 1.5 });
      const d = w.split.closestPoint(pose.position, { collidesWith: mask, maxDistance: k % 3 ? undefined : 1.5 });
      assert.equal(c === null, d === null);
      if (c && d) {
        counts.closest++;
        if (c.inside) counts.inside++;
        const [id, part] = expected(w, d.bodyId);
        assert.ok(Math.abs(c.distance - d.distance) <= DISTANCE);
        assert.equal(c.bodyId, id);
        assert.equal(c.subshape, part);
        assert.equal(c.inside, d.inside);
        assert.ok(dist(c.point, d.point) <= VECTOR && dist(c.normal, d.normal) <= VECTOR);
      }
    }
  }
  console.log(`compound snapshot: ${JSON.stringify(counts)}`);
  // The worlds exercise what they claim to
  assert.ok(counts.compoundHits > 400 && counts.folded > 50 && counts.overlaps > 300 && counts.sweeps > 300 && counts.inside > 20, JSON.stringify(counts));
});

test("ignore drops every part of a compound, and a ray through two parts lists the compound once at the nearer", () => {
  const source = { stepCount: 0 };
  // Two unit boxes on the x axis, 2 m apart, in one compound; a sphere beyond
  const shape = compoundShape([
    { shape: 'box', position: [-1, 0, 0], rotation: [0, 0, 0, 1], size: [1, 1, 1], friction: 0.5 },
    { shape: 'box', position: [1, 0, 0], rotation: [0, 0, 0, 1], size: [1, 1, 1], friction: 0.5 },
  ]);
  const compound = { id: 1, shape: 'compound', size: [...shape.size], hull: null, group: 1, alive: true, world: source, compound: { shape, mass: 1, moments: [1, 1, 1] } } as unknown as Body;
  const sphere = { id: 2, shape: 'sphere', size: [1, 1, 1], hull: null, group: 1, alive: true, world: source, compound: null } as unknown as Body;
  // The compound turned half a turn about z: part 0 now on +x
  const snap = QuerySnapshot.create({ source, step: 0, handles: [compound, sphere], pose: [0, 0, 0, 0, 0, 1, 0, 5, 0, 0, 0, 0, 0, 1], hullsCollide: true });
  const ray = { origin: [10, 0, 0], direction: [-1, 0, 0] };
  const all = snap.raycastAll(ray);
  assert.deepEqual(all.hits.map((h) => [h.bodyId, h.subshape, h.distance]), [[2, undefined, 4.5], [1, 0, 8.5]]);
  assert.equal(snap.raycast({ origin: [-10, 0, 0], direction: [1, 0, 0] })?.subshape, 1);
  assert.equal(snap.raycastAll(ray, { ignore: [compound] }).hits.length, 1);
  assert.equal(snap.overlap({ type: 'box', size: [6, 2, 2] }, { position: [0, 0, 0] }, { ignore: [compound] }).hits.length, 0);
  assert.deepEqual(snap.overlap({ type: 'box', size: [6, 2, 2] }, { position: [0, 0, 0] }).hits.map((h) => h.bodyId), [1]);
  assert.equal(snap.closestPoint([0, 0, 0], { ignore: [compound] })?.bodyId, 2);
  assert.equal(snap.closestPoint([0, 0, 0])?.distance, 0.5);
  assert.equal(snap.bodyCount, 2);
});
