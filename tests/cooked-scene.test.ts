// StaticQueryScene adopting a cooked mesh (STE-3343 WC-7): `addCookedMesh` against `addMesh` of the same
// triangles. "Identical" here means: for every query kind and every query below, the two scenes return results
// that are deepStrictEqual, bit for bit (distances, points, normals, fractions, `startedOverlapping`, the
// `triangle` ids, the order of `hits` and `complete`; -0 and +0 differ), and where several triangles tie
// (a ray through a shared vertex or edge, equal distances) both pick the lower input triangle index, because
// every query already orders ties by (mesh id, triangle id). The `stats` counters (nodes visited, triangles
// tested) are the one thing that differs on purpose: the trees differ. Not claimed: a capsule sweep that
// ends `indeterminate` could differ with the tree (none occurred).
//
// How the two meshes are made the same: the input positions are multiples of 1/64 on a coarse range, so
// the cook's f32 vertices relative to its box centre (a multiple of 1/128) are exact and `local + centre`
// is the input vertex exactly; nothing is welded or dropped (`weld: 0`, no degenerate triangles), so the
// cook's `sourceTriangle` is the input index the scene's own build reports.

import assert from 'node:assert/strict';
import { test } from 'node:test';
import { StaticQueryScene, cookTriangleMesh, boxMesh, type CookedMesh, type MeshHandle } from '../src/lib/queries.ts';
import { gridMesh, roughSphere, type RawMesh } from './helpers/mesh-worlds.ts';
import { randomUnit, rng } from './helpers/query-worlds.ts';

type Vec3 = [number, number, number];
const snap64 = (v: number) => Math.round(v * 64) / 64;

/** A mesh whose coordinates are multiples of 1/64. */
function dyadic(raw: RawMesh): RawMesh {
  return { positions: raw.positions.map(snap64), indices: raw.indices };
}

const MESHES: Array<{ name: string; raw: RawMesh }> = [
  { name: 'terrain', raw: dyadic(gridMesh(24, 12, (x, z) => 0.9 * Math.sin(0.7 * x) * Math.cos(0.55 * z) + 0.5 * Math.sin(1.9 * x + 0.4 * z))) },
  { name: 'flat grid (ties everywhere)', raw: dyadic(gridMesh(16, 8)) },
  { name: 'rough sphere', raw: dyadic(roughSphere(4, 3)) },
  { name: 'box', raw: dyadic({ positions: boxMesh([4, 2, 3]).positions as Float64Array, indices: boxMesh([4, 2, 3]).indices as Uint32Array }) },
];
const PLACEMENTS = [
  { name: 'at rest' },
  { name: 'moved', position: [3.25, -7.5, 11], rotation: [0, 0, 0, 1] },
  { name: 'turned (not unit)', position: [-20.5, 4, 0.125], rotation: [0.3, -1.1, 0.7, 1.9] },
];

function pair(raw: RawMesh, placement: { position?: number[]; rotation?: number[] }, leafSize = 4): { own: StaticQueryScene; cooked: StaticQueryScene; cook: CookedMesh; ownHandle: MeshHandle; cookedHandle: MeshHandle } {
  const cook = cookTriangleMesh(raw, { weld: 0, leafSize });
  assert.equal(cook.report.degenerate + cook.report.duplicate, 0);
  assert.equal(cook.triangleCount, raw.indices.length / 3);
  const own = new StaticQueryScene();
  const cooked = new StaticQueryScene();
  const ownHandle = own.addMesh({ positions: raw.positions, indices: raw.indices, ...placement });
  const cookedHandle = cooked.addCookedMesh(cook, placement);
  return { own, cooked, cook, ownHandle, cookedHandle };
}

function around(r: () => number, raw: RawMesh, spread: number): Vec3 {
  const t = Math.floor((r() * raw.indices.length) / 3);
  const p = (k: number) => [raw.positions[3 * raw.indices[3 * t + k]], raw.positions[3 * raw.indices[3 * t + k] + 1], raw.positions[3 * raw.indices[3 * t + k] + 2]];
  const a = p(0), b = p(1), c = p(2);
  let u = r(), v = r();
  if (u + v > 1) { u = 1 - u; v = 1 - v; }
  return [0, 1, 2].map((k) => a[k] * (1 - u - v) + b[k] * u + c[k] * v + (r() * 2 - 1) * spread) as Vec3;
}

test('a scene that adopted a cooked mesh answers every query kind exactly as one that built the same triangles', () => {
  const counts = { raycast: 0, rayHits: 0, overlapSphere: 0, overlapCapsule: 0, sweepSphere: 0, sweepCapsule: 0, hits: 0 };
  for (const m of MESHES) {
    for (const placement of PLACEMENTS) {
      const { own, cooked, cook } = pair(m.raw, placement as never);
      assert.equal(cook.report.triangles, m.raw.indices.length / 3);
      const r = rng(m.name.length * 31 + (placement.name.length));
      // Placement is the scene's: the same transform of the same input points
      const place = (p: Vec3): Vec3 => p;
      void place;
      for (let k = 0; k < 150; k++) {
        const base = around(r, m.raw, 2);
        // Queries are in the world: move the base by the placement the way addMesh does, by asking both scenes the same thing at the placed spot
        const origin = placed(base, placement as never);
        const direction = k % 5 === 0 ? ([0, -1, 0] as Vec3) : randomUnit(r);
        const maxDistance = k % 3 === 0 ? 1 + r() * 6 : undefined;
        const ray1 = own.raycast(origin, direction, { maxDistance });
        const ray2 = cooked.raycast(origin, direction, { maxDistance });
        assert.deepStrictEqual(ray2, ray1, `${m.name} ${placement.name} ray ${k}`);
        counts.raycast++;
        if (ray1) counts.rayHits++;
        const radius = 0.1 + r() * 1.5;
        const sphere1 = own.overlapSphere(origin, radius, { maxResults: k % 4 === 0 ? 3 : undefined });
        assert.deepStrictEqual(cooked.overlapSphere(origin, radius, { maxResults: k % 4 === 0 ? 3 : undefined }), sphere1, `${m.name} ${placement.name} sphere overlap ${k}`);
        counts.overlapSphere++;
        const axis = randomUnit(r);
        const half = 0.2 + r() * 1.2;
        const capsule = { start: origin.map((v, i) => v - axis[i] * half), end: origin.map((v, i) => v + axis[i] * half), radius: 0.1 + r() * 0.8 };
        const cap1 = own.overlapCapsule(capsule, { maxResults: k % 4 === 1 ? 2 : undefined });
        assert.deepStrictEqual(cooked.overlapCapsule(capsule, { maxResults: k % 4 === 1 ? 2 : undefined }), cap1, `${m.name} ${placement.name} capsule overlap ${k}`);
        counts.overlapCapsule++;
        const translation = randomUnit(r).map((v) => v * (0.5 + r() * 5)) as Vec3;
        const sw1 = own.sweepSphere({ center: origin, radius, translation });
        assert.deepStrictEqual(cooked.sweepSphere({ center: origin, radius, translation }), sw1, `${m.name} ${placement.name} sphere sweep ${k}`);
        const cs1 = own.sweepCapsule({ ...capsule, translation });
        assert.deepStrictEqual(cooked.sweepCapsule({ ...capsule, translation }), cs1, `${m.name} ${placement.name} capsule sweep ${k}`);
        counts.sweepSphere++;
        counts.sweepCapsule++;
        counts.hits += sphere1.hits.length + cap1.hits.length + (sw1.status === 'hit' ? 1 : 0) + (cs1.status === 'hit' ? 1 : 0);
      }
    }
  }
  assert.ok(counts.rayHits > 150 && counts.hits > 600, JSON.stringify(counts));
  console.log(`# cooked scene vs own build, deepStrictEqual: ${JSON.stringify(counts)}`);
});

/** A point of the input frame, as the scene places it (position + rotate(unit rotation, p)). */
function placed(p: Vec3, placement: { position?: number[]; rotation?: number[] }): Vec3 {
  const q = placement.rotation ? [...placement.rotation] : [0, 0, 0, 1];
  const l = Math.hypot(...q);
  const [x, y, z, w] = q.map((v) => v / l);
  const t: Vec3 = [2 * (y * p[2] - z * p[1]), 2 * (z * p[0] - x * p[2]), 2 * (x * p[1] - y * p[0])];
  const pos = placement.position ?? [0, 0, 0];
  return [pos[0] + p[0] + w * t[0] + (y * t[2] - z * t[1]), pos[1] + p[1] + w * t[1] + (z * t[0] - x * t[2]), pos[2] + p[2] + w * t[2] + (x * t[1] - y * t[0])];
}

test('ties go to the lower input triangle in both: a ray through a vertex, an edge, a coplanar flat grid, maxResults cut-offs', () => {
  const raw = dyadic(gridMesh(8, 4));
  const { own, cooked } = pair(raw, {});
  let ties = 0;
  // Down through every vertex and edge midpoint of the grid: up to six triangles share the distance
  for (let i = -4; i <= 4; i += 0.5) {
    for (let j = -4; j <= 4; j += 0.5) {
      const a = own.raycast([i, 2, j], [0, -1, 0]);
      const b = cooked.raycast([i, 2, j], [0, -1, 0]);
      assert.deepStrictEqual(b, a, `ray at ${i}, ${j}`);
      if (a && Number.isInteger(i) && Number.isInteger(j)) ties++;
      const s1 = own.overlapSphere([i, 0.25, j], 0.5, { maxResults: 5 });
      assert.deepStrictEqual(cooked.overlapSphere([i, 0.25, j], 0.5, { maxResults: 5 }), s1);
      const sw1 = own.sweepSphere({ center: [i, 2, j], radius: 0.25, translation: [0, -3, 0] });
      assert.deepStrictEqual(cooked.sweepSphere({ center: [i, 2, j], radius: 0.25, translation: [0, -3, 0] }), sw1);
      const cs1 = own.sweepCapsule({ start: [i, 2, j], end: [i + 0.5, 2, j], radius: 0.25, translation: [0, -3, 0] });
      assert.deepStrictEqual(cooked.sweepCapsule({ start: [i, 2, j], end: [i + 0.5, 2, j], radius: 0.25, translation: [0, -3, 0] }), cs1);
    }
  }
  assert.ok(ties > 50);
  // The tie rule itself: through the vertex at (1, 0, 1) the lowest of the triangles that share it
  const hit = cooked.raycast([1, 2, 1], [0, -1, 0])!;
  const sharing = [...Array(raw.indices.length / 3).keys()].filter((t) => [0, 1, 2].some((k) => raw.positions[3 * raw.indices[3 * t + k]] === 1 && raw.positions[3 * raw.indices[3 * t + k] + 2] === 1));
  assert.ok(sharing.length >= 3);
  assert.equal(hit.triangle, Math.min(...sharing));
});

test('the leaf size of the cook does not change an answer; many scenes and meshes can adopt one cook', () => {
  const raw = MESHES[0].raw;
  const place = { position: [1, 2, 3], rotation: [0.1, 0.2, 0.3, 0.9] };
  const results: unknown[][] = [];
  for (const leafSize of [1, 4, 32]) {
    const { cooked } = pair(raw, place, leafSize);
    const r = rng(5);
    const out: unknown[] = [];
    for (let k = 0; k < 100; k++) {
      const o = placed(around(r, raw, 2), place);
      out.push(cooked.raycast(o, randomUnit(r)), cooked.overlapSphere(o, 0.8), cooked.sweepSphere({ center: o, radius: 0.5, translation: randomUnit(r).map((v) => v * 4) as Vec3 }));
    }
    results.push(out);
  }
  assert.deepStrictEqual(results[1], results[0]);
  assert.deepStrictEqual(results[2], results[0]);
  const cook = cookTriangleMesh(raw, { weld: 0 });
  const scene = new StaticQueryScene();
  const a = scene.addCookedMesh(cook, { group: 1 });
  const b = scene.addCookedMesh(cook, { position: [0, 10, 0], group: 2 });
  const above = scene.raycast([0.3, 20, 0.2], [0, -1, 0]);
  assert.equal(above!.meshId, b.id);
  assert.equal(scene.raycast([0.3, 20, 0.2], [0, -1, 0], { collidesWith: 1 })!.meshId, a.id);
  assert.equal(scene.raycast([0.3, 20, 0.2], [0, -1, 0], { ignore: [b] })!.meshId, a.id);
  assert.equal(scene.remove(b), true);
  assert.equal(scene.raycast([0.3, 20, 0.2], [0, -1, 0])!.meshId, a.id);
  // Nothing of the cook was changed or kept by index
  assert.equal(cook.report.triangles, raw.indices.length / 3);
});

test('addCookedMesh validates like addMesh: rotation, masks, destroyed scene, and what it takes', () => {
  const cook = cookTriangleMesh(MESHES[1].raw, { weld: 0 });
  const s = new StaticQueryScene();
  assert.throws(() => s.addCookedMesh(cook, { rotation: [0, 0, 0, 0] }), /rotation/);
  assert.throws(() => s.addCookedMesh(cook, { rotation: [0, 0, 0] }), /rotation/);
  assert.throws(() => s.addCookedMesh(cook, { group: -1 }), /group/);
  assert.throws(() => s.addCookedMesh(cook, { position: [0, NaN, 0] }), /position/);
  assert.throws(() => s.addCookedMesh(cook, { position: [Infinity, 0, 0] }), /position/);
  assert.throws(() => s.addCookedMesh({} as never), /result of cookTriangleMesh/);
  assert.throws(() => s.addCookedMesh(cook, { side: 'front' } as never), /side is unsupported/);
  assert.equal(s.revision, 0, 'a refused mesh changes nothing');
  const h = s.addCookedMesh(cook);
  assert.equal(s.revision, 1);
  assert.equal(h.discardedTriangles, 0);
  s.destroy();
  assert.throws(() => s.addCookedMesh(cook), /destroyed/);
  // A cook that dropped triangles reports them
  const raw = { positions: Float64Array.from([0, 0, 0, 1, 0, 0, 0, 1, 0, 2, 2, 2, 2, 2, 2, 2, 2, 2]), indices: Uint32Array.from([0, 1, 2, 3, 4, 5]) };
  const dropped = new StaticQueryScene().addCookedMesh(cookTriangleMesh(raw));
  assert.equal(dropped.discardedTriangles, 1);
});
