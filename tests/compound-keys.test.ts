// Compound contact keys (STE-3343 WC-10, ../src/avbd3d/gpu/compound-keys.ts; design §3 "Contact keys per child"):
// the repacking table is one-to-one over every feature the box, sphere and capsule narrowphases make, for every child
// pair, keeps to its bits, and leaves the sensor and stick bits clear; a child's mesh and heightfield keys (WC-10 slice 3)
// are the raw key below 2^17 triangles with the child added, flagged folded above, distinct per child, and keep to
// their bits; a hull part pair's keys (2026-12-04) are one-to-one but for clipped points from 16 on, which are hashed and
// flagged folded, and keep to their bits.

import assert from 'node:assert/strict';
import { test } from 'node:test';
import {
  boxFamilyKeys, CAPSULE_HULL_POINT, capsuleHullKeys, COMPOUND_CHILD_A_SHIFT, COMPOUND_CHILD_B_SHIFT, COMPOUND_CHILD_MASK, COMPOUND_FEATURE_MASK, COMPOUND_MESH_CHILD_MASK,
  COMPOUND_HULL_VERTEX_BIT, COMPOUND_MESH_FOLDED_BIT, COMPOUND_MESH_TRIANGLE_BITS, compoundHullKey, compoundHullVertexKeysWGSL, HULL_VERTEX_INDEX, hullVertexKeys, compoundKey, compoundMeshKey, foldTriangle, HULL_EXACT_CLIP,
  HULL_MAX_EDGES, HULL_MAX_FACES, hullFamilyKeys, repackFeature, repackHullFeature,
} from '../src/avbd3d/gpu/compound-keys.ts';
import { GEOMETRY_KEY_SHIFT } from '../src/avbd3d/gpu/wgsl-geometry.ts';
import { SDF_ROLLING_BIT, STICK_BIT } from '../src/avbd3d/gpu/layout.ts';
import { STANDARD_SENSOR_BIT } from '../src/avbd3d/gpu/sensor-preparation.ts';
import { MAX_COMPOUND_CHILDREN } from '../src/avbd3d/ref/compound.ts';
import { convexHull, MAX_HULL_VERTICES } from '../src/avbd3d/hull.ts';
import { SPHERE_FEATURE } from '../src/avbd3d/gpu/layout.ts';

test('the feature table is one-to-one and fits 9 of its 18 bits', () => {
  const raw = boxFamilyKeys();
  assert.equal(new Set(raw).size, raw.length, 'the narrowphases\' keys are distinct');
  // 2 kinds x 3 x 3 x 8 faces, 9 edges, the sphere feature, 12 + 6 + 1 + 3 capsule features
  assert.equal(raw.length, 144 + 9 + 1 + 22);
  const packed = raw.map(repackFeature);
  assert.equal(new Set(packed).size, raw.length);
  for (const p of packed) assert.ok(p >= 0 && p < 512 && (p & ~COMPOUND_FEATURE_MASK) === 0, `feature ${p}`);
});

test('keys are unique per child pair, carry both children, and keep the stick and sensor bits clear', () => {
  const raw = boxFamilyKeys();
  const seen = new Set<number>();
  for (let a = 0; a < MAX_COMPOUND_CHILDREN; a++) {
    for (let b = 0; b < MAX_COMPOUND_CHILDREN; b++) {
      for (const k of raw) {
        for (const rolling of [false, true]) {
          const key = compoundKey(k, a, b, rolling);
          assert.ok(!seen.has(key), `child ${a}, ${b}, feature ${k.toString(16)}: a repeated key`);
          seen.add(key);
          assert.equal((key & COMPOUND_CHILD_MASK) >>> COMPOUND_CHILD_B_SHIFT, (a << (COMPOUND_CHILD_A_SHIFT - COMPOUND_CHILD_B_SHIFT)) | b);
          assert.equal((key & SDF_ROLLING_BIT) !== 0, rolling);
          assert.equal(key & (STICK_BIT | STANDARD_SENSOR_BIT), 0);
          // Nothing but the children, the feature and the rolling bit
          assert.equal(key & ~(COMPOUND_CHILD_MASK | COMPOUND_FEATURE_MASK | SDF_ROLLING_BIT), 0);
        }
      }
    }
  }
  assert.equal(seen.size, 256 * raw.length * 2);
});

test('a capsule against a hull (STE-4440): keys distinct among themselves and from every other hull feature, within their bits', () => {
  const raw = capsuleHullKeys();
  // Two ends for each of 60 faces and 90 edges, and the one point
  assert.equal(raw.length, 2 * HULL_MAX_FACES + 2 * HULL_MAX_EDGES + 1);
  assert.equal(new Set(raw).size, raw.length);
  assert.ok(raw.every((k) => (k & 0x1ff) <= CAPSULE_HULL_POINT));
  const packed = raw.map(repackHullFeature), others = new Set(hullFamilyKeys().filter((k) => k !== SPHERE_FEATURE && !raw.includes(k)).map(repackHullFeature));
  assert.equal(new Set(packed).size, raw.length, 'repacked one-to-one');
  for (const p of packed) assert.ok((p & ~COMPOUND_FEATURE_MASK) === 0 && !others.has(p), `feature ${p.toString(16)}`);
});

test('mesh keys: the raw key with the child, below 2^17 triangles; folded and flagged above; distinct per child; within their bits', () => {
  // Triangles up to the mesh limit (21 bits), features 0-31, rolling or not
  const triangles = [0, 1, 2, 1000, 2 ** 17 - 1, 2 ** 17, 2 ** 17 + 5, 2 ** 21 - 1];
  for (const t of triangles) {
    const folded = foldTriangle(t);
    assert.ok(folded >= 0 && folded < 2 ** COMPOUND_MESH_TRIANGLE_BITS, `triangle ${t}`);
    if (t < 2 ** 17) assert.equal(folded, t, 'the identity below 2^17');
    for (let feature = 0; feature < 32; feature += 7) {
      for (const rolling of [0, SDF_ROLLING_BIT]) {
        const raw = ((t << GEOMETRY_KEY_SHIFT) | feature | rolling) >>> 0;
        const keys = new Set<number>();
        for (let child = 0; child < MAX_COMPOUND_CHILDREN; child++) {
          const key = compoundMeshKey(raw, child);
          keys.add(key);
          assert.equal((key & COMPOUND_MESH_CHILD_MASK) >>> COMPOUND_CHILD_A_SHIFT, child);
          assert.equal(key & 31, feature);
          assert.equal(key & SDF_ROLLING_BIT, rolling);
          assert.equal((key >>> GEOMETRY_KEY_SHIFT) & (2 ** COMPOUND_MESH_TRIANGLE_BITS - 1), folded);
          assert.equal(key & (STICK_BIT | STANDARD_SENSOR_BIT), 0);
          assert.equal((key & COMPOUND_MESH_FOLDED_BIT) !== 0, t >= 2 ** 17, 'the folded flag');
          assert.equal(key & ~(COMPOUND_MESH_CHILD_MASK | ((2 ** COMPOUND_MESH_TRIANGLE_BITS - 1) << GEOMETRY_KEY_SHIFT) | 31 | COMPOUND_MESH_FOLDED_BIT | SDF_ROLLING_BIT), 0);
          if (t < 2 ** 17 && child === 0) assert.equal(key, raw, 'child 0 below 2^17: the body\'s own key');
        }
        assert.equal(keys.size, MAX_COMPOUND_CHILDREN);
      }
    }
  }
  // Below 2^17 the triangle survives: distinct triangles, distinct keys
  const seen = new Set<number>();
  for (let t = 0; t < 2 ** 17; t += 97) seen.add(compoundMeshKey(t << GEOMETRY_KEY_SHIFT, 3));
  assert.equal(seen.size, Math.ceil(2 ** 17 / 97));
  // Only folded ids repeat: 2^17 + 4 and 2^18 + 7 fold to 5 (as tests-gpu/compound-mesh.gpu.test.ts constructs), 5 does not
  assert.equal(compoundMeshKey((2 ** 17 + 4) << GEOMETRY_KEY_SHIFT, 0), compoundMeshKey((2 ** 18 + 7) << GEOMETRY_KEY_SHIFT, 0));
  assert.notEqual(compoundMeshKey(5 << GEOMETRY_KEY_SHIFT, 0), compoundMeshKey((2 ** 17 + 4) << GEOMETRY_KEY_SHIFT, 0));
});

test('hull keys: one-to-one but for clipped points from 16 on, which are hashed and flagged folded; within their bits', () => {
  // A hull of MAX_HULL_VERTICES points on a sphere has the most faces and edges any can (triangulated): 6 and 7 bits hold them
  const points: number[] = [];
  for (let k = 0; k < MAX_HULL_VERTICES; k++) {
    const y = 1 - (2 * k + 1) / MAX_HULL_VERTICES;
    const t = k * Math.PI * (3 - Math.sqrt(5));
    points.push(Math.cos(t) * Math.sqrt(1 - y * y), y, Math.sin(t) * Math.sqrt(1 - y * y));
  }
  const hull = convexHull(points)!;
  assert.ok(hull.faces.length <= HULL_MAX_FACES && hull.edges.length <= HULL_MAX_EDGES && HULL_MAX_FACES <= 64 && HULL_MAX_EDGES <= 128);
  const raw = hullFamilyKeys();
  assert.equal(new Set(raw).size, raw.length, 'the narrowphase\'s keys are distinct');
  const exact = new Map<number, number>();
  const folded = new Set<number>();
  for (const k of raw) {
    const f = repackHullFeature(k);
    const clip = k & 0xff;
    const isFolded = (k >>> 24) !== 2 && k !== SPHERE_FEATURE && clip >= HULL_EXACT_CLIP;
    assert.equal((f & COMPOUND_MESH_FOLDED_BIT) !== 0, isFolded, `key ${k.toString(16)}: the folded flag`);
    assert.equal(f & ~(COMPOUND_FEATURE_MASK | COMPOUND_MESH_FOLDED_BIT), 0, `key ${k.toString(16)}: within 18 bits and the flag`);
    if (isFolded) { folded.add(f); continue; }
    assert.ok(!exact.has(f), `key ${k.toString(16)} repeats ${exact.get(f)?.toString(16)}`);
    exact.set(f, k);
  }
  // A folded key never equals an exact one (the flag)
  for (const f of folded) assert.ok(!exact.has(f));
  // Hashed clip indices repeat only among themselves: 18 and 33 both hash to 3 (tests-gpu/compound-hulls.gpu.test.ts)
  const face = (p: number) => (1 << 24) | (4 << 16) | (9 << 8) | p;
  assert.equal(repackHullFeature(face(18)), repackHullFeature(face(33)));
  assert.notEqual(repackHullFeature(face(3)), repackHullFeature(face(18)));
  // Children and the rolling bit as compoundKey's, the stick and sensor bits clear
  for (const [a, b] of [[0, 0], [15, 0], [0, 15], [7, 9]]) {
    for (const k of [face(2), face(40), (2 << 24) | (89 << 8) | 17, SPHERE_FEATURE]) {
      const rolling = k === SPHERE_FEATURE;
      const key = compoundHullKey(k, a, b, rolling);
      assert.equal(key, (compoundKey(0, a, b, rolling) & ~COMPOUND_FEATURE_MASK | repackHullFeature(k)) >>> 0);
      assert.equal(key & (STICK_BIT | STANDARD_SENSOR_BIT), 0);
    }
  }
});

test('hull vertex contacts (2026-12-04): a hull part pair\'s vertex contacts keep their feature exactly, under bit 27, never meeting another key', () => {
  // The variant's index is HULL_VERTEX_INDEX + a vertex, above every clipped point's (MAX_CLIP 64) and within 5 bits
  assert.ok(HULL_VERTEX_INDEX >= 64 && MAX_HULL_VERTICES <= 32 && HULL_VERTEX_INDEX + MAX_HULL_VERTICES <= 255);
  const raw = hullVertexKeys();
  const exact = new Set<number>();
  for (const k of raw) {
    const f = repackHullFeature(k);
    assert.equal(f & ~(COMPOUND_FEATURE_MASK | COMPOUND_HULL_VERTEX_BIT), 0, `key ${k.toString(16)}: 18 bits and the flag`);
    assert.ok((f & COMPOUND_HULL_VERTEX_BIT) !== 0);
    assert.ok(!exact.has(f), `key ${k.toString(16)} repeats`);
    exact.add(f);
  }
  assert.equal(exact.size, raw.length);
  // Never another hull, box-family or mesh feature (none sets bit 27), and the stick, sensor and folded bits clear
  for (const k of hullFamilyKeys()) assert.equal(repackHullFeature(k) & COMPOUND_HULL_VERTEX_BIT, 0);
  for (const k of boxFamilyKeys()) assert.equal(compoundKey(k, 15, 15, true) & COMPOUND_HULL_VERTEX_BIT, 0);
  assert.equal(compoundMeshKey(0xffffffff, 15) & COMPOUND_HULL_VERTEX_BIT, 0);
  for (const k of [raw[0], raw.at(-1)!]) assert.equal(compoundHullKey(k, 15, 15, true) & (STICK_BIT | STANDARD_SENSOR_BIT | COMPOUND_MESH_FOLDED_BIT), 0);
  // The WGSL rewrite keys them as repackHullFeature does: its one new line, checked against the CPU for a sample
  const text = compoundHullVertexKeysWGSL(`  let p = raw & 0xffu;\n  let exact = p < ${HULL_EXACT_CLIP}u;\n`);
  const line = text.split('\n').find((l) => l.includes('if (p >= '))!;
  assert.equal(line.trim(), `if (p >= ${HULL_VERTEX_INDEX}u) { return ${COMPOUND_HULL_VERTEX_BIT}u | (kind << 17u) | (((raw >> 16u) & 0x3fu) << 11u) | (((raw >> 8u) & 0x3fu) << 5u) | (p - ${HULL_VERTEX_INDEX}u); }`);
  const kind = 1, ref = 59, inc = 37, v = 31;
  assert.equal(repackHullFeature((kind << 24) | (ref << 16) | (inc << 8) | (HULL_VERTEX_INDEX + v)), (COMPOUND_HULL_VERTEX_BIT | (kind << 17) | (ref << 11) | (inc << 5) | v) >>> 0);
  assert.throws(() => compoundHullVertexKeysWGSL('fn repackHullFeature() {}'), /no longer holds repackHullFeature's clipped point \(0 found, 1 expected\)/);
});
