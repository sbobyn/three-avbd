// Compound contact keys (STE-3343 WC-10, ../src/avbd3d/gpu/compound-keys.ts; design §3 "Contact keys per child"):
// the repacking table is one-to-one over every feature the box, sphere and capsule narrowphases make, for every child
// pair, keeps to its bits, and leaves the sensor and stick bits clear; a child's mesh and heightfield keys (WC-10 slice 3)
// are the raw key below 2^17 triangles with the child added, flagged folded above, distinct per child, and keep to
// their bits.

import assert from 'node:assert/strict';
import { test } from 'node:test';
import {
  boxFamilyKeys, COMPOUND_CHILD_A_SHIFT, COMPOUND_CHILD_B_SHIFT, COMPOUND_CHILD_MASK, COMPOUND_FEATURE_MASK, COMPOUND_MESH_CHILD_MASK,
  COMPOUND_MESH_FOLDED_BIT, COMPOUND_MESH_TRIANGLE_BITS, compoundKey, compoundMeshKey, foldTriangle, repackFeature,
} from '../src/avbd3d/gpu/compound-keys.ts';
import { GEOMETRY_KEY_SHIFT } from '../src/avbd3d/gpu/wgsl-geometry.ts';
import { SDF_ROLLING_BIT, STICK_BIT } from '../src/avbd3d/gpu/layout.ts';
import { STANDARD_SENSOR_BIT } from '../src/avbd3d/gpu/sensor-preparation.ts';
import { MAX_COMPOUND_CHILDREN } from '../src/avbd3d/ref/compound.ts';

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
