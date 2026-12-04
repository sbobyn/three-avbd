// Compound contact keys (STE-3343 WC-10, ../src/avbd3d/gpu/compound-keys.ts; design §3 "Contact keys per child"):
// the repacking table is one-to-one over every feature the box, sphere and capsule narrowphases make, for every child
// pair, keeps to its bits, and leaves the sensor and stick bits clear.

import assert from 'node:assert/strict';
import { test } from 'node:test';
import {
  boxFamilyKeys, COMPOUND_CHILD_A_SHIFT, COMPOUND_CHILD_B_SHIFT, COMPOUND_CHILD_MASK, COMPOUND_FEATURE_MASK, compoundKey, repackFeature,
} from '../src/avbd3d/gpu/compound-keys.ts';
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
