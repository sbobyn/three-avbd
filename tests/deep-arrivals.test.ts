import test from 'node:test';
import assert from 'node:assert/strict';
import { B_POS, B_ROT, B_SIZE, BODY_FLOATS } from '../src/avbd3d/gpu/layout.ts';
import { boxSpecs, cornerMotion } from './helpers/deep-arrivals.ts';

test('deep arrivals separate falling, turning and continuing penetration', () => {
  function pose(y: number, angle = 0) {
    const b = new Float32Array(BODY_FLOATS);
    b[B_POS + 1] = y;
    b.set([0, 0, Math.sin(angle / 2), Math.cos(angle / 2)], B_ROT);
    b.set([2, 1, 1], B_SIZE);
    return b;
  }
  assert.deepEqual(cornerMotion(pose(.75), pose(.25), 0),
    { clearance: .25, depth: .25, descent: .5, supportChange: 0 });
  const turn = cornerMotion(pose(.75), pose(.75, Math.PI / 2), 0);
  assert.equal(turn.descent, 0);
  assert.ok(Math.abs(turn.supportChange - .5) < 1e-6);
  assert.equal(cornerMotion(pose(.25), pose(0), 0).clearance, -.25);
  assert.throws(() => cornerMotion(pose(1), pose(NaN), 0));
});

test('arrival variants keep the original fixture and change sizes and orientations only', () => {
  const original = boxSpecs();
  assert.equal(original.length, 2000);
  assert.deepEqual(original, boxSpecs(12345));
  const layout = (boxes: ReturnType<typeof boxSpecs>) => boxes.map(({ x, z, layer }) => [x, z, layer]);
  const other = boxSpecs(12350);
  assert.deepEqual(layout(original), layout(other));
  assert.notDeepEqual(original[0].rotation, other[0].rotation);
  assert.notDeepEqual(original[0].size, other[0].size);
});
