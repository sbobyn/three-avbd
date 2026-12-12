import test from 'node:test';
import assert from 'node:assert/strict';
import { B_POS, B_ROT, B_SIZE, BODY_FLOATS } from '../src/avbd3d/gpu/layout.ts';
import { cornerMotion } from './helpers/deep-arrivals.ts';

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
