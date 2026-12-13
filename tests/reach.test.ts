import assert from 'node:assert/strict';
import { test } from 'node:test';
import { pivotY, solveReach } from '../examples/reach-scene.ts';

test('arm targets round trip at the inner and outer workspace boundaries', () => {
  for (let degrees = -80; degrees <= 80; degrees++) {
    const angle = degrees * Math.PI / 180;
    for (const radius of [.1, .25, .5, .64]) {
      const x = radius*Math.cos(angle), y = pivotY + radius*Math.sin(angle);
      const { shoulder: a, elbow: b } = solveReach(x,y);
      const dx = .32*(Math.cos(a)+Math.cos(a+b)) - x;
      const dy = pivotY + .32*(Math.sin(a)+Math.sin(a+b)) - y;
      assert.ok(Math.hypot(dx,dy) < 1e-12);
    }
  }
  for (const [x,y] of [[0,0],[.099,pivotY],[.641,pivotY],[NaN,0],[1,Infinity]]) {
    assert.throws(() => solveReach(x,y), RangeError);
  }
});
