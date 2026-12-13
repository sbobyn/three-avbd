import { test } from 'node:test';
import assert from 'node:assert/strict';
import { quiffGroom, quiffCount, quiffVerts } from '../examples/hair-quiff.ts';
import { HEAD, R } from '../examples/hair-scene.ts';
import { createHairFollowers } from 'three-avbd/cook';

test('quiff keeps sections separated and lifted off the scalp', () => {
  const { rest, groups, pairs } = quiffGroom();
  assert.equal(new Set(groups.flat()).size, quiffCount);
  for (const [a,b] of pairs) assert.equal(Math.floor(a/24)%2,Math.floor(b/24)%2);
  const p = rest.positions;
  for (let i=0; i<p.length; i+=3) {
    const gap = Math.hypot(p[i],p[i+1]-HEAD[1],p[i+2])-R;
    if ((i/3)%quiffVerts) assert.ok(gap > .001, String(gap));
    else assert.ok(Math.abs(gap)<1e-6);
  }
  const cards = createHairFollowers(rest,groups,{followersPerPair: 4, seed: 21});
  assert.ok(cards.blend.length > 90000);
  cards.geometry.dispose();
});
