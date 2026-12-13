import { test } from 'node:test';
import assert from 'node:assert/strict';
import { layeredCuts, selectedCut } from '../examples/hair-layered.ts';
import { layeredGroom, guideCount, guideVerts } from '../examples/hair-quiff.ts';
import { HEAD, R } from '../examples/hair-scene.ts';
import { createHairFollowers } from 'three-avbd/cook';

test('quiff keeps sections separated and lifted off the scalp', () => {
  const { rest, groups, pairs } = layeredGroom();
  assert.equal(new Set(groups.flat()).size, guideCount);
  for (const [a,b] of pairs) assert.equal(Math.floor(a/24)%2,Math.floor(b/24)%2);
  const p = rest.positions;
  for (let i=0; i<p.length; i+=3) {
    const gap = Math.hypot(p[i],p[i+1]-HEAD[1],p[i+2])-R;
    if ((i/3)%guideVerts) assert.ok(gap > .001, String(gap));
    else assert.ok(Math.abs(gap)<1e-6);
  }
  const cards = createHairFollowers(rest,groups,{followersPerPair: 4, seed: 21});
  assert.ok(cards.blend.length > 90000);
  cards.geometry.dispose();
});

test('quiff covers the crown and keeps the part narrow without connecting its banks', () => {
  const { rest, groups } = layeredGroom();
  const p = rest.positions;
  for (let row = 0; row < groups.length; row += 2) {
    const left = groups[row], right = groups[row+1];
    const a = left[left.length-1]*3*guideVerts, b = right[0]*3*guideVerts;
    assert.ok(Math.hypot(p[a]-p[b], p[a+1]-p[b+1], p[a+2]-p[b+2]) < .003);
  }
  for (const i of [...groups[0], ...groups[1]]) {
    const k = i*3*guideVerts;
    assert.ok(Math.hypot(p[k], p[k+2]) < .006);
  }
});

test('layered styles round trip by URL and retain the fixed guide budget', () => {
  assert.equal(selectedCut('?style=waves'), undefined);
  assert.equal(selectedCut('?groom=unknown'), undefined);
  for (const cut of layeredCuts) {
    assert.equal(selectedCut('?wind=32&groom='+cut.id), cut);
    const { rest, groups } = layeredGroom(cut);
    assert.equal(rest.positions.length, 3*guideCount*guideVerts);
    assert.ok(rest.positions.every(Number.isFinite));
    assert.equal(new Set(groups.flat()).size, guideCount);
  }
});
