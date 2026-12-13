import { test } from 'node:test';
import assert from 'node:assert/strict';
import { cookHairGuides, hairStrands, createHairCards } from 'three-avbd/cook';

test('uneven authored guides cook to equal arc samples, independent poses and segment masses', () => {
  const asset = cookHairGuides([[0,0,0, 0,.125,0, 0,.5,0, .5,.5,0]], { verts: 5, linearDensity: .125 });
  assert.deepEqual(asset.positions, [0,0,0, 0,.25,0, 0,.5,0, .25,.5,0, .5,.5,0]);
  const a = hairStrands(JSON.parse(JSON.stringify(asset)), { position: [1,2,3], rotation: [0,0,2,0] });
  assert.deepEqual([...a.positions.slice(-3)], [.5,1.5,3]);
  assert.deepEqual([...a.masses], [0,.03125,.03125,.03125,.03125]);
  a.positions.fill(0);
  assert.deepEqual([...hairStrands(asset).positions], asset.positions);
});

test('invalid and collapsed guides fail before solver creation', () => {
  for (const curve of [[], [0,0,0], [0,0,0,0,0,0], [0,0,0,NaN,1,2], [0,0,0,1,0,0,0,0,0]])
    assert.throws(() => cookHairGuides([curve], { verts: 2 }));
  const g = cookHairGuides([[0,0,0, .001,0,0]], { verts: 2 });
  for (const patch of [{ verts: 65 }, { format: 'unknown' }, { linearDensity: 0 }, { positions: [1,2,3] }])
    assert.throws(() => hairStrands({ ...g, ...patch }));
  assert.throws(() => hairStrands(g, { position: [1e5,0,0], rotation: [0,0,0,1] }));
});

test('ribbons taper, retain separate clumps and have nonzero width even parallel to width axis', () => {
  const p = [0,0,0, .1,0,0];
  const groom = hairStrands(cookHairGuides([p,p], { verts: 3 }));
  const { geometry, binding } = createHairCards(groom, .02);
  assert.equal(geometry.index!.count, 24);
  assert.equal(geometry.attributes.uv.count, 12);
  assert.ok(binding.starts.slice(6).every(i => i >= 3));
  const a = geometry.attributes.position;
  assert.ok(Math.abs(a.getZ(0) - a.getZ(1)) > .019);
  assert.ok(Math.abs(a.getZ(4) - a.getZ(5)) < .002);
  geometry.dispose();
});
