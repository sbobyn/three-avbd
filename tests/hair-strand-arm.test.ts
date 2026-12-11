// The hair viewer's arm S (STE-3657, examples/hair-strand-arm.ts): its guides' neighbours, found through a grid, are the
// scene's own (examples/hair-eval-scene.ts finds each guide's 6 nearest by root by scanning every guide, nearest first,
// equal distances in index order), so at 2,000 guides arm S's guide triangles are made from arm A's pairs. CPU only.

import assert from 'node:assert/strict';
import { test } from 'node:test';
import { nearestNeighbours } from '../examples/hair-strand-arm.ts';
import { norm, normalAt, rootAt, sub } from '../examples/hair-eval-scene.ts';

/** The scene's rule, by brute force: every other guide sorted by distance, then index. */
function bruteForce(n: number, k: number): number[][] {
  const dirs = Array.from({ length: n }, (_, i) => normalAt(...rootAt(i, n)));
  return dirs.map((d, c) => dirs.map((o, i) => [i, norm(sub(o, d))] as const).filter(([i]) => i !== c).sort((a, b) => a[1] - b[1] || a[0] - b[0]).slice(0, k).map(([i]) => i));
}

test("the grid's 6 nearest guides by root are the scene's, at 2,000 and 300 guides", () => {
  for (const n of [2000, 300]) {
    const dirs = new Float64Array(3 * n);
    for (let i = 0; i < n; i++) dirs.set(normalAt(...rootAt(i, n)), 3 * i);
    assert.deepEqual(nearestNeighbours(dirs, 6), bruteForce(n, 6), `${n} guides`);
  }
});
