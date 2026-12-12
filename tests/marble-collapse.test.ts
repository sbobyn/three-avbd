// The marble collapse page's CPU side (examples/marble-collapse-scene.ts): the grid a count gets, the Voronoi cut (cells
// fill the block, are each a hull the GPU takes, and are the same every time), the clip it is built from, and the glue
// between neighbours. The scene itself runs through World in tests-gpu/marble-collapse.gpu.test.ts.
import assert from 'node:assert/strict';
import { test } from 'node:test';
import { BLOCK, clipCell, COUNTS, cutBlock, gridFor, MODES, START, worldOptions, EXTRA_BODIES, type CellFace } from '../examples/marble-collapse-scene.ts';
import { MAX_HULL_VERTICES } from '../src/lib/advanced.ts';

const volume = BLOCK[0] * BLOCK[1] * BLOCK[2];

test('marble collapse: each count is a grid of near cubes within 10% of it, and the World has room for it', () => {
  assert.deepEqual([...MODES], ['loose', 'glued', 'bricks']);
  assert.ok(COUNTS.includes(START.count));
  for (const count of COUNTS) {
    const g = gridFor(count);
    assert.equal(g.count, g.n[0] * g.n[1] * g.n[2]);
    assert.ok(Math.abs(g.count - count) <= 0.1 * count, `${count}: ${g.count}`);
    assert.ok(Math.max(...g.pitch) / Math.min(...g.pitch) < 1.2, `${count}: pitch ${g.pitch}`);
    assert.equal(worldOptions(count).maxBodies, g.count + EXTRA_BODIES);
  }
});

test('marble collapse: clipping a cube keeps the side of the plane asked for and closes it with a face', () => {
  const cube: CellFace[] = [];
  const c = (i: number): [number, number, number] => [i & 1 ? 1 : 0, i & 2 ? 1 : 0, i & 4 ? 1 : 0];
  for (const s of [[0, 4, 6, 2], [1, 3, 7, 5], [0, 1, 5, 4], [2, 6, 7, 3], [0, 2, 3, 1], [4, 5, 7, 6]]) cube.push({ points: s.map(c), with: -1 });
  const n: [number, number, number] = [Math.SQRT1_2, Math.SQRT1_2, 0];
  const cut = clipCell(cube, n, Math.SQRT1_2, 7, 1e-9); // x + y <= 1: half the cube, a new face marked 7
  assert.equal(cut.filter(f => f.with === 7).length, 1);
  for (const f of cut) for (const p of f.points) assert.ok(p[0] + p[1] <= 1 + 1e-9);
  assert.equal(clipCell(cube, [1, 0, 0], 2, 7, 1e-9), cube, 'nothing outside: unchanged');
});

test('marble collapse: the 1,000-piece cut fills the block with hulls the GPU takes, the same every time', () => {
  const cut = cutBlock(1000);
  assert.equal(cut.hulls.length, cut.grid.count);
  const total = cut.hulls.reduce((s, h) => s + h.volume, 0);
  // Simplified cells (over 32 corners) lose a little volume; nothing overlaps, so never more than the block
  assert.ok(total <= volume * (1 + 1e-6) && total > volume * 0.999, `volume ${total} of ${volume}`);
  for (const h of cut.hulls) assert.ok(h.vertices.length / 3 <= MAX_HULL_VERTICES && h.volume > 0);
  assert.ok(cut.simplified < 0.1 * cut.grid.count, `${cut.simplified} simplified`);
  // Neighbours are mutual: a cell's face with another is matched by one of that cell's with it
  cut.cells.forEach((cell, a) => {
    for (const f of cell.faces) if (f.with >= 0) assert.ok(cut.cells[f.with].faces.some(g => g.with === a), `${a} and ${f.with}`);
  });
  // Glue joins neighbours only, once a pair, at a point inside the block
  const pairs = new Set(cut.glue.map(g => `${g.a},${g.b}`));
  assert.equal(pairs.size, cut.glue.length);
  for (const g of cut.glue) {
    assert.ok(g.a < g.b && cut.cells[g.a].faces.some(f => f.with === g.b));
    assert.ok(Math.abs(g.at[0]) <= BLOCK[0] / 2 && g.at[1] >= 0 && g.at[1] <= BLOCK[1] && Math.abs(g.at[2]) <= BLOCK[2] / 2);
    assert.ok(g.area > 0);
  }
  assert.ok(cut.glue.length > 3 * cut.grid.count, `${cut.glue.length} joints`);
  const again = cutBlock(1000);
  assert.deepEqual(again.hulls.map(h => [...h.vertices]), cut.hulls.map(h => [...h.vertices]));
});
