// The twisting cloth's scene data (examples/nedo-twist-scene.ts; a scene after NeDO's example,
// https://github.com/zhojyu/nedo), on the CPU: the twist's timeline, the World's sizes, and the count of edges
// piercing triangles that the page and the GPU test report. The physics is tests-gpu/nedo-twist.gpu.test.ts.

import assert from 'node:assert/strict';
import { test } from 'node:test';
import { countCrossings, COUNTS, SHEET, SHEET_PARTICLES, sheetAt, SPACING, START, THEIRS, TWIST, twistAngleAt, WORLD, worldOptions } from '../examples/nedo-twist-scene.ts';

test('the twist is NeDO\'s: each end 3 turns at 60°/s, 18 s, then held; no gravity', () => {
  assert.equal(TWIST.turns, 3);
  assert.ok(Math.abs(TWIST.rate - Math.PI / 3) < 1e-15);
  assert.ok(Math.abs(TWIST.seconds - 18) < 1e-12);
  assert.equal(twistAngleAt(-1), 0);
  assert.equal(twistAngleAt(0), 0);
  assert.ok(Math.abs(twistAngleAt(6) - 2 * Math.PI) < 1e-12, 'a turn each in 6 s');
  assert.ok(Math.abs(twistAngleAt(18) - 6 * Math.PI) < 1e-12);
  assert.equal(twistAngleAt(30), twistAngleAt(18));
  assert.deepEqual(WORLD.gravity, [0, 0, 0]);
  assert.deepEqual([SHEET.density, SHEET.friction, SHEET.stretch], [THEIRS.density, THEIRS.friction, THEIRS.triKe]);
});

test('the particle radius closes the sheet to its own vertices, and the scale control sizes the World', () => {
  const spacing = SHEET.size / (SHEET.n - 1);
  assert.ok(SHEET.radius >= 0.36 * spacing, 'vertex spheres leave no gap a vertex passes (docs/API.md "Self-collision")');
  assert.ok(SHEET.radius <= 0.5 * spacing + 1e-12, 'neighbours do not overlap at rest');
  assert.equal(START, 1);
  for (const count of COUNTS) {
    const o = worldOptions(count);
    assert.equal(o.maxParticles, count * SHEET_PARTICLES);
    assert.equal(o.maxTargets, 2 * count);
    for (let k = 1; k < count; k++) {
      const [a, b] = [sheetAt(count, k - 1), sheetAt(count, k)];
      assert.ok(Math.hypot(a[0] - b[0], a[2] - b[2]) >= SPACING - 1e-12);
    }
  }
  assert.ok(SPACING > SHEET.size, 'sheets do not reach each other');
});

/** An n × n grid in the plane z = `z(i, j)`, its edges and triangles. */
function grid(n: number, z: (i: number, j: number) => number) {
  const p: number[] = [], edges: number[] = [], triangles: number[] = [];
  for (let j = 0; j < n; j++) for (let i = 0; i < n; i++) p.push(i, j, z(i, j));
  const id = (i: number, j: number) => j * n + i;
  for (let j = 0; j < n; j++) for (let i = 0; i < n; i++) {
    if (i + 1 < n) edges.push(id(i, j), id(i + 1, j));
    if (j + 1 < n) edges.push(id(i, j), id(i, j + 1));
    if (i + 1 < n && j + 1 < n) {
      edges.push(id(i + 1, j), id(i, j + 1));
      triangles.push(id(i, j), id(i + 1, j), id(i, j + 1), id(i + 1, j), id(i + 1, j + 1), id(i, j + 1));
    }
  }
  return { p, edges, triangles };
}

test('countCrossings: none in a flat or a bent sheet, some where one sheet passes through another', () => {
  const flat = grid(8, () => 0);
  assert.equal(countCrossings(flat.p, flat.edges, flat.triangles), 0);
  const bent = grid(8, (i) => 0.3 * i * i);
  assert.equal(countCrossings(bent.p, bent.edges, bent.triangles), 0);
  // Two sheets as one mesh: the second tilted through the first along a line
  const a = grid(6, () => 0.01);
  const b = grid(6, (i) => 0.5 * (i - 2.3));
  const offset = a.p.length / 3;
  const p = [...a.p, ...b.p.map((v, q) => (q % 3 === 0 ? v + 0.21 : q % 3 === 1 ? v + 0.37 : v))];
  const edges = [...a.edges, ...b.edges.map((v) => v + offset)];
  const triangles = [...a.triangles, ...b.triangles.map((v) => v + offset)];
  const crossing = countCrossings(p, edges, triangles);
  assert.ok(crossing >= 10, `${crossing}`);
  // Apart, none
  const apart = [...a.p, ...b.p.map((v, q) => (q % 3 === 2 ? v + 10 : v))];
  assert.equal(countCrossings(apart, edges, triangles), 0);
});
