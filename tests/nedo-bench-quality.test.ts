// The side-by-side benchmark's shared quality metrics (scripts/nedo-bench-quality.ts) on states whose answers are
// known: the meshes at rest, and a ball dropped rigidly in damped free fall.
import assert from 'node:assert/strict';
import { test } from 'node:test';
import { dampedDrop, MESH } from '../examples/nedo-web-sim-ball-scene.ts';
import { GRID } from '../examples/nedo-web-sim-cloth-scene.ts';
import { BallTrack, CLOTH_EDGES, ClothTrack, clothMetrics } from '../scripts/nedo-bench-quality.ts';

test('nedo-bench quality: the 10K grid has each triangle side once, and at rest no strain, drift or crossing', () => {
  // 101 × 100 edges each way and one diagonal a cell
  assert.equal(CLOTH_EDGES.length / 2, 2 * 101 * 100 + 100 * 100);
  const still = new Float32Array(GRID.positions.length);
  const m = clothMetrics(GRID.positions, still, 0.002);
  assert.equal(m.finite, true);
  assert.equal(m.maxStrain, 0);
  assert.equal(m.pinDrift, 0);
  assert.ok(Math.abs(m.low - (0.7 - 0.002)) < 1e-6, `lowest surface ${m.low}`);
  const track = new ClothTrack(1 / 300, 0.002, [300, 600]);
  track.add(300, GRID.positions, still);
  track.add(600, GRID.positions, still);
  assert.deepEqual(track.result()['edges piercing triangles'], { '1 s': 0, '2 s': 0 });
});

test('nedo-bench quality: a rigidly dropped ball keeps its volume and falls as damped free fall', () => {
  const dt = 1 / 300;
  const track = new BallTrack(dt);
  const zero = new Float32Array(MESH.positions.length);
  for (let step = 0; step <= 50; step++) {
    const drop = dampedDrop(step * dt);
    const p = MESH.positions.map((v, i) => (i % 3 === 1 ? v - drop : v));
    track.add(step, p, zero);
  }
  const r = track.result();
  assert.equal(r.finite, true);
  assert.equal(r['inverted tets (most at once)'], 0);
  assert.deepEqual(r['volume least / most'], [1, 1]);
  assert.ok(Math.abs(r['centre fall at 0.15 s over damped free fall'] - 1) < 1e-3, `fall ${r['centre fall at 0.15 s over damped free fall']}`);
  assert.ok(Number.isNaN(r['touchdown s']), 'no touchdown within 50 steps of a 0.2 m drop');
});
