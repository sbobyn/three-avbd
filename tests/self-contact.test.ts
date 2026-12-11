// The triangle self-contact page's CPU side (examples/self-contact-scene.ts): the counts and modes it offers, the
// room a count gets, that one stack is the measured 3-layer scene, and that its hashed crossing count is the brute
// force count. The scene itself runs through World in tests-gpu/self-contact.gpu.test.ts.
import assert from 'node:assert/strict';
import { test } from 'node:test';
import * as THREE from 'three/webgpu';
import { countCrossings } from '../examples/nedo-twist-scene.ts';
import { COUNTS, countCrossingsHashed, LAYER, layerHeight, MODES, PARTICLES_PER_STACK, phaseAt, RATES, SELF_THICKNESS, SHEET, sheetMatrix, SPACING, SPHERE, stackAt, stackLayout, START, START_MODE, START_RATE, WORLD, worldOptions } from '../examples/self-contact-scene.ts';

test('self-contact page: the counts and modes it offers, and the room each count gets', () => {
  assert.ok(COUNTS.includes(START));
  assert.ok(MODES.includes(START_MODE));
  assert.deepEqual([...MODES], ['off', 'triangles', 'directional']);
  assert.equal(PARTICLES_PER_STACK, 3 * 31 * 31);
  for (const count of COUNTS) {
    const options = worldOptions(count);
    assert.equal(options.maxParticles, count * PARTICLES_PER_STACK);
    assert.equal(options.maxBodies, count + 1);
    const layout = stackLayout(count);
    assert.ok(layout.columns * layout.rows >= count);
  }
  assert.equal(worldOptions(1, 'hz300', { clashFallback: 'serial' }).clashFallback, 'serial');
  assert.ok(START_RATE in RATES);
  assert.deepEqual([worldOptions(1).dt, worldOptions(1).iterations], [1 / 300, 12]);
  assert.deepEqual([worldOptions(1, 'hz120').dt, worldOptions(1, 'hz120').iterations], [1 / 120, 10]);
  // Neighbouring stacks never start over each other
  assert.ok(SPACING > SHEET.size * Math.SQRT2);
});

test('self-contact page: one stack is the 3-layer scene the self-contact measurements ran', () => {
  // scripts/self-contact-measure.ts layerScene: 1.1 m sheets of 30 × 30 segments, 8 mm apart, 2 mm particles, τ 4 mm,
  // dt 1/300 and 12 iterations, the lowest 0.1 m over a 0.2 m sphere
  assert.deepEqual([SHEET.size, SHEET.n, SHEET.radius, SELF_THICKNESS, LAYER.count, LAYER.gap, LAYER.drop], [1.1, 31, 0.002, 0.004, 3, 0.008, 0.1]);
  assert.deepEqual([WORLD.dt, WORLD.iterations, WORLD.particleMarginFraction, WORLD.particlePairMarginFraction], [1 / 300, 12, 0.1, 0.1]);
  assert.equal(SPHERE.radius, 0.2);
  assert.deepEqual(stackAt(stackLayout(1), 0), [0, 0.2, 0]);
  const corner = new THREE.Vector3();
  for (let j = 0; j < LAYER.count; j++) {
    const m = sheetMatrix([0, 0.2, 0], j);
    assert.ok(new THREE.Vector3(0, 0, 1).transformDirection(m).y > 1 - 1e-12, `layer ${j} flat, facing up`);
    corner.set(SHEET.size / 2, SHEET.size / 2, 0).applyMatrix4(m);
    assert.ok(Math.abs(corner.y - (0.5 + 0.008 * j)) < 1e-12, `layer ${j} height`);
    assert.ok(Math.abs(layerHeight(j) - (0.5 + 0.008 * j)) < 1e-12);
  }
  assert.deepEqual([phaseAt(0), phaseAt(2), phaseAt(4), phaseAt(6)], ['settling', 'turning', 'holding', 'done']);
});

/** Three n × n sheets 8 mm apart, crumpled by a seeded noise of `amplitude` m: positions, edges and triangles over all three. */
function crumpled(amplitude: number, n = 31) {
  const g = new THREE.PlaneGeometry(1.1, 1.1, n - 1, n - 1);
  const index = g.index!.array;
  let seed = 12345;
  const random = () => ((seed = (Math.imul(seed, 1103515245) + 12345) >>> 0) / 2 ** 32) - 0.5;
  const p: number[] = [], edges: number[] = [], triangles: number[] = [];
  for (let s = 0; s < 3; s++) {
    const base = s * n * n;
    for (let i = 0; i < n * n; i++) p.push(g.attributes.position.getX(i), g.attributes.position.getY(i), 0.008 * s + amplitude * random());
    const seen = new Set<string>();
    for (let t = 0; t < index.length; t += 3) {
      const tri = [index[t], index[t + 1], index[t + 2]];
      triangles.push(...tri.map((v) => base + v));
      for (const [a, b] of [[tri[0], tri[1]], [tri[1], tri[2]], [tri[2], tri[0]]]) {
        const key = `${Math.min(a, b)}-${Math.max(a, b)}`;
        if (!seen.has(key)) { seen.add(key); edges.push(base + a, base + b); }
      }
    }
  }
  g.dispose();
  return { p, edges, triangles };
}

test('self-contact page: the hashed crossing count is the brute force count', () => {
  const flat = crumpled(0);
  assert.equal(countCrossingsHashed(flat.p, flat.edges, flat.triangles), 0);
  assert.equal(countCrossings(flat.p, flat.edges, flat.triangles), 0);
  for (const amplitude of [0.03, 0.1, 0.3]) {
    const c = crumpled(amplitude);
    const brute = countCrossings(c.p, c.edges, c.triangles);
    assert.ok(brute > 0, `amplitude ${amplitude}: the noise crosses the layers`);
    assert.equal(countCrossingsHashed(c.p, c.edges, c.triangles), brute, `amplitude ${amplitude}`);
  }
  // One vertex flung far: its triangles' and edges' boxes pass the cell cap and are tested against everything
  const c = crumpled(0.1, 11);
  c.p[3 * 60 + 2] = 40;
  c.p[3 * 60] = -25;
  assert.equal(countCrossingsHashed(c.p, c.edges, c.triangles), countCrossings(c.p, c.edges, c.triangles));
  c.p[5] = Number.NaN;
  assert.equal(countCrossingsHashed(c.p, c.edges, c.triangles), -1);
});
