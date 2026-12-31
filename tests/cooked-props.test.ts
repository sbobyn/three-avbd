// The cooked props page's CPU side (examples/cooked-props-scene.ts): the nine models, the lattice a count gets, and that no two props start touching at any level. The pour itself runs
// through World in tests-gpu/cooked-props.gpu.test.ts.
import assert from 'node:assert/strict';
import { test } from 'node:test';
import { buildModels, cookModels, COUNTS, EXTRA_BODIES, JITTER, LEVELS, MODEL_NAMES, PITCH, pileLayout, PRESETS, SPREAD, uniformLevels, worldOptions } from '../examples/cooked-props-scene.ts';
import { meshMassProperties } from '../src/lib/cook.ts';

const models = buildModels();

test('cooked props: nine closed, outward-wound models made in code, the same every time', () => {
  assert.deepEqual(models.map((m) => m.name), [...MODEL_NAMES]);
  for (const m of models) {
    const r = meshMassProperties(m);
    assert.deepEqual([r.closed, r.flipped, r.degenerateTriangles, r.vertices, r.triangles], [true, false, 0, m.positions.length / 3, m.indices.length / 3], m.name);
    assert.ok(r.mass!.volume > 0.01 && r.mass!.volume < 1, `${m.name}: volume ${r.mass!.volume} m³`);
  }
  assert.deepEqual(buildModels(), models);
  // The design's four meshes, by their counts (docs/measurements/mesh-ingest-2026-12-06.json)
  assert.deepEqual(models.slice(0, 4).map((m) => [m.name, m.positions.length / 3, m.indices.length / 3]), [['rock', 1692, 3380], ['bracket', 12, 20], ['ring', 768, 1536], ['cup', 194, 384]]);
});

test('cooked props: every count fits its lattice inside the spread, two layers deep up to the largest, and no two props start touching at any level', () => {
  for (const count of [1, COUNTS.min, COUNTS.start, COUNTS.max]) {
    const l = pileLayout(count);
    assert.ok(l.columns ** 2 * l.layers >= count && l.columns ** 2 * (l.layers - 1) < count, `${count}: layers`);
    assert.ok(2 * l.half + PITCH <= SPREAD, `${count}: inside the spread`);
    assert.ok(l.layers <= 2, `${count}: ${l.layers} layers`);
    assert.equal(worldOptions(l).maxBodies, count + EXTRA_BODIES);
  }
  assert.ok(PRESETS.includes(COUNTS.start) && PRESETS.includes(COUNTS.max));
  // A cell holds its collider's centre: neighbours stay more than two bounding radii apart whatever their levels
  let largest = 0;
  for (const level of LEVELS) {
    const cooked = cookModels(models, uniformLevels(level), { samples: 16 });
    for (const name of MODEL_NAMES) {
      const s = cooked[name].shape;
      largest = Math.max(largest, s.shape === 'box' ? Math.hypot(...s.size) / 2 : s.shape === 'sphere' ? s.radius : s.shape === 'capsule' ? s.radius + s.halfLength : s.hull.radius);
    }
  }
  assert.ok(PITCH - JITTER > 2 * largest, `pitch ${PITCH} less jitter ${JITTER} against twice ${largest.toFixed(3)} m`);
});
