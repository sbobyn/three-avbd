// The tablecloth page's CPU side (examples/tablecloth-scene.ts): what the count slider means, the tables
// a count gets, the pull's profile, the one geometry of every tablecloth and where the props stand. The
// scene itself runs through World in tests-gpu/tablecloth.gpu.test.ts.
import assert from 'node:assert/strict';
import { test } from 'node:test';
import { BOX, CLOTH, CLOTH_PARTICLES, CLOTH_RADIUS, CLOTH_TRIANGLES, clothGeometry, COUNTS, countAt, CUP, BOWL, PLATE, positionOf, PRESETS, propAt, PROPS, PROPS_PER_TABLE, PULL, pullDistance, SLIDER_STEPS, SPACING, TABLE, tableAt, tableLayout, vertexAt, worldOptions } from '../examples/tablecloth-scene.ts';

test('tablecloth: the count slider runs from one table to the largest, and each preset is within a notch of its position', () => {
  assert.equal(countAt(0), COUNTS.min);
  assert.equal(countAt(SLIDER_STEPS), COUNTS.max);
  let last = 0;
  for (let p = 0; p <= SLIDER_STEPS; p++) {
    const n = countAt(p);
    assert.ok(Number.isInteger(n) && n >= last, `non-decreasing at ${p}`);
    last = n;
  }
  for (const preset of PRESETS) assert.equal(countAt(positionOf(preset)), preset, `preset ${preset}`);
  assert.ok(PRESETS.includes(COUNTS.start) && COUNTS.start < COUNTS.max, 'starts on a preset, below the maximum');
});

test('tablecloth: every count gets a near-square grid of tables, centred, far enough apart that a pulled cloth clears the next', () => {
  for (const count of [1, 2, 4, 5, 16, COUNTS.max]) {
    const l = tableLayout(count);
    assert.ok(l.columns * l.rows >= count && l.columns * (l.rows - 1) < count, `${count}: rows`);
    const tables = Array.from({ length: count }, (_, k) => tableAt(l, k));
    assert.equal(new Set(tables.map((t) => t.join())).size, count);
    for (const [x, y, z] of tables) assert.ok(Math.abs(x) <= l.half[0] + 1e-9 && Math.abs(z) <= l.half[1] + 1e-9 && y === 0);
    const options = worldOptions(count);
    assert.equal(options.maxParticles, count * CLOTH_PARTICLES);
    assert.equal(options.maxBodies, 1 + count * (1 + PROPS_PER_TABLE));
    assert.equal(options.maxTargets, count);
  }
  // The grip ends PULL.distance from where it started; the cloth trails it by its size, so its far edge
  // ends short of the next table along x, and a cloth is narrower than the gap across
  assert.ok(PULL.distance + CLOTH.size / 2 < SPACING.x - TABLE.width / 2);
  assert.ok(CLOTH.size < SPACING.z);
  assert.throws(() => tableLayout(0), /positive integer/);
});

test('tablecloth: the pull ramps up, cruises at its speed, stops, and ends PULL.distance from its start', () => {
  for (const speed of [PULL.slow, 2, PULL.fast]) {
    const start = PULL.settle;
    assert.equal(pullDistance(start, start, speed), 0);
    assert.equal(pullDistance(0, start, speed), 0);
    let last = 0;
    let fastest = 0;
    const h = 1 / 960;
    for (let t = start; t < start + PULL.distance / speed + PULL.ramp + PULL.stop + 1; t += h) {
      const d = pullDistance(t, start, speed);
      assert.ok(d >= last - 1e-12 && d <= PULL.distance + 1e-9, `${speed} m/s at ${t}`);
      fastest = Math.max(fastest, (d - last) / h);
      last = d;
    }
    assert.ok(Math.abs(last - PULL.distance) < 1e-9, `${speed} m/s ends at ${last}`);
    assert.ok(fastest <= speed * (1 + 1e-6) && fastest > speed * 0.99, `${speed} m/s cruises at ${fastest}`);
  }
});

test('tablecloth: one geometry of separate sheets, each flat on its table with its grip along the −x edge', () => {
  const layout = tableLayout(3);
  const { geometry, grips } = clothGeometry(layout);
  const p = geometry.getAttribute('position').array;
  assert.equal(p.length, 3 * 3 * CLOTH_PARTICLES);
  assert.equal(geometry.index!.count, 3 * 3 * CLOTH_TRIANGLES);
  assert.ok(Math.abs(CLOTH_RADIUS - CLOTH.size / (CLOTH.n - 1) / 2) < 1e-12);
  for (let k = 0; k < 3; k++) {
    const [cx, , cz] = tableAt(layout, k);
    assert.equal(grips[k].length, CLOTH.n);
    for (const v of grips[k]) assert.ok(Math.abs(p[3 * v] - (cx - CLOTH.size / 2)) < 1e-6);
    const far = vertexAt(k, CLOTH.n - 1, CLOTH.n - 1);
    assert.ok(Math.abs(p[3 * far] - (cx + CLOTH.size / 2)) < 1e-6 && Math.abs(p[3 * far + 2] - (cz + CLOTH.size / 2)) < 1e-6);
    for (let v = k * CLOTH_PARTICLES; v < (k + 1) * CLOTH_PARTICLES; v++) assert.ok(Math.abs(p[3 * v + 1] - (TABLE.top + CLOTH_RADIUS)) < 1e-6);
  }
  // The cloth overhangs its table on every side
  assert.ok(CLOTH.size > TABLE.width && CLOTH.size > TABLE.depth);
  // shift (a measurement option) moves every sheet along x and nothing else
  const shifted = clothGeometry(layout, -0.04).geometry.getAttribute('position').array;
  for (let v = 0; v < p.length / 3; v++) {
    assert.ok(Math.abs(shifted[3 * v] - (p[3 * v] - 0.04)) < 1e-6 && shifted[3 * v + 1] === p[3 * v + 1] && shifted[3 * v + 2] === p[3 * v + 2]);
  }
});

test('tablecloth: the props stand inside the table, clear of each other, all four kinds', () => {
  const reach = { plate: PLATE.radius, cup: CUP.radius, bowl: BOWL.top, box: (BOX.size * Math.SQRT2) / 2 };
  const props = Array.from({ length: PROPS_PER_TABLE }, (_, p) => propAt(p));
  assert.deepEqual(new Set(props.map((q) => q.kind)), new Set(['plate', 'cup', 'bowl', 'box']));
  for (const q of props) {
    assert.ok(Math.abs(q.x) + reach[q.kind] < TABLE.width / 2 && Math.abs(q.z) + reach[q.kind] < TABLE.depth / 2, `${q.kind} at ${q.x}, ${q.z}`);
  }
  for (let a = 0; a < props.length; a++) {
    for (let b = a + 1; b < props.length; b++) {
      const gap = Math.hypot(props[a].x - props[b].x, props[a].z - props[b].z) - reach[props[a].kind] - reach[props[b].kind];
      assert.ok(gap > 0, `props ${a} and ${b} overlap`);
    }
  }
  assert.equal(PROPS_PER_TABLE, PROPS.columns * PROPS.rows);
});
