// The jelly pour page's controls (examples/jelly-pour-params.ts): the defaults are the scene's and give it no option,
// the URL round trip, the ranges, the face guard, and the two tables the debug views are drawn from (every tet's
// edges, and one tet a particle for the volume change). The scene itself runs through World in
// tests-gpu/tet-damping.gpu.test.ts (U). Nobody has seen the page: this checks its data only.
import assert from 'node:assert/strict';
import { test } from 'node:test';
import { CELL, DEFAULTS, facesHold, formatParam, PARAMS, paramValue, parseParams, parseView, pendingParams, sceneOptions, tetEdges, vertexTets, VIEWS, writeParams, writeView } from '../examples/jelly-pour-params.ts';
import { JELLY, LATTICE, PARTICLES_PER_CUBE, RADIUS, WORLD, worldOptions } from '../examples/jelly-pour-scene.ts';

const spec = (key: string) => PARAMS.find((p) => p.key === key)!;

test('jelly pour controls: every default is the scene\'s, inside its range, and the defaults give the scene no option', () => {
  assert.equal(DEFAULTS.youngs * 1000, JELLY.youngs);
  assert.equal(DEFAULTS.poisson, JELLY.poisson);
  assert.equal(DEFAULTS.density, JELLY.density);
  assert.equal(DEFAULTS.damping, 0);
  assert.equal(DEFAULTS.radius * CELL, RADIUS);
  assert.equal(DEFAULTS.margin, WORLD.particlePairMarginFraction);
  assert.equal(DEFAULTS.iterations, WORLD.iterations);
  for (const p of PARAMS) {
    assert.ok(p.min < p.max && p.step > 0, `${p.key}: range`);
    assert.ok(p.default >= p.min && p.default <= p.max, `${p.key}: default in range`);
    assert.equal(paramValue(p, formatParam(p, p.default)), p.default, `${p.key}: the default survives its own formatting`);
    assert.ok(p.label && p.api, `${p.key}: labelled`);
  }
  assert.equal(new Set(PARAMS.map((p) => p.key)).size, PARAMS.length);
  for (const taken of ['cubes', 'debug', 'shadows']) assert.ok(!PARAMS.some((p) => (p.key as string) === taken), `no control is called ${taken}`);
  assert.deepEqual(sceneOptions(DEFAULTS), { jelly: {}, world: {} });
  assert.deepEqual(sceneOptions(parseParams(new URLSearchParams(''))), { jelly: {}, world: {} });
  assert.deepEqual(worldOptions(64, sceneOptions(DEFAULTS).world), worldOptions(64));
  assert.deepEqual(worldOptions(64), { maxBodies: 8, maxParticles: 64 * PARTICLES_PER_CUBE, dt: 1 / 120, iterations: 10, particlePairMarginFraction: 0.1 });
});

test('jelly pour controls: a value off its default reaches the scene in the library\'s units, and only that one', () => {
  assert.deepEqual(sceneOptions({ ...DEFAULTS, youngs: 250 }), { jelly: { youngs: 250_000 }, world: {} });
  assert.deepEqual(sceneOptions({ ...DEFAULTS, poisson: 0.45, density: 500 }), { jelly: { poisson: 0.45, density: 500 }, world: {} });
  assert.deepEqual(sceneOptions({ ...DEFAULTS, damping: 2 }), { jelly: { damping: 0.002 }, world: {} });
  assert.deepEqual(sceneOptions({ ...DEFAULTS, friction: 0 }), { jelly: { friction: 0 }, world: {} });
  assert.deepEqual(sceneOptions({ ...DEFAULTS, radius: 0.45 }), { jelly: { radius: 0.45 * CELL }, world: {} });
  assert.deepEqual(sceneOptions({ ...DEFAULTS, margin: 0.2, iterations: 20 }), { jelly: {}, world: { iterations: 20, particlePairMarginFraction: 0.2 } });
  assert.deepEqual(worldOptions(64, { iterations: 20 }), { ...worldOptions(64), iterations: 20 });
});

test('jelly pour controls: the URL is read leniently (unreadable: the default; out of range: the nearest end) and written without the defaults', () => {
  const read = (q: string) => parseParams(new URLSearchParams(q));
  assert.deepEqual(read('cubes=64&debug=particles'), DEFAULTS);
  assert.equal(read('damping=2').damping, 2);
  assert.equal(read('damping=2.3').damping, 2.3, 'not snapped to the step');
  assert.equal(read('damping=-1').damping, 0);
  assert.equal(read('damping=1e9').damping, spec('damping').max);
  for (const bad of ['damping=', 'damping=abc', 'damping=NaN', 'damping=Infinity']) assert.equal(read(bad).damping, 0, bad);
  assert.equal(read('youngs=5').youngs, spec('youngs').min);
  assert.equal(read('poisson=0.5').poisson, 0.49, 'ν stays under 0.5');
  assert.equal(read('iterations=12.6').iterations, 13, 'a whole number');
  assert.equal(read('iterations=0').iterations, 1);

  const search = new URLSearchParams('cubes=128&youngs=300&friction=0.2');
  writeParams(search, { ...DEFAULTS, damping: 2.5, friction: DEFAULTS.friction, poisson: 0.4 });
  assert.equal(search.toString(), 'cubes=128&poisson=0.4&damping=2.5');
  assert.deepEqual(parseParams(search), { ...DEFAULTS, damping: 2.5, poisson: 0.4 });
  // Every control, at each end of its range, comes back as written
  for (const p of PARAMS) for (const v of [p.min, p.max]) {
    const s = new URLSearchParams();
    writeParams(s, { ...DEFAULTS, [p.key]: v });
    assert.equal(parseParams(s)[p.key], v, `${p.key} ${v}`);
  }
});

test('jelly pour controls: the views, and what waits for a pour', () => {
  assert.deepEqual([...VIEWS], ['surface', 'particles', 'tets', 'strain']);
  const view = (q: string) => parseView(new URLSearchParams(q));
  assert.equal(view(''), 'surface');
  assert.equal(view('debug=particles'), 'particles');
  assert.equal(view('debug=tets'), 'tets');
  assert.equal(view('debug=strain'), 'strain');
  assert.equal(view('debug=nonsense'), 'surface');
  const search = new URLSearchParams('debug=tets&cubes=64');
  writeView(search, 'strain');
  assert.equal(search.get('debug'), 'strain');
  writeView(search, 'surface');
  assert.equal(search.toString(), 'cubes=64');

  assert.deepEqual(pendingParams(DEFAULTS, DEFAULTS), []);
  assert.deepEqual(pendingParams(DEFAULTS, { ...DEFAULTS, youngs: 50, poisson: 0.4, damping: 2, friction: 0, iterations: 20, opacity: 1, strain: 5 }), [], 'live controls never wait');
  assert.deepEqual(pendingParams(DEFAULTS, { ...DEFAULTS, density: 500, radius: 0.45, margin: 0.2 }).map((p) => p.key), ['density', 'radius', 'margin']);
  assert.deepEqual(PARAMS.filter((p) => p.apply === 'live').map((p) => p.key), ['youngs', 'poisson', 'damping', 'friction', 'iterations', 'opacity', 'strain']);
});

test('jelly pour controls: the face guard holds at the defaults and fails where docs/API.md says it does', () => {
  assert.ok(facesHold(DEFAULTS.radius, DEFAULTS.margin));
  // The World's 1 cm margin on these particles (0.6 of their radius): 1.4 × 0.5 = 0.7 cells, under cell/√2
  assert.ok(!facesHold(0.5, 0.01 / RADIUS));
  assert.ok(!facesHold(0.4, 0.5));
  assert.ok(facesHold(0.4, 0.1));
});

test('jelly pour debug views: every tet edge once, and one positively oriented tet a particle with its rest determinant', () => {
  assert.deepEqual([...tetEdges([0, 1, 2, 3])], [0, 1, 0, 2, 0, 3, 1, 2, 1, 3, 2, 3]);
  assert.deepEqual([...tetEdges([0, 1, 2, 3, 3, 2, 1, 4])], [0, 1, 0, 2, 0, 3, 1, 2, 1, 3, 2, 3, 3, 4, 2, 4, 1, 4]);
  assert.throws(() => tetEdges([0, 1, 2]), /four particle indices/);
  const edges = tetEdges(LATTICE.tets);
  const keys = new Set<string>();
  for (let e = 0; e < edges.length; e += 2) {
    assert.ok(edges[e] < edges[e + 1]);
    keys.add(`${edges[e]},${edges[e + 1]}`);
  }
  assert.equal(keys.size, edges.length / 2, 'no edge twice');
  // 3 × 3 × 3 cells of 5 tets: the lattice's 144 axis edges and one diagonal on each of its 108 cell faces
  assert.equal(edges.length / 2, 144 + 108);

  const p = LATTICE.positions;
  const { others, inverse } = vertexTets(p, LATTICE.tets);
  assert.equal(inverse.length, PARTICLES_PER_CUBE);
  const det = (q: ArrayLike<number>, a: number, o: ArrayLike<number>) => {
    const e = [0, 1, 2].map((k) => [0, 1, 2].map((c) => q[3 * o[k] + c] - q[3 * a + c]));
    return e[0][0] * (e[1][1] * e[2][2] - e[1][2] * e[2][1]) - e[0][1] * (e[1][0] * e[2][2] - e[1][2] * e[2][0]) + e[0][2] * (e[1][0] * e[2][1] - e[1][1] * e[2][0]);
  };
  // Stretched 10% along x, 20% along y and squashed 5% along z: every tet's volume ratio is 1.1 × 1.2 × 0.95
  const stretched = Float64Array.from(p, (v, i) => v * [1.1, 1.2, 0.95][i % 3] + [0.3, -0.2, 0.5][i % 3]);
  for (let a = 0; a < PARTICLES_PER_CUBE; a++) {
    const o = others.subarray(3 * a, 3 * a + 3);
    assert.ok(inverse[a] > 0 && Number.isFinite(Math.fround(inverse[a])), `particle ${a} has a tet`);
    const corners = [a, ...o].sort((x, y) => x - y).join(',');
    let found = false;
    for (let t = 0; t < LATTICE.tets.length && !found; t += 4) found = [...LATTICE.tets.subarray(t, t + 4)].sort((x, y) => x - y).join(',') === corners;
    assert.ok(found, `particle ${a}'s corners are a tet of the lattice`);
    assert.ok(Math.abs(det(p, a, o) * inverse[a] - 1) < 1e-12, `particle ${a}: J = 1 at rest`);
    assert.ok(Math.abs(det(stretched, a, o) * inverse[a] - 1.1 * 1.2 * 0.95) < 1e-9, `particle ${a}: J of a uniform stretch`);
  }
  // A particle in no tet names itself and reads 0
  const lone = vertexTets([0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 5, 5, 5], [0, 1, 2, 3]);
  assert.deepEqual([...lone.others.subarray(12)], [4, 4, 4]);
  assert.equal(lone.inverse[4], 0);
});
