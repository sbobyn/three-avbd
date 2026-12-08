// The squishy ball's scene data (examples/nedo-squishy-scene.ts; a scene after NeDO's example,
// https://github.com/zhojyu/nedo), on the CPU: the ball's mesh made in code, its masses, the particle radius against
// the mesh, the box and the World's sizes. The physics is tests-gpu/nedo-squishy.gpu.test.ts.

import assert from 'node:assert/strict';
import { test } from 'node:test';
import { BALL, ballMesh, COUNTS, layout, MASS, MESH, NODE_RADIUS, PARTICLES_PER_BALL, POUR, RADIUS, START, TETS_PER_BALL, THEIRS, WORLD, worldOptions } from '../examples/nedo-squishy-scene.ts';
import { tetSurface } from '../src/lib/tet-surface.ts';

const at = (i: number) => [MESH.positions[3 * i], MESH.positions[3 * i + 1], MESH.positions[3 * i + 2]];
const distance = (a: number[], b: number[]) => Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);

test('the ball is NeDO\'s size and material, and its mesh is a lattice cube pushed out to a sphere', () => {
  assert.deepEqual([BALL.diameter, BALL.youngs, BALL.poisson, BALL.density, BALL.friction], [THEIRS.diameter, THEIRS.youngs, THEIRS.poisson, THEIRS.density, THEIRS.friction]);
  assert.equal(PARTICLES_PER_BALL, (BALL.cells + 1) ** 3);
  assert.equal(TETS_PER_BALL, 5 * BALL.cells ** 3);
  // Every node inside the nodes' sphere, the cube's surface nodes on it, one node at the centre
  let on = 0, centre = 0;
  for (let i = 0; i < PARTICLES_PER_BALL; i++) {
    const r = Math.hypot(...at(i));
    assert.ok(r <= NODE_RADIUS + 1e-12);
    if (Math.abs(r - NODE_RADIUS) < 1e-12) on++;
    if (r < 1e-12) centre++;
  }
  assert.equal(on, (BALL.cells + 1) ** 3 - (BALL.cells - 1) ** 3);
  assert.equal(centre, 1);
  assert.ok(Math.abs(NODE_RADIUS + RADIUS - BALL.diameter / 2) < 1e-15, 'a node\'s sphere reaches the ball\'s surface');
});

test('every tet is positively oriented and none is a sliver; the masses are a 0.3 m sphere\'s', () => {
  const p = MESH.positions;
  let volume = 0;
  for (let t = 0; t < MESH.tets.length; t += 4) {
    const [a, b, c, d] = [0, 1, 2, 3].map((k) => at(MESH.tets[t + k]));
    const e = [b, c, d].map((q) => [q[0] - a[0], q[1] - a[1], q[2] - a[2]]);
    const v = (e[0][0] * (e[1][1] * e[2][2] - e[1][2] * e[2][1]) - e[0][1] * (e[1][0] * e[2][2] - e[1][2] * e[2][0]) + e[0][2] * (e[1][0] * e[2][1] - e[1][1] * e[2][0])) / 6;
    assert.ok(v > 0, `tet ${t / 4}`);
    volume += v;
  }
  assert.ok(p.length === 3 * PARTICLES_PER_BALL);
  assert.ok(Math.abs(volume - MESH.volume) < 1e-15);
  // The tets fill 93% of the nodes' sphere (flat faces inside a sphere)
  const sphere = (4 / 3) * Math.PI * NODE_RADIUS ** 3;
  assert.ok(volume > 0.9 * sphere && volume < sphere, `${volume / sphere}`);
  assert.ok(MESH.smallest > 0.1, `the smallest tet is ${MESH.smallest} of the largest`);
  const total = MESH.masses.reduce((a, b) => a + b, 0);
  assert.ok(Math.abs(total - MASS) < 1e-9 && Math.abs(MASS - 14.137) < 1e-3);
  assert.ok(MESH.masses.every((m) => m > 0));
});

test('the particle radius fits the mesh: no two particles of a ball press on each other at rest, and no face is open', () => {
  const rest = (2 - WORLD.particlePairMarginFraction) * RADIUS; // where two particles of colliding bodies rest
  const share = new Set<number>();
  for (let t = 0; t < MESH.tets.length; t += 4) for (let a = 0; a < 4; a++) for (let b = 0; b < 4; b++) share.add(MESH.tets[t + a] * 1000 + MESH.tets[t + b]);
  let closest = Infinity;
  for (let i = 0; i < PARTICLES_PER_BALL; i++) for (let j = i + 1; j < PARTICLES_PER_BALL; j++) if (!share.has(i * 1000 + j)) closest = Math.min(closest, distance(at(i), at(j)));
  assert.ok(closest > rest, `two particles sharing no tet are ${closest} m apart at rest, contact starts at ${rest}`);
  // Another ball's particle cannot be pressed through a face: every surface triangle's circumradius is under the rest distance
  const surface = tetSurface(MESH.tets);
  assert.equal(surface.triangles.length / 3, 12 * BALL.cells ** 2);
  let widest = 0;
  for (let t = 0; t < surface.triangles.length; t += 3) {
    const [a, b, c] = [0, 1, 2].map((k) => at(surface.triangles[t + k]));
    const [la, lb, lc] = [distance(b, c), distance(a, c), distance(a, b)];
    const h = (la + lb + lc) / 2;
    widest = Math.max(widest, (la * lb * lc) / (4 * Math.sqrt(h * (h - la) * (h - lb) * (h - lc))));
  }
  assert.ok(widest < rest, `a face's corners are up to ${widest} m from its middle, contact starts at ${rest}`);
});

test('the scale control: one ball is NeDO\'s scene, more are poured into a box that holds them', () => {
  assert.equal(START, 1);
  assert.equal(COUNTS[0], 1);
  assert.ok(COUNTS[COUNTS.length - 1] >= 200, 'hundreds');
  for (const count of COUNTS) {
    const l = layout(count);
    assert.ok(l.perWave * l.waves >= count);
    assert.equal(worldOptions(count).maxParticles, count * PARTICLES_PER_BALL);
    if (count > 1) assert.ok(POUR.pitch - 2 * POUR.jitter > BALL.diameter, 'a wave\'s balls start apart');
    // The heap stays under the box's rim even if no ball squashed (random close packing, 0.64)
    if (count > 1) assert.ok((count * (4 / 3) * Math.PI * (BALL.diameter / 2) ** 3) / 0.64 / l.inner ** 2 < POUR.height, `${count}`);
  }
  assert.deepEqual(ballMesh(2).positions.length, 3 * 27);
});
