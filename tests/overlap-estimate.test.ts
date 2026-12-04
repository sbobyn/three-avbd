// The overlapping-pair estimate that sizes contact storage for a batch of bodies before its first
// step (src/avbd3d/gpu/overlap-estimate.ts, STE-3695): exact for small batches against a brute-force
// count over every pair, and within a few per cent when it samples a large uniform batch.
import assert from 'node:assert/strict';
import { test } from 'node:test';
import { estimateOverlaps, type OverlapBody } from '../src/avbd3d/gpu/overlap-estimate.ts';

interface Body extends OverlapBody { sphere?: boolean }
const box = (p: number[], s = [1, 1, 1], mass = 1, q = [0, 0, 0, 1]): Body => ({ positionLin: p, positionAng: q, size: s, radius: Math.hypot(s[0], s[1], s[2]) / 2, mass });
const ball = (p: number[], r: number, mass = 1, particle = false): Body => ({ positionLin: p, positionAng: [0, 0, 0, 1], size: [2 * r, 2 * r, 2 * r], radius: r, mass, particle, sphere: true });
const round = (b: Body) => !!(b.sphere || b.particle);

/** Every pair, the same two tests: the reference for the grid's and the sampling's bookkeeping. */
function brute(bodies: Body[]): number {
  const half = bodies.map((b) => {
    if (round(b)) return [b.radius, b.radius, b.radius];
    const [x, y, z, w] = b.positionAng as number[];
    const R = [[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]];
    return R.map((row) => 0.5 * row.reduce((a, r, k) => a + Math.abs(r) * b.size[k], 0));
  });
  let n = 0;
  for (let i = 0; i < bodies.length; i++)
    for (let j = 0; j < i; j++) {
      const a = bodies[i], b = bodies[j];
      if ((a.mass <= 0 && b.mass <= 0) || (a.particle && b.particle)) continue;
      const d = [0, 1, 2].map((k) => a.positionLin[k] - b.positionLin[k]);
      if (d.some((x, k) => Math.abs(x) > half[i][k] + half[j][k])) continue;
      if (d[0] ** 2 + d[1] ** 2 + d[2] ** 2 <= (a.radius + b.radius) ** 2) n++;
    }
  return n;
}

test('overlap estimate: pairs of bodies, fixed and particle pairs excluded', () => {
  assert.equal(estimateOverlaps([box([0, 0, 0]), box([0.99, 0, 0])], round), 1);
  assert.equal(estimateOverlaps([box([0, 0, 0]), box([1.2, 0, 0])], round), 0);
  assert.equal(estimateOverlaps([box([0, 0, 0], [1, 1, 1], 0), box([0.5, 0, 0], [1, 1, 1], 0)], round), 0, 'two fixed bodies');
  assert.equal(estimateOverlaps([ball([0, 0, 0], 0.5, 1, true), ball([0.5, 0, 0], 0.5, 1, true)], round), 0, 'two particles');
  assert.equal(estimateOverlaps([ball([0, 0, 0], 0.5, 1, true), box([0.5, 0, 0])], round), 1, 'a particle and a box');
  // A box turned 45° about y reaches √2/2 along x
  const turned = [0, Math.sin(Math.PI / 8), 0, Math.cos(Math.PI / 8)];
  assert.equal(estimateOverlaps([box([0, 0, 0], [1, 1, 1], 1, turned), box([1.15, 0, 0])], round), 1);
  assert.equal(estimateOverlaps([box([0, 0, 0]), box([1.15, 0, 0])], round), 0);
});

test('overlap estimate: exact against every pair for a stacked field, a jumble and a large floor', () => {
  // Columns of blocks resting 1 cm into each other on a floor (the floor is a large body, tested against all)
  const field: Body[] = [box([0, -0.5, 0], [40, 1, 40], 0)];
  for (let i = 0; i < 6; i++) for (let j = 0; j < 6; j++) for (let k = 0; k < 4; k++) field.push(box([i * 0.4, 0.2 + k * 0.39, j * 0.4], [0.4, 0.4, 0.4]));
  // A seeded jumble of turned boxes and spheres of mixed sizes
  let seed = 7;
  const rand = () => ((seed = (seed * 16807) % 2147483647) / 2147483647);
  const jumble: Body[] = [];
  for (let i = 0; i < 600; i++) {
    const p = [rand() * 8, rand() * 8, rand() * 8];
    if (i % 3 === 0) jumble.push(ball(p, 0.2 + rand() * 0.4));
    else {
      const a = rand() * Math.PI;
      jumble.push(box(p, [0.3 + rand(), 0.3 + rand() * 0.5, 0.3 + rand()], i % 17 === 0 ? 0 : 1, [Math.sin(a) * 0.6, Math.sin(a) * 0.8, 0, Math.cos(a)]));
    }
  }
  jumble.push(box([4, -1, 4], [30, 2, 30], 0), ball([4, 4, 4], 3));
  for (const [name, bodies] of [['field', field], ['jumble', jumble]] as const) {
    const exact = brute(bodies);
    assert.ok(exact > 0);
    assert.equal(estimateOverlaps(bodies, round), exact, name);
  }
});

test('overlap estimate: a large lattice is sampled to within 3% of its pairs', () => {
  const bodies: Body[] = [box([0, -0.5, 0], [200, 1, 200], 0)];
  const side = 40;
  for (let i = 0; i < side; i++) for (let j = 0; j < side; j++) for (let k = 0; k < side; k++) bodies.push(box([i * 0.98, 0.5 + k * 0.98, j * 0.98]));
  const exact = estimateOverlaps(bodies, round, Infinity);
  const sampled = estimateOverlaps(bodies, round);
  assert.ok(exact > 3 * side ** 3, `${exact} pairs`);
  assert.ok(Math.abs(sampled - exact) <= 0.03 * exact, `sampled ${sampled}, exact ${exact}`);
});
