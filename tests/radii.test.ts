import assert from 'node:assert/strict';
import { test } from 'node:test';
import { LARGE_FACTOR, MAX_LARGE, fineLevel, largestSmall, select } from '../src/avbd3d/gpu/radii.ts';

/** The classification as it was, by sorting: what selection must reproduce exactly. */
function bySort(radii: number[]): number {
  const sorted = [...radii].sort((x, y) => x - y);
  const n = sorted.length;
  const median = n > 0 ? sorted[n >> 1] : 1;
  let maxSmall = 0;
  for (const r of sorted) if (r <= LARGE_FACTOR * median) maxSmall = Math.max(maxSmall, r);
  if (n > MAX_LARGE) maxSmall = Math.max(maxSmall, sorted[n - MAX_LARGE - 1]);
  return maxSmall;
}

/** A deterministic generator (mulberry32). */
function random(seed: number): () => number {
  return () => {
    seed = (seed + 0x6d2b79f5) | 0;
    let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

test('select finds each order statistic, runs of equal values included', () => {
  const rand = random(1);
  for (const n of [1, 2, 3, 10, 257]) {
    const values = Array.from({ length: n }, () => Math.floor(rand() * 5));
    const sorted = [...values].sort((x, y) => x - y);
    for (let k = 0; k < n; k++) assert.equal(select(Float64Array.from(values), k), sorted[k], `n ${n}, k ${k}`);
  }
});

test('largestSmall matches the sort-based classification', () => {
  const rand = random(2);
  const cases: number[][] = [
    [],
    [0.5],
    // A city: one voxel radius, a ground body, a few large sections
    [...Array.from({ length: 5000 }, () => 0.2165), 2000, ...Array.from({ length: 40 }, () => 1 + rand() * 6)],
    // Past MAX_LARGE large bodies: the largest left sizes the cells
    [...Array.from({ length: 3000 }, () => 0.2165), ...Array.from({ length: 90 }, () => 1 + rand() * 6)],
    // Mixed sizes, fewer bodies than MAX_LARGE
    Array.from({ length: 40 }, () => 0.1 + rand()),
    Array.from({ length: 20000 }, () => 0.05 + rand() * rand() * 3),
  ];
  for (const [i, radii] of cases.entries()) assert.equal(largestSmall(Float64Array.from(radii)), bySort(radii), `case ${i}`);
});

/** The fine level as uploadStatics picks it: `bodies` [radius, moving], the cells sized by largestSmall of all. */
function level(bodies: [number, boolean][], rule?: 'largest' | 'median'): number {
  const radii = Float64Array.from(bodies, ([r]) => r);
  const maxSmall = largestSmall(radii.slice());
  return fineLevel(radii, Float64Array.from(bodies.filter(([, m]) => m), ([r]) => r), maxSmall, rule);
}
const many = (n: number, r: number | (() => number), moving = true): [number, boolean][] => Array.from({ length: n }, () => [typeof r === 'number' ? r : r(), moving]);

test("fineLevel 'largest' is the rule uploadStatics had inline (2026-12-05)", () => {
  // As it was: target min(maxSmall, LARGE_FACTOR × largestSmall(moving)), the largest radius up to it, split when twice it is below maxSmall
  const inline = (bodies: [number, boolean][]) => {
    const radii = bodies.map(([r]) => r);
    const maxSmall = largestSmall(Float64Array.from(radii));
    const moving = Float64Array.from(bodies.filter(([, m]) => m), ([r]) => r);
    const target = moving.length ? Math.min(maxSmall, LARGE_FACTOR * largestSmall(moving)) : maxSmall;
    let fine = 0;
    for (const r of radii) if (r <= target) fine = Math.max(fine, r);
    return fine > 0 && fine * 2 < maxSmall ? fine : 0;
  };
  const rand = random(3);
  const cases: [number, boolean][][] = [
    [],
    many(10, 0.5, false),
    [[2000, false], ...many(1000, 0.35), ...many(160, 3.5, false)],
    [[2000, false], ...many(1500, () => 0.3 + rand() * 0.2), ...many(150, () => 1.5 + rand())],
    Array.from({ length: 3000 }, (): [number, boolean] => [0.05 + rand() * rand() * 3, rand() < 0.7]),
  ];
  for (const [i, bodies] of cases.entries()) {
    assert.equal(level(bodies), inline(bodies), `case ${i}`);
    assert.equal(level(bodies, 'largest'), level(bodies), `case ${i}`);
  }
});

test("fineLevel 'median': the fine level from the median moving radius, or none", () => {
  const ground: [number, boolean] = [2000, false];
  // Many small, more than MAX_LARGE large movers (a building's collapse): the default keeps one level, the median splits at the small
  const collapse = [ground, ...many(1800, 0.43), ...many(MAX_LARGE + 8, 2.83)];
  assert.equal(level(collapse), 0);
  assert.equal(level(collapse, 'median'), 0.43);
  // A few small among many large: the median is a large one, no useful split, the default's levels
  const fewSmall = [ground, ...many(20, 0.2), ...many(500, 2)];
  assert.equal(level(fewSmall, 'median'), 0);
  assert.equal(level(fewSmall, 'median'), level(fewSmall));
  // Half and half: the median is the larger size, no split; with the small ones one more, they are the fine level
  const half = [ground, ...many(400, 0.25), ...many(400, 2)];
  assert.equal(level(half, 'median'), 0);
  assert.equal(level([[0.25, true], ...half], 'median'), 0.25);
  // A continuous spread: the fine level is the largest radius up to twice the median, under half the cells' largest
  const rand = random(4);
  const spread = [ground, ...many(2000, () => 0.1 + 2.9 * rand() ** 3)];
  const moving = Float64Array.from(spread.slice(1), ([r]) => r);
  const median = select(moving, moving.length >> 1);
  const fine = level(spread, 'median');
  assert.ok(fine > 0 && fine <= LARGE_FACTOR * median && 2 * fine < largestSmall(Float64Array.from(spread, ([r]) => r)), `spread: ${fine}`);
  assert.ok(spread.every(([r]) => r <= fine || r > LARGE_FACTOR * median), 'spread: every radius up to the bound is fine');
  // Particles outnumbering rigid bodies (cloth among boxes): the particles alone are the fine level; with MAX_LARGE
  // boxes or fewer they are large and the particles size the one level already
  const cloth = [ground, ...many(4000, 0.02), ...many(100, 0.5)];
  assert.equal(level(cloth), 0);
  assert.equal(level(cloth, 'median'), 0.02);
  assert.equal(level([ground, ...many(4000, 0.02), ...many(30, 0.5)], 'median'), 0);
  // Fixed bodies are not in the median: many small fixed pieces under large movers make no fine level
  const fixedSmall = [ground, ...many(2000, 0.2, false), ...many(100, 2)];
  assert.equal(level(fixedSmall, 'median'), 0);
});
