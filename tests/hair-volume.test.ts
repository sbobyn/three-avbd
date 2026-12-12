import assert from 'node:assert/strict';
import { test } from 'node:test';
import { volumeLinks } from '../examples/hair-volume.ts';

test('volume preserves narrow ties and limits the guide width as density rises', () => {
  const gap = (guides: number, spacing: number) => {
    const rest = new Float32Array(guides * 3 * 3);
    rest[9] = spacing;
    return volumeLinks(rest, 3, [[0, 1]])[1];
  };
  const tied = gap(500, .001);
  assert.ok(tied > 0 && tied < .001);
  assert.ok(gap(500, .02) > gap(2000, .02));
  assert.ok(gap(2000, .02) > gap(20000, .02));
});

test('bounded volume neighbourhoods retain both ends of each accepted contact', () => {
  const n = 20, rest = new Float32Array(n * 9);
  for (let i = 0; i < n; i++) rest[9 * i] = .001 * i;
  const links = volumeLinks(rest, 3, Array.from({ length: n - 1 }, (_, i) => [0, i + 1]));
  const stride = links.length / n;
  let active = 0;
  for (let i = 1; i < n; i++) {
    const gap = links[i * stride + 1];
    if (gap === 0) continue;
    assert.equal(links[i * stride], 0);
    assert.equal(links[2 * active], i);
    assert.equal(links[2 * active + 1], gap);
    active++;
  }
  assert.ok(active > 0 && active < n - 1);
});
