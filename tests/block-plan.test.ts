import assert from 'node:assert/strict';
import { test } from 'node:test';
import { planBlocks, type BlockPlan } from '../src/avbd3d/gpu/block-plan.ts';

// The block primal's plan (src/avbd3d/gpu/block-plan.ts; GpuSolverOptions.blockPrimal). What makes the kernel
// correct is checked here on the host: every coloured particle is in exactly one block's run for its colour, at its
// place in the colour's bucket (buckets hold a colour's particles in slot order), and no constraint joins two blocks
// of one block colour (those launch together). No graphics context.

const FIRST = 128;

/** The blocks of a plan: per block its block colour and, per colour, the run of the bucket (start, count). */
function blocksOf(plan: BlockPlan): { blockColor: number; runs: [number, number][] }[] {
  const out: { blockColor: number; runs: [number, number][] }[] = [];
  plan.starts.forEach((start, blockColor) => {
    for (let b = 0; b < plan.counts[blockColor]; b++) {
      const at = start + 2 * plan.colors * b;
      out.push({ blockColor, runs: Array.from({ length: plan.colors }, (_, c) => [plan.words[at + 2 * c], plan.words[at + 2 * c + 1]]) });
    }
  });
  return out;
}

/** Check a plan against its input; returns the block colours. */
function check(count: number, ends: Int32Array, colorOf: ArrayLike<number>, colors: number): number {
  const plan = planBlocks(FIRST, count, ends, colorOf, colors);
  assert.equal(plan.colors, colors);
  assert.equal(plan.words.length, 2 * colors * plan.counts.reduce((a, b) => a + b, 0));
  // The buckets, as colorScatter leaves them: a colour's particles in slot order
  const buckets: number[][] = Array.from({ length: colors }, () => []);
  for (let k = 0; k < count; k++) if (colorOf[k] < colors) buckets[colorOf[k]].push(k);
  const blockOf = new Int32Array(count).fill(-1);
  const blocks = blocksOf(plan);
  blocks.forEach((block, b) => {
    block.runs.forEach(([start, n], c) => {
      assert.ok(start + n <= buckets[c].length, 'a run stays inside its bucket');
      for (let k = start; k < start + n; k++) {
        assert.equal(blockOf[buckets[c][k]], -1, 'a particle is in one run only');
        blockOf[buckets[c][k]] = b;
      }
    });
  });
  for (let k = 0; k < count; k++) assert.equal(blockOf[k] >= 0, colorOf[k] < colors, `particle ${k}: in a block exactly when it has a colour`);
  // A block is a run of consecutive slots
  let last = -1;
  const seen = new Set<number>();
  for (let k = 0; k < count; k++) {
    const b = blockOf[k];
    if (b < 0 || b === last) continue;
    assert.ok(!seen.has(b), 'a block is one run of slots');
    seen.add(b);
    last = b;
  }
  // No constraint joins two blocks of one block colour
  for (let e = 0; e < ends.length; e += 4) {
    const mine = [...ends.subarray(e, e + 4)].filter((s) => s >= FIRST && s < FIRST + count && colorOf[s - FIRST] < colors).map((s) => blockOf[s - FIRST]);
    for (const x of mine) for (const y of mine) if (x !== y) assert.notEqual(blocks[x].blockColor, blocks[y].blockColor, 'blocks that share a constraint have different block colours');
  }
  return plan.starts.length;
}

/** A proper colouring, greedy in slot order (what the test needs; the solver's own is Jones-Plassmann). */
function greedy(count: number, ends: Int32Array, pinned: (k: number) => boolean): { colorOf: Uint8Array; colors: number } {
  const neighbours: Set<number>[] = Array.from({ length: count }, () => new Set<number>());
  for (let e = 0; e < ends.length; e += 4) {
    const mine = [...ends.subarray(e, e + 4)].filter((s) => s >= FIRST).map((s) => s - FIRST);
    for (const x of mine) for (const y of mine) if (x !== y) neighbours[x].add(y);
  }
  const colorOf = new Uint8Array(count).fill(255);
  let colors = 0;
  for (let k = 0; k < count; k++) {
    if (pinned(k)) continue;
    const taken = new Set<number>();
    for (const n of neighbours[k]) taken.add(colorOf[n]);
    let c = 0;
    while (taken.has(c)) c++;
    colorOf[k] = c;
    colors = Math.max(colors, c + 1);
  }
  return { colorOf, colors };
}

test('strands that share nothing are one block colour: one dispatch an iteration', () => {
  // 400 strands of 25 particles, each a chain with its root pinned (no colour), as the hair's guides are
  const strands = 400;
  const per = 25;
  const ends: number[] = [];
  for (let s = 0; s < strands; s++) for (let k = 0; k + 1 < per; k++) ends.push(FIRST + s * per + k, FIRST + s * per + k + 1, -1, -1);
  const { colorOf, colors } = greedy(strands * per, Int32Array.from(ends), (k) => k % per === 0);
  assert.equal(colors, 2);
  assert.equal(check(strands * per, Int32Array.from(ends), colorOf, colors), 1);
});

test('a tet mesh of columns: few block colours, and no two blocks of one colour share a tet', () => {
  // 8 x 24 columns of 25 particles, every cell of the grid a clique of its 8 corners (as overlapping tets make it)
  const [nx, ny, nz] = [8, 24, 25];
  const slot = (i: number, j: number, k: number) => FIRST + (i * ny + j) * nz + k;
  const ends: number[] = [];
  for (let i = 0; i + 1 < nx; i++) for (let j = 0; j + 1 < ny; j++) for (let k = 0; k + 1 < nz; k++) {
    const corners = [0, 1, 2, 3, 4, 5, 6, 7].map((c) => slot(i + (c & 1), j + ((c >> 1) & 1), k + (c >> 2)));
    // Eight tets a cell
    for (const [a, b, c, d] of [[0, 1, 2, 3], [4, 5, 6, 7], [0, 1, 4, 5], [2, 3, 6, 7], [0, 2, 4, 6], [1, 3, 5, 7], [0, 3, 5, 6], [1, 2, 4, 7]]) ends.push(corners[a], corners[b], corners[c], corners[d]);
  }
  const count = nx * ny * nz;
  const { colorOf, colors } = greedy(count, Int32Array.from(ends), (k) => k % nz === 0);
  assert.ok(colors >= 4, `${colors} colours`);
  const blockColours = check(count, Int32Array.from(ends), colorOf, colors);
  assert.ok(blockColours <= 6, `${blockColours} block colours`);
  console.log(`tet mesh of 8 x 24 columns: ${colors} colours, ${blockColours} block colours`);
});

test('random graphs: every plan is valid, and the same input gives the same plan', () => {
  let seed = 12345;
  const random = () => ((seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0) / 2 ** 32);
  for (let round = 0; round < 40; round++) {
    const count = 1 + Math.floor(random() * 3000);
    const reach = 1 + Math.floor(random() * 200);
    const ends: number[] = [];
    const constraints = Math.floor(random() * 3 * count);
    for (let e = 0; e < constraints; e++) {
      const a = Math.floor(random() * count);
      const four = random() < 0.3;
      const pick = () => (random() < 0.05 ? 3 : FIRST + Math.min(count - 1, a + Math.floor(random() * reach)));
      ends.push(FIRST + a, pick(), four ? pick() : -1, four ? pick() : -1);
    }
    const table = Int32Array.from(ends);
    const { colorOf, colors } = greedy(count, table, () => random() < 0.1);
    if (colors === 0) continue;
    check(count, table, colorOf, colors);
    assert.deepEqual(planBlocks(FIRST, count, table, colorOf, colors), planBlocks(FIRST, count, table, colorOf, colors));
  }
});
