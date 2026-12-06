// STE-3772 (2026-12-06): World.save writes the pair sets, the held slots and CCD's pending sets in one form
// (ContactWatch.canonicalSets). They are hash tables filled by compare-and-exchange, so two pairs with one home slot
// land in either order by thread timing (tests-gpu/contact-set-collisions.gpu.test.ts measures it on the GPU).

import assert from 'node:assert/strict';
import test from 'node:test';
import { ContactWatch } from '../src/lib/contacts.ts';

/** The sets' hashing (HASH_WGSL and `insert` in src/lib/contacts.ts). */
const hash32 = (x0: number): number => {
  let x = x0 >>> 0;
  x = Math.imul(x ^ (x >>> 16), 0x7feb352d) >>> 0;
  x = Math.imul(x ^ (x >>> 15), 0x846ca68b) >>> 0;
  return (x ^ (x >>> 16)) >>> 0;
};
const SLOTS = 64, MASK = SLOTS - 1, HEAD = 4;
const home = (a: number, b: number) => hash32((Math.imul(a, 0x9e3779b1) ^ hash32(b)) >>> 0) & MASK;

interface Pair { a: number; b: number; held: [number, number]; push: number }
/** The three sections with `pairs` inserted in the given order into the set at `half` (as the passes insert them). */
function sections(pairs: Pair[], half: number, stale = 0) {
  const sets = new Uint32Array(HEAD + 4 * SLOTS), held = new Uint32Array(4 * SLOTS).fill(stale), pending = new Uint32Array(8 * SLOTS);
  sets.set([3, 0, 0, 0]);
  for (const p of pairs) {
    let h = home(p.a, p.b);
    while (sets[HEAD + 2 * (half * SLOTS + h)] !== 0) h = (h + 1) & MASK;
    sets.set([p.a + 1, p.b], HEAD + 2 * (half * SLOTS + h));
    held.set(p.held, 2 * (half * SLOTS + h));
    let g = home(p.a, p.b);
    while (pending[4 * (half * SLOTS + g)] !== 0) g = (g + 1) & MASK;
    pending.set([p.a + 1, p.b, new Uint32Array(new Float32Array([p.push]).buffer)[0], 0], 4 * (half * SLOTS + g));
  }
  return { sets: new Uint8Array(sets.buffer), held: new Uint8Array(held.buffer), pending: new Uint8Array(pending.buffer) };
}
/** Pairs (a, 1) that share a home slot: the first chain of three among a = 2, 3, ... */
function chain(): Pair[] {
  const homes = new Map<number, number[]>();
  for (let a = 2; ; a++) {
    const list = [...(homes.get(home(a, 1)) ?? []), a];
    homes.set(home(a, 1), list);
    if (list.length === 3) return list.map((x, k) => ({ a: x, b: 1, held: [x - 1, 0], push: 0.25 * (k + 1) }));
  }
}
/** The pair is found from its home slot before an empty one, and the words beside it are its own. */
function found(s: ReturnType<typeof sections>, half: number, p: Pair): boolean {
  const sets = new Uint32Array(s.sets.slice().buffer), held = new Uint32Array(s.held.slice().buffer), pending = new Uint32Array(s.pending.slice().buffer);
  let ok = false;
  for (let h = home(p.a, p.b), n = 0; n < SLOTS && sets[HEAD + 2 * (half * SLOTS + h)] !== 0; h = (h + 1) & MASK, n++) {
    const at = HEAD + 2 * (half * SLOTS + h);
    if (sets[at] === p.a + 1 && sets[at + 1] === p.b) ok = held[2 * (half * SLOTS + h)] === p.held[0] && held[2 * (half * SLOTS + h) + 1] === p.held[1];
  }
  let push = false;
  for (let h = home(p.a, p.b), n = 0; n < SLOTS && pending[4 * (half * SLOTS + h)] !== 0; h = (h + 1) & MASK, n++) {
    const at = 4 * (half * SLOTS + h);
    if (pending[at] === p.a + 1 && pending[at + 1] === p.b) push = new Float32Array(pending.buffer, 4 * (at + 2), 1)[0] === p.push;
  }
  return ok && push;
}
const canonical = (s: ReturnType<typeof sections>) => ContactWatch.canonicalSets(s.sets, s.held, s.pending) as ReturnType<typeof sections>;

test('canonicalSets: three pairs with one home slot, inserted in any order, give one form of each section', () => {
  const pairs = chain();
  assert.equal(new Set(pairs.map((p) => home(p.a, p.b))).size, 1, 'one home slot');
  const orders = [[0, 1, 2], [0, 2, 1], [1, 0, 2], [1, 2, 0], [2, 0, 1], [2, 1, 0]].map((o) => o.map((k) => pairs[k]));
  for (const half of [0, 1]) {
    const stored = orders.map((o) => sections(o, half));
    assert.notDeepEqual(stored[0].sets, stored[5].sets, 'as stored, the sections differ');
    const forms = stored.map(canonical);
    for (const f of forms) {
      assert.deepEqual(f, forms[0]);
      for (const p of pairs) assert.ok(found(f, half, p), `pair ${p.a} is found, with its held slots and its push`);
    }
    assert.deepEqual(canonical(forms[0]), forms[0], 'a form is its own form');
  }
});

test('canonicalSets: the head words are kept, words beside an empty slot are zeroed, absent sections stay absent, the input is not changed', () => {
  const pairs = chain();
  const a = sections(pairs, 0, 7), b = sections(pairs, 0, 9);
  const copy = { sets: a.sets.slice(), held: a.held.slice(), pending: a.pending.slice() };
  const fa = canonical(a), fb = canonical(b);
  assert.deepEqual(fa, fb, 'stale held words beside empty slots do not show');
  assert.deepEqual(a, copy, 'the input is not changed');
  assert.deepEqual([...new Uint32Array(fa.sets.slice(0, 16).buffer)], [3, 0, 0, 0]);
  const alone = ContactWatch.canonicalSets(a.sets, null, null);
  assert.deepEqual(alone.sets, fa.sets);
  assert.equal(alone.held, null);
  assert.equal(alone.pending, null);
});

test('canonicalSets: a pair stored twice (two manifolds of one pair) stays twice', () => {
  const [p] = chain();
  const twice = canonical(sections([p, { ...p, push: 2 }], 1));
  const sets = new Uint32Array(twice.sets.slice().buffer);
  let n = 0;
  for (let h = 0; h < SLOTS; h++) if (sets[HEAD + 2 * (SLOTS + h)] === p.a + 1) n++;
  assert.equal(n, 2);
});
