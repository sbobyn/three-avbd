// STE-3772 (2026-12-06): World.save writes the contact events section in one form (ContactWatch.canonicalEvents). The
// steps append events with an atomic counter, so two events of one step are stored in either order, and records
// already read stay in the buffer; two runs of one simulation then saved sections that differed (docs/FINDINGS.md
// 2026-12-06, "`ccd` with sleep: a snapshot's contact events section").

import assert from 'node:assert/strict';
import test from 'node:test';
import { ContactWatch } from '../src/lib/contacts.ts';

/** A 12-word event record: type, bodies, step; point and impulse; normal. */
const record = (kind: number, a: number, b: number, step: number, impulse = 0): number[] => {
  const u = new Uint32Array(12);
  u.set([kind, a, b, step]);
  new Float32Array(u.buffer)[7] = impulse;
  return [...u];
};
const section = (records: number[][], capacity: number): Uint8Array => {
  const u = new Uint32Array(capacity * 12);
  records.forEach((r, k) => u.set(r, k * 12));
  return new Uint8Array(u.buffer);
};
const sets = (count: number): Uint8Array => new Uint8Array(new Uint32Array([count, 0, 0, 0, 7, 7]).buffer);

test('canonicalEvents: two events of one step stored in either order give one section', () => {
  const x = [record(2, 5, 4, 118), record(2, 11, 10, 118)], y = [x[1], x[0]];
  const a = ContactWatch.canonicalEvents(sets(2), section(x, 8)), b = ContactWatch.canonicalEvents(sets(2), section(y, 8));
  assert.deepEqual(a, b);
  assert.deepEqual(a, section(x, 8), 'by bodies within a step and type');
});

test('canonicalEvents: records already read (past the count) are zeroed, whatever they held', () => {
  const unread = [record(1, 3, 2, 40, 0.5)];
  const a = ContactWatch.canonicalEvents(sets(1), section([...unread, record(2, 5, 4, 118), record(2, 11, 10, 118)], 8));
  const b = ContactWatch.canonicalEvents(sets(1), section([...unread, record(2, 11, 10, 118)], 8));
  assert.deepEqual(a, b);
  assert.deepEqual(a, section(unread, 8));
  assert.deepEqual(ContactWatch.canonicalEvents(sets(0), section([record(2, 5, 4, 118)], 8)), section([], 8));
});

test('canonicalEvents: unread events keep every word; steps in order, begins before ends, then bodies; a count past the capacity is the capacity', () => {
  const stored = [record(2, 9, 1, 7), record(1, 9, 8, 7, 1.25), record(1, 2, 1, 7, 3), record(2, 4, 3, 6)];
  const want = [stored[3], stored[2], stored[1], stored[0]];
  assert.deepEqual(ContactWatch.canonicalEvents(sets(4), section(stored, 4)), section(want, 4));
  assert.deepEqual(ContactWatch.canonicalEvents(sets(9), section(stored, 4)), section(want, 4));
  const input = section(stored, 4), copy = input.slice();
  ContactWatch.canonicalEvents(sets(4), input);
  assert.deepEqual(input, copy, 'the input is not changed');
});
