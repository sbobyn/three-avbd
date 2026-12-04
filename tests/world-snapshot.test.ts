// The World snapshot format (STE-3347, src/lib/snapshot.ts): checks, the byte encoding and its
// failures, without a GPU. World.save and World.restore themselves: tests-gpu/world-snapshot.gpu.test.ts.
import assert from 'node:assert/strict';
import { test } from 'node:test';
import { checkSnapshot, decodeSnapshot, encodeSnapshot, Fingerprint, SNAPSHOT_FORMAT, SNAPSHOT_VERSION, WorldSnapshotError, type WorldSnapshot } from '../src/lib/snapshot.ts';

function sample(): WorldSnapshot {
  const a = Uint8Array.from({ length: 13 }, (_, i) => i * 7);
  const b = new Uint8Array(new Float32Array([1.5, -0, Infinity, 3]).buffer);
  return {
    format: SNAPSHOT_FORMAT,
    version: SNAPSHOT_VERSION,
    header: {
      fingerprint: '0123456789abcdef',
      structure: { slots: 2, bodies: 2, joints: 0, maxBodies: 8 },
      world: { steps: 3, params: { up: [-0, 1, -0], limit: Infinity, low: -Infinity, nan: NaN } } as never,
      solver: { tailBodies: null } as never,
      sections: [{ name: 'a', bytes: a.byteLength }, { name: 'b', bytes: b.byteLength, ranges: [[0, 8], [64, 8]] }, { name: 'empty', bytes: 0 }],
    },
    sections: { a, b, empty: new Uint8Array(0) },
  };
}

test('snapshot bytes: encode then decode gives the snapshot back, -0, ±Infinity and NaN included', () => {
  const s = sample();
  const bytes = encodeSnapshot(s);
  assert.equal(bytes.byteLength % 4, 0);
  const back = decodeSnapshot(bytes);
  assert.deepEqual(back, s);
  const up = (back.header.world as unknown as { params: { up: number[] } }).params.up;
  assert.ok(Object.is(up[0], -0) && Object.is(up[2], -0));
  // A view into a larger buffer decodes the same; the sections are copies
  const padded = new Uint8Array(bytes.byteLength + 8);
  padded.set(bytes, 4);
  const viewed = decodeSnapshot(padded.subarray(4, 4 + bytes.byteLength));
  assert.deepEqual(viewed, s);
  padded.fill(0);
  assert.deepEqual(viewed.sections.a, s.sections.a);
  // structuredClone keeps it whole
  assert.deepEqual(structuredClone(s), s);
});

test('snapshot bytes: every truncation, a trailing byte, another version or no magic throws WorldSnapshotError', () => {
  const bytes = encodeSnapshot(sample());
  for (let n = 0; n < bytes.byteLength; n++) assert.throws(() => decodeSnapshot(bytes.subarray(0, n)), WorldSnapshotError, `cut at ${n}`);
  const longer = new Uint8Array(bytes.byteLength + 4);
  longer.set(bytes);
  assert.throws(() => decodeSnapshot(longer), /bytes past the last section/);
  const other = bytes.slice();
  // Version 1 (every buffer whole, before 2026-12-04's ranges) and any later one are refused, by number
  for (const v of [1, SNAPSHOT_VERSION + 1]) {
    new DataView(other.buffer).setUint32(8, v, true);
    assert.throws(() => decodeSnapshot(other), new RegExp(`version ${v} is not supported \\(this build reads version ${SNAPSHOT_VERSION} only`));
  }
  const magic = bytes.slice();
  magic[0] = 0;
  assert.throws(() => decodeSnapshot(magic), /no AVBDSNAP header/);
});

test('snapshot check: format, version, a missing, resized or unlisted section are refused', () => {
  const s = sample();
  assert.equal(checkSnapshot(s), s);
  const bad = (change: (s: WorldSnapshot) => unknown, pattern: RegExp) => {
    const t = structuredClone(s);
    change(t);
    assert.throws(() => checkSnapshot(t), (e: Error) => e instanceof WorldSnapshotError && pattern.test(e.message));
  };
  bad((t) => { (t as { format: string }).format = 'other'; }, /format/);
  bad((t) => { t.version = 0; }, /version 0 is not supported/);
  bad((t) => { delete t.sections.a; }, /section a is missing/);
  bad((t) => { t.sections.a = t.sections.a.subarray(1); }, /truncated or altered/);
  bad((t) => { t.sections.extra = new Uint8Array(4); }, /section extra is not in the header/);
  bad((t) => { t.header.sections.push(t.header.sections[0]); }, /listed twice/);
  bad((t) => { t.header.sections[1].ranges = [[0, 8], [4, 8]]; }, /not overlapping/);
  bad((t) => { t.header.sections[1].ranges = [[0, 8], [66, 8]]; }, /4-byte aligned/);
  bad((t) => { t.header.sections[1].ranges = [[0, 8], [64, 4]]; }, /ranges hold 12 bytes, not 16/);
  assert.throws(() => checkSnapshot(null), WorldSnapshotError);
});

test('fingerprint: order and content both count', () => {
  const f = (...parts: string[]) => parts.reduce((h, p) => h.add(p), new Fingerprint()).digest();
  assert.equal(f('a', 'b'), f('a', 'b'));
  assert.notEqual(f('a', 'b'), f('b', 'a'));
  assert.notEqual(f('ab'), f('a', 'b'));
  assert.match(f('x'), /^[0-9a-f]{16}$/);
});
