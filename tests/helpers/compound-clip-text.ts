// STE-4444. Keep the pre-existing terrain shader pins, including everything around the new clip bits.
import assert from 'node:assert/strict';

export function beforeExactClips(code: string): string {
  if (!code.includes('fn repackHullFeature(')) return code;
  const group = '  let group = select(0u, 134217728u, p >= 32u) | select(0u, 131072u, p >= 48u);\n';
  assert.ok(code.includes(group) && code.includes('COMPOUND_HULL_FOLDED_BIT, 0u, exact) | group;'));
  return code.replace(group, '').replace('COMPOUND_HULL_FOLDED_BIT, 0u, exact) | group;', 'COMPOUND_HULL_FOLDED_BIT, 0u, exact);');
}
