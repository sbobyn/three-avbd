// STE-3288 (2026-12-10): BodyOptions.minContactImpulse, the host-side begin-impulse threshold on contact events
// (docs/COVERAGE.md §4, cheap gap 3). The GPU test (tests-gpu/contact-min-impulse.gpu.test.ts) drops boxes; these
// check the filter and the option's validation without a device.

import assert from 'node:assert/strict';
import test from 'node:test';
import { ImpactFilter } from '../src/lib/contacts.ts';
import { checkBodyMaterial, checkMinContactImpulse } from '../src/lib/world-validation.ts';

const body = (reportContacts: boolean, minContactImpulse: number) => ({ reportContacts, minContactImpulse });

test('ImpactFilter.threshold: the lower threshold of the bodies that report, 0 when neither does', () => {
  assert.equal(ImpactFilter.threshold(body(true, 2), body(false, 0)), 2, 'only a reports: its threshold');
  assert.equal(ImpactFilter.threshold(body(false, 0), body(true, 3)), 3, 'only b reports: its threshold');
  assert.equal(ImpactFilter.threshold(body(true, 2), body(true, 0.5)), 0.5, 'both report: either one lets it through');
  assert.equal(ImpactFilter.threshold(body(false, 2), body(false, 3)), 0, 'neither reports any more: delivered as before');
  assert.equal(ImpactFilter.threshold(body(true, 0), body(false, 9)), 0, "a non-reporting partner's threshold is ignored");
});

test('ImpactFilter: a soft begin is held back with its end; a hard one and its end pass', () => {
  const f = new ImpactFilter();
  assert.equal(f.holdsBegin(7, 3, 0.2, 1), true, 'a tap under 1 N·s is held back');
  assert.equal(f.held, 1);
  assert.equal(f.holdsBegin(9, 3, 5, 1), false, 'a 5 N·s landing passes');
  assert.equal(f.holdsBegin(9, 4, 1, 1), false, 'at the threshold exactly: delivered');
  assert.equal(f.holdsEnd(9, 3), false, "the landing's end passes");
  assert.equal(f.holdsEnd(3, 7), false, 'pairs are keyed in the events\' order');
  assert.equal(f.holdsEnd(7, 3), true, "the tap's end is held back");
  assert.equal(f.held, 0, 'and the pair forgotten');
  assert.equal(f.holdsEnd(7, 3), false, 'a later end of the pair (after a reported begin) passes');
});

test('ImpactFilter: the default threshold 0 holds nothing back, a zero-impulse begin (a sensor) included', () => {
  const f = new ImpactFilter();
  assert.equal(f.holdsBegin(1, 0, 0, 0), false);
  assert.equal(f.holdsBegin(2, 0, 1e-30, 0), false);
  assert.equal(f.held, 0);
  f.holdsBegin(3, 0, 0, 1);
  f.clear();
  assert.equal(f.held, 0, 'clear forgets held pairs (World.restore)');
});

test('minContactImpulse: finite and at least 0', () => {
  for (const ok of [0, 0.5, 1e6]) assert.equal(checkMinContactImpulse(ok, 'test'), ok);
  for (const bad of [-1, -0.001, NaN, Infinity, '1', null, undefined]) {
    assert.throws(() => checkMinContactImpulse(bad, 'addBox'), /addBox: minContactImpulse must be finite and at least 0/, String(bad));
  }
  assert.doesNotThrow(() => checkBodyMaterial({ minContactImpulse: 2 }, 'addBox'));
  assert.doesNotThrow(() => checkBodyMaterial({}, 'addBox'), 'absent: the default');
  assert.throws(() => checkBodyMaterial({ minContactImpulse: -2 }, 'addBox'), RangeError);
});
