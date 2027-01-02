// STE-4519. Keep the measured G7 controls. There is no timing or replay
// qualification here. Each test window uses every body pose at 60 Hz.
import assert from 'node:assert/strict';
import { PILE_FRACTION, tracePile } from '../tools/pile-load.ts';
import { AVBD_CONFIGS } from '../tools/qualification-core.ts';
import { LIMITS } from '../tools/stability-core.ts';
import { gpuTest } from './device.ts';

gpuTest('rigid margins bound G7 sphere pile depth while preserving the small-margin control', async device => {
  const cap = { rigidMarginFraction: PILE_FRACTION };
  const a = await tracePile(device, AVBD_CONFIGS.A.margin);
  const controls = [a.first120.witness, a.full.witness];
  const b = await tracePile(device, AVBD_CONFIGS.B.margin, {}, controls);
  const limited = await tracePile(device, AVBD_CONFIGS.A.margin, cap, controls);
  const paired = await tracePile(device, AVBD_CONFIGS.B.margin, cap, [limited.first120.witness, limited.full.witness]);
  for (const [config, row] of Object.entries({ a, b, limited, paired })) {
    console.log('pile', config, JSON.stringify(row));
  }
  for (const window of ['first120', 'full'] as const) {
    // Preserve the failing 10 mm control as a discriminating case.
    assert.ok(a[window].failed.includes('pairFraction'));
    assert.equal(a[window].unknown.length, 0);
    for (const run of [b, limited, paired]) {
      assert.equal(run[window].verdict, 'pass');
      assert.ok(run[window].floor.body !== null);
    }
    // Both thickness caps exceed 1 mm in this particular pile.
    assert.deepEqual(paired[window], b[window]);
  }
  for (const [i, w] of controls.entries()) {
    const at = limited.matches[i];
    assert.equal(at.step, w.step);
    assert.deepEqual(at.pair, w.pair);
    assert.ok(at.depthB > 0 && at.depthB <= LIMITS.pairFraction * w.scale);
    assert.ok(at.reduction > 0);
    assert.ok(b.matches[i].depthB <= LIMITS.pairFraction * w.scale);
  }
});
