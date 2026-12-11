// The sleep end module's 'auto' variants (STE-3332; src/avbd3d/gpu/sleeping.ts makeSleepEndWGSL): strictDepth and
// watch change only their own hunks, and absent, the text is what it was (tests/sleeping-gpu-host.test.ts pins the
// solver's whole log without them). checkSleepParams takes watch as a whole number of steps from 1 to 1024.

import assert from 'node:assert/strict';
import { test } from 'node:test';
import { checkSleepParams, H_DECIDE, H_NOMINEES, H_TALLY_DT, H_TALLY_W, HEADER_WORDS, makeSleepEndWGSL } from '../src/avbd3d/gpu/sleeping.ts';
import { defaultSleep } from '../src/avbd3d/ref/sleep.ts';

const n = 64;
const plain = makeSleepEndWGSL(n);

test("sleep end module: strictDepth adds only its keep test, watch only its words, timers and count", () => {
  assert.equal(makeSleepEndWGSL(n, false, false, false), plain);
  const strict = makeSleepEndWGSL(n, false, true);
  assert.equal(strict.replace(' || (s & S_DEEP) != 0u', ''), plain);
  const watch = makeSleepEndWGSL(n, false, false, true);
  const undone = watch
    .replace(`const H_NOMINEES = ${H_NOMINEES}u;\nconst H_TALLY_DT = ${H_TALLY_DT}u;\nconst H_TALLY_W = ${H_TALLY_W}u;\nconst H_DECIDE = ${H_DECIDE}u;\n`, '')
    .replace('    st(H_NOMINEES, 0u);\n', '')
    .replace('ldf(H_TALLY_W)', 'ldf(H_SMOOTH)')
    .replace('ldf(H_TALLY_DT)', 'params.dt')
    .replace('  if (ld(H_DECIDE) == 0u) {\n    atomicAdd(&sleep[H_NOMINEES], 1u);\n    return;\n  }\n', '');
  assert.equal(undone, plain);
  assert.equal(makeSleepEndWGSL(n, false, true, true).replace(' || (s & S_DEEP) != 0u', ''), watch);
  // Header words: the counter among the counters, the host's among the host-written, all inside the header
  assert.ok(H_NOMINEES < 32 && H_TALLY_DT >= 32 && H_DECIDE < HEADER_WORDS);
});

test('checkSleepParams: watch is a whole number of steps from 1 to 1024', () => {
  assert.equal(checkSleepParams({ ...defaultSleep(), watch: 8 }, 'test').watch, 8);
  assert.equal('watch' in checkSleepParams(defaultSleep(), 'test'), false);
  for (const bad of [0, 1.5, 1025, -1, Number.NaN, '8']) assert.throws(() => checkSleepParams({ ...defaultSleep(), watch: bad }, 'test'), /sleep\.watch is a whole number/);
});
