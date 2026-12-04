// Count-based bounds on the two chaotic scenes (STE-3702; docs/FINDINGS.md 2026-12-04 "Count-based chaotic bounds"),
// in addition to their single-trajectory tests (tests-gpu/showcase-scale.gpu.test.ts, tests-gpu/hinges-scene.gpu.test.ts),
// which stay as they are. Runs with gravity scaled by 1 + (-1)^k k·1e-6 (./chaotic-counts.ts). The thresholds were set
// on runs k = 1..10 and confirmed on ten fresh runs k = 11..20 before this test was written (shipped: showcase mean 1.4
// bodies past the half width, at most 5, fewest stirred 43; stairs 5 hinges past 30°, 0 joints apart, median moving
// 2.05%, median fastest 3.27). A stairs run costs about 14 s in the gate (4.5 s alone), so the gate runs ten showcase
// runs and three stairs runs; `scripts/chaotic-bounds.ts stairs --from 11` runs all ten against the ten-run bounds.
// Bounds:
//   - showcase, k = 11..20: every run finite with at least 20 bodies stirred; pile bodies past the half width at most
//     4 a run on average and at most 8 in any run;
//   - stairs, k = 11..13 (the ten-run bounds scaled to three): at most 3 hinges ever 30° past a limit and at most 1
//     joint ever 0.1 m apart; the median run's moving share at most 2.5% and its fastest body under 10; every joint
//     holding and every body finite. Shipped there: 1 hinge, 0 apart, 2.05%, 2.08.

import assert from 'node:assert/strict';
import { gpuTest } from './device.ts';
import { median, type ShowcaseRun, showcaseRun, type StairsRun, stairsRun } from './chaotic-counts.ts';

const RUNS = Array.from({ length: 10 }, (_, i) => 11 + i);
const STAIRS_RUNS = [11, 12, 13];

gpuTest('the showcase with the ball, over ten perturbed runs: few bodies past the half width', async (device) => {
  const runs: ShowcaseRun[] = [];
  for (const k of RUNS) runs.push(await showcaseRun(device, k));
  const out = runs.map((r) => r.out);
  const mean = out.reduce((a, b) => a + b, 0) / runs.length;
  console.log(`showcase counts, k = 11-20: past the half width ${out.join(' ')} (mean ${mean.toFixed(2)}); fewest stirred ${Math.min(...runs.map((r) => r.stirred))}`);
  for (const [i, r] of runs.entries()) {
    assert.ok(r.finite, `run ${RUNS[i]}: a body is not finite`);
    assert.ok(r.stirred >= 20, `run ${RUNS[i]}: ${r.stirred} stirred`);
  }
  assert.ok(mean <= 4, `mean ${mean} past the half width`);
  assert.ok(Math.max(...out) <= 8, `a run with ${Math.max(...out)} past the half width`);
});

gpuTest('200 hinge ragdolls on stairs, over three perturbed runs: few overruns, none apart, settled', async (device) => {
  const runs: StairsRun[] = [];
  for (const k of STAIRS_RUNS) runs.push(await stairsRun(device, k));
  const overrun = runs.reduce((a, r) => a + r.overrun, 0), apart = runs.reduce((a, r) => a + r.apart, 0);
  const moving = median(runs.map((r) => r.moving)), fastest = median(runs.map((r) => r.fastest));
  console.log(`stairs counts, k = 11-13: hinges past 30° ${overrun}, joints 0.1 m apart ${apart}; median moving ${(100 * moving).toFixed(2)}%, median fastest ${fastest.toFixed(2)}`);
  for (const [i, r] of runs.entries()) {
    assert.ok(r.finite, `run ${STAIRS_RUNS[i]}: a body is not finite`);
    assert.ok(r.holding, `run ${STAIRS_RUNS[i]}: a joint broke`);
  }
  assert.ok(overrun <= 3, `${overrun} hinges past 30°`);
  assert.ok(apart <= 1, `${apart} joints apart`);
  assert.ok(moving <= 0.025, `median moving ${moving}`);
  assert.ok(fastest < 10, `median fastest ${fastest}`);
});
