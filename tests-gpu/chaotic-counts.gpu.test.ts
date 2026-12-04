// Count-based bounds on a chaotic scene (STE-3702; docs/FINDINGS.md 2026-12-04 "A ball through a mesh wall ...;
// count-based chaotic bounds"), in addition to its single-trajectory test (tests-gpu/showcase-scale.gpu.test.ts), which
// stays as it is. Ten runs of the scale showcase with the ball, gravity scaled by 1 + (-1)^k k·1e-6, k = 11..20
// (./chaotic-counts.ts). The thresholds were set on runs k = 1..10 and confirmed on these ten before this test was
// written (shipped: mean 1.4 bodies past the half width, at most 5, fewest stirred 43). Bounds: every run finite with
// at least 20 bodies stirred; pile bodies past the half width at most 4 a run on average and at most 8 in any run.
// The ragdoll stairs' counts (tests-gpu/hinges-scene.gpu.test.ts's scene) are not gated: a run costs 4.5 s alone and
// 14-35 s in `pnpm check` on a shared GPU, so even three runs exceed the gate's budget. `scripts/chaotic-bounds.ts stairs
// --from 11` runs ten against their bounds (FINDINGS).

import assert from 'node:assert/strict';
import { gpuTest } from './device.ts';
import { type ShowcaseRun, showcaseRun } from './chaotic-counts.ts';

const RUNS = Array.from({ length: 10 }, (_, i) => 11 + i);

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

