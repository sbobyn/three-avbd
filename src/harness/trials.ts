// Named lists of trial definitions that `pnpm trials <set>` runs (scripts/run-trials.ts). A
// script folded into the harness (docs/BACKEND_CONTRACT.md) becomes a list here. Dev-only.

import type { TrialDef } from './trial.ts';

const settings = { dt: 1 / 60, iterations: 4 };

/**
 * The runs recorded in docs/data/settling-h1-2026-11-02.json (scripts/settling-trace.ts, now
 * folded in): each scene from the start, `steps` steps, on the CPU reference as boxes (`ref`), the
 * reference with analytic SDF contacts (`ref-sdf`) or Rapier, at 4 and 10 solver iterations.
 * `jitter` moves every dynamic body up to that far sideways (seed 1) first.
 */
function settlingRuns(engine: 'ref' | 'ref-sdf' | 'rapier', scene: string, steps: number, jitter = 0): TrialDef[] {
  const rapier = { pgsIterations: 1, sleeping: false, ccd: false, ccdSubsteps: 1 };
  return [4, 10].map((iterations) => ({
    id: `settling-${scene}-${engine}-${iterations}${jitter ? `-jitter-${jitter}` : ''}`,
    scene: `comparison/${scene}`, options: { ...(jitter ? { jitter, jitterSeed: 1 } : {}), ...(engine === 'ref-sdf' ? { sdf: 1 } : {}) },
    backend: engine === 'rapier' ? 'rapier-3d' : 'avbd-ref-3d', settings: { dt: 1 / 60, iterations, ...(engine === 'rapier' ? rapier : {}) },
    lead: 0, steps, metrics: ['settling'],
  }));
}

export const trialSets: Record<string, TrialDef[]> = {
  /** CPU only, a few seconds: checks that the runner and the record files work, measures nothing of interest. */
  smoke: [
    { id: 'smoke-rest-stack-ref-3d', scene: 'comparison/rest-stack', backend: 'avbd-ref-3d', settings, lead: 5, steps: 20, metrics: ['timing', 'final-state'] },
    { id: 'smoke-rest-stack-rapier', scene: 'comparison/rest-stack', backend: 'rapier-3d', settings, lead: 5, steps: 20, metrics: ['timing', 'final-state', 'counters'] },
    { id: 'smoke-pyramid-ref-2d', scene: 'playground/2d/pyramid', backend: 'avbd-ref-2d', settings: { dt: 1 / 60, iterations: 10 }, lead: 5, steps: 20, metrics: ['timing', 'final-state'] },
  ],
  /**
   * CPU only. The 20 runs of docs/data/settling-h1-2026-11-02.json, in its order (RAPIER_COMPARISON.md,
   * H1). All 20 take about 6 minutes on the M4 Max dev machine (measured 2026-12-03).
   */
  'settling-h1': [
    ...settlingRuns('ref', 'sphere-pile-100', 600), ...settlingRuns('ref-sdf', 'sphere-pile-100', 600), ...settlingRuns('rapier', 'sphere-pile-100', 600),
    ...settlingRuns('rapier', 'sphere-pile-100', 600, 0.001),
    ...settlingRuns('ref-sdf', 'sphere-pile-hcp-100', 600), ...settlingRuns('rapier', 'sphere-pile-hcp-100', 600),
    ...settlingRuns('rapier', 'sphere-pile-hcp-100', 600, 0.001),
    ...settlingRuns('rapier', 'pile-1k-settled', 1200), ...settlingRuns('ref', 'pile-1k-settled', 1200), ...settlingRuns('rapier', 'pile-10k-settled', 1200),
  ],
};
