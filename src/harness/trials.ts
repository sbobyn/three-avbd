// Named lists of trial definitions that `pnpm trials <set>` runs (scripts/run-trials.ts). A
// script folded into the harness (docs/BACKEND_CONTRACT.md) becomes a list here. Dev-only.

import type { TrialDef } from './trial.ts';

const settings = { dt: 1 / 60, iterations: 4 };

export const trialSets: Record<string, TrialDef[]> = {
  /** CPU only, a few seconds: checks that the runner and the record files work, measures nothing of interest. */
  smoke: [
    { id: 'smoke-rest-stack-ref-3d', scene: 'comparison/rest-stack', backend: 'avbd-ref-3d', settings, lead: 5, steps: 20, metrics: ['timing', 'final-state'] },
    { id: 'smoke-rest-stack-rapier', scene: 'comparison/rest-stack', backend: 'rapier-3d', settings, lead: 5, steps: 20, metrics: ['timing', 'final-state', 'counters'] },
    { id: 'smoke-pyramid-ref-2d', scene: 'playground/2d/pyramid', backend: 'avbd-ref-2d', settings: { dt: 1 / 60, iterations: 10 }, lead: 5, steps: 20, metrics: ['timing', 'final-state'] },
  ],
};
