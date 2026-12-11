// Friction combine rule (STE-3288, 2026-12-10), not in the demo: Solver.frictionCombine. A contact's friction from its two
// bodies' (or compound parts') by a rule other than the ported geometric mean. 'geometric' (the default) is the ported
// expression, Math.sqrt(a * b), so the reference is bit-identical without the option. The GPU's counterpart is
// ../gpu/wgsl-friction-combine.ts.

/** How two friction coefficients combine into a contact's (Rapier's CoefficientCombineRule, plus the geometric mean). */
export type FrictionCombine = 'geometric' | 'min' | 'max' | 'average' | 'multiply';

export const FRICTION_COMBINE_RULES: readonly FrictionCombine[] = Object.freeze(['geometric', 'min', 'max', 'average', 'multiply']);

/** The reference's combine (Solver.frictionCombine): 'geometric' is the ported Math.sqrt(a * b), unchanged. */
export function combineFriction(rule: FrictionCombine, a: number, b: number): number {
  switch (rule) {
    case 'min': return Math.min(a, b);
    case 'max': return Math.max(a, b);
    case 'average': return 0.5 * (a + b);
    case 'multiply': return a * b;
    default: return Math.sqrt(a * b);
  }
}

/** A frictionCombine option: one of FRICTION_COMBINE_RULES, else a TypeError naming `what`. */
export function checkFrictionCombine(rule: unknown, what: string): FrictionCombine {
  if (!FRICTION_COMBINE_RULES.includes(rule as FrictionCombine)) throw new TypeError(`${what}: frictionCombine must be one of ${FRICTION_COMBINE_RULES.map((r) => `'${r}'`).join(', ')}, not ${String(rule)}`);
  return rule as FrictionCombine;
}
