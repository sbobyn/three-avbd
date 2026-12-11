// Friction combine rule (STE-3288, 2026-12-10; docs/COVERAGE.md §4 cheap gap 4, docs/API.md "Friction combine rule"):
// a contact's friction coefficient from its two bodies' (or a compound part's and a body's), by a rule other than the
// geometric mean sqrt(μa · μb) that the demo and every built-in module use. A text rewrite of each module that combines
// friction (the narrowphase, the geometry path's capsule, sphere, polytope and compound contacts, the mesh contact
// stage, the SDF bridge and release-sliding-anchors' cone test): every `sqrt(X * Y)` whose operands are a body's
// friction (`bodies[i].pos.w`) or a part's (`C.friction`) becomes the rule's expression. 'geometric' (the default)
// returns the module itself, so a World without the option compiles exactly what it did. The reference's counterpart
// is Solver.frictionCombine (../ref/friction-combine.ts), with the same expressions.

import type { FrictionCombine } from '../ref/friction-combine.ts';

export type { FrictionCombine };

/** A friction operand in the built-in modules: a body's (pos.w of the body record) or a compound part's. */
const OPERAND = String.raw`bodies\[[A-Za-z0-9_.]+\]\.pos\.w|[A-Z]\.friction`;
/** `sqrt(X * Y)` of two friction operands, spaced as any built-in module spaces it. */
export const FRICTION_SQRT = new RegExp(String.raw`sqrt\(\s*(${OPERAND})\s*\*\s*(${OPERAND})\s*\)`, 'g');

const WGSL_RULES: Record<Exclude<FrictionCombine, 'geometric'>, (a: string, b: string) => string> = {
  min: (a, b) => `min(${a}, ${b})`,
  max: (a, b) => `max(${a}, ${b})`,
  average: (a, b) => `(0.5 * (${a} + ${b}))`,
  multiply: (a, b) => `(${a} * ${b})`,
};

/** A module with its friction combined by `rule`: itself for 'geometric', or when it combines no friction. */
export function frictionCombineWGSL(code: string, rule: FrictionCombine): string {
  if (rule === 'geometric') return code;
  const expression = WGSL_RULES[rule];
  return code.replace(FRICTION_SQRT, (_, a: string, b: string) => expression(a, b));
}
