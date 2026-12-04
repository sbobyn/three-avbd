// Opt-in particle contact margin (STE-3723, docs/FINDINGS.md 2026-12-04 "The tablecloth's props move at zero
// friction"): a variant of the modules that write contacts' C(x-) (the contacts module's narrowphase and
// copyContacts, the geometry path's emitStaged), made by rewriting their text (as ./wgsl-hull-vertices.ts does).
// A solver without the option compiles the modules it did, byte for byte. The rewrite counts the exact
// expressions it replaces and fails loudly if a later edit moved them.
//
// The normal row's C(x-) is the gap plus the World's contact margin (GpuParams3D.contactMargin, 0.01 m by
// default), so a resting contact settles that far into its partner. Against a 1 cm cloth particle that is half
// its radius: a rigid prop rests in a bed of spheres, and the particles round its footprint drag it through
// normal forces alone (a frictionless pull carries it at 60–96% of the cloth's speed, scripts/one-prop.ts).
// With the variant, a pair of one particle and one non-particle takes
//
//   min(contactMargin, fraction · the particle's radius)
//
// as its margin: its resting overlap. Every other pair (rigid-rigid, particle-particle) keeps contactMargin.
// The fraction is compiled into the text, so changing it means another solver.

import { SHAPE_PARTICLE } from './layout.ts';

/** The expression replaced: the margin on the normal row of C(x-), in narrowphase, copyContacts and emitStaged. */
const MARGIN = '+ params.contactMargin';

/** Every replacement site has the pair's bodies as `a` and `b`. */
const PAIR_MARGIN = '+ particlePairMargin(a, b)';

const helper = (fraction: number): string => /* wgsl */ `
// Particle contact margin (wgsl-particle-margin.ts): a particle against a non-particle rests at most
// PARTICLE_MARGIN_FRACTION of the particle's radius into it
const PARTICLE_MARGIN_FRACTION = ${wgslFloat(fraction)};
fn particlePairMargin(a: u32, b: u32) -> f32 {
  let pa = bodies[a].angVel.w == ${SHAPE_PARTICLE}.0;
  let pb = bodies[b].angVel.w == ${SHAPE_PARTICLE}.0;
  if (pa == pb) { return params.contactMargin; }
  // size is the particle's bounding cube: the radius is half its side
  let radius = 0.5 * select(bodies[b].size.x, bodies[a].size.x, pa);
  return min(params.contactMargin, PARTICLE_MARGIN_FRACTION * radius);
}
`;

/** A finite f32 as a WGSL float literal. */
function wgslFloat(v: number): string {
  const s = String(Math.fround(v));
  return /[.eE]/.test(s) ? s : `${s}.0`;
}

/** Checks GpuSolverOptions.particleMarginFraction: absent, or a finite number in (0, 1]. */
export function checkParticleMarginFraction(fraction: unknown, what: string): number | undefined {
  if (fraction === undefined) return undefined;
  if (typeof fraction !== 'number' || !(fraction > 0 && fraction <= 1)) throw new RangeError(`${what}: particleMarginFraction is a number in (0, 1], not ${String(fraction)}`);
  return fraction;
}

/**
 * `code` (a contacts module or emitStaged) with particle pairs' margin capped at `fraction` of the particle's
 * radius, or `code` unchanged when `fraction` is undefined. Throws if the module does not hold the margin
 * expression `expected` times (2 in a contacts module, 1 in emitStaged).
 */
export function particleMarginWGSL(code: string, fraction: number | undefined, expected: number): string {
  if (fraction === undefined) return code;
  const parts = code.split(MARGIN);
  if (parts.length !== expected + 1) throw new Error(`particleMarginWGSL: the module holds "${MARGIN}" ${parts.length - 1} times, ${expected} expected; update ./wgsl-particle-margin.ts`);
  return parts.join(PAIR_MARGIN) + helper(fraction);
}
