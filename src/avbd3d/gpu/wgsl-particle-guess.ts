// Opt-in inertial initial guess for particles (STE-3657, 2026-12-11; docs/RODS_DESIGN.md §8.12 and §8.13; docs/API.md
// "Particle initial guess"): a variant of warmStartBodies only, made by rewriting its adaptive weight in the built-in
// solve module's text and compiled into a module of its own, which only the warmStartBodies pipeline is made from. A
// solver without the option compiles and binds what it did, byte for byte. The rewrite names the exact line it follows
// and fails loudly if a later edit of ./wgsl-solve.ts moved it. GPU only: the CPU reference keeps the adaptive guess.
//
// Why: warmStartBodies starts each step's solve from x- + v·dt + w·g·dt², VBD's adaptive guess (Chen et al. 2024), with
// w the last step's acceleration along gravity as a fraction of g, clamped to [0, 1]. A particle at rest has w = 0 and
// starts where it was. Held by stiff rows (hair's stretch rows, about 3,000 N/m against an inertia of m/dt² ≈ 0.009 N/m)
// one sweep moves it a vanishing fraction of the way to where gravity would carry it, so resting hair neither sags nor
// returns after a shake (§8.12: the per-strand kernel with this guess reproduces arm A's lock). The inertial guess, the
// full prediction, is what Stable Cosserat Rods' kernel starts from.
//
// The variant: a particle (shape code SHAPE_PARTICLE) always starts from the full prediction, w = 1; rigid bodies keep
// the adaptive weight. It adds no binding and composes with ./wgsl-rest-start.ts and ./wgsl-moving-support.ts, which
// rewrite the two lines after it.

import { SHAPE_PARTICLE } from './layout.ts';

/** The adaptive weight it follows (./wgsl-solve.ts warmStartBodies). */
const WEIGHT = '  if (abs(g) > 0.0) { w = clamp((dot(vel.xyz, params.up.xyz) - vel.w) / dt * sign(g) / abs(g), 0.0, 1.0); }\n';

const INERTIAL = `${WEIGHT}  if (bodies[i].angVel.w == ${SHAPE_PARTICLE}.0) { w = 1.0; }\n`;

/** The built-in solve module `code` (through any other variant) with particles started from the full prediction; for warmStartBodies only. */
export function inertialParticleGuessWGSL(code: string): string {
  const parts = code.split(WEIGHT);
  if (parts.length !== 2) throw new Error(`inertialParticleGuessWGSL: the solve module holds warmStartBodies' adaptive weight ${parts.length - 1} times, not once; update ./wgsl-particle-guess.ts`);
  return parts.join(INERTIAL);
}

/** The text the option replaces and what replaces it (for tests). */
export const INERTIAL_PARTICLE_GUESS_REWRITE = Object.freeze({ from: WEIGHT, to: INERTIAL });
