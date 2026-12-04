// Opt-in strain limit on distance elements (STE-3653, D3-2, docs/CLOTH_DESIGN.md §1.2 E; the CPU
// reference is ../ref/forces.ts DistanceConstraint `limit`): a variant of the built-in solve module
// and of the particle primal, made by rewriting the lines below in their text, as
// ./wgsl-joint-tuning.ts does. A solver without a limited element compiles the modules it did, byte
// for byte. Each rewrite names the exact text it replaces and fails loudly if a later edit of
// ./wgsl-solve.ts or ./wgsl-particles.ts moved it, so the limit is never dropped silently.
//
// The limit is a second, one-sided row in the element's own record (layout.ts T_DISTANCE, lane y):
// C = |pA - pB| - (1 + ε)·rest with ε in J_DIST_LIMIT (rB.w; 0: none) and penalty
// J_DIST_LIMIT_PENALTY (penLin.y). Its force k_l·C acts only while C > 0 (it pulls the ends
// together); while slack the row adds nothing to the particle's system. It is a ramped row with no
// multiplier and no ceiling below PENALTY_MAX: its penalty ramps (Eq. 12) only while it acts, at
// LIMIT_RAMP times β, and is warm-started as any penalty (Eq. 19). A hard row (with λ, unstabilized
// or stabilized) was measured first and diverged at 10 iterations or was weak
// (docs/CLOTH_DESIGN.md "D3-2 progress"). A hard element ignores its limit (it already holds its
// length; World refuses the pair). Only the particle primal holds the row: a limited element has
// particles or world points at its ends (GpuSolver3D refuses one on a rigid body), so the rigid primal
// is untouched.

import { LIMIT_RAMP } from '../ref/forces.ts';

/** The limit's helpers, after DISTANCE_WGSL's distanceGeometric (in the solve and particle modules). */
const LIMIT_HELPERS_WGSL = /* wgsl */ `
/** C of a strain limit at separation len: len - (1 + ε)·rest (ε in rB.w). */
fn limitC(k: Joint, len: f32) -> f32 {
  return len - k.rA.w * (1.0 + k.rB.w);
}

/** The limit row's force at separation len: 0 while slack, without a limit, or on a hard element. */
fn limitForce(k: Joint, len: f32) -> f32 {
  if (k.rB.w <= 0.0 || k.penLin.w >= HARD) { return 0.0; }
  return max(k.penLin.y * limitC(k, len), 0.0);
}
`;

/** The limit row's penalty after the dual update: ramped (Eq. 12, LIMIT_RAMP·β) only while it pulls. */
const LIMIT_DUAL_WGSL = /* wgsl */ `
fn limitPenalty(k: Joint, len: f32) -> f32 {
  let c = limitC(k, len);
  if (c <= 0.0 || k.penLin.w >= HARD) { return k.penLin.y; }
  return min(k.penLin.y + ${LIMIT_RAMP.toFixed(1)} * params.betaLin * c, PENALTY_MAX);
}
`;

const HELPERS_AFTER = '  return vec2f(dot(p, p) + dot(rp, rp), dot(q, q) + dot(h, h));\n}\n';

/** Replace the one occurrence of `from` in `code` by `to` (`what` names the site; none or several throws). */
function rewrite(code: string, from: string, to: string, what: string): string {
  const parts = code.split(from);
  if (parts.length !== 2) throw new Error(`strain limit: the module holds ${what} ${parts.length - 1} times, not once; update ./wgsl-strain-limit.ts`);
  return parts.join(to);
}

/**
 * The built-in solve module `code` (./wgsl-solve.ts solveWGSLFor with distance code, or its
 * native-sensor variant) with the limit row's warm start and dual update. Apply before tuneJointsWGSL.
 */
export function limitSolveWGSL(code: string): string {
  let s = rewrite(code, HELPERS_AFTER, HELPERS_AFTER + LIMIT_HELPERS_WGSL + LIMIT_DUAL_WGSL, "distanceGeometric's end");
  // warmStartDistance: the row's penalty from PENALTY_MIN when cold, else decayed (Eq. 19)
  s = rewrite(
    s,
    '    joints[j].penLin = vec4f(min(PENALTY_MIN, k.penLin.w), 0.0, 0.0, k.penLin.w);\n',
    '    joints[j].penLin = vec4f(min(PENALTY_MIN, k.penLin.w), select(0.0, PENALTY_MIN, k.rB.w > 0.0), 0.0, k.penLin.w);\n',
    "warmStartDistance's cold penalty",
  );
  s = rewrite(
    s,
    '  joints[j].penLin = vec4f(min(clamp(k.penLin.x * params.gamma, PENALTY_MIN, PENALTY_MAX), k.penLin.w), 0.0, 0.0, k.penLin.w);\n',
    '  joints[j].penLin = vec4f(min(clamp(k.penLin.x * params.gamma, PENALTY_MIN, PENALTY_MAX), k.penLin.w), select(0.0, clamp(k.penLin.y * params.gamma, PENALTY_MIN, PENALTY_MAX), k.rB.w > 0.0), 0.0, k.penLin.w);\n',
    "warmStartDistance's penalty decay",
  );
  // dualDistance: the limit row after the element's own (whose write zeroes lane y). The length is
  // computed again rather than shared with the line above: sharing it changed the compiled round-off of
  // rows with no limit (measured, tests-gpu/strain-limit.gpu.test.ts bit-identity).
  const ramp = '  joints[j].penLin = vec4f(min(pen + params.betaLin * abs(c), min(k.penLin.w, PENALTY_MAX)), 0.0, 0.0, k.penLin.w);\n';
  s = rewrite(
    s,
    ramp,
    ramp + '  if (k.rB.w > 0.0) {\n    joints[j].penLin.y = limitPenalty(k, length(jointLinC(k, a, b)));\n  }\n',
    "dualDistance's ramp",
  );
  return s;
}

/** The particle primal module `code` (./wgsl-particles.ts makeParticleSolveWGSL) with the limit row. Apply before appending a direct variant. */
export function limitParticlesWGSL(code: string): string {
  let s = rewrite(code, HELPERS_AFTER, HELPERS_AFTER + LIMIT_HELPERS_WGSL, "distanceGeometric's end");
  s = rewrite(
    s,
    '    addLinRow(acc, n * sg, pen, f);\n',
    '    addLinRow(acc, n * sg, pen, f);\n    // The strain limit: the same row while it pulls; both rows\' geometric terms add\n    var af = abs(f);\n    let fl = limitForce(k, len);\n    if (fl > 0.0) {\n      addLinRow(acc, n * sg, k.penLin.y, fl);\n      af += fl;\n    }\n',
    'the particle distance row',
  );
  s = rewrite(
    s,
    '      distanceGeometric(n, r, rg, inv, vec3f(0.0, 0.0, 1.0), n.z).x)) * abs(f);\n',
    '      distanceGeometric(n, r, rg, inv, vec3f(0.0, 0.0, 1.0), n.z).x)) * af;\n',
    "the particle distance row's geometric stiffness",
  );
  return s;
}
