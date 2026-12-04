// Opt-in strain limit on distance elements (STE-3653, D3-2, docs/CLOTH_DESIGN.md §1.2 E; the CPU
// reference is ../ref/forces.ts DistanceConstraint `limit`): a variant of the built-in solve module
// and of the particle primal, made by rewriting the lines below in their text, as
// ./wgsl-joint-tuning.ts does. A solver without a limited element compiles the modules it did, byte
// for byte. Each rewrite names the exact text it replaces and fails loudly if a later edit of
// ./wgsl-solve.ts or ./wgsl-particles.ts moved it, so the limit is never dropped silently.
//
// The limit is a second, hard, one-sided row in the element's own record (layout.ts T_DISTANCE,
// lane y): C = |pA - pB| - (1 + ε)·rest with ε in J_DIST_LIMIT (rB.w; 0: none), penalty
// J_DIST_LIMIT_PENALTY (penLin.y) and multiplier J_DIST_LIMIT_LAMBDA (lamLin.y, >= 0). Its force
// k_l C + λ_l acts only while it is above 0 (it pulls the ends together); while slack the row adds
// nothing to the particle's system and its penalty does not ramp. Unlike a hard element it has no
// stabilization (Eq. 18): a step-start excess is corrected within the step, not carried at α (measured,
// docs/CLOTH_DESIGN.md "D3-2 progress"). Only the particle primal holds the row: a limited element has
// particles or world points at its ends (GpuSolver3D refuses one on a rigid body), so the rigid primal
// is untouched.

/** The limit's helpers, after DISTANCE_WGSL's distanceGeometric (in the solve and particle modules). */
const LIMIT_HELPERS_WGSL = /* wgsl */ `
/** C of a strain limit at separation len: len - (1 + ε)·rest (ε in rB.w). */
fn limitC(k: Joint, len: f32) -> f32 {
  return len - k.rA.w * (1.0 + k.rB.w);
}

/** The limit row's force at separation len, or 0 while it would not pull or there is no limit. */
fn limitForce(k: Joint, len: f32) -> f32 {
  if (k.rB.w <= 0.0) { return 0.0; }
  return max(k.penLin.y * limitC(k, len) + k.lamLin.y, 0.0);
}
`;

/** The limit row's dual update: x, λ (Eq. 11, at least 0); y, the penalty, ramped (Eq. 12) only while it pulls. */
const LIMIT_DUAL_WGSL = /* wgsl */ `
fn limitDual(k: Joint, len: f32) -> vec2f {
  let c = limitC(k, len);
  let f = k.penLin.y * c + k.lamLin.y;
  if (f <= 0.0) { return vec2f(0.0, k.penLin.y); }
  return vec2f(f, min(k.penLin.y + params.betaLin * abs(c), PENALTY_MAX));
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
  // warmStartDistance: the row's warm start (Eq. 19) as a hard row's, from PENALTY_MIN when cold
  s = rewrite(
    s,
    '    joints[j].penLin = vec4f(min(PENALTY_MIN, k.penLin.w), 0.0, 0.0, k.penLin.w);\n',
    '    joints[j].penLin = vec4f(min(PENALTY_MIN, k.penLin.w), select(0.0, PENALTY_MIN, k.rB.w > 0.0), 0.0, k.penLin.w);\n',
    "warmStartDistance's cold penalty",
  );
  s = rewrite(
    s,
    '  joints[j].lamLin = vec4f(k.lamLin.x * (params.alpha * params.gamma), 0.0, 0.0, k.lamLin.w);\n',
    '  joints[j].lamLin = vec4f(k.lamLin.x * (params.alpha * params.gamma), k.lamLin.y * (params.alpha * params.gamma), 0.0, k.lamLin.w);\n',
    "warmStartDistance's λ decay",
  );
  s = rewrite(
    s,
    '  joints[j].penLin = vec4f(min(clamp(k.penLin.x * params.gamma, PENALTY_MIN, PENALTY_MAX), k.penLin.w), 0.0, 0.0, k.penLin.w);\n',
    '  joints[j].penLin = vec4f(min(clamp(k.penLin.x * params.gamma, PENALTY_MIN, PENALTY_MAX), k.penLin.w), select(0.0, clamp(k.penLin.y * params.gamma, PENALTY_MIN, PENALTY_MAX), k.rB.w > 0.0), 0.0, k.penLin.w);\n',
    "warmStartDistance's penalty decay",
  );
  // dualDistance: the separation once, then the limit row after the element's own (whose writes zero lane y)
  s = rewrite(
    s,
    '  let c = distanceC(k, length(jointLinC(k, a, b)), pc.alpha);\n',
    '  let len = length(jointLinC(k, a, b));\n  let c = distanceC(k, len, pc.alpha);\n',
    "dualDistance's C",
  );
  const ramp = '  joints[j].penLin = vec4f(min(pen + params.betaLin * abs(c), min(k.penLin.w, PENALTY_MAX)), 0.0, 0.0, k.penLin.w);\n';
  s = rewrite(
    s,
    ramp,
    ramp + '  if (k.rB.w > 0.0) {\n    let l = limitDual(k, len);\n    joints[j].lamLin.y = l.x;\n    joints[j].penLin.y = l.y;\n  }\n',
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
