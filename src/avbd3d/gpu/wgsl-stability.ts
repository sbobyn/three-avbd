// Contact-stability variants of the built-in solve module (STE-3702, docs/FINDINGS.md 2026-12-04 "Non-finite
// positions"): made by rewriting the lines below in its text, as ./wgsl-joint-tuning.ts does. A solver without them
// compiles the module it did, byte for byte. Each rewrite names the exact line it replaces and fails loudly if a later
// edit of ./wgsl-solve.ts moved it, so a variant never drops half of itself silently.
//
// - `updateGuard` (default layout.ts BODY_UPDATE_GUARD, on since 2026-12-04, STE-3702): a body's primal update stays
//   written only when it is finite, moved the body at most MAX_ITERATION_MOVE m and left a unit rotation; otherwise
//   the body is put back to its previous iterate. A 1.7e-4 kg tetrahedron launched in a pour ran away by kilometres
//   an iteration; its rotation update passed 1e19 rad, qadd's normalize overflowed to the quaternion (0, 0, 0, 0),
//   the next iteration's normalize(0) was NaN, and the dual's NaN λ reached every body it touched the next step. The
//   test follows the writes and reads the stored pose back, so the update's arithmetic compiles as before: a guarded
//   solver whose guard never fires runs the default's trajectory bit for bit (an earlier form that tested before
//   writing did not: Metal then compiled the solve differently, and two chaotic GPU tests changed outcome). The
//   guard also covers the step's prediction and the particle primal (STE-3703): warmStartBodies puts a body back to
//   its step-start pose, with that pose as its inertial target, when the predicted move or turn is not sane (a body
//   given a 1e30 m/s velocity ran 1.7e28 m in one step), and finishParticle (stabilityParticlesWGSL) puts a particle
//   back as finishBody does. Both read their writes back too, except with position precision, where they test first.
// - `trustRegion` (opt-in, the reference's Solver.trustRegion): finishBody scales a body's update down so that one
//   iteration turns the body at most `rotation` radians and moves it at most `translation` times its bounding radius
//   (moment.w), the move and the turn each by its own factor: one shared factor let a contact's friction spin a ball
//   so fast that the turn's bound throttled its depenetration too, and it sank through a mesh floor (FINDINGS
//   2026-12-04 "A ball through a mesh wall"). As with the guard, the update is written as before, read back, and rewritten scaled only
//   when over the bound: scaling it in place, or reading the update's registers or calling qmul or qadd after it,
//   changed how Metal compiled the default's update, so a scene the trust region never bound in (bounds of 1e30) ran a
//   different trajectory. With position precision it scales the update before writing.
// - `contactPenaltyMass` κ (opt-in, the reference's Solver.contactPenaltyMass): the contact dual ramps every row's
//   penalty to at most κ m / dt², m the lighter dynamic body's mass (the scale massPenalty starts a normal row at).

import { BODY_UPDATE_GUARD, MAX_ITERATION_MOVE } from './layout.ts';

/** Opt-in contact-stability variants of the built-in solve module (GpuSolverOptions.stability, WorldOptions.stability). */
export interface SolveStability {
  /** Put a body back when its primal update is non-finite or absurd (default layout.ts BODY_UPDATE_GUARD). */
  updateGuard?: boolean;
  /** Scale each primal update down to turn at most `rotation` rad and move at most `translation` bounding radii. */
  trustRegion?: { rotation: number; translation: number };
  /** Cap contact penalties at κ times the lighter dynamic body's mass over dt². */
  contactPenaltyMass?: number;
}

/** Throws unless `s` is a SolveStability (naming `what`); returns a frozen copy with the defaults resolved, or null when it changes nothing. */
export function checkStability(s: SolveStability | undefined | null, what: string): Readonly<SolveStability> | null {
  if (s !== undefined && s !== null && typeof s !== 'object') throw new Error(`${what}: stability must be an object`);
  const out: SolveStability = {};
  const guard = s?.updateGuard ?? BODY_UPDATE_GUARD;
  if (typeof guard !== 'boolean') throw new Error(`${what}: stability.updateGuard must be boolean, not ${String(guard)}`);
  if (guard) out.updateGuard = true;
  const positive = (x: unknown) => typeof x === 'number' && x > 0 && Number.isFinite(Math.fround(x));
  if (s?.trustRegion !== undefined) {
    const t = s.trustRegion;
    if (typeof t !== 'object' || t === null || !positive(t.rotation) || !positive(t.translation)) throw new Error(`${what}: stability.trustRegion must be { rotation, translation }, both finite numbers > 0`);
    out.trustRegion = Object.freeze({ rotation: t.rotation, translation: t.translation });
  }
  if (s?.contactPenaltyMass !== undefined) {
    if (!positive(s.contactPenaltyMass)) throw new Error(`${what}: stability.contactPenaltyMass must be a finite number > 0, not ${String(s.contactPenaltyMass)}`);
    out.contactPenaltyMass = s.contactPenaltyMass;
  }
  return Object.keys(out).length ? Object.freeze(out) : null;
}

/** An f32 literal of x (finite). */
const f32 = (x: number): string => {
  const t = String(Math.fround(x));
  return /[.e]/.test(t) ? t : `${t}.0`;
};

/** Replace the one occurrence of `from` in `code` by `to` (`what` names the site). */
function rewrite(code: string, from: string, to: string, what: string): string {
  const parts = code.split(from);
  if (parts.length !== 2) throw new Error(`stabilityWGSL: the solve module no longer holds ${what} (${parts.length - 1} found, 1 expected); update ./wgsl-stability.ts`);
  return parts.join(to);
}

/** updateGuard's test: finite on the bits (the compiler may assume floats are finite), the move, and a unit rotation. */
const SANE_UPDATE_WGSL = /* wgsl */ `
// Update guard (wgsl-stability.ts): qadd's normalize gives zero when |q|² overflows, and NaN from zero
fn saneUpdate(d: vec3f, q: vec4f) -> bool {
  let e = vec4u(0x7f800000u);
  let finite = all((bitcast<vec3u>(d) & e.xyz) != e.xyz) && all((bitcast<vec4u>(q) & e) != e);
  return finite && all(abs(d) <= vec3f(${MAX_ITERATION_MOVE.toFixed(1)})) && dot(q, q) > 0.5;
}
`;

const UPDATE = '  bodies[i].pos = vec4f(pos.xyz - vec3f(v1, v2, v3), pos.w);\n  bodies[i].rot = qadd(rot, -vec3f(w1, w2, w3));\n}\n';
const EQ4 = '  // dx = -A⁻¹ rhs (Eq. 4)\n';
// The move and turn finishBody wrote, read back. qadd(rot, t) is rot + (t / 2, 0)·rot normalized, and that sum's dot
// with rot is |rot|², so u below is the sum itself, |t| is 2 |u - rot| / |rot|, and the scaled update is
// normalize(rot + k (u - rot)), k the turn's factor. Without qmul or qadd: either, here, changed how Metal compiled the default's update.
const TRUST = '  let moved = bodies[i].pos.xyz - pos.xyz;\n  let q = bodies[i].rot;\n  let u = q * (dot(rot, rot) / max(dot(q, rot), 1e-30));\n  let trust = trustScale(moved, 2.0 * length(u - rot) * inverseSqrt(dot(rot, rot)), bodies[i].moment.w);\n  if (min(trust.x, trust.y) < 1.0) {\n    bodies[i].pos = vec4f(pos.xyz + moved * trust.x, pos.w);\n    bodies[i].rot = normalize(rot + (u - rot) * trust.y);\n  }\n';
const GUARD = '  if (!saneUpdate(bodies[i].pos.xyz - pos.xyz, bodies[i].rot)) {\n    bodies[i].pos = pos;\n    bodies[i].rot = rot;\n  }\n';
// warmStartBodies' end: its kinematic move, by default and with position precision (./wgsl-position-precision.ts)
const WARM_END = '    bodies[i].pos = vec4f(pos.xyz + vel.xyz * dt, pos.w);\n    bodies[i].rot = qadd(rot, angVel * dt);\n  }\n}\n';
const WARM_END_PRECISION = '    bodies[i].inertialPos = vec4f(vec3f(0.0), bodies[i].inertialPos.w);\n  }\n}\n';
// The prediction read back: the inertial target and the warm-started pose, each against the step-start pose; put back,
// the body starts the step where it ended the last with that pose as its target (its velocity is then the solve's)
const WARM_GUARD =
  '  if (!saneUpdate(bodies[i].inertialPos.xyz - pos.xyz, bodies[i].inertialRot) || !saneUpdate(bodies[i].pos.xyz - pos.xyz, bodies[i].rot)) {\n' +
  '    bodies[i].pos = pos;\n    bodies[i].rot = rot;\n    bodies[i].inertialPos = vec4f(pos.xyz, bodies[i].inertialPos.w);\n    bodies[i].inertialRot = rot;\n  }\n';
// With position precision a dynamic body's prediction is x̃ − x⁻ in vel.xyz and its pose hi + lo (lo in inertialPos.xyz,
// lo at the start in angVel.xyz); put back, x̃ = x⁻ and lo is lo at the start
const WARM_GUARD_PRECISION =
  '  if (!saneUpdate(select(bodies[i].pos.xyz - pos.xyz, bodies[i].vel.xyz, dynamic), bodies[i].inertialRot) || !saneUpdate(bodies[i].pos.xyz - pos.xyz + bodies[i].inertialPos.xyz, bodies[i].rot)) {\n' +
  '    bodies[i].pos = pos;\n    bodies[i].rot = rot;\n    bodies[i].inertialRot = rot;\n' +
  '    if (dynamic) {\n      bodies[i].inertialPos = vec4f(bodies[i].angVel.xyz, bodies[i].inertialPos.w);\n      bodies[i].vel = vec4f(bodies[i].angVel.xyz, bodies[i].vel.w);\n    }\n  }\n';

/**
 * The built-in solve module `code` (after every other rewrite, ./wgsl-position-precision.ts included) with the
 * variants `s` asks for; `code` itself when `s` is null.
 */
export function stabilityWGSL(code: string, s: Readonly<SolveStability> | null): string {
  if (!s) return code;
  let out = code;
  const trustFn = s.trustRegion
    ? `
// Trust region (wgsl-stability.ts): the update's scales, x for the move (at most ${f32(s.trustRegion.translation)} bounding radii) and y
// for the turn (at most ${f32(s.trustRegion.rotation)} rad)
fn trustScale(d: vec3f, turn: f32, radius: f32) -> vec2f {
  return min(vec2f(1.0), vec2f(${f32(s.trustRegion.translation)} * radius / max(length(d), 1e-30), ${f32(s.trustRegion.rotation)} / max(turn, 1e-30)));
}
`
    : '';
  if (out.includes(UPDATE)) {
    // finishBody's update (Eq. 4) is written as before. Then, from the pose it stored read back (so the update's
    // arithmetic compiles as before), the trust region rewrites it scaled when it is over the bound, and the guard
    // restores the previous pose when it is not sane
    let after = '';
    if (s.trustRegion) after += TRUST;
    if (s.updateGuard) after += GUARD;
    out = rewrite(out, UPDATE, UPDATE.slice(0, -2) + after + '}\n', "finishBody's update");
  } else {
    // A position-precision variant keeps part of the move in inertialPos: tested, and scaled, before anything is written
    if (s.updateGuard) out = rewrite(out, EQ4, `${EQ4}  if (!saneUpdate(vec3f(v1, v2, v3), qadd(rot, -vec3f(w1, w2, w3)))) { return; }\n`, "finishBody's update (position precision)");
    if (s.trustRegion) {
      // The rest of finishBody from Eq. 4 (with the guard's line, if any): every use of the update scaled
      const at = out.indexOf(EQ4);
      const end = out.indexOf('\n}\n', at);
      if (at < 0 || out.indexOf(EQ4, at + 1) >= 0 || end < 0) throw new Error("stabilityWGSL: the solve module no longer holds finishBody's update once; update ./wgsl-stability.ts");
      const tail = out.slice(at + EQ4.length, end).split('vec3f(v1, v2, v3)').join('(vec3f(v1, v2, v3) * trust.x)').split('vec3f(w1, w2, w3)').join('(vec3f(w1, w2, w3) * trust.y)');
      out = `${out.slice(0, at)}${EQ4}  let trust = trustScale(vec3f(v1, v2, v3), length(vec3f(w1, w2, w3)), bodies[i].moment.w);\n${tail}${out.slice(end)}`;
    }
  }
  if (s.updateGuard) {
    out = out.includes(WARM_END)
      ? rewrite(out, WARM_END, WARM_END.slice(0, -2) + WARM_GUARD + '}\n', "warmStartBodies' end")
      : rewrite(out, WARM_END_PRECISION, WARM_END_PRECISION.slice(0, -2) + WARM_GUARD_PRECISION + '}\n', "warmStartBodies' end (position precision)");
    out += SANE_UPDATE_WGSL;
  }
  out += trustFn;
  if (s.contactPenaltyMass !== undefined) {
    // dualManifold's ramp (Eq. 16): at most the pair's cap instead of PENALTY_MAX
    out = rewrite(out, '  let end = mf.ids.z + pairCount(mf);\n  for (var c = mf.ids.z; c < end; c++) {\n    let k = contacts[c];\n    let e = evalContact(',
      '  let end = mf.ids.z + pairCount(mf);\n  let cap = contactPenaltyCap(A.index, B.index);\n  for (var c = mf.ids.z; c < end; c++) {\n    let k = contacts[c];\n    let e = evalContact(', "dualManifold's loop");
    out = rewrite(out, '    if (e.F.x < 0.0) { pen.x = min(pen.x + params.betaLin * abs(e.C.x), PENALTY_MAX); }\n    if (e.frictionScale <= e.bounds) {\n      pen.y = min(pen.y + params.betaLin * abs(e.C.y), PENALTY_MAX);\n      pen.z = min(pen.z + params.betaLin * abs(e.C.z), PENALTY_MAX);\n',
      '    if (e.F.x < 0.0) { pen.x = min(pen.x + params.betaLin * abs(e.C.x), cap); }\n    if (e.frictionScale <= e.bounds) {\n      pen.y = min(pen.y + params.betaLin * abs(e.C.y), cap);\n      pen.z = min(pen.z + params.betaLin * abs(e.C.z), cap);\n', "dualManifold's ramp");
    out += `
// Contact penalty cap (wgsl-stability.ts): κ times the lighter dynamic body's mass over dt²
fn contactPenaltyCap(a: u32, b: u32) -> f32 {
  let mA = select(bodies[a].size.w, 3.4e38, bodies[a].size.w <= 0.0);
  let mB = select(bodies[b].size.w, 3.4e38, bodies[b].size.w <= 0.0);
  return clamp(${f32(s.contactPenaltyMass)} * min(mA, mB) / (params.dt * params.dt), PENALTY_MIN, PENALTY_MAX);
}
`;
  }
  return out;
}

const PARTICLE_UPDATE = '  let pos = bodies[i].pos;\n  bodies[i].pos = vec4f(pos.xyz - vec3f(v1, v2, v3), pos.w);\n}\n';
const PARTICLE_UPDATE_PRECISION = '  let pos = bodies[i].pos;\n  var hi = pos.xyz;\n';
const UNIT = 'vec4f(0.0, 0.0, 0.0, 1.0)';

/**
 * The particle primal module `code` (./wgsl-particles.ts, after its other rewrites, position precision included) with
 * the update guard when `s` asks for it: finishParticle's move written, read back, and put back when it is not sane
 * (tested before writing with position precision). The trust region and the penalty cap do not apply to particles.
 */
export function stabilityParticlesWGSL(code: string, s: Readonly<SolveStability> | null): string {
  if (!s?.updateGuard) return code;
  const out = code.includes(PARTICLE_UPDATE)
    ? rewrite(code, PARTICLE_UPDATE, `${PARTICLE_UPDATE.slice(0, -2)}  if (!saneUpdate(bodies[i].pos.xyz - pos.xyz, ${UNIT})) {\n    bodies[i].pos = pos;\n  }\n}\n`, "finishParticle's update")
    : rewrite(code, PARTICLE_UPDATE_PRECISION, `  if (!saneUpdate(vec3f(v1, v2, v3), ${UNIT})) { return; }\n${PARTICLE_UPDATE_PRECISION}`, "finishParticle's update (position precision)");
  return out + SANE_UPDATE_WGSL;
}
