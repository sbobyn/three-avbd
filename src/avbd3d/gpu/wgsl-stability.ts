// Contact-stability variants of the built-in solve module (STE-3702, docs/FINDINGS.md 2026-12-04 "Non-finite
// positions"): made by rewriting the lines below in its text, as ./wgsl-joint-tuning.ts does. A solver without them
// compiles the module it did, byte for byte. Each rewrite names the exact line it replaces and fails loudly if a later
// edit of ./wgsl-solve.ts moved it, so a variant never drops half of itself silently.
//
// - `updateGuard` (default layout.ts BODY_UPDATE_GUARD, false): a body's primal update stays written only when it is
//   finite, moved the body at most MAX_ITERATION_MOVE m and left a unit rotation; otherwise the body is put back to
//   its previous iterate. A 1.7e-4 kg tetrahedron launched in a pour ran away by kilometres an iteration; its rotation
//   update passed 1e19 rad, qadd's normalize overflowed to the quaternion (0, 0, 0, 0), the next iteration's
//   normalize(0) was NaN, and the dual's NaN λ reached every body it touched the next step. The test follows the
//   writes and reads the stored pose back, so the update's arithmetic compiles as before: a guarded solver whose guard
//   never fires runs the default's trajectory bit for bit (an earlier form that tested before writing did not: Metal
//   then compiled the solve differently, and two chaotic GPU tests changed outcome).

import { BODY_UPDATE_GUARD, MAX_ITERATION_MOVE } from './layout.ts';

/** Opt-in contact-stability variants of the built-in solve module (GpuSolverOptions.stability, WorldOptions.stability). */
export interface SolveStability {
  /** Put a body back when its primal update is non-finite or absurd (default layout.ts BODY_UPDATE_GUARD). */
  updateGuard?: boolean;
}

/** Throws unless `s` is a SolveStability (naming `what`); returns a frozen copy with the defaults resolved, or null when it changes nothing. */
export function checkStability(s: SolveStability | undefined | null, what: string): Readonly<SolveStability> | null {
  if (s !== undefined && s !== null && typeof s !== 'object') throw new Error(`${what}: stability must be an object`);
  const guard = s?.updateGuard ?? BODY_UPDATE_GUARD;
  if (typeof guard !== 'boolean') throw new Error(`${what}: stability.updateGuard must be boolean, not ${String(guard)}`);
  return guard ? Object.freeze({ updateGuard: true }) : null;
}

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

/**
 * The built-in solve module `code` (after every other rewrite, ./wgsl-position-precision.ts included) with the
 * variants `s` asks for; `code` itself when `s` is null.
 */
export function stabilityWGSL(code: string, s: Readonly<SolveStability> | null): string {
  if (!s) return code;
  let out = code;
  if (s.updateGuard) {
    if (out.includes(UPDATE)) {
      // finishBody's update (Eq. 4), then the pose it stored, read back; restored when not sane
      out = rewrite(out, UPDATE, UPDATE.slice(0, -2) + '  if (!saneUpdate(bodies[i].pos.xyz - pos.xyz, bodies[i].rot)) {\n    bodies[i].pos = pos;\n    bodies[i].rot = rot;\n  }\n}\n', "finishBody's update");
    } else {
      // A position-precision variant keeps part of the move in inertialPos: tested before anything is written
      out = rewrite(out, EQ4, `${EQ4}  if (!saneUpdate(vec3f(v1, v2, v3), qadd(rot, -vec3f(w1, w2, w3)))) { return; }\n`, "finishBody's update (position precision)");
    }
    out += SANE_UPDATE_WGSL;
  }
  return out;
}
