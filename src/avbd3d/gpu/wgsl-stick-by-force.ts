// Opt-in stick by force (STE-3767, 2026-12-05; docs/FINDINGS.md 2026-12-05 "Stick rules against the creep", "Stick by
// force and carried round slip in the reference" and "`stickByForce` on the GPU"): variants of the built-in solve
// module (the contact dual), of every built-in contacts module (copyContacts) and of emitStaged (its compound reuse
// branch), made by rewriting their text, as ./wgsl-release-sliding-anchors.ts and ./wgsl-friction-reset.ts do. A solver
// without the option compiles what it did, byte for byte. Each rewrite names the exact line it extends and fails loudly
// if a later edit moved it.
//
// Why: the dual sets a contact's stick bit only while its force is inside the cone and |C_t| < STICK_THRESH (1e-5 m),
// and leaves it as it was at the cone. A body that moves more than 10 µm in a step is then never stuck: its anchors
// are taken afresh each step, so friction resists only that step's motion and it creeps (the pour's tipped tables,
// #366).
//
// The variant (the CPU reference's Solver.stickByForce, same rule and constant):
// - The dual, after its own stick update: the bit is set when λ_n pushes and |λ_t| < STICK_FORCE_FRACTION (0.99) of
//   μ|λ_n| (e.bounds), whatever |C_t| is, and cleared otherwise (at the cone too; always for a frictionless contact).
// - The reuse paths honour the bit. copyContacts (reuseContacts) and emitStaged's compound child-pair reuse branch keep
//   a contact's anchors whatever its bit says while neither body has moved REUSE_LIN_TOL; with the option a contact
//   whose bit is clear has its B anchor moved under A's along the tangents (its tangential C0 zero, the normal row as
//   it was), as fresh anchors would give and as ./wgsl-release-sliding-anchors.ts does for a contact at the cone.
//   Without this a contact that is not stuck keeps stale anchors on a box plane.
// - The narrowphase, emitStaged's matched warm start, the CCD variants and the SDF bridge already keep anchors only
//   while the bit is set (their own extra conditions as they are): unchanged, and they follow the new bit.
// No binding changes in any module.

import { STICK_FORCE_FRACTION } from '../ref/body.ts';

/** The share of the friction cone under which a contact's force counts as holding (../ref/body.ts, shared with the reference). */
export { STICK_FORCE_FRACTION };

function rewrite(code: string, from: string, to: string, what: string, fn: string): string {
  const parts = code.split(from);
  if (parts.length !== 2) throw new Error(`${fn}: the module holds ${what} ${parts.length - 1} times, not once; update ./wgsl-stick-by-force.ts`);
  return parts.join(to);
}

/** dualManifold's penalty write, after its stick update (./wgsl-solve.ts; ./wgsl-friction-reset.ts keeps it). */
const DUAL_PEN = '    contacts[c].pen = pen;\n  }\n}\n';
const DUAL_PEN_FORCE =
  '    contacts[c].pen = pen;\n' +
  '    // Stick by force (./wgsl-stick-by-force.ts): the bit from the force alone, cleared at the cone\n' +
  `    let held = e.F.x < 0.0 && length(e.F.yz) < ${STICK_FORCE_FRACTION} * e.bounds;\n` +
  '    contacts[c].key = (k.key & ~STICK_BIT) | select(0u, STICK_BIT, held);\n' +
  '  }\n}\n';

/** The built-in solve module `code` (any of them, through any other variant) with the stick bit set by force when `on`; `code` itself otherwise. */
export function stickByForceSolveWGSL(code: string, on: boolean): string {
  if (!on) return code;
  return rewrite(code, DUAL_PEN, DUAL_PEN_FORCE, "dualManifold's penalty write", 'stickByForceSolveWGSL');
}

/** The force test stickByForceSolveWGSL adds to the dual (above). */
const HELD_FORCE = `    let held = e.F.x < 0.0 && length(e.F.yz) < ${STICK_FORCE_FRACTION} * e.bounds;\n`;

/** A WGSL f32 literal of `x` (always with a decimal point or an exponent). */
const f32 = (x: number): string => { const t = String(x); return /[.e]/.test(t) ? t : `${t}.0`; };

/**
 * Stick slip limit (STE-3767, 2026-12-06; GpuSolverOptions.stickSlipLimit, the reference's Solver.stickSlipLimit): a
 * solve module made with stickByForce (`code`), its force test extended so that a contact whose anchors are `limit`
 * metres or more apart along the contact plane at the step's end (|C_t + α·C0_t| of the dual's iteration) is not
 * stuck either; it takes fresh anchors next step, as one at the cone does. Why: with the force test alone a soft
 * friction row (a landing, a re-keyed point) lets the anchors come apart by centimetres while "stuck", and the row
 * then pulls the body back toward where it first touched (docs/FINDINGS.md 2026-12-06). `limit` undefined: `code`
 * itself, so stickByForce alone compiles what it did, byte for byte. The limit is a constant of the module's text.
 */
export function stickSlipLimitWGSL(code: string, limit: number | undefined): string {
  if (limit === undefined) return code;
  return rewrite(
    code,
    HELD_FORCE,
    '    // Stick slip limit (./wgsl-stick-by-force.ts): not stuck once the anchors are that far apart along the plane\n' +
      `    let held = e.F.x < 0.0 && length(e.F.yz) < ${STICK_FORCE_FRACTION} * e.bounds && length(e.C.yz + pc.alpha * vec2f(k.c0y, k.c0z)) < ${f32(limit)};\n`,
    "the dual's force test (stickByForce)",
    'stickSlipLimitWGSL',
  );
}

/** The stick bit's write stickByForceSolveWGSL adds to the dual (above). */
const HELD_KEY = '    contacts[c].key = (k.key & ~STICK_BIT) | select(0u, STICK_BIT, held);\n';

/**
 * Stick depth limit (STE-3767, 2026-12-06; GpuSolverOptions.stickDepthLimit, the reference's Solver.stickDepthLimit): a
 * solve module made with stickByForce (`code`, through stickSlipLimitWGSL or not), its bit also clear while the
 * contact is `depth` metres or more deep (−(C_n + α·C0_n) of the dual's iteration). Why: a brick that lands at 10 m/s
 * is caught 130-180 mm inside the one below and pushed out over many steps; stick by force during that push-out
 * changes how the rows stand while the next ones land (docs/FINDINGS.md 2026-12-06 "Why `stickByForce` throws").
 * `depth` undefined: `code` itself, byte for byte. The limit is a constant of the module's text.
 */
export function stickDepthLimitWGSL(code: string, depth: number | undefined): string {
  if (depth === undefined) return code;
  return rewrite(
    code,
    HELD_KEY,
    '    // Stick depth limit (./wgsl-stick-by-force.ts): not stuck while the contact is that deep\n' +
      `    contacts[c].key = (k.key & ~STICK_BIT) | select(0u, STICK_BIT, held && -(e.C.x + pc.alpha * k.c0x) < ${f32(depth)});\n`,
    "the dual's stick write (stickByForce)",
    'stickDepthLimitWGSL',
  );
}

/** copyContacts' copy of a contact (./wgsl-collision.ts makeContactsTemplate). */
const COPY_K = '    var k = prevContacts[prev.ids.z + i];\n';
const COPY_K_FORCE =
  COPY_K +
  '    // Stick by force (./wgsl-stick-by-force.ts): a contact that is not stuck takes fresh tangential anchors here too\n' +
  '    if ((k.key & STICK_BIT) == 0u) {\n' +
  '      let d0 = (qrotate(qA, k.rA) + pA) - (qrotate(qB, k.rB) + pB);\n' +
  '      k.rB = k.rB + qrotate(qconj(qB), basis[1] * dot(basis[1], d0) + basis[2] * dot(basis[2], d0));\n' +
  '    }\n';

/** The built-in contacts module `code` (any of them, through any other variant) with the reuse path honouring the stick bit when `on`; `code` itself otherwise. */
export function stickByForceContactsWGSL(code: string, on: boolean): string {
  if (!on) return code;
  return rewrite(code, COPY_K, COPY_K_FORCE, "copyContacts' copy", 'stickByForceContactsWGSL');
}

/** The compound variant's child-pair reuse branch, its anchors copied (makeEmitStagedWGSL(true)). */
const EMIT_REUSE_RB = '      rB = k.rB;\n';
const EMIT_REUSE_RB_FORCE =
  EMIT_REUSE_RB +
  '      // Stick by force (./wgsl-stick-by-force.ts): a contact that is not stuck takes fresh tangential anchors here too\n' +
  '      if (stick == 0u) {\n' +
  '        let d1 = (qrotate(qA, rA) + pA) - (qrotate(qB, rB) + pB);\n' +
  '        rB = rB + qrotate(qconj(qB), basis[1] * dot(basis[1], d1) + basis[2] * dot(basis[2], d1));\n' +
  '      }\n';
/** The compound variant's reuse branch opens with this line (makeEmitStagedWGSL(true)). */
const EMIT_REUSE_BRANCH = '    if (reuse >= 0) {\n';

/** emitStaged `code` (plain or compound, through any other variant) with its compound reuse branch honouring the stick bit when `on`; `code` itself otherwise (and for the plain variant, which has no reuse branch). */
export function stickByForceEmitStagedWGSL(code: string, on: boolean): string {
  if (!on || !code.includes(EMIT_REUSE_BRANCH)) return code;
  return rewrite(code, EMIT_REUSE_RB, EMIT_REUSE_RB_FORCE, "emitStaged's compound reuse branch", 'stickByForceEmitStagedWGSL');
}
