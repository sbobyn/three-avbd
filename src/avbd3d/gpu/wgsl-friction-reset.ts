// Opt-in friction penalty reset (STE-3763, 2026-12-05; docs/FINDINGS.md 2026-12-05 "`frictionPenaltyReset`" and
// "Where the GPU's slow sliding friction lives"): a variant of the contact dual (dualManifold) only, made by rewriting
// its stick update in the built-in solve module's text, as ./wgsl-exact-spin.ts does for updateVelocities. A solver
// without the option compiles what it did, byte for byte. The rewrite names the exact lines it replaces and fails
// loudly if a later edit of ./wgsl-solve.ts moved them.
//
// Why: the dual ramps a friction row's penalty by β|C| only while its force is inside the cone (Eq. 16), and once the
// row is clamped the penalty only decays, by γ a step. A brief in-cone spell with a large C (the first step of a slide
// from a contact that kept its stick anchors, a platform's first step) ramps it above the body's m/dt² (320 against
// 97, 243 against 24), and the clamped row then carries that stiffness in the primal's Hessian for the whole slide,
// so each iteration moves the body by only a fraction of what its constant friction force would: 10 iterations give
// μ_eff 0.235 on the rider and a settled slide 1.25× too long.
//
// The variant: in the dual, a contact whose tangential force the cone clamped has its two tangential penalties set to
// PENALTY_MIN (the floor the warm start gives friction rows; FRICTION_MASS_PENALTY is off). A row inside the cone in
// that iteration is untouched (its ramp and stick bit as before); a contact that never reaches the cone runs as
// before. A contact that clamps in some iteration and sticks again later re-ramps from PENALTY_MIN. Every manifold
// contact the dual updates (rigid and particle) is covered. No binding changes.
// The CPU reference has no counterpart: its parity for this option is not established (docs/FINDINGS.md).

/** dualManifold's stick update, the end of its in-cone branch (./wgsl-solve.ts). */
const STICK_END = '      contacts[c].key = (k.key & ~STICK_BIT) | select(0u, STICK_BIT, stick);\n    }\n    contacts[c].pen = pen;\n';

const STICK_END_RESET =
  '      contacts[c].key = (k.key & ~STICK_BIT) | select(0u, STICK_BIT, stick);\n' +
  '    } else {\n' +
  '      // Friction penalty reset (./wgsl-friction-reset.ts): a clamped row carries no stale stiffness\n' +
  '      pen.y = PENALTY_MIN;\n' +
  '      pen.z = PENALTY_MIN;\n' +
  '    }\n' +
  '    contacts[c].pen = pen;\n';

/** The built-in solve module `code` (any of them, through any other variant) with the friction penalty reset when `on`; `code` itself otherwise. */
export function frictionPenaltyResetWGSL(code: string, on: boolean): string {
  if (!on) return code;
  const parts = code.split(STICK_END);
  if (parts.length !== 2) throw new Error(`frictionPenaltyResetWGSL: the solve module holds dualManifold's stick update ${parts.length - 1} times, not once; update ./wgsl-friction-reset.ts`);
  return parts.join(STICK_END_RESET);
}
