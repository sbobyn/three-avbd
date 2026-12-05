// Opt-in step-start lever arms (STE-3762, 2026-12-05; docs/API.md "Step-start lever arms"; docs/FINDINGS.md 2026-12-05
// "`Solver.stepStartArms`"): the GPU form of the 3D reference's Solver.stepStartArms (../ref/solver.ts,
// ../ref/manifold.ts), made by rewriting the lever arms of evalContact (./wgsl-solve.ts CONTACT_EVAL_WGSL) in the
// solve and particle modules' text. A solver without it compiles the modules it did, byte for byte. The rewrite names
// the exact text it replaces and fails loudly if a later edit of ./wgsl-solve.ts moved it.
//
// Why: a contact row's C is C0 (1 − α) + J·Δx with Δθ measured from the step start, but its lever arms are at the
// current rotation (the demo's, for boxes). In a step where the body turns a lot (a landing on an edge or a corner) the
// row then keeps too much energy as spin. With the arms at the step-start rotation, as a rolling (sphere, capsule or
// SDF-rolling) contact already has them, the reference lands on the rigid no-bounce answer. With the option, every
// contact solved through evalContact takes them: bodies, compound parts, meshes, heightfields and SDFs against them,
// and particles against bodies (their own primal; particle contacts have no reference counterpart for this option).
// Stick anchors are untouched. Rolling contacts compute what they did.

const ARMS =
  '  var rotA = A.rot;\n' +
  '  var rotB = B.rot;\n' +
  '  if ((k.key & ~STICK_BIT) == SPHERE_FEATURE || (k.key & SDF_ROLLING_BIT) != 0u) {\n' +
  '    rotA = bodies[A.index].initialRot;\n' +
  '    rotB = bodies[B.index].initialRot;\n' +
  '  }\n';

const STEP_START_ARMS =
  '  // Step-start lever arms (./wgsl-step-start-arms.ts): every contact at the step-start rotation, as a rolling one\n' +
  '  let rotA = bodies[A.index].initialRot;\n' +
  '  let rotB = bodies[B.index].initialRot;\n';

/** The solve or particle module `code` (any module holding evalContact) with step-start lever arms when `on`; `code` itself otherwise. */
export function stepStartArmsWGSL(code: string, on: boolean): string {
  if (!on) return code;
  const parts = code.split(ARMS);
  if (parts.length !== 2) throw new Error(`stepStartArmsWGSL: the module holds evalContact's lever arms ${parts.length - 1} times, not once; update ./wgsl-step-start-arms.ts`);
  return parts.join(STEP_START_ARMS);
}

/** The text the option replaces and what replaces it (for tests). */
export const STEP_START_ARMS_REWRITE = Object.freeze({ from: ARMS, to: STEP_START_ARMS });
