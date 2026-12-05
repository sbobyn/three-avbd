// Opt-in pull threshold on fixed joints (STE-3338, 2026-12-04; the CPU reference is ../ref/forces.ts Joint
// `fracturePull`): a variant of the solve module, made by rewriting the fixed joint's fracture test in its
// text, as ./wgsl-hinge-servo.ts does. A solver none of whose joints has one compiles the module it did,
// byte for byte (GpuSolver3D.enablePullThreshold compiles this on the first one). The rewrite names the
// exact text it replaces and fails loudly if a later edit of ./wgsl-solve.ts moved it.
//
// Why a second word: the fracture word (lamLin.w, layout.ts) holds one threshold on |λ_ang|, and its
// sign extends it to |λ_lin| at the same magnitude (breakOnPull). A yield in N·m and a pull in N cannot
// share it: with the pull's newtons in that word, an angular force past it skips the yield's cut-back
// and breaks the joint, at a torque of the pull threshold times the torque arm, which grows with the
// bodies' size (tests-gpu/joint-pull.gpu.test.ts shows it).
//
// The word: J_PULL (rA.w) of a T_JOINT record, which nothing else reads on a T_JOINT (a spring's rest, a
// hinge's or a twist's lower limit, a distance element's rest are other types' rA.w). Above 0: the joint
// also breaks once |λ_lin| passes it (N), whatever its fracture word says; 0 (as every record is
// zero-filled): none, and the joint breaks exactly as before.

function rewrite(code: string, from: string, to: string, what: string): string {
  const parts = code.split(from);
  if (parts.length !== 2) throw new Error(`joint pull: the module holds ${what} ${parts.length - 1} times, not once; update ./wgsl-joint-pull.ts`);
  return parts.join(to);
}

const FRACTURE_TEST =
  '  let linear = frac < 0.0 && dot(lamLin.xyz, lamLin.xyz) > limit * limit;\n' +
  '  if ((limit < BIG && (dot(lamAng.xyz, lamAng.xyz) > limit * limit || linear)) || bentOff) {\n';

const PULL_FRACTURE_TEST =
  '  // The pull threshold (./wgsl-joint-pull.ts): |λ_lin| past rA.w (N) breaks it, apart from the fracture word\n' +
  '  let pull = k.rA.w;\n' +
  '  let linear = (frac < 0.0 && limit < BIG && dot(lamLin.xyz, lamLin.xyz) > limit * limit) || (pull > 0.0 && dot(lamLin.xyz, lamLin.xyz) > pull * pull);\n' +
  '  if ((limit < BIG && dot(lamAng.xyz, lamAng.xyz) > limit * limit) || linear || bentOff) {\n';

/** The solve module `code` with the fixed joint's pull threshold (any built-in solve module: every one holds T_JOINT's dual). */
export function pullSolveWGSL(code: string): string {
  return rewrite(code, FRACTURE_TEST, PULL_FRACTURE_TEST, "the fixed joint's fracture test");
}
