// Opt-in shared friction penalty (STE-3787, 2026-12-29; docs/FINDINGS.md 2026-12-29 "A fast box curves off its line"): a
// variant of the contact dual (dualManifold) only, made by rewriting its two tangential ramp lines in the built-in solve
// module's text, as ./wgsl-friction-reset.ts does for the lines after them. A solver without the option compiles what it
// did, byte for byte. The rewrite names the lines it replaces and fails loudly if a later edit of ./wgsl-solve.ts moved
// them.
//
// Why: the dual ramps each tangential row's penalty by β times that row's own slip (Eq. 16). In a slide the row with more
// slip gets stiffer as well as further from its target, so the friction force (k_y C_y, k_z C_z) leans towards it instead
// of pointing straight against the motion. The larger velocity component is braked too hard and the smaller too little,
// and the body curves off its line, however small the step: 8.6° for a box at 50 m/s, 5.6° for one at 3 m/s.
//
// The variant: both rows ramp together, by β times the length of the slip, from the stiffer of the two. The cone, the
// normal row and the stick bit are as before. Vertex-triangle contacts have their own dual (./wgsl-mesh-contact.ts) and
// are not covered. GPU only: the CPU reference ramps per row, as upstream does.

/** dualManifold's tangential ramp (./wgsl-solve.ts), whose upper bound ./wgsl-stability.ts may have replaced. */
const RAMP = /( +)pen\.y = min\(pen\.y \+ params\.betaLin \* abs\(e\.C\.y\), (\w+)\);\n +pen\.z = min\(pen\.z \+ params\.betaLin \* abs\(e\.C\.z\), \2\);\n/g;

/** The built-in solve module `code` (any of them, through any other variant) with one penalty for both tangential rows when `on`; `code` itself otherwise. */
export function sharedFrictionPenaltyWGSL(code: string, on: boolean): string {
  if (!on) return code;
  const dual = code.indexOf('fn dualManifold('), end = code.indexOf('\n}\n', dual), body = dual < 0 ? '' : code.slice(dual, end), found = [...body.matchAll(RAMP)].length;
  if (found !== 1) throw new Error(`sharedFrictionPenaltyWGSL: the solve module holds dualManifold's tangential ramp ${found} times, not once; update ./wgsl-shared-friction.ts`);
  return code.slice(0, dual) + body.replace(RAMP, '$1// Shared friction penalty (./wgsl-shared-friction.ts): friction pulls straight against the slip\n$1pen.y = min(max(pen.y, pen.z) + params.betaLin * length(e.C.yz), $2);\n$1pen.z = pen.y;\n') + code.slice(end);
}
