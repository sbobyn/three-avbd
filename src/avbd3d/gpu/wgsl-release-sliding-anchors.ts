// Opt-in release of sliding contacts' anchors (STE-3764, 2026-12-05; docs/FINDINGS.md 2026-12-05
// "`releaseSlidingAnchors`"): a variant of the built-in contacts module (the narrowphase's warm start and
// copyContacts) made by rewriting its text, as ./wgsl-hull-vertices.ts does. A solver without the option compiles what
// it did, byte for byte. The rewrite names the exact lines it extends and fails loudly if a later edit of
// ./wgsl-collision.ts moved them.
//
// Why: a contact keeps its old anchors while its stick bit is set, and the dual updates the stick bit only while the
// row's force is inside the friction cone (Eq. 16, as the reference and avbd-demo3d do). A contact that slides clamped
// at the cone from its first iteration (a light box pushed from rest, any box pushed up a slope it rested on) keeps
// the stick bit and the anchors of where it rested. Once it stops, its tangential rows are inside the cone and recover
// (1 − α) of that stale error each step: the box moves back toward where it rested at 0.01 × C0 / dt (0.11 m/s from
// 0.375 m at 1/30; 0.14 m/s from 0.235 m on a 20° slope at 1/60), until the residual clears the stick bit or the box
// is back. The reuse path (copyContacts, reuseContacts on) keeps anchors whatever the stick bit says.
//
// The variant (2D upstream's rule, avbd-demo2d's |λ_t| < μ|λ_n|): at the start of a step, a contact whose last
// tangential force was at the cone (|λ_t| ≥ SLIDING_CONE_FRACTION μ|λ_n|, λ_t not zero) was sliding: the narrowphase
// clears its stick bit, so it takes this step's points as its anchors, and copyContacts clears its stick bit and moves
// its B anchor under A's so that its tangential C0 is zero (the normal row as it was). A contact inside the cone keeps
// its anchors as before, so a sticking contact is untouched. Only the built-in narrowphase's contacts (boxes, spheres,
// hulls, capsules, particles): the geometry path (meshes, heightfields, compounds through it) and an SDF backend keep
// their anchors as without it. No binding changes. The CPU reference's counterpart is Solver.releaseSlidingAnchors.

import { SLIDING_CONE_FRACTION } from '../ref/body.ts';

/** The share of the friction cone at which a contact's last force counts as sliding (../ref/body.ts, shared with the reference). */
export { SLIDING_CONE_FRACTION };

/** The narrowphase's warm start of a matched contact (./wgsl-collision.ts makeContactsTemplate). */
const NARROWPHASE_STICK = '      stick = prev.key & STICK_BIT;\n';
const NARROWPHASE_RELEASE =
  NARROWPHASE_STICK +
  '      // Release sliding anchors (./wgsl-release-sliding-anchors.ts): last step\'s force was at the cone\n' +
  '      if (slidingAtCone(prev.lam, sqrt(bodies[a].pos.w * bodies[b].pos.w))) { stick = 0u; }\n';

/** copyContacts' C(x-) from the kept anchors. */
const COPY_D = '    let d = (qrotate(qA, k.rA) + pA) - (qrotate(qB, k.rB) + pB);\n';
const COPY_RELEASE =
  '    var d = (qrotate(qA, k.rA) + pA) - (qrotate(qB, k.rB) + pB);\n' +
  '    // Release sliding anchors (./wgsl-release-sliding-anchors.ts): B\'s anchor under A\'s along the tangents\n' +
  '    if (slidingAtCone(k.lam, prev.geo.w)) {\n' +
  '      k.key = k.key & ~STICK_BIT;\n' +
  '      k.rB = k.rB + qrotate(qconj(qB), basis[1] * dot(basis[1], d) + basis[2] * dot(basis[2], d));\n' +
  '      d = (qrotate(qA, k.rA) + pA) - (qrotate(qB, k.rB) + pB);\n' +
  '    }\n';

const SLIDING_AT_CONE = /* wgsl */ `
/** Release sliding anchors (./wgsl-release-sliding-anchors.ts): last step's tangential force at the cone. */
fn slidingAtCone(lam: vec3f, friction: f32) -> bool {
  let t = length(lam.yz);
  return t > 0.0 && t >= ${SLIDING_CONE_FRACTION} * friction * abs(lam.x);
}
`;

function rewrite(code: string, from: string, to: string, what: string): string {
  const parts = code.split(from);
  if (parts.length !== 2) throw new Error(`releaseSlidingAnchorsWGSL: the contacts module holds ${what} ${parts.length - 1} times, not once; update ./wgsl-release-sliding-anchors.ts`);
  return parts.join(to);
}

/** The built-in contacts module `code` (any of them, through any other variant) with sliding contacts' anchors released when `on`; `code` itself otherwise. */
export function releaseSlidingAnchorsWGSL(code: string, on: boolean): string {
  if (!on) return code;
  const s = rewrite(code, NARROWPHASE_STICK, NARROWPHASE_RELEASE, "the narrowphase's stick warm start");
  return rewrite(s, COPY_D, COPY_RELEASE, "copyContacts' C(x-)") + SLIDING_AT_CONE;
}
