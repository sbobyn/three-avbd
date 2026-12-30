// Opt-in rest start for held-up bodies only (STE-4395, 2026-12-29; docs/FINDINGS.md 2026-12-29 "Touching boxes hang in
// the air"; docs/API.md "Rest start only where held up"): a variant of warmStartBodies only, made by rewriting its slow
// test in the built-in solve module's text and compiled into a module of its own, which only the warmStartBodies
// pipeline is made from. A solver without the option compiles and binds what it did, byte for byte. The rewrite names
// the exact text it replaces and fails loudly if a later edit of ./wgsl-solve.ts moved it. GPU only: the CPU reference
// has no startAtRest (docs/FINDINGS.md Stage 8m).
//
// Why: startAtRest (on by default) starts a dynamic body slower than REST_SPEED, 0.1 m/s, from its step-start pose x-.
// The rule is for resting stacks, but slow is not the same as resting. A body that has just lost its support is slow
// too, and while it touches others the penalties of its rows hold it to the pose it starts from, so each step throws
// most of its fall away: a cluster of touching boxes can hang in the air, a bent arm on joints topples late.
//
// The variant: a slow body starts at rest only while its contacts hold it up, that is while the contact forces it
// carries over from the last step (lam, already scaled for the warm start) add up along the vertical to at least
// HELD_UP_SHARE of its weight. In a standing stack they add up to all of it. In a falling cluster they are internal,
// push the lower body down as much as the upper one up, and the lowest bodies are never held. Joints and elements do
// not count, and without gravity nothing is held up. Bindings: warmStartBodies' own group gains contacts (4), adj (5)
// and manifolds (8), which it only reads: five storage buffers with bodies and aux. Composes with ./wgsl-rest-start.ts
// (the same line) and ./wgsl-moving-support.ts (the next).
//
// 'loose' (2026-12-30; docs/FINDINGS.md 2026-12-30 "Held up, for loose bodies only") asks the question only of a body
// held by contacts alone. Particles, bodies with a joint or an element and every body without gravity keep the default's
// rule: what hangs from a joint, a rope or a cloth has no contact to carry it, so `true` never lets it come to rest.

import { contactBasis, SHAPE_PARTICLE } from './layout.ts';

/** The share of its weight a body's contacts must carry for the rest start. */
export const HELD_UP_SHARE = 0.5;

/** The limit it rewrites (./wgsl-solve.ts warmStartBodies). */
const LIMIT = 'bodies[i].moment.w < REST_SPEED';

const HELD_LIMIT = 'bodies[i].moment.w < REST_SPEED && heldUp(i, g)';

const heldUpWGSL = (loose: boolean) => /* wgsl */ `
// Held up (./wgsl-rest-support.ts): whether body i's contact forces of the last step carry it against gravity g (along up)
fn heldUp(i: u32, g: f32) -> bool {
${loose ? `  if (bodies[i].size.w <= 0.0) { return false; }
  if (g == 0.0 || bodies[i].angVel.w == ${SHAPE_PARTICLE}.0) { return true; }` : '  if (bodies[i].size.w <= 0.0 || g == 0.0) { return false; }'}
  var push = vec3f(0.0);
  let end = adj[i + 1u];
  for (var e = adj[i]; e < end; e++) {
    let id = adj[params.adjListOffset + e];
    if (id < params.jointCount) { ${loose ? 'return true;' : 'continue;'} }
    let m = id - params.jointCount;
    if (m >= arrayLength(&manifolds)) { ${loose ? 'return true;' : 'continue;'} }
    let mf = manifolds[m];
    var lam = vec3f(0.0);
    let last = min(mf.ids.z + pairCount(mf), params.contactCapacity);
    for (var c = mf.ids.z; c < last; c++) { lam += contacts[c].lam; }
    // lam.x is negative where the pair pushes apart; the normal points from B to A
    let f = ${contactBasis('mf.geo.xyz')} * lam;
    push += select(f, -f, mf.ids.x == i);
  }
  return dot(push, params.up.xyz) * -sign(g) >= ${HELD_UP_SHARE} * bodies[i].size.w * abs(g);
}
`;

/** The built-in solve module `code` (through any other variant) with warmStartBodies' rest start for held-up bodies only (`loose`: asked only of bodies held by contacts alone); for its warmStartBodies only. */
export function restSupportWGSL(code: string, loose = false): string {
  const parts = code.split(LIMIT);
  if (parts.length !== 2) throw new Error(`restSupportWGSL: the solve module holds warmStartBodies' rest limit ${parts.length - 1} times, not once; update ./wgsl-rest-support.ts`);
  return parts.join(HELD_LIMIT) + heldUpWGSL(loose);
}

/** The text the option replaces and what replaces it (for tests). */
export const REST_SUPPORT_REWRITE = Object.freeze({ from: LIMIT, to: HELD_LIMIT });
