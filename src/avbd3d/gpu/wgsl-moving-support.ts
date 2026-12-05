// Opt-in rest start off on a moving support (STE-3761, 2026-12-05; docs/FINDINGS.md 2026-12-05 "A rider left behind
// on a reversing platform" and "startAtRestMovingSupport"; docs/API.md under `moveTo`): a variant of warmStartBodies
// only, made by rewriting its rest test in the built-in solve module's text and compiled into a module of its own,
// which only the warmStartBodies pipeline is made from. A solver without the option compiles and binds what it did,
// byte for byte. The rewrite names the exact line it replaces and fails loudly if a later edit of ./wgsl-solve.ts
// moved it. GPU only: the CPU reference has no startAtRest (docs/FINDINGS.md Stage 8m).
//
// Why: startAtRest (on by default) starts a dynamic body slower than REST_SPEED from its step-start pose x- instead
// of x- + v·dt + w·g·dt². A body riding a fixed body that moves (a moveTo platform, a conveyor, a turntable) slows
// below REST_SPEED where the platform turns; from then on each step throws its v·dt away, and a friction row at its
// bound wins back only that much in 10 iterations, so the rider keeps its speed while the platform turns away.
//
// The variant: a dynamic body with a contact against a fixed body (size.w <= 0) whose record holds a nonzero vel or
// angVel when warmStartBodies runs (the same test warmStartBodies uses to move a fixed body by its velocity this
// step) is never started at rest. It is found through the body's adjacency (built this step, before the solve's
// pre-passes) and the manifolds' body pair. It reads no partner pose (a fixed partner's own thread moves it in the same
// dispatch) and reads vel and angVel only of a fixed partner (a dynamic one's may be written in the same dispatch).
// Only bodies the rest test would start at rest look: with startAtRest off, the variant does nothing. A sensor's
// pair counts too (the variant reads no contacts). Bindings: warmStartBodies' own group gains adj (5) and manifolds
// (8), read-only: four storage buffers with bodies and aux.

/** The rest test it rewrites (./wgsl-solve.ts warmStartBodies). */
const AT_REST = '  let atRest = (params.flags & FLAG_START_AT_REST) != 0u && slow;\n';

const MOVING_AT_REST = '  let atRest = (params.flags & FLAG_START_AT_REST) != 0u && slow && !onMovingSupport(i);\n';

const ON_MOVING_SUPPORT = /* wgsl */ `
// Moving support (./wgsl-moving-support.ts): whether dynamic body i has a contact pair with a fixed body that moves
// by its velocity this step
fn onMovingSupport(i: u32) -> bool {
  if (bodies[i].size.w <= 0.0) { return false; }
  let end = adj[i + 1u];
  for (var e = adj[i]; e < end; e++) {
    let id = adj[params.adjListOffset + e];
    if (id < params.jointCount) { continue; }
    let m = id - params.jointCount;
    if (m >= arrayLength(&manifolds)) { continue; }
    let ids = manifolds[m].ids;
    let j = select(ids.x, ids.y, ids.x == i);
    if (bodies[j].size.w <= 0.0 && (any(bodies[j].vel.xyz != vec3f(0.0)) || any(bodies[j].angVel.xyz != vec3f(0.0)))) { return true; }
  }
  return false;
}
`;

/** The built-in solve module `code` (through any other variant) with warmStartBodies' moving-support rest test; for its warmStartBodies only. */
export function movingSupportWGSL(code: string): string {
  const parts = code.split(AT_REST);
  if (parts.length !== 2) throw new Error(`movingSupportWGSL: the solve module holds warmStartBodies' rest test ${parts.length - 1} times, not once; update ./wgsl-moving-support.ts`);
  return parts.join(MOVING_AT_REST) + ON_MOVING_SUPPORT;
}
