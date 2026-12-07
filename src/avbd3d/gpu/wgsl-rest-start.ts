// Opt-in rest start for rigid bodies only (STE-3773, 2026-12-06; docs/FINDINGS.md 2026-12-06 "Start at rest holds a
// soft body up"; docs/API.md "Start at rest"): a variant of warmStartBodies only, made by rewriting its slow test in
// the built-in solve module's text and compiled into a module of its own, which only the warmStartBodies pipeline is
// made from. A solver without the option compiles and binds what it did, byte for byte. The rewrite names the exact
// line it replaces and fails loudly if a later edit of ./wgsl-solve.ts moved it. GPU only: the CPU reference has no
// startAtRest (docs/FINDINGS.md Stage 8m).
//
// Why: startAtRest (on by default) starts a dynamic body slower than REST_SPEED from its step-start pose x- instead
// of x- + v·dt + w·g·dt². The rule was made for stacks of rigid bodies, whose contacts never correct the
// extrapolated guess at few iterations. A particle held by stiff elements (tets at their full material stiffness)
// is the opposite case: one sweep moves it only (m/dt²)/(m/dt² + K) of the way to its inertial target while its
// neighbours stay behind, so from x- a soft body gains a small fraction of g·dt² per step, stays under REST_SPEED,
// and so is started at rest again next step: it creeps down instead of falling or sagging. From the extrapolated
// start every particle has already moved by the same v·dt + g·dt², which stretches nothing.
//
// The variant: a particle (shape code SHAPE_PARTICLE) is never slow, so never started at rest; rigid bodies keep the
// rule. It adds no binding and composes with ./wgsl-moving-support.ts, which rewrites the next line.

import { SHAPE_PARTICLE } from './layout.ts';

/** The slow test it rewrites (./wgsl-solve.ts warmStartBodies). */
const SLOW = '  let slow = length(vel.xyz) + length(angVel) * bodies[i].moment.w < REST_SPEED;\n';

const RIGID_SLOW = `  let slow = length(vel.xyz) + length(angVel) * bodies[i].moment.w < REST_SPEED && bodies[i].angVel.w != ${SHAPE_PARTICLE}.0;\n`;

/** The built-in solve module `code` (through any other variant) with warmStartBodies' rest start for rigid bodies only; for its warmStartBodies only. */
export function restStartRigidWGSL(code: string): string {
  const parts = code.split(SLOW);
  if (parts.length !== 2) throw new Error(`restStartRigidWGSL: the solve module holds warmStartBodies' slow test ${parts.length - 1} times, not once; update ./wgsl-rest-start.ts`);
  return parts.join(RIGID_SLOW);
}

/** The text the option replaces and what replaces it (for tests). */
export const REST_START_RIGID_REWRITE = Object.freeze({ from: SLOW, to: RIGID_SLOW });
