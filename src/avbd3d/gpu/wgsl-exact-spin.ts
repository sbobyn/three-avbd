// Opt-in exact spin (STE-3698, 2026-12-04; docs/API.md "Exact spin"; the reference's counterpart is
// Solver.exactSpin, ../ref/solver.ts): a variant of the built-in solve module, made by rewriting the
// angular velocity update in its text, as ./wgsl-body-inertia.ts does. A solver without the option
// compiles the module it did, byte for byte. The rewrite names the exact line it replaces and fails
// loudly if a later edit of ./wgsl-solve.ts moved it.
//
// Why: the step turns a rotation by qadd(q, ωh) = normalize(q + ½(ωh, 0)·q), and the velocity update
// reads ω back as qsub(q, q⁻)/h = 2·vec(q·q⁻⁻¹)/h. The two are not inverses: a free body turned by ω
// reads back ω / √(1 + (ωh)²/4), so a free spin decays by 1/ω² − 1/ω₀² = n h²/4 after n steps (×0.9258 of
// |L| after 10 s at 2 rad/s and 60 Hz), in upstream avbd-demo3d as here. The variant reads ω back as
// 2·vec(Δq) / (Δq.w h), Δq = q·q⁻⁻¹ taken with Δq.w ≥ 0: the step's exact inverse, so qadd(q⁻, ωh)
// turns by Δq again and a free spin keeps its rate. Δq.w is floored at ½ (a turn of 120° in one step;
// 208 rad/s at 60 Hz through qadd), past which the read-back stays bounded at 4/h instead of growing
// without limit. Positions, the primal and the contacts are untouched.

function rewrite(code: string, from: string, to: string, what: string): string {
  const parts = code.split(from);
  if (parts.length !== 2) throw new Error(`exactSpinWGSL: the solve module holds ${what} ${parts.length - 1} times, not once; update ./wgsl-exact-spin.ts`);
  return parts.join(to);
}

const VELOCITY_UPDATE = '    bodies[i].angVel = vec4f(qsub(bodies[i].rot, bodies[i].initialRot) / params.dt, bodies[i].angVel.w);\n';

// The vector part of q0 * conj(q0) is zero. Subtract the nearby quaternions
// before multiplication so a small turn never subtracts O(1) products.
// As in position precision, keep this difference opaque to reassociation on Metal.
const EXACT_VELOCITY_UPDATE =
  '    // Exact spin (./wgsl-exact-spin.ts): the inverse of qadd, 2 vec(Δq) / (Δq.w h)\n' +
  '    let q0 = bodies[i].initialRot;\n' +
  '    let q1 = bodies[i].rot;\n' +
  '    let close = select(q1, -q1, dot(q0, q1) < 0.0);\n' +
  '    let difference = select(close - q0, vec4f(0.0), params.dt < 0.0);\n' +
  '    let near = vec4f(qmul(difference, qconj(q0)).xyz, dot(close, q0)) / dot(q0, q0);\n' +
  '    bodies[i].angVel = vec4f(near.xyz * (2.0 / max(near.w, 0.5)) / params.dt, bodies[i].angVel.w);\n';

/** The built-in solve module `code` (any of them, through any other variant) with the exact spin update when `on`; `code` itself otherwise. */
export function exactSpinWGSL(code: string, on: boolean): string {
  if (!on) return code;
  return rewrite(code, VELOCITY_UPDATE, EXACT_VELOCITY_UPDATE, "updateVelocities' angular velocity");
}
