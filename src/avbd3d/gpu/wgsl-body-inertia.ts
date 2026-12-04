// Opt-in body-frame inertia (STE-3696, docs/API.md "Body-frame inertia"): a variant of the built-in
// solve module, made by rewriting the lines below in its text (as ./wgsl-joint-tuning.ts does). A
// solver without the option compiles the module it did, byte for byte. Each rewrite names the exact
// line it replaces and fails loudly if a later edit of ./wgsl-solve.ts moved it, so the variant never
// drops half of itself silently. The reference's counterpart is Solver.bodyFrameInertia (../ref/solver.ts).
//
// Where inertia enters the AVBD step, and what the variant does there:
// - the primal's inertial block (Eqs. 5, 6), M/h² on the diagonal and M/h² (x − x̃) on the right:
//   the angular part becomes R diag(I) Rᵀ / h² with R the step-start rotation (x-, `initialRot`),
//   constant over the iterations, instead of diag(I) / h² about the world axes;
// - the inertial target x̃ and the warm start's extrapolation (Eq. 2): the angular velocity they turn
//   by is predicted with the gyroscopic term, one Newton step of implicit Euler on the body-frame
//   Euler equations (gyroscopicSpin), instead of ω unchanged;
// - the velocity update (BDF1) holds no inertia and is unchanged.
// A body with three equal moments (cube, sphere, particle) skips both and runs the default arithmetic.

/** Replace every occurrence of `from` in `code` by `to`, requiring exactly `count` (`what` names the site). */
function rewrite(code: string, from: string, to: string, what: string, count = 1): string {
  const parts = code.split(from);
  if (parts.length !== count + 1) throw new Error(`bodyFrameInertiaWGSL: the solve module no longer holds ${what} (${parts.length - 1} found, ${count} expected); update ./wgsl-body-inertia.ts`);
  return parts.join(to);
}

/** The helpers the rewritten lines call (module scope: WGSL declarations may follow their use). */
export const BODY_INERTIA_WGSL = /* wgsl */ `// Body-frame inertia (wgsl-body-inertia.ts)
/** s R diag(I) Rᵀ = s Σ_k I_k c_k c_kᵀ, c_k = R e_k, R the rotation of unit quaternion q. */
fn worldInertia(q: vec4f, I: vec3f) -> mat3x3f {
  let c0 = qrotate(q, vec3f(1.0, 0.0, 0.0));
  let c1 = qrotate(q, vec3f(0.0, 1.0, 0.0));
  let c2 = qrotate(q, vec3f(0.0, 0.0, 1.0));
  return outer(c0, c0) * I.x + outer(c1, c1) * I.y + outer(c2, c2) * I.z;
}

/**
 * The angular velocity a torque-free dynamic body turns at over the step (../ref/solver.ts
 * gyroscopicSpin): one Newton step from w of I w' + dt w' × I w' = I w in the body frame at rotation
 * q. Equal moments, a fixed body, a singular Jacobian or a non-finite result give w back; a result
 * that would grow |I w| is scaled back to it.
 */
fn gyroscopicSpin(q: vec4f, I: vec3f, w: vec3f, dt: f32, dynamic: bool) -> vec3f {
  if (!dynamic || (I.x == I.y && I.y == I.z)) { return w; }
  let wb = qrotate(qconj(q), w);
  let L = I * wb;
  let f = cross(wb, L) * dt;
  let e0 = vec3f(1.0, 0.0, 0.0);
  let e1 = vec3f(0.0, 1.0, 0.0);
  let e2 = vec3f(0.0, 0.0, 1.0);
  let j0 = e0 * I.x + (cross(wb, e0 * I.x) - cross(L, e0)) * dt;
  let j1 = e1 * I.y + (cross(wb, e1 * I.y) - cross(L, e1)) * dt;
  let j2 = e2 * I.z + (cross(wb, e2 * I.z) - cross(L, e2)) * dt;
  let det = dot(j0, cross(j1, j2));
  if (!(abs(det) > 0.0)) { return w; }
  var x = wb - vec3f(dot(cross(j1, j2), f), dot(cross(j2, j0), f), dot(cross(j0, j1), f)) / det;
  if (!all(abs(x) < vec3f(BIG))) { return w; }
  let before = length(L);
  let after = length(I * x);
  if (after > before) { x = x * (before / after); }
  return qrotate(q, x);
}
`;

/**
 * The built-in solve module `code` (./wgsl-solve.ts solveBodyAuxWGSL, solveWGSLFor, a native-sensor
 * variant, or any of those through tuneJointsWGSL) with body-frame inertia when `on`; `code` itself
 * otherwise. The direct primal (DIRECT_PRIMAL_WGSL) is appended to this text and calls the rewritten
 * accumulate, so it needs nothing of its own.
 */
export function bodyFrameInertiaWGSL(code: string, on: boolean): string {
  if (!on) return code;
  let s = code;
  // Primal (accumulate, lane 0): the default lines stay and run first, so equal moments keep their bits
  s = rewrite(
    s,
    '    acc.rAng = I * qsub(rot, bodies[i].inertialRot);\n',
    '    acc.rAng = I * qsub(rot, bodies[i].inertialRot);\n' +
      '    if (I.x != I.y || I.y != I.z) {\n' +
      '      acc.ang = worldInertia(bodies[i].initialRot, I);\n' +
      '      acc.rAng = acc.ang * qsub(rot, bodies[i].inertialRot);\n' +
      '    }\n',
    "accumulate's inertial rows",
  );
  // warmStartBodies: the inertial target and the dynamic warm start turn by the predicted spin
  s = rewrite(
    s,
    '  bodies[i].inertialRot = qadd(rot, angVel * dt);\n',
    '  let spin = gyroscopicSpin(rot, bodies[i].moment.xyz, angVel, dt, dynamic);\n  bodies[i].inertialRot = qadd(rot, spin * dt);\n',
    "warmStartBodies' inertial rotation",
  );
  s = rewrite(
    s,
    '    bodies[i].pos = vec4f(pos.xyz + vel.xyz * dt + params.up.xyz * (g * (w * dt * dt)), pos.w);\n    bodies[i].rot = qadd(rot, angVel * dt);\n',
    '    bodies[i].pos = vec4f(pos.xyz + vel.xyz * dt + params.up.xyz * (g * (w * dt * dt)), pos.w);\n    bodies[i].rot = qadd(rot, spin * dt);\n',
    "warmStartBodies' dynamic warm start",
  );
  return `${BODY_INERTIA_WGSL}\n${s}`;
}
