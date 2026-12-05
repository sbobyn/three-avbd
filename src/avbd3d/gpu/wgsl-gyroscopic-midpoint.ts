// Opt-in gyroscopic midpoint (STE-3696 follow-on, 2026-12-04; docs/API.md "Gyroscopic midpoint"; the reference's
// counterpart is Solver.gyroscopicMidpoint, ../ref/solver.ts gyroscopicMidpoint): a variant of the body-frame
// inertia module (./wgsl-body-inertia.ts), made by rewriting its one call of gyroscopicSpin in warmStartBodies. A
// solver without the option compiles the module it did, byte for byte. The rewrite names the exact line it replaces
// and fails loudly if a later edit moved it.
//
// Why: body-frame inertia predicts the angular velocity with one Newton step of implicit Euler on the body-frame
// Euler equations, I ω' + h ω' × I ω' = I ω, which loses energy and |L| on any spin off a principal axis (a 1 x 2 x 3
// box at 3 rad/s keeps 0.90 of |L| after 10 s at 60 Hz with exactSpin; a needle 0.7 % at 30 rad/s). Solving it to
// convergence does not help: the loss is implicit Euler's own. The implicit midpoint rule,
// I (ω' − ω) + h m × I m = 0 with m = (ω + ω') / 2, keeps both (they are quadratic in ω); three Newton steps from ω
// converge to 1e-5 up to 2 rad a step (two do not past about 1 rad a step).

function rewrite(code: string, from: string, to: string, what: string): string {
  const parts = code.split(from);
  if (parts.length !== 2) throw new Error(`gyroscopicMidpointWGSL: the solve module holds ${what} ${parts.length - 1} times, not once; update ./wgsl-gyroscopic-midpoint.ts`);
  return parts.join(to);
}

const SPIN = '  let spin = gyroscopicSpin(rot, bodies[i].moment.xyz, angVel, dt, dynamic);\n';
const MIDPOINT_SPIN = '  let spin = gyroscopicMidpoint(rot, bodies[i].moment.xyz, angVel, dt, dynamic);\n';

/** The midpoint predictor, beside gyroscopicSpin (module scope: WGSL declarations may follow their use). */
export const GYROSCOPIC_MIDPOINT_WGSL = /* wgsl */ `// Gyroscopic midpoint (wgsl-gyroscopic-midpoint.ts)
/**
 * As gyroscopicSpin, by the implicit midpoint rule (../ref/solver.ts gyroscopicMidpoint): three Newton steps from
 * w of I (w' − w) + dt m × I m = 0, m = (w + w') / 2, in the body frame at rotation q. Equal moments, a fixed body,
 * a singular Jacobian or a non-finite result give w back; a result that would grow |I w| is scaled back to it.
 */
fn gyroscopicMidpoint(q: vec4f, I: vec3f, w: vec3f, dt: f32, dynamic: bool) -> vec3f {
  if (!dynamic || (I.x == I.y && I.y == I.z)) { return w; }
  let wb = qrotate(qconj(q), w);
  let e0 = vec3f(1.0, 0.0, 0.0);
  let e1 = vec3f(0.0, 1.0, 0.0);
  let e2 = vec3f(0.0, 0.0, 1.0);
  let h = dt * 0.5;
  var x = wb;
  for (var step = 0; step < 3; step++) {
    let m = (wb + x) * 0.5;
    let L = I * m;
    let f = I * (x - wb) + cross(m, L) * dt;
    let j0 = e0 * I.x + (cross(m, e0 * I.x) - cross(L, e0)) * h;
    let j1 = e1 * I.y + (cross(m, e1 * I.y) - cross(L, e1)) * h;
    let j2 = e2 * I.z + (cross(m, e2 * I.z) - cross(L, e2)) * h;
    let det = dot(j0, cross(j1, j2));
    if (!(abs(det) > 0.0)) { return w; }
    x = x - vec3f(dot(cross(j1, j2), f), dot(cross(j2, j0), f), dot(cross(j0, j1), f)) / det;
  }
  if (!all(abs(x) < vec3f(BIG))) { return w; }
  let before = length(I * wb);
  let after = length(I * x);
  if (after > before) { x = x * (before / after); }
  return qrotate(q, x);
}
`;

/**
 * The body-frame inertia module `code` (./wgsl-body-inertia.ts bodyFrameInertiaWGSL with `on`, through any later
 * variant) with the midpoint predictor when `on`; `code` itself otherwise.
 */
export function gyroscopicMidpointWGSL(code: string, on: boolean): string {
  if (!on) return code;
  return `${GYROSCOPIC_MIDPOINT_WGSL}\n${rewrite(code, SPIN, MIDPOINT_SPIN, "warmStartBodies' gyroscopicSpin call")}`;
}
