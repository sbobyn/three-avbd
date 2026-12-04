// Rayleigh damping (STE-3653, D3-6, docs/CLOTH_DESIGN.md §1.4; the CPU reference is ../ref/forces.ts
// DistanceConstraint `damping` and ../ref/bending.ts QuadraticBending `damping`; the records are
// layout.ts J_DIST_DAMPING and J_BEND_DAMPING): a variant of the particle primal, made by rewriting
// named lines of its text after ./wgsl-strain-limit.ts's and ./wgsl-bending.ts's. A solver without a
// damped element compiles the modules it did, byte for byte. Each rewrite names the text it replaces
// and fails loudly if a later edit moved it.
//
// Stiffness-proportional damping, β in seconds: the force −β k ∂C/∂x (∂C/∂x · v) with k the material
// stiffness and v the displacement over the step / dt, (x − x⁻) / dt. On a row the particle stamps
// (β/dt) k on the row's Hessian and (β/dt) k (∂C · Δx) on its gradient: a distance element's ±n row
// (a finite stiffness only; a world point's end does not move), whose damping force's magnitude also
// joins its geometric stiffness (n turns with x), and a bending element's K_i √c I rows (exactly
// quadratic: nothing more).
// It has no state, so the solve module (warm start, dual) is unchanged. Under position precision
// (./wgsl-position-precision.ts; the default with bending) dampStep's line is rewritten there to add
// the low words' change over the step (2026-12-04, STE-3700 follow-up: with the high words alone a
// damped sheet 4 km out dissipated nothing like the same sheet at the origin).

/** The displacement over the step of particle (or world point, x < 0) x. */
const DAMPING_HELPERS_WGSL = /* wgsl */ `
fn dampStep(x: i32) -> vec3f {
  if (x < 0) { return vec3f(0.0); }
  return bodies[x].pos.xyz - bodies[x].initialPos.xyz;
}
`;

/** Replace every occurrence of `from` in `code` by `to`; `times` occurrences expected (`what` names the site). */
function rewrite(code: string, from: string, to: string, what: string, times = 1): string {
  const parts = code.split(from);
  if (parts.length !== times + 1) throw new Error(`damping: the module holds ${what} ${parts.length - 1} times, not ${times}; update ./wgsl-damping.ts`);
  return parts.join(to);
}

const PLAIN_GEOMETRIC = '      distanceGeometric(n, r, rg, inv, vec3f(0.0, 0.0, 1.0), n.z).x)) * abs(f);\n';
const LIMITED_GEOMETRIC = '      distanceGeometric(n, r, rg, inv, vec3f(0.0, 0.0, 1.0), n.z).x)) * af;\n';

const HELPERS_AFTER = '  return vec2f(dot(p, p) + dot(rp, rp), dot(q, q) + dot(h, h));\n}\n';

/**
 * The particle primal module `code` (./wgsl-particles.ts, after ./wgsl-strain-limit.ts and
 * ./wgsl-bending.ts if used; `bending`: whether it holds the bending rows) with the damping rows.
 */
export function dampParticlesWGSL(code: string, bending: boolean): string {
  let s = rewrite(code, HELPERS_AFTER, HELPERS_AFTER + DAMPING_HELPERS_WGSL, "distanceGeometric's end");
  const row = '    addLinRow(acc, n * sg, pen, f);\n';
  s = rewrite(
    s,
    row,
    row +
      '    // DistanceConstraint.updatePrimal\'s damping: (β/dt) k on the same row, from n · (Δx_a − Δx_b)\n' +
      '    var fd = 0.0;\n' +
      '    if (k.restStart.z > 0.0 && k.penLin.w < HARD) {\n' +
      '      let kd = k.restStart.z * k.penLin.w / params.dt;\n' +
      '      fd = kd * dot(n, dampStep(a) - dampStep(b));\n' +
      '      addLinRow(acc, n * sg, kd, fd);\n' +
      '    }\n',
    'the particle distance row',
  );
  // The damping force's magnitude joins the geometric stiffness's (as the reference's), with or without the limit row
  const geometric = s.includes(LIMITED_GEOMETRIC) ? LIMITED_GEOMETRIC : PLAIN_GEOMETRIC;
  s = rewrite(s, geometric, geometric.replace(/\* (abs\(f\)|af);\n$/, '* ($1 + abs(fd));\n'), "the particle distance row's geometric stiffness");
  if (bending) {
    const bend = '    (*acc).r += w * bendS(k, e);\n';
    s = rewrite(
      s,
      bend,
      bend +
        '    // QuadraticBending.updatePrimal\'s damping: (β/dt) k c K_i² I and (β/dt) k c K_i Σ K_l Δx_l\n' +
        '    if (k.restStart.z > 0.0) {\n' +
        '      let kd = k.restStart.z * k.penLin.w * k.rB.x * ki / params.dt;\n' +
        '      let hd = kd * ki;\n' +
        '      (*acc).lin += mat3x3f(vec3f(hd, 0.0, 0.0), vec3f(0.0, hd, 0.0), vec3f(0.0, 0.0, hd));\n' +
        '      let ds = k.rA.x * dampStep(i32(e.x)) + k.rA.y * dampStep(i32(e.y)) + k.rA.z * dampStep(i32(e.z)) + k.rA.w * dampStep(i32(e.w));\n' +
        '      (*acc).r += kd * ds;\n' +
        '    }\n',
      "the bending element's gradient",
    );
  }
  return s;
}
