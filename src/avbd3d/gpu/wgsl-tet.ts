// Stable Neo-Hookean tetrahedra (STE-3658, D5 slice 2, docs/SOFT_BODY_DESIGN.md §1.5; the CPU reference is
// ../ref/tet.ts TetElement; the record is layout.ts T_TET): variants of the particle primal and of the
// four-endpoint topology kernels, made by rewriting named lines of their text after ./wgsl-bending.ts's (and
// ./wgsl-aero.ts's, when compiled): a tet solver compiles the bending variants too, for their four-endpoint
// topology; their rows act only on T_BEND records. A solver without a tet compiles the modules it did, byte
// for byte. Each rewrite names the text it replaces and fails loudly if a later edit moved it.
//
// The element is an energy: no λ, no penalty, no warm start or dual (the solve module's warm start and dual
// skip any type they do not name). Particle i of a tet adds V₀ P(F) g_i to its gradient and
// V₀(μ|g_i|² I + λ d dᵀ), d = cof(F) g_i, to its Hessian (TetElement.block): the exact block, positive
// definite for μ > 0 whatever F is. The stress is formed from the displacement gradient H = F − I (since
// 2026-12-04, slice 3): H from each edge's change since rest, x_l − x_0 − E_l (tetDisplacements; E_l the rest
// edges in the record), never from absolute positions, so f32 does not cancel metre-scale terms, and
// P = μ(H + Hᵀ − tr(H) I − cof(H)) + λ(J − 1) cof(F), J − 1 = tr H + ½(tr²H − tr H²) + det H: P(F) term for
// term, but every term is 0 at rest to the bit and rounds relative to |H|, not |F| ≈ 1. Summing μF and
// λ(J − α) cof(F), which cancel at rest, left each corner's force a rounding apart and a lone tet at rest
// drifted (docs/FINDINGS.md, scripts/tet-rest-drift.ts). The position-precision variant rewrites
// tetDisplacements to add the parts below each position's ulp (./wgsl-position-precision.ts).
//
// Opt-in strain-rate damping (STE-3658 roadmap item 2, 2026-12-05; TetElement.dampingBlock, β in the record's
// restStart.z, J_TET_DAMPING): a further variant of the tet rows, compiled only when a tet is damped
// (GpuSolver3D.enableTetDamping); without it the tet rows are the text they were. The force on corner i is
// w F S′ g_i, w = βV₀/dt, S′ = 2μ ΔE + (λ − μ) tr(ΔE) I. ΔE is formed from the step's displacement gradient
// ΔH = [Δx_l − Δx_0] D_m⁻¹ (Δx = x − x⁻, x⁻ the step-start position, initialPos): 2ΔE = FᵀΔH + ΔHᵀF − ΔHᵀΔH,
// exactly FᵀF − F⁻ᵀF⁻ for F⁻ = F − ΔH, so a small ΔE is never the difference of two terms near I. The block is
// P + c I, P = w(μ|g_i|² FFᵀ + λ (F g_i)(F g_i)ᵀ), c = wγ (γ = g_iᵀ S′ g_i) where P + wγ I stays positive
// semi-definite, else −λ_min(P): wγ when wγ ≥ 0; else wγ when P + wγ I's leading principal minors are all above 0;
// only where that fails is λ_min(P) found (Jacobi, five sweeps). The position-precision variant rewrites tetStep
// to add lo's change over the step.

import { T_TET } from './layout.ts';

/** The element's helpers, in the particle module (they read info, joints and bodies). */
const TET_HELPERS_WGSL = /* wgsl */ `
const T_TET = ${T_TET};

/** Tet j's four particles: info yz, then J_TET_ENDS. */
fn tetEnds(j: u32) -> vec4u {
  return vec4u(u32(info[j].y), u32(info[j].z), u32(joints[j].restStart.x), u32(joints[j].restStart.y));
}

/** Each edge's change since rest, x_l − x_0 − E_l (l = 1..3), as columns: differences of positions, 0 at rest. */
fn tetDisplacements(e: vec4u, k: Joint) -> mat3x3f {
  let x0 = bodies[e.x].pos.xyz;
  return mat3x3f(bodies[e.y].pos.xyz - x0 - k.lamLin.xyz, bodies[e.z].pos.xyz - x0 - k.lamAng.xyz, bodies[e.w].pos.xyz - x0 - k.c0Lin.xyz);
}

/** Tet j's rows on particle i, one of its corners (TetElement.block): V₀ P g_i and V₀(μ|g_i|² I + λ d dᵀ). */
fn addTetRows(acc: ptr<function, PAcc>, k: Joint, j: u32, i: u32) {
  if (k.penLin.w == 0.0) { return; }
  let e = tetEnds(j);
  let b0 = k.rA.xyz;
  let b1 = k.rB.xyz;
  let b2 = k.rest.xyz;
  // H = F − I = (D_s − D_m) D_m⁻¹: the displacements' columns times D_m⁻¹ (rows b0, b1, b2); F = I + H
  let H = tetDisplacements(e, k) * mat3x3f(vec3f(b0.x, b1.x, b2.x), vec3f(b0.y, b1.y, b2.y), vec3f(b0.z, b1.z, b2.z));
  let I = mat3x3f(vec3f(1.0, 0.0, 0.0), vec3f(0.0, 1.0, 0.0), vec3f(0.0, 0.0, 1.0));
  let F = I + H;
  let g = select(select(select(b2, b1, i == e.z), b0, i == e.y), -(b0 + b1 + b2), i == e.x);
  // cof(F)'s columns and d = cof(F) g = ∂J/∂x_i
  let k0 = cross(F[1], F[2]);
  let k1 = cross(F[2], F[0]);
  let k2 = cross(F[0], F[1]);
  let d = k0 * g.x + k1 * g.y + k2 * g.z;
  // cof(H), tr H, tr H² and J − 1 = det(I + H) − 1, each 0 at rest
  let cofH = mat3x3f(cross(H[1], H[2]), cross(H[2], H[0]), cross(H[0], H[1]));
  let tr = H[0].x + H[1].y + H[2].z;
  let tr2 = dot(H[0], vec3f(H[0].x, H[1].x, H[2].x)) + dot(H[1], vec3f(H[0].y, H[1].y, H[2].y)) + dot(H[2], vec3f(H[0].z, H[1].z, H[2].z));
  let jm1 = tr + 0.5 * (tr * tr - tr2) + dot(H[0], cofH[0]);
  let V = k.rA.w;
  let mu = k.rB.w;
  let lambda = k.rest.w;
  // P = μF + λ(J − α) cof(F), α = 1 + μ/λ, as μ(F − cof F) + λ(J − 1) cof(F), F − cof F = H + Hᵀ − tr(H) I − cof(H)
  let P = mu * (H + transpose(H) - tr * I - cofH) + (lambda * jm1) * mat3x3f(k0, k1, k2);
  let h = V * mu * dot(g, g);
  let w = V * lambda;
  (*acc).lin += mat3x3f(vec3f(h, 0.0, 0.0), vec3f(0.0, h, 0.0), vec3f(0.0, 0.0, h)) + mat3x3f(d * (w * d.x), d * (w * d.y), d * (w * d.z));
  (*acc).r += V * (P * g);
}
`;

/** Replace every occurrence of `from` in `code` by `to`; `times` occurrences expected (`what` names the site). */
function rewrite(code: string, from: string, to: string, what: string, times = 1): string {
  const parts = code.split(from);
  if (parts.length !== times + 1) throw new Error(`tet: the module holds ${what} ${parts.length - 1} times, not ${times}; update ./wgsl-tet.ts`);
  return parts.join(to);
}

/** The damping rows' helpers (module scope, before the tet helpers). */
const TET_DAMPING_HELPERS_WGSL = /* wgsl */ `
/** Particle t's displacement over the step, x − x⁻ (TetElement.strainChange's x⁻ is initialPos). */
fn tetStep(t: u32) -> vec3f {
  return bodies[t].pos.xyz - bodies[t].initialPos.xyz;
}

struct TetRot { pp: f32, qq: f32, rp: f32, rq: f32 }

/** One Jacobi rotation zeroing a_pq of a symmetric 3×3: the new a_pp, a_qq and the third row's a_rp, a_rq. */
fn tetRotate(pp: f32, qq: f32, pq: f32, rp: f32, rq: f32) -> TetRot {
  if (abs(pq) <= 1e-30 * (abs(pp) + abs(qq))) { return TetRot(pp, qq, rp, rq); }
  let theta = (qq - pp) / (2.0 * pq);
  // t = tan of the rotation, the smaller root of t² + 2θt − 1 = 0 (½θ⁻¹ where θ² would overflow)
  var t = 0.0;
  if (abs(theta) < 1e15) { t = select(-1.0, 1.0, theta >= 0.0) / (abs(theta) + sqrt(theta * theta + 1.0)); } else { t = 0.5 / theta; }
  let c = inverseSqrt(t * t + 1.0);
  let s = t * c;
  return TetRot(pp - t * pq, qq + t * pq, c * rp - s * rq, s * rp + c * rq);
}

/** The smallest eigenvalue of a symmetric 3×3 (cyclic Jacobi, five sweeps; ../ref/tet.ts smallestEigenvalue). */
fn tetSmallestEigenvalue(m: mat3x3f) -> f32 {
  var d = vec3f(m[0].x, m[1].y, m[2].z);
  var o = vec3f(m[1].x, m[2].x, m[2].y);
  for (var sweep = 0; sweep < 5; sweep++) {
    var r = tetRotate(d.x, d.y, o.x, o.y, o.z);
    d.x = r.pp; d.y = r.qq; o = vec3f(0.0, r.rp, r.rq);
    r = tetRotate(d.x, d.z, o.y, o.x, o.z);
    d.x = r.pp; d.z = r.qq; o = vec3f(r.rp, 0.0, r.rq);
    r = tetRotate(d.y, d.z, o.z, o.x, o.y);
    d.y = r.pp; d.z = r.qq; o = vec3f(r.rp, r.rq, 0.0);
  }
  return min(d.x, min(d.y, d.z));
}
`;

/** The damping rows, after the elastic ones in addTetRows (H, F, g, V, mu, lambda in scope). */
const TET_DAMPING_ROWS_WGSL = /* wgsl */ `  // Strain-rate damping (TetElement.dampingBlock), β in restStart.z (J_TET_DAMPING); 0: none
  let beta = k.restStart.z;
  if (beta > 0.0) {
    let s0 = tetStep(e.x);
    let dH = mat3x3f(tetStep(e.y) - s0, tetStep(e.z) - s0, tetStep(e.w) - s0) * mat3x3f(vec3f(b0.x, b1.x, b2.x), vec3f(b0.y, b1.y, b2.y), vec3f(b0.z, b1.z, b2.z));
    // ΔE = ½(FᵀΔH + ΔHᵀF − ΔHᵀΔH)
    let fdh = transpose(F) * dH;
    let dE = 0.5 * (fdh + transpose(fdh) - transpose(dH) * dH);
    let trE = dE[0].x + dE[1].y + dE[2].z;
    // y = S′ g, S′ = 2μ ΔE + (λ − μ) tr(ΔE) I; the force w F y
    let y = (2.0 * mu) * (dE * g) + ((lambda - mu) * trE) * g;
    let wd = beta * V / params.dt;
    (*acc).r += wd * (F * y);
    // P = w(μ|g|² F Fᵀ + λ (F g)(F g)ᵀ), and the clamped wγ I. |g|² written out, not dot(g, g): sharing the elastic
    // rows' dot(g, g) changed how Metal rounds those by an ulp, so β 0 tets were not bit for bit an undamped build's
    let fg = F * g;
    let pm = (wd * mu * (g.x * g.x + g.y * g.y + g.z * g.z)) * (F * transpose(F)) + (wd * lambda) * mat3x3f(fg * fg.x, fg * fg.y, fg * fg.z);
    let wg = wd * dot(g, y);
    var c = wg;
    if (wg < 0.0) {
      let m = pm + mat3x3f(vec3f(wg, 0.0, 0.0), vec3f(0.0, wg, 0.0), vec3f(0.0, 0.0, wg));
      let m2 = m[0].x * m[1].y - m[1].x * m[0].y;
      if (!(m[0].x > 0.0 && m2 > 0.0 && determinant(m) > 0.0)) { c = max(wg, -tetSmallestEigenvalue(pm)); }
    }
    (*acc).lin += pm + mat3x3f(vec3f(c, 0.0, 0.0), vec3f(0.0, c, 0.0), vec3f(0.0, 0.0, c));
  }
`;

/**
 * The particle primal module `code` (./wgsl-particles.ts after ./wgsl-bending.ts bendParticlesWGSL, and aero's if
 * compiled) with the tet rows, and with `damped` (default false: the text it was) their strain-rate damping rows.
 */
export function tetParticlesWGSL(code: string, damped = false): string {
  const acc = 'fn addLinRow(acc: ptr<function, PAcc>, l: vec3f, k: f32, f: f32) {';
  let s = rewrite(code, acc, TET_HELPERS_WGSL + '\n' + acc, 'addLinRow');
  const sign = '  let sg = select(-1.0, 1.0, i32(i) == a);\n';
  s = rewrite(s, sign, sign + '  if (t == T_TET) {\n    addTetRows(acc, k, j, i);\n    return;\n  }\n', "addParticleJoint's side");
  if (damped) {
    s = rewrite(s, '/** Tet j\'s four particles: info yz, then J_TET_ENDS. */\n', TET_DAMPING_HELPERS_WGSL + '\n/** Tet j\'s four particles: info yz, then J_TET_ENDS. */\n', 'tetEnds');
    const force = '  (*acc).r += V * (P * g);\n';
    s = rewrite(s, force, force + TET_DAMPING_ROWS_WGSL, "the tet's gradient");
  }
  return s;
}

/** The four-endpoint topology kernels `code` (./wgsl-bending.ts bendTopologyWGSL, after aeroTopologyWGSL if compiled) with a tet record's four endpoints. */
export function tetTopologyWGSL(code: string): string {
  let s = rewrite(code, 'info[id].x == T_BEND', '(info[id].x == T_BEND || info[id].x == T_TET)', "endpoints4's T_BEND test");
  const decl = 'const T_BEND = ';
  s = rewrite(s, decl, `const T_TET = ${T_TET};\n${decl}`, 'T_BEND');
  return s;
}
