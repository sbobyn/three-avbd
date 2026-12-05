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
// definite for μ > 0 whatever F is. F is built from edge vectors x_l − x_0 (tetEdges), never from absolute
// positions, so f32 does not cancel metre-scale terms; the position-precision variant rewrites tetEdges to
// add the parts below each position's ulp (./wgsl-position-precision.ts).

import { T_TET } from './layout.ts';

/** The element's helpers, in the particle module (they read info, joints and bodies). */
const TET_HELPERS_WGSL = /* wgsl */ `
const T_TET = ${T_TET};

/** Tet j's four particles: info yz, then J_TET_ENDS. */
fn tetEnds(j: u32) -> vec4u {
  return vec4u(u32(info[j].y), u32(info[j].z), u32(joints[j].restStart.x), u32(joints[j].restStart.y));
}

/** The edges x_l − x_0 (l = 1..3) at the current positions, as columns: differences, not sums of positions. */
fn tetEdges(e: vec4u) -> mat3x3f {
  let x0 = bodies[e.x].pos.xyz;
  return mat3x3f(bodies[e.y].pos.xyz - x0, bodies[e.z].pos.xyz - x0, bodies[e.w].pos.xyz - x0);
}

/** Tet j's rows on particle i, one of its corners (TetElement.block): V₀ P g_i and V₀(μ|g_i|² I + λ d dᵀ). */
fn addTetRows(acc: ptr<function, PAcc>, k: Joint, j: u32, i: u32) {
  if (k.penLin.w == 0.0) { return; }
  let e = tetEnds(j);
  let b0 = k.rA.xyz;
  let b1 = k.rB.xyz;
  let b2 = k.rest.xyz;
  // F = D_s D_m⁻¹: D_s's columns the edges, D_m⁻¹'s rows b0, b1, b2
  let F = tetEdges(e) * mat3x3f(vec3f(b0.x, b1.x, b2.x), vec3f(b0.y, b1.y, b2.y), vec3f(b0.z, b1.z, b2.z));
  let g = select(select(select(b2, b1, i == e.z), b0, i == e.y), -(b0 + b1 + b2), i == e.x);
  // cof(F)'s columns, J, and d = cof(F) g = ∂J/∂x_i
  let k0 = cross(F[1], F[2]);
  let k1 = cross(F[2], F[0]);
  let k2 = cross(F[0], F[1]);
  let J = dot(F[0], k0);
  let d = k0 * g.x + k1 * g.y + k2 * g.z;
  let V = k.rA.w;
  let mu = k.rB.w;
  let lambda = k.rest.w;
  let s = lambda * (J - (1.0 + mu / lambda));
  let h = V * mu * dot(g, g);
  let w = V * lambda;
  (*acc).lin += mat3x3f(vec3f(h, 0.0, 0.0), vec3f(0.0, h, 0.0), vec3f(0.0, 0.0, h)) + mat3x3f(d * (w * d.x), d * (w * d.y), d * (w * d.z));
  (*acc).r += V * (mu * (F * g) + s * d);
}
`;

/** Replace every occurrence of `from` in `code` by `to`; `times` occurrences expected (`what` names the site). */
function rewrite(code: string, from: string, to: string, what: string, times = 1): string {
  const parts = code.split(from);
  if (parts.length !== times + 1) throw new Error(`tet: the module holds ${what} ${parts.length - 1} times, not ${times}; update ./wgsl-tet.ts`);
  return parts.join(to);
}

/** The particle primal module `code` (./wgsl-particles.ts after ./wgsl-bending.ts bendParticlesWGSL, and aero's if compiled) with the tet rows. */
export function tetParticlesWGSL(code: string): string {
  const acc = 'fn addLinRow(acc: ptr<function, PAcc>, l: vec3f, k: f32, f: f32) {';
  let s = rewrite(code, acc, TET_HELPERS_WGSL + '\n' + acc, 'addLinRow');
  const sign = '  let sg = select(-1.0, 1.0, i32(i) == a);\n';
  s = rewrite(s, sign, sign + '  if (t == T_TET) {\n    addTetRows(acc, k, j, i);\n    return;\n  }\n', "addParticleJoint's side");
  return s;
}

/** The four-endpoint topology kernels `code` (./wgsl-bending.ts bendTopologyWGSL, after aeroTopologyWGSL if compiled) with a tet record's four endpoints. */
export function tetTopologyWGSL(code: string): string {
  let s = rewrite(code, 'info[id].x == T_BEND', '(info[id].x == T_BEND || info[id].x == T_TET)', "endpoints4's T_BEND test");
  const decl = 'const T_BEND = ';
  s = rewrite(s, decl, `const T_TET = ${T_TET};\n${decl}`, 'T_BEND');
  return s;
}
