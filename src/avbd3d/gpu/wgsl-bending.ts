// Quadratic bending (STE-3653, D3-3 and D3-4, docs/CLOTH_DESIGN.md §1.3, §2.2; the CPU reference is
// ../ref/bending.ts QuadraticBending; the record is layout.ts T_BEND): variants of the built-in solve
// module, the particle primal and the 3D topology kernels, made by rewriting named lines of their
// text, as ./wgsl-strain-limit.ts and ./wgsl-joint-tuning.ts do. A solver without a bending element
// compiles the modules it did, byte for byte. Each rewrite names the text it replaces and fails loudly
// if a later edit moved it.
//
// D3-3, four endpoints a record: the topology variant reads a T_BEND record's third and fourth
// particles (J_BEND_ENDS) beside info's two, counts and fills an adjacency entry for each, and
// colours over every endpoint of an entry: a body's neighbour index e covers entry e / 3 and the
// (e % 3)-th of its other endpoints, so the loops over a body's neighbours run three times as long
// and a two-endpoint record yields its one neighbour first (the default text's) and -1 after. The
// adjacency is sized for four entries a joint slot (BufferCapacities3D.jointArity).
//
// D3-4, the element: a soft three-row constraint C = √c·s, s = Σ K_l x_l, its penalty ramped to the
// stiffness with no λ (Eq. 16) and warm-started (Eq. 19) as a finite distance element's; particle i
// stamps k c K_i² I and k c K_i s. Only the particle primal holds it (every endpoint is a particle), so
// the rigid primal's text is untouched.

import { T_BEND } from './layout.ts';

/** The element's helpers, in the solve and particle modules (they read info, joints and bodies). */
const BEND_HELPERS_WGSL = /* wgsl */ `
const T_BEND = ${T_BEND};

/** Bending element j's four particles: the edge (info yz), then the two opposite vertices (J_BEND_ENDS). */
fn bendEnds(j: u32) -> vec4u {
  return vec4u(u32(info[j].y), u32(info[j].z), u32(joints[j].restStart.x), u32(joints[j].restStart.y));
}

/**
 * s = Σ K_l x_l over the element's particles at their current positions, as Σ_{l>0} K_l (x_l - x_0)
 * (Σ K = 0): the sum of edge vectors, not of positions, so f32 does not cancel a metre-scale term
 * against another to leave a curvature of a few micrometres.
 */
fn bendS(k: Joint, e: vec4u) -> vec3f {
  let x0 = bodies[e.x].pos.xyz;
  return k.rA.y * (bodies[e.y].pos.xyz - x0) + k.rA.z * (bodies[e.z].pos.xyz - x0) + k.rA.w * (bodies[e.w].pos.xyz - x0);
}

fn bendEnabled(e: vec4u) -> bool {
  return bodyEnabled(e.x) && bodyEnabled(e.y) && bodyEnabled(e.z) && bodyEnabled(e.w);
}
`;

/** Warm start (Eq. 19; cold particles reset it, as a distance element's) and dual update (Eqs. 12, 16). */
const BEND_SOLVE_WGSL = /* wgsl */ `${BEND_HELPERS_WGSL}
fn warmStartBend(j: u32) {
  let e = bendEnds(j);
  if (!bendEnabled(e)) { return; }
  let k = joints[j];
  if (bodyCold(e.x) || bodyCold(e.y) || bodyCold(e.z) || bodyCold(e.w)) {
    joints[j].penLin = vec4f(min(PENALTY_MIN, k.penLin.w), 0.0, 0.0, k.penLin.w);
    return;
  }
  joints[j].penLin = vec4f(min(clamp(k.penLin.x * params.gamma, PENALTY_MIN, PENALTY_MAX), k.penLin.w), 0.0, 0.0, k.penLin.w);
}

fn dualBend(j: u32) {
  let e = bendEnds(j);
  if (!bendEnabled(e)) { return; }
  let k = joints[j];
  let pen = k.penLin.x;
  if (pen <= 0.0) { return; }
  let s = bendS(k, e);
  joints[j].penLin = vec4f(min(pen + params.betaLin * sqrt(k.rB.x) * length(s), min(k.penLin.w, PENALTY_MAX)), 0.0, 0.0, k.penLin.w);
}

`;

/** Replace every occurrence of `from` in `code` by `to`; `times` occurrences expected (`what` names the site). */
function rewrite(code: string, from: string, to: string, what: string, times = 1): string {
  const parts = code.split(from);
  if (parts.length !== times + 1) throw new Error(`bending: the module holds ${what} ${parts.length - 1} times, not ${times}; update ./wgsl-bending.ts`);
  return parts.join(to);
}

/**
 * The built-in solve module `code` (./wgsl-solve.ts makeSolveWGSL, any variant, after
 * ./wgsl-strain-limit.ts if used; before tuneJointsWGSL) with the bending element's warm start and dual update.
 */
export function bendSolveWGSL(code: string): string {
  const entry = '@compute @workgroup_size(64)\nfn warmStartJoints(';
  let s = rewrite(code, entry, BEND_SOLVE_WGSL + entry, 'warmStartJoints');
  const joint = '  if (j >= params.jointCount || info[j].x != T_JOINT) { return; }\n';
  s = rewrite(s, joint, '  if (j < params.jointCount && info[j].x == T_BEND) {\n    warmStartBend(j);\n    return;\n  }\n' + joint, "warmStartJoints' joint test");
  const dual = '  if (t != T_JOINT) { return; }\n';
  s = rewrite(s, dual, '  if (t == T_BEND) {\n    dualBend(j);\n    return;\n  }\n' + dual, "dualJoint's joint test");
  return s;
}

const PARTICLE_HELPERS_AFTER = '  return vec2f(dot(p, p) + dot(rp, rp), dot(q, q) + dot(h, h));\n}\n';

/** The particle primal module `code` (./wgsl-particles.ts, after ./wgsl-strain-limit.ts if used) with the bending element's rows. */
export function bendParticlesWGSL(code: string): string {
  let s = rewrite(code, PARTICLE_HELPERS_AFTER, PARTICLE_HELPERS_AFTER + BEND_HELPERS_WGSL, "distanceGeometric's end");
  const sign = '  let sg = select(-1.0, 1.0, i32(i) == a);\n';
  s = rewrite(
    s,
    sign,
    sign +
      '  if (t == T_BEND) {\n' +
      '    // QuadraticBending.updatePrimal: k c K_i² I and k c K_i s (C = √c·s, ∂C/∂x_i = √c K_i I)\n' +
      '    let pen = k.penLin.x;\n' +
      '    if (pen <= 0.0) { return; }\n' +
      '    let e = bendEnds(j);\n' +
      '    let ki = select(select(select(k.rA.w, k.rA.z, i == e.z), k.rA.y, i == e.y), k.rA.x, i == e.x);\n' +
      '    let w = pen * k.rB.x * ki;\n' +
      '    let h = w * ki;\n' +
      '    (*acc).lin += mat3x3f(vec3f(h, 0.0, 0.0), vec3f(0.0, h, 0.0), vec3f(0.0, 0.0, h));\n' +
      '    (*acc).r += w * bendS(k, e);\n' +
      '    return;\n' +
      '  }\n',
    "addParticleJoint's side",
  );
  return s;
}

/** The 3D topology kernels `code` (core/wgsl-topology.ts makeTopologyWGSL with the 3D prelude) for records of up to four endpoints. */
export function bendTopologyWGSL(code: string): string {
  const endpoints = 'fn endpoints(id: u32) -> vec2i {\n  if (id < params.jointCount) { return info[id].yz; }\n  let ids = contacts[id - params.jointCount].ids;\n  return vec2i(i32(ids.x), i32(ids.y));\n}\n';
  let s = rewrite(
    code,
    endpoints,
    endpoints +
      `
const T_BEND = ${T_BEND};

/** Every endpoint of constraint id: a bending element's four, else its two then -1, -1. */
fn endpoints4(id: u32) -> vec4i {
  let e = endpoints(id);
  if (id < params.jointCount && info[id].x == T_BEND) { return vec4i(e, i32(joints[id].restStart.x), i32(joints[id].restStart.y)); }
  return vec4i(e, -1, -1);
}
`,
    'endpoints',
  );
  s = rewrite(
    s,
    'fn countEndpoints(id: u32) {\n  let e = endpoints(id);\n  if (dynamicBody(e.x)) { atomicAdd(&adj[e.x], 1u); }\n  if (dynamicBody(e.y)) { atomicAdd(&adj[e.y], 1u); }\n}\n',
    'fn countEndpoints(id: u32) {\n  let e = endpoints4(id);\n  for (var s = 0; s < 4; s++) {\n    if (dynamicBody(e[s])) { atomicAdd(&adj[e[s]], 1u); }\n  }\n}\n',
    'countEndpoints',
  );
  s = rewrite(s, '  let e = endpoints(id);\n  for (var s = 0; s < 2; s++) {\n', '  let e = endpoints4(id);\n  for (var s = 0; s < 4; s++) {\n', 'fillEndpoints');
  s = rewrite(
    s,
    'fn neighbour(b: u32, e: u32) -> i32 {\n  let ends = endpoints(atomicLoad(&adj[params.adjListOffset + e]));\n  let other = select(ends.x, ends.y, ends.x == i32(b));\n  return select(-1, other, dynamicBody(other));\n}\n',
    'fn neighbour(b: u32, e: u32) -> i32 {\n  let ends = endpoints4(atomicLoad(&adj[params.adjListOffset + e / 3u]));\n  var skip = e % 3u;\n  for (var s = 0; s < 4; s++) {\n    let x = ends[s];\n    if (x < 0 || x == i32(b)) { continue; }\n    if (skip == 0u) { return select(-1, x, dynamicBody(x)); }\n    skip--;\n  }\n  return -1;\n}\n',
    'neighbour',
  );
  s = rewrite(s, 'for (var e = atomicLoad(&adj[b]); e < atomicLoad(&adj[b + 1u])', 'for (var e = 3u * atomicLoad(&adj[b]); e < 3u * atomicLoad(&adj[b + 1u])', 'the loops over neighbours', 4);
  return s;
}
