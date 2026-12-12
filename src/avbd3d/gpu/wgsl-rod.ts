// Cosserat rod segments (STE-3657, docs/RODS_DESIGN.md §3 c, §8; the CPU reference is ../ref/rod.ts
// CosseratRod; the record is layout.ts T_ROD): a variant of the particle primal with the stretch-shear rows, and
// the orientation pass, a module of its own made from the solve module's text with two entry points appended (as
// the direct primal's is). A solver without a rod compiles the modules it did, byte for byte: the solve module is
// never rewritten, and the particle rewrite names the text it replaces and fails loudly if a later edit moved it.
//
// Stretch-shear (an energy element, the orientation fixed): C = (x_b − x_a)/l − d₃(q); particle a stamps
// (k_ss/l²) I and −(k_ss/l) C, particle b (k_ss/l²) I and +(k_ss/l) C.
//
// The orientation pass (Stable Cosserat Rods' closed-form update, approximate λ): after each iteration's dual,
// `rodOrientEven` then `rodOrientOdd`, each over every joint slot, each updating the rods of its parity only, so no
// thread reads a quaternion another writes in the same dispatch; the CPU reference runs its sweeps in this order.

import { T_ROD } from './layout.ts';

const ROD_PARTICLE_WGSL = /* wgsl */ `
const T_ROD = ${T_ROD};

/** C = (x_b − x_a)/l − d₃(q) of rod record k between particles a and b. */
fn rodStrain(k: Joint, a: u32, b: u32) -> vec3f {
  return (bodies[b].pos.xyz - bodies[a].pos.xyz) / k.penLin.x - qrotate(k.rA, vec3f(0.0, 0.0, 1.0));
}
`;

/** The orientation pass: appended to the solve module's text (which has the bindings, Joint and the quaternion helpers). */
export const ROD_ORIENT_WGSL = /* wgsl */ `
const T_ROD_ORIENT = ${T_ROD};

/** The nearer pole's sign: +1 when |d − q⁰| ≤ |d + q⁰|. */
fn rodPole(d: vec4f, rest: vec4f) -> f32 {
  return select(-1.0, 1.0, dot(d, rest) >= 0.0);
}

fn rodOrient(j: u32, parity: f32) {
  if (j >= params.jointCount || info[j].x != T_ROD_ORIENT) { return; }
  let k = joints[j];
  if (k.restStart.w != parity || k.penLin.w == 0.0) { return; }
  let a = u32(info[j].y);
  let b = u32(info[j].z);
  if (!bodyEnabled(a) || !bodyEnabled(b)) { return; }
  let q = k.rA;
  var bq = vec4f(0.0);
  // The joint before: the previous segment, else the parent body; target φ q_{i−1} q⁰_{i−1}
  let prev = i32(k.restStart.x);
  let parent = i32(k.restStart.z);
  var before = vec4f(0.0);
  var hasBefore = false;
  if (prev >= 0) {
    before = joints[u32(prev)].rA;
    hasBefore = true;
  } else if (parent >= 0) {
    before = bodies[u32(parent)].rot;
    hasBefore = true;
  }
  if (hasBefore && k.penLin.z > 0.0) {
    bq += (k.penLin.z * rodPole(qmul(qconj(before), q), k.rest)) * qmul(before, k.rest);
  }
  // The joint after: target φ q_{i+1} q̄⁰_i
  let next = i32(k.restStart.y);
  if (next >= 0 && k.penAng.x > 0.0) {
    let qn = joints[u32(next)].rA;
    bq += (k.penAng.x * rodPole(qmul(qconj(q), qn), k.rB)) * qmul(qn, qconj(k.rB));
  }
  let nb = length(bq);
  if (!(nb > 0.0)) { return; }
  let v = vec4f((-2.0 * k.penLin.y / k.penLin.x) * (bodies[b].pos.xyz - bodies[a].pos.xyz), 0.0);
  let lambda = length(v.xyz) + nb;
  let r = qmul(qmul(v, bq), vec4f(0.0, 0.0, 1.0, 0.0)) + lambda * bq;
  let n = length(r);
  if (!(n > 1e-30 * lambda)) { return; }
  joints[j].rA = r / n;
}

@compute @workgroup_size(64)
fn rodOrientEven(@builtin(global_invocation_id) gid: vec3u) {
  rodOrient(gid.x, 0.0);
}

@compute @workgroup_size(64)
fn rodOrientOdd(@builtin(global_invocation_id) gid: vec3u) {
  rodOrient(gid.x, 1.0);
}
`;

/** Replace every occurrence of `from` in `code` by `to`; `times` occurrences expected (`what` names the site). */
function rewrite(code: string, from: string, to: string, what: string, times = 1): string {
  const parts = code.split(from);
  if (parts.length !== times + 1) throw new Error(`rod: the module holds ${what} ${parts.length - 1} times, not ${times}; update ./wgsl-rod.ts`);
  return parts.join(to);
}

/** The particle primal module `code` (./wgsl-particles.ts, after the other element variants) with the rods' stretch-shear rows. */
export function rodParticlesWGSL(code: string): string {
  const acc = 'fn addLinRow(acc: ptr<function, PAcc>, l: vec3f, k: f32, f: f32) {';
  let s = rewrite(code, acc, ROD_PARTICLE_WGSL + '\n' + acc, 'addLinRow');
  const sign = '  let sg = select(-1.0, 1.0, i32(i) == a);\n';
  s = rewrite(
    s,
    sign,
    sign +
      '  if (t == T_ROD) {\n' +
      '    // CosseratRod.updatePrimal: (k_ss/l²) I and ∓(k_ss/l) C (− on a)\n' +
      '    if (k.penLin.w == 0.0 || k.penLin.y <= 0.0) { return; }\n' +
      '    let c = rodStrain(k, u32(a), u32(b));\n' +
      '    let h = k.penLin.y / (k.penLin.x * k.penLin.x);\n' +
      '    (*acc).lin += mat3x3f(vec3f(h, 0.0, 0.0), vec3f(0.0, h, 0.0), vec3f(0.0, 0.0, h));\n' +
      '    (*acc).r += (-sg * k.penLin.y / k.penLin.x) * c;\n' +
      '    return;\n' +
      '  }\n',
    "addParticleJoint's side",
  );
  return s;
}
