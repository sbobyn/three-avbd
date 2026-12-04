// Aerodynamic triangles (STE-3653, D3-5, docs/CLOTH_DESIGN.md §5.5; the CPU reference is
// ../ref/aero.ts Aero; the record is layout.ts T_AERO): variants of the particle primal and of the
// four-endpoint topology kernels, made by rewriting named lines of their text after
// ./wgsl-bending.ts's (an aero solver compiles the bending variants too: they hold the four-endpoint
// topology, and their rows act only on T_BEND records). A solver without an aero element compiles
// the modules it did, byte for byte. Each rewrite names the text it replaces and fails loudly if a
// later edit moved it.
//
// The element is an external force: no λ, no penalty, no warm start or dual (the solve module's
// warm start and dual skip any type they do not name). Particle i of a triangle adds −F/3 to its
// gradient and ∂F/∂u / (9 dt) to its Hessian (Aero.updatePrimal), F from the wind at the centroid
// less the triangle's mean velocity over the step, (x − x⁻) / dt.

import { T_AERO } from './layout.ts';

/** The element's helpers, in the particle module (they read params, info, joints and bodies). */
const AERO_HELPERS_WGSL = /* wgsl */ `
const T_AERO = ${T_AERO};
const AERO_SKIN = 0.06;

/**
 * The wind at x: params.wind.xyz with gusts of params.gust of its speed, travelling downwind
 * (aeroWindAt in ../ref/aero.ts; the sail's windAccel with its frame taken from params.up).
 */
fn aeroWindAt(x: vec3f) -> vec3f {
  let w = params.wind.xyz;
  let speed = length(w);
  let g = params.gust;
  if (g == 0.0 || speed <= 1.0e-6) { return w; }
  let up = params.up.xyz;
  let d = w / speed;
  var side = cross(up, d);
  if (length(side) < 1.0e-6) { side = select(vec3f(-d.z, 0.0, d.x), vec3f(0.0, -d.z, d.y), abs(d.x) < 0.9); }
  side = normalize(side);
  let t = f32(params.step) * params.dt;
  let a = dot(x, d);
  let c = dot(x, side);
  let h = dot(x, up);
  let along = 0.5 * sin(1.1 * t - 0.35 * a + 0.2 * c) + 0.3 * sin(2.9 * t - 0.8 * a + 0.6 * h)
    + 0.2 * sin(6.1 * t - 1.7 * a + 1.3 * h + 0.9 * c);
  let across = 0.6 * sin(1.7 * t - 0.6 * a + 0.4 * h) + 0.4 * sin(4.3 * t - 1.3 * a - 0.7 * h);
  let lift = sin(2.3 * t - 0.9 * a + 1.1 * c);
  return w * (1.0 + g * along) + (side * (0.25 * across) + up * (0.1 * lift)) * (g * speed);
}

/** Aero element j's rows on particle i: −F/3 and ∂F/∂u / (9 dt) (Aero.updatePrimal). */
fn addAeroRows(acc: ptr<function, PAcc>, k: Joint, j: u32) {
  let drag = k.penLin.w;
  if (drag <= 0.0) { return; }
  let e = vec3u(u32(info[j].y), u32(info[j].z), u32(k.restStart.x));
  let p0 = bodies[e.x].pos.xyz;
  let p1 = bodies[e.y].pos.xyz;
  let p2 = bodies[e.z].pos.xyz;
  let cr = cross(p1 - p0, p2 - p0);
  let len = length(cr);
  if (len <= 1.0e-12) { return; }
  let n = cr / len;
  let dt = params.dt;
  // The mean velocity over the step, from each vertex's displacement (no metre-scale sum)
  let v = ((p0 - bodies[e.x].initialPos.xyz) + (p1 - bodies[e.y].initialPos.xyz) + (p2 - bodies[e.z].initialPos.xyz)) / (3.0 * dt);
  let u = aeroWindAt(p0 + ((p1 - p0) + (p2 - p0)) / 3.0) - v;
  let kk = params.wind.w * drag * 0.5 * len;
  let un = dot(u, n);
  let ut = u - n * un;
  let lt = length(ut);
  let s = AERO_SKIN * kk;
  let F = n * (kk * un * abs(un)) + ut * (s * lt);
  let nn = mat3x3f(n * n.x, n * n.y, n * n.z);
  let I = mat3x3f(vec3f(1.0, 0.0, 0.0), vec3f(0.0, 1.0, 0.0), vec3f(0.0, 0.0, 1.0));
  var J = nn * (2.0 * kk * abs(un)) + (I - nn) * (s * lt);
  if (lt > 1.0e-12) { J += mat3x3f(ut * ut.x, ut * ut.y, ut * ut.z) * (s / lt); }
  (*acc).lin += J * (1.0 / (9.0 * dt));
  (*acc).r -= F / 3.0;
}
`;

/** Replace every occurrence of `from` in `code` by `to`; `times` occurrences expected (`what` names the site). */
function rewrite(code: string, from: string, to: string, what: string, times = 1): string {
  const parts = code.split(from);
  if (parts.length !== times + 1) throw new Error(`aero: the module holds ${what} ${parts.length - 1} times, not ${times}; update ./wgsl-aero.ts`);
  return parts.join(to);
}

/** The particle primal module `code` (./wgsl-particles.ts after ./wgsl-bending.ts bendParticlesWGSL) with the aero rows. */
export function aeroParticlesWGSL(code: string): string {
  const acc = 'fn addLinRow(acc: ptr<function, PAcc>, l: vec3f, k: f32, f: f32) {';
  let s = rewrite(code, acc, AERO_HELPERS_WGSL + '\n' + acc, 'addLinRow');
  const sign = '  let sg = select(-1.0, 1.0, i32(i) == a);\n';
  s = rewrite(s, sign, sign + '  if (t == T_AERO) {\n    addAeroRows(acc, k, j);\n    return;\n  }\n', "addParticleJoint's side");
  return s;
}

/** The four-endpoint topology kernels `code` (./wgsl-bending.ts bendTopologyWGSL) with an aero record's three endpoints. */
export function aeroTopologyWGSL(code: string): string {
  const bend = '  if (id < params.jointCount && info[id].x == T_BEND) {';
  let s = rewrite(code, bend, '  if (id < params.jointCount && (info[id].x == T_BEND || info[id].x == T_AERO)) {', "endpoints4's T_BEND test");
  const decl = 'const T_BEND = ';
  s = rewrite(s, decl, `const T_AERO = ${T_AERO};\n${decl}`, 'T_BEND');
  return s;
}
