// The solver's shader numbers that have a unit (STE-4434, ./units.ts, docs/API.md "World units"): a variant of any module,
// made by rewriting named fragments of its text, as ./wgsl-joint-tuning.ts and ./wgsl-strain-limit.ts do. It is applied
// last, as a module is made, and only in a World given `units`; without them every module is the text it was.
//
// CONSTANTS are named `const`s, scaled where they are defined. FRAGMENTS are pieces of the text as it stands, with each
// number, or name standing for one, followed by its unit in a comment: `1e-3/*m*/`, `PENALTY_MIN/*1/m2*/`. A fragment is
// looked for less its marks, longest first. A new number with a unit needs an entry here. tests/units.test.ts fails when
// an edit leaves an entry that matches nothing; tests-gpu/units.gpu.test.ts, which runs scenes at three scales and compares
// them bit for bit, when a number that matters has none.

import { IMPACT_SPEED } from '../ref/restitution.ts';
import { MAX_ITERATION_MOVE, REUSE_LIN_TOL } from './layout.ts';

/** The units a number can be marked with, as powers of length, mass and time. N/m is mass/time², and 1/Nm undoes a torque. */
export const UNITS: Readonly<Record<string, readonly [length: number, mass: number, time: number]>> = {
  'm': [1, 0, 0],
  'm2': [2, 0, 0],
  'm3': [3, 0, 0],
  'm4': [4, 0, 0],
  '1/m': [-1, 0, 0],
  '1/m2': [-2, 0, 0],
  '1/s': [0, 0, -1],
  'm/s': [1, 0, -1],
  'm/s2': [1, 0, -2],
  'N/m': [0, 1, -2],
  '1/Nm': [-2, -1, 2],
  'kgm2': [2, 1, 0],
};

/** `const NAME = number;` by the unit it is in wherever it is used, save where a fragment marks the use as well. */
export const CONSTANTS: Readonly<Record<string, string>> = {
  // Contacts and joints. A torque arm is a squared length (the demo's lengthSq), so an angular penalty is N/m over m²
  PENALTY_MIN: 'N/m', PENALTY_MAX: 'N/m', STICK_THRESH: 'm', REST_SPEED: 'm/s',
  // The narrowphase's tolerances (SAT_AXIS_EPSILON and POLY_AXIS_EPSILON stand for lengths and areas: marked in use)
  PLANE_EPSILON: 'm', CONTACT_MERGE_DIST_SQ: 'm2', HULL_FACE_BIAS: 'm',
  POLY_SUPPORT_TIE: 'm', POLY_PLANE_EPSILON: 'm', POLY_SAME_POINT: 'm', POLY_DEEPEST_MARGIN: 'm',
  GEOMETRY_SAME_POINT: 'm', GEOMETRY_THICKNESS: 'm',
  MESH_DEGENERATE: 'm', MESH_SIDE_EPS: 'm',
};

/** The fragments, marked. */
export const FRAGMENTS: readonly string[] = [
  // Collision: cached manifolds, box and hull tests
  `length(pos - last.pos.xyz) > ${REUSE_LIN_TOL}/*m*/`,
  '- extent(B, A.ax[k]) > 1e-3/*m*/',
  '- extent(B, B.ax[k]) > 1e-3/*m*/',
  'abs(d) > P.aabb + aabbHalf(B) + vec3f(1e-4/*m*/',
  'if (abs(denom) > SAT_AXIS_EPSILON/*m*/) { t = clamp(da / denom, 0.0, 1.0); }',
  'if (a <= SAT_AXIS_EPSILON/*m2*/ && e <= SAT_AXIS_EPSILON/*m2*/) {',
  '} else if (a <= SAT_AXIS_EPSILON/*m2*/) {',
  'if (e <= SAT_AXIS_EPSILON/*m2*/) {',
  'if (abs(denom) > SAT_AXIS_EPSILON/*m4*/) { s = clamp((b * f - c * e) / denom, 0.0, 1.0); }',
  '0.95 * edge.sep > face.sep + 0.01/*m*/;',
  'edge.sep > 0.95 * face.sep + 0.01/*m*/;',
  'if (abs(da - db) > SAT_AXIS_EPSILON/*m*/) {',
  'if (l < SAT_AXIS_EPSILON/*m*/) { continue; }',
  'max(e, SAT_AXIS_EPSILON/*m2*/)',
  'max(a, SAT_AXIS_EPSILON/*m2*/)',
  'eq.sep > 0.95 * faceSep + 0.01/*m*/;',
  '0.95 * eq.sep > faceSep + 0.01/*m*/;',
  // Triangles, heightfields and capsules
  '* (1.0/*m*/ + max(max(h.x, h.y), h.z))',
  'if (abs(da - db) > POLY_AXIS_EPSILON/*m*/) {',
  'if (l < POLY_AXIS_EPSILON/*m*/) { continue; }',
  'max(ee, POLY_AXIS_EPSILON/*m2*/)',
  'max(a, POLY_AXIS_EPSILON/*m2*/)',
  'select(0.95 * faceSep > triSep + 0.01/*m*/, faceSep > 0.95 * triSep + 0.01/*m*/, bias)',
  'if (max(edgeRef, shapeRef) < leastSep - 0.01/*m*/) { return; }',
  '0.95 * edgeSep > faceRef + 0.01/*m*/;',
  'edgeSep > 0.95 * faceRef + 0.01/*m*/;',
  '< -1.0e-5/*m*/ * length(vec2f(ed.x, ed.z))',
  'if (a <= 1e-12/*m2*/ && e <= 1e-12/*m2*/) {',
  'if (a <= 1e-12/*m2*/) {',
  'if (e <= 1e-12/*m2*/) {',
  'if (abs(d[j]) < 1e-12/*m*/) {',
  'len > 1e-9/*m*/ && abs(d[u32(edge)])',
  'if (dist > 1e-9/*m*/) {',
  // Fast bodies
  'bodies[j].size.xyz * 0.5 + e + vec3f(1e-4/*m*/)',
  '(e + 1e-4/*m*/) * (e + 1e-4/*m*/)',
  'F.b.h[k] + e + turn + 1e-4/*m*/;',
  `approach(m, p) > ${IMPACT_SPEED}.0/*m/s*/)`,
  // Joints: springs, hinges, swing and twist, sliders, their tuning
  'if (len <= 1.0e-6/*m*/) { return; }',
  'if (I >= BIG) { return PENALTY_MIN/*1/m2*/; }',
  'return max(PENALTY_MIN/*1/m2*/, I / (params.dt * params.dt * L * L));',
  'return clamp(I / (params.dt * params.dt * L * L), PENALTY_MIN/*1/m2*/, PENALTY_MAX/*1/m2*/);',
  'max(k.c0Ang.x * params.gamma, PENALTY_MIN/*1/m2*/), floor), PENALTY_MAX/*1/m2*/)',
  'max(k.c0Ang.x * params.gamma, PENALTY_MIN/*1/m2*/), motorFloor), PENALTY_MAX/*1/m2*/)',
  'c0Ang.x = min(c0Ang.x + abs(c) * params.betaAng, PENALTY_MAX/*1/m2*/);',
  'vec2f(offFloor), vec2f(PENALTY_MAX/*1/m2*/))',
  'jointLoadFloor(vec3f(k.lamAng.xy/*1/m*/ * decay, 0.0)))), vec2f(PENALTY_MAX/*1/m2*/))',
  'max(k.penAng.z * params.gamma, PENALTY_MIN/*1/m2*/), floor), PENALTY_MAX/*1/m2*/)',
  'max(k.penAng.z * params.gamma, PENALTY_MIN/*1/m2*/), max(floor, hingeLimitMassFloor(a, b))), PENALTY_MAX/*1/m2*/)',
  'vec2f(min(penAng.w, PENALTY_MAX/*1/m2*/))',
  'vec3f(min(penAng.w, PENALTY_MAX/*1/m2*/))',
  'penAng.z = min(penAng.z + abs(lim.x) * params.betaAng, PENALTY_MAX/*1/m2*/);',
  'penAng.x = min(penAng.x + abs(c) * params.betaAng, PENALTY_MAX/*1/m2*/);',
  'penAng.y = min(penAng.y + abs(lim.x) * params.betaAng, PENALTY_MAX/*1/m2*/);',
  'vec2f(select(max(PENALTY_MIN/*1/m2*/, Is / d), PENALTY_MIN/*1/m2*/, Is >= BIG), select(max(PENALTY_MIN/*1/m2*/, It / d), PENALTY_MIN/*1/m2*/, It >= BIG))',
  'vec2f(PENALTY_MIN/*1/m2*/)), floors), vec2f(PENALTY_MAX/*1/m2*/))',
  'vec3f(min(PENALTY_MIN/*1/m2*/, k.penAng.w))',
  'clamp(k.penAng.xyz * params.gamma, vec3f(PENALTY_MIN/*1/m2*/), vec3f(PENALTY_MAX/*1/m2*/))',
  'vec3f(max(PENALTY_MIN/*1/m2*/, jointLoadFloor(k.lamAng.xyz/*1/m*/ * decay))), vec3f(PENALTY_MAX/*1/m2*/))',
  'if (g < 1e-3/*m/s2*/) { return 0.0; }',
  'if (m >= BIG) { return PENALTY_MIN/*1/m2*/; }\n  return clamp(JOINT_LIMIT_FLOOR/*1/m2*/ * m / (params.dt * params.dt), PENALTY_MIN/*1/m2*/, PENALTY_MAX/*1/m2*/);',
  'clamp(k.penAng.xyz * keep, vec3f(floors.y), vec3f(PENALTY_MAX/*1/m2*/))',
  'min(k.penAng.xyz + abs(turn) * params.betaAng, vec3f(PENALTY_MAX/*1/m2*/))',
  `abs(d) <= vec3f(${MAX_ITERATION_MOVE.toFixed(1)}/*m*/)`,
  // Cloth, rods and strands: a bending element's penalty is a torque (N·m), and a rod's products of stiffnesses leave f32 when small
  // (its cold and warm starts read as a distance element's do, so they are found by the lines around them)
  '|| bodyCold(e.w)) {\n    joints[j].penLin = vec4f(min(PENALTY_MIN/*m2*/, k.penLin.w), 0.0, 0.0, k.penLin.w);\n    return;\n  }\n  joints[j].penLin = vec4f(min(clamp(k.penLin.x * params.gamma, PENALTY_MIN/*m2*/, PENALTY_MAX/*m2*/)',
  'params.betaLin/*m3*/ * sqrt(k.rB.x) * length(s), min(k.penLin.w, PENALTY_MAX/*m2*/))',
  '(k.penLin.z/*1/Nm*/ * rodPole(',
  '(k.penAng.x/*1/Nm*/ * rodPole(',
  '(-2.0 * k.penLin.y/*1/Nm*/ / k.penLin.x)',
  '(kPrev/*1/Nm*/ * pole(',
  '(kNext/*1/Nm*/ * pole(',
  '(-2.0 * kss/*1/Nm*/ / l)',
  'd / dist, dist > 1e-12/*m*/)',
  // Wind: its gusts are waves in space and time
  'if (g == 0.0 || speed <= 1.0e-6/*m/s*/) { return w; }',
  'w / speed, speed > 1e-6/*m/s*/)',
  'let t = f32(params.step) * params.dt/*1/s*/;',
  'let a = dot(x/*1/m*/, d);',
  'let c = dot(x/*1/m*/, side);',
  'let h = dot(x/*1/m*/, up);',
  '+ 0.6 * x.z/*1/m*/',
  '+ 0.4 * x.z/*1/m*/',
  '- 0.7 * x.z/*1/m*/',
  '+ 1.3 * x.z/*1/m*/',
  'if (len <= 1.0e-12/*m2*/) { return; }',
  'if (lt > 1.0e-12/*m/s*/) {',
  // Pushes: the least moment of inertia divided by
  '.xyz, vec3f(1e-12/*kgm2*/))',
];

/** Fragments that need more than marks: the text as it stands, and what it becomes. A slider's floors are a force's and a torque's in one vector. */
export const RESPELLED: readonly (readonly [string, string])[] = [
  ['return vec2f(PENALTY_MIN);', 'return vec2f(PENALTY_MIN, PENALTY_MIN/*1/m2*/);'],
  ['vec2f(PENALTY_MIN), vec2f(PENALTY_MAX))', 'vec2f(PENALTY_MIN, PENALTY_MIN/*1/m2*/), vec2f(PENALTY_MAX, PENALTY_MAX/*1/m2*/))'],
];

const UNIT = Object.keys(UNITS).join('|');
const COMMENT = new RegExp(`/\\*(?:${UNIT})\\*/`, 'g');
const MARK = new RegExp(`([A-Za-z_][\\w.]*|(?:\\d+\\.?\\d*|\\.\\d+)(?:e[-+]?\\d+)?)/\\*(${UNIT})\\*/`, 'g');
const CONSTANT = /const (\w+) = ([\d.]+(?:e[-+]?\d+)?);/g;
const REWRITES: readonly (readonly [string, string])[] = [...FRAGMENTS.map((f) => [f.replace(COMMENT, ''), f] as const), ...RESPELLED].sort((a, b) => b[0].length - a[0].length);

/** A module's text with every number that has a unit marked with it. */
export function markUnitsWGSL(code: string): string {
  let s = code.replace(CONSTANT, (line, name: string, value: string) => (name in CONSTANTS ? `const ${name} = ${value}/*${CONSTANTS[name]}*/;` : line));
  for (const [plain, marked] of REWRITES) if (s.includes(plain)) s = s.replaceAll(plain, marked);
  return s;
}

/** A WGSL f32 literal. */
function literal(v: number): string {
  const s = String(Math.fround(v));
  return /[.e]/.test(s) ? s : `${s}.0`;
}

/** Marked text with each marked number times `scale(its unit's powers of length, mass and time)`. */
export function scaleMarksWGSL(marked: string, scale: (length: number, mass: number, time: number) => number): string {
  return marked.replace(MARK, (_, value: string, unit: string) => {
    const by = scale(...UNITS[unit]);
    return /^[\d.]/.test(value) ? literal(Number(value) * by) : `(${value} * ${literal(by)})`;
  });
}
