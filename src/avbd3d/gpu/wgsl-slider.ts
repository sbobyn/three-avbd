// Opt-in slider (prismatic) joint rows (STE-3339, 2026-12-29; the CPU reference is ../ref/slider.ts Slider,
// operation for operation): a variant of the solve module, made by adding the functions below and a branch to
// its joint warm start, primal and dual, as ./wgsl-hinge-servo.ts rewrites the hinge's. A solver without a
// slider compiles the module it did, byte for byte (GpuSolver3D.enableSliders compiles this on the first one).
//
// The record is a joint's 160 bytes (layout.ts T_SLIDER says what each word holds): the across rows and the limit
// in the linear lanes, the angle lock where a fixed joint has it (so jointAngRows serves both), the motor in the
// words a fixed joint's step-start linear error takes, which a slider works out from the step-start poses instead.

import { T_SLIDER } from './layout.ts';

function rewrite(code: string, from: string, to: string, what: string): string {
  const parts = code.split(from);
  if (parts.length !== 2) throw new Error(`slider: the module holds ${what} ${parts.length - 1} times, not once; update ./wgsl-slider.ts`);
  return parts.join(to);
}

/** `alpha`: the step's error correction in the dual update, `decayAlpha` the warm start's (joints.alpha replaces both). */
const sliderRowsWGSL = (alpha: string, decayAlpha: string): string => /* wgsl */ `const T_SLIDER = ${T_SLIDER};

/** A slider's frame at A's rotation qa, in the world: columns n (the axis), u and v across it. */
fn sliderFrame(k: Joint, qa: vec4f) -> mat3x3f {
  let basis = orthonormal(k.restStart.xyz);
  return mat3x3f(qrotate(qa, basis[0]), qrotate(qa, basis[1]), qrotate(qa, basis[2]));
}

/** Anchor B less anchor A along n, u and v at the step-start poses: x the slide then, yz the across errors. */
fn sliderStart(k: Joint, a: i32, b: i32) -> vec3f {
  var pA = k.rA.xyz;
  var qa = vec4f(0.0, 0.0, 0.0, 1.0);
  if (a >= 0) {
    qa = bodies[a].initialRot;
    pA = qrotate(qa, k.rA.xyz) + bodies[a].initialPos.xyz;
  }
  return (qrotate(bodies[b].initialRot, k.rB.xyz) + bodies[b].initialPos.xyz - pA) * sliderFrame(k, qa);
}

/** The limit row at slide s: x its error, stabilized on its violation at the step start only, y its side (hingeLimit's, in metres). */
fn sliderLimit(k: Joint, s: f32, s0: f32, alpha: f32) -> vec2f {
  let lower = k.rA.w;
  let upper = k.rB.w;
  let lo = lower > -HARD;
  let hi = upper < HARD;
  var side = 0.0;
  if (lo && hi && lower == upper) { side = 3.0; }
  else if (hi && (!lo || s > 0.5 * (lower + upper))) { side = 2.0; }
  else if (lo) { side = 1.0; }
  if (side == 0.0) { return vec2f(0.0); }
  let bound = select(upper, lower, side == 1.0);
  let c0 = s0 - bound;
  var err = c0;
  if (side == 2.0) { err = max(c0, 0.0); }
  else if (side == 1.0) { err = min(c0, 0.0); }
  return vec2f(s - bound - alpha * err, side);
}

fn sliderClamp(side: f32, f: f32) -> f32 {
  if (side == 2.0) { return max(f, 0.0); }
  if (side == 1.0) { return min(f, 0.0); }
  return f;
}

/** Where a hard position motor holds the slide (Slider.heldAt): its target, kept inside the limits. */
fn sliderHeldAt(k: Joint) -> f32 {
  return clamp(k.c0Lin.y, k.rA.w, k.rB.w);
}

/** The motor row at slide s: x its force before the cap, y its stiffness (Slider.motorRow; the cap's sign says which motor). */
fn sliderMotor(k: Joint, s: f32, s0: f32) -> vec2f {
  if (k.c0Lin.z > 0.0) { return vec2f(k.c0Lin.x * (s - s0 - k.c0Lin.y * params.dt) + k.c0Lin.w, k.c0Lin.x); }
  if (k.c0Lin.x >= 0.0) { return vec2f(k.c0Lin.x * (s - sliderHeldAt(k)) + k.c0Lin.w, k.c0Lin.x); }
  let c = k.c0Lin.w / params.dt;
  return vec2f(-k.c0Lin.x * (s - k.c0Lin.y) + c * (s - s0), c - k.c0Lin.x);
}

/** The rows' penalty floors (Slider.floors): x the lighter dynamic end's mass over dt^2, y the smaller largest moment about B's anchor over (dt L)^2. */
fn sliderFloors(k: Joint, a: i32, b: i32) -> vec2f {
  var m = BIG;
  var I = BIG;
  let armB = qrotate(bodies[b].rot, k.rB.xyz);
  if (a >= 0 && bodies[a].size.w > 0.0) {
    let x = bodies[a].moment.xyz;
    let arm = armB + bodies[b].pos.xyz - bodies[a].pos.xyz;
    m = bodies[a].size.w;
    I = max(x.x, max(x.y, x.z)) + m * dot(arm, arm);
  }
  if (bodies[b].size.w > 0.0) {
    let x = bodies[b].moment.xyz;
    m = min(m, bodies[b].size.w);
    I = min(I, max(x.x, max(x.y, x.z)) + bodies[b].size.w * dot(armB, armB));
  }
  if (m >= BIG) { return vec2f(PENALTY_MIN); }
  let h2 = params.dt * params.dt;
  return clamp(vec2f(m / h2, I / (h2 * k.lamAng.w * k.lamAng.w)), vec2f(PENALTY_MIN), vec2f(PENALTY_MAX));
}

fn warmStartSlider(j: u32) {
  let k = joints[j];
  let a = info[j].y;
  let b = info[j].z;
  if ((a >= 0 && !bodyEnabled(u32(a))) || !bodyEnabled(u32(b))) { return; }
  // Broken or switched off: the motor and the limit stop with the rest
  if (k.penLin.w == 0.0 && k.penAng.w == 0.0) { return; }
  let floors = sliderFloors(k, a, b);
  // A soft position motor holds its gains in the penalty and multiplier words
  let soft = k.c0Lin.x < 0.0;
  let cold = (a >= 0 && bodyCold(u32(a))) || bodyCold(u32(b));
  let decay = select(${decayAlpha} * params.gamma, 0.0, cold);
  let keep = select(params.gamma, 0.0, cold);
  joints[j].c0Ang = vec4f(jointAngC(k, a, b), k.c0Ang.w);
  joints[j].c0Lin = vec4f(select(clamp(k.c0Lin.x * keep, floors.x, PENALTY_MAX), k.c0Lin.x, soft), k.c0Lin.yz, select(k.c0Lin.w * decay, k.c0Lin.w, soft));
  joints[j].lamLin = vec4f(k.lamLin.xyz * decay, k.lamLin.w);
  joints[j].lamAng = vec4f(k.lamAng.xyz * decay, k.lamAng.w);
  joints[j].penLin = vec4f(clamp(k.penLin.xyz * keep, vec3f(floors.x), vec3f(PENALTY_MAX)), k.penLin.w);
  joints[j].penAng = vec4f(clamp(k.penAng.xyz * keep, vec3f(floors.y), vec3f(PENALTY_MAX)), k.penAng.w);
}

/**
 * A slider's rows on body i (sg: +1 on A, as addJoint's): the across rows, the limit and the motor along n, u and v,
 * which turn with A, so the lever arm on either end runs to B's anchor; then the angle lock, a fixed joint's.
 */
fn addSliderRows(acc: ptr<function, Acc>, k: Joint, a: i32, b: i32, sg: f32, alpha: f32) {
  if (k.penLin.w == 0.0 && k.penAng.w == 0.0) { return; }
  let axes = sliderFrame(k, rotA(a));
  let start = sliderStart(k, a, b);
  let armB = qrotate(bodies[b].rot, k.rB.xyz);
  let pB = armB + bodies[b].pos.xyz;
  let at = (pB - anchorA(k, a)) * axes;
  var arm = armB;
  if (sg > 0.0) { arm = pB - bodies[a].pos.xyz; }
  let across = k.penLin.xy * (at.yz - start.yz * alpha) + k.lamLin.xy;
  addRow(acc, axes[1] * -sg, cross(arm, axes[1]) * -sg, k.penLin.x, across.x);
  addRow(acc, axes[2] * -sg, cross(arm, axes[2]) * -sg, k.penLin.y, across.y);
  var F = axes[1] * across.x + axes[2] * across.y;
  let l = axes[0] * -sg;
  let ja = cross(arm, axes[0]) * -sg;
  if (k.rA.w > -HARD || k.rB.w < HARD) {
    let lim = sliderLimit(k, at.x, start.x, alpha);
    let f = k.penLin.z * lim.x + k.lamLin.z;
    let fc = sliderClamp(lim.y, f);
    if (fc == f || k.lamLin.z != 0.0) {
      addRow(acc, l, ja, k.penLin.z, fc);
      F += axes[0] * fc;
    }
  }
  if (k.c0Lin.z != 0.0) {
    let cap = abs(k.c0Lin.z);
    let motor = sliderMotor(k, at.x, start.x);
    let f = clamp(motor.x, -cap, cap);
    addRow(acc, l, ja, select(0.0, motor.y, f == motor.x), f);
    F += axes[0] * f;
  }
  // Diagonally lumped geometric stiffness (Sec. 3.5), as the ball-socket rows'
  let rf = dot(arm, F);
  let g = vec3f(
    length(arm * F.x - vec3f(rf, 0.0, 0.0)),
    length(arm * F.y - vec3f(0.0, rf, 0.0)),
    length(arm * F.z - vec3f(0.0, 0.0, rf)));
  (*acc).ang += mat3x3f(vec3f(g.x, 0.0, 0.0), vec3f(0.0, g.y, 0.0), vec3f(0.0, 0.0, g.z));
  let T = k.penAng.xyz * jointAngRows(k, a, b, alpha) + k.lamAng.xyz;
  let s = sg * k.lamAng.w;
  addRow(acc, vec3f(0.0), vec3f(s, 0.0, 0.0), k.penAng.x, T.x);
  addRow(acc, vec3f(0.0), vec3f(0.0, s, 0.0), k.penAng.y, T.y);
  addRow(acc, vec3f(0.0), vec3f(0.0, 0.0, s), k.penAng.z, T.z);
}

fn dualSlider(j: u32) {
  let a = info[j].y;
  let b = info[j].z;
  if ((a >= 0 && !bodyEnabled(u32(a))) || !bodyEnabled(u32(b))) { return; }
  let k = joints[j];
  if (k.penLin.w == 0.0 && k.penAng.w == 0.0) { return; }
  let alpha = ${alpha};
  let axes = sliderFrame(k, rotA(a));
  let start = sliderStart(k, a, b);
  let at = (qrotate(bodies[b].rot, k.rB.xyz) + bodies[b].pos.xyz - anchorA(k, a)) * axes;
  let across = at.yz - start.yz * alpha;
  var lamLin = vec4f(k.penLin.xy * across + k.lamLin.xy, k.lamLin.zw);
  var penLin = vec4f(min(k.penLin.xy + abs(across) * params.betaLin, vec2f(PENALTY_MAX)), k.penLin.zw);
  let turn = jointAngRows(k, a, b, alpha);
  var lamAng = vec4f(k.penAng.xyz * turn + k.lamAng.xyz, k.lamAng.w);
  var penAng = vec4f(min(k.penAng.xyz + abs(turn) * params.betaAng, vec3f(PENALTY_MAX)), k.penAng.w);
  // The free axis: the limit (Eq. 11 clamped to its side, ramped only while it acts) and the motor
  if (k.rA.w > -HARD || k.rB.w < HARD) {
    let lim = sliderLimit(k, at.x, start.x, alpha);
    let lambda = sliderClamp(lim.y, penLin.z * lim.x + lamLin.z);
    lamLin.z = lambda;
    if (lambda != 0.0 || lim.y == 3.0) { penLin.z = min(penLin.z + abs(lim.x) * params.betaLin, PENALTY_MAX); }
  }
  var motor = k.c0Lin;
  if (motor.z != 0.0 && motor.x >= 0.0) {
    let cap = abs(motor.z);
    let c = select(at.x - sliderHeldAt(k), at.x - start.x - motor.y * params.dt, motor.z > 0.0);
    let lambda = clamp(motor.x * c + motor.w, -cap, cap);
    motor.w = lambda;
    if (lambda > -cap && lambda < cap) { motor.x = min(motor.x + abs(c) * params.betaLin, PENALTY_MAX); }
  }
  // Fracture on the angle lock's force, with a negative threshold on the across rows' too
  let frac = lamLin.w;
  let limit = abs(frac);
  let linear = frac < 0.0 && dot(lamLin.xy, lamLin.xy) > limit * limit;
  if (limit < BIG && (dot(lamAng.xyz, lamAng.xyz) > limit * limit || linear)) {
    penLin = vec4f(0.0);
    penAng = vec4f(0.0);
    lamLin = vec4f(0.0, 0.0, 0.0, frac);
    lamAng = vec4f(0.0, 0.0, 0.0, lamAng.w);
    motor = vec4f(0.0);
  }
  joints[j].penLin = penLin;
  joints[j].penAng = penAng;
  joints[j].lamLin = lamLin;
  joints[j].lamAng = lamAng;
  joints[j].c0Lin = motor;
  joints[j].c0Ang.w = at.x;
  joints[j].restStart.w = (at.x - start.x) / params.dt;
}

`;

/** The solve module `code` (./wgsl-solve.ts and any of its other variants) with slider rows. Joint tuning's alpha, if `code` has one, is theirs too. */
export function sliderSolveWGSL(code: string): string {
  const tuned = code.includes('const JOINT_ALPHA: f32 = ');
  const rows = tuned ? sliderRowsWGSL('JOINT_ALPHA', 'JOINT_ALPHA') : sliderRowsWGSL('pc.alpha', 'params.alpha');
  let s = rewrite(code, 'fn addJoint(', `${rows}fn addJoint(`, 'addJoint');
  s = rewrite(s, '  // Ball-socket rows\n  if (dot(k.penLin.xyz, k.penLin.xyz) > 0.0) {\n    let F = ', '  if (t == T_SLIDER) {\n    addSliderRows(acc, k, a, b, sg, alpha);\n    return;\n  }\n\n  // Ball-socket rows\n  if (dot(k.penLin.xyz, k.penLin.xyz) > 0.0) {\n    let F = ', "addJoint's ball-socket rows");
  s = rewrite(s, '  if (j >= params.jointCount || info[j].x != T_JOINT) { return; }\n', '  if (j < params.jointCount && info[j].x == T_SLIDER) {\n    warmStartSlider(j);\n    return;\n  }\n  if (j >= params.jointCount || info[j].x != T_JOINT) { return; }\n', "warmStartJoints' type test");
  return rewrite(s, '  if (t != T_JOINT) { return; }\n', '  if (t == T_SLIDER) {\n    dualSlider(j);\n    return;\n  }\n  if (t != T_JOINT) { return; }\n', "dualJoint's type test");
}
