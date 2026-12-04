// The 3D AVBD iterations on the GPU: warm starts, one primal (6-DOF Newton) pass per colour,
// dual updates for joints and contacts, and the velocity update. The constraint math follows
// ../ref (forces.ts, manifold.ts, solver.ts); rows are folded into a register accumulator as
// outer products instead of the reference's 3x3 matrix products.

import { BODY_LIFECYCLE_WGSL, contactBasis, PRELUDE_3D, PRIMAL_LANES_WGSL, T_DISTANCE, T_HINGE, T_SWING_TWIST } from './layout.ts';

/**
 * Built-in aux variant only: a dynamic body's incoming velocities decay by exp(-rate dt) (aux.y
 * linear, aux.z angular, 1/s) before the inertial target and warm start use them, once per step.
 * The decayed values are stored so updateVelocities' prevUp (the adaptive warm start's history)
 * is this step's actual starting velocity. Zero rates take no branch: the undamped arithmetic.
 */
const DAMPING_WGSL = `  if (dynamic && (aux.y > 0.0 || aux.z > 0.0)) {
    vel = vec4f(vel.xyz * exp(-aux.y * dt), vel.w);
    angVel = angVel * exp(-aux.z * dt);
    bodies[i].vel = vel;
    bodies[i].angVel = vec4f(angVel, bodies[i].angVel.w);
  }
`;

/**
 * Joint anchors and errors at the current poses (shared with the particle primal,
 * ./wgsl-particles.ts): the bodies binding, Joint and qrotate from PRELUDE_3D.
 */
export const JOINT_ERRORS_WGSL = /* wgsl */ `fn anchorA(k: Joint, a: i32) -> vec3f {
  if (a < 0) { return k.rA.xyz; }
  return qrotate(bodies[a].rot, k.rA.xyz) + bodies[a].pos.xyz;
}

fn rotA(a: i32) -> vec4f {
  if (a < 0) { return vec4f(0.0, 0.0, 0.0, 1.0); }
  return bodies[a].rot;
}

fn jointLinC(k: Joint, a: i32, b: i32) -> vec3f {
  return anchorA(k, a) - (qrotate(bodies[b].rot, k.rB.xyz) + bodies[b].pos.xyz);
}

/**
 * The angle lock's error: the turn from rotB to rotA·rest (the demo's qsub, 2·vec(q·rotB⁻¹)), in
 * length units by the torque arm. The identity rest gives the demo's qsub(rotA, rotB). q and -q
 * are one rotation, so the quaternion between them is taken in the hemisphere with w >= 0: the
 * short way round, and always restoring (rest, or the two bodies' quaternions, may carry either sign).
 */
fn jointAngC(k: Joint, a: i32, b: i32) -> vec3f {
  let qb = bodies[b].rot;
  var d = qmul(qmul(rotA(a), k.rest), qconj(qb) / dot(qb, qb));
  d = select(d, -d, d.w < 0.0);
  return d.xyz * 2.0 * k.lamAng.w;
}

/** Stabilized linear / angular constraints (Eq. 18 on hard rows). */
fn jointLinRows(k: Joint, a: i32, b: i32, alpha: f32) -> vec3f {
  return jointLinC(k, a, b) - select(vec3f(0.0), k.c0Lin.xyz * alpha, k.penLin.w >= HARD);
}

fn jointAngRows(k: Joint, a: i32, b: i32, alpha: f32) -> vec3f {
  return jointAngC(k, a, b) - select(vec3f(0.0), k.c0Ang.xyz * alpha, k.penAng.w >= HARD);
}
`;

/**
 * The distance element (T_DISTANCE, layout.ts; ../ref/forces.ts DistanceConstraint), shared with
 * the particle primal: its stabilized error and DistanceConstraint.updatePrimal's lumped geometric
 * stiffness. Needs JOINT_ERRORS_WGSL.
 */
export const DISTANCE_WGSL = /* wgsl */ `const T_DISTANCE = ${T_DISTANCE};

/** C = |pA - pB| - rest at separation length len, less alpha C(x-) on a hard row (Eq. 18). */
fn distanceC(k: Joint, len: f32, alpha: f32) -> f32 {
  return len - k.rA.w - select(0.0, alpha * k.c0Lin.x, k.penLin.w >= HARD);
}

/**
 * The geometric stiffness's squared column norms along axis e (n_e: n's component on it), before
 * scaling by |F|: x, the linear block's (columns of P and S^T P, P = (I - n n^T)/len, S = skew(r)),
 * y, the angular block's (rows of S^T P and columns of S^T P S - (rg.n) I + rg n^T). r is the
 * block's lever arm, rg the same for A and -r for B.
 */
fn distanceGeometric(n: vec3f, r: vec3f, rg: vec3f, invLen: f32, e: vec3f, ne: f32) -> vec2f {
  let p = (e - n * ne) * invLen;
  let rp = cross(r, p);
  let s = cross(r, e);
  let q = (s - n * dot(n, s)) * invLen;
  let h = rg * ne - cross(r, q) - e * dot(rg, n);
  return vec2f(dot(p, p) + dot(rp, rp), dot(q, q) + dot(h, h));
}
`;

/**
 * Which distance-element code a solve module holds (GpuSolver3D picks it from the reference at
 * construction): none (every rigid-only solver: the modules are as before), its warm start and
 * dual update only (every element is between particles or a particle and the world: the rigid
 * primal is untouched), or those and the rigid primal's rows (an element has a rigid endpoint).
 */
export type DistanceCode = 'none' | 'particles' | 'rigid';

/**
 * A distance element's warm start (Eq. 19, as warmStartJoints for a joint's linear row, on lane x)
 * and dual update (Eqs. 11, 12, 16), in the solve module of a solver that has one.
 */
const DISTANCE_MODULE_WGSL = /* wgsl */ `${DISTANCE_WGSL}
fn warmStartDistance(j: u32) {
  let a = info[j].y;
  let b = info[j].z;
  if ((a >= 0 && !bodyEnabled(u32(a))) || !bodyEnabled(u32(b))) { return; }
  let k = joints[j];
  joints[j].c0Lin = vec4f(length(jointLinC(k, a, b)) - k.rA.w, 0.0, 0.0, 0.0);
  if ((a >= 0 && bodyCold(u32(a))) || bodyCold(u32(b))) {
    joints[j].lamLin = vec4f(0.0, 0.0, 0.0, k.lamLin.w);
    joints[j].penLin = vec4f(min(PENALTY_MIN, k.penLin.w), 0.0, 0.0, k.penLin.w);
    return;
  }
  joints[j].lamLin = vec4f(k.lamLin.x * (params.alpha * params.gamma), 0.0, 0.0, k.lamLin.w);
  joints[j].penLin = vec4f(min(clamp(k.penLin.x * params.gamma, PENALTY_MIN, PENALTY_MAX), k.penLin.w), 0.0, 0.0, k.penLin.w);
}

fn dualDistance(j: u32) {
  let a = info[j].y;
  let b = info[j].z;
  if ((a >= 0 && !bodyEnabled(u32(a))) || !bodyEnabled(u32(b))) { return; }
  let k = joints[j];
  let pen = k.penLin.x;
  if (pen <= 0.0) { return; }
  let c = distanceC(k, length(jointLinC(k, a, b)), pc.alpha);
  // A hard row keeps a multiplier (Eq. 11); either kind ramps up to its stiffness (Eqs. 12, 16)
  if (k.penLin.w >= HARD) { joints[j].lamLin = vec4f(pen * c + k.lamLin.x, 0.0, 0.0, k.lamLin.w); }
  joints[j].penLin = vec4f(min(pen + params.betaLin * abs(c), min(k.penLin.w, PENALTY_MAX)), 0.0, 0.0, k.penLin.w);
}
`;

/**
 * A distance element's row on rigid body i (DistanceConstraint.updatePrimal): Jacobian ±n linear
 * and ±(r × n) angular, then the lumped geometric stiffness on both diagonals. Its own function,
 * reached from addJoint's first branch, so nothing of it is live across the joint code.
 */
const RIGID_DISTANCE_WGSL = /* wgsl */ `fn addDistance(acc: ptr<function, Acc>, j: u32, alpha: f32, i: u32) {
  let k = joints[j];
  let pen = k.penLin.x;
  if (pen <= 0.0) { return; }
  let a = info[j].y;
  let d = jointLinC(k, a, info[j].z);
  let len = length(d);
  if (len <= 1.0e-6) { return; }
  let f = pen * distanceC(k, len, alpha) + k.lamLin.x;
  let n = d / len;
  let isA = i32(i) == a;
  let sg = select(-1.0, 1.0, isA);
  let r = qrotate(bodies[i].rot, select(k.rB.xyz, k.rA.xyz, isA));
  addRow(acc, n * sg, cross(r, n) * sg, pen, f);
  let rg = r * sg;
  let inv = 1.0 / len;
  let gx = sqrt(distanceGeometric(n, r, rg, inv, vec3f(1.0, 0.0, 0.0), n.x)) * abs(f);
  let gy = sqrt(distanceGeometric(n, r, rg, inv, vec3f(0.0, 1.0, 0.0), n.y)) * abs(f);
  let gz = sqrt(distanceGeometric(n, r, rg, inv, vec3f(0.0, 0.0, 1.0), n.z)) * abs(f);
  (*acc).lin += mat3x3f(vec3f(gx.x, 0.0, 0.0), vec3f(0.0, gy.x, 0.0), vec3f(0.0, 0.0, gz.x));
  (*acc).ang += mat3x3f(vec3f(gx.y, 0.0, 0.0), vec3f(0.0, gy.y, 0.0), vec3f(0.0, 0.0, gz.y));
}

`;

/**
 * One contact point at the current poses (evalContact) and what it needs of each body of its pair
 * (pairBody), shared with the particle primal (./wgsl-particles.ts): the bodies binding, Contact and
 * the contact helpers from PRELUDE_3D.
 */
export const CONTACT_EVAL_WGSL = /* wgsl */ `/** What a contact needs of one body, loaded once per pair: rotation and displacement since x-. */
struct PairBody {
  index: u32,
  rot: vec4f,
  dLin: vec3f,
  dAng: vec3f,
}

fn pairBody(i: u32) -> PairBody {
  let rot = bodies[i].rot;
  return PairBody(i, rot, bodies[i].pos.xyz - bodies[i].initialPos.xyz, qsub(rot, bodies[i].initialRot));
}

/**
 * One contact point evaluated at the current poses: C, the force and the lever arms (callers
 * rebuild their own angular Jacobian rows from these; keeping all six rows live cost
 * registers, and the primal ran 60% slower on mixed piles).
 */
struct ContactEval {
  rAW: vec3f,
  rBW: vec3f,
  C: vec3f,
  F: vec3f,        // cone-clamped force
  frictionScale: f32,
  bounds: f32,
}

fn evalContact(k: Contact, basis: mat3x3f, friction: f32, A: PairBody, B: PairBody, alpha: f32) -> ContactEval {
  // Lever arms at the current rotation, as the reference does for boxes. Sphere contacts use
  // the step-start rotation instead (the Taylor point x-): a rolling sphere turns ~0.1 rad per
  // step, and a lever arm rotated with it puts a false separation into the normal row, so the
  // sphere sank through the ground while gaining energy.
  var rotA = A.rot;
  var rotB = B.rot;
  if ((k.key & ~STICK_BIT) == SPHERE_FEATURE || (k.key & SDF_ROLLING_BIT) != 0u) {
    rotA = bodies[A.index].initialRot;
    rotB = bodies[B.index].initialRot;
  }
  var e: ContactEval;
  e.rAW = qrotate(rotA, k.rA);
  e.rBW = qrotate(rotB, k.rB);

  // Taylor series approximation of C(x) about x- (Sec. 4), one row per basis vector l, with
  // angular Jacobians rA × l and rB × (-l)
  let n = basis[0];
  let t1 = basis[1];
  let t2 = basis[2];
  let keep = 1.0 - alpha;
  e.C = vec3f(
    k.c0x * keep + dot(n, A.dLin) - dot(n, B.dLin) + dot(cross(e.rAW, n), A.dAng) + dot(cross(e.rBW, -n), B.dAng),
    k.c0y * keep + dot(t1, A.dLin) - dot(t1, B.dLin) + dot(cross(e.rAW, t1), A.dAng) + dot(cross(e.rBW, -t1), B.dAng),
    k.c0z * keep + dot(t2, A.dLin) - dot(t2, B.dLin) + dot(cross(e.rAW, t2), A.dAng) + dot(cross(e.rBW, -t2), B.dAng));
  var F = k.pen * e.C + k.lam;
  // Normal pushes only; friction is clamped to the cone
  F.x = min(F.x, 0.0);
  e.bounds = abs(F.x) * friction;
  e.frictionScale = length(F.yz);
  if (e.frictionScale > e.bounds && e.frictionScale > 0.0) {
    F = vec3f(F.x, F.yz * (e.bounds / e.frictionScale));
  }
  e.F = F;
  return e;
}
`;

/**
 * The hinge (T_HINGE, layout.ts; ../ref/hinge.ts Hinge, operation for operation): its warm start,
 * its angular rows on the primal (after the ball-socket rows it shares with T_JOINT) and its dual
 * update. Only in the solve module of a solver that has a hinge (GpuSolver3D.enableHinges): every
 * other solver compiles the modules it did before.
 */
const HINGE_TYPE_WGSL = /* wgsl */ `const T_HINGE = ${T_HINGE};
`;

/**
 * The angle helpers the hinge and the swing-twist rows share: emitted once, after the hinge's type
 * constant when the module holds hinges (so a hinge module's text is what it was before STE-3697).
 */
const ANGLE_WGSL = /* wgsl */ `const TAU = 6.283185307179586;

/** x wrapped into [-pi, pi). */
fn wrapAngle(x: f32) -> f32 {
  return x - TAU * floor(x / TAU + 0.5);
}

fn rotA0(a: i32) -> vec4f {
  if (a < 0) { return vec4f(0.0, 0.0, 0.0, 1.0); }
  return bodies[a].initialRot;
}

`;

const HINGE_ROWS_WGSL = /* wgsl */ `/** The axis as B holds it, in B's frame: rest^-1 axisA. */
fn hingeAxisB(k: Joint) -> vec3f {
  return qrotate(qconj(k.rest), k.restStart.xyz);
}

/** The twist of qb relative to qa rest about the axis (A's frame), wrapped: 2 atan2(d.xyz . axis, d.w) of qa^-1 qb rest^-1. */
fn hingeTwist(k: Joint, qa: vec4f, qb: vec4f) -> f32 {
  let d = qmul(qmul(qconj(qa), qb), qconj(k.rest));
  return wrapAngle(2.0 * atan2(dot(d.xyz, k.restStart.xyz), d.w));
}

/** The off-axis rows' error at rotations qa, qb: L (nA . u, nA . v), u and v fixed in B, across the axis. */
fn hingeOff(k: Joint, qa: vec4f, qb: vec4f) -> vec2f {
  let n = qrotate(qa, k.restStart.xyz);
  let basis = orthonormal(hingeAxisB(k));
  return vec2f(dot(n, qrotate(qb, basis[1])) * k.lamAng.w, dot(n, qrotate(qb, basis[2])) * k.lamAng.w);
}

/**
 * x: the angle now, unwrapped against the step start; y: the step's turn; z: the angle at the step
 * start, unwrapped against the angle tracked (J_HINGE_ANGLE, the last iteration's).
 */
fn hingeAngles(k: Joint, a: i32, b: i32) -> vec3f {
  let raw0 = hingeTwist(k, rotA0(a), bodies[b].initialRot);
  let theta0 = k.c0Ang.w + wrapAngle(raw0 - k.c0Ang.w);
  let d = wrapAngle(hingeTwist(k, rotA(a), bodies[b].rot) - raw0);
  return vec3f(theta0 + d, d, theta0);
}

/**
 * The limit row at angle theta: x its error, stabilized on its violation at the step start only
 * (Eq. 18), y its side: 0 none, 1 the lower bound (force <= 0), 2 the upper (>= 0), 3 both (locked).
 */
fn hingeLimit(k: Joint, theta: f32, theta0: f32, alpha: f32) -> vec2f {
  let lower = k.rA.w;
  let upper = k.rB.w;
  let lo = lower > -HARD;
  let hi = upper < HARD;
  var side = 0.0;
  if (lo && hi && lower == upper) { side = 3.0; }
  else if (hi && (!lo || theta > 0.5 * (lower + upper))) { side = 2.0; }
  else if (lo) { side = 1.0; }
  if (side == 0.0) { return vec2f(0.0); }
  let bound = select(upper, lower, side == 1.0);
  let L = k.lamAng.w;
  let c0 = L * (theta0 - bound);
  var err = c0;
  if (side == 2.0) { err = max(c0, 0.0); }
  else if (side == 1.0) { err = min(c0, 0.0); }
  return vec2f(L * (theta - bound) - alpha * err, side);
}

fn clampLimit(side: f32, f: f32) -> f32 {
  if (side == 2.0) { return max(f, 0.0); }
  if (side == 1.0) { return min(f, 0.0); }
  return f;
}

/** The free-axis rows' penalty floor: the lighter dynamic end's moment about the axis over dt^2 L^2. */
fn hingeFloor(k: Joint, a: i32, b: i32) -> f32 {
  var I = BIG;
  if (a >= 0 && bodies[a].size.w > 0.0) {
    let x = k.restStart.xyz;
    I = dot(bodies[a].moment.xyz, x * x);
  }
  if (bodies[b].size.w > 0.0) {
    let x = hingeAxisB(k);
    I = min(I, dot(bodies[b].moment.xyz, x * x));
  }
  if (I >= BIG) { return PENALTY_MIN; }
  let L = k.lamAng.w;
  return max(PENALTY_MIN, I / (params.dt * params.dt * L * L));
}

/**
 * The least penalties of a hinge's rows with FLAG_MASS_PENALTY (GpuParams3D.massPenalty; the
 * reference has no such rule, as for contacts, and the parity tests switch it off). The demo's
 * ramp from PENALTY_MIN (β|C| an iteration) takes many steps to catch up with a load, and the
 * joint gives meanwhile (a pendulum's anchors opened by 6 mm). A hinge's linear rows start at the
 * heavier dynamic end's mass over dt², its off-axis rows at the heavier end's largest principal
 * moment over (dt L)², the inertia terms of the primal Hessian. The limit and the motor keep
 * hingeFloor (the lighter end's moment about the axis): the off-axis floor on the limit too held a
 * ragdoll's neck worse (0.67 rad past its limit at rest, against 0.05 rad), so it is not used
 * there. The hinge's rows only: ball and fixed joints keep the demo's ramp.
 */
fn hingeLinFloor(a: i32, b: i32) -> f32 {
  if ((params.flags & FLAG_MASS_PENALTY) == 0u) { return PENALTY_MIN; }
  var m = max(bodies[b].size.w, 0.0);
  if (a >= 0) { m = max(m, bodies[a].size.w); }
  return clamp(m / (params.dt * params.dt), PENALTY_MIN, PENALTY_MAX);
}

fn hingeAngFloor(k: Joint, a: i32, b: i32) -> f32 {
  if ((params.flags & FLAG_MASS_PENALTY) == 0u) { return PENALTY_MIN; }
  var I = 0.0;
  if (bodies[b].size.w > 0.0) { let m = bodies[b].moment.xyz; I = max(m.x, max(m.y, m.z)); }
  if (a >= 0 && bodies[a].size.w > 0.0) { let m = bodies[a].moment.xyz; I = max(I, max(m.x, max(m.y, m.z))); }
  let L = k.lamAng.w;
  return clamp(I / (params.dt * params.dt * L * L), PENALTY_MIN, PENALTY_MAX);
}

fn warmStartHinge(j: u32) {
  let k = joints[j];
  let a = info[j].y;
  let b = info[j].z;
  if ((a >= 0 && !bodyEnabled(u32(a))) || !bodyEnabled(u32(b))) { return; }
  // Broken or switched off: the motor and the limit stop with the rest
  if (k.penLin.w == 0.0 && k.penAng.w == 0.0) { return; }
  let floor = hingeFloor(k, a, b);
  let linFloor = hingeLinFloor(a, b);
  let offFloor = hingeAngFloor(k, a, b);
  if ((a >= 0 && bodyCold(u32(a))) || bodyCold(u32(b))) {
    joints[j].c0Lin = vec4f(jointLinC(k, a, b), 0.0);
    joints[j].c0Ang = vec4f(floor, k.c0Ang.yzw);
    joints[j].lamLin = vec4f(vec3f(0.0), k.lamLin.w);
    joints[j].lamAng = vec4f(vec3f(0.0), k.lamAng.w);
    joints[j].penLin = vec4f(vec3f(min(linFloor, k.penLin.w)), k.penLin.w);
    joints[j].penAng = vec4f(vec2f(min(offFloor, k.penAng.w)), floor, k.penAng.w);
    return;
  }
  let decay = params.alpha * params.gamma;
  joints[j].c0Lin = vec4f(jointLinC(k, a, b), k.c0Lin.w * decay);
  joints[j].c0Ang = vec4f(min(max(max(k.c0Ang.x * params.gamma, PENALTY_MIN), floor), PENALTY_MAX), k.c0Ang.yzw);
  joints[j].lamLin = vec4f(k.lamLin.xyz * decay, k.lamLin.w);
  joints[j].lamAng = vec4f(k.lamAng.xyz * decay, k.lamAng.w);
  joints[j].penLin = vec4f(min(clamp(k.penLin.xyz * params.gamma, vec3f(linFloor), vec3f(PENALTY_MAX)), vec3f(k.penLin.w)), k.penLin.w);
  let off = min(clamp(k.penAng.xy * params.gamma, vec2f(offFloor), vec2f(PENALTY_MAX)), vec2f(k.penAng.w));
  joints[j].penAng = vec4f(off, min(max(max(k.penAng.z * params.gamma, PENALTY_MIN), floor), PENALTY_MAX), k.penAng.w);
}

/**
 * The hinge's angular rows on body i (sg: +1 on A): the off-axis pair, gradient sg L (nA x u), then
 * the limit (while it acts, or while it carries force: clamped to 0 it then adds its stiffness with
 * no force, otherwise nothing) and the motor (at its cap a constant torque: its force and no
 * stiffness), gradient -sg L nA.
 */
fn addHingeRows(acc: ptr<function, Acc>, k: Joint, a: i32, b: i32, sg: f32, alpha: f32) {
  let L = k.lamAng.w;
  let qb = bodies[b].rot;
  let n = qrotate(rotA(a), k.restStart.xyz);
  if (k.penAng.x > 0.0 || k.penAng.y > 0.0) {
    let basis = orthonormal(hingeAxisB(k));
    let u = qrotate(qb, basis[1]);
    let v = qrotate(qb, basis[2]);
    let c0 = select(vec2f(0.0), hingeOff(k, rotA0(a), bodies[b].initialRot) * alpha, k.penAng.w >= HARD);
    let C = vec2f(dot(n, u) * L, dot(n, v) * L) - c0;
    let F = k.penAng.xy * C + k.lamAng.xy;
    addRow(acc, vec3f(0.0), cross(n, u) * (sg * L), k.penAng.x, F.x);
    addRow(acc, vec3f(0.0), cross(n, v) * (sg * L), k.penAng.y, F.y);
  }
  let limited = k.rA.w > -HARD || k.rB.w < HARD;
  let motor = k.c0Ang.z > 0.0;
  if (!limited && !motor) { return; }
  let ja = n * (-sg * L);
  let ang = hingeAngles(k, a, b);
  if (limited) {
    let lim = hingeLimit(k, ang.x, ang.z, alpha);
    let f = k.penAng.z * lim.x + k.lamAng.z;
    let fc = clampLimit(lim.y, f);
    if (fc == f || k.lamAng.z != 0.0) { addRow(acc, vec3f(0.0), ja, k.penAng.z, fc); }
  }
  if (motor) {
    let cap = k.c0Ang.z / L;
    let fRaw = k.c0Ang.x * (L * (ang.y - k.c0Ang.y * params.dt)) + k.c0Lin.w;
    let f = clamp(fRaw, -cap, cap);
    addRow(acc, vec3f(0.0), ja, select(0.0, k.c0Ang.x, f == fRaw), f);
  }
}

fn dualHinge(j: u32) {
  let a = info[j].y;
  let b = info[j].z;
  if ((a >= 0 && !bodyEnabled(u32(a))) || !bodyEnabled(u32(b))) { return; }
  let k = joints[j];
  if (k.penLin.w == 0.0 && k.penAng.w == 0.0) { return; }
  let alpha = pc.alpha;
  var penLin = k.penLin;
  var penAng = k.penAng;
  var lamLin = k.lamLin;
  var lamAng = k.lamAng;
  var c0Lin = k.c0Lin;
  var c0Ang = k.c0Ang;
  // Ball-socket rows, as dualJoint's
  if (dot(penLin.xyz, penLin.xyz) > 0.0) {
    let C = jointLinRows(k, a, b, alpha);
    if (penLin.w >= HARD) { lamLin = vec4f(penLin.xyz * C + lamLin.xyz, lamLin.w); }
    penLin = vec4f(min(penLin.xyz + abs(C) * params.betaLin, vec3f(min(penLin.w, PENALTY_MAX))), penLin.w);
  }
  // Off-axis rows
  if (penAng.x > 0.0 || penAng.y > 0.0) {
    let hard = penAng.w >= HARD;
    let C = hingeOff(k, rotA(a), bodies[b].rot) - select(vec2f(0.0), hingeOff(k, rotA0(a), bodies[b].initialRot) * alpha, hard);
    if (hard) { lamAng = vec4f(penAng.xy * C + lamAng.xy, lamAng.zw); }
    penAng = vec4f(min(penAng.xy + abs(C) * params.betaAng, vec2f(min(penAng.w, PENALTY_MAX))), penAng.zw);
  }
  // The free axis: the limit (Eq. 11 clamped to its side, ramped only while it acts) and the motor
  let ang = hingeAngles(k, a, b);
  if (k.rA.w > -HARD || k.rB.w < HARD) {
    let lim = hingeLimit(k, ang.x, ang.z, alpha);
    let lambda = clampLimit(lim.y, penAng.z * lim.x + lamAng.z);
    lamAng.z = lambda;
    if (lambda != 0.0 || lim.y == 3.0) { penAng.z = min(penAng.z + abs(lim.x) * params.betaAng, PENALTY_MAX); }
  }
  if (c0Ang.z > 0.0) {
    let L = k.lamAng.w;
    let cap = c0Ang.z / L;
    let c = L * (ang.y - c0Ang.y * params.dt);
    let lambda = clamp(c0Ang.x * c + c0Lin.w, -cap, cap);
    c0Lin.w = lambda;
    if (lambda > -cap && lambda < cap) { c0Ang.x = min(c0Ang.x + abs(c) * params.betaAng, PENALTY_MAX); }
  }
  c0Ang.w = ang.x;
  // Fracture on the angular force (off-axis rows and limit), with a negative threshold the linear too
  let frac = lamLin.w;
  let limit = abs(frac);
  let linear = frac < 0.0 && dot(lamLin.xyz, lamLin.xyz) > limit * limit;
  if (limit < BIG && (dot(lamAng.xyz, lamAng.xyz) > limit * limit || linear)) {
    penLin = vec4f(0.0);
    penAng = vec4f(0.0);
    lamLin = vec4f(0.0, 0.0, 0.0, frac);
    lamAng = vec4f(0.0, 0.0, 0.0, lamAng.w);
    c0Lin.w = 0.0;
    c0Ang.x = 0.0;
  }
  joints[j].penLin = penLin;
  joints[j].penAng = penAng;
  joints[j].lamLin = lamLin;
  joints[j].lamAng = lamAng;
  joints[j].c0Lin = c0Lin;
  joints[j].c0Ang = c0Ang;
  joints[j].restStart = vec4f(k.restStart.xyz, ang.y / params.dt);
}
`;

const HINGE_WGSL = HINGE_TYPE_WGSL + ANGLE_WGSL + HINGE_ROWS_WGSL;

/**
 * The swing-twist limited ball joint (T_SWING_TWIST, layout.ts; ../ref/swing-twist.ts SwingTwist,
 * operation for operation): its warm start (a ball joint's for the ball-socket rows), its limit rows
 * on the primal (after the ball-socket rows it shares with T_JOINT) and its dual update. Only in the
 * solve module of a solver that has one (GpuSolver3D.enableSwingTwist), after ANGLE_WGSL: every
 * other solver compiles the modules it did before.
 */
const SWING_TWIST_WGSL = /* wgsl */ `const T_SWING_TWIST = ${T_SWING_TWIST};

/** The relative rotation in the joint frame F (restStart): F^-1 qa^-1 qb rest^-1 F, x the twist axis. */
fn stRelative(k: Joint, qa: vec4f, qb: vec4f) -> vec4f {
  let d = qmul(qmul(qconj(qa), qb), qconj(k.rest));
  return qmul(qmul(qconj(k.restStart), d), k.restStart);
}

/**
 * Swing and twist at rotations qa, qb: the swing, the swing row's error over L (theta - its cone's
 * half-angle in the swing's direction), the wrapped twist, and both rows' gradients w.r.t. a world
 * turn of B over L, in the world (0 where undefined). See ../ref/swing-twist.ts for the derivation.
 */
struct SwingTwistEval {
  swing: f32,
  swingC: f32,
  twist: f32,
  swingGrad: vec3f,
  twistGrad: vec3f,
  curvature: f32,
  phiGrad: vec3f,
}

fn stEval(k: Joint, qa: vec4f, qb: vec4f) -> SwingTwistEval {
  let q = stRelative(k, qa, qb);
  let bx = 1.0 - 2.0 * (q.y * q.y + q.z * q.z);
  let by = 2.0 * (q.x * q.y + q.w * q.z);
  let bz = 2.0 * (q.x * q.z - q.w * q.y);
  let r = sqrt(by * by + bz * bz);
  var e: SwingTwistEval;
  e.swing = atan2(r, bx);
  let toWorld = qmul(qa, k.restStart);
  if (k.c0Ang.x < HARD && r > 1.0e-6) {
    let c = -bz / r;
    let s = by / r;
    let iy = 1.0 / (k.c0Ang.x * k.c0Ang.x);
    let iz = 1.0 / (k.c0Ang.y * k.c0Ang.y);
    let lim = 1.0 / sqrt(c * c * iy + s * s * iz);
    let dlim = -lim * lim * lim * c * s * (iz - iy);
    let cot = bx / r;
    e.swingC = e.swing - lim;
    e.swingGrad = qrotate(toWorld, vec3f(-dlim, c - dlim * cot * (-by / r), s - dlim * cot * (-bz / r)));
    let d = iz - iy;
    e.curvature = -lim * lim * lim * d * (c * c - s * s) + 3.0 * lim * lim * lim * lim * lim * d * d * c * c * s * s;
    e.phiGrad = qrotate(toWorld, vec3f(1.0, cot * (-by / r), cot * (-bz / r)));
  } else {
    e.swingC = e.swing - min(k.c0Ang.x, k.c0Ang.y);
    e.swingGrad = vec3f(0.0);
    e.curvature = 0.0;
    e.phiGrad = vec3f(0.0);
  }
  let m = q.x * q.x + q.w * q.w;
  e.twist = wrapAngle(2.0 * atan2(q.x, q.w));
  e.twistGrad = vec3f(0.0);
  if (m > 1.0e-12) { e.twistGrad = qrotate(toWorld, vec3f(1.0, (q.w * q.z + q.x * q.y) / m, (q.x * q.z - q.w * q.y) / m)); }
  return e;
}

/**
 * The twist row at angle theta (the hinge's limit row on rA.w, rB.w): x its error, stabilized on
 * its violation at the step start only (Eq. 18), y its side: 0 none, 1 lower, 2 upper, 3 locked.
 */
fn stTwistLimit(k: Joint, theta: f32, theta0: f32, alpha: f32) -> vec2f {
  let lower = k.rA.w;
  let upper = k.rB.w;
  let lo = lower > -HARD;
  let hi = upper < HARD;
  var side = 0.0;
  if (lo && hi && lower == upper) { side = 3.0; }
  else if (hi && (!lo || theta > 0.5 * (lower + upper))) { side = 2.0; }
  else if (lo) { side = 1.0; }
  if (side == 0.0) { return vec2f(0.0); }
  let bound = select(upper, lower, side == 1.0);
  let L = k.lamAng.w;
  let c0 = L * (theta0 - bound);
  var err = c0;
  if (side == 2.0) { err = max(c0, 0.0); }
  else if (side == 1.0) { err = min(c0, 0.0); }
  return vec2f(L * (theta - bound) - alpha * err, side);
}

fn stClampTwist(side: f32, f: f32) -> f32 {
  if (side == 2.0) { return max(f, 0.0); }
  if (side == 1.0) { return min(f, 0.0); }
  return f;
}

/** A body's moment about the joint frame's axes (qf: the frame as the body holds it): x about the twist axis, y the smaller about the swing axes. */
fn stMoments(i: i32, qf: vec4f) -> vec2f {
  let I = bodies[i].moment.xyz;
  let x = qrotate(qf, vec3f(1.0, 0.0, 0.0));
  let y = qrotate(qf, vec3f(0.0, 1.0, 0.0));
  let z = qrotate(qf, vec3f(0.0, 0.0, 1.0));
  return vec2f(dot(I, x * x), min(dot(I, y * y), dot(I, z * z)));
}

/** The limit rows' penalty floors (SwingTwist.penaltyFloors): the lighter dynamic end's moment over dt^2 L^2; x swing, y twist. */
fn stFloors(k: Joint, a: i32, b: i32) -> vec2f {
  var It = BIG;
  var Is = BIG;
  if (a >= 0 && bodies[a].size.w > 0.0) {
    let m = stMoments(a, k.restStart);
    It = m.x;
    Is = m.y;
  }
  if (bodies[b].size.w > 0.0) {
    let m = stMoments(b, qmul(qconj(k.rest), k.restStart));
    It = min(It, m.x);
    Is = min(Is, m.y);
  }
  let L = k.lamAng.w;
  let d = params.dt * params.dt * L * L;
  return vec2f(select(max(PENALTY_MIN, Is / d), PENALTY_MIN, Is >= BIG), select(max(PENALTY_MIN, It / d), PENALTY_MIN, It >= BIG));
}

fn warmStartSwingTwist(j: u32) {
  let k = joints[j];
  let a = info[j].y;
  let b = info[j].z;
  if ((a >= 0 && !bodyEnabled(u32(a))) || !bodyEnabled(u32(b))) { return; }
  // Broken or switched off: the limits stop with the rest
  if (k.penLin.w == 0.0 && k.penAng.w == 0.0) { return; }
  let floors = stFloors(k, a, b);
  // In contact this step (c0Lin.w bits 1 swing, 2 twist): it carried force, or is at or past its bound now
  let e0 = stEval(k, rotA(a), bodies[b].rot);
  var touch = select(0.0, 1.0, k.lamAng.x != 0.0 || e0.swingC >= 0.0);
  let theta0 = k.c0Ang.w + wrapAngle(e0.twist - k.c0Ang.w);
  let t0 = stTwistLimit(k, theta0, theta0, 0.0);
  if (k.lamAng.y != 0.0 || t0.y == 3.0 || (t0.y == 2.0 && t0.x >= 0.0) || (t0.y == 1.0 && t0.x <= 0.0)) { touch += 2.0; }
  // The ball-socket rows as warmStartJoints's
  joints[j].c0Lin = vec4f(jointLinC(k, a, b), touch);
  if ((a >= 0 && bodyCold(u32(a))) || bodyCold(u32(b))) {
    joints[j].lamLin = vec4f(vec3f(0.0), k.lamLin.w);
    joints[j].lamAng = vec4f(vec3f(0.0), k.lamAng.w);
    joints[j].penLin = vec4f(vec3f(min(PENALTY_MIN, k.penLin.w)), k.penLin.w);
    joints[j].penAng = vec4f(floors, 0.0, k.penAng.w);
    return;
  }
  let decay = params.alpha * params.gamma;
  joints[j].lamLin = vec4f(k.lamLin.xyz * decay, k.lamLin.w);
  joints[j].lamAng = vec4f(k.lamAng.xy * decay, 0.0, k.lamAng.w);
  joints[j].penLin = vec4f(min(clamp(k.penLin.xyz * params.gamma, vec3f(PENALTY_MIN), vec3f(PENALTY_MAX)), vec3f(k.penLin.w)), k.penLin.w);
  joints[j].penAng = vec4f(min(max(max(k.penAng.xy * params.gamma, vec2f(PENALTY_MIN)), floors), vec2f(PENALTY_MAX)), 0.0, k.penAng.w);
}

/**
 * The swing and twist rows on body i (sg: +1 on A), gradient -sg L g, each while it acts; clamped
 * to 0 it adds nothing unless it is in contact this step (c0Lin.w), when it adds its stiffness
 * with no force (SwingTwist.updatePrimal).
 */
fn addSwingTwistRows(acc: ptr<function, Acc>, k: Joint, a: i32, b: i32, sg: f32, alpha: f32) {
  let swingOn = k.c0Ang.x < HARD;
  let twistOn = k.rA.w > -HARD || k.rB.w < HARD;
  if (!swingOn && !twistOn) { return; }
  let L = k.lamAng.w;
  let e = stEval(k, rotA(a), bodies[b].rot);
  let e0 = stEval(k, rotA0(a), bodies[b].initialRot);
  if (swingOn) {
    let c = L * e.swingC - alpha * max(L * e0.swingC, 0.0);
    let f = k.penAng.x * c + k.lamAng.x;
    let touch = (u32(k.c0Lin.w) & 1u) != 0u;
    if (max(f, 0.0) == f || touch) { addRow(acc, vec3f(0.0), e.swingGrad * (-sg * L), k.penAng.x, max(f, 0.0)); }
    // An elliptical cone's geometric stiffness, lumped on the diagonal (SwingTwist.updatePrimal)
    if (f > 0.0 && e.curvature != 0.0) {
      let g = abs(e.phiGrad) * (f * L * abs(e.curvature) * length(e.phiGrad));
      (*acc).ang += mat3x3f(vec3f(g.x, 0.0, 0.0), vec3f(0.0, g.y, 0.0), vec3f(0.0, 0.0, g.z));
    }
  }
  if (twistOn) {
    let theta0 = k.c0Ang.w + wrapAngle(e0.twist - k.c0Ang.w);
    let lim = stTwistLimit(k, theta0 + wrapAngle(e.twist - e0.twist), theta0, alpha);
    let f = k.penAng.y * lim.x + k.lamAng.y;
    let touch = (u32(k.c0Lin.w) & 2u) != 0u;
    let fc = stClampTwist(lim.y, f);
    if (fc == f || touch) { addRow(acc, vec3f(0.0), e.twistGrad * (-sg * L), k.penAng.y, fc); }
  }
}

fn dualSwingTwist(j: u32) {
  let a = info[j].y;
  let b = info[j].z;
  if ((a >= 0 && !bodyEnabled(u32(a))) || !bodyEnabled(u32(b))) { return; }
  let k = joints[j];
  if (k.penLin.w == 0.0 && k.penAng.w == 0.0) { return; }
  let alpha = pc.alpha;
  var penLin = k.penLin;
  var penAng = k.penAng;
  var lamLin = k.lamLin;
  var lamAng = k.lamAng;
  var c0Ang = k.c0Ang;
  // Ball-socket rows, as dualJoint's
  if (dot(penLin.xyz, penLin.xyz) > 0.0) {
    let C = jointLinRows(k, a, b, alpha);
    if (penLin.w >= HARD) { lamLin = vec4f(penLin.xyz * C + lamLin.xyz, lamLin.w); }
    penLin = vec4f(min(penLin.xyz + abs(C) * params.betaLin, vec3f(min(penLin.w, PENALTY_MAX))), penLin.w);
  }
  // The limits: Eq. 11 clamped to their side, ramped only while they act
  let L = k.lamAng.w;
  let e = stEval(k, rotA(a), bodies[b].rot);
  let e0 = stEval(k, rotA0(a), bodies[b].initialRot);
  if (k.c0Ang.x < HARD) {
    let c = L * e.swingC - alpha * max(L * e0.swingC, 0.0);
    let lambda = max(penAng.x * c + lamAng.x, 0.0);
    lamAng.x = lambda;
    if (lambda != 0.0) { penAng.x = min(penAng.x + abs(c) * params.betaAng, PENALTY_MAX); }
  }
  let theta0 = k.c0Ang.w + wrapAngle(e0.twist - k.c0Ang.w);
  let theta = theta0 + wrapAngle(e.twist - e0.twist);
  if (k.rA.w > -HARD || k.rB.w < HARD) {
    let lim = stTwistLimit(k, theta, theta0, alpha);
    let lambda = stClampTwist(lim.y, penAng.y * lim.x + lamAng.y);
    lamAng.y = lambda;
    if (lambda != 0.0 || lim.y == 3.0) { penAng.y = min(penAng.y + abs(lim.x) * params.betaAng, PENALTY_MAX); }
  }
  c0Ang = vec4f(c0Ang.xy, e.swing, theta);
  // Fracture on the limits' force, with a negative threshold the linear too
  let frac = lamLin.w;
  let limit = abs(frac);
  let linear = frac < 0.0 && dot(lamLin.xyz, lamLin.xyz) > limit * limit;
  if (limit < BIG && (dot(lamAng.xyz, lamAng.xyz) > limit * limit || linear)) {
    penLin = vec4f(0.0);
    penAng = vec4f(0.0);
    lamLin = vec4f(0.0, 0.0, 0.0, frac);
    lamAng = vec4f(0.0, 0.0, 0.0, lamAng.w);
  }
  joints[j].penLin = penLin;
  joints[j].penAng = penAng;
  joints[j].lamLin = lamLin;
  joints[j].lamAng = lamAng;
  joints[j].c0Ang = c0Ang;
}
`;

function makeSolveWGSL(bodyAux: boolean, sensorProof = false, distance: DistanceCode = 'none', hinge = false, swingTwist = false): string {
  return /* wgsl */ `
${PRELUDE_3D}
${PRIMAL_LANES_WGSL}
${BODY_LIFECYCLE_WGSL}

// Per-dispatch constants, selected with a dynamic uniform offset
struct PassConstants {
  color: u32,   // colour solved by this primal dispatch
  alpha: f32,   // stabilization for this iteration
  pad0: u32,
  pad1: u32,
}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read_write> bodies: array<Body>;
@group(0) @binding(2) var<storage, read_write> joints: array<Joint>;
@group(0) @binding(3) var<storage, read> info: array<vec4i>;  // type, bodyA (-1 = world), bodyB
@group(0) @binding(4) var<storage, read_write> contacts: array<Contact>;
@group(0) @binding(8) var<storage, read> manifolds: array<Manifold>;
@group(0) @binding(5) var<storage, read> adj: array<u32>;
@group(0) @binding(6) var<storage, read> color: array<u32>;
@group(0) @binding(7) var<storage, read> counters: array<u32>;
${bodyAux ? '// Per-body gravity scale and damping rates, internal built-in integrator only.\n@group(0) @binding(9) var<storage, read> bodyAux: array<vec4f>;\n' : ''}@group(1) @binding(0) var<uniform> pc: PassConstants;

fn manifoldCount() -> u32 {
  return min(counters[C_MANIFOLDS], params.manifoldCapacity);
}

/** outer(u, v): row i, column j = u[i] v[j] (WGSL matrices are column-major). */
fn outer(u: vec3f, v: vec3f) -> mat3x3f {
  return mat3x3f(u * v.x, u * v.y, u * v.z);
}

/**
 * One body's Newton system [lin crossᵀ; cross ang]·dx = rhs. cross holds row = angular
 * index, column = linear index.
 */
struct Acc {
  lin: mat3x3f,
  ang: mat3x3f,
  cross: mat3x3f,
  rLin: vec3f,
  rAng: vec3f,
}

/** Fold one constraint row in: Jacobian (l, a) w.r.t. the body, stiffness k and force f. */
fn addRow(acc: ptr<function, Acc>, l: vec3f, a: vec3f, k: f32, f: f32) {
  (*acc).lin += outer(l, l) * k;
  (*acc).ang += outer(a, a) * k;
  (*acc).cross += outer(a, l) * k;
  (*acc).rLin += l * f;
  (*acc).rAng += a * f;
}

// --- Joints and springs -----------------------------------------------------------------------

${JOINT_ERRORS_WGSL}
${distance === 'none' ? '' : DISTANCE_MODULE_WGSL}${distance === 'rigid' ? RIGID_DISTANCE_WGSL : ''}${hinge ? HINGE_WGSL : swingTwist ? ANGLE_WGSL : ''}${swingTwist ? SWING_TWIST_WGSL : ''}fn addJoint(acc: ptr<function, Acc>, j: u32, alpha: f32, i: u32) {
  let t = info[j].x;
${distance === 'rigid' ? '  if (t == T_DISTANCE) {\n    addDistance(acc, j, alpha, i);\n    return;\n  }\n' : ''}  let a = info[j].y;
  let b = info[j].z;
  let k = joints[j];
  let isA = i32(i) == a;
  let sg = select(-1.0, 1.0, isA);

  if (t == T_SPRING) {
    let rAW = qrotate(bodies[a].rot, k.rA.xyz);
    let rBW = qrotate(bodies[b].rot, k.rB.xyz);
    let d = (rAW + bodies[a].pos.xyz) - (rBW + bodies[b].pos.xyz);
    let len = length(d);
    if (len <= 1.0e-6) { return; }
    let n = d / len;
    let stiffness = k.penLin.w;
    let r = select(rBW, rAW, isA);
    addRow(acc, n * sg, cross(r, n) * sg, stiffness, stiffness * (len - k.rA.w));
    return;
  }

  // Ball-socket rows
  if (dot(k.penLin.xyz, k.penLin.xyz) > 0.0) {
    let F = k.penLin.xyz * jointLinRows(k, a, b, alpha) + k.lamLin.xyz;
    // Jacobian: sg·I (linear) and skew(-rA) for A, skew(rB) for B (angular); rows below
    var r: vec3f;
    if (isA) { r = qrotate(bodies[a].rot, k.rA.xyz); }
    else { r = -qrotate(bodies[b].rot, k.rB.xyz); }
    // Row m of skew(-r): (-r) × e_m... written out: skew(v) rows (0,-vz,vy), (vz,0,-vx), (-vy,vx,0)
    let v = -r;
    addRow(acc, vec3f(sg, 0.0, 0.0), vec3f(0.0, -v.z, v.y), k.penLin.x, F.x);
    addRow(acc, vec3f(0.0, sg, 0.0), vec3f(v.z, 0.0, -v.x), k.penLin.y, F.y);
    addRow(acc, vec3f(0.0, 0.0, sg), vec3f(-v.y, v.x, 0.0), k.penLin.z, F.z);
    // Diagonally lumped geometric stiffness (Sec. 3.5): column norms of -(r·F) I + r Fᵀ
    let rf = dot(r, F);
    let g = vec3f(
      length(r * F.x - vec3f(rf, 0.0, 0.0)),
      length(r * F.y - vec3f(0.0, rf, 0.0)),
      length(r * F.z - vec3f(0.0, 0.0, rf)));
    (*acc).ang += mat3x3f(vec3f(g.x, 0.0, 0.0), vec3f(0.0, g.y, 0.0), vec3f(0.0, 0.0, g.z));
  }
${hinge ? '  if (t == T_HINGE) {\n    addHingeRows(acc, k, a, b, sg, alpha);\n    return;\n  }\n' : ''}${swingTwist ? '  if (t == T_SWING_TWIST) {\n    addSwingTwistRows(acc, k, a, b, sg, alpha);\n    return;\n  }\n' : ''}
  // Angle-lock rows: Jacobian sg·torqueArm·I on the angular part
  if (dot(k.penAng.xyz, k.penAng.xyz) > 0.0) {
    let F = k.penAng.xyz * jointAngRows(k, a, b, alpha) + k.lamAng.xyz;
    let s = sg * k.lamAng.w;
    addRow(acc, vec3f(0.0), vec3f(s, 0.0, 0.0), k.penAng.x, F.x);
    addRow(acc, vec3f(0.0), vec3f(0.0, s, 0.0), k.penAng.y, F.y);
    addRow(acc, vec3f(0.0), vec3f(0.0, 0.0, s), k.penAng.z, F.z);
  }
}

// --- Contacts ---------------------------------------------------------------------------------

${CONTACT_EVAL_WGSL}
// --- Warm start -------------------------------------------------------------------------------

@compute @workgroup_size(64)
fn warmStartJoints(@builtin(global_invocation_id) gid: vec3u) {
  let j = gid.x;
${distance === 'none' ? '' : '  if (j < params.jointCount && info[j].x == T_DISTANCE) {\n    warmStartDistance(j);\n    return;\n  }\n'}${hinge ? '  if (j < params.jointCount && info[j].x == T_HINGE) {\n    warmStartHinge(j);\n    return;\n  }\n' : ''}${swingTwist ? '  if (j < params.jointCount && info[j].x == T_SWING_TWIST) {\n    warmStartSwingTwist(j);\n    return;\n  }\n' : ''}  if (j >= params.jointCount || info[j].x != T_JOINT) { return; }
  let k = joints[j];
  let a = info[j].y;
  let b = info[j].z;
  if ((a >= 0 && !bodyEnabled(u32(a))) || !bodyEnabled(u32(b))) { return; }
  // Only the fields that change are stored back (not the anchors or the rests: a joint record is
  // 160 bytes, and a joint-heavy scene runs this over every one)
  joints[j].c0Lin = vec4f(jointLinC(k, a, b), 0.0);
  joints[j].c0Ang = vec4f(jointAngC(k, a, b), k.c0Ang.w);
  if ((a >= 0 && bodyCold(u32(a))) || bodyCold(u32(b))) {
    joints[j].lamLin = vec4f(vec3f(0.0), k.lamLin.w);
    joints[j].lamAng = vec4f(vec3f(0.0), k.lamAng.w);
    joints[j].penLin = vec4f(vec3f(min(PENALTY_MIN, k.penLin.w)), k.penLin.w);
    joints[j].penAng = vec4f(vec3f(min(PENALTY_MIN, k.penAng.w)), k.penAng.w);
    return;
  }
  let decay = params.alpha * params.gamma;
  joints[j].lamLin = vec4f(k.lamLin.xyz * decay, k.lamLin.w);
  joints[j].lamAng = vec4f(k.lamAng.xyz * decay, k.lamAng.w);
  // Penalties decay, stay within bounds, and never exceed the material stiffness
  joints[j].penLin = vec4f(min(clamp(k.penLin.xyz * params.gamma, vec3f(PENALTY_MIN), vec3f(PENALTY_MAX)), vec3f(k.penLin.w)), k.penLin.w);
  joints[j].penAng = vec4f(min(clamp(k.penAng.xyz * params.gamma, vec3f(PENALTY_MIN), vec3f(PENALTY_MAX)), vec3f(k.penAng.w)), k.penAng.w);
}

/**
 * The wind on a sail (a thin plate): pressure drag ½ρC_d A (n·u)|n·u| along its normal n, u
 * the wind relative to the plate, plus skin friction along the plate (6% of that
 * coefficient), which streams a flag out downwind. The wind gusts in time and across space,
 * sideways too (a few travelling sines), so a flag lying along it still catches it and
 * ripples. The pressure is linearised implicitly in the plate's normal speed (divided by
 * 1 + dt ∂a/∂v): a light plate in real air is stiff, and explicit drag would blow up.
 */
fn windAccel(i: u32, x: vec3f, rot: vec4f, v: vec3f) -> vec3f {
  let t = f32(params.step) * params.dt;
  let w = params.wind.xyz;
  let speed = length(w);
  // Gusts travel downwind: phases in the wind's frame (a downwind, c across)
  let d = select(vec3f(1.0, 0.0, 0.0), w / speed, speed > 1e-6);
  let side = vec3f(-d.y, d.x, 0.0);
  let a = dot(x, d);
  let c = dot(x, side);
  let along = 0.5 * sin(1.1 * t - 0.35 * a + 0.2 * c) + 0.3 * sin(2.9 * t - 0.8 * a + 0.6 * x.z)
    + 0.2 * sin(6.1 * t - 1.7 * a + 1.3 * x.z + 0.9 * c);
  let across = 0.6 * sin(1.7 * t - 0.6 * a + 0.4 * x.z) + 0.4 * sin(4.3 * t - 1.3 * a - 0.7 * x.z);
  let lift = sin(2.3 * t - 0.9 * a + 1.1 * c);
  let g = params.gust;
  let u = w * (1.0 + g * along) + (side * (0.25 * across) + vec3f(0.0, 0.0, 0.1 * lift)) * (g * speed) - v;
  let n = qrotate(rot, vec3f(0.0, 0.0, 1.0));
  let size = bodies[i].size;
  let k = params.wind.w * size.x * size.y / size.w; // ½ρC_d A / m
  let un = dot(u, n);
  let ut = u - n * un;
  return n * (k * un * abs(un) / (1.0 + 2.0 * params.dt * k * abs(un))) + ut * (0.06 * k * length(ut));
}

@compute @workgroup_size(64)
fn warmStartBodies(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x;
  if (i >= params.bodyCount || !bodyEnabled(i)) { return; }
${bodyAux ? '  let aux = bodyAux[i];\n' : ''}  // Field-wise loads and stores: only the poses change (whole-record copies moved 320 bytes)
  let pos = bodies[i].pos;
  let rot = bodies[i].rot;
  ${bodyAux ? 'var' : 'let'} vel = bodies[i].vel;
  ${bodyAux ? 'var' : 'let'} angVel = bodies[i].angVel.xyz;
  let dt = params.dt;
  let g = params.gravity${bodyAux ? ' * aux.x' : ''};
  let dynamic = bodies[i].size.w > 0.0;
${bodyAux ? DAMPING_WGSL : ''}
  // Inertial target (Eq. 2), with the wind's push on sails as a second external force
  var inertialPos = pos.xyz + vel.xyz * dt;
  if (dynamic) { inertialPos += params.up.xyz * (g * (dt * dt)); }
  if (dynamic && bodies[i].angVel.w == SHAPE_SAIL) { inertialPos += windAccel(i, pos.xyz, rot, vel.xyz) * (dt * dt); }
  bodies[i].inertialPos = vec4f(inertialPos, bodies[i].inertialPos.w);
  bodies[i].inertialRot = qadd(rot, angVel * dt);

  // Adaptive warm start (original VBD paper), along up; vel.w holds last step's velocity along up. With
  // FLAG_START_AT_REST a body slower than REST_SPEED starts from x- instead: at few
  // iterations a resting stack never corrects the extrapolated guess, which pumps tall walls
  // until they buckle (docs/FINDINGS.md, Stage 8m)
  var w = 0.0;
  if (abs(g) > 0.0) { w = clamp((dot(vel.xyz, params.up.xyz) - vel.w) / dt * sign(g) / abs(g), 0.0, 1.0); }
  let slow = length(vel.xyz) + length(angVel) * bodies[i].moment.w < REST_SPEED;
  let atRest = (params.flags & FLAG_START_AT_REST) != 0u && slow;

  // Collision has consumed the rewritten-slot flag.
  bodies[i].initialPos = vec4f(pos.xyz, 0.0);
  bodies[i].initialRot = rot;
  if (dynamic && !atRest) {
    bodies[i].pos = vec4f(pos.xyz + vel.xyz * dt + params.up.xyz * (g * (w * dt * dt)), pos.w);
    bodies[i].rot = qadd(rot, angVel * dt);
  }
  // A fixed body with a velocity is kinematic: it moves by it over the step, from where it
  // started (initialPos), so what it touches sees it slide and is pushed and carried along
  if (!dynamic && (any(vel.xyz != vec3f(0.0)) || any(angVel != vec3f(0.0)))) {
    bodies[i].pos = vec4f(pos.xyz + vel.xyz * dt, pos.w);
    bodies[i].rot = qadd(rot, angVel * dt);
  }
}

// --- Primal: one colour -----------------------------------------------------------------------

/** A partial system per body slot handed between lanes (primal). */
var<workgroup> partials: array<Acc, 32>;

/**
 * One colour's bodies, lanesFor(colour size) threads per body: each lane accumulates every
 * lanes-th adjacency entry, the partial systems are summed in workgroup memory (halving the
 * lanes each round), and lane 0 solves. Bodies of one colour share no constraint, so writing
 * poses in place never races with a neighbour's read for a proper colouring. A clashing
 * colour keeps the same buckets and lanes but runs its workgroup chunks in a defined order.
 */
var<workgroup> serialColor: u32;
@compute @workgroup_size(64)
fn primal(@builtin(local_invocation_id) lid: vec3u, @builtin(workgroup_id) wid: vec3u) {
  if (lid.x == 0u) { serialColor = select(0u, 1u, clashingColor(pc.color)); }
  let serial = workgroupUniformLoad(&serialColor);
  if (serial != 0u) { primalChunks(pc.color, lid.x); }
  else { primalColor(pc.color, lid.x, wid.x, 0u); }
}

fn clashingColor(c: u32) -> bool {
  return (counters[C_CLASHING_COLORS + (c >> 5u)] & (1u << (c & 31u))) != 0u;
}

var<workgroup> serialThreads: u32;
fn primalChunks(c: u32, local: u32) {
  if (local == 0u) {
    let count = color[params.colorStartOffset + c + 1u] - color[params.colorStartOffset + c];
    serialThreads = count * lanesFor(count);
  }
  let threads = workgroupUniformLoad(&serialThreads);
  for (var chunk = 0u; chunk < groupsFor(threads); chunk++) {
    primalColor(c, local, chunk, 1u);
    // Every pose write in this chunk is visible before the next chunk reads neighbours.
    storageBarrier();
  }
}

// All work stays in one workgroup, including buckets larger than one chunk. Colours
// remain ordered; independent bodies within a colour can be solved chunk by chunk.
var<workgroup> sparseThreads: u32;
@compute @workgroup_size(64)
fn primalSparse(@builtin(local_invocation_id) lid: vec3u) {
  for (var c = SPARSE_COLOR_START; c < params.colorCap; c++) {
    if (lid.x == 0u) {
      let count = color[params.colorStartOffset + c + 1u] - color[params.colorStartOffset + c];
      sparseThreads = count * lanesFor(count);
    }
    let threads = workgroupUniformLoad(&sparseThreads);
    if (lid.x == 0u) { serialColor = select(0u, 1u, clashingColor(c)); }
    let serial = workgroupUniformLoad(&serialColor);
    for (var chunk = 0u; chunk < groupsFor(threads); chunk++) {
      primalColor(c, lid.x, chunk, serial);
      if (serial != 0u) { storageBarrier(); }
    }
    storageBarrier();
  }
}

fn primalColor(c: u32, local: u32, group: u32, serial: u32) {
  let start = color[params.colorStartOffset + c];
  let count = color[params.colorStartOffset + c + 1u] - start;
  let lanes = lanesFor(count);
  let slot = local / lanes;
  let lane = local % lanes;
  let k = group * (64u / lanes) + slot;
  var live = k < count;
  var i = 0u;
  var acc: Acc;
  if (live) {
    i = color[params.colorBodiesOffset + start + k];
    live = bodyEnabled(i);
    if (live) { acc = accumulate(i, lane, lanes); }
  }
  // Lanes s..2s-1 hand their sums to lanes 0..s-1 (constant bounds keep the barriers uniform)
  for (var s = 4u; s > 0u; s >>= 1u) {
    let merging = s < lanes;
    if (merging && lane >= s && lane < 2u * s) { partials[slot * s + lane - s] = acc; }
    workgroupBarrier();
    if (merging && lane < s) {
      let other = partials[slot * s + lane];
      acc.lin += other.lin;
      acc.ang += other.ang;
      acc.cross += other.cross;
      acc.rLin += other.rLin;
      acc.rAng += other.rAng;
    }
    workgroupBarrier();
  }
  // Workgroup-memory reduction barriers do not order the storage reads against pose writes.
  if (serial != 0u) { storageBarrier(); }
  if (live && lane == 0u) { finishBody(i, acc); }
}

/**
 * Body i's Newton system from adjacency entries lane, lane + lanes, ... (lane 0 also adds the
 * inertia terms); lanes > 1 split a body's constraints across threads.
 */
fn accumulate(i: u32, lane: u32, lanes: u32) -> Acc {
  let pos = bodies[i].pos;
  let rot = bodies[i].rot;
  let dt2 = params.dt * params.dt;
  let m = bodies[i].size.w / dt2;
  let I = bodies[i].moment.xyz / dt2;
  var acc: Acc;
  if (lane == 0u) {
    acc.lin = mat3x3f(vec3f(m, 0.0, 0.0), vec3f(0.0, m, 0.0), vec3f(0.0, 0.0, m));
    acc.ang = mat3x3f(vec3f(I.x, 0.0, 0.0), vec3f(0.0, I.y, 0.0), vec3f(0.0, 0.0, I.z));
    acc.rLin = m * (pos.xyz - bodies[i].inertialPos.xyz);
    acc.rAng = I * qsub(rot, bodies[i].inertialRot);
  }

  // One flat loop over joints and contact points: each iteration handles one point, loading
  // its pair when the previous pair runs out. Only what the point needs stays live across
  // iterations (partner and own rotation/displacement, the normal): live registers limit
  // how many threads hide memory latency, and mixed piles run in small, latency-bound
  // per-colour dispatches.
  var e = adj[i] + lane;
  let end = adj[i + 1u];
  var c = 0u;
  var cEnd = 0u;
  var A: PairBody;
  var B: PairBody;
  var normal = vec3f(0.0);
  var friction = 0.0;
  var isA = false;
  loop {
    if (c == cEnd) {
      if (e >= end) { break; }
      let id = adj[params.adjListOffset + e];
      e += lanes;
      if (id < params.jointCount) {
        addJoint(&acc, id, pc.alpha, i);
        continue;
      }
${sensorProof ? '      if (id - params.jointCount >= manifoldCount()) { continue; }\n' : ''}      let mf = manifolds[id - params.jointCount];
${sensorProof ? `      let count = pairCount(mf);
      if (count == 0u || mf.ids.z >= params.contactCapacity || count > params.contactCapacity - mf.ids.z) { continue; }
      if ((contacts[mf.ids.z].key & 0x04000000u) != 0u) { continue; }
` : ''}      isA = i == mf.ids.x;
      A = pairBody(mf.ids.x);
      B = pairBody(mf.ids.y);
      normal = mf.geo.xyz;
      friction = mf.geo.w;
      c = mf.ids.z;
      cEnd = mf.ids.z + pairCount(mf);
      if (c == cEnd) { continue; }
    }
    let k = contacts[c];
    c++;
    let basis = ${contactBasis('normal')};
    let ev = evalContact(k, basis, friction, A, B, pc.alpha);
    // This body's rows: linear ±l, angular r × (±l)
    let sg = select(-1.0, 1.0, isA);
    let r = select(ev.rBW, ev.rAW, isA);
    let l0 = basis[0] * sg;
    let l1 = basis[1] * sg;
    let l2 = basis[2] * sg;
    addRow(&acc, l0, cross(r, l0), k.pen.x, ev.F.x);
    addRow(&acc, l1, cross(r, l1), k.pen.y, ev.F.y);
    addRow(&acc, l2, cross(r, l2), k.pen.z, ev.F.z);
  }
  return acc;
}

/** Solve body i's 6x6 system and apply the update (Eq. 4). */
fn finishBody(i: u32, acc: Acc) {
  let pos = bodies[i].pos;
  let rot = bodies[i].rot;
  // LDLᵀ solve of the 6x6 SPD system (maths.h solve), lower triangle only. Each pivot is floored
  // at 1e-5 of its diagonal: in f32 a direction held only by a light body's inertia, under
  // contacts near PENALTY_MAX (a sliver on its edge under a slab), cancels to noise and can come
  // out negative, and the step then climbs until the body is Inf, then NaN. The floor stiffens
  // just that direction, and only when it is that ill-conditioned (pivot.gpu.test.ts).
  let A11 = acc.lin[0][0];
  let A21 = acc.lin[0][1]; let A22 = acc.lin[1][1];
  let A31 = acc.lin[0][2]; let A32 = acc.lin[1][2]; let A33 = acc.lin[2][2];
  let A41 = acc.cross[0][0]; let A42 = acc.cross[1][0]; let A43 = acc.cross[2][0]; let A44 = acc.ang[0][0];
  let A51 = acc.cross[0][1]; let A52 = acc.cross[1][1]; let A53 = acc.cross[2][1]; let A54 = acc.ang[0][1]; let A55 = acc.ang[1][1];
  let A61 = acc.cross[0][2]; let A62 = acc.cross[1][2]; let A63 = acc.cross[2][2]; let A64 = acc.ang[0][2]; let A65 = acc.ang[1][2]; let A66 = acc.ang[2][2];

  let D1 = A11;
  let L21 = A21 / D1;
  let L31 = A31 / D1;
  let L41 = A41 / D1;
  let L51 = A51 / D1;
  let L61 = A61 / D1;
  let D2 = max(A22 - L21 * L21 * D1, A22 * PIVOT_FLOOR);
  let L32 = (A32 - L21 * L31 * D1) / D2;
  let L42 = (A42 - L21 * L41 * D1) / D2;
  let L52 = (A52 - L21 * L51 * D1) / D2;
  let L62 = (A62 - L21 * L61 * D1) / D2;
  let D3 = max(A33 - (L31 * L31 * D1 + L32 * L32 * D2), A33 * PIVOT_FLOOR);
  let L43 = (A43 - L31 * L41 * D1 - L32 * L42 * D2) / D3;
  let L53 = (A53 - L31 * L51 * D1 - L32 * L52 * D2) / D3;
  let L63 = (A63 - L31 * L61 * D1 - L32 * L62 * D2) / D3;
  let D4 = max(A44 - (L41 * L41 * D1 + L42 * L42 * D2 + L43 * L43 * D3), A44 * PIVOT_FLOOR);
  let L54 = (A54 - L41 * L51 * D1 - L42 * L52 * D2 - L43 * L53 * D3) / D4;
  let L64 = (A64 - L41 * L61 * D1 - L42 * L62 * D2 - L43 * L63 * D3) / D4;
  let D5 = max(A55 - (L51 * L51 * D1 + L52 * L52 * D2 + L53 * L53 * D3 + L54 * L54 * D4), A55 * PIVOT_FLOOR);
  let L65 = (A65 - L51 * L61 * D1 - L52 * L62 * D2 - L53 * L63 * D3 - L54 * L64 * D4) / D5;
  let D6 = max(A66 - (L61 * L61 * D1 + L62 * L62 * D2 + L63 * L63 * D3 + L64 * L64 * D4 + L65 * L65 * D5), A66 * PIVOT_FLOOR);

  let y1 = acc.rLin.x;
  let y2 = acc.rLin.y - L21 * y1;
  let y3 = acc.rLin.z - L31 * y1 - L32 * y2;
  let y4 = acc.rAng.x - L41 * y1 - L42 * y2 - L43 * y3;
  let y5 = acc.rAng.y - L51 * y1 - L52 * y2 - L53 * y3 - L54 * y4;
  let y6 = acc.rAng.z - L61 * y1 - L62 * y2 - L63 * y3 - L64 * y4 - L65 * y5;

  let w3 = y6 / D6;
  let w2 = y5 / D5 - L65 * w3;
  let w1 = y4 / D4 - L54 * w2 - L64 * w3;
  let v3 = y3 / D3 - L43 * w1 - L53 * w2 - L63 * w3;
  let v2 = y2 / D2 - L32 * v3 - L42 * w1 - L52 * w2 - L62 * w3;
  let v1 = y1 / D1 - L21 * v2 - L31 * v3 - L41 * w1 - L51 * w2 - L61 * w3;

  // dx = -A⁻¹ rhs (Eq. 4)
  bodies[i].pos = vec4f(pos.xyz - vec3f(v1, v2, v3), pos.w);
  bodies[i].rot = qadd(rot, -vec3f(w1, w2, w3));
}

// --- Dual -------------------------------------------------------------------------------------

fn dualJoint(j: u32) {
  let t = info[j].x;
${distance === 'none' ? '' : '  if (t == T_DISTANCE) {\n    dualDistance(j);\n    return;\n  }\n'}${hinge ? '  if (t == T_HINGE) {\n    dualHinge(j);\n    return;\n  }\n' : ''}${swingTwist ? '  if (t == T_SWING_TWIST) {\n    dualSwingTwist(j);\n    return;\n  }\n' : ''}  if (t != T_JOINT) { return; }
  let a = info[j].y;
  let b = info[j].z;
  if ((a >= 0 && !bodyEnabled(u32(a))) || !bodyEnabled(u32(b))) { return; }
  let k = joints[j];
  let alpha = pc.alpha;
  var penLin = k.penLin;
  var penAng = k.penAng;
  var lamLin = k.lamLin;
  var lamAng = k.lamAng;
  if (dot(penLin.xyz, penLin.xyz) > 0.0) {
    let C = jointLinRows(k, a, b, alpha);
    if (penLin.w >= HARD) { lamLin = vec4f(penLin.xyz * C + lamLin.xyz, lamLin.w); }
    penLin = vec4f(min(penLin.xyz + abs(C) * params.betaLin, vec3f(min(penLin.w, PENALTY_MAX))), penLin.w);
  }
  let frac = lamLin.w;
  let limit = abs(frac);
  var yielded = false;
  if (dot(penAng.xyz, penAng.xyz) > 0.0) {
    let C = jointAngRows(k, a, b, alpha);
    if (penAng.w >= HARD) {
      lamAng = vec4f(penAng.xyz * C + lamAng.xyz, lamAng.w);
      // Yield (a plastic joint, see layout.ts J_YIELD): the force asked of a rigid angle lock
      // is past yield but short of fracture, so the bend becomes the new rest (the error and
      // the step's reference error with it: else stabilization, Eq. 18, would pull 99% of the
      // bend back) and the force carried is cut back to yield. Perfectly plastic: the joint
      // holds the bend with nothing more than yield, and lets the rest go on bending.
      let yieldForce = k.c0Ang.w;
      if (yieldForce < BIG) {
        let force = length(lamAng.xyz);
        if (force > yieldForce && !(limit < BIG && force > limit)) {
          lamAng = vec4f(lamAng.xyz * (yieldForce / force), lamAng.w);
          yielded = true;
        }
      }
    }
    // A yielding row is at its bound, as a clamped force: its penalty is not ramped
    if (!yielded) {
      penAng = vec4f(min(penAng.xyz + abs(C) * params.betaAng, vec3f(min(penAng.w, PENALTY_MAX))), penAng.w);
    }
  }
  // A joint that gave moves its rest to where the bodies are. If it has then bent past its limit
  // (layout.ts J_BREAK_BEND: the turn from the rest it started with to this one) it breaks, which
  // is how a sustained overload tears a plastic joint: yield cuts its force back before the
  // fracture test below sees more than a sudden jump
  var rest = k.rest;
  var bentOff = false;
  if (yielded) {
    rest = normalize(qmul(qconj(rotA(a)), bodies[b].rot));
    if (k.rB.w < BIG) {
      let d = qmul(qconj(k.restStart), rest);
      bentOff = 2.0 * atan2(length(d.xyz), abs(d.w)) > k.rB.w;
    }
  }
  // Fracture: the joint stops acting for good (the CPU deletes it). A negative threshold (not in
  // the paper: GpuSolver3D.appendJoints) breaks on the linear force too, at the same limit
  let linear = frac < 0.0 && dot(lamLin.xyz, lamLin.xyz) > limit * limit;
  if ((limit < BIG && (dot(lamAng.xyz, lamAng.xyz) > limit * limit || linear)) || bentOff) {
    penLin = vec4f(0.0);
    penAng = vec4f(0.0);
    lamLin = vec4f(0.0, 0.0, 0.0, frac);
    lamAng = vec4f(0.0, 0.0, 0.0, lamAng.w);
  }
  joints[j].penLin = penLin;
  joints[j].penAng = penAng;
  joints[j].lamLin = lamLin;
  joints[j].lamAng = lamAng;
  if (yielded) {
    joints[j].rest = rest;
    joints[j].c0Ang = vec4f(0.0, 0.0, 0.0, k.c0Ang.w);
  }
}

fn dualManifold(m: u32) {
  let mf = manifolds[m];
${sensorProof ? `  let count = pairCount(mf);
  if (count == 0u || mf.ids.z >= params.contactCapacity || count > params.contactCapacity - mf.ids.z) { return; }
  if ((contacts[mf.ids.z].key & 0x04000000u) != 0u) { return; }
` : ''}  let A = pairBody(mf.ids.x);
  let B = pairBody(mf.ids.y);
  let basis = ${contactBasis('mf.geo.xyz')};
  let end = mf.ids.z + pairCount(mf);
  for (var c = mf.ids.z; c < end; c++) {
    let k = contacts[c];
    let e = evalContact(k, basis, mf.geo.w, A, B, pc.alpha);
    // Write back only what changes (lambda, penalty, stick): the dual is bandwidth-bound
    contacts[c].lam = e.F;
    // Ramp the penalty where the force is within its bounds (Eq. 16)
    var pen = k.pen;
    if (e.F.x < 0.0) { pen.x = min(pen.x + params.betaLin * abs(e.C.x), PENALTY_MAX); }
    if (e.frictionScale <= e.bounds) {
      pen.y = min(pen.y + params.betaLin * abs(e.C.y), PENALTY_MAX);
      pen.z = min(pen.z + params.betaLin * abs(e.C.z), PENALTY_MAX);
      let stick = length(e.C.yz) < STICK_THRESH;
      contacts[c].key = (k.key & ~STICK_BIT) | select(0u, STICK_BIT, stick);
    }
    contacts[c].pen = pen;
  }
}

/** Dual update of every constraint: joints first, then contact pairs (one dispatch). */
@compute @workgroup_size(64)
fn dual(@builtin(global_invocation_id) gid: vec3u) {
  let id = gid.x;
  if (id < params.jointCount) { dualJoint(id); }
  else if (id - params.jointCount < manifoldCount()) { dualManifold(id - params.jointCount); }
}

@compute @workgroup_size(64)
fn updateVelocities(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x;
  if (i >= params.bodyCount || !bodyEnabled(i)) { return; }
  // This step's starting velocity along up, for the next step's adaptive warm start
  let prevUp = dot(bodies[i].vel.xyz, params.up.xyz);
  if (bodies[i].size.w > 0.0) {
    bodies[i].vel = vec4f((bodies[i].pos.xyz - bodies[i].initialPos.xyz) / params.dt, prevUp);
    bodies[i].angVel = vec4f(qsub(bodies[i].rot, bodies[i].initialRot) / params.dt, bodies[i].angVel.w);
  } else {
    bodies[i].vel.w = prevUp;
  }
}
`;
}

/** Advanced custom-solve source: retain the established body/filter binding contract. */
export const solveWGSL = makeSolveWGSL(false);
/** @internal Built-in integrator variant; only warmStartBodies uses the aux binding. */
export const solveBodyAuxWGSL = makeSolveWGSL(true);

/** @internal Experimental standard-contact proof only. */
export const sensorProofSolveWGSL = makeSolveWGSL(true, true);

// Private native activation uses the same nonresponse guards as the bounded proof.
export const nativeSensorSolveWGSL = makeSolveWGSL(true, true);

/**
 * @internal The built-in solve module (with the sensor-proof guards when `sensorProof`) holding a
 * solver's distance-element code; with 'none', the module every rigid-only solver compiles.
 */
export const solveWGSLWithDistance = (distance: DistanceCode, sensorProof = false): string => makeSolveWGSL(true, sensorProof, distance);

/**
 * @internal The built-in solve module holding a solver's distance-element code and, with `hinge`,
 * the hinge rows (T_HINGE): what GpuSolver3D compiles once it holds a hinge; with `swingTwist`
 * (STE-3697), the swing-twist limit rows (T_SWING_TWIST), once it holds a limited ball joint.
 * Without either, the text of solveWGSLWithDistance (and with distance 'none', of the default
 * built-in module); with `hinge` alone, the hinge module as it was before swing-twist limits.
 */
export const solveWGSLFor = (distance: DistanceCode, hinge: boolean, sensorProof = false, swingTwist = false): string => makeSolveWGSL(true, sensorProof, distance, hinge, swingTwist);

/**
 * @internal Direct primal tail (STE-3332: solvers with both directPrimal and sleep, in the direct dual's
 * module). The rigid primal's colours from pc.color up to the cap, one after another in one workgroup
 * (as primalSparse runs its colours): the host dispatches the colours the last readback saw used one
 * by one, and this one dispatch for the spare colours above them, which are empty unless something
 * woke or joined since. A body in one is solved here exactly as its own dispatch would (a colour's
 * bodies are independent; a clashing colour runs in one workgroup either way), so a stale count costs
 * time, never a body.
 */
export const DIRECT_TAIL_WGSL = /* wgsl */ `
var<workgroup> tailThreads: u32;
@compute @workgroup_size(64)
fn primalTail(@builtin(local_invocation_id) lid: vec3u) {
  for (var c = pc.color; c < params.colorCap; c++) {
    if (lid.x == 0u) {
      serialColor = select(0u, 1u, clashingColor(c));
      let count = color[params.colorStartOffset + c + 1u] - color[params.colorStartOffset + c];
      tailThreads = count * lanesFor(count);
    }
    let serial = workgroupUniformLoad(&serialColor);
    let threads = workgroupUniformLoad(&tailThreads);
    if (serial != 0u) {
      primalChunks(c, lid.x);
    } else {
      for (var chunk = 0u; chunk < groupsFor(threads); chunk++) { primalColor(c, lid.x, chunk, 0u); }
    }
    storageBarrier();
  }
}
`;

/**
 * @internal Direct dual (STE-3332, docs/SLEEPING_AND_DISPATCH_DESIGN.md §7: solvers with both directPrimal and
 * sleep, appended to a module of its own so no other module's text changes). `dualDirect` updates every
 * constraint `dual` would, whatever number of workgroups the host launches: thread t takes constraints
 * t, t + T, ... (T the threads launched), so a count from a stale readback costs time, never a
 * constraint. Each constraint's update reads and writes only its own record, so which thread runs it
 * does not change a bit of the result.
 */
export const DIRECT_DUAL_WGSL = /* wgsl */ `
@compute @workgroup_size(64)
fn dualDirect(@builtin(global_invocation_id) gid: vec3u, @builtin(num_workgroups) launched: vec3u) {
  let total = params.jointCount + manifoldCount();
  for (var id = gid.x; id < total; id += launched.x * 64u) {
    if (id < params.jointCount) { dualJoint(id); }
    else { dualManifold(id - params.jointCount); }
  }
}
`;

/**
 * @internal Opt-in direct primal (GpuSolverOptions.directPrimal, STE-3690 D1,
 * docs/SLEEPING_AND_DISPATCH_DESIGN.md §3 B and §7), appended to the solve module only when the
 * option is on: a default solver never compiles it. `primalDirect` solves colour pc.color as
 * `primal` does, whatever number of workgroups the host launches: each workgroup takes chunks
 * wid, wid + W, ... of the chunks the indirect arguments would have launched (one each when W is
 * that count), so a workgroup past them does nothing, and a clashing colour (pending bodies, which
 * `primal` solves serially in the one workgroup its arguments launch) runs only in workgroup 0.
 * The work done is the indirect dispatch's; bodies of a proper colour are independent, so which
 * workgroup solves a chunk does not change a bit of the result.
 */
export const DIRECT_PRIMAL_WGSL = /* wgsl */ `
var<workgroup> directThreads: u32;
@compute @workgroup_size(64)
fn primalDirect(@builtin(local_invocation_id) lid: vec3u, @builtin(workgroup_id) wid: vec3u, @builtin(num_workgroups) launched: vec3u) {
  if (lid.x == 0u) {
    serialColor = select(0u, 1u, clashingColor(pc.color));
    let count = color[params.colorStartOffset + pc.color + 1u] - color[params.colorStartOffset + pc.color];
    directThreads = count * lanesFor(count);
  }
  let serial = workgroupUniformLoad(&serialColor);
  let threads = workgroupUniformLoad(&directThreads);
  if (serial != 0u) {
    if (wid.x == 0u) { primalChunks(pc.color, lid.x); }
    return;
  }
  for (var chunk = wid.x; chunk < groupsFor(threads); chunk += launched.x) {
    primalColor(pc.color, lid.x, chunk, 0u);
  }
}
`;
