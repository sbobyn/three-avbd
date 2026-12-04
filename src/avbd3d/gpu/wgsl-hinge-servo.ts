// Opt-in position motor (servo) on hinges (STE-3338, 2026-12-04; the CPU reference is ../ref/hinge.ts
// Hinge `motorPosition`): a variant of the hinge solve module, made by rewriting the lines below in
// its text, as ./wgsl-joint-tuning.ts and ./wgsl-strain-limit.ts do. A solver whose hinges have no
// position motor compiles the module it did, byte for byte (GpuSolver3D.enableHingeServo compiles
// this on the first one). Each rewrite names the exact text it replaces and fails loudly if a later
// edit of ./wgsl-solve.ts moved it.
//
// The motor's four words of the hinge record (layout.ts T_HINGE) hold it:
// - J_HINGE_MOTOR_MAX_TORQUE (c0Ang.z) below 0: a position motor, its cap the magnitude (above 0: the
//   velocity motor, as before; 0: none);
// - J_HINGE_MOTOR_SPEED (c0Ang.y): the target angle (rad, unwrapped, as J_HINGE_ANGLE);
// - J_HINGE_MOTOR_PENALTY (c0Ang.x) at least 0: a hard servo, its ramped penalty, with its multiplier in
//   J_HINGE_MOTOR_LAMBDA (c0Lin.w), as the velocity motor's; below 0: a soft (PD) servo, -k/L² in it
//   and d/L² in c0Lin.w (k N·m/rad, d N·m·s/rad, L the torque arm), kept as they are by the warm
//   start (a soft row has no multiplier and no ramp).
// The row is C = L·(θ - target), its force clamped to ± cap / L: hard, k·C + λ (no stabilization),
// its penalty floored at servoFloor (hingeFloor's moments taken about the hinge line); soft,
// (k/L²)·C + (d/(L²·dt))·L·Δθ with stiffness (k + d/dt)/L².

function rewrite(code: string, from: string, to: string, what: string): string {
  const parts = code.split(from);
  if (parts.length !== 2) throw new Error(`hinge servo: the module holds ${what} ${parts.length - 1} times, not once; update ./wgsl-hinge-servo.ts`);
  return parts.join(to);
}

const SERVO_FLOOR_WGSL = /* wgsl */ `/**
 * A hard position motor's penalty floor (Hinge.servoFloor): hingeFloor's, each end's moment taken
 * about the hinge line (+ m |r⊥|², r the anchor) as the servo turns it about the hinge.
 */
fn servoFloor(k: Joint, a: i32, b: i32) -> f32 {
  var I = BIG;
  if (a >= 0 && bodies[a].size.w > 0.0) {
    let x = k.restStart.xyz;
    let r = k.rA.xyz;
    I = dot(bodies[a].moment.xyz, x * x) + bodies[a].size.w * (dot(r, r) - dot(r, x) * dot(r, x));
  }
  if (bodies[b].size.w > 0.0) {
    let x = hingeAxisB(k);
    let r = k.rB.xyz;
    I = min(I, dot(bodies[b].moment.xyz, x * x) + bodies[b].size.w * (dot(r, r) - dot(r, x) * dot(r, x)));
  }
  if (I >= BIG) { return PENALTY_MIN; }
  let L = k.lamAng.w;
  return max(PENALTY_MIN, I / (params.dt * params.dt * L * L));
}

`;

const SERVO_ROW_WGSL = /* wgsl */ `/**
 * The position motor row at the hinge angles (x: θ, y: Δθ): x its force before the cap, y its
 * stiffness (./wgsl-hinge-servo.ts). Hard (c0Ang.x >= 0): its penalty and multiplier; soft: the PD.
 */
fn servoRow(k: Joint, ang: vec3f, L: f32) -> vec2f {
  let c = L * (ang.x - k.c0Ang.y);
  if (k.c0Ang.x >= 0.0) { return vec2f(k.c0Ang.x * c + k.c0Lin.w, k.c0Ang.x); }
  let kr = -k.c0Ang.x;
  let dr = k.c0Lin.w / params.dt;
  return vec2f(kr * c + dr * L * ang.y, kr + dr);
}

`;

/** The solve module `code` (with the hinge rows, ./wgsl-solve.ts) with position motors. */
export function servoSolveWGSL(code: string): string {
  let s = code;
  // warmStartHinge: a hard servo's floor is servoFloor
  s = rewrite(s, 'fn warmStartHinge(', `${SERVO_FLOOR_WGSL}fn warmStartHinge(`, 'warmStartHinge');
  s = rewrite(s, '  let floor = hingeFloor(k, a, b);\n', `  let floor = hingeFloor(k, a, b);
  let motorFloor = select(floor, servoFloor(k, a, b), k.c0Ang.z < 0.0);
`, "warmStartHinge's floor");
  // warmStartHinge, a cold end: a soft servo keeps its gains
  s = rewrite(s, `    joints[j].c0Lin = vec4f(jointLinC(k, a, b), 0.0);
    joints[j].c0Ang = vec4f(floor, k.c0Ang.yzw);`, `    let soft = k.c0Ang.x < 0.0;
    joints[j].c0Lin = vec4f(jointLinC(k, a, b), select(0.0, k.c0Lin.w, soft));
    joints[j].c0Ang = vec4f(select(motorFloor, k.c0Ang.x, soft), k.c0Ang.yzw);`, "warmStartHinge's cold motor words");
  // warmStartHinge: likewise (the multiplier's decay and the penalty's floor are a hard row's)
  s = rewrite(s, `  joints[j].c0Lin = vec4f(jointLinC(k, a, b), k.c0Lin.w * decay);
  joints[j].c0Ang = vec4f(min(max(max(k.c0Ang.x * params.gamma, PENALTY_MIN), floor), PENALTY_MAX), k.c0Ang.yzw);`, `  let soft = k.c0Ang.x < 0.0;
  joints[j].c0Lin = vec4f(jointLinC(k, a, b), select(k.c0Lin.w * decay, k.c0Lin.w, soft));
  joints[j].c0Ang = vec4f(select(min(max(max(k.c0Ang.x * params.gamma, PENALTY_MIN), motorFloor), PENALTY_MAX), k.c0Ang.x, soft), k.c0Ang.yzw);`, "warmStartHinge's motor words");
  // addHingeRows: the motor row is the servo's when the cap word is negative
  s = rewrite(s, 'fn addHingeRows(', `${SERVO_ROW_WGSL}fn addHingeRows(`, 'addHingeRows');
  s = rewrite(s, '  let motor = k.c0Ang.z > 0.0;', '  let motor = k.c0Ang.z != 0.0;', "addHingeRows' motor test");
  s = rewrite(s, `  if (motor) {
    let cap = k.c0Ang.z / L;
    let fRaw = k.c0Ang.x * (L * (ang.y - k.c0Ang.y * params.dt)) + k.c0Lin.w;
    let f = clamp(fRaw, -cap, cap);
    addRow(acc, vec3f(0.0), ja, select(0.0, k.c0Ang.x, f == fRaw), f);
  }`, `  if (motor) {
    let cap = abs(k.c0Ang.z) / L;
    var fRaw = k.c0Ang.x * (L * (ang.y - k.c0Ang.y * params.dt)) + k.c0Lin.w;
    var kRow = k.c0Ang.x;
    if (k.c0Ang.z < 0.0) {
      let servo = servoRow(k, ang, L);
      fRaw = servo.x;
      kRow = servo.y;
    }
    let f = clamp(fRaw, -cap, cap);
    addRow(acc, vec3f(0.0), ja, select(0.0, kRow, f == fRaw), f);
  }`, "addHingeRows' motor row");
  // dualHinge: the hard servo's multiplier and ramp (the velocity motor's block is untouched)
  s = rewrite(s, '  c0Ang.w = ang.x;\n', `  if (c0Ang.z < 0.0 && c0Ang.x >= 0.0) {
    let L = k.lamAng.w;
    let cap = -c0Ang.z / L;
    let c = L * (ang.x - c0Ang.y);
    let lambda = clamp(c0Ang.x * c + c0Lin.w, -cap, cap);
    c0Lin.w = lambda;
    if (lambda > -cap && lambda < cap) { c0Ang.x = min(c0Ang.x + abs(c) * params.betaAng, PENALTY_MAX); }
  }
  c0Ang.w = ang.x;
`, "dualHinge's angle write");
  return s;
}

/** A position motor's four record words (c0Lin.w, c0Ang.x, c0Ang.y, c0Ang.z) from its settings and the hinge's torque arm L. */
export function servoWords(target: number, maxTorque: number, stiffness: number, damping: number, L: number): { lambda: number; penalty: number; target: number; cap: number } {
  const soft = stiffness !== Infinity;
  return { lambda: soft ? damping / (L * L) : 0, penalty: soft ? -stiffness / (L * L) : 0, target, cap: -maxTorque };
}
