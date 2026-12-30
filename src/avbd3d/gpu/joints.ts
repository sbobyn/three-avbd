// Reading a joint back: what GpuSolver3D.readJoints returns is the raw joint buffer, JOINT_FLOATS
// per slot (layout.ts says what each field holds). This decodes one slot's record into what
// users ask of it: how hard the joint is working, whether it has broken, how it has bent.

import { qangle } from '../ref/math.ts';
import { AT_LIMIT } from '../ref/slider.ts';
import {
  J_HINGE_ANGLE, J_HINGE_ANGULAR_VELOCITY, J_HINGE_LIMIT_LAMBDA, J_HINGE_MOTOR_LAMBDA, J_HINGE_MOTOR_MAX_TORQUE, J_HINGE_MOTOR_PENALTY, J_HINGE_MOTOR_SPEED, J_LAM_ANG, J_LAM_LIN, J_PEN_ANG, J_PEN_LIN, J_REST,
  J_REST_START, J_SLIDER_LIMIT_LAMBDA, J_SLIDER_LOWER, J_SLIDER_UPPER, J_SLIDER_MOTOR_LAMBDA, J_SLIDER_MOTOR_MAX_FORCE, J_SLIDER_MOTOR_PENALTY, J_SLIDER_MOTOR_TARGET, J_SLIDER_POSITION, J_SLIDER_VELOCITY, J_ST_SWING, J_ST_SWING_LAMBDA, J_ST_TWIST, J_ST_TWIST_LAMBDA, JOINT_FLOATS,
} from './layout.ts';

/** A joint as of a readback (the last iteration of the last step). */
export interface JointState {
  /** |λ_lin|: the force (N) its linear rows carry, holding the two anchors together. */
  linear: number;
  /**
   * |λ_ang|: the angular force its rigid angle lock carries, the number `fracture` and `yield`
   * limit (0 for a ball joint, which has no angle lock). The torque it makes is the joint's torque
   * arm, |size_a + size_b|², times this.
   */
  angular: number;
  /**
   * It broke (or was switched off): its stiffness is zeroed, at J_PEN_LIN + 3 and J_PEN_ANG + 3.
   * A ball joint's angle lock has none from the start, so only both being zero says it broke.
   */
  broken: boolean;
  /** The relative rotation its angle lock holds now: rotB = rotA·rest (x, y, z, w). A plastic joint moves it. */
  rest: [number, number, number, number];
  /**
   * How far it has bent (rad, 0 to π): the turn from the rest it started with to the one it holds
   * now. Exactly 0 for a joint that never yielded; the number `breakBend` limits.
   */
  bend: number;
}

/** How far the joint in slot `slot` of a `readJoints()` result has bent (rad): see JointState.bend. */
export function jointBend(joints: ArrayLike<number>, slot: number): number {
  const o = slot * JOINT_FLOATS;
  return qangle(joints, joints, o + J_REST_START, o + J_REST);
}

/**
 * Slot `slot` of a `readJoints()` result as a JointState (written into `into`, if given: decoding
 * a whole readback allocates nothing that way).
 */
export function decodeJoint(joints: ArrayLike<number>, slot: number, into?: JointState): JointState {
  const o = slot * JOINT_FLOATS;
  const state = into ?? { linear: 0, angular: 0, broken: false, rest: [0, 0, 0, 1], bend: 0 };
  state.linear = Math.hypot(joints[o + J_LAM_LIN], joints[o + J_LAM_LIN + 1], joints[o + J_LAM_LIN + 2]);
  state.angular = Math.hypot(joints[o + J_LAM_ANG], joints[o + J_LAM_ANG + 1], joints[o + J_LAM_ANG + 2]);
  state.broken = joints[o + J_PEN_LIN + 3] === 0 && joints[o + J_PEN_ANG + 3] === 0;
  for (let i = 0; i < 4; i++) state.rest[i] = joints[o + J_REST + i];
  state.bend = jointBend(joints, slot);
  return state;
}

/** A hinge (T_HINGE) as of a readback: its free axis's state (layout.ts T_HINGE says where each lives). */
export interface HingeState {
  /** The hinge angle (rad) from its angle-0 pose, unwrapped (it counts turns), at the last iteration. */
  angle: number;
  /** The angle's rate over the last step (rad/s). */
  angularVelocity: number;
  /** Its limit row carries force: it rests on (or is driven into) a limit. */
  atLimit: boolean;
  /** The motor's torque on b about the axis (N·m; + turns the angle up), -L·λ_motor (a soft position motor: its PD torque at the angle and rate read); 0 without a motor. */
  motorTorque: number;
}

/** Slot `slot` of a `readJoints()` result, a hinge's, as a HingeState (written into `into`, if given). */
export function decodeHinge(joints: ArrayLike<number>, slot: number, into?: HingeState): HingeState {
  const o = slot * JOINT_FLOATS;
  const state = into ?? { angle: 0, angularVelocity: 0, atLimit: false, motorTorque: 0 };
  state.angle = joints[o + J_HINGE_ANGLE];
  state.angularVelocity = joints[o + J_HINGE_ANGULAR_VELOCITY];
  state.atLimit = joints[o + J_HINGE_LIMIT_LAMBDA] !== 0;
  const cap = joints[o + J_HINGE_MOTOR_MAX_TORQUE];
  const L = joints[o + J_LAM_ANG + 3];
  if (cap < 0 && joints[o + J_HINGE_MOTOR_PENALTY] < 0) {
    // A soft position motor (./wgsl-hinge-servo.ts): its PD torque at the angle and rate read, capped
    const k = -joints[o + J_HINGE_MOTOR_PENALTY] * L * L, d = joints[o + J_HINGE_MOTOR_LAMBDA] * L * L;
    const t = -k * (state.angle - joints[o + J_HINGE_MOTOR_SPEED]) - d * state.angularVelocity;
    state.motorTorque = Math.min(-cap, Math.max(cap, t));
  } else state.motorTorque = cap !== 0 ? -joints[o + J_HINGE_MOTOR_LAMBDA] * L : 0;
  return state;
}

/** A ball joint with swing-twist limits (T_SWING_TWIST) as of a readback (layout.ts T_SWING_TWIST says where each lives). */
export interface SwingTwistState {
  /** The swing (rad, 0 to π): the angle between the twist axis as a and as b hold it, at the last iteration. */
  swing: number;
  /** The twist (rad) about the axis from the rest pose, unwrapped (it counts turns), at the last iteration. */
  twist: number;
  /** A limit row (swing or twist) carries force: it rests on (or is driven into) a limit. */
  atLimit: boolean;
}

/** Slot `slot` of a `readJoints()` result, a swing-twist joint's, as a SwingTwistState (written into `into`, if given). */
export function decodeSwingTwist(joints: ArrayLike<number>, slot: number, into?: SwingTwistState): SwingTwistState {
  const o = slot * JOINT_FLOATS;
  const state = into ?? { swing: 0, twist: 0, atLimit: false };
  state.swing = joints[o + J_ST_SWING];
  state.twist = joints[o + J_ST_TWIST];
  state.atLimit = joints[o + J_ST_SWING_LAMBDA] !== 0 || joints[o + J_ST_TWIST_LAMBDA] !== 0;
  return state;
}

/** A slider (T_SLIDER) as of a readback: its free axis's state (layout.ts T_SLIDER says where each lives). */
export interface SliderState {
  /** The slide (m): b's anchor from a's along the axis, at the last iteration. */
  position: number;
  /** Its rate over the last step (m/s). */
  velocity: number;
  /** It is at a limit: the limit row carries force, or the slide is within 0.1 mm of a bound (../ref/slider.ts AT_LIMIT). */
  atLimit: boolean;
  /** The motor's force on b along the axis (N; + drives the slide up); 0 without a motor. */
  motorForce: number;
}

/**
 * Slot `slot` of a `readJoints()` result, a slider's, as a SliderState (written into `into`, if given). `length` is the
 * World's unit of length (./units.ts), for how near a bound counts as at it.
 */
export function decodeSlider(joints: ArrayLike<number>, slot: number, into?: SliderState, length = 1): SliderState {
  const near = AT_LIMIT * length;
  const o = slot * JOINT_FLOATS;
  const state = into ?? { position: 0, velocity: 0, atLimit: false, motorForce: 0 };
  state.position = joints[o + J_SLIDER_POSITION];
  state.velocity = joints[o + J_SLIDER_VELOCITY];
  state.atLimit = joints[o + J_SLIDER_LIMIT_LAMBDA] !== 0 || state.position <= joints[o + J_SLIDER_LOWER] + near || state.position >= joints[o + J_SLIDER_UPPER] - near;
  const cap = Math.abs(joints[o + J_SLIDER_MOTOR_MAX_FORCE]);
  const k = -joints[o + J_SLIDER_MOTOR_PENALTY];
  const held = joints[o + J_SLIDER_MOTOR_LAMBDA];
  // A soft position motor holds its gains in the penalty and multiplier words: its force at the slide and rate read, capped
  const force = k > 0 ? -k * (state.position - joints[o + J_SLIDER_MOTOR_TARGET]) - held * state.velocity : -held;
  state.motorForce = cap === 0 ? 0 : Math.min(cap, Math.max(-cap, force));
  return state;
}
