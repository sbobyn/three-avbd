// Buffer layouts shared by the 3D GPU host code and its WGSL. Counters, indirect-argument
// slots, colouring and the Params fields read by the shared kernels (topology, args) are
// shared with the 2D pipeline (../../core/gpu-layout.ts). As there, Infinity is never stored on the GPU:
// unbounded stiffness is BIG and a row is hard when its stiffness is >= HARD.

import { ARGS_WORDS, CORE_WGSL } from '../../core/gpu-layout.ts';

/**
 * Floats per body, 10 vec4. Everything a contact reads comes first (one 64-byte span):
 * pos (xyz, friction), rot (quaternion), initialPos, initialRot; then size (xyz, mass),
 * moment (xyz, bounding radius), inertialPos, inertialRot, vel (xyz, previous vel.z),
 * angVel (xyz, shape: SHAPE_BOX / SHAPE_SPHERE / SHAPE_SAIL). Rendering reads pos, rot, size
 * and shape.
 */
export const BODY_FLOATS = 40;
/** Numeric f32 flags in initialPos.w; record strides and bindings are unchanged. */
export const BODY_DIRTY = 1;
export const BODY_DISABLED = 2;
export const BODY_COLD = 4;
export const LIFECYCLE_ABI_VERSION = 1;

export const LIFECYCLE_FLAGS_WGSL = /* wgsl */ `
fn lifecycleBits(w: f32) -> u32 {
  if (w >= 0.0 && w <= 7.0) { return u32(w); }
  return 0u;
}
`;
/** Only modules binding production Body records use these accessors. SDF uses other records. */
export const BODY_LIFECYCLE_WGSL = /* wgsl */ `
fn bodyEnabled(i: u32) -> bool { return (lifecycleBits(bodies[i].initialPos.w) & 2u) == 0u; }
fn bodyCold(i: u32) -> bool { return (lifecycleBits(bodies[i].initialPos.w) & 4u) != 0u; }
`;
/**
 * @internal Per-body auxiliary record (docs/BODY_AUX_DESIGN.md): one vec4f per body slot in its
 * own buffer, bound only by warmStartBodies (binding 9 of the small integrate layout). x: gravity
 * scale (default 1), y, z: linear and angular damping rates (1/s, default 0; dynamic bodies only),
 * w: reserved (0). Not exported
 * from three-avbd/advanced: the record may widen before restitution, sensors and CCD settle.
 */
export const BODY_AUX_FLOATS = 4;
export const A_GRAVITY_SCALE = 0;
export const A_LINEAR_DAMPING = 1;
export const A_ANGULAR_DAMPING = 2;
export const BODY_AUX_ABI_VERSION = 1;
/** The record every slot holds until told otherwise: gravity scale 1, no damping. */
export const BODY_AUX_DEFAULT: readonly [number, number, number, number] = Object.freeze([1, 0, 0, 0]) as readonly [number, number, number, number];
/** Binding of the aux buffer in solveWGSL's group 0 (and the integrate layout). */
export const BODY_AUX_BINDING = 9;
export const B_POS = 0;
export const B_ROT = 4;
/**
 * The step-start pose (2026-12-05, STE-3757; a stated contract for hosts that draw from the body buffer, docs/API.md
 * "The step-start pose"; tests-gpu/step-start-pose.gpu.test.ts). B_INITIAL_POS holds xyz only: its w is the
 * lifecycle flags (BODY_DIRTY 1, BODY_DISABLED 2, BODY_COLD 4). B_INITIAL_ROT is a unit quaternion (x, y, z, w).
 * - Written by every step's warm start (warmStartBodies), for every enabled slot (rigid bodies and the particle
 *   region), as the pose (pos.xyz, rot) the slot holds when the step begins, before the step moves it; w is set to 0.
 *   So after GpuSolver3D.step() returns, an enabled slot holds there the pose it had at that step's start, and at
 *   pos and rot the pose at its end.
 * - Host writes: addBodies, rewriteBodies and seedFrom write the Rigid's initialLin and initialAng (the origin and
 *   the identity unless the host sets them; World with `interpolate` sets them to the body's pose). patchBody with a
 *   position or rotation writes the new pose there too (a teleport). World's Body.reset copies the pose there.
 *   So a host write after a step makes the step-start pose equal the pose for that body until its next step. World
 *   does this itself when a moveTo slide arrives (World.arrive patches the arrival pose after that step).
 * - A body that falls asleep has it set to its end pose by that step's sleep pass (sleepDecide), so on that step it
 *   is not the step's start; asleep, the warm start keeps writing its unchanged pose.
 * - Not written for a disabled slot (flag 2): it keeps what it held when last stepped or written. A slot World
 *   re-enables (setEnabled(true), flag 4) is not reset: until its next step it holds the pose from before it was
 *   disabled. A body World removes is not disabled: its slot is rewritten as a small fixed body parked far off, with
 *   the origin there until its next step (the park spot with `interpolate`); a pool's vacant records are disabled.
 *   (Corrected 2026-12-05 after the first run of the test: this said removed slots were parked with the origin there,
 *   as if disabled.)
 * - With positionPrecision 'compensated', pos is the f32 part of the position and the part below its ulp is kept
 *   elsewhere (inertialPos.xyz); the step-start pose holds the f32 part only. ('displacement' keeps that part within
 *   a step only, so between steps pos is the whole position, as with 'f32'; read in wgsl-position-precision.ts.)
 */
export const B_INITIAL_POS = 8;
export const B_INITIAL_ROT = 12;
export const B_SIZE = 16;
export const B_MOMENT = 20;
export const B_INERTIAL_POS = 24;
export const B_INERTIAL_ROT = 28;
export const B_VEL = 32;
export const B_ANGVEL = 36;

/**
 * Floats per joint record (joints and springs): 10 vec4 (32 floats before 0.3, which added the
 * rest rotation and the rest it started with: anything reading the raw joint buffer strides by this).
 *
 * What a joint's fields hold, as `readJoints` returns them after a step (the values of its last
 * iteration; the next step's warm start scales the multipliers by alpha * gamma):
 * - penalty (xyz, per row) and stiffness (w): a hard row has stiffness BIG (>= HARD), a free
 *   one (a ball joint's angle lock) 0. A joint that broke has both stiffnesses and every penalty
 *   and multiplier zeroed (fracture and torque arm stay), which is how a broken joint reads:
 *   stiffness 0 at J_PEN_LIN + 3 and J_PEN_ANG + 3.
 * - multipliers λ (xyz): the force a hard row carries: |λ_lin| is the force (N) holding the
 *   anchors together, and |λ_ang| the angular force, the one `fracture` and `yield` limit. The
 *   torque it is, is the torque arm (J_LAM_ANG + 3) times it; the angular Jacobian is
 *   ±torqueArm·I.
 * - the rest (J_REST) the angle lock holds now and the one it started with (J_REST_START): how far
 *   a plastic joint has bent is the turn from one to the other (decodeJoint's `bend`).
 */
export const JOINT_FLOATS = 40;
/** @internal info.w metadata v1: 0 legacy, 1 opt-in inertial-hard world ball row.
 * Endpoints and 16-byte info/160-byte joint strides are unchanged; old w==0 readers
 * must recognize this extension before consuming opted-in rows. */
export const WORLD_ANCHOR_METADATA_VERSION = 1;
export const WORLD_ANCHOR_LEGACY = 0;
export const WORLD_ANCHOR_INERTIAL_HARD = 1;
export const J_PEN_LIN = 0; // xyz, w: stiffness (joint lin; spring: its stiffness)
export const J_PEN_ANG = 4; // xyz, w: angular stiffness
export const J_LAM_LIN = 8; // xyz, w: fracture threshold on |lambdaAng| (negative: on |lambdaLin| too)
export const J_LAM_ANG = 12; // xyz, w: torque arm
export const J_C0_LIN = 16;
export const J_C0_ANG = 20; // xyz, w: yield threshold on |lambdaAng| (BIG: never)
export const J_RA = 24; // xyz (world point for world joints), w: spring rest length (fixed joint: pull threshold, see J_PULL)
export const J_RB = 28; // xyz, w: bend limit (see J_BREAK_BEND)
/**
 * The relative rotation the angle lock holds, B's orientation in A's frame as a quaternion
 * (x, y, z, w): it holds rotB = rotA·rest. The identity (0, 0, 0, 1) is the demo's joint, which
 * holds the two rotations equal. A plastic joint moves it (see J_YIELD).
 */
export const J_REST = 32;
/**
 * The rest the joint was made with (as J_REST, which a plastic joint moves away from it): how far
 * it has bent is the angle of the turn between the two, 2·atan2(|vec|, |w|) of restStart⁻¹·rest.
 */
export const J_REST_START = 36;
/** The word holding a joint's yield threshold (BIG: never): past it |λ_ang| is cut back and the rest moves. */
export const J_YIELD = J_C0_ANG + 3;
/**
 * The word holding a plastic joint's bend limit, an angle in radians (BIG: never): it breaks, as
 * by fracture, when it yields and has then bent past it. (Only a joint that yields can bend, so a
 * limit on a joint that cannot is never reached.)
 */
export const J_BREAK_BEND = J_RB + 3;
/**
 * Opt-in (STE-3338, 2026-12-04): the word holding a fixed joint's pull threshold (N, T_JOINT only): above
 * 0 it breaks, as by fracture, once |λ_lin| passes it, apart from the fracture word, which then limits
 * |λ_ang| alone. 0: none (records are zero-filled). Only the pull variant of the solve module reads it
 * (./wgsl-joint-pull.ts, compiled at the first joint that has one): without it, nothing reads rA.w on a
 * T_JOINT. A raw reader decoding a fixed joint's thresholds must know it.
 */
export const J_PULL = J_RA + 3;
/**
 * Opt-in (STE-3753, 2026-12-04; GpuSolverOptions.joints.holdYield): whether a fixed joint has yielded in this step
 * (1) or not (0), the word c0Lin.w of a fixed T_JOINT record. warmStartJoints writes it 0 every step on those joints. Only
 * the holdYield variant of the dual (./wgsl-joint-tuning.ts) writes 1 and reads it, so without the option it stays 0.
 * A raw reader of a fixed joint's c0Lin (buffer-descriptor.ts) sees 1 there after a step it yielded in.
 *
 * A hard ball joint with gravityWarmStart (STE-4517, 2027-01-02) uses the same word for the negative
 * supported mass, including gravity scales, or zero for no history. Never a yield flag on a ball.
 * This lets a moving chain unload after a cut. The record size and all field offsets stay the same.
 */
export const J_YIELDED_THIS_STEP = J_C0_LIN + 3;

/**
 * Contacts come in pairs' manifolds: a 32-byte pair record (bodies, first contact, contact
 * count, normal, friction) and 64 bytes per contact point, stored consecutively per pair.
 * Loading both bodies and the basis once per pair instead of once per point is most of the
 * solve's memory traffic.
 */
export const MANIFOLD_WORDS = 8;
export const M_IDS = 0; // a, b (a > b), first contact, count | generation step << 4 (u32)
export const M_GEO = 4; // normal (B to A) xyz, friction

/** 32-bit words per contact point: 4 vec4, the w's carrying the key and C0. */
export const CONTACT_WORDS = 16;
export const K_RA = 0; // body-local anchor on A, w: key (feature | STICK_BIT, u32)
export const K_RB = 4; // body-local anchor on B, w: C0 normal
export const K_PEN = 8; // penalty xyz, w: C0 tangent 1
export const K_LAM = 12; // lambda xyz, w: C0 tangent 2
/** Static friction held last step. Built-in features use bits 0-25; SDF point ids bits 0-28
 * (vertex contacts also 27 and 30); SDF_ROLLING_BIT is 29. */
export const STICK_BIT = 0x80000000;
/** Feature key of every built-in sphere contact; SDF point ids skip this value. */
export const SPHERE_FEATURE = 3 << 24;
/** Step-start lever arms for rolling contacts and rigid CCD patches (wgsl-solve.ts). */
export const SDF_ROLLING_BIT = 0x20000000;

// Counter words beyond the shared ones (../../core/gpu-layout.ts uses 0-5)
export const C_MANIFOLDS = 6;
export const C_PREV_MANIFOLDS = 7;
export const C_TAIL_BODIES = 8;
/** Two u32 masks (colours 0-31, 32-63) populated after colour scatter. */
export const C_CLASHING_COLORS = 9;
/**
 * Written only by the overflow guard (./overflow-guard.ts), never reset by a step: steps whose
 * collision overflowed contact storage, and those of them held (bodies and joints left as found);
 * C_STEP_HELD is 1 while the current step is held. No built-in module reads them.
 */
export const C_OVERFLOW_STEPS = 11;
export const C_HELD_STEPS = 12;
export const C_STEP_HELD = 13;
/**
 * Geometry worlds only (docs/WORLD_COLLIDERS_DESIGN.md §4.3, STE-3343 WC-4): geometry pairs the routing
 * broadphase put at the top of the pair buffer, and manifolds staged by geometryContacts. Read and reset
 * only by the geometry variants (./wgsl-geometry.ts); every other module leaves them 0.
 */
export const C_GEOMETRY_PAIRS = 14;
export const C_STAGED = 15;
/** C_OVERFLOW bit of the geometry path: a pair's triangle cap, its slots, or the staging buffer. */
export const OVERFLOW_GEOMETRY = 8;

/**
 * Shape codes in angVel.w (spheres: see ../shapes.ts; radius = size.x / 2). A sail collides
 * as a box and catches the wind on its local z faces.
 */
export const SHAPE_BOX = 0;
export const SHAPE_SPHERE = 1;
export const SHAPE_SAIL = 2;
/** Hulls (../hull.ts): angVel.w = SHAPE_HULL + the hull's header offset in the hull buffer (vec4s). */
export const SHAPE_HULL = 3;
/**
 * A particle (docs/DEFORMABLES_DESIGN.md §2.2): a 3-DOF block in a body slot of the particle
 * region (GpuSolver3D.particleBase on), with the Body record: identity rotations, zero moments and
 * angular velocity, size the diameter on each axis, moment.w its radius. Solved by primalParticles
 * (./wgsl-particles.ts), never by primal. It collides as a sphere of its radius with rigid bodies,
 * never with another particle (D1-5: the particle variants of the broadphase and contacts modules).
 */
export const SHAPE_PARTICLE = -1;
/**
 * A capsule (STE-3340, docs/SKELETON_COUPLING_DESIGN.md §3.3; ../ref/capsule.ts): radius r = size.x / 2,
 * axis local y, half segment h = size.y / 2 - r, size.z = 2r (size is its bounding box) and moment.w its
 * bounding radius h + r. Only the capsule variants of the contacts and raycast modules know it
 * (./wgsl-capsule.ts, compiled when a solver first has one); the broadphase tests its bounding box. Not in
 * PRELUDE_3D, so modules of solvers without capsules are unchanged.
 */
export const SHAPE_CAPSULE = -2;
/**
 * A geometry body (docs/WORLD_COLLIDERS_DESIGN.md §4.2): a static mesh, heightfield or compound.
 * angVel.w = SHAPE_GEOMETRY - offset, the offset being its header's vec4 offset in the geometry buffer
 * (the hull buffer, ./geometry-buffer.ts), so -3 to -15 stay free. Host-side only so far: no shader
 * knows it, and it is not in PRELUDE_3D, so every module is the text it was.
 */
export const SHAPE_GEOMETRY = -16;

export const T_JOINT = 1;
export const T_SPRING = 2;
/**
 * A distance element (docs/DEFORMABLES_DESIGN.md §3; ../ref/forces.ts DistanceConstraint): one row
 * C = |pA - pB| - rest between two blocks (particles or rigid bodies; A may be the world, rA then a
 * world point). Its record is the Joint record, linear lane x only:
 * - J_DIST_PENALTY (penLin.x): the penalty k; J_DIST_STIFFNESS (penLin.w): the material stiffness,
 *   BIG (>= HARD) for a hard row, 0 off (as a joint's, which is how disableConstraint stops it)
 * - J_DIST_LAMBDA (lamLin.x): the multiplier λ (0 on a finite-stiffness row), the force it carries
 * - J_DIST_C0 (c0Lin.x): C(x-), for a hard row's stabilization
 * - J_RA xyz, J_RB xyz: the anchors (body-local, 0 on a particle); J_DIST_REST (rA.w): rest length
 * Every other word is 0. A finite stiffness ramps the penalty up to it with no λ (Eq. 16).
 *
 * Opt-in strain limit (STE-3653, D3-2, 2026-12-03; ./wgsl-strain-limit.ts, ../ref/forces.ts
 * DistanceConstraint `limit`), lane y of the same record, all 0 without one:
 * - J_DIST_LIMIT (rB.w): ε, the limit row holds |pA - pB| <= (1 + ε)·rest; 0: none
 * - J_DIST_LIMIT_PENALTY (penLin.y): the one-sided row's penalty (it keeps no multiplier and has no
 *   stabilization, so lamLin.y and c0Lin.y stay 0)
 *
 * Opt-in Rayleigh damping (STE-3653, D3-6, 2026-12-04; ./wgsl-damping.ts, ../ref/forces.ts
 * DistanceConstraint `damping`): J_DIST_DAMPING (restStart.z), β in seconds; 0: none. It acts on a
 * finite stiffness only, and on particles and world points (the World refuses a rigid end).
 */
export const T_DISTANCE = 3;
export const J_DIST_PENALTY = J_PEN_LIN;
export const J_DIST_STIFFNESS = J_PEN_LIN + 3;
export const J_DIST_LAMBDA = J_LAM_LIN;
export const J_DIST_C0 = J_C0_LIN;
export const J_DIST_REST = J_RA + 3;
export const J_DIST_LIMIT_PENALTY = J_PEN_LIN + 1;
export const J_DIST_LIMIT = J_RB + 3;
export const J_DIST_DAMPING = J_REST_START + 2;

/**
 * A hinge (STE-3336; ../ref/hinge.ts Hinge): the Joint record, its stride and its linear lanes
 * unchanged (penLin, lamLin, c0Lin.xyz, rA.xyz, rB.xyz: the ball socket, as T_JOINT's), and the
 * lanes a hinge never uses (it neither yields nor bends, and its step-start angular error is
 * worked out from the bodies' step-start rotations) holding the free axis:
 * - J_PEN_ANG xy, J_LAM_ANG xy: the two off-axis rows' penalties and multipliers; J_PEN_ANG + 3
 *   their stiffness (BIG: hard); J_LAM_ANG + 3 the torque arm L, as a joint's
 * - J_HINGE_LIMIT_PENALTY, J_HINGE_LIMIT_LAMBDA (penAng.z, lamAng.z): the limit row's; its force
 *   counts with the off-axis rows' towards fracture
 * - J_HINGE_MOTOR_LAMBDA (c0Lin.w), J_HINGE_MOTOR_PENALTY (c0Ang.x): the motor row's
 * - J_HINGE_MOTOR_SPEED (c0Ang.y, rad/s), J_HINGE_MOTOR_MAX_TORQUE (c0Ang.z, N·m; 0: no motor)
 * - J_HINGE_ANGLE (c0Ang.w): the hinge angle (rad, unwrapped: it counts turns) at the last iteration
 * - J_HINGE_LOWER (rA.w), J_HINGE_UPPER (rB.w): the limits (rad, -BIG / BIG: none on that side)
 * - J_REST: B's orientation in A's frame at angle 0 (rotB = rotA·rest there)
 * - J_HINGE_AXIS (restStart.xyz): the axis in A's frame (unit); J_HINGE_ANGULAR_VELOCITY
 *   (restStart.w): the angle's rate over the last step (rad/s)
 * The motor's torque on B about the axis is -L·λ_motor; the limit acts while its λ is not 0.
 */
export const T_HINGE = 4;
export const J_HINGE_LIMIT_PENALTY = J_PEN_ANG + 2;
export const J_HINGE_LIMIT_LAMBDA = J_LAM_ANG + 2;
export const J_HINGE_MOTOR_LAMBDA = J_C0_LIN + 3;
export const J_HINGE_MOTOR_PENALTY = J_C0_ANG;
export const J_HINGE_MOTOR_SPEED = J_C0_ANG + 1;
export const J_HINGE_MOTOR_MAX_TORQUE = J_C0_ANG + 2;
export const J_HINGE_ANGLE = J_C0_ANG + 3;
export const J_HINGE_LOWER = J_RA + 3;
export const J_HINGE_UPPER = J_RB + 3;
export const J_HINGE_AXIS = J_REST_START;
export const J_HINGE_ANGULAR_VELOCITY = J_REST_START + 3;

/**
 * A slider (STE-3339; ../ref/slider.ts Slider, ./wgsl-slider.ts): the Joint record and its stride unchanged, the angle
 * lock in a fixed joint's lanes (penAng, lamAng, c0Ang.xyz, rest) and the rest its own. The step-start slide and across
 * errors are worked out from the bodies' step-start poses, which leaves the c0Lin lane to the motor:
 * - J_PEN_LIN xy, J_LAM_LIN xy: the two across rows' penalties and multipliers; J_PEN_LIN + 3 their stiffness (BIG: hard)
 * - J_SLIDER_LIMIT_PENALTY, J_SLIDER_LIMIT_LAMBDA (penLin.z, lamLin.z): the limit row's
 * - J_SLIDER_MOTOR_PENALTY (c0Lin.x), J_SLIDER_MOTOR_LAMBDA (c0Lin.w): the motor row's; a soft position motor holds its
 *   gains there instead, -k (N/m, below 0) and d (N·s/m)
 * - J_SLIDER_MOTOR_TARGET (c0Lin.y): a velocity motor's speed (m/s) or a position motor's target (m)
 * - J_SLIDER_MOTOR_MAX_FORCE (c0Lin.z, N): above 0 a velocity motor, below 0 a position motor's cap negated, 0 none
 * - J_SLIDER_POSITION (c0Ang.w): the slide (m) at the last iteration; J_SLIDER_VELOCITY (restStart.w) its rate (m/s)
 * - J_SLIDER_LOWER (rA.w), J_SLIDER_UPPER (rB.w): the limits (m, -BIG / BIG: none on that side)
 * - J_SLIDER_AXIS (restStart.xyz): the axis in A's frame (unit)
 * The motor's force on B along the axis is -λ_motor; the limit acts while its λ is not 0.
 */
export const T_SLIDER = 10;
export const J_SLIDER_LIMIT_PENALTY = J_PEN_LIN + 2;
export const J_SLIDER_LIMIT_LAMBDA = J_LAM_LIN + 2;
export const J_SLIDER_MOTOR_PENALTY = J_C0_LIN;
export const J_SLIDER_MOTOR_TARGET = J_C0_LIN + 1;
export const J_SLIDER_MOTOR_MAX_FORCE = J_C0_LIN + 2;
export const J_SLIDER_MOTOR_LAMBDA = J_C0_LIN + 3;
export const J_SLIDER_POSITION = J_C0_ANG + 3;
export const J_SLIDER_LOWER = J_RA + 3;
export const J_SLIDER_UPPER = J_RB + 3;
export const J_SLIDER_AXIS = J_REST_START;
export const J_SLIDER_VELOCITY = J_REST_START + 3;

/**
 * A ball joint with swing-twist limits (STE-3697; ../ref/swing-twist.ts SwingTwist): the Joint
 * record, its stride and its ball-socket lanes unchanged (penLin, lamLin, c0Lin.xyz, rA.xyz, rB.xyz,
 * the fracture threshold at J_LAM_LIN + 3 and the torque arm at J_LAM_ANG + 3, as a ball joint's,
 * whose rows these are, operation for operation), and the lanes a ball joint never uses (it has no
 * angle lock, so it neither yields nor bends) holding the limits:
 * - J_ST_SWING_PENALTY, J_ST_SWING_LAMBDA (penAng.x, lamAng.x): the swing row's;
 *   J_ST_TWIST_PENALTY, J_ST_TWIST_LAMBDA (penAng.y, lamAng.y): the twist row's (z lanes 0); their
 *   forces count towards fracture; J_PEN_ANG + 3: BIG (0 once broken, as a joint's)
 * - J_ST_SWING_Y, J_ST_SWING_Z (c0Ang.x, c0Ang.y): the swing cone's half-angles about the joint's y
 *   and z (rad, in (0, π); BIG: no swing limit)
 * - J_ST_SWING (c0Ang.z): the swing (rad, 0 to π) at the last iteration
 * - J_ST_TWIST (c0Ang.w): the twist (rad, unwrapped: it counts turns) at the last iteration
 * - J_ST_TWIST_LOWER (rA.w), J_ST_TWIST_UPPER (rB.w): the twist limits (rad, -BIG / BIG: none)
 * - J_REST: B's orientation in A's frame with no swing and no twist (rotB = rotA·rest there)
 * - J_ST_FRAME (restStart): the joint frame in A's frame, a unit quaternion whose x is the twist axis
 * - J_ST_TOUCH (c0Lin.w): which limit rows are in contact this step (bit 1 swing, 2 twist, as a
 *   float), set by the warm start: in contact, a row clamped to 0 still adds its stiffness
 * A limit acts while its λ is not 0.
 */
export const T_SWING_TWIST = 5;
export const J_ST_SWING_PENALTY = J_PEN_ANG;
export const J_ST_TWIST_PENALTY = J_PEN_ANG + 1;
export const J_ST_SWING_LAMBDA = J_LAM_ANG;
export const J_ST_TWIST_LAMBDA = J_LAM_ANG + 1;
export const J_ST_SWING_Y = J_C0_ANG;
export const J_ST_SWING_Z = J_C0_ANG + 1;
export const J_ST_SWING = J_C0_ANG + 2;
export const J_ST_TWIST = J_C0_ANG + 3;
export const J_ST_TWIST_LOWER = J_RA + 3;
export const J_ST_TWIST_UPPER = J_RB + 3;
export const J_ST_FRAME = J_REST_START;
export const J_ST_TOUCH = J_C0_LIN + 3;

/**
 * Quadratic bending (STE-3653, D3-3/D3-4, docs/CLOTH_DESIGN.md §1.3; ../ref/bending.ts
 * QuadraticBending; ./wgsl-bending.ts): one element per interior edge (a hinge) of a triangle mesh,
 * on four particles x0, x1 (the edge) and x2, x3 (the vertices opposite it), with energy
 * E = ½ k c |s|², s = Σ K_l x_l (Bergou et al. 2006's discrete quadratic bending, flat rest). Its
 * record is the Joint record:
 * - info (T_BEND, x0, x1, 0): the first two endpoints as any element's
 * - J_BEND_ENDS (restStart.x, .y): x2 and x3, the third and fourth endpoints, as floats of the slot
 *   indices (exact below 2^24, checked on the host; a f32 lane read back as an integer, not bit
 *   patterns, which a GPU may flush as denormals)
 * - J_BEND_K (rA): the cotangent weights K0..K3 of the rest shape (Σ K_l = 0)
 * - J_BEND_C (rB.x): c = 3 / (A0 + A1), the two triangles' rest areas
 * - J_BEND_PENALTY (penLin.x): the penalty, ramped to J_BEND_STIFFNESS (penLin.w, k in N·m; 0: off)
 *   with no λ (Eq. 16), as a finite distance element's; its row is C = √c·s (|C| for the ramp)
 * Every other word is 0. Only particles: the element is in the particle primal alone. A solver
 * holding one compiles the bending variants of the solve, particle and topology modules (four
 * endpoints a record, the adjacency sized for four a joint slot).
 */
export const T_BEND = 6;
export const J_BEND_PENALTY = J_PEN_LIN;
export const J_BEND_STIFFNESS = J_PEN_LIN + 3;
export const J_BEND_K = J_RA;
export const J_BEND_C = J_RB;
export const J_BEND_ENDS = J_REST_START;
/** Opt-in Rayleigh damping (STE-3653, D3-6, 2026-12-04; ./wgsl-damping.ts): β in seconds (restStart.z); 0: none. */
export const J_BEND_DAMPING = J_REST_START + 2;

/**
 * Aerodynamic triangles (STE-3653, D3-5, docs/CLOTH_DESIGN.md §5.5; ../ref/aero.ts Aero;
 * ./wgsl-aero.ts): one element per triangle of a cloth, on three particles, pushed by the wind
 * (Params.wind, gust) with pressure drag along its normal and skin friction along it. Its record is
 * the Joint record:
 * - info (T_AERO, x0, x1, 0): the first two endpoints as any element's
 * - J_AERO_ENDS (restStart.x, .y): x2 as a float of its slot (as T_BEND's), then -1 (no fourth)
 * - J_AERO_DRAG (penLin.w): the drag scale on the wind's pressure coefficient; 0: off
 * Every other word is 0. An external force: no λ and no penalty, only the particle primal reads it.
 * A solver holding one compiles the four-endpoint (bending) variants and the aero rows.
 */
export const T_AERO = 7;
export const J_AERO_DRAG = J_PEN_LIN + 3;
export const J_AERO_ENDS = J_REST_START;

/**
 * Stable Neo-Hookean tetrahedra (STE-3658, D5 slice 2, docs/SOFT_BODY_DESIGN.md §1.4; ../ref/tet.ts
 * TetElement; ./wgsl-tet.ts): one element per tet of a soft body, on four particles x0..x3, with energy
 * V₀[μ/2 (|F|² − 3) + λ/2 (J − α)²], F = D_s D_m⁻¹, α = 1 + μ/λ. Its record is the Joint record:
 * - info (T_TET, x0, x1, 0): the first two endpoints as any element's
 * - J_TET_ENDS (restStart.x, .y): x2 and x3 as floats of their slots (as T_BEND's)
 * - J_TET_B0, J_TET_B1, J_TET_B2 (rA.xyz, rB.xyz, rest.xyz): the rows of D_m⁻¹, so g_l = row l − 1 for
 *   l = 1..3 and g_0 = −(the three)
 * - J_TET_VOLUME (rA.w): V₀; J_TET_MU (rB.w) and J_TET_LAMBDA (rest.w): the energy's μ and λ (Pa)
 * - J_TET_ON (penLin.w): 1 acting, 0 disabled (as a stiffness, so jointActive reads it)
 * - J_TET_E1, J_TET_E2, J_TET_E3 (lamLin.xyz, lamAng.xyz, c0Lin.xyz): the rest edges X_l − X_0, as f32
 * - J_TET_DAMPING (restStart.z; since 2026-12-05, STE-3658 roadmap item 2): strain-rate damping β (s), 0: none, the
 *   word distance and bending damping use; read only by the damped variant (GpuSolver3D.enableTetDamping)
 * Every other word is 0. An energy element: no λ, no penalty, no warm start or dual (the solve module skips
 * any type it does not name). Only particles: the element is in the particle primal alone. A solver holding
 * one compiles the four-endpoint (bending) variants and the tet rows.
 */
export const T_TET = 8;
export const J_TET_ON = J_PEN_LIN + 3;
export const J_TET_ENDS = J_REST_START;
export const J_TET_B0 = J_RA;
export const J_TET_B1 = J_RB;
export const J_TET_B2 = J_REST;
export const J_TET_VOLUME = J_RA + 3;
export const J_TET_MU = J_RB + 3;
export const J_TET_LAMBDA = J_REST + 3;
export const J_TET_DAMPING = J_REST_START + 2;
/**
 * The rest edges E_l = X_l − X_0 (l = 1..3; since 2026-12-04, slice 3): lamLin.xyz, lamAng.xyz, c0Lin.xyz, which
 * only typed joints' kernels touch. The shader forms H = F − I from x_l − x_0 − E_l, so the stress is 0 at rest to
 * the bit and its rounding is relative to H (./wgsl-tet.ts).
 */
export const J_TET_E1 = J_LAM_LIN;
export const J_TET_E2 = J_LAM_ANG;
export const J_TET_E3 = J_C0_LIN;

/**
 * A Cosserat rod segment (STE-3657, docs/RODS_DESIGN.md §3 c, §8; ../ref/rod.ts CosseratRod; ./wgsl-rod.ts):
 * Stable Cosserat Rods' element between particles x_i (a) and x_{i+1} (b), holding the segment's orientation.
 * Its record is the Joint record:
 * - info (T_ROD, a, b, 0)
 * - J_ROD_Q (rA): the orientation q (xyzw, unit), written by the orientation pass every iteration
 * - J_ROD_REST_NEXT (rB): q⁰ of the joint with the next segment; J_ROD_REST_PREV (rest): of the joint with the
 *   previous segment or the parent body (identity where there is none)
 * - J_ROD_LINKS (restStart): the previous and next segments' joint slots, the parent body's slot (each a float,
 *   -1: none; exact below 2^24) and the parity (0 or 1: which orientation sweep updates it)
 * - J_ROD_LENGTH (penLin.x): rest length l; J_ROD_KSS (penLin.y): k_ss (J); J_ROD_KBT_PREV (penLin.z),
 *   J_ROD_KBT_NEXT (penAng.x): the two joints' k_bt (J); J_ROD_ON (penLin.w): 1 acting, 0 off (as a stiffness)
 * Every other word is 0. An energy element in the particle primal (stretch-shear, the orientation fixed) and the
 * orientation pass (bend-twist): no λ, no penalty, no warm start or dual. Two endpoints: the default topology.
 */
export const T_ROD = 9;
export const J_ROD_Q = J_RA;
export const J_ROD_REST_NEXT = J_RB;
export const J_ROD_REST_PREV = J_REST;
export const J_ROD_LINKS = J_REST_START;
export const J_ROD_LENGTH = J_PEN_LIN;
export const J_ROD_KSS = J_PEN_LIN + 1;
export const J_ROD_KBT_PREV = J_PEN_LIN + 2;
export const J_ROD_ON = J_PEN_LIN + 3;
export const J_ROD_KBT_NEXT = J_PEN_ANG;

/**
 * Kinematic targets (docs/DEFORMABLES_DESIGN.md §4, D1-6): one 16-float record per target, written
 * from outside the solver (GpuSolver3D.writeTargets, or a pass of the application's own on
 * buffers().targets) and read on the GPU only by applyTargets (./wgsl-targets.ts), before the
 * iterations. Two poses, so the steps of one frame can move between them:
 * - TG_PREV_POS xyz: the pose at the start of the frame; w: flags (TARGET_VALID | TARGET_TELEPORT),
 *   as a float of that whole value (as the body record's lifecycle word)
 * - TG_PREV_ROT: its rotation (quaternion xyzw)
 * - TG_POS xyz: the pose at the end of the frame; w: a scalar (reserved for muscle activation, D7: unused)
 * - TG_ROT: its rotation
 */
export const TARGET_FLOATS = 16;
export const TG_PREV_POS = 0;
export const TG_PREV_ROT = 4;
export const TG_POS = 8;
export const TG_ROT = 12;
/** A target that has been written: links to one that has not are skipped. */
export const TARGET_VALID = 1;
/** Jump to the frame's pose: no interpolation, and a driven body is set there with no velocity. */
export const TARGET_TELEPORT = 2;
/**
 * What a target drives (internal, host-written): one 12-word record per link, `kind` 0 for a free
 * record. ids: kind, target index, item (a joint slot or a body slot), 0 (i32); local: the anchor
 * (attachment), the body's position (body) or the particle's (pin) in the target's frame; localRot:
 * the body's rotation in the target's frame (identity for an attachment or a pin).
 */
export const TARGET_LINK_WORDS = 12;
export const TL_IDS = 0;
export const TL_LOCAL = 4;
export const TL_LOCAL_ROT = 8;
/** A world joint or world-point distance element whose world anchor (rA xyz) follows the target. */
export const LINK_ATTACHMENT = 1;
/** A fixed rigid body given the velocity that takes it onto the target's pose over the step. */
export const LINK_BODY = 2;
/**
 * A pinned particle (mass 0; item: its body slot, in the particle region) given the velocity that
 * takes it onto the target's pose applied to `local` over the step, as LINK_BODY does a body,
 * with no rotation (2026-12-03, D2-2, docs/SKELETON_COUPLING_DESIGN.md §5.1).
 */
export const LINK_PARTICLE = 3;
/**
 * Skinned links (2026-12-03, D2-3, docs/SKELETON_COUPLING_DESIGN.md §5.2): a point that is the
 * linear blend Σ wᵢ Tᵢ(localᵢ) of up to SKIN_INFLUENCES targets, each interpolated across the
 * frame's steps before blending. A head record, ids: kind (LINK_SKINNED_PIN or
 * LINK_SKINNED_ANCHOR), the record of its first influence, the item (a pin's body slot or an
 * anchor's joint slot, as LINK_PARTICLE and LINK_ATTACHMENT), the number of influences; local and
 * localRot 0. Its influence records follow it, two influences each (LINK_INFLUENCE): ids: kind,
 * target a, target b (0 when absent), 0; local: a's point in its target's frame xyz, w a's
 * weight; localRot: b's the same. The pass skips influence records. Same 12-word stride.
 */
export const LINK_SKINNED_PIN = 4;
/** A world anchor (as LINK_ATTACHMENT) at the skinned point: a hard or ramped attachment that follows the skin. */
export const LINK_SKINNED_ANCHOR = 5;
/** Two influences of the skinned link whose head points at this record (skipped by the pass). */
export const LINK_INFLUENCE = 6;
/** Influences a skinned link blends at most (as Three.js skinning). */
export const SKIN_INFLUENCES = 4;

export const FLAG_MATCH_NEAREST = 1;
/** Prefer face axes over edge axes the way Box2D does (see wgsl-collision.ts collide). */
export const FLAG_FACE_BIAS = 2;
/** Reuse a pair's contact points while neither body has moved (wgsl-collision.ts). */
export const FLAG_REUSE_CONTACTS = 4;
/** Slow bodies start each step's iterations from the step-start pose (wgsl-solve.ts). */
export const FLAG_START_AT_REST = 8;
/** A contact's normal penalty starts at the lighter body's m/dt² (wgsl-collision.ts contactPenaltyMin). */
export const FLAG_MASS_PENALTY = 16;
export const FLAG_REUSE_MANIFOLDS = 64;
export const FLAG_SPARSE_COLORS = 32;
/**
 * Params flag (next free bit after FLAG_REUSE_MANIFOLDS): the step ran the box-witness narrowphase.
 * The shader does not read it (the witness is a separate module, wgsl-collision.ts); it tells
 * readers of the Params buffer how the step's contacts were made.
 */
export const FLAG_DEEPEST_BOX_WITNESS = 128;
/** Contact feature-key bit marking that contact; in WGSL only in the witness contacts module, not PRELUDE_3D. */
export const BOX_DEPTH_WITNESS_FEATURE = 128;
export const SPARSE_COLOR_START = 16;
/** Speed (m/s) of a body's fastest point, |v| + |ω|·radius, below which FLAG_START_AT_REST applies. */
export const REST_SPEED = 0.1;
/**
 * A body counts as still while within this distance (m) and rotation (rad) of its reference
 * pose; its pairs then keep their contact points instead of re-running the narrowphase.
 */
export const REUSE_LIN_TOL = 0.002;
export const REUSE_ANG_TOL = 0.002;
/** matchNearest tolerance, as a fraction of the smaller box's smallest side. */
export const NEAREST_FRACTION = 0.05;

/**
 * Particle solvers only: colour c's particle-part dispatch arguments are at IA_PCOLOR + 3c, after
 * the sparse tail's triple at ARGS_WORDS (the args buffer is that much longer, buffer-descriptor.ts).
 */
export const IA_PCOLOR = ARGS_WORDS + 3;

/**
 * Words in the Params uniform (see the struct in PRELUDE_3D). Its pad0 word (38) holds a particle
 * solver's particleBase as an f32 (exact: body slots stay below 2^24), 0 otherwise.
 */
export const PARAM_WORDS = 48;

/**
 * The contact basis follows the solver's up (STE-3702). orthonormal() takes t1 from the larger of |n.x| and |n.z|:
 * with z up (the reference's scenes) a resting normal (ε, ε', 1) is far from that boundary, but with y up (World)
 * its (ε, 1, ε') sits on it, and the f32 noise of a normal from a turned body's face picks t1 at random each step,
 * turning the warm-started friction 90°. contactBasis(n, up) is orthonormal() in a frame whose third axis is up's
 * largest component (a cyclic permutation, exact): with z up it is orthonormal(n), bit for bit.
 * Off until the lead authorises re-recording the fingerprints it changes (docs/FINDINGS.md 2026-12-04 "Hull and box
 * contact stability"): false gives the shader text and traces of before, every contact basis orthonormal(n).
 */
export const UP_AWARE_CONTACT_BASIS = false;

/**
 * The default of GpuSolverOptions.stability.updateGuard (STE-3702, STE-3703, ./wgsl-stability.ts): a body whose primal
 * update or step prediction is not finite, moves it more than MAX_ITERATION_MOVE or leaves a rotation that is not unit
 * is put back, and a particle whose update is not sane likewise (docs/FINDINGS.md 2026-12-04 "Non-finite positions",
 * "The update guard covers the step's prediction and the particle primal"). On by default since 2026-12-04
 * (lead-authorised, STE-3702); `stability: { updateGuard: false }` compiles the shader text of before.
 */
export const BODY_UPDATE_GUARD = true;

/**
 * The default of GpuSolverOptions.hullVertexContacts (STE-3702, ./wgsl-hull-vertices.ts): a hull's face contact also
 * keeps the incident shape's vertices behind the reference face that the one clipped face leaves out, so irregular
 * hulls rest on their lowest vertices instead of sinking (docs/FINDINGS.md 2026-12-04 "Hull face contacts drop
 * vertices"). On by default since 2026-12-04 (lead-authorised, STE-3702) where the contact shaders are built in;
 * `hullVertexContacts: false` compiles the contacts modules of before.
 */
export const HULL_VERTEX_CONTACTS = true;

/**
 * The default of GpuSolverOptions.solidHeightfields (STE-3730, ./wgsl-solid-heightfields.ts): a heightfield triangle
 * lets a box, hull or capsule go only once all of it can be behind the triangle's plane (its extent, not its smallest
 * half extent capped at 10 cm), so a part landing past its thickness in one step is pushed back up instead of let go
 * (docs/FINDINGS.md 2026-12-04 "Compounds sink through terrain"). On by default since 2026-12-04 (lead-authorised,
 * STE-3730); `solidHeightfields: false` compiles the geometry modules of before.
 */
export const SOLID_HEIGHTFIELDS = true;

/** The largest move one primal iteration may make under the update guard (m): far past any correction a scene asks for. */
export const MAX_ITERATION_MOVE = 1e3;

/**
 * Friction rows start at a share of the normal row's stiffness (STE-3702 part 3, docs/FINDINGS.md 2026-12-04 "Friction
 * under massPenalty"). With massPenalty a contact's normal penalty starts at the lighter body's m/dt² but its friction
 * rows at PENALTY_MIN, ramping per tangent axis, so friction is penalty-limited and how far a body slides depends on the
 * slip's heading in the contact basis. On, the warm start floors the friction rows too, at FRICTION_PENALTY_SCALE of
 * that m/dt² (the four sites: contact reuse, the narrowphase, staged geometry contacts and the SDF bridge). Off until
 * the lead authorises re-recording what it changes: false gives the shader text and traces of before.
 */
export const FRICTION_MASS_PENALTY = false;

/**
 * The friction rows' share of the massPenalty floor under FRICTION_MASS_PENALTY. 1 (as stiff as the normal row) slides
 * 9% too far and throws ragdoll elbows past their limits; 0.1 slides as the CPU reference does at every heading but
 * fails other settling bounds (FINDINGS, same entry), as 0.3 and 0.5 do.
 */
export const FRICTION_PENALTY_SCALE = 0.1;

/** WGSL: a contact's warm-started penalties `pen` floored at `floor` (massPenalty): the normal row, and with FRICTION_MASS_PENALTY the friction rows. */
export const floorContactPenalty = (pen: string, floor: string): string =>
  FRICTION_MASS_PENALTY ? `${pen} = max(${pen}, vec3f(1.0, ${FRICTION_PENALTY_SCALE}, ${FRICTION_PENALTY_SCALE}) * ${floor});` : `${pen}.x = max(${pen}.x, ${floor});`;

/** WGSL for the contact basis of normal `n` (an expression) in a module with `params` bound. */
export const contactBasis = (n: string): string => (UP_AWARE_CONTACT_BASIS ? `contactBasis(${n}, params.up.xyz)` : `orthonormal(${n})`);

// A native contact and its staged twin can arrive with identical anchors and normals but get
// different reductions of dot(n, d). Accumulate all three rows in x, y, z order in both kernels.
// WGSL allows fma to round twice. This shares the evaluation order, without requiring a device feature.
export const CONTACT_PROJECTION_WGSL = /* wgsl */ `
fn contactProjection(basis: mat3x3f, d: vec3f) -> vec3f {
  let axis = transpose(basis);
  return fma(axis[2], vec3f(d.z), fma(axis[1], vec3f(d.y), axis[0] * d.x));
}
`;

const CONTACT_BASIS_WGSL = /* wgsl */ `
/** Contact basis rows (n, t1, t2): orthonormal() with up's largest component as its z (layout.ts UP_AWARE_CONTACT_BASIS). */
fn contactBasis(n: vec3f, up: vec3f) -> mat3x3f {
  let u = abs(up);
  if (u.z >= u.x && u.z >= u.y) { return orthonormal(n); }
  if (u.y >= u.x) {
    // y up: (x, y, z) -> (z, x, y), and back
    let b = orthonormal(n.zxy);
    return mat3x3f(n, b[1].yzx, b[2].yzx);
  }
  // x up: (x, y, z) -> (y, z, x), and back
  let b = orthonormal(n.yzx);
  return mat3x3f(n, b[1].zxy, b[2].zxy);
}
`;

export const PRELUDE_3D = /* wgsl */ `
${LIFECYCLE_FLAGS_WGSL}
// Shared by every 3D module (avbd3d/gpu/layout.ts)
${CORE_WGSL}
const T_JOINT = ${T_JOINT};
const T_SPRING = ${T_SPRING};

const PENALTY_MIN = 1.0;
const PENALTY_MAX = 1e10;
// Least LDLᵀ pivot of the primal solve, relative to its diagonal (wgsl-solve.ts finishBody)
const PIVOT_FLOOR = 1e-5;
const STICK_THRESH = 0.00001;

const SHAPE_SPHERE = ${SHAPE_SPHERE}.0;
const SHAPE_SAIL = ${SHAPE_SAIL}.0;
const SHAPE_HULL = ${SHAPE_HULL}.0;
const STICK_BIT = ${STICK_BIT}u;
const C_MANIFOLDS = ${C_MANIFOLDS}u;
const C_PREV_MANIFOLDS = ${C_PREV_MANIFOLDS}u;
const C_CLASHING_COLORS = ${C_CLASHING_COLORS}u;
/** Feature key of every contact involving a sphere (one contact per pair). */
const SPHERE_FEATURE = ${SPHERE_FEATURE}u;
// SDF contact on a rolling analytic body (sphere..torus): evaluate lever arms at the step-start
// rotation, like SPHERE_FEATURE. Ordinary SDF ids stay below it; built-in features never set it.
const SDF_ROLLING_BIT = ${SDF_ROLLING_BIT}u;

const FLAG_MATCH_NEAREST = ${FLAG_MATCH_NEAREST}u;
const FLAG_FACE_BIAS = ${FLAG_FACE_BIAS}u;
const FLAG_REUSE_CONTACTS = ${FLAG_REUSE_CONTACTS}u;
const FLAG_START_AT_REST = ${FLAG_START_AT_REST}u;
const FLAG_MASS_PENALTY = ${FLAG_MASS_PENALTY}u;
const FLAG_REUSE_MANIFOLDS = ${FLAG_REUSE_MANIFOLDS}u;
const FLAG_SPARSE_COLORS = ${FLAG_SPARSE_COLORS}u;
const SPARSE_COLOR_START = ${SPARSE_COLOR_START}u;
const REST_SPEED = ${REST_SPEED};
const NEAREST_FRACTION = ${NEAREST_FRACTION};

struct Body {
  pos: vec4f,          // xyz, w: friction
  rot: vec4f,          // orientation quaternion (x, y, z, w)
  initialPos: vec4f,   // xyz: pose at the start of the step (x-); w: numeric DIRTY=1 / DISABLED=2 / COLD=4
  initialRot: vec4f,
  size: vec4f,         // full widths, w: mass (0 = static)
  moment: vec4f,       // principal moments, w: bounding radius
  inertialPos: vec4f,  // inertial target y, w: step it last moved from its reference pose (u32)
  inertialRot: vec4f,
  vel: vec4f,          // xyz, w: previous step's velocity along up (adaptive warm start)
  angVel: vec4f,       // xyz, w: shape (SHAPE_BOX, SHAPE_SPHERE, SHAPE_SAIL, or SHAPE_HULL + hull offset)
}

struct Joint {
  penLin: vec4f,  // xyz, w: linear stiffness (>= HARD: hard); spring: its stiffness
  penAng: vec4f,  // xyz, w: angular stiffness
  lamLin: vec4f,  // xyz, w: fracture threshold on |lamAng| (negative: on |lamLin| too)
  lamAng: vec4f,  // xyz, w: torque arm
  c0Lin: vec4f,   // C(x-)
  c0Ang: vec4f,   // xyz: C(x-), w: yield threshold on |lamAng| (BIG: never yields)
  rA: vec4f,      // xyz: anchor on A (world point when A is the world), w: spring rest length
  rB: vec4f,      // xyz: anchor on B, w: bend limit in radians (BIG: a plastic joint never breaks on it)
  rest: vec4f,    // the relative rotation the angle lock holds: rotB = rotA·rest (quaternion x, y, z, w)
  restStart: vec4f, // the rest it was made with: its bend is the turn from this to rest
}

struct Manifold {
  ids: vec4u,     // bodyA, bodyB (A > B), first contact, count | generation step << 4
  geo: vec4f,     // normal (B to A), friction
}

fn pairCount(m: Manifold) -> u32 {
  return m.ids.w & 15u;
}

struct Contact {
  rA: vec3f,      // body-local anchors
  key: u32,       // feature | STICK_BIT
  rB: vec3f,
  c0x: f32,       // C(x-) in the pair's basis, including the collision margin
  pen: vec3f,     // normal, tangent, tangent
  c0y: f32,
  lam: vec3f,
  c0z: f32,
}

struct Params {
  dt: f32,
  gravity: f32,         // acceleration along up (m/s², negative: down)
  betaLin: f32,
  betaAng: f32,
  gamma: f32,
  alpha: f32,
  flags: u32,
  bodyCount: u32,
  jointCount: u32,
  colorCap: u32,
  cellSize: f32,
  tableMask: u32,
  maxSmallRadius: f32,
  largeCount: u32,
  noCollideCount: u32,
  pairCapacity: u32,
  contactCapacity: u32,
  hashMask: u32,
  adjFillOffset: u32,
  adjListOffset: u32,
  gridCursorOffset: u32,
  gridSortedOffset: u32,
  gridCellOffset: u32,
  stateBOffset: u32,
  colorHistOffset: u32,
  colorStartOffset: u32,
  colorGroups: u32,
  colorBodiesOffset: u32,
  rounds: u32,
  manifoldCapacity: u32,
  step: u32,           // steps since the solver was created (from 1)
  primalLanes: u32,    // bytes 0-2: log2 of the colour sizes from which 1, 2, 4 lanes per body suffice
  wind: vec4f,         // xyz: wind velocity (m/s), w: air pressure coefficient ½ρC_d
  gust: f32,           // gust strength (fraction of the wind)
  contactMargin: f32,  // normal contact overlap allowed (m): GpuParams3D.contactMargin
  pad0: f32,
  pad1: f32,
  up: vec4f,           // xyz: which way is up (unit)
  fineGrid: vec4f,     // x: fine cell size, y: fine radius threshold, z: coarse movers present
}

fn qmul(a: vec4f, b: vec4f) -> vec4f {
  return vec4f(
    a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y,
    a.w * b.y - a.x * b.z + a.y * b.w + a.z * b.x,
    a.w * b.z + a.x * b.y - a.y * b.x + a.z * b.w,
    a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z);
}

fn qconj(q: vec4f) -> vec4f {
  return vec4f(-q.xyz, q.w);
}

/** The demo's quat - quat: 2·vec(a·b⁻¹), a small-angle rotation vector. */
fn qsub(a: vec4f, b: vec4f) -> vec3f {
  return qmul(a, qconj(b) / dot(b, b)).xyz * 2.0;
}

/** The demo's quat + float3: integrate a rotation vector, normalize(a + (v, 0)·a·½). */
fn qadd(a: vec4f, v: vec3f) -> vec4f {
  return normalize(a + qmul(vec4f(v, 0.0), a) * 0.5);
}

fn qrotate(q: vec4f, v: vec3f) -> vec3f {
  let t = cross(q.xyz, v) * 2.0;
  return v + t * q.w + cross(q.xyz, t);
}

/** Contact basis rows (n, t1, t2), as maths.h orthonormal(). */
fn orthonormal(n: vec3f) -> mat3x3f {
  var t1 = select(vec3f(0.0, -n.z, n.y), vec3f(-n.y, n.x, 0.0), abs(n.x) > abs(n.z));
  t1 = normalize(t1);
  // Columns of the WGSL matrix are the basis rows
  return mat3x3f(n, t1, cross(n, t1));
}
${UP_AWARE_CONTACT_BASIS ? CONTACT_BASIS_WGSL : ''}`;

/** 3D record accessors for the shared topology kernels (../../core/wgsl-topology.ts). */
export const TOPOLOGY_ACCESSORS_3D = /* wgsl */ `
${BODY_LIFECYCLE_WGSL}
alias TopoItem = Manifold;

// SDF pairs have multiple one-point manifolds; atomic export slots are not stable.
@group(0) @binding(8) var<storage, read> contactPoints: array<Contact>;
fn topoSecondary(i: u32) -> u32 {
  let m=contacts[i];
  if((m.ids.w&15u)==0u) { return 0u; }
  return contactPoints[m.ids.z].key & ~STICK_BIT;
}

fn topoCount() -> u32 {
  return min(atomicLoad(&counters[C_MANIFOLDS]), params.manifoldCapacity);
}

fn dynamicBody(i: i32) -> bool {
  return i >= 0 && bodies[i].size.w > 0.0 && bodyEnabled(u32(i));
}

/** A joint or spring takes part unless disabled (fracture, released drag): stiffness zeroed. */
fn jointActive(j: u32) -> bool {
  let k = joints[j];
  return info[j].x != T_NONE && (k.penLin.w != 0.0 || k.penAng.w != 0.0)
    && (info[j].y < 0 || bodyEnabled(u32(info[j].y))) && bodyEnabled(u32(info[j].z));
}
`;

/**
 * Threads per body in one colour's primal (primalLanes): big colours fill the GPU with one
 * thread per body, smaller ones split each body's contacts over 2, 4 or 8 threads, since a
 * small colour's time is the longest chain of dependent loads (the body with most contacts).
 */
export const PRIMAL_LANES_WGSL = /* wgsl */ `
fn lanesFor(bodies: u32) -> u32 {
  let rule = params.primalLanes;
  if (bodies >= (1u << (rule & 255u))) { return 1u; }
  if (bodies >= (1u << ((rule >> 8u) & 255u))) { return 2u; }
  if (bodies >= (1u << ((rule >> 16u) & 255u))) { return 4u; }
  return 8u;
}

fn colorThreads(bodies: u32) -> u32 {
  return bodies * lanesFor(bodies);
}
`;

/** Indirect-argument items for the shared args kernels: contact pairs, lanes per body. */
export const ARGS_ITEMS_3D = {
  counter: 'C_MANIFOLDS',
  prevCounter: 'C_PREV_MANIFOLDS',
  capacity: 'params.manifoldCapacity',
  colorThreads: PRIMAL_LANES_WGSL,
};

/** The body state fields a host may patch (GpuSolver3D.patchBody), in upload order. */
export const bodyFields = ['position', 'rotation', 'velocity', 'angularVelocity'] as const;
export type BodyField = typeof bodyFields[number];
