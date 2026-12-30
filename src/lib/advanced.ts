// three-avbd/advanced: below the World, for custom compute passes over the bodies (World.solver,
// its buffers and parameters) and the layout of the body and joint records. No stability
// promise while the package is 0.x.

export { GpuSolver3D, gpuParams3D, REF_UP } from '../avbd3d/gpu/solver.ts';
// What a GpuSolver3D is built from: a reference solver holding the starting bodies (z-up, as the
// paper's demo: set params.up after for y), and its bodies (boxes; spheres through `sphere`;
// particles, solved in GpuSolver3D's particle region: see GpuSolverOptions.maxParticles)
export { Solver } from '../avbd3d/ref/solver.ts';
export { Rigid, Particle } from '../avbd3d/ref/body.ts';
export { sphere, hull } from '../avbd3d/shapes.ts';
// A thin box marked as a sail: params.windSpeed / windAngle push on its local z faces (STE-3750); its angVel.w is SHAPE_SAIL
export { sail } from '../avbd3d/shapes.ts';
// Hull shapes for `hull` bodies (convexHull is also on the main entry)
export { convexHull, hullFromTriangles, MAX_HULL_VERTICES, type HullShape } from '../avbd3d/hull.ts';
export type { GpuStepOptions, GpuParams3D, GpuSolverOptions, GpuCounters3D, GpuContact, GpuIslands3D, JointSpec, HingeSpec, SwingTwistSpec, SliderSpec, SliderDrive } from '../avbd3d/gpu/solver.ts';
// The reference hinge (STE-3336) a GpuSolver3D is built from, as Joint is (not in the demo)
export { Hinge } from '../avbd3d/ref/hinge.ts';
// The reference slider (STE-3339), as Hinge
export { Slider } from '../avbd3d/ref/slider.ts';
// The reference swing-twist limited ball joint (STE-3697) and its joint frame helper, as Hinge
export { SwingTwist, swingTwistFrame } from '../avbd3d/ref/swing-twist.ts';
// What GpuSolver3D.linkTarget drives, and where in the target's frame
export type { TargetItem, TargetOffset, SkinInfluence } from '../avbd3d/gpu/targets.ts';
// A joint record read back (GpuSolver3D.readJoints) decoded: the forces it carries, whether it
// broke, the rest it holds and how far it has bent
export { decodeJoint, type JointState } from '../avbd3d/gpu/joints.ts';
// A hinge's record read back: its angle, rate, whether a limit holds it and its motor's torque
export { decodeHinge, type HingeState } from '../avbd3d/gpu/joints.ts';
// A swing-twist joint's record read back: its swing, twist and whether a limit holds it
export { decodeSwingTwist, type SwingTwistState } from '../avbd3d/gpu/joints.ts';
// A slider's record read back: its slide, rate, whether a limit holds it and its motor's force
export { decodeSlider, type SliderState } from '../avbd3d/gpu/joints.ts';
export {
  BODY_FLOATS, BODY_DIRTY, BODY_DISABLED, BODY_COLD, LIFECYCLE_ABI_VERSION,
  B_POS,
  B_ROT,
  // The step-start pose (2026-12-05, STE-3757, added deliberately): written at every step's start, see layout.ts
  B_INITIAL_POS,
  B_INITIAL_ROT,
  B_SIZE,
  B_VEL,
  B_ANGVEL,
  B_MOMENT,
  // angVel.w (B_ANGVEL + 3) of a particle's record, in the particle region from
  // GpuSolver3D.particleBase (buffers().particleBase): skip it when reading bodies as rigid ones
  SHAPE_PARTICLE,
  // angVel.w of a rigid body marked with `sail` (2; STE-3750)
  SHAPE_SAIL,
  // Joint records: JOINT_FLOATS (40 since 0.3, 32 before) strides the buffer, and these are field
  // offsets in it, each field documented in layout.ts
  JOINT_FLOATS,
  WORLD_ANCHOR_METADATA_VERSION, WORLD_ANCHOR_LEGACY, WORLD_ANCHOR_INERTIAL_HARD,
  J_PEN_LIN,
  J_PEN_ANG,
  J_LAM_LIN,
  J_LAM_ANG,
  J_RA,
  J_RB,
  J_REST,
  J_REST_START,
  J_YIELD,
  J_BREAK_BEND,
  // A fixed joint's pull threshold (N; rA.w, above 0 only when set: STE-3338, wgsl-joint-pull.ts)
  J_PULL,
  // Joint-table types in joint info's first word, and the distance element's single-lane fields
  // in the same 40-float record (layout.ts T_DISTANCE; DISTANCE_RECORD below)
  T_JOINT, T_SPRING, T_DISTANCE,
  J_DIST_PENALTY, J_DIST_STIFFNESS, J_DIST_LAMBDA, J_DIST_C0, J_DIST_REST,
  // Its opt-in strain limit in lane y of the same record (STE-3653, D3-2; 0 without one)
  J_DIST_LIMIT, J_DIST_LIMIT_PENALTY,
  // The hinge's fields in the same 40-float record (layout.ts T_HINGE; HINGE_RECORD below)
  T_HINGE, J_HINGE_LIMIT_PENALTY, J_HINGE_LIMIT_LAMBDA, J_HINGE_MOTOR_LAMBDA, J_HINGE_MOTOR_PENALTY, J_HINGE_MOTOR_SPEED,
  J_HINGE_MOTOR_MAX_TORQUE, J_HINGE_ANGLE, J_HINGE_LOWER, J_HINGE_UPPER, J_HINGE_AXIS, J_HINGE_ANGULAR_VELOCITY,
  // A slider's fields in the same record (layout.ts T_SLIDER; SLIDER_RECORD below)
  T_SLIDER, J_SLIDER_LIMIT_PENALTY, J_SLIDER_LIMIT_LAMBDA, J_SLIDER_MOTOR_PENALTY, J_SLIDER_MOTOR_TARGET, J_SLIDER_MOTOR_MAX_FORCE, J_SLIDER_MOTOR_LAMBDA,
  J_SLIDER_POSITION, J_SLIDER_LOWER, J_SLIDER_UPPER, J_SLIDER_AXIS, J_SLIDER_VELOCITY,
  // A swing-twist limited ball joint's fields in the same record (layout.ts T_SWING_TWIST; SWING_TWIST_RECORD below)
  T_SWING_TWIST, J_ST_SWING_PENALTY, J_ST_TWIST_PENALTY, J_ST_SWING_LAMBDA, J_ST_TWIST_LAMBDA, J_ST_SWING_Y, J_ST_SWING_Z, J_ST_SWING, J_ST_TWIST,
  J_ST_TWIST_LOWER, J_ST_TWIST_UPPER, J_ST_FRAME,
  // Kinematic target records (buffers().targets, written by GpuSolver3D.writeTargets or a pass of
  // your own): TARGET_FLOATS strides the buffer, these are field offsets and the flag values
  // (layout.ts TARGET_FLOATS); the link kinds GpuSolver3D.linkTarget makes, and (2026-12-03, D2-3)
  // linkSkin's head and influence kinds and its most influences
  TARGET_FLOATS, TG_PREV_POS, TG_PREV_ROT, TG_POS, TG_ROT, TARGET_VALID, TARGET_TELEPORT, LINK_ATTACHMENT, LINK_BODY, LINK_PARTICLE,
  LINK_SKINNED_PIN, LINK_SKINNED_ANCHOR, LINK_INFLUENCE, SKIN_INFLUENCES,
} from '../avbd3d/gpu/layout.ts';
// The contact and manifold records and the solver counters a GpuSolver3D reads back
// (readContactList and readCounters decode them; these are for reading the raw buffers in your
// own readback or compute pass): record strides and field offsets, in 32-bit words
export { CONTACT_WORDS, K_RA, K_RB, K_PEN, K_LAM, STICK_BIT, MANIFOLD_WORDS, M_IDS, M_GEO, C_MANIFOLDS, C_PREV_MANIFOLDS, C_TAIL_BODIES } from '../avbd3d/gpu/layout.ts';
export { C_PAIRS, C_CONTACTS, C_PREV_CONTACTS, C_OVERFLOW, C_CLASHES, C_NUM_COLORS, COUNTER_WORDS, NO_COLOR } from '../core/gpu-layout.ts';

// Standard native contact metadata only. SDF point IDs occupy bit26 and use another namespace.
export { STANDARD_CONTACT_METADATA_VERSION, STANDARD_CONTACT_FEATURE_MASK, STANDARD_SENSOR_BIT } from '../avbd3d/gpu/sensor-preparation.ts';

// The solver's buffers as data (docs/SOLVER_SPLIT.md): one row per buffer, its record fields,
// size formula, usage, ping-pong and growth, and whether it is stable. GpuSolver3D.buffers()
// returns the live handles of the stable ones, with a `generation` that changes only when one is
// replaced. Added beside the names above (none of which change), versioned by BUFFER_DESCRIPTOR_VERSION.
export {
  BUFFER_DESCRIPTOR_VERSION, SOLVER_BUFFERS_3D, bufferLabels, PARAMS_FLAG_BITS_3D, CONTACT_KEY_BITS_3D,
  BODY_RECORD, JOINT_RECORD, DISTANCE_RECORD, HINGE_RECORD, SWING_TWIST_RECORD, SLIDER_RECORD, JOINT_INFO_RECORD, CONTACT_RECORD, MANIFOLD_RECORD, COUNTER_RECORD, FILTER_RECORD,
  TARGET_RECORD, TARGET_LINK_RECORD,
  type BufferSpec, type BufferCapacities3D, type BufferUsageKind, type BufferAccess, type SolverStage, type RecordLayout, type RecordField,
  type SolverBuffers3D, type PingPong, type BitField, type SolverBufferName3D,
} from '../avbd3d/gpu/buffer-descriptor.ts';
