// The 3D solver's buffers as data (docs/SOLVER_SPLIT.md §1, §5): one row per buffer GpuSolver3D
// makes, with its GPU label, record layout, the capacities it is sized from, its one size
// formula, usage, ping-pong and growth behaviour, which stages touch it and whether it is a
// stable surface. Pure: no GPU calls (GpuSolver3D.buffers() hands out the live handles). The
// solver and storage-budget.ts both size from these rows, so the byte arithmetic exists once;
// tests/buffer-descriptor.test.ts holds every allocation the solver makes to a row.

import { ARGS_WORDS, COLOR_WG, COUNTER_WORDS, C_CLASHES, C_CONTACTS, C_NUM_COLORS, C_OVERFLOW, C_PAIRS, C_PREV_CONTACTS, MAX_COLORS, PASS_STRIDE, PHASES } from '../../core/gpu-layout.ts';
import { bufferLabels, bufferUsage, f32, i32, pow2AtLeast, record, scanBytes, u32, type BufferAccess, type BufferSpec as CoreBufferSpec, type BufferUsageKind, type RecordField, type RecordLayout, type SolverStage } from '../../core/buffer-spec.ts';
import { STANDARD_CONTACT_FEATURE_MASK, STANDARD_SENSOR_BIT } from './sensor-preparation.ts';
import {
  FLAG_DEEPEST_BOX_WITNESS, FLAG_FACE_BIAS, FLAG_MASS_PENALTY, FLAG_MATCH_NEAREST, FLAG_REUSE_CONTACTS, FLAG_REUSE_MANIFOLDS, FLAG_SPARSE_COLORS, FLAG_START_AT_REST,
  SDF_ROLLING_BIT, STICK_BIT,
  J_HINGE_ANGLE, J_HINGE_ANGULAR_VELOCITY, J_HINGE_AXIS, J_HINGE_LIMIT_LAMBDA, J_HINGE_LIMIT_PENALTY, J_HINGE_LOWER, J_HINGE_MOTOR_LAMBDA,
  J_HINGE_MOTOR_MAX_TORQUE, J_HINGE_MOTOR_PENALTY, J_HINGE_MOTOR_SPEED, J_HINGE_UPPER,
  J_SLIDER_AXIS, J_SLIDER_LIMIT_LAMBDA, J_SLIDER_LIMIT_PENALTY, J_SLIDER_LOWER, J_SLIDER_MOTOR_LAMBDA, J_SLIDER_MOTOR_MAX_FORCE, J_SLIDER_MOTOR_PENALTY,
  J_SLIDER_MOTOR_TARGET, J_SLIDER_POSITION, J_SLIDER_UPPER, J_SLIDER_VELOCITY,
  J_ST_FRAME, J_ST_SWING, J_ST_SWING_LAMBDA, J_ST_SWING_PENALTY, J_ST_SWING_Y, J_ST_SWING_Z, J_ST_TWIST, J_ST_TWIST_LAMBDA, J_ST_TWIST_LOWER,
  J_ST_TWIST_PENALTY, J_ST_TWIST_UPPER,
  A_ANGULAR_DAMPING, A_GRAVITY_SCALE, A_LINEAR_DAMPING, BODY_AUX_FLOATS, BODY_FLOATS,
  B_ANGVEL, B_INERTIAL_POS, B_INERTIAL_ROT, B_INITIAL_POS, B_INITIAL_ROT, B_MOMENT, B_POS, B_ROT, B_SIZE, B_VEL,
  CONTACT_WORDS, C_CLASHING_COLORS, C_HELD_STEPS, C_MANIFOLDS, C_OVERFLOW_STEPS, C_PREV_MANIFOLDS, C_STEP_HELD, C_TAIL_BODIES,
  JOINT_FLOATS, J_C0_ANG, J_C0_LIN, J_LAM_ANG, J_LAM_LIN, J_PEN_ANG, J_PEN_LIN, J_RA, J_RB, J_REST, J_REST_START,
  J_DIST_C0, J_DIST_LAMBDA, J_DIST_LIMIT, J_DIST_LIMIT_PENALTY, J_DIST_PENALTY, J_DIST_REST, J_DIST_STIFFNESS,
  K_LAM, K_PEN, K_RA, K_RB, MANIFOLD_WORDS, M_GEO, M_IDS, PARAM_WORDS,
  TARGET_FLOATS, TARGET_LINK_WORDS, TG_POS, TG_PREV_POS, TG_PREV_ROT, TG_ROT, TL_IDS, TL_LOCAL, TL_LOCAL_ROT,
} from './layout.ts';

/**
 * What a buffer's size is computed from. `scannedBodies` is the block range the adjacency scan
 * covers: every slot with fixed storage, else the block slots when the bindings were last made.
 * `particles` is the particle region's slots (GpuSolver3D.particleCapacity), inside `bodies`;
 * absent (as on every solver without one) it is 0. `targets` is the kinematic target records
 * (GpuSolverOptions.maxTargets) and `targetLinks` the link records; absent (as on every solver
 * without targets) both are 0 and neither buffer is made.
 */
export interface BufferCapacities3D {
  readonly bodies: number;
  readonly joints: number;
  readonly pairs: number;
  readonly contacts: number;
  readonly manifolds: number;
  readonly hullVec4s: number;
  readonly staticWords: number;
  readonly passEntries: number;
  readonly scannedBodies: number;
  readonly particles?: number;
  readonly targets?: number;
  readonly targetLinks?: number;
  /**
   * Adjacency entries a joint slot may make: 4 once a solver holds bending elements (T_BEND, four
   * particles a record; STE-3653 D3-3), else absent (2).
   */
  readonly jointArity?: number;
  /** Counter block length. particleCcd adds two counts. ccdDynamic reserves those slots and one grid reach mask. */
  readonly counterWords?: number;
  /** Adjacency entries a manifold may make: 4 with mesh contact (a vertex and three triangle corners; STE-3691), else absent (2). */
  readonly manifoldArity?: number;
  /** Mesh contact candidates the pairs buffer holds past its pairs (meshPairRegion; STE-3691), else absent (0). */
  readonly meshCandidates?: number;
}

/** vec2u entries of the pairs buffer past its pairs that `candidates` mesh contact candidates take: a (count, capacity) header and three a candidate (./wgsl-mesh-contact.ts). */
export const meshPairRegion = (candidates = 0): number => (candidates > 0 ? 1 + 3 * candidates : 0);
export type CapacityName = keyof BufferCapacities3D;

export type { BufferAccess, BufferUsageKind, RecordField, RecordLayout, SolverStage };
/** One row of SOLVER_BUFFERS_3D (the shared shape is core/buffer-spec.ts). */
export interface BufferSpec extends CoreBufferSpec<BufferCapacities3D, CapacityName> {}

export { bufferLabels, bufferUsage, scanBytes };

/** Spatial-hash cells: a power of two at least twice the bodies. */
export const gridTableSize = (bodies: number): number => pow2AtLeast(2 * bodies);
/** Manifold-hash slots: a power of two at least twice the manifolds (load factor at most 1/2). */
export const manifoldHashSize = (manifolds: number): number => pow2AtLeast(2 * manifolds);
/** Bytes of a body buffer for `bodies` slots (a caller's own must be at least this). */
export const bodyBytes = (bodies: number): number => Math.max(bodies, 1) * BODY_FLOATS * 4;
/** Workgroups of the colour bucketing kernels. */
export const colorGroups = (bodies: number): number => Math.ceil(bodies / COLOR_WG);
/** Timestamps a profiled step writes: a begin and end per phase. */
export const TIMESTAMPS = 2 * PHASES.length;

/** Elements of each of the solver's prefix scans. */
export const scanElements = {
  gridScan: (c: BufferCapacities3D) => gridTableSize(c.bodies) + 1,
  adjacencyScan: (c: BufferCapacities3D) => c.scannedBodies + 1,
  colorScan: (c: BufferCapacities3D) => MAX_COLORS * colorGroups(c.bodies) + 1,
} as const;


/** Body records (struct Body in PRELUDE_3D). */
export const BODY_RECORD = record(BODY_FLOATS, {
  pos: f32(B_POS), rot: f32(B_ROT), initialPos: f32(B_INITIAL_POS), initialRot: f32(B_INITIAL_ROT), size: f32(B_SIZE),
  moment: f32(B_MOMENT), inertialPos: f32(B_INERTIAL_POS), inertialRot: f32(B_INERTIAL_ROT), vel: f32(B_VEL), angVel: f32(B_ANGVEL),
});
/** Joint and spring records (struct Joint). For T_JOINT, see layout.ts
 * J_YIELDED_THIS_STEP for the type-specific use of c0Lin.w. */
export const JOINT_RECORD = record(JOINT_FLOATS, {
  penLin: f32(J_PEN_LIN), penAng: f32(J_PEN_ANG), lamLin: f32(J_LAM_LIN), lamAng: f32(J_LAM_ANG), c0Lin: f32(J_C0_LIN),
  c0Ang: f32(J_C0_ANG), rA: f32(J_RA), rB: f32(J_RB), rest: f32(J_REST), restStart: f32(J_REST_START),
});
/**
 * A distance element's view of its joint record (type T_DISTANCE, layout.ts): single lanes, every
 * other word 0. Stiffness BIG (>= HARD) is a hard row with a multiplier, 0 is off. The strain-limit
 * fields (STE-3653, D3-2, additive) are 0 on an element without one.
 */
export const DISTANCE_RECORD = record(JOINT_FLOATS, {
  penalty: f32(J_DIST_PENALTY, 1), stiffness: f32(J_DIST_STIFFNESS, 1), lambda: f32(J_DIST_LAMBDA, 1), c0: f32(J_DIST_C0, 1),
  rA: f32(J_RA, 3), rest: f32(J_DIST_REST, 1), rB: f32(J_RB, 3),
  limit: f32(J_DIST_LIMIT, 1), limitPenalty: f32(J_DIST_LIMIT_PENALTY, 1),
});
/**
 * A hinge's view of its joint record (type T_HINGE, layout.ts): the joint's linear fields and torque
 * arm as JOINT_RECORD's, the off-axis rows in penAng/lamAng xy, and the free axis in single words.
 */
export const HINGE_RECORD = record(JOINT_FLOATS, {
  penLin: f32(J_PEN_LIN), offPenalty: f32(J_PEN_ANG, 2), limitPenalty: f32(J_HINGE_LIMIT_PENALTY, 1), offStiffness: f32(J_PEN_ANG + 3, 1),
  lamLin: f32(J_LAM_LIN), offLambda: f32(J_LAM_ANG, 2), limitLambda: f32(J_HINGE_LIMIT_LAMBDA, 1), torqueArm: f32(J_LAM_ANG + 3, 1),
  c0Lin: f32(J_C0_LIN, 3), motorLambda: f32(J_HINGE_MOTOR_LAMBDA, 1), motorPenalty: f32(J_HINGE_MOTOR_PENALTY, 1), motorSpeed: f32(J_HINGE_MOTOR_SPEED, 1),
  motorMaxTorque: f32(J_HINGE_MOTOR_MAX_TORQUE, 1), angle: f32(J_HINGE_ANGLE, 1), rA: f32(J_RA, 3), lower: f32(J_HINGE_LOWER, 1),
  rB: f32(J_RB, 3), upper: f32(J_HINGE_UPPER, 1), rest: f32(J_REST), axis: f32(J_HINGE_AXIS, 3), angularVelocity: f32(J_HINGE_ANGULAR_VELOCITY, 1),
});
/**
 * A swing-twist limited ball joint's view of its joint record (type T_SWING_TWIST, layout.ts,
 * STE-3697): the joint's linear fields and torque arm as JOINT_RECORD's, the limit rows in
 * penAng/lamAng x (swing) and y (twist), and the limits and angles in single words.
 */
export const SWING_TWIST_RECORD = record(JOINT_FLOATS, {
  penLin: f32(J_PEN_LIN), swingPenalty: f32(J_ST_SWING_PENALTY, 1), twistPenalty: f32(J_ST_TWIST_PENALTY, 1), limitStiffness: f32(J_PEN_ANG + 3, 1),
  lamLin: f32(J_LAM_LIN), swingLambda: f32(J_ST_SWING_LAMBDA, 1), twistLambda: f32(J_ST_TWIST_LAMBDA, 1), torqueArm: f32(J_LAM_ANG + 3, 1),
  c0Lin: f32(J_C0_LIN, 3), swingY: f32(J_ST_SWING_Y, 1), swingZ: f32(J_ST_SWING_Z, 1), swing: f32(J_ST_SWING, 1), twist: f32(J_ST_TWIST, 1),
  rA: f32(J_RA, 3), twistLower: f32(J_ST_TWIST_LOWER, 1), rB: f32(J_RB, 3), twistUpper: f32(J_ST_TWIST_UPPER, 1), rest: f32(J_REST), frame: f32(J_ST_FRAME),
});
/**
 * A slider's view of its joint record (type T_SLIDER, layout.ts, STE-3339): the angle lock's fields and torque arm as
 * JOINT_RECORD has them, the across rows and the limit in the linear lanes, the motor in c0Lin's.
 */
export const SLIDER_RECORD = record(JOINT_FLOATS, {
  acrossPenalty: f32(J_PEN_LIN, 2), limitPenalty: f32(J_SLIDER_LIMIT_PENALTY, 1), acrossStiffness: f32(J_PEN_LIN + 3, 1), penAng: f32(J_PEN_ANG),
  acrossLambda: f32(J_LAM_LIN, 2), limitLambda: f32(J_SLIDER_LIMIT_LAMBDA, 1), fracture: f32(J_LAM_LIN + 3, 1), lamAng: f32(J_LAM_ANG, 3), torqueArm: f32(J_LAM_ANG + 3, 1),
  motorPenalty: f32(J_SLIDER_MOTOR_PENALTY, 1), motorTarget: f32(J_SLIDER_MOTOR_TARGET, 1), motorMaxForce: f32(J_SLIDER_MOTOR_MAX_FORCE, 1), motorLambda: f32(J_SLIDER_MOTOR_LAMBDA, 1),
  c0Ang: f32(J_C0_ANG, 3), position: f32(J_SLIDER_POSITION, 1), rA: f32(J_RA, 3), lower: f32(J_SLIDER_LOWER, 1), rB: f32(J_RB, 3), upper: f32(J_SLIDER_UPPER, 1),
  rest: f32(J_REST), axis: f32(J_SLIDER_AXIS, 3), velocity: f32(J_SLIDER_VELOCITY, 1),
});

/** Per joint slot: type (T_NONE, T_JOINT, T_SPRING, T_DISTANCE, T_HINGE, T_SWING_TWIST, T_SLIDER), bodyA (-1: the world), bodyB, world-anchor metadata. */
export const JOINT_INFO_RECORD = record(4, { type: i32(0), bodyA: i32(1), bodyB: i32(2), metadata: i32(3) });
/** Contact pairs (struct Manifold): ids = bodyA, bodyB (A > B), first contact, count (low 4 bits) | step << 4; geo = normal B to A, friction. */
export const MANIFOLD_RECORD = record(MANIFOLD_WORDS, { ids: u32(M_IDS, 4), geo: f32(M_GEO) });
/** Contact points (struct Contact), stored consecutively per manifold. */
export const CONTACT_RECORD = record(CONTACT_WORDS, {
  rA: f32(K_RA, 3), key: u32(K_RA + 3), rB: f32(K_RB, 3), c0x: f32(K_RB + 3, 1),
  pen: f32(K_PEN, 3), c0y: f32(K_PEN + 3, 1), lam: f32(K_LAM, 3), c0z: f32(K_LAM + 3, 1),
});
/** The counter block (atomic u32). */
export const COUNTER_RECORD = record(COUNTER_WORDS, {
  pairs: u32(C_PAIRS), contacts: u32(C_CONTACTS), prevContacts: u32(C_PREV_CONTACTS), overflow: u32(C_OVERFLOW),
  clashes: u32(C_CLASHES), numColors: u32(C_NUM_COLORS), manifolds: u32(C_MANIFOLDS), prevManifolds: u32(C_PREV_MANIFOLDS),
  tailBodies: u32(C_TAIL_BODIES), clashingColors: u32(C_CLASHING_COLORS, 2),
  // Overflow guard (overflow-guard.ts): steps that overflowed and were held since creation, and whether this one is
  overflowSteps: u32(C_OVERFLOW_STEPS), heldSteps: u32(C_HELD_STEPS), stepHeld: u32(C_STEP_HELD),
});
/** Kinematic targets (layout.ts TARGET_FLOATS): the frame's previous and current pose; prevPos.w the flags, pos.w the scalar lane (unused until D7). */
export const TARGET_RECORD = record(TARGET_FLOATS, { prevPos: f32(TG_PREV_POS), prevRot: f32(TG_PREV_ROT), pos: f32(TG_POS), rot: f32(TG_ROT) });
/** What each link drives (layout.ts TARGET_LINK_WORDS): kind (0 free, LINK_ATTACHMENT, LINK_BODY, LINK_PARTICLE), target, item slot; the pose in the target's frame. */
export const TARGET_LINK_RECORD = record(TARGET_LINK_WORDS, { kind: i32(TL_IDS), target: i32(TL_IDS + 1), item: i32(TL_IDS + 2), local: f32(TL_LOCAL, 3), localRot: f32(TL_LOCAL_ROT) });
/** Per body: the collision groups it is in and the groups it collides with. */
export const FILTER_RECORD = record(2, { groups: u32(0), collidesWith: u32(1) });
/** Per body: the private aux record (docs/BODY_AUX_DESIGN.md). */
export const BODY_AUX_RECORD = record(BODY_AUX_FLOATS, { gravityScale: f32(A_GRAVITY_SCALE, 1), linearDamping: f32(A_LINEAR_DAMPING, 1), angularDamping: f32(A_ANGULAR_DAMPING, 1), reserved: f32(3, 1) });
/** Per body: the pose contact reuse compares against (struct RefPose in wgsl-collision.ts). */
export const REF_POSE_RECORD = record(8, { pos: f32(0), rot: f32(4) });
/** Broadphase pairs (bodyA > bodyB). */
export const PAIR_RECORD = record(2, { a: u32(0), b: u32(1) });
/** The Params uniform (struct Params), one for every module. */
export const PARAMS_RECORD = record(PARAM_WORDS, {
  dt: f32(0, 1), gravity: f32(1, 1), betaLin: f32(2, 1), betaAng: f32(3, 1), gamma: f32(4, 1), alpha: f32(5, 1),
  flags: u32(6), bodyCount: u32(7), jointCount: u32(8), colorCap: u32(9), cellSize: f32(10, 1), tableMask: u32(11),
  maxSmallRadius: f32(12, 1), largeCount: u32(13), noCollideCount: u32(14), pairCapacity: u32(15), contactCapacity: u32(16),
  hashMask: u32(17), adjFillOffset: u32(18), adjListOffset: u32(19), gridCursorOffset: u32(20), gridSortedOffset: u32(21),
  gridCellOffset: u32(22), stateBOffset: u32(23), colorHistOffset: u32(24), colorStartOffset: u32(25), colorGroups: u32(26),
  colorBodiesOffset: u32(27), rounds: u32(28), manifoldCapacity: u32(29), step: u32(30), primalLanes: u32(31),
  wind: f32(32), gust: f32(36, 1), contactMargin: f32(37, 1), pad0: f32(38, 1), pad1: f32(39, 1), up: f32(40), fineGrid: f32(44),
});

const spec = (s: BufferSpec): BufferSpec => Object.freeze({ ...s, capacity: Object.freeze([...s.capacity]), access: Object.freeze({ ...s.access }) });
const scan = (name: keyof typeof scanElements, capacity: CapacityName[], stage: SolverStage, replacedOnGrowth: boolean, note: string): BufferSpec =>
  spec({ name, label: 'scan sums', capacity, bytes: (c) => scanBytes(scanElements[name](c)), usage: 'scan', pingPong: false, replacedOnGrowth, access: { [stage]: 'write' }, stability: 'internal', note });

/** Every buffer GpuSolver3D makes, keyed by name, in the order an adaptive solver first makes them (docs/SOLVER_SPLIT.md §1). */
export const SOLVER_BUFFERS_3D = Object.freeze({
  bodies: spec({
    name: 'bodies', label: 'bodies 3d', record: BODY_RECORD, capacity: ['bodies'], bytes: (c) => bodyBytes(c.bodies),
    usage: 'storage', pingPong: false, replacedOnGrowth: false, access: { host: 'write', collision: 'write', topology: 'read', solve: 'write' }, stability: 'stable',
    note: 'May be the caller\'s (GpuSolverOptions.bodyBuffer): then not made, and not destroyed, by the solver. Since version 2 a slot may hold a particle '
      + '(angVel.w = SHAPE_PARTICLE, -1): rigid bodies are slots 0 to bodyCount, particles particleBase to particleBase + particleCount (buffers()).',
  }),
  filters: spec({
    name: 'filters', label: 'collision filters', record: FILTER_RECORD, capacity: ['bodies'], bytes: (c) => Math.max(c.bodies, 1) * 8,
    usage: 'storage', pingPong: false, replacedOnGrowth: false, access: { host: 'write', collision: 'read' }, stability: 'stable',
  }),
  bodyAux: spec({
    name: 'bodyAux', label: 'body aux', record: BODY_AUX_RECORD, capacity: ['bodies'], bytes: (c) => Math.max(c.bodies, 1) * BODY_AUX_FLOATS * 4,
    usage: 'storage', pingPong: false, replacedOnGrowth: false, access: { host: 'write', collision: 'read', solve: 'read' }, stability: 'internal',
  }),
  grid: spec({
    name: 'grid', label: 'grid 3d', capacity: ['bodies'], bytes: (c) => (2 * gridTableSize(c.bodies) + 1 + 4 * c.bodies) * 4,
    usage: 'storage', pingPong: false, replacedOnGrowth: false, access: { collision: 'write' }, stability: 'internal',
    note: 'u32: cell heads and cursors (2 × table + 1), then sorted bodies and their cells (4 per body); offsets in Params.',
  }),
  counters: spec({
    name: 'counters', label: 'counters', record: COUNTER_RECORD, capacity: ['counterWords'], bytes: (c) => (c.counterWords ?? COUNTER_WORDS) * 4,
    usage: 'storage', pingPong: false, replacedOnGrowth: false, access: { host: 'write', collision: 'atomic', topology: 'atomic', solve: 'read' }, stability: 'stable',
  }),
  args: spec({
    name: 'args', label: 'indirect args', capacity: ['particles'], bytes: (c) => (ARGS_WORDS + 3 + (c.particles ? 3 * MAX_COLORS : 0)) * 4,
    usage: 'storage+indirect', pingPong: false, replacedOnGrowth: false, access: { collision: 'write', topology: 'write', solve: 'read' }, stability: 'internal',
    note: 'Indirect dispatch triples (core/gpu-layout.ts IA_*), written only by the args kernels; a particle solver\'s per-colour particle triples follow (layout.ts IA_PCOLOR).',
  }),
  colors: spec({
    name: 'colors', label: 'colours', capacity: ['bodies'], bytes: (c) => (3 * c.bodies + 65 + MAX_COLORS * colorGroups(c.bodies) + 1) * 4,
    usage: 'storage', pingPong: false, replacedOnGrowth: false, access: { host: 'write', topology: 'write', solve: 'read' }, stability: 'internal',
    note: 'u32 regions (offsets in Params): colours and state per body, colour starts, histogram, sorted bodies.',
  }),
  params: spec({
    name: 'params', label: 'params 3d', record: PARAMS_RECORD, capacity: [], bytes: () => PARAM_WORDS * 4,
    usage: 'uniform', pingPong: false, replacedOnGrowth: false, access: { host: 'write', collision: 'read', topology: 'read', solve: 'read' }, stability: 'internal',
  }),
  refs: spec({
    name: 'refs', label: 'reference poses', record: REF_POSE_RECORD, capacity: ['bodies'], bytes: (c) => c.bodies * 32,
    usage: 'storage', pingPong: false, replacedOnGrowth: false, access: { collision: 'write' }, stability: 'internal',
  }),
  hulls: spec({
    name: 'hulls', label: 'hulls', capacity: ['hullVec4s'], bytes: (c) => c.hullVec4s * 16,
    usage: 'storage', pingPong: false, replacedOnGrowth: true, access: { host: 'write', collision: 'read' }, stability: 'stable',
    note: 'vec4 records of variable size, laid out in wgsl-hull.ts; contents copied on growth.',
  }),
  timingResolve: spec({
    name: 'timingResolve', label: '', capacity: [], bytes: () => TIMESTAMPS * 8,
    usage: 'query-resolve', pingPong: false, replacedOnGrowth: false, access: {}, stability: 'internal', note: 'Only with the timestamp-query feature.',
  }),
  timingRead: spec({
    name: 'timingRead', label: '', capacity: [], bytes: () => TIMESTAMPS * 8,
    usage: 'map-read', pingPong: false, replacedOnGrowth: false, access: { host: 'read' }, stability: 'internal', note: 'Only with the timestamp-query feature.',
  }),
  gridScan: scan('gridScan', ['bodies'], 'collision', false, 'Over the grid\'s cell counts.'),
  colorScan: scan('colorScan', ['bodies'], 'topology', false, 'Over the colour histogram.'),
  targets: spec({
    name: 'targets', label: 'targets', record: TARGET_RECORD, capacity: ['targets'], bytes: (c) => (c.targets ?? 0) * TARGET_FLOATS * 4,
    usage: 'storage', pingPong: false, replacedOnGrowth: false, access: { host: 'write', solve: 'read' }, stability: 'stable',
    note: 'Only with GpuSolverOptions.maxTargets > 0 (buffers().targets is null otherwise). Written by the host (writeTargets) or a pass of the '
      + 'application\'s own, between steps; read only by the target pre-passes (applyTargets, moveTargetAnchors); never read back, never replaced.',
  }),
  targetLinks: spec({
    name: 'targetLinks', label: 'target links', record: TARGET_LINK_RECORD, capacity: ['targetLinks'], bytes: (c) => (c.targetLinks ?? 0) * TARGET_LINK_WORDS * 4,
    usage: 'storage', pingPong: false, replacedOnGrowth: true, access: { host: 'write', solve: 'read' }, stability: 'internal',
    note: 'Only with targets. Written by the host only (linkTarget, unlinkTarget); doubled as links are added, its records written again from the host copy.',
  }),
  joints: spec({
    name: 'joints', label: 'joints 3d', record: JOINT_RECORD, capacity: ['joints'], bytes: (c) => Math.max(c.joints, 1) * JOINT_FLOATS * 4,
    usage: 'storage', pingPong: false, replacedOnGrowth: true, access: { host: 'write', collision: 'read', topology: 'read', solve: 'write' }, stability: 'stable',
    note: 'Contents copied on growth.',
  }),
  jointInfo: spec({
    name: 'jointInfo', label: 'joint info', record: JOINT_INFO_RECORD, capacity: ['joints'], bytes: (c) => Math.max(c.joints, 1) * 16,
    usage: 'storage', pingPong: false, replacedOnGrowth: true, access: { host: 'write', topology: 'read', solve: 'read' }, stability: 'stable',
    note: 'Written by the host only; replaced with joints.',
  }),
  pairs: spec({
    name: 'pairs', label: 'pairs', record: PAIR_RECORD, capacity: ['pairs', 'meshCandidates'], bytes: (c) => (c.pairs + meshPairRegion(c.meshCandidates)) * 8,
    usage: 'storage', pingPong: false, replacedOnGrowth: true, access: { collision: 'write' }, stability: 'internal', note: 'Not copied on growth.',
  }),
  manifoldHash: spec({
    name: 'manifoldHash', label: 'manifold hash', capacity: ['manifolds'], bytes: (c) => manifoldHashSize(c.manifolds) * 4,
    usage: 'storage', pingPong: false, replacedOnGrowth: true, access: { collision: 'atomic' }, stability: 'internal',
  }),
  contacts: spec({
    name: 'contacts', label: 'contacts 3d', record: CONTACT_RECORD, capacity: ['contacts'], bytes: (c) => c.contacts * CONTACT_WORDS * 4,
    usage: 'storage', pingPong: true, replacedOnGrowth: true, access: { host: 'write', collision: 'write', topology: 'read', solve: 'write' }, stability: 'stable',
    note: 'A step writes half `parity` and reads last step\'s from the other; both halves copied on growth.',
  }),
  manifolds: spec({
    name: 'manifolds', label: 'manifolds 3d', record: MANIFOLD_RECORD, capacity: ['manifolds'], bytes: (c) => c.manifolds * MANIFOLD_WORDS * 4,
    usage: 'storage', pingPong: true, replacedOnGrowth: true, access: { host: 'write', collision: 'write', topology: 'read', solve: 'read' }, stability: 'stable',
    note: 'Ping-pong with contacts; both halves copied on growth. A pair may name a particle slot (as its higher slot, ids.x) with a rigid body; never two particles.',
  }),
  adjacency: spec({
    name: 'adjacency', label: 'adjacency', capacity: ['bodies', 'joints', 'manifolds', 'jointArity', 'manifoldArity'], bytes: (c) => (2 * c.bodies + 1 + (c.jointArity ?? 2) * c.joints + (c.manifoldArity ?? 2) * c.manifolds) * 4,
    usage: 'storage', pingPong: false, replacedOnGrowth: true, access: { topology: 'write', solve: 'read' }, stability: 'internal',
    note: 'Made again whenever any bind group is (joint, contact, hull or statics growth).',
  }),
  adjacencyScan: scan('adjacencyScan', ['scannedBodies'], 'topology', true, 'Over the adjacency counts; made again with the adjacency.'),
  statics: spec({
    name: 'statics', label: 'statics', capacity: ['staticWords'], bytes: (c) => c.staticWords * 4,
    usage: 'storage', pingPong: false, replacedOnGrowth: true, access: { host: 'write', collision: 'read' }, stability: 'internal',
    note: 'u32: large bodies, then (hi, lo, joint slot) per no-collide entry. Fixed storage makes it once at its most.',
  }),
  pass: spec({
    name: 'pass', label: 'pass constants', capacity: ['passEntries'], bytes: (c) => c.passEntries * PASS_STRIDE,
    usage: 'uniform', pingPong: false, replacedOnGrowth: true, access: { host: 'write', solve: 'read' }, stability: 'internal',
    note: 'One PASS_STRIDE entry per colour plus one, bound with a dynamic offset.',
  }),
  readStaging: spec({
    name: 'readStaging', label: '', capacity: [], bytes: null,
    usage: 'map-read', pingPong: false, replacedOnGrowth: false, access: { host: 'read' }, stability: 'internal', note: 'One per readback, sized to it, destroyed after.',
  }),
} satisfies Record<string, BufferSpec>);
export type SolverBufferName3D = keyof typeof SOLVER_BUFFERS_3D;

/**
 * Version of the descriptor's shape and of GpuSolver3D.buffers(): bumped when a stable row, record
 * field or bit changes meaning. 2 (2026-12-03, docs/DEFORMABLES_DESIGN.md §9): a body slot may hold
 * a particle (shape code SHAPE_PARTICLE), and buffers() reports the particle region; a joint slot
 * may hold a type a version 1 reader does not know (T_DISTANCE since D1-4, DISTANCE_RECORD, which
 * left the version at 2: no version 2 field changed meaning). The targets and targetLinks rows
 * (D1-6) are additive and left it at 2: no existing row, field or bit changed meaning.
 * T_HINGE (STE-3336, HINGE_RECORD) is another joint type in the same stride, and left it at 2, as
 * does T_SWING_TWIST (STE-3697, SWING_TWIST_RECORD).
 */
export const BUFFER_DESCRIPTOR_VERSION = 2;

/** The two halves of a ping-pong pair as the last submitted step left them. */
export interface PingPong {
  /** What the step wrote: the next step's warm-start source. */
  readonly written: GPUBuffer;
  /** What the step read (the step before's contacts); the next step overwrites it. */
  readonly previous: GPUBuffer;
}

/**
 * GpuSolver3D.buffers(): the stable buffers the last submitted step used, for passes of your own
 * between steps. Records are SOLVER_BUFFERS_3D's. Rebuild bind groups over them when `generation`
 * changes (a listed buffer was replaced as it grew), and pick the contact half each step.
 */
export interface SolverBuffers3D {
  readonly version: number;
  /** Steps submitted (0 before the first). */
  readonly step: number;
  /** Increases by one each time any buffer below is replaced, and only then. */
  readonly generation: number;
  readonly bodies: GPUBuffer;
  readonly joints: GPUBuffer;
  readonly jointInfo: GPUBuffer;
  readonly counters: GPUBuffer;
  readonly contacts: PingPong;
  readonly manifolds: PingPong;
  readonly hulls: GPUBuffer;
  readonly filters: GPUBuffer;
  readonly capacities: BufferCapacities3D;
  /** First slot of the particle region in `bodies` (a multiple of 256); 0 with no region. */
  readonly particleBase: number;
  /** Particles in the region: slots particleBase to particleBase + particleCount. */
  readonly particleCount: number;
  /** Slots of the particle region (GpuSolverOptions.maxParticles); 0: none. */
  readonly particleCapacity: number;
  /**
   * The kinematic target records (TARGET_RECORD), null without targets (GpuSolverOptions.maxTargets
   * 0). Never replaced: not counted in `generation`. Writes of your own land before the next step's
   * target pre-passes; the solver never reads it back.
   */
  readonly targets: GPUBuffer | null;
  /** Target records (GpuSolverOptions.maxTargets); 0: none. */
  readonly targetCapacity: number;
}

/** Bits of one u32 word that callers and later changes must not reuse silently. */
export interface BitField {
  readonly name: string;
  readonly mask: number;
  readonly note: string;
}
const bits = (list: BitField[]): readonly BitField[] => Object.freeze(list.map((b) => Object.freeze(b)));

/**
 * The Params flag word (PARAMS_RECORD.fields.flags) as used on this branch, 2026-12-03 (layout.ts
 * FLAG_*): bits 0-7. A new flag takes the lowest free bit and is listed here. Bit 7
 * (FLAG_DEEPEST_BOX_WITNESS = 128) is taken by PR #70 (STE-3649), the next free bit after
 * main's 0-6.
 */
export const PARAMS_FLAG_BITS_3D = Object.freeze({
  word: PARAMS_RECORD.fields.flags.offset,
  bits: bits([
    { name: 'matchNearest', mask: FLAG_MATCH_NEAREST, note: 'Match contacts to last step\'s by nearest point.' },
    { name: 'faceBias', mask: FLAG_FACE_BIAS, note: 'Prefer face axes over edge axes.' },
    { name: 'reuseContacts', mask: FLAG_REUSE_CONTACTS, note: 'Keep a still pair\'s contact points.' },
    { name: 'startAtRest', mask: FLAG_START_AT_REST, note: 'Slow bodies start iterating from the step-start pose.' },
    { name: 'massPenalty', mask: FLAG_MASS_PENALTY, note: 'Normal penalty starts at the lighter body\'s m/dt².' },
    { name: 'sparseColors', mask: FLAG_SPARSE_COLORS, note: 'Colours from SPARSE_COLOR_START run as one sparse tail.' },
    { name: 'reuseManifolds', mask: FLAG_REUSE_MANIFOLDS, note: 'This step reuses last step\'s manifolds instead of detecting.' },
    { name: 'deepestBoxWitness', mask: FLAG_DEEPEST_BOX_WITNESS, note: 'Protect the deepest fresh box-face contact from a retained sticking anchor (opt-in).' },
  ]),
});

/**
 * The contact key word (CONTACT_RECORD.fields.key) as used on main, 2026-12-03. Built-in
 * narrowphase features use bits 0-25: the axis kind in bits 24-25 (face of A, face of B, edge;
 * 3 << 24 is every sphere contact), the reference face or axis in 16-23, and incident face, axis
 * or edge indices in 0-15. SDF point ids are another namespace: bits 0-28, vertex and support
 * contacts also 27 and 30 (layout.ts). With `deepestBoxWitness` on (PR #70, STE-3649) the built-in
 * narrowphase also sets bit 7 (BOX_DEPTH_WITNESS_FEATURE = 128) inside the incident-index byte, on one
 * face contact per manifold; it is part of `feature`, not a separate field. Capsule contacts (STE-3340,
 * only in a solver that has had a capsule: ref/capsule.ts) other than capsule–sphere and
 * capsule–particle, which are SPHERE_FEATURE, set `sdfRolling` (bit 29) with the sphere tag 3 << 24
 * and their own low bits (16-63: capsule–box face, edge and point; 64-66: capsule–capsule), so the
 * solve evaluates them at the step-start rotation. Cylinder treads also set bit 29. Against a box (STE-4406)
 * they use the sphere tag with 0x1000 plus the signed face × 2 and endpoint. Against mesh and heightfield
 * triangles (STE-4471) they keep the triangle id above the five feature bits, with bits 3–4 for the tread
 * point and bits 0–2 for the face or edge. Convex supports (STE-4474) use twice the face index, 128 for a
 * second tread or 256 + twice the edge index, plus the endpoint. Compound keys keep the 0x1000
 * marker and the low nine bits under kind 3, alongside both child ids. CCD sphere impacts also carry bit 29.
 * With CCD on (2026-12-04, STE-3732) built-in contacts may also carry bit 30, CCD_IMPACT_BIT (wgsl-ccd.ts): a closed
 * contact of a sweeping pair in the step that stopped it, warm-started at λ 0 the next step. CCD refuses SDF backends,
 * whose ids use the bit. Like the compound bits 27-28, it is not listed below.
 */
export const CONTACT_KEY_BITS_3D = bits([
  { name: 'feature', mask: STANDARD_CONTACT_FEATURE_MASK, note: 'Built-in feature id (bits 0-25).' },
  { name: 'standardSensor', mask: STANDARD_SENSOR_BIT, note: 'Built-in contacts only, with native sensors or sensorProof on; an SDF id bit otherwise.' },
  { name: 'sdfRolling', mask: SDF_ROLLING_BIT, note: 'Use step-start lever arms for rolling SDF bodies, capsule contacts, cylinder treads and CCD sphere impacts.' },
  { name: 'stick', mask: STICK_BIT, note: 'Static friction held last step.' },
]);
