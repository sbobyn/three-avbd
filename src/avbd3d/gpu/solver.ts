// WebGPU host code for the 3D AVBD solver. Same step structure as the 2D solver
// (../../avbd2d/gpu/solver.ts), whose colouring, adjacency, indirect-argument and prefix-scan
// kernels it shares:
//
//   clears → beginFrame → hashInsert(prev contacts) → grid count / scan / scatter → pairs
//   → narrowphase (+ warm start) → adjacency (degree / scan / fill)
//   → colouring (compact, mark, rounds, count, scan, scatter) → joint and body warm start
//   → iterations × (primal per colour, dual) → velocities
//   → island labels (opt-in diagnostic, GpuSolverOptions.islands: ./islands.ts)
//   → island sleeping (opt-in, GpuSolverOptions.sleep: ./sleeping.ts), its wake passes before
//     collision and its criterion and parking after the solve
//
// Scenes are built with the 3D CPU reference (../ref) and loaded from it. The host keeps what
// the CPU owns: body shapes (broadphase configuration), joint endpoints and no-collide pairs.

import { makeArgsWGSL, ARGS_WORDS, BIG, C_CLASHES, C_CONTACTS, C_PREV_CONTACTS, C_NUM_COLORS, C_OVERFLOW, C_PAIRS, COLOR_WG, COUNTER_WORDS, IA_COLOR, MAX_COLORS, NO_COLOR, T_NONE, WORKGROUP_SIZE } from '../../core/gpu-layout.ts';
import { checkWorldAnchorPolicy, checkWorldAnchorCoordinates, worldAnchorFloor, type WorldAnchorPolicy, type WorldAnchorMaterial } from './world-anchor-policy.ts';
import { C_PREV_MANIFOLDS, HULL_VERTEX_CONTACTS, SOLID_HEIGHTFIELDS, WORLD_ANCHOR_INERTIAL_HARD } from './layout.ts';
import type { BodyField } from './layout.ts';
import { planBlocks, type BlockPlan } from './block-plan.ts';
import { type GpuCounters, PHASES, type StepProfile } from '../../core/gpu-layout.ts';
import { makeTopologyWGSL, PARTICLE_BUCKET_WGSL } from '../../core/wgsl-topology.ts';
import { TopologyStage } from '../../core/topology-stage.ts';
import { RestitutionStage } from './restitution.ts';
import { checkRestitutionCombine, type RestitutionCombine } from '../ref/restitution.ts';
import { SolveStage3D, type SolveInput } from './solve-stage.ts';
import type { InitialPipelines } from '../../core/initial-pipelines.ts';
import { CollisionStage3D, type CollisionInput } from './collision-stage.ts';
import { PENALTY_MAX, type Rigid } from '../ref/body.ts';
import { DistanceConstraint, IgnoreCollision, Joint, Spring } from '../ref/forces.ts';
import { Hinge } from '../ref/hinge.ts';
import { Slider } from '../ref/slider.ts';
import { Aero } from '../ref/aero.ts';
import { TetElement } from '../ref/tet.ts';
import { CosseratRod } from '../ref/rod.ts';
import { QuadraticBending } from '../ref/bending.ts';
import { SwingTwist } from '../ref/swing-twist.ts';
import { Manifold } from '../ref/manifold.ts';
import { EdgeEdgeContact, MeshPairContact, VertexTriangleContact } from '../ref/self-contact.ts';
import { defaultParams, type Solver, type SolverParams } from '../ref/solver.ts';
import {
  BODY_DIRTY, BODY_DISABLED, BODY_COLD, ARGS_ITEMS_3D, B_ANGVEL, B_INERTIAL_POS, B_INERTIAL_ROT, B_INITIAL_POS, B_INITIAL_ROT, B_MOMENT, B_POS, B_ROT, B_SIZE, B_VEL, BODY_FLOATS,
  C_CLASHING_COLORS, C_HELD_STEPS, C_MANIFOLDS, C_OVERFLOW_STEPS, C_STEP_HELD, C_TAIL_BODIES, CONTACT_WORDS, FLAG_DEEPEST_BOX_WITNESS, FLAG_FACE_BIAS, FLAG_SPARSE_COLORS, FLAG_MASS_PENALTY, FLAG_MATCH_NEAREST, FLAG_REUSE_CONTACTS, FLAG_REUSE_MANIFOLDS, FLAG_START_AT_REST, J_C0_ANG, J_C0_LIN, J_LAM_ANG, K_LAM, K_PEN, K_RA, K_RB, M_GEO, MANIFOLD_WORDS, SDF_ROLLING_BIT, SPARSE_COLOR_START, STICK_BIT,
  J_AERO_DRAG, J_AERO_ENDS, J_TET_B0, J_TET_B1, J_TET_B2, J_TET_DAMPING, J_TET_E1, J_TET_E2, J_TET_E3, J_TET_ENDS, J_TET_LAMBDA, J_TET_MU, J_TET_ON, J_TET_VOLUME, T_TET, J_ROD_KBT_NEXT, J_ROD_KBT_PREV, J_ROD_KSS, J_ROD_LENGTH, J_ROD_LINKS, J_ROD_ON, J_ROD_Q, J_ROD_REST_NEXT, J_ROD_REST_PREV, T_ROD, J_BEND_C, J_BEND_DAMPING, J_BEND_ENDS, J_BEND_K, J_BEND_PENALTY, J_BEND_STIFFNESS, J_BREAK_BEND, J_DIST_C0, J_DIST_DAMPING, J_DIST_LAMBDA, J_DIST_LIMIT, J_DIST_LIMIT_PENALTY, J_DIST_PENALTY, J_DIST_REST, J_DIST_STIFFNESS, J_LAM_LIN, J_PEN_ANG, J_PEN_LIN, J_PULL, J_RA, J_RB, J_REST, J_REST_START, J_YIELD, JOINT_FLOATS, PARAM_WORDS, PRELUDE_3D, SHAPE_BOX, SHAPE_CAPSULE, SHAPE_HULL, SHAPE_PARTICLE, SHAPE_SAIL, SHAPE_SPHERE, T_AERO, T_BEND, T_DISTANCE, T_JOINT, T_SPRING,
  T_SWING_TWIST, J_ST_FRAME, J_ST_SWING, J_ST_SWING_LAMBDA, J_ST_SWING_PENALTY, J_ST_SWING_Y, J_ST_SWING_Z, J_ST_TWIST, J_ST_TWIST_LAMBDA, J_ST_TWIST_LOWER, J_ST_TWIST_PENALTY, J_ST_TWIST_UPPER,
  T_SLIDER, J_SLIDER_AXIS, J_SLIDER_LIMIT_LAMBDA, J_SLIDER_LIMIT_PENALTY, J_SLIDER_LOWER, J_SLIDER_MOTOR_PENALTY, J_SLIDER_MOTOR_TARGET, J_SLIDER_POSITION, J_SLIDER_UPPER, J_SLIDER_VELOCITY,
  T_HINGE, J_HINGE_ANGLE, J_HINGE_AXIS, J_HINGE_LIMIT_LAMBDA, J_HINGE_LIMIT_PENALTY, J_HINGE_LOWER, J_HINGE_MOTOR_LAMBDA, J_HINGE_MOTOR_MAX_TORQUE, J_HINGE_MOTOR_PENALTY, J_HINGE_MOTOR_SPEED, J_HINGE_UPPER, J_HINGE_ANGULAR_VELOCITY,
  IA_PCOLOR,
  TOPOLOGY_ACCESSORS_3D, A_ANGULAR_DAMPING, A_GRAVITY_SCALE, A_LINEAR_DAMPING, BODY_AUX_DEFAULT, BODY_AUX_FLOATS,
} from './layout.ts';
import { geometryOf, hullOf, isSail, isSphere, type HullShape } from '../shapes.ts';
import { isCapsule } from '../ref/capsule.ts';
import { childRolls, isCompound, type CompoundShape } from '../ref/compound.ts';
import { COMPOUND_CHILD_MASK, compoundContactFeature, compoundKey } from './compound-keys.ts';
import { rotate, vec3 } from '../ref/math.ts';
import { solveBodyAuxWGSL, sensorProofSolveWGSL, solveWGSLFor, type DistanceCode } from './wgsl-solve.ts';
import { checkJointTuning, tuneJointsWGSL, type JointTuning } from './wgsl-joint-tuning.ts';
import { checkDeepContacts, deepContactsWGSL, type DeepContacts } from './wgsl-deep-contacts.ts';
import { clashParallelWGSL } from './wgsl-clash-parallel.ts';
import { stepStartArmsWGSL } from './wgsl-step-start-arms.ts';
import { limitSolveWGSL } from './wgsl-strain-limit.ts';
import { servoSolveWGSL, servoWords } from './wgsl-hinge-servo.ts';
import { sliderSolveWGSL } from './wgsl-slider.ts';
import { pullSolveWGSL } from './wgsl-joint-pull.ts';
import { aeroTopologyWGSL } from './wgsl-aero.ts';
import { tetTopologyWGSL } from './wgsl-tet.ts';
import { bendSolveWGSL, bendTopologyWGSL } from './wgsl-bending.ts';
import { MESH_BIT, MESH_EDGE_BIT, MESH_INDEX_MASK, MESH_SIDE_BIT, type MeshPad, meshSolveWGSL, meshTopologyWGSL } from './wgsl-mesh-contact.ts';
import { meshEdges, MeshContactStage3D, type MeshContactCounters, type MeshContactMesh, type MeshEdgeMode } from './mesh-contact-stage.ts';
import { bodyFrameInertiaWGSL } from './wgsl-body-inertia.ts';
import { exactSpinWGSL } from './wgsl-exact-spin.ts';
import { ccdInertOpenRowsWGSL } from './wgsl-ccd-inert.ts';
import { frictionPenaltyResetWGSL } from './wgsl-friction-reset.ts';
import { sharedFrictionPenaltyWGSL } from './wgsl-shared-friction.ts';
import { stickByForceSolveWGSL, stickSlipLimitWGSL } from './wgsl-stick-by-force.ts';
import { gyroscopicMidpointWGSL } from './wgsl-gyroscopic-midpoint.ts';
import { rotationImpact, rotationSolveWGSL } from './wgsl-ccd-rotation.ts';
import { CCD_IMPACT_BIT } from './wgsl-ccd.ts';
import { DYNAMIC_CCD_WORDS } from './wgsl-ccd-dynamic.ts';
import { type PositionPrecision, positionPrecisionWGSL } from './wgsl-position-precision.ts';
import { checkStability, type SolveStability, stabilityWGSL } from './wgsl-stability.ts';
import { checkRigidMarginFraction, rigidSolveWGSL } from './wgsl-rigid-margin.ts';
import { checkParticleMarginFraction, checkParticlePairMarginFraction } from './wgsl-particle-margin.ts';
import { C_PCCD_CAPPED, C_PCCD_REACH, PCCD_COUNTER_WORDS } from './wgsl-particle-ccd.ts';
import { fineLevel, largestSmall } from './radii.ts';
import { estimateOverlaps } from './overlap-estimate.ts';
import { unitScale, type WorldUnits } from './units.ts';
import { IGNORE_SLOT, type NoCollideEntry, NoCollideTable } from './no-collide.ts';
import { type FixedStoragePlan, hullVec4s as hullSize, StorageCapacityError } from './storage-budget.ts';
import { compoundRecordVec4s, GEOMETRY_OFFSET_LIMIT, GeometryAllocator, geometryShapeCode, packCompoundShape } from './geometry-buffer.ts';
import { C_GEOMETRY_PAIRS, C_STAGED, OVERFLOW_GEOMETRY } from './layout.ts';
import { STAGED_MASK } from './wgsl-geometry.ts';
import { bodyBytes, BUFFER_DESCRIPTOR_VERSION, type SolverBuffers3D } from './buffer-descriptor.ts';
import { SolverStorage3D } from './solver-storage.ts';
import { OverflowGuard3D, type OverflowGuardMode } from './overflow-guard.ts';
import { itemName, TargetStage3D, type SkinInfluence, type TargetItem, type TargetOffset } from './targets.ts';
import { STANDARD_SENSOR_BIT } from './sensor-preparation.ts';
import { IslandStage3D, ISLAND_NONE } from './islands.ts';
import { CcdTurnStage3D } from './ccd-turn.ts';
import { checkSleepParams, H_AWAKE, H_DROPPED, H_FELL, H_MOVERS, H_PARK_C, H_PARK_M, H_PARK_OVERFLOW, H_RESTORE_OVERFLOW, H_RESTORED, H_RETRIES, H_SKIPPED, H_SLEEPING, H_STORE, H_WOKE, HEADER_WORDS, R_ALLOW, R_COLD, R_FORBID, R_KEEP_MASS, R_PROBE, R_RESET, R_WAKE, S_SLEEPING, SleepStage3D, sleepArrays, type GpuSleep3D, type SleepDirect, type GpuSleepParams } from './sleeping.ts';
export type { GpuSleep3D, GpuSleepParams } from './sleeping.ts';
import type { SleepParams } from '../ref/sleep.ts';
import { checkFrictionCombine, type FrictionCombine } from '../ref/friction-combine.ts';

export { PHASES, type StepProfile };

/**
 * GpuSolver3D.patchBody's options form (2026-12-05, STE-3757): the positional flags by name. Each is what the
 * positional parameter it names was; an omitted one takes that parameter's default.
 */
export interface PatchBodyOptions {
  /** The positional `fixed` (default false): the mass or fixedness changed, so also write mass and moments and
   * refresh radii and colour. */
  mass?: boolean;
  /** The positional `marker` (default true): the body's contacts start afresh next step (sets the dirty lifecycle
   * flag, so the next collision keeps no contact history for it). */
  freshContacts?: boolean;
  /** The positional `writeStart` (default true): a patched position or rotation is also written as the step-start
   * pose (a teleport); false for the end of a motion the solver performed. */
  writeStart?: boolean;
}

/** Options for an explicitly managed substep sequence. */
export interface GpuStepOptions {
  /**
   * Retain the previous substep's contact set; refresh separation and warm-start values.
   * Default false. Detect normally on the first substep of EVERY frame. New impacts and
   * changed normals are not discovered until the next detecting step (this is not CCD).
   */
  reuseManifolds?: boolean;
  /**
   * With kinematic targets (GpuSolverOptions.maxTargets): how far through the frame this step
   * ends, from 0 (the targets' previous poses) to 1 (the poses writeTargets wrote last), default 1.
   * Linked items follow the target's pose there (positions lerped, rotations slerped); a frame of
   * n steps passes (k + 1) / n to step k. Checked, and otherwise ignored, without targets. Driven
   * bodies move, so a step that reuses manifolds does not see them arrive (World.step detects
   * whenever a body is moved).
   */
  targetFraction?: number;
  /**
   * Couple a velocity response to one discrete rigid step. Detection and colouring run once.
   * Each trial starts with the same bodies and warm contact points. Only the last solve sticks.
   * Requires fixed storage, built-in collision and solve, no joints, CCD, sensors or timing.
   *
   * Encode synchronously into the supplied pass. before may set kinematic velocities only
   * (the contact geometry is already built). after may sample this trial's bodies and
   * buffers().manifolds.previous, return kinematics to rest and write external state.
   * Do not end the pass, submit or re-enter the solver. Provide dedicated COPY_SRC |
   * COPY_DST scratch of contactTrialBytes bytes. It stays caller-owned. Indices start at 0.
   */
  contactTrials?: {
    count: number;
    scratch: GPUBuffer;
    before(pass: GPUComputePassEncoder, index: number): void;
    after(pass: GPUComputePassEncoder, index: number): void;
  };
}

export interface GpuCounters3D extends GpuCounters {
  /** Broadphase pairs from the last detecting step, retained during manifold reuse. */
  pairs: number;
  /** Active bodies in the colour tail, for the dispatch scheduling hint. */
  tailBodies?: number;
  /** Contact pairs (manifolds) written by the last step. */
  manifolds: number;
  /** With an overflow guard (GpuSolverOptions.overflowGuard): steps that overflowed contact storage, since creation. */
  overflowSteps?: number;
  /** With a holding guard: of those, steps held (bodies and joints left as found). */
  heldSteps?: number;
  /**
   * With overflowGuard 'rewind': 1 when the step this readback followed was held, else 0. Its
   * `manifolds` and `contacts` are then what it found where no storage upstream overflowed, a
   * bound otherwise (and `overflow` leaves out the bits below an upstream overflow, which depend
   * on thread timing); `clashes` and `colors` are 0.
   */
  stepHeld?: number;
  /** A solver with static meshes (hasGeometry; STE-3343 WC-4): geometry pairs the last detecting step found. */
  geometryPairs?: number;
  /** With static meshes: manifolds geometryContacts staged (wanted, if more than the staging buffer holds). */
  staged?: number;
  /**
   * With static meshes: truncated geometry work, not an overflow (wgsl-geometry.ts): bit 0, a pair met more than
   * GEOMETRY_TRIANGLE_CAP triangles; bit 1, more than GEOMETRY_SLOTS normals; bit 2, a BVH walk flag.
   */
  geometryTruncated?: number;
  /**
   * With CCD compiled, 1 if the regular grid walk was capped in the last detecting step, else 0.
   * Longer rigid translations can still be handled directly (wgsl-ccd-dynamic.ts).
   */
  ccdReachCapped?: number;
  /**
   * With GpuSolverOptions.particleCcd (STE-3728, wgsl-particle-ccd.ts), cumulative since creation: probes whose sweep
   * reached past PCCD_TUBE tube layers and was cut short, and padded, still-apart pairs dropped past PCCD_CAP a probe.
   */
  particleCcdReachCapped?: number;
  particleCcdCapped?: number;
}

/**
 * Island labels as read back (GpuSolver3D.readIslands; GpuSolverOptions.islands), an opt-in
 * diagnostic (docs/SLEEPING_AND_DISPATCH_DESIGN.md §4.2, S1).
 */
export interface GpuIslands3D {
  /** The step the labels were made at (GpuSolver3D steps since creation, from 1); 0: none yet. */
  step: number;
  /**
   * Per block slot (rigid bodies, then with particles the empty slots and the particle region, as
   * `blockSlots` at that step): the smallest slot of the body's island, or 0xffffffff for a slot in
   * no island (fixed, kinematic, disabled or empty). Two bodies share a label exactly when the
   * step's constraints between dynamic bodies (active joints, springs and distance elements, and
   * contact manifolds) connect them.
   */
  labels: Uint32Array;
  /** Islands: distinct labels other than 0xffffffff. */
  islands: number;
  /** Hooks retried after losing a compare-and-swap race (or failing spuriously) in that step: contention, not correctness. */
  retries: number;
}

/** One contact point as read back (`readContactList`). */
export interface GpuContact {
  /**
   * The pair's body slots, a > b. A particle's contact (D1-5) has the particle as `a`, at its slot
   * particleBase + k (particle k of readParticles), and its rigid partner as `b`; two particles never touch.
   */
  a: number;
  b: number;
  feature: number;
  stick: boolean;
  /** Predicted angular impact time as a fraction of the step, rounded to the nearest 1/511. */
  impactFraction?: number;
  /** Marks rolling surfaces and rigid CCD impact patches. Angular impacts use the moving face's frame. */
  rolling?: boolean;
  rA: number[];
  rB: number[];
  pen: number[];
  lam: number[];
  normal: number[];
}

/** A joint for `GpuSolver3D.appendJoints`. */
export interface JointSpec {
  /**
   * The two bodies (indices), joined at `rA` in a's frame and `rB` in b's. Each is the index of a
   * body the solver has (an integer below `bodyCount`): anything else is refused.
   */
  a: number;
  b: number;
  rA: ArrayLike<number>;
  rB: ArrayLike<number>;
  /** The angle lock's stiffness: rigid when left out, 0 a ball joint (free to turn). */
  angular?: number;
  /**
   * The force at which this joint breaks (|λ_ang|; with `linear`, |λ_lin| too), at least 0: the
   * sign is the solver's flag for `linear`, so a negative one is refused. Default: the call's.
   */
  fracture?: number;
  /** Whether it also breaks on its linear force: the negative threshold. Default: the call's. */
  linear?: boolean;
  /**
   * The relative rotation the angle lock holds, b's orientation in a's frame (x, y, z, w): it
   * holds rotB = rotA·rest, whatever the bodies' own frames. Default: the identity, which
   * holds the two rotations equal. Take it from the bodies as they are with `rest = rotA⁻¹·rotB`.
   * Not for a ball joint (`angular: 0`), which has no angle lock to hold it: refused.
   */
  rest?: ArrayLike<number>;
  /**
   * The angular force |λ_ang| past which a rigid angle lock yields (in the units of `fracture`):
   * in the dual update the bend becomes the new rest and the force it carries is cut back to this,
   * a perfectly plastic hinge, all on the GPU with no readback. The hinge then swings its load
   * with a torque of `yield` times the joint's torque arm. A force asked of it past `fracture`
   * breaks it instead; but one that gives is cut back to `yield` every iteration, so it seldom sees
   * that much (a `fracture` above `yield` catches only a sudden jump of the force): to have a load
   * that keeps bending a plastic joint tear it, limit its bend (`breakBend`), or break it on its
   * pull (`linear`: `fracture` is then in newtons for the pull).
   * Needs a rigid angle lock (leave `angular` out): a ball joint has none, and a finite stiffness is
   * a spring, not a hinge. Default: never yields.
   */
  yield?: number;
  /**
   * How far a plastic joint may bend before it breaks, an angle (rad, 0 to π): the turn from the
   * rest it started with (its `rest`, or none) to the one it holds now, which each yield moves. It
   * is tested when the joint yields, in the dual update (as is `fracture`, which a yielding joint
   * seldom reaches), so a load that keeps bending a hinge tears it once it has bent this far.
   * A bend is at most π, so a larger limit could never be reached and is refused (Infinity is
   * never). Needs a `yield`: a joint that cannot give cannot bend. Default: never.
   */
  breakBend?: number;
  /**
   * Opt-in (STE-3338, 2026-12-04): `fracture` as a torque (N·m), the same for any body size: the
   * threshold written is breakTorque / L (L the torque arm, J_LAM_ANG + 3, as written), so the joint
   * breaks when its angle lock carries this torque (|λ_ang|·L). Not with `fracture` (the same word)
   * or `linear` (the pull has its own threshold: `breakPull`), nor on a ball joint (no angle lock).
   */
  breakTorque?: number;
  /** Opt-in (STE-3338): `yield` as a torque (N·m): yieldTorque / L is written. Not with `yield` or `fracture` (force units). */
  yieldTorque?: number;
  /**
   * Opt-in (STE-3338, 2026-12-04): a pull threshold of its own (N, above 0; Infinity: none), apart from
   * `fracture` / `breakTorque`: the joint also breaks once |λ_lin|, the force holding its anchors
   * together, passes it, whatever size its bodies are. Written to J_PULL (rA.w); the first joint
   * with one compiles the pull variant of the solve module (enablePullThreshold, ./wgsl-joint-pull.ts).
   * With `yieldTorque` it is how a fixed joint bends at a torque, tears after bending (`breakBend`)
   * and tears on a pull, each in its own unit. A fixed joint only (leave `angular` out), and not with
   * `linear` (which puts the pull on the fracture word).
   */
  breakPull?: number;
  /**
   * Opt-in (STE-3664, 2026-12-04; absent: 0, as before): the penalty (N/m) the linear rows hold as placed,
   * from 0 to PENALTY_MAX, as the reference Joint's `initialPenalty`. The first step's warm start starts
   * them at γ times it instead of PENALTY_MIN (1 N/m), and they decay and ramp from there as any
   * penalty, so a joint placed under a hanging load catches it at once instead of letting it fall while
   * the ramp catches up; it is no stiffer later than the ramp makes it. Written by the host: no shader
   * change. A body made cold (enabled again or reset) restarts its joints at PENALTY_MIN, as before.
   */
  initialPenalty?: number;
}

/**
 * Throws (naming `what`) unless a spec's torque thresholds (STE-3338) are at least 0 and are not
 * mixed with what they replace: `breakTorque` with `fracture` or `linear`, `yieldTorque` with `yield`
 * or a force `fracture`; and unless a pull threshold `breakPull` is above 0 and not beside `linear`.
 */
export function checkTorqueThresholds(t: { fracture?: number; linear?: boolean; yield?: number; breakTorque?: number; yieldTorque?: number; breakPull?: number }, what: string): void {
  if (t.breakPull !== undefined) {
    if (!(t.breakPull > 0)) throw new Error(`${what}: breakPull is a force above 0 (N), not ${t.breakPull}`);
    if (t.linear) throw new Error(`${what}: breakPull and linear both limit the pull: give one`);
  }
  if (t.breakTorque !== undefined) {
    if (!(t.breakTorque >= 0)) throw new Error(`${what}: breakTorque is a torque of at least 0 (N·m), not ${t.breakTorque}`);
    if (t.fracture !== undefined) throw new Error(`${what}: breakTorque and a force threshold (breakForce / fracture) set the same limit: give one`);
    if (t.linear) throw new Error(`${what}: breakTorque cannot break on the pull too (breakOnPull / linear): the pull needs a threshold in newtons, and the record holds one threshold (a fixed joint takes one apart: breakForce with breakOnPull beside a torque threshold)`);
  }
  if (t.yieldTorque !== undefined) {
    if (!(t.yieldTorque >= 0)) throw new Error(`${what}: yieldTorque is a torque of at least 0 (N·m), not ${t.yieldTorque}`);
    if (t.yield !== undefined) throw new Error(`${what}: yieldTorque and a force yield (yieldForce / yield) set the same limit: give one`);
    if (t.fracture !== undefined) throw new Error(`${what}: yieldTorque with a force threshold (breakForce / fracture) mixes units: give breakTorque`);
  }
}

/** A threshold in N·m as the record's angular-force word: over the torque arm `L` (Infinity stays Infinity). */
const perArm = (torque: number, L: number): number => (torque === Infinity ? Infinity : torque / L);

/** A reference Joint with a pull threshold of its own (Joint.fracturePull; ./wgsl-joint-pull.ts). */
const pulledJoint = (f: unknown): boolean => f instanceof Joint && f.fracturePull < Infinity;

const finite = (x: number): number => (x === Infinity ? BIG : x === -Infinity ? -BIG : x);
const log2 = (x: number): number => Math.min(31, Math.max(0, Math.round(Math.log2(x))));

/** A joint's record before anything is set: it never breaks or yields, and its rest (and the one it starts from) is no turn. */
function freshJoint(o: Float32Array): void {
  o[J_LAM_LIN + 3] = BIG;
  o[J_YIELD] = BIG;
  o[J_BREAK_BEND] = BIG;
  o[J_REST + 3] = 1;
  o[J_REST_START + 3] = 1;
}

/** `q` (x, y, z, w) scaled to unit length, for a joint's rest; throws (naming `what`) unless it is four finite numbers, not all zero. */
export function unitRotation(q: ArrayLike<number>, what: string): [number, number, number, number] {
  const l = q.length === 4 ? Math.hypot(q[0], q[1], q[2], q[3]) : NaN;
  if (!(l > 0) || !Number.isFinite(l)) throw new Error(`${what}: a rotation is four finite numbers (x, y, z, w), not all zero`);
  return [q[0] / l, q[1] / l, q[2] / l, q[3] / l];
}

/**
 * Throws (naming `what`) unless `angle` can be a joint's bend limit: 0 to π radians, or Infinity
 * for never. A joint's bend is the angle of a turn, at most π, so a larger limit could never be
 * reached: it is refused rather than taken for never.
 */
export function checkBreakBend(angle: number, what: string): void {
  if (angle !== Infinity && !(angle >= 0 && angle <= Math.PI)) throw new Error(`${what}: breakBend is an angle from 0 to π (rad), not ${angle}`);
}

/** The reference's forces the joint table holds (T_JOINT, T_SPRING, T_DISTANCE, T_HINGE, T_SWING_TWIST, T_SLIDER, T_BEND, T_AERO), in creation order. */
/** A tet record's words (layout.ts T_TET) other than its ends: acting, D_m⁻¹'s rows, the rest edges, V₀, μ, λ. */
function writeTetWords(o: Float32Array, inverse: ArrayLike<number>, edges: ArrayLike<number>, volume: number, mu: number, lambda: number, damping: number): void {
  o[J_TET_ON] = 1;
  o[J_TET_DAMPING] = damping;
  for (let k = 0; k < 3; k++) {
    o[J_TET_B0 + k] = inverse[k];
    o[J_TET_B1 + k] = inverse[3 + k];
    o[J_TET_B2 + k] = inverse[6 + k];
    o[J_TET_E1 + k] = edges[k];
    o[J_TET_E2 + k] = edges[3 + k];
    o[J_TET_E3 + k] = edges[6 + k];
  }
  o[J_TET_VOLUME] = volume;
  o[J_TET_MU] = mu;
  o[J_TET_LAMBDA] = lambda;
}

type TableForce = Joint | Spring | DistanceConstraint | Hinge | SwingTwist | Slider | QuadraticBending | Aero | TetElement | CosseratRod;
const tableForce = (f: unknown): f is TableForce =>
  f instanceof Joint || f instanceof Spring || f instanceof DistanceConstraint || f instanceof Hinge || f instanceof SwingTwist || f instanceof Slider || f instanceof QuadraticBending || f instanceof Aero || f instanceof TetElement || f instanceof CosseratRod;

/**
 * A rod record's words (layout.ts T_ROD) other than its ends: orientation, rests, links (slots as floats, -1:
 * none), parity, length, stiffnesses, acting.
 */
export function writeRodWords(o: Float32Array, r: { q: ArrayLike<number>; restPrev: ArrayLike<number>; restNext: ArrayLike<number>; prev: number; next: number; parent: number; parity: number; length: number; kSS: number; kPrev: number; kNext: number; on: boolean }): void {
  o.set(r.q, J_ROD_Q);
  o.set(r.restPrev, J_ROD_REST_PREV);
  o.set(r.restNext, J_ROD_REST_NEXT);
  o[J_ROD_LINKS] = r.prev;
  o[J_ROD_LINKS + 1] = r.next;
  o[J_ROD_LINKS + 2] = r.parent;
  o[J_ROD_LINKS + 3] = r.parity;
  o[J_ROD_LENGTH] = r.length;
  o[J_ROD_KSS] = r.kSS;
  o[J_ROD_KBT_PREV] = r.kPrev;
  o[J_ROD_KBT_NEXT] = r.kNext;
  o[J_ROD_ON] = r.on ? 1 : 0;
}

/**
 * The distance-element code the solve module needs for `ref` (./wgsl-solve.ts DistanceCode): the
 * rigid primal compiles a distance row only when an element has a rigid endpoint.
 */
function distanceCode(ref: Solver): DistanceCode {
  const elements = ref.forces.filter((f) => f instanceof DistanceConstraint);
  if (!elements.length) return 'none';
  return elements.some((f) => (f.bodyA !== null && !f.bodyA.particle) || !f.bodyB.particle) ? 'rigid' : 'particles';
}

/**
 * Whether `ref` holds a distance element with a strain limit (../ref/forces.ts DistanceConstraint
 * `limit`, ./wgsl-strain-limit.ts); throws (naming `what`) if one has an end on a rigid body: only the
 * particle primal holds the limit row.
 */
function strainLimitCode(ref: Solver, what: string): boolean {
  const limited = ref.forces.filter((f): f is DistanceConstraint => f instanceof DistanceConstraint && f.limit > 0);
  if (limited.some((f) => (f.bodyA !== null && !f.bodyA.particle) || !f.bodyB.particle)) throw new Error(`${what}: a distance element's strain limit needs particles or a world point at its ends, not a rigid body`);
  return limited.length > 0;
}

/**
 * Whether `ref` holds a damped distance or bending element (STE-3653 D3-6, ./wgsl-damping.ts);
 * throws (naming `what`) if a damped distance element has an end on a rigid body: only the particle
 * primal holds the damping rows.
 */
function dampingCode(ref: Solver, what: string): boolean {
  const distances = ref.forces.filter((f): f is DistanceConstraint => f instanceof DistanceConstraint && f.damping > 0);
  if (distances.some((f) => (f.bodyA !== null && !f.bodyA.particle) || !f.bodyB.particle)) throw new Error(`${what}: a distance element's damping needs particles or a world point at its ends, not a rigid body`);
  return distances.length > 0 || ref.forces.some((f) => f instanceof QuadraticBending && f.damping > 0);
}

/** Throws unless `damping` (naming `what`) is a Rayleigh damping β: a finite number of seconds of at least 0 (as f32; 0: none). */
export function checkRayleighDamping(damping: unknown, what: string): void {
  if (typeof damping !== 'number' || !(damping >= 0) || !Number.isFinite(Math.fround(damping))) throw new RangeError(`${what}: damping is a finite time of at least 0 s (0: none), not ${String(damping)}`);
}

/** Throws unless `limit` (naming `what`) is a strain limit ε: a finite number of at least 0 (as f32; 0: none). */
export function checkStrainLimit(limit: unknown, what: string): void {
  if (typeof limit !== 'number' || !(limit >= 0) || !Number.isFinite(Math.fround(limit))) throw new RangeError(`${what}: strainLimit is a finite fraction of at least 0 (0: none), not ${String(limit)}`);
}

/** A hinge for `GpuSolver3D.appendHinges` (T_HINGE, ./layout.ts; ../ref/hinge.ts Hinge). */
export interface HingeSpec {
  /** The two bodies (indices; a = -1: the world, rA then a world point), joined at rA in a's frame and rB in b's. */
  a: number;
  b: number;
  rA: ArrayLike<number>;
  rB: ArrayLike<number>;
  /** The axis in a's frame (normalized here). */
  axis: ArrayLike<number>;
  /** B's orientation in a's frame at angle 0 (rotB = rotA·rest there), a unit quaternion; it takes a's axis to b's. */
  rest: ArrayLike<number>;
  /** Breaks past this angular force (|λ| of the off-axis and limit rows); with `linear` the pull too. Default: never. */
  fracture?: number;
  linear?: boolean;
  /** Opt-in (STE-3338): `fracture` as a torque (N·m), breakTorque / L written (see JointSpec.breakTorque). */
  breakTorque?: number;
  /** Angle limits (rad, inside (-π, π), lower <= upper); ±Infinity or left out: none on that side. */
  lower?: number;
  upper?: number;
  /**
   * Velocity motor: target speed (rad/s) and torque cap (N·m, > 0). Or (STE-3338) a position motor:
   * the angle it holds (rad), the cap, and for a soft (PD) one a stiffness (N·m/rad, > 0) and damping
   * (N·m·s/rad, >= 0); no stiffness: hard.
   */
  motor?: { speed: number; maxTorque: number } | HingeServo;
}

/** A hinge's position motor (STE-3338; ../ref/hinge.ts `motorPosition`, ./wgsl-hinge-servo.ts). */
export interface HingeServo { targetAngle: number; maxTorque: number; stiffness?: number; damping?: number }

/** A slider's motor for `GpuSolver3D.appendSliders`: a speed (m/s), or a target slide (m; soft with a stiffness in N/m and a damping in N·s/m), with a force cap (N). */
export type SliderDrive = { speed: number; maxForce: number } | { target: number; maxForce: number; stiffness?: number; damping?: number };

/** A slider for `GpuSolver3D.appendSliders` (T_SLIDER, ./layout.ts; ../ref/slider.ts Slider). */
export interface SliderSpec {
  /** The two bodies (indices; a = -1: the world, rA then a world point): rB in b's frame slides on the line through rA in a's. */
  a: number;
  b: number;
  rA: ArrayLike<number>;
  rB: ArrayLike<number>;
  /** The axis in a's frame (normalized here); the slide grows as b moves along it. */
  axis: ArrayLike<number>;
  /** B's orientation in a's frame (rotB = rotA·rest), a unit quaternion. */
  rest: ArrayLike<number>;
  /** Breaks past this angular force (|λ| of the angle lock); with `linear` the across rows' too. Default: never. */
  fracture?: number;
  linear?: boolean;
  /** `fracture` as a torque (N·m), breakTorque / L written (see JointSpec.breakTorque). */
  breakTorque?: number;
  /** Limits of the slide (m, lower <= upper); ±Infinity or left out: none on that side. */
  lower?: number;
  upper?: number;
  motor?: SliderDrive;
}

/** Throws unless `limits` (lower, upper) can be a slider's: each finite or ±Infinity on its side, lower <= upper. */
export function checkSliderLimits(lower: number, upper: number, what: string): void {
  if (!(lower === -Infinity || Number.isFinite(lower)) || !(upper === Infinity || Number.isFinite(upper)) || !(lower <= upper)) {
    throw new Error(`${what}: a slider's limits are distances (m), lower <= upper, not [${lower}, ${upper}]`);
  }
}

/** Throws unless `m` is a slider motor this solver takes (naming `what`). */
export function checkSliderDrive(m: SliderDrive, what: string): void {
  const aim = 'target' in m ? m.target : m.speed;
  if (!Number.isFinite(aim) || !(m.maxForce > 0 && Number.isFinite(Math.fround(m.maxForce)))) {
    throw new Error(`${what}: a slider's motor has a finite ${'target' in m ? 'target (m)' : 'speed (m/s)'} and a finite maxForce above 0 (N), not ${aim} and ${m.maxForce}`);
  }
  if (!('target' in m)) return;
  if (m.stiffness !== undefined && !(m.stiffness > 0 && Number.isFinite(m.stiffness))) throw new Error(`${what}: a slider motor's stiffness is finite and above 0 (N/m; leave it out for a hard one), not ${m.stiffness}`);
  if (m.damping !== undefined && !(m.damping >= 0 && Number.isFinite(m.damping))) throw new Error(`${what}: a slider motor's damping is finite and at least 0 (N·s/m), not ${m.damping}`);
  if (m.damping !== undefined && m.damping > 0 && m.stiffness === undefined) throw new Error(`${what}: a slider motor's damping needs a stiffness (a hard one has none)`);
}

/** A slider motor's four record words (c0Lin; layout.ts T_SLIDER): penalty or -stiffness, target, cap (below 0: a position motor), multiplier or damping. */
function sliderWords(m: SliderDrive | null): [number, number, number, number] {
  if (!m) return [0, 0, 0, 0];
  if (!('target' in m)) return [0, m.speed, m.maxForce, 0];
  return m.stiffness === undefined ? [0, m.target, -m.maxForce, 0] : [-m.stiffness, m.target, -m.maxForce, m.damping ?? 0];
}

/** A ball joint with swing-twist limits for `GpuSolver3D.appendSwingTwists` (T_SWING_TWIST, ./layout.ts; ../ref/swing-twist.ts SwingTwist). */
export interface SwingTwistSpec {
  /** The two bodies (indices; a = -1: the world, rA then a world point), joined at rA in a's frame and rB in b's. */
  a: number;
  b: number;
  rA: ArrayLike<number>;
  rB: ArrayLike<number>;
  /** The joint frame in a's frame, a unit quaternion whose x is the twist axis (y, z: the swing axes). */
  frame: ArrayLike<number>;
  /** B's orientation in a's frame with no swing and no twist (rotB = rotA·rest there), a unit quaternion. */
  rest: ArrayLike<number>;
  /** Breaks past this angular force (|λ| of the limit rows); with `linear` the pull too. Default: never. */
  fracture?: number;
  linear?: boolean;
  /** Opt-in (STE-3338): `fracture` as a torque (N·m), breakTorque / L written (see JointSpec.breakTorque). */
  breakTorque?: number;
  /** The swing cone's half-angles about the joint's y and z (rad, each in (0, π)); left out: no swing limit. */
  swing?: readonly [number, number];
  /** Twist limits (rad, inside (-π, π), lower <= upper); ±Infinity or left out: none on that side. */
  lower?: number;
  upper?: number;
}

/** Throws unless `swing` (half-angles about the joint's y and z) can be a swing cone's: each in (0, π) rad. */
export function checkSwingLimit(swing: readonly number[], what: string): void {
  if (swing.length !== 2 || !swing.every((x) => x > 0 && x < Math.PI)) throw new Error(`${what}: a swing cone's half-angles are in (0, π) (rad), not [${swing.join(', ')}]`);
}

/** Throws unless `limits` (lower, upper) can be a hinge's: each inside (-π, π) or ±Infinity on its side, lower <= upper. */
export function checkHingeLimits(lower: number, upper: number, what: string): void {
  const inside = (x: number) => x > -Math.PI && x < Math.PI;
  if (!(lower === -Infinity || inside(lower)) || !(upper === Infinity || inside(upper)) || !(lower <= upper)) {
    throw new Error(`${what}: limits are angles inside (-π, π) (rad), lower <= upper, not [${lower}, ${upper}]`);
  }
}

/** Throws unless a position motor's settings are ones this solver takes (naming `what`). */
export function checkHingeServo(m: HingeServo, what: string): void {
  if (!Number.isFinite(m.targetAngle) || !(m.maxTorque > 0 && Number.isFinite(Math.fround(m.maxTorque)))) {
    throw new Error(`${what}: a position motor has a finite targetAngle (rad) and a finite maxTorque above 0 (N·m), not ${m.targetAngle} and ${m.maxTorque}`);
  }
  if (m.stiffness !== undefined && !(m.stiffness > 0 && Number.isFinite(m.stiffness))) throw new Error(`${what}: a position motor's stiffness is finite and above 0 (N·m/rad; leave it out for a hard one), not ${m.stiffness}`);
  if (m.damping !== undefined && !(m.damping >= 0 && Number.isFinite(m.damping))) throw new Error(`${what}: a position motor's damping is finite and at least 0 (N·m·s/rad), not ${m.damping}`);
  if (m.damping !== undefined && m.damping > 0 && m.stiffness === undefined) throw new Error(`${what}: a position motor's damping needs a stiffness (a hard one has none)`);
}

/** Throws unless `motor` is a velocity motor this solver takes: a finite speed and a torque cap above 0. */
export function checkHingeMotor(speed: number, maxTorque: number, what: string): void {
  if (!Number.isFinite(speed) || !(maxTorque > 0 && Number.isFinite(Math.fround(maxTorque)))) {
    throw new Error(`${what}: a velocity motor has a finite speed (rad/s) and a finite maxTorque above 0 (N·m), not ${speed} and ${maxTorque}`);
  }
}

/** Byte size of a body buffer holding `n` bodies. */
export const bodyBufferSize = (n: number): number => bodyBytes(n);

/** Contact points one manifold can hold (the narrowphase's MAX_CONTACTS). */
const MAX_MANIFOLD_POINTS = 8;
/** Colours kept free above those in use (see adapt), and the least the cap starts at. */
const COLOR_SPARE = 3;
/** Leave two more slots for new neighbours when contacts start competing for colours. */
const CONTACT_COLOR_SPARE = COLOR_SPARE + 2;
/**
 * With directPrimal and sleep, the fewest workgroups a direct primal colour or the direct dual launches
 * (STE-3332). Their counts come from the last readback; a large island waking between readbacks would
 * otherwise run its colours on the few workgroups a mostly-asleep step needed (measured: up to twice
 * the indirect step until the next readback; docs/FINDINGS.md 2026-12-04 "A wake between readbacks").
 */
const DIRECT_FLOOR = 64;
const MIN_START_COLORS = 8;
/** Headroom over the touching pairs the scene starts with, for manifold storage. */
const START_HEADROOM = 1.6;
/**
 * Pair, manifold and contact storage grows when a readback finds it this full, to twice the
 * demand (the counters count what did not fit, too): growth means the scene is changing, and
 * a landing pile's contacts can outrun a smaller step between readbacks.
 */
const GROW_AT = 0.8;
/** Staged geometry manifolds the staging buffer starts with (STE-3343 WC-4); adapt grows it as contacts storage. */
const INITIAL_STAGING = 1024;
const GROW_TO = 2;
/**
 * Staged manifolds a body or particle gets before any readback (STE-3699): each step with geometry keeps the staging
 * buffer at least this many per body slot and particle in use, so a pour landing between readbacks does not overflow
 * it while adapt catches up (settled pours stage 0.2 to 1.2 a body; adapt still grows past it).
 */
const STAGING_PER_BODY = 1.5;

/** GPU solver parameters: the reference's, plus nearest-anchor warm starts (see 2D findings). */
export interface GpuParams3D extends SolverParams {
  /** Warm-start unmatched contacts from the pair's nearest previous contact (2D findings). */
  matchNearest: boolean;
  /** Box2D-style face-over-edge preference in the narrowphase (see wgsl-collision.ts). */
  faceBias: boolean;
  deepestBoxWitness: boolean;
  /** Keep contact points of pairs whose bodies have not moved (skips their narrowphase). */
  reuseContacts: boolean;
  /**
   * Bodies slower than REST_SPEED start each step's iterations from the step-start pose x-
   * instead of the demo's guess x- + v·dt + w·g·dt² (VBD's adaptive warm start). At 4
   * iterations that guess pumps tall brick walls until they buckle (docs/FINDINGS.md, Stage 8m).
   */
  startAtRest: boolean;
  /**
   * A contact's normal penalty starts at the lighter dynamic body's m/dt² rather than the
   * demo's PENALTY_MIN, so a heavy body meets a stiff contact at once instead of sinking
   * through the floor while the penalty ramps (wgsl-collision.ts contactPenaltyMin).
   */
  massPenalty: boolean;
  /**
   * Normal overlap a resting contact is allowed (m). The default 0.01 matches the
   * reference's COLLISION_MARGIN. Resting depth also depends on load and the solver
   * residual. A balanced column with `gravityWarmStart` can remain at zero overlap.
   * Must be finite and >= 0.
   */
  contactMargin: number;
  /** Wind (m/s) blowing towards `windAngle` (rad from +x, about z), felt by sails (../shapes.ts) and
   * aero elements, with gusts of `windGust` of its speed. */
  windSpeed: number;
  windAngle: number;
  /**
   * The wind's z component (m/s; 2026-12-04, STE-3653 D3-5), beside windSpeed's x–y part: a y-up
   * World blows along z with it (World.wind). Default 0: Params.wind.z is 0, as it was.
   */
  windZ: number;
  windGust: number;
  /** ½ρC_d of the air (kg/m³): 0.72 is air on a flat plate. */
  windPressure: number;
  /**
   * Speculative contacts between particles and fixed (or kinematic) bodies (m; STE-3655,
   * docs/SKELETON_COUPLING_DESIGN.md §3.4): a dynamic particle and a fixed body are paired when their
   * surfaces are within this distance at the start of a step, with no force until the gap closes
   * during the step, so a fast proxy cannot carry a particle through itself in one step. Default 0:
   * off, and nothing is compiled for it. Above 0 (particle solvers only; finite) the broadphase and
   * contacts modules become their speculative variants for the solver's life, the grid cells grow by
   * it while a small fixed body exists, and `alpha` must be at most 0.999. Pairs of two dynamic bodies
   * and particles against dynamic bodies are not covered. A solver without particles ignores it.
   */
  particleContactDistance: number;
  /**
   * Rigid CCD speed threshold (m/s). Zero disables it. Above zero the built-in collision path sweeps
   * against fixed and kinematic colliders, including terrain and compounds. Hull pairs and hulls against
   * boxes use linear motion at step-start orientations (./wgsl-ccd-convex.ts). See also `ccdDynamic`.
   * Requires finite speed, built-in contacts, no SDF backend and alpha at most 0.999. Once compiled,
   * the CCD variants remain available for the lifetime of the solver.
   */
  ccdMinSpeed: number;
  /**
   * Which way is up (a unit vector): gravity (`gravity`, negative) pulls the other way. y, as
   * in Three.js; a solver seeded from the reference (../ref, z-up like the paper's demo) takes
   * z, and its scenes are built that way.
   */
  up: [number, number, number];
}

/** The reference solver's up (z, like the paper's demo): scenes built from it are z-up. */
export const REF_UP: [number, number, number] = [0, 0, 1];

export const gpuParams3D = (): GpuParams3D => ({
  ...defaultParams(),
  matchNearest: true,
  faceBias: true,
  deepestBoxWitness: false,
  reuseContacts: true,
  startAtRest: true,
  massPenalty: true,
  contactMargin: 0.01,
  windSpeed: 0,
  windAngle: 0,
  windZ: 0,
  windGust: 0.4,
  windPressure: 0.72,
  particleContactDistance: 0,
  ccdMinSpeed: 0,
  up: [0, 1, 0],
});

/** The default parameters that carry a unit, scaled to `units` (GpuSolverOptions.units). */
export function unitParams3D(units: WorldUnits): Pick<GpuParams3D, 'betaLin' | 'betaAng' | 'contactMargin' | 'windPressure'> {
  const p = gpuParams3D();
  // An angular row's error is a turn times the joint's torque arm, which is a squared length (the demo's lengthSq)
  return {
    betaLin: p.betaLin * unitScale(units, -1, 1, -2), betaAng: p.betaAng * unitScale(units, -4, 1, -2),
    contactMargin: p.contactMargin * units.length, windPressure: p.windPressure * unitScale(units, -3, 1, 0),
  };
}

/**
 * @internal The solver's part of a World snapshot (STE-3347, World.save): the CPU state steps and
 * readbacks change, as plain JSON-safe data. See GpuSolver3D.snapshotState.
 */
export interface SolverSnapshotState {
  bodyCount: number;
  jointCount: number;
  stepCount: number;
  skippedSteps: number;
  colorCap: number;
  colorRounds: number;
  shrinkVotes: number;
  /** null: Infinity (no readback yet). */
  tailBodies: number | null;
  demand: { pairs: number; manifolds: number; contacts: number };
  storageAtLimit: boolean;
  manifoldsValid: boolean;
  previousDeepestBoxWitness: boolean;
  parity: number;
  /** Joint slots released and not yet reused (appendJoints fills them first), in the order it takes them. */
  freeSlots: number[];
  /** staging: geometry manifolds staged per step (static meshes, heightfields, compounds; grown by adapt), 0 without. */
  capacities: { contacts: number; pairs: number; manifolds: number; parkedManifolds: number; parkedContacts: number; staging: number };
  /**
   * `requests` and `wakeAll` (STE-3759, 2026-12-05; new in version 2's header, no bump): the sleep stage's queue for the
   * next step, [slot, request bits] by slot ascending, and a wake of every island; each left out when empty, so a
   * snapshot saved before them (save refused a non-empty queue then) means an empty queue.
   */
  sleep: { epoch: number; encoded: number; quiet: number; paramsKey: string; step: number; requests?: [number, number][]; wakeAll?: true } | null;
}

/** GpuSolverOptions.clashFallback. */
export type ClashFallback = 'serial' | 'parallel';

/** @internal World.create waits for these pipelines before exposing its solver. */
export const worldPipelines = Symbol('World.create pipelines');

export interface GpuSolverOptions {
  /** @internal Only set by the async World factory, never by a standalone solver. */
  [worldPipelines]?: InitialPipelines;
  /** Pre-allocated body buffer (STORAGE | COPY_SRC | COPY_DST), e.g. one Three.js renders from. */
  bodyBuffer?: GPUBuffer;
  /** Bodies the buffers can hold (default: current count + 1024); a supplied buffer's size wins. */
  bodyCapacity?: number;
  /** Jones-Plassmann rounds per step (even). */
  colorRounds?: number;
  /**
   * Store bodies in Morton (Z-curve) order of their starting positions rather than the scene
   * builder's order, so neighbours sit near each other in memory: 11-14% faster steps on a
   * settled pile (docs/FINDINGS.md). Default true; `gpuIndex` maps reference indices.
   */
  spatialSort?: boolean;
  /**
   * Least contact storage and colours to allocate. A run is deterministic (the same bits every
   * time on a device) only if it never overflows: which records an overflow drops depends on
   * thread timing. A deterministic run sizes these for its worst case and never calls adapt,
   * whose growth follows readbacks that land at different steps from run to run.
   */
  capacity?: {
    contacts?: number; pairs?: number; manifolds?: number; colors?: number; joints?: number;
    /** Geometry manifolds staged a step (static meshes, heightfields, compounds), from the first geometry step: fitStaging's floor. */
    staging?: number;
  };
  /**
   * A/B timing of kernel variants: replacement WGSL for an entire module. Solve overrides
   * must retain primalChunks and route clashing colours through it, including primalSparse
   * when supplied. Derive variants from current solveWGSL to keep their own constraint math.
   * Legacy modules without that helper are rejected before buffer allocation; the source
   * check is a migration diagnostic, not a WGSL parser or proof of a custom module's safety.
   */
  shaders?: { contacts?: string; solve?: string };
  /** @internal Experimental nonresponse proof, not a supported sensor API. Requires hulls:false. */
  sensorProof?: boolean;
  /** Collide hull shapes as hulls (default: when the device can bind nine storage buffers per stage; see GpuSolver3D.hulls). */
  hulls?: boolean;
  /**
   * Particle slots to reserve (docs/DEFORMABLES_DESIGN.md §2.3), default the reference's particle
   * count: a region of the body buffer at its top, from `particleBase` (a multiple of 256), holding
   * the reference's `Particle`s in its order; its rigid bodies keep slots from 0. With a region the
   * body capacity (`bodyCapacity`, a supplied buffer's size) counts both; without `bodyCapacity` it
   * is the rigid default rounded up to 256, plus this. 0 (a rigid-only reference): nothing changes.
   * Not with a custom solve or contacts module (`shaders.solve` has no primalParticles,
   * `shaders.contacts` no particle shape) or fixed storage. A particle collides as a sphere of its
   * radius with the rigid bodies (boxes, spheres, hulls), never with another particle (D1-5,
   * DEFORMABLES_DESIGN §5); a pair joined by a joint or element does not collide, as for bodies.
   */
  maxParticles?: number;
  /**
   * Kinematic target records to make (docs/DEFORMABLES_DESIGN.md §4), default 0: a buffer of poses
   * written from outside the solver each frame (writeTargets, or a pass of your own on
   * buffers().targets) that drives linked world anchors, fixed bodies and pinned particles (linkTarget) from two
   * passes before the iterations, with no readback: a target's ordinary motion is written after
   * warmStartJoints takes C(x-), so the step closes it; a teleport before, so the jump is
   * recovered gradually. 0: nothing changes (no buffer, no pass). Not with fixed storage.
   */
  maxTargets?: number;
  /**
   * Compile the distance-element code (rows on rigid endpoints too) whatever the reference holds,
   * so appendDistances can add elements later (World with maxParticles, D1-7). Default false: the
   * code the reference's elements need, as before. Not with a custom solve module.
   */
  distanceElements?: boolean;
  /**
   * Fixed retained storage (./storage-budget.ts resolveFixedStorage): every buffer is
   * allocated once, at exactly the plan's capacities, and never grows or is replaced. Work past
   * a topology capacity (joints, hull storage) throws StorageCapacityError, leaving the solver
   * as it was; contacts, pairs and manifolds past theirs are dropped and counted (overflow).
   * Collision backends are refused. `bodyCapacity` and `capacity` are the plan's. Default: none
   * (storage adapts as before).
   */
  fixed?: FixedStoragePlan;
  /**
   * Opt-in, default false (STE-3690 D1, docs/SLEEPING_AND_DISPATCH_DESIGN.md §7): encode the
   * per-colour primal passes as direct dispatches with workgroup counts from the last counters
   * readback (readCounters, which then also reads the colours' dispatch arguments), instead of
   * indirect ones, whose argument validation costs Dawn about 8 µs each on the M4 Max. Results are
   * bit-identical to the indirect encoding (the direct kernels never do more work than it would:
   * workgroups past its count exit, and a clashing colour runs in workgroup 0 only). A step falls
   * back to the default indirect encoding while no valid counts are known: before the first
   * readback, after bodies, particles, joints or a lifecycle change, storage growth, a colour-cap
   * or primalLanes change since that readback, or when it reported pending (clashing) bodies.
   * Unmeasured on the M1 and GTX 1080, hence opt-in here; a World turns it on by default (2026-12-11, STE-3690;
   * `WorldOptions.dispatch.directPrimal: false` keeps the indirect encoding). Not with a custom solve module. With `sleep`
   * (STE-3332) the dual and the sleep stage's sleepEdges, park and unpark passes are encoded directly
   * too, once a readback has sized them; their kernels loop over every item whatever they launch, so
   * the results stay bit-identical. With sleep, the primal colours and the dual launch at least
   * DIRECT_FLOOR workgroups: an island waking between readbacks then costs no more than indirect.
   */
  directPrimal?: boolean;
  /**
   * With directPrimal, whether the dual is encoded directly too (`dualDirect`, workgroups from the last
   * counters readback, at least DIRECT_FLOOR with sleep; bit-identical: its kernel loops over every joint
   * and manifold whatever it launches). Default: with `sleep` (STE-3332). `true` without sleep is
   * opt-in (2026-12-04, measured for a default flip); `false` with sleep keeps the indirect dual and
   * the sleep stage's indirect sleepEdges, park and unpark passes. Ignored without directPrimal.
   */
  directDual?: boolean;
  /**
   * Opt-in, default false (STE-3690 D2): a particle solver encodes no rigid primal (and no sparse
   * tail) while none of its rigid bodies has mass, as the host knows exactly (a body counts
   * whatever its lifecycle): those dispatches can launch nothing. No effect without particles. A World turns it on
   * by default (2026-12-11; `WorldOptions.dispatch.skipRigidPrimal: false` turns it off).
   */
  skipRigidPrimal?: boolean;
  /**
   * Opt-in, default false (STE-3288, 2026-12-10; needs directPrimal and a particle region, not with sleep): freeze
   * the colouring while the constraint graph cannot change. That is while no rigid body has mass, no particle range
   * collides with itself, no mesh contact or collision backend is set, and nothing the host changes has touched a
   * body, particle, joint or the colour cap since a counters readback that found no clash. Contacts then join a
   * particle to bodies that never move in the solve, so they add no neighbour. While frozen, a step encodes no
   * colouring pass at all (13 dispatches), and from the next readback its primal dispatches carry the frozen
   * colouring's exact counts, so an empty colour encodes nothing. The frozen colouring is the one the last
   * colouring step left: a valid colouring of the same graph, but the default's compaction may still have been
   * moving bodies to lower colours, so results can differ from the default's in the last bits. Any such change
   * thaws it (the colouring runs again from the next step, and freezes after a later clash-free readback).
   * Counters read while frozen report the frozen colouring's colours and no clashes.
   */
  staticColors?: boolean;
  /**
   * Opt-in, default false (STE-3288, 2026-12-10; needs staticColors, not with fixed storage): while the colouring
   * is frozen with exact counts, the particle primal is one dispatch per block colour instead of one per colour
   * (./block-plan.ts): a workgroup solves a run of up to 64 consecutive particles, sweeping their colours behind a
   * barrier each, and blocks that share a constraint launch in different dispatches. Strands that share nothing
   * give one dispatch an iteration. The order particles move in differs from the default's (block colour, then
   * colour, and one thread a particle), so results differ from it as any other valid Gauss-Seidel order's do.
   * Used only while every element joins two particles (rods, distance elements, joints): with a bending, aero or
   * tet element in the table the default primal stays. A tet mesh's sweeps took 12 times the default's GPU time
   * (16.5 ms a step against 1.4 on the hair evaluation's arm B small, M4 Max, 2026-12-10), where strands of rods
   * gained 6%.
   */
  blockPrimal?: boolean;
  /**
   * Opt-in, default false (STE-3288, 2026-12-10; needs staticColors): before the colouring runs again after a host
   * change, while the constraint graph cannot change (as staticColors says), the host colours the particles itself,
   * each in slot order with the smallest colour none of its neighbours has, and uploads that as the colouring's
   * state. The GPU's colouring then finds nothing to do, and the frozen colouring is this one. In slot order a
   * lattice takes far fewer colours than Jones-Plassmann's hashed order gives it (a tet mesh of columns: 8 for 12),
   * and every colour is a dispatch an iteration. A different valid colouring, so results differ from the default's as
   * any other valid Gauss-Seidel order's do. Left alone when the graph needs more than MAX_COLORS this way.
   */
  greedyColors?: boolean;
  /**
   * What a step does when its collision overflows pair, manifold or contact storage
   * (./overflow-guard.ts): 'count' counts it (readCounters().overflowSteps); 'hold' also leaves
   * the bodies and joints as the step found them (heldSteps) until adapt grows the storage, at the
   * cost of a second copy of the body and joint buffers. Not with fixed storage ('count' only);
   * counted, not held, while a collision backend is installed or once adapt finds storage at the
   * device's binding limit (`holding`). Default: none (dropped, as before). 'rewind' (opt-in,
   * 2026-12-04, STE-3729; with sleep, its end passes' variant) holds and also gives back the colours
   * and the contact half a held step wrote, so a run with held steps is repeatable
   * (`GpuCounters3D.stepHeld`).
   */
  overflowGuard?: OverflowGuardMode;
  /**
   * Label each dynamic block with its island at the end of every step (three more dispatches, one
   * indirect; docs/SLEEPING_AND_DISPATCH_DESIGN.md §4.2, S1), read with readIslands. A diagnostic:
   * nothing the solver does depends on it. Default false: no island module, layout, buffer or pass
   * is made. Not with fixed storage (its buffers are budgeted once, without labels).
   */
  islands?: boolean;
  /**
   * Opt-in joint tuning (STE-3697, ./wgsl-joint-tuning.ts): `alpha`, the stabilization of joint and
   * hinge rows apart from the step's α (contacts, springs and distance elements keep that);
   * `loadPenalty`, a warm-start penalty floor of s·|λ|/(|g| dt²) on hard joint and hinge rows;
   * `limitFloor` (2026-12-04, STE-3702), a warm-start floor of s·m/dt² on hinge limit rows, m the lighter end's mass;
   * `alignHinges` (2026-12-04, STE-3745), hinge off-axis rows that are 0 only with the axes aligned, so a
   * flipped hinge is turned back (the reference's Solver.alignHinges); `holdYield` (2026-12-04, STE-3753), a plastic
   * fixed joint that has yielded in a step does not unload in it, so one with a large torque arm no longer gains energy
   * under a sustained overload (the reference's Solver.holdYield; the flag is layout.ts J_YIELDED_THIS_STEP);
   * `hardening` (2026-12-05, STE-3664), h in 1/rad: a plastic fixed joint's yield is yield·(1 + h·bend), doubled at a
   * bend of 1/h (the reference's Solver.hardening; no record change, h is a constant of the module). Absent
   * (or changing nothing), the solve modules are exactly the default's. Not with a custom solve
   * module. Measured on an M4 Max only (docs/FINDINGS.md, 2026-12-03, STE-3697).
   */
  joints?: JointTuning;
  /**
   * Opt-in deep-contact recovery (STE-3739, ./wgsl-deep-contacts.ts; the reference's deepAlpha, deepDepth and
   * depenetrationSpeed): `alpha`, the stabilization of a contact's step-start depth past `depth` (m past the margin,
   * default 0.01); `speed` (m/s), a cap of speed·dt on the correction a normal row asks for in a step. Absent (or with
   * neither alpha nor speed), the solve and particle modules are exactly the default's. Not with a custom solve module.
   * Measured on an M4 Max only (docs/FINDINGS.md 2026-12-04, STE-3739).
   */
  deepContacts?: DeepContacts;
  /**
   * Opt-in (STE-4434, ./units.ts, docs/API.md "World units"): the scene's typical length, mass and time. Every module's
   * marked numbers (the penalty limits, the narrowphase's tolerances, rest and impact speeds) are scaled to them; give
   * `params` unitParams3D(units) with it. Absent or null, every module is as written. Refused with custom shaders and
   * with SDF collision backends.
   */
  units?: WorldUnits | null;
  /**
   * Opt-in, default false (STE-3762, ./wgsl-step-start-arms.ts; the reference's Solver.stepStartArms, docs/API.md
   * "Step-start lever arms"): every contact row's lever arms at the step-start rotation, as a rolling contact's, so an
   * edge or corner landing keeps the rigid no-bounce answer instead of too much spin. In the solve and particle modules
   * (particle contacts have no reference counterpart). Absent or false, the modules are exactly the default's. Not with
   * a custom solve module. Measured on an M4 Max only.
   */
  stepStartArms?: boolean;
  /**
   * How a colour holding pending bodies (ones the colouring left clashing) is solved (STE-3768,
   * ./wgsl-clash-parallel.ts; docs/API.md "Clashing-colour fallback"). `'parallel'` (the default since
   * 2026-12-06; with a custom solve module the default stays 'serial'): the ordinary launch, with
   * ordered chunks for clashing rigid buckets up to 256 bodies. With mesh contact compiled, this also
   * applies to clashing particle buckets up to 256. Larger buckets and other particle modules can still
   * race across workgroups and give different results on repeated runs. `'serial'` (STE-2858; the default until 2026-12-06): the colour's workgroup
   * chunks one after another in one workgroup, in a defined order; repeatable, and its cost grows with the colour's
   * size, not with the pending bodies (steps of 6-44 times the median in 11 of 47 shipped scenes). Pass 'serial'
   * where a run must repeat bit for bit. With particleCcd, serial solves keep the colour budget independent of
   * readback timing. Dense graphs can then need ordered chunks for longer.
   * 'parallel' is refused with a custom solve module. Measured on an M4 Max only.
   */
  clashFallback?: ClashFallback;
  /**
   * Default true since 2026-12-06 (the owner's decision; opt-in before, STE-3746, ./wgsl-ccd.ts makeCcdTurnWGSL,
   * docs/API.md "CCD turn check for compounds"): it follows CCD, so whenever CCD is on the turn check after the solve
   * also takes dynamic compounds, every part's points against every pair the compound has with a fixed body. No effect
   * while CCD is off (GpuParams3D.ccdMinSpeed 0, the default): no turn module is made, and the solver compiles and
   * computes exactly what it did. `false`: the turn check's text is the one without compounds (boxes and hulls only),
   * as `ccd` ran before this default. Measured on an M4 Max only.
   */
  ccdTurnCompounds?: boolean;
  /**
   * With CCD enabled, use relative motion for two dynamic rigid bodies, including compounds and hulls
   * (STE-3760, STE-4492). Requires built-in contacts. The built-in dual shares the mass-scaled penalty
   * across the impact patch. Fixed at construction, default false. See docs/API.md, “CCD between dynamic bodies”.
   */
  ccdDynamic?: boolean;
  /** Sweep boxes, convex hulls, capsules and spheres (including compound children) through the predicted
   * turn when tangential speed exceeds the CCD threshold. Requires positive `ccdMinSpeed` to act.
   * Set `ccdDynamic` too for two moving bodies. Off by default. */
  ccdRotation?: boolean;
  /**
   * Opt-in, default false (STE-3760, 2026-12-06, ./wgsl-ccd.ts ccdCapsuleTouchingFirstWGSL, docs/API.md "CCD capsule slot
   * rule"): with CCD on, in a capsule's contacts with a mesh or heightfield (capsule bodies and compounds' capsule
   * children), a touching point is not displaced from its slot by an open, speculative one, for a capsule padded by its
   * turn rather than its speed. Capsules then rest less deep on terrain under CCD (the 99th percentile of a pour
   * 1.6-1.8 cm against 2.0-2.2 cm; 1.3-1.6 cm without CCD), and a capsule over the CCD speed keeps every speculative
   * point. Off, or while CCD is off, the solver compiles and computes exactly what it did. Measured on an M4 Max only.
   */
  ccdCapsuleTouchingFirst?: boolean;
  /**
   * Opt-in, default false (STE-3760, 2026-12-08, ./wgsl-ccd-inert.ts, docs/API.md "CCD: open rows without stiffness"):
   * while CCD is on, a rigid body's contact row that CCD padded and that was open at the step's start (a speculative
   * contact), and that has no normal force, adds no stiffness to the body's system; it pushes and stiffens as before
   * once it closes. Without it a heavy body falling fast onto a light one resting on the ground is stiffened by its open
   * row against the ground and leaves bouncing. False or absent: the solver compiles exactly what it did. On, the
   * solve module is the variant, which computes what the plain module does while CCD is off (Params.fineGrid.w 0).
   * Needs the built-in solve shaders. Measured on an M4 Max only.
   */
  ccdInertOpenRows?: boolean;
  /**
   * Opt-in, default false (STE-3696, ./wgsl-body-inertia.ts, docs/API.md "Body-frame inertia"): the
   * primal's inertial block uses each body's principal moments about its own axes, R diag(I) Rᵀ at
   * the step-start rotation, and the predicted rotation takes the implicit gyroscopic term, as the
   * reference's Solver.bodyFrameInertia. Absent or false, the solve modules are exactly the default's
   * (which, as upstream avbd-demo3d, apply the moments about the world axes). Bodies with three equal
   * moments are unaffected. Not with a custom solve module.
   */
  bodyFrameInertia?: boolean;
  /**
   * Opt-in, default false (STE-3698, ./wgsl-exact-spin.ts, docs/API.md "Exact spin"): each body's angular
   * velocity is read back as the exact inverse of the step's rotation update, 2·vec(Δq) / (Δq.w h), so a
   * free spin keeps its rate instead of decaying as ω / √(1 + (ωh)²/4) per step (as upstream avbd-demo3d
   * does), as the reference's Solver.exactSpin. Absent or false, the solve modules are exactly the
   * default's. Not with a custom solve module.
   */
  exactSpin?: boolean;
  /**
   * Opt-in, default false (STE-3763, 2026-12-05; ./wgsl-friction-reset.ts, docs/FINDINGS.md 2026-12-05
   * "`frictionPenaltyReset`"): the contact dual sets a contact's tangential penalties back to PENALTY_MIN in an
   * iteration where the friction cone clamped its force, so a sliding row carries no stiffness ramped in a brief
   * in-cone spell (the first step of a slide from a resting contact, a platform's first step) and its slide converges
   * as a fresh contact's does. A row inside the cone is untouched; a contact that clamps and later sticks again
   * re-ramps from PENALTY_MIN. GPU only (no reference counterpart). Absent or false, the solve modules are exactly the
   * default's. Not with a custom solve module.
   */
  frictionPenaltyReset?: boolean;
  /**
   * Opt-in, default false (STE-3763, 2026-12-06; ./wgsl-friction-reset.ts, docs/FINDINGS.md 2026-12-06 "Why
   * `frictionPenaltyReset` throws"): in an iteration where the friction cone clamped a contact's force, the contact dual
   * lowers its two tangential penalties to μ × its normal penalty (never under PENALTY_MIN, never raised). A lightly
   * loaded sliding row loses the stiffness it ramped in a brief in-cone spell, as with frictionPenaltyReset; a row
   * squeezed hard keeps stiffness in proportion to its load, which is what the reset lacks where it throws bricks.
   * Not together with frictionPenaltyReset. GPU only (no reference counterpart). Absent or false, the solve modules
   * are exactly the default's. Not with a custom solve module.
   */
  frictionPenaltyCap?: boolean;
  /**
   * Opt-in, default false (STE-3787, 2026-12-29; ./wgsl-shared-friction.ts, docs/FINDINGS.md 2026-12-29 "A fast box
   * curves off its line"): the contact dual ramps a contact's two tangential penalties together, by the length of the
   * slip, instead of each by its own part of it, so friction pulls straight against the motion at every heading. Not
   * vertex-triangle contacts. GPU only (the reference ramps per row). Absent or false, the solve modules are exactly
   * the default's. Not with a custom solve module.
   */
  sharedFrictionPenalty?: boolean;
  /**
   * Opt-in, default false (STE-4407). At warm start, floor both tangents at ¼ of the normal mass floor on
   * sticking rows that carried compression and less than 99% of the friction limit, if the pair's relative
   * speed bound is below REST_SPEED. Implies releaseSlidingAnchors.
   * Uses the same built-in contacts and staged geometry paths, excluding SDF and vertex-triangle contacts.
   * No extra floor with massPenalty off. Incompatible with custom contacts.
   */
  staticFrictionFloor?: boolean;
  /**
   * Opt-in, default false (STE-3764, 2026-12-05; ./wgsl-release-sliding-anchors.ts, docs/FINDINGS.md 2026-12-05
   * "`releaseSlidingAnchors`"; the reference's Solver.releaseSlidingAnchors): at the start of a step, a contact whose
   * last tangential force was at the friction cone (at least SLIDING_CONE_FRACTION, 0.999, of μ|λ_n|) was sliding, so
   * it drops its stick bit and takes this step's points as anchors (the narrowphase), or has its tangential C(x-)
   * zeroed (copyContacts, the reuse path). Without it such a contact keeps the anchors of where it rested, and once it
   * stops it is drawn back toward them at 0.01 × C0 / dt. A contact inside the cone keeps its anchors as before. The
   * built-in narrowphase's contacts and, since STE-3764 slice 2 (2026-12-05), the geometry path's (emitStaged: meshes,
   * heightfields, compounds); not an SDF backend's. Absent or false, the contacts modules and emitStaged are exactly
   * the default's. Not with a custom contacts module.
   */
  releaseSlidingAnchors?: boolean;
  /**
   * Opt-in, default 'geometric' (STE-3288, 2026-12-10; ./wgsl-friction-combine.ts; the reference's
   * Solver.frictionCombine): how a contact's friction comes from its two bodies' (a compound part's own for a part).
   * 'geometric' is the demo's sqrt(μa · μb); 'min', 'max', 'average' ((μa + μb) / 2) and 'multiply' (μa · μb) are
   * Rapier's CoefficientCombineRule. Every built-in module that combines friction is rewritten: the narrowphase, the
   * geometry path (capsules, spheres, polytopes, compounds against meshes and heightfields), the mesh contact stage and
   * the SDF bridge. A world-wide rule, fixed at creation (Rapier picks per collider pair). 'geometric' or absent:
   * every module is exactly the default's. Not with a custom contacts module.
   */
  frictionCombine?: FrictionCombine;
  /**
   * Opt-in, default false (STE-3767, 2026-12-05; ./wgsl-stick-by-force.ts, docs/FINDINGS.md 2026-12-05 "`stickByForce`
   * on the GPU"; the reference's Solver.stickByForce, same rule): the contact dual sets a contact's stick bit from its
   * force alone, when λ_n pushes and |λ_t| is under STICK_FORCE_FRACTION (0.99) of μ|λ_n|, whatever its tangential
   * error, and clears it otherwise (at the cone too). Without it the bit is set only while |C_t| < 1e-5 m, so a body
   * moving more than 10 µm a step is re-anchored every step and creeps. The reuse paths (copyContacts, the compound
   * child-pair reuse) then honour the bit: a contact that is not stuck has its tangential C(x-) zeroed. Every contact the
   * dual updates; an SDF backend's contacts follow the bit through the SDF bridge's own stick test. Absent or false,
   * the solve and contacts modules and emitStaged are exactly the default's. Not with a custom solve or contacts module.
   */
  stickByForce?: boolean;
  /**
   * Opt-in, with stickByForce only, default absent (STE-3767, 2026-12-06; ./wgsl-stick-by-force.ts stickSlipLimitWGSL,
   * docs/FINDINGS.md 2026-12-06; the reference's Solver.stickSlipLimit, same rule): metres. stickByForce keeps a
   * contact's anchors while its force is inside the cone however far apart the anchors are; with a limit, a contact
   * whose anchors are that far apart along the contact plane at the step's end is not stuck either and takes fresh
   * anchors next step. Absent, a solver with stickByForce compiles exactly what it did. A positive finite number;
   * refused without stickByForce.
   */
  stickSlipLimit?: number;
  /**
   * Opt-in, default false (STE-3761, 2026-12-05; ./wgsl-moving-support.ts, docs/FINDINGS.md 2026-12-05
   * "startAtRestMovingSupport"): a dynamic body touching a fixed body that moves by its velocity this step (its record's
   * vel or angVel nonzero when the step starts: a moveTo platform, a conveyor, a turntable) is not started at rest. With
   * startAtRest on (the default), a body riding a platform that turns slows below REST_SPEED there, and from then on
   * keeps its speed while the platform turns away (docs/FINDINGS.md "A rider left behind on a reversing platform").
   * With startAtRest off it does nothing. Absent or false, the solver compiles and binds exactly what it did; when true
   * only warmStartBodies is compiled anew. GPU only: the reference has no startAtRest. Not with a custom solve module.
   */
  startAtRestMovingSupport?: boolean;
  /**
   * Opt-in, default false (STE-3773, 2026-12-06; ./wgsl-rest-start.ts, docs/FINDINGS.md 2026-12-06 "Start at rest holds
   * a soft body up"): startAtRest applies to rigid bodies only; a particle (cloth, a tet body, loose particles) always
   * starts its solve from the extrapolated guess. With startAtRest on (the default), a slow particle held by stiff
   * elements gains only a fraction of g·dt² per step from its step-start position, so a soft body released from rest
   * creeps instead of falling or sagging. With startAtRest off it does nothing. Absent or false, the solver compiles and
   * binds exactly what it did; when true only warmStartBodies is compiled anew. GPU only: the reference has no
   * startAtRest. Not with a custom solve module.
   */
  startAtRestRigidOnly?: boolean;
  /**
   * Opt-in, default false (STE-4395, 2026-12-29; ./wgsl-rest-support.ts, docs/FINDINGS.md 2026-12-29 "Touching boxes hang
   * in the air"): startAtRest applies only to a body its contacts hold up, one whose contact forces of the last step
   * carry at least half its weight. Without it every body slower than REST_SPEED (0.1 m/s) starts at rest, so boxes
   * that touch each other and have lost their support can hang in the air at short steps or in weak gravity, and an arm
   * on joints topples late. With startAtRest off it does nothing. Absent or false, the solver compiles and binds
   * exactly what it did; when true only warmStartBodies is compiled anew. GPU only: the reference has no startAtRest.
   * Not with a custom solve module.
   *
   * `'loose'` (2026-12-30, "Held up, for loose bodies only") asks this only of bodies held by contacts alone: particles,
   * bodies with a joint or an element, and every body without gravity keep the default's rule.
   */
  startAtRestHeldUp?: boolean | 'loose';
  /** Seed support forces in resting box columns and aligned chains of hard ball joints (built-in shaders only). Default false. */
  gravityWarmStart?: boolean;
  /** Cap the resting overlap of two rigid convex bodies at this fraction of their
   * smallest local bounding-box dimension. Absent by default. See WorldOptions. */
  rigidMarginFraction?: number;
  /**
   * Opt-in, default false (STE-3657, 2026-12-11; ./wgsl-particle-guess.ts, docs/RODS_DESIGN.md §8.13): every particle
   * starts each step's solve from the full inertial prediction x- + v·dt + g·dt² instead of VBD's adaptive guess (w g in
   * place of g, w the last step's acceleration along gravity as a fraction of it). Rigid bodies keep the adaptive guess.
   * Absent or false, the solver compiles and binds exactly what it did; when true only warmStartBodies is compiled anew.
   * GPU only: the reference keeps the adaptive guess. Not with a custom solve module.
   */
  inertialParticleGuess?: boolean;
  /**
   * Opt-in, default false (STE-3748, docs/API.md "Colour compaction"): colour compaction's test of whether a body
   * beats all its neighbours uses a priority re-hashed with the step number (makeTopologyWGSL rotatingCompaction), so
   * every body passes it now and then and drops to its lowest free colour. With the fixed priority a resting scene
   * keeps the colours it had while it moved (a jointed pile 30 where colouring afresh finds 10). Depends only on the
   * step number, so a run is the same every time. With it the colour adaptation keeps at least 8 Jones-Plassmann rounds
   * (the default shrinks to 4), which kept its clashes no more frequent than the default's. Absent or false, the
   * topology module and the adaptation are exactly the default's. No effect with fixed colours, which skip compaction.
   */
  rotatingCompaction?: boolean;
  /**
   * Opt-in, default false, with `bodyFrameInertia` only (STE-3696 follow-on, ./wgsl-gyroscopic-midpoint.ts, docs/API.md
   * "Gyroscopic midpoint"): the gyroscopic term predicts the angular velocity by the implicit midpoint rule (three
   * Newton steps) instead of one Newton step of implicit Euler, so a spin off a principal axis keeps |L| and its
   * energy instead of losing them, as the reference's Solver.gyroscopicMidpoint. Absent or false, the solve modules
   * are exactly the default's. Not with a custom solve module.
   */
  gyroscopicMidpoint?: boolean;
  /**
   * 2026-12-04, ./wgsl-position-precision.ts, docs/API.md "Position precision": each dynamic body's position
   * kept as the f32 `pos` plus a part below its ulp, so primal updates smaller than half an ulp (which plain f32
   * rounds away away from the origin, stalling stiff systems short of rest) are kept. 'compensated' carries that
   * part from step to step; 'displacement' only within a step (compared in the findings); 'f32' never. Absent:
   * 'f32' until the solver holds bending elements (from the reference, or at the first appendBends or appendAeros), then
   * 'compensated' (a bending strip 1 m from the origin otherwise stops 16% short; lead decision, 2026-12-04).
   * No new buffer or binding. Without bending and the option, the modules are exactly the f32 ones. Not with a
   * custom solve module.
   */
  positionPrecision?: PositionPrecision | 'f32';
  /**
   * Contact-stability variants of the built-in solve module (STE-3702, ./wgsl-stability.ts, docs/API.md "Update
   * guard"). `updateGuard`: a body whose primal update is not finite, moves it more than layout.ts MAX_ITERATION_MOVE
   * or leaves a rotation that is not unit is put back to its previous iterate (and likewise a body's step prediction
   * and a particle's update, STE-3703); its default is layout.ts BODY_UPDATE_GUARD, on since 2026-12-04 (STE-3702),
   * and `{ updateGuard: false }` compiles the solve and particle modules of before. `trustRegion` and
   * `contactPenaltyMass`: opt-in, see SolveStability (docs/API.md "Trust region"). With a custom solve module only
   * when absent (then nothing applies).
   */
  stability?: SolveStability;
  /**
   * Default layout.ts HULL_VERTEX_CONTACTS, on since 2026-12-04 (STE-3702, ./wgsl-hull-vertices.ts, docs/API.md
   * "Hulls"); absent with a custom contacts module, off. A hull's face contact also
   * keeps the incident shape's vertices behind the reference face that are not on the one incident face it clips
   * (an irregular hull's lowest vertices need not share a face: 2 mm or 3 cm into a box floor, a 20-point hull lost
   * such vertices in 167 of 400 poses, and slow irregular hulls sank through the floor of a mixed pour). Compound hull
   * parts take it too (the geometry module's compound variant, since 2026-12-04, STE-3343). False: every contacts and
   * geometry module is exactly the one of before. True is refused with a custom contacts module.
   */
  hullVertexContacts?: boolean;
  /**
   * Default layout.ts SOLID_HEIGHTFIELDS, on since 2026-12-04 (STE-3730, ./wgsl-solid-heightfields.ts, docs/API.md
   * "Heightfields"): a heightfield triangle lets a box, hull or capsule (a body or a compound's part) go only once all
   * of it can be behind the triangle's plane (its extent), instead of once its centre is past its smallest half extent
   * (capped at 10 cm), so a part landing past that in one step is pushed back up instead of let go for good. Meshes
   * and spheres keep the rule of before. False: every geometry module is exactly the one of before.
   * 'columns' (opt-in, STE-3747, ./wgsl-heightfield-columns.ts, docs/API.md "Heightfield columns"): true, and a box's
   * or hull's vertices, a capsule's segment ends and a sphere's centre (bodies and compound parts, not particles)
   * under a heightfield triangle (in its column, behind its plane) that made no point take its face, so a part partly
   * or wholly under the ground has a contact pushing it up (World.addHeightfield deepens the heightfield's box so a
   * body wholly under is paired). True and false compile what they did.
   */
  solidHeightfields?: boolean | 'columns';
  /**
   * The rule picking the broadphase grid's fine level (./radii.ts fineLevel, docs/API.md "Grid levels"): bodies up to
   * its largest radius are in small cells, the rest of the grid's in cells sized by the largest small body.
   * 'largest' (the default): the fine level takes bodies up to LARGE_FACTOR × the moving bodies' largest small radius
   * (radii.ts largestSmall: with more than MAX_LARGE larger movers, the largest left). 'median' (opt-in, STE-3757): up to
   * LARGE_FACTOR × the median moving radius, so dozens of slabs among small pieces no longer put the pieces in
   * slab-sized cells. Moving: bodies and particles with mass, asleep or not; particles count in the median, so many
   * particles with a few rigid bodies put the particles alone in the fine level. Picked again whenever a body's radius
   * or mass changes (added, removed, resized, fixed or freed), not when a joint breaks or a body sleeps. 'median' does
   * nothing (the levels are the default's) when there is no useful split: when the largest radius up to that bound is
   * not under half the largest in the coarse cells (a few small bodies among many large ones, or one size). It finds
   * the same pairs as the default; only host-written params change, every module is the default's.
   */
  gridLevels?: 'largest' | 'median';
  /**
   * Opt-in, absent by default (STE-3723, ./wgsl-particle-margin.ts, docs/API.md "Particle contact margin"): a contact
   * between a particle and a non-particle body takes min(params.contactMargin, fraction × the particle's radius) as
   * its margin, the overlap it rests at; every other pair keeps contactMargin. A number in (0, 1], compiled into the
   * contacts modules and emitStaged; needs a particle region (`maxParticles`). Absent, every module is exactly the
   * default's. Not with a custom contacts module.
   */
  particleMarginFraction?: number;
  /**
   * Opt-in, absent by default (STE-3658 D5 slice 3, ./wgsl-particle-margin.ts, docs/API.md "Tet contact"): a contact
   * between two particles takes min(params.contactMargin, fraction × the smaller radius) as its margin, every
   * particle–particle pair in the solver (tet bodies', cloth's). A number in (0, 1], compiled into the contacts
   * modules and emitStaged; needs a particle region. Absent, every module is what it was. Not with a custom contacts module.
   */
  particlePairMarginFraction?: number;
  /**
   * Opt-in, off by default (STE-3728, ./wgsl-particle-ccd.ts, docs/API.md "Particle CCD"): speculative contacts for
   * moving particle pairs. A pair with a dynamic particle whose relative travel this step is more than half the
   * particle's radius (another particle of any self-colliding set, or a rigid body, dynamic or fixed) is paired
   * within that travel when closing, and its contacts whose surfaces are apart push only if the step would close the
   * gap. Bounded: a probe walks at most PCCD_TUBE tube layers past its 27 cells and keeps at most PCCD_CAP such
   * pairs a step by estimated time to contact (STE-3752). readCounters counts what each bound cut
   * (particleCcdReachCapped, particleCcdCapped). Needs a
   * particle region; compiles the speculative particle modules, rewritten, from the start, and the counter buffer
   * holds two more words. Off, every module and buffer is exactly the default's. Not with a custom contacts module.
   * 'particles' (opt-in): pads only a pair of two particles; a particle and a rigid body are as without.
   */
  particleCcd?: boolean | 'particles';
  /**
   * Opt-in island sleeping (docs/SLEEPING_AND_DISPATCH_DESIGN.md §4, S3; ./sleeping.ts), with the
   * reference's thresholds (../ref/sleep.ts SleepParams: defaultSleep() is the recommended rule).
   * Default: none, and nothing of it is made, compiled or encoded. Not with fixed storage, a custom
   * shader module, sensorProof or fixed colours; a collision backend (SDF) is refused while on.
   * Manifold reuse (GpuStepOptions.reuseManifolds) is ignored: every step detects.
   */
  sleep?: SleepParams | GpuSleepParams;
}

/** Per-body static data the host needs: broadphase radius and whether the body moves. */
interface BodyInfo extends WorldAnchorMaterial {
  sensorProofEligible: boolean;
  nativeShape: 'box' | 'sphere' | 'hull' | 'capsule' | 'unsupported';
  radius: number;
  dynamic: boolean;
  sphere: boolean;
  /** A capsule (../ref/capsule.ts): only the capsule contacts and raycast variants collide it. */
  capsule?: boolean;
  /** A geometry body (a static mesh, ../shapes.ts geometryOf, or a compound): only the geometry path collides it. */
  geometry?: boolean;
  /** A compound (../ref/compound.ts): the shape whose record it uses (compoundSlots). */
  compound?: CompoundShape;
  size: [number, number, number];
  /** The hull it collides as (../shapes.ts hull), when hulls are on. */
  hull?: HullShape;
}

/** A hull's record in the hull buffer (../gpu/wgsl-hull.ts): where, how long, and bodies using it. */
interface HullSlot {
  offset: number;
  size: number;
  refs: number;
}

/** The hull buffer layout of wgsl-hull.ts, as vec4s, at header offset `at`. */
function packHull(shape: HullShape, at: number): Float32Array<ArrayBuffer> {
  const V = shape.vertices.length / 3;
  const F = shape.faces.length;
  const indexCount = shape.faces.reduce((n, f) => n + f.verts.length, 0);
  const I = Math.ceil(indexCount / 4);
  const E = shape.edges.length;
  const out = new Float32Array((2 + V + 2 * F + I + E) * 4);
  const u = new Uint32Array(out.buffer);
  const vs = at + 2;
  const fs = vs + V;
  const is = fs + 2 * F;
  const es = is + I;
  u.set([vs, V, fs, F, es, E, is, shape.rollingCylinder ? 1 : 0], 0);
  for (let v = 0; v < V; v++) out.set(shape.vertices.subarray(v * 3, v * 3 + 3), (2 + v) * 4);
  let index = 0;
  shape.faces.forEach((f, k) => {
    const o = (2 + V + 2 * k) * 4;
    out.set(f.normal, o);
    out[o + 3] = f.d;
    u[o + 4] = index;
    u[o + 5] = f.verts.length;
    for (const v of f.verts) u[(2 + V + 2 * F) * 4 + index++] = v;
  });
  shape.edges.forEach((e, k) => u.set(e, (2 + V + 2 * F + I + k) * 4));
  return out;
}

/** Separation up to which the CPU estimate counts a pair as touching (resting exactly = 0). */
const TOUCH_TOLERANCE = 1e-3;

/**
 * Pairs the GPU broadphase will report for these bodies (bounding spheres and world AABBs
 * overlap, not both static), counted on a CPU hash grid, and how many of them touch (the
 * narrowphase's separating-axis test, so each will need a manifold); used to size the
 * buffers. Also counts each body's touching pairs into `degree` (for the starting colour cap:
 * the colouring's graph is the touching pairs and the joints). `length`: the World's (./units.ts).
 */
function estimatePairs(bodies: Rigid[], degree: Int32Array, length = 1): { pairs: number; touching: number } {
  const tolerance = TOUCH_TOLERANCE * length;
  // A particle is a sphere of its radius, and two particles never make a pair (D1-5)
  const round = (b: Rigid) => b.particle || isSphere(b);
  const n = bodies.length;
  // World axes of each body, and its world AABB half extents
  const axes = bodies.map((b) =>
    [0, 1, 2].map((k) => {
      const e = [0, 0, 0];
      e[k] = 1;
      return rotate(vec3(), b.positionAng, e);
    }),
  );
  const half = bodies.map((b, i) => {
    if (round(b)) return [b.radius, b.radius, b.radius];
    const h = [0, 0, 0];
    for (let k = 0; k < 3; k++) for (let c = 0; c < 3; c++) h[c] += b.size[k] * 0.5 * Math.abs(axes[i][k][c]);
    return h;
  });
  // The GPU's classification (uploadStatics, radii.ts): up to MAX_LARGE bodies above LARGE_FACTOR x the
  // median radius are tested against everything; the rest size the grid cells
  const maxSmall = largestSmall(Float64Array.from(bodies, (b) => b.radius));
  const cell = Math.max(2 * maxSmall, 1e-3 * length);
  const overlap = (i: number, j: number) => {
    const a = bodies[i];
    const b = bodies[j];
    if ((a.mass <= 0 && b.mass <= 0) || (a.particle && b.particle)) return false;
    const d = [0, 1, 2].map((k) => a.positionLin[k] - b.positionLin[k]);
    const r = a.radius + b.radius;
    if (d[0] * d[0] + d[1] * d[1] + d[2] * d[2] > r * r) return false;
    return d.every((x, k) => Math.abs(x) <= half[i][k] + half[j][k]);
  };
  const dot = (u: ArrayLike<number>, v: ArrayLike<number>) => u[0] * v[0] + u[1] * v[1] + u[2] * v[2];
  const touches = (i: number, j: number) => {
    const a = bodies[i];
    const b = bodies[j];
    const d = [0, 1, 2].map((k) => b.positionLin[k] - a.positionLin[k]);
    const [sa, sb] = [round(a), round(b)];
    if (sa && sb) return Math.hypot(d[0], d[1], d[2]) <= a.radius + b.radius + tolerance;
    if (sa || sb) {
      // Distance from the sphere's centre to the box
      const [box, r, sign] = sa ? [j, a.radius, -1] : [i, b.radius, 1];
      let distSq = 0;
      for (let k = 0; k < 3; k++) {
        const out = Math.abs(sign * dot(d, axes[box][k])) - bodies[box].size[k] * 0.5;
        if (out > 0) distSq += out * out;
      }
      return distSq <= (r + tolerance) ** 2;
    }
    const radius = (body: number, axis: ArrayLike<number>) =>
      bodies[body].size[0] * 0.5 * Math.abs(dot(axes[body][0], axis)) +
      bodies[body].size[1] * 0.5 * Math.abs(dot(axes[body][1], axis)) +
      bodies[body].size[2] * 0.5 * Math.abs(dot(axes[body][2], axis));
    const separated = (axis: ArrayLike<number>) => {
      const len = Math.hypot(axis[0], axis[1], axis[2]);
      if (len < 1e-6 * length) return false;
      return Math.abs(dot(d, axis)) - radius(i, axis) - radius(j, axis) > tolerance * len;
    };
    for (let k = 0; k < 3; k++) if (separated(axes[i][k]) || separated(axes[j][k])) return false;
    for (const u of axes[i]) {
      for (const v of axes[j]) if (separated([u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]])) return false;
    }
    return true;
  };
  const large = new Set<number>();
  const grid = new Map<number, number[]>();
  const key = (x: number, y: number, z: number) => ((x * 73856093) ^ (y * 19349663) ^ (z * 83492791)) >>> 0;
  const cellOf = (i: number) => [0, 1, 2].map((k) => Math.floor(bodies[i].positionLin[k] / cell));
  for (let i = 0; i < n; i++) {
    if (bodies[i].radius > maxSmall) {
      large.add(i);
      continue;
    }
    const [x, y, z] = cellOf(i);
    const k = key(x, y, z);
    const list = grid.get(k);
    if (list) list.push(i);
    else grid.set(k, [i]);
  }
  let count = 0;
  let touching = 0;
  for (let i = 0; i < n; i++) {
    if (large.has(i)) continue;
    const [x, y, z] = cellOf(i);
    // Two cells sharing a hash bucket can count a pair twice: fine for an estimate
    for (let dz = -1; dz <= 1; dz++)
      for (let dy = -1; dy <= 1; dy++)
        for (let dx = -1; dx <= 1; dx++) {
          for (const j of grid.get(key(x + dx, y + dy, z + dz)) ?? []) {
            if (j < i && overlap(i, j)) {
              count++;
              if (touches(i, j)) {
                touching++;
                degree[i]++;
                degree[j]++;
              }
            }
          }
        }
  }
  for (const l of large) {
    for (let j = 0; j < n; j++) {
      if (j !== l && (!large.has(j) || j < l) && overlap(l, j)) {
        count++;
        if (touches(l, j)) {
          touching++;
          degree[l]++;
          degree[j]++;
        }
      }
    }
  }
  return { pairs: count, touching };
}

/** Body indices sorted along a Z-order (Morton) curve of their positions, 10 bits per axis. */
function mortonOrder(bodies: Rigid[]): number[] {
  const lo = [Infinity, Infinity, Infinity];
  const hi = [-Infinity, -Infinity, -Infinity];
  for (const b of bodies) {
    for (let k = 0; k < 3; k++) {
      lo[k] = Math.min(lo[k], b.positionLin[k]);
      hi[k] = Math.max(hi[k], b.positionLin[k]);
    }
  }
  const spread = (v: number) => {
    let x = v & 0x3ff;
    x = (x | (x << 16)) & 0x30000ff;
    x = (x | (x << 8)) & 0x300f00f;
    x = (x | (x << 4)) & 0x30c30c3;
    x = (x | (x << 2)) & 0x9249249;
    return x;
  };
  const code = bodies.map((b) => {
    const q = [0, 1, 2].map((k) => Math.min(1023, Math.floor(((b.positionLin[k] - lo[k]) / Math.max(hi[k] - lo[k], 1e-9)) * 1024)));
    return (spread(q[0]) | (spread(q[1]) << 1) | (spread(q[2]) << 2)) >>> 0;
  });
  return bodies.map((_, i) => i).sort((a, b) => code[a] - code[b] || a - b);
}

/** Internal collision replacement. Encoding runs after beginFrame and before adjacency.
 * The solver owns the installed backend and destroys it on replacement/destruction.
 */
export interface GpuCollisionBackend3D {
  prepare(solver: GpuSolver3D): void;
  encode(pass: GPUComputePassEncoder, context: GpuCollisionContext3D): void;
  destroy(): void;
}
export interface GpuCollisionContext3D {
  bodies: GPUBuffer; params: GPUBuffer; counters: GPUBuffer;
  statics: GPUBuffer; joints: GPUBuffer; filters: GPUBuffer;
  contacts: GPUBuffer; previousContacts: GPUBuffer; manifolds: GPUBuffer;
}

export class GpuSolver3D {
  readonly device: GPUDevice;
  /** The fixed storage plan this solver was built with, or null when its storage adapts. */
  readonly fixed: FixedStoragePlan | null;
  /** Every buffer this solver makes, its growth, the contact parity and the buffer generation (./solver-storage.ts). */
  private readonly storage: SolverStorage3D;
  /** Hull references held by pins (pinHull), so an unpin can never release a body's reference. */
  private readonly hullPins = new Map<HullShape, number>();
  private collisionBackend: GpuCollisionBackend3D | null = null;
  /** Counts (and, holding, holds) steps that overflow contact storage; null without the option. */
  private readonly guard: OverflowGuard3D | null = null;
  /** The overflow guard's mode (GpuSolverOptions.overflowGuard), or null. */
  get overflowGuard(): OverflowGuardMode | null { return this.guard?.mode ?? null; }
  /** adapt() found storage overflowing and unable to grow past the device's binding limit. */
  private storageAtLimit = false;
  /**
   * Whether the next step holds if it overflows: a holding guard, the built-in narrowphase (a
   * backend's frames stay as it documents them) and storage that can still grow.
   */
  get holding(): boolean { return (this.guard?.mode === 'hold' || this.guard?.mode === 'rewind') && !this.collisionBackend && !this.storageAtLimit; }
  /**
   * Pairs, touching pairs and contact points the last adapt() found the scene needs (what did not
   * fit upstream extrapolated downstream), the base addBodies adds a batch's estimate to.
   */
  private demand = { pairs: 0, manifolds: 0, contacts: 0 };
  /** Currently installed advanced backend, or null for the standard narrowphase. */
  get activeCollisionBackend(): GpuCollisionBackend3D | null { return this.collisionBackend; }
  readonly params: GpuParams3D = gpuParams3D();

  /** Rigid bodies: slots 0 to bodyCount. */
  bodyCount = 0;
  /** Body slots, the particle region's included. */
  readonly bodyCapacity: number;
  /** First slot of the particle region, a multiple of 256 (0 with none). Rigid bodies stay below it. */
  readonly particleBase: number = 0;
  /** Slots of the particle region (GpuSolverOptions.maxParticles); 0: a rigid-only solver. */
  readonly particleCapacity: number = 0;
  /** Particles in the region: slots particleBase to particleBase + particleCount. */
  particleCount = 0;
  /**
   * Block slots the per-block kernels dispatch over (params.bodyCount): the rigid bodies, then,
   * with particles, the empty slots below particleBase (disabled records) and the particles.
   */
  get blockSlots(): number {
    return this.particleCount > 0 ? this.particleBase + this.particleCount : this.bodyCount;
  }
  readonly lifecycle: Uint8Array;
  readonly customShaders: boolean;
  /**
   * The distance-element code compiled into the solve module, from the reference at construction
   * (distance elements arrive only from it: seedFrom refuses a different set).
   */
  private readonly distance: DistanceCode;
  /**
   * Whether the solve module holds the hinge rows (T_HINGE): from the reference at construction, or
   * since the first appendHinges (enableHinges). Without a hinge the modules are the ones every
   * solver compiled before hinges.
   */
  private hinge = false;
  /** Whether the solve module holds the slider rows (T_SLIDER, ./wgsl-slider.ts), as `hinge` (enableSliders). */
  private slider = false;
  /**
   * Whether the hinge rows take position motors (./wgsl-hinge-servo.ts, STE-3338): from the
   * reference at construction, or since the first one (enableHingeServo). Without one the modules
   * are the hinge modules as before, byte for byte.
   */
  private servo = false;
  /**
   * Whether the fixed joints' fracture test takes a pull threshold of its own (./wgsl-joint-pull.ts,
   * STE-3338): from the reference at construction, or since the first joint with one
   * (enablePullThreshold). Without one the modules are the ones solvers compiled before, byte for byte.
   */
  private pull = false;
  /**
   * Whether the solve and particle modules hold the distance elements' strain-limit rows
   * (./wgsl-strain-limit.ts): from the reference at construction, or since the first appendDistances
   * with a limit (enableStrainLimits). Without one the modules are the ones solvers compiled before.
   */
  private strainLimit = false;
  /**
   * Whether the solve, particle and topology modules hold the bending elements (T_BEND,
   * ./wgsl-bending.ts, STE-3653 D3-3/D3-4): from the reference at construction, or since the first
   * appendBends (enableBending). Without one every module and buffer size is as before.
   */
  private bending = false;
  /**
   * Whether the particle and topology modules hold the aero elements (T_AERO, ./wgsl-aero.ts,
   * STE-3653 D3-5): from the reference at construction, or since the first appendAeros
   * (enableAero). Implies `bending` (the four-endpoint variants).
   */
  private aero = false;
  /**
   * Whether the solve, particle and topology modules hold vertex–triangle self-contact (./wgsl-mesh-contact.ts,
   * STE-3691 S1): since the first setMeshContact. Implies `bending` (the four-endpoint variants).
   */
  private meshCode = false;
  /** The mesh contact passes and their buffer (setMeshContact), or null. */
  private meshContact: MeshContactStage3D | null = null;
  /** The margin fraction meshContacts was compiled with. */
  private meshMargin = 0.1;
  /**
   * Edge–edge self-contact for the next setMeshContact that names none (STE-3691 S2): 'hash' (the edge hash, D2's
   * bake-off winner, docs/SELF_CONTACT_DESIGN.md §11), or 'off' for vertex–triangle contact only (S1).
   */
  meshEdgeMode: MeshEdgeMode = 'hash';
  /**
   * The candidate tests' pad for the next setMeshContact that names none (STE-3691, docs/SELF_CONTACT_DESIGN.md §15):
   * 'relative' (the default), or opt-in 'directional' (the closing if one side stops dead).
   */
  meshPad: MeshPad = 'relative';
  /**
   * Whether the particle and topology modules hold the tet elements (T_TET, ./wgsl-tet.ts, STE-3658 D5):
   * from the reference at construction, or since the first appendTets (enableTets). Implies `bending`
   * (the four-endpoint variants).
   */
  private tet = false;
  /**
   * Whether the tet rows hold their strain-rate damping rows (./wgsl-tet.ts, STE-3658 roadmap item 2, 2026-12-05):
   * from the reference at construction, or since the first damped appendTets (enableTetDamping). Without one the
   * tet rows are the text they were.
   */
  private tetDamping = false;
  /**
   * Whether the particle primal holds the rods' stretch-shear rows and the stage runs their orientation pass
   * (T_ROD, ./wgsl-rod.ts, STE-3657): from the reference at construction, or since the first appendRods
   * (enableRods). Without one every module and the encoding are as before.
   */
  private rod = false;
  /** Joint slots of a reference's table forces, for rod links (writeJoint); rebuilt when the reference's list changes. */
  private refSlots: { forces: unknown[]; count: number; slots: Map<unknown, number> } | null = null;
  /**
   * Whether the particle module holds the damping rows (./wgsl-damping.ts, STE-3653 D3-6): from the
   * reference at construction, or since the first damped appendDistances or appendBends
   * (enableDamping). Without one every module is as before.
   */
  private damping = false;
  /** The topology kernels without the bending variant (enableBending rewrites them). */
  private topologyBase = '';
  /** GpuSolverOptions.joints, checked; null: the default modules. */
  private readonly jointTuning: Readonly<JointTuning> | null;
  /** GpuSolverOptions.deepContacts, checked; null: the default modules. */
  readonly deepContacts: ReturnType<typeof checkDeepContacts>;
  /** GpuSolverOptions.units, or null. */
  readonly units: WorldUnits | null;
  /** GpuSolverOptions.stepStartArms. */
  readonly stepStartArms: boolean;
  /** GpuSolverOptions.clashFallback. */
  readonly clashFallback: ClashFallback;
  /** GpuSolverOptions.ccdTurnCompounds (true unless set false: it follows CCD). */
  readonly ccdTurnCompounds: boolean;
  /** GpuSolverOptions.ccdDynamic. */
  readonly ccdDynamic: boolean;
  readonly ccdRotation: boolean;
  /** GpuSolverOptions.ccdCapsuleTouchingFirst. */
  readonly ccdCapsuleTouchingFirst: boolean;
  /** GpuSolverOptions.ccdInertOpenRows. */
  readonly ccdInertOpenRows: boolean;
  /** GpuSolverOptions.bodyFrameInertia. */
  readonly bodyFrameInertia: boolean;
  /** GpuSolverOptions.exactSpin. */
  readonly exactSpin: boolean;
  /** GpuSolverOptions.frictionPenaltyReset. */
  readonly frictionPenaltyReset: boolean;
  /** GpuSolverOptions.frictionPenaltyCap. */
  readonly frictionPenaltyCap: boolean;
  /** GpuSolverOptions.sharedFrictionPenalty. */
  readonly sharedFrictionPenalty: boolean;
  /** GpuSolverOptions.staticFrictionFloor. */
  readonly staticFrictionFloor: boolean;
  /** GpuSolverOptions.releaseSlidingAnchors. */
  readonly releaseSlidingAnchors: boolean;
  /** GpuSolverOptions.stickByForce. */
  readonly stickByForce: boolean;
  /** GpuSolverOptions.frictionCombine. */
  readonly frictionCombine: FrictionCombine;
  readonly restitutionCombine: RestitutionCombine;
  /** GpuSolverOptions.stickSlipLimit. */
  readonly stickSlipLimit: number | undefined;
  /** GpuSolverOptions.startAtRestMovingSupport. */
  readonly startAtRestMovingSupport: boolean;
  /** GpuSolverOptions.startAtRestRigidOnly. */
  readonly startAtRestRigidOnly: boolean;
  /** GpuSolverOptions.startAtRestHeldUp. */
  readonly startAtRestHeldUp: boolean | 'loose';
  readonly gravityWarmStart: boolean;
  readonly rigidMarginFraction: number | undefined;
  /** GpuSolverOptions.inertialParticleGuess. */
  readonly inertialParticleGuess: boolean;
  /** GpuSolverOptions.rotatingCompaction. */
  readonly rotatingCompaction: boolean;
  /** GpuSolverOptions.gyroscopicMidpoint. */
  readonly gyroscopicMidpoint: boolean;
  /** GpuSolverOptions.hullVertexContacts. */
  readonly hullVertexContacts: boolean;
  /** GpuSolverOptions.solidHeightfields. */
  readonly solidHeightfields: boolean | 'columns';
  /** GpuSolverOptions.gridLevels. */
  readonly gridLevels: 'largest' | 'median';
  /** GpuSolverOptions.particleMarginFraction (undefined: off). */
  readonly particleMarginFraction: number | undefined;
  /** GpuSolverOptions.particlePairMarginFraction (undefined: off). */
  readonly particlePairMarginFraction: number | undefined;
  /** GpuSolverOptions.particleCcd (false: off). */
  readonly particleCcd: boolean | 'particles';
  /** GpuSolverOptions.positionPrecision as given (undefined: decided by bending, see there). */
  private readonly precisionOption: PositionPrecision | 'f32' | undefined;
  /** The precision variant the modules hold (null: plain f32); changes once, when bending turns 'compensated' on. */
  get positionPrecision(): PositionPrecision | null {
    return this.precision;
  }
  private precision: PositionPrecision | null;
  /** GpuSolverOptions.stability, its defaults resolved (null: none of it). */
  readonly stability: Readonly<SolveStability> | null;
  /** Whether the solve module holds the swing-twist limit rows (T_SWING_TWIST), as `hinge` (enableSwingTwist). */
  private swingTwist = false;
  /** @internal World command intent not submitted yet. */
  lifecyclePending: (() => boolean) | null = null;
  readonly bodies: BodyInfo[] = [];
  /** What the CPU keeps of each particle, by index in the region. */
  private readonly particleInfo: BodyInfo[] = [];
  /**
   * Hull shapes collide as hulls (./wgsl-hull.ts). The contacts module then binds a ninth storage
   * buffer, over WebGPU's default of eight per stage: on by default where the device allows it
   * (request maxStorageBuffersPerShaderStage >= 9), else hulls collide as their bounding boxes.
   */
  readonly hulls: boolean;
  /** The hull buffer (layout in ./wgsl-hull.ts), for passes of your own: it's replaced as it grows. */
  get hullStorage(): GPUBuffer {
    return this.storage.hullBuffer;
  }
  /** The geometry buffer's blocks (./geometry-buffer.ts): hull records and `allocateGeometry`'s, one address space. */
  private geometry = new GeometryAllocator();
  private readonly hullSlots = new Map<HullShape, HullSlot>();
  /** Compound records (STE-3343 WC-10) in the geometry buffer, one a shape, kept while a body uses it. */
  private readonly compoundSlots = new Map<CompoundShape, { offset: number; refs: number }>();
  /** A native hull body has been uploaded (sticky): with compounds too, their variant collides it as a hull. */
  private nativeHullsSeen = false;
  /** @internal One past the last vec4 of the geometry buffer ever handed out (the hull buffer's `top`; tests read it). */
  get hullTop(): number {
    return this.geometry.top;
  }
  /** @internal Freed blocks (offset, size in vec4s) of the geometry buffer, reused first-fit (tests read them). */
  get hullFree(): ReadonlyArray<{ readonly offset: number; readonly size: number }> {
    return this.geometry.free;
  }
  /** Blocks `allocateGeometry` handed out and `freeGeometry` has not taken back: header offset -> size in vec4s. */
  private readonly geometryBlocks = new Map<number, number>();
  /** GPU slot of each of the reference's bodies (identity unless spatially sorted). */
  readonly refToGpu: Int32Array;
  jointCount = 0;
  /** Per joint slot: type, bodyA (-1 = world), bodyB, 0. */
  private info = new Int32Array(0);
  /** IgnoreCollision pairs as [hi, lo]. */
  /** Broadphase pairs the pair list holds. */
  get pairCapacity(): number {
    return this.storage.pairCapacity;
  }
  /** Contact pairs (manifolds): one per broadphase pair that touches. */
  get manifoldCapacity(): number {
    return this.storage.manifoldCapacity;
  }
  get contactCapacity(): number {
    return this.storage.contactCapacity;
  }
  /** Colours the colouring may use and the solver dispatches (grows via `adapt`). */
  colorCap = 12;
  /**
   * Validation: when set, bodies take these colours (primal passes run in colour order) and
   * the colouring kernels are skipped. See `sequentialColors`. A colouring here that gives two
   * connected bodies one colour is not marked as clashing, so with `fuseSparseColors` its result
   * can differ from the per-colour dispatches' (docs/FINDINGS.md 2026-12-05, STE-3757).
   */
  fixedColors: Uint32Array<ArrayBuffer> | null = null;
  /**
   * Threads per body in each colour's primal, by the colour's size (PRIMAL_LANES_WGSL): one
   * from primalLanes[0] bodies up, two from [1], four from [2], else eight (rounded to powers
   * of two). More lanes shorten a body's serial chain of dependent loads, which is what
   * bounds a small colour; a big colour fills the GPU anyway and pays for the reduction.
   */
  primalLanes: [number, number, number] = [2 ** 31, 2 ** 15, 2 ** 12];
  /** Encode each phase as its own compute pass even when not profiling. */
  splitPasses = false;
  /**
   * Experimental tail fusion, off by default. Both paths retain the same colour/chunk order
   * for clashing colours; see docs/FINDINGS.md for the earlier scheduling race and validation.
   */
  fuseSparseColors = false;
  private useSparseColors = false;
  /** GpuSolverOptions.directPrimal and skipRigidPrimal (STE-3690). */
  readonly directPrimal: boolean;
  readonly skipRigidPrimal: boolean;
  private particleIters: number | null = null;
  /**
   * Iterations of the particle primal passes a step (2026-12-04, STE-3653; opt-in): null (the default) runs
   * params.iterations of both kinds. A count other than params.iterations runs the particle passes that many
   * times and the rigid primal params.iterations times in one loop of the larger; an iteration past one kind's
   * count runs the other kind's passes and the dual of only the rows it moved (./wgsl-split-iterations.ts,
   * compiled the first time the counts differ). Equal counts encode what null does. Needs a particle region and
   * the built-in solve module.
   */
  get particleIterations(): number | null {
    return this.particleIters;
  }
  set particleIterations(n: number | null) {
    if (n === null) {
      this.particleIters = null;
      return;
    }
    if (!Number.isSafeInteger(n) || n < 0) throw new RangeError(`GpuSolver3D.particleIterations must be null or a nonnegative integer, not ${String(n)}`);
    if (this.particleCapacity === 0) throw new Error('GpuSolver3D.particleIterations needs a particle region (maxParticles)');
    if (this.solve.custom) throw new Error('GpuSolver3D.particleIterations needs the built-in solve module');
    this.particleIters = n;
  }
  /**
   * @internal Direct primal: workgroups per colour are the last readback's times this (at least
   * 1, at most the device limit). Any value gives the same bits; it only trades launched
   * workgroups against chunks per workgroup when a colour grows between readbacks.
   */
  directHeadroom = 1;
  /** Bumped by every change after which the last readback's colour sizes are stale. */
  private directEpoch = 0;
  /**
   * Direct dual (directPrimal with sleep, STE-3332): workgroups for every joint and contact pair at
   * the last counters readback; null (the indirect dual) until the first.
   */
  private dualWorkgroups: number | null = null;
  /** forceDualWorkgroups' gated count (tests only), until the next readCounters. */
  private forcedGated: number | null = null;
  /** Whether the dual has its direct variant: directPrimal with directDual (default: with sleep; STE-3332). */
  private readonly directDual: boolean;
  /** The fewest workgroups a direct primal colour or the direct dual launches: DIRECT_FLOOR with sleep, else 1. */
  private readonly directFloor: number;
  /** The epoch, colour cap and lanes rule the last encoded step ran with (readCounters takes them). */
  private stepDirect = { epoch: -1, cap: 0, lanes: '', frozen: false };
  /** The colour sizes from the last valid readback, as workgroups (k * MAX_COLORS + colour), with what they are valid for. */
  private directSizes: { epoch: number; cap: number; lanes: string; workgroups: Uint32Array; forced?: boolean } | null = null;
  /** Whether a rigid slot holds a body with mass (D2), refreshed when radiiDirty says bodies changed. */
  private anyDynamicRigid = true;
  /** GpuSolverOptions.staticColors and blockPrimal (STE-3288). */
  readonly staticColors: boolean;
  readonly blockPrimal: boolean;
  readonly greedyColors: boolean;
  /** The epoch the host last coloured the particles for (greedyColors). */
  private seededEpoch = -1;
  /**
   * Static colours: the frozen colouring, or null while the colouring runs each step. `epoch`, `cap` and `lanes` (the
   * lanes rule its counts were made with) are what it holds for, `colors` the colours it uses; `exact` its workgroups per primal pass and colour (k * MAX_COLORS +
   * colour, 0: empty), known from the first readback of a frozen step, and `blocks` the block primal's plan, made
   * with it.
   */
  private frozen: { epoch: number; cap: number; lanes: string; colors: number; exact: Uint32Array | null; blocks: (BlockPlan & { key: number }) | null } | null = null;
  private blockPlans = 0;
  /** The colours of the last frozen colouring (what a frozen step's counters report, thawed since or not). */
  private frozenUsed = 0;
  /** The third and fourth ends of a bending, aero or tet record, two a joint slot (−1: none): what info does not hold. */
  private moreEnds = new Int32Array(0);
  private tailBodies = Infinity;
  /** GpuSolverOptions.capacity.staging (0: absent): the staging buffer's least size once the geometry path is in use. */
  private readonly leastStaging: number;
  private shrinkVotes = 0;
  /** Bodies asleep at the last readSleep (with sleep: no colour-cap shrink while any is, STE-3738). */
  private sleepingAtLastRead = 0;
  /** Jones-Plassmann rounds per step (even); adapted to the clash count by `adapt`. */
  colorRounds: number;

  readonly bodyBuffer: GPUBuffer;
  /** The collision filters, for passes of your own (two u32 per body: groups, collides with). */
  get filterStorage(): GPUBuffer {
    return this.storage.filterBuffer;
  }
  private readonly sensorProof: boolean;
  private sensorFlags: Uint8Array;
  private nativeSensors = false;
  private readonly worldAnchorRows = new Map<number, { b: number; local: number[] }>();
  /** Target records (GpuSolverOptions.maxTargets); 0: no targets. */
  readonly targetCapacity: number = 0;
  /** The targets pre-pass and the host copies of its records (./targets.ts); null without targets. */
  private targets: TargetStage3D | null = null;
  /** This step's GpuStepOptions.targetFraction, written to Params.pad1 when there are targets. */
  private targetFraction = 1;

  /** @internal Whether setBodyAux applies: built-in shaders (a custom solve module may ignore the record). */
  get supportsBodyAux(): boolean {
    return !this.customShaders && this.solve.integrated;
  }
  /** @internal Built-in standard candidate support; proof/custom modes are separate. */
  get supportsNativeSensors(): boolean {
    return !this.destroyed && !this.sensorProof && !this.customShaders && !this.collisionBackend;
  }
  /** @internal Activation keeps native variants/backend refusal for the solver's lifetime. */
  get nativeSensorsActive(): boolean { return this.nativeSensors; }
  /**
   * The pair records and contact points the last step wrote, and the counters (C_MANIFOLDS: how
   * many pairs), for passes of your own between steps: replaced as they grow, and swapped each step.
   */
  get contactStorage(): { manifolds: GPUBuffer; contacts: GPUBuffer; counters: GPUBuffer } {
    const last = 1 - this.storage.parity;
    return { manifolds: this.storage.manifoldBuffers[last], contacts: this.storage.contactBuffers[last], counters: this.storage.counterBuffer };
  }
  /**
   * @internal Both contact storages a step can leave (`contactStorage` is entry 1 − parity), so a
   * pass over them can make its bind groups for either before stepping (ContactWatch.prewarm).
   */
  contactStorages(): [{ manifolds: GPUBuffer; contacts: GPUBuffer; counters: GPUBuffer }, { manifolds: GPUBuffer; contacts: GPUBuffer; counters: GPUBuffer }] {
    return [0, 1].map((i) => ({ manifolds: this.storage.manifoldBuffers[i], contacts: this.storage.contactBuffers[i], counters: this.storage.counterBuffer })) as [
      { manifolds: GPUBuffer; contacts: GPUBuffer; counters: GPUBuffer },
      { manifolds: GPUBuffer; contacts: GPUBuffer; counters: GPUBuffer },
    ];
  }
  /**
   * The buffers the last submitted step used, for passes of your own between steps: bodies,
   * joints and their info, counters, both contact and manifold halves (`written` is
   * `contactStorage`'s), hulls and filters, with their capacities. Their records are
   * SOLVER_BUFFERS_3D's (./buffer-descriptor.ts). Make bind groups over them again when
   * `generation` changes; it changes only when one of them is replaced.
   */
  buffers(): SolverBuffers3D {
    const last = 1 - this.storage.parity;
    return {
      version: BUFFER_DESCRIPTOR_VERSION, step: this.stepCount, generation: this.storage.bufferGeneration,
      bodies: this.bodyBuffer, joints: this.storage.jointBuffer, jointInfo: this.storage.infoBuffer, counters: this.storage.counterBuffer,
      contacts: { written: this.storage.contactBuffers[last], previous: this.storage.contactBuffers[this.storage.parity] },
      manifolds: { written: this.storage.manifoldBuffers[last], previous: this.storage.manifoldBuffers[this.storage.parity] },
      hulls: this.storage.hullBuffer, filters: this.storage.filterBuffer, capacities: this.storage.bufferCapacities(),
      particleBase: this.particleBase, particleCount: this.particleCount, particleCapacity: this.particleCapacity,
      targets: this.storage.targetBuffer, targetCapacity: this.targetCapacity,
    };
  }
  /** The unit of stiffness (N/m): 1 without units. */
  private get stiffnessUnit(): number { return this.units ? unitScale(this.units, 0, 1, -2) : 1; }
  /** Bytes of caller-owned scratch for GpuStepOptions.contactTrials, with fixed storage. */
  get contactTrialBytes(): number {
    if (!this.fixed) throw new Error('contactTrials needs fixed storage');
    return this.bodyBuffer.size + this.storage.contactBuffers[0].size;
  }
  /** Steps taken (the reuse bookkeeping's clock; starts at 1). */
  private stepCount = 0;
  private encodingTrials = false;
  private manifoldsValid = false;
  private previousDeepestBoxWitness = false;
  // A step's uploads are written into these and copied out by writeBuffer, so it allocates none
  private readonly paramData = new ArrayBuffer(PARAM_WORDS * 4);
  private readonly paramF32 = new Float32Array(this.paramData);
  private readonly paramU32 = new Uint32Array(this.paramData);
  /** The collision's host scalars, rewritten each step */
  private readonly collisionInput: CollisionInput = { parity: 0, bodyCount: 0, backend: null, updateRefs: false, reuseManifolds: false, fixedLarge: false, prepareSensors: false };
  /** The solve's host scalars, rewritten each step */
  private readonly solveInput: SolveInput = { parity: 0, bodyCount: 0, jointCount: 0, iterations: 0, particleIterations: 0, colorCap: 0, sparseTail: false, liveWorldAnchors: false, direct: null, dualWorkgroups: null, rigidPrimal: true, exact: false, blocks: null };

  private cellSize = 1;
  /** The particle contact distance this step uses (Params.up.w), and the one the grid cells were sized with. */
  private particleSpeculation = 0;
  /** This step's CCD threshold (GpuParams3D.ccdMinSpeed, checked), Params.fineGrid.w; 0 when off. */
  private ccdSpeed = 0;
  private gridSpeculation = 0;
  private coarseDynamic = false;
  private fineCellSize = 1;
  private fineRadius = 0;
  private maxSmallRadius = 0;
  private largeCount = 0;
  private noCollideCount = 0;
  /**
   * The static tables are rebuilt lazily: the body-size classes when a radius changed (never
   * when a body is rewritten at its old size, as a voxel destruction demo's are, many times a
   * second), the no-collide list when joints came or went (merged into the kept sorted list, not
   * rebuilt from every joint). Both used to be rebuilt from scratch at every body write: a sort
   * of 80k radii and of every joint ever made, 11 ms, each time such a demo froze its debris.
   */
  private radiiDirty = true;
  private large: number[] = [];
  /** No-collide entries (hi, lo, joint slot or IGNORE_SLOT for IgnoreCollision), sorted by (hi, lo). */
  private readonly noCollideTable = new NoCollideTable();
  /** Self-colliding particle ranges as body indices, [first, end) pairs, sorted and disjoint (setSelfCollisionRanges). */
  private selfRanges: number[] = [];
  private selfRangesDirty = false;
  /** Joint slots released (releaseJoints), for appendJoints to fill before growing. */
  private freeSlots: number[] = [];

  /** Broadphase, narrowphase, manifold reuse, the args kernels and sensor preparation (./collision-stage.ts); made with the pipelines. */
  private collision!: CollisionStage3D;
  /** Adjacency, colouring and the colour arguments (../../core/topology-stage.ts); made with the pipelines. */
  private topology!: TopologyStage;
  /** Warm starts, primal, dual and velocities (./solve-stage.ts); made with the pipelines. */
  private solve!: SolveStage3D;
  /** The island passes (./islands.ts), only with GpuSolverOptions.islands. */
  private islands: IslandStage3D | null = null;
  /** CCD's turn check after the solve (./ccd-turn.ts, STE-3746), made with CCD's variants. */
  private ccdTurn: CcdTurnStage3D | null = null;
  /** The step the island labels were last made at, and the block slots they cover. */
  private islandStep = 0;
  private islandSlots = 0;
  /** The sleep passes (./sleeping.ts), only with GpuSolverOptions.sleep. */
  private sleepStage: SleepStage3D | null = null;
  /** With sleep, the topology counts a body not yet coloured apart and keeps a sleeping body's colour (makeTopologyWGSL uncolouredApart and keepColours, STE-3738). */
  private readonly uncolouredApart: boolean;
  /** Host changes since the solver was made that sleeping must see (wakes, writes, structure, targets). */
  private sleepEpoch = 0;
  /** The epoch and parameters of the last encoded step, and steps skipped while quiescent. */
  private encodedEpoch = -1;
  private sleepParamsKey = '';
  /** Quiescent (every block asleep, nothing moving, at the epoch recorded): steps are not encoded. */
  private quietEpoch = -1;
  /** Steps not encoded because the world was quiescent (GpuSolver3D.skippedSteps). */
  skippedSteps = 0;
  /** Slots whose sleep the solver forbids (a target moves an anchor on them), and the user's. */
  private readonly targetNoSleep = new Map<number, number>();
  private readonly targetJoint = new Map<number, number>();
  private readonly userNoSleep = new Set<number>();
  /** Fixed bodies a target drives (linkTarget { body }), by target: a teleport probes from them. */
  private readonly targetBodies = new Map<number, number>();
  /** The step the sleep passes last ran in. */
  private sleepStep = 0;
  private timingCallback: ((profile: StepProfile) => void) | null = null;
  private timingBusy = false;
  private destroyed = false;
  /** Internal async backend setup must not bind buffers after teardown. */
  get isDestroyed(): boolean {return this.destroyed;}

  constructor(device: GPUDevice, ref: Solver, options: GpuSolverOptions = {}) {
    if (options.sensorProof !== undefined && typeof options.sensorProof !== 'boolean') throw new Error('sensorProof must be boolean');
    if (options.sensorProof && (options.hulls !== false || options.shaders !== undefined)) throw new Error('sensorProof requires explicit hulls:false and built-in shaders');
    this.sensorProof = options.sensorProof ?? false;
    for (const key of ['directPrimal', 'directDual', 'skipRigidPrimal'] as const) {
      if (options[key] !== undefined && typeof options[key] !== 'boolean') throw new Error(`GpuSolver3D: ${key} must be boolean`);
    }
    if (options.directPrimal && options.shaders?.solve !== undefined) throw new Error('GpuSolver3D: directPrimal needs the built-in solve shaders (a custom solve module has no direct primal)');
    this.directPrimal = options.directPrimal ?? false;
    this.directDual = this.directPrimal && (options.directDual ?? options.sleep !== undefined);
    this.directFloor = this.directPrimal && options.sleep !== undefined ? DIRECT_FLOOR : 1;
    this.skipRigidPrimal = options.skipRigidPrimal ?? false;
    for (const key of ['staticColors', 'blockPrimal', 'greedyColors'] as const) {
      if (options[key] !== undefined && typeof options[key] !== 'boolean') throw new Error(`GpuSolver3D: ${key} must be boolean`);
    }
    this.staticColors = options.staticColors ?? false;
    this.blockPrimal = options.blockPrimal ?? false;
    if (this.staticColors && !this.directPrimal) throw new Error('GpuSolver3D: staticColors needs directPrimal (its counts are direct dispatches)');
    if (this.staticColors && options.sleep !== undefined) throw new Error('GpuSolver3D: staticColors is refused with sleep (a wake changes the constraint graph on the GPU)');
    if (this.staticColors && !((options.maxParticles ?? 0) > 0)) throw new Error('GpuSolver3D: staticColors needs a particle region (maxParticles)');
    if (this.blockPrimal && !this.staticColors) throw new Error('GpuSolver3D: blockPrimal needs staticColors');
    this.greedyColors = options.greedyColors ?? false;
    if (this.greedyColors && !this.staticColors) throw new Error('GpuSolver3D: greedyColors needs staticColors');
    if (this.blockPrimal && options.fixed) throw new Error('GpuSolver3D: blockPrimal is refused with fixed storage (its pass constants are not in the plan)');
    this.leastStaging = Math.ceil(options.capacity?.staging ?? 0);
    if (options.shaders?.solve !== undefined && !/\bfn\s+primalChunks\s*\(/.test(options.shaders.solve)) {
      throw new Error('GpuSolver3D shaders.solve must retain primalChunks and serialize clashing colours in primal/primalSparse; derive the module from the current solveWGSL.');
    }
    this.jointTuning = checkJointTuning(options.joints, 'GpuSolver3D');
    if (this.jointTuning && options.shaders?.solve !== undefined) throw new Error('GpuSolver3D: joints (joint tuning) needs the built-in solve shaders');
    this.units = options.units ?? null;
    if (this.units && options.shaders) throw new Error('GpuSolver3D: units need the built-in shaders');
    this.deepContacts = checkDeepContacts(options.deepContacts, 'GpuSolver3D', this.units?.length);
    if (this.deepContacts && options.shaders?.solve !== undefined) throw new Error('GpuSolver3D: deepContacts needs the built-in solve shaders');
    if (options.stepStartArms !== undefined && typeof options.stepStartArms !== 'boolean') throw new Error('GpuSolver3D: stepStartArms must be boolean');
    if (options.stepStartArms && options.shaders?.solve !== undefined) throw new Error('GpuSolver3D: stepStartArms needs the built-in solve shaders');
    this.stepStartArms = options.stepStartArms ?? false;
    if (options.clashFallback !== undefined && options.clashFallback !== 'serial' && options.clashFallback !== 'parallel') throw new Error("GpuSolver3D: clashFallback must be 'serial' or 'parallel'");
    if (options.clashFallback === 'parallel' && options.shaders?.solve !== undefined) throw new Error("GpuSolver3D: clashFallback 'parallel' needs the built-in solve shaders");
    // Default 'parallel' since 2026-12-06 (STE-3768; docs/FINDINGS.md 2026-12-06); a custom solve module keeps the serial path it must hold
    this.clashFallback = options.clashFallback ?? (options.shaders?.solve !== undefined ? 'serial' : 'parallel');
    if (options.ccdTurnCompounds !== undefined && typeof options.ccdTurnCompounds !== 'boolean') throw new Error('GpuSolver3D: ccdTurnCompounds must be boolean');
    this.ccdTurnCompounds = options.ccdTurnCompounds ?? true;
    if (options.ccdDynamic !== undefined && typeof options.ccdDynamic !== 'boolean') throw new Error('GpuSolver3D: ccdDynamic must be boolean');
    this.ccdDynamic = options.ccdDynamic ?? false;
    if (options.ccdRotation !== undefined && typeof options.ccdRotation !== 'boolean') throw new Error('GpuSolver3D: ccdRotation must be boolean');
    this.ccdRotation = options.ccdRotation ?? false;
    if (this.ccdRotation && (options.shaders?.contacts !== undefined || options.shaders?.solve !== undefined)) throw new Error('GpuSolver3D: ccdRotation needs the built-in contact and solve shaders');
    if (this.ccdDynamic && options.shaders?.contacts !== undefined) throw new Error('GpuSolver3D: ccdDynamic needs the built-in contact shaders');
    if (options.ccdCapsuleTouchingFirst !== undefined && typeof options.ccdCapsuleTouchingFirst !== 'boolean') throw new Error('GpuSolver3D: ccdCapsuleTouchingFirst must be boolean');
    this.ccdCapsuleTouchingFirst = options.ccdCapsuleTouchingFirst ?? false;
    if (options.ccdInertOpenRows !== undefined && typeof options.ccdInertOpenRows !== 'boolean') throw new Error('GpuSolver3D: ccdInertOpenRows must be boolean');
    this.ccdInertOpenRows = options.ccdInertOpenRows ?? false;
    if (this.ccdInertOpenRows && options.shaders?.solve !== undefined) throw new Error('GpuSolver3D: ccdInertOpenRows needs the built-in solve shaders');
    if (options.bodyFrameInertia !== undefined && typeof options.bodyFrameInertia !== 'boolean') throw new Error('GpuSolver3D: bodyFrameInertia must be boolean');
    if (options.bodyFrameInertia && options.shaders?.solve !== undefined) throw new Error('GpuSolver3D: bodyFrameInertia needs the built-in solve shaders');
    this.bodyFrameInertia = options.bodyFrameInertia ?? false;
    if (options.exactSpin !== undefined && typeof options.exactSpin !== 'boolean') throw new Error('GpuSolver3D: exactSpin must be boolean');
    if (options.exactSpin && options.shaders?.solve !== undefined) throw new Error('GpuSolver3D: exactSpin needs the built-in solve shaders');
    this.exactSpin = options.exactSpin ?? false;
    if (options.frictionPenaltyReset !== undefined && typeof options.frictionPenaltyReset !== 'boolean') throw new Error('GpuSolver3D: frictionPenaltyReset must be boolean');
    if (options.frictionPenaltyReset && options.shaders?.solve !== undefined) throw new Error('GpuSolver3D: frictionPenaltyReset needs the built-in solve shaders');
    this.frictionPenaltyReset = options.frictionPenaltyReset ?? false;
    if (options.frictionPenaltyCap !== undefined && typeof options.frictionPenaltyCap !== 'boolean') throw new Error('GpuSolver3D: frictionPenaltyCap must be boolean');
    if (options.frictionPenaltyCap && options.shaders?.solve !== undefined) throw new Error('GpuSolver3D: frictionPenaltyCap needs the built-in solve shaders');
    if (options.frictionPenaltyCap && options.frictionPenaltyReset) throw new Error('GpuSolver3D: frictionPenaltyCap and frictionPenaltyReset are one rule each for the same rows; choose one');
    this.frictionPenaltyCap = options.frictionPenaltyCap ?? false;
    if (options.sharedFrictionPenalty !== undefined && typeof options.sharedFrictionPenalty !== 'boolean') throw new Error('GpuSolver3D: sharedFrictionPenalty must be boolean');
    if (options.sharedFrictionPenalty && options.shaders?.solve !== undefined) throw new Error('GpuSolver3D: sharedFrictionPenalty needs the built-in solve shaders');
    this.sharedFrictionPenalty = options.sharedFrictionPenalty ?? false;
    if (options.startAtRestMovingSupport !== undefined && typeof options.startAtRestMovingSupport !== 'boolean') throw new Error('GpuSolver3D: startAtRestMovingSupport must be boolean');
    if (options.startAtRestMovingSupport && options.shaders?.solve !== undefined) throw new Error('GpuSolver3D: startAtRestMovingSupport needs the built-in solve shaders');
    this.startAtRestMovingSupport = options.startAtRestMovingSupport ?? false;
    if (options.startAtRestRigidOnly !== undefined && typeof options.startAtRestRigidOnly !== 'boolean') throw new Error('GpuSolver3D: startAtRestRigidOnly must be boolean');
    if (options.startAtRestRigidOnly && options.shaders?.solve !== undefined) throw new Error('GpuSolver3D: startAtRestRigidOnly needs the built-in solve shaders');
    this.startAtRestRigidOnly = options.startAtRestRigidOnly ?? false;
    if (options.startAtRestHeldUp !== undefined && typeof options.startAtRestHeldUp !== 'boolean' && options.startAtRestHeldUp !== 'loose') throw new Error("GpuSolver3D: startAtRestHeldUp must be boolean or 'loose'");
    if (options.startAtRestHeldUp && options.shaders?.solve !== undefined) throw new Error('GpuSolver3D: startAtRestHeldUp needs the built-in solve shaders');
    this.startAtRestHeldUp = options.startAtRestHeldUp ?? false;
    if (options.gravityWarmStart !== undefined && typeof options.gravityWarmStart !== 'boolean') throw new Error('GpuSolver3D: gravityWarmStart must be boolean');
    if (options.gravityWarmStart && options.shaders !== undefined) throw new Error('GpuSolver3D: gravityWarmStart needs the built-in contact and solve shaders');
    this.gravityWarmStart = options.gravityWarmStart ?? false;
    this.rigidMarginFraction = checkRigidMarginFraction(options.rigidMarginFraction, 'GpuSolver3D');
    if (this.rigidMarginFraction !== undefined && (options.shaders?.contacts !== undefined || options.shaders?.solve !== undefined)) {
      throw new Error('GpuSolver3D: rigidMarginFraction needs the built-in contact and solve shaders');
    }
    if (options.inertialParticleGuess !== undefined && typeof options.inertialParticleGuess !== 'boolean') throw new Error('GpuSolver3D: inertialParticleGuess must be boolean');
    if (options.inertialParticleGuess && options.shaders?.solve !== undefined) throw new Error('GpuSolver3D: inertialParticleGuess needs the built-in solve shaders');
    this.inertialParticleGuess = options.inertialParticleGuess ?? false;
    if (options.rotatingCompaction !== undefined && typeof options.rotatingCompaction !== 'boolean') throw new Error('GpuSolver3D: rotatingCompaction must be boolean');
    this.rotatingCompaction = options.rotatingCompaction ?? false;
    if (options.gyroscopicMidpoint !== undefined && typeof options.gyroscopicMidpoint !== 'boolean') throw new Error('GpuSolver3D: gyroscopicMidpoint must be boolean');
    if (options.gyroscopicMidpoint && !this.bodyFrameInertia) throw new Error('GpuSolver3D: gyroscopicMidpoint needs bodyFrameInertia (the gyroscopic term is part of it)');
    if (options.gyroscopicMidpoint && options.shaders?.solve !== undefined) throw new Error('GpuSolver3D: gyroscopicMidpoint needs the built-in solve shaders');
    this.gyroscopicMidpoint = options.gyroscopicMidpoint ?? false;
    if (options.positionPrecision !== undefined && options.positionPrecision !== 'compensated' && options.positionPrecision !== 'displacement' && options.positionPrecision !== 'f32') throw new Error("GpuSolver3D: positionPrecision must be 'compensated', 'displacement' or 'f32'");
    if ((options.positionPrecision === 'compensated' || options.positionPrecision === 'displacement') && options.shaders?.solve !== undefined) throw new Error('GpuSolver3D: positionPrecision needs the built-in solve shaders');
    this.precisionOption = options.positionPrecision;
    // layout.ts BODY_UPDATE_GUARD's default applies to the built-in modules; a custom one refuses only an explicit option
    this.stability = options.shaders?.solve !== undefined && options.stability === undefined ? null : checkStability(options.stability, 'GpuSolver3D');
    if (this.stability && options.shaders?.solve !== undefined) throw new Error('GpuSolver3D: stability needs the built-in solve shaders');
    if (options.hullVertexContacts !== undefined && typeof options.hullVertexContacts !== 'boolean') throw new Error('GpuSolver3D: hullVertexContacts must be boolean');
    if (options.releaseSlidingAnchors !== undefined && typeof options.releaseSlidingAnchors !== 'boolean') throw new Error('GpuSolver3D: releaseSlidingAnchors must be boolean');
    if (options.releaseSlidingAnchors && options.shaders?.contacts !== undefined) throw new Error('GpuSolver3D: releaseSlidingAnchors needs the built-in contact shaders');
    if (options.staticFrictionFloor !== undefined && typeof options.staticFrictionFloor !== 'boolean') throw new Error('GpuSolver3D: staticFrictionFloor must be boolean');
    if (options.staticFrictionFloor && options.shaders?.contacts !== undefined) throw new Error('GpuSolver3D: staticFrictionFloor needs the built-in contact shaders');
    this.staticFrictionFloor = options.staticFrictionFloor ?? false;
    this.releaseSlidingAnchors = this.staticFrictionFloor || (options.releaseSlidingAnchors ?? false);
    this.restitutionCombine = checkRestitutionCombine(ref.restitutionCombine, 'GpuSolver3D');
    this.frictionCombine = options.frictionCombine === undefined ? 'geometric' : checkFrictionCombine(options.frictionCombine, 'GpuSolver3D');
    if (this.frictionCombine !== 'geometric' && options.shaders?.contacts !== undefined) throw new Error('GpuSolver3D: frictionCombine needs the built-in contact shaders');
    if (options.stickByForce !== undefined && typeof options.stickByForce !== 'boolean') throw new Error('GpuSolver3D: stickByForce must be boolean');
    if (options.stickByForce && options.shaders?.solve !== undefined) throw new Error('GpuSolver3D: stickByForce needs the built-in solve shaders');
    if (options.stickByForce && options.shaders?.contacts !== undefined) throw new Error('GpuSolver3D: stickByForce needs the built-in contact shaders');
    this.stickByForce = options.stickByForce ?? false;
    if (options.stickSlipLimit !== undefined && !(typeof options.stickSlipLimit === 'number' && Number.isFinite(options.stickSlipLimit) && options.stickSlipLimit > 0)) throw new Error('GpuSolver3D: stickSlipLimit must be a positive finite number');
    if (options.stickSlipLimit !== undefined && !this.stickByForce) throw new Error('GpuSolver3D: stickSlipLimit needs stickByForce');
    this.stickSlipLimit = options.stickSlipLimit;
    if (options.hullVertexContacts && options.shaders?.contacts !== undefined) throw new Error('GpuSolver3D: hullVertexContacts needs the built-in contact shaders');
    // layout.ts HULL_VERTEX_CONTACTS' default applies to the built-in contacts modules; a custom one refuses only an explicit option
    this.hullVertexContacts = options.hullVertexContacts ?? (options.shaders?.contacts === undefined && HULL_VERTEX_CONTACTS);
    if (options.solidHeightfields !== undefined && typeof options.solidHeightfields !== 'boolean' && options.solidHeightfields !== 'columns') throw new Error("GpuSolver3D: solidHeightfields must be boolean or 'columns'");
    this.solidHeightfields = options.solidHeightfields ?? SOLID_HEIGHTFIELDS;
    if (options.gridLevels !== undefined && options.gridLevels !== 'largest' && options.gridLevels !== 'median') throw new Error("GpuSolver3D: gridLevels must be 'largest' or 'median'");
    this.gridLevels = options.gridLevels ?? 'largest';
    this.particleMarginFraction = checkParticleMarginFraction(options.particleMarginFraction, 'GpuSolver3D');
    if (this.particleMarginFraction !== undefined && options.shaders?.contacts !== undefined) throw new Error('GpuSolver3D: particleMarginFraction needs the built-in contact shaders');
    this.particlePairMarginFraction = checkParticlePairMarginFraction(options.particlePairMarginFraction, 'GpuSolver3D');
    if (this.particlePairMarginFraction !== undefined && options.shaders?.contacts !== undefined) throw new Error('GpuSolver3D: particlePairMarginFraction needs the built-in contact shaders');
    if (options.particleCcd !== undefined && typeof options.particleCcd !== 'boolean' && options.particleCcd !== 'particles') throw new Error("GpuSolver3D: particleCcd must be boolean or 'particles'");
    this.particleCcd = options.particleCcd ?? false;
    if (this.particleCcd && options.shaders?.contacts !== undefined) throw new Error('GpuSolver3D: particleCcd needs the built-in contact shaders');
    this.distance = options.distanceElements ? 'rigid' : distanceCode(ref);
    this.hinge = ref.forces.some((f) => f instanceof Hinge);
    this.slider = ref.forces.some((f) => f instanceof Slider);
    this.servo = ref.forces.some((f) => f instanceof Hinge && f.motorPosition && f.motorMaxTorque > 0);
    this.pull = ref.forces.some(pulledJoint);
    if (this.pull && options.shaders?.solve !== undefined) throw new Error('GpuSolver3D: a custom solve module (shaders.solve) has no pull threshold: use the built-in solve shaders, or no Joint fracturePull');
    this.strainLimit = strainLimitCode(ref, 'GpuSolver3D');
    this.aero = ref.forces.some((f) => f instanceof Aero);
    this.tet = ref.forces.some((f) => f instanceof TetElement);
    this.tetDamping = ref.forces.some((f) => f instanceof TetElement && f.damping > 0);
    this.bending = this.aero || this.tet || ref.forces.some((f) => f instanceof QuadraticBending);
    if (this.bending) GpuSolver3D.checkBendingOptions(options, 'GpuSolver3D');
    this.rod = ref.forces.some((f) => f instanceof CosseratRod);
    if (this.rod) GpuSolver3D.checkRodOptions(options, 'GpuSolver3D');
    this.precision = this.precisionFor(this.bending);
    this.damping = dampingCode(ref, 'GpuSolver3D');
    if (this.damping && options.shaders?.solve !== undefined) throw new Error('GpuSolver3D: a custom solve module (shaders.solve) has no damping rows: use the built-in solve shaders');
    if (this.slider && options.shaders?.solve !== undefined) throw new Error('GpuSolver3D: a custom solve module (shaders.solve) has no slider rows: use the built-in solve shaders, or no Slider');
    if (this.hinge && options.shaders?.solve !== undefined) throw new Error('GpuSolver3D: a custom solve module (shaders.solve) has no hinge rows: use the built-in solve shaders, or no Hinge');
    this.swingTwist = ref.forces.some((f) => f instanceof SwingTwist);
    if (this.swingTwist && options.shaders?.solve !== undefined) throw new Error('GpuSolver3D: a custom solve module (shaders.solve) has no swing-twist rows: use the built-in solve shaders, or no SwingTwist');
    if (this.distance !== 'none' && options.shaders?.solve !== undefined) {
      throw new Error('GpuSolver3D: a custom solve module (shaders.solve) has no distance elements: use the built-in solve shaders, or no DistanceConstraint');
    }
    // Rigid bodies keep slots from 0; particles go to the particle region (DEFORMABLES_DESIGN §2.3),
    // in the reference's order wherever they sit among its bodies
    const rigid = ref.bodies.filter((b) => !b.particle);
    const particles = ref.bodies.filter((b) => b.particle);
    const maxParticles = options.maxParticles ?? particles.length;
    if (!(Number.isInteger(maxParticles) && maxParticles >= 0)) throw new Error(`GpuSolver3D: maxParticles is a whole number of slots, not ${maxParticles}`);
    if (particles.length > maxParticles) throw new Error(`GpuSolver3D: the reference has ${particles.length} particles, more than maxParticles (${maxParticles})`);
    if (maxParticles > 0 && options.shaders?.solve !== undefined) {
      throw new Error('GpuSolver3D: a custom solve module (shaders.solve) has no primalParticles, so it cannot solve particles: use the built-in solve shaders, or no particles (maxParticles 0)');
    }
    if (maxParticles > 0 && options.shaders?.contacts !== undefined) {
      throw new Error('GpuSolver3D: a custom contacts module (shaders.contacts) does not collide particles: use the built-in contact shaders, or no particles (maxParticles 0)');
    }
    if (maxParticles > 0 && options.fixed) throw new Error('GpuSolver3D: fixed storage budgets no particle region yet: particles (maxParticles) need adaptive storage');
    const maxTargets = options.maxTargets ?? 0;
    if (!(Number.isInteger(maxTargets) && maxTargets >= 0)) throw new Error(`GpuSolver3D: maxTargets is a whole number of target records, not ${maxTargets}`);
    if (maxTargets > 0 && options.fixed) throw new Error('GpuSolver3D: fixed storage budgets no kinematic targets yet: targets (maxTargets) need adaptive storage');
    if (options.overflowGuard !== undefined && options.overflowGuard !== 'count' && options.overflowGuard !== 'hold' && options.overflowGuard !== 'rewind') throw new Error(`GpuSolver3D: overflowGuard is 'count', 'hold' or 'rewind', not ${String(options.overflowGuard)}`);
    if ((options.overflowGuard === 'hold' || options.overflowGuard === 'rewind') && options.fixed) throw new Error(`GpuSolver3D: fixed storage budgets no held copies: overflowGuard '${options.overflowGuard}' needs adaptive storage ('count' counts)`);
    if (options.islands !== undefined && typeof options.islands !== 'boolean') throw new TypeError(`GpuSolver3D: islands is true or false, not ${String(options.islands)}`);
    if (options.islands && options.fixed) throw new Error('GpuSolver3D: fixed storage budgets no island labels: islands need adaptive storage');
    const sleep = options.sleep === undefined ? null : checkSleepParams(options.sleep, 'GpuSolver3D');
    this.uncolouredApart = sleep !== null;
    if (sleep) {
      if (options.fixed) throw new Error('GpuSolver3D: sleep is refused with fixed storage (it budgets no sleep state, and its colours are the host\'s)');
      if (options.shaders !== undefined) throw new Error('GpuSolver3D: sleep needs the built-in shaders (a custom module may not treat a sleeping body as fixed)');
      if (options.sensorProof) throw new Error('GpuSolver3D: sleep is refused with sensorProof');
    }
    this.targetCapacity = maxTargets;
    this.device = device;
    this.customShaders = options.shaders !== undefined;
    const { dt, gravity, iterations, alpha, betaLin, betaAng, gamma } = ref;
    Object.assign(this.params, { dt, gravity, iterations, alpha, betaLin, betaAng, gamma, up: REF_UP });
    this.bodyCount = rigid.length;
    // A reference with bending elements: 32 rounds, as appendBends sets them (their first colouring
    // left stragglers on the cap's last colour at 16)
    this.colorRounds = options.colorRounds ?? (this.bending ? 32 : 16);
    const plan = (this.fixed = options.fixed ?? null);
    // Only where the device can bind them, whatever the option says (else layouts are invalid)
    this.hulls = (options.hulls ?? true) && device.limits.maxStorageBuffersPerShaderStage >= 9;
    if (plan) this.checkFixedScene(plan, ref, options);

    this.bodyCapacity = plan
      ? plan.bodies
      : options.bodyBuffer
        ? Math.floor(options.bodyBuffer.size / (BODY_FLOATS * 4))
        : maxParticles > 0 && options.bodyCapacity === undefined
          ? Math.ceil((this.bodyCount + 1024) / COLOR_WG) * COLOR_WG + maxParticles
          : Math.max(options.bodyCapacity ?? this.bodyCount + 1024, this.bodyCount, 1);
    if (this.particleMarginFraction !== undefined && maxParticles === 0) throw new Error('GpuSolver3D: particleMarginFraction needs a particle region (maxParticles)');
    if (this.particlePairMarginFraction !== undefined && maxParticles === 0) throw new Error('GpuSolver3D: particlePairMarginFraction needs a particle region (maxParticles)');
    if (this.particleCcd && maxParticles === 0) throw new Error('GpuSolver3D: particleCcd needs a particle region (maxParticles)');
    if (maxParticles > 0) {
      // At the top of the capacity, from a multiple of COLOR_WG: each colour's particles are then
      // whole colouring workgroups, the second half of the histogram (wgsl-topology.ts)
      this.particleBase = Math.floor((this.bodyCapacity - maxParticles) / COLOR_WG) * COLOR_WG;
      this.particleCapacity = maxParticles;
      this.particleCount = particles.length;
      if (!(this.particleBase >= this.bodyCount)) {
        throw new Error(`GpuSolver3D: ${this.bodyCapacity} body slots cannot hold ${this.bodyCount} rigid bodies below ${maxParticles} particle slots starting at a multiple of ${COLOR_WG}`);
      }
    }
    this.lifecycle = new Uint8Array(this.bodyCapacity);
    this.sensorFlags = new Uint8Array(this.sensorProof ? this.bodyCapacity : 0);
    if (this.bodyCapacity < this.bodyCount) throw new Error('body buffer too small');
    // The body buffer and the buffers that never grow (a throw there releases what it made)
    const counterWords = this.ccdDynamic ? DYNAMIC_CCD_WORDS : this.particleCcd ? PCCD_COUNTER_WORDS : COUNTER_WORDS;
    this.storage = new SolverStorage3D(device, plan, this.bodyCapacity, options.bodyBuffer, this.particleCapacity, counterWords);
    if (this.bending) this.storage.jointArity = 4;
    this.bodyBuffer = this.storage.bodyBuffer;
    // From here on a throw releases what this solver made (never a caller's body buffer or device)
    try {
      const initial = options[worldPipelines];
      this.createPipelines(options.shaders ?? {}, initial);
      if (options.overflowGuard) this.guard = new OverflowGuard3D(device, options.overflowGuard, initial);
      // Their own layout, module and label buffer; bound with the other stages (rebuildBindings)
      if (options.islands) this.islands = new IslandStage3D(device, this.storage, this.bodyCapacity);
      this.storage.makeScans();
      if (maxTargets > 0) {
        // Their own layout and group (DEFORMABLES_DESIGN §6): applyTargets first among the pre-passes,
        // moveTargetAnchors just after warmStartJoints has taken C(x-) (§4); one link record per target to start
        this.storage.makeTargets(maxTargets, maxTargets);
        this.targets = new TargetStage3D(device, this.storage, this.solve.passLayout, this.particleBase);
        const [first, motion] = this.targets.prePasses;
        const pre = this.solve.prePasses;
        pre.splice(pre.findIndex((p) => p.label === 'warmStartJoints') + 1, 0, motion);
        pre.unshift(first);
      }
      if (plan) {
        // Allocated once at their most: every body large plus a triple per joint, and every colour
        this.storage.makeFixed(plan);
        this.solve.fixPass(plan.passEntries);
      }

      // Joints, springs and distance elements in the reference's creation order; IgnoreCollision only filters pairs.
      // Only rigid bodies are Morton-sorted (among themselves); particles keep their order
      const order = options.spatialSort === false ? rigid.map((_, i) => i) : mortonOrder(rigid);
      this.refToGpu = this.slotsOf(ref, order);
      const index = new Map<Rigid, number>(ref.bodies.map((b, i) => [b, this.refToGpu[i]]));
      const joints = ref.forces.filter(tableForce);
      for (const f of ref.forces) {
        if (!(f instanceof IgnoreCollision)) continue;
        const a = index.get(f.bodyA!)!;
        const b = index.get(f.bodyB)!;
        this.noCollideTable.add(a, b, IGNORE_SLOT);
      }
      this.allocateJoints(plan ? plan.joints : Math.max(joints.length + 256, options.capacity?.joints ?? 0));
      for (const f of joints) this.writeJoint(this.jointCount++, f, index);
      // Size pair and contact storage from the scene's actual starting pairs: overflowing on the
      // first steps drops pairs, and a freshly built wall then sinks into itself for good.
      // Particles make pairs with rigid bodies (D1-5), never with each other
      const degree = new Int32Array(ref.bodies.length);
      const { pairs, touching } = estimatePairs(ref.bodies, degree, options.units?.length);
      // Starting colour cap: a graph never needs more than max degree + 1 colours, plus spares
      // for contacts that form before the first readback, and at least MIN_START_COLORS for
      // scenes whose bodies start apart (see adapt). The cap only adapts after readbacks: a
      // fixed 12 cost a 3-colour stack 4.5 ms a step, and the degree over all broadphase pairs
      // started the 110k brick ring at 26 for 11 used.
      const refIndex = new Map<Rigid, number>(ref.bodies.map((b, i) => [b, i]));
      for (const f of joints) {
        if (f.bodyA) degree[refIndex.get(f.bodyA)!]++;
        degree[refIndex.get(f.bodyB)!]++;
      }
      let maxDegree = 0;
      ref.bodies.forEach((b, i) => {
        if (b.mass > 0) maxDegree = Math.max(maxDegree, degree[i]);
      });
      this.colorCap = Math.min(MAX_COLORS, Math.max(MIN_START_COLORS, maxDegree + 1 + COLOR_SPARE, options.capacity?.colors ?? 0));
      // Pair entries are 8 bytes, so they stay roomy. Manifolds (32 bytes) and contacts (64) are
      // double-buffered and hold most of the solver's memory: the touching pairs with headroom,
      // and the most points those pairs can have. Floors for scenes that start apart (a falling
      // pile): a manifold and four contacts per body.
      const least = options.capacity ?? {};
      const cap = this.bodyCapacity;
      if (plan) this.allocateContacts(plan.contacts, plan.pairs, plan.manifolds, true);
      else {
        this.allocateContacts(
          Math.max(8192, 4 * cap, MAX_MANIFOLD_POINTS * touching, least.contacts ?? 0),
          Math.max(4096, 4 * cap, 2 * pairs, least.pairs ?? 0),
          Math.max(4096, cap, START_HEADROOM * touching, least.manifolds ?? 0),
        );
      }
      this.writeBodies(0, order.map((r) => rigid[r]));
      if (this.particleCapacity > 0) {
        // The slots between the rigid bodies and the region: disabled empty records, which the
        // per-block kernels (dispatched over blockSlots) and any collision thread past the rigid
        // bodies skip
        const gap = this.particleBase - this.bodyCount;
        const empty = new Float32Array(Math.max(gap, 1) * BODY_FLOATS);
        for (let k = 0; k < gap; k++) {
          const o = k * BODY_FLOATS;
          for (const q of [B_ROT, B_INITIAL_ROT, B_INERTIAL_ROT]) empty[o + q + 3] = 1;
          empty[o + B_INITIAL_POS + 3] = BODY_DISABLED;
        }
        if (gap > 0) this.device.queue.writeBuffer(this.bodyBuffer, this.bodyCount * BODY_FLOATS * 4, empty);
        this.writeParticles(particles, true);
      }
      if (sleep) {
        // Its own buffers, modules and layouts; the parked store starts at the contact storage's size
        this.sleepStage = new SleepStage3D(device, this.storage, this.bodyCapacity, sleep, this.manifoldCapacity, this.contactCapacity, this.directDual, options.overflowGuard === 'rewind');
        this.sleepStage.bind();
        if (this.solve.restitution) {
          // Made with the first bodies, before the sleep state it reads
          this.solve.restitution.destroy();
          this.solve.restitution = undefined;
          this.writeRestitution(0, order.map((r) => rigid[r]));
        }
      }
    } catch (error) {
      this.destroy();
      throw error;
    }
    this.storage.assembled = true;
  }

  /**
   * A fixed plan's checks on the scene and options, before anything is allocated: the bodies,
   * joints and hulls it starts with fit, it has no IgnoreCollision (a fixed plan budgets no
   * permanent exclusions outside joints), and a supplied body buffer holds exactly the plan's bodies.
   */
  private checkFixedScene(plan: FixedStoragePlan, ref: Solver, options: GpuSolverOptions): void {
    if (options.bodyBuffer && Math.floor(options.bodyBuffer.size / (BODY_FLOATS * 4)) !== plan.bodies) {
      throw new Error(`GpuSolver3D: a fixed plan's body buffer holds exactly ${plan.bodies} bodies, not ${Math.floor(options.bodyBuffer.size / (BODY_FLOATS * 4))}`);
    }
    if (options.bodyCapacity !== undefined && options.bodyCapacity !== plan.bodies) {
      throw new Error(`GpuSolver3D: bodyCapacity ${options.bodyCapacity} differs from the fixed plan's ${plan.bodies} bodies`);
    }
    if (ref.bodies.length > plan.bodies) throw new StorageCapacityError('bodies', ref.bodies.length, plan.bodies);
    if (ref.forces.some((f) => f instanceof IgnoreCollision)) {
      throw new Error('GpuSolver3D: a fixed plan budgets no IgnoreCollision pairs (only joints keep bodies apart)');
    }
    const joints = ref.forces.filter(tableForce).length;
    if (joints > plan.joints) throw new StorageCapacityError('joints', joints, plan.joints);
    if (!this.hulls) return;
    let need = 0;
    for (const shape of new Set(ref.bodies.map(hullOf))) if (shape) need += hullSize(shape);
    if (need > plan.hullVec4s) throw new StorageCapacityError('hullVec4s', need, plan.hullVec4s);
  }

  /**
   * Each reference body's slot: its rigid bodies in `order` (indices among them) from 0, its
   * particles in their order from particleBase.
   */
  private slotsOf(ref: Solver, order: number[]): Int32Array {
    const rigidSlot = new Int32Array(order.length);
    order.forEach((r, g) => (rigidSlot[r] = g));
    const slots = new Int32Array(ref.bodies.length);
    let r = 0;
    let p = 0;
    ref.bodies.forEach((b, i) => (slots[i] = b.particle ? this.particleBase + p++ : rigidSlot[r++]));
    return slots;
  }

  /** GPU index of the reference solver's body `i` (bodies added later keep their index). */
  gpuIndex(i: number): number {
    return i < this.refToGpu.length ? this.refToGpu[i] : i;
  }

  // --- Setup ---------------------------------------------------------------------------------

  private createPipelines(shaders: NonNullable<GpuSolverOptions['shaders']>, initial?: InitialPipelines): void {
    const d = this.device;
    // A particle solver's colour histogram holds every colour's rigid part, then every colour's
    // particle part (wgsl-topology.ts PARTICLE_HISTOGRAM_WGSL): the colour starts, and so the rigid
    // arguments and primal, cover rigid bodies only, and each colour's particle part gets its own
    // arguments at IA_PCOLOR. Without a region every module is as it was.
    const particles = this.particleCapacity > 0;
    const histRow = particles ? 'particleGroup()' : 'params.colorGroups';
    // clashFallback 'parallel': a clashing colour's arguments are its bucket's, as any colour's
    const parallel = this.clashFallback === 'parallel';
    const particleArgs = particles ? `
      let pn = particleBucket(c).y;
      setArgs(${IA_PCOLOR}u + 3u * c, ${parallel ? 'colorThreads(pn)' : 'select(colorThreads(pn), 64u, clashing && pn > 0u)'});
` : '';
    this.collision = new CollisionStage3D(d, this.storage, {
      initial,
      hulls: this.hulls,
      sensorProof: this.sensorProof,
      contacts: shaders.contacts,
      gravityWarmStart: this.gravityWarmStart,
      rigidMarginFraction: this.rigidMarginFraction,
      contactPenaltyMass: this.stability?.contactPenaltyMass,
      particles,
      ...(this.hullVertexContacts ? { hullVertexContacts: true } : {}),
      ...(this.ccdCapsuleTouchingFirst ? { ccdCapsuleTouchingFirst: true } : {}),
      ...(this.releaseSlidingAnchors ? { releaseSlidingAnchors: true } : {}),
      ...(this.staticFrictionFloor ? { staticFrictionFloor: true } : {}),
      ...(this.stickByForce ? { stickByForce: true } : {}),
      ...(this.frictionCombine !== 'geometric' ? { frictionCombine: this.frictionCombine } : {}),
      ...(this.units ? { units: this.units } : {}),
      ...(this.solidHeightfields ? { solidHeightfields: this.solidHeightfields } : {}),
      ...(this.particleMarginFraction !== undefined ? { particleMarginFraction: this.particleMarginFraction } : {}),
      ...(this.particlePairMarginFraction !== undefined ? { particlePairMarginFraction: this.particlePairMarginFraction } : {}),
      ...(this.particleCcd ? { particleCcd: this.particleCcd } : {}),
      ...(this.ccdDynamic ? { ccdDynamic: true } : {}),
      ...(this.ccdRotation ? { ccdRotation: true } : {}),
      argsCode: makeArgsWGSL(PRELUDE_3D, { ...ARGS_ITEMS_3D, colorThreads: ARGS_ITEMS_3D.colorThreads + (particles ? PARTICLE_BUCKET_WGSL : ''), colors: `
      let sparse = (params.flags & FLAG_SPARSE_COLORS) != 0u;
      let n = colorThreads(color[params.colorStartOffset + c + 1u] - color[params.colorStartOffset + c]);
      let clashing = (counters[C_CLASHING_COLORS + (c >> 5u)] & (1u << (c & 31u))) != 0u;
      setArgs(IA_COLOR + 3u * c, ${parallel ? 'n' : 'select(n, 64u, clashing)'});
      if (c == 0u) {
        let total = color[params.colorStartOffset + max(params.colorCap, SPARSE_COLOR_START)] - color[params.colorStartOffset + SPARSE_COLOR_START];
        setArgs(${ARGS_WORDS}u, select(0u, 64u, sparse && total > 0u));
      }
${particleArgs}    ` }),
    });
    this.topologyBase = makeTopologyWGSL(PRELUDE_3D, TOPOLOGY_ACCESSORS_3D, `atomicStore(&counters[${C_TAIL_BODIES}u], atomicLoad(&color[params.colorHistOffset + MAX_COLORS * ${histRow}]) - atomicLoad(&color[params.colorHistOffset + ${SPARSE_COLOR_START}u * ${histRow}]));`, C_CLASHING_COLORS, particles, this.uncolouredApart, this.uncolouredApart, this.rotatingCompaction);
    this.topology = new TopologyStage(d, this.storage, {
      initial,
      label: 'topology 3d',
      code: this.topologyCode(this.bending, this.aero, this.tet),
      extra: ['read-only-storage'],
    });
    // Rigid-only solvers (no distance element) compile exactly the modules they did before D1-4
    const builtIn = this.distance === 'none' && !this.hinge && !this.swingTwist ? (this.sensorProof ? sensorProofSolveWGSL : solveBodyAuxWGSL) : solveWGSLFor(this.distance, this.hinge, this.sensorProof, this.swingTwist);
    const pulled = this.pull ? pullSolveWGSL(builtIn) : builtIn;
    const servoed = this.servo ? servoSolveWGSL(pulled) : pulled;
    const limited = this.strainLimit ? limitSolveWGSL(servoed) : servoed;
    const slid = (code: string) => {
      const rigid = this.slider ? sliderSolveWGSL(code) : code;
      return rigidSolveWGSL(this.ccdRotation ? rotationSolveWGSL(rigid) : rigid, this.rigidMarginFraction);
    };
    this.solve = new SolveStage3D(d, this.storage, { initial, rigidMarginFraction: this.rigidMarginFraction, ccdRotation: this.ccdRotation, ...(this.units ? { units: this.units } : {}), code: shaders.solve ?? slid(ccdInertOpenRowsWGSL(clashParallelWGSL(stickSlipLimitWGSL(stickByForceSolveWGSL(stepStartArmsWGSL(sharedFrictionPenaltyWGSL(frictionPenaltyResetWGSL(deepContactsWGSL(exactSpinWGSL(stabilityWGSL(positionPrecisionWGSL(gyroscopicMidpointWGSL(bodyFrameInertiaWGSL(tuneJointsWGSL(this.bending ? bendSolveWGSL(limited) : limited, this.jointTuning), this.bodyFrameInertia), this.gyroscopicMidpoint), this.precision), this.stability), this.exactSpin), this.deepContacts), this.frictionPenaltyReset, this.frictionPenaltyCap), this.sharedFrictionPenalty), this.stepStartArms), this.stickByForce), this.stickSlipLimit), parallel), this.ccdInertOpenRows)), custom: !!shaders.solve, particles, distance: this.distance, hinge: this.hinge, ...(this.swingTwist ? { swingTwist: true } : {}), ...(this.pull ? { pull: true } : {}), ...(this.servo ? { servo: true } : {}), ...(this.ccdInertOpenRows ? { ccdInertOpenRows: true } : {}), ...(this.slider ? { slider: true } : {}), sensorProof: this.sensorProof, ...(this.directPrimal ? { directPrimal: true, ...(this.directDual ? { directDual: true } : {}) } : {}), ...(this.jointTuning ? { joints: this.jointTuning } : {}), ...(this.deepContacts ? { deepContacts: this.deepContacts } : {}), ...(this.stepStartArms ? { stepStartArms: true } : {}), ...(parallel ? { clashParallel: true } : {}), ...(this.bodyFrameInertia ? { bodyFrameInertia: true } : {}), ...(this.exactSpin ? { exactSpin: true } : {}), ...(this.frictionPenaltyReset ? { frictionPenaltyReset: true } : {}), ...(this.frictionPenaltyCap ? { frictionPenaltyCap: true } : {}), ...(this.sharedFrictionPenalty ? { sharedFrictionPenalty: true } : {}), ...(this.stickByForce ? { stickByForce: true } : {}), ...(this.stickSlipLimit !== undefined ? { stickSlipLimit: this.stickSlipLimit } : {}), ...(this.gyroscopicMidpoint ? { gyroscopicMidpoint: true } : {}), ...(this.precision ? { positionPrecision: this.precision } : {}), ...(this.stability ? { stability: this.stability } : {}), ...(this.strainLimit ? { strainLimit: true } : {}), ...(this.bending ? { bending: true } : {}), ...(this.aero ? { aero: true } : {}), ...(this.tet ? { tet: true } : {}), ...(this.tetDamping ? { tetDamping: true } : {}), ...(this.rod ? { rod: true } : {}), ...(this.damping ? { damping: true } : {}), ...(this.startAtRestMovingSupport ? { movingSupport: true } : {}), ...(this.startAtRestRigidOnly ? { restStartRigid: true } : {}), ...(this.gravityWarmStart ? { gravityWarmStart: true } : {}), ...(this.startAtRestHeldUp ? { restSupport: this.startAtRestHeldUp } : {}), ...(this.inertialParticleGuess ? { inertialParticles: true } : {}) });
  }

  private allocateJoints(capacity: number): void {
    this.storage.allocateJoints(capacity);
    const info = new Int32Array(capacity * 4);
    info.set(this.info.subarray(0, Math.min(this.info.length, info.length)));
    this.info = info;
    const more = new Int32Array(capacity * 2).fill(-1);
    more.set(this.moreEnds.subarray(0, Math.min(this.moreEnds.length, more.length)));
    this.moreEnds = more;
    if (this.storage.contactBuffers) this.rebuildBindings();
  }

  /**
   * (Re)allocate pair, manifold and contact storage (SolverStorage3D.allocateContacts): warm
   * starts survive, and manifold reuse waits for the next detecting step.
   */
  private allocateContacts(requestedContacts: number, requestedPairs: number, requestedManifolds: number, exact = false): void {
    this.storage.allocateContacts(requestedContacts, requestedPairs, requestedManifolds, exact);
    this.manifoldsValid = false;
    this.rebuildBindings();
  }

  /** Adjacency storage and every bind group (they reference reallocated buffers). */
  private rebuildBindings(): void {
    this.storage.assertCanAllocate('bindings');
    this.directEpoch++;
    this.storage.remakeAdjacency(this.blockSlots);

    const [c0, c1] = this.storage.contactBuffers;
    const [m0, m1] = this.storage.manifoldBuffers;
    this.collision.bind();
    // The topology items are the contact pairs (manifolds); binding 8 is their contact points
    this.topology.bind([m0, m1], [[c0], [c1]]);
    this.solve.bind([c0, c1], [m0, m1]);
    this.targets?.bind();
    this.guard?.bind(this.storage.counterBuffer, this.bodyBuffer, this.storage.jointBuffer, this.guard.rewinds ? { colors: this.storage.colorBuffer, bodySlots: this.bodyCapacity, contacts: [c0, c1], manifolds: [m0, m1] } : undefined);
    this.islands?.bind();
    this.ccdTurn?.bind();
    this.sleepStage?.bind();
  }

  // --- CPU-owned data ------------------------------------------------------------------------

  /** The bodies' restitution; the first one above 0 makes the bounce pass. */
  private writeRestitution(first: number, bodies: Rigid[]): void {
    if (!this.solve.restitution && bodies.some(b => b.restitution > 0)) {
      this.solve.restitution = new RestitutionStage(this.device, this.bodyCapacity, this.restitutionCombine, this.bodyFrameInertia, this.sleepStage?.sleepBuffer, this.units, this.rigidMarginFraction);
      this.solve.restitution.bind(this.storage, this.storage.contactBuffers, this.storage.manifoldBuffers);
    }
    this.solve.restitution?.write(first, Float32Array.from(bodies, b => b.restitution));
  }

  /** Pack reference bodies into GPU records and upload them in one write, starting at `first`. */
  private writeBodies(first: number, bodies: Rigid[], resetContacts = true): void {
    this.checkRestitution(bodies);
    if (this.nativeSensors) for (const b of bodies) this.assertNativeShape(this.nativeShape(b));
    // Before anything changes: a capsule needs the capsule narrowphase (compiled once, or refused)
    if (bodies.some(isCapsule)) this.useCapsules();
    // and a geometry body the geometry path (STE-3343 WC-4)
    if (bodies.some((b) => geometryOf(b) !== undefined)) this.useGeometry();
    // and a compound the geometry path's compound variants (STE-3343 WC-10), the one that collides hulls as hulls when
    // native hulls and compounds meet (2026-12-04; recorded first, so a first compound compiles it once)
    const compounds = bodies.some(isCompound);
    if (this.hulls && (compounds || this.collision.compounds) && (this.nativeHullsSeen || bodies.some((b) => hullOf(b) !== undefined))) this.collision.useCompoundParts(true);
    if (compounds) this.useCompounds();
    this.manifoldsValid = false;
    this.directEpoch++;
    const f = new Float32Array(Math.max(bodies.length, 1) * BODY_FLOATS);
    bodies.forEach((b, k) => {
      const info = this.pack(b, f, k * BODY_FLOATS, this.bodies[first + k]?.hull);
      // The slot's old compound record goes when nothing else uses it (pack took the new one first)
      const before = this.bodies[first + k]?.compound;
      if (before) this.releaseCompound(before);
      if (!resetContacts) f[k * BODY_FLOATS + B_INITIAL_POS + 3] = this.nativeSensors ? BODY_DIRTY | this.lifecycle[first + k] : 0;
      else this.lifecycle[first + k] = 0;
      if (this.bodies[first + k]?.radius !== info.radius || this.bodies[first + k]?.dynamic !== info.dynamic) this.radiiDirty = true;
      this.bodies[first + k] = info;
      if (this.nativeSensors) this.writeNativeFlag(first + k, false);
      // A new record: its slot's sleep state goes (waking the island it slept in); a new fixed body probes
      this.sleepRequest(first + k, R_RESET | R_KEEP_MASS | R_PROBE | this.forbidden(first + k));
    });
    this.writeRestitution(first, bodies);
    this.device.queue.writeBuffer(this.bodyBuffer, first * BODY_FLOATS * 4, f, 0, bodies.length * BODY_FLOATS);
  }

  /**
   * Pack particles into the region from particleBase in one write; `resetContacts` as writeBodies
   * (false keeps the step-start flag clear, as seedFrom needs).
   */
  private writeParticles(particles: Rigid[], resetContacts: boolean): void {
    if (!particles.length) return;
    const f = new Float32Array(particles.length * BODY_FLOATS);
    particles.forEach((p, k) => {
      this.particleInfo[k] = this.pack(p, f, k * BODY_FLOATS);
      if (!resetContacts) f[k * BODY_FLOATS + B_INITIAL_POS + 3] = 0;
    });
    // Their radii size the broadphase grid with the rigid bodies' (they collide, D1-5)
    this.radiiDirty = true;
    this.device.queue.writeBuffer(this.bodyBuffer, this.particleBase * BODY_FLOATS * 4, f);
  }

  /**
   * @internal World (D1-7): particles into region slots `first` on (particleBase + first + k),
   * their state starting afresh, in one write. The slots must be below particleCapacity; the
   * count dispatched is setParticleCount's.
   */
  writeParticleSlots(first: number, particles: Rigid[]): void {
    if (!particles.every((p) => p.particle)) throw new Error('writeParticleSlots: only Particles go in the particle region');
    if (!(Number.isInteger(first) && first >= 0 && first + particles.length <= this.particleCapacity)) throw new RangeError(`writeParticleSlots: slots ${first} to ${first + particles.length - 1} are not in the ${this.particleCapacity} particle slots`);
    if (!particles.length) return;
    this.manifoldsValid = false;
    this.directEpoch++;
    const f = new Float32Array(particles.length * BODY_FLOATS);
    particles.forEach((p, k) => {
      this.particleInfo[first + k] = this.pack(p, f, k * BODY_FLOATS);
      this.lifecycle[this.particleBase + first + k] = 0;
      // A pin would drive the slot's next particle
      this.targets?.unlink({ particle: first + k });
    });
    this.radiiDirty = true;
    this.device.queue.writeBuffer(this.bodyBuffer, (this.particleBase + first) * BODY_FLOATS * 4, f);
    this.device.queue.writeBuffer(this.storage.colorBuffer, (this.particleBase + first) * 4, new Uint32Array(particles.length).fill(NO_COLOR));
  }

  /**
   * @internal World (D1-7): region slots `first` to `first + count` emptied, as the slots below
   * particleBase are (disabled, no mass, no size: drawn as nothing), where they are. Their
   * joints and elements must be released first. `radius`: the broadphase radius a slot never
   * written keeps (one written keeps its own).
   */
  releaseParticleSlots(first: number, count: number, radius = 0): void {
    if (!(Number.isInteger(first) && Number.isInteger(count) && first >= 0 && count >= 0 && first + count <= this.particleCapacity)) throw new RangeError(`releaseParticleSlots: slots ${first} to ${first + count - 1} are not in the ${this.particleCapacity} particle slots`);
    if (!count) return;
    this.manifoldsValid = false;
    this.directEpoch++;
    const f = new Float32Array(count * BODY_FLOATS);
    for (let k = 0; k < count; k++) {
      const o = k * BODY_FLOATS;
      // The radius stays (an empty slot below particleCount still counts in the grid's sizes)
      const info = this.particleInfo[first + k] ?? { mass: 0, moments: [0, 0, 0], nativeShape: 'unsupported', sensorProofEligible: false, radius, dynamic: false, sphere: false, size: [0, 0, 0] };
      for (const q of [B_ROT, B_INITIAL_ROT, B_INERTIAL_ROT]) f[o + q + 3] = 1;
      f[o + B_MOMENT + 3] = info.radius;
      f[o + B_ANGVEL + 3] = SHAPE_PARTICLE;
      f[o + B_INITIAL_POS + 3] = BODY_DISABLED;
      this.particleInfo[first + k] = { ...info, mass: 0, dynamic: false };
      this.lifecycle[this.particleBase + first + k] = BODY_DISABLED;
      this.targets?.unlink({ particle: first + k });
    }
    this.radiiDirty = true;
    this.device.queue.writeBuffer(this.bodyBuffer, (this.particleBase + first) * BODY_FLOATS * 4, f);
    this.device.queue.writeBuffer(this.storage.colorBuffer, (this.particleBase + first) * 4, new Uint32Array(count).fill(NO_COLOR));
  }

  /** @internal World (D1-7): region slots the per-block kernels dispatch over (blockSlots follows); slots past it must hold no joint or element. */
  setParticleCount(count: number): void {
    if (!(Number.isInteger(count) && count >= 0 && count <= this.particleCapacity)) throw new RangeError(`setParticleCount: ${count} is not within the ${this.particleCapacity} particle slots`);
    if (count === this.particleCount) return;
    this.particleCount = count;
    this.radiiDirty = true;
    this.manifoldsValid = false;
    this.directEpoch++;
    this.storage.rescanAdjacency(this.blockSlots);
  }

  /**
   * @internal World (D1-7): region slot `k`'s mass from the next step; 0 pins it where it is (its
   * velocity zeroed). A particle given a mass while a target pins it (linkTarget) is left alone by
   * the target until it is pinned again.
   */
  setParticleMass(k: number, mass: number): void {
    const info = this.particleInfo[k];
    if (!(Number.isInteger(k) && k >= 0 && k < this.particleCount && info)) throw new RangeError(`setParticleMass: no particle in region slot ${k}`);
    if (!(mass >= 0 && Number.isFinite(Math.fround(mass)))) throw new RangeError(`setParticleMass: a mass is finite and at least 0, not ${mass}`);
    const slot = this.particleBase + k;
    const write = (offset: number, values: number[]) => this.device.queue.writeBuffer(this.bodyBuffer, (slot * BODY_FLOATS + offset) * 4, new Float32Array(values));
    write(B_SIZE + 3, [mass]);
    if (mass === 0) write(B_VEL, [0, 0, 0, 0]);
    write(B_INITIAL_POS + 3, [BODY_DIRTY | this.lifecycle[slot]]);
    this.particleInfo[k] = { ...info, mass: Math.fround(mass), dynamic: mass > 0 };
    this.directEpoch++;
    this.device.queue.writeBuffer(this.storage.colorBuffer, slot * 4, new Uint32Array([NO_COLOR]));
    this.radiiDirty = true;
    this.manifoldsValid = false;
  }

  /** setParticleFriction's pass (made at its first call; no other stage holds it). */
  private frictionPass: { pipeline: GPUComputePipeline; params: GPUBuffer; bind: GPUBindGroup } | null = null;

  /**
   * @internal World (ParticleSet.friction, 2026-12-06, STE-3658): the friction of the `count` particles from region
   * slot `first`, from the next step's contacts (a contact's friction is read from its bodies' records when it is
   * found, each step). One word of each record (pos.w); nothing else changes. The word shares its vec4 with the
   * position the solver writes, so the records cannot be written again whole from the host: one small compute pass
   * sets the word of every record in the range (one 16-byte writeBuffer for its parameters and one submission,
   * whatever the count), compiled at the first call. It binds the body buffer and one uniform.
   */
  setParticleFriction(first: number, count: number, friction: number): void {
    if (this.destroyed) throw new Error('Solver is destroyed');
    if (!(Number.isInteger(first) && Number.isInteger(count) && first >= 0 && count >= 0 && first + count <= this.particleCount)) throw new RangeError(`setParticleFriction: slots ${first} to ${first + count - 1} are not particles in the region`);
    if (!(friction >= 0 && Number.isFinite(Math.fround(friction)))) throw new RangeError(`setParticleFriction: friction is finite and at least 0, not ${friction}`);
    if (!count) return;
    if (!this.frictionPass) {
      const module = this.device.createShaderModule({
        label: 'setParticleFriction',
        code: `
struct Params { first: u32, count: u32, friction: f32, pad: u32 }
@group(0) @binding(0) var<storage, read_write> bodies: array<vec4f>;
@group(0) @binding(1) var<uniform> params: Params;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3u) {
  if (id.x >= params.count) { return; }
  bodies[(params.first + id.x) * ${BODY_FLOATS / 4}u + ${B_POS / 4}u].w = params.friction;
}`,
      });
      const pipeline = this.device.createComputePipeline({ label: 'setParticleFriction', layout: 'auto', compute: { module, entryPoint: 'main' } });
      const params = this.device.createBuffer({ label: 'setParticleFriction params', size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
      const bind = this.device.createBindGroup({ layout: pipeline.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: this.bodyBuffer } }, { binding: 1, resource: { buffer: params } }] });
      this.frictionPass = { pipeline, params, bind };
    }
    const { pipeline, params, bind } = this.frictionPass;
    const words = new ArrayBuffer(16);
    new Uint32Array(words).set([this.particleBase + first, count]);
    new Float32Array(words)[2] = friction;
    this.device.queue.writeBuffer(params, 0, words);
    const encoder = this.device.createCommandEncoder({ label: 'setParticleFriction' });
    const pass = encoder.beginComputePass();
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, bind);
    pass.dispatchWorkgroups(Math.ceil(count / 64));
    pass.end();
    this.device.queue.submit([encoder.finish()]);
  }

  /** Throws (naming `what`) before anything changes if `bodies` holds a particle: rigid body slots hold rigid bodies. */
  private checkRestitution(bodies: readonly Rigid[]): void {
    for (const b of bodies) {
      if (!Number.isFinite(b.restitution) || b.restitution < 0 || b.restitution > 1) throw new RangeError('GpuSolver3D: restitution must be in [0, 1]');
      if (b.restitution && (this.fixed || this.customShaders || this.collisionBackend)) throw new Error('GpuSolver3D: restitution needs adaptive storage and built-in shaders and collision');
    }
  }

  private assertRigid(bodies: readonly Rigid[], what: string): void {
    this.checkRestitution(bodies);
    if (bodies.some((b) => b.particle)) throw new Error(`${what}: a Particle is not a rigid body; particles go in the particle region (maxParticles)`);
  }

  /**
   * Masked public-body command. Preserve all unrelated lanes and the existing hull slot.
   *
   * `writeStart` (2026-12-05, STE-3757; layout.ts B_INITIAL_POS, docs/API.md "The step-start pose"): with a position
   * or rotation, true (the default) writes it as the step-start pose too, as well as the pose and the inertial pose:
   * a teleport, so a host drawing between steps snaps the body there. Pass false for the end of a motion the solver
   * performed (a kinematic body landing on its target after sliding there): the step-start pose stays the one this
   * step's warm start wrote, so the body is drawn blended across that step. No solver pass reads the step-start pose
   * before the next step's warm start rewrites it, so the choice changes drawing and readbacks only, not the physics.
   *
   * Options form (2026-12-05, STE-3757): the fourth argument may instead be a PatchBodyOptions object, `{ mass,
   * freshContacts, writeStart }`, the positional `fixed`, `marker` and `writeStart` by name, with the same defaults
   * (`{}` is the same as passing none). An undefined fourth argument is the positional form with today's defaults.
   * Any other fourth argument that is neither an object nor a boolean (null, a number) throws a TypeError.
   */
  patchBody(index: number, fields: ReadonlySet<BodyField>, body: Rigid, options?: PatchBodyOptions): void;
  patchBody(index: number, fields: ReadonlySet<BodyField>, body: Rigid, fixed?: boolean, marker?: boolean, writeStart?: boolean): void;
  patchBody(index: number, fields: ReadonlySet<BodyField>, body: Rigid, fixedOrOptions: boolean | PatchBodyOptions = false, markerArg = true, writeStartArg = true): void {
    if (typeof fixedOrOptions !== 'boolean' && (typeof fixedOrOptions !== 'object' || fixedOrOptions === null)) {
      throw new TypeError(`GpuSolver3D.patchBody: the fourth argument must be a boolean (fixed) or an options object ({ mass, freshContacts, writeStart }), not ${fixedOrOptions === null ? 'null' : typeof fixedOrOptions}`);
    }
    const options = typeof fixedOrOptions === 'object' ? fixedOrOptions : null;
    const fixed = options ? options.mass ?? false : fixedOrOptions;
    const marker = options ? options.freshContacts ?? true : markerArg;
    const writeStart = options ? options.writeStart ?? true : writeStartArg;
    const f = new Float32Array(BODY_FLOATS);
    const info = this.pack(body, f, 0, this.bodies[index]?.hull, this.bodies[index]);
    const write = (offset: number, count: number) => this.device.queue.writeBuffer(this.bodyBuffer, (index * BODY_FLOATS + offset) * 4, f, offset, count);
    if (fields.has('position')) {
      for (const offset of writeStart ? [B_POS, B_INITIAL_POS, B_INERTIAL_POS] : [B_POS, B_INERTIAL_POS]) {
        f.set(body.positionLin, offset); write(offset, 3);
      }
    }
    if (fields.has('rotation')) {
      for (const offset of writeStart ? [B_ROT, B_INITIAL_ROT, B_INERTIAL_ROT] : [B_ROT, B_INERTIAL_ROT]) {
        f.set(body.positionAng, offset); write(offset, 4);
      }
    }
    if (fields.has('velocity')) write(B_VEL, 3);
    if (fields.has('angularVelocity')) write(B_ANGVEL, 3);
    if (fixed) {
      write(B_SIZE + 3, 1); write(B_MOMENT, 3);
      this.bodies[index].dynamic = info.dynamic;
      this.bodies[index].mass = info.mass;
      this.bodies[index].moments = info.moments;
      this.radiiDirty = true;
      this.directEpoch++;
      this.device.queue.writeBuffer(this.storage.colorBuffer, index * 4, new Uint32Array([NO_COLOR]));
    }
    if (marker) {
      f[B_INITIAL_POS + 3] = BODY_DIRTY | this.lifecycle[index];
      write(B_INITIAL_POS + 3, 1);
    }
    this.manifoldsValid = false;
    // Sleeping: a write wakes the body's island; a move or turn makes its parked contacts stale, and a
    // fixed body moved probes the sleeping bodies it now overlaps; a mass write is the host's
    const moved = fields.has('position') || fields.has('rotation');
    this.sleepRequest(index, R_WAKE | (fixed ? R_KEEP_MASS : 0) | (moved ? R_COLD : 0) | ((moved || fixed) && !this.bodies[index].dynamic ? R_PROBE : 0));
  }

  /**
   * Rewrite bodies as fixed boxes of `size` (friction `friction`) at `positions` (xyz each),
   * turned by `rotations` (quaternion xyzw each; none: unturned), at rest: one layout copied
   * and moved, no Rigid each. A voxel destruction demo parks or lays down tens of thousands of
   * voxels at once (a tower's storeys falling); building a Rigid for each took 80 ms.
   */
  rewriteFixed(indices: ArrayLike<number>, positions: ArrayLike<number>, size: ArrayLike<number>, friction: number, rotations?: ArrayLike<number>): void {
    this.manifoldsValid = false;
    this.directEpoch++;
    if (!indices.length) return;
    const template = new Float32Array(BODY_FLOATS);
    // What a Rigid of density 0 packs to (initial and inertial poses start at rest, as there)
    const box = {
      positionLin: [0, 0, 0],
      positionAng: [0, 0, 0, 1],
      initialLin: [0, 0, 0],
      initialAng: [0, 0, 0, 1],
      inertialLin: [0, 0, 0],
      inertialAng: [0, 0, 0, 1],
      velocityLin: [0, 0, 0],
      prevVelocityLin: [0, 0, 0],
      velocityAng: [0, 0, 0],
      size: [size[0], size[1], size[2]],
      mass: 0,
      moment: [0, 0, 0],
      friction,
      radius: Math.hypot(size[0] / 2, size[1] / 2, size[2] / 2),
    } as unknown as Rigid;
    const info = this.pack(box, template, 0);
    for (let k = 0; k < indices.length; ) {
      let e = k + 1;
      while (e < indices.length && indices[e] === indices[e - 1] + 1) e++;
      const f = new Float32Array((e - k) * BODY_FLOATS);
      for (let i = k; i < e; i++) {
        const o = (i - k) * BODY_FLOATS;
        f.set(template, o);
        for (let a = 0; a < 3; a++) f[o + B_POS + a] = positions[3 * i + a];
        if (rotations) for (let a = 0; a < 4; a++) f[o + B_ROT + a] = rotations[4 * i + a];
        this.lifecycle[indices[i]] = 0;
        if (this.nativeSensors) this.writeNativeFlag(indices[i], false);
        this.sleepRequest(indices[i], R_RESET | R_KEEP_MASS | R_PROBE | this.forbidden(indices[i]));
        const was = this.bodies[indices[i]];
        if (was?.radius !== info.radius || was?.dynamic !== info.dynamic) this.radiiDirty = true;
        // Boxes now: a hull the slot collided as goes when nothing else uses it
        if (was?.hull) this.releaseHull(was.hull);
        if (was?.compound) this.releaseCompound(was.compound);
        this.bodies[indices[i]] = { ...info, size: [...info.size] as [number, number, number] };
      }
      this.device.queue.writeBuffer(this.bodyBuffer, indices[k] * BODY_FLOATS * 4, f);
      this.device.queue.writeBuffer(this.storage.colorBuffer, indices[k] * 4, new Uint32Array(e - k).fill(NO_COLOR));
      k = e;
    }
  }

  /**
   * A body's floats into `f` at `o`; returns what the CPU keeps of it. `old`: the hull the slot
   * collided as before (released if the body no longer uses it).
   */
  private pack(b: Rigid, f: Float32Array, o: number, old?: HullShape, current?: BodyInfo): BodyInfo {
    {
      f.set(b.positionLin, o + B_POS);
      f[o + B_POS + 3] = b.friction;
      f.set(b.positionAng, o + B_ROT);
      f.set(b.size, o + B_SIZE);
      f[o + B_SIZE + 3] = b.mass;
      f.set(b.moment, o + B_MOMENT);
      f[o + B_MOMENT + 3] = b.radius;
      f.set(b.initialLin, o + B_INITIAL_POS);
      // Discard the previous occupant's contact reuse AND static-friction anchors.
      f[o + B_INITIAL_POS + 3] = 1;
      f.set(b.initialAng, o + B_INITIAL_ROT);
      f.set(b.inertialLin, o + B_INERTIAL_POS);
      f.set(b.inertialAng, o + B_INERTIAL_ROT);
      f.set(b.velocityLin, o + B_VEL);
      // Last step's velocity along up (the adaptive warm start's)
      const up = this.params.up;
      f[o + B_VEL + 3] = b.prevVelocityLin[0] * up[0] + b.prevVelocityLin[1] * up[1] + b.prevVelocityLin[2] * up[2];
      f.set(b.velocityAng, o + B_ANGVEL);
      if (b.particle) {
        // A particle's record (layout.ts SHAPE_PARTICLE): the reference keeps its rotations the
        // identity and its moments and angular velocity 0
        f[o + B_ANGVEL + 3] = SHAPE_PARTICLE;
        return { mass: Math.fround(b.mass), moments: [0, 0, 0], nativeShape: 'unsupported', sensorProofEligible: false, radius: b.radius, dynamic: b.mass > 0, sphere: false, size: [b.size[0], b.size[1], b.size[2]] };
      }
      // Masked commands upload no shape lane: retain the actual GPU geometry and hull lease.
      if (current) return this.noteMeshShape({ ...current, mass: Math.fround(b.mass), moments: Array.from(b.moment, Math.fround), dynamic: b.mass > 0 });
      const sphere = isSphere(b);
      if (isCompound(b)) {
        this.useCompounds();
        f[o + B_ANGVEL + 3] = geometryShapeCode(this.acquireCompound(b.shape));
        if (old) this.releaseHull(old);
        return { mass: Math.fround(b.mass), moments: Array.from(b.moment, Math.fround), nativeShape: 'unsupported', sensorProofEligible: false, radius: b.radius, dynamic: b.mass > 0, sphere: false, geometry: true, compound: b.shape, size: [b.size[0], b.size[1], b.size[2]] };
      }
      const geometry = geometryOf(b);
      if (geometry !== undefined) {
        this.useGeometry();
        f[o + B_ANGVEL + 3] = geometryShapeCode(geometry);
        if (old) this.releaseHull(old);
        return { mass: Math.fround(b.mass), moments: Array.from(b.moment, Math.fround), nativeShape: 'unsupported', sensorProofEligible: false, radius: b.radius, dynamic: false, sphere: false, geometry: true, size: [b.size[0], b.size[1], b.size[2]] };
      }
      if (isCapsule(b)) {
        this.useCapsules();
        f[o + B_ANGVEL + 3] = SHAPE_CAPSULE;
        if (old) this.releaseHull(old);
        return { mass: Math.fround(b.mass), moments: Array.from(b.moment, Math.fround), nativeShape: 'capsule', sensorProofEligible: false, radius: b.radius, dynamic: b.mass > 0, sphere: false, capsule: true, size: [b.size[0], b.size[1], b.size[2]] };
      }
      const shape = this.hulls ? hullOf(b) : undefined;
      // A slot's old hull goes when nothing else uses it
      if (old && old !== shape) this.releaseHull(old);
      const hullAt = shape ? (old === shape ? this.hullSlots.get(shape)!.offset : this.acquireHull(shape)) : -1;
      if (hullAt >= 0) this.nativeHullsSeen = true;
      f[o + B_ANGVEL + 3] = sphere ? SHAPE_SPHERE : hullAt >= 0 ? SHAPE_HULL + hullAt : isSail(b) ? SHAPE_SAIL : SHAPE_BOX;
      return this.noteMeshShape({ mass: Math.fround(b.mass), moments: Array.from(b.moment, Math.fround), nativeShape: this.nativeShape(b), sensorProofEligible: this.sensorProof && b.mass === 0 && !sphere && !hullOf(b) && !isSail(b) && [...b.velocityLin, ...b.velocityAng].every(v => v === 0), radius: b.radius, dynamic: b.mass > 0, sphere, size: [b.size[0], b.size[1], b.size[2]], hull: shape });
    }
  }

  /** Upload a joint, spring or distance element (with its warm-start state) into `slot`. */
  private writeJoint(slot: number, f: TableForce, index: Map<Rigid, number>): void {
    const o = new Float32Array(JOINT_FLOATS);
    const a = f.bodyA ? index.get(f.bodyA)! : -1;
    const b = index.get(f.bodyB)!;
    if (f instanceof SwingTwist) {
      o.set(f.penaltyLin, J_PEN_LIN);
      o[J_PEN_LIN + 3] = finite(f.broken ? 0 : f.stiffnessLin);
      o[J_ST_SWING_PENALTY] = f.penaltySwing;
      o[J_ST_TWIST_PENALTY] = f.penaltyTwist;
      o[J_PEN_ANG + 3] = f.broken ? 0 : BIG;
      o.set(f.lambdaLin, J_LAM_LIN);
      o[J_LAM_LIN + 3] = f.fractureLinear ? -finite(f.fracture) : finite(f.fracture);
      o[J_ST_SWING_LAMBDA] = f.lambdaSwing;
      o[J_ST_TWIST_LAMBDA] = f.lambdaTwist;
      o[J_LAM_ANG + 3] = f.torqueArm;
      o.set(f.C0Lin, J_C0_LIN);
      o[J_ST_SWING_Y] = finite(f.swingY);
      o[J_ST_SWING_Z] = finite(f.swingZ);
      o[J_ST_SWING] = f.swing;
      o[J_ST_TWIST] = f.twist;
      o.set(f.rA, J_RA);
      o[J_ST_TWIST_LOWER] = finite(f.lower);
      o.set(f.rB, J_RB);
      o[J_ST_TWIST_UPPER] = finite(f.upper);
      o.set(f.rest, J_REST);
      o.set(f.frame, J_ST_FRAME);
    } else if (f instanceof Slider) {
      o.set(f.penaltyAcross.subarray(0, 2), J_PEN_LIN);
      o[J_SLIDER_LIMIT_PENALTY] = f.penaltyLimit;
      o[J_PEN_LIN + 3] = f.broken ? 0 : BIG;
      o.set(f.penaltyAng, J_PEN_ANG);
      o[J_PEN_ANG + 3] = f.broken ? 0 : BIG;
      o.set(f.lambdaAcross.subarray(0, 2), J_LAM_LIN);
      o[J_SLIDER_LIMIT_LAMBDA] = f.lambdaLimit;
      o[J_LAM_LIN + 3] = f.fractureLinear ? -finite(f.fracture) : finite(f.fracture);
      o.set(f.lambdaAng, J_LAM_ANG);
      o[J_LAM_ANG + 3] = f.torqueArm;
      if (f.motorMaxForce > 0) {
        const soft = f.motorPosition && f.motorStiffness !== Infinity;
        const w = sliderWords(f.motorPosition ? { target: f.motorTarget, maxForce: f.motorMaxForce, ...(soft ? { stiffness: f.motorStiffness, damping: f.motorDamping } : {}) } : { speed: f.motorSpeed, maxForce: f.motorMaxForce });
        // A hard motor carries its penalty and multiplier; a soft one holds its gains there
        o.set(soft ? w : [f.penaltyMotor, w[1], w[2], f.lambdaMotor], J_SLIDER_MOTOR_PENALTY);
      }
      o.set(f.C0Ang, J_C0_ANG);
      o[J_SLIDER_POSITION] = f.position;
      o.set(f.rA, J_RA);
      o[J_SLIDER_LOWER] = finite(f.lower);
      o.set(f.rB, J_RB);
      o[J_SLIDER_UPPER] = finite(f.upper);
      o.set(f.rest, J_REST);
      o.set(f.axisA, J_SLIDER_AXIS);
      o[J_SLIDER_VELOCITY] = f.velocity;
    } else if (f instanceof Hinge) {
      o.set(f.penaltyLin, J_PEN_LIN);
      o[J_PEN_LIN + 3] = finite(f.broken ? 0 : f.stiffnessLin);
      o.set(f.penaltyAng.subarray(0, 2), J_PEN_ANG);
      o[J_HINGE_LIMIT_PENALTY] = f.penaltyLimit;
      o[J_PEN_ANG + 3] = finite(f.broken ? 0 : f.stiffnessAng);
      o.set(f.lambdaLin, J_LAM_LIN);
      o[J_LAM_LIN + 3] = f.fractureLinear ? -finite(f.fracture) : finite(f.fracture);
      o.set(f.lambdaAng.subarray(0, 2), J_LAM_ANG);
      o[J_HINGE_LIMIT_LAMBDA] = f.lambdaLimit;
      o[J_LAM_ANG + 3] = f.torqueArm;
      o.set(f.C0Lin, J_C0_LIN);
      o[J_HINGE_MOTOR_LAMBDA] = f.lambdaMotor;
      o[J_HINGE_MOTOR_PENALTY] = f.penaltyMotor;
      o[J_HINGE_MOTOR_SPEED] = f.motorSpeed;
      o[J_HINGE_MOTOR_MAX_TORQUE] = finite(f.motorMaxTorque);
      if (f.motorPosition && f.motorMaxTorque > 0) {
        const w = servoWords(f.motorTarget, f.motorMaxTorque, f.motorStiffness, f.motorDamping, f.torqueArm);
        // A hard servo carries its multiplier and penalty; a soft one holds its gains there
        if (f.motorStiffness !== Infinity) {
          o[J_HINGE_MOTOR_LAMBDA] = w.lambda;
          o[J_HINGE_MOTOR_PENALTY] = w.penalty;
        }
        o[J_HINGE_MOTOR_SPEED] = w.target;
        o[J_HINGE_MOTOR_MAX_TORQUE] = finite(w.cap);
      }
      o[J_HINGE_ANGLE] = f.angle;
      o.set(f.rA, J_RA);
      o[J_HINGE_LOWER] = finite(f.lower);
      o.set(f.rB, J_RB);
      o[J_HINGE_UPPER] = finite(f.upper);
      o.set(f.rest, J_REST);
      o.set(f.axisA, J_HINGE_AXIS);
      o[J_HINGE_ANGULAR_VELOCITY] = f.angularVelocity;
    } else if (f instanceof Joint) {
      o.set(f.penaltyLin, J_PEN_LIN);
      o[J_PEN_LIN + 3] = finite(f.broken ? 0 : f.stiffnessLin);
      o.set(f.penaltyAng, J_PEN_ANG);
      o[J_PEN_ANG + 3] = finite(f.broken ? 0 : f.stiffnessAng);
      o.set(f.lambdaLin, J_LAM_LIN);
      o[J_LAM_LIN + 3] = f.fractureLinear ? -finite(f.fracture) : finite(f.fracture);
      o.set(f.lambdaAng, J_LAM_ANG);
      o[J_LAM_ANG + 3] = f.torqueArm;
      o.set(f.C0Lin, J_C0_LIN);
      o.set(f.C0Ang, J_C0_ANG);
      o[J_YIELD] = finite(f.yield);
      o[J_BREAK_BEND] = finite(f.breakBend);
      o.set(f.rest ?? [0, 0, 0, 1], J_REST);
      o.set(f.restStart ?? f.rest ?? [0, 0, 0, 1], J_REST_START);
      o.set(f.rA, J_RA);
      o.set(f.rB, J_RB);
      if (f.fracturePull < Infinity) o[J_PULL] = Math.min(f.fracturePull, BIG);
    } else if (f instanceof DistanceConstraint) {
      // T_DISTANCE (layout.ts): the joint's linear lane x; a hard row's stiffness is BIG
      o[J_DIST_PENALTY] = f.penalty;
      o[J_DIST_STIFFNESS] = finite(f.stiffness);
      o[J_DIST_LAMBDA] = f.lambda;
      o[J_DIST_C0] = f.C0;
      o.set(f.rA, J_RA);
      o[J_DIST_REST] = f.rest;
      o.set(f.rB, J_RB);
      if (f.limit > 0) {
        // The strain limit (lane y; ./wgsl-strain-limit.ts)
        o[J_DIST_LIMIT] = f.limit;
        o[J_DIST_LIMIT_PENALTY] = f.penaltyLimit;
      }
      if (f.damping > 0) o[J_DIST_DAMPING] = f.damping; // ./wgsl-damping.ts
    } else if (f instanceof QuadraticBending) {
      // T_BEND (layout.ts): the third and fourth particles as floats of their slots
      o[J_BEND_PENALTY] = f.penalty;
      o[J_BEND_STIFFNESS] = f.stiffness;
      o.set(f.K, J_BEND_K);
      o[J_BEND_C] = f.c;
      o[J_BEND_ENDS] = index.get(f.bodyC)!;
      o[J_BEND_ENDS + 1] = index.get(f.bodyD)!;
      if (f.damping > 0) o[J_BEND_DAMPING] = f.damping; // ./wgsl-damping.ts
    } else if (f instanceof Aero) {
      // T_AERO (layout.ts): the third particle as a float of its slot, no fourth
      o[J_AERO_DRAG] = f.drag;
      o[J_AERO_ENDS] = index.get(f.bodyC)!;
      o[J_AERO_ENDS + 1] = -1;
    } else if (f instanceof CosseratRod) {
      // T_ROD (layout.ts): links as the joint slots the reference's table forces take, in order
      const slotOf = (r: CosseratRod | null) => (r ? this.refSlotOf(r) : -1);
      writeRodWords(o, { q: f.q, restPrev: f.restPrev, restNext: f.restNext, prev: slotOf(f.prev), next: slotOf(f.next), parent: f.parent ? index.get(f.parent)! : -1, parity: f.parity, length: f.length, kSS: f.kSS, kPrev: f.kPrev, kNext: f.kNext, on: f.on });
    } else if (f instanceof TetElement) {
      // T_TET (layout.ts): the third and fourth particles as floats of their slots, D_m⁻¹'s rows, V₀, μ, λ
      writeTetWords(o, f.restInverse, f.restEdges, f.restVolume, f.mu, f.lambda, f.damping);
      o[J_TET_ENDS] = index.get(f.bodyC)!;
      o[J_TET_ENDS + 1] = index.get(f.bodyD)!;
    } else {
      o[J_PEN_LIN + 3] = f.stiffness;
      o.set(f.rA, J_RA);
      o[J_RA + 3] = f.rest;
      o.set(f.rB, J_RB);
    }
    this.info.set([f instanceof Joint ? T_JOINT : f instanceof DistanceConstraint ? T_DISTANCE : f instanceof Hinge ? T_HINGE : f instanceof SwingTwist ? T_SWING_TWIST : f instanceof Slider ? T_SLIDER : f instanceof QuadraticBending ? T_BEND : f instanceof Aero ? T_AERO : f instanceof TetElement ? T_TET : f instanceof CosseratRod ? T_ROD : T_SPRING, a, b, 0], slot * 4);
    this.noteEnds(slot, this.info[slot * 4], o);
    this.device.queue.writeBuffer(this.storage.jointBuffer, slot * JOINT_FLOATS * 4, o);
    this.device.queue.writeBuffer(this.storage.infoBuffer, slot * 16, this.info, slot * 4, 4);
    this.noCollide(a, b, slot);
  }

  /** Bodies a and b (a joint's, slot `slot`) no longer collide, from the next step. */
  /** Keep a record's third and fourth ends (a bending, aero or tet element's, at J_TET_ENDS; any other kind: none). */
  private noteEnds(slot: number, type: number, record: Float32Array): void {
    const four = type === T_BEND || type === T_AERO || type === T_TET;
    this.moreEnds[2 * slot] = four ? record[J_TET_ENDS] : -1;
    this.moreEnds[2 * slot + 1] = four ? record[J_TET_ENDS + 1] : -1;
  }

  private noCollide(a: number, b: number, slot: number): void {
    this.manifoldsValid = false;
    if (a < 0) return;
    this.noCollideTable.add(a, b, slot);
  }

  /** Ordered particle CCD cannot wait for counter delivery to grow its colour budget.
   * Use the constructor's degree bound plus the same spare as after a clash. The
   * sorted pairs cover every distance batch, including separate material groups. */
  private reserveParticleColors(entries: readonly NoCollideEntry[]): void {
    if (!this.particleCcd || this.clashFallback !== 'serial' || this.fixedColors || this.colorCap >= MAX_COLORS) return;
    if (!this.selfRanges.length || !entries.length) return;
    const base = this.particleBase;
    // Only moving particles in a self-collision range need room for these contacts.
    const degree = new Int32Array(this.particleCount).fill(-1);
    for (let i = 0; i < this.selfRanges.length; i += 2) {
      const end = Math.min(this.particleCount, this.selfRanges[i + 1] - base);
      for (let k = this.selfRanges[i] - base; k < end; k++) if (this.particleInfo[k]?.dynamic) degree[k] = 0;
    }
    let maxDegree = 0, lastHi = -1, lastLo = -1;
    for (const [hi, lo, slot] of entries) {
      if (lo < base || hi >= base + this.particleCount || slot === IGNORE_SLOT) continue;
      if (hi === lastHi && lo === lastLo) continue;
      const j = 4 * slot;
      if (this.info[j] !== T_DISTANCE || degree[hi - base] < 0 || degree[lo - base] < 0) continue;
      // excludeWhileHeld also names the distance slot, but connects no vertices.
      const a = this.info[j + 1], b = this.info[j + 2];
      if (hi !== Math.max(a, b) || lo !== Math.min(a, b)) continue;
      maxDegree = Math.max(maxDegree, ++degree[hi - base], ++degree[lo - base]);
      lastHi = hi;
      lastLo = lo;
    }
    this.colorCap = Math.max(this.colorCap, Math.min(MAX_COLORS, maxDegree + 1 + CONTACT_COLOR_SPARE));
  }

  /** Broadphase configuration (cell size, large bodies) and the sorted no-collide list. */
  private uploadStatics(): void {
    if (this.radiiDirty) {
      // The rigid bodies, then the particles (spheres to the broadphase, D1-5): `slot` maps back
      const n = this.bodyCount + this.particleCount;
      const infos = this.particleCount > 0 ? [...this.bodies.slice(0, this.bodyCount), ...this.particleInfo.slice(0, this.particleCount)] : this.bodies;
      const slot = (i: number) => (i < this.bodyCount ? i : this.particleBase + i - this.bodyCount);
      const radii = new Float64Array(n);
      for (let i = 0; i < n; i++) radii[i] = infos[i].radius;
      const maxSmall = largestSmall(radii);
      // Threshold midway to the next radius up, so f32 noise can't flip a body's class
      let minLarge = Infinity;
      for (let i = 0; i < n; i++) if (radii[i] > maxSmall) minLarge = Math.min(minLarge, radii[i]);
      const threshold = minLarge === Infinity ? maxSmall * 1.5 : (maxSmall + minLarge) / 2;
      this.maxSmallRadius = threshold;
      // Speculative particle contacts reach that much further: a small fixed rigid body in the grid widens
      // its level's cells by it, so the 27 cells probed still cover every pair (none: the cells are as before)
      const s = this.particleSpeculation;
      let pad = 0;
      if (s > 0) for (let i = 0; i < this.bodyCount; i++) if (!infos[i].dynamic && infos[i].radius <= threshold) pad = s;
      this.gridSpeculation = s;
      const leastCell = 1e-3 * (this.units?.length ?? 1);
      this.cellSize = Math.max(2 * maxSmall * (1 + 1e-4), leastCell) + pad;
      // Held slabs must not force small moving pieces into slab-sized cells. Keep the
      // existing coarse level and large-body list, adding a fine level only for a useful
      // size separation. Cross-level pairs are always probed by the finer body.
      const moving = Float64Array.from(infos.slice(0, n).filter(b => b.dynamic), b => b.radius);
      const fine = fineLevel(radii, moving, maxSmall, this.gridLevels);
      this.fineCellSize = this.cellSize;
      this.fineRadius = threshold;
      if (fine > 0) {
        let next = Infinity;
        for (let i = 0; i < n; i++) if (radii[i] > fine) next = Math.min(next, radii[i]);
        this.fineCellSize = Math.max(2 * fine * (1 + 1e-4), leastCell) + pad;
        this.fineRadius = (fine + next) / 2;
      }
      this.coarseDynamic = this.fineCellSize < this.cellSize && infos.slice(0, n).some(b => b.dynamic && b.radius > this.fineRadius && b.radius <= threshold);
      this.large = [];
      for (let i = 0; i < n; i++) if (infos[i].radius > threshold) this.large.push(slot(i));
      this.radiiDirty = false;
    }
    // Released joints' entries go, new ones (sorted) merge into the kept sorted list
    const entries = this.noCollideTable.flush();
    this.reserveParticleColors(entries);
    const { large } = this;
    this.largeCount = large.length;
    this.noCollideCount = entries.length;
    // The self-collision broadphase reads its ranges after the list: their count, then [first, end) each
    const self = this.collision.selfCollision ? [this.selfRanges.length / 2, ...this.selfRanges] : [];
    const data = new Uint32Array(Math.max(large.length + 3 * entries.length + self.length, 4));
    data.set(large, 0);
    entries.forEach((e, k) => data.set(e, large.length + 3 * k));
    data.set(self, large.length + 3 * entries.length);
    this.selfRangesDirty = false;
    if (this.storage.staticBuffer!.size < data.byteLength) {
      // (A fixed plan holds every body as large and a triple per joint slot: unreachable unless
      // seedFrom, a validation hook, re-adds joints it already has)
      if (this.fixed) throw new StorageCapacityError('statics', data.length, this.fixed.staticWords);
      this.storage.growStatics(data.length);
      this.rebuildBindings();
    }
    this.device.queue.writeBuffer(this.storage.staticBuffer!, 0, data);
  }

  /**
   * Validation hook: make the GPU state equal to the reference solver's mid-simulation, bodies,
   * joints (with warm-start state) and contacts (as the next step's warm-start source), so the
   * next GPU step can be diffed against the next reference step. The reference must be the one
   * this solver was built from, with no bodies or joints added since.
   */
  seedFrom(ref: Solver): void {
    // The solve module holds the distance code the construction's reference needed
    if (distanceCode(ref) !== this.distance) throw new Error('seedFrom: distance elements differ from the reference');
    if (ref.forces.some((f) => f instanceof Slider) && !this.slider) throw new Error('seedFrom: the reference has sliders this solver was not made with');
    if (ref.forces.some((f) => f instanceof Hinge) && !this.hinge) throw new Error('seedFrom: the reference has hinges this solver was not made with');
    if (ref.forces.some((f) => f instanceof Hinge && f.motorPosition && f.motorMaxTorque > 0) && !this.servo) throw new Error('seedFrom: the reference has position motors this solver was not made with');
    if (ref.forces.some(pulledJoint) && !this.pull) throw new Error('seedFrom: the reference has joints with a pull threshold this solver was not made with');
    if (ref.forces.some((f) => f instanceof SwingTwist) && !this.swingTwist) throw new Error('seedFrom: the reference has swing-twist joints this solver was not made with');
    if (strainLimitCode(ref, 'seedFrom') && !this.strainLimit) throw new Error('seedFrom: the reference has strain limits this solver was not made with');
    if (ref.forces.some((f) => f instanceof QuadraticBending) && !this.bending) throw new Error('seedFrom: the reference has bending elements this solver was not made with');
    if (ref.forces.some((f) => f instanceof Aero) && !this.aero) throw new Error('seedFrom: the reference has aero elements this solver was not made with');
    if (ref.forces.some((f) => f instanceof TetElement) && !this.tet) throw new Error('seedFrom: the reference has tet elements this solver was not made with');
    if (ref.forces.some((f) => f instanceof CosseratRod) && !this.rod) throw new Error('seedFrom: the reference has rod elements this solver was not made with');
    if (dampingCode(ref, 'seedFrom') && !this.damping) throw new Error('seedFrom: the reference has damped elements this solver was not made with');
    if (ref.forces.some((f) => f instanceof TetElement && f.damping > 0) && !this.tetDamping) throw new Error('seedFrom: the reference has damped tets this solver was not made with');
    const rigid = ref.bodies.filter((b) => !b.particle);
    const particles = ref.bodies.filter((b) => b.particle);
    // Unsorted: rigid bodies in the reference's order from 0, particles from particleBase
    let nextRigid = 0;
    let nextParticle = this.particleBase;
    const inRegion = (g: number) => this.particleCapacity > 0 && g >= this.particleBase;
    if (this.refToGpu.some((g) => g !== (inRegion(g) ? nextParticle++ : nextRigid++))) throw new Error('seedFrom needs spatialSort: false');
    const slots = this.slotsOf(ref, rigid.map((_, i) => i));
    if (particles.length !== this.particleCount) throw new Error('seedFrom: particles differ from the reference');
    const index = new Map<Rigid, number>(ref.bodies.map((b, i) => [b, slots[i]]));
    this.preflightHulls(rigid.length, (k) => k, (k) => rigid[k]);
    // The matching contact history is imported below, so keep it for these bodies.
    this.writeBodies(0, rigid, false);
    this.writeParticles(particles, false);
    let slot = 0;
    for (const f of ref.forces) if (tableForce(f)) this.writeJoint(slot++, f, index);
    if (slot !== this.jointCount) throw new Error('seedFrom: joints differ from the reference');

    const manifolds = ref.forces.filter((f): f is Manifold => f instanceof Manifold);
    // The reference's vertex–triangle and edge–edge contacts (ref/self-contact.ts) as mesh contact records, after the manifolds
    const mesh = ref.forces.filter((f): f is MeshPairContact => f instanceof MeshPairContact);
    if (mesh.length && !this.meshContact) throw new Error('seedFrom: the reference has self-contacts and this solver no mesh contact (setMeshContact)');
    const n = manifolds.reduce((sum, m) => sum + m.contacts.length, 0) + mesh.length;
    if (n > this.contactCapacity || manifolds.length + mesh.length > this.manifoldCapacity) throw new Error('seedFrom: too many contacts');
    const cWords = new ArrayBuffer(Math.max(n, 1) * CONTACT_WORDS * 4);
    const cu = new Uint32Array(cWords);
    const cf = new Float32Array(cWords);
    const mWords = new ArrayBuffer(Math.max(manifolds.length + mesh.length, 1) * MANIFOLD_WORDS * 4);
    const mu = new Uint32Array(mWords);
    const mf = new Float32Array(mWords);
    let k = 0;
    manifolds.forEach((m, i) => {
      mu.set([index.get(m.bodyA!)!, index.get(m.bodyB)!, k, m.contacts.length], i * MANIFOLD_WORDS);
      mf.set([m.basis[0], m.basis[1], m.basis[2], m.friction], i * MANIFOLD_WORDS + M_GEO);
      // A compound child pair's keys carry its children (./compound-keys.ts), as the GPU stages them
      const children = m.childA >= 0 || m.childB >= 0;
      const rolling = children && (childRolls(m.bodyA!, m.childA) || childRolls(m.bodyB, m.childB));
      for (const c of m.contacts) {
        const o = k++ * CONTACT_WORDS;
        cf.set(c.rA, o + K_RA);
        const feature = children ? compoundKey(c.feature >>> 0, Math.max(m.childA, 0), Math.max(m.childB, 0), rolling) : c.feature >>> 0;
        cu[o + K_RA + 3] = feature | (c.stick ? STICK_BIT : 0);
        cf.set([...c.rB, c.C0[0]], o + K_RB);
        cf.set([...c.penalty, c.C0[1]], o + K_PEN);
        cf.set([...c.lambda, c.C0[2]], o + K_LAM);
      }
    });
    mesh.forEach((c, j) => {
      const [a, b, c1, c2] = c.bodies.map((body) => index.get(body)!);
      const i = manifolds.length + j;
      mu.set([a, b, k, 1], i * MANIFOLD_WORDS);
      mf.set([c.basis[0], c.basis[1], c.basis[2], c.friction], i * MANIFOLD_WORDS + M_GEO);
      const o = k++ * CONTACT_WORDS;
      const side = c.side < 0 ? MESH_SIDE_BIT : 0;
      if (c instanceof EdgeEdgeContact) {
        // (The reference numbers its edges as the stage does: a₀ below a₁, and the first edge's index below the second's)
        const edge = this.meshContact!.edge(a, c1);
        if (edge < 0 || a > c1 || b > c2 || this.meshContact!.edge(b, c2) <= edge) throw new Error('seedFrom: an edge–edge contact\'s edges are not the mesh contact edges in the stage\'s order');
        cf.set([c.s, c.t, 0], o + K_RA);
        cu[o + K_RA + 3] = (MESH_BIT | MESH_EDGE_BIT | side | edge) >>> 0;
      } else {
        const tri = this.meshContact!.triangle(b, c1, c2);
        if (tri < 0) throw new Error('seedFrom: a vertex–triangle contact\'s triangle is not one of the mesh contact triangles');
        cf.set((c as VertexTriangleContact).b, o + K_RA);
        cu[o + K_RA + 3] = (MESH_BIT | side | tri) >>> 0;
      }
      cf.set([c1, c2, 0, c.C0[0]], o + K_RB);
      cf.set([...c.penalty, c.C0[1]], o + K_PEN);
      cf.set([...c.lambda, c.C0[2]], o + K_LAM);
    });
    // The next step reads last step's contacts from the buffers it does not write
    this.device.queue.writeBuffer(this.storage.contactBuffers[1 - this.storage.parity], 0, cWords);
    this.device.queue.writeBuffer(this.storage.manifoldBuffers[1 - this.storage.parity], 0, mWords);
    const counters = new Uint32Array(COUNTER_WORDS);
    counters[C_CONTACTS] = n;
    counters[C_MANIFOLDS] = manifolds.length + mesh.length;
    this.device.queue.writeBuffer(this.storage.counterBuffer, 0, counters);
    // Seeded afresh: every slot's sleep state goes
    if (this.sleepStage) {
      for (let i = 0; i < this.blockSlots; i++) this.sleepRequest(i, R_RESET | R_KEEP_MASS | this.forbidden(i));
      this.wakeAll();
    }
  }

  /**
   * Colours reproducing the reference's Gauss-Seidel order (newest dynamic body first, one
   * body per colour). Only for scenes with at most MAX_COLORS dynamic bodies.
   */
  sequentialColors(): Uint32Array<ArrayBuffer> {
    const colors = new Uint32Array(this.blockSlots).fill(NO_COLOR);
    let next = 0;
    if (this.particleCount === 0) {
      for (let i = this.bodyCount - 1; i >= 0; i--) if (this.bodies[i].dynamic && !(this.lifecycle[i] & BODY_DISABLED)) colors[i] = next++;
    } else {
      // The reference's order over rigid bodies and particles alike: bodies added since it, then its own
      const take = (i: number) => {
        const info = i >= this.particleBase ? this.particleInfo[i - this.particleBase] : this.bodies[i];
        if (info.dynamic && !(this.lifecycle[i] & BODY_DISABLED)) colors[i] = next++;
      };
      for (let i = this.bodyCount - 1; i >= this.refToGpu.length - this.particleCount; i--) take(i);
      for (let r = this.refToGpu.length - 1; r >= 0; r--) take(this.refToGpu[r]);
    }
    if (next > MAX_COLORS) throw new Error(`sequentialColors: ${next} dynamic bodies, at most ${MAX_COLORS}`);
    return colors;
  }

  // --- Hulls ----------------------------------------------------------------------------------

  /**
   * A hull's header offset in the hull buffer, uploading it on first use. `native`: a hull body's (the contacts
   * module's hull narrowphase compiled); false for a compound's hull part (2026-12-04), which only the geometry path
   * reads.
   */
  private acquireHull(shape: HullShape, native = true): number {
    const slot = this.hullSlots.get(shape);
    // Fixed: refused before anything changes (the hull pipeline compiled, the allocator)
    if (!slot && this.fixed) this.fixedHullFit(this.geometry, hullSize(shape));
    if (native) this.collision.useHullNarrowphase(this.nativeSensors, shape.rollingCylinder);
    if (slot) {
      slot.refs++;
      return slot.offset;
    }
    const size = hullSize(shape);
    const fromTop = this.geometry.block(size) < 0;
    const offset = this.geometry.allocate(size);
    if (fromTop && this.geometry.top > this.storage.hullCapacity) this.growHulls(this.geometry.top);
    // f32 holds offsets exactly up to 2^24 (angVel.w = SHAPE_HULL + offset)
    if (offset + SHAPE_HULL >= 2 ** 24) throw new Error('hull buffer beyond 2^24 vec4s');
    this.device.queue.writeBuffer(this.storage.hullBuffer, offset * 16, packHull(shape, offset));
    this.hullSlots.set(shape, { offset, size, refs: 1 });
    return offset;
  }

  private releaseHull(shape: HullShape): void {
    const slot = this.hullSlots.get(shape);
    if (!slot || --slot.refs > 0) return;
    this.hullSlots.delete(shape);
    // Merge neighbouring free blocks so big hulls fit again
    this.geometry.release(slot.offset, slot.size);
  }

  /**
   * @internal Whether `shape` can be pinned now without growing anything: it is resident (in
   * use or pinned), or a free block or the room above the top fits it. Changes nothing. False
   * where hulls collide as boxes (GpuSolver3D.hulls). An adaptive solver grows to fit.
   */
  canPinHull(shape: HullShape): boolean {
    if (!this.hulls) return false;
    if (this.hullSlots.has(shape)) return true;
    if (!this.fixed) return true;
    try {
      this.fixedHullFit(this.geometry, hullSize(shape));
      return true;
    } catch (error) {
      if (error instanceof StorageCapacityError) return false;
      throw error;
    }
  }

  /**
   * @internal Hold `shape` resident: one reference, as a body using it takes, keyed by object
   * identity. Compiles the hull narrowphase now if no hull has yet and uploads the shape on its
   * first use, so bodies packed with it later neither compile nor upload. Throws
   * StorageCapacityError (fixed storage, changing nothing) if it does not fit, and an Error
   * where hulls collide as boxes.
   */
  pinHull(shape: HullShape): void {
    if (!this.hulls) throw new Error('GpuSolver3D.pinHull: hulls collide as boxes on this device (GpuSolver3D.hulls)');
    this.acquireHull(shape);
    this.hullPins.set(shape, (this.hullPins.get(shape) ?? 0) + 1);
  }

  /** @internal Release one pinHull reference to `shape` (its storage goes once no body uses it either). */
  unpinHull(shape: HullShape): void {
    const pins = this.hullPins.get(shape);
    if (!pins) throw new Error('GpuSolver3D.unpinHull: this shape is not pinned');
    if (pins > 1) this.hullPins.set(shape, pins - 1);
    else this.hullPins.delete(shape);
    this.releaseHull(shape);
  }

  // --- Compounds (STE-3343 WC-10) ------------------------------------------------------------------

  /**
   * A compound shape's record offset in the geometry buffer, packed and uploaded on first use, with its hull parts'
   * records (one reference each, shared with hull bodies of the same HullShape) and the hull part variant.
   */
  private acquireCompound(shape: CompoundShape): number {
    const slot = this.compoundSlots.get(shape);
    if (slot) {
      slot.refs++;
      return slot.offset;
    }
    const hulls = shape.children.flatMap((c) => (c.hull ? [c.hull] : []));
    this.collision.useCompoundParts(hulls.length > 0, shape.children.some((c) => c.shape === 'capsule'), shape.children.length, hulls.some((h) => h.rollingCylinder));
    const taken: HullShape[] = [];
    try {
      const at = new Map<HullShape, number>();
      for (const hull of hulls) {
        at.set(hull, this.acquireHull(hull, false));
        taken.push(hull);
      }
      const offset = this.allocateGeometry(compoundRecordVec4s(shape.children.length));
      this.writeGeometry(offset, packCompoundShape(shape.children, (i) => at.get(shape.children[i].hull!)!));
      this.compoundSlots.set(shape, { offset, refs: 1 });
      return offset;
    } catch (error) {
      for (const hull of taken) this.releaseHull(hull);
      throw error;
    }
  }

  private releaseCompound(shape: CompoundShape): void {
    const slot = this.compoundSlots.get(shape);
    if (!slot || --slot.refs > 0) return;
    this.compoundSlots.delete(shape);
    this.freeGeometry(slot.offset);
    for (const c of shape.children) if (c.hull) this.releaseHull(c.hull);
  }

  /**
   * Fixed storage: where a new hull of `size` vec4s would go in this free list and top, without
   * changing them; throws StorageCapacityError (requested: `size`, capacity: the largest run of
   * free vec4s, a block or the room above the top) if it fits nowhere. No compaction: free vec4s
   * split over blocks can be too fragmented for a hull that fits their sum.
   */
  private fixedHullFit(alloc: GeometryAllocator, size: number): number {
    const offset = alloc.placement(size);
    if (alloc.block(size) < 0 && alloc.top + size > this.storage.hullCapacity) {
      throw new StorageCapacityError('hullVec4s', size, alloc.largest(this.storage.hullCapacity));
    }
    if (offset + SHAPE_HULL >= 2 ** 24) throw new StorageCapacityError('hullOffset', offset + SHAPE_HULL, 2 ** 24 - 1);
    return offset;
  }

  // --- Geometry records (docs/WORLD_COLLIDERS_DESIGN.md §4.2; host only, no shader reads them yet) ---

  /** Vec4s of the geometry buffer (the hull buffer) now allocated, and what is handed out, free below the top, and still above it. */
  geometryUsage(): { capacity: number; top: number; used: number; free: number; largestFree: number } {
    const capacity = this.storage.hullCapacity;
    const free = this.geometry.free.reduce((n, b) => n + b.size, 0);
    return { capacity, top: this.geometry.top, used: this.geometry.used, free, largestFree: this.geometry.largest(capacity) };
  }

  /**
   * @internal Whether a geometry record of `size` vec4s could be allocated now without growing
   * anything: a free block or the room above the top holds it (an adaptive solver grows to fit,
   * so true unless the offset would pass 2^24 - 16). Changes nothing.
   */
  canAllocateGeometry(size: number): boolean {
    if (!Number.isInteger(size) || size < 1) return false;
    const offset = this.geometry.placement(size);
    if (offset >= GEOMETRY_OFFSET_LIMIT) return false;
    return !this.fixed || this.geometry.block(size) >= 0 || this.geometry.top + size <= this.storage.hullCapacity;
  }

  /**
   * @internal Reserve `size` vec4s in the geometry buffer, shared with hull records: the first free
   * block that fits, else the top, growing the buffer if adaptive. Returns the header offset (its body
   * code is geometryShapeCode(offset)). Writes nothing: follow with writeGeometry. Fixed storage
   * throws StorageCapacityError('geometryVec4s' | 'geometryOffset'), changing nothing, if it does not
   * fit. No compaction.
   */
  allocateGeometry(size: number): number {
    if (!Number.isInteger(size) || size < 1) throw new RangeError(`GpuSolver3D.allocateGeometry: size ${size} is not a positive integer`);
    const capacity = this.storage.hullCapacity;
    const offset = this.geometry.placement(size);
    const fromTop = this.geometry.block(size) < 0;
    // Refused before anything changes: a fixed plan's room, and the offset an f32 holds
    if (fromTop && this.fixed && this.geometry.top + size > capacity) throw new StorageCapacityError('geometryVec4s', size, this.geometry.largest(capacity));
    if (offset >= GEOMETRY_OFFSET_LIMIT) throw new StorageCapacityError('geometryOffset', offset + 16, 2 ** 24);
    this.geometry.allocate(size);
    if (fromTop && this.geometry.top > capacity) this.growHulls(this.geometry.top);
    this.geometryBlocks.set(offset, size);
    return offset;
  }

  /** @internal Write `words` into the block at `offset` (as allocateGeometry returned it), starting `at` vec4s into it. Floats and integers share the buffer: pass the Uint32Array of a record with its floats bitcast. */
  writeGeometry(offset: number, words: Uint32Array<ArrayBuffer> | Float32Array<ArrayBuffer>, at = 0): void {
    const size = this.geometryBlocks.get(offset);
    if (size === undefined) throw new Error(`GpuSolver3D.writeGeometry: no geometry block at offset ${offset}`);
    if (words.length % 4 !== 0 || at < 0 || at + words.length / 4 > size) throw new RangeError(`GpuSolver3D.writeGeometry: ${words.length} words at +${at} do not fit the block of ${size} vec4s at ${offset}`);
    this.device.queue.writeBuffer(this.storage.hullBuffer, (offset + at) * 16, words);
  }

  /** @internal Return the block allocateGeometry made at `offset` (its neighbours merge). Its contents stay until overwritten: no body may still point at it. */
  freeGeometry(offset: number): void {
    const size = this.geometryBlocks.get(offset);
    if (size === undefined) throw new Error(`GpuSolver3D.freeGeometry: no geometry block at offset ${offset}`);
    this.geometryBlocks.delete(offset);
    this.geometry.release(offset, size);
  }

  /**
   * Fixed storage: throws StorageCapacityError, changing nothing, unless the hulls `count` body
   * writes take fit. Write k puts `body(k)` in slot `slot(k)`, in order, as pack does: the slot's
   * old hull released (to the free list once nothing uses it), then its new one taken. Run
   * against a copy of the allocator, so a batch that frees space before it takes some fits.
   */
  private preflightHulls(count: number, slot: (k: number) => number, body: (k: number) => Rigid): void {
    if (this.nativeSensors) for (let k = 0; k < count; k++) this.assertNativeShape(this.nativeShape(body(k)));
    if (!this.fixed || !this.hulls) return;
    let sim: { slots: Map<HullShape, HullSlot>; alloc: GeometryAllocator; written: Map<number, HullShape | undefined> } | null = null;
    for (let k = 0; k < count; k++) {
      const index = slot(k);
      const shape = hullOf(body(k));
      const old = sim?.written.has(index) ? sim.written.get(index) : this.bodies[index]?.hull;
      if (old === shape) continue;
      sim ??= {
        slots: new Map([...this.hullSlots].map(([s, h]) => [s, { ...h }])),
        alloc: this.geometry.clone(),
        written: new Map(),
      };
      sim.written.set(index, shape);
      // releaseHull
      const was = old && sim.slots.get(old);
      if (was && --was.refs <= 0) {
        sim.slots.delete(old);
        sim.alloc.release(was.offset, was.size);
      }
      if (!shape) continue;
      // acquireHull
      const held = sim.slots.get(shape);
      if (held) {
        held.refs++;
        continue;
      }
      const size = hullSize(shape);
      const offset = this.fixedHullFit(sim.alloc, size);
      sim.alloc.allocate(size);
      sim.slots.set(shape, { offset, size, refs: 1 });
    }
  }

  private growHulls(needed: number): void {
    this.storage.growHulls(needed);
    if (this.storage.contactBuffers) this.rebuildBindings();
  }

  // --- Scene edits -----------------------------------------------------------------------------

  /** Append a body (refused beyond the capacity). Returns its index or -1. */
  addBody(body: Rigid): number {
    return this.addBodies([body]);
  }

  /**
   * Append bodies (as many as fit), returning the first one's index (-1 if none fit). One
   * call for a batch: each call rebuilds the adjacency scan (not with fixed storage, whose scan
   * covers every slot). Fixed storage: throws StorageCapacityError, changing nothing, if the
   * batch's hulls do not fit.
   */
  addBodies(bodies: Rigid[]): number {
    this.assertRigid(bodies, 'addBodies');
    // (Below the particle region, when there is one)
    const n = Math.min(bodies.length, (this.particleCapacity > 0 ? this.particleBase : this.bodyCapacity) - this.bodyCount);
    if (n <= 0) return -1;
    const first = this.bodyCount;
    this.preflightHulls(n, (k) => first + k, (k) => bodies[k]);
    this.bodyCount += n;
    const batch = bodies.slice(0, n);
    this.writeBodies(first, batch);
    this.device.queue.writeBuffer(this.storage.colorBuffer, first * 4, new Uint32Array(n).fill(NO_COLOR));
    if (this.fixed) return first;
    this.reserveFor(batch);
    this.storage.rescanAdjacency(this.blockSlots);
    return first;
  }

  /** Append a joint between body indices (a = -1: world point rA) with fresh state. */
  appendJoint(a: number, b: number, rA: ArrayLike<number>, rB: ArrayLike<number>, stiffnessLin: number, stiffnessAng: number): number {
    const fill = (o: Float32Array) => {
      freshJoint(o);
      o[J_PEN_LIN + 3] = finite(stiffnessLin);
      o[J_PEN_ANG + 3] = finite(stiffnessAng);
      o.set([rA[0], rA[1], rA[2]], J_RA);
      o.set([rB[0], rB[1], rB[2]], J_RB);
      // Torque arm as in the reference Joint constructor
      const sa = a >= 0 ? this.bodies[a].size : [0, 0, 0];
      const sb = this.bodies[b].size;
      o[J_LAM_ANG + 3] = (sa[0] + sb[0]) ** 2 + (sa[1] + sb[1]) ** 2 + (sa[2] + sb[2]) ** 2;
    };
    // Fixed storage: released slots first, as appendJoints (StorageCapacityError when none is left)
    if (this.fixed) {
      this.checkEndpoints('appendJoint', [{ a, b }]);
      return this.appendConstraints(1, (_, o) => {
        fill(o);
        return [T_JOINT, a, b];
      })[0];
    }
    const slot = this.jointCount;
    if (slot >= this.storage.jointCapacity) this.allocateJoints(this.storage.jointCapacity * 2);
    this.jointCount++;
    const o = new Float32Array(JOINT_FLOATS);
    fill(o);
    this.info.set([T_JOINT, a, b, 0], slot * 4);
    this.noteEnds(slot, T_JOINT, o);
    this.device.queue.writeBuffer(this.storage.jointBuffer, slot * JOINT_FLOATS * 4, o);
    this.device.queue.writeBuffer(this.storage.infoBuffer, slot * 16, this.info, slot * 4, 4);
    this.noCollide(a, b, slot);
    this.wakeJointEnds([slot]);
    return slot;
  }

  /** @internal Hard ball joint from a world point to a body-local point, reusing released slots. */
  appendWorldJoint(b: number, anchorWorld: ArrayLike<number>, anchorBody: ArrayLike<number>, policy: WorldAnchorPolicy = 'legacy'): number {
    if (this.destroyed) throw new Error('Solver is destroyed');
    checkWorldAnchorPolicy(policy);
    if (policy === 'inertial-hard' && !this.supportsNativeSensors) throw new Error('World-anchor policy requires built-in standard shaders');
    this.checkEndpoints('appendWorldJoint', [{ a: -1, b }]);
    const copy = (v: ArrayLike<number>): number[] => {
      if (v == null || v.length !== 3) throw new TypeError('appendWorldJoint: anchors need three finite f32 numbers');
      const out = [v[0], v[1], v[2]];
      if (!out.every(x => typeof x === 'number' && Number.isFinite(Math.fround(x)))) throw new TypeError('appendWorldJoint: anchors need three finite f32 numbers');
      return out;
    };
    const rA = copy(anchorWorld), rB = copy(anchorBody);
    const sb = this.bodies[b].size;
    const torqueArm = sb[0] ** 2 + sb[1] ** 2 + sb[2] ** 2;
    if (!Number.isFinite(Math.fround(torqueArm))) throw new RangeError('appendWorldJoint: torque arm must be finite as f32');
    if (this.fixed && !this.freeSlots.length && this.jointCount >= this.storage.jointCapacity) throw new StorageCapacityError('joints', this.jointCount + 1, this.storage.jointCapacity);
    if (policy === 'inertial-hard') {
      checkWorldAnchorCoordinates([0, 0, 0], rA, rB);
      worldAnchorFloor(this.bodies[b], this.params.dt, rB, this.stiffnessUnit);
      this.solve.prepareWorldAnchors();
    }
    const slot = this.appendConstraints(1, (_, o) => {
      freshJoint(o);
      o[J_PEN_LIN + 3] = BIG;
      o.set(rA, J_RA);
      o.set(rB, J_RB);
      o[J_LAM_ANG + 3] = torqueArm;
      return [T_JOINT, -1, b];
    }, policy === 'inertial-hard' ? WORLD_ANCHOR_INERTIAL_HARD : 0)[0];
    if (policy === 'inertial-hard') this.worldAnchorRows.set(slot, { b, local: rB });
    return slot;
  }

  /**
   * Append joints between body pairs in one upload (appendJoint one at a time is a write per
   * joint): each holds `rA` on its first body to `rB` on its second, rigidly (or with `angular`
   * 0, as a ball joint: free to turn), until the angular force it carries passes `fracture`
   * (with `linear`, or the linear force: not in the paper, which breaks joints on torque alone).
   * `fracture` and `linear` are the call's defaults: a joint's own, in its spec, override them,
   * so one call can hold joints of any strength. A spec's `rest` makes the angle lock hold a
   * turn between its bodies, its `yield` lets it bend and keep the bend, and its `breakBend`
   * breaks it once it has bent so far (see JointSpec). A spec it cannot take (a body the solver
   * does not have, a rest that is not a rotation, a threshold out of range, ...) throws before any
   * slot is taken: the solver is left as it was. Returns their slots.
   */
  appendJoints(joints: JointSpec[], fracture = Infinity, linear = false): number[] {
    // Checked before any slot is taken, so a bad spec leaves the solver as it was (appendConstraints
    // takes the freed slots and counts the new ones before it reads a spec's bodies: they are checked here)
    const rests = joints.map((j) => (j.rest ? unitRotation(j.rest, 'appendJoints: rest') : null));
    const bodies = this.bodyCount;
    for (const [k, j] of joints.entries()) {
      for (const [end, index] of [['a', j.a], ['b', j.b]] as const) {
        if (!(Number.isInteger(index) && index >= 0 && index < bodies)) throw new Error(`appendJoints: spec ${k}: ${end} must be the index of a body in the solver (an integer below ${bodies}), not ${index}`);
      }
      // A threshold's sign is the flag for breaking on the linear force too: that is `linear`'s to say
      const limit = j.fracture ?? fracture;
      if (!(limit >= 0)) throw new Error(`appendJoints: fracture is a force of at least 0 (a pull is limited with linear), not ${limit}`);
      if (j.rest && j.angular === 0) throw new Error('appendJoints: rest needs an angle lock to hold it: a ball joint (angular: 0) has none');
      checkTorqueThresholds(j, 'appendJoints');
      if (j.initialPenalty !== undefined && !(j.initialPenalty >= 0 && j.initialPenalty <= PENALTY_MAX * this.stiffnessUnit)) throw new Error(`appendJoints: initialPenalty is a penalty from 0 to ${PENALTY_MAX * this.stiffnessUnit} (N/m), not ${j.initialPenalty}`);
      if (j.breakTorque !== undefined && j.angular !== undefined) throw new Error('appendJoints: breakTorque needs a rigid angle lock (leave angular out): a ball joint carries no torque');
      if (j.breakPull !== undefined && j.angular !== undefined) throw new Error('appendJoints: breakPull is for fixed joints (leave angular out): a ball joint breaks on its pull with fracture and linear');
      const yieldAt = j.yield ?? j.yieldTorque;
      if (j.breakBend !== undefined) {
        checkBreakBend(j.breakBend, 'appendJoints');
        if (j.breakBend < Infinity && !(yieldAt !== undefined && yieldAt < Infinity)) throw new Error('appendJoints: breakBend limits how far a plastic joint bends: it needs a yield');
      }
      if (yieldAt === undefined) continue;
      if (j.yield !== undefined && !(j.yield >= 0)) throw new Error(`appendJoints: yield is a force of at least 0, not ${j.yield}`);
      if (j.angular !== undefined) throw new Error('appendJoints: yield needs a rigid angle lock (leave angular out): a ball joint has none to bend');
    }
    if (joints.some((j) => j.breakPull !== undefined && j.breakPull < Infinity)) this.enablePullThreshold();
    return this.appendConstraints(joints.length, (k, o) => {
      const spec = joints[k];
      const { a, b, rA, rB, angular } = spec;
      freshJoint(o);
      o[J_PEN_LIN + 3] = BIG;
      o[J_PEN_ANG + 3] = angular === undefined ? BIG : finite(angular);
      if (spec.initialPenalty) o.fill(spec.initialPenalty, J_PEN_LIN, J_PEN_LIN + 3);
      const [sa, sb] = [this.bodies[a].size, this.bodies[b].size];
      o[J_LAM_ANG + 3] = (sa[0] + sb[0]) ** 2 + (sa[1] + sb[1]) ** 2 + (sa[2] + sb[2]) ** 2;
      // A torque threshold over the torque arm as written (f32), the one the dual's |λ_ang| answers to
      const limit = finite(spec.breakTorque !== undefined ? perArm(spec.breakTorque, o[J_LAM_ANG + 3]) : spec.fracture ?? fracture);
      o[J_LAM_LIN + 3] = (spec.linear ?? linear) ? -limit : limit;
      if (spec.yield !== undefined) o[J_YIELD] = finite(spec.yield);
      if (spec.yieldTorque !== undefined) o[J_YIELD] = finite(perArm(spec.yieldTorque, o[J_LAM_ANG + 3]));
      if (spec.breakBend !== undefined) o[J_BREAK_BEND] = finite(spec.breakBend);
      const rest = rests[k];
      if (rest) {
        o.set(rest, J_REST);
        o.set(rest, J_REST_START);
      }
      o.set([rA[0], rA[1], rA[2]], J_RA);
      o.set([rB[0], rB[1], rB[2]], J_RB);
      // The pull threshold (./wgsl-joint-pull.ts), after rA's xyz; 0 (as written): none. Never ±Infinity on the GPU
      if (spec.breakPull !== undefined && spec.breakPull < Infinity) o[J_PULL] = Math.min(spec.breakPull, BIG);
      return [T_JOINT, a, b];
    });
  }

  /**
   * Append springs between body pairs in one upload: each pulls `rA` on its first body towards
   * `rB` on its second with `stiffness` (N/m), about `rest` metres apart. Returns their slots.
   */
  appendSprings(springs: { a: number; b: number; rA: ArrayLike<number>; rB: ArrayLike<number>; stiffness: number; rest: number }[]): number[] {
    if (this.fixed) this.checkEndpoints('appendSprings', springs);
    return this.appendConstraints(springs.length, (k, o) => {
      const { a, b, rA, rB, stiffness, rest } = springs[k];
      o[J_PEN_LIN + 3] = finite(stiffness);
      o.set([rA[0], rA[1], rA[2], rest], J_RA);
      o.set([rB[0], rB[1], rB[2]], J_RB);
      return [T_SPRING, a, b];
    });
  }

  /**
   * Hinges between bodies (T_HINGE, ./layout.ts) with fresh state, in one upload: each holds rA on
   * a (-1: the world point rA) to rB on b, turning freely about `axis` (a's frame) but for its
   * limits and motor. The first hinge a solver holds switches its solve module to the hinge
   * variant (enableHinges). Every spec is checked before any slot is taken. Returns their slots.
   */
  appendHinges(specs: HingeSpec[]): number[] {
    if (this.destroyed) throw new Error('Solver is destroyed');
    const rests = specs.map((h) => unitRotation(h.rest, 'appendHinges: rest'));
    const axes = specs.map((h, k) => {
      const l = h.axis?.length === 3 ? Math.hypot(h.axis[0], h.axis[1], h.axis[2]) : NaN;
      if (!(l > 0) || !Number.isFinite(l)) throw new Error(`appendHinges: spec ${k}: axis is three finite numbers, not all zero`);
      return [h.axis[0] / l, h.axis[1] / l, h.axis[2] / l];
    });
    const bodies = this.bodyCount;
    for (const [k, h] of specs.entries()) {
      if (!((h.a === -1 || (Number.isInteger(h.a) && h.a >= 0 && h.a < bodies)) && Number.isInteger(h.b) && h.b >= 0 && h.b < bodies && h.a !== h.b)) {
        throw new Error(`appendHinges: spec ${k}: ${h.a} and ${h.b} are not two bodies in the solver (a may be -1, the world)`);
      }
      const limit = h.fracture ?? Infinity;
      if (!(limit >= 0)) throw new Error(`appendHinges: spec ${k}: fracture is a force of at least 0, not ${limit}`);
      checkTorqueThresholds(h, `appendHinges: spec ${k}`);
      checkHingeLimits(h.lower ?? -Infinity, h.upper ?? Infinity, `appendHinges: spec ${k}`);
      if (h.motor && 'targetAngle' in h.motor) checkHingeServo(h.motor, `appendHinges: spec ${k}`);
      else if (h.motor) checkHingeMotor(h.motor.speed, h.motor.maxTorque, `appendHinges: spec ${k}`);
    }
    if (this.fixed && specs.length > this.freeSlots.length + this.storage.jointCapacity - this.jointCount) {
      throw new StorageCapacityError('joints', this.jointCount - this.freeSlots.length + specs.length, this.storage.jointCapacity);
    }
    if (specs.length) this.enableHinges();
    if (specs.some((h) => h.motor && 'targetAngle' in h.motor)) this.enableHingeServo();
    return this.appendConstraints(specs.length, (k, o) => {
      const h = specs[k];
      const { a, b, rA, rB } = h;
      o[J_PEN_LIN + 3] = BIG;
      o[J_PEN_ANG + 3] = BIG;
      const sa = a >= 0 ? this.bodies[a].size : [0, 0, 0];
      const sb = this.bodies[b].size;
      o[J_LAM_ANG + 3] = (sa[0] + sb[0]) ** 2 + (sa[1] + sb[1]) ** 2 + (sa[2] + sb[2]) ** 2;
      const limit = finite(h.breakTorque !== undefined ? perArm(h.breakTorque, o[J_LAM_ANG + 3]) : h.fracture ?? Infinity);
      o[J_LAM_LIN + 3] = h.linear ? -limit : limit;
      if (h.motor && 'targetAngle' in h.motor) {
        const w = servoWords(h.motor.targetAngle, h.motor.maxTorque, h.motor.stiffness ?? Infinity, h.motor.damping ?? 0, o[J_LAM_ANG + 3]);
        o.set([w.lambda], J_HINGE_MOTOR_LAMBDA);
        o.set([w.penalty, w.target, w.cap], J_HINGE_MOTOR_PENALTY);
      } else {
        o[J_HINGE_MOTOR_SPEED] = h.motor?.speed ?? 0;
        o[J_HINGE_MOTOR_MAX_TORQUE] = h.motor?.maxTorque ?? 0;
      }
      o.set([rA[0], rA[1], rA[2], finite(h.lower ?? -Infinity)], J_RA);
      o.set([rB[0], rB[1], rB[2], finite(h.upper ?? Infinity)], J_RB);
      o.set(rests[k], J_REST);
      o.set(axes[k], J_HINGE_AXIS);
      return [T_HINGE, a, b];
    });
  }

  /**
   * Compile the hinge variant of the solve module (and of the native-sensor one, when sensors are
   * on), once; appendHinges does on its first hinge. A failure leaves the solver as it was. Not with
   * a custom solve module (shaders.solve), which has no hinge rows.
   */
  enableHinges(): void {
    if (this.hinge) return;
    if (this.destroyed) throw new Error('Solver is destroyed');
    if (this.solve.custom) throw new Error('GpuSolver3D: a custom solve module (shaders.solve) has no hinge rows: use the built-in solve shaders');
    this.solve.recompile(this.builtInSolveCode(true, this.swingTwist, this.strainLimit), true, this.nativeSensors, this.swingTwist);
    this.hinge = true;
  }

  /**
   * Compile the position-motor variant of the hinge rows (./wgsl-hinge-servo.ts), once (and the
   * hinge variant first, if not yet); appendHinges and setHingeServo do on the first position motor.
   * A failure leaves the solver as it was. Not with a custom solve module.
   */
  enableHingeServo(): void {
    if (this.servo) return;
    if (this.destroyed) throw new Error('Solver is destroyed');
    if (this.solve.custom) throw new Error('GpuSolver3D: a custom solve module (shaders.solve) has no hinge rows: use the built-in solve shaders');
    this.enableHinges();
    this.servo = this.solve.servo = true;
    try {
      this.solve.recompile(this.builtInSolveCode(true, this.swingTwist, this.strainLimit), true, this.nativeSensors, this.swingTwist);
    } catch (error) {
      this.servo = this.solve.servo = false;
      throw error;
    }
  }

  /** Whether the hinge rows take position motors (enableHingeServo). */
  get hingeServoCode(): boolean {
    return this.servo;
  }

  /**
   * Compile the pull-threshold variant of the fixed joints' fracture test (./wgsl-joint-pull.ts), once;
   * appendJoints does on the first joint with a `breakPull`. A failure leaves the solver as it was. Not
   * with a custom solve module.
   */
  enablePullThreshold(): void {
    if (this.pull) return;
    if (this.destroyed) throw new Error('Solver is destroyed');
    if (this.solve.custom) throw new Error('GpuSolver3D: a custom solve module (shaders.solve) has no pull threshold: use the built-in solve shaders');
    this.pull = this.solve.pull = true;
    try {
      this.solve.recompile(this.builtInSolveCode(this.hinge, this.swingTwist, this.strainLimit), this.hinge, this.nativeSensors, this.swingTwist);
    } catch (error) {
      this.pull = this.solve.pull = false;
      throw error;
    }
  }

  /** Whether the fixed joints' fracture test takes a pull threshold of its own (enablePullThreshold). */
  get pullThresholdCode(): boolean {
    return this.pull;
  }

  /** The built-in solve module with or without the hinge, swing-twist, strain-limit and bending rows, tuned. */
  private builtInSolveCode(hinge: boolean, swingTwist: boolean, strainLimit: boolean, bending = this.bending, precision = this.precision): string {
    const built = this.distance === 'none' && !hinge && !swingTwist ? (this.sensorProof ? sensorProofSolveWGSL : solveBodyAuxWGSL) : solveWGSLFor(this.distance, hinge, this.sensorProof, swingTwist);
    const pulled = this.pull ? pullSolveWGSL(built) : built;
    const code = this.servo && hinge ? servoSolveWGSL(pulled) : pulled;
    const limited = strainLimit ? limitSolveWGSL(code) : code;
    const all = ccdInertOpenRowsWGSL(clashParallelWGSL(stickSlipLimitWGSL(stickByForceSolveWGSL(stepStartArmsWGSL(sharedFrictionPenaltyWGSL(frictionPenaltyResetWGSL(deepContactsWGSL(exactSpinWGSL(stabilityWGSL(positionPrecisionWGSL(gyroscopicMidpointWGSL(bodyFrameInertiaWGSL(tuneJointsWGSL(bending ? bendSolveWGSL(limited) : limited, this.jointTuning), this.bodyFrameInertia), this.gyroscopicMidpoint), precision), this.stability), this.exactSpin), this.deepContacts), this.frictionPenaltyReset, this.frictionPenaltyCap), this.sharedFrictionPenalty), this.stepStartArms), this.stickByForce), this.stickSlipLimit), this.clashFallback === 'parallel'), this.ccdInertOpenRows);
    const rigid = this.slider ? sliderSolveWGSL(all) : all;
    const rotated = rigidSolveWGSL(this.ccdRotation ? rotationSolveWGSL(rigid) : rigid, this.rigidMarginFraction);
    // Mesh contact's dual last (setMeshContact)
    return this.meshCode ? meshSolveWGSL(rotated) : rotated;
  }

  /** The precision variant for GpuSolverOptions.positionPrecision with or without bending elements. */
  private precisionFor(bending: boolean): PositionPrecision | null {
    if (this.precisionOption === 'f32') return null;
    return this.precisionOption ?? (bending ? 'compensated' : null);
  }

  /**
   * Compile the strain-limit variant of the solve and particle modules (and of the native-sensor
   * ones, when sensors are on), once; appendDistances does on its first limited element. A failure
   * leaves the solver as it was. Needs the distance code and particles.
   */
  enableStrainLimits(): void {
    if (this.strainLimit) return;
    if (this.destroyed) throw new Error('Solver is destroyed');
    if (this.distance === 'none' || this.solve.custom) throw new Error('GpuSolver3D: strain limits need the distance-element code (GpuSolverOptions.distanceElements) and the built-in solve shaders');
    if (!this.particleCapacity) throw new Error('GpuSolver3D: strain limits need a particle region (maxParticles)');
    this.solve.recompile(this.builtInSolveCode(this.hinge, this.swingTwist, true), this.hinge, this.nativeSensors, this.swingTwist, true);
    this.strainLimit = true;
  }

  /** Whether the solve modules hold the strain-limit rows (enableStrainLimits). */
  get strainLimitCode(): boolean {
    return this.strainLimit;
  }

  /**
   * Throws (naming `what`) unless a solver with `options` can hold bending elements: built-in solve
   * shaders and adaptive storage (the adjacency grows to four entries a joint slot), and neither
   * island labels nor sleep, whose kernels read two endpoints a joint (STE-3653 D3-3).
   */
  private static checkBendingOptions(options: GpuSolverOptions, what: string): void {
    if (options.shaders?.solve !== undefined) throw new Error(`${what}: a custom solve module (shaders.solve) has no bending rows: use the built-in solve shaders`);
    if (options.fixed) throw new Error(`${what}: fixed storage budgets no bending elements: they need adaptive storage`);
    if (options.islands) throw new Error(`${what}: bending elements are refused with islands (island labels read two endpoints a joint)`);
    if (options.sleep !== undefined) throw new Error(`${what}: bending elements are refused with sleep (its kernels read two endpoints a joint)`);
  }

  /**
   * Compile the bending variants of the solve, particle and topology modules (and of the
   * native-sensor ones, when sensors are on) and size the adjacency for four endpoints a joint slot,
   * once; appendBends does on its first element. Needs a particle region and the built-in solve
   * shaders; refused with fixed storage, islands or sleep.
   */
  enableBending(): void {
    if (this.bending) return;
    if (this.destroyed) throw new Error('Solver is destroyed');
    if (!this.particleCapacity) throw new Error('GpuSolver3D: bending elements need a particle region (maxParticles)');
    if (this.solve.custom) throw new Error('GpuSolver3D: a custom solve module (shaders.solve) has no bending rows: use the built-in solve shaders');
    if (this.fixed) throw new Error('GpuSolver3D: fixed storage budgets no bending elements: they need adaptive storage');
    if (this.islands) throw new Error('GpuSolver3D: bending elements are refused with islands (island labels read two endpoints a joint)');
    if (this.sleepStage) throw new Error('GpuSolver3D: bending elements are refused with sleep (its kernels read two endpoints a joint)');
    // Every text first (a rewrite that misses throws before anything changes)
    const topology = this.topologyCode(true, this.aero, this.tet);
    // With the option absent the modules turn compensated here too (no other work: between steps every lo
    // field still holds the f32 solver's inertial target, which the variant reads as lo = 0)
    const precision = this.precisionFor(true);
    const solve = this.builtInSolveCode(this.hinge, this.swingTwist, this.strainLimit, true, precision);
    this.solve.recompile(solve, this.hinge, this.nativeSensors, this.swingTwist, this.strainLimit, true, this.aero, this.damping, precision);
    this.topology.recompile(topology);
    this.precision = precision;
    this.bending = true;
    this.storage.jointArity = 4;
    this.rebuildBindings();
  }

  /** Whether the solve, particle and topology modules hold the bending elements (enableBending). */
  get bendingCode(): boolean {
    return this.bending;
  }

  /** The topology kernels: the default, or the four-endpoint (bending) variant, with the aero records' three endpoints, the tet records' four and a mesh contact's four. */
  private topologyCode(bending: boolean, aero: boolean, tet: boolean): string {
    if (!bending) return this.topologyBase;
    const four = bendTopologyWGSL(this.topologyBase);
    const aired = aero ? aeroTopologyWGSL(four) : four;
    const tetted = tet ? tetTopologyWGSL(aired) : aired;
    return this.meshCode ? meshTopologyWGSL(tetted) : tetted;
  }

  /**
   * Compile the aero variants (STE-3653 D3-5, ./wgsl-aero.ts): the four-endpoint variants first
   * (enableBending, whose rows act on bending records only), then the particle primal with the aero
   * rows and the topology with an aero record's three endpoints, once; appendAeros does on its first
   * element. Refused where bending is.
   */
  enableAero(): void {
    if (this.aero) return;
    this.enableBending();
    const topology = this.topologyCode(true, true, this.tet);
    this.solve.recompile(this.builtInSolveCode(this.hinge, this.swingTwist, this.strainLimit, true), this.hinge, this.nativeSensors, this.swingTwist, this.strainLimit, true, true);
    this.topology.recompile(topology);
    this.aero = true;
  }

  /**
   * Compile the tet variants (STE-3658 D5, ./wgsl-tet.ts): the four-endpoint variants first (enableBending,
   * whose rows act on bending records only), then the particle primal with the tet rows and the topology with a
   * tet record's four endpoints, once; appendTets does on its first element. Refused where bending is. `damped`
   * (default false): with the damping rows (enableTetDamping), in the same compile when the tets come first.
   */
  enableTets(damped = false): void {
    if (this.tet) {
      if (damped) this.enableTetDamping();
      return;
    }
    this.enableBending();
    const topology = this.topologyCode(true, this.aero, true);
    const tetDamping = this.tetDamping || damped;
    this.solve.recompile(this.builtInSolveCode(this.hinge, this.swingTwist, this.strainLimit, true), this.hinge, this.nativeSensors, this.swingTwist, this.strainLimit, true, this.aero, this.damping, this.precision, true, tetDamping);
    this.topology.recompile(topology);
    this.tet = true;
    this.tetDamping = tetDamping;
  }

  /** Whether the particle and topology modules hold the tet elements (enableTets). */
  get tetCode(): boolean {
    return this.tet;
  }

  /**
   * Compile the tet rows' strain-rate damping (STE-3658 roadmap item 2, 2026-12-05; ./wgsl-tet.ts), once: with the
   * tet variants if they are not compiled yet (enableTets(true)), else the particle primal alone; appendTets does on
   * its first damped element. A failure leaves the solver as it was.
   */
  enableTetDamping(): void {
    if (this.tetDamping) return;
    if (!this.tet) {
      this.enableTets(true);
      return;
    }
    this.solve.recompile(this.builtInSolveCode(this.hinge, this.swingTwist, this.strainLimit, true), this.hinge, this.nativeSensors, this.swingTwist, this.strainLimit, true, this.aero, this.damping, this.precision, true, true);
    this.tetDamping = true;
  }

  /** Whether the tet rows hold their damping rows (enableTetDamping). */
  get tetDampingCode(): boolean {
    return this.tetDamping;
  }

  /** The joint slot reference rod `r` takes: its index among its solver's table forces. */
  private refSlotOf(r: CosseratRod): number {
    const forces = r.solver.forces;
    if (!this.refSlots || this.refSlots.forces !== forces || this.refSlots.count !== forces.length) {
      const slots = new Map<unknown, number>();
      let slot = 0;
      for (const f of forces) if (tableForce(f)) slots.set(f, slot++);
      this.refSlots = { forces, count: forces.length, slots };
    }
    const slot = this.refSlots.slots.get(r);
    if (slot === undefined) throw new Error('GpuSolver3D: a rod links to a segment its reference does not hold');
    return slot;
  }

  /** Throws (naming `what`) unless a solver with `options` can hold rod elements: built-in solve shaders, no islands or sleep. */
  private static checkRodOptions(options: GpuSolverOptions, what: string): void {
    if (options.shaders?.solve !== undefined) throw new Error(`${what}: a custom solve module (shaders.solve) has no rod orientation pass: use the built-in solve shaders`);
    if (options.islands) throw new Error(`${what}: rod elements are refused with islands (a rod's orientation reads its neighbours')`);
    if (options.sleep !== undefined) throw new Error(`${what}: rod elements are refused with sleep (a rod's orientation reads its neighbours')`);
  }

  /**
   * Compile the rod variants (STE-3657, ./wgsl-rod.ts): the particle primal with the stretch-shear rows and the
   * orientation pass, once; appendRods does on its first element. Needs a particle region and the built-in solve
   * shaders; refused with islands or sleep. A failure leaves the solver as it was.
   */
  enableRods(): void {
    if (this.rod) return;
    if (this.destroyed) throw new Error('Solver is destroyed');
    if (!this.particleCapacity) throw new Error('GpuSolver3D: rod elements need a particle region (maxParticles)');
    if (this.solve.custom) throw new Error('GpuSolver3D: a custom solve module (shaders.solve) has no rod orientation pass: use the built-in solve shaders');
    if (this.islands) throw new Error("GpuSolver3D: rod elements are refused with islands (a rod's orientation reads its neighbours')");
    if (this.sleepStage) throw new Error("GpuSolver3D: rod elements are refused with sleep (a rod's orientation reads its neighbours')");
    this.solve.recompile(this.builtInSolveCode(this.hinge, this.swingTwist, this.strainLimit), this.hinge, this.nativeSensors, this.swingTwist, this.strainLimit, this.bending, this.aero, this.damping, this.precision, this.tet, this.tetDamping, undefined, true);
    this.rod = true;
  }

  /** Whether the particle primal and the stage hold the rod elements (enableRods). */
  get rodCode(): boolean {
    return this.rod;
  }

  /**
   * @internal World (STE-3657): Cosserat rod segments (T_ROD, ./layout.ts; ../ref/rod.ts CosseratRod), one per
   * spec on particle slots `a` (x_i) and `b` (x_{i+1}), in one upload. `prev` and `next` name other specs of the
   * same call by index (-1: none), `parent` a rigid body slot (-1: none); `q` is the orientation, `restPrev` and
   * `restNext` the joints' rests, `kSS`, `kPrev`, `kNext` the stiffnesses (J), `parity` 0 or 1. The first one compiles
   * the rod variants (enableRods). Checked before any slot is taken. Returns their slots.
   */
  appendRods(specs: { a: number; b: number; q: ArrayLike<number>; restPrev: ArrayLike<number>; restNext: ArrayLike<number>; prev: number; next: number; parent: number; parity: number; length: number; kSS: number; kPrev: number; kNext: number; on?: boolean }[]): number[] {
    if (this.destroyed) throw new Error('Solver is destroyed');
    const particle = (i: number) => this.particleCapacity > 0 && Number.isInteger(i) && i >= this.particleBase && this.isBlock(i) && i < 2 ** 24;
    const finite4 = (q: ArrayLike<number>) => q?.length === 4 && Array.from(q).every((v) => Number.isFinite(Math.fround(v)));
    for (const [k, r] of specs.entries()) {
      if (!(particle(r.a) && particle(r.b) && r.a !== r.b)) throw new Error(`appendRods: spec ${k}: a and b are two different particle slots`);
      if (!(finite4(r.q) && finite4(r.restPrev) && finite4(r.restNext))) throw new RangeError(`appendRods: spec ${k}: q, restPrev and restNext are four numbers each, finite as f32`);
      for (const [name, i] of [['prev', r.prev], ['next', r.next]] as const) if (!(i === -1 || (Number.isInteger(i) && i >= 0 && i < specs.length && i !== k))) throw new RangeError(`appendRods: spec ${k}: ${name} is another spec's index or -1`);
      if (!(r.parent === -1 || (Number.isInteger(r.parent) && r.parent >= 0 && r.parent < this.bodyCount && !(this.particleCapacity > 0 && r.parent >= this.particleBase)))) throw new RangeError(`appendRods: spec ${k}: parent is a rigid body slot or -1`);
      if (!(r.parity === 0 || r.parity === 1)) throw new RangeError(`appendRods: spec ${k}: parity is 0 or 1`);
      if (!(r.length > 0 && Number.isFinite(Math.fround(r.length)) && Math.fround(r.length) > 0)) throw new RangeError(`appendRods: spec ${k}: length is finite and above 0 as f32`);
      for (const [name, v] of [['kSS', r.kSS], ['kPrev', r.kPrev], ['kNext', r.kNext]] as const) if (!(v >= 0 && Number.isFinite(Math.fround(v)))) throw new RangeError(`appendRods: spec ${k}: ${name} is finite and at least 0 as f32`);
    }
    if (specs.length) this.enableRods();
    return this.appendConstraints(specs.length, (k, o, slots) => {
      const r = specs[k];
      writeRodWords(o, { ...r, prev: r.prev >= 0 ? slots[r.prev] : -1, next: r.next >= 0 ? slots[r.next] : -1, on: r.on !== false });
      return [T_ROD, r.a, r.b];
    });
  }

  /** @internal World: rod elements on (acting) or off from the next step. */
  setRodsEnabled(slots: readonly number[], on: boolean): void {
    for (const slot of slots) if (!(Number.isInteger(slot) && slot >= 0 && slot < this.jointCount && this.info[slot * 4] === T_ROD)) throw new Error(`setRodsEnabled: joint slot ${slot} is not a rod element`);
    const word = new Float32Array([on ? 1 : 0]);
    for (const slot of slots) this.device.queue.writeBuffer(this.storage.jointBuffer, (slot * JOINT_FLOATS + J_ROD_ON) * 4, word);
  }

  /**
   * @internal World (STE-3658 D5): Stable Neo-Hookean tet elements (T_TET, ./layout.ts; ../ref/tet.ts
   * TetElement), one per tet on four particle slots `x` (positively oriented at rest), with `inverse` its rest
   * shape's D_m⁻¹ (row-major, 9 numbers), `edges` its rest edges X_l − X_0 (l = 1..3, 9 numbers: D_m's columns,
   * the f32 differences of the rest positions), `volume` its rest volume V₀ and `mu`, `lambda` the energy's
   * parameters (TetElement's; snhParameters), `on` false to place it disabled. In one upload. The first one
   * compiles the tet variants (enableTets). Checked before any slot is taken. Returns their slots.
   */
  appendTets(specs: { x: ArrayLike<number>; inverse: ArrayLike<number>; edges: ArrayLike<number>; volume: number; mu: number; lambda: number; on?: boolean; damping?: number }[]): number[] {
    if (this.destroyed) throw new Error('Solver is destroyed');
    for (const [k, { x, inverse, edges, volume, mu, lambda, damping }] of specs.entries()) {
      if (damping !== undefined) checkRayleighDamping(damping, `appendTets: spec ${k}`);
      const ends = Array.from(x ?? []);
      if (ends.length !== 4 || new Set(ends).size !== 4 || !ends.every((i) => this.particleCapacity > 0 && i >= this.particleBase && this.isBlock(i) && i < 2 ** 24)) {
        throw new Error(`appendTets: spec ${k}: x is four different particle slots`);
      }
      if (!(inverse?.length === 9 && Array.from(inverse).every((v) => Number.isFinite(Math.fround(v))))) throw new RangeError(`appendTets: spec ${k}: inverse is nine numbers, finite as f32`);
      if (!(edges?.length === 9 && Array.from(edges).every((v) => Number.isFinite(Math.fround(v))))) throw new RangeError(`appendTets: spec ${k}: edges are nine numbers, finite as f32`);
      if (!(volume > 0 && Number.isFinite(Math.fround(volume)) && Math.fround(volume) > 0)) throw new RangeError(`appendTets: spec ${k}: volume is finite and above 0 as f32, not ${volume}`);
      for (const [name, v] of [['mu', mu], ['lambda', lambda]] as const) {
        if (!(v > 0 && Number.isFinite(Math.fround(v)) && Math.fround(v) > 0)) throw new RangeError(`appendTets: spec ${k}: ${name} is finite and above 0 as f32, not ${v}`);
      }
    }
    if (specs.length) this.enableTets(specs.some((s) => (s.damping ?? 0) > 0));
    // Colour cap and rounds as appendBends raises them, for the tets' graph (each corner a neighbour of the other three)
    if (specs.length && !this.fixedColors) {
      this.colorRounds = Math.max(this.colorRounds, 32);
      const neighbours = new Map<number, Set<number>>();
      for (const { x } of specs) {
        for (let a = 0; a < 4; a++) {
          let set = neighbours.get(x[a]);
          if (!set) neighbours.set(x[a], (set = new Set()));
          for (let b = 0; b < 4; b++) if (b !== a) set.add(x[b]);
        }
      }
      let maxDegree = 0;
      for (const set of neighbours.values()) maxDegree = Math.max(maxDegree, set.size);
      this.colorCap = Math.max(this.colorCap, Math.min(MAX_COLORS, maxDegree + 1 + COLOR_SPARE));
    }
    return this.appendConstraints(specs.length, (k, o) => {
      const { x, inverse, edges, volume, mu, lambda, on, damping } = specs[k];
      writeTetWords(o, inverse, edges, volume, mu, lambda, damping ?? 0);
      if (on === false) o[J_TET_ON] = 0;
      o[J_TET_ENDS] = x[2];
      o[J_TET_ENDS + 1] = x[3];
      return [T_TET, x[0], x[1]];
    });
  }

  /** @internal World: tet elements on (acting) or off from the next step. */
  setTetsEnabled(slots: readonly number[], on: boolean): void {
    for (const slot of slots) if (!(Number.isInteger(slot) && slot >= 0 && slot < this.jointCount && this.info[slot * 4] === T_TET)) throw new Error(`setTetsEnabled: joint slot ${slot} is not a tet element`);
    const word = new Float32Array([on ? 1 : 0]);
    for (const slot of slots) this.device.queue.writeBuffer(this.storage.jointBuffer, (slot * JOINT_FLOATS + J_TET_ON) * 4, word);
  }

  /**
   * @internal World (TetElements.setMaterial, 2026-12-06, STE-3658): tet elements' μ and λ (Pa) and strain-rate
   * damping β (s), from the next step. `specs[k]` is slot `slots[k]`'s whole element as appendTets takes it (the
   * World holds it), and each record is written again whole, as appendTets wrote it, in one writeBuffer call a run
   * of consecutive slots (a body's tets placed together are one run): a tet record holds nothing the solver
   * writes (no penalty, no λ; layout.ts T_TET), so the words that do not change are written with the bits they
   * have. The info records are not touched. A β above 0 compiles the damping rows first if they are not compiled
   * yet (enableTetDamping; a failure leaves the solver and the records as they were); they stay compiled when β
   * goes back to 0. Checked before anything is written.
   */
  setTetMaterial(slots: readonly number[], specs: readonly { x: ArrayLike<number>; inverse: ArrayLike<number>; edges: ArrayLike<number>; volume: number; mu: number; lambda: number; on?: boolean; damping?: number }[]): void {
    if (this.destroyed) throw new Error('Solver is destroyed');
    if (specs.length !== slots.length) throw new Error(`setTetMaterial: ${slots.length} slots and ${specs.length} elements`);
    for (const [k, slot] of slots.entries()) {
      if (!(Number.isInteger(slot) && slot >= 0 && slot < this.jointCount && this.info[slot * 4] === T_TET)) throw new Error(`setTetMaterial: joint slot ${slot} is not a tet element`);
      const { x, mu, lambda, damping } = specs[k];
      // The element must be the one in the slot: its first two ends are the info record's
      if (!(x?.length === 4 && x[0] === this.info[slot * 4 + 1] && x[1] === this.info[slot * 4 + 2])) throw new Error(`setTetMaterial: element ${k} is not the tet in joint slot ${slot}`);
      for (const [name, v] of [['mu', mu], ['lambda', lambda]] as const) {
        if (!(v > 0 && Number.isFinite(Math.fround(v)) && Math.fround(v) > 0)) throw new RangeError(`setTetMaterial: ${name} is finite and above 0 as f32, not ${v}`);
      }
      checkRayleighDamping(damping ?? 0, 'setTetMaterial');
    }
    if (specs.some((spec) => (spec.damping ?? 0) > 0)) this.enableTetDamping();
    const order = slots.map((_, k) => k).sort((p, q) => slots[p] - slots[q]);
    const o = new Float32Array(order.length * JOINT_FLOATS);
    order.forEach((k, at) => {
      const { x, inverse, edges, volume, mu, lambda, on, damping } = specs[k];
      const record = o.subarray(at * JOINT_FLOATS, (at + 1) * JOINT_FLOATS);
      writeTetWords(record, inverse, edges, volume, mu, lambda, damping ?? 0);
      if (on === false) record[J_TET_ON] = 0;
      record[J_TET_ENDS] = x[2];
      record[J_TET_ENDS + 1] = x[3];
    });
    for (let k = 0; k < order.length; ) {
      let e = k + 1;
      while (e < order.length && slots[order[e]] === slots[order[e - 1]] + 1) e++;
      this.device.queue.writeBuffer(this.storage.jointBuffer, slots[order[k]] * JOINT_FLOATS * 4, o, k * JOINT_FLOATS, (e - k) * JOINT_FLOATS);
      k = e;
    }
  }

  /** Whether the particle and topology modules hold the aero elements (enableAero). */
  get aeroCode(): boolean {
    return this.aero;
  }

  /**
   * Compile the damping variant of the particle module (STE-3653 D3-6, ./wgsl-damping.ts; and of the
   * native-sensor one, when sensors are on), once; appendDistances and appendBends do on their first
   * damped element. A failure leaves the solver as it was. Needs a particle region and the built-in
   * solve shaders; the solve module itself is unchanged.
   */
  enableDamping(): void {
    if (this.damping) return;
    if (this.destroyed) throw new Error('Solver is destroyed');
    if (this.solve.custom) throw new Error('GpuSolver3D: a custom solve module (shaders.solve) has no damping rows: use the built-in solve shaders');
    if (!this.particleCapacity) throw new Error('GpuSolver3D: damping needs a particle region (maxParticles)');
    this.solve.recompile(this.builtInSolveCode(this.hinge, this.swingTwist, this.strainLimit), this.hinge, this.nativeSensors, this.swingTwist, this.strainLimit, this.bending, this.aero, true);
    this.damping = true;
  }

  /** Whether the particle module holds the damping rows (enableDamping). */
  get dampingCode(): boolean {
    return this.damping;
  }

  /**
   * @internal World (STE-3653 D3-5): aero elements (T_AERO, ./layout.ts; ../ref/aero.ts Aero), one per
   * triangle on three particle slots `x`, at `drag` (the scale on the wind's pressure coefficient;
   * 0: off), in one upload. The first one compiles the aero variants (enableAero). Checked before
   * any slot is taken. Returns their slots. The wind is the params' (windSpeed, windAngle, windZ,
   * windGust, windPressure).
   */
  appendAeros(specs: { x: ArrayLike<number>; drag: number }[]): number[] {
    if (this.destroyed) throw new Error('Solver is destroyed');
    for (const [k, { x, drag }] of specs.entries()) {
      const ends = Array.from(x ?? []);
      if (ends.length !== 3 || new Set(ends).size !== 3 || !ends.every((i) => this.particleCapacity > 0 && i >= this.particleBase && this.isBlock(i) && i < 2 ** 24)) {
        throw new Error(`appendAeros: spec ${k}: x is three different particle slots`);
      }
      if (!(drag >= 0 && Number.isFinite(Math.fround(drag)))) throw new RangeError(`appendAeros: spec ${k}: drag is finite and at least 0, not ${drag}`);
    }
    if (specs.length) this.enableAero();
    // Colour cap and rounds as appendBends raises them, for the triangles' graph
    if (specs.length && !this.fixedColors) {
      this.colorRounds = Math.max(this.colorRounds, 32);
      const neighbours = new Map<number, Set<number>>();
      for (const { x } of specs) {
        for (let a = 0; a < 3; a++) {
          let set = neighbours.get(x[a]);
          if (!set) neighbours.set(x[a], (set = new Set()));
          for (let b = 0; b < 3; b++) if (b !== a) set.add(x[b]);
        }
      }
      let maxDegree = 0;
      for (const set of neighbours.values()) maxDegree = Math.max(maxDegree, set.size);
      this.colorCap = Math.max(this.colorCap, Math.min(MAX_COLORS, maxDegree + 1 + COLOR_SPARE));
    }
    return this.appendConstraints(specs.length, (k, o) => {
      const { x, drag } = specs[k];
      o[J_AERO_DRAG] = drag;
      o[J_AERO_ENDS] = x[2];
      o[J_AERO_ENDS + 1] = -1;
      return [T_AERO, x[0], x[1]];
    });
  }

  /** @internal World: aero elements' drag scale (0: off) from the next step. */
  setAeroDrag(slots: readonly number[], drag: number): void {
    for (const slot of slots) if (!(Number.isInteger(slot) && slot >= 0 && slot < this.jointCount && this.info[slot * 4] === T_AERO)) throw new Error(`setAeroDrag: joint slot ${slot} is not an aero element`);
    if (!(drag >= 0 && Number.isFinite(Math.fround(drag)))) throw new RangeError(`setAeroDrag: drag is finite and at least 0, not ${drag}`);
    const word = new Float32Array([drag]);
    for (const slot of slots) this.device.queue.writeBuffer(this.storage.jointBuffer, (slot * JOINT_FLOATS + J_AERO_DRAG) * 4, word);
  }

  /**
   * Vertex–triangle (STE-3691 S1) and edge–edge (S2) self-contact (docs/SELF_CONTACT_DESIGN.md §3;
   * ./wgsl-mesh-contact.ts): from the next step, every particle of `meshes` keeps the pair's thickness (half each mesh's
   * τ, m) from every triangle of them but its own, on the side it came from, and (`edges`, default `meshEdgeMode`)
   * every edge of their triangles from every edge it shares no particle with. Each mesh is a run `{ first, count }` of the particle region with
   * its triangles as triples of particle indices within the run; runs are disjoint. Replaces the previous meshes
   * (an empty list keeps the passes, with nothing to find). The first call compiles the four-endpoint variants
   * (enableBending) and the mesh contact rows into the solve, particle and topology modules, once.
   *
   * Candidates: `candidatesPerVertex` (default 8) for each mesh particle and `candidatesPerEdge` (default 1) for each
   * edge (none with edges 'off'), one pool held past the pairs (more are dropped and counted: readMeshContactCounters). `marginFraction` (default 0.1): the contact margin, a fraction of the pair's
   * thickness. Every buffer the passes bind stays within 128 MiB (asserted). Refused with fixed storage, islands,
   * sleep, a collision backend, sensors, a custom solve or contacts module, a mesh particle in a self-collision range,
   * and over 2²⁴ body slots or 2²⁵ triangles or edges. Steps with alpha above 0.999 are refused.
   */
  setMeshContact(meshes: readonly { first: number; count: number; thickness: number; triangles: ArrayLike<number> }[], options: { candidatesPerVertex?: number; candidatesPerEdge?: number; marginFraction?: number; edges?: MeshEdgeMode; pad?: MeshPad } = {}): void {
    if (this.destroyed) throw new Error('Solver is destroyed');
    if (!this.particleCapacity) throw new Error('GpuSolver3D: mesh contact needs a particle region (maxParticles)');
    if (this.fixed) throw new Error('GpuSolver3D: fixed storage budgets no mesh contact: it needs adaptive storage');
    if (this.islands) throw new Error('GpuSolver3D: mesh contact is refused with islands (island labels read two endpoints a manifold)');
    if (this.sleepStage) throw new Error('GpuSolver3D: mesh contact is refused with sleep (its kernels read two endpoints a manifold)');
    if (this.collisionBackend) throw new Error('GpuSolver3D: mesh contact needs the built-in collision (no backend)');
    if (this.sensorProof || this.nativeSensors) throw new Error('GpuSolver3D: mesh contact is refused with sensors');
    if (this.collision.ccd || (this.params.ccdMinSpeed ?? 0) > 0) throw new Error('GpuSolver3D: mesh contact is refused with CCD (ccdMinSpeed): an impact and a mesh contact share key bit 30');
    if (this.solve.custom || this.collision.customContacts) throw new Error('GpuSolver3D: mesh contact needs the built-in solve and contacts modules');
    if (this.particleBase + this.particleCapacity > 2 ** 24) throw new RangeError('setMeshContact: body slots past 2^24 (a mesh contact holds two corners as f32)');
    const perVertex = options.candidatesPerVertex ?? 8;
    if (!(Number.isInteger(perVertex) && perVertex >= 1)) throw new RangeError(`setMeshContact: candidatesPerVertex is a positive integer, not ${perVertex}`);
    const perEdge = options.candidatesPerEdge ?? 1;
    if (!(Number.isInteger(perEdge) && perEdge >= 1)) throw new RangeError(`setMeshContact: candidatesPerEdge is a positive integer, not ${perEdge}`);
    const edgeMode = options.edges ?? this.meshEdgeMode;
    const pad = options.pad ?? this.meshPad;
    if (pad !== 'relative' && pad !== 'directional') throw new RangeError(`setMeshContact: pad is 'relative' or 'directional', not ${String(pad)}`);
    if (edgeMode !== 'hash' && edgeMode !== 'off') throw new RangeError(`setMeshContact: edges is 'hash' or 'off', not ${String(edgeMode)}`);
    const margin = options.marginFraction ?? 0.1;
    if (!(margin >= 0 && margin < 1)) throw new RangeError(`setMeshContact: marginFraction is in [0, 1), not ${margin}`);
    if (this.meshContact && margin !== this.meshMargin) throw new Error('setMeshContact: marginFraction is compiled in; it cannot change');
    const sorted = [...meshes].sort((x, y) => x.first - y.first);
    const slots: MeshContactMesh[] = [];
    let vertices = 0;
    let triangles = 0;
    for (const [k, m] of sorted.entries()) {
      const { first, count, thickness, triangles: t } = m;
      if (!(Number.isInteger(first) && Number.isInteger(count) && first >= 0 && count > 0 && first + count <= this.particleCapacity)) {
        throw new RangeError(`setMeshContact: mesh (${first}, ${count}) is not within the ${this.particleCapacity} particle slots`);
      }
      if (k > 0 && first < sorted[k - 1].first + sorted[k - 1].count) throw new RangeError(`setMeshContact: meshes (${sorted[k - 1].first}, ${sorted[k - 1].count}) and (${first}, ${count}) overlap`);
      if (!(thickness > 0 && Number.isFinite(Math.fround(thickness)))) throw new RangeError(`setMeshContact: thickness is finite and above 0, not ${thickness}`);
      if (t.length % 3 !== 0) throw new RangeError(`setMeshContact: mesh (${first}, ${count}) has ${t.length} triangle indices, not a multiple of 3`);
      const tri = new Uint32Array(t.length);
      for (let i = 0; i < t.length; i++) {
        const v = t[i];
        if (!(Number.isInteger(v) && v >= first && v < first + count)) throw new RangeError(`setMeshContact: triangle index ${v} is not within mesh (${first}, ${count})`);
        tri[i] = this.particleBase + v;
      }
      for (let i = 0; i < this.selfRanges.length; i += 2) {
        if (this.particleBase + first < this.selfRanges[i + 1] && this.selfRanges[i] < this.particleBase + first + count) throw new Error('setMeshContact: a mesh particle is in a self-collision range (spheres and mesh contact on the same particles)');
      }
      slots.push({ first: this.particleBase + first, count, thickness: Math.fround(thickness), triangles: tri });
      vertices += count;
      triangles += t.length / 3;
    }
    if (triangles > MESH_INDEX_MASK + 1) throw new RangeError(`setMeshContact: ${triangles} triangles, over 2^25`);
    const edges = edgeMode === 'off' ? 0 : meshEdges(slots).length;
    if (edges > MESH_INDEX_MASK + 1) throw new RangeError(`setMeshContact: ${edges} edges, over 2^25`);
    // Compile once (every text first: a rewrite that misses throws before anything changes)
    if (!this.meshCode) {
      this.enableBending();
      this.meshCode = true;
      try {
        const topology = this.topologyCode(true, this.aero, this.tet);
        const solve = this.builtInSolveCode(this.hinge, this.swingTwist, this.strainLimit, true);
        this.solve.recompile(solve, this.hinge, this.nativeSensors, this.swingTwist, this.strainLimit, true, this.aero, this.damping, this.precision, this.tet, this.tetDamping, true);
        this.topology.recompile(topology);
      } catch (error) {
        this.meshCode = false;
        throw error;
      }
    }
    const capacity = Math.max(1, perVertex * vertices + perEdge * edges);
    const stage = new MeshContactStage3D(this.device, this.storage, slots, capacity, margin, edgeMode, pad, this.frictionCombine, this.units);
    const old = this.meshContact;
    this.meshContact = stage;
    this.meshMargin = margin;
    this.collision.mesh = stage;
    old?.destroy();
    // A manifold and a contact a candidate, past what the narrowphase holds; the pairs buffer holds the candidates
    this.storage.manifoldArity = 4;
    this.storage.meshCandidates = capacity;
    const manifolds = this.manifoldCapacity + capacity;
    this.allocateContacts(this.contactCapacity + capacity, Math.max(this.pairCapacity, manifolds), manifolds);
    if (this.manifoldCapacity < manifolds) throw new RangeError(`setMeshContact: ${manifolds} manifolds do not fit a binding of ${this.device.limits.maxStorageBufferBindingSize} bytes`);
  }

  /** The mesh contact passes' cumulative counts since setMeshContact (a readback), or null without mesh contact. */
  async readMeshContactCounters(): Promise<MeshContactCounters | null> {
    return this.meshContact ? this.meshContact.readCounters() : null;
  }

  /** Whether the solve, particle and topology modules hold mesh contact (setMeshContact). */
  get meshContactCode(): boolean {
    return this.meshCode;
  }

  /** Whether the broadphase pairs self-colliding particles (setSelfCollisionRanges with a range, once). */
  get selfCollisionCode(): boolean {
    return this.collision.selfCollision;
  }

  /**
   * @internal World (STE-3653 D3-7, docs/CLOTH_DESIGN.md §4.3 C1): the particle slots, as runs
   * `{ first, count }` of the particle region, whose particles collide with each other as spheres of
   * their radii (and with any other self-colliding particle), from the next step; the rest keep
   * colliding with rigid bodies only. Replaces the previous ranges. The first non-empty call compiles
   * the self-collision broadphase (./wgsl-self-collision.ts), once. Pairs joined by an element are
   * kept apart by the no-collide list (every record's two info endpoints; excludeParticlePairs for
   * more). Refused with fixed storage, islands or sleep, and without a particle region.
   */
  setSelfCollisionRanges(ranges: readonly { first: number; count: number }[]): void {
    if (this.destroyed) throw new Error('Solver is destroyed');
    const runs: [number, number][] = [];
    for (const [k, { first, count }] of ranges.entries()) {
      if (!(Number.isInteger(first) && Number.isInteger(count) && first >= 0 && count >= 0 && first + count <= this.particleCapacity)) {
        throw new RangeError(`setSelfCollisionRanges: range ${k} (${first}, ${count}) is not within the ${this.particleCapacity} particle slots`);
      }
      if (count > 0) runs.push([this.particleBase + first, this.particleBase + first + count]);
    }
    if (runs.length) {
      if (this.fixed) throw new Error('GpuSolver3D: fixed storage budgets no self-collision ranges: self-collision needs adaptive storage');
      if (this.islands) throw new Error('GpuSolver3D: self-collision is refused with islands (not measured with particle–particle contacts)');
      if (this.sleepStage) throw new Error('GpuSolver3D: self-collision is refused with sleep (not measured with particle–particle contacts)');
      for (const [a, b] of runs) {
        if (this.meshContact?.covers(a, b)) throw new Error('setSelfCollisionRanges: a self-collision range holds mesh contact particles (setMeshContact)');
      }
      this.collision.useSelfCollision();
    }
    // Sorted, overlapping or touching runs merged
    runs.sort((x, y) => x[0] - y[0]);
    const merged: number[] = [];
    for (const [a, b] of runs) {
      const n = merged.length;
      if (n && a <= merged[n - 1]) merged[n - 1] = Math.max(merged[n - 1], b);
      else merged.push(a, b);
    }
    if (merged.length === this.selfRanges.length && merged.every((x, i) => x === this.selfRanges[i])) return;
    this.selfRanges = merged;
    this.selfRangesDirty = true;
    this.manifoldsValid = false;
  }

  /**
   * @internal World (D3-7): particle slot pairs `a`–`b` that do not collide while joint slot `slot`
   * holds (its record live, with a stiffness), released with it: on a self-colliding cloth, the two
   * vertices opposite an interior edge, kept apart by that edge's stretch record (World.excludeWhileHeld).
   */
  excludeParticlePairs(pairs: readonly { a: number; b: number; slot: number }[]): void {
    if (this.destroyed) throw new Error('Solver is destroyed');
    for (const [k, { a, b, slot }] of pairs.entries()) {
      const ok = (i: number) => Number.isInteger(i) && i >= 0 && i < this.particleCapacity;
      if (!(ok(a) && ok(b) && a !== b && Number.isInteger(slot) && slot >= 0 && slot < this.jointCount && this.info[slot * 4] !== T_NONE)) {
        throw new Error(`excludeParticlePairs: pair ${k} is two different particle slots and a live joint slot`);
      }
    }
    for (const { a, b, slot } of pairs) this.noCollide(this.particleBase + a, this.particleBase + b, slot);
  }

  /**
   * @internal World (STE-3653 D3-4): quadratic bending elements (T_BEND, ./layout.ts; ../ref/bending.ts
   * QuadraticBending) with fresh state, in one upload: each on four particle slots `x` (the shared
   * edge x[0]–x[1], then the vertices opposite it), with the rest shape's cotangent weights `K`
   * (QuadraticBending.weights), `c` = 3 / (A0 + A1) and `stiffness` k (N·m; 0: off). The first one
   * compiles the bending variants (enableBending). Checked before any slot is taken. Returns their slots.
   */
  appendBends(specs: { x: ArrayLike<number>; K: ArrayLike<number>; c: number; stiffness: number; damping?: number }[]): number[] {
    if (this.destroyed) throw new Error('Solver is destroyed');
    let damped = false;
    for (const [k, { x, K, c, stiffness, damping }] of specs.entries()) {
      const ends = Array.from(x ?? []);
      if (ends.length !== 4 || new Set(ends).size !== 4 || !ends.every((i) => this.particleCapacity > 0 && i >= this.particleBase && this.isBlock(i) && i < 2 ** 24)) {
        throw new Error(`appendBends: spec ${k}: x is four different particle slots`);
      }
      const weights = Array.from(K ?? []);
      if (weights.length !== 4 || !weights.every((w) => Number.isFinite(Math.fround(w)))) throw new Error(`appendBends: spec ${k}: K is four finite weights`);
      if (!(c > 0 && Number.isFinite(Math.fround(c)))) throw new Error(`appendBends: spec ${k}: c is finite and above 0 (1/m²), not ${c}`);
      if (!(stiffness >= 0 && Number.isFinite(Math.fround(stiffness)))) throw new RangeError(`appendBends: spec ${k}: stiffness is finite and at least 0 (N·m), not ${stiffness}`);
      if (damping !== undefined) {
        checkRayleighDamping(damping, `appendBends: spec ${k}`);
        if (damping > 0) damped = true;
      }
    }
    if (specs.length) this.enableBending();
    if (damped) this.enableDamping();
    // Colour cap for the elements' graph, as the constructor sizes it (max degree + 1 + spares):
    // the cap otherwise grows only once a counters readback resolves, and a host that steps
    // without yielding meanwhile solved a sheet needing 10 colours under 8, its clashing hard
    // edges side by side, until it was non-finite (docs/FINDINGS.md, 2026-12-04). Only raises.
    // Jones-Plassmann rounds as adapt's most (32), as after a clash: 16 left 29 of a 21 × 21
    // sheet's particles uncoloured on its first step, and they kept the cap's last colour (16
    // in use, not 10). adapt lowers both after quiet readbacks.
    if (specs.length && !this.fixedColors) {
      this.colorRounds = Math.max(this.colorRounds, 32);
      const neighbours = new Map<number, Set<number>>();
      for (const { x } of specs) {
        for (let a = 0; a < 4; a++) {
          let set = neighbours.get(x[a]);
          if (!set) neighbours.set(x[a], (set = new Set()));
          for (let b = 0; b < 4; b++) if (b !== a) set.add(x[b]);
        }
      }
      let maxDegree = 0;
      for (const set of neighbours.values()) maxDegree = Math.max(maxDegree, set.size);
      this.colorCap = Math.max(this.colorCap, Math.min(MAX_COLORS, maxDegree + 1 + COLOR_SPARE));
    }
    return this.appendConstraints(specs.length, (k, o) => {
      const { x, K, c, stiffness, damping } = specs[k];
      o[J_BEND_STIFFNESS] = stiffness;
      o.set([K[0], K[1], K[2], K[3]], J_BEND_K);
      o[J_BEND_C] = c;
      o[J_BEND_ENDS] = x[2];
      o[J_BEND_ENDS + 1] = x[3];
      if (damping) o[J_BEND_DAMPING] = damping;
      return [T_BEND, x[0], x[1]];
    });
  }

  /** @internal World: bending elements' stiffness k (N·m; 0: off) from the next step; their penalties start afresh. */
  setBendStiffness(slots: readonly number[], stiffness: number): void {
    for (const slot of slots) if (!(Number.isInteger(slot) && slot >= 0 && slot < this.jointCount && this.info[slot * 4] === T_BEND)) throw new Error(`setBendStiffness: joint slot ${slot} is not a bending element`);
    if (!(stiffness >= 0 && Number.isFinite(Math.fround(stiffness)))) throw new RangeError(`setBendStiffness: stiffness is finite and at least 0 (N·m), not ${stiffness}`);
    const penalty = new Float32Array([0, 0, 0, stiffness]);
    for (const slot of slots) this.device.queue.writeBuffer(this.storage.jointBuffer, (slot * JOINT_FLOATS + J_BEND_PENALTY) * 4, penalty);
  }

  /**
   * Ball joints with swing-twist limits between bodies (T_SWING_TWIST, ./layout.ts) with fresh
   * state, in one upload: each holds rA on a (-1: the world point rA) to rB on b, free to turn but
   * for its swing cone about the twist axis and its twist range. The first one a solver holds
   * switches its solve module to the swing-twist variant (enableSwingTwist). Every spec is checked
   * before any slot is taken. Returns their slots.
   */
  appendSwingTwists(specs: SwingTwistSpec[]): number[] {
    if (this.destroyed) throw new Error('Solver is destroyed');
    const rests = specs.map((h) => unitRotation(h.rest, 'appendSwingTwists: rest'));
    const frames = specs.map((h) => unitRotation(h.frame, 'appendSwingTwists: frame'));
    const bodies = this.bodyCount;
    for (const [k, h] of specs.entries()) {
      if (!((h.a === -1 || (Number.isInteger(h.a) && h.a >= 0 && h.a < bodies)) && Number.isInteger(h.b) && h.b >= 0 && h.b < bodies && h.a !== h.b)) {
        throw new Error(`appendSwingTwists: spec ${k}: ${h.a} and ${h.b} are not two bodies in the solver (a may be -1, the world)`);
      }
      const limit = h.fracture ?? Infinity;
      if (!(limit >= 0)) throw new Error(`appendSwingTwists: spec ${k}: fracture is a force of at least 0, not ${limit}`);
      checkTorqueThresholds(h, `appendSwingTwists: spec ${k}`);
      if (h.swing) checkSwingLimit(h.swing, `appendSwingTwists: spec ${k}`);
      checkHingeLimits(h.lower ?? -Infinity, h.upper ?? Infinity, `appendSwingTwists: spec ${k}`);
    }
    if (this.fixed && specs.length > this.freeSlots.length + this.storage.jointCapacity - this.jointCount) {
      throw new StorageCapacityError('joints', this.jointCount - this.freeSlots.length + specs.length, this.storage.jointCapacity);
    }
    if (specs.length) this.enableSwingTwist();
    return this.appendConstraints(specs.length, (k, o) => {
      const h = specs[k];
      const { a, b, rA, rB } = h;
      o[J_PEN_LIN + 3] = BIG;
      o[J_PEN_ANG + 3] = BIG;
      const sa = a >= 0 ? this.bodies[a].size : [0, 0, 0];
      const sb = this.bodies[b].size;
      o[J_LAM_ANG + 3] = (sa[0] + sb[0]) ** 2 + (sa[1] + sb[1]) ** 2 + (sa[2] + sb[2]) ** 2;
      const limit = finite(h.breakTorque !== undefined ? perArm(h.breakTorque, o[J_LAM_ANG + 3]) : h.fracture ?? Infinity);
      o[J_LAM_LIN + 3] = h.linear ? -limit : limit;
      o[J_ST_SWING_Y] = h.swing ? h.swing[0] : BIG;
      o[J_ST_SWING_Z] = h.swing ? h.swing[1] : BIG;
      o.set([rA[0], rA[1], rA[2], finite(h.lower ?? -Infinity)], J_RA);
      o.set([rB[0], rB[1], rB[2], finite(h.upper ?? Infinity)], J_RB);
      o.set(rests[k], J_REST);
      o.set(frames[k], J_ST_FRAME);
      return [T_SWING_TWIST, a, b];
    });
  }

  /**
   * Compile the swing-twist variant of the solve module (with the hinge rows too if it holds them,
   * and of the native-sensor one when sensors are on), once; appendSwingTwists does on its first. A
   * failure leaves the solver as it was. Not with a custom solve module.
   */
  enableSwingTwist(): void {
    if (this.swingTwist) return;
    if (this.destroyed) throw new Error('Solver is destroyed');
    if (this.solve.custom) throw new Error('GpuSolver3D: a custom solve module (shaders.solve) has no swing-twist rows: use the built-in solve shaders');
    this.solve.recompile(this.builtInSolveCode(this.hinge, true, this.strainLimit), this.hinge, this.nativeSensors, true);
    this.swingTwist = true;
  }

  /**
   * Sliders between bodies (T_SLIDER, ./layout.ts) with fresh state, in one upload: each keeps rB on b on the line
   * through rA on a (-1: the world point rA) along `axis` (a's frame) and b's turn against a, sliding freely but for
   * its limits and motor. The first one a solver holds switches its solve module to the slider variant (enableSliders).
   * Every spec is checked before any slot is taken. Returns their slots.
   */
  appendSliders(specs: SliderSpec[]): number[] {
    if (this.destroyed) throw new Error('Solver is destroyed');
    const rests = specs.map((h) => unitRotation(h.rest, 'appendSliders: rest'));
    const axes = specs.map((h, k) => {
      const l = h.axis?.length === 3 ? Math.hypot(h.axis[0], h.axis[1], h.axis[2]) : NaN;
      if (!(l > 0) || !Number.isFinite(l)) throw new Error(`appendSliders: spec ${k}: axis is three finite numbers, not all zero`);
      return [h.axis[0] / l, h.axis[1] / l, h.axis[2] / l];
    });
    const bodies = this.bodyCount;
    for (const [k, h] of specs.entries()) {
      const what = `appendSliders: spec ${k}`;
      if (!((h.a === -1 || (Number.isInteger(h.a) && h.a >= 0 && h.a < bodies)) && Number.isInteger(h.b) && h.b >= 0 && h.b < bodies && h.a !== h.b)) {
        throw new Error(`${what}: ${h.a} and ${h.b} are not two bodies in the solver (a may be -1, the world)`);
      }
      const limit = h.fracture ?? Infinity;
      if (!(limit >= 0)) throw new Error(`${what}: fracture is a force of at least 0, not ${limit}`);
      checkTorqueThresholds(h, what);
      checkSliderLimits(h.lower ?? -Infinity, h.upper ?? Infinity, what);
      if (h.motor) checkSliderDrive(h.motor, what);
    }
    if (this.fixed && specs.length > this.freeSlots.length + this.storage.jointCapacity - this.jointCount) {
      throw new StorageCapacityError('joints', this.jointCount - this.freeSlots.length + specs.length, this.storage.jointCapacity);
    }
    if (specs.length) this.enableSliders();
    return this.appendConstraints(specs.length, (k, o) => {
      const h = specs[k];
      const { a, b, rA, rB } = h;
      o[J_PEN_LIN + 3] = BIG;
      o[J_PEN_ANG + 3] = BIG;
      const sa = a >= 0 ? this.bodies[a].size : [0, 0, 0];
      const sb = this.bodies[b].size;
      o[J_LAM_ANG + 3] = (sa[0] + sb[0]) ** 2 + (sa[1] + sb[1]) ** 2 + (sa[2] + sb[2]) ** 2;
      const limit = finite(h.breakTorque !== undefined ? perArm(h.breakTorque, o[J_LAM_ANG + 3]) : h.fracture ?? Infinity);
      o[J_LAM_LIN + 3] = h.linear ? -limit : limit;
      o.set(sliderWords(h.motor ?? null), J_SLIDER_MOTOR_PENALTY);
      o.set([rA[0], rA[1], rA[2], finite(h.lower ?? -Infinity)], J_RA);
      o.set([rB[0], rB[1], rB[2], finite(h.upper ?? Infinity)], J_RB);
      o.set(rests[k], J_REST);
      o.set(axes[k], J_SLIDER_AXIS);
      return [T_SLIDER, a, b];
    });
  }

  /**
   * Compile the slider variant of the solve module (./wgsl-slider.ts; and of the native-sensor one when sensors are on),
   * once; appendSliders does on its first. A failure leaves the solver as it was. Not with a custom solve module.
   */
  enableSliders(): void {
    if (this.slider) return;
    if (this.destroyed) throw new Error('Solver is destroyed');
    if (this.solve.custom) throw new Error('GpuSolver3D: a custom solve module (shaders.solve) has no slider rows: use the built-in solve shaders');
    this.slider = this.solve.slider = true;
    try {
      this.solve.recompile(this.builtInSolveCode(this.hinge, this.swingTwist, this.strainLimit), this.hinge, this.nativeSensors, this.swingTwist);
    } catch (error) {
      this.slider = this.solve.slider = false;
      throw error;
    }
  }

  /** Whether the solve module holds the slider rows (enableSliders). */
  get sliderCode(): boolean {
    return this.slider;
  }

  /**
   * @internal A slider's motor from the next step (null: none). `keep`: only the target or speed and the cap change, the
   * motor keeping its multiplier and penalty (a target that moves every step); otherwise its words start afresh.
   */
  setSliderMotor(slot: number, motor: SliderDrive | null, keep = false): void {
    if (!(Number.isInteger(slot) && slot >= 0 && slot < this.jointCount && this.info[slot * 4] === T_SLIDER)) throw new Error(`setSliderMotor: joint slot ${slot} is not a slider`);
    if (motor) checkSliderDrive(motor, 'setSliderMotor');
    this.wakeJointEnds([slot]);
    const w = sliderWords(motor);
    if (keep) this.device.queue.writeBuffer(this.storage.jointBuffer, (slot * JOINT_FLOATS + J_SLIDER_MOTOR_TARGET) * 4, new Float32Array([w[1], w[2]]));
    else this.device.queue.writeBuffer(this.storage.jointBuffer, (slot * JOINT_FLOATS + J_SLIDER_MOTOR_PENALTY) * 4, new Float32Array(w));
  }

  /** Whether the solve module holds the swing-twist limit rows (enableSwingTwist). */
  get swingTwistCode(): boolean {
    return this.swingTwist;
  }

  /** The joint tuning the solve modules were made with (GpuSolverOptions.joints), or null: none. */
  get joints(): Readonly<JointTuning> | null {
    return this.jointTuning;
  }

  /** Whether the solve module holds the hinge rows (enableHinges). */
  get hingeCode(): boolean {
    return this.hinge;
  }

  /**
   * @internal A hinge's velocity motor (maxTorque 0: none) from the next step; its multiplier starts
   * afresh. `fresh`: its penalty too (after a soft position motor, whose gains it held).
   */
  setHingeMotor(slot: number, speed: number, maxTorque: number, fresh = false): void {
    if (!(Number.isInteger(slot) && slot >= 0 && slot < this.jointCount && this.info[slot * 4] === T_HINGE)) throw new Error(`setHingeMotor: joint slot ${slot} is not a hinge`);
    if (maxTorque !== 0) checkHingeMotor(speed, maxTorque, 'setHingeMotor');
    this.wakeJointEnds([slot]);
    this.device.queue.writeBuffer(this.storage.jointBuffer, (slot * JOINT_FLOATS + J_HINGE_MOTOR_LAMBDA) * 4, new Float32Array([0]));
    if (fresh) this.device.queue.writeBuffer(this.storage.jointBuffer, (slot * JOINT_FLOATS + J_HINGE_MOTOR_PENALTY) * 4, new Float32Array([0]));
    this.device.queue.writeBuffer(this.storage.jointBuffer, (slot * JOINT_FLOATS + J_HINGE_MOTOR_SPEED) * 4, new Float32Array([maxTorque === 0 ? 0 : speed, maxTorque]));
  }

  /**
   * @internal A hinge's position motor from the next step (STE-3338; enableHingeServo on the first).
   * `keep`: only the target and cap change, a hard servo keeping its multiplier and penalty (a target
   * that moves every step); otherwise its words start afresh (a soft one's gains written).
   */
  setHingeServo(slot: number, motor: HingeServo, keep = false): void {
    if (!(Number.isInteger(slot) && slot >= 0 && slot < this.jointCount && this.info[slot * 4] === T_HINGE)) throw new Error(`setHingeServo: joint slot ${slot} is not a hinge`);
    checkHingeServo(motor, 'setHingeServo');
    this.enableHingeServo();
    this.wakeJointEnds([slot]);
    const a = this.info[slot * 4 + 1], b = this.info[slot * 4 + 2];
    const sa = a >= 0 ? this.bodies[a].size : [0, 0, 0];
    const sb = this.bodies[b].size;
    const L = (sa[0] + sb[0]) ** 2 + (sa[1] + sb[1]) ** 2 + (sa[2] + sb[2]) ** 2;
    const w = servoWords(motor.targetAngle, motor.maxTorque, motor.stiffness ?? Infinity, motor.damping ?? 0, L);
    const at = (word: number) => (slot * JOINT_FLOATS + word) * 4;
    if (!keep) {
      this.device.queue.writeBuffer(this.storage.jointBuffer, at(J_HINGE_MOTOR_LAMBDA), new Float32Array([w.lambda]));
      this.device.queue.writeBuffer(this.storage.jointBuffer, at(J_HINGE_MOTOR_PENALTY), new Float32Array([w.penalty]));
    }
    this.device.queue.writeBuffer(this.storage.jointBuffer, at(J_HINGE_MOTOR_SPEED), new Float32Array([w.target, w.cap]));
  }

  /** Whether slot `i` holds a block: a rigid body (below bodyCount) or a particle (in the region, below particleCount). */
  private isBlock(i: number): boolean {
    return Number.isInteger(i) && i >= 0 && (i < this.bodyCount || (i >= this.particleBase && i < this.particleBase + this.particleCount && this.particleCapacity > 0));
  }

  /**
   * @internal World (D1-7): distance elements (T_DISTANCE, ./layout.ts) with fresh state between
   * block slots, `a` = -1 for the world point `rA`: each holds its anchors `rest` apart, hard
   * (`stiffness` Infinity: λ) or ramped to `stiffness` (N/m), anchors body-local (0 on a particle).
   * Needs the distance code (distanceElements, or one in the reference; an element on a rigid
   * body the rigid rows). `limit` (opt-in, STE-3653 D3-2; default 0: none) is a strain limit ε on
   * an element between particles or a particle and the world: the first such element compiles the
   * strain-limit variant (enableStrainLimits). `damping` (opt-in, STE-3653 D3-6; default 0: none) is
   * a Rayleigh damping β (s) on an element between particles or a particle and the world, acting
   * while its stiffness is finite: the first such element compiles the damping variant
   * (enableDamping). Checked before any slot is taken. Returns their slots.
   */
  appendDistances(specs: { a: number; b: number; rA: ArrayLike<number>; rB: ArrayLike<number>; stiffness: number; rest: number; limit?: number; damping?: number }[]): number[] {
    if (this.distance === 'none') throw new Error('appendDistances: this solver has no distance-element code (GpuSolverOptions.distanceElements)');
    let limited = false;
    let damped = false;
    for (const [k, { a, b, stiffness, rest, limit, damping }] of specs.entries()) {
      if (!((a === -1 || this.isBlock(a)) && this.isBlock(b) && a !== b)) throw new Error(`appendDistances: spec ${k}: ${a} and ${b} are not two blocks in the solver (a may be -1, the world)`);
      if (this.distance !== 'rigid' && ((a >= 0 && a < this.bodyCount) || b < this.bodyCount)) throw new Error(`appendDistances: spec ${k}: this solver has no distance rows on rigid bodies`);
      if (!(stiffness > 0) || !(rest >= 0 && Number.isFinite(Math.fround(rest)))) throw new Error(`appendDistances: spec ${k}: stiffness is above 0 (Infinity: hard) and rest a finite length of at least 0`);
      if (limit !== undefined) {
        checkStrainLimit(limit, `appendDistances: spec ${k}`);
        if (limit > 0 && ((a >= 0 && a < this.bodyCount) || b < this.bodyCount)) throw new Error(`appendDistances: spec ${k}: a strain limit needs particles or a world point at its ends, not a rigid body`);
        if (limit > 0) limited = true;
      }
      if (damping !== undefined) {
        checkRayleighDamping(damping, `appendDistances: spec ${k}`);
        if (damping > 0 && ((a >= 0 && a < this.bodyCount) || b < this.bodyCount)) throw new Error(`appendDistances: spec ${k}: damping needs particles or a world point at its ends, not a rigid body`);
        if (damping > 0) damped = true;
      }
    }
    if (limited) this.enableStrainLimits();
    if (damped) this.enableDamping();
    return this.appendConstraints(specs.length, (k, o) => {
      const { a, b, rA, rB, stiffness, rest, limit, damping } = specs[k];
      o[J_DIST_STIFFNESS] = finite(stiffness);
      o.set([rA[0], rA[1], rA[2], rest], J_RA);
      o.set([rB[0], rB[1], rB[2]], J_RB);
      if (limit) o[J_DIST_LIMIT] = limit;
      if (damping) o[J_DIST_DAMPING] = damping;
      return [T_DISTANCE, a, b];
    });
  }

  /** @internal World (D1-7): distance elements' material stiffness (0: off; Infinity: hard), their penalty and λ starting afresh, from the next step. */
  setDistanceStiffness(slots: readonly number[], stiffness: number): void {
    for (const slot of slots) if (!(Number.isInteger(slot) && slot >= 0 && slot < this.jointCount && this.info[slot * 4] === T_DISTANCE)) throw new Error(`setDistanceStiffness: joint slot ${slot} is not a distance element`);
    if (!(stiffness >= 0)) throw new RangeError(`setDistanceStiffness: stiffness is at least 0, not ${stiffness}`);
    const penalty = new Float32Array([0, 0, 0, finite(stiffness)]);
    this.wakeJointEnds(slots);
    for (const slot of slots) {
      this.device.queue.writeBuffer(this.storage.jointBuffer, (slot * JOINT_FLOATS + J_DIST_PENALTY) * 4, penalty);
      this.device.queue.writeBuffer(this.storage.jointBuffer, (slot * JOINT_FLOATS + J_DIST_LAMBDA) * 4, new Float32Array(1));
    }
  }

  /**
   * @internal World (D1-7): ball joints (T_JOINT, no angle lock) holding particle slot `b` (anchor
   * 0: a particle never turns) to `rA` on rigid body `a`, or to the world point `rA` (a = -1, an
   * anchor linkTarget can drive), hard (`stiffness` Infinity) or ramped to `stiffness`. Returns their slots.
   */
  appendParticleJoints(specs: { a: number; b: number; rA: ArrayLike<number>; stiffness: number }[]): number[] {
    for (const [k, { a, b, stiffness }] of specs.entries()) {
      const particle = this.particleCapacity > 0 && b >= this.particleBase && this.isBlock(b);
      if (!(particle && (a === -1 || (Number.isInteger(a) && a >= 0 && a < this.bodyCount)))) throw new Error(`appendParticleJoints: spec ${k}: ${b} is not a particle slot, or ${a} neither a rigid body nor -1 (the world)`);
      if (!(stiffness > 0)) throw new Error(`appendParticleJoints: spec ${k}: stiffness is above 0 (Infinity: hard)`);
    }
    return this.appendConstraints(specs.length, (k, o) => {
      const { a, b, rA, stiffness } = specs[k];
      freshJoint(o);
      o[J_PEN_LIN + 3] = finite(stiffness);
      o.set([rA[0], rA[1], rA[2]], J_RA);
      // Torque arm as in the reference Joint constructor (unused without an angle lock)
      const sa = a >= 0 ? this.bodies[a].size : [0, 0, 0];
      const sb = this.particleInfo[b - this.particleBase].size;
      o[J_LAM_ANG + 3] = (sa[0] + sb[0]) ** 2 + (sa[1] + sb[1]) ** 2 + (sa[2] + sb[2]) ** 2;
      return [T_JOINT, a, b];
    });
  }

  /** Fixed storage: throws, before any slot is taken, unless each a is -1 (the world) or a body and each b a body. */
  private checkEndpoints(what: string, ends: readonly { a: number; b: number }[]): void {
    const body = (i: number) => Number.isInteger(i) && i >= 0 && i < this.bodyCount;
    for (const { a, b } of ends) {
      if (!(a === -1 || body(a)) || !body(b)) throw new Error(`${what}: bodies ${a} and ${b} are not both bodies in the solver (a may be -1, the world)`);
    }
  }

  /**
   * `n` constraints into slots (released ones first, lowest first, the rest appended), each
   * record filled by `fill` (it returns the type and the two bodies), uploaded in a write per
   * run of slots.
   */
  private appendConstraints(n: number, fill: (k: number, record: Float32Array, slots: readonly number[]) => [number, number, number], metadata = 0): number[] {
    // Fixed storage: refused before a slot is taken, a count changes or anything is written
    if (this.fixed && n > this.freeSlots.length + this.storage.jointCapacity - this.jointCount) {
      throw new StorageCapacityError('joints', this.jointCount - this.freeSlots.length + n, this.storage.jointCapacity);
    }
    const slots: number[] = [];
    if (this.freeSlots.length) {
      this.freeSlots.sort((x, y) => y - x);
      while (slots.length < n && this.freeSlots.length) slots.push(this.freeSlots.pop()!);
    }
    const fresh = n - slots.length;
    let capacity = this.storage.jointCapacity;
    while (this.jointCount + fresh > capacity) capacity *= 2;
    if (capacity > this.storage.jointCapacity) this.allocateJoints(capacity);
    for (let k = 0; k < fresh; k++) slots.push(this.jointCount++);
    this.directEpoch++;
    const o = new Float32Array(n * JOINT_FLOATS);
    for (let k = 0; k < n; k++) {
      const [type, a, b] = fill(k, o.subarray(k * JOINT_FLOATS, (k + 1) * JOINT_FLOATS), slots);
      this.info.set([type, a, b, metadata], slots[k] * 4);
      this.noteEnds(slots[k], type, o.subarray(k * JOINT_FLOATS, (k + 1) * JOINT_FLOATS));
      this.noCollide(a, b, slots[k]);
    }
    for (let k = 0; k < n; ) {
      let e = k + 1;
      while (e < n && slots[e] === slots[e - 1] + 1) e++;
      this.device.queue.writeBuffer(this.storage.jointBuffer, slots[k] * JOINT_FLOATS * 4, o, k * JOINT_FLOATS, (e - k) * JOINT_FLOATS);
      this.device.queue.writeBuffer(this.storage.infoBuffer, slots[k] * 16, this.info, slots[k] * 4, (e - k) * 4);
      k = e;
    }
    this.wakeJointEnds(slots);
    return slots;
  }

  /**
   * Take joints out of the solver: their slots switched off (as disableConstraint), their
   * bodies colliding again, the slots reused by later appendJoints. Slots already released
   * are ignored.
   */
  releaseJoints(slots: ArrayLike<number>): void {
    this.manifoldsValid = false;
    this.directEpoch++;
    const order = [...new Set(Array.from(slots))].filter((slot) => slot < this.jointCount && this.info[slot * 4] !== T_NONE).sort((x, y) => x - y);
    if (!order.length) return;
    // Removing a joint wakes both endpoints' islands (before their info goes)
    this.wakeJointEnds(order);
    for (const slot of order) {
      this.worldAnchorRows.delete(slot);
      this.releaseTargetNoSleep(slot);
      // A target link would write into the slot's next joint
      this.targets?.unlink({ joint: slot });
      this.info.set([T_NONE, -1, -1, 0], slot * 4);
      this.freeSlots.push(slot);
    }
    // Their entries go, flushed or not: a slot reused before the next step keeps only its new pair's
    this.noCollideTable.release(order);
    // Whole records zeroed, a write per run of slots (a write per joint made a freeze of a few
    // thousand a 40 ms frame)
    let zeros = new Float32Array(0);
    for (let k = 0; k < order.length; ) {
      let e = k + 1;
      while (e < order.length && order[e] === order[e - 1] + 1) e++;
      if (zeros.length < (e - k) * JOINT_FLOATS) zeros = new Float32Array((e - k) * JOINT_FLOATS);
      this.device.queue.writeBuffer(this.storage.jointBuffer, order[k] * JOINT_FLOATS * 4, zeros, 0, (e - k) * JOINT_FLOATS);
      this.device.queue.writeBuffer(this.storage.infoBuffer, order[k] * 16, this.info, order[k] * 4, (e - k) * 4);
      k = e;
    }
  }

  /**
   * Replace bodies `indices[k]` with `bodies[k]`, their state starting afresh: a fixed body let
   * loose, or one taken out of play. Runs of consecutive indices go up in one write each.
   * Fixed storage: throws StorageCapacityError, changing nothing, if their hulls do not fit.
   */
  rewriteBodies(indices: ArrayLike<number>, bodies: Rigid[]): void {
    this.assertRigid(bodies, 'rewriteBodies');
    // Fixed storage: the whole batch's hulls fit, or it throws StorageCapacityError and nothing changes
    this.preflightHulls(indices.length, (k) => indices[k], (k) => bodies[k]);
    for (let k = 0; k < indices.length; ) {
      let e = k + 1;
      while (e < indices.length && indices[e] === indices[e - 1] + 1) e++;
      this.writeBodies(indices[k], bodies.slice(k, e));
      this.device.queue.writeBuffer(this.storage.colorBuffer, indices[k] * 4, new Uint32Array(e - k).fill(NO_COLOR));
      k = e;
    }
  }

  /**
   * Collision groups: body `indices[k]` belongs to the groups set in `groups[k]` (a bitmask) and
   * collides with the bodies of `collidesWith[k]`. A pair collides when each is in a group the
   * other collides with. By default every body is in every group and collides with all.
   */
  setFilters(indices: ArrayLike<number>, groups: ArrayLike<number>, collidesWith: ArrayLike<number>): void {
    this.manifoldsValid = false;
    for (let k = 0; k < indices.length; k++) this.sleepRequest(indices[k], this.wakeBits(indices[k]));
    for (let k = 0; k < indices.length; ) {
      let e = k + 1;
      while (e < indices.length && indices[e] === indices[e - 1] + 1) e++;
      const f = new Uint32Array(2 * (e - k));
      for (let i = k; i < e; i++) f.set([groups[i] >>> 0, collidesWith[i] >>> 0], 2 * (i - k));
      this.device.queue.writeBuffer(this.storage.filterBuffer, indices[k] * 8, f);
      k = e;
    }
  }

  /**
   * @internal Per-body gravity scale (aux.x) and, optionally, damping rates (aux.y linear, aux.z
   * angular, 1/s): body `indices[k]` falls with `gravity * scales[k]` and, if dynamic, its velocities
   * decay by exp(-rate dt) per step, from the next step. With both rate arrays, every write is the
   * whole record (scale, linear, angular, 0), so all three lanes are set together. Without them
   * (older callers) a single slot's write sets the scale lane only and a run's whole records hold
   * rates 0, as before. Runs of consecutive slots go in one write; manifold reuse is kept. All
   * inputs are checked before any write (finite as f32; rates at least 0); the caller validates
   * the API bounds (World: scale within [-1000, 1000], rates within [0, 1000], finite products with
   * gravity and dt). Refused under custom shaders, whose solve module may ignore the record.
   */
  setBodyAux(indices: ArrayLike<number>, scales: ArrayLike<number>, linear?: ArrayLike<number>, angular?: ArrayLike<number>): void {
    if (this.customShaders || !this.solve.integrated) throw new Error('GpuSolver3D.setBodyAux: per-body gravity scale requires the built-in solve shaders');
    if (indices.length !== scales.length) throw new Error('GpuSolver3D.setBodyAux: one scale per index');
    if ((linear === undefined) !== (angular === undefined)) throw new Error('GpuSolver3D.setBodyAux: pass both damping rate arrays or neither');
    const rates = linear !== undefined && angular !== undefined;
    if (rates && (linear.length !== indices.length || angular.length !== indices.length)) throw new Error('GpuSolver3D.setBodyAux: one damping pair per index');
    const rate = (r: number) => typeof r === 'number' && Number.isFinite(Math.fround(r)) && r >= 0;
    for (let k = 0; k < indices.length; k++) {
      const i = indices[k];
      if (!Number.isInteger(i) || i < 0 || i >= this.bodyCapacity) throw new Error(`GpuSolver3D.setBodyAux: slot ${i} is outside the body capacity`);
      if (!Number.isFinite(Math.fround(scales[k]))) throw new Error('GpuSolver3D.setBodyAux: scales must be finite (as f32)');
      if (rates && !(rate(linear[k]) && rate(angular[k]))) throw new Error('GpuSolver3D.setBodyAux: damping rates must be finite (as f32) and at least 0');
    }
    const stride = BODY_AUX_FLOATS * 4;
    for (let k = 0; k < indices.length; k++) this.sleepRequest(indices[k], this.wakeBits(indices[k]));
    for (let k = 0; k < indices.length; ) {
      let e = k + 1;
      while (e < indices.length && indices[e] === indices[e - 1] + 1) e++;
      if (e - k === 1 && !rates) {
        this.device.queue.writeBuffer(this.storage.auxBuffer, indices[k] * stride + A_GRAVITY_SCALE * 4, new Float32Array([scales[k]]));
      } else {
        // Whole records for a run: default rates when not given; retain the private sensor flag.
        const f = new Float32Array((e - k) * BODY_AUX_FLOATS);
        for (let i = k; i < e; i++) {
          const at = (i - k) * BODY_AUX_FLOATS;
          f.set(BODY_AUX_DEFAULT, at);
          if (this.sensorProof || this.nativeSensors) f[at + 3] = this.sensorFlags[indices[i]];
          f[at + A_GRAVITY_SCALE] = scales[i];
          if (rates) { f[at + A_LINEAR_DAMPING] = linear[i]; f[at + A_ANGULAR_DAMPING] = angular[i]; }
        }
        this.device.queue.writeBuffer(this.storage.auxBuffer, indices[k] * stride, f);
      }
      k = e;
    }
  }

  /**
   * Whether the capsule variants are selected (sticky from the first capsule, STE-3340): the contacts
   * module is the capsule one, and raycasts on this solver's buffers need the capsule raycast
   * variant (raycast.ts makeRaycastWGSL), which a solver without capsules never needs.
   */
  get hasCapsules(): boolean {
    return this.collision.capsules;
  }

  /**
   * @internal Select the capsule module before a capsule is added. Refused over a caller's
   * contacts module or a collision backend. Adding a capsule does this anyway.
   */
  prepareCapsules(): void {
    this.useCapsules();
  }

  /** @internal World has flushed its shapes. Finish any deferred pipelines before applying
   * this step's forces or moving targets, so a failed first compilation can be retried. */
  prepareInitialContacts(): void {
    if (!this.collision.contactsPending || this.collisionBackend) return;
    this.speculativeDistance();
    this.ccdThreshold();
    this.collision.prepareContacts();
  }

  /**
   * This step's particle contact distance (GpuParams3D.particleContactDistance), checked; the first time
   * it is above 0 in a particle solver, the speculative variants are compiled (before anything changes).
   */
  private speculativeDistance(): number {
    const s = this.params.particleContactDistance ?? 0;
    if (!(typeof s === 'number' && s >= 0 && Number.isFinite(Math.fround(s)))) throw new RangeError(`particleContactDistance is a finite distance of at least 0 (m), not ${s}`);
    if (s === 0 || this.particleCapacity === 0) return 0;
    // c0 = (gap + margin) / (1 − α) for an open contact (wgsl-collision.ts speculativeParticle)
    if (!(this.params.alpha <= 0.999)) throw new RangeError(`particleContactDistance needs alpha at most 0.999 (the gap is stored over 1 - alpha), not ${this.params.alpha}`);
    this.collision.useSpeculativeParticles();
    return s;
  }

  /**
   * This step's CCD threshold (GpuParams3D.ccdMinSpeed), checked; the first time it is above 0, the CCD
   * variants are compiled (before anything changes).
   */
  private ccdThreshold(): number {
    const v = this.params.ccdMinSpeed ?? 0;
    if (!(typeof v === 'number' && v >= 0 && Number.isFinite(Math.fround(v)))) throw new RangeError(`ccdMinSpeed is a finite speed of at least 0 (m/s), not ${v}`);
    if (v === 0) return 0;
    if (this.collisionBackend) throw new Error('ccdMinSpeed: CCD is for the built-in collision shaders, not a collision backend (SDF)');
    // An impact's key bit (CCD_IMPACT_BIT) is a mesh contact's (MESH_BIT): the solve would take a one-point impact for a mesh row
    if (this.meshContact) throw new Error('ccdMinSpeed: CCD is refused with mesh contact (setMeshContact): an impact and a mesh contact share key bit 30');
    // c0 = (gap + margin) / (1 − α) for an open contact (wgsl-ccd.ts)
    if (!(this.params.alpha <= 0.999)) throw new RangeError(`ccdMinSpeed needs alpha at most 0.999 (the gap is stored over 1 - alpha), not ${this.params.alpha}`);
    this.collision.useCcd();
    if (this.collision.impactPatches) this.solve.useImpactPatches();
    if (!this.ccdTurn) {
      this.ccdTurn = new CcdTurnStage3D(this.device, this.storage, this.hulls, this.ccdTurnCompounds, this.units, this.ccdRotation, this.rigidMarginFraction, this.sensorProof || this.nativeSensors);
      this.ccdTurn.bind();
    }
    return v;
  }

  /** Whether the broadphase and contacts modules are the CCD variants (from the first step with ccdMinSpeed above 0). */
  get hasCcd(): boolean {
    return this.collision.ccd;
  }

  /** Whether the broadphase and contacts modules are the speculative particle variants (from the first step with a particle contact distance on). */
  get hasSpeculativeParticles(): boolean {
    return this.collision.speculative;
  }

  /**
   * Whether the geometry path is compiled (sticky from the first geometry body, a static mesh; STE-3343
   * WC-4): the routing broadphase, geometryContacts and emitStaged run each detecting step, and raycasts
   * on this solver's buffers need the geometry raycast variant (raycast.ts makeRaycastWGSL).
   */
  get hasGeometry(): boolean {
    return this.collision.geometry;
  }

  /**
   * @internal Compile the geometry path now (once), before a geometry body is added, so its upload cannot
   * fail on it. Refused with a collision backend, a caller's contacts module, fixed storage or native
   * sensors; adding a geometry body does this anyway.
   */
  prepareGeometry(): void {
    // A mesh: dynamic boxes and hulls collide with it (WC-6), compiled with or before the path (a heightfield: prepareHeightfields)
    this.collision.useGeometryMeshes();
    this.useGeometry();
  }

  /**
   * Whether geometryContacts and raycasts on this solver walk heightfield records too (sticky from the first
   * heightfield, STE-3343 WC-8): raycasts then need makeRaycastWGSL's heightfield variant.
   */
  get hasHeightfields(): boolean {
    return this.collision.heightfields;
  }

  /** @internal prepareGeometry for a heightfield: the geometry path with geometryContacts' heightfield variant (once). */
  prepareHeightfields(): void {
    this.useGeometry(true);
  }

  private useGeometry(heightfields = false, compounds = false): void {
    if (this.collision.geometry) {
      if (heightfields) this.collision.useGeometry(true);
      return;
    }
    if (this.collisionBackend) throw new Error('GpuSolver3D: static meshes collide only through the built-in geometry path, not with a collision backend installed');
    if (this.fixed) throw new Error('GpuSolver3D: static meshes need adaptive storage (fixed storage plans no staging buffer for their contacts)');
    if (this.nativeSensors || this.sensorProof) throw new Error('GpuSolver3D: static meshes are not supported with sensors (their contacts are not prepared for sensors)');
    this.collision.useGeometry(heightfields, compounds);
    this.storage.allocateStaging(INITIAL_STAGING);
    if (this.storage.contactBuffers) this.collision.bind();
  }

  /**
   * A dynamic box (or sail) or native hull collides with static meshes through geometryContacts' WC-6 variants
   * (STE-3343), and with heightfields (WC-8): recorded here, compiled once the solver also has a mesh or a
   * heightfield (CollisionStage3D.useGeometryShapes).
   * Fixed boxes (floors, walls) never need them.
   */
  private noteMeshShape(info: BodyInfo): BodyInfo {
    if (info.dynamic && !info.sphere && !info.capsule && !info.geometry) this.collision.useGeometryShapes(!info.hull, !!info.hull);
    return info;
  }

  /**
   * Grow the staging buffer to STAGING_PER_BODY a body slot and particle in use, before encoding a step (STE-3699),
   * and manifold storage with it: staged manifolds are emitted there, beside the body pairs' (the constructor's
   * floor). Below INITIAL_STAGING / STAGING_PER_BODY bodies nothing changes. `capacity.staging` raises the floor
   * (STE-3702: a run whose staging never overflows holds no step, so it is deterministic).
   */
  private fitStaging(): void {
    const floor = Math.max(Math.ceil(STAGING_PER_BODY * (this.bodyCount + this.particleCount)), this.leastStaging);
    if (floor <= this.storage.stagingCapacity) return;
    this.storage.allocateStaging(Math.max(floor, 1.25 * this.storage.stagingCapacity));
    if (!this.storage.contactBuffers) return;
    const manifolds = Math.max(4096, this.bodyCapacity) + floor;
    if (manifolds > this.manifoldCapacity) this.allocateContacts(this.contactCapacity, this.pairCapacity, Math.max(manifolds, 1.25 * this.manifoldCapacity));
    else this.collision.bind();
  }

  /**
   * Whether geometryContacts, emitStaged and raycasts on this solver have their compound variants (sticky from the first
   * compound, STE-3343 WC-10; ./wgsl-compound.ts).
   */
  get hasCompounds(): boolean {
    return this.collision.compounds;
  }

  /**
   * @internal prepareGeometry for a compound (World.addCompound): the geometry path and its compound variants, compiled
   * before a slot is taken; with `hulls` (the compound has a hull part), the variant that collides them as hulls; with
   * `capsules` (it has a capsule part), capsules against hulls where both are in it. The child count
   * selects the parallel kernel before compilation.
   */
  prepareCompounds(hulls = false, capsules = false, children = 0, rolling = false): void {
    this.collision.useCompoundParts(hulls, capsules, children, rolling);
    this.useCompounds();
  }

  /** Whether geometryContacts' compound variant collides hull parts as hulls (sticky from the first compound with one). */
  get hasCompoundHulls(): boolean {
    return this.collision.compoundHulls;
  }

  /** The geometry path (refused as for meshes: a collision backend, fixed storage, sensors) with its compound variants, once. */
  private useCompounds(): void {
    if (this.collision.compounds) return;
    if (this.collision.geometry) this.collision.useCompounds();
    else this.useGeometry(false, true);
  }

  private useCapsules(): void {
    if (this.collisionBackend) throw new Error('GpuSolver3D: capsules collide only through the built-in narrowphase, not with a collision backend installed');
    this.collision.useCapsuleNarrowphase();
  }

  private nativeShape(body: Rigid): BodyInfo['nativeShape'] {
    if (isSail(body) || geometryOf(body) !== undefined) return 'unsupported';
    if (hullOf(body)) return this.hulls ? 'hull' : 'unsupported';
    if (isCapsule(body)) return 'capsule';
    return isSphere(body) ? 'sphere' : 'box';
  }

  private assertNativeShape(shape: BodyInfo['nativeShape']): void {
    if (shape === 'unsupported') throw new Error('Native sensors require standard boxes, spheres or native hulls');
  }

  /** @internal Lazy built-in standard setup. Synchronous exceptions leave the solver unchanged.
   * Device validation errors remain the device owner's responsibility. */
  ensureNativeSensors(): void {
    if (this.destroyed) throw new Error('Solver is destroyed');
    if (this.sensorProof || this.customShaders || this.collisionBackend) throw new Error('Native sensors require built-in standard shaders, outside sensorProof');
    if (this.nativeSensors) return;
    if (this.meshContact) throw new Error('GpuSolver3D: native sensors are refused with mesh contact (setMeshContact)');
    for (const body of this.bodies) this.assertNativeShape(body.nativeShape);
    const native = this.collision.makeNativeSensorPipelines();
    const solvePipes = this.solve.makeNativeSensorPipelines();
    const flags = new Uint8Array(this.bodyCapacity);
    this.collision.useNativeSensorPipelines(native);
    this.solve.useNativeSensorPipelines(solvePipes);
    this.sensorFlags = flags;
    this.nativeSensors = true;
    // The CCD turn guard must skip these contacts too. Rebuild it lazily
    // if a sensor was added after the first CCD step.
    this.ccdTurn = null;
    this.manifoldsValid = false;
  }

  private writeNativeFlag(index: number, flag: boolean): void {
    const value = Number(flag);
    if (this.sensorFlags[index] === value) return;
    this.sensorFlags[index] = value;
    this.device.queue.writeBuffer(this.storage.auxBuffer, index * BODY_AUX_FLOATS * 4 + 12, new Float32Array([value]));
    this.device.queue.writeBuffer(this.bodyBuffer, (index * BODY_FLOATS + B_INITIAL_POS + 3) * 4, new Float32Array([BODY_DIRTY | this.lifecycle[index]]));
    this.manifoldsValid = false;
  }

  /** @internal Atomic copied batch; full replacements clear these slot flags. */
  setNativeSensorFlags(indices: ArrayLike<number>, flags: ArrayLike<boolean>): void {
    if (this.destroyed) throw new Error('Solver is destroyed');
    if (this.sensorProof || this.customShaders || this.collisionBackend) throw new Error('Native sensors require built-in standard shaders, outside sensorProof');
    const slots = Array.from(indices), values = Array.from(flags);
    if (slots.length !== values.length) throw new Error('One sensor boolean per index');
    for (let k = 0; k < slots.length; k++) {
      const i = slots[k];
      if (!Number.isInteger(i) || i < 0 || i >= this.bodyCount || typeof values[k] !== 'boolean') throw new Error('Invalid sensor boolean/index');
      this.assertNativeShape(this.bodies[i].nativeShape);
    }
    const batch = new Map(slots.map((i, k) => [i, values[k]]));
    if (!this.nativeSensors && ![...batch.values()].some(Boolean)) return;
    for (const i of batch.keys()) this.sleepRequest(i, this.wakeBits(i));
    this.ensureNativeSensors();
    for (const [i, flag] of batch) this.writeNativeFlag(i, flag);
  }

  /** @internal Experimental proof hook. CPU flags are copied; no public lifecycle promise. */
  setSensorFlags(indices: ArrayLike<number>, flags: ArrayLike<boolean>): void {
    if (this.destroyed) throw new Error('Solver is destroyed');
    if (!this.sensorProof || this.collisionBackend) throw new Error('setSensorFlags requires standard sensorProof mode');
    const slots = Array.from(indices);
    const values = Array.from(flags);
    if (slots.length !== values.length) throw new Error('One sensor boolean per index');
    for (let k = 0; k < slots.length; k++) {
      const i = slots[k];
      if (!Number.isInteger(i) || i < 0 || i >= this.bodyCount || typeof values[k] !== 'boolean') throw new Error('Invalid sensor boolean/index');
      if (values[k] && (this.bodies[i].dynamic || !this.bodies[i].sensorProofEligible)) throw new Error('sensorProof requires a stationary fixed box');
    }
    for (let k = 0; k < slots.length; k++) {
      const i = slots[k], value = Number(values[k]);
      if (this.sensorFlags[i] === value) continue;
      this.sensorFlags[i] = value;
      this.device.queue.writeBuffer(this.storage.auxBuffer, i * BODY_AUX_FLOATS * 4 + 12, new Float32Array([value]));
      this.device.queue.writeBuffer(this.bodyBuffer, (i * BODY_FLOATS + B_INITIAL_POS + 3) * 4, new Float32Array([BODY_DIRTY | this.lifecycle[i]]));
      this.manifoldsValid = false;
    }
  }

  /** Move the world anchor of a world joint (the mouse drag). */
  setWorldAnchor(slot: number, p: ArrayLike<number>): void {
    this.wakeJointEnds([slot]);
    this.device.queue.writeBuffer(this.storage.jointBuffer, (slot * JOINT_FLOATS + J_RA) * 4, new Float32Array([p[0], p[1], p[2]]));
  }

  // --- Kinematic targets (docs/DEFORMABLES_DESIGN.md §4) ------------------------------------------

  private targetStage(what: string): TargetStage3D {
    if (this.destroyed) throw new Error('Solver is destroyed');
    if (!this.targets) throw new Error(`${what}: this solver has no kinematic targets (GpuSolverOptions.maxTargets)`);
    return this.targets;
  }

  /**
   * This frame's poses of targets `first` on: `poses` holds position xyz and rotation quaternion
   * xyzw per target (the quaternion is normalised). The pose each held becomes its previous one,
   * which the frame's steps move from (GpuStepOptions.targetFraction). A target's first write, or
   * any with `teleport`, jumps: both poses are the new one, driven bodies are set there with no
   * velocity, and anchors are not interpolated, until the next write; the anchors' jump is then
   * existing error that the hard rows' stabilization recovers over steps (with no spike), where an
   * ordinary write's motion is closed within each step. One upload; nothing is read
   * back. A pass of your own may write buffers().targets instead (TARGET_RECORD): this keeps only
   * what it wrote itself, so mix the two only for different targets.
   */
  writeTargets(first: number, poses: ArrayLike<number>, options: { teleport?: boolean } = {}): void {
    this.targetStage('writeTargets').write(first, poses, options.teleport === true);
    this.sleepEpoch++;
    // A teleported body proxy jumps with no velocity: it probes the sleeping bodies it lands on
    if (options.teleport === true && this.sleepStage) {
      const last = first + Math.floor(poses.length / 7);
      for (const [body, target] of this.targetBodies) if (target >= first && target < last) this.sleepRequest(body, R_PROBE);
    }
  }

  /**
   * @internal As writeTargets, without the upload (STE-3690): the records are uploaded by
   * uploadStagedTargets, or by the next step before it encodes anything, one write per run of
   * adjacent records staged. For a caller writing many short runs a frame (World's target groups).
   */
  stageTargets(first: number, poses: ArrayLike<number>, teleport: boolean): void {
    this.targetStage('writeTargets').write(first, poses, teleport, true);
  }

  /** @internal Upload the records stageTargets wrote since the last upload (none: nothing). */
  uploadStagedTargets(): void {
    this.targets?.uploadDeferred();
  }

  /**
   * Drive an item from a target, until unlinkTarget. `{ joint }`: a world anchor, the slot of a
   * world joint or of a world-point distance element (from the reference, appendWorldJoint or
   * appendJoints); its anchor becomes the target's pose applied to `offset.position` (the anchor in
   * the target's frame) each step, where setWorldAnchor writes. `{ body }`: a fixed rigid body,
   * given each step the velocity that takes it onto the target's pose times `offset` (its pose in
   * the target's frame) over the step, so what it touches is pushed and carried as by
   * World.moveTo; one made dynamic or disabled later is left alone. `{ particle }` (2026-12-03,
   * D2-2): a pin, particle region slot k with mass 0 (setParticleMass(k, 0) first), given each step
   * the velocity that takes it onto the target's pose applied to `offset.position` over the step
   * (a teleport sets it there with no velocity), so it lies there exactly as the step ends; one
   * given a mass later is left alone, and a slot written or released loses its link. An item has
   * one target.
   */
  linkTarget(target: number, item: TargetItem, offset?: TargetOffset): void {
    const targets = this.targetStage('linkTarget');
    this.checkLinkItem(item, 'linkTarget');
    targets.link(target, item, offset);
    if ('joint' in item) this.holdTargetNoSleep(item.joint);
    if ('body' in item && this.sleepStage) this.targetBodies.set(item.body, target);
    this.sleepEpoch++;
  }

  /**
   * Drive an item from a skin (2026-12-03, D2-3, docs/SKELETON_COUPLING_DESIGN.md §5.2), until
   * unlinkTarget: the linear blend Σ wᵢ Tᵢ(positionᵢ) of 1 to 4 targets, each interpolated
   * across the frame's steps before blending (its frame's pose when teleported). `{ joint }`: a
   * world anchor, as linkTarget's, moved to the blend; `{ particle }`: a pin (mass 0), as
   * linkTarget's, landing exactly on the blend at the end of every step, set there at rest when
   * any of its targets teleported. Weights: finite, at least 0, normalised here (a sum of 0
   * throws); influences of weight 0 are left out. A body is not skinned. An item has one link.
   */
  linkSkin(item: { joint: number } | { particle: number }, influences: ArrayLike<SkinInfluence>): void {
    const targets = this.targetStage('linkSkin');
    if (item !== null && typeof item === 'object' && 'body' in item) throw new TypeError('linkSkin: the item is { joint } or { particle } (a body follows one target: linkTarget)');
    this.checkLinkItem(item, 'linkSkin');
    targets.linkSkin(item, influences);
    if ('joint' in item) this.holdTargetNoSleep(item.joint);
    this.sleepEpoch++;
  }

  /** linkTarget's and linkSkin's checks of the item (a world anchor, a fixed body, a pinned particle). */
  private checkLinkItem(item: TargetItem, what: string): void {
    if ('joint' in item) {
      const j = item.joint;
      if (!(Number.isInteger(j) && j >= 0 && j < this.jointCount)) throw new RangeError(`${what}: no joint slot ${j}`);
      const [type, a] = [this.info[j * 4], this.info[j * 4 + 1]];
      if ((type !== T_JOINT && type !== T_DISTANCE) || a !== -1) throw new Error(`${what}: joint slot ${j} is not a world joint or world-point distance element (an anchor in the world)`);
    } else if ('body' in item) {
      const b = item.body;
      if (!(Number.isInteger(b) && b >= 0 && b < this.bodyCount)) throw new RangeError(`${what}: no rigid body slot ${b} (a particle is linked as { particle }, its region slot)`);
      if (this.bodies[b].dynamic) throw new Error(`${what}: body ${b} moves under forces; a target drives a fixed body`);
    } else if ('particle' in item) {
      const k = item.particle;
      if (!(Number.isInteger(k) && k >= 0 && k < this.particleCount && this.particleInfo[k] && this.lifecycle[this.particleBase + k] !== BODY_DISABLED)) throw new RangeError(`${what}: no particle in region slot ${k}`);
      if (this.particleInfo[k].mass > 0) throw new Error(`${what}: particle ${k} has mass; a target drives a pinned particle (setParticleMass(${k}, 0) first)`);
    } else throw new TypeError(`${what}: the item is { joint } or { body }, or { particle }`);
  }

  /**
   * Stop driving an item (linked by linkTarget or linkSkin). A body or pinned particle stops where the last step left it (its
   * velocity is zeroed; a particle given its mass back then starts from rest). Throws if it has no
   * target.
   */
  unlinkTarget(item: TargetItem): void {
    const targets = this.targetStage('unlinkTarget');
    if (!targets.unlink(item)) throw new Error(`unlinkTarget: ${itemName(item)} is not linked to a target`);
    if ('joint' in item) this.releaseTargetNoSleep(item.joint);
    if ('body' in item) this.targetBodies.delete(item.body);
    this.sleepEpoch++;
    const zero = new Float32Array(3);
    if ('body' in item) {
      this.device.queue.writeBuffer(this.bodyBuffer, (item.body * BODY_FLOATS + B_VEL) * 4, zero);
      this.device.queue.writeBuffer(this.bodyBuffer, (item.body * BODY_FLOATS + B_ANGVEL) * 4, zero);
    } else if ('particle' in item) this.device.queue.writeBuffer(this.bodyBuffer, ((this.particleBase + item.particle) * BODY_FLOATS + B_VEL) * 4, zero);
  }

  /** Stop a joint acting: zero its penalties, stiffness and lambdas (keeps fracture/torque arm). */
  disableConstraint(slot: number): void {
    this.manifoldsValid = false;
    this.directEpoch++;
    this.wakeJointEnds([slot]);
    this.device.queue.writeBuffer(this.storage.jointBuffer, (slot * JOINT_FLOATS + J_PEN_LIN) * 4, new Float32Array(8));
    this.device.queue.writeBuffer(this.storage.jointBuffer, (slot * JOINT_FLOATS + J_LAM_LIN) * 4, new Float32Array(3));
    this.device.queue.writeBuffer(this.storage.jointBuffer, (slot * JOINT_FLOATS + J_LAM_ANG) * 4, new Float32Array(3));
  }

  // --- Sleeping (GpuSolverOptions.sleep, ./sleeping.ts) ----------------------------------------

  /** Whether this solver sleeps islands (made with GpuSolverOptions.sleep). */
  get sleeping(): boolean {
    return this.sleepStage !== null;
  }

  /** The sleep thresholds this solver was made with (null without sleep). */
  get sleepParams(): Readonly<GpuSleepParams> | null {
    return this.sleepStage?.params ?? null;
  }

  /**
   * @internal The sleep state buffer and the word offsets of its per-slot state and kept-mass arrays
   * (null without sleep), for host passes that need a sleeping body's mass (the World's pushes).
   */
  get sleepStateBinding(): { buffer: GPUBuffer; state: number; mass: number } | null {
    if (!this.sleepStage) return null;
    const o = sleepArrays(this.bodyCapacity);
    return { buffer: this.sleepStage.sleepBuffer, state: o.state, mass: o.mass };
  }

  private sleepRequest(slot: number, bits: number): void {
    if (!this.sleepStage) return;
    this.sleepStage.request(slot, bits);
    this.sleepEpoch++;
  }

  /** R_FORBID for a slot the user or a target keeps awake (a reset clears the GPU's flag; this sets it again). */
  private forbidden(slot: number): number {
    return this.userNoSleep.has(slot) || this.targetNoSleep.has(slot) ? R_FORBID : 0;
  }

  /**
   * A change to body slot i that sleeping bodies may rest on (filters, aux, sensor flag): it wakes its
   * island, and a fixed body probes the sleeping bodies it touches (they rest on it, it has no island).
   */
  private wakeBits(i: number): number {
    return R_WAKE | (this.bodies[i] && !this.bodies[i].dynamic ? R_PROBE : 0);
  }

  /** Wake the islands of both endpoints of each joint slot (made, removed or changed). */
  private wakeJointEnds(slots: ArrayLike<number>): void {
    if (!this.sleepStage) return;
    for (let k = 0; k < slots.length; k++) {
      const j = slots[k];
      for (const e of [this.info[j * 4 + 1], this.info[j * 4 + 2]]) if (e >= 0) this.sleepRequest(e, R_WAKE);
    }
  }

  /** A target moves an anchor of joint slot j: its body never sleeps while linked. */
  private holdTargetNoSleep(j: number): void {
    if (!this.sleepStage) return;
    const b = this.info[j * 4 + 2];
    if (b < 0) return;
    this.targetJoint.set(j, b);
    this.targetNoSleep.set(b, (this.targetNoSleep.get(b) ?? 0) + 1);
    this.sleepRequest(b, R_WAKE | R_FORBID);
  }

  private releaseTargetNoSleep(j: number): void {
    const b = this.targetJoint.get(j);
    if (b === undefined) return;
    this.targetJoint.delete(j);
    const n = (this.targetNoSleep.get(b) ?? 1) - 1;
    if (n > 0) this.targetNoSleep.set(b, n);
    else {
      this.targetNoSleep.delete(b);
      if (!this.userNoSleep.has(b)) this.sleepRequest(b, R_ALLOW);
    }
  }

  /**
   * Wake the islands of block slots `slots` at the next step (an awake body's still time restarts); a
   * fixed slot wakes the sleeping bodies it touches (it has no island of its own).
   */
  wake(slots: ArrayLike<number>): void {
    if (!this.sleepStage) throw new Error('GpuSolver3D.wake: made without sleep (GpuSolverOptions.sleep)');
    for (let k = 0; k < slots.length; k++) {
      const i = slots[k];
      if (!(Number.isInteger(i) && i >= 0 && i < this.blockSlots)) throw new RangeError(`GpuSolver3D.wake: slot ${i} is not a block slot`);
    }
    for (let k = 0; k < slots.length; k++) this.sleepRequest(slots[k], this.wakeBits(slots[k]));
  }

  /** Wake every island at the next step. */
  wakeAll(): void {
    if (!this.sleepStage) throw new Error('GpuSolver3D.wakeAll: made without sleep (GpuSolverOptions.sleep)');
    this.sleepStage.wakeAll();
    this.sleepEpoch++;
  }

  /** Whether block slots `slots` may sleep (default true): false keeps their islands awake (and wakes them). */
  setAllowSleep(slots: ArrayLike<number>, allow: boolean): void {
    if (!this.sleepStage) throw new Error('GpuSolver3D.setAllowSleep: made without sleep (GpuSolverOptions.sleep)');
    if (typeof allow !== 'boolean') throw new TypeError('GpuSolver3D.setAllowSleep: allow is true or false');
    for (let k = 0; k < slots.length; k++) {
      const i = slots[k];
      if (!(Number.isInteger(i) && i >= 0 && i < this.blockSlots)) throw new RangeError(`GpuSolver3D.setAllowSleep: slot ${i} is not a block slot`);
    }
    for (let k = 0; k < slots.length; k++) {
      const i = slots[k];
      if (allow) this.userNoSleep.delete(i);
      else this.userNoSleep.add(i);
      this.sleepRequest(i, allow ? (this.targetNoSleep.has(i) ? 0 : R_ALLOW) : R_WAKE | R_FORBID);
    }
  }

  /**
   * What the last encoded step's sleep passes counted, and with `states` each block slot's state
   * word (bit S_SLEEPING: asleep). A readback, so at most as fresh as the last submitted step. A
   * read that finds every block asleep, nothing moving or woken, and nothing changed by the host
   * since that step makes the solver quiescent: later steps are not encoded (they would change
   * nothing) until the host changes anything (skippedSteps counts them).
   */
  async readSleep(options: { states?: boolean } = {}): Promise<GpuSleep3D> {
    const stage = this.sleepStage;
    if (!stage) throw new Error('GpuSolver3D.readSleep: made without sleep (GpuSolverOptions.sleep)');
    const step = this.sleepStep;
    const epoch = this.encodedEpoch;
    const slots = this.blockSlots;
    const o = sleepArrays(this.bodyCapacity);
    const words = new Uint32Array(await this.read(stage.sleepBuffer, (options.states ? o.state + slots : HEADER_WORDS) * 4));
    const cur = words[H_STORE];
    const out: GpuSleep3D = {
      step,
      awake: words[H_AWAKE],
      sleeping: words[H_SLEEPING],
      woke: words[H_WOKE],
      fellAsleep: words[H_FELL],
      parkedManifolds: words[H_PARK_M + cur],
      parkedContacts: words[H_PARK_C + cur],
      restored: words[H_RESTORED],
      dropped: words[H_DROPPED],
      parkOverflow: words[H_PARK_OVERFLOW],
      restoreOverflow: words[H_RESTORE_OVERFLOW],
      movers: words[H_MOVERS],
      retries: words[H_RETRIES],
      skipped: words[H_SKIPPED],
    };
    if (options.states) out.states = words.slice(o.state, o.state + slots);
    this.sleepingAtLastRead = out.sleeping;
    if (step > 0 && out.awake === 0 && out.movers === 0 && out.woke === 0 && epoch === this.sleepEpoch && !stage.pending) this.quietEpoch = epoch;
    // The store holds what is parked plus a whole step's manifolds and contacts (all of them can
    // fall asleep at once): grow it when it does not (as adapt grows contact storage)
    const needM = out.parkedManifolds + this.manifoldCapacity;
    const needC = out.parkedContacts + this.contactCapacity;
    if (!this.destroyed && (stage.parkedManifolds < needM || stage.parkedContacts < needC)) {
      stage.growParked(Math.max(stage.parkedManifolds, Math.ceil(1.25 * needM)), Math.max(stage.parkedContacts, Math.ceil(1.25 * needC)));
    }
    return out;
  }

  /** Whether block slot i was asleep at the last readSleep({ states: true }). */
  static asleep(states: Uint32Array, i: number): boolean {
    return (states[i] & S_SLEEPING) !== 0;
  }

  // --- Step ------------------------------------------------------------------------------------

  /** Time the next step's phases on the GPU (timestamp queries), if supported and not busy. */
  profileNextStep(callback: (profile: StepProfile) => void): void {
    if (this.storage.timing && !this.timingBusy) this.timingCallback = callback;
  }

  private writeParams(reuseManifolds = false, witnessChanged = false): void {
    const p = this.params;
    if (!Number.isFinite(Math.fround(p.contactMargin)) || p.contactMargin < 0) throw new Error('Invalid contactMargin');
    const cap = this.bodyCapacity;
    const f = this.paramF32;
    const u = this.paramU32;
    f[0] = p.dt;
    f[1] = p.gravity;
    f[2] = p.betaLin;
    f[3] = p.betaAng;
    f[4] = p.gamma;
    f[5] = p.alpha;
    u[6] = (p.matchNearest ? FLAG_MATCH_NEAREST : 0) | (p.faceBias ? FLAG_FACE_BIAS : 0) | (!this.sensorProof && !this.nativeSensors && !witnessChanged && p.reuseContacts ? FLAG_REUSE_CONTACTS : 0) | (p.startAtRest ? FLAG_START_AT_REST : 0) | (p.massPenalty ? FLAG_MASS_PENALTY : 0) | (reuseManifolds ? FLAG_REUSE_MANIFOLDS : 0) | (this.useSparseColors ? FLAG_SPARSE_COLORS : 0) | (p.deepestBoxWitness ? FLAG_DEEPEST_BOX_WITNESS : 0);
    u[7] = this.blockSlots;
    u[8] = this.jointCount;
    u[9] = this.colorCap;
    f[10] = this.cellSize;
    u[11] = this.storage.tableSize - 1;
    f[12] = this.maxSmallRadius;
    u[13] = this.largeCount;
    u[14] = this.noCollideCount;
    u[15] = this.pairCapacity;
    u[16] = this.contactCapacity;
    u[17] = this.storage.hashSize - 1;
    u[18] = cap + 1; // adjFillOffset
    u[19] = 2 * cap + 1; // adjListOffset
    u[20] = this.storage.tableSize + 1; // gridCursorOffset
    u[21] = 2 * this.storage.tableSize + 1; // gridSortedOffset
    u[22] = 2 * this.storage.tableSize + 1 + cap; // gridCellOffset
    u[23] = cap; // stateBOffset
    u[24] = this.storage.colorHistOffset;
    u[25] = 2 * cap; // colorStartOffset
    u[26] = this.storage.colorGroups;
    u[27] = 2 * cap + 65; // colorBodiesOffset
    u[28] = this.colorRounds;
    u[29] = this.manifoldCapacity;
    u[30] = this.stepCount;
    u[31] = log2(this.primalLanes[0]) | (log2(this.primalLanes[1]) << 8) | (log2(this.primalLanes[2]) << 16);
    f[32] = p.windSpeed * Math.cos(p.windAngle);
    f[33] = p.windSpeed * Math.sin(p.windAngle);
    f[34] = p.windZ;
    f[35] = p.windPressure;
    f[36] = p.windGust;
    f[37] = p.contactMargin;
    // pad0: the particle region's first slot (wgsl-topology.ts particleGroup), 0 without one
    f[38] = this.particleCapacity > 0 ? this.particleBase : 0;
    // pad1: how far through the frame this step ends, for applyTargets (wgsl-targets.ts); 0 without targets
    if (this.targetCapacity > 0) f[39] = this.targetFraction;
    f[40] = p.up[0];
    f[41] = p.up[1];
    f[42] = p.up[2];
    // up.w: the speculative particle contact distance (wgsl-collision.ts speculativeParticle); 0 when off
    f[43] = this.particleSpeculation;
    f[44] = this.fineCellSize;
    f[45] = this.fineRadius;
    f[46] = Number(this.coarseDynamic);
    // fineGrid.w: the CCD threshold (wgsl-ccd.ts ccdMover); 0 when off
    f[47] = this.ccdSpeed;
    this.device.queue.writeBuffer(this.storage.paramsBuffer, 0, this.paramData);
  }

  /** Internal backend capacity reservation; existing warm-start buffers are preserved. */
  reserveCollisionCapacity(points: number): void {
    const limit=Math.min(this.device.limits.maxBufferSize,this.device.limits.maxStorageBufferBindingSize);
    if(!Number.isSafeInteger(points)||points<1||points*CONTACT_WORDS*4>limit) throw new Error('Invalid collision capacity');
    // Fixed storage: nothing to do within it, refused (changing nothing) past it
    if (this.fixed) {
      if (points > this.contactCapacity) throw new StorageCapacityError('contacts', points, this.contactCapacity);
      if (points > this.manifoldCapacity) throw new StorageCapacityError('manifolds', points, this.manifoldCapacity);
      return;
    }
    if(points>this.contactCapacity||points>this.manifoldCapacity) {
      this.allocateContacts(Math.max(points,this.contactCapacity),Math.max(points,this.pairCapacity),Math.max(points,this.manifoldCapacity));
    }
  }

  /** Internal opt-in backend. Joints are kept; contact warm starts survive only if the new
   * backend carries them over itself (SdfCollisionBridge.grown does). */
  /** Reject before allocating/destroying a backend that cannot interpret lifecycle state. */
  assertBackendSwitchAllowed(): void {
    if (this.units) throw new Error('GpuSolver3D: collision backends (SDF) are refused with units (their tolerances are in metres)');
    if (this.sleepStage) throw new Error('GpuSolver3D: collision backends (SDF) are refused with sleep (sleeping relies on the built-in broadphase and narrowphase)');
    // Particles collide through the built-in broadphase and narrowphase only (D1-5)
    if (this.particleCapacity > 0) throw new Error('GpuSolver3D: collision backends are refused with a particle region (particles collide through the built-in narrowphase only)');
    if (this.sensorProof) throw new Error('sensorProof refuses collision backends');
    // A1 keeps the private solve pipelines for life, even with all flags clear. SDF owns bit26.
    if (this.nativeSensors) throw new Error('Native sensors refuse collision backends');
    if (this.fixed) throw new Error('Fixed storage: collision backends are not available (a fixed solver keeps the standard narrowphase; use adaptive storage for SDF collisions)');
    if (this.lifecycle.some(bits => bits !== 0) || this.lifecyclePending?.()) throw new Error('Submit an enabled standard step before switching collision backends: pending body lifecycle state');
  }

  /** @internal Numeric lifecycle metadata; never rewrites a cached CPU pose. */
  setLifecycle(index: number, bits: number): void {
    if (!Number.isInteger(index) || index < 0 || index >= this.bodyCount || !Number.isInteger(bits) || bits < 0 || bits > 6 || (bits & ~(BODY_DISABLED | BODY_COLD)) !== 0) throw new Error('Invalid body lifecycle flags/index');
    if (this.collisionBackend || this.customShaders) throw new Error('Body lifecycle requires built-in standard shaders');
    this.lifecycle[index] = bits;
    this.directEpoch++;
    // Disabled or enabled: its island wakes, its parked contacts go, and as a fixed body it probes (a removed support)
    this.sleepRequest(index, R_WAKE | R_COLD | R_PROBE);
    this.device.queue.writeBuffer(this.bodyBuffer, (index * BODY_FLOATS + B_INITIAL_POS + 3) * 4, new Float32Array([BODY_DIRTY | bits]));
    this.device.queue.writeBuffer(this.storage.colorBuffer, index * 4, new Uint32Array([NO_COLOR]));
    this.manifoldsValid = false;
  }

  setCollisionBackend(backend: GpuCollisionBackend3D | null): void {
    if (this.destroyed) throw new Error('Solver is destroyed');
    if (backend === this.collisionBackend) return;
    if (backend && this.rigidMarginFraction !== undefined) throw new Error('GpuSolver3D: rigidMarginFraction needs built-in collision');
    if (backend && this.gravityWarmStart) throw new Error('GpuSolver3D: gravityWarmStart needs built-in collision');
    if (backend && this.solve.restitution?.active) throw new Error('GpuSolver3D: restitution needs built-in collision');
    if (backend && this.bodies.some((b) => b?.capsule)) throw new Error('GpuSolver3D: capsules collide only through the built-in narrowphase; remove them before installing a collision backend');
    if (backend && this.bodies.some((b) => b?.geometry)) throw new Error('GpuSolver3D: static meshes collide only through the built-in geometry path; remove them before installing a collision backend');
    if (backend && this.meshContact) throw new Error('GpuSolver3D: mesh contact (setMeshContact) needs the built-in collision; no backend');
    // (Fixed storage refuses here, before the backend prepares or the old one goes)
    this.assertBackendSwitchAllowed();
    backend?.prepare(this);
    this.collisionBackend?.destroy();
    this.collisionBackend = backend;
    this.directEpoch++;
    // A backend's contacts are not built-in manifolds: the next built-in step must detect afresh.
    this.manifoldsValid = false;
    const encoder = this.device.createCommandEncoder();
    encoder.clearBuffer(this.storage.counterBuffer);
    this.device.queue.submit([encoder.finish()]);
  }

  step(options: GpuStepOptions = {}): void {
    if (this.destroyed) throw new Error('Solver is destroyed');
    if (this.encodingTrials) throw new Error('Cannot step during contactTrials');
    const trials = options.contactTrials;
    if (trials) {
      if (!this.fixed || this.customShaders || this.collisionBackend || this.jointCount || this.params.ccdMinSpeed ||
          this.sensorProof || this.nativeSensors || this.timingCallback || options.reuseManifolds) {
        throw new Error('contactTrials needs a fixed, discrete rigid step with built-in shaders, fresh contacts and no joints, sensors or timing');
      }
      if (!Number.isInteger(trials.count) || trials.count < 1 || trials.count > 8 ||
          typeof trials.before !== 'function' || typeof trials.after !== 'function') {
        throw new RangeError('contactTrials needs 1 to 8 trials and before/after callbacks');
      }
      const { scratch } = trials;
      const usage = GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST;
      if ((this.bodyBuffer.usage & usage) !== usage) throw new Error('contactTrials needs body copy source and destination usage');
      // A copy-only allocation cannot alias any solver storage binding.
      if (!scratch || scratch.usage !== usage || scratch.mapState !== 'unmapped' || scratch.size < this.contactTrialBytes) {
        throw new Error('contactTrials needs dedicated copy scratch for bodies and contacts');
      }
    }
    const fraction = options.targetFraction ?? 1;
    if (!(typeof fraction === 'number' && fraction >= 0 && fraction <= 1)) throw new RangeError(`step: targetFraction is from 0 to 1, not ${fraction}`);
    this.targetFraction = fraction;
    if (this.sleepStage) {
      if (this.fixedColors) throw new Error('GpuSolver3D.step: fixed colours are refused with sleep (they would colour sleeping bodies)');
      // A solver parameter changed (gravity, dt, iterations, ...): every island wakes (the thresholds are not solver parameters)
      const key = JSON.stringify(this.params);
      if (key !== this.sleepParamsKey) {
        if (this.sleepParamsKey !== '') this.wakeAll();
        this.sleepParamsKey = key;
      }
      // Quiescent since the last readSleep and nothing changed: a step would change nothing
      if (this.quietEpoch === this.sleepEpoch && this.encodedEpoch === this.sleepEpoch && !this.sleepStage.pending) {
        this.stepCount++;
        this.skippedSteps++;
        return;
      }
    }
    // (Checked, and its variants compiled, before anything of this step is written)
    // particleCcd: c0 = (gap + margin) / (1 − α) for an open contact (wgsl-particle-ccd.ts)
    if (this.particleCcd && !(this.params.alpha <= 0.999)) throw new RangeError(`particleCcd needs alpha at most 0.999 (the gap is stored over 1 - alpha), not ${this.params.alpha}`);
    // Mesh contact: c0 = (gap + margin) / (1 − α) for an open contact (wgsl-mesh-contact.ts)
    if (this.meshContact && !(this.params.alpha <= 0.999)) throw new RangeError(`mesh contact needs alpha at most 0.999 (the gap is stored over 1 - alpha), not ${this.params.alpha}`);
    // deepContacts: its normal row divides by 1 − α (wgsl-deep-contacts.ts)
    if (this.deepContacts && !(this.params.alpha <= 0.999)) throw new RangeError(`deepContacts needs alpha at most 0.999 (its normal row divides by 1 - alpha), not ${this.params.alpha}`);
    this.particleSpeculation = this.speculativeDistance();
    this.ccdSpeed = this.ccdThreshold();
    let liveWorldAnchors = false;
    for (const { b, local } of this.worldAnchorRows.values()) {
      worldAnchorFloor(this.bodies[b], this.params.dt, local, this.stiffnessUnit);
      if (this.bodies[b].dynamic && !(this.lifecycle[b] & BODY_DISABLED)) liveWorldAnchors = true;
    }
    this.collisionBackend?.prepare(this);
    const witnessChanged = this.params.deepestBoxWitness !== this.previousDeepestBoxWitness;
    if (!this.collisionBackend || witnessChanged) this.collision.prepareContacts();
    // The witness is its own narrowphase module: made on the first enable, refused over custom contacts
    if (witnessChanged) this.collision.useBoxWitness(this.params.deepestBoxWitness);
    // An SDF backend writes its own contacts each step; manifold reuse applies to the built-in narrowphase.
    const reuseManifolds = !witnessChanged && !this.sensorProof && !this.nativeSensors && !this.collisionBackend && !this.sleepStage && !this.meshContact && !!options.reuseManifolds && this.manifoldsValid && this.collision.hasReuseManifolds;
    if (this.particleSpeculation !== this.gridSpeculation) this.radiiDirty = true;
    // D2: whether any rigid slot holds a body with mass; every change to one sets radiiDirty
    if ((this.skipRigidPrimal || this.staticColors) && this.radiiDirty) {
      this.anyDynamicRigid = false;
      for (let i = 0; i < this.bodyCount && !this.anyDynamicRigid; i++) if (this.bodies[i].dynamic) this.anyDynamicRigid = true;
    }
    if (this.radiiDirty || this.noCollideTable.dirty || this.selfRangesDirty) this.uploadStatics();
    if (this.collision.geometry) this.fitStaging();
    const p = this.params;
    if (this.fixedColors) {
      const colors = this.fixedColors.map((color, index) => (this.lifecycle[index] & BODY_DISABLED) ? NO_COLOR : color);
      this.device.queue.writeBuffer(this.storage.colorBuffer, 0, colors);
      this.colorCap = Math.max(1, ...colors.map((c) => (c === NO_COLOR ? 0 : c + 1)));
    }
    // A bounded active set keeps a serial tail affordable; large scenes retain full GPU
    // parallelism. This is only a performance choice: the tail handles any bucket size.
    let active = 0;
    this.useSparseColors = false;
    if (this.fuseSparseColors && this.solve.hasSparseTail && this.colorCap > SPARSE_COLOR_START) {
      for (let i = 0; i < this.bodyCount && active <= 1024; i++) if (this.bodies[i].dynamic && !(this.lifecycle[i] & BODY_DISABLED)) active++;
      let tail = this.tailBodies;
      if (this.fixedColors) {
        tail = 0;
        for (let i = 0; i < this.bodyCount; i++) {
          if (this.bodies[i].dynamic && !(this.lifecycle[i] & BODY_DISABLED) && this.fixedColors[i] !== NO_COLOR && this.fixedColors[i] >= SPARSE_COLOR_START) tail++;
        }
      }
      this.useSparseColors = active <= 128 || (active <= 1024 && tail <= 128);
    }
    // Target records staged and not yet uploaded (stageTargets) go before the step that reads them
    this.targets?.uploadDeferred();
    const frozen = this.frozenColors();
    const blocks = frozen?.exact ? frozen.blocks : null;
    // greedyColors: the host's colouring goes in before the GPU's runs again (it may raise the cap)
    if (this.greedyColors && !frozen && this.seededEpoch !== this.directEpoch && this.staticGraph()) {
      this.seedGreedyColors();
      this.seededEpoch = this.directEpoch;
    }
    this.stepCount++;
    this.writeParams(reuseManifolds, witnessChanged);
    this.solve.writePassConstants(p.alpha, this.colorCap, blocks ? { starts: blocks.starts, colors: blocks.colors, key: blocks.key } : null);

    const cur = this.storage.parity;
    const cap = this.bodyCapacity;
    const B = this.blockSlots;
    const J = this.jointCount;
    const encoder = this.device.createCommandEncoder({ label: 'avbd3d step' });
    this.sleepStage?.encodeRequests(encoder, cur, B);
    if (!reuseManifolds) {
      encoder.clearBuffer(this.storage.gridBuffer, 0, (2 * this.storage.tableSize + 1) * 4);
      encoder.clearBuffer(this.storage.tableBuffer);
    }
    encoder.clearBuffer(this.storage.adjBuffer!, 0, (2 * cap + 1) * 4);

    const timed = this.timingCallback !== null && this.storage.timing !== null;
    let pass!: GPUComputePassEncoder;
    let phase = 0;
    const split = timed || this.splitPasses;
    const beginPhase = () => {
      if (pass && !split) return;
      pass?.end();
      pass = encoder.beginComputePass({
        label: split ? PHASES[phase] : 'avbd3d step',
        timestampWrites: timed ? { querySet: this.storage.timing!.querySet, beginningOfPassWriteIndex: 2 * phase, endOfPassWriteIndex: 2 * phase + 1 } : undefined,
      });
      phase++;
    };

    // Collision (with sleep, the wake passes first: woken islands' parked contacts become last step's)
    beginPhase();
    const sleepDirect = this.sleepDirect();
    this.sleepStage?.encodeStart(pass, cur, B, sleepDirect);
    const collide = this.collisionInput;
    collide.parity = cur;
    // Every block slot: particles collide with rigid bodies (D1-5, DEFORMABLES_DESIGN §5), and the
    // disabled slots below particleBase exit at once. A rigid-only solver: its bodyCount
    collide.bodyCount = B;
    collide.backend = this.collisionBackend;
    collide.updateRefs = !this.sensorProof && !this.nativeSensors && p.reuseContacts;
    collide.reuseManifolds = reuseManifolds;
    collide.fixedLarge = !this.collisionBackend && !reuseManifolds && (this.coarseDynamic || this.large.some(i => (i >= this.particleBase && this.particleCount > 0 ? this.particleInfo[i - this.particleBase] : this.bodies[i])?.dynamic));
    collide.prepareSensors = this.sensorProof || this.nativeSensors;
    this.collision.encode(pass, collide);
    // Overflow guard: count an overflowing step and, holding (the built-in narrowphase only: a
    // backend's frames stay as it documents them), save what the solve would change
    const hold = this.holding;
    this.guard?.encodeLatch(pass, hold, B, J);

    // Adjacency
    beginPhase();
    this.topology.encodeAdjacency(pass, cur, J, B);

    // Colouring
    beginPhase();
    // Static colours: a frozen colouring's states, buckets and dispatch arguments are in the buffers already
    if (!frozen) this.topology.encodeColoring(pass, cur, B, !!this.fixedColors, this.colorRounds, this.collision.argsColors, this.collision.argsGroup);

    // Solve
    beginPhase();
    const input = this.solveInput;
    input.parity = cur;
    input.bodyCount = B;
    input.jointCount = J;
    input.iterations = p.iterations;
    input.particleIterations = this.particleIters ?? p.iterations;
    input.colorCap = this.colorCap;
    // (A frozen colouring's exact counts cover every colour: no rigid body has mass, so the tail holds nothing)
    input.sparseTail = this.useSparseColors && !frozen?.exact;
    input.liveWorldAnchors = liveWorldAnchors;
    input.direct = this.directPrimal ? this.directWorkgroups() : null;
    this.stepDirect.frozen = frozen !== null;
    input.exact = false;
    input.blocks = null;
    if (frozen?.exact) {
      input.direct = frozen.exact;
      input.exact = true;
      input.blocks = blocks ? blocks.counts : null;
    }
    input.dualWorkgroups = this.directDual ? this.dualWorkgroups : null;
    input.rigidPrimal = !(this.skipRigidPrimal && this.particleCapacity > 0 && !this.anyDynamicRigid);
    if (!trials) this.solve.encode(pass, input);
    else {
      // A discrete rigid solve only changes bodies and the points of the current parity.
      // Keep the previous parity, hash table, counters and collision clock intact.
      const bodies = this.bodyBuffer;
      const points = this.storage.contactBuffers[cur];
      // Built-in rigid detection emits each unordered pair at most once. The
      // narrowphase packs its points consecutively, with a four-bit count
      // even for reused manifolds. Geometry can emit several per pair.
      const pairs = B * (B - 1) / 2;
      const pointBytes = this.collision.geometry || this.meshContact ? points.size
        : Math.min(points.size, pairs * 15 * CONTACT_WORDS * 4);
      const { count, scratch } = trials;
      this.encodingTrials = true;
      try {
        for (let i = 0; i < count; i++) {
          if (count > 1) {
            pass.end();
            if (i === 0) {
              encoder.copyBufferToBuffer(bodies, 0, scratch, 0, bodies.size);
              if (pointBytes) encoder.copyBufferToBuffer(points, 0, scratch, bodies.size, pointBytes);
            } else {
              encoder.copyBufferToBuffer(scratch, 0, bodies, 0, bodies.size);
              if (pointBytes) encoder.copyBufferToBuffer(scratch, bodies.size, points, 0, pointBytes);
            }
            pass = encoder.beginComputePass({ label: 'avbd3d contact trial' });
          }
          trials.before(pass, i);
          this.solve.encode(pass, input);
          trials.after(pass, i);
        }
      } catch (error) {
        // No commands in this encoder have been submitted. Keep the collision clock and parity.
        pass.end();
        this.stepCount--;
        throw error;
      } finally {
        this.encodingTrials = false;
      }
    }
    // CCD (STE-3746): corners a step's turn took through a fixed body's contact plane, pushed back out
    if (this.ccdSpeed > 0) this.ccdTurn!.encode(pass, cur, B);
    if (hold) this.guard!.encodeRestore(pass, B, J, cur);
    // Island labels from this step's constraints (opt-in diagnostic): after the solve, in its pass
    if (this.islands) {
      this.islands.encode(pass, cur, B);
      this.islandStep = this.stepCount;
      this.islandSlots = B;
    }
    // Sleep: the criterion over this step's constraints and velocities, then what falls asleep parks
    if (this.sleepStage) {
      this.sleepStage.encodeEnd(pass, cur, B, sleepDirect);
      this.sleepStep = this.stepCount;
      this.encodedEpoch = this.sleepEpoch;
    }
    pass.end();

    const stamps = 2 * PHASES.length;
    if (timed) {
      const { querySet, resolve, read } = this.storage.timing!;
      encoder.resolveQuerySet(querySet, 0, stamps, resolve, 0);
      encoder.copyBufferToBuffer(resolve, 0, read, 0, stamps * 8);
    }
    this.device.queue.submit([encoder.finish()]);
    this.storage.parity = 1 - cur;
    this.manifoldsValid = true;
    this.previousDeepestBoxWitness = p.deepestBoxWitness;

    if (timed) {
      const callback = this.timingCallback!;
      this.timingCallback = null;
      this.timingBusy = true;
      const read = this.storage.timing!.read;
      read.mapAsync(GPUMapMode.READ).then(() => {
        const t = new BigUint64Array(read.getMappedRange()).slice();
        read.unmap();
        this.timingBusy = false;
        if (this.destroyed) return this.storage.releaseTiming();
        const ms = (a: number, b: number) => Number(t[b] - t[a]) / 1e6;
        const profile = { total: ms(0, stamps - 1) } as StepProfile;
        PHASES.forEach((name, i) => (profile[name] = ms(2 * i, 2 * i + 1)));
        callback(profile);
      }, () => {
        this.timingBusy = false;
        if (this.destroyed) this.storage.releaseTiming();
      });
    }
  }

  // --- Snapshots (World.save / World.restore, STE-3347) ------------------------------------------

  /** @internal A wake or allowSleep change is queued for the next step (World.save keeps it since STE-3759). */
  get sleepRequestsPending(): boolean {
    return this.sleepStage?.pending ?? false;
  }

  /**
   * @internal Every buffer whose contents carry from one step to the next, by section name: the
   * storage buffers of SolverStorage3D and the sleep stage's state and parked store. Left out, as
   * each step (or the host) writes them whole before reading them: params and pass constants
   * (uniforms, from CPU state), the sleep stage's dispatch arguments, scan sums, the overflow
   * guard's latch, staging buffers and the body mover's and reset's command lists. Particles, and
   * their distance, bending, aero and attachment elements, are records in the bodies and joints. The
   * geometry (hull) buffer is not a section: only the host writes it (readGeometry).
   */
  snapshotBuffers(): { name: string; buffer: GPUBuffer }[] {
    const s = this.storage;
    const list: [string, GPUBuffer | null][] = [
      ['bodies', this.bodyBuffer], ['filters', s.filterBuffer], ['bodyAux', s.auxBuffer], ['grid', s.gridBuffer],
      ['counters', s.counterBuffer], ['args', s.argsBuffer], ['colors', s.colorBuffer], ['refs', s.refBuffer],
      ['statics', s.staticBuffer], ['joints', s.jointBuffer], ['jointInfo', s.infoBuffer],
      ['pairs', s.pairBuffer], ['manifoldHash', s.tableBuffer], ['adjacency', s.adjBuffer],
      ['contacts0', s.contactBuffers[0]], ['contacts1', s.contactBuffers[1]],
      ['manifolds0', s.manifoldBuffers[0]], ['manifolds1', s.manifoldBuffers[1]],
    ];
    if (this.sleepStage) list.push(['sleepState', this.sleepStage.sleepBuffer], ['parked', this.sleepStage.parkedBuffer]);
    // Kinematic targets (maxTargets): the records (this and the previous pose) and their links
    if (s.targetBuffer) list.push(['targets', s.targetBuffer], ['targetLinks', s.targetLinkBuffer]);
    return list.map(([name, buffer]) => {
      if (!buffer) throw new Error(`GpuSolver3D: no ${name} buffer to snapshot`);
      return { name, buffer };
    });
  }

  /**
   * @internal World.save: the CPU state a step reads that steps (and readbacks) change, as plain
   * data. Infinity (tailBodies before a readback) is null. The direct encoding's sizes are not kept:
   * they change only how many workgroups launch, never a result (GpuSolverOptions.directPrimal).
   */
  snapshotState(): SolverSnapshotState {
    const s = this.storage;
    return {
      bodyCount: this.bodyCount, jointCount: this.jointCount, stepCount: this.stepCount, skippedSteps: this.skippedSteps,
      colorCap: this.colorCap, colorRounds: this.colorRounds, shrinkVotes: this.shrinkVotes,
      tailBodies: Number.isFinite(this.tailBodies) ? this.tailBodies : null,
      demand: { ...this.demand }, storageAtLimit: this.storageAtLimit, manifoldsValid: this.manifoldsValid,
      previousDeepestBoxWitness: this.previousDeepestBoxWitness, parity: s.parity, freeSlots: [...this.freeSlots],
      capacities: {
        contacts: s.contactCapacity, pairs: s.pairCapacity, manifolds: s.manifoldCapacity,
        parkedManifolds: this.sleepStage?.parkedManifolds ?? 0, parkedContacts: this.sleepStage?.parkedContacts ?? 0, staging: this.storage.stagingCapacity,
      },
      sleep: this.sleepStage ? { epoch: this.sleepEpoch, encoded: this.encodedEpoch, quiet: this.quietEpoch, paramsKey: this.sleepParamsKey, step: this.sleepStep, ...this.sleepQueueState() } : null,
    };
  }

  /** The sleep stage's queue as snapshotState writes it: each field only when not empty (STE-3759). */
  private sleepQueueState(): { requests?: [number, number][]; wakeAll?: true } {
    const q = this.sleepStage!.queue;
    return { ...(q.requests.length ? { requests: q.requests } : {}), ...(q.wakeAll ? { wakeAll: true as const } : {}) };
  }

  /**
   * @internal World.restore, before anything is written (STE-3759): what is wrong with a snapshot's sleep queue for
   * this solver, or null. A slot is a block slot; bits are a non-zero subset of the request bits this build knows.
   */
  checkSleepQueue(state: SolverSnapshotState): string | null {
    const sleep = state.sleep as Record<string, unknown> | null;
    if (!sleep) return null;
    const requests = sleep.requests, wakeAll = sleep.wakeAll;
    if (wakeAll !== undefined && wakeAll !== true) return `its sleep queue's wakeAll is ${JSON.stringify(wakeAll)}, not true or absent`;
    if (requests === undefined) return null;
    if (!Array.isArray(requests) || requests.length === 0) return 'its sleep queue\'s requests are malformed (absent when empty)';
    const known = R_WAKE | R_KEEP_MASS | R_COLD | R_PROBE | R_ALLOW | R_FORBID | R_RESET;
    let last = -1;
    for (const r of requests as unknown[]) {
      if (!Array.isArray(r) || r.length !== 2 || !Number.isInteger(r[0]) || !Number.isInteger(r[1])) return `its sleep queue holds a malformed request ${JSON.stringify(r)}`;
      const [slot, bits] = r as [number, number];
      if (slot < 0 || slot >= this.blockSlots) return `its sleep queue names slot ${slot}, not one of this World's ${this.blockSlots} block slots`;
      if (slot <= last) return `its sleep queue's slots are not ascending and distinct (${slot} after ${last})`;
      if (bits <= 0 || (bits & ~known) !== 0) return `its sleep queue holds request bits ${bits} for slot ${slot} (this build knows ${known})`;
      last = slot;
    }
    return null;
  }

  /**
   * @internal World.save: every snapshotBuffers() buffer read back after the work already submitted,
   * as bytes. The counters and the sleep state come first (one submission and map): their counts
   * bound what the contact and manifold buffers and the parked store hold, and only that is read in
   * the second (`ranges`: byte offset and length in the buffer; absent, the whole buffer). A step
   * reads those buffers only below the counts (a manifold below C_MANIFOLDS / C_PREV_MANIFOLDS, a
   * contact below C_CONTACTS / C_PREV_CONTACTS, a parked record below its half's H_PARK_M /
   * H_PARK_C), both counts taken for both parities, so what is left out is never read.
   */
  async readSnapshotBuffers(): Promise<{ name: string; bytes: Uint8Array; ranges?: [number, number][] }[]> {
    const list = this.snapshotBuffers();
    const head = list.filter(({ name }) => name === 'counters' || name === 'sleepState');
    const first = await this.readRanges(head.map(({ buffer }) => ({ buffer, ranges: [[0, buffer.size] as [number, number]] })));
    const counters = new Uint32Array(first[0].buffer, first[0].byteOffset, first[0].byteLength / 4);
    const s = this.storage;
    const contacts = Math.min(Math.max(counters[C_CONTACTS], counters[C_PREV_CONTACTS]), s.contactCapacity) * CONTACT_WORDS * 4;
    const manifolds = Math.min(Math.max(counters[C_MANIFOLDS], counters[C_PREV_MANIFOLDS]), s.manifoldCapacity) * MANIFOLD_WORDS * 4;
    const ranges = new Map<string, [number, number][]>([
      ['contacts0', [[0, contacts]]], ['contacts1', [[0, contacts]]], ['manifolds0', [[0, manifolds]]], ['manifolds1', [[0, manifolds]]],
    ]);
    if (this.sleepStage) {
      const sleep = new Uint32Array(first[1].buffer, first[1].byteOffset, first[1].byteLength / 4);
      const pm = this.sleepStage.parkedManifolds, pc = this.sleepStage.parkedContacts;
      const half = (pm * MANIFOLD_WORDS + pc * CONTACT_WORDS) * 4;
      const parked: [number, number][] = [];
      for (const h of [0, 1]) {
        parked.push([h * half, Math.min(sleep[H_PARK_M + h], pm) * MANIFOLD_WORDS * 4]);
        parked.push([h * half + pm * MANIFOLD_WORDS * 4, Math.min(sleep[H_PARK_C + h], pc) * CONTACT_WORDS * 4]);
      }
      ranges.set('parked', parked);
    }
    const rest = list.filter(({ name }) => name !== 'counters' && name !== 'sleepState');
    const plan = rest.map(({ name, buffer }) => ({ name, buffer, ranges: (ranges.get(name) ?? [[0, buffer.size]]).filter(([, n]) => n > 0) }));
    const second = await this.readRanges(plan);
    const read = new Map<string, { bytes: Uint8Array; ranges?: [number, number][] }>();
    head.forEach(({ name }, i) => read.set(name, { bytes: first[i] }));
    plan.forEach(({ name, ranges: r }, i) => read.set(name, ranges.has(name) ? { bytes: second[i], ranges: r } : { bytes: second[i] }));
    return list.map(({ name }) => ({ name, ...read.get(name)! }));
  }

  /**
   * @internal World.save and World.restore: the geometry buffer's records in use (vec4s 0 to the
   * allocator's top: hulls, static meshes, heightfields, compounds). The host alone writes them, at
   * adds, so a World built the same way holds the same bytes: a snapshot keeps their hash, not them.
   */
  async readGeometry(): Promise<Uint8Array> {
    const bytes = this.geometry.top * 16;
    if (bytes === 0) return new Uint8Array(0);
    const [read] = await this.readRanges([{ buffer: this.storage.hullBuffer, ranges: [[0, bytes]] }]);
    return read;
  }

  /**
   * @internal Each buffer's ranges, copied into one map-read staging buffer per buffer (one
   * submission), as bytes (World.save also reads the contact watch's buffers through it).
   */
  async readRanges(list: { buffer: GPUBuffer; ranges: [number, number][] }[]): Promise<Uint8Array[]> {
    const sizes = list.map(({ ranges }) => ranges.reduce((t, [, n]) => t + n, 0));
    const staging = sizes.map((size) => this.device.createBuffer({ label: 'snapshot staging', size: Math.max(4, size), usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST }));
    try {
      const encoder = this.device.createCommandEncoder({ label: 'snapshot read' });
      list.forEach(({ buffer, ranges }, i) => {
        let at = 0;
        for (const [offset, n] of ranges) {
          encoder.copyBufferToBuffer(buffer, offset, staging[i], at, n);
          at += n;
        }
      });
      this.device.queue.submit([encoder.finish()]);
      await Promise.all(staging.map((b) => b.mapAsync(GPUMapMode.READ)));
      return staging.map((b, i) => new Uint8Array(b.getMappedRange().slice(0, sizes[i])));
    } finally {
      for (const b of staging) b.destroy();
    }
  }

  /**
   * @internal World.restore, first half: storage sized as the snapshot's (contact, pair and manifold
   * capacities exactly; the parked store too; the statics buffer at least the saved one's size) and
   * the statics a first step would upload, so that snapshotBuffers() then has the snapshot's sizes.
   * Its writes go before restoreBuffers'.
   */
  prepareRestore(state: SolverSnapshotState, staticsBytes: number): void {
    const c = state.capacities;
    const s = this.storage;
    if (c.contacts !== s.contactCapacity || c.pairs !== s.pairCapacity || c.manifolds !== s.manifoldCapacity) {
      if (this.fixed) throw new Error(`fixed storage holds ${s.contactCapacity} contacts, ${s.pairCapacity} pairs and ${s.manifoldCapacity} manifolds; the snapshot ${c.contacts}, ${c.pairs} and ${c.manifolds}`);
      this.allocateContacts(c.contacts, c.pairs, c.manifolds, true);
    }
    this.sleepStage?.restoreTo(c.parkedManifolds, c.parkedContacts);
    // Geometry staging grows with readbacks (adapt): what overflows it depends on its size
    if (c.staging !== s.stagingCapacity) {
      if (!this.collision.geometry || c.staging < 1) throw new Error(`the snapshot stages ${c.staging} geometry manifolds, this solver ${s.stagingCapacity}`);
      s.allocateStaging(c.staging);
      if (s.stagingCapacity !== c.staging) throw new Error(`geometry staging holds ${s.stagingCapacity} manifolds on this device, the snapshot ${c.staging}`);
      this.collision.bind();
    }
    this.particleSpeculation = this.speculativeDistance();
    this.syncStatics();
    // The statics buffer only grows, at uploads (the steps'): the saved World's may be larger than this one's table needs
    if (!this.fixed && this.storage.staticBuffer!.size < staticsBytes) {
      this.storage.growStatics(staticsBytes / 4);
      this.rebuildBindings();
    }
  }

  /**
   * @internal World.save, before the read: the statics a next step would upload (a joint released
   * since the last step changes the no-collide table, and with it the buffer's size), uploaded now
   * as that step would, so a saved statics section is the one the next step reads.
   */
  prepareSave(): void {
    this.syncStatics();
  }

  /** The statics upload at the top of a step (step, from the same flags), for prepareSave and prepareRestore. */
  private syncStatics(): void {
    if (this.particleSpeculation !== this.gridSpeculation) this.radiiDirty = true;
    if ((this.skipRigidPrimal || this.staticColors) && this.radiiDirty) {
      this.anyDynamicRigid = false;
      for (let i = 0; i < this.bodyCount && !this.anyDynamicRigid; i++) if (this.bodies[i].dynamic) this.anyDynamicRigid = true;
    }
    if (this.radiiDirty || this.noCollideTable.dirty || this.selfRangesDirty) this.uploadStatics();
  }

  /**
   * @internal World.restore, second half: every section written over its buffer (the caller checked
   * names and sizes against snapshotBuffers()), then the CPU state. The direct encoding starts again
   * from the indirect one until the next counters readback sizes it (bit-identical either way).
   */
  restoreBuffers(state: SolverSnapshotState, sections: ReadonlyMap<string, { bytes: Uint8Array; ranges?: readonly (readonly [number, number])[] }>): void {
    for (const { name, buffer } of this.snapshotBuffers()) {
      const { bytes, ranges } = sections.get(name)!;
      let at = 0;
      for (const [offset, n] of ranges ?? [[0, bytes.byteLength]]) {
        if (n > 0) this.device.queue.writeBuffer(buffer, offset, bytes.buffer, bytes.byteOffset + at, n);
        at += n;
      }
    }
    // The next writeTargets moves each target from its record's pose: the host's copy is the snapshot's
    const targets = sections.get('targets');
    if (targets) this.targets?.restoreRecords(targets.bytes);
    this.stepCount = state.stepCount;
    this.skippedSteps = state.skippedSteps;
    this.colorCap = state.colorCap;
    this.colorRounds = state.colorRounds;
    this.shrinkVotes = state.shrinkVotes;
    this.tailBodies = state.tailBodies ?? Infinity;
    this.demand = { ...state.demand };
    this.storageAtLimit = state.storageAtLimit;
    this.manifoldsValid = state.manifoldsValid;
    this.previousDeepestBoxWitness = state.previousDeepestBoxWitness;
    this.storage.parity = state.parity;
    this.freeSlots = [...state.freeSlots];
    if (state.sleep) {
      this.sleepEpoch = state.sleep.epoch;
      this.encodedEpoch = state.sleep.encoded;
      this.quietEpoch = state.sleep.quiet;
      this.sleepParamsKey = state.sleep.paramsKey;
      this.sleepStep = state.sleep.step;
      // The queue the saved World's next step would have applied, in place of this one's (STE-3759)
      this.sleepStage?.restoreQueue(state.sleep.requests ?? [], state.sleep.wakeAll === true);
    }
    this.directEpoch++;
    // (greedyColors: the restored colouring is the saved run's own; the host does not colour over it)
    this.seededEpoch = this.directEpoch;
    this.directSizes = null;
    this.dualWorkgroups = null;
    this.forcedGated = null;
  }

  // --- Readback ----------------------------------------------------------------------------------

  /** The rigid bodies' records (slots 0 to bodyCount); the particles' are readParticles'. */
  async readBodies(): Promise<Float32Array> {
    return new Float32Array(await this.read(this.bodyBuffer, this.bodyCount * BODY_FLOATS * 4));
  }

  /** The particle region's records (particleCount of them, from particleBase): positions at B_POS. */
  async readParticles(): Promise<Float32Array> {
    return new Float32Array(await this.read(this.bodyBuffer, this.particleCount * BODY_FLOATS * 4, this.particleBase * BODY_FLOATS * 4));
  }

  async readJoints(): Promise<Float32Array> {
    return new Float32Array(await this.read(this.storage.jointBuffer, this.jointCount * JOINT_FLOATS * 4));
  }

  async readCounters(): Promise<GpuCounters3D> {
    // Capture the optional CCD words in the same submission. By the time the
    // map resolves, the World can have stepped again or released its buffers.
    const c = this.directPrimal ? await this.readCountersAndSizes() : new Uint32Array(await this.read(this.storage.counterBuffer, this.storage.counterWords * 4));
    if (this.directDual) {
      this.forcedGated = null;
      const constraints = this.jointCount + Math.min(c[C_MANIFOLDS], this.manifoldCapacity) * this.directHeadroom;
      this.dualWorkgroups = Math.min(this.device.limits.maxComputeWorkgroupsPerDimension, Math.max(this.directFloor, Math.ceil(constraints / WORKGROUP_SIZE)));
    }
    const counters: GpuCounters3D = { tailBodies: c[C_TAIL_BODIES], pairs: c[C_PAIRS], contacts: c[C_CONTACTS], manifolds: c[C_MANIFOLDS], overflow: c[C_OVERFLOW], clashes: c[C_CLASHES], colors: c[C_NUM_COLORS] };
    if (this.guard) {
      counters.overflowSteps = c[C_OVERFLOW_STEPS];
      if (this.guard.mode !== 'count') counters.heldSteps = c[C_HELD_STEPS];
      if (this.guard.rewinds) {
        counters.stepHeld = c[C_STEP_HELD];
        if (c[C_STEP_HELD]) {
          // A rewound step: C_MANIFOLDS and C_CONTACTS are last step's again, and C_CLASHES and
          // C_NUM_COLORS what this step found (overflow-guard.ts rewindCounts). Its own count is taken
          // only where every record upstream fit: which records fit depends on thread timing, so the
          // count would too, and so would the overflow bits below an upstream one (masked here, so
          // adapt grows alike in every run). Otherwise a bound from what is exact: a pair makes one
          // manifold at most (pairs are all counted), at the points a manifold the storage was sized
          // for. Last step's counts alone fell short when a sleeping pile woke into an overflow (108
          // manifolds before 9,800: three readbacks, 9 held steps, to hold's one; 2026-12-04). No colours.
          const upstream = c[C_OVERFLOW] & (1 | OVERFLOW_GEOMETRY);
          if (!upstream) counters.manifolds = c[C_CLASHES];
          else if (c[C_OVERFLOW] & 1) counters.manifolds = Math.max(c[C_MANIFOLDS], c[C_PAIRS]);
          if (!(upstream | (c[C_OVERFLOW] & 4))) counters.contacts = c[C_NUM_COLORS];
          else counters.contacts = Math.max(c[C_CONTACTS], Math.ceil(counters.manifolds * this.contactCapacity / Math.max(1, this.manifoldCapacity)));
          counters.overflow = c[C_OVERFLOW] & ~(upstream ? 2 | 4 : c[C_OVERFLOW] & 4 ? 2 : 0);
          counters.clashes = 0;
          counters.colors = 0;
        }
      }
    }
    if (this.hasGeometry) {
      counters.geometryPairs = c[C_GEOMETRY_PAIRS];
      counters.staged = c[C_STAGED] & STAGED_MASK;
      counters.geometryTruncated = (c[C_STAGED] >>> 24) & 7;
    }
    if (this.collision.ccd) counters.ccdReachCapped = c[C_STAGED] >>> 31;
    if (this.particleCcd) {
      counters.particleCcdReachCapped = c[C_PCCD_REACH];
      counters.particleCcdCapped = c[C_PCCD_CAPPED];
    }
    return counters;
  }

  /**
   * The island labels the last step made (GpuSolverOptions.islands; throws without it): one per
   * block slot, the smallest slot of each dynamic block's island. A readback, so at most as fresh
   * as the last submitted step.
   */
  async readIslands(): Promise<GpuIslands3D> {
    if (!this.islands) throw new Error('GpuSolver3D.readIslands: made without islands (GpuSolverOptions.islands)');
    const step = this.islandStep;
    const slots = this.islandSlots;
    const words = new Uint32Array(await this.read(this.islands.labelBuffer, (this.bodyCapacity + 1) * 4));
    const labels = words.slice(0, slots);
    let islands = 0;
    for (let i = 0; i < slots; i++) if (labels[i] === i) islands++;
    if (step === 0) labels.fill(ISLAND_NONE);
    return { step, labels, islands: step === 0 ? 0 : islands, retries: step === 0 ? 0 : words[this.bodyCapacity] };
  }

  /** Contact points written by the last step, with their pair's bodies and normal. */
  async readContactList(): Promise<GpuContact[]> {
    const counters = await this.readCounters();
    const pairs = Math.min(counters.manifolds, this.manifoldCapacity);
    const points = Math.min(counters.contacts, this.contactCapacity);
    const last = 1 - this.storage.parity;
    const [mw, cw] = await Promise.all([
      this.read(this.storage.manifoldBuffers[last], pairs * MANIFOLD_WORDS * 4),
      this.read(this.storage.contactBuffers[last], points * CONTACT_WORDS * 4),
    ]);
    const mu = new Uint32Array(mw);
    const mf = new Float32Array(mw);
    const cu = new Uint32Array(cw);
    const cf = new Float32Array(cw);
    const out: GpuContact[] = [];
    for (let m = 0; m < pairs; m++) {
      const o = m * MANIFOLD_WORDS;
      const normal = [...mf.subarray(o + M_GEO, o + M_GEO + 3)];
      for (let c = mu[o + 2]; c < mu[o + 2] + (mu[o + 3] & 15); c++) {
        const k = c * CONTACT_WORDS;
        const raw = cu[k + K_RA + 3];
        const impactFraction = this.ccdRotation && !this.collisionBackend && !this.meshContact ? rotationImpact(raw) : undefined;
        const key = impactFraction !== undefined ? raw & (COMPOUND_CHILD_MASK | STICK_BIT | SDF_ROLLING_BIT | 7) :
          this.hasCompoundHulls ? compoundContactFeature(raw) : raw;
        out.push({
          a: mu[o],
          b: mu[o + 1],
          feature: (key & ~(STICK_BIT | SDF_ROLLING_BIT | ((this.sensorProof || this.nativeSensors) && !this.collisionBackend ? STANDARD_SENSOR_BIT : 0) | (this.collisionBackend || this.meshContact ? 0 : CCD_IMPACT_BIT))) >>> 0,
          ...(impactFraction !== undefined ? { impactFraction } : {}),
          stick: (key & STICK_BIT) !== 0,
          rolling: (key & SDF_ROLLING_BIT) !== 0,
          rA: [...cf.subarray(k + K_RA, k + K_RA + 3)],
          rB: [...cf.subarray(k + K_RB, k + K_RB + 3)],
          pen: [...cf.subarray(k + K_PEN, k + K_PEN + 3)],
          lam: [...cf.subarray(k + K_LAM, k + K_LAM + 3)],
          normal,
        });
      }
    }
    return out;
  }

  /** Pairs from the last detecting step (bodyA > bodyB), unordered; retained during manifold reuse. */
  async readPairs(): Promise<Uint32Array> {
    const { pairs } = await this.readCounters();
    return new Uint32Array(await this.read(this.storage.pairBuffer, Math.min(pairs, this.pairCapacity) * 8));
  }

  /** Joint slot types/endpoints/metadata (type, bodyA, bodyB, policy marker).
   * Metadata v1: 0 legacy; 1 inertial-hard world ball row. Stride remains 16 bytes. */
  jointInfo(): Int32Array {
    return this.info.subarray(0, this.jointCount * 4);
  }

  /** Whether nothing a step does can add a neighbour to a moving particle (GpuSolverOptions.staticColors). */
  private staticGraph(): boolean {
    return !this.anyDynamicRigid && this.selfRanges.length === 0 && !this.meshContact && !this.collisionBackend && !this.sleepStage && !this.fixedColors && !this.nativeSensors;
  }

  /** A constraint's ends, four slots each (−1: none), from what the host keeps of the joint table. */
  private constraintEnds(): Int32Array {
    const ends = new Int32Array(this.jointCount * 4);
    for (let j = 0; j < this.jointCount; j++) {
      const none = this.info[4 * j] === T_NONE;
      ends[4 * j] = none ? -1 : this.info[4 * j + 1];
      ends[4 * j + 1] = none ? -1 : this.info[4 * j + 2];
      ends[4 * j + 2] = none ? -1 : this.moreEnds[2 * j];
      ends[4 * j + 3] = none ? -1 : this.moreEnds[2 * j + 1];
    }
    return ends;
  }

  /**
   * greedyColors: colour the particles with mass in slot order, each with the smallest colour no neighbour has, and
   * upload that as the colouring's state (the colour cap raised to hold it). Nothing is written when it takes more
   * than MAX_COLORS.
   */
  private seedGreedyColors(): void {
    const base = this.particleBase;
    const count = this.particleCount;
    if (count === 0) return;
    const moves = (slot: number) => slot >= base && slot < base + count && this.particleInfo[slot - base]?.dynamic === true && !(this.lifecycle[slot] & BODY_DISABLED);
    const ends = this.constraintEnds();
    // Each particle's constraints (a list of constraint indices, by a counting sort)
    const start = new Uint32Array(count + 1);
    for (let e = 0; e < ends.length; e++) if (moves(ends[e])) start[ends[e] - base + 1]++;
    for (let k = 0; k < count; k++) start[k + 1] += start[k];
    const list = new Uint32Array(start[count]);
    const next = start.slice(0, count);
    for (let e = 0; e < ends.length; e++) if (moves(ends[e])) list[next[ends[e] - base]++] = e >> 2;
    const colors = new Uint32Array(count).fill(NO_COLOR);
    let used = 0;
    for (let k = 0; k < count; k++) {
      if (!moves(base + k)) continue;
      let lo = 0;
      let hi = 0;
      for (let at = start[k]; at < start[k + 1]; at++) {
        for (let e = 4 * list[at]; e < 4 * list[at] + 4; e++) {
          const other = ends[e] - base;
          if (other < 0 || other >= count || other === k) continue;
          const c = colors[other];
          if (c === NO_COLOR) continue;
          if (c < 32) lo |= 1 << c;
          else hi |= 1 << (c - 32);
        }
      }
      const c = ~lo !== 0 ? Math.clz32((~lo & -~lo) >>> 0) ^ 31 : ~hi !== 0 ? 32 + (Math.clz32((~hi & -~hi) >>> 0) ^ 31) : MAX_COLORS;
      if (c >= MAX_COLORS) return;
      colors[k] = c;
      used = Math.max(used, c + 1);
    }
    this.colorCap = Math.max(this.colorCap, Math.min(MAX_COLORS, used + COLOR_SPARE));
    this.device.queue.writeBuffer(this.storage.colorBuffer, base * 4, colors);
  }

  /** Static colours: the frozen colouring this step runs with, or null (thawing it) when it no longer holds. */
  private frozenColors(): NonNullable<GpuSolver3D['frozen']> | null {
    const f = this.frozen;
    if (!f) return null;
    if (f.epoch !== this.directEpoch || f.cap !== this.colorCap || f.lanes !== this.lanesKey() || !this.staticGraph()) return (this.frozen = null);
    return f;
  }

  /**
   * The block primal's plan over the particles in use (./block-plan.ts) for the frozen colouring `frozen`, read back
   * for it; its words written where the block kernel reads them (stateB, which no kernel touches while the colouring
   * is frozen). null: no block primal, the colouring thawed meanwhile, or the plan does not fit stateB.
   */
  private async planBlocks(frozen: NonNullable<GpuSolver3D['frozen']>): Promise<(BlockPlan & { key: number }) | null> {
    // The counters map may have outlived the World. In that case there is no
    // next step to plan, and its colour buffer has already been released.
    if (this.destroyed || !this.blockPrimal || this.particleCount === 0 || frozen.colors === 0) return null;
    // Only where every element joins two particles (strands, chains, sheets of distance elements). A tet mesh's
    // sweeps, 12 colours of them, took 12 times the default's GPU time (arm B small, M4 Max, 2026-12-10)
    for (let j = 0; j < this.jointCount; j++) if (this.info[4 * j] !== T_NONE && this.moreEnds[2 * j] >= 0) return null;
    const base = this.particleBase;
    const count = this.particleCount;
    const state = new Uint32Array(await this.read(this.storage.colorBuffer, count * 4, base * 4));
    if (this.destroyed || this.frozen !== frozen || frozen.epoch !== this.directEpoch) return null;
    const colorOf = Uint8Array.from(state, (s) => s & 0xff);
    const ends = this.constraintEnds();
    const plan = planBlocks(base, count, ends, colorOf, frozen.colors);
    if (plan.words.length > this.bodyCapacity) return null;
    this.device.queue.writeBuffer(this.storage.colorBuffer, this.bodyCapacity * 4, plan.words);
    this.solve.prepareBlockPrimal();
    return { ...plan, key: ++this.blockPlans };
  }

  /** The lanes rule as a key (a change makes the readback's workgroup counts stale). */
  private lanesKey(): string {
    return this.primalLanes.join(',');
  }

  /**
   * Direct primal: this step's workgroups per primal pass and colour from the last valid
   * readback, or null for the indirect encoding (no valid sizes; see GpuSolverOptions.directPrimal).
   */
  private directWorkgroups(): Uint32Array | null {
    const lanes = this.lanesKey();
    this.stepDirect.epoch = this.directEpoch;
    this.stepDirect.cap = this.colorCap;
    this.stepDirect.lanes = lanes;
    const sizes = this.directSizes;
    if (!sizes || this.fixedColors) return null;
    if (!sizes.forced && (sizes.epoch !== this.directEpoch || sizes.cap !== this.colorCap || sizes.lanes !== lanes)) return null;
    return sizes.workgroups;
  }

  /**
   * Direct primal: the counters and, from the same copy, the colours' dispatch arguments the last
   * step wrote. Kept as the next steps' workgroup counts if nothing has changed since that step
   * and no body was pending; otherwise the steps stay indirect until a later readback.
   */
  private async readCountersAndSizes(): Promise<Uint32Array> {
    if (this.destroyed) throw new Error('Solver is destroyed');
    const step = { ...this.stepDirect };
    const kinds = this.particleCapacity > 0 ? 2 : 1;
    const counterWords = this.storage.counterWords;
    const counterBytes = counterWords * 4;
    const argsWords = (kinds === 2 ? IA_PCOLOR + 3 * MAX_COLORS : ARGS_WORDS) - IA_COLOR;
    const staging = this.device.createBuffer({ size: counterBytes + argsWords * 4, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    const encoder = this.device.createCommandEncoder();
    encoder.copyBufferToBuffer(this.storage.counterBuffer, 0, staging, 0, counterBytes);
    encoder.copyBufferToBuffer(this.storage.argsBuffer, IA_COLOR * 4, staging, counterBytes, argsWords * 4);
    this.device.queue.submit([encoder.finish()]);
    let words: Uint32Array;
    try {
      await staging.mapAsync(GPUMapMode.READ);
      words = new Uint32Array(staging.getMappedRange().slice(0));
    } finally {
      staging.destroy();
    }
    const c = words.subarray(0, counterWords);
    if (this.staticColors) {
      const frozen = this.frozenColors();
      if (step.frozen) {
        // A frozen step ran no colouring: its counters hold no colours. They are the frozen colouring's, and the
        // dispatch arguments (written by the last colouring step) are its exact counts
        // (A rewound step's two words carry its manifold and contact counts instead: readCounters reads them so)
        const rewound = this.guard?.rewinds === true && c[C_STEP_HELD] !== 0;
        if (!rewound) {
          c[C_CLASHES] = 0;
          c[C_NUM_COLORS] = this.frozenUsed;
        }
        if (frozen && !frozen.exact && !rewound && step.epoch === this.directEpoch) {
          const exact = new Uint32Array(2 * MAX_COLORS);
          for (let k = 0; k < kinds; k++) {
            const base = counterWords + (k === 0 ? 0 : IA_PCOLOR - IA_COLOR);
            for (let col = 0; col < frozen.cap; col++) exact[k * MAX_COLORS + col] = words[base + 3 * col];
          }
          const blocks = await this.planBlocks(frozen);
          if (this.frozen === frozen && frozen.epoch === this.directEpoch) {
            frozen.blocks = blocks;
            frozen.exact = exact;
          }
        }
        if (!frozen) this.directSizes = null;
        return c;
      }
      // A colouring step with no clash, and nothing changed since: the colouring it left is frozen from the next step
      const held = this.guard?.rewinds && c[C_STEP_HELD] !== 0;
      if (!frozen && !held && c[C_CLASHES] === 0 && step.epoch === this.directEpoch && step.cap === this.colorCap && step.lanes === this.lanesKey() && this.staticGraph()) {
        this.frozen = { epoch: step.epoch, cap: step.cap, lanes: step.lanes, colors: c[C_NUM_COLORS], exact: null, blocks: null };
        this.frozenUsed = c[C_NUM_COLORS];
      }
    }
    if (c[C_CLASHES] > 0 || step.epoch !== this.directEpoch) {
      this.directSizes = null;
      return c;
    }
    const limit = this.device.limits.maxComputeWorkgroupsPerDimension;
    const floor = this.directFloor;
    const workgroups = new Uint32Array(2 * MAX_COLORS);
    for (let k = 0; k < kinds; k++) {
      const base = counterWords + (k === 0 ? 0 : IA_PCOLOR - IA_COLOR);
      for (let col = 0; col < MAX_COLORS; col++) {
        workgroups[k * MAX_COLORS + col] = Math.min(limit, Math.max(floor, Math.ceil(words[base + 3 * col] * this.directHeadroom)));
      }
    }
    this.directSizes = { epoch: step.epoch, cap: step.cap, lanes: step.lanes, workgroups };
    return c;
  }

  /**
   * @internal Tests only: use `workgroups` (k * MAX_COLORS + colour, each at least 1) as the direct
   * primal's counts from the next step until the next readCounters, whatever the scene, cap, lanes
   * or clash state (the kernels' own guard is what keeps clashing colours exact).
   */
  forceDirectWorkgroups(workgroups: ArrayLike<number>): void {
    if (!this.directPrimal) throw new Error('forceDirectWorkgroups: directPrimal is off');
    const w = Uint32Array.from({ length: 2 * MAX_COLORS }, (_, i) => Math.max(1, workgroups[i] ?? 1));
    this.directSizes = { epoch: this.directEpoch, cap: this.colorCap, lanes: this.lanesKey(), workgroups: w, forced: true };
  }

  /**
   * The sleep stage's direct counts (directPrimal with sleep): with the direct dual's, once a readback
   * has sized it; null (its indirect passes) until then.
   */
  private sleepDirect(): SleepDirect | null {
    if (!this.directDual || !this.sleepStage || this.dualWorkgroups === null) return null;
    return { edges: this.dualWorkgroups, gated: this.forcedGated ?? this.sleepStage.gatedWorkgroups(this.jointCount, this.manifoldCapacity) };
  }

  /**
   * @internal Tests only: launch the direct dual and sleepEdges (directPrimal with sleep) with
   * `workgroups`, and the sleep stage's gated direct passes with `gated` (default: their own count),
   * from the next step until the next readCounters, whatever the scene (their loops cover the rest).
   */
  forceDualWorkgroups(workgroups: number, gated?: number): void {
    if (!this.directDual) throw new Error('forceDualWorkgroups: the direct dual needs directPrimal and directDual (default with sleep)');
    this.dualWorkgroups = Math.max(1, Math.floor(workgroups));
    this.forcedGated = gated === undefined ? null : Math.max(1, Math.floor(gated));
  }

  /** Bodies per colour below which two threads per body pay off (measured, docs/FINDINGS.md). */
  /** Adapt the colour cap and pair/contact capacity to a recent counters readback. */
  adapt(counters: GpuCounters3D): void {
    this.adaptColors(counters);
    // Fixed colourings (tests, diagnostics) also keep their capacity, as before the split; fixed
    // storage keeps its own (an overflow drops and counts what did not fit)
    if (this.fixedColors || this.fixed) return;
    // Grow before overflowing (a falling pile's contacts can jump between readbacks), to the
    // demand with headroom. Overflow bits: 1 pairs, 2 contacts, 4 manifolds.
    const demand = this.extrapolatedDemand(counters);
    // Geometry pairs share the pair buffer (from its top); staged manifolds have their own buffer
    let stagingGrew = false;
    if (this.hasGeometry) {
      demand.pairs += counters.geometryPairs ?? 0;
      const staged = counters.staged ?? 0;
      if ((counters.overflow & OVERFLOW_GEOMETRY) !== 0 || staged > GROW_AT * this.storage.stagingCapacity) {
        const before = this.storage.stagingCapacity;
        this.storage.allocateStaging(Math.max(GROW_TO * staged, 1.25 * this.storage.stagingCapacity));
        this.collision.bind();
        stagingGrew = this.storage.stagingCapacity > before;
      }
    }
    this.demand = demand;
    const want = (demand: number, capacity: number, bit: number) =>
      (counters.overflow & bit) !== 0 || demand > GROW_AT * capacity ? Math.max(GROW_TO * demand, 1.25 * capacity) : capacity;
    const contacts = want(demand.contacts, this.contactCapacity, 2);
    const manifolds = want(demand.manifolds, this.manifoldCapacity, 4);
    // Mesh contacts are manifolds without a broadphase pair, and manifolds are capped at the pairs
    const pairs = this.meshContact ? Math.max(want(demand.pairs, this.pairCapacity, 1), manifolds) : want(demand.pairs, this.pairCapacity, 1);
    if (this.capacityCanGrow(contacts, pairs, manifolds)) {
      this.allocateContacts(contacts, pairs, manifolds);
      this.storageAtLimit = false;
    } else if ((counters.overflow & ~(stagingGrew ? OVERFLOW_GEOMETRY : 0)) !== 0) {
      // Overflowing at the device's binding limit: holding would stop the simulation for good, so
      // such steps are solved with what fits again (and still counted). A staging overflow the
      // staging buffer just grew for is not at the limit: steps go on holding until it lands
      this.storageAtLimit = true;
    }
  }

  /**
   * The counters' demand, with what an upstream overflow hid: the narrowphase tests only the pairs
   * that fit, and finds points only for the touching pairs that fit, so their counts cover that
   * share alone (the counters still count every record that did not fit). Scaled by the share
   * left out, so one readback grows all three (it took one readback a stage before: a dense field
   * overflowed for two or three readbacks, STE-3695).
   */
  private extrapolatedDemand(c: GpuCounters3D): { pairs: number; manifolds: number; contacts: number } {
    let { pairs, manifolds, contacts } = c;
    // A rewound step's counts are already bounds (readCounters)
    if (c.stepHeld) return { pairs, manifolds, contacts };
    if (c.overflow & 1 && pairs > this.pairCapacity && this.pairCapacity > 0) {
      const scale = pairs / this.pairCapacity;
      manifolds = Math.ceil(manifolds * scale);
      contacts = Math.ceil(contacts * scale);
    }
    if (c.overflow & 4 && c.manifolds > this.manifoldCapacity && this.manifoldCapacity > 0) contacts = Math.ceil(contacts * (c.manifolds / this.manifoldCapacity));
    return { pairs, manifolds, contacts };
  }

  /**
   * Adaptive storage, before a batch of bodies first steps: grow pair, manifold and contact storage
   * to the demand known from the last adapt() plus the batch's own (pairs among the batch only;
   * pairs with bodies already in the world wait for adapt, and the overflow guard). Only grows
   * when that exceeds what is allocated, so a world whose storage already fits keeps the
   * capacities, and so the results, it had (STE-3695: a field built in contact with maxBodies
   * equal to its body count overflowed from the first step and lost most of its towers).
   */
  private reserveFor(bodies: Rigid[]): void {
    if (this.fixed || this.fixedColors || this.collisionBackend || bodies.length < 2) return;
    // Overlapping pairs (./overlap-estimate.ts), each taken as touching: in a field placed at rest
    // the two counts were equal. With adapt's headroom (GROW_TO): the narrowphase keeps pairs
    // within its contact margin, and there were 1.6 to 1.8 manifolds a pair estimated; the GPU's
    // broadphase reports about twice the CPU's pairs, as the constructor allows. Contacts: the
    // most a manifold holds.
    const pairs = estimateOverlaps(bodies, (b) => b.particle || isSphere(b), undefined, this.units?.length);
    const d = this.demand;
    const contacts = d.contacts + MAX_MANIFOLD_POINTS * pairs;
    const pairCount = d.pairs + GROW_TO * 2 * pairs;
    const manifolds = d.manifolds + GROW_TO * pairs;
    if (contacts <= this.contactCapacity && pairCount <= this.pairCapacity && manifolds <= this.manifoldCapacity) return;
    const grow = { contacts: Math.max(contacts, this.contactCapacity), pairs: Math.max(pairCount, this.pairCapacity), manifolds: Math.max(manifolds, this.manifoldCapacity) };
    if (this.capacityCanGrow(grow.contacts, grow.pairs, grow.manifolds)) this.allocateContacts(grow.contacts, grow.pairs, grow.manifolds);
  }

  /** The colouring half of adapt: colour cap, Jones-Plassmann rounds and the serial-tail hint.
   * An installed collision backend reserves its own contact capacity, so it adapts colours only. */
  adaptColors(counters: GpuCounters3D): void {
    // A rewound step's colouring was over the records that happened to fit (thread timing): it adapts nothing
    if (counters.stepHeld) return;
    // Only a scheduling hint. A stale readback can cost time, never omit a colour or body.
    this.tailBodies = counters.tailBodies ?? Infinity;
    if (this.fixedColors) return;
    // STE-3752: in a repeatable particle sweep, a counters reply arriving a
    // step later must not change which neighbours are solved together. Keep
    // the cap and round count chosen from topology. The graph is still recoloured
    // each step, and contact storage can still grow independently.
    if (this.particleCcd && this.clashFallback === 'serial') return;
    // A frozen colouring keeps its cap (a change would thaw it for nothing: its empty colours encode nothing)
    if (this.frozenColors()) return;
    // Colour cap: colours in use + COLOR_SPARE. Each colour below the cap costs a dispatch per
    // iteration. Pending bodies share a colour, whose chunks must then run serially. Grow
    // at once when a spare runs out or the colouring clashes to restore parallelism; shrink
    // after three quiet reads.
    // Jones-Plassmann rounds: the colouring carries over between steps and rarely has much
    // left to do (16 -> 2 rounds saved ~3% with no clashes, docs/FINDINGS.md), so run few and
    // double them as soon as a readback reports clashes
    const used = counters.colors;
    // With rotatingCompaction, at least 8 rounds: its colouring keeps the colours down to about what colouring afresh
    // would need, and 4 rounds left clashes from new contacts unresolved in more steps than the default (STE-3748)
    const minRounds = this.rotatingCompaction ? 8 : 4;
    if (counters.clashes > 0) this.colorRounds = Math.min(32, this.colorRounds * 2);
    if (counters.clashes > 0 || this.colorCap - used < 2) {
      this.colorCap = Math.min(MAX_COLORS, Math.max(used + CONTACT_COLOR_SPARE, this.colorCap + 4));
      this.shrinkVotes = 0;
    } else if (this.sleepStage && this.sleepingAtLastRead > 0) {
      // While bodies sleep, the colours in use are the awake ones': a wake needs the colours the sleepers had. Shrinking
      // on them left a woken pile coloured under the spare alone, 7 times slower until the next readback (STE-3738)
      this.shrinkVotes = 0;
    } else if (used + COLOR_SPARE + 2 < this.colorCap || this.colorRounds > minRounds) {
      if (++this.shrinkVotes >= 3) {
        // (Never past MAX_COLORS: the indirect arguments hold that many colours, and a cap
        // past them read beyond the buffer, which invalidated every step after a dense pile's
        // colouring clashed near the limit: the simulation froze)
        this.colorCap = Math.min(MAX_COLORS, used + COLOR_SPARE);
        this.colorRounds = Math.max(minRounds, this.colorRounds - 4);
        this.shrinkVotes = 0;
      }
    } else {
      this.shrinkVotes = 0;
    }
  }

  private capacityCanGrow(contacts: number, pairs: number, manifolds: number): boolean {
    const maxBinding = this.device.limits.maxStorageBufferBindingSize;
    return (
      Math.min(contacts, maxBinding / (CONTACT_WORDS * 4)) > this.contactCapacity ||
      Math.min(pairs, maxBinding / 8) > this.pairCapacity ||
      Math.min(manifolds, pairs, maxBinding / (MANIFOLD_WORDS * 4)) > this.manifoldCapacity
    );
  }

  private async read(buffer: GPUBuffer, size: number, offset = 0): Promise<ArrayBuffer> {
    // The list readers await their counts before copying the occupied rows.
    // A reset may have released the source buffers during that first map.
    if (this.destroyed) throw new Error('Solver is destroyed');
    if (size === 0) return new ArrayBuffer(0);
    const staging = this.device.createBuffer({ size, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    const encoder = this.device.createCommandEncoder();
    encoder.copyBufferToBuffer(buffer, offset, staging, 0, size);
    this.device.queue.submit([encoder.finish()]);
    try {
      await staging.mapAsync(GPUMapMode.READ);
      return staging.getMappedRange().slice(0);
    } finally {
      staging.destroy();
    }
  }

  destroy(): void {
    this.worldAnchorRows.clear();
    this.frictionPass?.params.destroy();
    this.frictionPass = null;
    this.solve?.release();
    this.islands?.destroy();
    this.sleepStage?.destroy();
    this.meshContact?.destroy();
    this.collisionBackend?.destroy();
    this.collisionBackend = null;
    this.guard?.destroy();
    // A timing read still mapping keeps its buffers until it settles: destroying a buffer mid-map
    // crashed Dawn under Node (the GPU tests' intermittent crash, docs/FINDINGS.md)
    this.destroyed = true;
    this.storage.destroy(!this.timingBusy);
  }
}
