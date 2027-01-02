// The 3D solver's solve stage (docs/SOLVER_SPLIT.md §5, PR 5): the joint and body warm starts,
// the world-anchor preparation, the per-colour primal passes (and the sparse tail), the dual and
// the velocity update. It owns the solve, integrate and pass-constant layouts, the pipelines, the
// per-parity solve bind groups, the integrate group and the pass-constant group and uploads; the
// buffers are the solver storage's, read at each bind and encode.
//
// Two lists keep it open to new block kinds (docs/DEFORMABLES_DESIGN.md §6): the pre-passes, each
// with its own pipeline, layout and group, encoded in list order before the iterations, and the
// primal passes, each with its own pipeline and indirect-argument slot, dispatched per colour.
//
// Opt-in (STE-3690, docs/SLEEPING_AND_DISPATCH_DESIGN.md §7): `directPrimal` compiles a direct
// variant of each primal pass (DIRECT_PRIMAL_WGSL) and encodes it with host workgroup counts when
// the solver passes them (SolveInput.direct); `rigidPrimal: false` leaves the rigid primal and the
// sparse tail out (D2). Without them the encoding is what it was.
//
// Opt-in (STE-3653): SolveInput.particleIterations other than `iterations` runs the particle and rigid primal
// passes for their own counts in one loop; an iteration past one kind's count encodes the other kind's passes only
// and a dual of the rows it moved (./wgsl-split-iterations.ts), made the first time it is needed. Equal counts
// encode what they did.

import { ARGS_WORDS, IA_COLOR, IA_CONSTRAINTS, MAX_COLORS, PASS_STRIDE, WORKGROUP_SIZE } from '../../core/gpu-layout.ts';
import { makePipelines, type InitialPipelines } from '../../core/initial-pipelines.ts';
import { BODY_AUX_BINDING, IA_PCOLOR, SPARSE_COLOR_START } from './layout.ts';
import { unitsWGSL, type WorldUnits } from './units.ts';
import { worldAnchorPolicyWGSL } from './wgsl-world-anchor-policy.ts';
import { DIRECT_DUAL_WGSL, DIRECT_PRIMAL_WGSL, nativeSensorSolveWGSL, solveWGSLFor, type DistanceCode } from './wgsl-solve.ts';
import { tuneJointsWGSL, type JointTuning } from './wgsl-joint-tuning.ts';
import { bodyFrameInertiaWGSL } from './wgsl-body-inertia.ts';
import { exactSpinWGSL } from './wgsl-exact-spin.ts';
import { frictionPenaltyResetWGSL } from './wgsl-friction-reset.ts';
import { sharedFrictionPenaltyWGSL } from './wgsl-shared-friction.ts';
import { sliderSolveWGSL } from './wgsl-slider.ts';
import { gyroscopicMidpointWGSL } from './wgsl-gyroscopic-midpoint.ts';
import { type PositionPrecision, positionPrecisionParticlesWGSL, positionPrecisionWGSL } from './wgsl-position-precision.ts';
import { type SolveStability, stabilityParticlesWGSL, stabilityWGSL } from './wgsl-stability.ts';
import { type checkDeepContacts, deepContactsWGSL } from './wgsl-deep-contacts.ts';
import { clashParallelWGSL } from './wgsl-clash-parallel.ts';
import { ccdInertOpenRowsWGSL } from './wgsl-ccd-inert.ts';
import { rigidSolveWGSL } from './wgsl-rigid-margin.ts';
import { rotationSolveWGSL } from './wgsl-ccd-rotation.ts';
import { impactDualWGSL } from './wgsl-ccd-convex.ts';
import { servoSolveWGSL } from './wgsl-hinge-servo.ts';
import { pullSolveWGSL } from './wgsl-joint-pull.ts';
import { stepStartArmsWGSL } from './wgsl-step-start-arms.ts';
import { stickByForceSolveWGSL, stickSlipLimitWGSL } from './wgsl-stick-by-force.ts';
import { BLOCK_PRIMAL_PARTICLES_WGSL, DIRECT_PRIMAL_PARTICLES_WGSL, makeParticleSolveWGSL } from './wgsl-particles.ts';
import { limitParticlesWGSL, limitSolveWGSL } from './wgsl-strain-limit.ts';
import { aeroParticlesWGSL } from './wgsl-aero.ts';
import { tetParticlesWGSL } from './wgsl-tet.ts';
import { ROD_ORIENT_WGSL, rodParticlesWGSL } from './wgsl-rod.ts';
import { dampParticlesWGSL } from './wgsl-damping.ts';
import { bendParticlesWGSL, bendSolveWGSL } from './wgsl-bending.ts';
import { SPLIT_DUAL_WGSL } from './wgsl-split-iterations.ts';
import { movingSupportWGSL } from './wgsl-moving-support.ts';
import { inertialParticleGuessWGSL } from './wgsl-particle-guess.ts';
import { restStartRigidWGSL } from './wgsl-rest-start.ts';
import type { RestitutionStage } from './restitution.ts';
import { gravityJointHistoryWGSL, gravityWarmStartWGSL } from './wgsl-gravity-warm-start.ts';
import { restSupportWGSL } from './wgsl-rest-support.ts';
import { meshParticlesWGSL } from './wgsl-mesh-contact.ts';

const groups = (n: number): number => Math.ceil(n / WORKGROUP_SIZE);

/** What the stage takes from a solver's storage (SolverStorage3D has every field). */
export interface SolveStorage {
  readonly paramsBuffer: GPUBuffer;
  readonly bodyBuffer: GPUBuffer;
  readonly auxBuffer: GPUBuffer;
  readonly jointBuffer: GPUBuffer;
  readonly infoBuffer: GPUBuffer;
  readonly counterBuffer: GPUBuffer;
  readonly adjBuffer: GPUBuffer | null;
  readonly colorBuffer: GPUBuffer;
  readonly argsBuffer: GPUBuffer;
  readonly passBuffer: GPUBuffer | null;
  readonly passEntries: number;
  allocatePass(entries: number): void;
}

/** The host scalars one step's solve is encoded from (the solver rewrites one record per step). */
export interface SolveInput {
  /** The contact parity this step writes: selects the solve group. */
  parity: number;
  /** Block slots dispatched. */
  bodyCount: number;
  /** Records in the constraint table. */
  jointCount: number;
  iterations: number;
  /**
   * Iterations of the particle primal passes (STE-3653): `iterations` (the rigid primal's) unless split; the
   * loop runs the larger, each kind's passes for its own count (see encode).
   */
  particleIterations: number;
  colorCap: number;
  /** Whether the colours from SPARSE_COLOR_START on run in the serial tail. */
  sparseTail: boolean;
  /** Whether a dynamic body holds a live world anchor (the preparation pass runs). */
  liveWorldAnchors: boolean;
  /**
   * Direct primal (directPrimal solvers only): workgroups for primal pass k's colour c at
   * k * MAX_COLORS + c, each at least 1, encoded as direct dispatches of the passes' direct
   * variants; null: the indirect dispatches of the default encoding.
   */
  direct: Uint32Array | null;
  /**
   * Direct dual (directDual solvers only): workgroups for `dualDirect`, which loops over every
   * constraint whatever the count (so a stale one costs time, never a constraint); null: the
   * indirect dual.
   */
  dualWorkgroups: number | null;
  /** False: no rigid primal and no sparse tail are encoded (a particle solver with no dynamic rigid body, D2). */
  rigidPrimal: boolean;
  /**
   * Static colours (GpuSolverOptions.staticColors): `direct` holds each colour's exact workgroups for the frozen
   * colouring, so a colour with none is not encoded at all (neither its pass constant nor its dispatch).
   */
  exact: boolean;
  /**
   * Block primal (GpuSolverOptions.blockPrimal; ./block-plan.ts): the blocks of each block colour, whose pass
   * constants follow the dual's (entry colorCap + 1 + k). The particle primal is then one dispatch per block colour
   * and no rigid primal is encoded (the solver has no body with mass). null: off.
   */
  blocks: ArrayLike<number> | null;
}

/** The block primal's pass constants (writePassConstants): where each block colour's blocks start, and the colours a block sweeps. */
export interface BlockPasses {
  starts: ArrayLike<number>;
  colors: number;
  /** Changes with the plan. */
  key: number;
}

/** A pass before the iterations: its own pipeline, group 0 layout and group. */
export interface PrePass {
  /** The pipeline's label. */
  label: string;
  /** Null until made (the world-anchor preparation is made when the first anchor arrives). */
  pipeline: GPUComputePipeline | null;
  /** Group 0's layout (group 1 is always the pass constants). */
  layout: GPUBindGroupLayout;
  /** Its own group 0; null when it runs on the solve group, which is already bound. */
  group: GPUBindGroup | null;
  /** Its own group 0 per contact parity, used instead of `group` when set (contact-aware integration and the gravity pre-pass). */
  parityGroups?: [GPUBindGroup, GPUBindGroup];
  /**
   * Binds group 0 (its own, else the solve group) and pass entry 0 itself, and the solve group
   * and entry 0 are bound again after it. A pass on the solve group as it is bound leaves this off.
   */
  rebind: boolean;
  /** Workgroups to dispatch for this step, or null to skip it. */
  workgroups(input: SolveInput): number | null;
}

/**
 * One kind of block's primal pass: its pipeline and the first of its per-colour indirect arguments.
 * The sparse tail (primalSparse) solves the first entry's (rigid) part of its colours; every later
 * entry is dispatched for the tail's colours too, after it.
 */
export interface PrimalPass {
  pipeline: GPUComputePipeline;
  /** Word of colour 0's dispatch arguments in the args buffer; colour c is at argsSlot + 3c. */
  argsSlot: number;
  /** Its direct variant (directPrimal only), dispatched instead when SolveInput.direct is set. */
  direct: GPUComputePipeline | null;
}

/** The native-sensor solve pipelines (makeNativeSensorPipelines); primalParticles only in a particle solver. */
export interface NativeSensorSolve {
  primal: GPUComputePipeline;
  dual: GPUComputePipeline;
  primalSparse: GPUComputePipeline;
  primalParticles?: GPUComputePipeline;
  /** The direct variants (directPrimal only; dualDirect with directDual). */
  primalDirect?: GPUComputePipeline;
  primalParticlesDirect?: GPUComputePipeline;
  dualDirect?: GPUComputePipeline;
  /** The module text the primal and dual came from (the split duals are made from it). */
  code?: string;
}

export interface SolveStageOptions {
  initial?: InitialPipelines;
  /** The solve kernels. */
  code: string;
  /** A caller's solve module: the full solve layout everywhere, and no primalSparse. */
  custom: boolean;
  /** The solver has a particle region: add primalParticles (./wgsl-particles.ts) to the primal passes. Not with `custom`. */
  particles?: boolean;
  /** The distance-element code `code` holds (./wgsl-solve.ts DistanceCode), which the native-sensor variant must hold too. Default 'none'. */
  distance?: DistanceCode;
  /** Whether `code` holds the hinge rows (./wgsl-solve.ts solveWGSLFor), which the native-sensor variant must hold too. Default false. */
  hinge?: boolean;
  /** Whether `code` holds the swing-twist limit rows (solveWGSLFor's `swingTwist`, STE-3697), as `hinge`. Default false. */
  swingTwist?: boolean;
  /** Whether `code` holds the pull threshold (./wgsl-joint-pull.ts), the hinges' position motors (./wgsl-hinge-servo.ts) and the inert open rows (./wgsl-ccd-inert.ts), as `hinge`. Default false. */
  pull?: boolean;
  servo?: boolean;
  ccdInertOpenRows?: boolean;
  ccdRotation?: boolean;
  /** Whether `code` holds the slider rows (./wgsl-slider.ts, STE-3339), as `hinge`. Default false. */
  slider?: boolean;
  /** `code` is the sensor proof's: primalParticles skips the contacts it marks as well. */
  sensorProof?: boolean;
  /** Also compile the primal passes' direct variants (STE-3690 D1). Not with `custom`. */
  directPrimal?: boolean;
  /**
   * With directPrimal, also the dual's direct variant (DIRECT_DUAL_WGSL, a module of its own; the solver
   * sets it with sleep, STE-3332).
   */
  directDual?: boolean;
  /** The joint tuning `code` was made with (./wgsl-joint-tuning.ts), which the native-sensor variant gets too. Default none. */
  joints?: Readonly<JointTuning> | null;
  /** The deep-contact recovery `code` was made with (./wgsl-deep-contacts.ts), which the particle and native-sensor modules get too. Default none. */
  deepContacts?: ReturnType<typeof checkDeepContacts>;
  /** The World's units (GpuSolverOptions.units, ./units.ts); null or absent: every module as written. */
  units?: WorldUnits | null;
  /** Whether `code` was made with step-start lever arms (./wgsl-step-start-arms.ts), which the particle and native-sensor modules get too. Default false. */
  stepStartArms?: boolean;
  /** Whether `code` was made with clashFallback 'parallel' (./wgsl-clash-parallel.ts), which the particle and native-sensor modules get too. Default false. */
  clashParallel?: boolean;
  /**
   * Whether `code` holds the distance elements' strain-limit rows (./wgsl-strain-limit.ts, STE-3653
   * D3-2): primalParticles and the native-sensor variant get them too. Default false: the modules
   * are as before.
   */
  strainLimit?: boolean;
  /**
   * Whether `code` holds the bending elements' warm start and dual (./wgsl-bending.ts, STE-3653
   * D3-4): primalParticles and the native-sensor variant get their rows too. Default false.
   */
  bending?: boolean;
  /**
   * Whether primalParticles (and its native-sensor variant) holds the aero elements' rows
   * (./wgsl-aero.ts, STE-3653 D3-5), after the bending rows; needs `bending`. Default false.
   */
  aero?: boolean;
  /**
   * Whether primalParticles (and its native-sensor variant) holds the tet elements' rows (./wgsl-tet.ts,
   * STE-3658 D5), after the bending and aero rows; needs `bending`. Default false.
   */
  tet?: boolean;
  /**
   * Whether the tet rows hold the strain-rate damping rows (./wgsl-tet.ts, STE-3658 roadmap item 2, 2026-12-05);
   * needs `tet`. Default false: the tet rows are the text they were.
   */
  tetDamping?: boolean;
  /**
   * Whether the solver has Cosserat rod segments (./wgsl-rod.ts, STE-3657): primalParticles (and its native-sensor
   * variant) holds their stretch-shear rows, and the orientation pass (a module of its own) runs after each
   * iteration's dual. Default false: every module and the encoding are as before.
   */
  rod?: boolean;
  /**
   * Whether primalParticles (and its native-sensor variant) holds the damping rows of distance and
   * bending elements (./wgsl-damping.ts, STE-3653 D3-6), after the strain-limit and bending rows.
   * Default false.
   */
  damping?: boolean;
  /** Whether `code` was made with body-frame inertia (./wgsl-body-inertia.ts), which the native-sensor variant gets too. Default false. */
  bodyFrameInertia?: boolean;
  /** Whether `code` was made with the exact spin update (./wgsl-exact-spin.ts), which the native-sensor variant gets too. Default false. */
  exactSpin?: boolean;
  /** Whether `code` was made with the friction penalty reset (./wgsl-friction-reset.ts), which the native-sensor variant gets too. Default false. */
  frictionPenaltyReset?: boolean;
  /** Whether `code` was made with the friction penalty cap (./wgsl-friction-reset.ts), which the native-sensor variant gets too. Default false. */
  frictionPenaltyCap?: boolean;
  /** Whether `code` was made with the shared friction penalty (./wgsl-shared-friction.ts), which the native-sensor variant gets too. Default false. */
  sharedFrictionPenalty?: boolean;
  /** Whether `code` was made with the stick bit set by force (./wgsl-stick-by-force.ts), which the native-sensor variant gets too. Default false. */
  stickByForce?: boolean;
  /** With stickByForce: the slip limit `code` was made with (./wgsl-stick-by-force.ts stickSlipLimitWGSL), which the native-sensor variant gets too. Default none. */
  stickSlipLimit?: number;
  /** Whether `code` was made with the gyroscopic midpoint predictor (./wgsl-gyroscopic-midpoint.ts), which the native-sensor variant gets too. Default false. */
  gyroscopicMidpoint?: boolean;
  /** The position-precision variant `code` was made with (./wgsl-position-precision.ts), which primalParticles and the native-sensor variant get too. Default none. */
  positionPrecision?: PositionPrecision;
  /** The stability variants `code` was made with (./wgsl-stability.ts), which the native-sensor variant gets too. Default none. */
  stability?: Readonly<SolveStability> | null;
  /**
   * warmStartBodies from its moving-support variant (./wgsl-moving-support.ts; GpuSolverOptions.startAtRestMovingSupport),
   * in a module of its own, on its own group with adj and manifolds (one per contact parity, made by `bind`). Default
   * false: the stage compiles and binds exactly what it did. Not with a custom solve module.
   */
  movingSupport?: boolean;
  /**
   * warmStartBodies from its rigid-only rest-start variant (./wgsl-rest-start.ts; GpuSolverOptions.startAtRestRigidOnly),
   * in a module of its own, on the group it had (with movingSupport: that variant's module and groups, with both
   * rewrites). Default false: the stage compiles and binds exactly what it did. Not with a custom solve module.
   */
  restStartRigid?: boolean;
  /**
   * warmStartBodies from its held-up rest start variant (./wgsl-rest-support.ts; GpuSolverOptions.startAtRestHeldUp), in
   * a module of its own (composed with the other warmStartBodies variants), on its own group with contacts, adj and
   * manifolds (one per contact parity, made by `bind`). Default false: the stage compiles and binds exactly what it did.
   * `'loose'`: only bodies held by contacts alone are asked. Not with a custom solve module.
   */
  restSupport?: boolean | 'loose';
  /** Seed support forces in resting columns and chains before warmStartBodies. */
  gravityWarmStart?: boolean;
  rigidMarginFraction?: number;
  /**
   * warmStartBodies from its inertial particle guess variant (./wgsl-particle-guess.ts; GpuSolverOptions.inertialParticleGuess),
   * in a module of its own, on the group it had (composed with the other warmStartBodies variants). Default false: the stage
   * compiles and binds exactly what it did. Not with a custom solve module.
   */
  inertialParticles?: boolean;
}

export class SolveStage3D {
  readonly solveLayout: GPUBindGroupLayout;
  /** warmStartBodies only: params, bodies and the aux record (two storage buffers, not nine). */
  readonly integrateLayout: GPUBindGroupLayout;
  readonly passLayout: GPUBindGroupLayout;
  /** warmStartBodies' group 0, made once; null when a custom solve module keeps the full layout. */
  readonly integrateGroup: GPUBindGroup | null = null;
  /** warmStartBodies runs on its own layout (the built-in solve module): whether setBodyAux applies. */
  readonly integrated: boolean;
  /** SolveStageOptions.movingSupport: warmStartBodies is the moving-support variant (its groups are made by `bind`). */
  readonly movingSupport: boolean;
  /** SolveStageOptions.restStartRigid: warmStartBodies never starts a particle at rest. */
  readonly restStartRigid: boolean;
  /** SolveStageOptions.restSupport: warmStartBodies starts at rest only what its contacts hold up (its groups are made by `bind`). */
  readonly restSupport: boolean | 'loose';
  private readonly gravityWarmStart: boolean;
  private readonly rigidMarginFraction: number | undefined;
  /** SolveStageOptions.inertialParticles: warmStartBodies starts every particle from the full prediction. */
  readonly inertialParticles: boolean;
  /** Before the iterations, in order. A pass added at the front needs no change to the encoding. */
  readonly prePasses: PrePass[];
  /** Per colour in each iteration, in order. */
  readonly primalPasses: PrimalPass[] = [];
  private primalSparse: GPUComputePipeline | null = null;
  private dual!: GPUComputePipeline;
  private impactDual: GPUComputePipeline | null = null;
  restitution?: RestitutionStage;
  private updateVelocities!: GPUComputePipeline;
  /** The module text `dual` came from (null: a custom solve module); the split duals are made from it. */
  private dualCode: string | null;
  /** The split-iteration duals (./wgsl-split-iterations.ts), made from `dualCode` the first time counts differ. */
  private splitDuals: { code: string; particles: GPUComputePipeline; rigid: GPUComputePipeline } | null = null;

  /** One group per contact parity (the contacts and manifolds written this step are the parity's). */
  groups!: [GPUBindGroup, GPUBindGroup];
  private passGroup: GPUBindGroup | null = null;
  private passAlpha = NaN;
  /** The block passes the pass constants were written for ('': none). */
  private passBlocks = '';
  /** The block primal's pipeline, made on first use from the particle module of the time (recompile forgets it). */
  private blockPrimal: GPUComputePipeline | null = null;
  private passData = new ArrayBuffer(0);
  private passU32 = new Uint32Array(0);
  private passF32 = new Float32Array(0);
  /** The pass-constant bind group's one dynamic offset */
  private readonly passOffset = new Uint32Array(1);

  private readonly device: GPUDevice;
  private readonly storage: SolveStorage;
  /** SolveStageOptions.units: every module's marked numbers are scaled to them as it is made. */
  private readonly units: WorldUnits | null;
  private readonly distance: DistanceCode;
  private hinge: boolean;
  /** Whether the solve code holds the slider rows (./wgsl-slider.ts, GpuSolver3D.enableSliders), which the native-sensor variant must hold too. */
  slider: boolean;
  private swingTwist: boolean;
  /** As SolveStageOptions: set by the solver before the recompile that brings them (enablePullThreshold, enableHingeServo). */
  pull: boolean;
  servo: boolean;
  private readonly ccdInertOpenRows: boolean;
  private readonly ccdRotation: boolean;
  private readonly particles: boolean;
  /** The solve kernels are a caller's module (SolveStageOptions.custom). */
  readonly custom: boolean;
  private readonly directPrimal: boolean;
  private readonly directDual: boolean;
  /** The dual's direct variant (directDual only), dispatched instead when SolveInput.dualWorkgroups is set. */
  private dualDirect: GPUComputePipeline | null = null;
  private readonly sensorProof: boolean;
  private readonly joints: Readonly<JointTuning> | null;
  private readonly deepContacts: ReturnType<typeof checkDeepContacts>;
  private readonly stepStartArms: boolean;
  private readonly clashParallel: boolean;
  private strainLimit: boolean;
  private bending: boolean;
  private aero: boolean;
  private tet: boolean;
  private tetDamping: boolean;
  private rod: boolean;
  /** The rod orientation sweeps (even, odd), made from the solve module's text; null without rods. */
  private rodPasses: [GPUComputePipeline, GPUComputePipeline] | null = null;
  /** primalParticles holds the vertex–triangle contact rows (GpuSolver3D.setMeshContact; recompile's `mesh`). */
  private mesh = false;
  private damping: boolean;
  private readonly bodyFrameInertia: boolean;
  private readonly exactSpin: boolean;
  private readonly frictionPenaltyReset: boolean;
  private readonly frictionPenaltyCap: boolean;
  private readonly sharedFrictionPenalty: boolean;
  private readonly stickByForce: boolean;
  private readonly stickSlipLimit: number | undefined;
  private readonly gyroscopicMidpoint: boolean;
  private positionPrecision: PositionPrecision | null;
  private readonly stability: Readonly<SolveStability> | null;

  constructor(device: GPUDevice, storage: SolveStorage, options: SolveStageOptions) {
    this.device = device;
    this.storage = storage;
    this.units = options.units ?? null;
    this.distance = options.distance ?? 'none';
    this.hinge = options.hinge ?? false;
    this.swingTwist = options.swingTwist ?? false;
    this.pull = options.pull ?? false;
    this.servo = options.servo ?? false;
    this.ccdInertOpenRows = options.ccdInertOpenRows ?? false;
    this.ccdRotation = options.ccdRotation ?? false;
    this.slider = options.slider ?? false;
    this.particles = options.particles ?? false;
    this.custom = options.custom;
    this.directPrimal = options.directPrimal ?? false;
    this.directDual = this.directPrimal && (options.directDual ?? false);
    this.sensorProof = options.sensorProof ?? false;
    this.joints = options.joints ?? null;
    this.deepContacts = options.deepContacts ?? null;
    this.stepStartArms = options.stepStartArms ?? false;
    this.clashParallel = options.clashParallel ?? false;
    this.strainLimit = options.strainLimit ?? false;
    this.bending = options.bending ?? false;
    this.aero = options.aero ?? false;
    this.tet = options.tet ?? false;
    this.tetDamping = options.tetDamping ?? false;
    this.rod = options.rod ?? false;
    if (this.rod && options.custom) throw new Error('SolveStage3D: a custom solve module has no rod orientation pass');
    this.damping = options.damping ?? false;
    this.bodyFrameInertia = options.bodyFrameInertia ?? false;
    this.exactSpin = options.exactSpin ?? false;
    this.frictionPenaltyReset = options.frictionPenaltyReset ?? false;
    this.frictionPenaltyCap = options.frictionPenaltyCap ?? false;
    this.sharedFrictionPenalty = options.sharedFrictionPenalty ?? false;
    this.stickByForce = options.stickByForce ?? false;
    this.stickSlipLimit = options.stickSlipLimit;
    this.gyroscopicMidpoint = options.gyroscopicMidpoint ?? false;
    this.positionPrecision = options.positionPrecision ?? null;
    this.stability = options.stability ?? null;
    this.movingSupport = options.movingSupport ?? false;
    if (this.movingSupport && options.custom) throw new Error('SolveStage3D: a custom solve module has no moving-support warmStartBodies');
    this.restStartRigid = options.restStartRigid ?? false;
    if (this.restStartRigid && options.custom) throw new Error('SolveStage3D: a custom solve module has no rigid-only rest start');
    this.restSupport = options.restSupport ?? false;
    this.gravityWarmStart = options.gravityWarmStart ?? false;
    this.rigidMarginFraction = options.rigidMarginFraction;
    if (this.gravityWarmStart && options.custom) throw new Error('SolveStage3D: gravityWarmStart requires the built-in solve module');
    if (this.restSupport && options.custom) throw new Error('SolveStage3D: a custom solve module has no held-up rest start');
    this.inertialParticles = options.inertialParticles ?? false;
    if (this.inertialParticles && options.custom) throw new Error('SolveStage3D: a custom solve module has no inertial particle guess');
    if (this.directPrimal && options.custom) throw new Error('SolveStage3D: a custom solve module has no direct primal');
    const R: GPUBufferBindingType = 'read-only-storage';
    const W: GPUBufferBindingType = 'storage';
    const U: GPUBufferBindingType = 'uniform';
    const layout = (label: string, types: GPUBufferBindingType[]) =>
      device.createBindGroupLayout({
        label,
        entries: types.map((type, binding) => ({ binding, visibility: GPUShaderStage.COMPUTE, buffer: { type } })),
      });
    this.solveLayout = layout('solve 3d', [U, W, W, R, W, R, R, R, R]);
    this.integrateLayout = device.createBindGroupLayout({
      label: 'integrate 3d',
      entries: [
        { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: U } },
        { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: W } },
        { binding: BODY_AUX_BINDING, visibility: GPUShaderStage.COMPUTE, buffer: { type: R } },
        // The gravity pass also seeds the tension in suspended ball joints.
        ...(this.gravityWarmStart ? [
          { binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: W } },
          { binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: R } },
        ] : []),
        // Support queries read the adjacency and manifolds. Only the gravity
        // pre-pass also writes scratch in the spent adjacency fill counters.
        ...(this.movingSupport || this.restSupport || this.gravityWarmStart ? [
          { binding: 5, visibility: GPUShaderStage.COMPUTE, buffer: { type: this.gravityWarmStart ? W : R } },
          { binding: 8, visibility: GPUShaderStage.COMPUTE, buffer: { type: R } },
        ] : []),
        // The solve module declares the contact array read_write.
        ...(this.restSupport || this.gravityWarmStart ? [{ binding: 4, visibility: GPUShaderStage.COMPUTE, buffer: { type: W } }] : []),
      ],
    });
    this.passLayout = device.createBindGroupLayout({
      label: 'pass',
      entries: [{ binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform', hasDynamicOffset: true, minBindingSize: 16 } }],
    });

    // Built-in warmStartBodies reads aux through its own layout; the other entries retain the
    // full solve layout. Custom modules keep the established exported solveWGSL contract and
    // full layout, without inferring their resource use from source-text declarations.
    const integrate = !options.custom;
    this.integrated = integrate;
    const pipes: Record<string, GPUComputePipeline> = {};
    const make = (layouts: GPUBindGroupLayout[], entries: string[], module: GPUShaderModule) => {
      const pipelineLayout = device.createPipelineLayout({ bindGroupLayouts: layouts });
      makePipelines(device, pipes, pipelineLayout, module, entries, options.initial);
    };
    const module = this.jointModule(options.code);
    make([this.solveLayout, this.passLayout], ['warmStartJoints', ...(integrate ? [] : ['warmStartBodies']), 'primal', 'dual', 'updateVelocities', ...(!options.custom ? ['primalSparse'] : [])], module);
    if (integrate && (this.movingSupport || this.restSupport || this.gravityWarmStart)) {
      // Its own module; its groups (adj and manifolds are reallocated) are made by bind
      const code = this.warmStartVariant(options.code);
      make([this.integrateLayout, this.passLayout], this.gravityWarmStart ? ['gravityWarmStart', 'warmStartBodies'] : ['warmStartBodies'],
        device.createShaderModule({ code: unitsWGSL(code, this.units) }));
    } else if (integrate) {
      // With restStartRigid or inertialParticles: its own module, on the group the built-in warmStartBodies has
      make([this.integrateLayout, this.passLayout], ['warmStartBodies'], this.restStartRigid || this.inertialParticles ? device.createShaderModule({ code: unitsWGSL(this.warmStartVariant(options.code), this.units) }) : module);
      // params, bodies and aux are never reallocated: one group, valid for fixed storage too
      this.integrateGroup = device.createBindGroup({
        label: 'integrate 3d',
        layout: this.integrateLayout,
        entries: [
          { binding: 0, resource: { buffer: storage.paramsBuffer } },
          { binding: 1, resource: { buffer: storage.bodyBuffer } },
          { binding: BODY_AUX_BINDING, resource: { buffer: storage.auxBuffer } },
        ],
      });
    }
    this.dualCode = options.custom ? null : options.code;
    // The direct variants come from their own modules (the default modules' text is untouched)
    if (this.directPrimal) make([this.solveLayout, this.passLayout], ['primalDirect'], device.createShaderModule({ code: unitsWGSL(options.code + DIRECT_PRIMAL_WGSL, this.units) }));
    if (this.directDual) make([this.solveLayout, this.passLayout], ['dualDirect'], device.createShaderModule({ code: unitsWGSL(options.code + DIRECT_DUAL_WGSL, this.units) }));
    if (options.particles) {
      if (options.custom) throw new Error('SolveStage3D: a custom solve module has no primalParticles');
      make([this.solveLayout, this.passLayout], ['primalParticles'], device.createShaderModule({ code: unitsWGSL(this.particleCode(this.sensorProof), this.units) }));
      if (this.directPrimal) make([this.solveLayout, this.passLayout], ['primalParticlesDirect'], device.createShaderModule({ code: unitsWGSL(this.particleCode(this.sensorProof) + DIRECT_PRIMAL_PARTICLES_WGSL, this.units) }));
    }
    if (this.rod) this.rodPasses = this.makeRodPasses(options.code);
    this.prePasses = [
      { label: 'warmStartJoints', pipeline: null, layout: this.solveLayout, group: null, rebind: false, workgroups: (s) => (s.jointCount > 0 ? groups(s.jointCount) : null) },
      // Made when the first world anchor arrives (prepareWorldAnchors)
      { label: 'prepareWorldAnchors', pipeline: null, layout: this.solveLayout, group: null, rebind: false, workgroups: (s) => (s.liveWorldAnchors ? groups(s.jointCount) : null) },
      { label: 'warmStartBodies', pipeline: null, layout: integrate ? this.integrateLayout : this.solveLayout, group: this.integrateGroup, rebind: true, workgroups: (s) => groups(s.bodyCount) },
    ];
    // Target passes may be inserted while the World is being built. Keep the original pass objects.
    const [joints, , bodies] = this.prePasses;
    const gravity = this.gravityWarmStart ? { ...bodies, label: 'gravityWarmStart' } : null;
    if (gravity) this.prePasses.splice(this.prePasses.indexOf(bodies), 0, gravity);
    const install = () => {
      if (gravity) gravity.pipeline = pipes.gravityWarmStart;
      joints.pipeline = pipes.warmStartJoints;
      bodies.pipeline = pipes.warmStartBodies;
      this.dual = pipes.dual;
      this.updateVelocities = pipes.updateVelocities;
      this.primalSparse = pipes.primalSparse ?? null;
      this.dualDirect = pipes.dualDirect ?? null;
      this.primalPasses.push({ pipeline: pipes.primal, argsSlot: IA_COLOR, direct: pipes.primalDirect ?? null });
      if (options.particles) this.primalPasses.push({ pipeline: pipes.primalParticles, argsSlot: IA_PCOLOR, direct: pipes.primalParticlesDirect ?? null });
    };
    if (options.initial) options.initial.ready.push(install);
    else install();
  }

  /** The particle primal's module text (with `sensors`: skipping marked contacts), with the strain-limit, bending, damping, aero and tet rows, the update guard and the mesh contact rows (last) when the stage has them. */
  private particleCode(sensors: boolean): string {
    const code = makeParticleSolveWGSL(sensors);
    const limited = this.strainLimit ? limitParticlesWGSL(code) : code;
    const bent = this.bending ? bendParticlesWGSL(limited) : limited;
    const damped = this.damping ? dampParticlesWGSL(bent, this.bending) : bent;
    const aired = this.aero ? aeroParticlesWGSL(damped) : damped;
    const tetted = this.tet ? tetParticlesWGSL(aired, this.tetDamping) : aired;
    const all = clashParallelWGSL(stepStartArmsWGSL(deepContactsWGSL(stabilityParticlesWGSL(positionPrecisionParticlesWGSL(this.rod ? rodParticlesWGSL(tetted) : tetted, this.positionPrecision), this.stability), this.deepContacts), this.stepStartArms), this.clashParallel, this.mesh);
    return this.mesh ? meshParticlesWGSL(all) : all;
  }

  private jointModule(code: string): GPUShaderModule {
    const solve = this.gravityWarmStart ? gravityJointHistoryWGSL(code) : code;
    return this.device.createShaderModule({ code: unitsWGSL(solve, this.units) });
  }

  /** warmStartBodies' code with the rigid-only and held-up rest starts, the inertial particle guess and the moving support, as asked. */
  private warmStartVariant(code: string): string {
    const rigid = this.restStartRigid ? restStartRigidWGSL(code) : code;
    const held = this.restSupport ? restSupportWGSL(rigid, this.restSupport === 'loose') : rigid;
    const guessed = this.inertialParticles ? inertialParticleGuessWGSL(held) : held;
    const moving = this.movingSupport ? movingSupportWGSL(guessed) : guessed;
    return this.gravityWarmStart ? gravityWarmStartWGSL(moving, this.rigidMarginFraction) : moving;
  }

  /** The rod orientation sweeps from the built-in solve module's text `code` (./wgsl-rod.ts ROD_ORIENT_WGSL appended). */
  private makeRodPasses(code: string): [GPUComputePipeline, GPUComputePipeline] {
    const d = this.device;
    const module = d.createShaderModule({ code: unitsWGSL(code + ROD_ORIENT_WGSL, this.units) });
    const layout = d.createPipelineLayout({ bindGroupLayouts: [this.solveLayout, this.passLayout] });
    const make = (entryPoint: string) => d.createComputePipeline({ label: entryPoint, layout, compute: { module, entryPoint } });
    return [make('rodOrientEven'), make('rodOrientOdd')];
  }

  /** The world-anchor preparation's pipeline (null until prepareWorldAnchors). */
  get worldAnchorPipeline(): GPUComputePipeline | null {
    return this.prePasses.find((p) => p.label === 'prepareWorldAnchors')!.pipeline;
  }

  /** Make the world-anchor preparation, on the solve layout, once; a failure leaves nothing made. */
  prepareWorldAnchors(): void {
    const pass = this.prePasses.find((p) => p.label === 'prepareWorldAnchors')!;
    if (pass.pipeline) return;
    const module = this.device.createShaderModule({ code: unitsWGSL(worldAnchorPolicyWGSL, this.units) });
    const layout = this.device.createPipelineLayout({ bindGroupLayouts: [this.solveLayout, this.passLayout] });
    // Publish only after successful construction: failure owns no buffers/groups and can retry.
    pass.pipeline = this.device.createComputePipeline({ label: 'prepareWorldAnchors', layout, compute: { module, entryPoint: 'prepareWorldAnchors' } });
  }

  /** Whether the solve has a sparse tail (a custom solve module has none). */
  get hasSparseTail(): boolean {
    return this.primalSparse !== null;
  }

  /**
   * The native-sensor variants of the primal, dual and sparse tail (and of primalParticles in a
   * particle solver); adopt them with useNativeSensorPipelines.
   */
  makeNativeSensorPipelines(): NativeSensorSolve {
    const d = this.device;
    const builtIn = this.distance === 'none' && !this.hinge && !this.swingTwist ? nativeSensorSolveWGSL : solveWGSLFor(this.distance, this.hinge, true, this.swingTwist);
    const pulled = this.pull ? pullSolveWGSL(builtIn) : builtIn;
    const servoed = this.servo && this.hinge ? servoSolveWGSL(pulled) : pulled;
    const limited = this.strainLimit ? limitSolveWGSL(servoed) : servoed;
    const rigid = ccdInertOpenRowsWGSL(clashParallelWGSL(stickSlipLimitWGSL(stickByForceSolveWGSL(stepStartArmsWGSL(sharedFrictionPenaltyWGSL(frictionPenaltyResetWGSL(deepContactsWGSL(exactSpinWGSL(stabilityWGSL(positionPrecisionWGSL(gyroscopicMidpointWGSL(bodyFrameInertiaWGSL(tuneJointsWGSL(this.bending ? bendSolveWGSL(limited) : limited, this.joints), this.bodyFrameInertia), this.gyroscopicMidpoint), this.positionPrecision), this.stability), this.exactSpin), this.deepContacts), this.frictionPenaltyReset, this.frictionPenaltyCap), this.sharedFrictionPenalty), this.stepStartArms), this.stickByForce), this.stickSlipLimit), this.clashParallel), this.ccdInertOpenRows);
    const slid = this.slider ? sliderSolveWGSL(rigid) : rigid;
    const code = rigidSolveWGSL(this.ccdRotation ? rotationSolveWGSL(slid) : slid, this.rigidMarginFraction);
    const module = d.createShaderModule({ code: unitsWGSL(code, this.units) });
    const layout = d.createPipelineLayout({ bindGroupLayouts: [this.solveLayout, this.passLayout] });
    const make = (entryPoint: string, m = module) => d.createComputePipeline({ label: entryPoint, layout, compute: { module: m, entryPoint } });
    const pipes: NativeSensorSolve = { primal: make('primal'), dual: make('dual'), primalSparse: make('primalSparse'), code };
    if (this.particles) pipes.primalParticles = make('primalParticles', d.createShaderModule({ code: unitsWGSL(this.particleCode(true), this.units) }));
    if (this.directPrimal) {
      pipes.primalDirect = make('primalDirect', d.createShaderModule({ code: unitsWGSL(code + DIRECT_PRIMAL_WGSL, this.units) }));
      if (this.particles) pipes.primalParticlesDirect = make('primalParticlesDirect', d.createShaderModule({ code: unitsWGSL(this.particleCode(true) + DIRECT_PRIMAL_PARTICLES_WGSL, this.units) }));
    }
    if (this.directDual) {
      pipes.dualDirect = make('dualDirect', d.createShaderModule({ code: unitsWGSL(code + DIRECT_DUAL_WGSL, this.units) }));
    }
    return pipes;
  }

  /**
   * Switch the built-in solve kernels to `code` (the same layouts and groups), with `hinge` saying
   * whether it holds the hinge rows (GpuSolver3D.enableHinges) and `swingTwist` the swing-twist
   * limit rows (GpuSolver3D.enableSwingTwist). With `native` (native sensors on) the
   * native-sensor variants are remade from the new code too, and with directPrimal the direct
   * variant (its own module, the new code with DIRECT_PRIMAL_WGSL). `strainLimit` (default: as the
   * stage has it) says whether `code` holds the strain-limit rows (GpuSolver3D.enableStrainLimits);
   * when it changes, primalParticles (and its direct variant) is remade with or without them; and
   * `bending` likewise for the bending elements' rows (GpuSolver3D.enableBending), `aero` for
   * the aero elements' (GpuSolver3D.enableAero; particle rows only), `damping` for the damping
   * rows (GpuSolver3D.enableDamping; particle rows only), `positionPrecision` for the
   * precision variant (GpuSolver3D: bending turns it on by default), `tet` for the tet rows and
   * `tetDamping` for their damping rows (GpuSolver3D.enableTetDamping), `mesh` for the vertex–triangle contact
   * rows (GpuSolver3D.setMeshContact; `code` then holds their dual update). Every
   * pipeline is made before any is adopted, so a failure leaves the stage as it was. Not for a
   * custom solve module.
   */
  recompile(code: string, hinge: boolean, native: boolean, swingTwist = this.swingTwist, strainLimit = this.strainLimit, bending = this.bending, aero = this.aero, damping = this.damping, positionPrecision = this.positionPrecision, tet = this.tet, tetDamping = this.tetDamping, mesh = this.mesh, rod = this.rod): void {
    if (this.custom) throw new Error('SolveStage3D: a custom solve module is not recompiled');
    const d = this.device;
    const module = this.jointModule(code);
    const solveLayout = d.createPipelineLayout({ bindGroupLayouts: [this.solveLayout, this.passLayout] });
    const integrateLayout = d.createPipelineLayout({ bindGroupLayouts: [this.integrateLayout, this.passLayout] });
    const make = (layout: GPUPipelineLayout, entryPoint: string) => d.createComputePipeline({ label: entryPoint, layout, compute: { module, entryPoint } });
    const warmStartJoints = make(solveLayout, 'warmStartJoints');
    const primal = make(solveLayout, 'primal');
    const dual = make(solveLayout, 'dual');
    const updateVelocities = make(solveLayout, 'updateVelocities');
    const primalSparse = make(solveLayout, 'primalSparse');
    const warmStartCode = this.warmStartVariant(code);
    const warmStartBodies = this.movingSupport || this.restStartRigid || this.restSupport || this.inertialParticles || this.gravityWarmStart
      ? d.createComputePipeline({ label: 'warmStartBodies', layout: integrateLayout, compute: { module: d.createShaderModule({ code: unitsWGSL(warmStartCode, this.units) }), entryPoint: 'warmStartBodies' } })
      : make(integrateLayout, 'warmStartBodies');
    const primalDirect = this.directPrimal ? d.createComputePipeline({ label: 'primalDirect', layout: solveLayout, compute: { module: d.createShaderModule({ code: unitsWGSL(code + DIRECT_PRIMAL_WGSL, this.units) }), entryPoint: 'primalDirect' } }) : null;
    const dualDirect = this.directDual ? d.createComputePipeline({ label: 'dualDirect', layout: solveLayout, compute: { module: d.createShaderModule({ code: unitsWGSL(code + DIRECT_DUAL_WGSL, this.units) }), entryPoint: 'dualDirect' } }) : null;
    const rodPasses = rod ? this.makeRodPasses(code) : null;
    const was = { hinge: this.hinge, swingTwist: this.swingTwist, strainLimit: this.strainLimit, bending: this.bending, aero: this.aero, damping: this.damping, positionPrecision: this.positionPrecision, tet: this.tet, tetDamping: this.tetDamping, mesh: this.mesh, rod: this.rod };
    const remakeParticles = this.particles && (strainLimit !== this.strainLimit || bending !== this.bending || aero !== this.aero || damping !== this.damping || positionPrecision !== this.positionPrecision || tet !== this.tet || tetDamping !== this.tetDamping || mesh !== this.mesh || rod !== this.rod);
    this.hinge = hinge;
    this.swingTwist = swingTwist;
    this.strainLimit = strainLimit;
    this.bending = bending;
    this.aero = aero;
    this.damping = damping;
    this.positionPrecision = positionPrecision;
    this.tet = tet;
    this.tetDamping = tetDamping;
    this.rod = rod;
    this.mesh = mesh;
    let pipes: NativeSensorSolve | null = null;
    let particles: PrimalPass | null = null;
    try {
      if (remakeParticles) {
        const particleModule = (extra: string) => d.createShaderModule({ code: unitsWGSL(this.particleCode(this.sensorProof) + extra, this.units) });
        particles = {
          pipeline: d.createComputePipeline({ label: 'primalParticles', layout: solveLayout, compute: { module: particleModule(''), entryPoint: 'primalParticles' } }),
          argsSlot: IA_PCOLOR,
          direct: this.directPrimal ? d.createComputePipeline({ label: 'primalParticlesDirect', layout: solveLayout, compute: { module: particleModule(DIRECT_PRIMAL_PARTICLES_WGSL), entryPoint: 'primalParticlesDirect' } }) : null,
        };
      }
      if (native) pipes = this.makeNativeSensorPipelines();
    } finally {
      if ((native && !pipes) || (remakeParticles && !particles)) {
        this.hinge = was.hinge;
        this.swingTwist = was.swingTwist;
        this.strainLimit = was.strainLimit;
        this.bending = was.bending;
        this.aero = was.aero;
        this.damping = was.damping;
        this.positionPrecision = was.positionPrecision;
        this.tet = was.tet;
        this.tetDamping = was.tetDamping;
        this.rod = was.rod;
        this.mesh = was.mesh;
      }
    }
    this.prePasses.find((p) => p.label === 'warmStartJoints')!.pipeline = warmStartJoints;
    this.prePasses.find((p) => p.label === 'warmStartBodies')!.pipeline = warmStartBodies;
    this.primalPasses[0] = { pipeline: primal, argsSlot: IA_COLOR, direct: primalDirect };
    if (particles) this.primalPasses[1] = particles;
    this.blockPrimal = null;
    this.dual = dual;
    this.dualCode = code;
    this.dualDirect = dualDirect;
    this.updateVelocities = updateVelocities;
    this.primalSparse = primalSparse;
    this.rodPasses = rodPasses;
    if (pipes) this.useNativeSensorPipelines(pipes);
  }

  useNativeSensorPipelines(pipes: NativeSensorSolve): void {
    this.primalPasses[0] = { pipeline: pipes.primal, argsSlot: IA_COLOR, direct: pipes.primalDirect ?? null };
    if (pipes.primalParticles) this.primalPasses[1] = { pipeline: pipes.primalParticles, argsSlot: IA_PCOLOR, direct: pipes.primalParticlesDirect ?? null };
    this.dual = pipes.dual;
    this.dualCode = pipes.code ?? null;
    this.dualDirect = pipes.dualDirect ?? null;
    this.primalSparse = pipes.primalSparse;
  }

  /** Specialize just the dual for hull sweeps or moving pairs.
   * A subsequent solve change (e.g. adding a hinge) replaces dual and dualCode
   * together. Split iterations derive both their variants from the new text. */
  useImpactPatches(): void {
    if (this.dual === this.impactDual || this.dualCode === null) return;
    const code = rigidSolveWGSL(impactDualWGSL(this.dualCode), this.rigidMarginFraction);
    const d = this.device;
    const module = d.createShaderModule({ code: unitsWGSL(code + (this.directDual ? DIRECT_DUAL_WGSL : ''), this.units) });
    const layout = d.createPipelineLayout({ bindGroupLayouts: [this.solveLayout, this.passLayout] });
    const make = (entryPoint: string) => d.createComputePipeline({ label: entryPoint, layout, compute: { module, entryPoint } });
    const dual = make('dual');
    const direct = this.directDual ? make('dualDirect') : null;
    this.dualCode = code;
    this.dual = this.impactDual = dual;
    this.dualDirect = direct;
  }

  /** The split-iteration duals for the current solve module, made once per module text (STE-3653). */
  private splitDualPipelines(): { particles: GPUComputePipeline; rigid: GPUComputePipeline } {
    const code = this.dualCode;
    if (code === null) throw new Error('SolveStage3D: split iterations need the built-in solve module');
    if (this.splitDuals?.code !== code) {
      const d = this.device;
      const module = d.createShaderModule({ code: unitsWGSL(code + SPLIT_DUAL_WGSL, this.units) });
      const layout = d.createPipelineLayout({ bindGroupLayouts: [this.solveLayout, this.passLayout] });
      const make = (entryPoint: string) => d.createComputePipeline({ label: entryPoint, layout, compute: { module, entryPoint } });
      this.splitDuals = { code, particles: make('dualParticleRows'), rigid: make('dualRigidRows') };
    }
    return this.splitDuals;
  }

  /** The solve groups over the storage's current buffers: `contacts[i]` and `manifolds[i]` are parity i's. */
  bind(contacts: [GPUBuffer, GPUBuffer], manifolds: [GPUBuffer, GPUBuffer]): void {
    const s = this.storage;
    this.restitution?.bind(s, contacts, manifolds);
    this.groups = [0, 1].map((i) =>
      this.device.createBindGroup({
        layout: this.solveLayout,
        entries: [s.paramsBuffer, s.bodyBuffer, s.jointBuffer, s.infoBuffer, contacts[i], s.adjBuffer!, s.colorBuffer, s.counterBuffer, manifolds[i]].map((buffer, binding) => ({ binding, resource: { buffer } })),
      }),
    ) as [GPUBindGroup, GPUBindGroup];
    if (this.movingSupport || this.restSupport || this.gravityWarmStart) {
      const groups = [0, 1].map((i) =>
        this.device.createBindGroup({
          label: 'integrate 3d moving support',
          layout: this.integrateLayout,
          entries: [
            { binding: 0, resource: { buffer: s.paramsBuffer } },
            { binding: 1, resource: { buffer: s.bodyBuffer } },
            ...(this.gravityWarmStart ? [
              { binding: 2, resource: { buffer: s.jointBuffer } },
              { binding: 3, resource: { buffer: s.infoBuffer } },
            ] : []),
            { binding: 5, resource: { buffer: s.adjBuffer! } },
            { binding: 8, resource: { buffer: manifolds[i] } },
            ...(this.restSupport || this.gravityWarmStart ? [{ binding: 4, resource: { buffer: contacts[i] } }] : []),
            { binding: BODY_AUX_BINDING, resource: { buffer: s.auxBuffer } },
          ],
        }),
      ) as [GPUBindGroup, GPUBindGroup];
      this.prePasses.find((p) => p.label === 'warmStartBodies')!.parityGroups = groups;
      if (this.gravityWarmStart) this.prePasses.find((p) => p.label === 'gravityWarmStart')!.parityGroups = groups;
    }
  }

  /** A fixed plan's pass constants: the group and the upload memory for every entry, made once. */
  fixPass(entries: number): void {
    this.passGroup = this.makePassGroup();
    this.passData = new ArrayBuffer(entries * PASS_STRIDE);
    this.passU32 = new Uint32Array(this.passData);
    this.passF32 = new Float32Array(this.passData);
  }

  private makePassGroup(): GPUBindGroup {
    return this.device.createBindGroup({ layout: this.passLayout, entries: [{ binding: 0, resource: { buffer: this.storage.passBuffer!, size: 16 } }] });
  }

  /**
   * One entry per colour, shared by every iteration (all use the same alpha). With `blocks` (the block primal), an
   * entry per block colour follows the dual's: its blocks' start in place of the colour, and the colours a block
   * sweeps in the third word.
   */
  writePassConstants(alpha: number, colorCap: number, blocks: BlockPasses | null = null): void {
    const entries = colorCap + 1 + (blocks ? blocks.starts.length : 0);
    if (entries > this.storage.passEntries || !this.passGroup) {
      this.storage.allocatePass(entries);
      this.passAlpha = NaN;
      this.passGroup = this.makePassGroup();
    }
    const key = blocks ? `${blocks.key}:${colorCap}` : '';
    if (this.passAlpha === alpha && this.passBlocks === key) return;
    const bytes = this.storage.passEntries * PASS_STRIDE;
    if (bytes > this.passData.byteLength) {
      this.passData = new ArrayBuffer(bytes);
      this.passU32 = new Uint32Array(this.passData);
      this.passF32 = new Float32Array(this.passData);
    }
    // Every entry uploaded is rewritten, and only its first two words are ever set
    const u32 = this.passU32;
    const f32 = this.passF32;
    for (let col = 0; col < this.storage.passEntries; col++) {
      const w = (col * PASS_STRIDE) / 4;
      u32[w] = col;
      f32[w + 1] = alpha;
      u32[w + 2] = 0;
    }
    for (let k = 0; blocks && k < blocks.starts.length; k++) {
      const w = ((colorCap + 1 + k) * PASS_STRIDE) / 4;
      u32[w] = blocks.starts[k];
      u32[w + 2] = blocks.colors;
    }
    this.device.queue.writeBuffer(this.storage.passBuffer!, 0, this.passData, 0, bytes);
    this.passAlpha = alpha;
    this.passBlocks = key;
  }

  /** The block primal's pipeline (the particle module with BLOCK_PRIMAL_PARTICLES_WGSL appended), made on first use. */
  prepareBlockPrimal(): GPUComputePipeline {
    if (!this.particles || this.custom) throw new Error('SolveStage3D: the block primal needs the built-in particle module');
    this.blockPrimal ??= this.device.createComputePipeline({
      label: 'primalParticlesBlocks',
      layout: this.device.createPipelineLayout({ bindGroupLayouts: [this.solveLayout, this.passLayout] }),
      compute: { module: this.device.createShaderModule({ code: unitsWGSL(this.particleCode(this.sensorProof) + BLOCK_PRIMAL_PARTICLES_WGSL, this.units) }), entryPoint: 'primalParticlesBlocks' },
    });
    return this.blockPrimal;
  }

  /** Bind pass-constant entry `entry` (group 1 at a dynamic offset). */
  private setPass(pass: GPUComputePassEncoder, entry: number): void {
    this.passOffset[0] = entry * PASS_STRIDE;
    pass.setBindGroup(1, this.passGroup!, this.passOffset, 0, 1);
  }

  /**
   * The whole solve: the pre-passes, then per iteration the primal passes per colour (the dense
   * colours, then the sparse tail when `sparseTail`) and the dual, then the velocity update.
   * Positional state only, so a step allocates nothing here.
   */
  encode(pass: GPUComputePassEncoder, s: SolveInput): void {
    const solveGroup = this.groups[s.parity];
    pass.setBindGroup(0, solveGroup);
    this.setPass(pass, 0);
    for (const p of this.prePasses) {
      const x = p.workgroups(s);
      if (x === null) continue;
      pass.setPipeline(p.pipeline!);
      // A pass with its own group 0 (warmStartBodies' integrate group): its pass entry follows it,
      // and the full solve group and entry 0 are bound again before anything else runs, so primal
      // (any iteration count), dual and updateVelocities never see it.
      if (p.rebind) {
        const group = p.parityGroups ? p.parityGroups[s.parity] : p.group;
        if (group) pass.setBindGroup(0, group);
        this.setPass(pass, 0);
      }
      pass.dispatchWorkgroups(x);
      if (p.rebind) {
        pass.setBindGroup(0, solveGroup);
        this.setPass(pass, 0);
      }
    }
    const primals = this.primalPasses;
    const direct = s.direct;
    // D2: the rigid primal (pass 0) and the rigid-only sparse tail are left out
    const first = s.rigidPrimal || primals.length < 2 ? 0 : 1;
    const dense = s.sparseTail ? SPARSE_COLOR_START : s.colorCap;
    // Split counts (STE-3653) in a solver with particle passes and a rigid primal; otherwise one count, as before
    const split = s.particleIterations !== s.iterations && primals.length > 1 && first === 0;
    const total = split ? Math.max(s.iterations, s.particleIterations) : s.iterations;
    const splitDuals = split ? this.splitDualPipelines() : null;
    for (let it = 0; it < total; it++) {
      const rigid = !split || it < s.iterations;
      const particles = !split || it < s.particleIterations;
      // This iteration's primal passes: [from, to)
      const from = rigid ? first : 1;
      const to = particles ? primals.length : 1;
      // Static colours and the block primal encode their own primal; otherwise the colours one by one
      const done = (s.exact || s.blocks !== null) && this.encodeStaticPrimal(pass, s, from, to, particles);
      let bound = direct ? primals[from].direct! : primals[from].pipeline;
      if (!done) pass.setPipeline(bound);
      for (let col = 0; !done && col < dense; col++) {
        this.setPass(pass, col);
        for (let p = from; p < to; p++) {
          const primal = primals[p];
          const pipeline = direct ? primal.direct! : primal.pipeline;
          if (pipeline !== bound) {
            bound = pipeline;
            pass.setPipeline(bound);
          }
          if (direct) pass.dispatchWorkgroups(direct[p * MAX_COLORS + col]);
          else pass.dispatchWorkgroupsIndirect(this.storage.argsBuffer, (primal.argsSlot + 3 * col) * 4);
        }
      }
      if (s.sparseTail) {
        if (s.rigidPrimal && rigid) {
          pass.setPipeline(this.primalSparse!);
          pass.dispatchWorkgroupsIndirect(this.storage.argsBuffer, ARGS_WORDS * 4);
        }
        // The tail is rigid-only: the other kinds' parts of its colours follow, colour by colour
        for (let col = SPARSE_COLOR_START; particles && primals.length > 1 && col < s.colorCap; col++) {
          this.setPass(pass, col);
          for (let p = 1; p < primals.length; p++) {
            pass.setPipeline(direct ? primals[p].direct! : primals[p].pipeline);
            if (direct) pass.dispatchWorkgroups(direct[p * MAX_COLORS + col]);
            else pass.dispatchWorkgroupsIndirect(this.storage.argsBuffer, (primals[p].argsSlot + 3 * col) * 4);
          }
        }
      }
      this.setPass(pass, s.colorCap);
      if (splitDuals && !(rigid && particles)) {
        // One kind moved this iteration: only the rows it moved a body of
        pass.setPipeline(rigid ? splitDuals.rigid : splitDuals.particles);
        pass.dispatchWorkgroupsIndirect(this.storage.argsBuffer, IA_CONSTRAINTS * 4);
      } else if (s.dualWorkgroups !== null && this.dualDirect) {
        pass.setPipeline(this.dualDirect);
        pass.dispatchWorkgroups(s.dualWorkgroups);
      } else {
        pass.setPipeline(this.dual);
        pass.dispatchWorkgroupsIndirect(this.storage.argsBuffer, IA_CONSTRAINTS * 4);
      }
      // Rods (./wgsl-rod.ts): the orientations, after an iteration that moved the particles
      if (this.rodPasses && particles && s.jointCount > 0) {
        for (const p of this.rodPasses) {
          pass.setPipeline(p);
          pass.dispatchWorkgroups(groups(s.jointCount));
        }
      }
    }
    const impacts = this.restitution?.active ? this.restitution : null;
    if (impacts) {
      impacts.encode(pass, s.parity, s.bodyCount, true);
      pass.setBindGroup(0, solveGroup);
      this.setPass(pass, 0);
    }
    pass.setPipeline(this.updateVelocities);
    pass.dispatchWorkgroups(groups(s.bodyCount));
    impacts?.encode(pass, s.parity, s.bodyCount, false);
  }

  /**
   * An iteration's primal passes [from, to) while the colouring is frozen (GpuSolverOptions.staticColors). Block
   * primal: every colour of the particles in one dispatch per block colour (no rigid primal: no body has mass).
   * Otherwise the colours' direct dispatches with the frozen colouring's own counts, so an empty colour encodes
   * nothing, neither its pass constant nor its dispatch. False: nothing encoded (no direct counts).
   */
  private encodeStaticPrimal(pass: GPUComputePassEncoder, s: SolveInput, from: number, to: number, particles: boolean): boolean {
    if (s.blocks) {
      if (!particles) return true;
      pass.setPipeline(this.prepareBlockPrimal());
      for (let k = 0; k < s.blocks.length; k++) {
        this.setPass(pass, s.colorCap + 1 + k);
        pass.dispatchWorkgroups(s.blocks[k]);
      }
      return true;
    }
    const direct = s.direct;
    if (!direct) return false;
    let bound: GPUComputePipeline | null = null;
    for (let col = 0; col < s.colorCap; col++) {
      let entry = false;
      for (let p = from; p < to; p++) {
        const x = direct[p * MAX_COLORS + col];
        if (x === 0) continue;
        if (!entry) {
          this.setPass(pass, col);
          entry = true;
        }
        const pipeline = this.primalPasses[p].direct!;
        if (pipeline !== bound) {
          bound = pipeline;
          pass.setPipeline(bound);
        }
        pass.dispatchWorkgroups(x);
      }
    }
    return true;
  }

  /** Forget what a failed or destroyed solver must not reuse: the lazily made world-anchor pipeline. */
  release(): void {
    this.restitution?.destroy();
    this.prePasses.find((p) => p.label === 'prepareWorldAnchors')!.pipeline = null;
  }
}
