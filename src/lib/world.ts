import { createStrands, validateStrandDt, type StrandGroup, type StrandOptions, type StrandSet } from './strands.ts';
import { checkWorldAnchorPolicy, checkWorldAnchorCoordinates, worldAnchorFloor, type WorldAnchorPolicy } from '../avbd3d/gpu/world-anchor-policy.ts';
import type { SdfBroadphaseOptions } from '../avbd3d/gpu/sdf-broadphase.ts';
import type { SdfCollisionBridge } from '../avbd3d/gpu/sdf-bridge.ts';
// three-avbd's world: rigid boxes and spheres, and joints between them, simulated on the GPU by
// the AVBD solver (../avbd3d/gpu). Bodies and joints are handles; the world batches what they
// add, change and remove into the solver before its next step, and reads poses back on request
// (a readback is an async buffer copy, so it's never implicit). With a renderer, the bodies
// live in a buffer Three.js draws from directly (BodyMesh): no copies, no readback to draw.

import * as THREE from 'three/webgpu';
import { releaseStorageAttribute } from './storage.ts';
import { bodyFields, copyBodyPatch, observedField, assignBodyPatch, type BodyField, type BodyPatch } from './body-commands.ts';
import { composeCompound, compoundGiven, placeCompound, type CompoundGiven, type CompoundPart } from './compound.ts';
import { checkBodyMaterial, checkTetMaterial, checkBodySize, checkContactMargin, checkDamping, checkDelta, checkDt, checkEffectiveDamping, checkEffectiveGravity, checkGravity, checkGravityScale, checkContactForceThreshold, checkIterations, checkHalfLength, checkMaxSubsteps, checkMinContactImpulse, checkParticleContactDistance, checkCcd, CCD_SWEEP, checkRadius, checkSensor, type BodyDamping, type DampingOptions } from './world-validation.ts';
import { deviceCapabilities, worldCapabilities, checkRequiredHulls, type WorldCapabilities } from './capabilities.ts';
import { BodyReset } from '../avbd3d/gpu/body-reset.ts';
import { BodyDisabledError, BodyLifecycleError, UnsupportedLifecycleError, checkEnabled, resetBodyPatch } from './lifecycle.ts';
import { BodyMover } from '../avbd3d/gpu/body-mover.ts';
import { B_ANGVEL, B_INERTIAL_POS, B_POS, B_ROT, B_SIZE, B_VEL, BODY_FLOATS, BODY_DISABLED, BODY_COLD } from '../avbd3d/gpu/layout.ts';
import { InitialPipelines } from '../core/initial-pipelines.ts';
import { COLOR_WG } from '../core/gpu-layout.ts';
import { decodeHinge, decodeJoint, decodeSlider, decodeSwingTwist, type HingeState, type JointState, type SliderState, type SwingTwistState } from '../avbd3d/gpu/joints.ts';
import { checkJointTuning } from '../avbd3d/gpu/wgsl-joint-tuning.ts';
import { checkStability } from '../avbd3d/gpu/wgsl-stability.ts';
import { checkDeepContacts, type DeepContacts } from '../avbd3d/gpu/wgsl-deep-contacts.ts';
import { checkRigidMarginFraction } from '../avbd3d/gpu/wgsl-rigid-margin.ts';
import { checkParticleMarginFraction, checkParticlePairMarginFraction } from '../avbd3d/gpu/wgsl-particle-margin.ts';
import { chainRest } from '../avbd3d/ref/rod.ts';
import { checkBreakBend, checkHingeLimits, checkHingeMotor, checkHingeServo, checkTorqueThresholds, checkRayleighDamping, checkSliderDrive, checkSliderLimits, checkStrainLimit, checkSwingLimit, GpuSolver3D, worldPipelines, gpuParams3D, unitParams3D, unitRotation, type GpuCounters3D, type GpuSleep3D, type GpuStepOptions, type HingeServo, type HingeSpec, type SliderDrive } from '../avbd3d/gpu/solver.ts';
import { checkSleepParams } from '../avbd3d/gpu/sleeping.ts';
import { checkUnits, unitScale, type WorldUnits } from '../avbd3d/gpu/units.ts';
import { defaultSleep, type SleepParams } from '../avbd3d/ref/sleep.ts';
import { Particle, PENALTY_MAX, Rigid } from '../avbd3d/ref/body.ts';
import { Capsule } from '../avbd3d/ref/capsule.ts';
import { Compound, compoundShape, type CompoundShape } from '../avbd3d/ref/compound.ts';
import { Solver } from '../avbd3d/ref/solver.ts';
import { QuadraticBending } from '../avbd3d/ref/bending.ts';
import { snhParameters, TetElement } from '../avbd3d/ref/tet.ts';
import { swingTwistFrame } from '../avbd3d/ref/swing-twist.ts';
import { convexHull, geometryBody, hull, type HullShape, sphere } from '../avbd3d/shapes.ts';
import { DEFAULT_ROUND_SEGMENTS, roundShape } from '../avbd3d/hull.ts';
import { cookTriangleMesh, type CookReport } from '../queries/mesh-cook.ts';
import { heightfieldRecordVec4s, meshRecordVec4s, packHeightfieldRecord, packMeshRecord } from '../avbd3d/gpu/geometry-buffer.ts';
import { HEIGHTFIELD_U16_QUANTUM, prepareHeightfield } from '../queries/heightfield.ts';
import { checkHeightfieldOptions, heightfieldColumnsDepth, heightfieldInfo, type HeightfieldInfo, type HeightfieldOptions } from './heightfield.ts';
import { sceneAssetHash } from '../scene/asset-hash.ts';
import { checkStaticMeshOptions, staticMeshInput, staticMeshSize, type StaticMeshGeometry, type StaticMeshInfo, type StaticMeshOptions } from './static-mesh.ts';
import { BodyIds, RetiredBodies, assertOwner, sameReadStep, orderedEvents } from './identity.ts';
import { BEGIN, ContactWatch, END, FORCE, ImpactFilter } from './contacts.ts';
import { addImpulse, noPush, Pusher, type Pushes } from './push.ts';
import { makeRaycastWGSL, type Ray, Raycaster } from '../avbd3d/gpu/raycast.ts';
import { QuerySnapshot, checkSnapshotOptions, type QuerySnapshotOptions } from './query-snapshot.ts';
import { resolveFixedStorage, StorageCapacityError, type FixedStoragePlan, type WorldStorageOptions } from '../avbd3d/gpu/storage-budget.ts';
import { AnalyticField, type Field } from '../avbd3d/ref/sdf/shapes.ts';
import { snapshotSdfField } from '../avbd3d/gpu/sdf-snapshot.ts';
import type { CollisionParams } from '../avbd3d/ref/sdf/manifold.ts';
import { packMatrices, packPoses } from './target-poses.ts';
import { checkSnapshot, decodeSnapshot, encodeSnapshot, Fingerprint, SNAPSHOT_FORMAT, SNAPSHOT_VERSION, WorldSnapshotError, type JointSnapshot, type PushSnapshot, type SnapshotSection, type TargetsSnapshot, type WorldSnapshot, type WorldSnapshotState } from './snapshot.ts';
import { SkeletonBinding, type SkeletonBindingOptions } from './skeleton-binding.ts';
import { loadWorld, type SceneLoadOptions, type SceneWorld } from '../scene/world3d.ts';
import { describeWorld, WorldDescribeError, type DescribeOptions, type DescribeParts } from './describe.ts';
import type { SceneSpec3D } from '../scene/spec.ts';
import { checkRestitutionCombine, type RestitutionCombine } from '../avbd3d/ref/restitution.ts';
import { checkFrictionCombine, type FrictionCombine } from '../avbd3d/ref/friction-combine.ts';
import { buildCloth, type Cloth, type ClothOptions } from './cloth.ts';
import { AeroElements, Attachment, BendingElements, DistanceConstraints, ParticleSet, RodElements, Target, TargetGroup, TetElements, type RodOptions, type TetOptions, type AeroOptions, type AttachmentInfluence, type AttachOptions, type BendingOptions, type DistanceEnd, type DistanceOptions, type ParticleOptions, type PlacedEnd, type Skin, type TargetPose } from './particles.ts';

export type Vec3 = [number, number, number];
/** A unit quaternion, x y z w (as THREE.Quaternion's toArray). */
export type Quat = [number, number, number, number];

/** Experimental SDF in the body's COM/principal-axis frame; inertia and rendering stay caller-owned. */
export interface SdfBodyBinding { body: Body; field: Field; scale?: number; /** Field frame to body principal frame. */ rotation?: Quat }
export type StepOptions = GpuStepOptions;

export interface WorldOptions {
  /** Share the renderer's GPU device, so BodyMesh can draw the bodies with no copies. */
  renderer?: THREE.WebGPURenderer;
  /** Or a device of your own (headless: Node with Dawn, tests, workers). */
  device?: GPUDevice;
  /** Room for this many bodies at once (removed bodies' slots are reused). */
  maxBodies: number;
  /** Reject before World GPU allocations unless the supplied device supports true convex hull collisions. */
  requireHulls?: boolean;
  /** m/s², y-up by default. */
  gravity?: Vec3;
  /** Seconds per step. */
  dt?: number;
  /** Solver iterations per step: more is stiffer and costs more. */
  iterations?: number;
  /**
   * Target overlap of resting built-in contacts, in scene length units. Defaults to 0.01 m
   * scaled by `units.length`. An explicit value (finite as f32 and at least 0) is used as given.
   * By default a stack settles by about one margin per layer. With `gravityWarmStart`,
   * balanced boxes can touch without overlap. Particle margin fractions can reduce the overlap.
   * Speculative particle contacts and SDF contacts have separate distance settings.
   */
  contactMargin?: number;
  /**
   * Optional cap on resting overlap between boxes, spheres, capsules and convex hulls.
   * Use the smaller of contactMargin and this fraction of the smallest local bounding
   * box dimension of either body. For example, 0.005 permits 2.5 mm at a 0.5 m wall.
   * A positive normal f32 at most 1. Does not change detection distances or guarantee a
   * maximum penetration during impact. With massPenalty, a capped, loaded contact on a
   * fixed support also seeds its normal penalty from the previous load (see docs/API.md).
   * Requires built-in collision. Omit to keep the original margin.
   */
  rigidMarginFraction?: number;
  /** Contact events: pairs touching at once with a body that reports contacts (default 8192). */
  maxContactPairs?: number;
  /** Begin, end and force events kept together between readbacks; more are dropped (default 4096). */
  maxContactEvents?: number;
  /**
   * Solver storage: grows on demand (default), or `growth: 'fixed'` with explicit capacities,
   * checked against the device before anything is allocated and never grown afterwards (what
   * body pools need: three-avbd/pool). A fixed World stays on built-in standard collisions.
   * Adaptive `perBody` (opt-in): start pairs, manifolds, contacts and staged geometry manifolds at that many
   * a body slot, so a pour between yields is not held while storage grows (AdaptiveStoragePerBody).
   */
  storage?: WorldStorageOptions;
  /**
   * Room for this many particles at once (addParticles; default 0: none, and the World is exactly
   * a rigid one). Particles live in a region of the body buffer above `maxBodies`. Adaptive
   * storage and built-in collisions only (no SDF).
   */
  maxParticles?: number;
  /** Kinematic targets at once (addTarget; default 0: none). Adaptive storage only, no SDF. */
  maxTargets?: number;
  /**
   * Speculative contacts between particles and fixed or kinematic bodies (m; 2026-12-03, STE-3655,
   * docs/SKELETON_COUPLING_DESIGN.md §3.4): a particle within this distance of a fixed body's surface at
   * the start of a step gets a contact that pushes only once the gap closes during the step, so a fast
   * proxy (a bone's capsule, a swung box) cannot carry it through itself. Default 0: off, and the World
   * compiles what it did before. Needs `maxParticles`; also settable as `world.particleContactDistance`.
   */
  particleContactDistance?: number;
  /**
   * Continuous collision for fast rigid bodies (STE-3343, STE-4492). Above `minSpeed` in m/s, the engine
   * tests motion relative to fixed and kinematic colliders, including hulls, compound parts and terrain.
   * Contacts can be generated before the surfaces touch and push only if motion would close the gap.
   * Hull pairs and hulls against boxes use a linear sweep at their starting orientations by default.
   * Enable `ccdRotation` to sweep boxes, hulls, capsules and orbiting spheres through a turn.
   * Add `ccdDynamic` for two moving bodies.
   * Off by default. Change `world.ccd` at runtime (`null` or `minSpeed: 0` disables it). Once enabled,
   * the shader variants stay compiled. Requires the built-in collision system.
   * `true` is the recommended speed, a sweep of CCD_SWEEP (8 cm) a step: 0.08 / dt, 4.8 m/s at 1/60, following
   * `dt` when it changes. A snapshot restores only into a World with CCD on or off as the saved one had it.
   */
  ccd?: true | { minSpeed: number } | null;
  /**
   * Dispatch reductions (STE-3690). `directPrimal`: per-colour primal passes as direct dispatches sized from the
   * World's periodic counters readback, bit-identical to the indirect encoding; true by default (with `sleep` since
   * 2026-12-04, in every World since 2026-12-11), and `false` keeps the indirect encoding exactly; `skipRigidPrimal`
   * (default true since 2026-12-11, `false` encodes what the World did before): with
   * particles, no rigid primal while no rigid body has mass. Measured only on an M4 Max (Dawn);
   * unmeasured on the M1 and GTX 1080. See GpuSolverOptions.directPrimal / skipRigidPrimal.
   * `directDual`: with directPrimal, the dual as a direct dispatch too; default true (with `sleep` since 2026-12-04,
   * in every World since 2026-12-11), and `false` keeps the indirect dual (GpuSolverOptions.directDual).
   * `staticColors`, `blockPrimal`, `greedyColors` (2026-12-10, STE-3288; default false, with directPrimal and
   * particles, not with sleep): for a World whose particles touch only bodies without mass. `staticColors` freezes
   * the colouring while nothing changes it, so a step encodes no colouring pass and no empty colour; `greedyColors`
   * has the host colour the particles in slot order first (fewer colours on a lattice); `blockPrimal` solves the
   * particles one dispatch a block colour. The last two change the order particles are solved in, so results differ
   * from the default's. See GpuSolverOptions.staticColors / greedyColors / blockPrimal.
   */
  dispatch?: { directPrimal?: boolean; directDual?: boolean; skipRigidPrimal?: boolean; staticColors?: boolean; blockPrimal?: boolean; greedyColors?: boolean };
  /**
   * The contact overflow guard (default true, STE-3695): every step whose collision finds more than
   * contact storage holds is counted on the GPU, and on adaptive storage held (bodies and joints
   * left as found) until storage has grown, so no contact is lost. It costs a second copy of the
   * body buffer (160 bytes a body slot) and of the joint buffer, and a few dispatches a step.
   * false: no guard module, passes or copies (what a World made before it): an overflowing step is
   * solved with the records that fit, so bodies can sink into or pass through each other until
   * storage grows, and contactStorage counts nothing (overflowSteps and heldSteps are null).
   * Storage is still sized from the bodies added and grown from readbacks either way.
   * 'rewind' (the default on adaptive storage since 2026-12-04, lead decisions, STE-3729; with sleep too
   * since the ste-3729-sleep-rewind-default branch):
   * a held step also gives back the colours and contacts it left for the next step, so a run with held
   * steps repeats bit for bit, and a held step's contact penalties and λ do not carry over (under
   * 'hold', which records fit a held step depends on thread timing, the run diverges from it on, and
   * in rare runs the penalties held steps ramp throw bodies out: docs/FINDINGS.md 2026-12-04). Its
   * counters report the held step's contact counts where they are exact and a bound otherwise.
   * Refused with fixed storage. 'hold': the guard as it was before (bodies and joints restored only);
   * on fixed storage it counts, as true does. true: the default for the World's storage.
   */
  contactOverflowGuard?: boolean | 'hold' | 'rewind';
  /**
   * Opt-in joint tuning (STE-3697; absent: the World compiles exactly what it did). `alpha` in
   * [0, 1]: the error correction of joints and hinges (their limits and motors too) apart from
   * contacts', which keep 0.99: each step removes 1 − alpha of what was left open, and the error
   * a loaded joint rests at shrinks with it (0.9 halves the anchor separation of ragdolls landing).
   * `loadPenalty` >= 0: each step a hard joint's penalty starts at no less than loadPenalty·|λ|/(|g|
   * dt²), the mass it carried over dt² (a hinge carrying a 10× heavier body opens 1.2 mm instead of
   * 4.6 mm), but stiffer joints let limits and contacts give more on impact: for loaded
   * mechanisms, not ragdolls. Measured on an M4 Max only; docs/FINDINGS.md (2026-12-03, STE-3697).
   * `limitFloor` >= 0 (2026-12-04, STE-3702): a hinge limit's penalty starts each step at no less than
   * limitFloor times its lighter end's mass over dt² (a contact's floor, scaled), so a limit carrying a
   * ragdoll's weight does not give on impact; 0.25 held every box-ragdoll hinge on the stairs within 7° of
   * its limit (66° without), but capsule ragdolls settle slower (FINDINGS 2026-12-04 "A hinge limit gives
   * under its ragdoll's weight").
   * `alignHinges` (2026-12-04, STE-3745): a hinge's two off-axis rows are 0 only when its axes are aligned,
   * not also when they point opposite ways, so a hinge flipped at a hard landing is turned back (about 1% of
   * its error a step) instead of held flipped, where its angle and its limit mean nothing. Within 90° of
   * aligned the rows are the default's. 0 hinges flipped and 0 guard breaks on the ragdoll stairs, 24 runs
   * with and without exactSpin (docs/FINDINGS.md 2026-12-04 "Aligned hinges"). The stairs settle bound (2%
   * moving) is missed about as often with the option as without (12 and 8 of 24 with exactSpin, 14 and 14
   * by default; the mean share moving is the same in all four).
   * `holdYield` (2026-12-04, STE-3753): a plastic fixed joint (one with `yieldForce` or `yieldTorque`) that has
   * yielded in a step keeps carrying its yield for the rest of that step instead of unloading. Without it, a plastic
   * joint with a large torque arm (big bodies) gains energy under a sustained overload (a 0.2 t beam on a 1.2 m
   * block, held at 0.8 times its weight torque, spins where 1.13 rad is right) and over-bends a hit at 3 substeps
   * (docs/FINDINGS.md 2026-12-04, STE-3753). Joints that never yield are untouched.
   * `hardening` (h, 1/rad, finite, >= 0; 2026-12-05, STE-3664): a plastic fixed joint's yield grows with its bend,
   * yield·(1 + h·bend), so it has doubled at a bend of 1/h: pick h as 1 over the bend (rad) at which the joint should
   * carry twice its yield. A hit then bends less and a sustained overload stops sooner; a hit that tore at breakBend may
   * hold. 0 (or absent): perfectly plastic, the solve modules as they were. Use it with holdYield (docs/FINDINGS.md
   * 2026-12-05 "Hardening").
   * `initialPenalty` (N/m, 0 to 1e10; STE-3664, 2026-12-04): fixed and ball joints (not hinges, springs or
   * swing-twist limits) are placed with their pull rows at this penalty instead of the demo's 1 N/m, so a
   * load hanging on a joint made at rest is caught at once instead of falling for a few steps while the
   * penalty ramps; afterwards they decay and ramp as before, no stiffer than the ramp makes them. No
   * shader change (the solve modules are the default's). A collapsing building's wall courses fell 3 cm
   * on slack joints and the building came down at 10 iterations; 3e4 holds it at 10 to 20 iterations
   * (docs/FINDINGS.md 2026-12-04, STE-3664). Break forces tuned for the default start may need re-scaling.
   */
  joints?: { alpha?: number; loadPenalty?: number; limitFloor?: number; alignHinges?: boolean; holdYield?: boolean; hardening?: number; initialPenalty?: number };
  /**
   * Opt-in, default false (STE-3696; absent or false: the World compiles exactly what it did). The
   * solver then applies each body's principal moments about the body's own axes (R diag(I) Rᵀ at
   * the step-start rotation) and predicts rotations with an implicit gyroscopic term. Without it the
   * moments act about the world axes, as upstream avbd-demo3d does: right for cubes and spheres and
   * for any body still in its creation pose, wrong for a rotated long box, capsule, hull or compound
   * (a capsule on its side rolls at 0.466 m/s² down 10° where 1.155 is right). Bodies with three equal
   * moments are bit-identical either way. Measured on an M4 Max only; docs/API.md "Body-frame inertia".
   */
  bodyFrameInertia?: boolean;
  /**
   * Opt-in, default false (STE-3698; absent or false: the World compiles exactly what it did). Each
   * body's angular velocity is then read back as the exact inverse of the step's rotation update, so a
   * free spin keeps its rate. Without it, as upstream avbd-demo3d does, a body spinning at ω reads back
   * ω / √(1 + (ωh)²/4) each step and a free spin decays whatever the iteration count (to 0.926 of its
   * rate after 10 s at 2 rad/s and 60 Hz, 0.44 at 10 rad/s). Measured on an M4 Max only; docs/API.md "Exact spin".
   */
  exactSpin?: boolean;
  /**
   * Opt-in, default false (STE-3763, 2026-12-05; absent or false: the World compiles exactly what it did). A friction
   * row whose force the cone clamps drops back to its least stiffness (GpuSolverOptions.frictionPenaltyReset), so a
   * slide that starts from a resting contact, or a rider whose platform starts moving, slows at Coulomb's rate instead
   * of carrying a stiffness ramped in its first step (at 10 iterations such a slide ran 1.25× Coulomb's distance and the
   * rider's effective μ was 0.235 of 0.5). Measured on an M4 Max only; docs/API.md "Friction penalty reset".
   */
  frictionPenaltyReset?: boolean;
  /**
   * Opt-in, default false (STE-3763, 2026-12-06; absent or false: the World compiles exactly what it did). A friction
   * row whose force the cone clamps is made no stiffer than μ × its normal row (GpuSolverOptions.frictionPenaltyCap):
   * the slide and rider gains of `frictionPenaltyReset` without the bricks it throws out of walls hit by a ball. Not
   * together with `frictionPenaltyReset`. Measured on an M4 Max only; docs/API.md "Friction penalty cap".
   */
  frictionPenaltyCap?: boolean;
  /**
   * Opt-in, default false (STE-3787, 2026-12-29; absent or false: the World compiles exactly what it did). Friction
   * pulls straight against a slide at every heading (GpuSolverOptions.sharedFrictionPenalty). Without it a body sliding
   * at an angle to its contact's axes curves off its line: 8.6° for a box at 50 m/s, 5.6° at 3 m/s. How far a slide
   * runs is another matter (`frictionPenaltyCap`). Measured on an M4 Max only; docs/API.md "Shared friction penalty".
   */
  sharedFrictionPenalty?: boolean;
  /**
   * Help resting bodies grip immediately under load. A slow, sticking contact well inside its friction cone starts
   * the next step with tangential penalties of at least a quarter of the normal mass floor. Also enables
   * releaseSlidingAnchors so a slide can stop without springing back. Built-in GPU contacts and staged geometry
   * only (GpuSolverOptions.staticFrictionFloor). Default false.
   */
  staticFrictionFloor?: boolean;
  /**
   * Opt-in, default false (STE-3764, 2026-12-05; absent or false: the World compiles exactly what it did). A contact
   * whose friction was at its limit in the last step was sliding, so it gives up the anchors of where it rested
   * (GpuSolverOptions.releaseSlidingAnchors). Without it, a box pushed from rest that slides at the limit from its first
   * step (a light box at 30 Hz, any box pushed up a slope it rested on) is drawn back toward where it rested once it
   * stops: 0.35 m at 1/30 and 40 iterations, 0.11-0.22 m back down a 20° slope at 1/60. A contact held at or above
   * 0.999 of its friction limit counts as sliding. Box, sphere, hull, capsule, particle, mesh, heightfield and
   * compound contacts (mesh, heightfield and compound since 2026-12-05, STE-3764 slice 2); contacts made by SDF
   * collisions (enableSdfCollisions) keep their anchors as before. Measured on an M4 Max only; docs/API.md
   * "Release sliding anchors".
   */
  releaseSlidingAnchors?: boolean;
  /**
   * Opt-in, default 'geometric' (STE-3288, 2026-12-10; absent or 'geometric': the World compiles exactly what it did):
   * how a contact's friction comes from its two bodies' `friction` (a compound part's own for a part). 'geometric' is
   * sqrt(μa · μb), as before; 'min', 'max', 'average' ((μa + μb) / 2) and 'multiply' (μa · μb) are Rapier's combine
   * rules (GpuSolverOptions.frictionCombine). One rule for the whole World, fixed at creation; Rapier picks per pair.
   * Box, sphere, hull, capsule, particle, mesh, heightfield, compound, cloth self-contact and SDF contacts.
   * docs/API.md "Friction combine rule".
   */
  frictionCombine?: FrictionCombine;
  /** How the two bodies' restitution values combine at impact. Default 'average'. */
  restitutionCombine?: RestitutionCombine;
  /**
   * Opt-in, default false (STE-3767, 2026-12-05; absent or false: the World compiles exactly what it did). A contact is
   * stuck while its friction force is under 0.99 of its limit, however far it moved in the step
   * (GpuSolverOptions.stickByForce; the CPU reference's Solver.stickByForce). Without it a contact counts as stuck only
   * while it moved under 10 µm in the step, so a body that creeps faster than that is re-anchored every step and keeps
   * creeping (tipped tables on a heightfield). Contacts whose bit is clear also give up their anchors on the reuse path.
   * Every contact type the dual updates; SDF contacts (enableSdfCollisions) follow the bit through the SDF bridge's own
   * stick test. Measured on an M4 Max only; docs/API.md "Stick by force".
   */
  stickByForce?: boolean;
  /**
   * Opt-in, with `stickByForce` only, default absent (STE-3767, 2026-12-06; absent: a World with `stickByForce` compiles
   * exactly what it did). Metres. A contact whose anchors have come this far apart along the contact plane is not
   * stuck either, even with its friction force under the limit, and takes fresh anchors next step
   * (GpuSolverOptions.stickSlipLimit; the CPU reference's Solver.stickSlipLimit). Measured on an M4 Max only;
   * docs/API.md "Stick by force".
   */
  stickSlipLimit?: number;
  /**
   * Default true since 2026-12-08 (STE-3773, default change; it was opt-in from 2026-12-05, STE-3761). A body touching
   * a fixed body that is moving this step (moveTo, or a velocity given with `set`: a platform, a conveyor, a turntable)
   * is never started at rest (GpuSolverOptions.startAtRestMovingSupport, whose own default stays false). Without it a
   * body riding a platform that turns back can be left behind: slower than 0.1 m/s where the platform turns, it keeps
   * its speed while the platform turns away (docs/FINDINGS.md "A rider left behind on a reversing platform": 1.56 m
   * behind at 10 iterations, 0.086 m with it). `false` compiles exactly what the World did before 2026-12-08. It changes
   * nothing when `world.solver.params.startAtRest` is off. Measured on an M4 Max only; docs/API.md under `moveTo`.
   */
  startAtRestMovingSupport?: boolean;
  /**
   * Opt-in, default true: what the World did (STE-3773, 2026-12-06; absent or true: the World compiles exactly what it
   * did). The rest start: a dynamic body or particle slower than 0.1 m/s starts each step's solve from where it was
   * rather than from where its velocity and gravity would carry it, which keeps tall rigid stacks from pumping at
   * few iterations. It also holds a soft body up: a tet body or stiff cloth released from rest creeps down instead of
   * falling or sagging (docs/FINDINGS.md 2026-12-06 "Start at rest holds a soft body up"). `'rigid'` keeps the rule
   * for rigid bodies and never applies it to particles (GpuSolverOptions.startAtRestRigidOnly; only the warm start is
   * compiled anew); `false` turns it off for everything (`world.solver.params.startAtRest`, no shader change).
   * Measured on an M4 Max only; docs/API.md "Start at rest".
   */
  startAtRest?: boolean | 'rigid';
  /**
   * Opt-in, default false (STE-4395, 2026-12-29). The rest start applies only to a body its contacts hold up: one whose
   * contact forces of the last step carry at least half its weight (GpuSolverOptions.startAtRestHeldUp; only the warm
   * start is compiled anew). Without it every body slower than 0.1 m/s starts at rest, so boxes that touch each other
   * and have lost their support can hang in the air at steps shorter than 1/60 s or in gravity weaker than Earth's, and
   * an arm on joints topples late. It changes nothing with `startAtRest: false`. GPU only. Measured on an M4 Max only;
   * docs/API.md "Rest start only where held up".
   *
   * `'loose'` (2026-12-30) asks this only of bodies held by contacts alone. Cloth, ropes, soft bodies and anything on a
   * joint keep the default's rule, so what hangs still comes to rest; with `true` it swings on.
   */
  startAtRestHeldUp?: boolean | 'loose';
  /**
   * Seed normal forces in a resting column of boxes from the weight above each contact.
   * Up to 64 boxes with one flat, four-point contact per interface and a stationary base.
   * A box balanced at first contact can keep its height without using the `contactMargin` allowance.
   * Also balances the weight below each hard ball joint in an unbranched chain of up to
   * 64 resting rigid bodies. Each supported load must act through its joint along gravity.
   * A released chain starts with its common acceleration. A cut during a swing reduces the
   * previous force estimate in proportion to the remaining load. Built-in collision only.
   * Default false.
   */
  gravityWarmStart?: boolean;
  /**
   * Opt-in, default `'adaptive'`: what the World did (STE-3657, 2026-12-11; absent or `'adaptive'`: the World compiles
   * exactly what it did). Where each step's solve starts a particle: `'adaptive'` is VBD's guess, x + v·dt + w·g·dt², with
   * w the last step's acceleration along gravity as a fraction of g (0 for a particle at rest); `'inertial'` is the full
   * prediction, w = 1 (GpuSolverOptions.inertialParticleGuess; only the warm start is compiled anew). Rigid bodies keep
   * the adaptive guess. Held by stiff rows, a resting particle under the adaptive guess barely moves towards where
   * gravity would carry it: hair on rods neither sags nor returns after a shake (docs/RODS_DESIGN.md §8.12, §8.13).
   * GPU only. Measured on an M4 Max only; docs/API.md "Particle initial guess".
   */
  particleGuess?: 'adaptive' | 'inertial';
  /**
   * Opt-in, default false (STE-3757, 2026-12-05; absent or false: the World draws exactly what it did). BodyMesh then
   * draws each body at a blend of where it was at the start of the last step and where it is now, at `world.alpha`,
   * the share of a step `update` has carried over, so a World stepped below the display rate moves smoothly on screen.
   * The solver is unchanged; a body added between steps holds its own pose as its step-start pose (else the origin,
   * which only drawing reads). What is drawn is up to one step behind the physics (33 ms at 30 Hz); queries, picking
   * and poses read on the CPU are the steps' poses. Rigid bodies in BodyMesh only (not particles, cloth or tets).
   * On the step a body falls asleep it is drawn at its end pose (the sleep pass copies it into the step-start pose), up
   * to that step's motion early (5.55e-5 m seen; bodies are slow by then). A `set` snaps only the fields it sets: after
   * a position-only teleport the rotation still blends across that step's turn. A fixed body moved with moveTo is
   * blended as what rides on it is (its arrival keeps the step-start pose; 2026-12-05). With positionPrecision 'compensated' (set by default with bending or aero) the
   * step-start pose is the f32 part of the position only, and drawing with this option is not promised.
   * See docs/API.md "Drawing between steps".
   */
  interpolate?: boolean;
  /**
   * Opt-in, default false (STE-3748; absent or false: the World compiles exactly what it did). Colour compaction then
   * tests each body against its neighbours with a priority re-hashed every step, so a resting scene drops to about as
   * few colours as colouring it afresh would find, a little at a time and with no extra pass. Without it a resting
   * scene keeps the colours it had while it moved (a 34k jointed drop at rest: 30 colours against 10, its steps 0.73 of
   * the time with the option, GPU shared). The colour adaptation then keeps at least 8 Jones-Plassmann rounds. The same
   * every run. Measured on an M4 Max only; docs/API.md "Colour compaction".
   */
  rotatingCompaction?: boolean;
  /**
   * Opt-in, default false, with `bodyFrameInertia` only (STE-3696 follow-on; absent or false: the World compiles
   * exactly what it did). The gyroscopic term then predicts each turned body's spin by the implicit midpoint rule
   * instead of one step of implicit Euler, which damps a spin off a principal axis (a 1 x 2 x 3 box at 3 rad/s keeps
   * 0.90 of its angular momentum after 10 s at 60 Hz with exactSpin, 0.78 without). With it and exactSpin a free
   * body keeps its angular momentum and energy, and a T-handle flips at the right period. Measured on an M4 Max only;
   * docs/API.md "Gyroscopic midpoint".
   */
  gyroscopicMidpoint?: boolean;
  /**
   * Position precision (GpuSolverOptions.positionPrecision, docs/API.md "Position precision"). 'compensated' keeps
   * each dynamic body's position as its f32 plus the part below its ulp, so a stiff strip, sheet or resting stack
   * far from the origin settles as it does at the origin (f32 rounds away updates under half an ulp: 7.6 µm at
   * 100 m). No new buffer or dispatch; 7% to 10% a step on an M4 Max. 'f32' is plain f32 positions. Absent: 'f32'
   * until the World's first bending or aero element, then 'compensated' (bending 1 m from the origin otherwise stops
   * 16% short); a World without either compiles exactly what it did. 'displacement' keeps that part within a step
   * only; it is kept for comparison (docs/FINDINGS.md) and settles worse far out. With 'compensated' a
   * record's step-start pose (initialPos) holds the f32 part only, and `interpolate` with it is not promised
   * (2026-12-05, STE-3757).
   */
  positionPrecision?: 'compensated' | 'displacement' | 'f32';
  /**
   * Contact-stability variants of the solve (GpuSolverOptions.stability, docs/API.md "Update guard"; STE-3702).
   * `updateGuard: true`: a body whose solver update is not finite, moves it more than 1 km in one iteration or leaves
   * its rotation degenerate is put back where it was (a body's step prediction and a particle's update likewise), so a
   * launched body cannot turn the World's buffers non-finite. On by default since 2026-12-04 (STE-3702, layout.ts
   * BODY_UPDATE_GUARD); `updateGuard: false` compiles exactly what the World did before.
   * `trustRegion: { rotation, translation }`: each solver iteration turns a body at most `rotation` rad and moves it
   * at most `translation` times its bounding radius, which stops light, sharp bodies being launched from a crowd
   * (0.25 and 0.25 measured; docs/API.md "Trust region"). `contactPenaltyMass`: contact penalties capped at that many
   * times the lighter body's mass over dt² (measured, not recommended). Absent: the default (the update guard alone).
   * Measured on an M4 Max only.
   */
  stability?: { updateGuard?: boolean; trustRegion?: { rotation: number; translation: number }; contactPenaltyMass?: number };
  /**
   * On by default since 2026-12-04 (STE-3702, layout.ts HULL_VERTEX_CONTACTS; false: the World compiles exactly what
   * it did before). A hull's face contact
   * also keeps the other shape's vertices behind the face that the one clipped incident face leaves out, so an
   * irregular hull (one whose lowest vertices do not share a face) rests on all of them instead of sinking. Hulls
   * against boxes and hulls, and compound hull parts against bodies and parts (since 2026-12-04, STE-3343); not meshes
   * or heightfields. Measured on an M4 Max only; docs/API.md "Hulls".
   */
  hullVertexContacts?: boolean;
  /**
   * On by default since 2026-12-04 (STE-3730, layout.ts SOLID_HEIGHTFIELDS; false: the World compiles exactly what it
   * did before). A heightfield is solid below: its triangles let a box, hull, capsule or compound part go only once all
   * of it can be under the surface, instead of once its centre is past its smallest half extent (capped at 10 cm). A
   * part landing past that in one step (a thin leg at 3-7.5 m/s) is pushed back up instead of let go and carried
   * through the ground. Meshes and spheres are unchanged. Measured on an M4 Max only; docs/API.md "Heightfields".
   * 'columns' (opt-in, STE-3747): also, a box's, hull's, capsule's or sphere's vertices (a capsule's segment ends, a
   * sphere's centre; bodies and compound parts, not particles) under a heightfield triangle that made no contact take
   * its face, so a part partly or wholly under the ground is pushed back up; and addHeightfield's box reaches
   * heightfieldColumnsDepth (4 cells, at most 2 m) below the lowest sample, so a body wholly under is paired (one
   * deeper than that is lost, as before). docs/API.md "Heightfield columns".
   */
  solidHeightfields?: boolean | 'columns';
  /**
   * The broadphase grid's fine level (STE-3757; absent or 'largest': exactly what the World did). 'median' (opt-in):
   * the fine level takes bodies up to twice the median moving radius, instead of up to twice the movers' largest small
   * radius (with more than 64 larger movers, the largest left), so dozens of slabs among small pieces no longer put the
   * pieces in slab-sized cells (a building's collapse: collision 0.50× the default's GPU time, the step 0.82×). The
   * same pairs, contacts and bodies; only the grid's cells change, every module is the default's. Particles count in
   * the median, fixed bodies do not. Does nothing when there is no useful split (one size, or a few small bodies among
   * many large ones). Measured on an M4 Max, and on an M1 Pro by three-destruction (collision 0.55×, the step 0.85×;
   * docs/FINDINGS.md 2026-12-05, STE-3759); docs/API.md "Grid levels".
   */
  gridLevels?: 'largest' | 'median';
  /**
   * Opt-in deep-contact recovery (STE-3739, 2026-12-04; absent: the World compiles exactly what it did). A contact's
   * normal row corrects (1 − alpha) of its step-start depth a step, 1% at the step's 0.99: a part found 0.2 m deep
   * comes back out at 2 mm a step. `alpha` in [0, 1]: the stabilization of the depth past `depth` (m past the contact
   * margin, default 0.01), so resting contacts within `depth` are solved as before; `speed` (m/s): the correction a
   * normal row asks for in a step is at most speed·dt. The 3D reference's deepAlpha, deepDepth and depenetrationSpeed.
   * Measured on an M4 Max only; docs/API.md "Deep contacts".
   */
  deepContacts?: DeepContacts;
  /**
   * Opt-in, default false (STE-3762; absent or false: the World compiles exactly what it did). Every contact row's
   * lever arms at the step-start rotation, as a rolling contact's already are, instead of the current one: a box or
   * compound landing on an edge or a corner then keeps the rigid no-bounce answer instead of too much spin. Particle
   * contacts take it too (they have no reference counterpart). Not part of what a snapshot checks: a snapshot restores
   * into a World with either setting and continues with that World's. The 3D reference's Solver.stepStartArms.
   * Measured on an M4 Max only; docs/API.md "Step-start lever arms".
   */
  stepStartArms?: boolean;
  /**
   * How a colour holding pending bodies (ones the colouring left clashing) is solved (STE-3768). `'parallel'` (the
   * default since 2026-12-06): clashing rigid buckets of up to 256 bodies use ordered chunks. With triangle
   * self-contact compiled, clashing particle buckets of up to 256 do too. Larger buckets and other particle
   * modules can still race across workgroups and give different results on repeated runs. `'serial'` (the default until
   * 2026-12-06): one workgroup, chunk after chunk, repeatable, at a cost that grows with the colour's size (stalled
   * steps); pass it where a run must repeat bit for bit (a replay, a `save` / `restore` compared bit for bit).
   * With `particleCcd`, serial solves also keep GPU counter readback timing from changing the colour
   * budget. This can mean more ordered work during sustained contact.
   * `World.load` takes the same default (a spec records no solver setting): a loaded scene repeats only with 'serial' in
   * its options. A snapshot records the value and does not
   * check it (as `stepStartArms`): it restores into a World with either setting and continues with that World's.
   * Measured on an M4 Max only; docs/API.md "Clashing-colour fallback".
   */
  clashFallback?: 'serial' | 'parallel';
  /**
   * Follows `ccd` by default since 2026-12-06 (the owner's decision; opt-in before, STE-3746): with `ccd` on, the turn
   * check after the solve (which pushes a box's or hull's corners that a turn within the step took through a fixed
   * body back out) also takes dynamic compounds: every part's points against every pair the compound has with a fixed
   * body. `false` leaves compounds out of the turn check, as `ccd` ran before this default. No effect while `ccd` is
   * off (the default): the World then compiles and computes exactly what it did, whatever this is. Not part of what a
   * snapshot checks: a snapshot restores into a World with either setting and continues with that World's. Measured
   * on an M4 Max only; docs/API.md "CCD turn check for compounds".
   */
  ccdTurnCompounds?: boolean;
  /**
   * Extend `ccd` to pairs of moving rigid bodies (STE-3760, STE-4492). Uses relative travel for boxes,
   * spheres, capsules, hulls and compounds, including pairs of hull children. Particles have `particleCcd`.
   * Default false. Fixed at creation. Dormant while `ccd` is off. A snapshot does not check this setting.
   * See docs/API.md, “CCD between dynamic bodies”.
   */
  ccdDynamic?: boolean;
  /** Sweep boxes, convex hulls, capsules and spheres (including compound children) through the predicted
   * turn when tangential speed exceeds the CCD threshold. Requires enabled `ccd` to act.
   * Set `ccdDynamic` too for two moving bodies. Off by default. */
  ccdRotation?: boolean;
  /**
   * Opt-in, default false (STE-3760, 2026-12-06; GpuSolverOptions.ccdCapsuleTouchingFirst): with `ccd` on, capsules
   * rest less deep on meshes and heightfields. `ccd` tests each triangle with the capsule's radius grown by its pad, and
   * the open points that finds near the capsule's ends displaced a touching point between them; with this, for a
   * capsule padded by its turn rather than its speed, a touching point keeps its place. Capsule bodies and compounds'
   * capsule children. A capsule over the `ccd` speed is unchanged, so what `ccd` stops still stops. No effect while
   * `ccd` is off: the World then compiles and computes exactly what it did. Not part of what a snapshot checks.
   * Measured on an M4 Max only; docs/API.md "CCD capsule slot rule".
   */
  ccdCapsuleTouchingFirst?: boolean;
  /**
   * Opt-in, default false (STE-3760, 2026-12-08; GpuSolverOptions.ccdInertOpenRows): with `ccd` on, a contact that `ccd`
   * makes before two bodies touch (a speculative contact, open at the step's start) adds no stiffness while it has no
   * force. Without it a heavy body falling fast onto a light one resting on the ground can leave bouncing (5.38 m/s
   * where it leaves at 1.70 without `ccd`). What `ccd` stops still stops. No effect while `ccd` is off (the solve
   * module is the variant's text, and computes what it did). Not part of what a snapshot checks. Measured on an M4 Max only;
   * docs/API.md "CCD: open rows without stiffness".
   */
  ccdInertOpenRows?: boolean;
  /**
   * Opt-in, absent by default (STE-3723; absent: the World compiles exactly what it did). A contact between a
   * particle and a rigid body rests at most this fraction of the particle's radius deep, instead of the World's
   * contact margin (by default 0.01 m, half a 1 cm cloth particle): a rigid body on cloth then sits on the particles instead
   * of in a bed of them, and a frictionless pull no longer drags it by the particles round its base. A number in
   * (0, 1]; every other pair keeps the contact margin. Needs `maxParticles`. Measured on an M4 Max only;
   * docs/API.md "Particle contact margin".
   */
  particleMarginFraction?: number;
  /**
   * Opt-in, absent by default (2026-12-04, STE-3658 D5 slice 3; absent: the World compiles exactly what it did). A
   * contact between two particles rests at most this fraction of the smaller radius deep, instead of the World's
   * contact margin (by default 0.01 m): every particle–particle pair in the World, colliding tet bodies' and self-colliding
   * cloth's alike. Tet bodies need it (`addTets({ collide })` does not set it): with particles of half a cell, two
   * bodies' particles rest 2r − margin apart, and a margin of 1 cm on 3.3 cm cells leaves that under a face's
   * centre-to-corner distance (cell/√2), so a particle can be pressed through the other body's face. A number in
   * (0, 1]. Needs `maxParticles`. Measured on an M4 Max only; docs/API.md "Tet contact".
   */
  particlePairMarginFraction?: number;
  /**
   * Opt-in, absent by default (2026-12-04, STE-3653; absent, or equal to `iterations`: the World compiles and
   * encodes exactly what it did). Iterations of the particle (cloth) solve a step, apart from `iterations`, which
   * then counts the rigid bodies' only: cloth that needs more iterations than the rigid bodies beside it (or
   * fewer) pays for them alone. One loop runs the larger count; an iteration past one kind's count solves the
   * other kind only, and updates only the constraints it moved a body of. A nonnegative integer; needs
   * `maxParticles`; also settable as `world.particleIterations` (null: as `iterations`). Not carried by
   * snapshots. Measured on an M4 Max only; docs/API.md "Particle iterations".
   */
  particleIterations?: number;
  /**
   * Opt-in, off by default (2026-12-04, STE-3728; off: the World compiles and allocates exactly what it did).
   * Speculative contacts for moving particle pairs: a pair with a dynamic particle (cloth against cloth of the same
   * or another self-colliding set, or a particle against a rigid body) whose relative travel this step is more than
   * half the particle's radius is found within that travel when closing, and its contacts push only if the step
   * would close the gap; so a fast pair meets a contact row during the step instead of passing it. Slower pairs,
   * and pairs already touching, are as without. A probe keeps up to 8 extra pairs by estimated time to contact
   * (ties by partner slot). Longer sweeps are cut short. `solver.readCounters()` counts both (particleCcdReachCapped,
   * particleCcdCapped). Needs `maxParticles`. Measured on an M4 Max only; docs/API.md "Particle CCD".
   *
   * 'particles' (opt-in): the same for a pair of two particles only (cloth against cloth under self-collision); a
   * particle and a rigid body are as without the option.
   */
  particleCcd?: boolean | 'particles';
  /**
   * Opt-in island sleeping (STE-3332, docs/SLEEPING_AND_DISPATCH_DESIGN.md §5; absent or false: the
   * World compiles and encodes exactly what it did). `true` is the recommended rule, defaultSleep();
   * or thresholds of your own (SleepParams: linear and angular speed limits, the time an island must
   * stay under them, and the S2b options). An island whose bodies all stay still that long falls
   * asleep whole: it is not integrated, collided or solved, and its poses do not change, until a
   * contact, a write, a joint, a push or a moving fixed body wakes it (Body.sleeping, Body.wake,
   * Body.allowSleep). Refused with fixed storage and SDF collisions. Measured on an M4 Max only.
   */
  sleep?: boolean | SleepParams;
  /**
   * Opt-in (STE-4434, 2026-12-30, docs/API.md "World units"): the scene's typical size, so that a scene behaves the same at
   * any size. The solver's fixed numbers (the least and largest contact stiffness and how fast it grows, the 1 cm contact
   * margin, the tolerances of contact points, the speeds under which a body rests, bounces or sleeps) suit bodies about a
   * metre across at the default density; with `units` they are scaled to yours.
   *
   * `length`: the width of a typical body, in the scene's own units (0.01 for blocks of a centimetre in a scene in metres;
   * 100 for blocks of a metre in a scene in centimetres). `mass`: a typical body's mass; by default length³, a body of the
   * default density, so give it when densities are far from 1 (kilograms per cubic metre make a 1 m block 1,000).
   * `time`: by default √(length · 9.81 / |gravity|), which is √length in Earth's gravity and 1 in a scene written in
   * centimetres with gravity 981. A smaller scene also moves faster for its size: scale `dt` by the same √length for equal steps.
   *
   * Values you give (a `contactMargin`, `ccd.minSpeed`, sleep thresholds of your own, stiffnesses) are taken as given.
   * Fixed for the World's life; gravity set later does not change `time`. Refused with SDF collisions. Absent: the World
   * compiles and runs exactly what it did.
   */
  units?: { length?: number; mass?: number; time?: number };
}

/** The World's sleep counts as of its last sleep readback (World.sleepStats, World.readSleep). */
export type SleepStats = Readonly<Omit<GpuSleep3D, 'states'>>;

/** WorldOptions.sleep as the solver takes it (null: off), checked; refused with fixed storage. */
function worldSleep(options: WorldOptions, units: WorldUnits | null): SleepParams | null {
  const s = options.sleep;
  if (s === undefined || s === false) return null;
  const rule = defaultSleep();
  const params = s !== true ? s : !units ? rule : {
    ...rule, linear: rule.linear * unitScale(units, 1, 0, -1), angular: rule.angular / units.time, time: rule.time * units.time,
    depth: rule.depth! * units.length, spinners: rule.spinners! / units.time,
  };
  checkSleepParams(params, 'World.create');
  if (options.storage?.growth === 'fixed') throw new Error("World.create: sleep is refused with storage.growth 'fixed' (fixed storage budgets no sleep state)");
  return params;
}

/**
 * WorldOptions.storage.perBody as the solver's starting capacities (GpuSolverOptions.capacity, null: absent), checked:
 * each count a positive finite number per body slot, rounded up over all the slots.
 */
function storagePerBody(options: WorldOptions): { pairs?: number; manifolds?: number; contacts?: number; staging?: number } | null {
  const storage = options.storage;
  if (storage?.growth !== 'adaptive' || storage.perBody === undefined) return null;
  const perBody: unknown = storage.perBody;
  if (perBody === null || typeof perBody !== 'object') throw new Error('World.create: storage.perBody must be an object');
  const slots = bodySlots(options.maxBodies, options.maxParticles ?? 0);
  const capacity: { pairs?: number; manifolds?: number; contacts?: number; staging?: number } = {};
  for (const key of ['pairs', 'manifolds', 'contacts', 'staged'] as const) {
    const n = storage.perBody[key];
    if (n === undefined) continue;
    if (typeof n !== 'number' || !Number.isFinite(n) || n <= 0) throw new Error(`World.create: storage.perBody.${key} must be a positive finite number`);
    capacity[key === 'staged' ? 'staging' : key] = Math.ceil(n * slots);
  }
  return capacity;
}

/** Body slots the buffer holds: `maxBodies`, and with particles room up to a multiple of 256, then the particle region. */
const bodySlots = (maxBodies: number, maxParticles: number): number => (maxParticles > 0 ? Math.ceil(maxBodies / COLOR_WG) * COLOR_WG + maxParticles : maxBodies);

/** A body's starting state: where it is, how it's turned, how it moves. */
export interface BodyState {
  position?: Vec3;
  rotation?: Quat;
  velocity?: Vec3;
  angularVelocity?: Vec3;
}

export interface BodyOptions extends BodyState {
  /** Retain this life and GPU state without integration, collisions or rays. Default true. */
  enabled?: boolean;
  /** Override geometric density integration: mass in kg and principal moments in kg m².
   * Body rotation and rendering must use this principal frame. Fixed bodies stay static. */
  massProperties?: { mass: number; moments: Vec3 };
  /** kg/m³ (a 1 m cube of density 1 weighs 1 kg). */
  density?: number;
  friction?: number;
  /** Normal rebound speed fraction in [0, 1], default 0. Built-in rigid contacts, adaptive storage. */
  restitution?: number;
  /** Never moves (the ground, walls): infinite mass. */
  fixed?: boolean;
  /**
   * Collision groups (bitmasks, 32 groups): the groups it's in, and the groups it collides with.
   * Two bodies collide when each is in a group the other collides with. Default: in group 1,
   * colliding with every group.
   */
  group?: number;
  collidesWith?: number;
  /** Report when it starts and stops touching other bodies (World.onContact). */
  reportContacts?: boolean;
  /**
   * With reportContacts, the smallest begin impulse (N·s) delivered: a pair that begins touching
   * more softly is not reported, nor is its end. Default 0 (every begin). Filtered by the host as
   * events are delivered, so lost events still use room in maxContactEvents. Finite, at least 0.
   */
  minContactImpulse?: number;
  /** Report positive normal loads at or above this force (N) each solved step via World.onContactForce.
   * Independent of reportContacts. Either body can request the event. Default null (off).
   * Fixed storage must reserve storage.contactForces at creation. */
  contactForceThreshold?: number | null;
  /** Suppress collision response, retaining discrete contacts. Default false; reporting is independent. */
  sensor?: boolean;
  /**
   * Multiplier of the world's gravity for this body (dimensionless). Default 1; 0: no gravity;
   * negative: reversed. Finite as f32 within [-1000, 1000] (an API bound, not a stability claim),
   * and its product with the world's gravity must be finite as f32. Fixed and kinematic bodies
   * keep it but do not fall.
   */
  gravityScale?: number;
  /**
   * Velocity damping rates (1/s), each default 0: every step a dynamic body's incoming linear and
   * angular velocities are multiplied by exp(-rate × dt) before the step predicts its motion.
   * Phenomenological decay, not a drag or fluid model. Finite as f32 within [0, 1000] (an API
   * bound, not a stability claim), and rate × dt must be finite as f32. Fixed and kinematic bodies
   * keep it but are not damped.
   */
  damping?: DampingOptions;
}

export interface BoxOptions extends BodyOptions {
  /** Full widths along the box's own axes (m). */
  size: Vec3;
}

export interface SphereOptions extends BodyOptions {
  radius: number;
}

/**
 * A capsule (STE-3340): the points within `radius` of a segment along the body's local y axis, from
 * -halfLength to +halfLength (0: a sphere's shape, still collided as a capsule). Its size is its
 * bounding box, [2 radius, 2 (halfLength + radius), 2 radius]; mass and inertia are a solid cylinder's
 * with two hemispherical caps.
 */
export interface CapsuleOptions extends BodyOptions {
  radius: number;
  halfLength: number;
}

/**
 * A faceted cylinder (STE-3288): a convex hull of two regular `segments`-gons (3 to 16, default 16: two rings are
 * the 32-vertex hull limit) of circumradius `radius`, along the body's local y from -halfHeight to +halfHeight, as
 * three.js CylinderGeometry. It is a hull in every way (World.addCylinder): mass and inertia are the prism's own,
 * and it inherits the hull limits. `position` is its centre (its centre of mass) and `rotation` stays its own.
 */
export interface CylinderOptions extends BodyOptions {
  radius: number;
  halfHeight: number;
  segments?: number;
  /**
   * Smooth finite-width tread on boxes, convex hulls, other rolling cylinders, static meshes and
   * heightfields, including compound parts (default false). Caps, sphere and capsule pairs,
   * scene queries and mass properties keep the faceted hull.
   * Requires native hull collisions (World.hullsEnabled).
   */
  rolling?: boolean;
}

/**
 * A faceted cone (STE-3288): a convex hull of a regular `segments`-gon base (3 to 31, default 16) of circumradius
 * `radius` at local y = -halfHeight and its apex at +halfHeight, as three.js ConeGeometry. A hull in every way
 * (World.addCone): mass and inertia are the pyramid's own. `position` places the middle of its height, as for the
 * three.js geometry; the body then sits at its centre of mass, halfHeight / 2 lower along its axis, with `rotation`.
 */
export interface ConeOptions extends BodyOptions {
  radius: number;
  halfHeight: number;
  segments?: number;
}

/**
 * A convex hull: of `points` (x, y, z each: a mesh's vertices, say), or a `shape` made once with
 * convexHull and shared by many bodies. `position` and `rotation` place the points' own frame (as
 * you'd place the mesh they came from); the body itself sits at the hull's centre of mass, turned
 * to its principal axes (its `position` and `rotation` from then on).
 */
export interface HullOptions extends BodyOptions {
  points?: ArrayLike<number>;
  shape?: HullShape;
}

/**
 * A compound body (STE-3341, docs/WORLD_COLLIDERS_DESIGN.md §3, §7.3): up to 16 box, sphere, capsule and
 * hull `parts`, each with a pose in the compound's own frame (`position` and `rotation` place that
 * frame, as for a hull) and optionally its own density and friction. Mass, centre of mass and inertia
 * are composed from the parts (overlaps count twice); `massProperties` overrides mass and moments only.
 * Hull parts collide as hulls on every device, including against capsules (STE-4440, `World.addCompound`).
 */
export interface CompoundOptions extends BodyOptions {
  parts: CompoundPart[];
}

/** Where a ray first meets a body. */
export interface RayHit {
  /** The original body at submission, possibly since removed/disabled. Check alive/enabled before acting. */
  body: Body | null;
  /** How far along the ray (m): 0 when it starts inside the body. */
  distance: number;
  point: Vec3;
  /** The surface's outward normal there (against the ray when it starts inside). */
  normal: Vec3;
}

export interface RaycastOptions {
  /** Default: as far as it goes. */
  maxDistance?: number;
  /** Bodies it passes through (at most 16: the caster's own, say). */
  ignore?: Body[];
  /** Only bodies in these collision groups (a bitmask). Default: all. */
  collidesWith?: number;
}

export interface JointOptions {
  /** Where the joint holds, in each body's own frame (m). */
  anchorA?: Vec3;
  anchorB?: Vec3;
  /**
   * 'fixed' (the default): the bodies hold together as one. 'ball': they hold together at the
   * anchors but turn freely about them (ball and socket). 'hinge': they hold together at the
   * anchors and turn about one axis only (`axisA`), within `limits` if given, driven by `motor` if
   * given (a door, a wheel, an elbow). A hinge needs the built-in solve shaders and the standard
   * collision backend (SDF collisions refuse it); it neither yields nor bends. 'slider' (STE-3339,
   * 2026-12-29): b's anchor slides along the line through a's anchor along `axisA` and b does not turn
   * against a, within `limits` if given, driven by `motor` if given (a lift, a piston, a drawer; with a
   * soft position motor a suspension strut). It needs what a hinge does. A 'ball' joint may have
   * swing-twist limits (`swingTwist`).
   */
  type?: 'fixed' | 'ball' | 'hinge' | 'slider';
  /**
   * A ball joint's swing-twist limits (STE-3697): a cone the twist axis may swing in and a range it
   * may twist about it, from the rest pose (`rest`, default 'current': as the bodies are when
   * added). Needs the built-in solve shaders and the standard collision backend (SDF collisions
   * refuse it), as a hinge. Refused on other joint types.
   */
  swingTwist?: SwingTwistLimits;
  /**
   * A hinge's or slider's axis in a's frame (any length but 0). Required for those, refused otherwise.
   */
  axisA?: Vec3;
  /**
   * A hinge's axis in b's frame. Default: where a's axis lies in b's frame at the angle-0 pose
   * (`rest`), so the bodies keep the turn they have. Given, the angle-0 pose is turned the least
   * that takes b's axis onto a's, and the bodies are pulled into line from the first step.
   */
  axisB?: Vec3;
  /**
   * A hinge's angle limits [lower, upper] (rad, from its angle-0 pose, b turning about the axis
   * the right-handed way counted up): each inside (-π, π), lower <= upper (equal: locked), or
   * -Infinity / Infinity for no limit on that side. Hard one-sided stops; `Joint.atLimit` says
   * when one acts. Outside the range `addJoint` throws. A slider's are how far b's anchor may slide from
   * a's (m, along the axis counted up): any distances, lower <= upper. A hard position motor sent past one holds the
   * slide at it.
   */
  limits?: [number, number];
  /**
   * A hinge's motor: `{ type: 'velocity', speed, maxTorque }` turns b relative to a about the axis
   * at `speed` (rad/s) with at most `maxTorque` (N·m, above 0); `Joint.setMotor` changes it later.
   * `{ type: 'position', targetAngle, maxTorque, stiffness?, damping? }` (STE-3338, 2026-12-04) holds
   * the hinge angle at `targetAngle` (rad, as `Joint.angle`: unwrapped, it counts turns) with at most
   * `maxTorque`: hard (no stiffness) it aims at the target every step; with `stiffness` (N·m/rad,
   * above 0) and `damping` (N·m·s/rad, at least 0) it is a PD servo, -k(θ - target) - d·θ̇, capped.
   * A slider's: `{ type: 'velocity', speed, maxForce }` (m/s, N) or `{ type: 'position', targetPosition,
   * maxForce, stiffness?, damping? }` (m, N, N/m, N·s/m), hard or a spring and damper likewise.
   */
  motor?: HingeMotor | SliderMotor | null;
  /**
   * The force that breaks the joint, at least 0: it limits the angular force of its angle lock
   * (the number `Joint.force.angular` says: the torque over its torque arm), as in the paper, or
   * with `breakOnPull` its pull too. None: it never breaks.
   *
   * On a joint that yields (`yieldForce`) a breakForce above the yield only catches a sudden jump
   * of its torque: a joint that gives is cut back to its yield every iteration, so a load that
   * keeps bending it never asks more than that, and a joint set up so (finite `breakForce` above
   * `yieldForce`, no `breakOnPull`, no `breakBend`) warns once. To have a sustained overload tear
   * a plastic joint, use `breakBend` (how far it has bent) or `breakOnPull`.
   */
  breakForce?: number;
  /**
   * Also break on the joint's pull: `breakForce` then limits |λ_lin| as well, the force holding
   * its two anchors together, in **newtons** (a 1 kg box hanging from it pulls 9.81). It is one
   * number for both: choose it for the pull (a joint carrying a weight is what this is for), and
   * the angular force then breaks the joint at that same value.
   *
   * On a fixed joint with a torque threshold (`yieldTorque` or `breakTorque`, STE-3338, 2026-12-04),
   * `breakForce` is the pull alone, in newtons, whatever size the bodies are, and the torques keep
   * their own units: such a joint bends at `yieldTorque`, tears once bent past `breakBend`, breaks at
   * `breakTorque` (if given) and tears on a pull of `breakForce`. The first such joint compiles a
   * variant of the solve shaders (a joint without one runs the shaders it did).
   */
  breakOnPull?: boolean;
  /**
   * The turn a fixed joint holds between its bodies: b's orientation in a's frame (x, y, z, w),
   * (for a hinge: its angle-0 pose; for a ball joint with `swingTwist`: its pose with no swing and
   * no twist, default 'current'),
   * so it holds b = a·rest, whatever frames the bodies have. Default: none, the bodies'
   * rotations held equal (which twists two bodies placed turned apart until they match).
   *
   * 'current' takes the turn the bodies have as the world knows it: their rotations as of the
   * last readback (`await world.read()`), or as set since (when added, `Body.set`). It does not
   * look at the GPU, so **the bodies must not have moved since that readback**: after steps
   * they may have fallen and turned, and the joint would hold the turn they had at the readback.
   * Read first, or add the joint before the bodies move.
   */
  rest?: Quat | 'current';
  /**
   * A fixed joint that bends: past this angular force (measured as `breakForce` is, so below it)
   * the joint gives, carries no more than this, and keeps the bend: a hinge that stays bent once
   * the load is gone, a beam that sags under a weight for good. None: it never yields. A joint
   * that gives is cut back every iteration, so `breakForce` on its torque seldom sees more than
   * this: to have a heavy load tear it too, add `breakBend` or `breakOnPull`.
   */
  yieldForce?: number;
  /**
   * How far a plastic joint may bend before it breaks (rad, 0 to π): the turn from the rest it
   * was made with to the one it holds now, which `Joint.bend` says. It is how a sustained
   * overload tears a joint that yields, which `breakForce` can't (see there): a load that keeps
   * bending it takes it past the limit, and it breaks then (a lighter one bends it less, and it
   * holds). A bend is at most π, so a larger limit could never be reached and `addJoint` throws
   * for it. Needs `yieldForce`: a joint that can't give can't bend. None (or Infinity): it never
   * breaks on its bend.
   */
  breakBend?: number;
  /**
   * Opt-in (STE-3338, 2026-12-04): the break threshold as a **torque** (N·m, at least 0), the same for
   * any body size. `breakForce` is |λ_ang|, the torque over the joint's torque arm (|size_a + size_b|²),
   * so one number means a different torque on bigger bodies; this one is divided by the arm when the
   * joint is placed, and the joint breaks when its angle lock (a hinge's off-axis and limit rows, a
   * ball joint's swing-twist limits) carries this torque. Not with `breakForce` (the same limit), nor
   * on a ball joint without `swingTwist` (no angle lock, no torque). With `breakOnPull`: only on a
   * fixed joint, with `breakForce` as the pull in newtons (see `breakOnPull`); a hinge's or ball
   * joint's record holds one threshold, so they refuse it.
   */
  breakTorque?: number;
  /**
   * Opt-in (STE-3338): `yieldForce` as a torque (N·m, at least 0), divided by the torque arm when the
   * joint is placed: the fixed joint gives past this torque. Not with `yieldForce`, nor with a
   * `breakForce` alone (mixed units: give `breakTorque`); with `breakOnPull` the `breakForce` is the
   * pull in newtons (see `breakOnPull`). `breakBend` takes it as it takes `yieldForce`.
   */
  yieldTorque?: number;
}

/**
 * A ball joint's swing-twist limits (JointOptions.swingTwist), angles in radians from the rest pose.
 * At least one of `swing` and `twist`.
 */
export interface SwingTwistLimits {
  /** The twist axis in a's frame (any length but 0): the cone's axis, and the axis b twists about. */
  axisA: Vec3;
  /**
   * The joint's y axis in a's frame (made perpendicular to `axisA`): the axis the first of two swing
   * half-angles limits turning about (the second, about z = axisA × y). Default: a perpendicular of
   * the solver's choosing (any will do for a circular cone).
   */
  swingAxisA?: Vec3;
  /**
   * The swing cone's half-angle (rad, in (0, π)): how far b's axis may tip from a's, any way; or
   * [about y, about z], an elliptical cone (each in (0, π)). None: swing is free.
   */
  swing?: number | [number, number];
  /**
   * The twist limits [lower, upper] (rad, b turning about the axis the right-handed way counted
   * up): each inside (-π, π), lower <= upper (equal: locked), or -Infinity / Infinity for none on that
   * side. Tracked across the ±π seam, as a hinge's angle. None: twist is free.
   */
  twist?: [number, number];
}

/** A ball joint's swing-twist limits as read back (Joint.swingTwist): normalized, the swing as two half-angles. */
export interface SwingTwistInfo {
  readonly axisA: Vec3;
  readonly swingAxisA: Vec3;
  readonly swing: readonly [number, number] | null;
  readonly twist: readonly [number, number] | null;
}

/** A hinge's motor (JointOptions.motor): a velocity motor, or (STE-3338) a position motor. */
export type HingeMotor = HingeVelocityMotor | HingePositionMotor;

/** A hinge's velocity motor. */
export interface HingeVelocityMotor {
  type: 'velocity';
  /** Target rate of the hinge angle (rad/s): b relative to a about the axis. */
  speed: number;
  /** The most torque it gives (N·m, above 0); stalled, it gives exactly this. */
  maxTorque: number;
}

/** A hinge's position motor (servo): holds the angle at `targetAngle`. */
export interface HingePositionMotor {
  type: 'position';
  /** The hinge angle it holds (rad, as Joint.angle: b relative to a about the axis, unwrapped). */
  targetAngle: number;
  /** The most torque it gives (N·m, above 0). */
  maxTorque: number;
  /** A PD servo's stiffness (N·m/rad, above 0). Left out: hard, the target held every step. */
  stiffness?: number;
  /** A PD servo's damping (N·m·s/rad, at least 0; needs a stiffness). */
  damping?: number;
}

/** A slider's motor (JointOptions.motor, STE-3339). */
export type SliderMotor = SliderVelocityMotor | SliderPositionMotor;

/** A slider's velocity motor. */
export interface SliderVelocityMotor {
  type: 'velocity';
  /** Target rate of the slide (m/s): b relative to a along the axis. */
  speed: number;
  /** The most force it gives (N, above 0); stalled, it gives exactly this. */
  maxForce: number;
}

/** A slider's position motor: holds the slide at `targetPosition`; with a stiffness, a spring and damper (a suspension strut). */
export interface SliderPositionMotor {
  type: 'position';
  /** The slide it holds (m, as Joint.position). Hard, it is kept inside the joint's limits; a spring may pull past them (a preload). */
  targetPosition: number;
  /** The most force it gives (N, above 0). */
  maxForce: number;
  /** A spring's stiffness (N/m, above 0). Left out: hard, the target held every step. */
  stiffness?: number;
  /** Its damping (N·s/m, at least 0; needs a stiffness). */
  damping?: number;
}

export interface SpringOptions {
  /** Where the spring is fixed on each body, in its own frame (m). */
  anchorA?: Vec3;
  anchorB?: Vec3;
  /** N/m. */
  stiffness: number;
  /** Its length at rest (m). Default: how far apart the anchors are when it's added. */
  rest?: number;
}

/**
 * Two bodies starting or stopping touching, one of them reporting contacts. A begin says where
 * (the contact points' average), the normal (from b towards a) and how hard: the normal impulse
 * of the step they met in (N·s; a landing's is about its mass times its speed).
 */
export interface ContactEvent {
  type: 'begin' | 'end';
  a: Body;
  b: Body;
  point: Vec3;
  normal: Vec3;
  impulse: number;
  /** The step it happened in (World.stepCount). */
  step: number;
}

/** One pair's solved normal load for one step. Forces use scene units (N with the default units). */
export interface ContactForceEvent {
  type: 'force';
  a: Body;
  b: Body;
  /** Sum of the compressive normal forces across all of this pair's patches. Excludes friction. */
  force: number;
  /** Vector sum of those forces on a, in world axes. The force on b is its negative. */
  forceOnA: Vec3;
  /** Force-weighted mean of the contact points on a, in world space. */
  point: Vec3;
  /** Normal load times this step's dt (N·s). Includes any speculative push in this step only. */
  impulse: number;
  step: number;
}

/** Steps between the solver's storage checks (contacts, pairs and colours grow as needed). */
const ADAPT_EVERY = 10;
/** Where removed bodies are parked, far from anything (a slot per body, so none overlap). */
const PARK = 1e5;

const DEFAULTS = { density: 1, friction: 0.5 };

/** q scaled to unit length. */
function normalised(q: ArrayLike<number>): Quat {
  const l = Math.hypot(q[0], q[1], q[2], q[3]) || 1;
  return [q[0] / l, q[1] / l, q[2] / l, q[3] / l];
}

/** The quaternion product a·b (b first, then a), x y z w. */
function multiply(a: ArrayLike<number>, b: ArrayLike<number>): Quat {
  return [
    a[3] * b[0] + a[0] * b[3] + a[1] * b[2] - a[2] * b[1],
    a[3] * b[1] - a[0] * b[2] + a[1] * b[3] + a[2] * b[0],
    a[3] * b[2] + a[0] * b[1] - a[1] * b[0] + a[2] * b[3],
    a[3] * b[3] - a[0] * b[0] - a[1] * b[1] - a[2] * b[2],
  ];
}

/** The turn from a to b, a⁻¹·b: the rest of a joint holding two bodies as they are. */
function relativeRotation(a: ArrayLike<number>, b: ArrayLike<number>): Quat {
  return normalised(multiply([-a[0], -a[1], -a[2], a[3]], b));
}

/** v turned by the unit quaternion q (x, y, z, w). */
function rotate(q: ArrayLike<number>, v: ArrayLike<number>): Vec3 {
  const [x, y, z, w] = [q[0], q[1], q[2], q[3]];
  // t = 2 (u × v); v + w t + u × t
  const t = [2 * (y * v[2] - z * v[1]), 2 * (z * v[0] - x * v[2]), 2 * (x * v[1] - y * v[0])];
  return [v[0] + w * t[0] + (y * t[2] - z * t[1]), v[1] + w * t[1] + (z * t[0] - x * t[2]), v[2] + w * t[2] + (x * t[1] - y * t[0])];
}

/** v scaled to unit length; throws (naming `what`) unless it is three finite numbers, not all zero. */
function unitVector(v: ArrayLike<number> | undefined, what: string): Vec3 {
  const l = v && v.length === 3 ? Math.hypot(v[0], v[1], v[2]) : NaN;
  if (!(l > 0) || !Number.isFinite(l)) throw new Error(`${what} is three finite numbers, not all zero`);
  return [v![0] / l, v![1] / l, v![2] / l];
}

/** The least turn taking unit vector u onto unit vector v (a half turn about some perpendicular when opposite). */
function shortestTurn(u: Vec3, v: Vec3): Quat {
  const c = [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]];
  const w = 1 + u[0] * v[0] + u[1] * v[1] + u[2] * v[2];
  if (w > 1e-9) return normalised([c[0], c[1], c[2], w]);
  const p = Math.abs(u[0]) < 0.9 ? [0, -u[2], u[1]] : [-u[1], u[0], 0];
  return normalised([p[0], p[1], p[2], 0]);
}

/** A copy of a hinge motor, checked (naming `what`): a velocity motor with a finite speed and a torque cap above 0, or a position motor. */
function checkMotor(motor: HingeMotor, what: string): HingeMotor {
  if (motor === null || typeof motor !== 'object') throw new Error(`${what}: a motor is { type: 'velocity', speed, maxTorque } or { type: 'position', targetAngle, maxTorque, stiffness?, damping? }`);
  if (motor.type === 'position') {
    checkHingeServo(motor, what);
    return { type: 'position', targetAngle: motor.targetAngle, maxTorque: motor.maxTorque, ...(motor.stiffness !== undefined ? { stiffness: motor.stiffness } : {}), ...(motor.damping !== undefined ? { damping: motor.damping } : {}) };
  }
  if (motor.type !== 'velocity') throw new Error(`${what}: a motor's type is 'velocity' or 'position', not '${String((motor as { type?: unknown }).type)}'`);
  checkHingeMotor(motor.speed, motor.maxTorque, what);
  return { type: 'velocity', speed: motor.speed, maxTorque: motor.maxTorque };
}

/** A copy of a slider motor, checked (naming `what`). */
function checkSliderMotor(motor: SliderMotor, what: string): SliderMotor {
  if (motor === null || typeof motor !== 'object') throw new Error(`${what}: a slider's motor is { type: 'velocity', speed, maxForce } or { type: 'position', targetPosition, maxForce, stiffness?, damping? }`);
  if (motor.type !== 'velocity' && motor.type !== 'position') throw new Error(`${what}: a motor's type is 'velocity' or 'position', not '${String((motor as { type?: unknown }).type)}'`);
  if ('maxTorque' in motor) throw new Error(`${what}: a slider's motor has a maxForce (N), not a maxTorque`);
  checkSliderDrive(sliderDrive(motor), what);
  if (motor.type === 'velocity') return { type: 'velocity', speed: motor.speed, maxForce: motor.maxForce };
  return { type: 'position', targetPosition: motor.targetPosition, maxForce: motor.maxForce, ...(motor.stiffness !== undefined ? { stiffness: motor.stiffness } : {}), ...(motor.damping !== undefined ? { damping: motor.damping } : {}) };
}

/** A slider's motor as GpuSolver3D's SliderSpec takes it. */
function sliderDrive(m: SliderMotor): SliderDrive {
  return m.type === 'position' ? { target: m.targetPosition, maxForce: m.maxForce, ...(m.stiffness !== undefined ? { stiffness: m.stiffness } : {}), ...(m.damping !== undefined ? { damping: m.damping } : {}) } : { speed: m.speed, maxForce: m.maxForce };
}

/** Throws unless JointOptions' torque thresholds (STE-3338) are at least 0 and not mixed with what they replace. */
/** WorldOptions.joints.initialPenalty, checked (0 when absent). */
function checkInitialPenalty(joints: WorldOptions['joints'], what: string, units: WorldUnits | null): number {
  const p = joints?.initialPenalty;
  if (p === undefined) return 0;
  const most = PENALTY_MAX * (units ? unitScale(units, 0, 1, -2) : 1);
  if (typeof p !== 'number' || !(p >= 0 && p <= most)) throw new Error(`${what}: joints.initialPenalty must be a penalty from 0 to ${most} (N/m), not ${String(p)}`);
  return p;
}

function checkTorqueOptions(o: JointOptions): void {
  if (pullApart(o)) {
    // breakForce is the pull alone, in newtons: the solver's breakPull, beside the torque thresholds
    if (!(o.breakForce! > 0)) throw new Error(`addJoint: breakForce with breakOnPull beside a torque threshold is the pull that breaks the joint, a force above 0 (N), not ${o.breakForce}`);
    checkTorqueThresholds({ yield: o.yieldForce, breakTorque: o.breakTorque, yieldTorque: o.yieldTorque }, 'addJoint');
    return;
  }
  checkTorqueThresholds({ fracture: o.breakForce, linear: o.breakOnPull, yield: o.yieldForce, breakTorque: o.breakTorque, yieldTorque: o.yieldTorque }, 'addJoint');
}

/**
 * Whether a fixed joint's breakForce is its pull alone (STE-3338, 2026-12-04): a finite `breakForce`
 * with `breakOnPull` beside a finite torque threshold (`yieldTorque` or `breakTorque`). The record's
 * fracture word then holds the torque threshold (or none) and the pull goes to a word of its own
 * (GpuSolver3D.appendJoints `breakPull`).
 */
function pullApart(o: { type?: string; swingTwist?: unknown; breakForce?: number; breakOnPull?: boolean; breakTorque?: number; yieldTorque?: number }): boolean {
  return (o.type ?? 'fixed') === 'fixed' && o.swingTwist == null && !!o.breakOnPull && (o.breakForce ?? Infinity) < Infinity && ((o.breakTorque ?? Infinity) < Infinity || (o.yieldTorque ?? Infinity) < Infinity);
}

/** A joint's break threshold as a solver spec takes it: a torque (N·m), a force, or none (the solver's default, never: the same word). */
function torqueSpec(j: Joint): { fracture?: number; breakTorque?: number } {
  return j.breakTorque < Infinity ? { breakTorque: j.breakTorque } : j.breakForce < Infinity ? { fracture: j.breakForce } : {};
}

/** A fixed or ball joint's break thresholds as appendJoints takes them: torqueSpec and `linear`, or with pullApart the pull on its own. */
function breakSpec(j: Joint): { fracture?: number; breakTorque?: number; breakPull?: number; linear: boolean } {
  if (!pullApart(j)) return { ...torqueSpec(j), linear: j.breakOnPull };
  return { ...(j.breakTorque < Infinity ? { breakTorque: j.breakTorque } : {}), breakPull: j.breakForce, linear: false };
}

/** A motor as GpuSolver3D's HingeSpec takes it. */
function motorSpec(m: HingeMotor): HingeSpec['motor'] {
  return m.type === 'position' ? { targetAngle: m.targetAngle, maxTorque: m.maxTorque, ...(m.stiffness !== undefined ? { stiffness: m.stiffness } : {}), ...(m.damping !== undefined ? { damping: m.damping } : {}) } : { speed: m.speed, maxTorque: m.maxTorque };
}

export interface ReadResult { step: number }

/**
 * Contact storage as of the World's last counters readback (`world.contactStorage`; the World
 * reads the counters every 10 steps on its own), or a fresh one (`await world.readContactStorage()`).
 */
export interface ContactStorageStats {
  readonly growth: 'adaptive' | 'fixed';
  /** Records each step can hold now: broadphase pairs, touching pairs (manifolds) and contact points. */
  readonly capacity: Readonly<{ pairs: number; manifolds: number; contacts: number }>;
  /**
   * What the step before that readback asked for (records that did not fit included), or null
   * before the first readback. A count past its capacity means records were left out that step.
   */
  readonly demand: Readonly<{ pairs: number; manifolds: number; contacts: number }> | null;
  /** Steps whose collision found more than storage held, since the World was made (null: contactOverflowGuard false). */
  readonly overflowSteps: number | null;
  /**
   * Of those, steps held (adaptive storage): bodies and joints were left as the step found them,
   * so no contact was lost and the simulation paused until storage grew. The rest (fixed storage,
   * SDF collisions) were solved with the records that fit: contacts were dropped. Null when
   * contactOverflowGuard is false.
   */
  readonly heldSteps: number | null;
  /** The step that readback followed (0: none yet). */
  readonly step: number;
}
/** A readback that landed: its step, and the first listener error its callbacks threw (if any). */
interface ReadOutcome { step: number; listenerError?: { error: unknown } }

/**
 * @internal A reservation of body slots (a BodyPool's): the indices it owns, which of them are
 * vacant, and the live bodies in the rest. Ordinary adds never take its slots.
 */
export interface Reservation {
  readonly capacity: number;
  readonly indices: readonly number[];
  readonly vacant: number[];
  readonly live: Set<Body>;
  /** The solver hull it pins for its leases, or null. */
  readonly hull: HullShape | null;
  /** Its template's gravity scale: World.gravity refuses a value its leases could not fall with. */
  readonly gravityScale: number;
  /** Its template's larger damping rate: World.dt refuses a step its leases could not decay over. */
  readonly dampingRate: number;
  readonly sensor: boolean;
  /** Retained even when every slot in the pool is vacant. */
  readonly contactForceThreshold: number | null;
  state: 'active' | 'disposed';
}

/** @internal Why World.reserveBodies could not reserve. */
export type ReserveFailure = 'capacity' | 'unsupported-backend' | 'resource-limit' | 'fixed-storage-required';

/** Why a heightfield refuses a move (a static mesh moves as any fixed body does, WC-11). */
const IMMOVABLE_HEIGHTFIELD = (what: string) => `${what}: heightfields are immovable: they never move, turn or take a velocity (a static mesh can: docs/WORLD_COLLIDERS_DESIGN.md §2 and WC-11)`;

/** A heightfield takes no pose and no nonzero velocity (Body.set, Body.reset): they never move. */
function assertMovable(body: Body, patch: BodyPatch, what: string): void {
  if (body.shape !== 'heightfield') return;
  const moving = (v?: number[]) => !!v && v.some((x) => x !== 0);
  if (patch.position || patch.rotation || moving(patch.velocity) || moving(patch.angularVelocity)) throw new Error(IMMOVABLE_HEIGHTFIELD(what));
}

export class Body {
  /** Nonzero lifetime identity in this World; never reused (1..0x7fffffff). */
  readonly id: number;
  readonly world: World;
  /** The body's slot in the GPU buffer (for custom shaders): stable for its life. */
  readonly index: number;
  readonly shape: 'box' | 'sphere' | 'hull' | 'capsule' | 'mesh' | 'heightfield' | 'compound';
  /** A static mesh's cook report and record (World.addStaticMesh), else null. */
  mesh: StaticMeshInfo | null = null;
  /** A heightfield's grid and record (World.addHeightfield), else null. */
  heightfield: HeightfieldInfo | null = null;
  /** @internal A mesh's or heightfield's asset id and the hash of its source arrays (their `asset` option), else null. */
  assetRef: Readonly<{ id: string; hash: string }> | null = null;
  /** @internal A compound's children (in its principal frame; one record the shape, shared by its bodies) and composed mass properties (World.addCompound), else null. */
  compound: { shape: CompoundShape; mass: number; moments: Vec3; given?: CompoundGiven } | null = null;
  /** A hull body's shape (its vertices and faces in the body's own frame). */
  readonly hull: HullShape | null;
  /** Full widths (a sphere's: its diameter on every axis; a hull's: its bounds on its principal axes; a capsule's: its bounding box, [2r, 2(h + r), 2r]). */
  readonly size: Vec3;
  readonly density: number;
  readonly massProperties?: Readonly<{ mass: number; moments: Readonly<Vec3> }>;
  readonly friction: number;
  readonly restitution: number;
  /** @internal */
  state: Required<BodyState>;
  /** @internal The world's write count when this body was last written. */
  written = 0;
  /** @internal Per-field assignments, so late reads can update other fields. */
  revisions: Record<BodyField, number> = { position: 0, rotation: 0, velocity: 0, angularVelocity: 0 };
  /** @internal The first step it's in. */
  addedAt = 0;
  private reports: boolean;
  private quietBelow: number;
  private forceThreshold: number | null;
  private senses: boolean;
  private scale: number;
  private dampingPair: BodyDamping;
  private groups: number;
  private mask: number;
  private isFixed: boolean;
  private isAlive = true;
  private sleepAllowed = true;
  /** @internal CPU desired state, never a cached GPU pose. */
  enabledState = true;
  /** @internal Last known own observation, frozen before parking/reuse. */
  frozen: Required<BodyState> | null = null;
  /** @internal The shape the solver collides it as (a pool's private copy for pooled hulls). */
  solverHull: HullShape | null;
  /** @internal The reservation (pool) its slot belongs to; never changes for this handle. */
  owner: Reservation | null = null;

  /** @internal Made by World.addBox / addSphere. */
  constructor(world: World, index: number, shape: 'box' | 'sphere' | 'hull' | 'capsule' | 'mesh' | 'heightfield' | 'compound', size: Vec3, options: BodyOptions, hullShape: HullShape | null = null) {
    if (options.massProperties) {
      const { mass, moments } = options.massProperties;
      if (!Array.isArray(moments) || moments.length !== 3 || ![mass, ...moments].every(v => Math.fround(v) > 0 && Number.isFinite(Math.fround(v)))) throw new Error('Mass and principal moments must be finite and positive');
      this.massProperties = Object.freeze({ mass, moments: Object.freeze([...moments] as Vec3) });
    }
    this.world = world;
    this.enabledState = options.enabled ?? true;
    this.id = world.allocateBodyId();
    this.index = index;
    this.shape = shape;
    this.hull = hullShape;
    this.solverHull = hullShape;
    this.size = size;
    this.density = options.density ?? DEFAULTS.density;
    this.friction = options.friction ?? DEFAULTS.friction;
    this.restitution = options.restitution ?? 0;
    this.isFixed = options.fixed ?? false;
    this.groups = options.group ?? 1;
    this.mask = options.collidesWith ?? 0xffffffff;
    this.reports = options.reportContacts ?? false;
    this.quietBelow = options.minContactImpulse ?? 0;
    this.forceThreshold = options.contactForceThreshold ?? null;
    this.senses = options.sensor ?? false;
    this.scale = options.gravityScale ?? 1;
    // A fresh frozen copy (World and BodyPool pass their own checked copies; nothing aliases it)
    this.dampingPair = Object.freeze({ linear: options.damping?.linear ?? 0, angular: options.damping?.angular ?? 0 });
    this.state = {
      position: options.position ?? [0, 0, 0],
      rotation: options.rotation ?? [0, 0, 0, 1],
      velocity: options.velocity ?? [0, 0, 0],
      angularVelocity: options.angularVelocity ?? [0, 0, 0],
    };
  }

  get enabled(): boolean { return this.alive && !this.world.isDestroyed && this.enabledState; }
  setEnabled(enabled: boolean): void { this.world.setEnabled(this, enabled); }
  reset(state: BodyState = {}): void { this.world.resetBody(this, state); }

  get fixed(): boolean {
    return this.isFixed;
  }
  /** A static mesh's cook report (what welding and cleaning removed, its edges and BVH), else null. */
  get cook(): Readonly<CookReport> | null {
    return this.mesh?.cook ?? null;
  }
  /**
   * The asset id a static mesh or heightfield was added with (their `asset` option) and the hash of its source
   * arrays (`sceneAssetHash`, computed when it was added): what `world.describe()` writes. Null otherwise.
   */
  get asset(): Readonly<{ id: string; hash: string }> | null {
    return this.assetRef;
  }
  /** Its mass, kg, from its size and density or its `massProperties`; 0 while it is fixed. */
  get mass(): number {
    return this.world.massOf(this).mass;
  }
  /** Its collision groups, and the groups it collides with (bitmasks). */
  get group(): number {
    return this.groups;
  }
  get collidesWith(): number {
    return this.mask;
  }

  /** Put it in other collision groups (from the next step). */
  setCollisionGroups(group: number, collidesWith: number = this.mask): void {
    this.world.assertLive('Body.setCollisionGroups');
    this.groups = group;
    this.mask = collidesWith;
    this.world.refilter(this);
  }
  /** Authored configuration, effective on the next submitted detecting step. */
  get sensor(): boolean { return this.senses; }
  setSensor(sensor: boolean): void {
    this.world.assertLive('Body.setSensor');
    checkSensor(sensor, 'Body.setSensor');
    if (sensor === this.senses) return;
    if (this.shape === 'mesh') throw new Error('Body.setSensor: static meshes are never sensors');
    if (this.shape === 'heightfield') throw new Error('Body.setSensor: heightfields are never sensors');
    if (this.shape === 'compound') throw new Error('Body.setSensor: a compound cannot be a sensor (docs/WORLD_COLLIDERS_DESIGN.md §4.4)');
    if (this.alive) this.world.prepareSensor(sensor, this.shape === 'hull');
    this.senses = sensor;
    this.world.reaux(this);
    this.world.rewatch(this);
  }
  /** Multiplier of the world's gravity for this body (BodyOptions.gravityScale). */
  get gravityScale(): number {
    return this.scale;
  }
  /**
   * Scale the world's gravity for this body, from the next step (contacts and warm starts are
   * kept). Throws RangeError, changing nothing, unless finite as f32 within [-1000, 1000] with a
   * finite product with the world's gravity.
   */
  setGravityScale(scale: number): void {
    this.world.assertLive('Body.setGravityScale');
    this.world.checkGravityScale(scale, 'Body.setGravityScale');
    this.scale = scale;
    this.world.reaux(this);
  }
  /** Its damping rates (BodyOptions.damping), 1/s: a frozen pair, never the object it was given. */
  get damping(): BodyDamping {
    return this.dampingPair;
  }
  /**
   * Set both damping rates, from the next step (contacts and warm starts are kept); allowed while
   * disabled, kept by reset. Throws, changing nothing, unless both are given, each finite as f32
   * within [0, 1000] 1/s with rate × dt finite as f32.
   */
  setDamping(damping: { linear: number; angular: number }): void {
    this.world.assertLive('Body.setDamping');
    this.dampingPair = this.world.checkDamping(damping, 'Body.setDamping', true);
    this.world.reaux(this);
  }
  /** Whether it reports its contacts (World.onContact), from the next step. */
  get reportContacts(): boolean {
    return this.reports;
  }
  set reportContacts(on: boolean) {
    this.world.assertLive('Body.reportContacts');
    this.reports = on;
    this.world.rewatch(this);
  }
  /**
   * The smallest begin impulse (N·s) its contact events deliver (BodyOptions.minContactImpulse),
   * from the next delivery. Throws RangeError, changing nothing, unless finite and at least 0.
   */
  get minContactImpulse(): number {
    return this.quietBelow;
  }
  set minContactImpulse(impulse: number) {
    this.world.assertLive('Body.minContactImpulse');
    this.quietBelow = checkMinContactImpulse(impulse, 'Body.minContactImpulse');
  }
  /** From the next step. Null turns reporting off. Already queued samples keep their original threshold. */
  get contactForceThreshold(): number | null { return this.forceThreshold; }
  set contactForceThreshold(value: number | null) {
    this.world.assertLive('Body.contactForceThreshold');
    const checked = checkContactForceThreshold(value, 'Body.contactForceThreshold');
    if (checked === this.forceThreshold) return;
    if (checked !== null) this.world.assertContactForces('Body.contactForceThreshold');
    this.forceThreshold = checked;
    this.world.rewatch(this);
  }
  get alive(): boolean {
    return this.isAlive;
  }

  /**
   * Whether it was asleep at the World's last sleep readback (every 10 steps, or World.readSleep):
   * the GPU's state as of that step, never a guess, so a body woken or written since still reads
   * true until the next one. False in a World made without `sleep`, and for a body added since.
   */
  get sleeping(): boolean {
    return this.world.sleepingOf(this);
  }

  /**
   * Whether it may fall asleep (default true). false keeps it, and so its island, awake (and wakes
   * them at the next step). Kept while it is disabled and across reset; without `sleep` it is kept
   * and has no effect.
   */
  get allowSleep(): boolean {
    return this.sleepAllowed;
  }
  set allowSleep(allow: boolean) {
    this.world.assertLive('Body.allowSleep');
    if (typeof allow !== 'boolean') throw new TypeError(`Body.allowSleep is true or false, not ${String(allow)}`);
    if (allow === this.sleepAllowed) return;
    this.sleepAllowed = allow;
    this.world.resleep(this);
  }

  /** Wake its island at the next step (queued like other commands). Without `sleep` nothing sleeps, and it does nothing. */
  wake(): void {
    this.world.assertLive('Body.wake');
    this.world.wakeBody(this);
  }

  /** As of the last readback (World.read), or as last set if set since. */
  get position(): Vec3 {
    return this.world.stateOf(this, B_POS, 3) as Vec3;
  }
  get rotation(): Quat {
    return this.world.stateOf(this, B_ROT, 4) as Quat;
  }
  get velocity(): Vec3 {
    return this.world.stateOf(this, B_VEL, 3) as Vec3;
  }
  get angularVelocity(): Vec3 {
    return this.world.stateOf(this, B_ANGVEL, 3) as Vec3;
  }

  /**
   * Move it, turn it or set it moving (from the next step). What's left out keeps its value
   * on the GPU. Its contacts start afresh.
   */
  set(state: BodyState): void {
    this.world.assertLive('Body.set');
    const patch = copyBodyPatch(state);
    if (!Object.keys(patch).length || !this.alive) return;
    assertMovable(this, patch, 'Body.set');
    this.world.write(this, patch);
  }

  /**
   * Move a fixed body (a platform, a door, a hand) to a new pose over the next update's steps:
   * it slides there, pushing and carrying what it touches (call it every frame to animate it).
   * A moving body is set there instead (set: its contacts start afresh). For a fixed body that
   * keeps moving (a conveyor, a turntable), set its velocity: set({ velocity, angularVelocity }).
   * A static mesh moves so too (its pose is its box centre's, as `position` reads); a heightfield never moves.
   */
  moveTo(position: Vec3, rotation?: Quat): void {
    this.world.assertLive('Body.moveTo');
    if (!this.isAlive) return;
    if (this.shape === 'heightfield') throw new Error(IMMOVABLE_HEIGHTFIELD('Body.moveTo'));
    if (!this.isFixed) return this.set({ position, rotation });
    if (!this.enabled) throw new BodyDisabledError();
    const patch = copyBodyPatch({ position, rotation });
    this.world.validateWorldAnchorBody(this, patch);
    this.world.move(this, patch.position as Vec3, patch.rotation as Quat | undefined);
  }

  /** @internal Where a moved fixed body is going (consumed only by simulation steps). */
  target: { position: Vec3; rotation?: Quat } | null = null;

  /** Pin it where it is (fixed) or let it go. */
  setFixed(fixed: boolean): void {
    this.world.assertLive('Body.setFixed');
    if (fixed === this.isFixed) return;
    if (this.shape === 'mesh') throw new Error('Body.setFixed: static meshes are fixed (dynamic meshes are not supported)');
    if (this.shape === 'heightfield') throw new Error('Body.setFixed: heightfields are fixed (dynamic heightfields are not supported)');
    if (!this.alive) return;
    this.world.validateWorldAnchorBody(this, {}, fixed);
    this.isFixed = fixed;
    this.world.write(this, { velocity: [0, 0, 0], angularVelocity: [0, 0, 0] }, true);
  }

  /** A push (N·s) at a point in the world (none: through its centre of mass), at the next step. */
  applyImpulse(impulse: Vec3, point?: Vec3): void {
    this.world.assertLive('Body.applyImpulse');
    if (this.isAlive) addImpulse(this.world.pushesOf(this, false), impulse, point);
  }

  /** A twist (N·m·s, about world axes through its centre of mass), at the next step. */
  applyAngularImpulse(impulse: Vec3): void {
    this.world.assertLive('Body.applyAngularImpulse');
    if (this.isAlive) this.world.pushesOf(this, false).moment.forEach((_, a, m) => (m[a] += impulse[a]));
  }

  /** A force (N) at a point in the world (none: through its centre of mass), every step until clearForces. */
  applyForce(force: Vec3, point?: Vec3): void {
    this.world.assertLive('Body.applyForce');
    if (this.isAlive) addImpulse(this.world.pushesOf(this, true), force, point);
  }

  /** A torque (N·m, about world axes through its centre of mass), every step until clearForces. */
  applyTorque(torque: Vec3): void {
    this.world.assertLive('Body.applyTorque');
    if (this.isAlive) this.world.pushesOf(this, true).moment.forEach((_, a, m) => (m[a] += torque[a]));
  }

  /** Stop the forces and torques applied to it. */
  clearForces(): void {
    this.world.assertLive('Body.clearForces');
    this.world.clearForces(this);
  }

  /** Take it out of the world, with its joints. Its slot is reused by later adds. */
  remove(): void {
    if (!this.isAlive) return;
    this.world.assertMutableTopology();
    this.isAlive = false;
    this.world.removeBody(this);
  }
}

/** A hard ball joint between an explicit world point and an explicit body-local point. */
export interface WorldJointOptions {
  anchorWorld: Vec3;
  anchorBody?: Vec3;
  /** Explicit current-error/inertial floor; legacy remains the default. Immutable per handle. */
  policy?: WorldAnchorPolicy;
}

function worldAnchor(value: Vec3, what: string): Vec3 {
  if (value == null || value.length !== 3) throw new TypeError(`${what}: anchor must have three finite f32 numbers`);
  const copy: Vec3 = [value[0], value[1], value[2]];
  if (!copy.every(x => typeof x === 'number' && Number.isFinite(Math.fround(x)))) throw new TypeError(`${what}: anchor must have three finite f32 numbers`);
  return copy;
}

/** Finite f32 numbers, `n` groups of `per` (n = -1: any whole number of groups), copied. */
function particleVectors(values: ArrayLike<number> | undefined, n: number, what: string, per = 3): Float32Array {
  if (values == null || typeof values.length !== 'number' || values.length % per || (n >= 0 && values.length !== n * per)) throw new TypeError(`${what}: ${per === 3 ? 'x, y, z' : 'one number'} per particle${n >= 0 ? ` (${n})` : ''}`);
  const out = new Float32Array(values.length);
  for (let k = 0; k < values.length; k++) {
    const v = values[k];
    if (!(typeof v === 'number' && Number.isFinite(Math.fround(v)))) throw new TypeError(`${what}: finite numbers (as f32)`);
    out[k] = v;
  }
  return out;
}

/** 'hard', or a stiffness (N/m) above 0 and finite as f32. */
function constraintStiffness(value: unknown, what: string, attachment: boolean): number | 'hard' {
  if (value === 'hard') return value;
  if (typeof value === 'number' && value > 0 && Number.isFinite(Math.fround(value))) return value;
  throw new RangeError(`${what}: stiffness is 'hard' or a finite stiffness above 0 (N/m)${attachment ? '' : ' (required)'}`);
}

/** The solver's stiffness: Infinity for hard. */
const stiffnessValue = (stiffness: number | 'hard'): number => (stiffness === 'hard' ? Infinity : stiffness);

const distanceBetween = (a: Vec3, b: Vec3): number => Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);

/** A pose checked and copied: position finite f32, rotation (default none) normalised. */
function targetPose(pose: TargetPose, what: string): { position: Vec3; rotation: Quat } {
  if (pose === null || typeof pose !== 'object') throw new TypeError(`${what}: a pose is { position, rotation? }`);
  let patch: BodyPatch;
  try {
    patch = copyBodyPatch({ position: pose.position, ...(pose.rotation !== undefined ? { rotation: pose.rotation } : {}) });
  } catch (error) {
    throw new TypeError(`${what}: ${(error as Error).message.replace('Invalid body ', 'invalid ')} (finite f32: position x, y, z; rotation x, y, z, w)`);
  }
  if (!patch.position) throw new TypeError(`${what}: a pose has a position`);
  return { position: patch.position as Vec3, rotation: (patch.rotation as Quat | undefined) ?? [0, 0, 0, 1] };
}

/** Whether `attach`'s `to` is a skin (an object with `targets`, not a Target, Body or point). */
const isSkin = (to: unknown): to is Skin => to !== null && typeof to === 'object' && !Array.isArray(to) && !(to instanceof Target) && !(to instanceof Body) && 'targets' in (to as object);

/** A skinned point: Σ wᵢ Tᵢ(localᵢ) at the targets' poses (`stepped`: as their records hold them when the next step starts). */
function skinPoint(targets: readonly Target[], influences: readonly AttachmentInfluence[]): Vec3 {
  const out: Vec3 = [0, 0, 0];
  for (const i of influences) {
    const p = transformPoint(targets[i.target].stepped, i.local);
    for (let c = 0; c < 3; c++) out[c] += i.weight * p[c];
  }
  return out;
}

/** A pose applied to a point in its frame. */
function transformPoint(pose: { position: Vec3; rotation: Quat }, local: Vec3): Vec3 {
  const r = rotate(pose.rotation, local);
  return [pose.position[0] + r[0], pose.position[1] + r[1], pose.position[2] + r[2]];
}

/** Nonbreaking world-point ball joint. Anchor getters report authored commands, not GPU observations. */
export class WorldJoint {
  readonly type = 'ball';
  private readonly selectedPolicy: WorldAnchorPolicy;
  readonly world: World;
  readonly body: Body;
  /** @internal Solver slot, owned by this handle alone. */
  slot = -1;
  private removed = false;
  private target: Vec3;
  private readonly local: Vec3;

  /** @internal Made by World.addWorldJoint. */
  constructor(world: World, body: Body, anchorWorld: Vec3, anchorBody: Vec3, policy: WorldAnchorPolicy = 'legacy') {
    this.world = world;
    this.body = body;
    this.selectedPolicy = policy;
    this.target = [...anchorWorld];
    this.local = [...anchorBody];
  }
  get policy(): WorldAnchorPolicy { return this.selectedPolicy; }
  get anchorWorld(): Vec3 { return [...this.target]; }
  get anchorBody(): Vec3 { return [...this.local]; }
  get holding(): boolean { return this.world.holdsWorldJoint(this); }
  get suspended(): boolean { return this.holding && !this.body.enabled; }

  /** Queue a target teleport; this can inject energy and supplies no target velocity. */
  setWorldAnchor(point: Vec3): void { this.world.retargetWorldJoint(this, point); }
  remove(): void {
    if (this.removed) return;
    this.world.assertLive('WorldJoint.remove');
    this.world.removeWorldJoint(this);
  }
  /** @internal Command bookkeeping, never a GPU observation. */
  setTarget(point: Vec3): void { this.target = point; }
  /** @internal Owner cleanup can run after device loss without public liveness checks. */
  markRemoved(): void { this.removed = true; }
}

/** What World makes a Joint from: a joint's options (with its rest turn worked out), or a spring's. */
interface JointInit {
  spring?: boolean;
  anchorA?: Vec3;
  anchorB?: Vec3;
  type?: 'fixed' | 'ball' | 'hinge' | 'slider';
  /** A hinge's or slider's axis in a's and b's frames (unit) and its limits. */
  axisA?: Vec3;
  axisB?: Vec3;
  limits?: [number, number];
  motor?: HingeMotor | SliderMotor | null;
  /** A ball joint's swing-twist limits, normalized, and its joint frame in a's frame. */
  swingTwist?: SwingTwistInfo;
  frame?: Quat;
  /** The swing axis addJoint was given (unit; World.describe writes it back), or none. */
  swingAxisGiven?: Vec3 | null;
  breakForce?: number;
  breakOnPull?: boolean;
  restRotation?: Quat;
  yieldForce?: number;
  breakBend?: number;
  breakTorque?: number;
  yieldTorque?: number;
  /** A fixed or ball joint's pull-row penalty as placed (WorldOptions.joints.initialPenalty; 0: none). */
  initialPenalty?: number;
  stiffness?: number;
  /** A spring's rest length. */
  restLength?: number;
}

export class Joint {
  readonly world: World;
  readonly a: Body;
  readonly b: Body;
  readonly type: 'fixed' | 'ball' | 'spring' | 'hinge' | 'slider';
  readonly anchorA: Vec3;
  readonly anchorB: Vec3;
  /** A hinge's or slider's axis in a's frame and in b's (unit); null for other joints. */
  readonly axisA: Vec3 | null;
  readonly axisB: Vec3 | null;
  /** A hinge's limits (rad) or a slider's (m); ±Infinity: none on that side; null for other joints. */
  readonly limits: readonly [number, number] | null;
  /** A ball joint's swing-twist limits (JointOptions.swingTwist), normalized; null for other joints. */
  readonly swingTwist: SwingTwistInfo | null;
  /** @internal The joint frame (x: the twist axis) in a's frame, of a ball joint with swing-twist limits. */
  readonly frame: Quat | null;
  /**
   * @internal The swing axis addJoint was given, scaled to unit length (null: none, the solver chose): what made
   * `frame`, which World.describe writes back so a load makes the same frame (`swingTwist.swingAxisA` is the
   * frame's y read back through it, which a second pass would move by a bit).
   */
  readonly swingAxisGiven: Vec3 | null;
  readonly breakForce: number;
  readonly breakOnPull: boolean;
  /** The turn a fixed joint holds when added (JointOptions.rest): b = a·restRotation. null: none. */
  readonly restRotation: Quat | null;
  /** The angular force past which a fixed joint yields (JointOptions.yieldForce). */
  readonly yieldForce: number;
  /** How far (rad) a plastic joint bends before it breaks (JointOptions.breakBend). */
  readonly breakBend: number;
  /** The torque (N·m) that breaks it (JointOptions.breakTorque, STE-3338); Infinity: none (breakForce, if any, limits it). */
  readonly breakTorque: number;
  /** The torque (N·m) past which a fixed joint yields (JointOptions.yieldTorque); Infinity: none. */
  readonly yieldTorque: number;
  /** The penalty (N/m) its pull rows were placed with (WorldOptions.joints.initialPenalty), 0 for none and for hinges, springs and swing-twist limits. */
  readonly initialPenalty: number;
  /** A spring's stiffness (N/m) and rest length (m). */
  readonly stiffness: number;
  readonly rest: number;
  /** @internal The solver's joint slot (-1 until the next step adds it). */
  slot = -1;
  /** @internal Its place in the order joints, distance constraints and attachments were made (World.describe). */
  readonly made: number;
  /**
   * @internal The order it was placed in the solver in (World.flush): 1 for the first joint. A
   * readback speaks only for the joints placed before it began: a later joint may sit in the slot
   * of one removed since, where the readback holds that joint's record.
   */
  placed = 0;
  private state: 'held' | 'broken' | 'removed' = 'held';
  private pull = 0;
  private torque = 0;
  private bent = 0;
  private drive: HingeMotor | SliderMotor | null = null;
  private readonly hingeState: HingeState = { angle: 0, angularVelocity: 0, atLimit: false, motorTorque: 0 };
  private readonly swingTwistState: SwingTwistState = { swing: 0, twist: 0, atLimit: false };
  private readonly sliderState: SliderState = { position: 0, velocity: 0, atLimit: false, motorForce: 0 };

  /** @internal Made by World.addJoint and addSpring. */
  constructor(world: World, a: Body, b: Body, options: JointInit) {
    this.world = world;
    this.made = world.nextOrdinal();
    this.a = a;
    this.b = b;
    this.type = options.spring ? 'spring' : (options.type ?? 'fixed');
    this.anchorA = options.anchorA ?? [0, 0, 0];
    this.anchorB = options.anchorB ?? [0, 0, 0];
    this.axisA = options.axisA ?? null;
    this.axisB = options.axisB ?? null;
    this.limits = this.type === 'hinge' || this.type === 'slider' ? Object.freeze([...(options.limits ?? [-Infinity, Infinity])] as [number, number]) : null;
    this.drive = options.motor ? { ...options.motor } : null;
    this.swingTwist = options.swingTwist ?? null;
    this.frame = options.frame ?? null;
    this.swingAxisGiven = options.swingAxisGiven ?? null;
    this.breakForce = options.spring ? Infinity : (options.breakForce ?? Infinity);
    this.breakOnPull = options.breakOnPull ?? false;
    this.restRotation = options.restRotation ?? null;
    this.yieldForce = options.yieldForce ?? Infinity;
    this.breakBend = options.breakBend ?? Infinity;
    this.breakTorque = options.breakTorque ?? Infinity;
    this.yieldTorque = options.yieldTorque ?? Infinity;
    this.initialPenalty = options.initialPenalty ?? 0;
    this.stiffness = options.stiffness ?? Infinity;
    this.rest = options.restLength ?? 0;
  }

  /**
   * What the joint carries, as of the last readback that read joints (World.readJoints; World.read
   * does when any joint can break or yield): `linear`, the force (N) holding its anchors together,
   * and `angular`, the angular force of a fixed joint (of a ball joint's swing-twist limits, their
   * rows' combined force), the number `breakForce` and `yieldForce` limit. Zero before the first
   * such readback, once it breaks, and for ball joints without limits and springs (a ball joint
   * has no angle lock; a spring's force is its stiffness times its stretch).
   */
  get force(): { linear: number; angular: number } {
    return { linear: this.pull, angular: this.torque };
  }

  /**
   * How far a plastic joint has bent for good (rad): the turn between the rest it holds now and
   * the one it started with, as of the last readback that read joints (the number `breakBend`
   * limits). Zero for a joint that never yielded.
   */
  get bend(): number {
    return this.bent;
  }

  /** @internal It can break by itself, so a readback looks for it. */
  get breakable(): boolean {
    return this.breakForce < Infinity || this.breakBend < Infinity || this.breakTorque < Infinity;
  }

  /** @internal The decoded record of a readback. */
  update(state: JointState): void {
    this.pull = state.linear;
    this.torque = state.angular;
    // A hinge's or slider's record holds its axis (a limited ball joint's its frame) where a fixed joint's holds the rest it bends from
    this.bent = this.type === 'hinge' || this.type === 'slider' || this.swingTwist ? 0 : state.bend;
  }

  /** @internal A limited ball joint's decoded record of a readback. */
  updateSwingTwist(state: SwingTwistState): void {
    Object.assign(this.swingTwistState, state);
  }

  /**
   * A ball joint's swing (rad, 0 to π) with swing-twist limits: how far b's twist axis has tipped
   * from a's, as of the last readback that read joints (World.read reads them while the world holds
   * one). 0 for other joints.
   */
  get swing(): number {
    return this.swingTwistState.swing;
  }

  /**
   * A ball joint's twist (rad) with swing-twist limits: b's turn about the axis from the rest pose,
   * the right-handed way counted up, as `swing`. It counts whole turns. 0 for other joints.
   */
  get twist(): number {
    return this.swingTwistState.twist;
  }

  /** @internal A hinge's decoded record of a readback. */
  updateHinge(state: HingeState): void {
    Object.assign(this.hingeState, state);
  }

  /**
   * A hinge's angle (rad) from its angle-0 pose, b turning about the axis the right-handed way
   * counted up, as of the last readback that read joints (World.read reads them while the world
   * holds a hinge). It counts whole turns: a wheel's grows without wrapping. 0 for other joints.
   */
  get angle(): number {
    return this.hingeState.angle;
  }

  /** A hinge's angle rate over the last step (rad/s), as `angle`. 0 for other joints. */
  get angularVelocity(): number {
    return this.hingeState.angularVelocity;
  }

  /** @internal A slider's decoded record of a readback. */
  updateSlider(state: SliderState): void {
    Object.assign(this.sliderState, state);
  }

  /**
   * A slider's slide (m): how far b's anchor is from a's along the axis, as of the last readback that read
   * joints (World.read reads them while the world holds a slider). 0 for other joints.
   */
  get position(): number {
    return this.sliderState.position;
  }

  /** A slider's rate over the last step (m/s), as `position`. 0 for other joints. */
  get velocity(): number {
    return this.sliderState.velocity;
  }

  /** The force a slider's motor gives b along the axis (N; + drives the slide up), as of the last readback. 0 without a motor. */
  get motorForce(): number {
    return this.sliderState.motorForce;
  }

  /**
   * A hinge's or slider's limit, or a ball joint's swing or twist limit, is holding it (it rests on, or is
   * driven into, a limit), as of the last readback. A slider's also within 0.1 mm of a bound with no force on it.
   */
  get atLimit(): boolean {
    return this.hingeState.atLimit || this.swingTwistState.atLimit || this.sliderState.atLimit;
  }

  /** The torque a hinge's motor gives b about the axis (N·m; + drives the angle up), as of the last readback. 0 without a motor. */
  get motorTorque(): number {
    return this.hingeState.motorTorque;
  }

  /** A hinge's motor (null: none, and for other joints; a slider's is `sliderMotor`). */
  get motor(): Readonly<HingeMotor> | null {
    return this.type === 'hinge' ? (this.drive as HingeMotor | null) : null;
  }

  /** A slider's motor (null: none, and for other joints). */
  get sliderMotor(): Readonly<SliderMotor> | null {
    return this.type === 'slider' ? (this.drive as SliderMotor | null) : null;
  }

  /**
   * Drive a hinge or slider with a velocity or position motor from the next step (null: switch it off).
   * Throws for other joints, a joint no longer held, or a motor it cannot take (see
   * JointOptions.motor). A hard position motor given a new target or cap keeps its held force, so a
   * target set every step is tracked; any other change starts the motor afresh.
   */
  setMotor(motor: HingeMotor | SliderMotor | null): void {
    if (this.type !== 'hinge' && this.type !== 'slider') throw new Error('Joint.setMotor: only a hinge or slider has a motor');
    if (this.state !== 'held') throw new Error('Joint.setMotor: the joint is no longer held');
    this.world.assertLive('Joint.setMotor');
    const copy = !motor ? null : this.type === 'slider' ? checkSliderMotor(motor as SliderMotor, 'Joint.setMotor') : checkMotor(motor as HingeMotor, 'Joint.setMotor');
    const before = this.drive;
    this.drive = copy;
    this.world.retargetMotor(this, before);
  }

  /** It broke (seen at a readback: World.read). */
  get broken(): boolean {
    return this.state === 'broken';
  }
  /** Holding but neither endpoint may participate until both are enabled. */
  get suspended(): boolean { return this.holding && (!this.a.enabled || !this.b.enabled); }
  /** Still holding. */
  get holding(): boolean {
    return this.state === 'held';
  }

  /** Let go of the two bodies (they collide with each other again). */
  remove(): void {
    if (this.state !== 'held') return;
    this.world.assertLive('Joint.remove');
    this.state = 'removed';
    this.world.removeJoint(this);
  }

  /** @internal Seen broken at a readback. */
  markBroken(): void {
    this.state = 'broken';
  }

  /** @internal World.save: its CPU side (a held or broken joint's). */
  observed(): JointSnapshot {
    if (this.state === 'removed') throw new Error('three-avbd: a removed joint has no snapshot');
    return {
      state: this.state, pull: this.pull, torque: this.torque, bent: this.bent,
      hinge: { ...this.hingeState }, swingTwist: { ...this.swingTwistState }, ...(this.type === 'slider' ? { slider: { ...this.sliderState } } : {}),
      motor: this.drive ? { ...this.drive } : null,
    };
  }

  /** @internal World.restore: the saved CPU side (its GPU record comes with the snapshot's buffers). */
  restoreObserved(o: JointSnapshot): void {
    this.state = o.state;
    this.pull = o.pull;
    this.torque = o.torque;
    this.bent = o.bent;
    Object.assign(this.hingeState, o.hinge);
    Object.assign(this.swingTwistState, o.swingTwist);
    if (o.slider) Object.assign(this.sliderState, o.slider);
    this.drive = o.motor ? { ...o.motor } : null;
  }
}

/**
 * The device limits the solver makes use of, as high as this machine's GPU goes: pass them to
 * the renderer (new WebGPURenderer({ requiredLimits: await recommendedLimits() })) so hulls
 * collide as hulls and big worlds fit. Empty without WebGPU.
 */
export async function recommendedLimits(): Promise<Record<string, number>> {
  const adapter = typeof navigator !== 'undefined' ? await navigator.gpu?.requestAdapter() : null;
  if (!adapter) return {};
  const { maxStorageBuffersPerShaderStage, maxStorageBufferBindingSize, maxBufferSize } = adapter.limits;
  return { maxStorageBuffersPerShaderStage, maxStorageBufferBindingSize, maxBufferSize };
}

/**
 * A body record's position with positionPrecision 'compensated' (docs/API.md "Position precision"): the f32 `pos`
 * plus the part below its ulp the solver keeps in inertialPos.xyz, summed in f64. The shader's rule decides when
 * that part is one: a dynamic body, each component within two ulps of pos (otherwise it is a pose write's x, or the
 * inertial target before the variant was on, and is read as 0).
 */
function fullPosition(records: Float32Array, o: number): number[] {
  const hi = [records[o + B_POS], records[o + B_POS + 1], records[o + B_POS + 2]];
  if (!(records[o + B_SIZE + 3] > 0)) return hi;
  const lo = [records[o + B_INERTIAL_POS], records[o + B_INERTIAL_POS + 1], records[o + B_INERTIAL_POS + 2]];
  // ulp(x) as the shader reads it: the exponent's power of two times 2^-23 (2^-63 near 0)
  const ulp = (x: number) => Math.max(2 ** Math.floor(Math.log2(Math.abs(x) || 2 ** -126)), 2 ** -63) * 2 ** -23;
  if (lo.some((l, k) => !(Math.abs(l) <= 2 * ulp(hi[k])))) return hi;
  return hi.map((h, k) => h + lo[k]);
}

/** Pushes by slot, in the map's order (World.save). */
function pushList(map: ReadonlyMap<Body, Pushes>): PushSnapshot[] {
  return [...map].map(([body, p]) => ({ slot: body.index, lin: [...p.lin], offLin: [...p.offLin], moment: [...p.moment] }));
}

/** The geometry records' byte length and hash (World.save, World.restore). */
function geometryDigest(bytes: Uint8Array): { bytes: number; hash: string } {
  return { bytes: bytes.byteLength, hash: new Fingerprint().addWords(new Uint32Array(bytes.buffer, bytes.byteOffset, bytes.byteLength / 4)).digest() };
}

export class World {
  /** The solver underneath (three-avbd/advanced): its parameters, buffers and counters. */
  readonly solver: GpuSolver3D;
  readonly device: GPUDevice;
  /** The bodies' buffer as a Three.js attribute (with a renderer): what BodyMesh draws from. */
  readonly bodyAttribute: THREE.StorageInstancedBufferAttribute | null;
  readonly maxBodies: number;
  /** WorldOptions.interpolate (STE-3757, 2026-12-05): BodyMesh draws the pose blended at `alpha`. */
  readonly interpolate: boolean;
  /** `alpha` (STE-3757): the share of a step the last `update` carried over; 1 after `step`. */
  private drawAlpha = 1;
  private substeps = 4;
  /** The most fixed steps `update` runs in one call (time owed past them is dropped: no spiral). A positive integer. */
  get maxSubsteps(): number {
    return this.substeps;
  }
  set maxSubsteps(n: number) {
    this.substeps = checkMaxSubsteps(n);
  }
  /** Keep a readback going every this many steps (0: only on request, World.read). */
  readbackEvery = 0;

  private readonly slots: (Body | null)[] = [];
  /** Unowned reusable slots (a reservation's vacant slots are on its own list). */
  private readonly free: number[] = [];
  /** Full records past the solver's count, by index − bodyCount (null: a vacant reserved slot). */
  private appends: (Body | null)[] = [];
  /** Full records for slots already in the solver, by slot (null: a vacant reserved slot). */
  private readonly rewrites = new Map<number, Body | null>();
  /** Reservation owning each slot (null: ordinary). */
  private readonly owners: (Reservation | null)[] = [];
  private readonly reservations = new Set<Reservation>();
  /** Vacant reserved slots whose parked, disabled, filterless metadata goes to the GPU next flush. */
  private readonly vacancies = new Set<number>();
  /** Fixed storage: hulls pinned when an ordinary hull body is added (its room is checked then). */
  private readonly hullPins = new Map<Body, HullShape>();
  private readonly fixed: FixedStoragePlan | null;
  private readonly patches = new Map<Body, { fields: Set<BodyField>; fixed: boolean }>();
  private mover: BodyMover | null = null;
  private resetter: BodyReset | null = null;
  private readonly resets = new Set<Body>();
  private readonly lifecycleDirty = new Set<Body>();
  private readonly coldBodies = new Set<Body>();
  /** WorldOptions.joints.initialPenalty: fixed and ball joints are placed with their pull rows at it (0: none). */
  private readonly initialPenalty: number;
  private pendingJoints: Joint[] = [];
  private pendingWorldJoints: WorldJoint[] = [];
  private readonly worldJoints = new Set<WorldJoint>();
  private readonly worldRetargets = new Map<WorldJoint, Vec3>();
  private readonly joints = new Set<Joint>();
  /** Joints placed in the solver so far (Joint.placed). */
  private placements = 0;
  /** Joints, distance constraints and attachments made so far (their `made` ordinals). */
  private ordinals = 0;
  /** The unit up aero takes while gravity is zero (World.wind's `up`; STE-3736): the solver's up then. */
  private windUp: Vec3 = [0, 1, 0];
  /** The kinds of warning already given (warnOnce). */
  private readonly warned = new Set<string>();
  private readonly scratch = new Solver();
  private readonly breakListeners = new Set<(joint: Joint) => void>();
  private readonly contactListeners = new Set<(event: ContactEvent) => void>();
  private readonly forceListeners = new Set<(event: ContactForceEvent) => void>();
  private contactWatch: ContactWatch | null = null;
  /** A watch replaced by a larger one (contact set overflow): its unread events go with the next read. */
  private retiredWatch: ContactWatch | null = null;
  /** Pairs to resize the watch to before the next step (0: none). */
  private contactGrowTo = 0;
  private contactOverflows = 0;
  /** Slots whose contact-report word goes to the GPU next flush (their occupant, or none). */
  private readonly rewatches = new Set<number>();
  private readonly reporting = new Set<Body>();
  private readonly forceReporting = new Set<Body>();
  /** The pass ran last step (so it runs once more when the last reporting body goes, for the ends). */
  private contactsLive = false;
  private droppedEvents = 0;
  /** Begins under minContactImpulse held back, and their pairs' ends. */
  private readonly impacts = new ImpactFilter();
  private readonly bodyIds = new BodyIds();
  private readonly retiredBodies = new RetiredBodies<Body>();
  private readonly contactOptions: { pairs: number; events: number };
  /** Bodies whose collision groups go to the GPU at the next step (every new body, so a reused slot's are reset). */
  private readonly refilters = new Set<number>();
  /** Slots whose aux record (gravity scale, damping) goes to the GPU next flush: their occupant's, or the default. */
  private readonly reauxes = new Set<number>();
  /** Fixed bodies moved (moveTo) since the last step, and those still sliding there (steps left). */
  private readonly moves = new Set<Body>();
  private readonly sliding = new Map<Body, number>();
  /** Steps the current update is running (moveTo spreads a move over them). */
  private stepsThisUpdate = 1;
  private strandGroups?: Set<StrandGroup>;
  private strandStepsLeft = 1;

  /** Impulses for the next step, and forces for every step (per body, summed). */
  private readonly impulses = new Map<Body, Pushes>();
  private readonly forces = new Map<Body, Pushes>();
  private readonly pusher: Pusher;
  private raycaster: Raycaster | null = null;
  /** The capsule variant of the raycaster, made on the first raycast after a capsule (STE-3340). */
  private capsuleRaycaster: Raycaster | null = null;
  /** The geometry variants of the raycaster (without and with capsules, then the same with heightfields, then all four with compounds), made on the first raycast after a static mesh, heightfield or compound (STE-3343 WC-4, WC-8, WC-10). */
  private readonly geometryRaycasters: (Raycaster | null)[] = new Array(8).fill(null);
  /** The last readback of each body's record, and the write count it was issued at (-1: never read). */
  private readonly snapshot: Float32Array;
  private readonly readAt: Float64Array;
  /** Which bodies the automatic readback reads (World.track; null: all). */
  private tracked: Body[] | null = null;
  private writes = 0;
  private steps = 0;
  private owed = 0;
  private dropped = 0;
  private reading: Promise<ReadOutcome> | null = null;
  /** What read() callers of the read in flight are given: its outcome, a listener error rejecting. */
  private readingResult: Promise<ReadResult> | null = null;
  /** What the read in flight holds: every body (null) or these slots, as of this write count. */
  private readingSlots: Set<number> | null = null;
  private readingWrites = 0;
  private readingStep = 0;
  /** The next read reads the joints (readJoints). */
  private jointsWanted = false;
  private adapting = false;
  /** The adaptation in flight (counters read, storage and colours adapted), for World.save to wait on. */
  private adaptation: Promise<unknown> | null = null;
  /** Placement ordinals of the joints readbacks saw break, in order (World.save). */
  private readonly brokenPlaced: number[] = [];
  /** New reads must not drain a queue while save copies it or restore replaces its identities. */
  private snapshotting: Promise<void> | null = null;
  /** The last counters readback, for contactStorage. */
  private storageStats: Pick<ContactStorageStats, 'demand' | 'overflowSteps' | 'heldSteps' | 'step'> | null = null;
  /** A readback found storage overflowing: read again at the next step rather than ADAPT_EVERY on. */
  private adaptSoon = false;
  private liveVersion = 0;
  private sdfBridge: SdfCollisionBridge | null = null;
  private sdfBindings=new Map<Body,{field:Field;scale?:number;rotation?:Quat}>();
  private sdfBroadphase:SdfBroadphaseOptions={};
  private sdfDirty=false;
  private sdfError:Error|null=null;
  private sdfState: 'off' | 'preparing' | 'on' = 'off';
  private destroyed = false;
  private gpuError: Error | null = null;
  private readonly storageReleases = new Set<() => void>();
  private readonly renderer: THREE.WebGPURenderer | undefined;

  /** Particle slots (WorldOptions.maxParticles); 0: none. */
  readonly maxParticles: number;
  /** Kinematic target records (WorldOptions.maxTargets); 0: none. */
  readonly maxTargets: number;
  /** Particle region slots in use from 0 (the solver's particleCount after a flush), and the free runs below it. */
  private particleTop = 0;
  private particleFree: { first: number; count: number }[] = [];
  private readonly liveSets = new Set<ParticleSet>();
  /** Sets whose records go to the GPU next flush, and runs emptied (written first). */
  private readonly particleWrites = new Set<ParticleSet>();
  private particleReleases: { first: number; count: number; radius: number; damped: boolean }[] = [];
  /** Region slot → mass, for pins and unpins of sets already on the GPU. */
  private readonly particleMasses = new Map<number, number>();
  /** The last readback of the particle region, and the write count it was issued at (-1: never). */
  private particleSnapshot: Float32Array | null = null;
  private particleReadAt = -1;
  private pendingDistances: DistanceConstraints[] = [];
  private readonly distances = new Set<DistanceConstraints>();
  private pendingBends: BendingElements[] = [];
  private pendingAeros: AeroElements[] = [];
  private readonly aeros = new Set<AeroElements>();
  private pendingTets: TetElements[] = [];
  private readonly tetSets = new Set<TetElements>();
  private pendingRods: RodElements[] = [];
  private readonly rodSets = new Set<RodElements>();
  /**
   * Particle pairs kept apart while a distance constraint holds (excludeWhileHeld, D3-7), placed with it at the next
   * step and kept after (describe writes them, STE-3737); dropped with their constraint or set.
   */
  private exclusions: { set: ParticleSet; d: DistanceConstraints; list: Uint32Array; placed: boolean }[] = [];
  private readonly bends = new Set<BendingElements>();
  /** Particle sets whose particles collide with each other and with other such sets (setSelfCollision, D3-7). */
  private readonly selfColliding = new Set<ParticleSet>();
  /** Sets in vertex–triangle self-contact (setSelfContact), with their thickness and triangles. */
  private readonly selfContacting = new Map<ParticleSet, { thickness: number; triangles: Uint32Array }>();
  /** Each cloth set's triangles (addCloth), setSelfContact's default. */
  private readonly setTriangles = new WeakMap<ParticleSet, Uint32Array>();
  private pendingAttachments: Attachment[] = [];
  private readonly attachments = new Set<Attachment>();
  /** Pin attachments held (placed or pending). */
  private pins = 0;
  private readonly targetSet = new Set<Target>();
  private targetFree: number[] = [];
  private targetTop = 0;
  /** Targets set since the last step (true: teleport), those moved this frame, and those to hold still at the next step. */
  private readonly targetWrites = new Map<Target, boolean>();
  /** New targets' poses, written as a jump before any set of the same step (which then moves from there). */
  private readonly targetPlacements = new Map<Target, number[]>();
  private readonly framed = new Set<Target>();
  /** Target groups (World.addTargets): written as a run, one upload each, with their own placements and settling. */
  private readonly targetGroups: TargetGroup[] = [];
  private readonly settle = new Set<Target>();
  /** The target driving each body, and drives not yet linked in the solver. */
  private readonly drivers = new Map<Body, Target>();
  private readonly pendingDrives = new Set<Body>();
  /** Bodies to wake, and whose allowSleep goes to the solver, at the next flush (WorldOptions.sleep). */
  private readonly wakes = new Set<Body>();
  private readonly resleeps = new Set<Body>();
  /** Slots the solver keeps awake for the World (Body.allowSleep false), so a reused slot is let go. */
  private readonly sleepless = new Set<number>();
  /** The last sleep readback: each slot's state word, the step it describes, its counts. */
  private sleepStates: Uint32Array | null = null;
  private sleepStep = -1;
  private sleepCounts: SleepStats | null = null;
  private sleepReading: Promise<SleepStats> | null = null;

  /** WorldOptions.units, completed (mass and time worked out), or null. */
  readonly units: WorldUnits | null;

  /** Make a world: `World.create` (async, it may need the renderer's device). */
  private constructor(device: GPUDevice, options: WorldOptions, attribute: THREE.StorageInstancedBufferAttribute | null, buffer: GPUBuffer | undefined, fixed: FixedStoragePlan | null, initial?: InitialPipelines) {
    this.device = device;
    this.renderer = options.renderer;
    this.maxBodies = options.maxBodies;
    this.interpolate = options.interpolate === true;
    this.bodyAttribute = attribute;
    this.fixed = fixed;
    this.maxParticles = options.maxParticles ?? 0;
    this.maxTargets = options.maxTargets ?? 0;
    // Particles and targets add options only when asked for: a World without them makes the solver it did
    const jointTuning = checkJointTuning(options.joints, 'World.create');
    const units = checkUnits(options.units, Math.hypot(...(options.gravity ?? [0, -9.81, 0])), 'World.create');
    this.units = units;
    this.initialPenalty = checkInitialPenalty(options.joints, 'World.create', units);
    const sleep = worldSleep(options, units);
    const perBody = storagePerBody(options);
    this.scratch.restitutionCombine = options.restitutionCombine ?? 'average';
    this.solver = new GpuSolver3D(device, this.scratch, {
      [worldPipelines]: initial,
      bodyBuffer: buffer, bodyCapacity: bodySlots(options.maxBodies, this.maxParticles), ...(fixed ? { fixed } : {}),
      ...(perBody ? { capacity: perBody } : {}),
      // An overflowing step is never silent: adaptive storage holds it until storage grows, fixed counts it (STE-3695)
      // 'rewind' by default on adaptive storage (2026-12-04, lead decisions, STE-3729: without sleep, then with it)
      ...(options.contactOverflowGuard === false ? {} : { overflowGuard: fixed ? 'count' as const : options.contactOverflowGuard === 'hold' ? 'hold' as const : 'rewind' as const }),
      ...(this.maxParticles > 0 ? { maxParticles: this.maxParticles, distanceElements: true } : {}),
      ...(this.maxTargets > 0 ? { maxTargets: this.maxTargets } : {}),
      // Every World defaults to the direct primal (with sleep since 2026-12-04, without since 2026-12-11, STE-3690;
      // bit-identical, and indirect dispatches cost the host about 8 µs each: docs/FINDINGS.md). `false` keeps the indirect encoding
      ...(options.dispatch?.directPrimal !== false ? { directPrimal: true } : {}),
      // With the direct primal, the dual is direct too by default (with sleep since 2026-12-04, in every World since
      // 2026-12-11, STE-3690; bit-identical). `false` keeps the indirect dual; ignored without directPrimal
      directDual: options.dispatch?.directDual !== false,
      // On unless asked off (default since 2026-12-11, STE-3690; bit-identical: those dispatches launch nothing)
      ...(options.dispatch?.skipRigidPrimal !== false ? { skipRigidPrimal: true } : {}),
      ...(options.dispatch?.staticColors ? { staticColors: true } : {}),
      ...(options.dispatch?.blockPrimal ? { blockPrimal: true } : {}),
      ...(options.dispatch?.greedyColors ? { greedyColors: true } : {}),
      ...(jointTuning ? { joints: jointTuning } : {}),
      ...(options.bodyFrameInertia ? { bodyFrameInertia: true } : {}),
      ...(options.exactSpin ? { exactSpin: true } : {}),
      ...(options.frictionPenaltyReset ? { frictionPenaltyReset: true } : {}),
      ...(options.frictionPenaltyCap ? { frictionPenaltyCap: true } : {}),
      ...(options.sharedFrictionPenalty ? { sharedFrictionPenalty: true } : {}),
      ...(options.staticFrictionFloor ? { staticFrictionFloor: true } : {}),
      ...(options.releaseSlidingAnchors ? { releaseSlidingAnchors: true } : {}),
      ...(options.frictionCombine !== undefined && options.frictionCombine !== 'geometric' ? { frictionCombine: options.frictionCombine } : {}),
      ...(options.stickByForce ? { stickByForce: true } : {}),
      ...(options.stickSlipLimit !== undefined ? { stickSlipLimit: options.stickSlipLimit } : {}),
      // On unless asked off (default since 2026-12-08, STE-3773; `false` restores what the World compiled before)
      ...(options.startAtRestMovingSupport !== false ? { startAtRestMovingSupport: true } : {}),
      ...(options.startAtRest === 'rigid' ? { startAtRestRigidOnly: true } : {}),
      ...(options.startAtRestHeldUp ? { startAtRestHeldUp: options.startAtRestHeldUp } : {}),
      ...(options.gravityWarmStart ? { gravityWarmStart: true } : {}),
      rigidMarginFraction: options.rigidMarginFraction,
      ...(options.particleGuess === 'inertial' ? { inertialParticleGuess: true } : {}),
      ...(options.rotatingCompaction ? { rotatingCompaction: true } : {}),
      ...(options.gyroscopicMidpoint ? { gyroscopicMidpoint: true } : {}),
      ...(options.positionPrecision ? { positionPrecision: options.positionPrecision } : {}),
      ...(options.stability ? { stability: options.stability } : {}),
      ...(options.hullVertexContacts !== undefined ? { hullVertexContacts: options.hullVertexContacts } : {}),
      ...(options.solidHeightfields !== undefined ? { solidHeightfields: options.solidHeightfields } : {}),
      ...(options.gridLevels !== undefined ? { gridLevels: options.gridLevels } : {}),
      ...(options.deepContacts !== undefined ? { deepContacts: options.deepContacts } : {}),
      ...(options.stepStartArms ? { stepStartArms: true } : {}),
      ...(options.clashFallback !== undefined ? { clashFallback: options.clashFallback } : {}),
      ...(options.ccdTurnCompounds !== undefined ? { ccdTurnCompounds: options.ccdTurnCompounds } : {}),
      ...(options.ccdDynamic ? { ccdDynamic: true } : {}),
      ...(options.ccdRotation ? { ccdRotation: true } : {}),
      ...(options.ccdCapsuleTouchingFirst ? { ccdCapsuleTouchingFirst: true } : {}),
      ...(options.ccdInertOpenRows ? { ccdInertOpenRows: true } : {}),
      ...(options.particleMarginFraction !== undefined ? { particleMarginFraction: options.particleMarginFraction } : {}),
      ...(options.particlePairMarginFraction !== undefined ? { particlePairMarginFraction: options.particlePairMarginFraction } : {}),
      ...(options.particleCcd ? { particleCcd: options.particleCcd } : {}),
      ...(sleep ? { sleep } : {}),
      ...(units ? { units } : {}),
    });
    this.solver.lifecyclePending = () => this.resets.size > 0 || this.lifecycleDirty.size > 0;
    Object.assign(this.solver.params, gpuParams3D(), units ? unitParams3D(units) : {}, { dt: options.dt ?? 1 / 60, iterations: options.iterations ?? 10 });
    if (options.contactMargin !== undefined) this.solver.params.contactMargin = options.contactMargin;
    if (options.particleContactDistance) this.solver.params.particleContactDistance = options.particleContactDistance;
    if (options.startAtRest === false) this.solver.params.startAtRest = false;
    if (options.ccd) this.setCcd(options.ccd === true ? true : options.ccd.minSpeed);
    if (options.particleIterations !== undefined) this.solver.particleIterations = options.particleIterations;
    this.gravity = options.gravity ?? [0, -9.81, 0];
    this.contactOptions = { pairs: options.maxContactPairs ?? 8192, events: options.maxContactEvents ?? 4096 };
    let pusher: Pusher | undefined;
    try {
      this.pusher = pusher = new Pusher(device, this.solver.bodyBuffer, fixed ? fixed.bodies : undefined, this.solver.sleepStateBinding, units);
      // Fixed: every helper made now, at full size, so no step or command allocates later
      // (the ray pipeline too; each raycast still makes its own buffers and bind group)
      if (fixed) {
        this.raycaster = new Raycaster(device);
        this.mover = new BodyMover(device, this.solver.bodyBuffer, this.maxBodies);
        this.resetter = new BodyReset(device, this.solver.bodyBuffer, this.maxBodies);
        this.contactWatch = new ContactWatch(device, this.solver.bodyBuffer, this.watchSlots, this.contactOptions.pairs, this.contactOptions.events, this.solver.sleepStateBinding, this.solver.rigidMarginFraction);
        this.contactWatch.prewarm(this.solver.contactStorages(), fixed.contactForces);
      }
    } catch (error) {
      for (const helper of [this.contactWatch, this.resetter, this.mover]) helper?.destroy();
      pusher?.destroy();
      this.solver.destroy();
      throw error;
    }
    this.snapshot = new Float32Array(options.maxBodies * BODY_FLOATS);
    this.readAt = new Float64Array(options.maxBodies).fill(-1);
    // A shared device may outlive many worlds. Its pending lost promise must not retain them.
    const weak = new WeakRef(this);
    void device.lost.then(info => {
      const world = weak.deref();
      if (world && !world.destroyed) world.gpuError ??= new Error(`WebGPU device lost (${info.reason}): ${info.message}. Recreate the device and World.`);
    });
  }

  /**
   * A new World holding a scene spec (STE-3346; docs/API.md "Loading a scene"): `spec` is a `SceneSpec3D`
   * or its JSON, `options` the World options the spec does not set (a device or renderer, dt, iterations,
   * tuning; `headroom` for body slots beyond the spec's). Capacities, gravity and particleContactDistance
   * come from the spec. Returns the World and its handles in the spec's orders (`bodies[i]` is
   * `spec.bodies[i]`). Throws, before any World is made, for a spec this build does not read, a 2D spec,
   * an option the spec sets, or the first entry a World cannot hold, naming it. A spec is authored
   * content, not a checkpoint: for a saved run, load the spec with the same options and `restore`.
   */
  static load(spec: SceneSpec3D | string, options: SceneLoadOptions): Promise<SceneWorld> {
    return loadWorld(spec, options);
  }

  /** What `describe` throws for a World a scene spec cannot hold: `gaps` lists every such thing found. */
  static readonly DescribeError = WorldDescribeError;

  /**
   * This World as a scene spec (STE-3346; docs/API.md "Describing a World"), the input of `World.load`:
   * its bodies (slot order), joints, springs and hinges, particle sets, distance constraints and
   * attachments (in the order they were made), targets (record order) and drives, with poses and
   * velocities as of the last readback (or as last set), at the lowest spec version that holds them.
   * Solver settings, tuning and observers are not described (dt, iterations, `joints`, `ccd`, sleep,
   * contact reporting): load with the same options. A joint that broke or was removed holds nothing
   * and is left out. Throws `World.DescribeError`, listing every thing found that a spec cannot
   * hold, rather than leave anything out silently. A spec is not a checkpoint: loading it starts
   * afresh (no warm start, contacts or ramped penalties); `save` and `restore` continue a run.
   */
  describe(options: DescribeOptions = {}): SceneSpec3D {
    // Not assertLive: after a GPU error (world.error) the host's last readback is what a rebuild starts from
    if (this.destroyed) throw new Error('World destroyed: World.describe after destroy()');
    if (this.strandGroups?.size) throw new WorldDescribeError([{ at: 'strands', why: 'independent strands have no scene representation' }]);
    return describeWorld(this.describeParts(), options);
  }

  /** @internal The next creation ordinal (Joint, DistanceConstraints and Attachment `made`). */
  nextOrdinal(): number {
    return ++this.ordinals;
  }

  /** @internal A body's mass and moments as the solver takes them (zero when fixed). */
  massOf(body: Body): { mass: number; moments: [number, number, number] } {
    if (body.fixed) return { mass: 0, moments: [0, 0, 0] };
    const r = this.rigid(body);
    return { mass: r.mass, moments: [r.moment[0], r.moment[1], r.moment[2]] };
  }

  /** @internal World.describe's view of the World. */
  describeParts(): DescribeParts {
    return {
      slots: this.slots,
      massOf: (body) => this.massOf(body),
      joints: [...this.joints, ...this.pendingJoints],
      worldJoints: [...[...this.worldJoints].sort((x, y) => x.slot - y.slot), ...this.pendingWorldJoints],
      sets: [...this.liveSets],
      distances: [...this.distances, ...this.pendingDistances],
      bends: [...this.bends, ...this.pendingBends],
      aeros: [...this.aeros, ...this.pendingAeros],
      tets: [...this.tetSets, ...this.pendingTets],
      rods: [...this.rodSets, ...this.pendingRods],
      wind: this.wind,
      selfColliding: [...this.selfColliding],
      ...(this.selfContacting.size ? { selfContacting: this.selfContacting.size } : {}),
      exclusions: this.exclusions.map(({ set, d, list }) => ({ set, d, list })),
      attachments: [...this.attachments, ...this.pendingAttachments],
      targets: [...this.targetSet],
      forces: [...this.forces.keys()],
      impulses: [...this.impulses.keys()],
      moves: [...new Set([...this.moves, ...this.sliding.keys()])],
      sdf: this.sdfState !== 'off' || this.sdfBindings.size > 0,
      pools: [...this.reservations].filter((r) => r.state === 'active').length,
      gravity: this.gravity,
      particleContactDistance: this.particleContactDistance,
      rotate,
    };
  }

  static async create(options: WorldOptions): Promise<World> {
    if (!Number.isSafeInteger(options.maxBodies) || options.maxBodies <= 0) throw new Error('World.create: maxBodies must be a positive safe integer');
    // Checked before the renderer, the device or any allocation is touched
    if (options.dt !== undefined) checkDt(options.dt, 'World.create: dt');
    if (options.iterations !== undefined) checkIterations(options.iterations, 'World.create: iterations');
    if (options.contactMargin !== undefined) checkContactMargin(options.contactMargin);
    checkRigidMarginFraction(options.rigidMarginFraction, 'World.create');
    checkJointTuning(options.joints, 'World.create');
    if (options.gravity !== undefined) checkGravity(options.gravity, 'World.create: gravity');
    const units = checkUnits(options.units, Math.hypot(...(options.gravity ?? [0, -9.81, 0])), 'World.create');
    checkInitialPenalty(options.joints, 'World.create', units);
    const growth = options.storage?.growth ?? 'adaptive';
    if (growth !== 'adaptive' && growth !== 'fixed') throw new Error(`World.create: storage.growth must be 'adaptive' or 'fixed', not ${String(growth)}`);
    storagePerBody(options);
    if (options.dispatch !== undefined) {
      if (options.dispatch === null || typeof options.dispatch !== 'object') throw new Error('World.create: dispatch must be an object');
      for (const key of ['directPrimal', 'directDual', 'skipRigidPrimal', 'staticColors', 'blockPrimal', 'greedyColors'] as const) {
        const v = options.dispatch[key];
        if (v !== undefined && typeof v !== 'boolean') throw new Error(`World.create: dispatch.${key} must be boolean`);
      }
    }
    if (options.contactOverflowGuard !== undefined && typeof options.contactOverflowGuard !== 'boolean' && options.contactOverflowGuard !== 'hold' && options.contactOverflowGuard !== 'rewind') throw new TypeError(`World.create: contactOverflowGuard must be true or false (or 'hold' or 'rewind'), not ${String(options.contactOverflowGuard)}`);
    if (options.contactOverflowGuard === 'rewind' && growth === 'fixed') throw new Error("World.create: contactOverflowGuard 'rewind' needs adaptive storage (fixed storage counts an overflowing step and never holds it)");
    if (options.bodyFrameInertia !== undefined && typeof options.bodyFrameInertia !== 'boolean') throw new TypeError(`World.create: bodyFrameInertia must be true or false, not ${String(options.bodyFrameInertia)}`);
    if (options.exactSpin !== undefined && typeof options.exactSpin !== 'boolean') throw new TypeError(`World.create: exactSpin must be true or false, not ${String(options.exactSpin)}`);
    if (options.frictionPenaltyReset !== undefined && typeof options.frictionPenaltyReset !== 'boolean') throw new TypeError(`World.create: frictionPenaltyReset must be true or false, not ${String(options.frictionPenaltyReset)}`);
    if (options.frictionPenaltyCap !== undefined && typeof options.frictionPenaltyCap !== 'boolean') throw new TypeError(`World.create: frictionPenaltyCap must be true or false, not ${String(options.frictionPenaltyCap)}`);
    if (options.sharedFrictionPenalty !== undefined && typeof options.sharedFrictionPenalty !== 'boolean') throw new TypeError(`World.create: sharedFrictionPenalty must be true or false, not ${String(options.sharedFrictionPenalty)}`);
    if (options.staticFrictionFloor !== undefined && typeof options.staticFrictionFloor !== 'boolean') throw new TypeError(`World.create: staticFrictionFloor must be true or false, not ${String(options.staticFrictionFloor)}`);
    if (options.frictionPenaltyCap && options.frictionPenaltyReset) throw new TypeError('World.create: frictionPenaltyCap and frictionPenaltyReset are one rule each for the same rows; choose one');
    if (options.releaseSlidingAnchors !== undefined && typeof options.releaseSlidingAnchors !== 'boolean') throw new TypeError(`World.create: releaseSlidingAnchors must be true or false, not ${String(options.releaseSlidingAnchors)}`);
    if (options.restitutionCombine !== undefined) checkRestitutionCombine(options.restitutionCombine, 'World.create');
    if (options.frictionCombine !== undefined) checkFrictionCombine(options.frictionCombine, 'World.create');
    if (options.stickByForce !== undefined && typeof options.stickByForce !== 'boolean') throw new TypeError(`World.create: stickByForce must be true or false, not ${String(options.stickByForce)}`);
    if (options.stickSlipLimit !== undefined && !(typeof options.stickSlipLimit === 'number' && Number.isFinite(options.stickSlipLimit) && options.stickSlipLimit > 0)) throw new TypeError(`World.create: stickSlipLimit must be a positive finite number of metres, not ${String(options.stickSlipLimit)}`);
    if (options.stickSlipLimit !== undefined && !options.stickByForce) throw new TypeError('World.create: stickSlipLimit needs stickByForce');
    if (options.startAtRest !== undefined && typeof options.startAtRest !== 'boolean' && options.startAtRest !== 'rigid') throw new TypeError(`World.create: startAtRest must be true, false or 'rigid', not ${String(options.startAtRest)}`);
    if (options.gravityWarmStart !== undefined && typeof options.gravityWarmStart !== 'boolean') throw new TypeError('World.create: gravityWarmStart must be boolean');
    if (options.startAtRestHeldUp !== undefined && typeof options.startAtRestHeldUp !== 'boolean' && options.startAtRestHeldUp !== 'loose') throw new TypeError(`World.create: startAtRestHeldUp must be true, false or 'loose', not ${String(options.startAtRestHeldUp)}`);
    if (options.startAtRestMovingSupport !== undefined && typeof options.startAtRestMovingSupport !== 'boolean') throw new TypeError(`World.create: startAtRestMovingSupport must be true or false, not ${String(options.startAtRestMovingSupport)}`);
    if (options.particleGuess !== undefined && options.particleGuess !== 'adaptive' && options.particleGuess !== 'inertial') throw new TypeError(`World.create: particleGuess must be 'adaptive' or 'inertial', not ${String(options.particleGuess)}`);
    if (options.interpolate !== undefined && typeof options.interpolate !== 'boolean') throw new TypeError(`World.create: interpolate must be true or false, not ${String(options.interpolate)}`);
    if (options.rotatingCompaction !== undefined && typeof options.rotatingCompaction !== 'boolean') throw new TypeError(`World.create: rotatingCompaction must be true or false, not ${String(options.rotatingCompaction)}`);
    if (options.gyroscopicMidpoint !== undefined && typeof options.gyroscopicMidpoint !== 'boolean') throw new TypeError(`World.create: gyroscopicMidpoint must be true or false, not ${String(options.gyroscopicMidpoint)}`);
    if (options.gyroscopicMidpoint && !options.bodyFrameInertia) throw new Error('World.create: gyroscopicMidpoint needs bodyFrameInertia (the gyroscopic term is part of it)');
    if (options.hullVertexContacts !== undefined && typeof options.hullVertexContacts !== 'boolean') throw new TypeError(`World.create: hullVertexContacts must be true or false, not ${String(options.hullVertexContacts)}`);
    if (options.solidHeightfields !== undefined && typeof options.solidHeightfields !== 'boolean' && options.solidHeightfields !== 'columns') throw new TypeError(`World.create: solidHeightfields must be true or false (or 'columns'), not ${String(options.solidHeightfields)}`);
    if (options.gridLevels !== undefined && options.gridLevels !== 'largest' && options.gridLevels !== 'median') throw new TypeError(`World.create: gridLevels must be 'largest' or 'median', not ${String(options.gridLevels)}`);
    if (options.positionPrecision !== undefined && options.positionPrecision !== 'compensated' && options.positionPrecision !== 'displacement' && options.positionPrecision !== 'f32') throw new TypeError(`World.create: positionPrecision must be 'compensated', 'displacement' or 'f32', not ${String(options.positionPrecision)}`);
    checkStability(options.stability, 'World.create');
    checkDeepContacts(options.deepContacts, 'World.create');
    if (options.stepStartArms !== undefined && typeof options.stepStartArms !== 'boolean') throw new TypeError(`World.create: stepStartArms must be true or false, not ${String(options.stepStartArms)}`);
    if (options.clashFallback !== undefined && options.clashFallback !== 'serial' && options.clashFallback !== 'parallel') throw new TypeError(`World.create: clashFallback must be 'serial' or 'parallel', not ${String(options.clashFallback)}`);
    if (options.ccdTurnCompounds !== undefined && typeof options.ccdTurnCompounds !== 'boolean') throw new TypeError(`World.create: ccdTurnCompounds must be true or false, not ${String(options.ccdTurnCompounds)}`);
    if (options.ccdRotation !== undefined && typeof options.ccdRotation !== 'boolean') throw new TypeError(`World.create: ccdRotation must be true or false, not ${String(options.ccdRotation)}`);
    if (options.ccdDynamic !== undefined && typeof options.ccdDynamic !== 'boolean') throw new TypeError(`World.create: ccdDynamic must be true or false, not ${String(options.ccdDynamic)}`);
    if (options.ccdCapsuleTouchingFirst !== undefined && typeof options.ccdCapsuleTouchingFirst !== 'boolean') throw new TypeError(`World.create: ccdCapsuleTouchingFirst must be true or false, not ${String(options.ccdCapsuleTouchingFirst)}`);
    if (options.ccdInertOpenRows !== undefined && typeof options.ccdInertOpenRows !== 'boolean') throw new TypeError(`World.create: ccdInertOpenRows must be true or false, not ${String(options.ccdInertOpenRows)}`);
    if (checkParticleMarginFraction(options.particleMarginFraction, 'World.create') !== undefined && !(options.maxParticles! > 0)) throw new Error('World.create: particleMarginFraction needs maxParticles');
    if (checkParticlePairMarginFraction(options.particlePairMarginFraction, 'World.create') !== undefined && !(options.maxParticles! > 0)) throw new Error('World.create: particlePairMarginFraction needs maxParticles');
    if (options.particleCcd !== undefined && typeof options.particleCcd !== 'boolean' && options.particleCcd !== 'particles') throw new TypeError(`World.create: particleCcd must be true, false or 'particles', not ${String(options.particleCcd)}`);
    if (options.particleCcd && !(options.maxParticles! > 0)) throw new Error('World.create: particleCcd needs maxParticles');
    if (options.particleIterations !== undefined) {
      checkIterations(options.particleIterations, 'World.create: particleIterations');
      if (!(options.maxParticles! > 0)) throw new Error('World.create: particleIterations needs maxParticles');
    }
    worldSleep(options, units);
    for (const key of ['maxParticles', 'maxTargets'] as const) {
      const n = options[key];
      if (n !== undefined && !(Number.isSafeInteger(n) && n >= 0)) throw new Error(`World.create: ${key} must be a nonnegative safe integer`);
    }
    if (options.particleContactDistance !== undefined) checkParticleContactDistance(options.particleContactDistance, options.maxParticles ?? 0, 'World.create: particleContactDistance');
    if (options.ccd !== undefined) checkCcd(options.ccd, 'World.create: ccd');
    if (growth === 'fixed' && ((options.maxParticles ?? 0) > 0 || (options.maxTargets ?? 0) > 0)) {
      throw new Error("World.create: particles (maxParticles) and kinematic targets (maxTargets) need adaptive storage: storage.growth 'fixed' budgets neither");
    }
    // Checked against the device's negotiated limits before any attribute or buffer is made
    const plan = (device: GPUDevice) => options.storage?.growth === 'fixed' ? resolveFixedStorage(options, options.storage, device.limits) : null;
    // A fixed World must have every ordinary pipeline before its first step. Synchronous-only
    // device wrappers also keep the original construction order. No batch lives past this call.
    const build = async (device: GPUDevice, fixed: FixedStoragePlan | null, attribute: THREE.StorageInstancedBufferAttribute | null, buffer?: GPUBuffer) => {
      const initial = !fixed && typeof device.createComputePipelineAsync === 'function' ? new InitialPipelines() : undefined;
      const world = new World(device, options, attribute, buffer, fixed, initial);
      try {
        if (initial) await initial.compile(device);
        world.assertLive('World.create');
        if (attribute) world.ownStorageAttribute(attribute);
        return world;
      } catch (error) {
        world.destroy();
        throw error;
      }
    };
    if (options.renderer) {
      const renderer = options.renderer;
      try {
        await renderer.init();
      } catch (cause) {
        const detail = cause instanceof Error ? cause.message : String(cause);
        throw new Error(`World.create: renderer initialization failed: ${detail}. Check hardware WebGPU availability and use localhost or HTTPS. The caller retains renderer ownership.`, { cause });
      }
      const backend = renderer.backend as unknown as {
        device?: GPUDevice;
        createStorageAttribute(attribute: THREE.BufferAttribute): void;
        get(object: object): { buffer?: GPUBuffer };
      };
      if (!backend.device) throw new Error('World.create: the renderer has no WebGPU device (WebGPU unavailable, or the WebGL fallback in use)');
      checkRequiredHulls(deviceCapabilities(backend.device), options.requireHulls);
      const fixed = plan(backend.device);
      // The attribute's buffer, made now on the renderer's device, so the solver writes the very
      // buffer Three.js draws from (it would otherwise be made at the first draw)
      const attribute = new THREE.StorageInstancedBufferAttribute(new Float32Array(bodySlots(options.maxBodies, options.maxParticles ?? 0) * BODY_FLOATS), 4);
      try {
        backend.createStorageAttribute(attribute);
        const buffer = backend.get(attribute).buffer;
        if (!buffer) throw new Error('World.create: Three.js made no GPU buffer for the bodies');
        return await build(backend.device, fixed, attribute, buffer);
      } catch (error) {
        releaseStorageAttribute(renderer, attribute);
        throw error;
      }
    }
    if (!options.device) throw new Error('World.create: pass a renderer or a device');
    checkRequiredHulls(deviceCapabilities(options.device), options.requireHulls);
    return build(options.device, plan(options.device), null);
  }

  /** Snapshot of the installed backend; old snapshots do not change after SDF/custom transitions.
   * During asynchronous SDF preparation, this describes the previously installed backend.
   * Advanced custom backends have unknown shape support. */
  get capabilities(): Readonly<WorldCapabilities> {
    const backend = this.solver.activeCollisionBackend;
    return worldCapabilities(deviceCapabilities(this.device), backend ? backend === this.sdfBridge ? 'sdf' : 'custom' : 'standard', this.solver.hulls, this.solver.customShaders, this.fixed !== null && !this.destroyed && !this.gpuError, this.solver.supportsBodyAux, this.solver.supportsNativeSensors, this.maxParticles > 0, this.maxTargets > 0, this.solver.sleeping);
  }

  /** The resolved storage plan: every fixed capacity and buffer size, or adaptive growth. */
  get storageInfo(): Readonly<FixedStoragePlan> | Readonly<{ growth: 'adaptive' }> {
    return this.fixed ?? Object.freeze({ growth: 'adaptive' as const });
  }

  /**
   * Contact storage: current capacities, and the demand and overflow counts of the World's last
   * counters readback (every 10 steps, or readContactStorage). Overflow is counted on the GPU at every step, so none is missed between
   * readbacks; `heldSteps` counts those adaptive storage held instead of losing contacts.
   */
  get contactStorage(): ContactStorageStats {
    const capacity = Object.freeze({ pairs: this.solver.pairCapacity, manifolds: this.solver.manifoldCapacity, contacts: this.solver.contactCapacity });
    const last = this.storageStats;
    const counted = this.solver.overflowGuard !== null;
    return Object.freeze({ growth: this.fixed ? 'fixed' as const : 'adaptive' as const, capacity, demand: last?.demand ?? null, overflowSteps: counted ? last?.overflowSteps ?? 0 : null, heldSteps: counted ? last?.heldSteps ?? 0 : null, step: last?.step ?? 0 });
  }

  /** Read the counters now (after the steps submitted so far) and return contactStorage. */
  async readContactStorage(): Promise<ContactStorageStats> {
    this.assertLive('readContactStorage');
    const step = this.steps;
    this.noteCounters(await this.solver.readCounters(), step);
    return this.contactStorage;
  }

  private noteCounters(c: GpuCounters3D, step: number): void {
    if (this.destroyed || (this.storageStats && this.storageStats.step > step)) return;
    this.storageStats = Object.freeze({
      demand: Object.freeze({ pairs: c.pairs, manifolds: c.manifolds, contacts: c.contacts }),
      overflowSteps: c.overflowSteps ?? 0, heldSteps: c.heldSteps ?? 0, step,
    });
    // Holding: read again at the next step, so the hold ends as soon as storage has grown
    if (c.overflow !== 0 && this.solver.holding) this.adaptSoon = true;
  }

  // --- Parameters ------------------------------------------------------------------------------

  /** m/s² (the solver keeps it as up and a size: GpuParams3D.up, gravity). */
  get gravity(): Vec3 {
    const { up, gravity } = this.solver.params;
    return [up[0] * gravity, up[1] * gravity, up[2] * gravity];
  }
  set gravity(value: Vec3) {
    const g = checkGravity(value);
    const size = Math.hypot(g[0], g[1], g[2]);
    // Every body's (and pooled template's) gravity stays finite as f32, or nothing changes
    checkEffectiveGravity(-size, this.maxGravityScale(), 'World.gravity');
    const p = this.solver.params;
    p.gravity = -size;
    // Against gravity; with none, the wind's up (default +y), so a zero-gravity World's aero frame depends on its
    // state alone, not on the gravity it had before (STE-3736). Only aero reads up when gravity is zero.
    p.up = size > 0 ? [-g[0] / size, -g[1] / size, -g[2] / size] : [...this.windUp];
  }
  /**
   * The wind (2026-12-04, STE-3653 D3-5): `velocity` (m/s, world axes), `gust` (a fraction of its
   * speed: travelling gusts along, across and up, default 0.4) and `pressure` (½ρC_d of the air,
   * kg/m³, default 0.72, a flat plate in air). Felt by aero elements (addAero, addCloth's `aero`)
   * only. Default still air. Setting merges the fields given; each is checked (finite; gust and
   * pressure at least 0).
   *
   * `up` (STE-3736): the direction aero takes as up (gusts across and up, height, lift) while gravity is zero,
   * scaled to unit length; default +y. With gravity, up is against gravity, as before, whatever `up` says. So a
   * zero-gravity World's aero depends on its state alone: a World set to zero gravity and one made with it step
   * alike. Not zero.
   */
  get wind(): { velocity: Vec3; gust: number; pressure: number; up: Vec3 } {
    const p = this.solver.params;
    return { velocity: [p.windSpeed * Math.cos(p.windAngle), p.windSpeed * Math.sin(p.windAngle), p.windZ], gust: p.windGust, pressure: p.windPressure, up: [...this.windUp] };
  }
  set wind(value: { velocity?: Vec3; gust?: number; pressure?: number; up?: Vec3 }) {
    if (value === null || typeof value !== 'object') throw new TypeError('World.wind: { velocity?, gust?, pressure?, up? }');
    const { velocity, gust, pressure, up } = value;
    const length = Array.isArray(up) && up.length === 3 && up.every((v) => typeof v === 'number' && Number.isFinite(Math.fround(v))) ? Math.hypot(up[0], up[1], up[2]) : NaN;
    if (up !== undefined && !(length > 0 && Number.isFinite(length))) throw new TypeError('World.wind: up is three finite numbers, not all zero');
    if (velocity !== undefined && !(Array.isArray(velocity) && velocity.length === 3 && velocity.every((v) => typeof v === 'number' && Number.isFinite(Math.fround(v))))) throw new TypeError('World.wind: velocity is three finite numbers (m/s)');
    if (gust !== undefined && !(typeof gust === 'number' && gust >= 0 && Number.isFinite(Math.fround(gust)))) throw new RangeError('World.wind: gust is finite and at least 0');
    if (pressure !== undefined && !(typeof pressure === 'number' && pressure >= 0 && Number.isFinite(Math.fround(pressure)))) throw new RangeError('World.wind: pressure is finite and at least 0 (kg/m³)');
    const p = this.solver.params;
    if (velocity) Object.assign(p, { windSpeed: Math.hypot(velocity[0], velocity[1]), windAngle: Math.atan2(velocity[1], velocity[0]), windZ: velocity[2] });
    if (gust !== undefined) p.windGust = gust;
    if (pressure !== undefined) p.windPressure = pressure;
    if (up) {
      this.windUp = [up[0] / length, up[1] / length, up[2] / length];
      if (p.gravity === 0) p.up = [...this.windUp];
    }
  }
  get dt(): number {
    return this.solver.params.dt;
  }
  set dt(dt: number) {
    checkDt(dt);
    if (this.strandGroups?.size) validateStrandDt(dt, this.units);
    // Every damped body's (and pooled template's) decay exponent stays finite as f32, or nothing changes
    checkEffectiveDamping(this.maxDampingRate(), dt, 'World.dt');
    for (const j of [...this.worldJoints, ...this.pendingWorldJoints]) if (j.policy === 'inertial-hard') this.validateWorldAnchor(j.body, j.anchorWorld, j.anchorBody, dt);
    this.solver.params.dt = dt;
    if (this.ccdRecommended) this.solver.params.ccdMinSpeed = this.ccdSweep / dt;
  }
  get iterations(): number {
    return this.solver.params.iterations;
  }
  set iterations(n: number) {
    this.solver.params.iterations = checkIterations(n);
  }
  /** The resolved resting overlap before any per-pair caps (WorldOptions.contactMargin). */
  get contactMargin(): number {
    return this.solver.params.contactMargin;
  }
  /** WorldOptions.particleIterations: the particle solve's own count, or null (as `iterations`). */
  get particleIterations(): number | null {
    return this.solver.particleIterations;
  }
  set particleIterations(n: number | null) {
    if (n !== null) checkIterations(n, 'World.particleIterations');
    if (n !== null && !(this.maxParticles > 0)) throw new Error('World.particleIterations needs maxParticles');
    this.solver.particleIterations = n;
  }
  /** WorldOptions.particleContactDistance (m); set above 0, the speculative variants compile at the next step and stay. */
  get particleContactDistance(): number {
    return this.solver.params.particleContactDistance;
  }
  set particleContactDistance(distance: number) {
    this.solver.params.particleContactDistance = checkParticleContactDistance(distance, this.maxParticles, 'World.particleContactDistance');
  }

  /**
   * WorldOptions.ccd: `{ minSpeed }` while on (true reads as the speed it stands for at this `dt`), else null; set
   * on, the CCD variants compile at the next step and stay.
   */
  get ccd(): { minSpeed: number } | null {
    const minSpeed = this.solver.params.ccdMinSpeed;
    return minSpeed > 0 ? { minSpeed } : null;
  }
  set ccd(ccd: true | { minSpeed: number } | null) {
    this.setCcd(checkCcd(ccd, 'World.ccd'));
  }
  /** `ccd: true`: minSpeed follows dt (CCD_SWEEP / dt). */
  private ccdRecommended = false;
  private get ccdSweep(): number { return CCD_SWEEP * (this.units?.length ?? 1); }
  private setCcd(minSpeed: number | true): void {
    this.ccdRecommended = minSpeed === true;
    this.solver.params.ccdMinSpeed = minSpeed === true ? this.ccdSweep / this.solver.params.dt : minSpeed;
  }

  /** Experimental spatial SDF collisions. Unassigned boxes/spheres
   * use analytic fields. Fields replace collision geometry only, not mass, inertia or meshes.
   * Automatic GPU bounds/mask/joint filtering; no per-frame pose readback.
   * Contact events aggregate per pair; raycasts query the SDF surface (bounded batches).
   */
  async enableSdfCollisions(bindings: readonly SdfBodyBinding[] = [], params: Partial<CollisionParams> = {}, broadphase: SdfBroadphaseOptions = {}): Promise<void> {
    if(this.destroyed || this.sdfState!=='off') throw new Error('SDF collisions already enabled/preparing, or World destroyed');
    if (this.solver.rigidMarginFraction !== undefined) throw new Error('rigidMarginFraction needs built-in collision');
    if (this.slots.some(b => b?.alive && b.restitution)) throw new Error('Restitution needs built-in collision');
    if (this.slots.some(b => b?.alive && b.solverHull?.rollingCylinder)) throw new Error('Rolling cylinders need built-in collision');
    if (this.solver.sleeping) throw new Error('SDF collisions are refused in a World made with sleep (WorldOptions.sleep): sleeping relies on the built-in broadphase and narrowphase');
    if (this.pendingWorldJoints.length || this.worldJoints.size) throw new Error('Remove world joints before enabling SDF collisions');
    if ([...this.joints, ...this.pendingJoints].some((j) => j.type === 'slider')) throw new Error('Remove sliders before enabling SDF collisions: SDF collisions do not support sliders');
    if ([...this.joints, ...this.pendingJoints].some((j) => j.type === 'hinge')) throw new Error('Remove hinges before enabling SDF collisions: SDF collisions do not support hinges');
    if ([...this.joints, ...this.pendingJoints].some((j) => j.swingTwist)) throw new Error('Remove ball joints with swing-twist limits before enabling SDF collisions: SDF collisions do not support them');
    if(this.fixed) throw new Error("SDF collisions need an adaptive-storage World: this one has storage.growth 'fixed'");
    if (this.maxParticles > 0 || this.maxTargets > 0) throw new Error('SDF collisions are not available in a World with particles (maxParticles) or kinematic targets (maxTargets): particles collide through the built-in narrowphase only');
    if (this.liveCapsules()) throw new Error('SDF collisions do not collide capsules: remove them first (capsules collide through the built-in narrowphase only)');
    if (this.slots.some((b) => b?.alive && b.shape === 'mesh')) throw new Error('SDF collisions do not collide static meshes: remove them first (meshes collide through the built-in geometry path only)');
    if (this.slots.some((b) => b?.alive && b.shape === 'heightfield')) throw new Error('SDF collisions do not collide heightfields: remove them first (heightfields collide through the built-in geometry path only)');
    this.solver.assertBackendSwitchAllowed();
    await this.installSdfCollisions(bindings,params,broadphase);
  }
  /** Apply new/replacement fields and commit body additions/removals. Omitted live bindings persist. */
  async updateSdfCollisions(bindings:readonly SdfBodyBinding[]=[],broadphase:SdfBroadphaseOptions={}):Promise<void> {
    if(this.destroyed||this.sdfState!=='on'||!this.sdfBridge)throw new Error('SDF collisions must be enabled and not preparing');
    await this.installSdfCollisions(bindings,{...this.sdfBridge.params},{...this.sdfBroadphase,...broadphase});
  }
  private async installSdfCollisions(bindings:readonly SdfBodyBinding[],params:Partial<CollisionParams>,broadphase:SdfBroadphaseOptions):Promise<void> {
    const previous=this.sdfBridge, options={...broadphase}, collision={...params};
    this.sdfState='preparing';
    try {
      if(options.maxPairs!==undefined&&(!Number.isSafeInteger(options.maxPairs)||options.maxPairs<1))throw new Error('Invalid SDF broadphase pair capacity');
      const assigned=new Map([...this.sdfBindings].filter(([body])=>body.alive));
      const seen=new Set<Body>(), snapshots=new Map<Field,Field>();
      for(const binding of bindings) {
        if(binding.body.world!==this || !binding.body.alive || seen.has(binding.body)) throw new Error('Invalid or duplicate SDF body binding');
        seen.add(binding.body);
        let field=snapshots.get(binding.field);
        if(!field){field=snapshotSdfField(binding.field,collision.meshVertexContacts);snapshots.set(binding.field,field);}
        assigned.set(binding.body,{field,scale:binding.scale,rotation:binding.rotation ? normalised(binding.rotation) : undefined});
      }
      this.flush();
      if(!this.solver.bodyCount)throw new Error('SDF collisions require at least one allocated body slot');
      const vacant=new AnalyticField({kind:'sphere',radius:.05});
      const retained:boolean[]=[],dead:number[]=[];
      const fields=Array.from({length:this.solver.bodyCount},(_,i)=>{
        const body=this.slots[i];
        retained.push(!!body&&assigned.has(body)&&assigned.get(body)===this.sdfBindings.get(body));
        if(!body){dead.push(i);return {field:vacant};}
        let binding=assigned.get(body);
        if(!binding) {
          if(body.shape==='sphere')binding={field:new AnalyticField({kind:'sphere',radius:body.size[0]/2})};
          else if(body.shape==='box')binding={field:new AnalyticField({kind:'box',halfExtents:body.size.map(v=>v/2) as Vec3})};
          else throw new Error('SDF mode requires an explicit field for each hull in its principal-axis frame');
          assigned.set(body,binding);
        }
        return binding;
      });
      const {SdfCollisionBridge}=await import('../avbd3d/gpu/sdf-bridge.ts');
      if(this.destroyed)throw new Error('World destroyed during SDF setup');
      const {sdfBroadphaseOptions}=await import('../avbd3d/gpu/sdf-broadphase.ts');
      // Size new topology normally, but never truncate the old compact history.
      const capacity=sdfBroadphaseOptions(this.device,fields,options).maxPairs;
      const setupOptions=previous?{...options,maxPairs:Math.max(capacity,previous.capacity)}:options;
      if(this.destroyed)throw new Error('World destroyed during SDF setup');
      const bridge=await SdfCollisionBridge.createAutomatic(this.solver,fields,collision,setupOptions);
      try {
        if(this.destroyed)throw new Error('World destroyed during SDF setup');
        if(previous)bridge.inheritHistory(previous,retained);
        if(dead.length)this.solver.setFilters(dead,dead.map(()=>0),dead.map(()=>0));
        this.solver.setCollisionBackend(bridge);this.sdfBridge=bridge;
        this.sdfBindings=assigned;this.sdfBroadphase=options;this.sdfDirty=false;this.sdfError=null;
      } catch(error){bridge.destroy();throw error;}
    } finally {this.sdfState=this.sdfBridge?'on':'off';}
  }
  /** Diagnostic readback; caller must avoid stepping/refresh while it is pending. */
  async readSdfResults() {
    this.assertSdfReady();
    if (!this.sdfBridge) throw new Error('SDF collisions are not enabled');
    return this.sdfBridge.readResults();
  }
  get sdfCollisionsEnabled(): boolean {return this.sdfBridge!==null&&!this.destroyed;}
  get sdfCollisionsNeedUpdate():boolean {return this.sdfDirty;}
  get sdfCollisionCapacity():number {return this.sdfBridge?.capacity??0;}
  /** Last automatic growth failure; explicit adaptation/update rejects instead. */
  get sdfCollisionError():Error|null {return this.sdfError;}
  /** Read counters and grow candidate/history buffers without a pose/contact readback. */
  async adaptSdfCollisions(read?:GpuCounters3D):Promise<boolean> {
    const bridge=this.sdfBridge;
    if(this.destroyed||!bridge||this.sdfState!=='on'||this.sdfDirty)return false;
    const counters=read??await this.solver.readCounters();
    if(this.destroyed||this.sdfBridge!==bridge||this.sdfState!=='on'||this.sdfDirty)return false;
    if(counters.pairs<=bridge.capacity)return false;
    const next=bridge.grown(counters.pairs);
    try {this.solver.setCollisionBackend(next);this.sdfBridge=next;this.sdfError=null;}
    catch(error){next.destroy();throw error;}
    return true;
  }
  disableSdfCollisions(): void {
    if(this.sdfState==='preparing')throw new Error('Await SDF setup before disabling it');
    if(this.sdfBridge)this.solver.setCollisionBackend(null);
    this.sdfBridge=null;this.sdfState='off';this.sdfBindings.clear();this.sdfDirty=false;this.sdfError=null;
  }
  /** @internal Mutations are staged while enabled; updateSdfCollisions commits their fields. */
  assertMutableTopology(): void {
    this.assertLive('adding or removing bodies');
    if(this.sdfState==='preparing')throw new Error('Await SDF setup before adding or removing bodies');
  }
  /** @internal Stepping, reading, queries and topology changes need the GPU buffers destroy() frees. */
  assertLive(what: string): void {
    if (this.destroyed) throw new Error(`World destroyed: ${what} after destroy()`);
    if (this.gpuError) throw this.gpuError;
  }

  get isDestroyed(): boolean { return this.destroyed; }

  /** Device loss or an automatic GPU read failure. Stop using this world and recreate it. */
  get error(): Error | null { return this.gpuError; }

  /** @internal Release mesh storage on geometry disposal or world destruction, in either order. */
  ownStorageAttribute(attribute: THREE.StorageInstancedBufferAttribute): () => void {
    this.assertLive('creating render storage');
    const renderer = this.renderer;
    if (!renderer) throw new Error('World has no renderer');
    const release = () => {
      if (!this.storageReleases.delete(release)) return;
      releaseStorageAttribute(renderer, attribute);
    };
    this.storageReleases.add(release);
    return release;
  }
  private assertSdfReady():void {
    if(this.sdfState==='preparing'||this.sdfDirty)throw new Error('Await updateSdfCollisions before stepping or querying changed SDF bodies');
  }

  // --- Bodies ----------------------------------------------------------------------------------

  /** Add a box; null when the world is full (maxBodies). */
  addBox(options: BoxOptions): Body | null {
    return this.add('box', options.size, options);
  }

  /** Add a sphere; null when the world is full (maxBodies). */
  addSphere(options: SphereOptions): Body | null {
    const d = checkRadius(options.radius, 'addSphere');
    return this.add('sphere', [d, d, d], options);
  }

  /**
   * Add a capsule (CapsuleOptions); null when the world is full. Collided exactly against boxes,
   * spheres, particles, capsules and native hulls (STE-4440) by the capsule variant of the narrowphase.
   * The first capsule selects the module. During adaptive startup its pipelines are built at the first step.
   * Refused, throwing before anything
   * changes: with SDF collisions on or preparing, and with a caller's contacts module or collision backend.
   */
  addCapsule(options: CapsuleOptions): Body | null {
    this.assertLive('addCapsule');
    const d = checkRadius(options.radius, 'addCapsule');
    const h = checkHalfLength(options.halfLength, 'addCapsule');
    return this.add('capsule', [d, 2 * h + d, d], options);
  }

  /**
   * Add a convex hull (of points, or a shape from convexHull); null when the world is full. It
   * collides as a hull where the device allows (World.hullsEnabled), else as its bounding box. Beside compounds
   * (since 2026-12-04) it collides with their parts as a hull part would; a one-part compound of the same hull
   * behaves the same and steps faster in a big mixed pile (docs/API.md "Native hulls beside compounds").
   */
  addHull(options: HullOptions): Body | null {
    this.assertLive('addHull');
    const shape = options.shape ?? (options.points ? convexHull(options.points) : null);
    if (!shape) throw new Error('addHull: no hull (pass a shape, or points that aren\'t flat or all in one place)');
    return this.addHullShape(shape, options, 'addHull');
  }

  /**
   * Add a faceted cylinder (CylinderOptions, STE-3288): `addHull` of `cylinderHull(radius, halfHeight, segments)`, so
   * it collides as a hull where the device allows (else as its bounding box), its mass and inertia are the prism's,
   * and it is refused where a hull is. Each call makes its own shape (one GPU record); for many
   * alike, `addHull({ shape: cylinderHull(...) })` shares one. Set `rolling: true` for circular tread
   * contacts on convex supports, other treads and terrain. Null when the world is full.
   */
  addCylinder(options: CylinderOptions): Body | null {
    this.assertLive('addCylinder');
    const { radius, halfHeight, segments, rolling = false, ...rest } = options;
    return this.addHullShape(roundShape('cylinder', radius, halfHeight, segments ?? DEFAULT_ROUND_SEGMENTS, 'addCylinder', rolling), rest, 'addCylinder');
  }

  /**
   * Add a faceted cone (ConeOptions, STE-3288): `addHull` of `coneHull(radius, halfHeight, segments)`, as
   * `addCylinder`. The body sits at the cone's centre of mass, halfHeight / 2 below the middle of its height.
   */
  addCone(options: ConeOptions): Body | null {
    this.assertLive('addCone');
    const { radius, halfHeight, segments, ...rest } = options;
    return this.addHullShape(roundShape('cone', radius, halfHeight, segments ?? DEFAULT_ROUND_SEGMENTS, 'addCone'), rest, 'addCone');
  }

  /** addHull, addCylinder and addCone once the shape is made; `what` names the caller in refusals. */
  private addHullShape(shape: HullShape, options: BodyOptions, what: string): Body | null {
    if (shape.rollingCylinder) {
      if (!this.hullsEnabled) throw new Error(`${what}: rolling requires native hull collisions`);
      if (this.solver.customShaders || this.solver.activeCollisionBackend || this.sdfState !== 'off') throw new Error(`${what}: rolling requires the built-in contact and solve shaders`);
    }
    // Native hulls beside compounds (2026-12-04, STE-3343 WC-10): the compound variant that collides hulls as hulls,
    // compiled before a slot is taken
    if (this.solver.hulls && this.liveCompounds()) this.solver.prepareCompounds(true);
    // The points' frame placed as asked (checked first); the body at the centre of mass, on the principal axes
    const pose = copyBodyPatch({ position: options.position, rotation: options.rotation });
    const q = pose.rotation ?? [0, 0, 0, 1];
    const p = pose.position ?? [0, 0, 0];
    const c = rotate(q, shape.center);
    const position: Vec3 = [p[0] + c[0], p[1] + c[1], p[2] + c[2]];
    const rotation = multiply(q, shape.rotation);
    const body = this.add('hull', shape.size, { ...options, position, rotation }, shape);
    if (body && this.capabilities.hullCollisions === 'box-fallback') this.warnOnce('hull-fallback', `${what}: this GPUDevice supports only bounding-box hull collisions; use requireHulls: true to reject this fallback at World.create`);
    return body;
  }

  /**
   * Add a static triangle mesh (docs/WORLD_COLLIDERS_DESIGN.md §7.1, STE-3343 WC-4): a three.js BufferGeometry
   * (its position attribute and index) or { positions, indices? }, cooked here (welded, cleaned, active edges
   * flagged, a BVH built: `body.cook` reports it) and uploaded to the geometry buffer. A fixed body whose
   * position is its box's centre (the geometry's own frame is placed by `position` and `rotation`); every dynamic
   * shape (spheres, particles, capsules from WC-5, boxes and hulls from WC-6) collides with its triangles from their
   * front side (or both, `doubleSided`), and raycasts hit both sides. It moves as any fixed body does (WC-11: moveTo,
   * Target.drive, set({ velocity, angularVelocity }), carrying what rests on it), its pose being its box centre's, as
   * `position` reads; continuous collision treats it as still. Null when the world is full (maxBodies). Throws,
   * changing nothing: on bad geometry (non-finite positions, no triangles left, more than 2^21), with SDF
   * collisions, a collision backend, custom shaders, fixed storage or sensors, and for sensor or mass options.
   * The first mesh compiles the geometry variants; a World that never adds one compiles nothing new.
   */
  addStaticMesh(geometry: StaticMeshGeometry, options: StaticMeshOptions = {}): Body | null {
    const what = 'addStaticMesh';
    this.assertLive(what);
    this.assertMutableTopology();
    checkStaticMeshOptions(options as StaticMeshOptions & Record<string, unknown>, what);
    if (this.sdfState !== 'off') throw new Error(`${what}: SDF collisions do not collide static meshes; disable them first`);
    if (this.solver.activeCollisionBackend) throw new Error(`${what}: static meshes collide only through the built-in geometry path, not a collision backend`);
    if (this.solver.customShaders) throw new Error(`${what}: static meshes need the built-in shaders (this World was made with custom shaders)`);
    if (this.fixed) throw new Error(`${what}: static meshes need adaptive storage (fixed storage does not plan their contacts yet)`);
    if (this.solver.nativeSensorsActive) throw new Error(`${what}: static meshes are not supported in a World with sensors`);
    const pose = copyBodyPatch({ position: options.position, rotation: options.rotation });
    const input = staticMeshInput(geometry, what);
    const cooked = cookTriangleMesh(input, {
      ...(options.weld !== undefined ? { weld: options.weld } : {}),
      ...(options.edgeAngle !== undefined ? { edgeAngle: options.edgeAngle } : {}),
      doubleSided: options.doubleSided ?? false,
    });
    // The hash of the arrays as read (a BufferGeometry's attribute values), so describe can name them
    const assetRef = options.asset === undefined ? null : Object.freeze({ id: options.asset, hash: sceneAssetHash({ type: 'mesh', positions: input.positions, ...(input.indices ? { indices: input.indices } : {}) }) });
    const vec4s = meshRecordVec4s(cooked.triangleCount, cooked.nodeCount, cooked.vertexCount);
    const q = pose.rotation ?? [0, 0, 0, 1];
    const p = pose.position ?? [0, 0, 0];
    const c = rotate(q, cooked.center);
    const position: Vec3 = [p[0] + c[0], p[1] + c[1], p[2] + c[2]];
    // (StorageCapacityError('geometryOffset') past the offsets an f32 holds, changing nothing)
    const offset = this.solver.allocateGeometry(vec4s);
    let body: Body | null = null;
    try {
      // Compiled before any slot is taken, so the flush that uploads the mesh cannot fail on it
      this.solver.prepareGeometry();
      this.solver.writeGeometry(offset, packMeshRecord(cooked));
      const given = Object.freeze({ doubleSided: options.doubleSided ?? false, ...(options.edgeAngle !== undefined ? { edgeAngle: options.edgeAngle } : {}), ...(options.weld !== undefined ? { weld: options.weld } : {}) });
      const info: StaticMeshInfo = Object.freeze({ cook: Object.freeze({ ...cooked.report }), cooked, offset, vec4s, center: Object.freeze([...cooked.center]) as Readonly<Vec3>, options: given });
      body = this.add('mesh', staticMeshSize(cooked.boxMin, cooked.boxMax), {
        position, rotation: q as Quat, fixed: true,
        ...(options.friction !== undefined ? { friction: options.friction } : {}),
        ...(options.restitution !== undefined ? { restitution: options.restitution } : {}),
        ...(options.group !== undefined ? { group: options.group } : {}),
        ...(options.collidesWith !== undefined ? { collidesWith: options.collidesWith } : {}),
        ...(options.reportContacts !== undefined ? { reportContacts: options.reportContacts } : {}),
        ...(options.minContactImpulse !== undefined ? { minContactImpulse: options.minContactImpulse } : {}),
        ...(options.contactForceThreshold !== undefined ? { contactForceThreshold: options.contactForceThreshold } : {}),
      }, null, info);
      if (body) body.assetRef = assetRef;
    } finally {
      if (!body) this.solver.freeGeometry(offset);
    }
    return body;
  }

  /**
   * Add a heightfield (docs/WORLD_COLLIDERS_DESIGN.md §2, §7.2, STE-3343 WC-8): `rows` × `columns` heights over
   * `size` metres (row i along z, column j along x, centred on the heightfield's own origin, up +y), cells split
   * on the diagonal from sample (i, j) to (i + 1, j + 1), optional hole cells, stored once in the geometry
   * buffer as u16 quanta (or f32) with a hole bitset; no cook. A fixed body at its box's centre (the
   * heightfield's own frame is placed by `position` and `rotation`; with `solidHeightfields: 'columns'` the box
   * reaches heightfieldColumnsDepth below the lowest sample and as far above the highest, so a body wholly under is
   * paired). Spheres, capsules, boxes, hulls and particles
   * collide with its triangles from above (one-sided, as a mesh's front), raycasts hit
   * it (both sides) and query snapshots answer for it. Null when the world is full. Throws, changing nothing, on
   * a bad grid (rows or columns outside 2..1025, a heights length other than rows × columns, a non-finite height,
   * a holes length other than the cells, every cell a hole) and with SDF collisions, a collision backend,
   * custom shaders, fixed storage, sensors or sensor and mass options. Without `precision`, a height range whose
   * u16 quanta would be coarser than 1 mm is stored as f32, with a warning. The first heightfield compiles the
   * heightfield variants; a World that never adds one compiles nothing new.
   */
  addHeightfield(options: HeightfieldOptions): Body | null {
    const what = 'addHeightfield';
    this.assertLive(what);
    this.assertMutableTopology();
    checkHeightfieldOptions(options as HeightfieldOptions & Record<string, unknown>, what);
    if (this.sdfState !== 'off') throw new Error(`${what}: SDF collisions do not collide heightfields; disable them first`);
    if (this.solver.activeCollisionBackend) throw new Error(`${what}: heightfields collide only through the built-in geometry path, not a collision backend`);
    if (this.solver.customShaders) throw new Error(`${what}: heightfields need the built-in shaders (this World was made with custom shaders)`);
    if (this.fixed) throw new Error(`${what}: heightfields need adaptive storage (fixed storage does not plan their contacts yet)`);
    if (this.solver.nativeSensorsActive) throw new Error(`${what}: heightfields are not supported in a World with sensors`);
    const pose = copyBodyPatch({ position: options.position, rotation: options.rotation });
    const hf = prepareHeightfield({ heights: options.heights, rows: options.rows, columns: options.columns, size: options.size, holes: options.holes, precision: options.precision }, what);
    const { rows, columns, heights, holes } = options;
    const assetRef = options.asset === undefined ? null : Object.freeze({ id: options.asset, hash: sceneAssetHash({ type: 'heightfield', rows, columns, heights, ...(holes != null ? { holes } : {}) }) });
    const vec4s = heightfieldRecordVec4s(hf.rows, hf.columns, hf.precision === 'f32', hf.holes !== null);
    const q = pose.rotation ?? [0, 0, 0, 1];
    const p = pose.position ?? [0, 0, 0];
    const c = rotate(q, hf.center);
    const position: Vec3 = [p[0] + c[0], p[1] + c[1], p[2] + c[2]];
    const offset = this.solver.allocateGeometry(vec4s);
    let body: Body | null = null;
    try {
      this.solver.prepareHeightfields();
      this.solver.writeGeometry(offset, packHeightfieldRecord(hf));
      // 'columns': the box reaches below the lowest sample (and as far above the highest), so a body wholly under is paired
      const depth = this.solver.solidHeightfields === 'columns' ? heightfieldColumnsDepth(hf) : 0;
      body = this.add('heightfield', staticMeshSize([hf.boxMin[0], hf.boxMin[1] - depth, hf.boxMin[2]], hf.boxMax), {
        position, rotation: q as Quat, fixed: true,
        ...(options.friction !== undefined ? { friction: options.friction } : {}),
        ...(options.restitution !== undefined ? { restitution: options.restitution } : {}),
        ...(options.group !== undefined ? { group: options.group } : {}),
        ...(options.collidesWith !== undefined ? { collidesWith: options.collidesWith } : {}),
        ...(options.reportContacts !== undefined ? { reportContacts: options.reportContacts } : {}),
        ...(options.minContactImpulse !== undefined ? { minContactImpulse: options.minContactImpulse } : {}),
        ...(options.contactForceThreshold !== undefined ? { contactForceThreshold: options.contactForceThreshold } : {}),
      }, null, null, heightfieldInfo(hf, offset, vec4s));
      if (body) body.assetRef = assetRef;
    } finally {
      if (!body) this.solver.freeGeometry(offset);
    }
    if (body && hf.promoted) this.warnOnce('heightfield-precision', `${what}: a height range of ${(65535 * HEIGHTFIELD_U16_QUANTUM).toFixed(3)} m or more quantises coarser than 1 mm in u16; stored as f32 (pass precision: 'u16' to keep the quanta)`);
    return body;
  }

  /**
   * Add a compound body (CompoundOptions, docs/WORLD_COLLIDERS_DESIGN.md §3, STE-3343 WC-10): one body of up to 16 box,
   * sphere, capsule and hull parts, its mass, centre of mass and principal moments composed from them (`massProperties`
   * overrides mass and moments), placed so its parts' frame sits at `position` turned by `rotation` (the body itself is
   * at the centre of mass, on the principal axes). Each part collides with its own friction against floors, boxes,
   * spheres, capsules, particles, other compounds' parts, static meshes and heightfields, through the geometry path's
   * compound variant, compiled here on the first compound (a World that never adds one compiles nothing new; with a mesh
   * or heightfield as well, the variant that has the parts' triangle code); raycasts hit its parts. Null when the world
   * is full. Hull parts (2026-12-04) collide as hulls on every device (their records ride the geometry buffer the
   * geometry path binds already), against capsules too (STE-4440). Throws, changing nothing: on a bad part
   * (naming it and the field), and for a sensor. Native hull bodies collide with its parts as hulls (2026-12-04), through the same variant
   * as hull parts. Refused as meshes are: SDF collisions, a collision backend, custom
   * shaders, fixed storage and sensors.
   */
  addCompound(options: CompoundOptions): Body | null {
    const what = 'addCompound';
    this.assertMutableTopology();
    if (options == null || typeof options !== 'object') throw new TypeError(`${what}: options must be an object`);
    if (options.enabled !== undefined) checkEnabled(options.enabled);
    checkBodyMaterial(options, what);
    if (options.gravityScale !== undefined) this.checkGravityScale(options.gravityScale, what);
    this.checkDamping(options.damping, what);
    if (checkSensor(options.sensor, what, true)) throw new Error(`${what}: a compound cannot be a sensor (docs/WORLD_COLLIDERS_DESIGN.md §4.4)`);
    const pose = copyBodyPatch(options);
    if (options.massProperties) {
      const { mass, moments } = options.massProperties;
      if (!Array.isArray(moments) || moments.length !== 3 || ![mass, ...moments].every(v => Math.fround(v) > 0 && Number.isFinite(Math.fround(v)))) throw new Error('Mass and principal moments must be finite and positive');
    }
    // Parts checked and the mass properties composed, so a caller learns of a bad part before the World's refusals
    const compound = composeCompound(options.parts, { density: options.density, friction: options.friction }, what);
    if (this.sdfState !== 'off') throw new Error(`${what}: SDF collisions do not collide compounds; disable them first`);
    if (this.solver.activeCollisionBackend) throw new Error(`${what}: compounds collide only through the built-in narrowphase, not a collision backend`);
    if (this.solver.customShaders) throw new Error(`${what}: compounds need the built-in shaders (this World was made with custom shaders)`);
    const hasCapsule = compound.children.some((c) => c.shape === 'capsule');
    const hasHull = compound.children.some((c) => c.shape === 'hull');
    const nativeHulls = this.solver.hulls && (this.slots.some((b) => b?.alive && b.shape === 'hull') || [...this.reservations].some((r) => r.state === 'active' && r.hull));
    if (this.fixed) throw new Error(`${what}: compounds need adaptive storage (fixed storage does not plan their contacts yet)`);
    if (this.solver.nativeSensorsActive) throw new Error(`${what}: compounds are not supported in a World with sensors`);
    const shape = compoundShape(compound.children.map((c) => ({ shape: c.shape, position: c.position, rotation: c.rotation, size: c.size, friction: c.friction, ...(c.hull ? { hull: c.hull } : {}) })));
    const place = placeCompound(compound, pose.position ?? [0, 0, 0], pose.rotation ?? [0, 0, 0, 1]);
    // Compiled before any slot is taken, so the flush that uploads the compound cannot fail on it
    this.solver.prepareCompounds(hasHull || nativeHulls, hasCapsule, compound.children.length, compound.children.some((c) => c.hull?.rollingCylinder));
    // What it was given, for describe (STE-3733): parts resolved, the pose as given, and the body's pose as added
    const given = compoundGiven(options.parts, compound, { density: options.density, friction: options.friction }, options.position, options.rotation);
    const body = this.add('compound', [...shape.size] as Vec3, { ...options, position: place.position, rotation: place.rotation }, null, null, null, { shape, mass: compound.mass, moments: compound.moments, given });
    if (body) given.at = { position: [...body.position] as Vec3, rotation: [...body.rotation] as Quat };
    return body;
  }

  /** A live compound exists. */
  private liveCompounds(): boolean {
    return this.slots.some((b) => b?.alive && b.shape === 'compound');
  }

  /** A live capsule exists. */
  private liveCapsules(): boolean {
    return this.slots.some((b) => b?.alive && b.shape === 'capsule');
  }

  /** Whether hulls collide as hulls (the device allows a ninth storage buffer per shader stage). */
  get hullsEnabled(): boolean {
    return this.solver.hulls;
  }

  /** @internal */
  allocateBodyId(): number { return this.bodyIds.allocate(); }

  /** @internal A gravity scale a body of this World may take now (before any change). */
  checkGravityScale(scale: unknown, what: string): number {
    checkGravityScale(scale, what);
    checkEffectiveGravity(this.solver.params.gravity, scale as number, what);
    return scale as number;
  }

  /** @internal A damping pair a body of this World may take now (checked and copied, before any change). */
  checkDamping(value: unknown, what: string, full = false): BodyDamping {
    const pair = checkDamping(value, what, full);
    checkEffectiveDamping(Math.max(pair.linear, pair.angular), this.solver.params.dt, what);
    return pair;
  }

  /** The largest damping rate a live body or an active pool's template has (0 at least: the default). */
  private maxDampingRate(): number {
    let most = 0;
    for (const body of this.slots) if (body?.alive) most = Math.max(most, body.damping.linear, body.damping.angular);
    for (const reservation of this.reservations) if (reservation.state === 'active') most = Math.max(most, reservation.dampingRate);
    for (const set of this.liveSets) most = Math.max(most, set.damping);
    return most;
  }

  /** The largest |gravity scale| a live body or an active pool's template has (1 at least: the default). */
  private maxGravityScale(): number {
    let most = 1;
    for (const body of this.slots) if (body?.alive) most = Math.max(most, Math.abs(body.gravityScale));
    for (const reservation of this.reservations) if (reservation.state === 'active') most = Math.max(most, Math.abs(reservation.gravityScale));
    return most;
  }

  /** @internal Validate authored and uploaded shapes before accepting sensor intent; never flush. */
  prepareSensor(sensor: boolean, hull: boolean): void {
    const active = this.solver.nativeSensorsActive;
    if (sensor) {
      if (this.sdfState !== 'off' || !this.solver.supportsNativeSensors) throw new Error('Sensors require built-in standard collisions, outside SDF preparation');
      if (!this.solver.hulls && (hull || this.slots.some(b => b?.alive && b.shape === 'hull') || [...this.reservations].some(r => r.state === 'active' && r.hull))) {
        throw new Error('Sensors cannot mix with fallback hulls');
      }
      // Uploaded removed unsupported shapes may still need explicit normal parking/flush.
      try {
        this.solver.ensureNativeSensors();
      } catch (error) {
        if (error instanceof Error && error.message === 'Native sensors require standard boxes, spheres or native hulls') {
          throw new Error('Sensors require standard boxes, spheres or native hulls; removed unsupported uploaded slots need an explicit normal flushCommands() before activation', { cause: error });
        }
        throw error;
      }
    } else if (active && hull && !this.solver.hulls) throw new Error('Native sensors cannot mix with fallback hulls');
  }

  private add(shape: 'box' | 'sphere' | 'hull' | 'capsule' | 'mesh' | 'heightfield' | 'compound', size: Vec3, options: BodyOptions, hullShape: HullShape | null = null, mesh: StaticMeshInfo | null = null, heightfield: HeightfieldInfo | null = null, compound: Body['compound'] = null): Body | null {
    this.assertMutableTopology();
    if (options.enabled !== undefined) checkEnabled(options.enabled);
    if (options.enabled === false) this.assertLifecycle();
    // Everything checked (and copied) before a slot, an ID or a hull pin is taken
    const what = shape === 'box' ? 'addBox' : shape === 'sphere' ? 'addSphere' : shape === 'hull' ? 'addHull' : shape === 'mesh' ? 'addStaticMesh' : shape === 'heightfield' ? 'addHeightfield' : shape === 'compound' ? 'addCompound' : 'addCapsule';
    size = checkBodySize(size, what);
    checkBodyMaterial(options, what);
    if (options.contactForceThreshold != null) this.assertContactForces(what);
    if (options.restitution && (this.fixed || this.sdfState !== 'off' || this.solver.customShaders || this.solver.activeCollisionBackend)) {
      throw new Error(`${what}: restitution needs adaptive storage and built-in shaders and collision`);
    }
    if (options.gravityScale !== undefined) this.checkGravityScale(options.gravityScale, what);
    const damping = this.checkDamping(options.damping, what);
    const sensor = checkSensor(options.sensor, what, true);
    const properties = options.massProperties;
    let massProperties: BodyOptions['massProperties'];
    if (properties) {
      const { mass, moments } = properties;
      if (!Array.isArray(moments) || moments.length !== 3 || ![mass, ...moments].every(v => Math.fround(v) > 0 && Number.isFinite(Math.fround(v)))) throw new Error('Mass and principal moments must be finite and positive');
      massProperties = { mass, moments: [...moments] as Vec3 };
    }
    options = { ...options, ...copyBodyPatch(options), damping, sensor, massProperties } as BodyOptions;
    // A removed body's slot first, else the next one past the end (past any reserved tail)
    const index = this.free.length ? this.free[this.free.length - 1] : this.solver.bodyCount + this.appends.length;
    if (index >= this.maxBodies) return null;
    if (this.bodyIds.remaining < 1) throw new Error('Body lifetime IDs exhausted');
    if (shape === 'capsule') this.prepareCapsules();
    // Obtain the solver's exact capacity error before activating sensor resources.
    if (this.fixed && hullShape && this.solver.hulls && !this.solver.canPinHull(hullShape)) this.solver.pinHull(hullShape);
    this.prepareSensor(sensor, shape === 'hull');
    // Fixed storage: the hull's room is taken now (or refused) rather than at the next flush
    const pin = this.fixed && hullShape && this.solver.hulls ? hullShape : null;
    if (pin) this.solver.pinHull(pin);
    let body: Body;
    try {
      body = new Body(this, index, shape, size, options, hullShape);
      body.mesh = mesh;
      body.heightfield = heightfield;
      body.compound = compound;
    } catch (error) {
      if (pin) this.solver.unpinHull(pin);
      throw error;
    }
    if (pin) this.hullPins.set(body, pin);
    if (this.free.length) this.free.pop();
    this.occupy(body);
    return body;
  }

  /**
   * Check support and select the capsule module before any slot or ID is taken.
   */
  private prepareCapsules(): void {
    if (this.sdfState !== 'off') throw new Error('addCapsule: SDF collisions do not collide capsules; disable them first');
    if (this.solver.activeCollisionBackend) throw new Error('addCapsule: capsules collide only through the built-in narrowphase, not a collision backend');
    if (this.solver.customShaders) throw new Error('addCapsule: capsules need the built-in shaders (this World was made with custom shaders)');
    this.solver.prepareCapsules();
  }

  /** Put a new body in its (free) slot: its full record, filters and report word go next flush. */
  private occupy(body: Body): void {
    const index = body.index;
    this.slots[index] = body;
    this.vacancies.delete(index);
    body.written = ++this.writes;
    for (const field of bodyFields) body.revisions[field] = body.written;
    body.addedAt = this.steps + 1;
    this.rewatches.add(index);
    // A slot freed since the last step: its parking write is superseded. Reuse an unflushed slot
    // in place; appending twice would shift GPU body IDs.
    this.stage(index, body);
    this.refilters.add(index);
    this.reauxes.add(index);
    if (!body.enabledState) this.lifecycleDirty.add(body);
    if(this.sdfBridge)this.sdfDirty=true;
    this.liveVersion++;
  }

  /** A full record for a slot at the next flush (null: a vacant reserved slot's). */
  private stage(index: number, body: Body | null): void {
    if (index >= this.solver.bodyCount) this.appends[index - this.solver.bodyCount] = body;
    else this.rewrites.set(index, body);
  }

  /** The body's full record is staged (so later field writes ride on it). */
  private staged(body: Body): boolean {
    const i = body.index;
    return i >= this.solver.bodyCount ? this.appends[i - this.solver.bodyCount] === body : this.rewrites.get(i) === body;
  }

  // --- Reservations (three-avbd/pool) ------------------------------------------------------------

  /**
   * @internal Reserve `capacity` slots (free holes first, then the tail) and pin `hull`, all or
   * nothing, before any body or ID exists. Ordinary adds never take reserved slots.
   */
  reserveBodies(capacity: number, hull: HullShape | null, gravityScale = 1, dampingRate = 0, sensor = false, contactForceThreshold: number | null = null): Reservation | ReserveFailure {
    this.assertLive('BodyPool.create');
    checkSensor(sensor, 'BodyPool.create');
    this.checkGravityScale(gravityScale, 'BodyPool.create');
    this.checkDamping({ linear: dampingRate }, 'BodyPool.create');
    if (!this.fixed) return 'fixed-storage-required';
    if (this.sdfState !== 'off' || this.solver.activeCollisionBackend || this.solver.customShaders) return 'unsupported-backend';
    if (hull && !this.solver.hulls) return 'resource-limit';
    // Hull room held by removed bodies' records is freed when their parking writes are flushed
    if (!sensor && !this.solver.nativeSensorsActive && hull && !this.solver.canPinHull(hull)) this.flush();
    const tail = this.maxBodies - (this.solver.bodyCount + this.appends.length);
    if (this.free.length + tail < capacity) return 'capacity';
    if (hull && !this.solver.canPinHull(hull)) return 'resource-limit';
    if (sensor && !this.solver.supportsNativeSensors) return 'unsupported-backend';
    this.prepareSensor(sensor, hull !== null);
    if (hull) this.solver.pinHull(hull);
    const indices: number[] = [];
    while (indices.length < capacity && this.free.length) indices.push(this.free.pop()!);
    while (indices.length < capacity) {
      indices.push(this.solver.bodyCount + this.appends.length);
      this.appends.push(null);
    }
    const reservation: Reservation = { capacity, indices: Object.freeze(indices), vacant: [...indices].reverse(), live: new Set(), hull, gravityScale, dampingRate, sensor, contactForceThreshold, state: 'active' };
    for (const index of indices) {
      this.owners[index] = reservation;
      // A hole's parking write (if any) becomes the vacant record
      this.stage(index, null);
      this.vacancies.add(index);
      this.rewatches.add(index);
      this.reauxes.add(index);
    }
    this.reservations.add(reservation);
    return reservation;
  }

  /**
   * @internal Submit a new reservation's vacant records (with whatever else is queued) and wait
   * for the GPU, checking for errors. A failure after submission invalidates the World.
   */
  async prewarmReservation(reservation: Reservation): Promise<void> {
    const device = this.device;
    device.pushErrorScope('out-of-memory');
    device.pushErrorScope('validation');
    try {
      this.flush();
    } catch (error) {
      // Pop the scopes anyway; nothing awaits them on this path
      void Promise.all([device.popErrorScope(), device.popErrorScope()]).catch(() => undefined);
      throw error;
    }
    const scopes = Promise.all([device.popErrorScope(), device.popErrorScope()]);
    const [errors] = await Promise.all([scopes, device.queue.onSubmittedWorkDone()]);
    const error = errors.find(e => e);
    if (error && !this.destroyed) this.gpuError ??= new Error(`three-avbd: GPU error preparing a body pool: ${error.message}. Recreate the World.`);
    if (this.destroyed || this.gpuError || reservation.state !== 'active') throw this.gpuError ?? new Error('World destroyed during BodyPool.create');
  }

  /** @internal A fresh enabled body in one of the reservation's vacant slots (or why not). */
  acquireReserved(reservation: Reservation, shape: 'box' | 'sphere' | 'hull', size: Vec3, options: BodyOptions, publicHull: HullShape | null): Body | 'capacity' | 'id-exhausted' | 'disposed' {
    if (reservation.state !== 'active' || this.destroyed || this.gpuError) return 'disposed';
    if (!reservation.vacant.length) return 'capacity';
    if (this.bodyIds.remaining < 1) return 'id-exhausted';
    // (World.gravity keeps the reservation's template scale valid; checked again before an ID is taken)
    if (options.gravityScale !== undefined) this.checkGravityScale(options.gravityScale, 'BodyPool.tryAcquire');
    const damping = this.checkDamping(options.damping, 'BodyPool.tryAcquire');
    const sensor = checkSensor(options.sensor, 'BodyPool.tryAcquire', true);
    this.prepareSensor(sensor, shape === 'hull');
    const index = reservation.vacant[reservation.vacant.length - 1];
    const body = new Body(this, index, shape, [size[0], size[1], size[2]], { ...options, damping, sensor, enabled: true }, publicHull);
    reservation.vacant.pop();
    body.solverHull = reservation.hull ?? publicHull;
    body.owner = reservation;
    reservation.live.add(body);
    this.occupy(body);
    return body;
  }

  /**
   * @internal Remove the reservation's live bodies and give its slots back to ordinary use, then
   * its hull pin. Idempotent; after destroy or device loss only the bookkeeping is dropped.
   */
  releaseReservation(reservation: Reservation): void {
    if (reservation.state !== 'active') return;
    const usable = !this.destroyed && !this.gpuError;
    if (usable) for (const body of [...reservation.live]) body.remove();
    else for (const joint of [...this.worldJoints, ...this.pendingWorldJoints]) {
      if (reservation.live.has(joint.body)) this.removeWorldJoint(joint);
    }
    reservation.state = 'disposed';
    reservation.live.clear();
    reservation.vacant.length = 0;
    this.reservations.delete(reservation);
    if (!usable) return;
    for (const index of reservation.indices) {
      this.owners[index] = null;
      this.free.push(index);
    }
    // Leases' records keep their solver references until their parking writes at the next flush
    if (reservation.hull) this.solver.unpinHull(reservation.hull);
  }

  /** The bodies in the world, in slot order. */
  get bodies(): Body[] {
    return this.slots.filter((b): b is Body => b !== null && b !== undefined);
  }

  /** Capacity is storage occupancy, not a dispatch or whole-engine GPU memory budget. */
  get bodyStats() {
    const bodies = this.bodies;
    const enabled = bodies.filter(body => body.enabled).length;
    let reserved = 0, reservedAvailable = 0, pooled = 0;
    for (const r of this.reservations) { reserved += r.capacity; reservedAvailable += r.vacant.length; pooled += r.live.size; }
    const ordinary = bodies.length - pooled;
    return Object.freeze({ capacity: this.maxBodies, live: bodies.length, enabled, disabled: bodies.length - enabled,
      available: this.maxBodies - ordinary - reserved, reserved, reservedAvailable,
      allocatedSlots: this.solver.bodyCount + this.appends.length, remainingBodyIds: this.bodyIds.remaining });
  }

  private assertLifecycle(body?: Body): void {
    this.assertLive('body lifecycle');
    if (body) {
      assertOwner(this, body);
      if (!body.alive) throw new BodyLifecycleError('Body was removed');
    }
    if (this.sdfState === 'preparing' || !this.capabilities.bodyActivation) throw new UnsupportedLifecycleError();
  }

  /** @internal Body lifecycle commands are validated atomically before CPU intent changes. */
  setEnabled(body: Body, enabled: boolean): void {
    checkEnabled(enabled);
    this.assertLifecycle(body);
    if (body.enabledState === enabled) return;
    this.validateWorldAnchorBody(body);
    body.enabledState = enabled;
    body.written = ++this.writes;
    this.coldBodies.add(body);
    this.lifecycleDirty.add(body);
    this.liveVersion++;
  }

  /** @internal Reset uses current GPU pose; explicit fields keep ordinary last-write ordering. */
  resetBody(body: Body, state: BodyState): void {
    this.assertLifecycle(body);
    const patch = resetBodyPatch(state);
    assertMovable(body, patch, 'Body.reset');
    this.write(body, patch);
    this.impulses.delete(body);
    this.forces.delete(body);
    this.resets.add(body);
    this.coldBodies.add(body);
    this.lifecycleDirty.add(body);
    // New/reused full records also need explicit reset velocities restored AFTER the pass.
    const pending = this.patches.get(body) ?? { fields: new Set<BodyField>(), fixed: false };
    for (const field of bodyFields) if (patch[field]) pending.fields.add(field);
    this.patches.set(body, pending);
  }

  /** Bumped whenever bodies come or go (BodyMesh redraws its list then). */
  get version(): number {
    return this.liveVersion;
  }

  /** @internal Body.set / setFixed: merge masked assignments for the next flush. */
  write(body: Body, patch: BodyPatch, fixed = false): void {
    assertOwner(this, body);
    if (!body.alive) return;
    this.validateWorldAnchorBody(body, patch);
    if (this.sliding.has(body)) patch = { velocity: [0, 0, 0], angularVelocity: [0, 0, 0], ...patch };
    this.moves.delete(body);
    this.sliding.delete(body);
    body.target = null;
    body.written = ++this.writes;
    assignBodyPatch(body.state, body.revisions, patch, body.written);
    // A fixed body set somewhere else: what slept on it may have lost its support, and the GPU's
    // probe sees only where it lands (moveTo slides it instead, and the sleep passes follow it)
    if (this.solver.sleeping && body.fixed && !fixed && (patch.position || patch.rotation)) this.solver.wakeAll();
    if (this.staged(body)) return;
    const pending = this.patches.get(body) ?? { fields: new Set<BodyField>(), fixed: false };
    for (const field of bodyFields) if (patch[field]) pending.fields.add(field);
    pending.fixed ||= fixed;
    this.patches.set(body, pending);
  }

  /** @internal Body.remove: its joints go, and it's parked out of the way. */
  removeBody(body: Body): void {
    assertOwner(this, body);
    this.assertMutableTopology();
    body.frozen = { position: body.position, rotation: body.rotation, velocity: body.velocity, angularVelocity: body.angularVelocity };
    this.resets.delete(body);
    this.lifecycleDirty.delete(body);
    this.coldBodies.delete(body);
    for (const j of [...this.joints, ...this.pendingJoints]) if (j.a === body || j.b === body) j.remove();
    for (const j of [...this.worldJoints, ...this.pendingWorldJoints]) if (j.body === body) this.removeWorldJoint(j);
    // Its distance constraints and attachments go, and a target lets go of it before its slot is reused
    for (const d of [...this.distances, ...this.pendingDistances]) if (d.ends.some(([a, b]) => ('body' in a && a.body === body) || ('body' in b && b.body === body))) d.remove();
    for (const a of [...this.attachments, ...this.pendingAttachments]) if (a.to === body) a.remove();
    if (this.drivers.has(body)) this.unlinkBody(body);
    this.patches.delete(body);
    this.moves.delete(body);
    this.sliding.delete(body);
    body.target = null;
    this.impulses.delete(body);
    this.forces.delete(body);
    if (this.strandGroups) for (const group of this.strandGroups) if (group.parent === body) group.handle.remove();
    this.slots[body.index] = null;
    // A slot the World kept awake for it is let go (the next occupant's allowSleep is its own)
    this.wakes.delete(body);
    this.resleeps.delete(body);
    if (this.sleepless.delete(body.index)) this.solver.setAllowSleep([body.index], true);
    // A fixed body removed: what slept on it wakes (its record is parked far off, where no probe finds them)
    if (this.solver.sleeping && body.fixed) this.solver.wakeAll();
    this.retiredBodies.retire(body, this.steps);
    this.reporting.delete(body);
    this.forceReporting.delete(body);
    this.rewatches.add(body.index);
    // The slot's aux record back to the default (or the next occupant's, if it is reused first)
    this.reauxes.add(body.index);
    // A static mesh's record: its block is free for the next one (the parking write below lands first)
    if (body.mesh) this.solver.freeGeometry(body.mesh.offset);
    if (body.heightfield) this.solver.freeGeometry(body.heightfield.offset);
    const pin = this.hullPins.get(body);
    // Its record keeps the solver's reference until the parking write below is flushed
    if (pin) { this.hullPins.delete(body); this.solver.unpinHull(pin); }
    // Parked: fixed, small, far off, a slot of space each
    body.state = { position: [PARK + 2 * body.index, PARK, PARK], rotation: [0, 0, 0, 1], velocity: [0, 0, 0], angularVelocity: [0, 0, 0] };
    body.written = ++this.writes;
    const owner = body.owner;
    if (owner && owner.state === 'active' && this.owners[body.index] === owner) {
      // Back to its pool, as a vacant record: parked, disabled, no filters or report word
      owner.live.delete(body);
      owner.vacant.push(body.index);
      this.vacancies.add(body.index);
      this.stage(body.index, null);
    } else {
      this.free.push(body.index);
      this.stage(body.index, body);
    }
    if(this.sdfBridge)this.sdfDirty=true;
    this.liveVersion++;
  }

  // --- Joints ----------------------------------------------------------------------------------

  /**
   * Join two bodies at their anchors, rigidly or (type 'ball') free to turn, until (optionally) it
   * breaks. A rigid joint holds the bodies' rotations equal unless told another turn to hold
   * (`rest`), and can bend for good under load (`yieldForce`), and break once it has bent too far
   * (`breakBend`).
   */
  addJoint(a: Body, b: Body, options: JointOptions = {}): Joint {
    this.checkPair(a, b, 'addJoint');
    checkTorqueOptions(options);
    if (options.swingTwist !== undefined && options.type !== 'ball') throw new Error("addJoint: 'swingTwist' is for ball joints (type: 'ball')");
    if (options.type === 'hinge') return this.addHinge(a, b, options);
    if (options.type === 'slider') return this.addSlider(a, b, options);
    for (const key of ['axisA', 'axisB', 'limits', 'motor'] as const) {
      if (options[key] !== undefined) throw new Error(`addJoint: '${key}' is for hinges and sliders (type: 'hinge' or 'slider')`);
    }
    if (options.swingTwist !== undefined) return this.addSwingTwist(a, b, options);
    const { rest, yieldForce, breakBend, swingTwist: _none, ...others } = options;
    if (options.type === 'ball' && (rest !== undefined || yieldForce !== undefined || breakBend !== undefined || options.yieldTorque !== undefined)) {
      throw new Error("addJoint: a ball joint has no angle lock to hold a turn or to bend: 'rest', 'yieldForce', 'yieldTorque' and 'breakBend' are for fixed joints");
    }
    if (options.type === 'ball' && options.breakTorque !== undefined) throw new Error("addJoint: a ball joint without swingTwist has no angle lock to carry a torque: 'breakTorque' is for fixed joints, hinges and swing-twist limits (break a ball joint on its pull: breakForce with breakOnPull)");
    if (yieldForce !== undefined && !(yieldForce >= 0)) throw new Error(`addJoint: yieldForce is a force of at least 0, not ${yieldForce}`);
    const yieldAt = yieldForce ?? options.yieldTorque;
    if (breakBend !== undefined) {
      checkBreakBend(breakBend, 'addJoint');
      if (breakBend < Infinity && !(yieldAt !== undefined && yieldAt < Infinity)) throw new Error('addJoint: breakBend limits how far a plastic joint bends: it needs a yieldForce (or yieldTorque)');
    }
    const breakForce = options.breakForce ?? Infinity;
    if (!(breakForce >= 0)) throw new Error(`addJoint: breakForce is a force of at least 0, not ${breakForce}`);
    // The turn to hold: as given, or as the bodies are (by the poses the world knows). Everything
    // is checked here, at the call: a joint the solver would refuse must never wait in the queue
    const restRotation =
      rest == null ? undefined
      : rest === 'current' ? unitRotation(relativeRotation(a.rotation, b.rotation), "addJoint: rest 'current' (from the bodies' rotations)")
      : unitRotation(rest, 'addJoint: rest');
    // Joints that will not do what their options say, for joints that are made (thresholds compared in their own units)
    const [yields, breaks, unit] = options.yieldTorque !== undefined ? [options.yieldTorque, options.breakTorque ?? Infinity, 'Torque'] : [yieldForce, breakForce, 'Force'];
    if (yields !== undefined && yields < Infinity && breaks < Infinity) {
      if (yields >= breaks) {
        this.warnOnce('never yields', `addJoint: yield${unit} (${yields}) is not below break${unit} (${breaks}), so the joint breaks before it can yield and never bends: lower yield${unit}, or raise break${unit}`);
      } else if (!options.breakOnPull && !(breakBend !== undefined && breakBend < Infinity)) {
        this.warnOnce('sudden jumps only', `addJoint: breakForce (${breakForce}) is above yieldForce (${yieldForce}), and a joint that yields is cut back to its yield every iteration: it breaks only on a sudden jump of its torque, never under a sustained overload. Add breakBend (the bend, in radians, past which it breaks) or breakOnPull (breakForce then limits its pull too, in newtons) to have a load tear it`);
      }
    }
    this.checkJointRoom();
    const joint = new Joint(this, a, b, { ...others, restRotation, yieldForce, breakBend, initialPenalty: this.initialPenalty });
    this.pendingJoints.push(joint);
    return joint;
  }

  /** addJoint for type 'hinge': everything checked here, so a hinge the solver would refuse never waits in the queue. */
  private addHinge(a: Body, b: Body, options: JointOptions): Joint {
    if (options.yieldForce !== undefined || options.yieldTorque !== undefined || options.breakBend !== undefined) {
      throw new Error("addJoint: a hinge neither yields nor bends: 'yieldForce', 'yieldTorque' and 'breakBend' are for fixed joints");
    }
    if (this.sdfState !== 'off' || this.solver.activeCollisionBackend || this.solver.customShaders) {
      throw new Error('addJoint: hinges need the built-in solve shaders and the standard collision backend (not SDF collisions or custom shaders)');
    }
    const breakForce = options.breakForce ?? Infinity;
    if (!(breakForce >= 0)) throw new Error(`addJoint: breakForce is a force of at least 0, not ${breakForce}`);
    const axisA = unitVector(options.axisA, "addJoint: a hinge's axisA");
    const [lower, upper] = options.limits ?? [-Infinity, Infinity];
    if (options.limits !== undefined && (!Array.isArray(options.limits) || options.limits.length !== 2)) throw new Error('addJoint: limits is [lower, upper] (rad)');
    checkHingeLimits(lower, upper, 'addJoint');
    const motor = options.motor ? checkMotor(options.motor as HingeMotor, 'addJoint') : null;
    // The angle-0 pose: as given, or as the bodies are (as the world knows them: see JointOptions.rest)
    let rest =
      options.rest == null || options.rest === 'current'
        ? unitRotation(relativeRotation(a.rotation, b.rotation), "addJoint: the hinge's rest (from the bodies' rotations)")
        : unitRotation(options.rest, 'addJoint: rest');
    let axisB: Vec3;
    if (options.axisB !== undefined) {
      axisB = unitVector(options.axisB, "addJoint: a hinge's axisB");
      // Turn the rest the least that takes b's axis onto a's
      rest = normalised(multiply(shortestTurn(rotate(rest, axisB), axisA), rest));
    } else {
      axisB = rotate([-rest[0], -rest[1], -rest[2], rest[3]], axisA);
    }
    this.checkJointRoom();
    const joint = new Joint(this, a, b, {
      type: 'hinge', anchorA: options.anchorA, anchorB: options.anchorB, breakForce, breakOnPull: options.breakOnPull, breakTorque: options.breakTorque,
      restRotation: rest, axisA, axisB, limits: [lower, upper], motor,
    });
    this.pendingJoints.push(joint);
    return joint;
  }

  /** addJoint for type 'slider': everything checked here, as addHinge. */
  private addSlider(a: Body, b: Body, options: JointOptions): Joint {
    if (options.yieldForce !== undefined || options.yieldTorque !== undefined || options.breakBend !== undefined) {
      throw new Error("addJoint: a slider neither yields nor bends: 'yieldForce', 'yieldTorque' and 'breakBend' are for fixed joints");
    }
    if (options.axisB !== undefined) throw new Error("addJoint: a slider's axis is axisA; its bodies keep the turn `rest` (default: as they are)");
    if (this.sdfState !== 'off' || this.solver.activeCollisionBackend || this.solver.customShaders) {
      throw new Error('addJoint: sliders need the built-in solve shaders and the standard collision backend (not SDF collisions or custom shaders)');
    }
    const breakForce = options.breakForce ?? Infinity;
    if (!(breakForce >= 0)) throw new Error(`addJoint: breakForce is a force of at least 0, not ${breakForce}`);
    const axisA = unitVector(options.axisA, "addJoint: a slider's axisA");
    const [lower, upper] = options.limits ?? [-Infinity, Infinity];
    if (options.limits !== undefined && (!Array.isArray(options.limits) || options.limits.length !== 2)) throw new Error('addJoint: limits is [lower, upper] (m)');
    checkSliderLimits(lower, upper, 'addJoint');
    const motor = options.motor ? checkSliderMotor(options.motor as SliderMotor, 'addJoint') : null;
    const rest =
      options.rest == null || options.rest === 'current'
        ? unitRotation(relativeRotation(a.rotation, b.rotation), "addJoint: the slider's rest (from the bodies' rotations)")
        : unitRotation(options.rest, 'addJoint: rest');
    this.checkJointRoom();
    const joint = new Joint(this, a, b, {
      type: 'slider', anchorA: options.anchorA, anchorB: options.anchorB, breakForce, breakOnPull: options.breakOnPull, breakTorque: options.breakTorque,
      restRotation: rest, axisA, axisB: rotate([-rest[0], -rest[1], -rest[2], rest[3]], axisA), limits: [lower, upper], motor,
    });
    this.pendingJoints.push(joint);
    return joint;
  }

  /** addJoint for a ball joint with swing-twist limits: everything checked here, as addHinge. */
  private addSwingTwist(a: Body, b: Body, options: JointOptions): Joint {
    if (options.yieldForce !== undefined || options.yieldTorque !== undefined || options.breakBend !== undefined) {
      throw new Error("addJoint: a ball joint has no angle lock to bend: 'yieldForce', 'yieldTorque' and 'breakBend' are for fixed joints");
    }
    if (this.sdfState !== 'off' || this.solver.activeCollisionBackend || this.solver.customShaders) {
      throw new Error('addJoint: swing-twist limits need the built-in solve shaders and the standard collision backend (not SDF collisions or custom shaders)');
    }
    const breakForce = options.breakForce ?? Infinity;
    if (!(breakForce >= 0)) throw new Error(`addJoint: breakForce is a force of at least 0, not ${breakForce}`);
    const limits = options.swingTwist;
    if (limits === null || typeof limits !== 'object') throw new Error('addJoint: swingTwist is { axisA, swing?, twist?, swingAxisA? }');
    const axisA = unitVector(limits.axisA, 'addJoint: swingTwist.axisA');
    let swingAxisA: Vec3 | undefined;
    if (limits.swingAxisA !== undefined) {
      swingAxisA = unitVector(limits.swingAxisA, 'addJoint: swingTwist.swingAxisA');
      const d = swingAxisA[0] * axisA[0] + swingAxisA[1] * axisA[1] + swingAxisA[2] * axisA[2];
      if (Math.abs(d) > 1 - 1e-6) throw new Error('addJoint: swingTwist.swingAxisA lies along axisA: it must point off the twist axis');
    }
    let swing: [number, number] | null = null;
    if (limits.swing !== undefined) {
      const given = typeof limits.swing === 'number' ? [limits.swing, limits.swing] : limits.swing;
      if (!Array.isArray(given) || given.length !== 2) throw new Error('addJoint: swingTwist.swing is a half-angle or [about y, about z] (rad)');
      checkSwingLimit(given, 'addJoint: swingTwist.swing');
      swing = [given[0], given[1]];
    }
    let twist: [number, number] | null = null;
    if (limits.twist !== undefined) {
      if (!Array.isArray(limits.twist) || limits.twist.length !== 2) throw new Error('addJoint: swingTwist.twist is [lower, upper] (rad)');
      checkHingeLimits(limits.twist[0], limits.twist[1], 'addJoint: swingTwist.twist');
      twist = [limits.twist[0], limits.twist[1]];
    }
    if (!swing && !twist) throw new Error('addJoint: swingTwist limits the swing, the twist or both: give swing or twist (without either, use a plain ball joint)');
    const rest =
      options.rest == null || options.rest === 'current'
        ? unitRotation(relativeRotation(a.rotation, b.rotation), "addJoint: the ball joint's rest (from the bodies' rotations)")
        : unitRotation(options.rest, 'addJoint: rest');
    const frame = swingTwistFrame(axisA, swingAxisA);
    // The y axis the frame took (swingAxisA made perpendicular, or the default)
    const y = rotate([frame[0], frame[1], frame[2], frame[3]], [0, 1, 0]);
    this.checkJointRoom();
    const swingTwist: SwingTwistInfo = Object.freeze({
      axisA: Object.freeze([...axisA]) as unknown as Vec3,
      swingAxisA: Object.freeze([...y]) as unknown as Vec3,
      swing: swing ? Object.freeze(swing) : null,
      twist: twist ? Object.freeze(twist) : null,
    });
    const joint = new Joint(this, a, b, {
      type: 'ball', anchorA: options.anchorA, anchorB: options.anchorB, breakForce, breakOnPull: options.breakOnPull, breakTorque: options.breakTorque,
      restRotation: rest, swingTwist, frame: [frame[0], frame[1], frame[2], frame[3]], swingAxisGiven: swingAxisA ?? null,
    });
    this.pendingJoints.push(joint);
    return joint;
  }

  /** @internal Joint.setMotor: a placed joint's motor goes to the solver now; a queued one's with it. `before`: the motor it replaces. */
  retargetMotor(joint: Joint, was: HingeMotor | SliderMotor | null = null): void {
    if (joint.slot < 0 || this.destroyed || this.gpuError) return;
    if (joint.type === 'slider') {
      const kind = (x: SliderMotor | null) => (x === null ? 'none' : x.type === 'position' && x.stiffness !== undefined ? 'soft' : x.type);
      const now = joint.sliderMotor;
      this.solver.setSliderMotor(joint.slot, now ? sliderDrive(now) : null, now !== null && kind(now) !== 'soft' && kind(now) === kind(was as SliderMotor | null));
      return;
    }
    const m = joint.motor;
    const before = was as HingeMotor | null;
    const hard = (x: HingeMotor | null) => x?.type === 'position' && x.stiffness === undefined;
    if (m?.type === 'position') this.solver.setHingeServo(joint.slot, motorSpec(m) as HingeServo, hard(m) && hard(before));
    else this.solver.setHingeMotor(joint.slot, m?.speed ?? 0, m?.maxTorque ?? 0, before?.type === 'position');
  }

  /** A spring between two bodies' anchors, pulling (or pushing) them towards its rest length. */
  addSpring(a: Body, b: Body, options: SpringOptions): Joint {
    this.checkPair(a, b, 'addSpring');
    const anchorA = options.anchorA ?? [0, 0, 0];
    const anchorB = options.anchorB ?? [0, 0, 0];
    // At rest where it's added, unless told otherwise
    const at = (body: Body, anchor: Vec3) => {
      const r = rotate(body.rotation, anchor);
      const p = body.position;
      return [p[0] + r[0], p[1] + r[1], p[2] + r[2]];
    };
    const [pa, pb] = [at(a, anchorA), at(b, anchorB)];
    const rest = options.rest ?? Math.hypot(pa[0] - pb[0], pa[1] - pb[1], pa[2] - pb[2]);
    this.checkJointRoom();
    const spring = new Joint(this, a, b, { anchorA, anchorB, stiffness: options.stiffness, restLength: rest, spring: true });
    this.pendingJoints.push(spring);
    return spring;
  }

  /** Hard ball joint to an authored world point. Built-in standard backend only; no body is allocated. */
  addWorldJoint(body: Body, options: WorldJointOptions): WorldJoint {
    this.assertWorldJointBody(body, 'addWorldJoint');
    if (options === null || typeof options !== 'object' || Array.isArray(options)) throw new TypeError('addWorldJoint: options must be an object');
    for (let object: object | null = options; object && object !== Object.prototype; object = Object.getPrototypeOf(object)) {
      for (const key of Reflect.ownKeys(object)) if (key !== 'anchorWorld' && key !== 'anchorBody' && key !== 'policy') throw new TypeError(`addWorldJoint: unsupported option ${String(key)}`);
    }
    const policy = options.policy === undefined ? 'legacy' : options.policy;
    checkWorldAnchorPolicy(policy);
    if (policy === 'inertial-hard' && !this.solver.supportsNativeSensors) throw new Error('World-anchor policy requires built-in standard shaders');
    const target = worldAnchor(options.anchorWorld, 'addWorldJoint.anchorWorld');
    const local = worldAnchor(options.anchorBody === undefined ? [0, 0, 0] : options.anchorBody, 'addWorldJoint.anchorBody');
    const size = body.size;
    if (!Number.isFinite(Math.fround(size[0] ** 2 + size[1] ** 2 + size[2] ** 2))) throw new RangeError('addWorldJoint: torque arm must be finite as f32');
    if (policy === 'inertial-hard') this.validateWorldAnchor(body, target, local);
    this.checkJointRoom();
    const joint = new WorldJoint(this, body, target, local, policy);
    this.pendingWorldJoints.push(joint);
    return joint;
  }

  private validateWorldAnchor(body: Body, target: Vec3, local: Vec3, dt = this.dt, fixed = body.fixed, patch: BodyPatch = {}): void {
    checkWorldAnchorCoordinates(patch.position ?? body.state.position, target, local);
    const r = this.rigid(body, fixed);
    worldAnchorFloor({ mass: r.mass, moments: r.moment }, dt, local, this.units ? unitScale(this.units, 0, 1, -2) : 1);
  }

  /** @internal Validate the whole proposed transition before changing CPU intent or queues. */
  validateWorldAnchorBody(body: Body, patch: BodyPatch = {}, fixed = body.fixed): void {
    for (const j of [...this.worldJoints, ...this.pendingWorldJoints]) if (j.body === body && j.policy === 'inertial-hard') {
      this.validateWorldAnchor(body, j.anchorWorld, j.anchorBody, this.dt, fixed, patch);
    }
  }

  private assertWorldJointBody(body: Body, what: string): void {
    this.assertLive(what);
    if (!(body instanceof Body) || body.world !== this || !body.alive || this.slots[body.index] !== body) throw new Error(`${what}: body must be a live body owned by this World`);
    if (this.sdfState !== 'off' || this.solver.activeCollisionBackend || this.solver.customShaders) throw new Error(`${what}: world joints require built-in standard shaders, outside SDF preparation`);
  }

  /** @internal Registration includes queued handles, but never survives World destruction. */
  holdsWorldJoint(joint: WorldJoint): boolean {
    return !this.destroyed && (this.worldJoints.has(joint) || this.pendingWorldJoints.includes(joint));
  }

  /** @internal Validate before changing either command intent or the queue. */
  retargetWorldJoint(joint: WorldJoint, point: Vec3): void {
    this.assertWorldJointBody(joint.body, 'WorldJoint.setWorldAnchor');
    if (!this.holdsWorldJoint(joint)) throw new Error('WorldJoint was removed');
    const copy = worldAnchor(point, 'WorldJoint.setWorldAnchor');
    if (joint.policy === 'inertial-hard') this.validateWorldAnchor(joint.body, copy, joint.anchorBody);
    joint.setTarget(copy);
    if (joint.slot >= 0) this.worldRetargets.set(joint, copy);
  }

  /** @internal Cancel by handle before a slot can be reused; safe during owner teardown. */
  removeWorldJoint(joint: WorldJoint): void {
    this.pendingWorldJoints = this.pendingWorldJoints.filter(j => j !== joint);
    this.worldRetargets.delete(joint);
    const placed = this.worldJoints.delete(joint);
    joint.markRemoved();
    if (placed && !this.destroyed && !this.gpuError) this.solver.releaseJoints([joint.slot]);
  }

  /** Warn about how joints are set up, once per world however many joints are (a scene adds hundreds). */
  private warnOnce(kind: string, message: string): void {
    if (this.warned.has(kind)) return;
    this.warned.add(kind);
    console.warn(`three-avbd: ${message}`);
  }

  /** Fixed storage: a joint slot for one more joint, counting those placed and those queued. */
  private checkJointRoom(): void {
    const used = this.pendingJoints.length + this.joints.size + this.pendingWorldJoints.length + this.worldJoints.size;
    if (this.fixed && used >= this.fixed.joints) throw new StorageCapacityError('joints', used + 1, this.fixed.joints);
  }

  private checkPair(a: Body, b: Body, what: string): void {
    this.assertLive(what);
    assertOwner(this, a);
    assertOwner(this, b);
    if (!a.alive || !b.alive) throw new Error(`${what}: both bodies must be in the world`);
  }

  /** Called with each joint seen broken (at a readback). Returns a function that unsubscribes. */
  onBreak(listener: (joint: Joint) => void): () => void {
    this.breakListeners.add(listener);
    return () => this.breakListeners.delete(listener);
  }

  /**
   * Called with each contact event (bodies starting or stopping touching, one of them with
   * reportContacts), in step order, when a readback lands (World.read or readbackEvery).
   * Returns a function that unsubscribes.
   */
  onContact(listener: (event: ContactEvent) => void): () => void {
    this.contactListeners.add(listener);
    return () => this.contactListeners.delete(listener);
  }

  /**
   * A positive load meeting either body's contactForceThreshold, once per rigid pair per solved step.
   * Delivered on readback after the step's ends and begins. Sensors and sleeping pairs held without
   * a solve produce no force. Returns a function that unsubscribes.
   */
  onContactForce(listener: (event: ContactForceEvent) => void): () => void {
    this.forceListeners.add(listener);
    return () => this.forceListeners.delete(listener);
  }

  /** Contact events lost since the world began, for want of room between readbacks (maxContactEvents). */
  get droppedContactEvents(): number {
    return this.droppedEvents;
  }

  /**
   * Readbacks that found the contact pair set had overflowed since the one before: more pairs
   * touching a reporting body at once than maxContactPairs allowed for. Those readbacks' events
   * are unreliable (pairs left out read as beginning or ending again). The world then resizes
   * the sets, up to the solver's pair capacity and the device's binding limit, before the next
   * step; the resize starts the sets afresh, so pairs already touching then begin again, and a
   * pair that stops touching at that step reports no end.
   */
  get contactSetOverflows(): number {
    return this.contactOverflows;
  }

  /** @internal Check before taking a slot, reserving a pool or changing a live threshold. */
  assertContactForces(what: string): void {
    if (this.fixed && !this.fixed.contactForces) throw new Error(`${what}: contactForceThreshold needs storage.contactForces: true in a fixed World`);
  }

  /** @internal Body.reportContacts, contactForceThreshold and sensor changes. */
  rewatch(body: Body): void {
    assertOwner(this, body);
    if (!body.alive) return;
    this.rewatches.add(body.index);
    // Asleep, its pairs are not in the step's contacts: it wakes, so they are reported from the next step
    if (this.solver.sleeping) this.wakes.add(body);
  }

  // --- Sleeping (WorldOptions.sleep) -------------------------------------------------------------

  /** @internal Body.sleeping: its slot's state at the last sleep readback, if that read covered it. */
  sleepingOf(body: Body): boolean {
    const states = this.sleepStates;
    if (!states || !body.alive || body.addedAt > this.sleepStep || body.index >= states.length) return false;
    return GpuSolver3D.asleep(states, body.index);
  }

  /** @internal Body.wake. */
  wakeBody(body: Body): void {
    assertOwner(this, body);
    if (this.solver.sleeping && body.alive) this.wakes.add(body);
  }

  /** @internal Body.allowSleep. */
  resleep(body: Body): void {
    assertOwner(this, body);
    if (this.solver.sleeping && body.alive) this.resleeps.add(body);
  }

  /** The sleep counts of the last sleep readback (every 10 steps, or readSleep); null before one, or without sleep. */
  get sleepStats(): SleepStats | null {
    return this.sleepCounts;
  }

  /**
   * Read the sleep state now (after the steps submitted so far): Body.sleeping and sleepStats then
   * describe it. The World also reads it with the counters every 10 steps; a read that finds every
   * body asleep and nothing changed lets the next steps go unencoded until something changes.
   */
  async readSleep(): Promise<SleepStats> {
    this.assertLive('readSleep');
    if (!this.solver.sleeping) throw new Error('World.readSleep: made without sleep (WorldOptions.sleep)');
    const issued = this.steps;
    const read = await this.solver.readSleep({ states: true });
    const { states, ...rest } = read;
    const counts: SleepStats = Object.freeze(rest);
    // A read issued before one already landed never replaces it
    if (!this.destroyed && issued >= this.sleepStep) {
      this.sleepStates = states!;
      this.sleepStep = issued;
      this.sleepCounts = counts;
    }
    return counts;
  }

  /** Queued wakes and allowSleep changes, into the solver (after the bodies are in it). */
  private flushSleep(): void {
    const wake = [...this.wakes].filter((b) => b.alive).map((b) => b.index);
    this.wakes.clear();
    if (wake.length) this.solver.wake(wake);
    for (const b of this.resleeps) {
      if (!b.alive) continue;
      if (b.allowSleep) {
        if (this.sleepless.delete(b.index)) this.solver.setAllowSleep([b.index], true);
      } else if (!this.sleepless.has(b.index)) {
        this.sleepless.add(b.index);
        this.solver.setAllowSleep([b.index], false);
      }
    }
    this.resleeps.clear();
  }

  /** @internal Joint.remove. */
  removeJoint(joint: Joint): void {
    if (joint.slot < 0) {
      this.pendingJoints = this.pendingJoints.filter((j) => j !== joint);
      return;
    }
    this.joints.delete(joint);
    this.solver.releaseJoints([joint.slot]);
  }

  // --- Particles, distance constraints, attachments and targets (D1-7) -------------------------

  /**
   * Add a set of particles (`positions` xyz each; `masses`, or `mass` each, default 1 kg, 0
   * pinning one; a `radius`; `friction`; `velocities`): spheres that collide with rigid bodies,
   * never with each other, solved in the particle region (maxParticles). Null when the region
   * has no run of that many free slots. Inputs are checked before a slot is taken. Opt-in `damping`
   * (2026-12-06, STE-3657): see ParticleOptions.damping.
   */
  addParticles(options: ParticleOptions): ParticleSet | null {
    this.assertLive('addParticles');
    if (!this.maxParticles) throw new Error('World.addParticles: this World has no particle region: create it with maxParticles');
    const positions = particleVectors(options.positions, -1, 'addParticles: positions');
    const n = positions.length / 3;
    if (n < 1) throw new RangeError('addParticles: positions holds at least one particle (x, y, z each)');
    let masses: Float32Array;
    if (options.masses !== undefined) {
      masses = particleVectors(options.masses, n, 'addParticles: masses', 1);
      if (!masses.every((m) => m >= 0)) throw new RangeError('addParticles: masses must be finite and at least 0 (as f32)');
    } else {
      const mass = options.mass ?? 1;
      if (!(typeof mass === 'number' && mass >= 0 && Number.isFinite(Math.fround(mass)))) throw new RangeError('addParticles: mass must be finite and at least 0 (as f32)');
      masses = new Float32Array(n).fill(mass);
    }
    checkRadius(options.radius, 'addParticles');
    checkBodyMaterial({ friction: options.friction }, 'addParticles');
    const velocities = options.velocities === undefined ? new Float32Array(3 * n) : particleVectors(options.velocities, n, 'addParticles: velocities');
    const damping = this.checkParticleDamping(options.damping, 'addParticles');
    const offset = this.takeParticleRun(n);
    if (offset < 0) return null;
    const set = new ParticleSet(this, offset, masses, positions, velocities, options.radius, options.friction ?? DEFAULTS.friction, damping);
    set.written = ++this.writes;
    this.liveSets.add(set);
    this.particleWrites.add(set);
    this.liveVersion++;
    return set;
  }

  /**
   * Add a cloth (D3-1, 2026-12-03, STE-3653, docs/CLOTH_DESIGN.md §5): a Three.js triangle mesh
   * (indexed or not) welded into particles of area-density mass, with a distance constraint on each
   * edge (and, with `bend`, a cross spring across each interior edge), painted stiffness, pin and
   * mass per vertex, and pins in place or on a skeleton's skin. Built from today's particles and
   * distance constraints through this World's own methods, so a World that never calls it is
   * unchanged. Returns a `Cloth` (its set, constraints, topology and the render-vertex map), or null
   * when the particle region has no run of free slots that long (nothing is then made). Inputs are
   * checked before a slot is taken. Draw it with `ClothMesh`.
   */
  addCloth(geometry: THREE.BufferGeometry, options: ClothOptions = {}): Cloth | null {
    return buildCloth(this, geometry, options);
  }

  /** The particle sets in the world. */
  get particleSets(): ParticleSet[] {
    return [...this.liveSets];
  }

  /** First fit among the free runs, else past the top; -1 if none fits. */
  private takeParticleRun(n: number): number {
    for (const [k, run] of this.particleFree.entries()) {
      if (run.count < n) continue;
      const first = run.first;
      run.first += n;
      run.count -= n;
      if (!run.count) this.particleFree.splice(k, 1);
      return first;
    }
    if (this.particleTop + n > this.maxParticles) return -1;
    this.particleTop += n;
    return this.particleTop - n;
  }

  /** A run back to the free list (merged with its neighbours); a run at the top lowers it. */
  private freeParticleRun(first: number, count: number): void {
    const runs = [...this.particleFree, { first, count }].sort((x, y) => x.first - y.first);
    const merged: { first: number; count: number }[] = [];
    for (const run of runs) {
      const last = merged[merged.length - 1];
      if (last && last.first + last.count === run.first) last.count += run.count;
      else merged.push({ ...run });
    }
    const top = merged[merged.length - 1];
    if (top && top.first + top.count === this.particleTop) {
      this.particleTop = top.first;
      merged.pop();
    }
    this.particleFree = merged;
  }

  /** @internal Throws (naming `what`) unless `i` is a particle of a live set of this World. */
  checkParticle(set: ParticleSet, i: number, what: string): void {
    if (!(set instanceof ParticleSet) || set.world !== this) throw new Error(`${what}: the particle set must belong to this World`);
    if (!set.alive) throw new Error(`${what}: the particle set was removed`);
    if (!(Number.isInteger(i) && i >= 0 && i < set.count)) throw new RangeError(`${what}: particle ${i} is not one of the set's ${set.count}`);
  }

  /** @internal ParticleSet.positions / velocities: the last readback that read particles, or as added. */
  particleState(set: ParticleSet, field: 'positions' | 'velocities'): Float32Array {
    if (set.frozen) return set.frozen[field].slice();
    const snapshot = this.particleSnapshot;
    if (!snapshot || this.particleReadAt < set.written) return set.initial[field].slice();
    const out = new Float32Array(3 * set.count);
    const at = field === 'positions' ? B_POS : B_VEL;
    for (let k = 0; k < set.count; k++) out.set(snapshot.subarray((set.offset + k) * BODY_FLOATS + at, (set.offset + k) * BODY_FLOATS + at + 3), 3 * k);
    return out;
  }

  /**
   * Particle `i` of `set`'s position as particleState(set, 'positions') holds it, read in
   * place: the same f32 values from the same source, without copying the whole set (a per-row end
   * would make adding rows cost rows × particles).
   */
  private particlePosition(set: ParticleSet, i: number): Vec3 {
    const snapshot = this.particleSnapshot;
    const [p, o] = set.frozen ? [set.frozen.positions, 3 * i]
      : !snapshot || this.particleReadAt < set.written ? [set.initial.positions, 3 * i]
      : [snapshot, (set.offset + i) * BODY_FLOATS + B_POS];
    return [p[o], p[o + 1], p[o + 2]];
  }

  /** @internal ParticleSet.pin / unpin. */
  pinParticle(set: ParticleSet, i: number, pin: boolean, mass?: number): void {
    this.assertLive(pin ? 'ParticleSet.pin' : 'ParticleSet.unpin');
    this.checkParticle(set, i, pin ? 'ParticleSet.pin' : 'ParticleSet.unpin');
    if (!pin) {
      if (mass !== undefined && !(typeof mass === 'number' && mass > 0 && Number.isFinite(Math.fround(mass)))) throw new RangeError('ParticleSet.unpin: mass must be finite and above 0 (as f32)');
      if ((mass ?? set.masses[i]) === 0) throw new RangeError('ParticleSet.unpin: the particle was added with mass 0: give it a mass');
      if (mass !== undefined) set.masses[i] = mass;
    }
    set.pinned[i] = pin ? 1 : 0;
    // A set not on the GPU yet takes it with its records
    if (!this.particleWrites.has(set)) this.particleMasses.set(set.offset + i, this.particleMass(set, i));
  }

  /** @internal ParticleSet.remove: its constraints and attachments go, and its slots are emptied at the next flush. */
  removeParticles(set: ParticleSet): void {
    this.assertLive('ParticleSet.remove');
    set.frozen = { positions: this.particleState(set, 'positions'), velocities: this.particleState(set, 'velocities') };
    const touches = (e: PlacedEnd) => 'set' in e && e.set === set;
    for (const d of [...this.distances, ...this.pendingDistances]) if (d.ends.some(([a, b]) => touches(a) || touches(b))) d.remove();
    for (const b of [...this.bends, ...this.pendingBends]) if (b.set === set) b.remove();
    for (const e of [...this.aeros, ...this.pendingAeros]) if (e.set === set) e.remove();
    for (const t of [...this.tetSets, ...this.pendingTets]) if (t.set === set) t.remove();
    for (const r of [...this.rodSets, ...this.pendingRods]) if (r.set === set) r.remove();
    for (const a of [...this.attachments, ...this.pendingAttachments]) if (a.set === set) a.remove();
    if (this.selfColliding.delete(set)) this.updateSelfRanges();
    if (this.selfContacting.delete(set)) this.updateSelfContacts();
    this.exclusions = this.exclusions.filter((e) => e.set !== set);
    set.markRemoved();
    this.liveSets.delete(set);
    this.particleWrites.delete(set);
    for (let k = 0; k < set.count; k++) this.particleMasses.delete(set.offset + k);
    this.particleReleases.push({ first: set.offset, count: set.count, radius: set.radius, damped: set.dampingWritten > 0 });
    this.freeParticleRun(set.offset, set.count);
    this.liveVersion++;
  }

  /**
   * Distance constraints: each pair's ends held `rest` apart (default: as far apart as they are
   * now), hard or ramped to a stiffness (N/m). Between particles of `set` (pairs of indices, [i, j]
   * each or flat), or between any ends: particles of any set, points on rigid bodies (body-local
   * `anchor`) and world points, at least one end of each a particle. A particle tied to a rigid
   * body like a rope is a distance constraint (or an attachment at the particle), never a ball
   * joint with an offset on the particle: a particle has no rotation to carry an offset. Opt-in
   * `strainLimit` (2026-12-03, STE-3653 D3-2): see DistanceOptions.strainLimit. Opt-in `damping`
   * (2026-12-04, STE-3653 D3-6): see DistanceOptions.damping.
   */
  addDistanceConstraints(set: ParticleSet, pairs: ArrayLike<number> | readonly (readonly [number, number])[], options: DistanceOptions): DistanceConstraints;
  addDistanceConstraints(pairs: readonly (readonly [DistanceEnd, DistanceEnd])[], options: DistanceOptions): DistanceConstraints;
  addDistanceConstraints(first: ParticleSet | readonly (readonly [DistanceEnd, DistanceEnd])[], second: ArrayLike<number> | readonly (readonly [number, number])[] | DistanceOptions, third?: DistanceOptions): DistanceConstraints {
    const what = 'addDistanceConstraints';
    this.assertLive(what);
    if (!this.maxParticles) throw new Error(`World.${what}: this World has no particle region: create it with maxParticles`);
    let pairs: readonly (readonly [DistanceEnd, DistanceEnd])[];
    let options: DistanceOptions | undefined;
    if (first instanceof ParticleSet) {
      const set = first;
      const list = second as ArrayLike<number> | readonly (readonly [number, number])[];
      const flat: number[] = [];
      if (list == null || typeof list.length !== 'number') throw new TypeError(`${what}: pairs are particle indices, [i, j] each or flat`);
      for (let k = 0; k < list.length; k++) {
        const item = list[k];
        if (typeof item === 'number') flat.push(item);
        else if (Array.isArray(item) && item.length === 2) flat.push(item[0], item[1]);
        else throw new TypeError(`${what}: pairs are particle indices, [i, j] each or flat`);
      }
      if (flat.length % 2) throw new TypeError(`${what}: flat pairs hold two indices each`);
      pairs = Array.from({ length: flat.length / 2 }, (_, k) => [{ set, index: flat[2 * k] }, { set, index: flat[2 * k + 1] }] as const);
      options = third;
    } else {
      pairs = first;
      options = second as DistanceOptions;
    }
    if (!Array.isArray(pairs) || !pairs.length) throw new RangeError(`${what}: at least one pair`);
    const stiffness = constraintStiffness(options?.stiffness, what, false);
    const strainLimit = options!.strainLimit ?? 0;
    checkStrainLimit(strainLimit, what);
    if (strainLimit > 0 && stiffness === 'hard') throw new Error(`${what}: a strainLimit is for finite stiffness; a hard element already holds its length`);
    const damping = options!.damping ?? 0;
    checkRayleighDamping(damping, what);
    if (damping > 0 && stiffness === 'hard') throw new Error(`${what}: damping is for finite stiffness; a hard element already holds its length`);
    const ends = pairs.map((pair, k): [PlacedEnd, PlacedEnd] => {
      if (!Array.isArray(pair) || pair.length !== 2) throw new TypeError(`${what}: pair ${k} has two ends`);
      const [a, b] = [this.distanceEnd(pair[0], what), this.distanceEnd(pair[1], what)];
      if (!('set' in a) && !('set' in b)) throw new Error(`${what}: pair ${k}: at least one end is a particle (bodies have joints and springs)`);
      if ('set' in a && 'set' in b && a.set === b.set && a.index === b.index) throw new Error(`${what}: pair ${k}: a particle to itself`);
      if ('body' in a && 'body' in b) throw new Error(`${what}: pair ${k}: at least one end is a particle`);
      if (strainLimit > 0 && ('body' in a || 'body' in b)) throw new Error(`${what}: pair ${k}: a strainLimit needs particles or world points at both ends, not a rigid body`);
      if (damping > 0 && ('body' in a || 'body' in b)) throw new Error(`${what}: pair ${k}: damping needs particles or world points at both ends, not a rigid body`);
      return [a, b];
    });
    const rest = new Float32Array(ends.length);
    const given = options!.rest;
    for (let k = 0; k < ends.length; k++) {
      const r = given === undefined ? distanceBetween(this.endPosition(ends[k][0]), this.endPosition(ends[k][1])) : typeof given === 'number' ? given : given.length === ends.length ? given[k] : NaN;
      if (!(r >= 0 && Number.isFinite(Math.fround(r)))) throw new RangeError(`${what}: rest is a finite length of at least 0 (one, or one per pair)`);
      rest[k] = r;
    }
    // The damping variant now, so a World that cannot hold it says so at the call
    if (damping > 0) this.solver.enableDamping();
    const constraints = new DistanceConstraints(this, ends, stiffness, rest, strainLimit, damping);
    this.pendingDistances.push(constraints);
    return constraints;
  }

  /**
   * Bending elements (2026-12-03, STE-3653 D3-4, docs/CLOTH_DESIGN.md §1.3): one per hinge of a
   * triangle mesh on `set`, four particle indices each (flat, or [i, j, k, l] each): the shared edge
   * i–j, then the vertices k and l opposite it (ClothTopology.hinges' order). Each resists folding
   * about its edge with energy ½ k c |s|² (Bergou et al. 2006's quadratic bending), its weights taken
   * from where the particles are now (as the World knows them). The rest shape is flat: an element
   * added on a folded hinge pulls it flat (no curved rest yet). Opt-in: the World compiles the
   * bending variant of its solve, particle and topology modules at the first call. Placed at the
   * next step. Opt-in `damping` (2026-12-04, STE-3653 D3-6): see BendingOptions.damping. Opt-in `weights`
   * (STE-3733): the weights as given instead of from the particles (BendingOptions.weights). Measured on
   * the M4 Max only (docs/FINDINGS.md, STE-3653 D3-4, D3-6).
   */
  addBending(set: ParticleSet, quads: ArrayLike<number> | readonly (readonly [number, number, number, number])[], options: BendingOptions): BendingElements {
    const what = 'addBending';
    this.assertLive(what);
    if (!this.maxParticles) throw new Error(`World.${what}: this World has no particle region: create it with maxParticles`);
    if (!(set instanceof ParticleSet)) throw new TypeError(`${what}: set is a ParticleSet`);
    const flat: number[] = [];
    if (quads == null || typeof quads.length !== 'number') throw new TypeError(`${what}: quads are particle indices, [i, j, k, l] each or flat`);
    for (let n = 0; n < quads.length; n++) {
      const item = quads[n];
      if (typeof item === 'number') flat.push(item);
      else if (Array.isArray(item) && item.length === 4) flat.push(...(item as number[]));
      else throw new TypeError(`${what}: quads are particle indices, [i, j, k, l] each or flat`);
    }
    if (!flat.length || flat.length % 4) throw new RangeError(`${what}: at least one element, four indices each`);
    const stiffness = options?.stiffness;
    if (typeof stiffness !== 'number' || !(stiffness > 0) || !Number.isFinite(Math.fround(stiffness))) throw new RangeError(`${what}: stiffness is finite and above 0 (N·m), not ${String(stiffness)}`);
    const damping = options.damping ?? 0;
    checkRayleighDamping(damping, what);
    for (const i of flat) this.checkParticle(set, i, what);
    const count = flat.length / 4;
    const given = options.weights;
    if (given !== undefined) {
      // The weights as given (STE-3733): K four per element, c one, each finite as f32
      const shape = `${what}: weights are { K: four numbers per element, c: one per element }, each finite as f32, c above 0`;
      if (given === null || typeof given !== 'object' || given.K == null || given.c == null || given.K.length !== 4 * count || given.c.length !== count) throw new TypeError(shape);
      const K = Float32Array.from(given.K), c = Float32Array.from(given.c);
      if (!K.every(Number.isFinite) || !c.every((x) => Number.isFinite(x) && x > 0) || !Array.from(given.K).every((x) => typeof x === 'number') || !Array.from(given.c).every((x) => typeof x === 'number')) throw new RangeError(shape);
      for (let e = 0; e < count; e++) if (new Set(flat.slice(4 * e, 4 * e + 4)).size !== 4) throw new Error(`${what}: element ${e}: four different particles`);
      this.solver.enableBending();
      if (damping > 0) this.solver.enableDamping();
      const bending = new BendingElements(this, set, Uint32Array.from(flat), K, c, stiffness, damping);
      this.pendingBends.push(bending);
      return bending;
    }
    const positions = this.particleState(set, 'positions');
    const at = (i: number) => positions.subarray(3 * i, 3 * i + 3);
    const K = new Float32Array(4 * count);
    const c = new Float32Array(count);
    for (let e = 0; e < count; e++) {
      const q = flat.slice(4 * e, 4 * e + 4);
      if (new Set(q).size !== 4) throw new Error(`${what}: element ${e}: four different particles`);
      let w: { K: Float64Array; c: number };
      try {
        w = QuadraticBending.weights(at(q[0]), at(q[1]), at(q[2]), at(q[3]));
      } catch {
        throw new Error(`${what}: element ${e}: a degenerate triangle (area below 1e-9 of its longest edge squared)`);
      }
      K.set(w.K, 4 * e);
      c[e] = w.c;
      if (!K.subarray(4 * e, 4 * e + 4).every(Number.isFinite) || !Number.isFinite(c[e])) throw new Error(`${what}: element ${e}: its weights are not finite in f32`);
    }
    // The variant now, so a World that cannot hold bending says so at the call
    this.solver.enableBending();
    if (damping > 0) this.solver.enableDamping();
    const bending = new BendingElements(this, set, Uint32Array.from(flat), K, c, stiffness, damping);
    this.pendingBends.push(bending);
    return bending;
  }

  /**
   * Aerodynamic triangles (2026-12-04, STE-3653 D3-5, docs/CLOTH_DESIGN.md §5.5): one per triangle of
   * a mesh on `set`, three particle indices each (flat, or [i, j, k] each). Each is pushed by the
   * World's wind (World.wind) less its own mean velocity: pressure drag ½ρC_d A (n·u)|n·u| along its
   * normal and 6% skin friction along it (the sail's model), a third on each vertex, with an implicit
   * damping block so strong wind on light cloth stays stable. `drag` scales the wind's pressure
   * coefficient. Opt-in: the World compiles the aero variants (with the four-endpoint ones) at the
   * first call; refused where bending is (sleep, fixed storage). Placed at the next step. Measured on
   * the M4 Max only (docs/FINDINGS.md).
   */
  addAero(set: ParticleSet, triangles: ArrayLike<number> | readonly (readonly [number, number, number])[], options: AeroOptions = {}): AeroElements {
    const what = 'addAero';
    this.assertLive(what);
    if (!this.maxParticles) throw new Error(`World.${what}: this World has no particle region: create it with maxParticles`);
    if (!(set instanceof ParticleSet)) throw new TypeError(`${what}: set is a ParticleSet`);
    const flat: number[] = [];
    if (triangles == null || typeof triangles.length !== 'number') throw new TypeError(`${what}: triangles are particle indices, [i, j, k] each or flat`);
    for (let n = 0; n < triangles.length; n++) {
      const item = triangles[n];
      if (typeof item === 'number') flat.push(item);
      else if (Array.isArray(item) && item.length === 3) flat.push(...(item as number[]));
      else throw new TypeError(`${what}: triangles are particle indices, [i, j, k] each or flat`);
    }
    if (!flat.length || flat.length % 3) throw new RangeError(`${what}: at least one triangle, three indices each`);
    if (options === null || typeof options !== 'object') throw new TypeError(`${what}: options are { drag? }`);
    const drag = options.drag ?? 1;
    if (typeof drag !== 'number' || !(drag > 0) || !Number.isFinite(Math.fround(drag))) throw new RangeError(`${what}: drag is finite and above 0, not ${String(drag)}`);
    for (const i of flat) this.checkParticle(set, i, what);
    for (let e = 0; e < flat.length / 3; e++) if (new Set(flat.slice(3 * e, 3 * e + 3)).size !== 3) throw new Error(`${what}: triangle ${e}: three different particles`);
    // The variant now, so a World that cannot hold it says so at the call
    this.solver.enableAero();
    const aero = new AeroElements(this, set, Uint32Array.from(flat), drag);
    this.pendingAeros.push(aero);
    return aero;
  }

  /**
   * Stable Neo-Hookean tetrahedra (2026-12-04, STE-3658 D5 slice 2, docs/SOFT_BODY_DESIGN.md): one per tet of a
   * mesh on `set`, four particle indices each (flat, or [i, j, k, l] each), positively oriented
   * ((x1 − x0)·((x2 − x0) × (x3 − x0)) > 0) at rest: where the particles are now, or `rest`'s positions.
   * `youngs` (Pa) and `poisson` set the energy's μ and λ (snhParameters, so small strains follow Hooke's
   * law); the energy is finite through inversion, so a crushed tet recovers. latticeTets meshes a box;
   * any other mesh is `{ positions, tets }` of your own. The particles' masses are the set's (a quarter of
   * each tet's mass on each corner is the usual choice). Opt-in: the World compiles the tet variants (with
   * the four-endpoint ones) at the first call; refused where bending is (sleep, fixed storage, islands).
   * Placed at the next step. With `collide` (slice 3) the body collides with other colliding bodies and
   * self-colliding cloth (TetOptions.collide; it needs the World's particlePairMarginFraction to keep bodies
   * apart). Measured on the M4 Max only (docs/FINDINGS.md).
   */
  addTets(set: ParticleSet, tets: ArrayLike<number> | readonly (readonly [number, number, number, number])[], options: TetOptions): TetElements {
    const what = 'addTets';
    this.assertLive(what);
    if (!this.maxParticles) throw new Error(`World.${what}: this World has no particle region: create it with maxParticles`);
    if (!(set instanceof ParticleSet)) throw new TypeError(`${what}: set is a ParticleSet`);
    const flat: number[] = [];
    if (tets == null || typeof tets.length !== 'number') throw new TypeError(`${what}: tets are particle indices, [i, j, k, l] each or flat`);
    for (let n = 0; n < tets.length; n++) {
      const item = tets[n];
      if (typeof item === 'number') flat.push(item);
      else if (Array.isArray(item) && item.length === 4) flat.push(...(item as number[]));
      else throw new TypeError(`${what}: tets are particle indices, [i, j, k, l] each or flat`);
    }
    if (!flat.length || flat.length % 4) throw new RangeError(`${what}: at least one tet, four indices each`);
    if (options === null || typeof options !== 'object') throw new TypeError(`${what}: options are { youngs, poisson, rest?, collide?, damping? }`);
    const { youngs, poisson } = options;
    const material = checkTetMaterial(youngs, poisson, snhParameters, what);
    for (const i of flat) this.checkParticle(set, i, what);
    const count = flat.length / 4;
    const given = options.rest;
    if (given !== undefined && (given === null || typeof given.length !== 'number' || given.length !== 3 * set.count || !Array.from(given).every((v) => typeof v === 'number' && Number.isFinite(Math.fround(v))))) {
      throw new TypeError(`${what}: rest is x, y, z for each of the set's ${set.count} particles, finite as f32`);
    }
    const positions = given !== undefined ? Float32Array.from(given) : this.particleState(set, 'positions');
    const at = (i: number) => positions.subarray(3 * i, 3 * i + 3);
    const inverse = new Float32Array(9 * count);
    const edges = new Float32Array(9 * count);
    const volume = new Float32Array(count);
    for (let e = 0; e < count; e++) {
      const q = flat.slice(4 * e, 4 * e + 4);
      if (new Set(q).size !== 4) throw new Error(`${what}: tet ${e}: four different particles`);
      let rest: { inverse: Float64Array; volume: number; edges: Float64Array };
      try {
        rest = TetElement.rest(at(q[0]), at(q[1]), at(q[2]), at(q[3]));
      } catch {
        throw new Error(`${what}: tet ${e}: inverted or degenerate where its particles are (it must be positively oriented)`);
      }
      inverse.set(rest.inverse, 9 * e);
      // The f32 differences of the f32 rest positions (exact in f64, rounded once): at rest the shader's
      // x_l − x_0 − E_l is 0 to the bit
      edges.set(rest.edges, 9 * e);
      volume[e] = rest.volume;
      if (!(inverse.subarray(9 * e, 9 * e + 9).every(Number.isFinite) && volume[e] > 0)) throw new Error(`${what}: tet ${e}: its rest shape is not finite and above 0 as f32`);
    }
    const damping = options.damping ?? 0;
    checkRayleighDamping(damping, what);
    // The variant now (with the damping rows for a damped body), so a World that cannot hold it says so at the call
    this.solver.enableTets(damping > 0);
    const collide = options.collide ?? false;
    if (typeof collide !== 'boolean') throw new TypeError(`${what}: collide is a boolean, not ${String(collide)}`);
    const elements = new TetElements(this, set, Uint32Array.from(flat), inverse, edges, volume, { youngs, poisson, collide, damping }, material);
    // Colliding: the set self-colliding from the next step (refused with sleep, and by the solver with islands or
    // fixed storage, before anything is placed); the pairs sharing a tet are kept apart when the tets are placed
    if (collide) this.setSelfCollision(set, true);
    this.pendingTets.push(elements);
    return elements;
  }

  /** Independent GPU strands with animated roots and one-way sphere/capsule contacts. */
  addStrands(options: StrandOptions): StrandSet {
    this.assertLive('addStrands');
    if (this.snapshotting) throw new Error('World.addStrands: save or restore in progress');
    if (this.fixed) throw new Error('World.addStrands needs adaptive storage');
    const parent = options.parent;
    if (parent !== undefined && (!parent || this.slots[parent.index] !== parent || !parent.enabled))
      throw new Error('World.addStrands needs a live, enabled parent in this World');
    return createStrands(this, options, this.strandGroups ??= new Set());
  }

  /**
   * Cosserat rods (2026-12-08, STE-3657, docs/RODS_DESIGN.md §8; Stable Cosserat Rods): one element per segment of
   * each chain of `set`'s particles (two or more indices each, in order), each with a frame the solver turns in
   * closed form after every iteration (bend and twist between neighbouring frames, stretch-shear between a frame
   * and its edge). The rest shape is where the particles are now. Stretch is not held here: give each segment a hard
   * distance constraint (addDistances) as well. With `parent` every chain's first frame is joined to that body.
   * Opt-in: the World compiles the rod variants (the particle primal's rows and the orientation pass) at the first
   * call; refused with islands or sleep. Placed at the next step. Not described (World.describe reports them) or
   * saved. Measured on the M4 Max only.
   */
  addRods(set: ParticleSet, chains: readonly ArrayLike<number>[], options: RodOptions): RodElements {
    const what = 'addRods';
    this.assertLive(what);
    if (!this.maxParticles) throw new Error(`World.${what}: this World has no particle region: create it with maxParticles`);
    if (!(set instanceof ParticleSet)) throw new TypeError(`${what}: set is a ParticleSet`);
    if (chains == null || typeof chains.length !== 'number' || !chains.length) throw new TypeError(`${what}: chains are one or more arrays of particle indices`);
    if (options === null || typeof options !== 'object') throw new TypeError(`${what}: options are { stretchShear, bendTwist, parent? }`);
    const { stretchShear, bendTwist, parent } = options;
    for (const [name, v] of [['stretchShear', stretchShear], ['bendTwist', bendTwist]] as const) {
      if (typeof v !== 'number' || !(v >= 0) || !Number.isFinite(Math.fround(v))) throw new RangeError(`${what}: ${name} is a number, finite as f32 and at least 0`);
    }
    if (parent !== undefined) {
      if (!(parent instanceof Body) || parent.world !== this || !parent.alive || this.slots[parent.index] !== parent) throw new Error(`${what}: parent must be a live body owned by this World`);
    }
    const positions = this.particleState(set, 'positions');
    const lists: Uint32Array[] = [];
    const rest = [];
    for (const [n, chain] of Array.from(chains).entries()) {
      if (chain == null || typeof chain.length !== 'number' || chain.length < 2) throw new TypeError(`${what}: chain ${n} is two or more particle indices`);
      const list = Array.from(chain);
      for (const i of list) this.checkParticle(set, i, what);
      if (new Set(list).size !== list.length) throw new Error(`${what}: chain ${n} repeats a particle`);
      const points = list.map((i) => positions.subarray(3 * i, 3 * i + 3));
      let segments;
      try {
        segments = chainRest(points, { stretchShear, bendTwist }, parent ? parent.rotation : null);
      } catch {
        throw new Error(`${what}: chain ${n} has a segment of length 0`);
      }
      for (const r of segments) if (!(Math.fround(r.length) > 0 && Number.isFinite(Math.fround(r.kSS)) && Number.isFinite(Math.fround(r.kPrev)) && Number.isFinite(Math.fround(r.kNext)))) throw new RangeError(`${what}: chain ${n}: a segment's length or stiffness is not finite and above 0 as f32`);
      lists.push(Uint32Array.from(list));
      rest.push(...segments);
    }
    // The variant now, so a World that cannot hold rods says so at the call
    this.solver.enableRods();
    const rods = new RodElements(this, set, lists, rest, { stretchShear, bendTwist }, parent ?? null);
    this.pendingRods.push(rods);
    return rods;
  }

  /** @internal RodElements.setEnabled. */
  enableRods(rods: RodElements, on: boolean): void {
    this.assertLive('RodElements.setEnabled');
    if (!rods.holding || rods.world !== this) throw new Error('RodElements.setEnabled: they were removed');
    rods.setOn(on);
    if (rods.slots.length) this.solver.setRodsEnabled(rods.slots, on);
  }

  /** @internal RodElements.remove. */
  removeRods(rods: RodElements): void {
    this.assertLive('RodElements.remove');
    rods.markRemoved();
    this.pendingRods = this.pendingRods.filter((r) => r !== rods);
    if (this.rodSets.delete(rods)) this.solver.releaseJoints(rods.slots);
  }

  /** @internal TetElements.setEnabled. */
  enableTets(tets: TetElements, on: boolean): void {
    this.assertLive('TetElements.setEnabled');
    if (!tets.holding || tets.world !== this) throw new Error('TetElements.setEnabled: they were removed');
    tets.setOn(on);
    if (tets.slots.length) this.solver.setTetsEnabled(tets.slots, on);
  }

  /** @internal TetElements.setMaterial: checked whole, then the handle and (once placed) the tets' records. */
  setTetMaterial(tets: TetElements, change: { youngs?: number; poisson?: number; damping?: number }): void {
    const what = 'TetElements.setMaterial';
    this.assertLive(what);
    if (!tets.holding || tets.world !== this) throw new Error(`${what}: they were removed`);
    if (change === null || typeof change !== 'object') throw new TypeError(`${what}: the material is { youngs?, poisson?, damping? }`);
    const youngs = change.youngs !== undefined ? change.youngs : tets.youngs;
    const poisson = change.poisson !== undefined ? change.poisson : tets.poisson;
    const damping = change.damping !== undefined ? change.damping : tets.damping;
    const { mu, lambda } = checkTetMaterial(youngs, poisson, snhParameters, what);
    checkRayleighDamping(damping, what);
    // The damping variant now, so a World that cannot hold it says so before anything changes
    if (damping > 0) this.solver.enableTetDamping();
    if (tets.slots.length) this.solver.setTetMaterial(tets.slots, this.tetSpecs(tets, { mu, lambda, damping }));
    // Tets not placed yet are placed with the handle's values
    tets.setMaterialValues({ youngs, poisson, mu, lambda, damping });
  }

  /** A handle's tets as the solver takes them (appendTets, setTetMaterial), with `material`'s μ, λ and β. */
  private tetSpecs(t: TetElements, material: { mu: number; lambda: number; damping: number }) {
    const base = this.solver.particleBase + t.set.offset;
    return Array.from({ length: t.count }, (_, e) => ({
      x: Array.from(t.tets.subarray(4 * e, 4 * e + 4), (i) => base + i),
      inverse: t.inverse.subarray(9 * e, 9 * e + 9),
      edges: t.edges.subarray(9 * e, 9 * e + 9),
      volume: t.volume[e],
      mu: material.mu,
      lambda: material.lambda,
      on: t.enabled,
      ...(material.damping > 0 ? { damping: material.damping } : {}),
    }));
  }

  /** @internal ParticleSet.friction. */
  setParticleFriction(set: ParticleSet, friction: number): void {
    const what = 'ParticleSet.friction';
    this.assertLive(what);
    if (!(set instanceof ParticleSet) || !this.liveSets.has(set)) throw new Error(`${what}: the set was removed`);
    checkBodyMaterial({ friction }, what);
    // A set not uploaded yet is written with the handle's value at the next flush
    if (!this.particleWrites.has(set)) this.solver.setParticleFriction(set.offset, set.count, friction);
    set.setFrictionValue(friction);
  }

  /** A particle set's damping rate (ParticleOptions.damping) this World may take now: a body's linear rate's checks. */
  private checkParticleDamping(value: unknown, what: string): number {
    if (value === undefined) return 0;
    if (typeof value !== 'number') throw new TypeError(`${what}: damping must be a number (a rate, 1/s), not ${String(value)}`);
    const rate = this.checkDamping({ linear: value }, what).linear;
    if (rate > 0 && !this.solver.supportsBodyAux) throw new Error(`${what}: damping needs the built-in solve shaders (not custom shaders)`);
    return rate;
  }

  /** @internal ParticleSet.damping. */
  setParticleDamping(set: ParticleSet, damping: number): void {
    const what = 'ParticleSet.damping';
    this.assertLive(what);
    if (!(set instanceof ParticleSet) || !this.liveSets.has(set)) throw new Error(`${what}: the set was removed`);
    if (damping === undefined) throw new TypeError(`${what}: damping must be a number (a rate, 1/s), not undefined`);
    const rate = this.checkParticleDamping(damping, what);
    // A set not uploaded yet is written with the handle's value at the next flush
    if (!this.particleWrites.has(set) && rate !== set.dampingWritten) this.writeParticleDamping(set.offset, set.count, rate);
    if (!this.particleWrites.has(set)) set.dampingWritten = rate;
    set.setDampingValue(rate);
  }

  /** A run of particle slots' aux records: gravity scale 1 and the rate (a body's linear damping word). */
  private writeParticleDamping(first: number, count: number, rate: number): void {
    const base = this.solver.particleBase + first;
    this.solver.setBodyAux(Uint32Array.from({ length: count }, (_, k) => base + k), new Float32Array(count).fill(1), new Float32Array(count).fill(rate), new Float32Array(count));
  }

  /** @internal TetElements.remove. */
  removeTets(tets: TetElements): void {
    this.assertLive('TetElements.remove');
    tets.markRemoved();
    this.pendingTets = this.pendingTets.filter((e) => e !== tets);
    if (this.tetSets.delete(tets)) this.solver.releaseJoints(tets.slots);
    // Its pairs' exclusions went with its slots; without another colliding tet body on the set, so does its self-collision
    if (tets.collide && this.liveSets.has(tets.set) && ![...this.tetSets, ...this.pendingTets].some((t) => t.collide && t.set === tets.set)) this.setSelfCollision(tets.set, false);
  }

  /** @internal AeroElements.setEnabled. */
  enableAero(aero: AeroElements, on: boolean): void {
    this.assertLive('AeroElements.setEnabled');
    if (!aero.holding || aero.world !== this) throw new Error('AeroElements.setEnabled: they were removed');
    aero.setOn(on);
    if (aero.slots.length) this.solver.setAeroDrag(aero.slots, on ? aero.drag : 0);
  }

  /** @internal AeroElements.remove. */
  removeAero(aero: AeroElements): void {
    this.assertLive('AeroElements.remove');
    aero.markRemoved();
    this.pendingAeros = this.pendingAeros.filter((e) => e !== aero);
    if (this.aeros.delete(aero)) this.solver.releaseJoints(aero.slots);
  }

  /**
   * Whether `set`'s particles collide with each other and with every other self-colliding set's, as
   * spheres of their radii, from the next step (STE-3653 D3-7, docs/CLOTH_DESIGN.md §4.3 C1; public since
   * STE-3737). Pairs joined by a distance or bending element stay apart (the solver's no-collide list),
   * and so do pairs given to excludeWhileHeld (a hinge's opposite vertices). `addCloth({ selfCollision })`
   * makes its cloth with this and excludeWhileHeld. The first set turned on compiles the self-collision
   * broadphase; refused with sleep (and by the solver with islands or fixed storage).
   *
   * Limits: every self-colliding set collides with every other one (there is no choosing which sets
   * meet which), and every pair kept apart is tied to a distance constraint (excludeWhileHeld).
   */
  setSelfCollision(set: ParticleSet, on: boolean): void {
    const what = 'setSelfCollision';
    this.assertLive(what);
    if (!(set instanceof ParticleSet) || !this.liveSets.has(set)) throw new Error(`World.${what}: set is a live ParticleSet of this World`);
    if (on === this.selfColliding.has(set)) return;
    if (on && this.selfContacting.has(set)) throw new Error(`World.${what}: set is in vertex–triangle self-contact (setSelfContact); a set uses spheres or triangles, not both`);
    if (on) this.selfColliding.add(set);
    else this.selfColliding.delete(set);
    try {
      this.updateSelfRanges();
    } catch (error) {
      if (on) this.selfColliding.delete(set);
      throw error;
    }
  }

  /**
   * Particles a and b of `set` (the particle indices of `list`'s (k, a, b) triples, a ≠ b) do not collide
   * while constraint k of `d` holds (its record live, with a stiffness), from the step that places `d`:
   * a hinge's two opposite vertices, kept apart by its interior edge (STE-3653 D3-7; public since
   * STE-3737). Gone with the constraint (or the set). The list is copied.
   */
  excludeWhileHeld(set: ParticleSet, d: DistanceConstraints, list: Uint32Array): void {
    const what = 'excludeWhileHeld';
    this.assertLive(what);
    if (!(set instanceof ParticleSet) || !this.liveSets.has(set)) throw new Error(`World.${what}: set is a live ParticleSet of this World`);
    if (!(this.distances.has(d) || this.pendingDistances.includes(d))) throw new Error(`World.${what}: d is live DistanceConstraints of this World`);
    if (!(list instanceof Uint32Array && list.length % 3 === 0 && list.every((x, i) => (i % 3 === 0 ? x < d.count : x < set.count && (i % 3 === 1 || x !== list[i - 1]))))) {
      throw new RangeError(`World.${what}: list is a Uint32Array of (constraint, particle, particle) triples within d and set, the two particles different`);
    }
    this.exclusions.push({ set, d, list: Uint32Array.from(list), placed: false });
  }

  /** Whether `set` is self-colliding (setSelfCollision). */
  isSelfColliding(set: ParticleSet): boolean {
    return this.selfColliding.has(set);
  }

  private updateSelfRanges(): void {
    this.solver.setSelfCollisionRanges([...this.selfColliding].map((set) => ({ first: set.offset, count: set.count })));
  }

  /**
   * Vertex–triangle self-contact (STE-3691 S1, docs/SELF_CONTACT_DESIGN.md §3; opt-in): from the next step every
   * particle of `set` keeps the pair's thickness (half of each set's `thickness`, m) from every triangle of `set` and
   * of every other set in self-contact, on the side it came from, except the triangles it is a corner of.
   * `triangles`: the set's triangles as particle index triples (default: the cloth's, for a set made by addCloth).
   * `null` turns it off. The first set turned on compiles the mesh contact passes and rows (GpuSolver3D.setMeshContact);
   * refused for a self-colliding set (spheres: setSelfCollision), and by the solver with sleep, islands, fixed storage,
   * sensors or a collision backend.
   *
   * Limits (S1): vertex–triangle rows only, so two edges can still pass through each other (edge–edge rows are S2); a
   * pair that is found already crossed is kept crossed; no contact events for particles.
   */
  setSelfContact(set: ParticleSet, options: { thickness: number; triangles?: ArrayLike<number> } | null): void {
    const what = 'setSelfContact';
    this.assertLive(what);
    if (!(set instanceof ParticleSet) || !this.liveSets.has(set)) throw new Error(`World.${what}: set is a live ParticleSet of this World`);
    const was = this.selfContacting.get(set);
    if (options === null) {
      if (!was) return;
      this.selfContacting.delete(set);
    } else {
      if (this.selfColliding.has(set)) throw new Error(`World.${what}: set is self-colliding (setSelfCollision); a set uses spheres or triangles, not both`);
      const { thickness } = options;
      if (!(typeof thickness === 'number' && thickness > 0 && Number.isFinite(Math.fround(thickness)))) throw new RangeError(`World.${what}: thickness is a finite distance above 0 (m)`);
      const given = options.triangles ?? this.setTriangles.get(set);
      if (!given) throw new TypeError(`World.${what}: triangles are needed for a set not made by addCloth`);
      if (!(given.length % 3 === 0 && Array.prototype.every.call(given, (x: number) => Number.isInteger(x) && x >= 0 && x < set.count))) {
        throw new RangeError(`World.${what}: triangles are particle index triples within the set`);
      }
      this.selfContacting.set(set, { thickness, triangles: Uint32Array.from(given) });
    }
    try {
      this.updateSelfContacts();
    } catch (error) {
      if (was) this.selfContacting.set(set, was);
      else this.selfContacting.delete(set);
      throw error;
    }
  }

  /** `set`'s vertex–triangle self-contact (setSelfContact): its thickness and triangles, or null. */
  selfContactOf(set: ParticleSet): { thickness: number; triangles: Uint32Array } | null {
    return this.selfContacting.get(set) ?? null;
  }

  /** @internal addCloth: the set's triangles (particle index triples), setSelfContact's default. */
  registerTriangles(set: ParticleSet, triangles: Uint32Array): void {
    this.setTriangles.set(set, triangles);
  }

  private updateSelfContacts(): void {
    // (Until the first set: nothing compiled or made)
    if (!this.selfContacting.size && !this.solver.meshContactCode) return;
    this.solver.setMeshContact([...this.selfContacting].map(([set, { thickness, triangles }]) => ({ first: set.offset, count: set.count, thickness, triangles: Array.from(triangles, (t) => set.offset + t) })));
  }

  /** @internal BendingElements.setEnabled. */
  enableBending(bending: BendingElements, on: boolean): void {
    this.assertLive('BendingElements.setEnabled');
    if (!bending.holding || bending.world !== this) throw new Error('BendingElements.setEnabled: they were removed');
    bending.setOn(on);
    if (bending.slots.length) this.solver.setBendStiffness(bending.slots, on ? bending.stiffness : 0);
  }

  /** @internal BendingElements.remove. */
  removeBending(bending: BendingElements): void {
    this.assertLive('BendingElements.remove');
    bending.markRemoved();
    this.pendingBends = this.pendingBends.filter((b) => b !== bending);
    if (this.bends.delete(bending)) this.solver.releaseJoints(bending.slots);
  }

  /** An end checked and copied. */
  private distanceEnd(end: DistanceEnd, what: string): PlacedEnd {
    if (end === null || typeof end !== 'object') throw new TypeError(`${what}: an end is { set, index }, { body, anchor? } or { point }`);
    if ('set' in end) {
      this.checkParticle(end.set, end.index, what);
      return { set: end.set, index: end.index };
    }
    if ('body' in end) {
      if (!(end.body instanceof Body)) throw new TypeError(`${what}: an end's body is a Body`);
      assertOwner(this, end.body);
      if (!end.body.alive) throw new Error(`${what}: the body was removed`);
      return { body: end.body, anchor: worldAnchor(end.anchor ?? [0, 0, 0], `${what}: anchor`) };
    }
    if ('point' in end) return { point: worldAnchor(end.point, `${what}: point`) };
    throw new TypeError(`${what}: an end is { set, index }, { body, anchor? } or { point }`);
  }

  /** Where an end is now, as the World knows it (authored or last read back). */
  private endPosition(end: PlacedEnd): Vec3 {
    if ('point' in end) return end.point;
    if ('body' in end) {
      const p = end.body.position;
      const r = rotate(end.body.rotation, end.anchor);
      return [p[0] + r[0], p[1] + r[1], p[2] + r[2]];
    }
    return this.particlePosition(end.set, end.index);
  }

  /** @internal DistanceConstraints.setEnabled. */
  enableDistances(constraints: DistanceConstraints, on: boolean): void {
    this.assertLive('DistanceConstraints.setEnabled');
    if (!constraints.holding || constraints.world !== this) throw new Error('DistanceConstraints.setEnabled: they were removed');
    constraints.setOn(on);
    if (constraints.slots.length) this.solver.setDistanceStiffness(constraints.slots, on ? stiffnessValue(constraints.stiffness) : 0);
  }

  /** @internal DistanceConstraints.remove. */
  removeDistances(constraints: DistanceConstraints): void {
    this.assertLive('DistanceConstraints.remove');
    constraints.markRemoved();
    this.pendingDistances = this.pendingDistances.filter((d) => d !== constraints);
    this.exclusions = this.exclusions.filter((e) => e.d !== constraints);
    if (this.distances.delete(constraints)) this.solver.releaseJoints(constraints.slots);
  }

  /**
   * Hold particle `index` of `set` to a target (it follows the target's pose), a rigid body (a ball
   * joint at the particle), or a point in the world, at `local` in that frame (default: where the
   * particle is now), hard (default) or ramped to a stiffness (N/m). A hard attachment to a moving
   * target trails it slightly (about a centimetre at π m/s; DEFORMABLES_DESIGN §4).
   *
   * Since D2-2 (2026-12-03, SKELETON_COUPLING_DESIGN §5.1): `index` may be a list of particles,
   * held as one Attachment (`local` then one per particle, or left out); and `stiffness: 'pin'`
   * (a target only) makes each particle a pin: mass 0 while pinned, moved by the target so that it
   * lies exactly on the target's pose applied to `local` at the end of every step, with no lag; a
   * teleport puts it there at rest. Removing the attachment gives it back its mass, from rest. A
   * particle has at most one pin.
   *
   * Since D2-3 (2026-12-03, SKELETON_COUPLING_DESIGN §5.2-5.3): `to` may be a `Skin`, and each
   * particle then follows the linear blend Σ wᵢ Tᵢ(localᵢ) of up to four targets (interpolated
   * across the frame's steps before blending): a skinned pin (`'pin'`, exactly on the blend at the
   * end of every step), or a world anchor at the blend, hard or ramped to a stiffness (a soft
   * follow). `local` with a skin is each particle's point in each influence's frame, flat: 3
   * numbers per influence slot (4 slots with `bones`, else one per target), default where the
   * particle is now in each frame (so the blend starts on it). Removing any of its targets, its
   * group or its set removes it.
   */
  attach(set: ParticleSet, index: number | ArrayLike<number>, to: Target | Body | Vec3 | Skin, options: AttachOptions = {}): Attachment {
    const what = 'attach';
    this.assertLive(what);
    if (isSkin(to)) return this.attachSkin(set, index, to, options);
    const many = typeof index !== 'number';
    if (many && (index == null || typeof (index as ArrayLike<number>).length !== 'number' || (index as ArrayLike<number>).length < 1)) throw new TypeError(`${what}: index is a particle or a list of at least one`);
    const indices = many ? Array.from(index as ArrayLike<number>) : [index as number];
    for (const i of indices) this.checkParticle(set, i, what);
    if (new Set(indices).size !== indices.length) throw new RangeError(`${what}: a particle is listed twice`);
    const pin = options.stiffness === 'pin';
    const stiffness = pin ? 'pin' : constraintStiffness(options.stiffness ?? 'hard', what, true);
    if (pin) {
      if (!(to instanceof Target)) throw new TypeError(`${what}: a pin is held by a target (stiffness 'pin' takes a Target)`);
      for (const i of indices) if (set.pinHeld[i]) throw new Error(`${what}: particle ${i} is already held by a pin`);
    }
    // The points given, one per particle (checked before anything changes)
    let given: Vec3[] | undefined;
    if (options.local !== undefined) {
      if (!(to instanceof Target || to instanceof Body)) throw new TypeError(`${what}: a world point takes no local (the point is the anchor)`);
      if (!many) given = [worldAnchor(options.local as Vec3, `${what}: local`)];
      else {
        const l = options.local as ArrayLike<unknown>;
        if (l != null && typeof l.length === 'number' && l.length === indices.length && typeof l[0] === 'object') given = Array.from(l as ArrayLike<Vec3>, (v) => worldAnchor(v, `${what}: local`));
        else {
          const flat = particleVectors(options.local as ArrayLike<number>, indices.length, `${what}: local (one per particle)`);
          given = indices.map((_, k) => [flat[3 * k], flat[3 * k + 1], flat[3 * k + 2]]);
        }
      }
    }
    let locals: Vec3[];
    let handle: Target | Body | null = null;
    if (to instanceof Target || to instanceof Body) {
      let x: Vec3;
      let q: Quat;
      if (to instanceof Target) {
        if (to.world !== this || !to.alive) throw new Error(`${what}: the target must be a live target of this World`);
        // Relative to where the target is before this frame's motion: that motion then carries the particle
        ({ position: x, rotation: q } = to.stepped);
      } else {
        assertOwner(this, to);
        if (!to.alive) throw new Error(`${what}: the body was removed`);
        x = to.position;
        q = to.rotation;
      }
      handle = to;
      locals = given ?? indices.map((i) => {
        const p = this.endPosition({ set, index: i });
        return rotate([-q[0], -q[1], -q[2], q[3]], [p[0] - x[0], p[1] - x[1], p[2] - x[2]]);
      });
    } else {
      const point = worldAnchor(to, `${what}: point`);
      locals = indices.map(() => [...point] as Vec3);
    }
    const attachment = new Attachment(this, set, indices, handle, locals, stiffness);
    if (handle instanceof Target) handle.attachments.add(attachment);
    if (pin) {
      for (const i of indices) this.holdPin(set, i, true);
      this.pins++;
    }
    this.pendingAttachments.push(attachment);
    return attachment;
  }

  /** attach to a Skin (D2-3): checked whole before anything changes. */
  private attachSkin(set: ParticleSet, index: number | ArrayLike<number>, skin: Skin, options: AttachOptions): Attachment {
    const what = 'attach';
    const many = typeof index !== 'number';
    if (many && (index == null || typeof (index as ArrayLike<number>).length !== 'number' || (index as ArrayLike<number>).length < 1)) throw new TypeError(`${what}: index is a particle or a list of at least one`);
    const indices = many ? Array.from(index as ArrayLike<number>) : [index as number];
    for (const i of indices) this.checkParticle(set, i, what);
    if (new Set(indices).size !== indices.length) throw new RangeError(`${what}: a particle is listed twice`);
    const pin = options.stiffness === 'pin';
    const stiffness = pin ? 'pin' : constraintStiffness(options.stiffness ?? 'hard', what, true);
    if (pin) for (const i of indices) if (set.pinHeld[i]) throw new Error(`${what}: particle ${i} is already held by a pin`);
    // The targets: a live group of this World, or a list of live targets of it
    const group = skin.targets instanceof TargetGroup ? skin.targets : null;
    if (group && (group.world !== this || !group.alive)) throw new Error(`${what}: a skin's target group must be a live group of this World`);
    const targets: readonly Target[] = group ? group.members : Array.isArray(skin.targets) ? skin.targets : [];
    if (!targets.length) throw new TypeError(`${what}: a skin's targets are a TargetGroup or a list of at least one Target`);
    for (const t of targets) if (!(t instanceof Target) || t.world !== this || !t.alive) throw new Error(`${what}: a skin's targets must be live targets of this World`);
    // Influence slots per particle: 4 with bones (Three.js skinIndex/skinWeight), else one per target, shared
    const bones = skin.bones;
    const slots = bones === undefined ? targets.length : 4;
    if (bones === undefined && targets.length > 4) throw new RangeError(`${what}: a skin without bones has 1 to 4 targets (each particle's influences); with more, give bones (4 per particle)`);
    const weights = skin.weights;
    const n = bones === undefined ? 1 : indices.length;
    if (weights == null || typeof weights.length !== 'number' || weights.length !== slots * n) throw new TypeError(`${what}: a skin's weights are ${bones === undefined ? 'one per target' : '4 per particle'} (${slots * n})`);
    if (bones !== undefined && (bones == null || typeof bones.length !== 'number' || bones.length !== 4 * indices.length)) throw new TypeError(`${what}: a skin's bones are 4 indices into its targets per particle (${4 * indices.length})`);
    const given = options.local === undefined ? null : particleVectors(options.local as ArrayLike<number>, -1, `${what}: local (with a skin, x, y, z per influence slot, flat)`);
    if (given && given.length !== 3 * slots * indices.length) throw new TypeError(`${what}: local with a skin is x, y, z per influence slot, ${slots} slots per particle, flat (${3 * slots * indices.length} numbers)`);
    const influences: AttachmentInfluence[][] = indices.map((i, k) => {
      const w = bones === undefined ? 0 : k;
      let sum = 0;
      const picked: { target: number; weight: number; slot: number }[] = [];
      for (let s = 0; s < slots; s++) {
        const weight = weights[w * slots + s];
        if (!(typeof weight === 'number' && weight >= 0 && Number.isFinite(Math.fround(weight)))) throw new RangeError(`${what}: particle ${i}'s skin weights are finite numbers at least 0`);
        if (weight === 0) continue;
        const bone = bones === undefined ? s : bones[4 * k + s];
        if (!(Number.isInteger(bone) && bone >= 0 && bone < targets.length)) throw new RangeError(`${what}: particle ${i}'s bone ${bone} is not an index into the skin's ${targets.length} targets`);
        picked.push({ target: bone, weight, slot: s });
        sum += weight;
      }
      if (!(sum > 0)) throw new RangeError(`${what}: particle ${i}'s skin weights sum to 0`);
      // Its point in each frame: given, or where it is now in that frame (as the target's record holds it when the next step starts)
      const p = given ? null : this.endPosition({ set, index: i });
      return picked.map(({ target, weight, slot }) => {
        let local: Vec3;
        if (given) local = [given[3 * (k * slots + slot)], given[3 * (k * slots + slot) + 1], given[3 * (k * slots + slot) + 2]];
        else {
          const { position: x, rotation: q } = targets[target].stepped;
          local = rotate([-q[0], -q[1], -q[2], q[3]], [p![0] - x[0], p![1] - x[1], p![2] - x[2]]);
        }
        return { target, weight: weight / sum, local };
      });
    });
    const locals = influences.map((inf) => skinPoint(targets, inf));
    const attachment = new Attachment(this, set, indices, null, locals, stiffness, { targets, influences });
    for (const t of attachment.held) t.attachments.add(attachment);
    if (pin) {
      for (const i of indices) this.holdPin(set, i, true);
      this.pins++;
    }
    this.pendingAttachments.push(attachment);
    return attachment;
  }

  /** The mass particle `i` of `set` has on the GPU: 0 while pinned by the set or held by a pin attachment. */
  private particleMass(set: ParticleSet, i: number): number {
    return set.pinned[i] || set.pinHeld[i] ? 0 : set.masses[i];
  }

  /** A pin attachment takes (or lets go of) particle `i`; its mass follows from the next step (a set not on the GPU yet takes it with its records). */
  private holdPin(set: ParticleSet, i: number, held: boolean): void {
    set.pinHeld[i] = held ? 1 : 0;
    if (!this.particleWrites.has(set)) this.particleMasses.set(set.offset + i, this.particleMass(set, i));
  }

  /** @internal Attachment.remove: its slots (and its target links) released; a pin's particles get their mass back. */
  removeAttachment(attachment: Attachment): void {
    this.assertLive('Attachment.remove');
    attachment.markRemoved();
    this.pendingAttachments = this.pendingAttachments.filter((a) => a !== attachment);
    for (const t of attachment.held) t.attachments.delete(attachment);
    const placed = this.attachments.delete(attachment);
    if (attachment.stiffness === 'pin') {
      this.pins--;
      const { set } = attachment;
      for (const i of attachment.indices) {
        // Unlinked now (its velocity zeroed): the slot's next particle is never driven
        if (placed) this.solver.unlinkTarget({ particle: set.offset + i });
        this.holdPin(set, i, false);
      }
    } else if (placed) this.solver.releaseJoints(attachment.slots);
  }

  /**
   * A kinematic target at `pose` (rotation default none): set it once per frame (Target.set) and
   * what it drives (Target.drive) and holds (attach) follows it through the frame's steps, with no
   * readback. Null when every target record (maxTargets) is in use.
   */
  addTarget(pose: TargetPose): Target | null {
    this.assertLive('addTarget');
    if (!this.maxTargets) throw new Error('World.addTarget: this World has no kinematic targets: create it with maxTargets');
    const checked = targetPose(pose, 'addTarget');
    const index = this.targetFree.length ? this.targetFree.pop()! : this.targetTop < this.maxTargets ? this.targetTop++ : -1;
    if (index < 0) return null;
    const target = new Target(this, index, checked);
    this.targetSet.add(target);
    // Placed by a jump (a reused record must not move from its last occupant's pose), apart from a
    // set before the next step, which moves from here
    this.targetPlacements.set(target, [...checked.position, ...checked.rotation]);
    return target;
  }

  /**
   * `count` kinematic targets in contiguous records, made together: a group posed once a frame with
   * one call (TargetGroup.setPoses, setMatrices; a skeleton's bones) and one upload of its run.
   * `poses` (7 numbers per target, position xyz and rotation xyzw) are where they start; default
   * every target at the origin, no rotation. Its members, `group.target(i)`, are Targets for
   * `attach` and `drive`. Null when no run of `count` free records is left (maxTargets).
   */
  addTargets(count: number, poses?: ArrayLike<number>): TargetGroup | null {
    this.assertLive('addTargets');
    if (!this.maxTargets) throw new Error('World.addTargets: this World has no kinematic targets: create it with maxTargets');
    if (!(Number.isSafeInteger(count) && count > 0)) throw new RangeError('World.addTargets: count is a positive integer');
    const initial = new Float64Array(7 * count);
    if (poses === undefined) for (let k = 0; k < count; k++) initial[7 * k + 6] = 1;
    else packPoses(poses, count, initial, 'addTargets');
    // First fit: a run of free records (freed ones, then the unused tail)
    const free = new Set(this.targetFree);
    let first = -1;
    for (let i = 0, run = 0; i < this.maxTargets && first < 0; i++) {
      run = i >= this.targetTop || free.has(i) ? run + 1 : 0;
      if (run === count) first = i - count + 1;
    }
    if (first < 0) return null;
    this.targetFree = this.targetFree.filter((i) => i < first || i >= first + count);
    this.targetTop = Math.max(this.targetTop, first + count);
    const group = new TargetGroup(this, first, count, initial);
    for (let k = 0; k < count; k++) {
      const member = new Target(this, first + k, null, group, k);
      group.members.push(member);
      this.targetSet.add(member);
    }
    this.targetGroups.push(group);
    return group;
  }

  /**
   * Bind a skeleton (D2-6, 2026-12-03, SKELETON_COUPLING_DESIGN §7.2): one target per bound bone
   * (a target group posed each frame from the bones' world matrices), fixed collision proxies
   * (capsules, spheres, boxes) driven by their bones, and pins and attachments of particles to bones
   * or to a SkinnedMesh's skin weights. Built on addTargets, Target.drive, addCapsule/addSphere/addBox
   * and attach only. Null (nothing made) when target records or body slots run out.
   */
  bindSkeleton(options: SkeletonBindingOptions): SkeletonBinding | null {
    return SkeletonBinding.create(this, options);
  }

  /** @internal TargetGroup.setPoses and setMatrices: packed (all or nothing), then written before the next step. */
  setTargetGroup(group: TargetGroup, poses: ArrayLike<number>, teleport: boolean, matrices: boolean): void {
    const what = matrices ? 'TargetGroup.setMatrices' : 'TargetGroup.setPoses';
    this.assertLive(what);
    if (!(group instanceof TargetGroup) || group.world !== this) throw new Error(`${what}: the group must belong to this World`);
    if (!group.alive) throw new Error(`${what}: the group was removed`);
    (matrices ? packMatrices : packPoses)(poses, group.count, group.scratch, what);
    group.poses.set(group.scratch);
    group.dirty = true;
    group.teleport ||= teleport;
  }

  /** @internal TargetGroup.remove. */
  removeTargetGroup(group: TargetGroup): void {
    this.assertLive('TargetGroup.remove');
    for (const member of group.members) this.dropTarget(member);
    this.targetGroups.splice(this.targetGroups.indexOf(group), 1);
    group.markRemoved();
  }

  /** The kinematic targets in the world. */
  get targets(): Target[] {
    return [...this.targetSet];
  }

  private checkTarget(target: Target, what: string): void {
    if (!(target instanceof Target) || target.world !== this) throw new Error(`${what}: the target must belong to this World`);
    if (!target.alive) throw new Error(`${what}: the target was removed`);
  }

  /** @internal Target.set: written before the next step (the last set before it wins; a teleport stays one). */
  setTarget(target: Target, pose: TargetPose, teleport: boolean): void {
    this.assertLive('Target.set');
    this.checkTarget(target, 'Target.set');
    if (target.group) throw new Error('Target.set: this target is a member of a target group: set the group\'s poses (TargetGroup.setPoses, setMatrices)');
    target.pose = targetPose(pose, 'Target.set');
    this.targetWrites.set(target, (this.targetWrites.get(target) ?? false) || teleport);
  }

  /** @internal Target.drive. */
  driveBody(target: Target, body: Body, offset: { position?: Vec3; rotation?: Quat }): void {
    this.assertLive('Target.drive');
    this.checkTarget(target, 'Target.drive');
    if (!(body instanceof Body)) throw new TypeError('Target.drive: drives a Body');
    assertOwner(this, body);
    if (!body.alive) throw new Error('Target.drive: the body was removed');
    if (!body.fixed) throw new Error('Target.drive: a target drives a fixed body (Body.setFixed(true) first)');
    if (body.shape === 'heightfield') throw new Error(IMMOVABLE_HEIGHTFIELD('Target.drive'));
    if (this.drivers.has(body)) throw new Error('Target.drive: the body is already driven by a target: release it first');
    if (offset === null || typeof offset !== 'object') throw new TypeError('Target.drive: offset is { position?, rotation? }');
    const pose = targetPose({ position: offset.position ?? [0, 0, 0], rotation: offset.rotation }, 'Target.drive: offset');
    // A target takes over from moveTo
    this.moves.delete(body);
    this.sliding.delete(body);
    body.target = null;
    target.drives.set(body, pose);
    this.drivers.set(body, target);
    this.pendingDrives.add(body);
  }

  /** @internal Target.release. */
  releaseBody(target: Target, body: Body): void {
    this.assertLive('Target.release');
    this.checkTarget(target, 'Target.release');
    if (this.drivers.get(body) !== target) throw new Error('Target.release: the body is not driven by this target');
    this.unlinkBody(body);
  }

  /** A body's drive dropped: unlinked in the solver (velocity zeroed) if it was linked. */
  private unlinkBody(body: Body): void {
    const target = this.drivers.get(body)!;
    target.drives.delete(body);
    this.drivers.delete(body);
    if (this.pendingDrives.delete(body)) return;
    if (!this.destroyed && !this.gpuError) this.solver.unlinkTarget({ body: body.index });
  }

  /** @internal Target.remove. */
  removeTarget(target: Target): void {
    this.assertLive('Target.remove');
    if (target.group) throw new Error('Target.remove: this target is a member of a target group: remove the group (TargetGroup.remove)');
    this.dropTarget(target);
  }

  /** A target taken out: its attachments go, the bodies it drives stop, its record is free. */
  private dropTarget(target: Target): void {
    for (const a of [...target.attachments]) a.remove();
    for (const body of target.driven) this.unlinkBody(body);
    this.targetWrites.delete(target);
    this.targetPlacements.delete(target);
    this.framed.delete(target);
    this.settle.delete(target);
    target.markRemoved();
    this.targetSet.delete(target);
    this.targetFree.push(target.index);
  }

  /** A target that drives a body moves this frame (a step reusing manifolds would not see the body arrive). */
  private drivenMoving(): boolean {
    if (!this.drivers.size && !this.pins) return false;
    // Called every step: no copies of the sets (STE-3690)
    const pins = this.pins > 0;
    const driving = (t: Target) => {
      if (t.drives.size > 0) return true;
      if (pins) for (const a of t.attachments) if (a.stiffness === 'pin') return true;
      return false;
    };
    for (const t of this.targetWrites.keys()) if (driving(t)) return true;
    for (const t of this.targetPlacements.keys()) if (driving(t)) return true;
    for (const t of this.framed) if (driving(t)) return true;
    for (const g of this.targetGroups) if (g.dirty || g.placement || g.framed) for (const t of g.members) if (driving(t)) return true;
    return false;
  }

  /** The targets set since the last step, and those that moved in the last frame held still (their previous pose made their pose). */
  private writeTargetPoses(): void {
    if (!this.maxTargets) return;
    const pose = (t: Target) => [...t.pose.position, ...t.pose.rotation];
    for (const t of this.settle) if (!this.targetWrites.has(t)) this.solver.writeTargets(t.index, pose(t));
    this.settle.clear();
    for (const [t, placed] of this.targetPlacements) this.solver.writeTargets(t.index, placed, { teleport: true });
    this.targetPlacements.clear();
    for (const [t, teleport] of this.targetWrites) {
      this.solver.writeTargets(t.index, pose(t), { teleport });
      // Attachments made from now on start from there (those placed in this step's flush started before it)
      t.stepped = t.pose;
      this.framed.add(t);
    }
    this.targetWrites.clear();
    // Groups: their runs when set; those moved in the last frame held still; a new one placed by a
    // jump (uploaded at once, before a set, which moves from there). The sets and holds are staged
    // and uploaded together below, one write per run of adjacent records (STE-3690: a crowd's
    // skeletons are one write a step, not one per skeleton; a single group's is its own run, as before)
    for (const g of this.targetGroups) {
      if (g.settle && !g.dirty) this.solver.stageTargets(g.first, g.poses, false);
      g.settle = false;
      if (g.placement) {
        this.solver.writeTargets(g.first, g.placement, { teleport: true });
        g.placement = null;
      }
      if (g.dirty) {
        this.solver.stageTargets(g.first, g.poses, g.teleport);
        g.written.set(g.poses);
        g.dirty = false;
        g.teleport = false;
        g.framed = true;
      }
    }
    this.solver.uploadStagedTargets();
  }

  /** Particle records, region count, masses, distance constraints and attachments, into the solver. */
  private flushParticles(): void {
    for (const { first, count, radius, damped } of this.particleReleases) {
      this.solver.releaseParticleSlots(first, count, radius);
      // A damped set's slots go back to the default record, so a later set there starts undamped
      if (damped) this.writeParticleDamping(first, count, 0);
    }
    this.particleReleases = [];
    for (const set of this.particleWrites) {
      const particles = Array.from({ length: set.count }, (_, k) => new Particle(this.scratch, this.particleMass(set, k), set.radius, set.initial.positions.subarray(3 * k, 3 * k + 3), this.particleMass(set, k) === 0 ? [0, 0, 0] : set.initial.velocities.subarray(3 * k, 3 * k + 3), set.friction));
      this.scratch.bodies.length = 0;
      this.solver.writeParticleSlots(set.offset, particles);
      // Opt-in damping (STE-3657): nothing is written for a set without it
      if (set.damping > 0) this.writeParticleDamping(set.offset, set.count, set.damping);
      set.dampingWritten = set.damping;
    }
    this.particleWrites.clear();
    this.solver.setParticleCount(this.particleTop);
    for (const [k, mass] of this.particleMasses) this.solver.setParticleMass(k, mass);
    this.particleMasses.clear();
    const slot = (set: ParticleSet, i: number) => this.solver.particleBase + set.offset + i;
    if (this.pendingDistances.length) {
      const pending = this.pendingDistances;
      this.pendingDistances = [];
      for (const d of pending) {
        const specs = d.ends.map(([x, y], k) => {
          // The world end first (a = -1), else as given
          const [a, b] = 'point' in y ? [y, x] : [x, y];
          const index = (e: PlacedEnd) => ('point' in e ? -1 : 'body' in e ? e.body.index : slot(e.set, e.index));
          const anchor = (e: PlacedEnd) => ('point' in e ? e.point : 'body' in e ? e.anchor : [0, 0, 0]);
          return { a: index(a), b: index(b), rA: anchor(a), rB: anchor(b), stiffness: stiffnessValue(d.stiffness), rest: d.rest[k], ...(d.strainLimit > 0 ? { limit: d.strainLimit } : {}), ...(d.damping > 0 ? { damping: d.damping } : {}) };
        });
        d.slots = this.solver.appendDistances(specs);
        this.distances.add(d);
        if (!d.enabled) this.solver.setDistanceStiffness(d.slots, 0);
      }
    }
    if (this.pendingBends.length) {
      const pending = this.pendingBends;
      this.pendingBends = [];
      for (const b of pending) {
        const specs = Array.from({ length: b.count }, (_, e) => ({
          x: Array.from(b.quads.subarray(4 * e, 4 * e + 4), (i) => slot(b.set, i)),
          K: b.K.subarray(4 * e, 4 * e + 4),
          c: b.c[e],
          stiffness: b.enabled ? b.stiffness : 0,
          ...(b.damping > 0 ? { damping: b.damping } : {}),
        }));
        b.slots = this.solver.appendBends(specs);
        this.bends.add(b);
      }
    }
    if (this.pendingAeros.length) {
      const pending = this.pendingAeros;
      this.pendingAeros = [];
      for (const e of pending) {
        const specs = Array.from({ length: e.count }, (_, t) => ({
          x: Array.from(e.triangles.subarray(3 * t, 3 * t + 3), (i) => slot(e.set, i)),
          drag: e.enabled ? e.drag : 0,
        }));
        e.slots = this.solver.appendAeros(specs);
        this.aeros.add(e);
      }
    }
    if (this.pendingTets.length) {
      const pending = this.pendingTets;
      this.pendingTets = [];
      for (const t of pending) {
        t.slots = this.solver.appendTets(this.tetSpecs(t, t));
        this.tetSets.add(t);
        if (t.collide) this.solver.excludeParticlePairs(tetExclusions(t.tets, t.slots).map(({ a, b, slot: k }) => ({ a: t.set.offset + a, b: t.set.offset + b, slot: k })));
      }
    }
    if (this.pendingRods.length) {
      const pending = this.pendingRods;
      this.pendingRods = [];
      for (const r of pending) {
        const parent = r.parent && r.parent.alive ? r.parent.index : -1;
        const specs: Parameters<GpuSolver3D['appendRods']>[0] = [];
        for (const chain of r.chains) {
          for (let k = 0; k + 1 < chain.length; k++) {
            const s = r.rest[specs.length];
            specs.push({ a: slot(r.set, chain[k]), b: slot(r.set, chain[k + 1]), q: s.q, restPrev: s.restPrev, restNext: s.restNext, prev: k > 0 ? specs.length - 1 : -1, next: k + 2 < chain.length ? specs.length + 1 : -1, parent: k === 0 ? parent : -1, parity: s.parity, length: s.length, kSS: s.kSS, kPrev: k === 0 && parent < 0 ? 0 : s.kPrev, kNext: s.kNext, on: r.enabled });
          }
        }
        r.slots = this.solver.appendRods(specs);
        this.rodSets.add(r);
      }
    }
    if (this.exclusions.some((e) => !e.placed)) {
      for (const e of this.exclusions) {
        if (e.placed) continue;
        // A constraint or set removed before it was placed took its pairs with it (removeDistances, removeParticles)
        const { set, d, list } = e;
        const pairs = [];
        for (let i = 0; i < list.length; i += 3) pairs.push({ a: set.offset + list[i + 1], b: set.offset + list[i + 2], slot: d.slots[list[i]] });
        this.solver.excludeParticlePairs(pairs);
        e.placed = true;
      }
    }
    if (this.pendingAttachments.length) {
      const pending = this.pendingAttachments;
      this.pendingAttachments = [];
      // Ball joints, in the order attached (a pin makes none)
      const joints = pending.filter((a) => a.stiffness !== 'pin');
      const specs = joints.flatMap((a) => a.indices.map((i, k) => {
        const to = a.to;
        // A target's anchor starts where its record is as the step starts (the pass moves it from then on); a skin's at its blend there
        const rA = a.skin ? skinPoint(a.skin.targets, a.skin.influences[k]) : to instanceof Target ? transformPoint(to.stepped, a.locals[k]) : a.locals[k];
        return { a: to instanceof Body ? to.index : -1, b: slot(a.set, i), rA, stiffness: stiffnessValue(a.stiffness as number | 'hard') };
      }));
      const slots = specs.length ? this.solver.appendParticleJoints(specs) : [];
      let n = 0;
      for (const a of joints) {
        a.slots = slots.slice(n, (n += a.count));
        this.attachments.add(a);
        if (a.skin) a.slots.forEach((s, k) => this.solver.linkSkin({ joint: s }, this.skinInfluences(a, k)));
        else if (a.to instanceof Target) a.slots.forEach((s, k) => this.solver.linkTarget((a.to as Target).index, { joint: s }, { position: a.locals[k] }));
      }
      // Pins: mass 0, then the link that moves them
      for (const a of pending) {
        if (a.stiffness !== 'pin') continue;
        a.indices.forEach((i, k) => {
          this.solver.setParticleMass(a.set.offset + i, 0);
          if (a.skin) this.solver.linkSkin({ particle: a.set.offset + i }, this.skinInfluences(a, k));
          else this.solver.linkTarget((a.to as Target).index, { particle: a.set.offset + i }, { position: a.locals[k] });
        });
        a.linked = true;
        this.attachments.add(a);
      }
    }
  }

  /** A skinned attachment's particle k's influences as the solver takes them (target records). */
  private skinInfluences(a: Attachment, k: number): { target: number; weight: number; position: Vec3 }[] {
    const skin = a.skin!;
    return skin.influences[k].map((i) => ({ target: skin.targets[i.target].index, weight: i.weight, position: i.local }));
  }

  /** The particle region's records into the particle snapshot. */
  private async readParticleRegion(writes: number): Promise<void> {
    const data = await this.solver.readParticles();
    if (this.destroyed) return;
    this.particleSnapshot ??= new Float32Array(this.maxParticles * BODY_FLOATS);
    this.particleSnapshot.set(data);
    this.particleReadAt = writes;
  }

  /** Slots the contact watch covers: every slot a pair can name (the particle region's too, whose words stay 0: never reported). */
  private get watchSlots(): number {
    return this.maxParticles > 0 ? this.solver.bodyCapacity : this.maxBodies;
  }

  // --- Save and restore (STE-3347) --------------------------------------------------------------

  /** One byte array holding a snapshot (a file, a Blob): see WorldSnapshot. */
  static encodeSnapshot(snapshot: WorldSnapshot): Uint8Array<ArrayBuffer> {
    return encodeSnapshot(snapshot);
  }
  /** encodeSnapshot's bytes back into a snapshot. Throws World.SnapshotError for anything else (no GPU involved). */
  static decodeSnapshot(bytes: ArrayBuffer | ArrayBufferView): WorldSnapshot {
    return decodeSnapshot(bytes);
  }
  /** What save, restore, encodeSnapshot and decodeSnapshot throw for a snapshot they cannot use. */
  static readonly SnapshotError = WorldSnapshotError;

  /**
   * Save the simulation as it stands after the steps submitted so far: a WorldSnapshot to restore
   * into a World built the same way (restore). It waits for the readbacks in flight, then reads
   * the solver's state back from the GPU (one copy submission and a map: about a frame), so it is
   * async. Stepping throws meanwhile. A read requested during the save waits for it to finish.
   * Contact queues keep unread events. See docs/API.md "Save and restore" for supported state.
   */
  async save(): Promise<WorldSnapshot> {
    this.assertLive('save');
    if (this.snapshotting) throw new Error('World.save: a save or restore is already running');
    this.assertSnapshotable('save');
    const finish = this.beginSnapshot();
    try {
      await this.drain();
      this.assertLive('save');
      this.assertSnapshotable('save');
      // Commands queued since the last step go to the GPU now, as the next step would send them
      this.flush();
      this.solver.prepareSave();
      const world: WorldSnapshotState = {
        steps: this.steps, owed: this.owed, dropped: this.dropped, maxSubsteps: this.substeps, readbackEvery: this.readbackEvery,
        adaptSoon: this.adaptSoon, clashFallback: this.solver.clashFallback, storageStats: this.storageStats ? structuredClone(this.storageStats) : null,
        params: structuredClone(this.solver.params) as unknown as Record<string, unknown>,
        sleepStep: this.sleepStep, sleepCounts: this.sleepCounts ? { ...this.sleepCounts } : null,
        broken: [...this.brokenPlaced],
        joints: [...this.joints].sort((x, y) => x.placed - y.placed).map((j) => ({ placed: j.placed, slot: j.slot, observed: j.observed() })),
        worldJoints: [...this.worldJoints].sort((x, y) => x.slot - y.slot).map((j) => ({ slot: j.slot, anchorWorld: j.anchorWorld })),
        cold: [...this.coldBodies].filter((b) => b.alive).map((b) => b.index).sort((x, y) => x - y),
        frozen: this.slots.flatMap((b) => (b?.alive && b.frozen ? [{ slot: b.index, state: structuredClone(b.frozen) }] : [])),
        targets: this.maxTargets > 0 ? this.targetsState() : null,
        geometry: { bytes: 0, hash: '' },
        pushes: { forces: pushList(this.forces), impulses: pushList(this.impulses) },
        moves: [...this.moves].map((b) => ({ slot: b.index, position: [...b.target!.position], rotation: b.target!.rotation ? [...b.target!.rotation] : null })),
        sliding: [...this.sliding].map(([b, left]) => ({ slot: b.index, left, position: [...b.target!.position], rotation: b.target!.rotation ? [...b.target!.rotation] : null })),
        contacts: this.contactWatch ? {
          pairs: this.contactWatch.pairs, capacity: this.contactWatch.capacity, flip: this.contactWatch.parity, live: this.contactsLive,
          overflows: this.contactOverflows, dropped: this.droppedEvents, growTo: this.contactGrowTo, ...this.retiredBodies.snapshotEntries(),
        } : null,
      };
      const solver = this.solver.snapshotState();
      const fingerprint = this.fingerprint(new Set(this.brokenPlaced));
      const addedAt = new Int32Array(this.slots.length);
      this.slots.forEach((b, i) => { addedAt[i] = b?.alive ? b.addedAt : 0; });
      const cpu: [string, Uint8Array][] = [
        ['world.addedAt', new Uint8Array(addedAt.buffer)],
        ['world.lifecycle', this.solver.lifecycle.slice()],
      ];
      if (this.sleepStates) cpu.push(['world.sleepStates', new Uint8Array(this.sleepStates.slice().buffer)]);
      const gpu = await this.solver.readSnapshotBuffers();
      world.geometry = geometryDigest(await this.solver.readGeometry());
      const watched = this.contactWatch?.snapshotBuffers() ?? [];
      const read = await this.solver.readRanges(watched.map(({ buffer }) => ({ buffer, ranges: [[0, buffer.size]] })));
      // The events in one form (STE-3772): their order within a step and the records already read are thread timing's
      const sets = watched.findIndex(({ name }) => name === 'contactSets'), events = watched.findIndex(({ name }) => name === 'contactEvents');
      if (sets >= 0 && events >= 0) read[events] = ContactWatch.canonicalEvents(read[sets], read[events]);
      // And the pair sets, with the held slots and CCD's pending sets beside them: two pairs with one home slot land in either order
      if (sets >= 0) {
        const held = watched.findIndex(({ name }) => name === 'contactHeld'), pending = watched.findIndex(({ name }) => name === 'contactPending');
        const one = ContactWatch.canonicalSets(read[sets], held >= 0 ? read[held] : null, pending >= 0 ? read[pending] : null);
        read[sets] = one.sets;
        if (held >= 0) read[held] = one.held!;
        if (pending >= 0) read[pending] = one.pending!;
      }
      gpu.push(...watched.map(({ name }, i) => ({ name, bytes: read[i] })));
      const sections: Record<string, Uint8Array> = {};
      const list: SnapshotSection[] = [];
      for (const { name, bytes, ranges } of [...gpu, ...cpu.map(([name, bytes]) => ({ name, bytes, ranges: undefined }))]) {
        sections[name] = bytes;
        list.push(ranges ? { name, bytes: bytes.byteLength, ranges } : { name, bytes: bytes.byteLength });
      }
      return {
        format: SNAPSHOT_FORMAT, version: SNAPSHOT_VERSION,
        header: { fingerprint, structure: this.structureCounts(), world, solver, sections: list },
        sections,
      };
    } finally {
      finish();
    }
  }

  /**
   * Continue a saved simulation in this World. Build it as the saved one was built (the same
   * options, the same bodies, joints and commands in the same order, as fresh build code would),
   * then restore: the solver's buffers, its step and storage state, sleep, joint breaks and
   * readings, and the World's clock come from the snapshot, and steps after it give what the saved
   * World's would have (bit-identical on the same device and build, given the same awaits:
   * docs/API.md "Save and restore"). The snapshot is checked before anything else (format, version,
   * sizes: World.SnapshotError, no GPU touched), then this World's structure against the saved one.
   */
  async restore(snapshot: WorldSnapshot): Promise<void> {
    const s = checkSnapshot(snapshot);
    this.assertLive('restore');
    if (this.snapshotting) throw new Error('World.restore: a save or restore is already running');
    this.assertSnapshotable('restore');
    const finish = this.beginSnapshot();
    try {
      await this.drain();
      this.assertLive('restore');
      this.assertSnapshotable('restore');
      this.flush();
      const { header } = s;
      const w = header.world;
      const broken = new Set(w.broken);
      const mismatch = (why: string) => {
        const saved = header.structure, here = this.structureCounts();
        return new WorldSnapshotError(`World.restore: this World is not built as the saved one was (${why}; saved: ${saved.bodies} bodies in ${saved.slots} slots, ${saved.joints} joints, maxBodies ${saved.maxBodies}; here: ${here.bodies} in ${here.slots}, ${here.joints}, ${here.maxBodies}). Build it with the same options, bodies, joints and commands in the same order, then restore`);
      };
      if (this.fingerprint(broken) !== header.fingerprint) throw mismatch('structure fingerprint differs');
      // CCD on or off is part of what the World was built as: restoring the saved params must not switch it (WC-12)
      const savedCcd = Number(w.params.ccdMinSpeed ?? 0) > 0, hereCcd = this.solver.params.ccdMinSpeed > 0;
      if (savedCcd !== hereCcd) throw new WorldSnapshotError(`World.restore: the snapshot was saved with ccd ${savedCcd ? 'on' : 'off'} and this World has it ${hereCcd ? 'on' : 'off'}; set world.ccd as the saved World had it, then restore`);
      if (this.solver.bodyCount !== header.solver.bodyCount || this.solver.jointCount !== header.solver.jointCount) throw mismatch('solver counts differ');
      const queue = this.solver.checkSleepQueue(header.solver);
      if (queue) throw new WorldSnapshotError(`World.restore: ${queue}`);
      // Hulls, static meshes, heightfields and compounds: this World's own upload, by hash (only the host writes them)
      const geometry = geometryDigest(await this.solver.readGeometry());
      this.assertLive('restore');
      if (geometry.bytes !== w.geometry.bytes || geometry.hash !== w.geometry.hash) throw mismatch(`its hulls, static meshes, heightfields or compounds differ (geometry records ${geometry.bytes} bytes, hash ${geometry.hash}; saved ${w.geometry.bytes}, ${w.geometry.hash})`);
      const byPlaced = new Map([...this.joints].map((j) => [j.placed, j]));
      for (const placed of broken) if (!byPlaced.has(placed)) throw mismatch(`no held joint placed ${placed}th to break`);
      for (const { placed, slot } of w.joints) if (byPlaced.get(placed)?.slot !== slot) throw mismatch(`joint ${placed} is not in slot ${slot}`);
      const sections = new Map(Object.entries(s.sections));
      const need = (name: string, bytes: number) => {
        const got = sections.get(name);
        if (!got || got.byteLength !== bytes) throw new WorldSnapshotError(`World.restore: section ${name} holds ${got?.byteLength ?? 'no'} bytes, this World needs ${bytes}`);
        return got;
      };
      need('world.addedAt', this.slots.length * 4);
      need('world.lifecycle', this.solver.lifecycle.byteLength);
      for (const { name } of this.solver.snapshotBuffers()) if (!sections.has(name)) throw new WorldSnapshotError(`World.restore: the snapshot has no ${name} section`);
      if ((w.sleepCounts === null) !== !sections.has('world.sleepStates')) throw new WorldSnapshotError('World.restore: sleep states and counts disagree');
      // Forces, impulses and moveTo name live bodies; contact reporting needs this World's watch
      const live = (slot: number, what: string): Body => {
        const b = this.slots[slot];
        if (!b?.alive) throw mismatch(`no body in slot ${slot} for its ${what}`);
        return b;
      };
      const forces = w.pushes.forces.map((p) => [live(p.slot, 'force'), p] as const);
      const impulses = w.pushes.impulses.map((p) => [live(p.slot, 'impulse'), p] as const);
      const moves = w.moves.map((m) => [live(m.slot, 'moveTo'), m] as const);
      const sliding = w.sliding.map((m) => [live(m.slot, 'moveTo'), m] as const);
      const c = w.contacts;
      if (!c && (this.fixed || this.reporting.size || this.forceReporting.size)) throw mismatch('this World reports contacts and the saved one did not');
      if (c && c.capacity !== this.contactOptions.events) throw mismatch(`contact events: ${this.contactOptions.events} here, ${c.capacity} saved`);
      if (c) {
        // A pool can reserve its slots before IDs are issued. Equal slot contents alone do
        // not prove that queued events name the same objects in this rebuilt World.
        const words = need('contactWatch', Math.max(16, this.watchSlots * 4));
        const savedWatch = new DataView(words.buffer, words.byteOffset, words.byteLength);
        for (const b of this.bodies) {
          const id = savedWatch.getUint32(4 * b.index, true) & 0x7fffffff;
          if (id !== b.id) throw mismatch(`lifetime ID in slot ${b.index}: ${b.id} here, ${id} saved`);
        }
        const missing = this.retiredBodies.restoreEntries(c.retired, c.retiredSlots);
        if (missing.length) throw mismatch(`removed bodies the saved World could still report (IDs ${missing.join(', ')}) were not removed from the same slots here`);
        // The saved watch's size (it grows as pairs overflow it)
        if (!this.contactWatch || this.contactWatch.pairs !== c.pairs) {
          this.contactWatch?.destroy();
          this.contactWatch = new ContactWatch(this.device, this.solver.bodyBuffer, this.watchSlots, c.pairs, this.contactOptions.events, this.solver.sleepStateBinding, this.solver.rigidMarginFraction);
          // Adaptive watches build the full target list on first opt-in, just as at creation.
          if (this.fixed) this.contactWatch.prewarm(this.solver.contactStorages(), this.fixed.contactForces);
        }
        for (const { name, buffer } of this.contactWatch.snapshotBuffers(false)) need(name, buffer.size);
        // CCD's pending sets (STE-3732): optional; a snapshot without them restores them empty
        if (sections.has('contactPending')) need('contactPending', this.contactWatch.pendingBytes);
      }

      // Joints the saved World saw break let go here too (their records come with the snapshot)
      const breaking = [...broken].map((placed) => byPlaced.get(placed)!);
      for (const j of breaking) {
        this.joints.delete(j);
        j.markBroken();
      }
      if (breaking.length) this.solver.releaseJoints(breaking.map((j) => j.slot));
      this.brokenPlaced.length = 0;
      this.brokenPlaced.push(...w.broken);
      Object.assign(this.solver.params, structuredClone(w.params));
      // Saved with no gravity, its up was the wind's up (STE-3736): this World's wind takes it
      if (this.solver.params.gravity === 0) this.windUp = [...this.solver.params.up] as Vec3;
      this.solver.prepareRestore(header.solver, need('statics', sections.get('statics')?.byteLength ?? 0).byteLength);
      const ranged = new Map(header.sections.filter((e) => e.ranges).map((e) => [e.name, e.ranges!]));
      for (const { name, buffer } of this.solver.snapshotBuffers()) {
        const ranges = ranged.get(name);
        if (!ranges) need(name, buffer.size);
        else if (ranges.some(([offset, n]) => offset + n > buffer.size)) throw new WorldSnapshotError(`World.restore: section ${name} reaches past this World's ${buffer.size}-byte buffer`);
      }
      this.solver.restoreBuffers(header.solver, new Map([...sections].map(([name, bytes]) => [name, { bytes, ranges: ranged.get(name) }])));
      this.solver.lifecycle.set(sections.get('world.lifecycle')!);
      if (c) {
        const watch = this.contactWatch!;
        for (const { name, buffer } of watch.snapshotBuffers(false)) this.device.queue.writeBuffer(buffer, 0, sections.get(name)!.slice());
        watch.restorePending(sections.get('contactPending') ?? null);
        if (watch.hasForceTargets || this.forceReporting.size) this.writeContactTargets(watch);
        watch.parity = c.flip;
        this.contactsLive = c.live;
        this.contactOverflows = c.overflows;
        this.droppedEvents = c.dropped;
        this.contactGrowTo = c.growTo;
        // Host state the snapshot does not hold: a pair held back before it may report its end
        this.impacts.clear();
      } else if (this.contactWatch) {
        // An adaptive watch can outlive the last subscription. Rewind to before it existed.
        this.contactWatch.destroy();
        this.contactWatch = null;
        this.contactsLive = false;
        this.contactOverflows = this.droppedEvents = this.contactGrowTo = 0;
        this.retiredBodies.restoreEntries([]);
        this.impacts.clear();
      }
      // Standing forces, this step's impulses and moveTo, as the saved World held them
      for (const b of [...this.moves, ...this.sliding.keys()]) b.target = null;
      this.moves.clear();
      this.sliding.clear();
      this.forces.clear();
      this.impulses.clear();
      const pushes = (p: PushSnapshot): Pushes => ({ lin: [p.lin[0], p.lin[1], p.lin[2]], offLin: [p.offLin[0], p.offLin[1], p.offLin[2]], moment: [p.moment[0], p.moment[1], p.moment[2]] });
      for (const [b, p] of forces) this.forces.set(b, pushes(p));
      for (const [b, p] of impulses) this.impulses.set(b, pushes(p));
      const target = (m: { position: number[]; rotation: number[] | null }) => ({ position: [...m.position] as Vec3, rotation: m.rotation ? [...m.rotation] as Quat : undefined });
      for (const [b, m] of moves) { b.target = target(m); this.moves.add(b); }
      for (const [b, m] of sliding) { b.target = target(m); this.sliding.set(b, m.left); }

      // The World's side
      this.steps = w.steps;
      this.owed = w.owed;
      // Drawing between steps (STE-3757, 2026-12-05): the restored records' own two poses, as saved, until the next update
      this.drawAlpha = 1;
      this.dropped = w.dropped;
      this.substeps = w.maxSubsteps;
      this.readbackEvery = w.readbackEvery;
      this.adaptSoon = w.adaptSoon;
      this.storageStats = w.storageStats ? structuredClone(w.storageStats) as typeof this.storageStats : null;
      this.sleepStep = w.sleepStep;
      this.sleepCounts = w.sleepCounts ? Object.freeze({ ...(w.sleepCounts as SleepStats) }) : null;
      const states = sections.get('world.sleepStates');
      this.sleepStates = states ? new Uint32Array(states.slice().buffer) : null;
      for (const { placed, observed } of w.joints) byPlaced.get(placed)!.restoreObserved(observed);
      // Position motors set since the build: their records come with the snapshot, and the rows with them
      if ([...this.joints].some((j) => j.motor?.type === 'position')) this.solver.enableHingeServo();
      // A fixed joint's pull apart (STE-3338) is placed with its joint, so the build compiled it; kept certain here as well
      if ([...this.joints].some(pullApart)) this.solver.enablePullThreshold();
      const worldJoints = new Map([...this.worldJoints].map((j) => [j.slot, j]));
      for (const { slot, anchorWorld } of w.worldJoints) worldJoints.get(slot)?.setTarget([...anchorWorld]);
      this.coldBodies.clear();
      for (const slot of w.cold) this.coldBodies.add(this.slots[slot]!);
      if (w.targets) this.restoreTargets(w.targets);
      const addedAt = new Int32Array(sections.get('world.addedAt')!.slice().buffer);
      const frozen = new Map(w.frozen.map(({ slot, state }) => [slot, state as Required<BodyState>]));
      // Body.position and the rest read the restored records, as after a readback of every body
      const records = new Float32Array(sections.get('bodies')!.slice().buffer);
      const n = Math.min(this.snapshot.length, records.length);
      this.snapshot.set(records.subarray(0, n));
      this.readAt.fill(this.writes, 0, n / BODY_FLOATS);
      for (const b of this.slots) {
        if (!b?.alive) continue;
        b.addedAt = addedAt[b.index];
        b.frozen = frozen.get(b.index) ?? null;
        if (!b.frozen) b.state = { position: this.stateOf(b, B_POS, 3) as Vec3, rotation: this.stateOf(b, B_ROT, 4) as Quat, velocity: this.stateOf(b, B_VEL, 3) as Vec3, angularVelocity: this.stateOf(b, B_ANGVEL, 3) as Vec3 };
      }
      // ParticleSet.positions and velocities: the restored particle region, as after a readback of it
      if (this.maxParticles > 0) {
        const base = this.solver.particleBase * BODY_FLOATS;
        this.particleSnapshot ??= new Float32Array(this.maxParticles * BODY_FLOATS);
        this.particleSnapshot.set(records.subarray(base, base + this.particleSnapshot.length));
        this.particleReadAt = this.writes;
      }
    } finally {
      finish();
    }
  }

  private beginSnapshot(): () => void {
    let release!: () => void;
    this.snapshotting = new Promise<void>(resolve => { release = resolve; });
    return () => {
      this.snapshotting = null;
      release();
    };
  }

  /** Wait until no readback or adaptation is in flight (each one landing changes CPU state a step reads). */
  private async drain(): Promise<void> {
    for (;;) {
      const waits = [this.reading, this.adaptation, this.sleepReading].filter((p) => p !== null);
      if (!waits.length) return;
      await Promise.allSettled(waits);
    }
  }

  /** What snapshots do not cover yet, refused by name. */
  private assertSnapshotable(what: 'save' | 'restore'): void {
    const fail = (why: string): never => {
      throw new Error(`World.${what}: ${why} (docs/API.md "Save and restore")`);
    };
    if (this.strandGroups?.size) fail('independent strands are not saved');
    if (this.sdfState !== 'off') fail('SDF collisions are not saved');
    if (this.retiredWatch) fail('a contact watch replaced at the last step still holds unread events; step once more, then save');
  }

  /** Counts for a mismatch's message. */
  private structureCounts(): { slots: number; bodies: number; joints: number; maxBodies: number } {
    return { slots: this.slots.length, bodies: this.slots.filter((b) => b?.alive).length, joints: this.joints.size, maxBodies: this.maxBodies };
  }

  /**
   * A hash of what the snapshot's buffers assume of the World and the host doesn't restore: its
   * options, every slot's body (shape, mass, material, flags), every held joint (definition and
   * slot) and world joint. The joints placed `broken` are left out (a readback saw them break).
   */
  private fingerprint(broken: ReadonlySet<number>): string {
    const f = new Fingerprint();
    // Preserve fingerprints of fixed worlds saved before contactForces existed.
    const plan = this.fixed && !this.fixed.contactForces ? { ...this.fixed, contactForces: undefined } : this.fixed;
    f.add(`world ${this.maxBodies} ${this.maxParticles} ${this.maxTargets} ${JSON.stringify(plan)} ${this.solver.positionPrecision} ${this.solver.sleeping} ${this.solver.bodyCount} ${this.solver.jointCount}`);
    // Include non-default contact settings without changing existing default fingerprints.
    if (this.solver.gravityWarmStart) f.add('gravityWarmStart');
    if (this.solver.rigidMarginFraction !== undefined) f.add(`rigidMarginFraction ${this.solver.rigidMarginFraction}`);
    if (this.solver.restitutionCombine !== 'average') f.add(`restitutionCombine ${this.solver.restitutionCombine}`);
    if (this.solver.frictionCombine !== 'geometric') f.add(`frictionCombine ${this.solver.frictionCombine}`);
    if (this.units) f.add(`units ${this.units.length} ${this.units.mass} ${this.units.time}`);
    // Every slot as 20 numbers (its body's shape, size, mass, material and flags; NaN: empty), hashed as bits
    const SHAPES = ['box', 'sphere', 'hull', 'capsule', 'mesh', 'heightfield', 'compound'];
    const hulls = new Map<HullShape, number>();
    const record = new Float64Array(this.slots.length * 20);
    this.slots.forEach((b, i) => {
      const o = i * 20;
      if (!b?.alive) {
        record[o] = NaN;
        return;
      }
      if (b.restitution) f.add(`restitution ${i} ${b.restitution}`);
      const m = b.massProperties;
      let hull = -1;
      if (b.solverHull) {
        hull = hulls.get(b.solverHull) ?? hulls.size;
        if (hull === hulls.size) hulls.set(b.solverHull, hull);
      }
      const flags = (b.fixed ? 1 : 0) | (b.sensor ? 2 : 0) | (b.enabledState ? 4 : 0) | (b.allowSleep ? 8 : 0) | (b.reportContacts ? 16 : 0);
      if (b.contactForceThreshold !== null) f.add(`contact force ${b.index} ${b.contactForceThreshold}`);
      record.set([SHAPES.indexOf(b.shape), ...b.size, b.density, b.friction, m?.mass ?? -1, ...(m?.moments ?? [-1, -1, -1]), flags, b.group, b.collidesWith, b.gravityScale, b.damping.linear, b.damping.angular, hull], o);
    });
    f.addWords(new Uint32Array(record.buffer));
    for (const shape of hulls.keys()) f.add(JSON.stringify(shape));
    const joints = [...this.joints].filter((j) => !broken.has(j.placed)).sort((x, y) => x.placed - y.placed);
    for (const j of joints) {
      const torques = j.breakTorque < Infinity || j.yieldTorque < Infinity ? [String(j.breakTorque), String(j.yieldTorque)] : [];
      const start = j.initialPenalty > 0 ? [`initialPenalty ${j.initialPenalty}`] : [];
      f.add(JSON.stringify([j.placed, j.slot, j.type, j.a.index, j.b.index, j.anchorA, j.anchorB, j.axisA, j.axisB, j.limits?.map(String), j.swingTwist, j.frame, String(j.breakForce), j.breakOnPull, j.restRotation, String(j.yieldForce), String(j.breakBend), String(j.stiffness), j.rest, ...torques, ...start]));
    }
    f.add(`broken ${[...broken].sort((x, y) => x - y).join(',')}`);
    // Free slots in the order adds take them, native sensors, and body pools: their slots, the order
    // leases take vacant ones, their leases and templates
    f.add(`free ${this.free.join(',')} sensors ${this.solver.nativeSensorsActive}`);
    for (const r of this.reservations) {
      if (r.contactForceThreshold !== null) f.add(`pool contact force ${r.contactForceThreshold}`);
      f.add(JSON.stringify(['pool', r.capacity, r.indices, r.vacant, [...r.live].map((b) => b.index).sort((x, y) => x - y), r.hull, r.gravityScale, r.dampingRate, r.sensor]));
    }
    if (this.maxParticles > 0 || this.maxTargets > 0) this.fingerprintParticles(f);
    for (const j of [...this.worldJoints].sort((x, y) => x.slot - y.slot)) f.add(JSON.stringify([j.slot, j.body.index, j.anchorBody, j.policy]));
    return f.digest();
  }

  /**
   * The particle and target structure a snapshot assumes: particle sets (region, masses, pins),
   * their distance, bending, aero and attachment elements (slots, settings, on or off), targets and
   * groups (record indices) and what drives what.
   */
  private fingerprintParticles(f: Fingerprint): void {
    const bits = (a: ArrayLike<number>) => new Uint32Array(Float64Array.from(a).buffer);
    f.add(`particles ${this.solver.particleCount} ${this.particleTop} ${JSON.stringify(this.particleFree)}`);
    for (const set of [...this.liveSets].sort((x, y) => x.offset - y.offset)) {
      // A damped set's rate is part of what a snapshot assumes; an undamped set's line is as before the option (STE-3657)
      f.add(`set ${set.offset} ${set.count} ${set.radius} ${set.friction} ${this.selfColliding.has(set)}${set.damping > 0 ? ` damping ${set.damping}` : ''}`).addWords(bits(set.masses)).addWords(bits(set.pinned)).addWords(bits(set.pinHeld));
      // A set in self-contact: its thickness and triangles (a set without has the lines it had before; STE-3691)
      const contact = this.selfContacting.get(set);
      if (contact) f.add(`selfContact ${contact.thickness}`).addWords(contact.triangles);
    }
    for (const d of [...this.distances].sort((x, y) => (x.slots[0] ?? -1) - (y.slots[0] ?? -1))) {
      f.add(`distance ${String(d.stiffness)} ${d.strainLimit} ${d.damping} ${d.enabled}`).addWords(bits(d.slots)).addWords(bits(d.rest));
    }
    for (const b of [...this.bends].sort((x, y) => (x.slots[0] ?? -1) - (y.slots[0] ?? -1))) {
      f.add(`bend ${b.set.offset} ${b.stiffness} ${b.damping} ${b.enabled}`).addWords(bits(b.slots)).addWords(bits(b.quads));
    }
    for (const a of [...this.aeros].sort((x, y) => (x.slots[0] ?? -1) - (y.slots[0] ?? -1))) {
      f.add(`aero ${a.set.offset} ${a.drag} ${a.enabled}`).addWords(bits(a.slots)).addWords(bits(a.triangles));
    }
    for (const t of [...this.tetSets].sort((x, y) => (x.slots[0] ?? -1) - (y.slots[0] ?? -1))) {
      f.add(`tet ${t.set.offset} ${t.mu} ${t.lambda} ${t.enabled}${t.collide ? ' collide' : ''}${t.damping > 0 ? ` damping ${t.damping}` : ''}`).addWords(bits(t.slots)).addWords(bits(t.tets)).addWords(bits(t.inverse)).addWords(bits(t.edges)).addWords(bits(t.volume));
    }
    for (const a of [...this.attachments].sort((x, y) => (x.slots[0] ?? -1) - (y.slots[0] ?? -1))) {
      const to = a.to instanceof Target ? `target ${a.to.index}` : a.to ? `body ${a.to.index}` : a.skin ? `skin ${a.skin.targets.map((t) => t.index).join(',')}` : 'world';
      f.add(`attach ${a.set.offset} ${String(a.stiffness)} ${to} ${a.linked} ${a.held.map((t) => t.index).join(',')}`).addWords(bits(a.slots)).addWords(bits(a.indices));
    }
    f.add(`targets ${this.targetTop} ${JSON.stringify(this.targetFree)} ${[...this.targetSet].map((t) => `${t.index}${t.group ? 'g' : ''}`).sort().join(',')}`);
    for (const g of this.targetGroups) f.add(`group ${g.first} ${g.count}`);
    for (const [body, target] of [...this.drivers].sort((x, y) => x[0].index - y[0].index)) f.add(`drive ${body.index} ${target.index} ${JSON.stringify(target.drives.get(body))}`);
  }

  /** The targets' host side, for World.save. */
  private targetsState(): TargetsSnapshot {
    const pose = (p: { position: Vec3; rotation: Quat }) => [...p.position, ...p.rotation];
    return {
      singles: [...this.targetSet].filter((t) => !t.group).sort((x, y) => x.index - y.index).map((t) => ({
        index: t.index, pose: pose(t.pose), stepped: pose(t.stepped), framed: this.framed.has(t), settle: this.settle.has(t),
        write: this.targetWrites.has(t) ? this.targetWrites.get(t)! : null, placement: this.targetPlacements.get(t)?.slice() ?? null,
      })),
      groups: this.targetGroups.map((g) => ({
        first: g.first, poses: Array.from(g.poses), written: Array.from(g.written), placement: g.placement ? Array.from(g.placement) : null,
        dirty: g.dirty, teleport: g.teleport, framed: g.framed, settle: g.settle,
      })),
    };
  }

  /** World.restore: the targets as the saved World left them (what the build queued is replaced). */
  private restoreTargets(state: TargetsSnapshot): void {
    const singles = new Map([...this.targetSet].filter((t) => !t.group).map((t) => [t.index, t]));
    const groups = new Map(this.targetGroups.map((g) => [g.first, g]));
    if (singles.size !== state.singles.length || groups.size !== state.groups.length) throw new WorldSnapshotError('World.restore: this World holds other targets than the saved one');
    const asPose = (a: number[]) => ({ position: a.slice(0, 3) as Vec3, rotation: a.slice(3, 7) as Quat });
    this.framed.clear();
    this.settle.clear();
    this.targetWrites.clear();
    this.targetPlacements.clear();
    for (const s of state.singles) {
      const t = singles.get(s.index);
      if (!t) throw new WorldSnapshotError(`World.restore: no target in record ${s.index}`);
      t.pose = asPose(s.pose);
      t.stepped = asPose(s.stepped);
      if (s.framed) this.framed.add(t);
      if (s.settle) this.settle.add(t);
      if (s.write !== null) this.targetWrites.set(t, s.write);
      if (s.placement) this.targetPlacements.set(t, s.placement.slice());
    }
    for (const s of state.groups) {
      const g = groups.get(s.first);
      if (!g || g.poses.length !== s.poses.length) throw new WorldSnapshotError(`World.restore: no group of ${s.poses.length / 7} targets at record ${s.first}`);
      g.poses.set(s.poses);
      g.written.set(s.written);
      g.placement = s.placement ? Float64Array.from(s.placement) : null;
      g.dirty = s.dirty;
      g.teleport = s.teleport;
      g.framed = s.framed;
      g.settle = s.settle;
    }
  }

  // --- Stepping ----------------------------------------------------------------------------------

  /** Steps taken so far. */
  get stepCount(): number {
    return this.steps;
  }

  /**
   * Cumulative seconds `update` discarded because more than maxSubsteps steps were owed (the at most
   * one dt carried to the next update is not counted, nor is simulated time). Counts only the time
   * passed to `update`: time an app clamps or never delivers (a hidden tab) is invisible here. CPU
   * accounting, not GPU time. Past ~1.8e308 total it reads Infinity.
   */
  get droppedTime(): number {
    return this.dropped;
  }

  /**
   * Drawing between steps (STE-3757, 2026-12-05): the share of a step, 0 to 1, that the last `update` carried over
   * (owed time over dt; 1 when it ran its most steps and dropped the rest), or 1 after `step`. With `interpolate`,
   * BodyMesh draws each body this far from its pose at the start of the last step to its pose after it.
   */
  get alpha(): number {
    return this.drawAlpha;
  }

  /** Run the fixed steps `seconds` of time owes (at most maxSubsteps). Returns how many ran. */
  update(seconds: number): number {
    this.assertLive('update');
    // Non-finite time throws before it reaches the accumulator (NaN would stop time for good)
    this.owed += checkDelta(seconds);
    // How many steps this call runs: fixed bodies moved with moveTo slide over all of them
    this.stepsThisUpdate = Math.max(1, Math.min(this.maxSubsteps, Math.floor(this.owed / this.dt)));
    // With targets, step k of the n this call runs ends (k + 1) / n through the frame (the same arithmetic as the loop counts them)
    let steps = 0;
    if (this.maxTargets > 0 || this.strandGroups?.size) for (let owed = this.owed; owed >= this.dt && steps < this.maxSubsteps; owed -= this.dt) steps++;
    let n = 0;
    try {
      while (this.owed >= this.dt && n < this.maxSubsteps) {
        if (this.strandGroups?.size) this.strandStepsLeft = steps - n;
        if (this.maxTargets > 0) this.step({ targetFraction: Math.min(1, (n + 1) / steps) });
        else this.step();
        this.owed -= this.dt;
        n++;
      }
    } finally {
      this.strandStepsLeft = 1;
      this.stepsThisUpdate = 1;
    }
    // Behind by more than maxSubsteps allow: let the rest go rather than fall further behind
    const carried = Math.min(this.owed, this.dt);
    this.dropped += this.owed - carried;
    this.owed = carried;
    this.drawAlpha = carried / this.dt;
    return n;
  }

  /** One fixed step (dt). Detect contacts by default; optionally reuse within a frame. */
  step(options: StepOptions = {}): void {
    this.assertLive('step');
    if (this.snapshotting) throw new Error('World.step: a save or restore is running (await it first)');
    this.assertSdfReady();
    this.drawAlpha = 1;
    const movingKinematics = [...this.moves, ...this.sliding.keys()].some(body => body.enabled) || this.drivenMoving();
    this.flush();
    this.solver.prepareInitialContacts();
    this.writeTargetPoses();
    this.slide();
    this.push();
    const skipped = this.solver.skippedSteps;
    this.solver.step(movingKinematics ? (this.maxTargets > 0 ? { targetFraction: options.targetFraction } : {}) : options);
    // A step ending the frame: the targets moved in it hold still from the next step unless set again
    if (this.maxTargets > 0 && (options.targetFraction ?? 1) === 1) {
      for (const t of this.framed) this.settle.add(t);
      this.framed.clear();
      for (const g of this.targetGroups) if (g.framed) {
        g.settle = true;
        g.framed = false;
      }
    }
    for (const body of this.coldBodies) if (body.enabled) {
      this.solver.lifecycle[body.index] = 0;
      this.coldBodies.delete(body);
    }
    this.arrive();
    this.steps++;
    if (this.strandGroups?.size) {
      try {
        for (const group of this.strandGroups) group.step(this.strandStepsLeft);
      } catch (error) {
        // Rigid work is already submitted. Do not let later steps silently diverge.
        this.gpuError = error instanceof Error ? error : new Error(String(error));
        throw this.gpuError;
      }
    }
    if (this.contactGrowTo && !this.reading && !this.retiredWatch) this.growContactWatch();
    const touches = this.reporting.size > 0 || this.contactsLive;
    // A quiescent step can leave the last encoded step's contact buffer in place.
    const loads = this.forceReporting.size > 0 && this.iterations > 0 && this.solver.skippedSteps === skipped;
    if (this.contactWatch && (touches || loads)) {
      // With CCD on, a speculative contact touches once a step finds its gap closed (WC-13 slice 3)
      const p = this.solver.params;
      const open = p.ccdMinSpeed > 0 ? (this.solver.rigidMarginFraction === undefined ? p.contactMargin / (1 - p.alpha) : p) : undefined;
      // Use raw solved rows for loads. The SDF bridge can combine many patches into one touch.
      const rows = this.solver.contactStorage;
      this.contactWatch.run(touches ? this.sdfBridge?.contactEventStorage() ?? rows : null, this.solver.manifoldCapacity, this.steps, this.dt, open,
        loads ? rows : undefined, this.solver.hasGeometry);
      this.contactsLive = this.reporting.size > 0;
    }
    if (this.solver.sleeping && this.steps % ADAPT_EVERY === 0 && !this.sleepReading) {
      // Sleep states with the counters (ADAPT_EVERY steps): Body.sleeping, and quiescence engages
      const reading = this.readSleep();
      this.sleepReading = reading;
      void reading.then(() => { this.sleepReading = null; }, (error) => {
        this.sleepReading = null;
        if (!this.destroyed) this.gpuError ??= error instanceof Error ? error : new Error(String(error));
      });
    }
    // The colour cap's adaptation reads the sleeping count (GpuSolver3D.adaptColors): it waits for the sleep read in
    // flight (on an ADAPT_EVERY step, the one just issued), so it sees that read's count whichever readback lands first
    // (STE-3759, 2026-12-05: the two raced, and a restored World's cap could differ from the saved one's, run by run)
    const sleepGate = this.sleepReading ? this.sleepReading.then(() => {}, () => {}) : null;
    if ((this.steps % ADAPT_EVERY === 0 || this.adaptSoon) && !this.adapting) {
      this.adapting = true;
      this.adaptSoon = false;
      const bridge=this.sdfBridge;
      const readStep = this.steps;
      const read=this.solver.readCounters();
      void read.then(counters => this.noteCounters(counters, readStep), () => {});
      void read.catch(error=>{
        if(!this.destroyed)this.gpuError ??= error instanceof Error?error:new Error(String(error));
      });
      const counters=sleepGate ? read.then(counters => sleepGate.then(() => counters)) : read;
      const adaptation=bridge
        ? counters.then(counters=>{
          if(this.destroyed||this.sdfBridge!==bridge)return false;
          // Colours adapt whatever the pair policy: a frozen cap shares colours Jacobi-style in dense piles.
          this.solver.adaptColors(counters);
          return this.sdfBroadphase.autoGrow!==false&&!this.sdfError ? this.adaptSdfCollisions(counters) : false;
        })
        : counters.then(counters=>{
          if(!this.destroyed&&!this.sdfBridge&&this.sdfState==='off')this.solver.adapt(counters);
        });
      const settled=adaptation.catch(error=>{
        if(this.destroyed || this.sdfBridge!==bridge)return;
        const failure=error instanceof Error?error:new Error(String(error));
        if(bridge)this.sdfError=failure;
        else this.gpuError ??= failure;
      });
      const done = settled.finally(()=>{this.adapting=false;this.adaptation=null;});
      this.adaptation = done;
    }
    if (this.readbackEvery > 0 && this.steps % this.readbackEvery === 0 && !this.reading) {
      // A listener's error is the application's, not the GPU's: reported, and the world goes on
      void this.beginRead(this.tracked ?? undefined).then((outcome) => {
        if (outcome.listenerError) console.error('three-avbd: an onContact/onContactForce/onBreak listener threw during an automatic readback (the readback completed):', outcome.listenerError.error);
      }, (error) => {
        if (!this.destroyed) this.gpuError ??= error instanceof Error ? error : new Error(String(error));
      });
    }
  }

  /**
   * A larger contact watch in place of the one that overflowed, its reporting bodies copied. The
   * old one is kept until a read has taken its unread events (never while a read is in flight).
   */
  private growContactWatch(): void {
    const old = this.contactWatch!;
    const pairs = this.contactGrowTo;
    this.contactGrowTo = 0;
    const next = new ContactWatch(this.device, this.solver.bodyBuffer, this.watchSlots, pairs, this.contactOptions.events, this.solver.sleepStateBinding, this.solver.rigidMarginFraction);
    this.writeContactTargets(next);
    this.retiredWatch = old;
    this.contactWatch = next;
  }

  private writeContactTargets(watch: ContactWatch, changed?: number[]): void {
    // Every partner needs an ID, including bodies that do not themselves report.
    if (watch.hasForceTargets || this.forceReporting.size) {
      const indices = watch.hasForceTargets ? changed : undefined;
      watch.prepareForces(this.solver.manifoldCapacity);
      watch.setTargets(this.slots, indices);
    } else {
      const indices = changed ?? this.bodies.map(b => b.index);
      const bodies = indices.map(index => this.slots[index]);
      watch.setWatched(indices, bodies.map(b => b?.id ?? 0), bodies.map(b => !!b?.reportContacts));
    }
  }

  /** After a readback found `watch`'s sets full: the size to grow to, if it can grow. */
  private planContactGrowth(watch: ContactWatch): void {
    // Fixed storage never grows: overflow stays counted (contactSetOverflows) and unrepaired
    if (watch !== this.contactWatch || this.fixed) return;
    // A set never holds more pairs than the step has pair records (World passes manifoldCapacity
    // to run), so that many is enough; past the device's binding limit it stays saturated
    const limits = this.device.limits;
    const limit = ContactWatch.maxPairs(Math.min(limits.maxStorageBufferBindingSize, limits.maxBufferSize));
    const target = Math.min(this.solver.manifoldCapacity, limit);
    if (target > watch.pairs) this.contactGrowTo = Math.max(this.contactGrowTo, target);
  }

  /** @internal A body's pushes: this step's impulses, or its standing forces. */
  pushesOf(body: Body, standing: boolean): Pushes {
    assertOwner(this, body);
    if (!body.enabled) throw new BodyDisabledError();
    const map = standing ? this.forces : this.impulses;
    let p = map.get(body);
    if (!p) map.set(body, (p = noPush()));
    return p;
  }

  /** @internal Body.moveTo on a fixed body. */
  move(body: Body, position: Vec3, rotation?: Quat): void {
    assertOwner(this, body);
    if (this.drivers.has(body)) throw new Error('Body.moveTo: this body is driven by a target (Target.drive): release it first');
    body.target = { position, rotation };
    this.moves.add(body);
  }

  /** @internal Body.setCollisionGroups. */
  refilter(body: Body): void {
    assertOwner(this, body);
    if (body.alive) this.refilters.add(body.index);
  }

  /** @internal Body.setGravityScale and Body.setDamping. */
  reaux(body: Body): void {
    assertOwner(this, body);
    if (body.alive) this.reauxes.add(body.index);
  }

  /** @internal Body.clearForces. */
  clearForces(body: Body): void {
    assertOwner(this, body);
    this.forces.delete(body);
  }

  /** This step's impulses and a step's worth of the forces, onto the bodies' velocities. */
  private push(): void {
    if (!this.impulses.size && !this.forces.size) return;
    const all = new Map<number, Pushes>();
    for (const [body, p] of this.impulses) if (body.enabled) all.set(body.index, p);
    const dt = this.dt;
    for (const [body, f] of this.forces) {
      if (!body.enabled) continue;
      const p = all.get(body.index) ?? noPush();
      for (let a = 0; a < 3; a++) {
        p.lin[a] += f.lin[a] * dt;
        p.offLin[a] += f.offLin[a] * dt;
        p.moment[a] += f.moment[a] * dt;
      }
      all.set(body.index, p);
    }
    this.pusher.apply(all);
    // A pushed body wakes at this step's start (the pushes read a sleeping body's kept mass)
    if (this.solver.sleeping) this.solver.wake([...all.keys()]);
    for (const body of this.impulses.keys()) if (body.enabled) this.impulses.delete(body);
  }

  /** Submit topology, absolute and lifecycle commands, without consuming simulation time. */
  flushCommands(): void { this.assertLive('flushCommands'); this.flush(); }

  private flush(): void {
    for (const j of [...this.worldJoints, ...this.pendingWorldJoints]) if (j.policy === 'inertial-hard') this.validateWorldAnchor(j.body, j.anchorWorld, j.anchorBody);
    const full = [...this.appends, ...this.rewrites.values()].filter((b): b is Body => b !== null);
    if (this.appends.length) {
      const count = this.solver.bodyCount;
      const first = this.solver.addBodies(this.appends.map((b, k) => b ? this.rigid(b) : this.vacantRigid(count + k)));
      if (first !== count) throw new Error('three-avbd: body slots out of step with the solver');
      this.appends = [];
    }
    if (this.rewrites.size) {
      const list = [...this.rewrites].sort((x, y) => x[0] - y[0]);
      this.solver.rewriteBodies(
        list.map(([index]) => index),
        list.map(([index, b]) => b ? this.rigid(b) : this.vacantRigid(index)),
      );
      this.rewrites.clear();
    }
    for (const body of full) this.reauxes.add(body.index);
    // Full writes intentionally reset solver metadata; restore this life's desired flags below.
    for (const body of full) if (body.alive && (!body.enabledState || this.coldBodies.has(body))) this.lifecycleDirty.add(body);
    const resetting = [...this.resets].filter(body => body.alive);
    if (resetting.length) {
      this.resetter ??= new BodyReset(this.device, this.solver.bodyBuffer, this.maxBodies);
      this.resetter.apply(resetting.map(body => body.index));
    }
    this.resets.clear();
    for (const [body, patch] of this.patches) {
      if (body.alive) this.solver.patchBody(body.index, patch.fields, this.rigid(body), patch.fixed);
    }
    this.patches.clear();
    for (const body of this.lifecycleDirty) if (body.alive) {
      this.solver.setLifecycle(body.index, (body.enabledState ? 0 : BODY_DISABLED) | (this.coldBodies.has(body) ? BODY_COLD : 0));
    }
    this.lifecycleDirty.clear();
    if (this.vacancies.size) {
      // Vacant reserved slots: unused capacity, never a live body (no ID, filters or integration)
      const list = [...this.vacancies].filter(index => !this.slots[index]).sort((x, y) => x - y);
      for (const index of list) this.solver.setLifecycle(index, BODY_DISABLED);
      this.solver.setFilters(list, list.map(() => 0), list.map(() => 0));
      this.vacancies.clear();
    }
    if (this.rewatches.size) {
      const list = [...this.rewatches];
      for (const index of list) {
        const b = this.slots[index];
        if (b?.reportContacts) this.reporting.add(b);
        else if (b) this.reporting.delete(b);
        if (b && b.contactForceThreshold !== null && !b.sensor) this.forceReporting.add(b);
        else if (b) this.forceReporting.delete(b);
      }
      const creating = !this.contactWatch && (this.reporting.size > 0 || this.forceReporting.size > 0);
      if (creating) this.contactWatch = new ContactWatch(this.device, this.solver.bodyBuffer, this.watchSlots, this.contactOptions.pairs, this.contactOptions.events, this.solver.sleepStateBinding, this.solver.rigidMarginFraction);
      if (this.contactWatch) this.writeContactTargets(this.contactWatch, creating ? undefined : list);
      this.rewatches.clear();
    }
    if (this.refilters.size) {
      const list = [...this.refilters].map(index => this.slots[index]).filter((b): b is Body => !!b?.alive).sort((x, y) => x.index - y.index);
      this.solver.setFilters(
        list.map((b) => b.index),
        list.map((b) => b.group),
        list.map((b) => b.collidesWith),
      );
      this.refilters.clear();
    }
    if (this.reauxes.size) {
      // A slot's occupant's scale and damping, or the defaults for a vacant or parked slot (no previous value leaks)
      const list = [...this.reauxes].sort((x, y) => x - y);
      const occupant = (index: number) => { const b = this.slots[index]; return b?.alive ? b : null; };
      this.solver.setBodyAux(
        list,
        list.map(index => occupant(index)?.gravityScale ?? 1),
        list.map(index => occupant(index)?.damping.linear ?? 0),
        list.map(index => occupant(index)?.damping.angular ?? 0),
      );
      if (this.solver.nativeSensorsActive) this.solver.setNativeSensorFlags(list, list.map(index => occupant(index)?.sensor ?? false));
      this.reauxes.clear();
    }
    if (this.pendingJoints.length) {
      // Off the queue first, so that if the solver throws (addJoint checks what the solver would
      // refuse, so this is the solver's own failure) nothing is left queued to throw at every flush
      const pending = this.pendingJoints;
      this.pendingJoints = [];
      try {
        // One upload for the joints, one for the springs: each joint carries its own thresholds
        const springs = pending.filter((j) => j.type === 'spring');
        const hinges = pending.filter((j) => j.type === 'hinge');
        const limited = pending.filter((j) => j.swingTwist);
        const sliders = pending.filter((j) => j.type === 'slider');
        const joints = pending.filter((j) => j.type !== 'spring' && j.type !== 'hinge' && j.type !== 'slider' && !j.swingTwist);
        const placed = (list: Joint[], slots: number[]) =>
          list.forEach((j, k) => {
            j.slot = slots[k];
            j.placed = ++this.placements;
            this.joints.add(j);
          });
        if (joints.length) {
          placed(
            joints,
            this.solver.appendJoints(
              joints.map((j) => ({
                a: j.a.index,
                b: j.b.index,
                rA: j.anchorA,
                rB: j.anchorB,
                angular: j.type === 'ball' ? 0 : undefined,
                ...breakSpec(j),
                rest: j.restRotation ?? undefined,
                yield: j.yieldForce < Infinity ? j.yieldForce : undefined,
                ...(j.yieldTorque < Infinity ? { yieldTorque: j.yieldTorque } : {}),
                breakBend: j.breakBend < Infinity ? j.breakBend : undefined,
                ...(j.initialPenalty > 0 ? { initialPenalty: j.initialPenalty } : {}),
              })),
            ),
          );
        }
        if (hinges.length) {
          placed(
            hinges,
            this.solver.appendHinges(
              hinges.map((j) => ({
                a: j.a.index,
                b: j.b.index,
                rA: j.anchorA,
                rB: j.anchorB,
                axis: j.axisA!,
                rest: j.restRotation!,
                ...torqueSpec(j),
                linear: j.breakOnPull,
                lower: j.limits![0],
                upper: j.limits![1],
                motor: j.motor ? motorSpec(j.motor) : undefined,
              })),
            ),
          );
        }
        if (sliders.length) {
          placed(
            sliders,
            this.solver.appendSliders(
              sliders.map((j) => ({
                a: j.a.index,
                b: j.b.index,
                rA: j.anchorA,
                rB: j.anchorB,
                axis: j.axisA!,
                rest: j.restRotation!,
                ...torqueSpec(j),
                linear: j.breakOnPull,
                lower: j.limits![0],
                upper: j.limits![1],
                motor: j.sliderMotor ? sliderDrive(j.sliderMotor) : undefined,
              })),
            ),
          );
        }
        if (limited.length) {
          placed(
            limited,
            this.solver.appendSwingTwists(
              limited.map((j) => ({
                a: j.a.index,
                b: j.b.index,
                rA: j.anchorA,
                rB: j.anchorB,
                frame: j.frame!,
                rest: j.restRotation!,
                ...torqueSpec(j),
                linear: j.breakOnPull,
                swing: j.swingTwist!.swing ?? undefined,
                lower: j.swingTwist!.twist?.[0],
                upper: j.swingTwist!.twist?.[1],
              })),
            ),
          );
        }
        if (springs.length) placed(springs, this.solver.appendSprings(springs.map((j) => ({ a: j.a.index, b: j.b.index, rA: j.anchorA, rB: j.anchorB, stiffness: j.stiffness, rest: j.rest }))));
      } finally {
        // What did not get placed lets go (its handle says so), as the joints that did stay placed
        for (const j of pending) if (j.slot < 0) j.remove();
      }
    }
    if (this.pendingWorldJoints.length) {
      const pending = this.pendingWorldJoints;
      this.pendingWorldJoints = [];
      try {
        for (const joint of pending) {
          joint.slot = this.solver.appendWorldJoint(joint.body.index, joint.anchorWorld, joint.anchorBody, joint.policy);
          this.worldJoints.add(joint);
        }
      } finally {
        for (const joint of pending) if (joint.slot < 0) this.removeWorldJoint(joint);
      }
    }
    for (const [joint, point] of this.worldRetargets) {
      if (this.worldJoints.has(joint)) this.solver.setWorldAnchor(joint.slot, point);
    }
    this.worldRetargets.clear();
    if (this.maxParticles > 0) this.flushParticles();
    for (const body of this.pendingDrives) {
      // (Linked once fixed: a target drives a fixed body)
      const target = this.drivers.get(body)!;
      if (!body.alive || !body.fixed) continue;
      this.solver.linkTarget(target.index, { body: body.index }, target.drives.get(body));
      this.pendingDrives.delete(body);
    }
    if (this.wakes.size || this.resleeps.size) this.flushSleep();
  }

  /**
   * Fixed bodies moved with moveTo: a velocity that takes each from where it is to its target
   * over this update's steps (the solver moves a fixed body by its velocity, so what it touches
   * sees it slide); stopped again once there.
   */
  private slide(): void {
    for (const b of this.moves) {
      if (b.enabled && b.target) { this.sliding.set(b, this.stepsThisUpdate); this.moves.delete(b); }
    }
    if (!this.sliding.size) return;
    this.mover ??= new BodyMover(this.device, this.solver.bodyBuffer, this.maxBodies);
    const sliding = [...this.sliding].filter(([body]) => body.enabled);
    this.mover.apply(sliding.map(([body, left]) => ({ index: body.index, ...body.target!, left, dt: this.dt })));
    // (The sleep passes find a fixed body moving by its velocity; this marks the step as changing something)
    if (this.solver.sleeping && sliding.length) this.solver.wake(sliding.map(([body]) => body.index));
  }

  /** Cleanup is queued after the arrival step, never before its contact response. */
  private arrive(): void {
    for (const [body, left] of this.sliding) {
      if (!body.enabled) continue;
      if (left > 1) { this.sliding.set(body, left - 1); continue; }
      const target = body.target!;
      const patch = { position: target.position, ...(target.rotation ? { rotation: target.rotation } : {}), velocity: [0, 0, 0], angularVelocity: [0, 0, 0] };
      const fields = new Set<BodyField>(['position', 'velocity', 'angularVelocity']);
      if (target.rotation) fields.add('rotation');
      // patchBody reads only the selected record fields; don't derive omitted pose from CPU state.
      body.state = { ...body.state, ...patch } as Required<BodyState>;
      // With `interpolate` the arrival is the end of the slide the step performed, not a teleport: the step-start
      // pose this step's warm start wrote stays, so BodyMesh blends it across the step as it does what rides on it
      // (STE-3757, 2026-12-05). A strand parent needs that same history for interpolation inside its kernel.
      let preserveStart = this.interpolate;
      if (this.strandGroups) for (const group of this.strandGroups) if (group.parent === body) preserveStart = true;
      this.solver.patchBody(body.index, fields, this.rigid(body), { freshContacts: false, writeStart: !preserveStart });
      body.written = ++this.writes;
      for (const field of fields) body.revisions[field] = body.written;
      body.target = null;
      this.sliding.delete(body);
    }
  }

  /** A body as the solver takes it (built in a scratch reference solver, then let go). */
  private rigid(body: Body, fixed = body.fixed): Rigid {
    const parked = !body.alive;
    const density = fixed || parked ? 0 : body.density;
    const { position, rotation, velocity, angularVelocity } = body.state;
    const r =
      parked ? new Rigid(this.scratch, [0.1, 0.1, 0.1], 0, 0, position)
      : body.shape === 'sphere' ? sphere(this.scratch, body.size[0] / 2, density, body.friction, position, velocity)
      : body.shape === 'capsule' ? new Capsule(this.scratch, body.size[0] / 2, Math.max(body.size[1] / 2 - body.size[0] / 2, 0), density, body.friction, position, rotation, velocity)
      : body.mesh ? geometryBody(new Rigid(this.scratch, body.size, 0, body.friction, position, velocity), body.mesh.offset)
      : body.heightfield ? geometryBody(new Rigid(this.scratch, body.size, 0, body.friction, position, velocity), body.heightfield.offset)
      : body.compound ? new Compound(this.scratch, body.compound.shape, density === 0 ? 0 : body.compound.mass, body.compound.moments, body.friction, position, rotation, velocity)
      : body.solverHull ? hull(this.scratch, body.solverHull, density, body.friction, position, rotation, velocity)
      : new Rigid(this.scratch, body.size, density, body.friction, position, velocity);
    if (!parked) r.restitution = body.restitution;
    if (!parked && !fixed && body.massProperties) {
      r.mass = body.massProperties.mass; r.moment.set(body.massProperties.moments);
    }
    r.positionAng.set(normalised(rotation));
    if (!parked) r.velocityAng.set(angularVelocity);
    // Drawing between steps (STE-3757, 2026-12-05): a record written between steps starts at its own pose, so
    // BodyMesh does not draw it sliding from the origin. Only drawing reads the step-start pose before the warm start
    // writes it (every solver read of initialPos follows that), so the physics is the same either way
    if (this.interpolate) {
      r.initialLin.set(r.positionLin);
      r.initialAng.set(r.positionAng);
    }
    this.scratch.bodies.length = 0;
    return r;
  }

  /** A vacant reserved slot's record: parked as removed bodies are (the slot's own spot), fixed. */
  private vacantRigid(index: number): Rigid {
    const r = new Rigid(this.scratch, [0.1, 0.1, 0.1], 0, 0, [PARK + 2 * index, PARK, PARK]);
    this.scratch.bodies.length = 0;
    return r;
  }

  // --- Queries ---------------------------------------------------------------------------------

  /**
   * The first body along a ray, where the GPU has the bodies now (after the steps taken so far):
   * null if it hits nothing. Async, like a readback: it resolves a frame or two later.
   */
  async raycast(origin: Vec3, direction: Vec3, options: RaycastOptions = {}): Promise<RayHit | null> {
    return (await this.raycasts([{ origin, direction, maxDistance: options.maxDistance }], options))[0];
  }

  /** Many rays at once: up to 65,535 for standard shapes, 256 in SDF mode. */
  async raycasts(rays: Ray[], options: { ignore?: Body[]; collidesWith?: number } = {}): Promise<(RayHit | null)[]> {
    this.assertLive('raycasts');
    for (const body of options.ignore ?? []) assertOwner(this, body);
    this.assertSdfReady();
    this.flush();
    // A slot can be removed/reused while the query readback is pending.
    const queriedBodies=this.slots.slice(0,this.solver.bodyCount);
    const ignored = (options.ignore ?? []).filter(b => b.alive && queriedBodies[b.index] === b).map(b => b.index);
    // A World that has had a capsule casts with the capsule variant (made once); others with the module they always used
    let caster: Raycaster | null = null;
    if (!this.sdfBridge) {
      const capsules = this.solver.hasCapsules;
      const heightfields = this.solver.hasHeightfields;
      const compounds = this.solver.hasCompounds;
      caster = this.solver.hasGeometry ? (this.geometryRaycasters[+capsules + 2 * +heightfields + 4 * +compounds] ??= new Raycaster(this.device, makeRaycastWGSL(capsules, true, heightfields, compounds)))
        : capsules ? (this.capsuleRaycaster ??= new Raycaster(this.device, makeRaycastWGSL(true))) : (this.raycaster ??= new Raycaster(this.device));
    }
    const raw = await (this.sdfBridge ? this.sdfBridge.raycasts(rays, ignored, options.collidesWith ?? 0xffffffff) : caster!.cast(
      this.solver.bodyBuffer,
      this.solver.hullStorage,
      this.solver.filterStorage,
      this.solver.bodyCount,
      rays,
      ignored,
      options.collidesWith ?? 0xffffffff,
    ));
    return raw.map((h) => (h ? { body: queriedBodies[h.index] ?? null, distance: h.distance, point: h.point, normal: h.normal } : null));
  }

  /**
   * Read the bodies' poses back once (`read`) and return a CPU copy that answers ray, overlap,
   * sweep and closest-point queries synchronously, as of the read's `step`, until disposed. The
   * GPU cannot answer synchronously, so the snapshot is never current: `snapshot.age(world)` says
   * how many steps have run since, and `maxAge` makes it throw rather than answer when too old.
   * Boxes, spheres, hulls, capsules, static meshes, heightfields and compounds (fixed, kinematic or dynamic, enabled);
   * a compound answers through its parts (each a box, sphere or capsule), once, with `subshape` the part. Particles are not in it.
   * Bodies removed later keep the handles it captured. See docs/API.md "Queries".
   */
  async querySnapshot(options: QuerySnapshotOptions = {}): Promise<QuerySnapshot> {
    this.assertLive('querySnapshot');
    checkSnapshotOptions(options);
    if (this.sdfBridge) throw new Error('querySnapshot: SDF collisions are not covered by query snapshots');
    const subset = options.bodies?.slice();
    for (const body of subset ?? []) assertOwner(this, body);
    const { step } = await this.read(subset as Body[] | undefined);
    this.assertLive('querySnapshot');
    const wanted = subset ? new Set<Body>(subset) : null;
    const handles: Body[] = [];
    const pose: number[] = [];
    for (let index = 0; index < this.solver.bodyCount; index++) {
      const body = this.slots[index];
      // Only bodies this read covered: one added or written since is not in its data
      if (!body || !body.alive || !body.enabled || (wanted && !wanted.has(body)) || this.readAt[index] < body.written) continue;
      const o = index * BODY_FLOATS;
      handles.push(body);
      pose.push(this.snapshot[o + B_POS], this.snapshot[o + B_POS + 1], this.snapshot[o + B_POS + 2], this.snapshot[o + B_ROT], this.snapshot[o + B_ROT + 1], this.snapshot[o + B_ROT + 2], this.snapshot[o + B_ROT + 3]);
    }
    return QuerySnapshot.create({ source: this, step, handles, pose, hullsCollide: this.solver.hulls, options });
  }

  // --- Reading back ------------------------------------------------------------------------------

  /**
   * Read the bodies' poses and velocities back from the GPU (and see which joints broke): after
   * it resolves, Body.position and the rest reflect its submitted `{ step }` boundary, overlaid
   * by newer field assignments. `{ step }` is the last step submitted before the call; steps the
   * overflow guard held (contactStorage.heldSteps) are counted in it but moved nothing. `bodies`: only these (a body's record
   * is 160 bytes; all of them, at 100k bodies, 16 MB), the rest keeping their last readback. One
   * read at a time: a call while one is running gets that read when it holds every body asked for
   * (as written by then, with no intervening step), else waits and reads them itself. The joints are read too,
   * when any can break or yield: then Joint.force and Joint.bend are fresh (else, readJoints).
   * A call during save or restore waits, then reads the resulting state. Rejects once the
   * world is destroyed, also for a read in flight when it is.
   */
  read(bodies?: Body[]): Promise<ReadResult> {
    const outcome = this.beginRead(bodies);
    // Callers sharing the read in flight share one promise (as they always have)
    if (outcome === this.reading && this.readingResult) return this.readingResult;
    const result = outcome.then((landed) => {
      if (landed.listenerError) throw landed.listenerError.error;
      return { step: landed.step };
    });
    if (outcome === this.reading) this.readingResult = result;
    return result;
  }

  /**
   * The readback behind read and readbackEvery. GPU and destroy failures reject; a listener that
   * throws doesn't: every listener still gets every event, the bookkeeping finishes, and the first
   * listener error is returned (later ones in the same batch go to console.error).
   */
  private beginRead(bodies?: Body[]): Promise<ReadOutcome> {
    for (const body of bodies ?? []) assertOwner(this, body);
    bodies = bodies?.slice();
    if (this.destroyed) return Promise.reject(new Error('World destroyed: read after destroy()'));
    if (this.gpuError) return Promise.reject(this.gpuError);
    if (this.snapshotting) return this.snapshotting.then(() => this.beginRead(bodies));
    if (this.reading) {
      if (this.readCovers(bodies)) return this.reading;
      // The read in flight does not hold these bodies (or holds them as they were before a write)
      return this.reading.catch(() => undefined).then(() => this.beginRead(bodies));
    }
    this.flush();
    const writes = this.writes;
    this.readingSlots = bodies ? new Set(bodies.map((b) => b.index)) : null;
    this.readingWrites = writes;
    const step = this.readingStep = this.steps;
    // Joints whose state changes by itself (they break, they bend), or that were asked for
    const watched = this.jointsWanted || [...this.joints].some((j) => j.breakable || j.yieldForce < Infinity || j.yieldTorque < Infinity || j.type === 'hinge' || j.type === 'slider' || j.swingTwist);
    this.jointsWanted = false;
    // The joints this readback holds the records of: those placed by now
    const placed = this.placements;
    const watch = this.contactWatch;
    const retired = this.retiredWatch;
    const identities = watch || retired ? this.retiredBodies.snapshot(this.bodies) : null;
    this.reading = (async () => {
      const [, , joints, before, now] = await Promise.all([
        this.readBodies(bodies, writes),
        bodies || this.particleTop === 0 ? undefined : this.readParticleRegion(writes),
        watched ? this.solver.readJoints() : Promise.resolve(null),
        // A replaced watch's last events come before the new one's
        retired?.read() ?? Promise.resolve(null),
        watch?.read() ?? Promise.resolve(null),
      ]);
      if (retired && this.retiredWatch === retired) {
        retired.destroy();
        this.retiredWatch = null;
      }
      // Destroyed meanwhile: nothing more is applied (the joints' buffers are gone)
      if (this.destroyed) throw new Error('World destroyed: read in flight at destroy()');
      // Listeners as subscribed when the callbacks begin; a callback (un)subscribing changes the next batch
      const breakListeners = [...this.breakListeners], contactListeners = [...this.contactListeners], forceListeners = [...this.forceListeners];
      let listenerError: { error: unknown } | undefined;
      const call = <T>(listener: (value: T) => void, value: T) => {
        try {
          listener(value);
        } catch (error) {
          if (listenerError) console.error('three-avbd: another onContact/onContactForce/onBreak listener threw in the same readback:', error);
          else listenerError = { error };
        }
      };
      const contacts = before && now ? { events: [...before.events, ...now.events], dropped: before.dropped + now.dropped, full: before.full || now.full } : (now ?? before);
      if (contacts?.full) {
        this.contactOverflows++;
        if (now?.full && watch) this.planContactGrowth(watch);
      }
      if (joints) {
        // A broken joint's penalties are zeroed (wgsl-solve.ts dualJoint): let it go properly
        const broken: Joint[] = [];
        const state: JointState = { linear: 0, angular: 0, broken: false, rest: [0, 0, 0, 1], bend: 0 };
        const hinge: HingeState = { angle: 0, angularVelocity: 0, atLimit: false, motorTorque: 0 };
        const limits: SwingTwistState = { swing: 0, twist: 0, atLimit: false };
        const slide: SliderState = { position: 0, velocity: 0, atLimit: false, motorForce: 0 };
        // Of the joints still in the world: one removed meanwhile is gone, and one placed after the
        // readback began may hold the slot of a joint that was removed: not its record to judge by
        for (const j of this.joints) {
          if (j.type === 'spring' || j.placed > placed) continue;
          decodeJoint(joints, j.slot, state);
          j.update(state);
          if (j.type === 'hinge') j.updateHinge(decodeHinge(joints, j.slot, hinge));
          else if (j.type === 'slider') j.updateSlider(decodeSlider(joints, j.slot, slide, this.units?.length));
          else if (j.swingTwist) j.updateSwingTwist(decodeSwingTwist(joints, j.slot, limits));
          if (state.broken && j.breakable) broken.push(j);
        }
        if (broken.length) {
          for (const j of broken) {
            this.joints.delete(j);
            j.markBroken();
            this.brokenPlaced.push(j.placed);
          }
          this.solver.releaseJoints(broken.map((j) => j.slot));
          for (const j of broken) for (const listener of breakListeners) call(listener, j);
        }
      }
      if (contacts) {
        this.droppedEvents += contacts.dropped;
        const events: (ContactEvent | ContactForceEvent)[] = [];
        // Older snapshots may already contain duplicate edges for a multi-manifold pair.
        const edges = this.solver.hasGeometry ? new Set<string>() : null;
        for (const e of orderedEvents(contacts.events)) {
          if (edges && e.kind !== FORCE) {
            const key = `${e.kind} ${e.a} ${e.b} ${e.step}`;
            if (edges.has(key)) continue;
            edges.add(key);
          }
          if (e.kind === END && this.impacts.holdsEnd(e.a, e.b)) continue;
          const a = identities?.get(e.a), b = identities?.get(e.b);
          if (!a || !b) { this.droppedEvents++; continue; }
          if (e.kind === FORCE) {
            events.push({ type: 'force', a, b, point: e.point, forceOnA: e.normal, force: e.force!, impulse: e.impulse, step: e.step });
            continue;
          }
          if (e.kind === BEGIN && this.impacts.holdsBegin(e.a, e.b, e.impulse, ImpactFilter.threshold(a, b))) continue;
          events.push({ type: e.kind === BEGIN ? 'begin' : 'end', a, b, point: e.point, normal: e.normal, impulse: e.impulse, step: e.step });
        }
        // Identities (and listeners, above) were captured before callbacks can mutate the world.
        for (const event of events) {
          if (event.type === 'force') for (const listener of forceListeners) call(listener, event);
          else for (const listener of contactListeners) call(listener, event);
        }
      }
      this.retiredBodies.drain(step);
      return listenerError ? { step, listenerError } : { step };
    })().finally(() => {
      this.reading = null;
      this.readingResult = null;
      this.readingSlots = null;
    });
    return this.reading;
  }

  /** The read in flight holds `bodies` (all of them: undefined), each as of after its last write. */
  private readCovers(bodies: Body[] | undefined): boolean {
    if (!sameReadStep(this.steps, this.readingStep)) return false;
    if (!bodies) return this.readingSlots === null && this.readingWrites === this.writes;
    return bodies.every((b) => !b.alive || (b.written <= this.readingWrites && (this.readingSlots === null || this.readingSlots.has(b.index))));
  }

  /**
   * Read the joints back from the GPU, so Joint.force and Joint.bend are as of now (and any that
   * broke are seen, as in `read`): the bodies aren't read. `read` does this itself when any joint
   * can break or yield; this is for watching how hard the others work.
   */
  async readJoints(): Promise<void> {
    this.assertLive('readJoints');
    // A read already running may not include the joints: let it finish, then read with them
    while (this.reading) await this.reading;
    this.jointsWanted = true;
    await this.read([]);
  }

  /** Which bodies the automatic readback (readbackEvery) reads: these only, or (null) all. */
  track(bodies: Body[] | null): void {
    for (const body of bodies ?? []) assertOwner(this, body);
    this.tracked = bodies?.slice() ?? null;
  }

  /** Bodies' records into the snapshot: all of them, or runs of these copied out one by one. */
  private async readBodies(bodies: Body[] | undefined, writes: number): Promise<void> {
    if (!bodies) {
      const data = await this.solver.readBodies();
      if (this.destroyed) return;
      this.snapshot.set(data);
      this.readAt.fill(writes, 0, data.length / BODY_FLOATS);
      return;
    }
    const indices = [...new Set(bodies.filter((b) => b.alive && b.index < this.solver.bodyCount).map((b) => b.index))].sort((x, y) => x - y);
    if (!indices.length) return;
    const bytes = BODY_FLOATS * 4;
    const staging = this.device.createBuffer({ size: indices.length * bytes, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    const encoder = this.device.createCommandEncoder({ label: 'read bodies' });
    for (let k = 0; k < indices.length; ) {
      let e = k + 1;
      while (e < indices.length && indices[e] === indices[e - 1] + 1) e++;
      encoder.copyBufferToBuffer(this.solver.bodyBuffer, indices[k] * bytes, staging, k * bytes, (e - k) * bytes);
      k = e;
    }
    this.device.queue.submit([encoder.finish()]);
    let data: Float32Array;
    try {
      await staging.mapAsync(GPUMapMode.READ);
      data = new Float32Array(staging.getMappedRange().slice(0));
    } finally {
      staging.destroy();
    }
    if (this.destroyed) return;
    indices.forEach((index, k) => {
      this.snapshot.set(data.subarray(k * BODY_FLOATS, (k + 1) * BODY_FLOATS), index * BODY_FLOATS);
      this.readAt[index] = writes;
    });
  }

  /** @internal A body's state: from the last readback, unless it was written since. */
  stateOf(body: Body, offset: number, n: number): number[] {
    assertOwner(this, body);
    const field: BodyField = offset === B_POS ? 'position' : offset === B_ROT ? 'rotation' : offset === B_VEL ? 'velocity' : 'angularVelocity';
    if (body.frozen) return [...body.frozen[field]];
    const o = body.index * BODY_FLOATS + offset;
    const observed = offset === B_POS && this.solver.positionPrecision === 'compensated' ? fullPosition(this.snapshot, body.index * BODY_FLOATS) : this.snapshot.subarray(o, o + n);
    return observedField(body.state[field], body.revisions[field], observed, this.readAt[body.index]);
  }

  /**
   * Free the GPU buffers (the world can't be used after: stepping, reading, queries and adding or
   * removing bodies and joints throw, and a read in flight rejects). Calling it again does nothing.
   */
  destroy(): void {
    if (this.destroyed) return;
    this.destroyed=true;
    if (this.strandGroups) for (const group of this.strandGroups) group.handle.remove();
    this.pendingWorldJoints = [];
    this.worldJoints.clear();
    this.worldRetargets.clear();
    this.pendingDistances = [];
    this.pendingBends = [];
    this.pendingAeros = [];
    this.pendingTets = [];
    this.pendingRods = [];
    this.exclusions = [];
    this.pendingAttachments = [];
    this.particleWrites.clear();
    this.targetWrites.clear();
    this.targetPlacements.clear();
    this.targetGroups.length = 0;
    this.pendingDrives.clear();
    for (const reservation of [...this.reservations]) this.releaseReservation(reservation);
    this.hullPins.clear();
    this.pusher.destroy();
    this.mover?.destroy();
    this.resetter?.destroy();
    this.contactWatch?.destroy();
    this.retiredWatch?.destroy();
    this.retiredWatch = null;
    this.solver.destroy();
    for (const release of this.storageReleases) release();
  }
}

/**
 * The pairs of particles (indices in the set) that share a tet of `tets` (four a tet), each once, with the slot of a
 * tet holding both, to keep apart while it acts (TetOptions.collide): all but each tet's first two, x0–x1, which the
 * solver keeps apart already (a record's two info endpoints).
 */
export function tetExclusions(tets: ArrayLike<number>, slots: readonly number[]): { a: number; b: number; slot: number }[] {
  const key = (a: number, b: number) => Math.min(a, b) * 2 ** 26 + Math.max(a, b);
  const seen = new Set<number>();
  for (let t = 0; t < tets.length; t += 4) seen.add(key(tets[t], tets[t + 1]));
  const out: { a: number; b: number; slot: number }[] = [];
  for (let t = 0; t < tets.length; t += 4) {
    for (let i = 0; i < 4; i++) {
      for (let j = i + 1; j < 4; j++) {
        const k = key(tets[t + i], tets[t + j]);
        if (seen.has(k)) continue;
        seen.add(k);
        out.push({ a: tets[t + i], b: tets[t + j], slot: slots[t / 4] });
      }
    }
  }
  return out;
}
