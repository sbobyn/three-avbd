// The 3D solver's collision stage (docs/SOLVER_SPLIT.md §5, PR 6): the frame reset, the built-in
// broadphase (grid, pair finding, large-body pairs), the manifold reuse or the narrowphase with
// its warm start, the contact dispatch arguments and the native sensors' contact preparation, or
// an installed collision backend in their place. It owns the broadphase, contacts, args, refs and
// sensor layouts, their pipelines, the bind groups and the encoding; the buffers and the grid scan
// are the solver storage's, read at each bind and encode (contacts and manifolds are replaced as
// they grow, the groups remade from `bind`).
//
// The args module (`argsPrev`, `argsPairs`, `argsContacts`, and `argsColors` for the topology
// stage) lives here, since collision dispatches three of its four kernels.

import { IA_CONTACTS, IA_PAIRS, IA_PREV, WORKGROUP_SIZE } from '../../core/gpu-layout.ts';
import { makePipelines, type InitialPipelines } from '../../core/initial-pipelines.ts';
import type { PrefixScan } from '../../core/scan.ts';
import { selfCollisionBroadphaseWGSL } from './wgsl-self-collision.ts';
import { ccdBroadphaseWGSL, ccdCapsuleTouchingFirstWGSL, ccdContactsWGSL, ccdEmitStagedWGSL, ccdGeometryWGSL } from './wgsl-ccd.ts';
import { ccdDynamicBroadphaseWGSL, ccdDynamicContactsWGSL, relativeReachWGSL } from './wgsl-ccd-dynamic.ts';
import { rotationArgsWGSL, TURN_LANES } from './wgsl-ccd-children.ts';
import { rotationBroadphaseWGSL, rotationCompoundWGSL, rotationContactsWGSL, rotationEmitWGSL } from './wgsl-ccd-rotation.ts';
import { convexCompoundWGSL, convexContactsWGSL, convexEmitWGSL } from './wgsl-ccd-convex.ts';
import { broadphaseWGSL, contactsHullWGSL, contactsWGSL, makeBoxWitnessContactsWGSL, makeBroadphaseWGSL, makeCapsuleContactsWGSL, makeParticleContactsWGSL, makeRollingContactsWGSL, nativeSensorContactsHullWGSL, nativeSensorContactsWGSL, refsWGSL, sensorProofContactsWGSL } from './wgsl-collision.ts';
import { gravityRefsWGSL } from './wgsl-gravity-warm-start.ts';
import { sensorPreparationWGSL } from './sensor-preparation.ts';
import { GEOMETRY_SLOTS, geometryArgsWGSL, makeEmitStagedWGSL, makeGeometryContactsWGSL } from './wgsl-geometry.ts';
import { compoundHullVertexContactsWGSL, hullVertexContactsWGSL } from './wgsl-hull-vertices.ts';
import { releaseSlidingAnchorsEmitStagedWGSL, releaseSlidingAnchorsWGSL } from './wgsl-release-sliding-anchors.ts';
import { staticFrictionFloorWGSL } from './wgsl-static-friction.ts';
import { stickByForceContactsWGSL, stickByForceEmitStagedWGSL } from './wgsl-stick-by-force.ts';
import { solidHeightfieldsWGSL } from './wgsl-solid-heightfields.ts';
import { heightfieldColumnsWGSL } from './wgsl-heightfield-columns.ts';
import { rigidContactsWGSL } from './wgsl-rigid-margin.ts';
import { particleMarginWGSL } from './wgsl-particle-margin.ts';
import { particleCcdBroadphaseWGSL, particleCcdContactsWGSL, type ParticleCcdScope } from './wgsl-particle-ccd.ts';
import type { GpuCollisionBackend3D } from './solver.ts';
import { unitsWGSL, type WorldUnits } from './units.ts';
import { frictionCombineWGSL, type FrictionCombine } from './wgsl-friction-combine.ts';

const groups = (n: number): number => Math.ceil(n / WORKGROUP_SIZE);

/** What the stage takes from a solver's storage (SolverStorage3D has every field). */
export interface CollisionStorage {
  readonly paramsBuffer: GPUBuffer;
  readonly bodyBuffer: GPUBuffer;
  readonly auxBuffer: GPUBuffer;
  readonly filterBuffer: GPUBuffer;
  readonly refBuffer: GPUBuffer;
  readonly gridBuffer: GPUBuffer;
  readonly counterBuffer: GPUBuffer;
  readonly colorBuffer: GPUBuffer;
  readonly argsBuffer: GPUBuffer;
  readonly hullBuffer: GPUBuffer;
  readonly jointBuffer: GPUBuffer;
  readonly staticBuffer: GPUBuffer | null;
  readonly pairBuffer: GPUBuffer;
  readonly tableBuffer: GPUBuffer;
  readonly contactBuffers: [GPUBuffer, GPUBuffer];
  readonly manifoldBuffers: [GPUBuffer, GPUBuffer];
  readonly gridScan: PrefixScan;
  /** The geometry path's staging and dispatch arguments (made before useGeometry; ./wgsl-geometry.ts). */
  readonly stagingBuffer: GPUBuffer | null;
  readonly geometryArgsBuffer: GPUBuffer | null;
}

export interface CollisionStageOptions {
  /** An adaptive World starts empty. Keep only the last contacts module until its first built-in step. */
  initial?: InitialPipelines;
  /** The contacts layout binds the hull buffer as a ninth storage buffer. */
  hulls: boolean;
  /** The experimental sensor proof: its contacts module and its sensor preparation from the start. */
  sensorProof: boolean;
  /** A caller's contacts module: no manifold reuse, and no hull narrowphase compiled over it. */
  contacts?: string;
  /** Refresh contact geometry on boxes that came to rest within the usual reuse tolerance. */
  gravityWarmStart?: boolean;
  /**
   * The solver has a particle region (docs/DEFORMABLES_DESIGN.md §5): the broadphase and every
   * contacts module are their particle variants (makeBroadphaseWGSL, makeParticleContactsWGSL).
   * Not with `contacts`. Without, every module is what a rigid-only solver compiled before.
   */
  particles?: boolean;
  /** Every hull contacts module is its hull vertex contacts variant, and so is the geometry module with hull parts (GpuSolverOptions.hullVertexContacts, ./wgsl-hull-vertices.ts). */
  hullVertexContacts?: boolean;
  /** Every CCD geometry module with a capsule routine is its touching-first variant (GpuSolverOptions.ccdCapsuleTouchingFirst, ./wgsl-ccd.ts ccdCapsuleTouchingFirstWGSL). Nothing while CCD's variants are off. */
  ccdCapsuleTouchingFirst?: boolean;
  /** Every built-in contacts module and emitStaged is its released-sliding-anchors variant (GpuSolverOptions.releaseSlidingAnchors, ./wgsl-release-sliding-anchors.ts). Not with `contacts`. */
  releaseSlidingAnchors?: boolean;
  /** Floor held contacts' tangents at warm start. Includes releaseSlidingAnchors. */
  staticFrictionFloor?: boolean;
  /** Every built-in contacts module's copyContacts and emitStaged's compound reuse branch honour the stick bit (GpuSolverOptions.stickByForce, ./wgsl-stick-by-force.ts). Not with `contacts`. */
  stickByForce?: boolean;
  /** Every module this stage compiles combines friction by this rule (GpuSolverOptions.frictionCombine, ./wgsl-friction-combine.ts); 'geometric' (the default) leaves them as they are. Not with `contacts`. */
  frictionCombine?: FrictionCombine;
  /** The World's units (GpuSolverOptions.units, ./units.ts); null or absent: every module as written. */
  units?: WorldUnits | null;
  /** Every geometry module with heightfields is its solid heightfields variant (GpuSolverOptions.solidHeightfields, ./wgsl-solid-heightfields.ts); 'columns': and its heightfield columns variant (./wgsl-heightfield-columns.ts). */
  solidHeightfields?: boolean | 'columns';
  /** Every contacts module and emitStaged cap a particle pair's margin at this fraction of its radius (GpuSolverOptions.particleMarginFraction, ./wgsl-particle-margin.ts). With `particles` only. */
  particleMarginFraction?: number;
  rigidMarginFraction?: number;
  /** Bound the warm start by the contact dual cap (SolveStability). */
  contactPenaltyMass?: number;
  /** Every contacts module and emitStaged cap a particle–particle pair's margin at this fraction of the smaller radius (GpuSolverOptions.particlePairMarginFraction, ./wgsl-particle-margin.ts). With `particles` only. */
  particlePairMarginFraction?: number;
  /**
   * Speculative contacts for moving particle pairs (GpuSolverOptions.particleCcd, ./wgsl-particle-ccd.ts): the
   * broadphase and every contacts module are their speculative particle variants from the start, rewritten for it.
   * With `particles` only; the counter buffer must hold PCCD_COUNTER_WORDS. 'particles': pads for particle pairs only.
   */
  particleCcd?: boolean | 'particles';
  /**
   * CCD between two dynamic bodies (GpuSolverOptions.ccdDynamic, ./wgsl-ccd-dynamic.ts): once the CCD variants are
   * on (useCcd), the broadphase and every contacts module also pad a pair of dynamic bodies of a built-in shape.
   * Off or absent: the CCD variants are the text they were; no effect without CCD.
   */
  ccdDynamic?: boolean;
  ccdRotation?: boolean;
  /** The args kernels (makeArgsWGSL over the solver's prelude and items). */
  argsCode: string;
}

/** The host scalars one step's collision is encoded from (the solver rewrites one record per step). */
export interface CollisionInput {
  /** The contact parity this step writes. */
  parity: number;
  /** Block slots dispatched. */
  bodyCount: number;
  /** The installed collision backend, or null for the built-in broadphase and narrowphase. */
  backend: GpuCollisionBackend3D | null;
  /** Whether updateRefs runs (the built-in path only). */
  updateRefs: boolean;
  /** Whether the previous manifolds are kept and refreshed instead of detecting afresh. */
  reuseManifolds: boolean;
  /** Whether findFixedLarge runs after findPairs (a detecting built-in step only). */
  fixedLarge: boolean;
  /** Whether the contacts are prepared for sensors (the proof or the native variant). */
  prepareSensors: boolean;
}

/** The native-sensor narrowphase and sensor preparation; adopt them with useNativeSensorPipelines. */
export interface NativeSensorCollision {
  /** Also includes hashInsert and reuseManifolds when sensors precede the first built-in step. */
  pipes: Record<string, GPUComputePipeline>;
  layout: GPUBindGroupLayout;
  groups: GPUBindGroup[];
  /** The box-witness narrowphase of the native module, made only while the witness is on. */
  witnessNarrowphase: GPUComputePipeline | null;
}

/** Only the changes to the live shape mix. Shape additions commit their flags after the build succeeds. */
interface GeometryBuild {
  meshes?: boolean;
  heightfields?: boolean;
  boxes?: boolean;
  hulls?: boolean;
  compounds?: boolean;
  compoundHulls?: boolean;
  rolling?: boolean;
  passes?: 'contacts' | 'emit' | 'both';
  initial?: boolean;
}

export class CollisionStage3D {
  readonly layouts: Record<'broad' | 'contacts' | 'args' | 'refs', GPUBindGroupLayout>;
  /** Every collision and args kernel by entry point (the native-sensor ones replace theirs). */
  readonly pipes: Record<string, GPUComputePipeline> = {};
  /** The sensor preparation's layout: made at once for the proof, by the native activation otherwise. */
  sensorLayout: GPUBindGroupLayout | null = null;
  /** One sensor group per contact parity. */
  sensorGroups: GPUBindGroup[] = [];
  /**
   * Vertex–triangle self-contact (GpuSolver3D.setMeshContact, ./mesh-contact-stage.ts): its passes run after the
   * narrowphase of a detecting built-in step, given this step's contact parity. Null (the default): none.
   */
  mesh: { bind(): void; encode(pass: GPUComputePassEncoder, parity: number): void } | null = null;
  groups!: {
    broad: GPUBindGroup;
    contacts: [GPUBindGroup, GPUBindGroup];
    args: GPUBindGroup;
    refs: GPUBindGroup;
  };

  private readonly device: GPUDevice;
  private readonly storage: CollisionStorage;
  private readonly hulls: boolean;
  /** A caller's contacts module replaced the built-in one (no manifold reuse, no hull narrowphase). */
  readonly customContacts: boolean;
  /** Particles collide: the particle variants of the broadphase and contacts modules. */
  private readonly particles: boolean;
  /** CollisionStageOptions.hullVertexContacts. */
  private readonly hullVertices: boolean;
  /** CollisionStageOptions.ccdCapsuleTouchingFirst. */
  private readonly capsuleTouchingFirst: boolean;
  /** CollisionStageOptions.releaseSlidingAnchors. */
  private readonly releaseSliding: boolean;
  private readonly staticFrictionFloor: boolean;
  /** CollisionStageOptions.stickByForce. */
  private readonly stickByForce: boolean;
  /** CollisionStageOptions.frictionCombine. */
  private readonly frictionCombine: FrictionCombine;
  private readonly units: WorldUnits | null;
  /** CollisionStageOptions.solidHeightfields. */
  private readonly solidHeightfields: boolean | 'columns';
  /** CollisionStageOptions.particleMarginFraction. */
  private readonly particleMargin: number | undefined;
  private readonly rigidMargin: number | undefined;
  private readonly contactPenaltyMass: number | undefined;
  /** CollisionStageOptions.particlePairMarginFraction. */
  private readonly particlePairMargin: number | undefined;
  /** CollisionStageOptions.particleCcd (false: off). */
  readonly particleCcd: boolean | 'particles';
  /** The particleCcd rewrites' scope. */
  private readonly particleCcdScope: ParticleCcdScope;
  private readonly contactEntries: string[];
  /** Uncompiled entry points for the initial shape mix. Null once the first pipelines are installed. */
  private pendingContacts: GPUShaderModule | null = null;
  private hullShaders = false;
  private rollingCylinders = false;
  /** The staging shaders can also need treads without any native hull binding. */
  private rollingParts = false;
  /** The capsule narrowphase is compiled into every contacts module from now on (useCapsuleNarrowphase). */
  private capsuleShaders = false;
  /** The speculative particle variants are the broadphase and every contacts module from now on (useSpeculativeParticles). */
  private speculativeShaders = false;
  /** The broadphase and every contacts module are their CCD variants from now on (useCcd; STE-3343 WC-12). */
  private ccdShaders = false;
  /** CollisionStageOptions.ccdDynamic. */
  private readonly ccdDynamic: boolean;
  private readonly ccdRotation: boolean;
  /** The contacts module carries the sensor preparation's contact key (the proof, or native sensors). */
  private sensorContacts: boolean;
  /** The box witness is the active narrowphase (useBoxWitness). */
  private witness = false;
  /** The geometry layouts and routing are ready. Initial contact pipelines can still be pending. */
  private geometryShaders = false;
  /** The broadphase pairs self-colliding particles (useSelfCollision; sticky). */
  private selfCollisionShaders = false;
  /** geometryContacts is its heightfield variant (useGeometry(true); sticky). */
  private heightfieldShaders = false;
  /** Dynamic boxes (and sails) and native hulls collide with meshes: geometryContacts' WC-6 variants (useGeometryShapes). */
  private geometryBoxes = false;
  private geometryHulls = false;
  /** The solver has had a static mesh (useGeometryMeshes): only then, or with a heightfield (heightfieldShaders), do those variants compile. */
  private geometryMeshes = false;
  /** geometryContacts walks compound children and emitStaged matches their manifolds (useCompounds; sticky). */
  private compoundShaders = false;
  /** A compound has more children than staging slots. Its non-CCD kernel can test survivors in parallel. */
  private wideCompounds = false;
  /** Its compound variant collides hull parts as hulls (useCompoundParts; sticky). */
  private compoundHullShaders = false;
  /** A compound has had a capsule part (useCompoundParts; sticky): with hulls too, the compound variant collides the two. */
  private compoundCapsuleShaders = false;
  /** The geometry layouts (geometryContacts; the two args kernels), made by useGeometry. */
  private geometryLayouts: { geometry: GPUBindGroupLayout; args: GPUBindGroupLayout } | null = null;
  /** Their groups, and emitStaged's per contact parity on the contacts layout; remade by bind. */
  private geometryGroups: { geometry: GPUBindGroup; args: GPUBindGroup; emit: [GPUBindGroup, GPUBindGroup] } | null = null;
  /** The plain narrowphase of the current contacts module, kept while the witness one is active. */
  private plainNarrowphase!: GPUComputePipeline;
  /** The witness narrowphase of the current contacts module; made on the first enable, dropped when the module changes while off. */
  private witnessNarrowphase: GPUComputePipeline | null = null;

  constructor(device: GPUDevice, storage: CollisionStorage, options: CollisionStageOptions) {
    this.device = device;
    this.storage = storage;
    this.hulls = options.hulls;
    this.customContacts = options.contacts !== undefined;
    this.particles = options.particles ?? false;
    this.hullVertices = options.hullVertexContacts ?? false;
    this.capsuleTouchingFirst = options.ccdCapsuleTouchingFirst ?? false;
    this.staticFrictionFloor = options.staticFrictionFloor ?? false;
    this.releaseSliding = this.staticFrictionFloor || (options.releaseSlidingAnchors ?? false);
    if (this.releaseSliding && this.customContacts) throw new Error('CollisionStage3D: releaseSlidingAnchors needs the built-in contacts module');
    this.stickByForce = options.stickByForce ?? false;
    if (this.stickByForce && this.customContacts) throw new Error('CollisionStage3D: stickByForce needs the built-in contacts module');
    this.frictionCombine = options.frictionCombine ?? 'geometric';
    this.units = options.units ?? null;
    if (this.frictionCombine !== 'geometric' && this.customContacts) throw new Error('CollisionStage3D: frictionCombine needs the built-in contacts module');
    this.solidHeightfields = options.solidHeightfields ?? false;
    this.rigidMargin = options.rigidMarginFraction;
    this.contactPenaltyMass = options.contactPenaltyMass;
    this.particleMargin = options.particleMarginFraction;
    if (this.particleMargin !== undefined && !this.particles) throw new Error('CollisionStage3D: particleMarginFraction needs a particle region');
    this.particlePairMargin = options.particlePairMarginFraction;
    if (this.particlePairMargin !== undefined && !this.particles) throw new Error('CollisionStage3D: particlePairMarginFraction needs a particle region');
    if (this.particles && this.customContacts) throw new Error('CollisionStage3D: a caller\'s contacts module does not collide particles');
    this.ccdDynamic = options.ccdDynamic ?? false;
    this.ccdRotation = options.ccdRotation ?? false;
    this.particleCcd = options.particleCcd ?? false;
    this.particleCcdScope = this.particleCcd === 'particles' ? 'particles' : 'all';
    if (this.particleCcd && !this.particles) throw new Error('CollisionStage3D: particleCcd needs a particle region');
    // particleCcd rewrites the speculative particle modules, compiled from the start
    if (this.particleCcd) this.speculativeShaders = true;
    this.sensorContacts = options.sensorProof;
    const layout = (label: string, types: GPUBufferBindingType[]) =>
      device.createBindGroupLayout({
        label,
        entries: types.map((type, binding) => ({ binding, visibility: GPUShaderStage.COMPUTE, buffer: { type } })),
      });
    const R: GPUBufferBindingType = 'read-only-storage';
    const W: GPUBufferBindingType = 'storage';
    const U: GPUBufferBindingType = 'uniform';
    const L = (this.layouts = {
      broad: layout('broadphase 3d', [U, R, W, W, W, R, R, R]),
      contacts: layout('contacts 3d', [U, R, R, W, R, W, R, W, W, ...(this.hulls ? [R] : [])]),
      args: layout('args 3d', [U, R, R, W]),
      refs: layout('refs 3d', [U, W, W]),
    });
    if (options.sensorProof) {
      this.sensorLayout = sensorLayout(device);
      this.make(sensorPreparationWGSL, [this.sensorLayout], ['prepareSensors']);
    }
    this.make(this.particleCcd ? this.broadphaseCode(true, true, false) : this.particles ? makeBroadphaseWGSL(true) : broadphaseWGSL, [L.broad], ['beginFrame', 'gridCount', 'gridScatter', 'findPairs', 'findFixedLarge'], options.initial);
    this.make(options.gravityWarmStart ? gravityRefsWGSL(refsWGSL) : refsWGSL, [L.refs], ['updateRefs'], options.initial);
    // The hull narrowphase costs box scenes a few % of collision time (register pressure): it is
    // compiled when the first hull arrives (useHullNarrowphase). The layout binds the hull buffer anyway.
    this.contactEntries = ['hashInsert', 'narrowphase', ...(!this.customContacts ? ['reuseManifolds'] : [])];
    const builtIn = this.particleCcd ? this.contactsCode(false, options.sensorProof, false) : this.contactFriction(this.particles ? particleMarginWGSL(makeParticleContactsWGSL(false, options.sensorProof, false), this.particleMargin, 2, this.particlePairMargin) : options.sensorProof ? sensorProofContactsWGSL : contactsWGSL);
    if (options.initial && !this.customContacts && !options.sensorProof) {
      this.pendingContacts = this.shader(builtIn);
    } else {
      this.make(options.contacts ?? builtIn, [L.contacts], this.contactEntries);
      this.plainNarrowphase = this.pipes.narrowphase;
    }
    this.make(options.argsCode, [L.args], ['argsPrev', 'argsPairs', 'argsContacts', 'argsColors'], options.initial);
  }

  /** The built-in contacts module with the hull narrowphase, the sensors' contact key and the box witness as asked (the particle variant in a particle solver). */
  private contactsCode(hulls: boolean, sensors: boolean, witness: boolean, rolling = this.rollingCylinders): string {
    // CCD rewrites the base text first: its anchors include the margin expression particleMarginWGSL replaces
    // (particleCcd's rewrite follows CCD's: its anchors are the speculative particle lines, which CCD leaves)
    const base = hulls && rolling
      ? makeRollingContactsWGSL(sensors, witness, this.particles, this.capsuleShaders, this.speculativeShaders)
      : this.contactsBase(hulls, sensors, witness);
    const pads = this.ccdShaders ? ccdDynamicContactsWGSL(ccdContactsWGSL(base), this.ccdDynamic) : base;
    const convex = this.ccdShaders ? convexContactsWGSL(pads, this.ccdDynamic, this.ccdRotation) : pads;
    const ccd = this.ccdShaders && this.ccdRotation ? rotationContactsWGSL(convex, this.ccdDynamic) : convex;
    const code = particleMarginWGSL(hullVertexContactsWGSL(this.particleCcd ? particleCcdContactsWGSL(ccd, this.particleCcdScope) : ccd, hulls && this.hullVertices), this.particleMargin, this.ccdShaders && this.ccdRotation ? 3 : 2, this.particlePairMargin);
    // Last: its anchors are lines the other rewrites leave as they are
    return this.contactFriction(code);
  }

  private contactFriction(code: string): string {
    code = rigidContactsWGSL(code, this.rigidMargin, this.contactPenaltyMass);
    const anchors = stickByForceContactsWGSL(releaseSlidingAnchorsWGSL(code, this.releaseSliding), this.stickByForce);
    return this.staticFrictionFloor ? staticFrictionFloorWGSL(anchors, false) : anchors;
  }

  /**
   * geometryContacts (makeGeometryContactsWGSL's choices): CCD's per-triangle pads once the CCD variants are on (STE-3343
   * WC-13) and over them the capsule slot rule as asked (ccdCapsuleTouchingFirstWGSL), then hull vertex contacts for hull parts as asked (compoundHullVertexContactsWGSL), the order of the contacts
   * modules' rewrites (contactsCode); then, with heightfields, solid heightfields as asked (solidHeightfieldsWGSL), and
   * their columns with 'columns' (heightfieldColumnsWGSL, after CCD's rewrites, which it composes with).
   */
  private geometryCode(capsules: boolean, heightfields: boolean, boxes: boolean, hulls: boolean, compounds: boolean, compoundMeshes: boolean, compoundHulls: boolean, rolling = this.rollingCylinders || this.rollingParts): string {
    // (Capsules and hulls meet there once compounds, hulls and either kind of capsule are in it, STE-4440)
    const code = makeGeometryContactsWGSL(capsules, heightfields, boxes, hulls, compounds, compoundMeshes, compoundHulls,
      compounds && compoundHulls && (capsules || this.compoundCapsuleShaders), this.wideCompounds && !this.ccdShaders, rolling);
    const convex = this.ccdShaders ? convexCompoundWGSL(ccdCapsuleTouchingFirstWGSL(ccdGeometryWGSL(code), this.capsuleTouchingFirst), this.ccdDynamic, this.ccdRotation) : code;
    const ccd = this.ccdShaders && this.ccdRotation ? rotationCompoundWGSL(convex, this.ccdDynamic, this.parallelTurns) : convex;
    const vertices = compoundHullVertexContactsWGSL(ccd, compounds && compoundHulls && this.hullVertices);
    const solid = solidHeightfieldsWGSL(vertices, (heightfields ?? false) && this.solidHeightfields !== false);
    return heightfieldColumnsWGSL(solid, (heightfields ?? false) && this.solidHeightfields === 'columns');
  }

  /** Use the serial sweep on devices that cannot fit all 16 × 16 children in one workgroup. */
  private get parallelTurns(): boolean {
    const limits = this.device.limits;
    return this.ccdRotation && limits.maxComputeWorkgroupSizeX >= TURN_LANES && limits.maxComputeInvocationsPerWorkgroup >= TURN_LANES;
  }

  /** Build the contact and emission variants as a set, without replacing any live pipeline on failure. */
  private geometryPipelines(group: GPUBindGroupLayout, {
    meshes = this.geometryMeshes, heightfields = this.heightfieldShaders,
    boxes = this.geometryBoxes, hulls = this.geometryHulls,
    compounds = this.compoundShaders, compoundHulls = this.compoundHullShaders,
    rolling = this.rollingCylinders || this.rollingParts, passes = 'contacts', initial = false,
  }: GeometryBuild = {}): Record<string, GPUComputePipeline> {
    const pipelines: Record<string, GPUComputePipeline> = {};
    if (this.pendingContacts && !initial) return pipelines;
    if (passes !== 'emit') {
      const code = this.geometryCode(this.capsuleShaders, heightfields, ...this.polyShapes(meshes, boxes, hulls, heightfields),
        compounds, this.compoundMeshes(meshes, heightfields, compounds), compoundHulls, rolling);
      const module = this.shader(code);
      const layout = this.device.createPipelineLayout({ bindGroupLayouts: [group] });
      const entries = code.includes('fn turnChildren(') ? ['geometryContacts', 'turnChildren'] : ['geometryContacts'];
      makePipelines(this.device, pipelines, layout, module, entries);
    }
    if (passes !== 'contacts') {
      const module = this.shader(this.emitCode(compounds, rolling));
      const layout = this.device.createPipelineLayout({ bindGroupLayouts: [this.layouts.contacts] });
      makePipelines(this.device, pipelines, layout, module, ['emitStaged']);
    }
    return pipelines;
  }

  /** Setup can add meshes, hulls, compounds and CCD in any order. Keep their flags and
   * layouts, then compile once from the complete set when installing the native contacts. */
  private initialGeometry(): Record<string, GPUComputePipeline> {
    if (!this.pendingContacts || !this.geometryLayouts) return {};
    return this.geometryPipelines(this.geometryLayouts.geometry, { passes: 'both', initial: true });
  }

  /** emitStaged (its compound variant with `compounds`), CCD's anchors rule once the CCD variants are on (WC-13), then the particle margin, then releaseSlidingAnchors, then stickByForce. */
  private emitCode(compounds: boolean, rolling = this.rollingCylinders || this.rollingParts): string {
    const code = makeEmitStagedWGSL(compounds, rolling);
    const ccd = this.ccdShaders ? ccdEmitStagedWGSL(code) : code;
    const convex = this.ccdShaders && compounds ? convexEmitWGSL(ccd) : ccd;
    const emit = this.ccdShaders && compounds && this.ccdRotation ? rotationEmitWGSL(convex) : convex;
    const margin = particleMarginWGSL(emit, this.particleMargin, this.ccdShaders && compounds && this.ccdRotation ? 2 : 1, this.particlePairMargin);
    // Last: its anchors are lines the other rewrites leave as they are
    const anchors = stickByForceEmitStagedWGSL(releaseSlidingAnchorsEmitStagedWGSL(margin, this.releaseSliding), this.stickByForce);
    return this.staticFrictionFloor ? staticFrictionFloorWGSL(anchors, true) : anchors;
  }

  private contactsBase(hulls: boolean, sensors: boolean, witness: boolean): string {
    if (this.capsuleShaders) return makeCapsuleContactsWGSL(hulls, sensors, witness, this.particles, this.speculativeShaders);
    if (this.particles) return makeParticleContactsWGSL(hulls, sensors, witness, this.speculativeShaders);
    if (witness) return makeBoxWitnessContactsWGSL(hulls, sensors);
    if (hulls) return sensors ? nativeSensorContactsHullWGSL : contactsHullWGSL;
    return sensors ? nativeSensorContactsWGSL : contactsWGSL;
  }

  /** A module of `code` with its friction combined by the stage's rule (CollisionStageOptions.frictionCombine) and its numbers in the World's units; the code itself by default. */
  private shader(code: string): GPUShaderModule {
    return this.device.createShaderModule({ code: unitsWGSL(frictionCombineWGSL(code, this.frictionCombine), this.units) });
  }

  private make(code: string, layouts: GPUBindGroupLayout[], entries: string[], initial?: InitialPipelines): void {
    const d = this.device;
    const module = this.shader(code);
    const layout = d.createPipelineLayout({ bindGroupLayouts: layouts });
    makePipelines(d, this.pipes, layout, module, entries, initial);
  }

  /** Build the entire set first. A synchronous failure leaves the previous set (or pending module) intact. */
  private contactPipelines(module: GPUShaderModule): Record<string, GPUComputePipeline> {
    const layout = this.device.createPipelineLayout({ bindGroupLayouts: [this.layouts.contacts] });
    const pipes: Record<string, GPUComputePipeline> = {};
    makePipelines(this.device, pipes, layout, module, this.contactEntries);
    return pipes;
  }

  private installContacts(pipes: Record<string, GPUComputePipeline>, witness: GPUComputePipeline | null): void {
    Object.assign(this.pipes, pipes);
    this.plainNarrowphase = pipes.narrowphase;
    this.witnessNarrowphase = witness;
    if (witness) this.pipes.narrowphase = witness;
    this.pendingContacts = null;
  }

  get contactsPending(): boolean {
    return this.pendingContacts !== null;
  }

  /** Before the first built-in step (and before switching on the box witness), commit the final initial variant. */
  prepareContacts(): void {
    if (!this.pendingContacts) return;
    const geometry = this.initialGeometry();
    this.installContacts(Object.assign(geometry, this.contactPipelines(this.pendingContacts)), null);
  }

  /** Adopt only after any companion geometry kernels have also succeeded. During setup another
   * shape, CCD or particle speculation can supersede this module before a single dispatch. */
  private stageContacts(hulls = this.hullShaders, sensors = this.sensorContacts, rolling = this.rollingCylinders): () => void {
    const module = this.shader(this.contactsCode(hulls, sensors, false, rolling));
    if (this.pendingContacts) return () => { this.pendingContacts = module; };
    const pipes = this.contactPipelines(module);
    const witness = this.witness ? this.makeNarrowphase(this.contactsCode(hulls, sensors, true, rolling)) : null;
    return () => this.installContacts(pipes, witness);
  }

  /** The `narrowphase` pipeline of a contacts module, made but not adopted. */
  private makeNarrowphase(code: string): GPUComputePipeline {
    const d = this.device;
    const module = this.shader(code);
    const layout = d.createPipelineLayout({ bindGroupLayouts: [this.layouts.contacts] });
    return d.createComputePipeline({ label: 'narrowphase', layout, compute: { module, entryPoint: 'narrowphase' } });
  }

  /**
   * Switch the narrowphase between the plain contacts module and the one with the deepest-box witness
   * compiled in (GpuParams3D.deepestBoxWitness). The witness pipeline is made on the first enable and
   * adopted only once it exists, so a throw leaves the stage as it was; the plain module's text never
   * carries the witness. A caller's contacts module refuses it. Only `narrowphase` differs: the
   * manifold reuse and hash insert kernels are the plain module's either way.
   */
  useBoxWitness(on: boolean): void {
    if (on === this.witness) return;
    if (on && this.customContacts) throw new Error('deepestBoxWitness requires built-in contact shaders');
    if (on && !this.witnessNarrowphase) this.witnessNarrowphase = this.makeNarrowphase(this.contactsCode(this.hullShaders, this.sensorContacts, true));
    this.witness = on;
    this.pipes.narrowphase = on ? this.witnessNarrowphase! : this.plainNarrowphase;
  }

  /** Whether the previous manifolds can be reused (a caller's contacts module has no such kernel). */
  get hasReuseManifolds(): boolean {
    return !!this.pipes.reuseManifolds;
  }

  /** The kernel that writes the colour dispatch arguments, for the topology stage (read each step). */
  get argsColors(): GPUComputePipeline {
    return this.pipes.argsColors;
  }

  /** The args group, for the topology stage's argsColors dispatch. */
  get argsGroup(): GPUBindGroup {
    return this.groups.args;
  }

  /** Whether the contacts modules carry the capsule narrowphase (from the first capsule on). */
  get capsules(): boolean {
    return this.capsuleShaders;
  }

  /**
   * Select the capsule narrowphase on the first capsule (STE-3340): the contacts module's kernels, and
   * the witness narrowphase if it is on, are remade with the capsule code over the current hull and
   * sensor choices; with the geometry path compiled, geometryContacts too (its capsule variant, WC-5).
   * Everything is made before anything is adopted, so a throw leaves the stage as it was. A caller's
   * contacts module refuses capsules.
   */
  useCapsuleNarrowphase(): void {
    if (this.capsuleShaders) return;
    if (this.customContacts) throw new Error('Capsules need the built-in contact shaders: a caller\'s contacts module (shaders.contacts) does not collide them');
    this.capsuleShaders = true;
    try {
      const installContacts = this.stageContacts();
      const pipes: Record<string, GPUComputePipeline> = {};
      // With static meshes, geometryContacts' capsule variant too (STE-3343 WC-5)
      if (this.geometryLayouts) Object.assign(pipes, this.geometryPipelines(this.geometryLayouts.geometry));
      installContacts();
      Object.assign(this.pipes, pipes);
    } catch (error) {
      this.capsuleShaders = false;
      throw error;
    }
  }

  /** Whether the broadphase and contacts modules are the speculative particle variants (from the first use on). */
  get speculative(): boolean {
    return this.speculativeShaders;
  }

  /** The broadphase module for these choices, the self-collision variant once it is on, then CCD's and particleCcd's. */
  private broadphaseCode(particles: boolean, speculative: boolean, geometry: boolean): string {
    const code = makeBroadphaseWGSL(particles, speculative, geometry);
    const self = this.selfCollisionShaders ? selfCollisionBroadphaseWGSL(code) : code;
    return this.sweptBroadphase(self);
  }

  private sweptBroadphase(base: string): string {
    const pads = this.ccdShaders ? ccdDynamicBroadphaseWGSL(ccdBroadphaseWGSL(base), this.ccdDynamic) : base;
    const particles = this.particleCcd ? particleCcdBroadphaseWGSL(pads, this.particleCcdScope) : pads;
    const reachable = this.ccdShaders ? relativeReachWGSL(particles, this.ccdDynamic) : particles;
    return this.ccdShaders && this.ccdRotation ? rotationBroadphaseWGSL(reachable, this.ccdDynamic) : reachable;
  }

  /** Whether the broadphase pairs self-colliding particles (useSelfCollision; from the first use on). */
  get selfCollision(): boolean {
    return this.selfCollisionShaders;
  }

  /**
   * Compile the self-collision broadphase (STE-3653 D3-7, ./wgsl-self-collision.ts) over the current
   * speculative and geometry choices, once. Made before anything is adopted, so a throw leaves the
   * stage as it was. Particle solvers only; the contacts module already collides two particles.
   */
  useSelfCollision(): void {
    if (this.selfCollisionShaders) return;
    if (!this.particles) throw new Error('CollisionStage3D: self-collision needs a particle region');
    const self = selfCollisionBroadphaseWGSL(makeBroadphaseWGSL(true, this.speculativeShaders, this.geometryShaders));
    const code = this.sweptBroadphase(self);
    const module = this.shader(code);
    const pipeline = this.device.createPipelineLayout({ bindGroupLayouts: [this.layouts.broad] });
    const pipes: Record<string, GPUComputePipeline> = {};
    for (const entryPoint of ['beginFrame', 'gridCount', 'gridScatter', 'findPairs', 'findFixedLarge']) pipes[entryPoint] = this.device.createComputePipeline({ label: entryPoint, layout: pipeline, compute: { module, entryPoint } });
    Object.assign(this.pipes, pipes);
    this.selfCollisionShaders = true;
  }

  /**
   * Compile the speculative particle variants (STE-3655, GpuParams3D.particleContactDistance) the first
   * time the distance is above 0: the broadphase, the contacts module's kernels and the witness
   * narrowphase if it is on, remade over the current hull, sensor and capsule choices. Made before
   * anything is adopted, so a throw leaves the stage as it was. Particle solvers only (a caller's
   * contacts module never collides particles).
   */
  useSpeculativeParticles(): void {
    if (this.speculativeShaders) return;
    if (!this.particles) throw new Error('CollisionStage3D: speculative particle contacts need a particle region');
    this.speculativeShaders = true;
    try {
      const d = this.device;
      const pipes: Record<string, GPUComputePipeline> = {};
      const make = (code: string, layout: GPUBindGroupLayout, entries: string[]) => {
        const module = this.shader(code);
        const pipeline = d.createPipelineLayout({ bindGroupLayouts: [layout] });
        for (const entryPoint of entries) pipes[entryPoint] = d.createComputePipeline({ label: entryPoint, layout: pipeline, compute: { module, entryPoint } });
      };
      make(this.broadphaseCode(true, true, this.geometryShaders), this.layouts.broad, ['beginFrame', 'gridCount', 'gridScatter', 'findPairs', 'findFixedLarge']);
      const installContacts = this.stageContacts();
      installContacts();
      Object.assign(this.pipes, pipes);
    } catch (error) {
      this.speculativeShaders = false;
      throw error;
    }
  }

  /** Whether the broadphase and contacts modules are the CCD variants (from the first use on). */
  get ccd(): boolean {
    return this.ccdShaders;
  }

  /** Only these CCD variants can emit mass-scaled impact patches. */
  get impactPatches(): boolean {
    return this.ccdRotation || this.ccdDynamic || this.hullShaders || this.compoundHullShaders;
  }

  /**
   * Compile the CCD variants (STE-3343 WC-12, ./wgsl-ccd.ts, GpuParams3D.ccdMinSpeed) the first time the
   * threshold is above 0: the broadphase, the contacts module's kernels, the witness narrowphase if it is
   * on, and with the geometry path geometryContacts and emitStaged (WC-13), remade over the current particle, speculative, geometry, self-collision, hull, sensor and capsule
   * choices. Made before anything is adopted, so a throw leaves the stage as it was. A caller's contacts
   * module refuses it.
   */
  useCcd(): void {
    if (this.ccdShaders) return;
    if (this.customContacts) throw new Error('ccd needs the built-in contact shaders: a caller\'s contacts module (shaders.contacts) has no speculative contacts');
    this.ccdShaders = true;
    try {
      const d = this.device;
      const pipes: Record<string, GPUComputePipeline> = {};
      const make = (code: string, layout: GPUBindGroupLayout, entries: string[]) => {
        const module = this.shader(code);
        const pipeline = d.createPipelineLayout({ bindGroupLayouts: [layout] });
        for (const entryPoint of entries) pipes[entryPoint] = d.createComputePipeline({ label: entryPoint, layout: pipeline, compute: { module, entryPoint } });
      };
      make(this.broadphaseCode(this.particles, this.speculativeShaders, this.geometryShaders), this.layouts.broad, ['beginFrame', 'gridCount', 'gridScatter', 'findPairs', 'findFixedLarge']);
      const installContacts = this.stageContacts();
      // With the geometry path, geometryContacts and emitStaged too (WC-13)
      if (this.geometryLayouts) Object.assign(pipes, this.geometryPipelines(this.geometryLayouts.geometry, { passes: 'both' }));
      installContacts();
      Object.assign(this.pipes, pipes);
    } catch (error) {
      this.ccdShaders = false;
      throw error;
    }
  }

  /** Whether the geometry path is compiled (from the first geometry body on). */
  get geometry(): boolean {
    return this.geometryShaders;
  }

  /** Whether geometryContacts walks heightfield records too (from the first heightfield on). */
  get heightfields(): boolean {
    return this.heightfieldShaders;
  }

  /**
   * Compile the geometry path on the first geometry body (STE-3343 WC-4, ./wgsl-geometry.ts): the routing
   * broadphase variant (over the current particle and speculative choices), geometryContacts (its capsule
   * variant once the solver has capsules, WC-5; with dynamic boxes and hulls, WC-6) and the
   * geometry args kernels on two new layouts, and emitStaged on the contacts layout. The contacts module
   * is not touched. Made before anything is adopted, so a throw leaves the stage as it was; follow with
   * bind once the storage has its staging buffer. A caller's contacts module refuses it. With `heightfields`
   * (STE-3343 WC-8), geometryContacts is its heightfield variant; asked for later, only that module is compiled
   * again (on the same layout, so the bind groups stand). With `compounds` (WC-10), geometryContacts and emitStaged
   * are compiled as their compound variants at once (asked for later: useCompounds).
   */
  useGeometry(heightfields = false, compounds = false): void {
    if (this.geometryShaders && (this.heightfieldShaders || !heightfields)) return;
    if (this.customContacts) throw new Error('Static meshes need the built-in contact shaders: a caller\'s contacts module (shaders.contacts) does not collide them');
    if (this.geometryShaders) {
      Object.assign(this.pipes, this.geometryPipelines(this.geometryLayouts!.geometry, { heightfields: true }));
      this.heightfieldShaders = true;
      return;
    }
    const d = this.device;
    const pipes: Record<string, GPUComputePipeline> = {};
    const make = (code: string, layout: GPUBindGroupLayout, entries: string[]) => {
      const module = this.shader(code);
      const pipeline = d.createPipelineLayout({ bindGroupLayouts: [layout] });
      for (const entryPoint of entries) pipes[entryPoint] = d.createComputePipeline({ label: entryPoint, layout: pipeline, compute: { module, entryPoint } });
    };
    const layout = (label: string, types: GPUBufferBindingType[]) =>
      d.createBindGroupLayout({ label, entries: types.map((type, binding) => ({ binding, visibility: GPUShaderStage.COMPUTE, buffer: { type } })) });
    const R: GPUBufferBindingType = 'read-only-storage';
    const W: GPUBufferBindingType = 'storage';
    const U: GPUBufferBindingType = 'uniform';
    const layouts = { geometry: layout('geometry contacts 3d', [U, R, R, R, W, W]), args: layout('geometry args 3d', [U, W, W]) };
    make(this.broadphaseCode(this.particles, this.speculativeShaders, true), this.layouts.broad, ['beginFrame', 'gridCount', 'gridScatter', 'findPairs', 'findFixedLarge']);
    make(this.parallelTurns ? rotationArgsWGSL(geometryArgsWGSL) : geometryArgsWGSL, layouts.args, ['geometryPairArgs', 'stagedArgs']);
    Object.assign(pipes, this.geometryPipelines(layouts.geometry, { heightfields, compounds, passes: 'both' }));
    Object.assign(this.pipes, pipes);
    this.geometryLayouts = layouts;
    this.geometryShaders = true;
    this.heightfieldShaders = heightfields;
    this.compoundShaders = compounds;
  }

  /** Whether geometryContacts collides dynamic boxes and native hulls with meshes and heightfields (from a mesh or heightfield and the first of each on). */
  get geometryShapes(): { boxes: boolean; hulls: boolean } {
    const [boxes, hulls] = this.polyShapes();
    return { boxes, hulls };
  }

  /** The box and hull flags geometryContacts is compiled with: only once the solver has a mesh or a heightfield. */
  private polyShapes(meshes = this.geometryMeshes, boxes = this.geometryBoxes, hulls = this.geometryHulls, heightfields = this.heightfieldShaders): [boolean, boolean] {
    const geometry = meshes || heightfields;
    return [geometry && boxes, geometry && hulls];
  }

  /**
   * Record that the solver has dynamic boxes (or sails) or native hulls (STE-3343 WC-6, ./wgsl-geometry-poly.ts),
   * or (useGeometryMeshes) a static mesh. Once both (or such a shape and a heightfield, WC-8: useGeometry(true)
   * compiles them then), with the geometry path compiled, geometryContacts is remade
   * with their code (made before it is adopted, so a throw leaves the stage as it was); without the path, nothing
   * is compiled now and useGeometry includes it. Never undone.
   */
  useGeometryShapes(boxes: boolean, hulls: boolean, meshes = false): void {
    const m = this.geometryMeshes || meshes;
    const b = this.geometryBoxes || boxes;
    const h = this.geometryHulls || hulls;
    const before = this.polyShapes();
    const after = this.polyShapes(m, b, h);
    // (A compound and a first mesh: the compounds' mesh code too, WC-10 slice 3)
    const compoundMeshes = this.compoundMeshes(m);
    if (this.geometryLayouts && (before[0] !== after[0] || before[1] !== after[1] || compoundMeshes !== this.compoundMeshes())) {
      Object.assign(this.pipes, this.geometryPipelines(this.geometryLayouts.geometry, { meshes: m, boxes: b, hulls: h }));
    }
    this.geometryMeshes = m;
    this.geometryBoxes = b;
    this.geometryHulls = h;
  }

  /** Whether geometryContacts collides compounds' children with meshes and heightfields: once the solver has had a compound and one of those (WC-10 slice 3). */
  private compoundMeshes(meshes = this.geometryMeshes, heightfields = this.heightfieldShaders, compounds = this.compoundShaders): boolean {
    return compounds && (meshes || heightfields);
  }

  /** Whether geometryContacts collides compound bodies (from the first compound on). */
  get compounds(): boolean {
    return this.compoundShaders;
  }

  /**
   * Compile the compound variants on the first compound (STE-3343 WC-10, ./wgsl-compound.ts) where the geometry path
   * is already compiled (without it, useGeometry(_, true) compiles them): geometryContacts with the child loop over
   * the current capsule, heightfield and shape choices, and emitStaged with the per-child manifold match. Both are made before either is
   * adopted, so a throw leaves the stage as it was; the layouts are unchanged, so the bind groups stand.
   */
  useCompounds(): void {
    if (this.compoundShaders) return;
    if (!this.geometryLayouts) throw new Error('CollisionStage3D: compounds need the geometry path (useGeometry first)');
    Object.assign(this.pipes, this.geometryPipelines(this.geometryLayouts.geometry, { compounds: true, passes: 'both' }));
    this.compoundShaders = true;
  }

  /**
   * Record the new compound's requirements together. Adding a many-part body with hulls and
   * capsules to a running world must build only the final geometry pipeline. No layout or
   * dispatch change for linear CCD, which inflates each piece separately. Rotational CCD
   * also builds the parallel child entry point when a full group fits.
   */
  useCompoundParts(hulls: boolean, capsules = false, count = 0, rolling = false): void {
    const d = this.device;
    const width = WORKGROUP_SIZE * GEOMETRY_SLOTS;
    const addWide = count > GEOMETRY_SLOTS && !this.wideCompounds && !this.ccdShaders
      && d.limits.maxComputeWorkgroupSizeX >= width && d.limits.maxComputeInvocationsPerWorkgroup >= width;
    const addHulls = hulls && !this.compoundHullShaders;
    const addCapsules = capsules && !this.compoundCapsuleShaders;
    const addTreads = rolling && !this.rollingCylinders && !this.rollingParts;
    if (!addWide && !addHulls && !addCapsules && !addTreads) return;
    this.wideCompounds ||= addWide;
    this.compoundCapsuleShaders ||= addCapsules;
    const rebuild = addWide || addHulls || addTreads || (this.compoundHullShaders && addCapsules && !this.capsuleShaders);
    if (rebuild && this.compoundShaders && this.geometryLayouts) {
      try {
        Object.assign(this.pipes, this.geometryPipelines(this.geometryLayouts.geometry, {
          compoundHulls: this.compoundHullShaders || addHulls, rolling: this.rollingCylinders || this.rollingParts || addTreads,
          passes: addTreads ? 'both' : 'contacts',
        }));
      } catch (error) {
        if (addWide) this.wideCompounds = false;
        if (addCapsules) this.compoundCapsuleShaders = false;
        throw error;
      }
    }
    this.compoundHullShaders ||= addHulls;
    this.rollingParts ||= addTreads;
  }

  /** Whether geometryContacts' compound variant collides hull parts as hulls. */
  get compoundHulls(): boolean {
    return this.compoundHullShaders;
  }

  /** A static mesh is being added (GpuSolver3D.prepareGeometry): see useGeometryShapes. */
  useGeometryMeshes(): void {
    this.useGeometryShapes(false, false, true);
  }

  /** Compile the hull narrowphase on the first hull (never over a caller's contacts module). */
  useHullNarrowphase(nativeSensors: boolean, rolling = false): void {
    if (rolling && this.customContacts) throw new Error('Rolling cylinders require built-in contact shaders');
    if ((this.hullShaders && (!rolling || this.rollingCylinders)) || this.customContacts) return;
    const installContacts = this.stageContacts(true, nativeSensors, rolling);
    // A mesh, heightfield or compound may already have installed the staging pipelines.
    // Build the replacements before adopting any of them. The first dynamic hull can
    // still install geometryContacts later, in useGeometryShapes.
    if (rolling && !this.rollingParts && this.geometryLayouts) {
      const [, hulls] = this.polyShapes();
      const contacts = hulls || (this.compoundShaders && this.compoundHullShaders);
      Object.assign(this.pipes, this.geometryPipelines(this.geometryLayouts.geometry, { rolling: true, passes: contacts ? 'both' : 'emit' }));
    }
    installContacts();
    this.rollingCylinders = rolling;
    this.hullShaders = true;
    this.sensorContacts = nativeSensors;
  }

  /**
   * The native-sensor narrowphase (on the contacts layout, the hull variant once hulls compiled),
   * sensor preparation, its layout and its two groups. Nothing is adopted: a throw leaves the
   * stage as it was, and useNativeSensorPipelines adopts them.
   */
  makeNativeSensorPipelines(): NativeSensorCollision {
    const d = this.device;
    const s = this.storage;
    const pipes = this.initialGeometry();
    const make = (code: string, layouts: GPUBindGroupLayout[], entries: string[]) => {
      const module = this.shader(code);
      const layout = d.createPipelineLayout({ bindGroupLayouts: layouts });
      for (const entryPoint of entries) pipes[entryPoint] = d.createComputePipeline({ label: entryPoint, layout, compute: { module, entryPoint } });
    };
    make(this.contactsCode(this.hullShaders, true, false), [this.layouts.contacts], this.pendingContacts ? this.contactEntries : ['narrowphase']);
    const witnessNarrowphase = this.witness ? this.makeNarrowphase(this.contactsCode(this.hullShaders, true, true)) : null;
    const layout = sensorLayout(d);
    make(sensorPreparationWGSL, [layout], ['prepareSensors']);
    const groups = [0, 1].map(i => d.createBindGroup({ layout, entries: [s.paramsBuffer, s.bodyBuffer, s.auxBuffer, s.manifoldBuffers[i], s.counterBuffer, s.contactBuffers[i]].map((buffer, binding) => ({ binding, resource: { buffer } })) }));
    return { pipes, layout, groups, witnessNarrowphase };
  }

  useNativeSensorPipelines(native: NativeSensorCollision): void {
    Object.assign(this.pipes, native.pipes);
    this.pendingContacts = null;
    this.plainNarrowphase = native.pipes.narrowphase;
    this.witnessNarrowphase = native.witnessNarrowphase;
    this.sensorContacts = true;
    if (native.witnessNarrowphase) this.pipes.narrowphase = native.witnessNarrowphase;
    this.sensorLayout = native.layout;
    this.sensorGroups = native.groups;
  }

  /** The groups over the storage's current buffers (contacts, manifolds, statics and hulls are replaced as they grow). */
  bind(): void {
    const s = this.storage;
    const d = this.device;
    const group = (layout: GPUBindGroupLayout, buffers: GPUBuffer[]) =>
      d.createBindGroup({ layout, entries: buffers.map((buffer, binding) => ({ binding, resource: { buffer } })) });
    const P = s.paramsBuffer;
    const [c0, c1] = s.contactBuffers;
    const [m0, m1] = s.manifoldBuffers;
    const T = s.tableBuffer;
    const C = s.counterBuffer;
    if (this.sensorLayout) this.sensorGroups = [0, 1].map(i => group(this.sensorLayout!, [P, s.bodyBuffer, s.auxBuffer, [m0, m1][i], C, [c0, c1][i]]));
    const broad = group(this.layouts.broad, [P, s.bodyBuffer, s.gridBuffer, s.pairBuffer, C, s.staticBuffer!, s.jointBuffer, s.filterBuffer]);
    const contacts: [GPUBindGroup, GPUBindGroup] = [
      group(this.layouts.contacts, [P, s.bodyBuffer, s.pairBuffer, c0, c1, m0, m1, T, C, ...(this.hulls ? [s.hullBuffer] : [])]),
      group(this.layouts.contacts, [P, s.bodyBuffer, s.pairBuffer, c1, c0, m1, m0, T, C, ...(this.hulls ? [s.hullBuffer] : [])]),
    ];
    const G = this.geometryLayouts;
    const staging = s.stagingBuffer;
    const gargs = s.geometryArgsBuffer;
    this.geometryGroups = G && staging && gargs ? {
      geometry: group(G.geometry, [P, s.bodyBuffer, s.pairBuffer, s.hullBuffer, staging, C]),
      args: group(G.args, [P, C, gargs]),
      emit: [
        group(this.layouts.contacts, [P, s.bodyBuffer, staging, c0, c1, m0, m1, T, C, ...(this.hulls ? [s.hullBuffer] : [])]),
        group(this.layouts.contacts, [P, s.bodyBuffer, staging, c1, c0, m1, m0, T, C, ...(this.hulls ? [s.hullBuffer] : [])]),
      ],
    } : null;
    this.groups = {
      broad,
      contacts,
      args: group(this.layouts.args, [P, s.counterBuffer, s.colorBuffer, s.argsBuffer]),
      refs: group(this.layouts.refs, [P, s.bodyBuffer, s.refBuffer]),
    };
    this.mesh?.bind();
  }

  /**
   * The whole collision phase: the frame reset, then the installed backend or the built-in
   * broadphase and narrowphase (or the manifold reuse), then the contact arguments and, for
   * sensors, the contact preparation. Positional state only, so a step allocates nothing here
   * (but the backend's context).
   */
  encode(pass: GPUComputePassEncoder, s: CollisionInput): void {
    const G = this.groups;
    const cur = s.parity;
    const N = s.bodyCount;
    const store = this.storage;
    this.run(pass, 'beginFrame', G.broad, 1);
    if (s.backend) {
      s.backend.encode(pass, {
        bodies: store.bodyBuffer, params: store.paramsBuffer, counters: store.counterBuffer,
        statics: store.staticBuffer!, joints: store.jointBuffer, filters: store.filterBuffer,
        contacts: store.contactBuffers[cur], previousContacts: store.contactBuffers[1 - cur],
        manifolds: store.manifoldBuffers[cur],
      });
    } else {
      if (s.updateRefs) this.run(pass, 'updateRefs', G.refs, groups(N));
      this.run(pass, 'argsPrev', G.args, 1);
      if (s.reuseManifolds) {
        this.runIndirect(pass, 'reuseManifolds', G.contacts[cur], IA_PREV);
      } else {
        this.runIndirect(pass, 'hashInsert', G.contacts[cur], IA_PREV);
        this.run(pass, 'gridCount', G.broad, groups(N));
        store.gridScan.encode(pass);
        this.run(pass, 'gridScatter', G.broad, groups(N));
        this.run(pass, 'findPairs', G.broad, groups(N));
        if (s.fixedLarge) this.run(pass, 'findFixedLarge', G.broad, groups(N));
        const geometry = this.geometryShaders ? this.geometryGroups : null;
        if (this.geometryShaders && !geometry) throw new Error('CollisionStage3D: the geometry path is compiled but not bound (no staging buffer)');
        // Geometry pairs (the routing broadphase put them at the top): C_PAIRS kept below them, then
        // after the narrowphase their contacts, staged, then emitted as the narrowphase's are
        if (geometry) this.run(pass, 'geometryPairArgs', geometry.args, 1);
        this.run(pass, 'argsPairs', G.args, 1);
        this.runIndirect(pass, 'narrowphase', G.contacts[cur], IA_PAIRS);
        if (geometry) {
          const gargs = store.geometryArgsBuffer!;
          this.runIndirect(pass, 'geometryContacts', geometry.geometry, 0, gargs);
          if (this.pipes.turnChildren) this.runIndirect(pass, 'turnChildren', geometry.geometry, 3, gargs);
          this.run(pass, 'stagedArgs', geometry.args, 1);
          this.runIndirect(pass, 'emitStaged', geometry.emit[cur], 3, gargs);
        }
        this.mesh?.encode(pass, cur);
      }
    }
    this.run(pass, 'argsContacts', G.args, 1);
    if (s.prepareSensors) this.runIndirect(pass, 'prepareSensors', this.sensorGroups[cur], IA_CONTACTS);
  }

  private run(pass: GPUComputePassEncoder, name: string, group: GPUBindGroup, x: number): void {
    if (x <= 0) return;
    pass.setPipeline(this.pipes[name]);
    pass.setBindGroup(0, group);
    pass.dispatchWorkgroups(x);
  }

  private runIndirect(pass: GPUComputePassEncoder, name: string, group: GPUBindGroup, argsWord: number, args = this.storage.argsBuffer): void {
    pass.setPipeline(this.pipes[name]);
    pass.setBindGroup(0, group);
    pass.dispatchWorkgroupsIndirect(args, argsWord * 4);
  }
}

/** The sensor preparation's layout: params, bodies, aux, manifolds and counters read, contacts written. */
function sensorLayout(d: GPUDevice): GPUBindGroupLayout {
  const types: GPUBufferBindingType[] = ['uniform', 'read-only-storage', 'read-only-storage', 'read-only-storage', 'read-only-storage', 'storage'];
  return d.createBindGroupLayout({ label: 'sensor preparation', entries: types.map((type, binding) => ({ binding, visibility: GPUShaderStage.COMPUTE, buffer: { type } })) });
}
