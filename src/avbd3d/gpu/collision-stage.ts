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
import type { PrefixScan } from '../../core/scan.ts';
import { selfCollisionBroadphaseWGSL } from './wgsl-self-collision.ts';
import { ccdBroadphaseWGSL, ccdCapsuleTouchingFirstWGSL, ccdContactsWGSL, ccdEmitStagedWGSL, ccdGeometryWGSL } from './wgsl-ccd.ts';
import { ccdDynamicBroadphaseWGSL, ccdDynamicContactsWGSL } from './wgsl-ccd-dynamic.ts';
import { ccdGateWGSL, ccdPlainTwinWGSL, isCcdModule } from './wgsl-ccd-gate.ts';
import { broadphaseWGSL, contactsHullWGSL, contactsWGSL, makeBoxWitnessContactsWGSL, makeBroadphaseWGSL, makeCapsuleContactsWGSL, makeParticleContactsWGSL, nativeSensorContactsHullWGSL, nativeSensorContactsWGSL, refsWGSL, sensorProofContactsWGSL } from './wgsl-collision.ts';
import { sensorPreparationWGSL } from './sensor-preparation.ts';
import { geometryArgsWGSL, makeEmitStagedWGSL, makeGeometryContactsWGSL } from './wgsl-geometry.ts';
import { compoundHullVertexContactsWGSL, hullVertexContactsWGSL } from './wgsl-hull-vertices.ts';
import { releaseSlidingAnchorsEmitStagedWGSL, releaseSlidingAnchorsWGSL } from './wgsl-release-sliding-anchors.ts';
import { stickByForceContactsWGSL, stickByForceEmitStagedWGSL } from './wgsl-stick-by-force.ts';
import { solidHeightfieldsWGSL } from './wgsl-solid-heightfields.ts';
import { heightfieldColumnsWGSL } from './wgsl-heightfield-columns.ts';
import { particleMarginWGSL } from './wgsl-particle-margin.ts';
import { particleCcdBroadphaseWGSL, particleCcdContactsWGSL, type ParticleCcdScope } from './wgsl-particle-ccd.ts';
import type { GpuCollisionBackend3D } from './solver.ts';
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
  /** The contacts layout binds the hull buffer as a ninth storage buffer. */
  hulls: boolean;
  /** The experimental sensor proof: its contacts module and its sensor preparation from the start. */
  sensorProof: boolean;
  /** A caller's contacts module: no manifold reuse, and no hull narrowphase compiled over it. */
  contacts?: string;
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
  /** Every built-in contacts module's copyContacts and emitStaged's compound reuse branch honour the stick bit (GpuSolverOptions.stickByForce, ./wgsl-stick-by-force.ts). Not with `contacts`. */
  stickByForce?: boolean;
  /** Every module this stage compiles combines friction by this rule (GpuSolverOptions.frictionCombine, ./wgsl-friction-combine.ts); 'geometric' (the default) leaves them as they are. Not with `contacts`. */
  frictionCombine?: FrictionCombine;
  /** Every geometry module with heightfields is its solid heightfields variant (GpuSolverOptions.solidHeightfields, ./wgsl-solid-heightfields.ts); 'columns': and its heightfield columns variant (./wgsl-heightfield-columns.ts). */
  solidHeightfields?: boolean | 'columns';
  /** Every contacts module and emitStaged cap a particle pair's margin at this fraction of its radius (GpuSolverOptions.particleMarginFraction, ./wgsl-particle-margin.ts). With `particles` only. */
  particleMarginFraction?: number;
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
  /**
   * CCD only on steps that need it (GpuSolverOptions.ccdSkipQuiet, ./wgsl-ccd-gate.ts): once the CCD variants are on
   * (useCcd), findPairs, findFixedLarge, the narrowphase and geometryContacts run as a CCD pipeline and a plain twin,
   * each on its own steps. The counter buffer must hold CCD_GATE_COUNTER_WORDS. Nothing while CCD's variants are off.
   */
  ccdSkipQuiet?: boolean;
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
  narrowphase: GPUComputePipeline;
  prepareSensors: GPUComputePipeline;
  layout: GPUBindGroupLayout;
  groups: GPUBindGroup[];
  /** The box-witness narrowphase of the native module, made only while the witness is on. */
  witnessNarrowphase: GPUComputePipeline | null;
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
  /** CollisionStageOptions.stickByForce. */
  private readonly stickByForce: boolean;
  /** CollisionStageOptions.frictionCombine. */
  private readonly frictionCombine: FrictionCombine;
  /** CollisionStageOptions.solidHeightfields. */
  private readonly solidHeightfields: boolean | 'columns';
  /** CollisionStageOptions.particleMarginFraction. */
  private readonly particleMargin: number | undefined;
  /** CollisionStageOptions.particlePairMarginFraction. */
  private readonly particlePairMargin: number | undefined;
  /** CollisionStageOptions.particleCcd (false: off). */
  readonly particleCcd: boolean | 'particles';
  /** The particleCcd rewrites' scope. */
  private readonly particleCcdScope: ParticleCcdScope;
  private readonly contactEntries: string[];
  private hullShaders = false;
  /** The capsule narrowphase is compiled into every contacts module from now on (useCapsuleNarrowphase). */
  private capsuleShaders = false;
  /** The speculative particle variants are the broadphase and every contacts module from now on (useSpeculativeParticles). */
  private speculativeShaders = false;
  /** The broadphase and every contacts module are their CCD variants from now on (useCcd; STE-3343 WC-12). */
  private ccdShaders = false;
  /** CollisionStageOptions.ccdDynamic. */
  private readonly ccdDynamic: boolean;
  /** CollisionStageOptions.ccdSkipQuiet. */
  private readonly ccdSkipQuiet: boolean;
  /** ccdSkipQuiet: the plain twins of the gated kernels, and the CCD pipelines they were made for (remade when those change). */
  private twins: { of: Record<string, GPUComputePipeline | undefined>; pipes: Record<string, GPUComputePipeline> } | null = null;
  /** The contacts module carries the sensor preparation's contact key (the proof, or native sensors). */
  private sensorContacts: boolean;
  /** The box witness is the active narrowphase (useBoxWitness). */
  private witness = false;
  /** The geometry path is compiled (useGeometry): the routing broadphase, geometryContacts, its args and emitStaged. */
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
  /** Its compound variant collides hull parts as hulls (useCompoundHulls; sticky). */
  private compoundHullShaders = false;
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
    this.releaseSliding = options.releaseSlidingAnchors ?? false;
    if (this.releaseSliding && this.customContacts) throw new Error('CollisionStage3D: releaseSlidingAnchors needs the built-in contacts module');
    this.stickByForce = options.stickByForce ?? false;
    if (this.stickByForce && this.customContacts) throw new Error('CollisionStage3D: stickByForce needs the built-in contacts module');
    this.frictionCombine = options.frictionCombine ?? 'geometric';
    if (this.frictionCombine !== 'geometric' && this.customContacts) throw new Error('CollisionStage3D: frictionCombine needs the built-in contacts module');
    this.solidHeightfields = options.solidHeightfields ?? false;
    this.particleMargin = options.particleMarginFraction;
    if (this.particleMargin !== undefined && !this.particles) throw new Error('CollisionStage3D: particleMarginFraction needs a particle region');
    this.particlePairMargin = options.particlePairMarginFraction;
    if (this.particlePairMargin !== undefined && !this.particles) throw new Error('CollisionStage3D: particlePairMarginFraction needs a particle region');
    if (this.particles && this.customContacts) throw new Error('CollisionStage3D: a caller\'s contacts module does not collide particles');
    this.ccdDynamic = options.ccdDynamic ?? false;
    this.ccdSkipQuiet = options.ccdSkipQuiet ?? false;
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
    this.make(this.particleCcd ? this.broadphaseCode(true, true, false) : this.particles ? makeBroadphaseWGSL(true) : broadphaseWGSL, [L.broad], ['beginFrame', 'gridCount', 'gridScatter', 'findPairs', 'findFixedLarge']);
    this.make(refsWGSL, [L.refs], ['updateRefs']);
    // The hull narrowphase costs box scenes a few % of collision time (register pressure): it is
    // compiled when the first hull arrives (useHullNarrowphase). The layout binds the hull buffer anyway.
    this.contactEntries = ['hashInsert', 'narrowphase', ...(!this.customContacts ? ['reuseManifolds'] : [])];
    const builtIn = this.particleCcd ? this.contactsCode(false, options.sensorProof, false) : stickByForceContactsWGSL(releaseSlidingAnchorsWGSL(this.particles ? particleMarginWGSL(makeParticleContactsWGSL(false, options.sensorProof, false), this.particleMargin, 2, this.particlePairMargin) : options.sensorProof ? sensorProofContactsWGSL : contactsWGSL, this.releaseSliding), this.stickByForce);
    this.make(options.contacts ?? builtIn, [L.contacts], this.contactEntries);
    this.plainNarrowphase = this.pipes.narrowphase;
    this.make(options.argsCode, [L.args], ['argsPrev', 'argsPairs', 'argsContacts', 'argsColors']);
  }

  /** The built-in contacts module with the hull narrowphase, the sensors' contact key and the box witness as asked (the particle variant in a particle solver). */
  private contactsCode(hulls: boolean, sensors: boolean, witness: boolean): string {
    // CCD rewrites the base text first: its anchors include the margin expression particleMarginWGSL replaces
    // (particleCcd's rewrite follows CCD's: its anchors are the speculative particle lines, which CCD leaves)
    const base = this.contactsBase(hulls, sensors, witness);
    const ccd = this.ccdShaders ? ccdDynamicContactsWGSL(ccdContactsWGSL(base), this.ccdDynamic) : base;
    const code = particleMarginWGSL(hullVertexContactsWGSL(this.particleCcd ? particleCcdContactsWGSL(ccd, this.particleCcdScope) : ccd, hulls && this.hullVertices), this.particleMargin, 2, this.particlePairMargin);
    // Last: its anchors are lines the other rewrites leave as they are
    return stickByForceContactsWGSL(releaseSlidingAnchorsWGSL(code, this.releaseSliding), this.stickByForce);
  }

  /**
   * geometryContacts (makeGeometryContactsWGSL's choices): CCD's per-triangle pads once the CCD variants are on (STE-3343
   * WC-13) and over them the capsule slot rule as asked (ccdCapsuleTouchingFirstWGSL), then hull vertex contacts for hull parts as asked (compoundHullVertexContactsWGSL), the order of the contacts
   * modules' rewrites (contactsCode); then, with heightfields, solid heightfields as asked (solidHeightfieldsWGSL), and
   * their columns with 'columns' (heightfieldColumnsWGSL, after CCD's rewrites, which it composes with).
   */
  private geometryCode(...choices: Parameters<typeof makeGeometryContactsWGSL>): string {
    const [, heightfields, , , compounds, , compoundHulls] = choices;
    const code = makeGeometryContactsWGSL(...choices);
    const vertices = compoundHullVertexContactsWGSL(this.ccdShaders ? ccdCapsuleTouchingFirstWGSL(ccdGeometryWGSL(code), this.capsuleTouchingFirst) : code, (compounds ?? false) && (compoundHulls ?? false) && this.hullVertices);
    const solid = solidHeightfieldsWGSL(vertices, (heightfields ?? false) && this.solidHeightfields !== false);
    return heightfieldColumnsWGSL(solid, (heightfields ?? false) && this.solidHeightfields === 'columns');
  }

  /** emitStaged (its compound variant with `compounds`), CCD's anchors rule once the CCD variants are on (WC-13), then the particle margin, then releaseSlidingAnchors, then stickByForce. */
  private emitCode(compounds: boolean): string {
    const code = makeEmitStagedWGSL(compounds);
    const margin = particleMarginWGSL(this.ccdShaders ? ccdEmitStagedWGSL(code) : code, this.particleMargin, 1, this.particlePairMargin);
    // Last: its anchors are lines the other rewrites leave as they are
    return stickByForceEmitStagedWGSL(releaseSlidingAnchorsEmitStagedWGSL(margin, this.releaseSliding), this.stickByForce);
  }

  private contactsBase(hulls: boolean, sensors: boolean, witness: boolean): string {
    if (this.capsuleShaders) return makeCapsuleContactsWGSL(hulls, sensors, witness, this.particles, this.speculativeShaders);
    if (this.particles) return makeParticleContactsWGSL(hulls, sensors, witness, this.speculativeShaders);
    if (witness) return makeBoxWitnessContactsWGSL(hulls, sensors);
    if (hulls) return sensors ? nativeSensorContactsHullWGSL : contactsHullWGSL;
    return sensors ? nativeSensorContactsWGSL : contactsWGSL;
  }

  /** A module of `code` with its friction combined by the stage's rule (CollisionStageOptions.frictionCombine; the code itself by default). */
  private shader(code: string): GPUShaderModule {
    // ccdSkipQuiet: every CCD variant runs its gated kernels on CCD's steps only (./wgsl-ccd-gate.ts)
    const gated = this.ccdSkipQuiet && isCcdModule(code) ? ccdGateWGSL(code, this.ccdDynamic) : code;
    return this.device.createShaderModule({ code: frictionCombineWGSL(gated, this.frictionCombine) });
  }

  /** `make` with CCD's variants off: the text the stage compiles without CCD. */
  private withoutCcd<T>(make: () => T): T {
    const was = this.ccdShaders;
    this.ccdShaders = false;
    try {
      return make();
    } finally {
      this.ccdShaders = was;
    }
  }

  /**
   * ccdSkipQuiet: the plain twins of the gated kernels for the current modules (./wgsl-ccd-gate.ts), each made again
   * when its CCD pipeline was replaced (a hull, capsule, geometry, witness or sensor variant compiled since).
   */
  private refreshTwins(): Record<string, GPUComputePipeline> {
    const twins = (this.twins ??= { of: {}, pipes: {} });
    const d = this.device;
    const make = (key: string, code: () => string, layout: GPUBindGroupLayout, entries: string[]) => {
      if (twins.of[key] === this.pipes[key]) return;
      const module = this.shader(ccdPlainTwinWGSL(this.withoutCcd(code)));
      const pipeline = d.createPipelineLayout({ bindGroupLayouts: [layout] });
      for (const entryPoint of entries) twins.pipes[entryPoint] = d.createComputePipeline({ label: `${entryPoint} (plain twin)`, layout: pipeline, compute: { module, entryPoint } });
      twins.of[key] = this.pipes[key];
    };
    make('findPairs', () => this.broadphaseCode(this.particles, this.speculativeShaders, this.geometryShaders), this.layouts.broad, ['findPairs', 'findFixedLarge']);
    make('narrowphase', () => this.contactsCode(this.hullShaders, this.sensorContacts, this.witness), this.layouts.contacts, ['narrowphase']);
    if (this.geometryLayouts && this.pipes.geometryContacts) {
      make('geometryContacts', () => this.geometryCode(this.capsuleShaders, this.heightfieldShaders, ...this.polyShapes(), this.compoundShaders, this.compoundMeshes(), this.compoundHullShaders), this.geometryLayouts.geometry, ['geometryContacts']);
    }
    return twins.pipes;
  }

  private make(code: string, layouts: GPUBindGroupLayout[], entries: string[]): void {
    const d = this.device;
    const module = this.shader(code);
    const layout = d.createPipelineLayout({ bindGroupLayouts: layouts });
    for (const entryPoint of entries) this.pipes[entryPoint] = d.createComputePipeline({ label: entryPoint, layout, compute: { module, entryPoint } });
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
   * Compile the capsule narrowphase on the first capsule (STE-3340): the contacts module's kernels, and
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
      const d = this.device;
      const module = this.shader(this.contactsCode(this.hullShaders, this.sensorContacts, false));
      const layout = d.createPipelineLayout({ bindGroupLayouts: [this.layouts.contacts] });
      const pipes: Record<string, GPUComputePipeline> = {};
      for (const entryPoint of this.contactEntries) pipes[entryPoint] = d.createComputePipeline({ label: entryPoint, layout, compute: { module, entryPoint } });
      const witnessNarrowphase = this.witness ? this.makeNarrowphase(this.contactsCode(this.hullShaders, this.sensorContacts, true)) : null;
      // With static meshes, geometryContacts' capsule variant too (STE-3343 WC-5)
      if (this.geometryLayouts) {
        const geometry = this.shader(this.geometryCode(true, this.heightfieldShaders, ...this.polyShapes(), this.compoundShaders, this.compoundMeshes(), this.compoundHullShaders));
        const geometryLayout = d.createPipelineLayout({ bindGroupLayouts: [this.geometryLayouts.geometry] });
        pipes.geometryContacts = d.createComputePipeline({ label: 'geometryContacts', layout: geometryLayout, compute: { module: geometry, entryPoint: 'geometryContacts' } });
      }
      Object.assign(this.pipes, pipes);
      this.plainNarrowphase = pipes.narrowphase;
      // (A witness pipeline made while off belonged to the module without capsules)
      this.witnessNarrowphase = witnessNarrowphase;
      if (witnessNarrowphase) this.pipes.narrowphase = witnessNarrowphase;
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
    const ccd = this.ccdShaders ? ccdDynamicBroadphaseWGSL(ccdBroadphaseWGSL(self), this.ccdDynamic) : self;
    return this.particleCcd ? particleCcdBroadphaseWGSL(ccd, this.particleCcdScope) : ccd;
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
    const ccd = this.ccdShaders ? ccdDynamicBroadphaseWGSL(ccdBroadphaseWGSL(self), this.ccdDynamic) : self;
    const code = this.particleCcd ? particleCcdBroadphaseWGSL(ccd, this.particleCcdScope) : ccd;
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
      make(this.contactsCode(this.hullShaders, this.sensorContacts, false), this.layouts.contacts, this.contactEntries);
      const witnessNarrowphase = this.witness ? this.makeNarrowphase(this.contactsCode(this.hullShaders, this.sensorContacts, true)) : null;
      Object.assign(this.pipes, pipes);
      this.plainNarrowphase = pipes.narrowphase;
      // (A witness pipeline made while off belonged to the module without the speculative code)
      this.witnessNarrowphase = witnessNarrowphase;
      if (witnessNarrowphase) this.pipes.narrowphase = witnessNarrowphase;
    } catch (error) {
      this.speculativeShaders = false;
      throw error;
    }
  }

  /** Whether the broadphase and contacts modules are the CCD variants (from the first use on). */
  get ccd(): boolean {
    return this.ccdShaders;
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
      make(this.contactsCode(this.hullShaders, this.sensorContacts, false), this.layouts.contacts, this.contactEntries);
      // With the geometry path, geometryContacts and emitStaged too (WC-13)
      if (this.geometryLayouts) {
        make(this.geometryCode(this.capsuleShaders, this.heightfieldShaders, ...this.polyShapes(), this.compoundShaders, this.compoundMeshes(), this.compoundHullShaders), this.geometryLayouts.geometry, ['geometryContacts']);
        make(this.emitCode(this.compoundShaders), this.layouts.contacts, ['emitStaged']);
      }
      const witnessNarrowphase = this.witness ? this.makeNarrowphase(this.contactsCode(this.hullShaders, this.sensorContacts, true)) : null;
      Object.assign(this.pipes, pipes);
      this.plainNarrowphase = pipes.narrowphase;
      // (A witness pipeline made while off belonged to the module without the CCD code)
      this.witnessNarrowphase = witnessNarrowphase;
      if (witnessNarrowphase) this.pipes.narrowphase = witnessNarrowphase;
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
      const module = this.shader(this.geometryCode(this.capsuleShaders, true, ...this.polyShapes(this.geometryMeshes, this.geometryBoxes, this.geometryHulls, true), this.compoundShaders, this.compoundMeshes(this.geometryMeshes, true), this.compoundHullShaders));
      const layout = this.device.createPipelineLayout({ bindGroupLayouts: [this.geometryLayouts!.geometry] });
      this.pipes.geometryContacts = this.device.createComputePipeline({ label: 'geometryContacts', layout, compute: { module, entryPoint: 'geometryContacts' } });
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
    make(geometryArgsWGSL, layouts.args, ['geometryPairArgs', 'stagedArgs']);
    make(this.geometryCode(this.capsuleShaders, heightfields, ...this.polyShapes(this.geometryMeshes, this.geometryBoxes, this.geometryHulls, heightfields), compounds, this.compoundMeshes(this.geometryMeshes, heightfields, compounds), this.compoundHullShaders), layouts.geometry, ['geometryContacts']);
    make(this.emitCode(compounds), this.layouts.contacts, ['emitStaged']);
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
      const d = this.device;
      const module = this.shader(this.geometryCode(this.capsuleShaders, this.heightfieldShaders, ...after, this.compoundShaders, compoundMeshes, this.compoundHullShaders));
      const layout = d.createPipelineLayout({ bindGroupLayouts: [this.geometryLayouts.geometry] });
      this.pipes.geometryContacts = d.createComputePipeline({ label: 'geometryContacts', layout, compute: { module, entryPoint: 'geometryContacts' } });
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
    const d = this.device;
    const geometry = this.shader(this.geometryCode(this.capsuleShaders, this.heightfieldShaders, ...this.polyShapes(), true, this.compoundMeshes(this.geometryMeshes, this.heightfieldShaders, true), this.compoundHullShaders));
    const emit = this.shader(this.emitCode(true));
    const geometryContacts = d.createComputePipeline({ label: 'geometryContacts', layout: d.createPipelineLayout({ bindGroupLayouts: [this.geometryLayouts.geometry] }), compute: { module: geometry, entryPoint: 'geometryContacts' } });
    const emitStaged = d.createComputePipeline({ label: 'emitStaged', layout: d.createPipelineLayout({ bindGroupLayouts: [this.layouts.contacts] }), compute: { module: emit, entryPoint: 'emitStaged' } });
    Object.assign(this.pipes, { geometryContacts, emitStaged });
    this.compoundShaders = true;
  }

  /**
   * Hull parts collide as hulls (2026-12-04, ./wgsl-compound.ts): geometryContacts' compound variant with the hull
   * narrowphase, reading hull records from the geometry buffer it binds already (the layout is unchanged, so the bind
   * groups stand). Recompiled now if the compound variant is (made before it is adopted, so a throw leaves the stage as
   * it was); else recorded for useGeometry or useCompounds to include. Never undone.
   */
  useCompoundHulls(): void {
    if (this.compoundHullShaders) return;
    if (this.compoundShaders && this.geometryLayouts) {
      const d = this.device;
      const module = this.shader(this.geometryCode(this.capsuleShaders, this.heightfieldShaders, ...this.polyShapes(), true, this.compoundMeshes(), true));
      this.pipes.geometryContacts = d.createComputePipeline({ label: 'geometryContacts', layout: d.createPipelineLayout({ bindGroupLayouts: [this.geometryLayouts.geometry] }), compute: { module, entryPoint: 'geometryContacts' } });
    }
    this.compoundHullShaders = true;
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
  useHullNarrowphase(nativeSensors: boolean): void {
    if (this.hullShaders || this.customContacts) return;
    // The witness narrowphase of the hull module (if it is on) is made before anything is replaced
    const witnessNarrowphase = this.witness ? this.makeNarrowphase(this.contactsCode(true, nativeSensors, true)) : null;
    this.make(this.contactsCode(true, nativeSensors, false), [this.layouts.contacts], this.contactEntries);
    this.hullShaders = true;
    this.sensorContacts = nativeSensors;
    this.plainNarrowphase = this.pipes.narrowphase;
    this.witnessNarrowphase = witnessNarrowphase;
    if (witnessNarrowphase) this.pipes.narrowphase = witnessNarrowphase;
  }

  /**
   * The native-sensor narrowphase (on the contacts layout, the hull variant once hulls compiled),
   * sensor preparation, its layout and its two groups. Nothing is adopted: a throw leaves the
   * stage as it was, and useNativeSensorPipelines adopts them.
   */
  makeNativeSensorPipelines(): NativeSensorCollision {
    const d = this.device;
    const s = this.storage;
    const pipes: Record<string, GPUComputePipeline> = {};
    const make = (code: string, layouts: GPUBindGroupLayout[], entries: string[]) => {
      const module = this.shader(code);
      const layout = d.createPipelineLayout({ bindGroupLayouts: layouts });
      for (const entryPoint of entries) pipes[entryPoint] = d.createComputePipeline({ label: entryPoint, layout, compute: { module, entryPoint } });
    };
    make(this.contactsCode(this.hullShaders, true, false), [this.layouts.contacts], ['narrowphase']);
    const witnessNarrowphase = this.witness ? this.makeNarrowphase(this.contactsCode(this.hullShaders, true, true)) : null;
    const layout = sensorLayout(d);
    make(sensorPreparationWGSL, [layout], ['prepareSensors']);
    const groups = [0, 1].map(i => d.createBindGroup({ layout, entries: [s.paramsBuffer, s.bodyBuffer, s.auxBuffer, s.manifoldBuffers[i], s.counterBuffer, s.contactBuffers[i]].map((buffer, binding) => ({ binding, resource: { buffer } })) }));
    return { narrowphase: pipes.narrowphase, prepareSensors: pipes.prepareSensors, layout, groups, witnessNarrowphase };
  }

  useNativeSensorPipelines(native: NativeSensorCollision): void {
    this.plainNarrowphase = native.narrowphase;
    this.witnessNarrowphase = native.witnessNarrowphase;
    this.sensorContacts = true;
    this.pipes.narrowphase = native.witnessNarrowphase ?? native.narrowphase;
    this.pipes.prepareSensors = native.prepareSensors;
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
    // ccdSkipQuiet: the gated kernels' plain twins, dispatched beside CCD's (each returns on the other's steps)
    const twins = this.ccdSkipQuiet && this.ccdShaders && !s.backend ? this.refreshTwins() : null;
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
        this.run(pass, 'findPairs', G.broad, groups(N), twins);
        if (s.fixedLarge) this.run(pass, 'findFixedLarge', G.broad, groups(N), twins);
        const geometry = this.geometryShaders ? this.geometryGroups : null;
        if (this.geometryShaders && !geometry) throw new Error('CollisionStage3D: the geometry path is compiled but not bound (no staging buffer)');
        // Geometry pairs (the routing broadphase put them at the top): C_PAIRS kept below them, then
        // after the narrowphase their contacts, staged, then emitted as the narrowphase's are
        if (geometry) this.run(pass, 'geometryPairArgs', geometry.args, 1);
        this.run(pass, 'argsPairs', G.args, 1);
        this.runIndirect(pass, 'narrowphase', G.contacts[cur], IA_PAIRS, undefined, twins);
        if (geometry) {
          const gargs = store.geometryArgsBuffer!;
          this.runIndirect(pass, 'geometryContacts', geometry.geometry, 0, gargs, twins);
          this.run(pass, 'stagedArgs', geometry.args, 1);
          this.runIndirect(pass, 'emitStaged', geometry.emit[cur], 3, gargs);
        }
        this.mesh?.encode(pass, cur);
      }
    }
    this.run(pass, 'argsContacts', G.args, 1);
    if (s.prepareSensors) this.runIndirect(pass, 'prepareSensors', this.sensorGroups[cur], IA_CONTACTS);
  }

  /** Dispatch `name`'s pipeline; and its plain twin, with `twins` (ccdSkipQuiet), when it has one. */
  private run(pass: GPUComputePassEncoder, name: string, group: GPUBindGroup, x: number, twins: Record<string, GPUComputePipeline> | null = null): void {
    if (x <= 0) return;
    pass.setPipeline(this.pipes[name]);
    pass.setBindGroup(0, group);
    pass.dispatchWorkgroups(x);
    const twin = twins?.[name];
    if (twin) {
      pass.setPipeline(twin);
      pass.dispatchWorkgroups(x);
    }
  }

  private runIndirect(pass: GPUComputePassEncoder, name: string, group: GPUBindGroup, argsWord: number, args = this.storage.argsBuffer, twins: Record<string, GPUComputePipeline> | null = null): void {
    pass.setPipeline(this.pipes[name]);
    pass.setBindGroup(0, group);
    pass.dispatchWorkgroupsIndirect(args, argsWord * 4);
    const twin = twins?.[name];
    if (twin) {
      pass.setPipeline(twin);
      pass.dispatchWorkgroupsIndirect(args, argsWord * 4);
    }
  }
}

/** The sensor preparation's layout: params, bodies, aux, manifolds and counters read, contacts written. */
function sensorLayout(d: GPUDevice): GPUBindGroupLayout {
  const types: GPUBufferBindingType[] = ['uniform', 'read-only-storage', 'read-only-storage', 'read-only-storage', 'read-only-storage', 'storage'];
  return d.createBindGroupLayout({ label: 'sensor preparation', entries: types.map((type, binding) => ({ binding, visibility: GPUShaderStage.COMPUTE, buffer: { type } })) });
}
