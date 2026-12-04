// The 3D solver's solve stage (docs/SOLVER_SPLIT.md §5, PR 5): the joint and body warm starts,
// the world-anchor preparation, the per-colour primal passes (and the sparse tail), the dual and
// the velocity update. It owns the solve, integrate and pass-constant layouts, the pipelines, the
// per-parity solve bind groups, the integrate group and the pass-constant group and uploads; the
// buffers are the solver storage's, read at each bind and encode.
//
// Two lists keep it open to new block kinds (docs/DEFORMABLES_DESIGN.md §6): the pre-passes, each
// with its own pipeline, layout and group, encoded in list order before the iterations, and the
// primal passes, each with its own pipeline and indirect-argument slot, dispatched per colour.

import { ARGS_WORDS, IA_COLOR, IA_CONSTRAINTS, PASS_STRIDE, WORKGROUP_SIZE } from '../../core/gpu-layout.ts';
import { BODY_AUX_BINDING, IA_PCOLOR, SPARSE_COLOR_START } from './layout.ts';
import { worldAnchorPolicyWGSL } from './wgsl-world-anchor-policy.ts';
import { nativeSensorSolveWGSL, solveWGSLFor, type DistanceCode } from './wgsl-solve.ts';
import { makeParticleSolveWGSL } from './wgsl-particles.ts';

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
  colorCap: number;
  /** Whether the colours from SPARSE_COLOR_START on run in the serial tail. */
  sparseTail: boolean;
  /** Whether a dynamic body holds a live world anchor (the preparation pass runs). */
  liveWorldAnchors: boolean;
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
}

/** The native-sensor solve pipelines (makeNativeSensorPipelines); primalParticles only in a particle solver. */
export interface NativeSensorSolve {
  primal: GPUComputePipeline;
  dual: GPUComputePipeline;
  primalSparse: GPUComputePipeline;
  primalParticles?: GPUComputePipeline;
}

export interface SolveStageOptions {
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
  /** `code` is the sensor proof's: primalParticles skips the contacts it marks as well. */
  sensorProof?: boolean;
}

export class SolveStage3D {
  readonly solveLayout: GPUBindGroupLayout;
  /** warmStartBodies only: params, bodies and the aux record (two storage buffers, not nine). */
  readonly integrateLayout: GPUBindGroupLayout;
  readonly passLayout: GPUBindGroupLayout;
  /** warmStartBodies' group 0, made once; null when a custom solve module keeps the full layout. */
  readonly integrateGroup: GPUBindGroup | null = null;
  /** Before the iterations, in order. A pass added at the front needs no change to the encoding. */
  readonly prePasses: PrePass[];
  /** Per colour in each iteration, in order. */
  readonly primalPasses: PrimalPass[];
  private primalSparse: GPUComputePipeline | null = null;
  private dual: GPUComputePipeline;
  private updateVelocities: GPUComputePipeline;

  /** One group per contact parity (the contacts and manifolds written this step are the parity's). */
  groups!: [GPUBindGroup, GPUBindGroup];
  private passGroup: GPUBindGroup | null = null;
  private passAlpha = NaN;
  private passData = new ArrayBuffer(0);
  private passU32 = new Uint32Array(0);
  private passF32 = new Float32Array(0);
  /** The pass-constant bind group's one dynamic offset */
  private readonly passOffset = new Uint32Array(1);

  private readonly device: GPUDevice;
  private readonly storage: SolveStorage;
  private readonly distance: DistanceCode;
  private hinge: boolean;
  private readonly particles: boolean;
  /** The solve kernels are a caller's module (SolveStageOptions.custom). */
  readonly custom: boolean;

  constructor(device: GPUDevice, storage: SolveStorage, options: SolveStageOptions) {
    this.device = device;
    this.storage = storage;
    this.distance = options.distance ?? 'none';
    this.hinge = options.hinge ?? false;
    this.particles = options.particles ?? false;
    this.custom = options.custom;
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
    const pipes: Record<string, GPUComputePipeline> = {};
    const make = (layouts: GPUBindGroupLayout[], entries: string[], module: GPUShaderModule) => {
      const pipelineLayout = device.createPipelineLayout({ bindGroupLayouts: layouts });
      for (const entryPoint of entries) pipes[entryPoint] = device.createComputePipeline({ label: entryPoint, layout: pipelineLayout, compute: { module, entryPoint } });
    };
    const module = device.createShaderModule({ code: options.code });
    make([this.solveLayout, this.passLayout], ['warmStartJoints', ...(integrate ? [] : ['warmStartBodies']), 'primal', 'dual', 'updateVelocities', ...(!options.custom ? ['primalSparse'] : [])], module);
    if (integrate) {
      make([this.integrateLayout, this.passLayout], ['warmStartBodies'], module);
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
    this.dual = pipes.dual;
    this.updateVelocities = pipes.updateVelocities;
    this.primalSparse = pipes.primalSparse ?? null;
    this.primalPasses = [{ pipeline: pipes.primal, argsSlot: IA_COLOR }];
    if (options.particles) {
      if (options.custom) throw new Error('SolveStage3D: a custom solve module has no primalParticles');
      make([this.solveLayout, this.passLayout], ['primalParticles'], device.createShaderModule({ code: makeParticleSolveWGSL(options.sensorProof ?? false) }));
      this.primalPasses.push({ pipeline: pipes.primalParticles, argsSlot: IA_PCOLOR });
    }
    this.prePasses = [
      { label: 'warmStartJoints', pipeline: pipes.warmStartJoints, layout: this.solveLayout, group: null, rebind: false, workgroups: (s) => (s.jointCount > 0 ? groups(s.jointCount) : null) },
      // Made when the first world anchor arrives (prepareWorldAnchors)
      { label: 'prepareWorldAnchors', pipeline: null, layout: this.solveLayout, group: null, rebind: false, workgroups: (s) => (s.liveWorldAnchors ? groups(s.jointCount) : null) },
      { label: 'warmStartBodies', pipeline: pipes.warmStartBodies, layout: integrate ? this.integrateLayout : this.solveLayout, group: this.integrateGroup, rebind: true, workgroups: (s) => groups(s.bodyCount) },
    ];
  }

  /** The world-anchor preparation's pipeline (null until prepareWorldAnchors). */
  get worldAnchorPipeline(): GPUComputePipeline | null {
    return this.prePasses.find((p) => p.label === 'prepareWorldAnchors')!.pipeline;
  }

  /** Make the world-anchor preparation, on the solve layout, once; a failure leaves nothing made. */
  prepareWorldAnchors(): void {
    const pass = this.prePasses.find((p) => p.label === 'prepareWorldAnchors')!;
    if (pass.pipeline) return;
    const module = this.device.createShaderModule({ code: worldAnchorPolicyWGSL });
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
    const module = d.createShaderModule({ code: this.distance === 'none' && !this.hinge ? nativeSensorSolveWGSL : solveWGSLFor(this.distance, this.hinge, true) });
    const layout = d.createPipelineLayout({ bindGroupLayouts: [this.solveLayout, this.passLayout] });
    const make = (entryPoint: string, m = module) => d.createComputePipeline({ label: entryPoint, layout, compute: { module: m, entryPoint } });
    const pipes: NativeSensorSolve = { primal: make('primal'), dual: make('dual'), primalSparse: make('primalSparse') };
    if (this.particles) pipes.primalParticles = make('primalParticles', d.createShaderModule({ code: makeParticleSolveWGSL(true) }));
    return pipes;
  }

  /**
   * Switch the built-in solve kernels to `code` (the same layouts and groups), with `hinge` saying
   * whether it holds the hinge rows: GpuSolver3D.enableHinges. With `native` (native sensors on) the
   * native-sensor variants are remade from the new code too. Every pipeline is made before any is
   * adopted, so a failure leaves the stage as it was. Not for a custom solve module.
   */
  recompile(code: string, hinge: boolean, native: boolean): void {
    if (this.custom) throw new Error('SolveStage3D: a custom solve module is not recompiled');
    const d = this.device;
    const module = d.createShaderModule({ code });
    const solveLayout = d.createPipelineLayout({ bindGroupLayouts: [this.solveLayout, this.passLayout] });
    const integrateLayout = d.createPipelineLayout({ bindGroupLayouts: [this.integrateLayout, this.passLayout] });
    const make = (layout: GPUPipelineLayout, entryPoint: string) => d.createComputePipeline({ label: entryPoint, layout, compute: { module, entryPoint } });
    const warmStartJoints = make(solveLayout, 'warmStartJoints');
    const primal = make(solveLayout, 'primal');
    const dual = make(solveLayout, 'dual');
    const updateVelocities = make(solveLayout, 'updateVelocities');
    const primalSparse = make(solveLayout, 'primalSparse');
    const warmStartBodies = make(integrateLayout, 'warmStartBodies');
    const was = this.hinge;
    this.hinge = hinge;
    let pipes: NativeSensorSolve | null = null;
    try {
      if (native) pipes = this.makeNativeSensorPipelines();
    } finally {
      if (native && !pipes) this.hinge = was;
    }
    this.prePasses.find((p) => p.label === 'warmStartJoints')!.pipeline = warmStartJoints;
    this.prePasses.find((p) => p.label === 'warmStartBodies')!.pipeline = warmStartBodies;
    this.primalPasses[0] = { pipeline: primal, argsSlot: IA_COLOR };
    this.dual = dual;
    this.updateVelocities = updateVelocities;
    this.primalSparse = primalSparse;
    if (pipes) this.useNativeSensorPipelines(pipes);
  }

  useNativeSensorPipelines(pipes: NativeSensorSolve): void {
    this.primalPasses[0] = { pipeline: pipes.primal, argsSlot: IA_COLOR };
    if (pipes.primalParticles) this.primalPasses[1] = { pipeline: pipes.primalParticles, argsSlot: IA_PCOLOR };
    this.dual = pipes.dual;
    this.primalSparse = pipes.primalSparse;
  }

  /** The solve groups over the storage's current buffers: `contacts[i]` and `manifolds[i]` are parity i's. */
  bind(contacts: [GPUBuffer, GPUBuffer], manifolds: [GPUBuffer, GPUBuffer]): void {
    const s = this.storage;
    this.groups = [0, 1].map((i) =>
      this.device.createBindGroup({
        layout: this.solveLayout,
        entries: [s.paramsBuffer, s.bodyBuffer, s.jointBuffer, s.infoBuffer, contacts[i], s.adjBuffer!, s.colorBuffer, s.counterBuffer, manifolds[i]].map((buffer, binding) => ({ binding, resource: { buffer } })),
      }),
    ) as [GPUBindGroup, GPUBindGroup];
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

  /** One entry per colour, shared by every iteration (all use the same alpha). */
  writePassConstants(alpha: number, colorCap: number): void {
    const entries = colorCap + 1;
    if (entries > this.storage.passEntries || !this.passGroup) {
      this.storage.allocatePass(entries);
      this.passAlpha = NaN;
      this.passGroup = this.makePassGroup();
    }
    if (this.passAlpha === alpha) return;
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
    }
    this.device.queue.writeBuffer(this.storage.passBuffer!, 0, this.passData, 0, bytes);
    this.passAlpha = alpha;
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
        if (p.group) pass.setBindGroup(0, p.group);
        this.setPass(pass, 0);
      }
      pass.dispatchWorkgroups(x);
      if (p.rebind) {
        pass.setBindGroup(0, solveGroup);
        this.setPass(pass, 0);
      }
    }
    const dense = s.sparseTail ? SPARSE_COLOR_START : s.colorCap;
    const primals = this.primalPasses;
    for (let it = 0; it < s.iterations; it++) {
      let bound = primals[0].pipeline;
      pass.setPipeline(bound);
      for (let col = 0; col < dense; col++) {
        this.setPass(pass, col);
        for (const primal of primals) {
          if (primal.pipeline !== bound) {
            bound = primal.pipeline;
            pass.setPipeline(bound);
          }
          pass.dispatchWorkgroupsIndirect(this.storage.argsBuffer, (primal.argsSlot + 3 * col) * 4);
        }
      }
      if (s.sparseTail) {
        pass.setPipeline(this.primalSparse!);
        pass.dispatchWorkgroupsIndirect(this.storage.argsBuffer, ARGS_WORDS * 4);
        // The tail is rigid-only: the other kinds' parts of its colours follow, colour by colour
        for (let col = SPARSE_COLOR_START; primals.length > 1 && col < s.colorCap; col++) {
          this.setPass(pass, col);
          for (let p = 1; p < primals.length; p++) {
            pass.setPipeline(primals[p].pipeline);
            pass.dispatchWorkgroupsIndirect(this.storage.argsBuffer, (primals[p].argsSlot + 3 * col) * 4);
          }
        }
      }
      this.setPass(pass, s.colorCap);
      pass.setPipeline(this.dual);
      pass.dispatchWorkgroupsIndirect(this.storage.argsBuffer, IA_CONSTRAINTS * 4);
    }
    pass.setPipeline(this.updateVelocities);
    pass.dispatchWorkgroups(groups(s.bodyCount));
  }

  /** Forget what a failed or destroyed solver must not reuse: the lazily made world-anchor pipeline. */
  release(): void {
    this.prePasses.find((p) => p.label === 'prepareWorldAnchors')!.pipeline = null;
  }
}
