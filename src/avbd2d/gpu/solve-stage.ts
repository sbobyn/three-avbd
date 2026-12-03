// The 2D solver's solve stage (docs/SOLVER_SPLIT.md §5, PR 7 part 2), in the shape of the 3D one
// (../../avbd3d/gpu/solve-stage.ts): the joint and body warm starts, the per-colour primal passes,
// the dual, the velocity update and the post-stabilization stick refresh. It owns the solve and
// pass-constant layouts, the pipelines, the per-parity solve bind groups and the pass-constant
// group and uploads; the buffers are the solver storage's, read at each bind and encode.

import { IA_COLOR, IA_CONSTRAINTS, IA_CONTACTS, PASS_STRIDE, WORKGROUP_SIZE } from './layout.ts';
import { solveWGSL } from './wgsl-solve.ts';

const groups = (n: number): number => Math.ceil(n / WORKGROUP_SIZE);

/** What the stage takes from a solver's storage (SolverStorage2D has every field). */
export interface SolveStorage2D {
  readonly paramsBuffer: GPUBuffer;
  readonly bodyBuffer: GPUBuffer;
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

/** The host scalars one step's solve is encoded from (the solver builds one record per step). */
export interface SolveInput2D {
  /** The contact parity this step writes: selects the solve group. */
  parity: number;
  bodyCount: number;
  /** Records in the joint table. */
  jointCount: number;
  iterations: number;
  colorCap: number;
  /** The alpha of the iterations (and of the post-stabilization iteration, which uses 0). */
  alpha: number;
  /** One more primal pass after the iterations, with alpha 0, then the stick refresh. */
  postStabilize: boolean;
  /** Primal dispatch: every body, skipping those of other colours (else the colour's bodies, compact). */
  primalScan: boolean;
}

export class SolveStage2D {
  readonly solveLayout: GPUBindGroupLayout;
  readonly passLayout: GPUBindGroupLayout;
  private readonly pipes: Record<string, GPUComputePipeline> = {};

  /** One group per contact parity (the contacts written this step are the parity's). */
  groups!: [GPUBindGroup, GPUBindGroup];
  private passGroup: GPUBindGroup | null = null;
  // A step's uploads are written into these and copied out by writeBuffer, so it allocates none
  private passData = new ArrayBuffer(0);
  private passU32 = new Uint32Array(0);
  private passF32 = new Float32Array(0);
  /** The pass-constant bind group's one dynamic offset */
  private readonly passOffset = new Uint32Array(1);

  private readonly device: GPUDevice;
  private readonly storage: SolveStorage2D;

  constructor(device: GPUDevice, storage: SolveStorage2D) {
    this.device = device;
    this.storage = storage;
    const R: GPUBufferBindingType = 'read-only-storage';
    const W: GPUBufferBindingType = 'storage';
    const U: GPUBufferBindingType = 'uniform';
    this.solveLayout = device.createBindGroupLayout({
      label: 'solve',
      entries: [U, W, W, R, W, R, R, R].map((type, binding) => ({ binding, visibility: GPUShaderStage.COMPUTE, buffer: { type } })),
    });
    this.passLayout = device.createBindGroupLayout({
      label: 'pass',
      entries: [{ binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform', hasDynamicOffset: true, minBindingSize: 16 } }],
    });
    const module = device.createShaderModule({ code: solveWGSL });
    const layout = device.createPipelineLayout({ bindGroupLayouts: [this.solveLayout, this.passLayout] });
    for (const entryPoint of ['warmStartJoints', 'warmStartBodies', 'primal', 'primalScan', 'dual', 'refreshStick', 'updateVelocities']) {
      this.pipes[entryPoint] = device.createComputePipeline({ label: entryPoint, layout, compute: { module, entryPoint } });
    }
  }

  /** The solve groups over the storage's current buffers: `contacts[i]` is parity i's. */
  bind(contacts: [GPUBuffer, GPUBuffer]): void {
    const s = this.storage;
    this.groups = contacts.map((c) =>
      this.device.createBindGroup({
        layout: this.solveLayout,
        entries: [s.paramsBuffer, s.bodyBuffer, s.jointBuffer, s.infoBuffer, c, s.adjBuffer!, s.colorBuffer, s.counterBuffer].map((buffer, binding) => ({ binding, resource: { buffer } })),
      }),
    ) as [GPUBindGroup, GPUBindGroup];
  }

  /**
   * Pass constants: per iteration, one entry per colour (primal), then one for the duals. The
   * alpha is 1 for the first `iterations` iterations and 0 after them with post-stabilization,
   * else `alpha` throughout.
   */
  writePassConstants(s: SolveInput2D): void {
    const totalIterations = s.iterations + (s.postStabilize ? 1 : 0);
    const perIteration = s.colorCap + 1;
    const entries = totalIterations * perIteration;
    if (entries > this.storage.passEntries || !this.passGroup) {
      this.storage.allocatePass(entries);
      this.passGroup = this.device.createBindGroup({ layout: this.passLayout, entries: [{ binding: 0, resource: { buffer: this.storage.passBuffer!, size: 16 } }] });
    }
    const bytes = entries * PASS_STRIDE;
    if (bytes > this.passData.byteLength) {
      this.passData = new ArrayBuffer(bytes);
      this.passU32 = new Uint32Array(this.passData);
      this.passF32 = new Float32Array(this.passData);
    }
    // Every entry uploaded is rewritten, and only its first two words are ever set
    const u32 = this.passU32;
    const f32 = this.passF32;
    for (let it = 0; it < totalIterations; it++) {
      const a = s.postStabilize ? (it < s.iterations ? 1 : 0) : s.alpha;
      for (let col = 0; col <= s.colorCap; col++) {
        const w = ((it * perIteration + col) * PASS_STRIDE) / 4;
        u32[w] = col;
        f32[w + 1] = a;
      }
    }
    this.device.queue.writeBuffer(this.storage.passBuffer!, 0, this.passData, 0, bytes);
  }

  /** Bind pass-constant entry `entry` (group 1 at a dynamic offset). */
  private setPass(pass: GPUComputePassEncoder, entry: number): void {
    this.passOffset[0] = entry * PASS_STRIDE;
    pass.setBindGroup(1, this.passGroup!, this.passOffset, 0, 1);
  }

  /** The whole solve: the warm starts, per iteration the primal per colour and the dual, the velocity update and the stick refresh. */
  encode(pass: GPUComputePassEncoder, s: SolveInput2D): void {
    const totalIterations = s.iterations + (s.postStabilize ? 1 : 0);
    const perIteration = s.colorCap + 1;
    pass.setBindGroup(0, this.groups[s.parity]);
    this.setPass(pass, 0);
    if (s.jointCount > 0) {
      pass.setPipeline(this.pipes.warmStartJoints);
      pass.dispatchWorkgroups(groups(s.jointCount));
    }
    pass.setPipeline(this.pipes.warmStartBodies);
    pass.dispatchWorkgroups(groups(s.bodyCount));
    for (let it = 0; it < totalIterations; it++) {
      pass.setPipeline(s.primalScan ? this.pipes.primalScan : this.pipes.primal);
      for (let col = 0; col < s.colorCap; col++) {
        this.setPass(pass, it * perIteration + col);
        if (s.primalScan) pass.dispatchWorkgroups(groups(s.bodyCount));
        else pass.dispatchWorkgroupsIndirect(this.storage.argsBuffer, (IA_COLOR + 3 * col) * 4);
      }
      if (it < s.iterations) {
        // One dual pass over joints and contacts together
        this.setPass(pass, it * perIteration + s.colorCap);
        pass.setPipeline(this.pipes.dual);
        pass.dispatchWorkgroupsIndirect(this.storage.argsBuffer, IA_CONSTRAINTS * 4);
      }
      if (it === s.iterations - 1) {
        pass.setPipeline(this.pipes.updateVelocities);
        pass.dispatchWorkgroups(groups(s.bodyCount));
      }
    }
    if (s.postStabilize) {
      pass.setPipeline(this.pipes.refreshStick);
      pass.dispatchWorkgroupsIndirect(this.storage.argsBuffer, IA_CONTACTS * 4);
    }
  }
}
