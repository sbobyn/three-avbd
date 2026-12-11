// The per-step topology stage of the GPU solvers (docs/SOLVER_SPLIT.md §5, PR 4): constraint
// adjacency (degree, scan, fill, sort), Jones-Plassmann colouring, the colour histogram, its
// scan, the colour starts and scatter, then the colour dispatch arguments. It owns the
// topology layout, pipelines and bind groups; the buffers and scans are the solver storage's,
// read at each bind and encode (adjacency and its scan are replaced as the solver grows).
//
// Dimension-neutral: the solver passes its kernels (makeTopologyWGSL over its own prelude and
// accessors) and any bindings past the shared eight. Both the 2D and 3D GPU solvers use it.

import { IA_CONTACTS, WORKGROUP_SIZE } from './gpu-layout.ts';
import type { PrefixScan } from './scan.ts';

const groups = (n: number): number => Math.ceil(n / WORKGROUP_SIZE);

/** What the stage takes from a solver's storage (SolverStorage2D and SolverStorage3D have every field). */
export interface TopologyStorage {
  readonly paramsBuffer: GPUBuffer;
  readonly bodyBuffer: GPUBuffer;
  readonly jointBuffer: GPUBuffer;
  readonly infoBuffer: GPUBuffer;
  readonly counterBuffer: GPUBuffer;
  readonly adjBuffer: GPUBuffer | null;
  readonly colorBuffer: GPUBuffer;
  readonly argsBuffer: GPUBuffer;
  readonly adjScan: PrefixScan | null;
  readonly colorHistScan: PrefixScan;
  readonly colorGroups: number;
}

export interface TopologyStageOptions {
  /** The layout's label. */
  label: string;
  /** The topology kernels (makeTopologyWGSL). */
  code: string;
  /** Binding types past the shared eight (params, bodies, joints, info, items, counters, adjacency, colours). */
  extra?: GPUBufferBindingType[];
  /** Dispatch the colour arguments before colorScatter rather than after it (2D: its args do not read what scatter writes). */
  argsBeforeScatter?: boolean;
}

const ENTRIES = [
  'degreeJoints', 'degreeContacts', 'fillJoints', 'fillContacts', 'sortAdjacency',
  'colorCompact', 'colorMark', 'colorRoundAB', 'colorRoundBA', 'colorCount', 'colorStarts', 'colorScatter',
] as const;
type Entry = (typeof ENTRIES)[number];

export class TopologyStage {
  readonly layout: GPUBindGroupLayout;
  private readonly pipes = {} as Record<Entry, GPUComputePipeline>;
  /**
   * @internal A second set of the kernels (compileAlternate), run instead while `useAlternate` (GpuSleepParams.watch,
   * STE-3332: the topology without sleep's variants while nothing is asleep). Absent: none, as before.
   */
  private alternatePipes: Record<Entry, GPUComputePipeline> | null = null;
  useAlternate = false;
  /** One group per contact parity (the items written this step are the parity's). */
  private groups!: [GPUBindGroup, GPUBindGroup];

  private readonly device: GPUDevice;
  private readonly storage: TopologyStorage;
  private readonly argsBeforeScatter: boolean;

  constructor(device: GPUDevice, storage: TopologyStorage, options: TopologyStageOptions) {
    this.device = device;
    this.storage = storage;
    this.argsBeforeScatter = options.argsBeforeScatter ?? false;
    const R: GPUBufferBindingType = 'read-only-storage';
    const W: GPUBufferBindingType = 'storage';
    const U: GPUBufferBindingType = 'uniform';
    const types = [U, R, R, R, R, W, W, W, ...(options.extra ?? [])];
    this.layout = device.createBindGroupLayout({
      label: options.label,
      entries: types.map((type, binding) => ({ binding, visibility: GPUShaderStage.COMPUTE, buffer: { type } })),
    });
    this.compile(options.code);
  }

  private compile(code: string, into: Record<Entry, GPUComputePipeline> = this.pipes): void {
    const module = this.device.createShaderModule({ code });
    const layout = this.device.createPipelineLayout({ bindGroupLayouts: [this.layout] });
    for (const entryPoint of ENTRIES) into[entryPoint] = this.device.createComputePipeline({ label: entryPoint, layout, compute: { module, entryPoint } });
  }

  /** @internal The alternate kernels (`alternatePipes`) from `code`, over the same bindings. */
  compileAlternate(code: string): void {
    const pipes = {} as Record<Entry, GPUComputePipeline>;
    this.compile(code, pipes);
    this.alternatePipes = pipes;
  }

  private pipe(name: Entry): GPUComputePipeline {
    return this.useAlternate && this.alternatePipes ? this.alternatePipes[name] : this.pipes[name];
  }

  /**
   * The pipelines again from `code`, a variant of the kernels over the same bindings (3D bending's
   * four-endpoint adjacency, avbd3d/gpu/wgsl-bending.ts): the layout and bind groups stay.
   */
  recompile(code: string, alternate?: string): void {
    this.compile(code);
    if (alternate !== undefined && this.alternatePipes) this.compileAlternate(alternate);
  }

  /**
   * The bind groups over the storage's current buffers, one per parity: `items[i]` are the
   * constraint records after the joints (binding 4) and `extra[i]` the bindings past eight.
   */
  bind(items: [GPUBuffer, GPUBuffer], extra: [GPUBuffer[], GPUBuffer[]] = [[], []]): void {
    const s = this.storage;
    this.groups = items.map((item, i) =>
      this.device.createBindGroup({
        layout: this.layout,
        entries: [s.paramsBuffer, s.bodyBuffer, s.jointBuffer, s.infoBuffer, item, s.counterBuffer, s.adjBuffer!, s.colorBuffer, ...extra[i]].map((buffer, binding) => ({ binding, resource: { buffer } })),
      }),
    ) as [GPUBindGroup, GPUBindGroup];
  }

  /** Per-body constraint lists: degree, scan, fill, sort. The adjacency head is cleared by the caller. */
  encodeAdjacency(pass: GPUComputePassEncoder, parity: number, jointCount: number, bodyCount: number): void {
    const group = this.groups[parity];
    this.run(pass, 'degreeJoints', group, groups(jointCount));
    this.runIndirect(pass, 'degreeContacts', group, IA_CONTACTS);
    this.storage.adjScan!.encode(pass);
    this.run(pass, 'fillJoints', group, groups(jointCount));
    this.runIndirect(pass, 'fillContacts', group, IA_CONTACTS);
    this.run(pass, 'sortAdjacency', group, groups(bodyCount));
  }

  /**
   * Colouring (skipped when `fixedColors`: the host uploaded them) over `rounds` Jones-Plassmann
   * rounds, the colour buckets, then the colour dispatch arguments with `args` (argsColors) and
   * `argsGroup`: the args module is the solver's, shared with collision. Positional, so a step
   * allocates nothing here.
   */
  encodeColoring(pass: GPUComputePassEncoder, parity: number, bodyCount: number, fixedColors: boolean, rounds: number, args: GPUComputePipeline, argsGroup: GPUBindGroup): void {
    const group = this.groups[parity];
    if (!fixedColors) {
      this.run(pass, 'colorCompact', group, groups(bodyCount));
      this.run(pass, 'colorMark', group, groups(bodyCount));
      for (let r = 0; r < rounds; r++) this.run(pass, r % 2 === 0 ? 'colorRoundAB' : 'colorRoundBA', group, groups(bodyCount));
    }
    this.run(pass, 'colorCount', group, this.storage.colorGroups);
    this.storage.colorHistScan.encode(pass);
    this.run(pass, 'colorStarts', group, 1);
    if (this.argsBeforeScatter) this.encodeArgs(pass, args, argsGroup);
    this.run(pass, 'colorScatter', group, this.storage.colorGroups);
    if (!this.argsBeforeScatter) this.encodeArgs(pass, args, argsGroup);
  }

  private encodeArgs(pass: GPUComputePassEncoder, args: GPUComputePipeline, argsGroup: GPUBindGroup): void {
    pass.setPipeline(args);
    pass.setBindGroup(0, argsGroup);
    pass.dispatchWorkgroups(1);
  }

  private run(pass: GPUComputePassEncoder, name: Entry, group: GPUBindGroup, x: number): void {
    if (x <= 0) return;
    pass.setPipeline(this.pipe(name));
    pass.setBindGroup(0, group);
    pass.dispatchWorkgroups(x);
  }

  private runIndirect(pass: GPUComputePassEncoder, name: Entry, group: GPUBindGroup, argsWord: number): void {
    pass.setPipeline(this.pipe(name));
    pass.setBindGroup(0, group);
    pass.dispatchWorkgroupsIndirect(this.storage.argsBuffer, argsWord * 4);
  }
}
