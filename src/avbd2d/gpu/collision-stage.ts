// The 2D solver's collision stage (docs/SOLVER_SPLIT.md §5, PR 7 part 3), in the shape of the 3D
// one (../../avbd3d/gpu/collision-stage.ts): the frame reset, the previous contacts into the hash
// table, the grid broadphase, the narrowphase with its warm start and the contact dispatch
// arguments. It owns the broadphase, contacts and args layouts, their pipelines, the bind groups
// and the encoding; the buffers and the grid scan are the solver storage's, read at each bind and
// encode (contacts and pairs are replaced as they grow, the groups remade from `bind`).
//
// The args module (`argsPrev`, `argsPairs`, `argsContacts`, and `argsColors` for the topology
// stage) lives here, since collision dispatches three of its four kernels.

import type { PrefixScan } from '../../core/scan.ts';
import { argsWGSL, IA_PAIRS, IA_PREV, WORKGROUP_SIZE } from './layout.ts';
import { broadphaseWGSL, contactsWGSL } from './wgsl-collision.ts';

const groups = (n: number): number => Math.ceil(n / WORKGROUP_SIZE);

/** What the stage takes from a solver's storage (SolverStorage2D has every field). */
export interface CollisionStorage2D {
  readonly paramsBuffer: GPUBuffer;
  readonly bodyBuffer: GPUBuffer;
  readonly gridBuffer: GPUBuffer;
  readonly counterBuffer: GPUBuffer;
  readonly colorBuffer: GPUBuffer;
  readonly argsBuffer: GPUBuffer;
  readonly jointBuffer: GPUBuffer;
  readonly staticBuffer: GPUBuffer | null;
  readonly pairBuffer: GPUBuffer;
  readonly tableBuffer: GPUBuffer;
  readonly contactBuffers: [GPUBuffer, GPUBuffer];
  readonly gridScan: PrefixScan;
}

/** The host scalars one step's collision is encoded from (the solver builds one record per step). */
export interface CollisionInput2D {
  /** The contact parity this step writes. */
  parity: number;
  /** Bodies dispatched. */
  bodyCount: number;
}

export class CollisionStage2D {
  readonly layouts: Record<'broad' | 'contacts' | 'args', GPUBindGroupLayout>;
  private readonly pipes: Record<string, GPUComputePipeline> = {};
  private groups!: {
    broad: GPUBindGroup;
    contacts: [GPUBindGroup, GPUBindGroup];
    args: GPUBindGroup;
  };

  private readonly device: GPUDevice;
  private readonly storage: CollisionStorage2D;

  constructor(device: GPUDevice, storage: CollisionStorage2D) {
    this.device = device;
    this.storage = storage;
    const layout = (label: string, types: GPUBufferBindingType[]) =>
      device.createBindGroupLayout({
        label,
        entries: types.map((type, binding) => ({ binding, visibility: GPUShaderStage.COMPUTE, buffer: { type } })),
      });
    const R: GPUBufferBindingType = 'read-only-storage';
    const W: GPUBufferBindingType = 'storage';
    const U: GPUBufferBindingType = 'uniform';
    const L = (this.layouts = {
      broad: layout('broadphase', [U, R, W, W, W, R, R]),
      contacts: layout('contacts', [U, R, R, W, R, W, W]),
      args: layout('args', [U, R, R, W]),
    });
    this.make(broadphaseWGSL, [L.broad], ['beginFrame', 'gridCount', 'gridScatter', 'findPairs']);
    this.make(contactsWGSL, [L.contacts], ['hashInsert', 'narrowphase']);
    this.make(argsWGSL, [L.args], ['argsPrev', 'argsPairs', 'argsContacts', 'argsColors']);
  }

  private make(code: string, layouts: GPUBindGroupLayout[], entries: string[]): void {
    const d = this.device;
    const module = d.createShaderModule({ code });
    const layout = d.createPipelineLayout({ bindGroupLayouts: layouts });
    for (const entryPoint of entries) this.pipes[entryPoint] = d.createComputePipeline({ label: entryPoint, layout, compute: { module, entryPoint } });
  }

  /** The kernel that writes the colour dispatch arguments, for the topology stage (read each step). */
  get argsColors(): GPUComputePipeline {
    return this.pipes.argsColors;
  }

  /** The args group, for the topology stage's argsColors dispatch. */
  get argsGroup(): GPUBindGroup {
    return this.groups.args;
  }

  /** The groups over the storage's current buffers (pairs, contacts, statics and joints are replaced as they grow). */
  bind(): void {
    const s = this.storage;
    const group = (layout: GPUBindGroupLayout, buffers: GPUBuffer[]) =>
      this.device.createBindGroup({ layout, entries: buffers.map((buffer, binding) => ({ binding, resource: { buffer } })) });
    const P = s.paramsBuffer;
    const [c0, c1] = s.contactBuffers;
    this.groups = {
      broad: group(this.layouts.broad, [P, s.bodyBuffer, s.gridBuffer, s.pairBuffer, s.counterBuffer, s.staticBuffer!, s.jointBuffer]),
      contacts: [
        group(this.layouts.contacts, [P, s.bodyBuffer, s.pairBuffer, c0, c1, s.tableBuffer, s.counterBuffer]),
        group(this.layouts.contacts, [P, s.bodyBuffer, s.pairBuffer, c1, c0, s.tableBuffer, s.counterBuffer]),
      ],
      args: group(this.layouts.args, [P, s.counterBuffer, s.colorBuffer, s.argsBuffer]),
    };
  }

  /** The whole collision phase: previous contacts into the hash table, grid, pairs, narrowphase, contact arguments. */
  encode(pass: GPUComputePassEncoder, s: CollisionInput2D): void {
    const G = this.groups;
    const N = s.bodyCount;
    this.run(pass, 'beginFrame', G.broad, 1);
    this.run(pass, 'argsPrev', G.args, 1);
    this.runIndirect(pass, 'hashInsert', G.contacts[s.parity], IA_PREV);
    this.run(pass, 'gridCount', G.broad, groups(N));
    this.storage.gridScan.encode(pass);
    this.run(pass, 'gridScatter', G.broad, groups(N));
    this.run(pass, 'findPairs', G.broad, groups(N));
    this.run(pass, 'argsPairs', G.args, 1);
    this.runIndirect(pass, 'narrowphase', G.contacts[s.parity], IA_PAIRS);
    this.run(pass, 'argsContacts', G.args, 1);
  }

  private run(pass: GPUComputePassEncoder, name: string, group: GPUBindGroup, x: number): void {
    if (x <= 0) return;
    pass.setPipeline(this.pipes[name]);
    pass.setBindGroup(0, group);
    pass.dispatchWorkgroups(x);
  }

  private runIndirect(pass: GPUComputePassEncoder, name: string, group: GPUBindGroup, argsWord: number): void {
    pass.setPipeline(this.pipes[name]);
    pass.setBindGroup(0, group);
    pass.dispatchWorkgroupsIndirect(this.storage.argsBuffer, argsWord * 4);
  }
}
