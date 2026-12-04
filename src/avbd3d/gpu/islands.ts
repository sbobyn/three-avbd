// Island labels on the 3D GPU solver, an opt-in diagnostic (docs/SLEEPING_AND_DISPATCH_DESIGN.md
// §4.2 and §7 S1, STE-3332): each dynamic block slot is labelled with its island, the connected
// component of the graph whose edges are the step's constraints between two dynamic blocks (active
// joints, springs and distance elements from the joint table, and the step's contact manifolds).
// Fixed, kinematic and disabled slots join nothing and are labelled ISLAND_NONE.
//
// Union-find with atomic hooks (ECL-CC style), three dispatches at the end of a step:
//   islandInit     every slot its own parent (direct, over the block slots);
//   islandHook     one thread per constraint, joints then manifolds (indirect, IA_CONSTRAINTS, the
//                  arguments the dual uses): find both roots, hook the larger root under the
//                  smaller with a compare-and-swap, retry from the new roots when it lost a race;
//   islandFlatten  every slot its root (direct, over the block slots).
// A non-root's parent is always a smaller slot (hooks put the larger root under the smaller), so a
// root is its island's smallest slot whatever the thread order: labels are deterministic, and the
// number of passes does not depend on the island's diameter (a 1,000-link chain is one hook pass,
// as a pair is). Every value a non-root slot ever holds is one of its ancestors, and its ancestors'
// slots decrease towards the root, so path compression writes with atomicMin: a plain store could
// put back an older ancestor over a root another thread's flatten had just written (measured: a
// 1,000-link chain left a dozen slots one or two links short of their root).
//
// GpuSolver3D makes this stage only with GpuSolverOptions.islands; its layout and bind groups are
// its own (the topology and solve layouts are full at eight storage buffers), so a solver without
// it makes, compiles and encodes exactly what it did before.

import { WORKGROUP_SIZE, IA_CONSTRAINTS } from '../../core/gpu-layout.ts';
import { BODY_LIFECYCLE_WGSL, PRELUDE_3D } from './layout.ts';
import type { SolverStorage3D } from './solver-storage.ts';

/** The label of a slot in no island (fixed, kinematic, disabled, or an empty slot). */
export const ISLAND_NONE = 0xffffffff;

export const islandsWGSL = /* wgsl */ `
${PRELUDE_3D}
${BODY_LIFECYCLE_WGSL}
const ISLAND_NONE = ${ISLAND_NONE}u;

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> bodies: array<Body>;
@group(0) @binding(2) var<storage, read> joints: array<Joint>;
@group(0) @binding(3) var<storage, read> info: array<vec4i>;
@group(0) @binding(4) var<storage, read> manifolds: array<Manifold>;
@group(0) @binding(5) var<storage, read> counters: array<u32>;
// One word per body slot: its parent while hooking, its island (smallest slot) after islandFlatten,
// ISLAND_NONE when it is not a dynamic block. The last word counts hooks retried after a lost race.
@group(0) @binding(6) var<storage, read_write> labels: array<atomic<u32>>;

// The colouring adjacency's rules (layout.ts TOPOLOGY_ACCESSORS_3D: dynamicBody, jointActive)
fn islandBody(i: i32) -> bool {
  return i >= 0 && u32(i) < params.bodyCount && bodies[i].size.w > 0.0 && bodyEnabled(u32(i));
}

fn islandJoint(j: u32) -> bool {
  let k = joints[j];
  return info[j].x != T_NONE && (k.penLin.w != 0.0 || k.penAng.w != 0.0)
    && (info[j].y < 0 || bodyEnabled(u32(info[j].y))) && bodyEnabled(u32(info[j].z));
}

/** x's root, halving the path on the way (each visited slot skips to its grandparent, never back). */
fn findRoot(x: u32) -> u32 {
  var c = x;
  loop {
    let p = atomicLoad(&labels[c]);
    if (p == c) { return c; }
    let gp = atomicLoad(&labels[p]);
    if (gp == p) { return p; }
    atomicMin(&labels[c], gp);
    c = gp;
  }
}

fn unite(a: u32, b: u32) {
  var x = findRoot(a);
  var y = findRoot(b);
  loop {
    if (x == y) { return; }
    let hi = max(x, y);
    let lo = min(x, y);
    // Only a root points at itself, so this fails only if another thread hooked hi first
    // (or spuriously): retry from the roots as they are now
    if (atomicCompareExchangeWeak(&labels[hi], hi, lo).exchanged) { return; }
    atomicAdd(&labels[arrayLength(&labels) - 1u], 1u);
    x = findRoot(hi);
    y = findRoot(lo);
  }
}

@compute @workgroup_size(64)
fn islandInit(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x;
  if (i == 0u) { atomicStore(&labels[arrayLength(&labels) - 1u], 0u); }
  if (i >= params.bodyCount) { return; }
  atomicStore(&labels[i], select(ISLAND_NONE, i, islandBody(i32(i))));
}

@compute @workgroup_size(64)
fn islandHook(@builtin(global_invocation_id) gid: vec3u) {
  let id = gid.x;
  var e: vec2i;
  if (id < params.jointCount) {
    if (!islandJoint(id)) { return; }
    e = info[id].yz;
  } else {
    let m = id - params.jointCount;
    if (m >= min(counters[C_MANIFOLDS], params.manifoldCapacity)) { return; }
    e = vec2i(manifolds[m].ids.xy);
  }
  if (islandBody(e.x) && islandBody(e.y)) { unite(u32(e.x), u32(e.y)); }
}

@compute @workgroup_size(64)
fn islandFlatten(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x;
  if (i >= params.bodyCount || atomicLoad(&labels[i]) == ISLAND_NONE) { return; }
  atomicMin(&labels[i], findRoot(i));
}
`;

const ENTRIES = ['islandInit', 'islandHook', 'islandFlatten'] as const;

/** The island passes, their layout, bind groups and label buffer (body capacity + 1 words). */
export class IslandStage3D {
  readonly labelBuffer: GPUBuffer;
  private readonly layout: GPUBindGroupLayout;
  private readonly pipes = {} as Record<(typeof ENTRIES)[number], GPUComputePipeline>;
  /** One group per contact parity (the manifolds written this step are the parity's). */
  private groups: [GPUBindGroup, GPUBindGroup] | null = null;
  private readonly device: GPUDevice;
  private readonly storage: SolverStorage3D;

  constructor(device: GPUDevice, storage: SolverStorage3D, bodyCapacity: number) {
    this.device = device;
    this.storage = storage;
    const R: GPUBufferBindingType = 'read-only-storage';
    const types: GPUBufferBindingType[] = ['uniform', R, R, R, R, R, 'storage'];
    this.layout = device.createBindGroupLayout({
      label: 'islands 3d',
      entries: types.map((type, binding) => ({ binding, visibility: GPUShaderStage.COMPUTE, buffer: { type } })),
    });
    const module = device.createShaderModule({ label: 'islands 3d', code: islandsWGSL });
    const layout = device.createPipelineLayout({ bindGroupLayouts: [this.layout] });
    for (const entryPoint of ENTRIES) this.pipes[entryPoint] = device.createComputePipeline({ label: entryPoint, layout, compute: { module, entryPoint } });
    this.labelBuffer = device.createBuffer({ label: 'island labels', size: (bodyCapacity + 1) * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
  }

  /** The bind groups over the storage's current buffers, one per parity (made again when any is replaced). */
  bind(): void {
    const s = this.storage;
    this.groups = s.manifoldBuffers.map((manifolds) =>
      this.device.createBindGroup({
        layout: this.layout,
        entries: [s.paramsBuffer, s.bodyBuffer, s.jointBuffer, s.infoBuffer, manifolds, s.counterBuffer, this.labelBuffer].map((buffer, binding) => ({ binding, resource: { buffer } })),
      }),
    ) as [GPUBindGroup, GPUBindGroup];
  }

  /** The three passes over `blockSlots` slots and this step's constraints (IA_CONSTRAINTS, written by argsContacts). */
  encode(pass: GPUComputePassEncoder, parity: number, blockSlots: number): void {
    const group = this.groups![parity];
    const slots = Math.ceil(blockSlots / WORKGROUP_SIZE);
    pass.setPipeline(this.pipes.islandInit);
    pass.setBindGroup(0, group);
    pass.dispatchWorkgroups(Math.max(slots, 1));
    pass.setPipeline(this.pipes.islandHook);
    pass.setBindGroup(0, group);
    pass.dispatchWorkgroupsIndirect(this.storage.argsBuffer, IA_CONSTRAINTS * 4);
    if (slots === 0) return;
    pass.setPipeline(this.pipes.islandFlatten);
    pass.setBindGroup(0, group);
    pass.dispatchWorkgroups(slots);
  }

  destroy(): void {
    this.labelBuffer.destroy();
  }
}
