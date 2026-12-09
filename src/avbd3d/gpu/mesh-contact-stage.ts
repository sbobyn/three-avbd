// The vertex–triangle self-contact passes of a solver given mesh contact (GpuSolver3D.setMeshContact; STE-3691 S1,
// ./wgsl-mesh-contact.ts): the mesh buffer, the candidate layout and pipelines, meshContacts on the collision
// stage's contacts layout, and the three dispatches CollisionStage3D.encode runs after the narrowphase. A solver
// without mesh contact makes none of it.

import { WORKGROUP_SIZE } from '../../core/gpu-layout.ts';
import {
  H_CAPACITY, H_DROPPED, H_END, H_FIRST, H_LISTED, H_MESHES, H_SLOT_SCANS, H_TAU_MAX, H_TRIANGLE_OFFSET, H_TRIANGLES,
  MESH_CANDIDATES_WGSL, MESH_CONTACT_GROUPS, MESH_HEADER_WORDS, MESH_RANGE_WORDS, MESH_TRIANGLE_WORDS, meshContactsWGSL,
} from './wgsl-mesh-contact.ts';

/** The most bytes any buffer a mesh contact pass binds may hold (STE-3691 D3: asserted at every bind). */
export const MESH_BINDING_LIMIT = 128 * 1024 * 1024;

/** One mesh: body slots [first, first + count), its thickness, and its triangles as body-slot triples. */
export interface MeshContactMesh {
  first: number;
  count: number;
  thickness: number;
  triangles: ArrayLike<number>;
}

/** What the stage binds of the solver's storage (read at each bind: pairs, contacts and manifolds are replaced as they grow). */
export interface MeshContactStorage {
  readonly paramsBuffer: GPUBuffer;
  readonly bodyBuffer: GPUBuffer;
  readonly gridBuffer: GPUBuffer;
  readonly pairBuffer: GPUBuffer;
  readonly tableBuffer: GPUBuffer;
  readonly counterBuffer: GPUBuffer;
  readonly contactBuffers: [GPUBuffer, GPUBuffer];
  readonly manifoldBuffers: [GPUBuffer, GPUBuffer];
}

/** Cumulative mesh contact counts since setMeshContact (readMeshContactCounters). */
export interface MeshContactCounters {
  /** Candidates listed (vertex within a triangle's thickness plus pad). */
  listed: number;
  /** Candidates past the capacity, dropped. */
  dropped: number;
  /** Triangles that looped over the mesh particle slots instead of the grid's cells (a box over more cells than slots, or than MESH_CELL_CAP). */
  slotScans: number;
}

const groups = (n: number): number => Math.ceil(n / WORKGROUP_SIZE);

export class MeshContactStage3D {
  readonly buffer: GPUBuffer;
  /** Candidates the pairs buffer holds past the broadphase's pairs. */
  readonly capacity: number;
  readonly triangles: number;
  /** The particle slots meshTravel covers. */
  readonly first: number;
  readonly end: number;
  private readonly device: GPUDevice;
  private readonly storage: MeshContactStorage;
  private readonly layout: GPUBindGroupLayout;
  /** meshContacts' layout: the contacts layout without the hull buffer (8 storage buffers, whatever the solver's). */
  private readonly contactsLayout: GPUBindGroupLayout;
  /** meshContacts' group per contact parity. */
  private contactGroups: GPUBindGroup[] = [];
  private readonly pipes: Record<'meshTravel' | 'meshCandidates' | 'meshContacts', GPUComputePipeline>;
  private group: GPUBindGroup | null = null;
  /** Each mesh's body slots [first, end). */
  private readonly ranges: [number, number][];
  /** Triangle index by its corners' slots "t0,t1,t2" (seedFrom). */
  private readonly triangleIndex = new Map<string, number>();

  /**
   * `meshes` sorted by first and disjoint (checked by the solver). `marginFraction` is compiled into meshContacts.
   */
  constructor(device: GPUDevice, storage: MeshContactStorage, meshes: readonly MeshContactMesh[], capacity: number, marginFraction: number) {
    this.device = device;
    this.storage = storage;
    this.capacity = capacity;
    let triangles = 0;
    for (const m of meshes) triangles += m.triangles.length / 3;
    this.triangles = triangles;
    this.first = meshes.length ? meshes[0].first : 0;
    this.end = meshes.length ? meshes[meshes.length - 1].first + meshes[meshes.length - 1].count : 0;
    this.ranges = meshes.map((m) => [m.first, m.first + m.count]);
    const triangleOffset = MESH_HEADER_WORDS + MESH_RANGE_WORDS * meshes.length;
    const words = new Uint32Array(triangleOffset + MESH_TRIANGLE_WORDS * triangles);
    const f = new Float32Array(words.buffer);
    words[H_MESHES] = meshes.length;
    words[H_TRIANGLES] = triangles;
    words[H_TRIANGLE_OFFSET] = triangleOffset;
    words[H_CAPACITY] = capacity;
    words[H_FIRST] = this.first;
    words[H_END] = this.end;
    f[H_TAU_MAX] = Math.max(0, ...meshes.map((m) => m.thickness));
    let t = 0;
    meshes.forEach((m, k) => {
      const r = MESH_HEADER_WORDS + MESH_RANGE_WORDS * k;
      words[r] = m.first;
      words[r + 1] = m.first + m.count;
      f[r + 2] = m.thickness;
      for (let i = 0; i < m.triangles.length; i += 3, t++) {
        const o = triangleOffset + MESH_TRIANGLE_WORDS * t;
        words[o] = m.triangles[i];
        words[o + 1] = m.triangles[i + 1];
        words[o + 2] = m.triangles[i + 2];
        words[o + 3] = k;
        this.triangleIndex.set(`${m.triangles[i]},${m.triangles[i + 1]},${m.triangles[i + 2]}`, t);
      }
    });
    if (words.byteLength > MESH_BINDING_LIMIT) throw new RangeError(`setMeshContact: the mesh buffer would hold ${words.byteLength} bytes, over ${MESH_BINDING_LIMIT}`);
    const R: GPUBufferBindingType = 'read-only-storage';
    const W: GPUBufferBindingType = 'storage';
    this.layout = device.createBindGroupLayout({
      label: 'mesh candidates 3d',
      entries: (['uniform', R, W, R, W] as GPUBufferBindingType[]).map((type, binding) => ({ binding, visibility: GPUShaderStage.COMPUTE, buffer: { type } })),
    });
    const candidates = device.createShaderModule({ code: MESH_CANDIDATES_WGSL });
    const contacts = device.createShaderModule({ code: meshContactsWGSL(marginFraction) });
    this.contactsLayout = device.createBindGroupLayout({
      label: 'mesh contacts 3d',
      entries: (['uniform', R, R, W, R, W, R, W, W] as GPUBufferBindingType[]).map((type, binding) => ({ binding, visibility: GPUShaderStage.COMPUTE, buffer: { type } })),
    });
    const own = device.createPipelineLayout({ bindGroupLayouts: [this.layout] });
    const shared = device.createPipelineLayout({ bindGroupLayouts: [this.contactsLayout] });
    this.pipes = {
      meshTravel: device.createComputePipeline({ label: 'meshTravel', layout: own, compute: { module: candidates, entryPoint: 'meshTravel' } }),
      meshCandidates: device.createComputePipeline({ label: 'meshCandidates', layout: own, compute: { module: candidates, entryPoint: 'meshCandidates' } }),
      meshContacts: device.createComputePipeline({ label: 'meshContacts', layout: shared, compute: { module: contacts, entryPoint: 'meshContacts' } }),
    };
    this.buffer = device.createBuffer({ label: 'mesh contact 3d', size: words.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC });
    device.queue.writeBuffer(this.buffer, 0, words);
  }

  /** The candidate group over the storage's current buffers (CollisionStage3D.bind); every buffer a mesh pass binds is asserted within MESH_BINDING_LIMIT. */
  bind(): void {
    const s = this.storage;
    for (const b of [s.bodyBuffer, s.gridBuffer, s.pairBuffer, this.buffer, ...s.contactBuffers, ...s.manifoldBuffers, s.tableBuffer, s.counterBuffer]) {
      if (b.size > MESH_BINDING_LIMIT) throw new RangeError(`mesh contact: buffer '${b.label}' holds ${b.size} bytes, over ${MESH_BINDING_LIMIT}`);
    }
    const group = (layout: GPUBindGroupLayout, buffers: GPUBuffer[]) => this.device.createBindGroup({ layout, entries: buffers.map((buffer, binding) => ({ binding, resource: { buffer } })) });
    this.group = group(this.layout, [s.paramsBuffer, s.bodyBuffer, this.buffer, s.gridBuffer, s.pairBuffer]);
    const [c0, c1] = s.contactBuffers;
    const [m0, m1] = s.manifoldBuffers;
    // As the collision stage's contacts groups: this step's parity written, the other read
    this.contactGroups = [
      group(this.contactsLayout, [s.paramsBuffer, s.bodyBuffer, s.pairBuffer, c0, c1, m0, m1, s.tableBuffer, s.counterBuffer]),
      group(this.contactsLayout, [s.paramsBuffer, s.bodyBuffer, s.pairBuffer, c1, c0, m1, m0, s.tableBuffer, s.counterBuffer]),
    ];
  }

  /** The three passes of a detecting step writing contact parity `parity`. */
  encode(pass: GPUComputePassEncoder, parity: number): void {
    if (!this.group) throw new Error('mesh contact: not bound');
    pass.setBindGroup(0, this.group);
    pass.setPipeline(this.pipes.meshTravel);
    pass.dispatchWorkgroups(Math.max(1, groups(this.end - this.first)));
    if (this.triangles > 0) {
      pass.setPipeline(this.pipes.meshCandidates);
      pass.dispatchWorkgroups(groups(this.triangles));
    }
    pass.setPipeline(this.pipes.meshContacts);
    pass.setBindGroup(0, this.contactGroups[parity]);
    pass.dispatchWorkgroups(Math.max(1, Math.min(MESH_CONTACT_GROUPS, groups(this.capacity))));
  }

  /** The index of the triangle with corners at body slots t0, t1, t2 in that order, or -1. */
  triangle(t0: number, t1: number, t2: number): number {
    return this.triangleIndex.get(`${t0},${t1},${t2}`) ?? -1;
  }

  /** Whether any mesh holds a body slot in [a, b). */
  covers(a: number, b: number): boolean {
    return this.ranges.some(([first, end]) => first < b && a < end);
  }

  /** The cumulative counts (a readback). */
  async readCounters(): Promise<MeshContactCounters> {
    const d = this.device;
    const staging = d.createBuffer({ size: MESH_HEADER_WORDS * 4, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    const encoder = d.createCommandEncoder();
    encoder.copyBufferToBuffer(this.buffer, 0, staging, 0, MESH_HEADER_WORDS * 4);
    d.queue.submit([encoder.finish()]);
    try {
      await staging.mapAsync(GPUMapMode.READ);
      const w = new Uint32Array(staging.getMappedRange().slice(0));
      return { listed: w[H_LISTED], dropped: w[H_DROPPED], slotScans: w[H_SLOT_SCANS] };
    } finally {
      staging.destroy();
    }
  }

  destroy(): void {
    this.buffer.destroy();
  }
}
