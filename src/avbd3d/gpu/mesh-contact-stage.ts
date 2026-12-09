// The self-contact passes of a solver given mesh contact (GpuSolver3D.setMeshContact; STE-3691 S1 vertex–triangle,
// S2 edge–edge; ./wgsl-mesh-contact.ts): the mesh buffer, the candidate layout and pipelines, meshContacts on its own
// layout, and the dispatches CollisionStage3D.encode runs after the narrowphase. A solver without mesh contact makes
// none of it.

import { WORKGROUP_SIZE } from '../../core/gpu-layout.ts';
import {
  H_CAPACITY, H_CURSOR_OFFSET, H_DROPPED, H_EDGE_HELD, H_EDGE_LISTED, H_EDGE_OFFSET, H_EDGE_TRIANGLES, H_EDGES, H_END,
  H_FIRST, H_HASH_MASK, H_HASH_OFFSET, H_LISTED, H_MESHES, H_SLOT_SCANS, H_SORTED_OFFSET, H_TAU_MAX, H_TRIANGLE_OFFSET,
  H_TRIANGLES, MESH_CONTACT_GROUPS, MESH_EDGE_WORDS, MESH_HEADER_WORDS, MESH_RANGE_WORDS,
  MESH_NONE, MESH_TRIANGLE_WORDS, meshCandidatesWGSL, meshContactsWGSL, type MeshEdgeRows, type MeshPad,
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

/** Edge–edge contact by the edge hash (STE-3691 S2; D2 decided by the bake-off, ./wgsl-mesh-contact.ts), or 'off' for vertex–triangle contact only. */
export type MeshEdgeMode = 'hash' | 'off';

/** Cumulative mesh contact counts since setMeshContact (readMeshContactCounters). */
export interface MeshContactCounters {
  /** Vertex–triangle candidates listed (vertex within a triangle's thickness plus pad). */
  listed: number;
  /** Edge–edge candidates listed. */
  edgeListed: number;
  /** Candidates past the capacity, dropped (either kind). */
  dropped: number;
  /** Triangles that looped over the mesh particle slots instead of the grid's cells (a box over more cells than slots, or than MESH_CELL_CAP). */
  slotScans: number;
  /** With `edgeRows` (§20) only: edge–edge pairs an interior vertex–triangle row deferred or turned. */
  edgeHeld?: number;
}

const groups = (n: number): number => Math.ceil(n / WORKGROUP_SIZE);

/** The candidate layout's entry points. */
const ENTRIES = ['meshTravel', 'meshCandidates', 'meshEdgeLength', 'meshHashClear', 'meshHashCount', 'meshHashScan', 'meshHashScatter', 'meshEdgeHash'] as const;

/** Every mesh's edges (each triangle's, once) as [lower slot, higher slot, mesh], sorted by the lower then the higher. */
export function meshEdges(meshes: readonly MeshContactMesh[]): [number, number, number][] {
  const seen = new Set<number>();
  const list: [number, number, number][] = [];
  meshes.forEach((m, k) => {
    const t = m.triangles;
    for (let i = 0; i < t.length; i += 3) {
      for (const [x, y] of [[t[i], t[i + 1]], [t[i + 1], t[i + 2]], [t[i + 2], t[i]]]) {
        const a = Math.min(x, y), b = Math.max(x, y);
        // (Slots are below 2^24: the pair fits a double exactly)
        const key = a * 16777216 + b;
        if (!seen.has(key)) (seen.add(key), list.push([a, b, k]));
      }
    }
  });
  return list.sort((x, y) => x[0] - y[0] || x[1] - y[1]);
}

export class MeshContactStage3D {
  readonly buffer: GPUBuffer;
  /** Candidates the pairs buffer holds past the broadphase's pairs. */
  readonly capacity: number;
  readonly triangles: number;
  /** Edges (each triangle's, once), and the edge–edge broadphase. */
  readonly edges: number;
  readonly edgeMode: MeshEdgeMode;
  /** The candidate tests' pad (§15; 'relative' the default). */
  readonly pad: MeshPad;
  /** How an edge–edge row treats a vertex–triangle row of the same contact (§20; 'independent' the default). */
  readonly edgeRows: MeshEdgeRows;
  /** 'hash': the table's size (a power of two). */
  private readonly table: number;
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
  private readonly pipes: Record<(typeof ENTRIES)[number] | 'meshContacts', GPUComputePipeline>;
  private group: GPUBindGroup | null = null;
  /** With `edgeRows` (§20): the candidate group per contact parity, with last step's contacts, manifolds and the hash table. */
  private heldGroups: GPUBindGroup[] = [];
  /** Each mesh's body slots [first, end). */
  private readonly ranges: [number, number][];
  /** Triangle index by its corners' slots "t0,t1,t2" (seedFrom). */
  private readonly triangleIndex = new Map<string, number>();
  /** Edge index by its ends' slots "a,b", the lower first (seedFrom). */
  private readonly edgeIndex = new Map<string, number>();

  /**
   * `meshes` sorted by first and disjoint (checked by the solver). `marginFraction` is compiled into meshContacts.
   * `edgeRows` other than 'independent' (§20) appends the edge→triangles region and binds last step's rows to the
   * candidate passes.
   */
  constructor(device: GPUDevice, storage: MeshContactStorage, meshes: readonly MeshContactMesh[], capacity: number, marginFraction: number, edgeMode: MeshEdgeMode = 'off', pad: MeshPad = 'relative', edgeRows: MeshEdgeRows = 'independent') {
    this.device = device;
    this.storage = storage;
    this.capacity = capacity;
    this.edgeMode = edgeMode;
    this.pad = pad;
    this.edgeRows = edgeRows;
    const held = edgeRows !== 'independent';
    let triangles = 0;
    for (const m of meshes) triangles += m.triangles.length / 3;
    this.triangles = triangles;
    this.first = meshes.length ? meshes[0].first : 0;
    this.end = meshes.length ? meshes[meshes.length - 1].first + meshes[meshes.length - 1].count : 0;
    this.ranges = meshes.map((m) => [m.first, m.first + m.count]);
    // Edges: each triangle's, once, the lower slot first, sorted by it then the higher
    const edgeList = edgeMode === 'off' ? [] : meshEdges(meshes);
    this.edges = edgeList.length;
    this.table = 1 << Math.ceil(Math.log2(Math.max(this.edges, 1)));
    const triangleOffset = MESH_HEADER_WORDS + MESH_RANGE_WORDS * meshes.length;
    const edgeOffset = triangleOffset + MESH_TRIANGLE_WORDS * triangles;
    const hashOffset = edgeOffset + MESH_EDGE_WORDS * this.edges;
    const hashWords = edgeMode === 'hash' ? 2 * this.table + 1 + this.edges : 0;
    // §20: two triangle indices an edge, past the hash
    const heldOffset = hashOffset + hashWords;
    const words = new Uint32Array(heldOffset + (held ? 2 * this.edges : 0));
    const f = new Float32Array(words.buffer);
    words[H_MESHES] = meshes.length;
    words[H_TRIANGLES] = triangles;
    words[H_TRIANGLE_OFFSET] = triangleOffset;
    words[H_CAPACITY] = capacity;
    words[H_FIRST] = this.first;
    words[H_END] = this.end;
    words[H_EDGES] = this.edges;
    words[H_EDGE_OFFSET] = edgeOffset;
    words[H_HASH_OFFSET] = hashOffset;
    words[H_HASH_MASK] = this.table - 1;
    words[H_CURSOR_OFFSET] = hashOffset + this.table + 1;
    words[H_SORTED_OFFSET] = hashOffset + 2 * this.table + 1;
    edgeList.forEach(([a, b, mesh], e) => {
      const o = edgeOffset + MESH_EDGE_WORDS * e;
      words[o] = a;
      words[o + 1] = b;
      words[o + 2] = mesh;
      this.edgeIndex.set(`${a},${b}`, e);
    });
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
    if (held) {
      // Each edge's (up to two) triangles; a third or later on a non-manifold edge is left out
      words[H_EDGE_TRIANGLES] = heldOffset;
      words.fill(MESH_NONE, heldOffset, heldOffset + 2 * this.edges);
      for (const [corners, t] of this.triangleIndex) {
        const c = corners.split(',').map(Number);
        for (const [x, y] of [[c[0], c[1]], [c[1], c[2]], [c[2], c[0]]]) {
          const e = this.edge(x, y);
          if (e < 0) continue;
          const o = heldOffset + 2 * e;
          if (words[o] === MESH_NONE) words[o] = t;
          else if (words[o + 1] === MESH_NONE) words[o + 1] = t;
        }
      }
    }
    if (words.byteLength > MESH_BINDING_LIMIT) throw new RangeError(`setMeshContact: the mesh buffer would hold ${words.byteLength} bytes, over ${MESH_BINDING_LIMIT}`);
    const R: GPUBufferBindingType = 'read-only-storage';
    const W: GPUBufferBindingType = 'storage';
    this.layout = device.createBindGroupLayout({
      label: 'mesh candidates 3d',
      // §20: last step's contacts and manifolds and the hash table too (7 storage buffers)
      entries: ((held ? ['uniform', R, W, R, W, R, R, W] : ['uniform', R, W, R, W]) as GPUBufferBindingType[]).map((type, binding) => ({ binding, visibility: GPUShaderStage.COMPUTE, buffer: { type } })),
    });
    const candidates = device.createShaderModule({ code: meshCandidatesWGSL(pad, edgeRows) });
    const contacts = device.createShaderModule({ code: meshContactsWGSL(marginFraction, pad, edgeRows) });
    this.contactsLayout = device.createBindGroupLayout({
      label: 'mesh contacts 3d',
      entries: (['uniform', R, R, W, R, W, R, W, W] as GPUBufferBindingType[]).map((type, binding) => ({ binding, visibility: GPUShaderStage.COMPUTE, buffer: { type } })),
    });
    const own = device.createPipelineLayout({ bindGroupLayouts: [this.layout] });
    const shared = device.createPipelineLayout({ bindGroupLayouts: [this.contactsLayout] });
    const pipes = Object.fromEntries(ENTRIES.map((entryPoint) => [entryPoint, device.createComputePipeline({ label: entryPoint, layout: own, compute: { module: candidates, entryPoint } })]));
    this.pipes = { ...pipes, meshContacts: device.createComputePipeline({ label: 'meshContacts', layout: shared, compute: { module: contacts, entryPoint: 'meshContacts' } }) } as MeshContactStage3D['pipes'];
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
    const [c0, c1] = s.contactBuffers;
    const [m0, m1] = s.manifoldBuffers;
    // §20: the candidate passes read the parity meshContacts reads as last step's (the group a step binds: encode)
    if (this.edgeRows !== 'independent') {
      this.heldGroups = [
        group(this.layout, [s.paramsBuffer, s.bodyBuffer, this.buffer, s.gridBuffer, s.pairBuffer, c1, m1, s.tableBuffer]),
        group(this.layout, [s.paramsBuffer, s.bodyBuffer, this.buffer, s.gridBuffer, s.pairBuffer, c0, m0, s.tableBuffer]),
      ];
      this.group = this.heldGroups[0];
    } else this.group = group(this.layout, [s.paramsBuffer, s.bodyBuffer, this.buffer, s.gridBuffer, s.pairBuffer]);
    // As the collision stage's contacts groups: this step's parity written, the other read
    this.contactGroups = [
      group(this.contactsLayout, [s.paramsBuffer, s.bodyBuffer, s.pairBuffer, c0, c1, m0, m1, s.tableBuffer, s.counterBuffer]),
      group(this.contactsLayout, [s.paramsBuffer, s.bodyBuffer, s.pairBuffer, c1, c0, m1, m0, s.tableBuffer, s.counterBuffer]),
    ];
  }

  /** The three passes of a detecting step writing contact parity `parity`. */
  encode(pass: GPUComputePassEncoder, parity: number): void {
    if (!this.group) throw new Error('mesh contact: not bound');
    pass.setBindGroup(0, this.heldGroups.length ? this.heldGroups[parity] : this.group);
    pass.setPipeline(this.pipes.meshTravel);
    pass.dispatchWorkgroups(Math.max(1, groups(this.end - this.first)));
    if (this.triangles > 0) {
      pass.setPipeline(this.pipes.meshCandidates);
      pass.dispatchWorkgroups(groups(this.triangles));
    }
    if (this.edges > 0) {
      const run = (entry: (typeof ENTRIES)[number], workgroups: number) => {
        pass.setPipeline(this.pipes[entry]);
        pass.dispatchWorkgroups(workgroups);
      };
      run('meshEdgeLength', groups(this.edges));
      run('meshHashClear', groups(this.table + 1));
      run('meshHashCount', groups(this.edges));
      run('meshHashScan', 1);
      run('meshHashScatter', groups(this.edges));
      run('meshEdgeHash', groups(this.edges));
    }
    pass.setPipeline(this.pipes.meshContacts);
    pass.setBindGroup(0, this.contactGroups[parity]);
    pass.dispatchWorkgroups(Math.max(1, Math.min(MESH_CONTACT_GROUPS, groups(this.capacity))));
  }

  /** The index of the triangle with corners at body slots t0, t1, t2 in that order, or -1. */
  triangle(t0: number, t1: number, t2: number): number {
    return this.triangleIndex.get(`${t0},${t1},${t2}`) ?? -1;
  }

  /** The index of the edge between body slots a and b (either order), or -1. */
  edge(a: number, b: number): number {
    return this.edgeIndex.get(`${Math.min(a, b)},${Math.max(a, b)}`) ?? -1;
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
      return { listed: w[H_LISTED], edgeListed: w[H_EDGE_LISTED], dropped: w[H_DROPPED], slotScans: w[H_SLOT_SCANS], ...(this.edgeRows !== 'independent' ? { edgeHeld: w[H_EDGE_HELD] } : {}) };
    } finally {
      staging.destroy();
    }
  }

  destroy(): void {
    this.buffer.destroy();
  }
}
