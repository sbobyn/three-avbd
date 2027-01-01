// The 3D solver's GPU storage (docs/SOLVER_SPLIT.md §5, PR 3): every buffer GpuSolver3D makes,
// sized from the descriptor's rows (./buffer-descriptor.ts), their growth and replacement, the
// contact ping-pong parity, the generation buffers() reports, the capacities and destroy.
// GpuSolver3D holds one and keeps everything else: bind groups, pipelines, the CPU-side scene,
// the step encoding and the capacity policy (when to grow, and by how much).

import { COUNTER_WORDS, NO_COLOR, PHASES } from '../../core/gpu-layout.ts';
import { PrefixScan } from '../../core/scan.ts';
import { BODY_AUX_DEFAULT, BODY_AUX_FLOATS, CONTACT_WORDS, JOINT_FLOATS, MANIFOLD_WORDS } from './layout.ts';
import { GEOMETRY_ARGS_WORDS, STAGED_VEC4S } from './wgsl-geometry.ts';
import type { FixedStoragePlan } from './storage-budget.ts';
import { bufferLabels, bufferUsage, colorGroups, gridTableSize, manifoldHashSize, meshPairRegion, scanElements, SOLVER_BUFFERS_3D, type BufferCapacities3D, type SolverBufferName3D } from './buffer-descriptor.ts';

/**
 * A buffer of the descriptor's row `name` (./buffer-descriptor.ts), sized for `c`: its label
 * (or a ping-pong half's), size and usage. Unlabelled rows stay unlabelled.
 */
function described(name: SolverBufferName3D, c: BufferCapacities3D, half?: 0 | 1): GPUBufferDescriptor {
  const row = SOLVER_BUFFERS_3D[name];
  const label = bufferLabels(row)[half ?? 0];
  return { ...(label ? { label } : {}), size: row.bytes!(c), usage: bufferUsage(row.usage)! };
}

export class SolverStorage3D {
  readonly device: GPUDevice;
  readonly fixed: FixedStoragePlan | null;
  /** Construction done: a fixed solver allocates and rebinds nothing after this. */
  assembled = false;

  readonly bodyCapacity: number;
  /** Slots of the particle region inside bodyCapacity (0: none); sizes the particle colour arguments. */
  readonly particleCapacity: number;
  readonly bodyBuffer: GPUBuffer;
  private readonly ownsBodyBuffer: boolean;
  /** Per body: collision groups and the groups it collides with (setFilters). */
  readonly filterBuffer: GPUBuffer;
  /**
   * Per body slot: gravity/damping, and numeric w=0/1 in activated native or sensorProof mode.
   * Allocated once at bodyCapacity; never read back or grown.
   */
  readonly auxBuffer: GPUBuffer;
  readonly gridBuffer: GPUBuffer;
  readonly counterBuffer: GPUBuffer;
  readonly argsBuffer: GPUBuffer;
  readonly colorBuffer: GPUBuffer;
  readonly paramsBuffer: GPUBuffer;
  /** Per-body reference poses for contact reuse (refsWGSL): 2 vec4 each. */
  readonly refBuffer: GPUBuffer;
  hullBuffer: GPUBuffer;
  hullCapacity = 4096;
  jointBuffer!: GPUBuffer;
  infoBuffer!: GPUBuffer;
  jointCapacity = 0;
  contactBuffers!: [GPUBuffer, GPUBuffer];
  manifoldBuffers!: [GPUBuffer, GPUBuffer];
  pairBuffer!: GPUBuffer;
  tableBuffer!: GPUBuffer;
  /** Broadphase pairs the pair list holds. */
  pairCapacity = 0;
  /** Contact pairs (manifolds): one per broadphase pair that touches. */
  manifoldCapacity = 0;
  contactCapacity = 0;
  hashSize = 0;
  staticBuffer: GPUBuffer | null = null;
  adjBuffer: GPUBuffer | null = null;
  passBuffer: GPUBuffer | null = null;
  passEntries = 0;
  readonly tableSize: number;
  readonly colorGroups: number;
  gridScan!: PrefixScan;
  colorHistScan!: PrefixScan;
  adjScan: PrefixScan | null = null;
  /** Bodies the adjacency scan covers (every slot with fixed storage, else bodyCount when it was made). */
  scannedBodies = 0;
  readonly timing: { querySet: GPUQuerySet; resolve: GPUBuffer; read: GPUBuffer } | null;
  /** Kinematic target records (0: none, and no target buffers are made); fixed for the solver's life. */
  targetCapacity = 0;
  targetBuffer: GPUBuffer | null = null;
  /** Link records the link buffer holds; doubled as links are added (allocateTargetLinks). */
  targetLinkCapacity = 0;
  /** Adjacency entries a joint slot may make: 4 once the solver holds bending elements (GpuSolver3D.enableBending). */
  jointArity = 2;
  /** Adjacency entries a manifold may make: 4 once the solver has mesh contact (GpuSolver3D.setMeshContact), else 2. */
  manifoldArity = 2;
  /** Mesh contact candidates the pairs buffer holds past its pairs (GpuSolver3D.setMeshContact), else 0. */
  meshCandidates = 0;
  /** Includes optional particle CCD counts and dynamic CCD reach (BufferCapacities3D.counterWords). */
  readonly counterWords: number;
  targetLinkBuffer: GPUBuffer | null = null;

  /**
   * Geometry solvers only (a static mesh was added; STE-3343 WC-4, ./wgsl-geometry.ts): the manifolds
   * geometryContacts stages for emitStaged, their capacity, and the two kernels' dispatch arguments.
   * Not descriptor rows: made by allocateStaging, never listed in buffers(), null until then.
   */
  stagingBuffer: GPUBuffer | null = null;
  stagingCapacity = 0;
  geometryArgsBuffer: GPUBuffer | null = null;

  /** Which contact buffer this step writes (the other holds last step's contacts). */
  parity = 0;
  /** Times a buffer listed in buffers() was replaced (joint, contact or hull growth). */
  bufferGeneration = 0;

  get colorHistOffset(): number {
    return 3 * this.bodyCapacity + 65;
  }

  /**
   * The body buffer (the caller's `bodyBuffer` if given) and the buffers that never grow, in the
   * order GpuSolver3D has always made them. A throw releases what was made, never a caller's buffer.
   */
  constructor(device: GPUDevice, fixed: FixedStoragePlan | null, bodyCapacity: number, bodyBuffer?: GPUBuffer, particleCapacity = 0, counterWords = COUNTER_WORDS) {
    this.device = device;
    this.counterWords = counterWords;
    this.fixed = fixed;
    this.bodyCapacity = bodyCapacity;
    this.particleCapacity = particleCapacity;
    this.ownsBodyBuffer = !bodyBuffer;
    this.bodyBuffer = bodyBuffer ?? device.createBuffer(described('bodies', this.bufferCapacities()));
    try {
      // Every body in every group, colliding with every group, until told otherwise
      this.filterBuffer = device.createBuffer(described('filters', this.bufferCapacities()));
      device.queue.writeBuffer(this.filterBuffer, 0, new Uint32Array(Math.max(this.bodyCapacity, 1) * 2).fill(0xffffffff));
      // Every slot at the default aux record (gravity scale 1) until setBodyAux says otherwise
      const auxSlots = Math.max(this.bodyCapacity, 1);
      this.auxBuffer = device.createBuffer(described('bodyAux', this.bufferCapacities()));
      const aux = new Float32Array(auxSlots * BODY_AUX_FLOATS);
      for (let i = 0; i < aux.length; i += BODY_AUX_FLOATS) aux.set(BODY_AUX_DEFAULT, i);
      device.queue.writeBuffer(this.auxBuffer, 0, aux);

      const cap = this.bodyCapacity;
      this.tableSize = gridTableSize(cap);
      this.gridBuffer = device.createBuffer(described('grid', this.bufferCapacities()));
      this.counterBuffer = device.createBuffer(described('counters', this.bufferCapacities()));
      this.argsBuffer = device.createBuffer(described('args', this.bufferCapacities()));
      this.colorGroups = colorGroups(cap);
      this.colorBuffer = device.createBuffer(described('colors', this.bufferCapacities()));
      this.paramsBuffer = device.createBuffer(described('params', this.bufferCapacities()));
      this.refBuffer = device.createBuffer(described('refs', this.bufferCapacities()));
      if (fixed) this.hullCapacity = fixed.hullVec4s;
      this.hullBuffer = device.createBuffer(described('hulls', this.bufferCapacities()));
      device.queue.writeBuffer(this.colorBuffer, 0, new Uint32Array(cap).fill(NO_COLOR));

      const stamps = 2 * PHASES.length;
      this.timing = device.features.has('timestamp-query')
        ? {
            querySet: device.createQuerySet({ type: 'timestamp', count: stamps }),
            resolve: device.createBuffer(described('timingResolve', this.bufferCapacities())),
            read: device.createBuffer(described('timingRead', this.bufferCapacities())),
          }
        : null;
    } catch (error) {
      this.destroy(true);
      throw error;
    }
  }

  /** The capacities the descriptor's size formulas take (./buffer-descriptor.ts), as allocated now. */
  bufferCapacities(): BufferCapacities3D {
    return {
      bodies: this.bodyCapacity, joints: this.jointCapacity, pairs: this.pairCapacity, contacts: this.contactCapacity, manifolds: this.manifoldCapacity,
      hullVec4s: this.hullCapacity, staticWords: (this.staticBuffer?.size ?? 0) / 4, passEntries: this.passEntries, scannedBodies: this.scannedBodies,
      // (Only with a region: a rigid-only solver's capacities are what they were before particles)
      ...(this.particleCapacity > 0 ? { particles: this.particleCapacity } : {}),
      // (Only with targets: a solver without them has the capacities it had before targets)
      ...(this.targetCapacity > 0 ? { targets: this.targetCapacity, targetLinks: this.targetLinkCapacity } : {}),
      // (Only with bending elements: a solver without them has the adjacency it had before)
      ...(this.jointArity !== 2 ? { jointArity: this.jointArity } : {}),
      // (Only with mesh contact: a solver without it has the pairs and adjacency it had before)
      ...(this.manifoldArity !== 2 ? { manifoldArity: this.manifoldArity } : {}),
      ...(this.meshCandidates > 0 ? { meshCandidates: this.meshCandidates } : {}),
      // (Only with particleCcd's two counts: a solver without them has the counter block it had before)
      ...(this.counterWords !== COUNTER_WORDS ? { counterWords: this.counterWords } : {}),
    };
  }

  /** A fixed solver's storage is made once, while it is assembled: past that, a bug. */
  assertCanAllocate(what: string): void {
    if (this.fixed && this.assembled) throw new Error(`GpuSolver3D: fixed storage cannot reallocate (${what})`);
  }

  /** The grid and colour-histogram scans (made after the solver's pipelines, as always). */
  makeScans(): void {
    this.gridScan = new PrefixScan(this.device, this.gridBuffer, 0, scanElements.gridScan(this.bufferCapacities()));
    this.colorHistScan = new PrefixScan(this.device, this.colorBuffer, this.colorHistOffset, scanElements.colorScan(this.bufferCapacities()));
  }

  /** A fixed plan's statics and pass constants, allocated once at their most: every body large plus a triple per joint, and every colour. */
  makeFixed(plan: FixedStoragePlan): void {
    this.staticBuffer = this.device.createBuffer(described('statics', { ...this.bufferCapacities(), staticWords: plan.staticWords }));
    this.passBuffer = this.device.createBuffer(described('pass', { ...this.bufferCapacities(), passEntries: plan.passEntries }));
    this.passEntries = plan.passEntries;
  }

  /** The target records (`targets` of them, zeroed: no target is valid yet) and link storage for `links`. */
  makeTargets(targets: number, links: number): void {
    this.assertCanAllocate('targets');
    this.targetCapacity = targets;
    this.targetBuffer = this.device.createBuffer(described('targets', this.bufferCapacities()));
    this.allocateTargetLinks(links);
  }

  /** Link storage for `capacity` records, replacing the old buffer; the caller writes the records again. */
  allocateTargetLinks(capacity: number): void {
    this.assertCanAllocate('target links');
    this.targetLinkBuffer?.destroy();
    this.targetLinkCapacity = capacity;
    this.targetLinkBuffer = this.device.createBuffer(described('targetLinks', this.bufferCapacities()));
  }

  /** Joint and joint-info storage for `capacity` slots; growing copies the old records over. */
  allocateJoints(capacity: number): void {
    this.assertCanAllocate('joints');
    const d = this.device;
    const joints = d.createBuffer(described('joints', { ...this.bufferCapacities(), joints: capacity }));
    const infoBuffer = d.createBuffer(described('jointInfo', { ...this.bufferCapacities(), joints: capacity }));
    if (this.jointBuffer) {
      const encoder = d.createCommandEncoder();
      encoder.copyBufferToBuffer(this.jointBuffer, 0, joints, 0, this.jointCapacity * JOINT_FLOATS * 4);
      encoder.copyBufferToBuffer(this.infoBuffer, 0, infoBuffer, 0, this.jointCapacity * 16);
      d.queue.submit([encoder.finish()]);
      this.jointBuffer.destroy();
      this.infoBuffer.destroy();
      this.bufferGeneration++;
    }
    this.jointBuffer = joints;
    this.infoBuffer = infoBuffer;
    this.jointCapacity = capacity;
  }

  /**
   * (Re)allocate pair, manifold and contact storage. When growing, the ping-pong buffers are
   * copied over and the counters are left alone, so warm starts survive the reallocation.
   */
  allocateContacts(requestedContacts: number, requestedPairs: number, requestedManifolds: number, exact = false): void {
    this.assertCanAllocate('contacts');
    const d = this.device;
    const maxBinding = d.limits.maxStorageBufferBindingSize;
    // Exact: a fixed plan's counts, already checked against the device's limits (manifolds <= pairs)
    const capacity = exact ? requestedContacts : Math.min(Math.ceil(requestedContacts), Math.floor(maxBinding / (CONTACT_WORDS * 4)));
    const pairCapacity = exact ? requestedPairs : Math.min(Math.ceil(requestedPairs), Math.floor(maxBinding / 8) - meshPairRegion(this.meshCandidates));
    // Every manifold comes from a broadphase pair
    const manifoldCapacity = exact ? requestedManifolds : Math.min(Math.ceil(requestedManifolds), pairCapacity, Math.floor(maxBinding / (MANIFOLD_WORDS * 4)));
    const old = { contacts: this.contactBuffers, manifolds: this.manifoldBuffers, contactCapacity: this.contactCapacity, manifoldCapacity: this.manifoldCapacity };
    for (const b of [this.pairBuffer, this.tableBuffer]) b?.destroy();
    this.contactCapacity = capacity;
    this.pairCapacity = pairCapacity;
    this.manifoldCapacity = manifoldCapacity;
    // One entry per manifold: keep the load factor at most 1/2
    this.hashSize = manifoldHashSize(manifoldCapacity);
    const c = this.bufferCapacities();
    this.pairBuffer = d.createBuffer(described('pairs', c));
    this.tableBuffer = d.createBuffer(described('manifoldHash', c));
    this.contactBuffers = ([0, 1] as const).map((i) => d.createBuffer(described('contacts', c, i))) as [GPUBuffer, GPUBuffer];
    this.manifoldBuffers = ([0, 1] as const).map((i) => d.createBuffer(described('manifolds', c, i))) as [GPUBuffer, GPUBuffer];
    if (old.contacts) {
      const encoder = d.createCommandEncoder();
      const contactBytes = Math.min(old.contactCapacity, capacity) * CONTACT_WORDS * 4;
      const manifoldBytes = Math.min(old.manifoldCapacity, manifoldCapacity) * MANIFOLD_WORDS * 4;
      old.contacts.forEach((buffer, i) => encoder.copyBufferToBuffer(buffer, 0, this.contactBuffers[i], 0, contactBytes));
      old.manifolds.forEach((buffer, i) => encoder.copyBufferToBuffer(buffer, 0, this.manifoldBuffers[i], 0, manifoldBytes));
      d.queue.submit([encoder.finish()]);
      [...old.contacts, ...old.manifolds].forEach((buffer) => buffer.destroy());
      this.bufferGeneration++;
    }
  }

  /** Staging for `capacity` geometry manifolds (at most what one binding holds), replacing the old buffer; the args buffer once. */
  allocateStaging(capacity: number): void {
    this.assertCanAllocate('geometry staging');
    const d = this.device;
    const record = STAGED_VEC4S * 16;
    const cap = Math.max(1, Math.min(Math.ceil(capacity), Math.floor(d.limits.maxStorageBufferBindingSize / record)));
    const staging = d.createBuffer({ label: 'geometry staging 3d', size: cap * record, usage: GPUBufferUsage.STORAGE });
    this.stagingBuffer?.destroy();
    this.stagingBuffer = staging;
    this.stagingCapacity = cap;
    this.geometryArgsBuffer ??= d.createBuffer({ label: 'geometry args 3d', size: GEOMETRY_ARGS_WORDS * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.INDIRECT | GPUBufferUsage.COPY_SRC });
  }

  /**
   * Adjacency storage and its scan over `bodyCount` block slots, made again with every set of bind
   * groups, and the starting statics if there are none yet.
   */
  remakeAdjacency(bodyCount: number): void {
    const d = this.device;
    const cap = this.bodyCapacity;
    this.adjBuffer?.destroy();
    this.adjBuffer = d.createBuffer(described('adjacency', this.bufferCapacities()));
    this.adjScan?.destroy();
    // Fixed: over every slot, so appended bodies need no new scan. Bodies past bodyCount have no
    // constraints (every endpoint is a body below it), so their counts stay the step's cleared
    // zeros and the exclusive sums below bodyCount + 1 are the ones a bodyCount + 1 scan makes;
    // past it they all equal the total, which nothing reads (adj[b], adj[b + 1] for b < bodyCount).
    this.scannedBodies = this.fixed ? cap : bodyCount;
    this.adjScan = new PrefixScan(d, this.adjBuffer, 0, scanElements.adjacencyScan(this.bufferCapacities()));
    this.staticBuffer ??= d.createBuffer(described('statics', { ...this.bufferCapacities(), staticWords: 4 }));
  }

  /** A new adjacency scan over `bodyCount` block slots (bodies were appended to adaptive storage). */
  rescanAdjacency(bodyCount: number): void {
    this.adjScan!.destroy();
    this.scannedBodies = bodyCount;
    this.adjScan = new PrefixScan(this.device, this.adjBuffer!, 0, scanElements.adjacencyScan(this.bufferCapacities()));
  }

  /** Replace the statics buffer with one of `words` (its contents are uploaded after). */
  growStatics(words: number): void {
    this.staticBuffer!.destroy();
    this.staticBuffer = this.device.createBuffer(described('statics', { ...this.bufferCapacities(), staticWords: words }));
  }

  /** Hull storage doubled until it holds `needed` vec4s, contents copied over. */
  growHulls(needed: number): void {
    this.assertCanAllocate('hulls');
    let capacity = this.hullCapacity;
    while (capacity < needed) capacity *= 2;
    const buffer = this.device.createBuffer(described('hulls', { ...this.bufferCapacities(), hullVec4s: capacity }));
    const encoder = this.device.createCommandEncoder();
    encoder.copyBufferToBuffer(this.hullBuffer, 0, buffer, 0, this.hullCapacity * 16);
    this.device.queue.submit([encoder.finish()]);
    this.hullBuffer.destroy();
    this.hullBuffer = buffer;
    this.hullCapacity = capacity;
    this.bufferGeneration++;
  }

  /** Pass constants for `entries` colour entries, replacing the old buffer. */
  allocatePass(entries: number): void {
    // (A fixed plan made every colour's entry and the group at construction)
    this.assertCanAllocate('pass constants');
    this.passBuffer?.destroy();
    this.passBuffer = this.device.createBuffer(described('pass', { ...this.bufferCapacities(), passEntries: entries }));
    this.passEntries = entries;
  }

  /** The step timing's query set and buffers. */
  releaseTiming(): void {
    this.timing?.resolve.destroy();
    this.timing?.read.destroy();
    this.timing?.querySet.destroy();
  }

  /**
   * Release every buffer made (never a caller's body buffer). Timing is released only when
   * `timing` says so: a timing read still mapping keeps its buffers until it settles.
   */
  destroy(timing: boolean): void {
    if (this.ownsBodyBuffer) this.bodyBuffer.destroy();
    // (Tolerant of a constructor that threw part way: only what was made is released)
    const buffers = [
      this.jointBuffer, this.infoBuffer, ...(this.contactBuffers ?? []), ...(this.manifoldBuffers ?? []), this.pairBuffer, this.tableBuffer, this.gridBuffer, this.staticBuffer,
      this.counterBuffer, this.argsBuffer, this.adjBuffer, this.colorBuffer, this.paramsBuffer, this.refBuffer, this.hullBuffer, this.passBuffer, this.filterBuffer,
      this.auxBuffer, this.targetBuffer, this.targetLinkBuffer, this.stagingBuffer, this.geometryArgsBuffer,
    ];
    for (const b of buffers) b?.destroy();
    if (timing) this.releaseTiming();
    this.gridScan?.destroy();
    this.colorHistScan?.destroy();
    this.adjScan?.destroy();
  }
}
