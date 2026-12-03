// The 2D solver's GPU storage (docs/SOLVER_SPLIT.md §5, PR 7), in the shape of the 3D one
// (../../avbd3d/gpu/solver-storage.ts): every buffer GpuSolver2D makes, sized from the descriptor's
// rows (./buffer-descriptor.ts), their growth and replacement, the contact ping-pong parity, the
// capacities and destroy. GpuSolver2D holds one and keeps everything else: bind groups, pipelines,
// the CPU mirror, the step encoding and the capacity policy (when to grow, and by how much).

import { NO_COLOR } from '../../core/gpu-layout.ts';
import { PrefixScan } from '../../core/scan.ts';
import { bufferLabels, bufferUsage, colorGroups, contactHashSize, gridTableSize, scanElements, SOLVER_BUFFERS_2D, TIMESTAMPS, type BufferCapacities2D, type SolverBufferName2D } from './buffer-descriptor.ts';
import { CONTACT_WORDS, JOINT_FLOATS } from './layout.ts';

/**
 * A buffer of the descriptor's row `name` (./buffer-descriptor.ts), sized for `c`: its label
 * (or a ping-pong half's), size and usage. Unlabelled rows stay unlabelled.
 */
function described(name: SolverBufferName2D, c: BufferCapacities2D, half?: 0 | 1): GPUBufferDescriptor {
  const row = SOLVER_BUFFERS_2D[name];
  const label = bufferLabels(row)[half ?? 0];
  return { ...(label ? { label } : {}), size: row.bytes!(c), usage: bufferUsage(row.usage)! };
}

export class SolverStorage2D {
  readonly device: GPUDevice;
  readonly bodyCapacity: number;
  readonly bodyBuffer: GPUBuffer;
  private readonly ownsBodyBuffer: boolean;
  readonly gridBuffer: GPUBuffer;
  readonly counterBuffer: GPUBuffer;
  readonly argsBuffer: GPUBuffer;
  readonly colorBuffer: GPUBuffer;
  readonly paramsBuffer: GPUBuffer;
  jointBuffer!: GPUBuffer;
  infoBuffer!: GPUBuffer;
  jointCapacity = 0;
  contactBuffers!: [GPUBuffer, GPUBuffer];
  pairBuffer!: GPUBuffer;
  tableBuffer!: GPUBuffer;
  /** Broadphase pairs the pair list holds. */
  pairCapacity = 0;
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
  /** Bodies the adjacency scan covers (bodyCount when it was made). */
  scannedBodies = 0;
  readonly timing: { querySet: GPUQuerySet; resolve: GPUBuffer; read: GPUBuffer } | null;

  /** Which contact buffer this step writes (the other holds last step's contacts). */
  parity = 0;

  get colorHistOffset(): number {
    return 3 * this.bodyCapacity + 65;
  }

  /** The body buffer (the caller's `bodyBuffer` if given) and the buffers that never grow, in the order GpuSolver2D has always made them. */
  constructor(device: GPUDevice, bodyCapacity: number, bodyBuffer?: GPUBuffer) {
    this.device = device;
    this.bodyCapacity = bodyCapacity;
    this.ownsBodyBuffer = !bodyBuffer;
    this.bodyBuffer = bodyBuffer ?? device.createBuffer(described('bodies', this.bufferCapacities()));

    const cap = bodyCapacity;
    this.tableSize = gridTableSize(cap);
    this.gridBuffer = device.createBuffer(described('grid', this.bufferCapacities()));
    this.counterBuffer = device.createBuffer(described('counters', this.bufferCapacities()));
    this.argsBuffer = device.createBuffer(described('args', this.bufferCapacities()));
    this.colorGroups = colorGroups(cap);
    this.colorBuffer = device.createBuffer(described('colors', this.bufferCapacities()));
    this.paramsBuffer = device.createBuffer(described('params', this.bufferCapacities()));
    // Every body starts uncoloured
    device.queue.writeBuffer(this.colorBuffer, 0, new Uint32Array(cap).fill(NO_COLOR));

    this.timing = device.features.has('timestamp-query')
      ? {
          querySet: device.createQuerySet({ type: 'timestamp', count: TIMESTAMPS }),
          resolve: device.createBuffer(described('timingResolve', this.bufferCapacities())),
          read: device.createBuffer(described('timingRead', this.bufferCapacities())),
        }
      : null;
  }

  /** The capacities the descriptor's size formulas take (./buffer-descriptor.ts), as allocated now. */
  bufferCapacities(): BufferCapacities2D {
    return {
      bodies: this.bodyCapacity, joints: this.jointCapacity, pairs: this.pairCapacity, contacts: this.contactCapacity,
      staticWords: (this.staticBuffer?.size ?? 0) / 4, passEntries: this.passEntries, scannedBodies: this.scannedBodies,
    };
  }

  /** The grid and colour-histogram scans (made after the solver's pipelines, as always). */
  makeScans(): void {
    this.gridScan = new PrefixScan(this.device, this.gridBuffer, 0, scanElements.gridScan(this.bufferCapacities()));
    this.colorHistScan = new PrefixScan(this.device, this.colorBuffer, this.colorHistOffset, scanElements.colorScan(this.bufferCapacities()));
  }

  /** Joint and joint-info storage for `capacity` slots; growing copies the old records over. */
  allocateJoints(capacity: number): void {
    const d = this.device;
    const joints = d.createBuffer(described('joints', { ...this.bufferCapacities(), joints: capacity }));
    const info = d.createBuffer(described('jointInfo', { ...this.bufferCapacities(), joints: capacity }));
    if (this.jointBuffer) {
      const encoder = d.createCommandEncoder();
      encoder.copyBufferToBuffer(this.jointBuffer, 0, joints, 0, this.jointCapacity * JOINT_FLOATS * 4);
      encoder.copyBufferToBuffer(this.infoBuffer, 0, info, 0, this.jointCapacity * 16);
      d.queue.submit([encoder.finish()]);
      this.jointBuffer.destroy();
      this.infoBuffer.destroy();
    }
    this.jointBuffer = joints;
    this.infoBuffer = info;
    this.jointCapacity = capacity;
  }

  /**
   * (Re)allocate pair and contact storage. Pairs get twice the room (8 bytes each against 80
   * per contact; box piles have ~4 bounding-circle pairs per body). When growing, both contact
   * buffers are copied over and the counters are left alone, so warm starts and the colour
   * statistics survive the reallocation.
   */
  allocateContacts(requested: number, requestedPairs = 2 * requested): void {
    const d = this.device;
    // Never exceed what one storage binding may hold (128 MB by default): beyond that the
    // bind groups would be invalid. Overflow is then reported through the counters instead.
    const maxBinding = d.limits.maxStorageBufferBindingSize;
    const capacity = Math.min(requested, Math.floor(maxBinding / (CONTACT_WORDS * 4)), Math.floor(maxBinding / 16));
    const pairCapacity = Math.min(requestedPairs, Math.floor(maxBinding / 8));
    const old = this.contactBuffers;
    const oldCapacity = this.contactCapacity;
    for (const b of [this.pairBuffer, this.tableBuffer]) b?.destroy();
    this.contactCapacity = capacity;
    this.pairCapacity = pairCapacity;
    // Up to one entry per contact plus one per manifold: keep the load factor below ~1/2
    this.hashSize = contactHashSize(capacity);
    const c = this.bufferCapacities();
    this.pairBuffer = d.createBuffer(described('pairs', c));
    this.tableBuffer = d.createBuffer(described('contactHash', c));
    this.contactBuffers = ([0, 1] as const).map((i) => d.createBuffer(described('contacts', c, i))) as [GPUBuffer, GPUBuffer];
    if (old) {
      const encoder = d.createCommandEncoder();
      const bytes = Math.min(oldCapacity, capacity) * CONTACT_WORDS * 4;
      old.forEach((buffer, i) => encoder.copyBufferToBuffer(buffer, 0, this.contactBuffers[i], 0, bytes));
      d.queue.submit([encoder.finish()]);
      old.forEach((buffer) => buffer.destroy());
    }
  }

  /** Adjacency storage and its scan, made again with every set of bind groups, and the starting statics if there are none yet. */
  remakeAdjacency(bodyCount: number): void {
    this.adjBuffer?.destroy();
    this.adjBuffer = this.device.createBuffer(described('adjacency', this.bufferCapacities()));
    this.adjScan?.destroy();
    this.scannedBodies = bodyCount;
    this.adjScan = new PrefixScan(this.device, this.adjBuffer, 0, scanElements.adjacencyScan(this.bufferCapacities()));
    this.staticBuffer ??= this.device.createBuffer(described('statics', { ...this.bufferCapacities(), staticWords: 4 }));
  }

  /** A new adjacency scan over `bodyCount` bodies (a body was appended). */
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

  /** Pass constants for `entries` entries, replacing the old buffer. */
  allocatePass(entries: number): void {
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

  /** Release every buffer made (never a caller's body buffer). Timing is released only when `timing` says so: a read still mapping keeps its buffers until it settles. */
  destroy(timing: boolean): void {
    if (this.ownsBodyBuffer) this.bodyBuffer.destroy();
    const buffers = [
      this.jointBuffer, this.infoBuffer, ...this.contactBuffers, this.pairBuffer, this.tableBuffer, this.gridBuffer, this.staticBuffer,
      this.counterBuffer, this.argsBuffer, this.adjBuffer, this.colorBuffer, this.paramsBuffer, this.passBuffer,
    ];
    for (const b of buffers) b?.destroy();
    if (timing) this.releaseTiming();
    this.gridScan.destroy();
    this.colorHistScan.destroy();
    this.adjScan?.destroy();
  }
}
