// Kinematic targets on the 3D GPU solver (docs/DEFORMABLES_DESIGN.md §4, D1-6): the applyTargets
// and moveTargetAnchors pre-passes (./wgsl-targets.ts) on their own layout, their group, and the
// host copies of the target and link records. GpuSolver3D makes one only when it has targets
// (GpuSolverOptions.maxTargets), puts applyTargets at the front of SolveStage3D.prePasses and
// moveTargetAnchors just after warmStartJoints, and checks the items linked; the buffers are the
// storage's (./solver-storage.ts). Pins (LINK_PARTICLE, 2026-12-03, D2-2): a pinned particle moved
// onto the target's pose as a driven body is (docs/SKELETON_COUPLING_DESIGN.md §5.1). Skinned
// links (LINK_SKINNED_PIN, LINK_SKINNED_ANCHOR, 2026-12-03, D2-3, §5.2): a pin or a world anchor on
// the linear blend of up to four targets, a head record and its influence records in one run; the
// module's skinned variant is compiled when the first one is linked, so a solver without one makes
// and compiles what it did.

import { WORKGROUP_SIZE } from '../../core/gpu-layout.ts';
import { LINK_ATTACHMENT, LINK_BODY, LINK_INFLUENCE, LINK_PARTICLE, LINK_SKINNED_ANCHOR, LINK_SKINNED_PIN, SKIN_INFLUENCES, TARGET_FLOATS, TARGET_LINK_WORDS, TARGET_TELEPORT, TARGET_VALID, TG_POS, TG_PREV_POS, TG_PREV_ROT, TG_ROT, TL_IDS, TL_LOCAL, TL_LOCAL_ROT } from './layout.ts';
import type { PrePass } from './solve-stage.ts';
import type { SolverStorage3D } from './solver-storage.ts';
import { makeTargetsWGSL, targetsWGSL } from './wgsl-targets.ts';

/**
 * What a link drives: a world anchor (joint slot), a fixed rigid body (body slot) held at a pose
 * in the target's frame, or a pinned particle (particle region slot k, body slot particleBase + k)
 * held at a point in it.
 */
export type TargetItem = { joint: number } | { body: number } | { particle: number };

/** Where the item sits in the target's frame: an attachment's anchor or a pin's point (`position`), a body's pose. Default: the target's own pose. */
export interface TargetOffset {
  position?: ArrayLike<number>;
  rotation?: ArrayLike<number>;
}

/** One target of a skinned link (linkSkin): its weight, and the point in its frame (`position`, default its origin). */
export interface SkinInfluence {
  target: number;
  weight: number;
  position?: ArrayLike<number>;
}

const key = (item: TargetItem): string => ('joint' in item ? `j${item.joint}` : 'body' in item ? `b${item.body}` : `p${item.particle}`);

/** The item as an error message names it. */
export const itemName = (item: TargetItem): string => ('joint' in item ? `joint ${item.joint}` : 'body' in item ? `body ${item.body}` : `particle ${item.particle}`);

function vector(v: ArrayLike<number> | undefined, n: number, what: string, fallback: number[]): number[] {
  if (v === undefined) return fallback;
  const out = Array.from({ length: n }, (_, k) => v[k]);
  if (v.length !== n || !out.every((x) => typeof x === 'number' && Number.isFinite(Math.fround(x)))) throw new TypeError(`${what}: ${n} finite f32 numbers`);
  return out;
}

/** A unit quaternion from four finite numbers (throws on a zero one). */
function unit(q: number[], what: string): number[] {
  const n = Math.hypot(q[0], q[1], q[2], q[3]);
  if (!(n > 1e-12)) throw new RangeError(`${what}: a rotation quaternion is not zero`);
  return q.map((x) => x / n);
}

export class TargetStage3D {
  readonly layout: GPUBindGroupLayout;
  /** The pre-passes: applyTargets, encoded first, and moveTargetAnchors, just after warmStartJoints (one group, made again with every binding). */
  readonly prePasses: readonly [PrePass, PrePass];
  /** The target records as last written by writeTargets (a pass of the application's own is not seen here). */
  private readonly records: Float32Array<ArrayBuffer>;
  private links: Float32Array<ArrayBuffer>;
  private linkIds: Int32Array<ArrayBuffer>;
  /** Each pose's quaternion length, from the check to the write (one Math.hypot per pose; made with the first write). */
  private norms: Float64Array | null = null;
  /**
   * Runs of records written with `defer` and not yet uploaded (first, end pairs, in the order
   * written; the array is reused, so a frame allocates nothing once it has held its most runs).
   */
  private readonly deferred: number[] = [];
  /** First link record of each linked item (key) and how many records it has (1, or a skinned link's head and influences), and the records dispatched (one past the highest in use). */
  private readonly byItem = new Map<string, { at: number; records: number }>();
  private linkTop = 0;
  /** The pipelines' layout, and whether they run the skinned variant (made with the first skinned link). */
  private readonly pipelineLayout: GPUPipelineLayout;
  private skinned = false;

  private readonly device: GPUDevice;
  private readonly storage: SolverStorage3D;
  /** The body slot of particle region slot 0 (GpuSolver3D.particleBase). */
  private readonly particleBase: number;

  constructor(device: GPUDevice, storage: SolverStorage3D, passLayout: GPUBindGroupLayout, particleBase = 0) {
    this.device = device;
    this.storage = storage;
    this.particleBase = particleBase;
    const R: GPUBufferBindingType = 'read-only-storage';
    const W: GPUBufferBindingType = 'storage';
    this.layout = device.createBindGroupLayout({
      label: 'targets 3d',
      entries: (['uniform', W, W, R, R] as GPUBufferBindingType[]).map((type, binding) => ({ binding, visibility: GPUShaderStage.COMPUTE, buffer: { type } })),
    });
    const layout = device.createPipelineLayout({ bindGroupLayouts: [this.layout, passLayout] });
    this.pipelineLayout = layout;
    const module = device.createShaderModule({ code: targetsWGSL });
    this.records = new Float32Array(storage.targetCapacity * TARGET_FLOATS);
    this.links = new Float32Array(storage.targetLinkCapacity * TARGET_LINK_WORDS);
    this.linkIds = new Int32Array(this.links.buffer);
    const pass = (entryPoint: string): PrePass => ({
      label: entryPoint,
      pipeline: device.createComputePipeline({ label: entryPoint, layout, compute: { module, entryPoint } }),
      layout: this.layout,
      group: null,
      rebind: true,
      workgroups: () => (this.linkTop > 0 ? Math.ceil(this.linkTop / WORKGROUP_SIZE) : null),
    });
    this.prePasses = [pass('applyTargets'), pass('moveTargetAnchors')];
  }

  /** The pre-passes' group over the storage's current buffers (the joint buffer is replaced as it grows). */
  bind(): void {
    const s = this.storage;
    const group = this.device.createBindGroup({
      label: 'targets 3d',
      layout: this.layout,
      entries: [s.paramsBuffer, s.bodyBuffer, s.jointBuffer, s.targetBuffer!, s.targetLinkBuffer!].map((buffer, binding) => ({ binding, resource: { buffer } })),
    });
    for (const p of this.prePasses) p.group = group;
  }

  /**
   * Targets `first` on take the poses in `poses` (x, y, z, qx, qy, qz, qw each) as this frame's: the
   * pose each held becomes its previous one, unless it was never written or `teleport` is set (then
   * both are the new pose, and the frame's steps jump to it). One upload; with `defer` (STE-3690)
   * none yet: the records join the runs uploadDeferred writes, adjacent runs as one.
   */
  write(first: number, poses: ArrayLike<number>, teleport: boolean, defer = false): void {
    const n = poses.length / 7;
    const capacity = this.storage.targetCapacity;
    if (!(Number.isInteger(n) && n > 0)) throw new TypeError('writeTargets: poses hold 7 numbers per target (position xyz, rotation xyzw)');
    if (!(Number.isInteger(first) && first >= 0 && first + n <= capacity)) throw new RangeError(`writeTargets: targets ${first} to ${first + n - 1} are not all within the ${capacity} target records (maxTargets)`);
    // Every pose is checked before any record changes (no allocation per pose); its quaternion's
    // length is kept for the write, which divides by the same value it would compute again
    const norms = (this.norms ??= new Float64Array(capacity));
    for (let k = 0; k < n; k++) {
      const o = 7 * k;
      for (let i = 0; i < 7; i++) if (typeof poses[o + i] !== 'number' || !Number.isFinite(Math.fround(poses[o + i]))) throw new TypeError('writeTargets: a pose: 7 finite f32 numbers');
      const norm = Math.hypot(poses[o + 3], poses[o + 4], poses[o + 5], poses[o + 6]);
      if (!(norm > 1e-12)) throw new RangeError('writeTargets: a rotation quaternion is not zero');
      norms[k] = norm;
    }
    const r = this.records;
    for (let k = 0; k < n; k++) {
      const p = 7 * k;
      const o = (first + k) * TARGET_FLOATS;
      const norm = norms[k];
      const jump = teleport || (r[o + TG_PREV_POS + 3] & TARGET_VALID) === 0;
      if (jump) {
        for (let i = 0; i < 3; i++) r[o + TG_PREV_POS + i] = poses[p + i];
        for (let i = 0; i < 4; i++) r[o + TG_PREV_ROT + i] = poses[p + 3 + i] / norm;
      } else {
        for (let i = 0; i < 3; i++) r[o + TG_PREV_POS + i] = r[o + TG_POS + i];
        for (let i = 0; i < 4; i++) r[o + TG_PREV_ROT + i] = r[o + TG_ROT + i];
      }
      r[o + TG_PREV_POS + 3] = TARGET_VALID | (jump ? TARGET_TELEPORT : 0);
      for (let i = 0; i < 3; i++) r[o + TG_POS + i] = poses[p + i];
      for (let i = 0; i < 4; i++) r[o + TG_ROT + i] = poses[p + 3 + i] / norm;
    }
    if (!defer) {
      this.device.queue.writeBuffer(this.storage.targetBuffer!, first * TARGET_FLOATS * 4, r, first * TARGET_FLOATS, n * TARGET_FLOATS);
      return;
    }
    const d = this.deferred;
    if (d.length && d[d.length - 1] === first) d[d.length - 1] = first + n;
    else d.push(first, first + n);
  }

  /** @internal World.restore (STE-3347): the host's copy of the records, as the snapshot's targets buffer holds them. */
  restoreRecords(bytes: Uint8Array): void {
    if (bytes.byteLength !== this.records.byteLength) throw new Error(`TargetStage3D: ${bytes.byteLength} bytes of target records, ${this.records.byteLength} expected`);
    new Uint8Array(this.records.buffer, this.records.byteOffset, this.records.byteLength).set(bytes);
    this.deferred.length = 0;
  }

  /**
   * Upload the records written with `defer` since the last call: one write per run of adjacent
   * records (runs sorted by first record, touching or overlapping ones merged; records no deferred
   * write touched are not uploaded, so a pass of the application's own keeps the others). The
   * records hold their last write, so the GPU ends as it would after each write's own upload.
   */
  uploadDeferred(): void {
    const d = this.deferred;
    if (!d.length) return;
    // Insertion sort of the (first, end) pairs: in order already when the writes were (no allocation)
    for (let i = 2; i < d.length; i += 2) {
      const a = d[i];
      const b = d[i + 1];
      let j = i - 2;
      for (; j >= 0 && d[j] > a; j -= 2) {
        d[j + 2] = d[j];
        d[j + 3] = d[j + 1];
      }
      d[j + 2] = a;
      d[j + 3] = b;
    }
    let first = d[0];
    let end = d[1];
    for (let i = 2; i <= d.length; i += 2) {
      if (i < d.length && d[i] <= end) {
        end = Math.max(end, d[i + 1]);
        continue;
      }
      this.device.queue.writeBuffer(this.storage.targetBuffer!, first * TARGET_FLOATS * 4, this.records, first * TARGET_FLOATS, (end - first) * TARGET_FLOATS);
      if (i < d.length) {
        first = d[i];
        end = d[i + 1];
      }
    }
    d.length = 0;
  }

  /** Whether the item has a link. */
  linked(item: TargetItem): boolean {
    return this.byItem.has(key(item));
  }

  /** Link `target` to the item (checked by the solver), growing the link storage (and binding it) if it is full. */
  link(target: number, item: TargetItem, offset: TargetOffset = {}): void {
    this.checkTarget(target, 'linkTarget');
    if (this.byItem.has(key(item))) throw new Error(`linkTarget: ${itemName(item)} is already linked to a target`);
    const body = 'body' in item;
    const position = vector(offset.position, 3, 'linkTarget: an offset position', [0, 0, 0]);
    const rotation = unit(vector(offset.rotation, 4, 'linkTarget: an offset rotation', [0, 0, 0, 1]), 'linkTarget');
    if (!body && offset.rotation !== undefined) throw new Error(`linkTarget: ${'joint' in item ? 'an attachment' : 'a pin'} follows a point; it takes no rotation`);
    const [kind, slot] = 'joint' in item ? [LINK_ATTACHMENT, item.joint] : 'body' in item ? [LINK_BODY, item.body] : [LINK_PARTICLE, this.particleBase + item.particle];
    const { at: o, grew } = this.place(item, 1);
    this.linkIds.set([kind, target, slot, 0], o + TL_IDS);
    this.links.set([...position, 0], o + TL_LOCAL);
    this.links.set(rotation, o + TL_LOCAL_ROT);
    this.upload(o, 1, grew);
  }

  /**
   * A skinned link (2026-12-03, D2-3): a world anchor (`{ joint }`) or a pin (`{ particle }`) on
   * Σ wᵢ Tᵢ(positionᵢ) over 1 to SKIN_INFLUENCES targets, the weights normalised here (each
   * finite and at least 0, their sum above 0; influences of weight 0 are left out). A head record
   * and one influence record per two influences, in one run of free records (grown as linkTarget's,
   * one upload); the first switches the passes to the module's skinned variant. Checked here, before
   * anything changes; the item is checked by the solver.
   */
  linkSkin(item: { joint: number } | { particle: number }, influences: ArrayLike<SkinInfluence>): void {
    const what = 'linkSkin';
    if (influences == null || typeof influences.length !== 'number' || influences.length < 1 || influences.length > SKIN_INFLUENCES) throw new RangeError(`${what}: 1 to ${SKIN_INFLUENCES} influences`);
    if (this.byItem.has(key(item))) throw new Error(`${what}: ${itemName(item)} is already linked to a target`);
    const given = Array.from(influences, (inf, k) => {
      if (inf === null || typeof inf !== 'object') throw new TypeError(`${what}: influence ${k} is { target, weight, position? }`);
      this.checkTarget(inf.target, what);
      if (!(typeof inf.weight === 'number' && inf.weight >= 0 && Number.isFinite(Math.fround(inf.weight)))) throw new RangeError(`${what}: influence ${k}'s weight is a finite number at least 0, not ${inf.weight}`);
      return { target: inf.target, weight: inf.weight, position: vector(inf.position, 3, `${what}: influence ${k}'s position`, [0, 0, 0]) };
    });
    const sum = given.reduce((a, inf) => a + inf.weight, 0);
    if (!(sum > 0)) throw new RangeError(`${what}: the weights sum to 0`);
    const used = given.filter((inf) => inf.weight > 0);
    const n = used.length;
    const records = 1 + Math.ceil(n / 2);
    const { at: o, grew } = this.place(item, records);
    const [kind, slot] = 'joint' in item ? [LINK_SKINNED_ANCHOR, item.joint] : [LINK_SKINNED_PIN, this.particleBase + item.particle];
    this.links.fill(0, o, o + records * TARGET_LINK_WORDS);
    this.linkIds.set([kind, o / TARGET_LINK_WORDS + 1, slot, n], o + TL_IDS);
    for (let r = 1; r < records; r++) {
      const at = o + r * TARGET_LINK_WORDS;
      const [a, b] = [used[2 * r - 2], used[2 * r - 1]];
      this.linkIds.set([LINK_INFLUENCE, a.target, b?.target ?? 0, 0], at + TL_IDS);
      this.links.set([...a.position, a.weight / sum], at + TL_LOCAL);
      if (b) this.links.set([...b.position, b.weight / sum], at + TL_LOCAL_ROT);
    }
    this.useSkinned();
    this.upload(o, records, grew);
  }

  /** Free the item's link records (a skinned link's influences too); false if it had none. */
  unlink(item: TargetItem): boolean {
    const span = this.byItem.get(key(item));
    if (span === undefined) return false;
    this.byItem.delete(key(item));
    const o = span.at * TARGET_LINK_WORDS;
    const words = span.records * TARGET_LINK_WORDS;
    this.links.fill(0, o, o + words);
    while (this.linkTop > 0 && this.linkIds[(this.linkTop - 1) * TARGET_LINK_WORDS + TL_IDS] === 0) this.linkTop--;
    this.device.queue.writeBuffer(this.storage.targetLinkBuffer!, o * 4, this.links, o, words);
    return true;
  }

  private checkTarget(target: number, what: string): void {
    if (!(Number.isInteger(target) && target >= 0 && target < this.storage.targetCapacity)) throw new RangeError(`${what}: no target ${target} (maxTargets ${this.storage.targetCapacity})`);
  }

  /**
   * The first run of `records` free records (freed ones first, then the tail), taken for the item:
   * its first word. The link storage is doubled (and its host copy carried over) until the run fits.
   */
  private place(item: TargetItem, records: number): { at: number; grew: boolean } {
    let l = -1;
    for (let i = 0, run = 0; i < this.linkTop && l < 0; i++) {
      run = this.linkIds[i * TARGET_LINK_WORDS + TL_IDS] === 0 ? run + 1 : 0;
      if (run === records) l = i - records + 1;
    }
    if (l < 0) {
      // The free records at the top, and the tail above them
      l = this.linkTop;
      while (l > 0 && this.linkIds[(l - 1) * TARGET_LINK_WORDS + TL_IDS] === 0) l--;
    }
    let grew = false;
    if (l + records > this.storage.targetLinkCapacity) {
      let capacity = this.storage.targetLinkCapacity;
      while (capacity < l + records) capacity = Math.max(2 * capacity, 1);
      const links = new Float32Array(capacity * TARGET_LINK_WORDS);
      links.set(this.links);
      this.storage.allocateTargetLinks(capacity);
      this.links = links;
      this.linkIds = new Int32Array(links.buffer);
      grew = true;
    }
    this.byItem.set(key(item), { at: l, records });
    this.linkTop = Math.max(this.linkTop, l + records);
    return { at: l * TARGET_LINK_WORDS, grew };
  }

  /** A new buffer takes every record, and a group over it; else the records written. */
  private upload(o: number, records: number, grew: boolean): void {
    if (grew) {
      this.device.queue.writeBuffer(this.storage.targetLinkBuffer!, 0, this.links);
      this.bind();
    } else this.device.queue.writeBuffer(this.storage.targetLinkBuffer!, o * 4, this.links, o, records * TARGET_LINK_WORDS);
  }

  /** The passes' pipelines over the skinned variant of the module, once (the group and layout stay). */
  private useSkinned(): void {
    if (this.skinned) return;
    const module = this.device.createShaderModule({ code: makeTargetsWGSL(true) });
    for (const p of this.prePasses) p.pipeline = this.device.createComputePipeline({ label: p.label, layout: this.pipelineLayout, compute: { module, entryPoint: p.label } });
    this.skinned = true;
  }
}
