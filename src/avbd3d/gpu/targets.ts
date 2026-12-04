// Kinematic targets on the 3D GPU solver (docs/DEFORMABLES_DESIGN.md §4, D1-6): the applyTargets
// and moveTargetAnchors pre-passes (./wgsl-targets.ts) on their own layout, their group, and the
// host copies of the target and link records. GpuSolver3D makes one only when it has targets
// (GpuSolverOptions.maxTargets), puts applyTargets at the front of SolveStage3D.prePasses and
// moveTargetAnchors just after warmStartJoints, and checks the items linked; the buffers are the
// storage's (./solver-storage.ts). Pins (LINK_PARTICLE, 2026-12-03, D2-2): a pinned particle moved
// onto the target's pose as a driven body is (docs/SKELETON_COUPLING_DESIGN.md §5.1).

import { WORKGROUP_SIZE } from '../../core/gpu-layout.ts';
import { LINK_ATTACHMENT, LINK_BODY, LINK_PARTICLE, TARGET_FLOATS, TARGET_LINK_WORDS, TARGET_TELEPORT, TARGET_VALID, TG_POS, TG_PREV_POS, TG_PREV_ROT, TG_ROT, TL_IDS, TL_LOCAL, TL_LOCAL_ROT } from './layout.ts';
import type { PrePass } from './solve-stage.ts';
import type { SolverStorage3D } from './solver-storage.ts';
import { targetsWGSL } from './wgsl-targets.ts';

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
  /** Link record of each linked item (key), and the records dispatched (one past the highest in use). */
  private readonly byItem = new Map<string, number>();
  private linkTop = 0;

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
   * both are the new pose, and the frame's steps jump to it). One upload.
   */
  write(first: number, poses: ArrayLike<number>, teleport: boolean): void {
    const n = poses.length / 7;
    const capacity = this.storage.targetCapacity;
    if (!(Number.isInteger(n) && n > 0)) throw new TypeError('writeTargets: poses hold 7 numbers per target (position xyz, rotation xyzw)');
    if (!(Number.isInteger(first) && first >= 0 && first + n <= capacity)) throw new RangeError(`writeTargets: targets ${first} to ${first + n - 1} are not all within the ${capacity} target records (maxTargets)`);
    // Every pose is checked before any record changes (no allocation per pose)
    for (let k = 0; k < n; k++) {
      const o = 7 * k;
      for (let i = 0; i < 7; i++) if (typeof poses[o + i] !== 'number' || !Number.isFinite(Math.fround(poses[o + i]))) throw new TypeError('writeTargets: a pose: 7 finite f32 numbers');
      if (!(Math.hypot(poses[o + 3], poses[o + 4], poses[o + 5], poses[o + 6]) > 1e-12)) throw new RangeError('writeTargets: a rotation quaternion is not zero');
    }
    const r = this.records;
    for (let k = 0; k < n; k++) {
      const p = 7 * k;
      const o = (first + k) * TARGET_FLOATS;
      const norm = Math.hypot(poses[p + 3], poses[p + 4], poses[p + 5], poses[p + 6]);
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
    this.device.queue.writeBuffer(this.storage.targetBuffer!, first * TARGET_FLOATS * 4, r, first * TARGET_FLOATS, n * TARGET_FLOATS);
  }

  /** Whether the item has a link. */
  linked(item: TargetItem): boolean {
    return this.byItem.has(key(item));
  }

  /** Link `target` to the item (checked by the solver), growing the link storage (and binding it) if it is full. */
  link(target: number, item: TargetItem, offset: TargetOffset = {}): void {
    if (!(Number.isInteger(target) && target >= 0 && target < this.storage.targetCapacity)) throw new RangeError(`linkTarget: no target ${target} (maxTargets ${this.storage.targetCapacity})`);
    if (this.byItem.has(key(item))) throw new Error(`linkTarget: ${itemName(item)} is already linked to a target`);
    const body = 'body' in item;
    const position = vector(offset.position, 3, 'linkTarget: an offset position', [0, 0, 0]);
    const rotation = unit(vector(offset.rotation, 4, 'linkTarget: an offset rotation', [0, 0, 0, 1]), 'linkTarget');
    if (!body && offset.rotation !== undefined) throw new Error(`linkTarget: ${'joint' in item ? 'an attachment' : 'a pin'} follows a point; it takes no rotation`);
    let l = 0;
    while (l < this.linkTop && this.linkIds[l * TARGET_LINK_WORDS + TL_IDS] !== 0) l++;
    let grew = false;
    if (l >= this.storage.targetLinkCapacity) {
      const links = new Float32Array(Math.max(2 * this.storage.targetLinkCapacity, 1) * TARGET_LINK_WORDS);
      links.set(this.links);
      this.storage.allocateTargetLinks(links.length / TARGET_LINK_WORDS);
      this.links = links;
      this.linkIds = new Int32Array(links.buffer);
      grew = true;
    }
    const o = l * TARGET_LINK_WORDS;
    const [kind, slot] = 'joint' in item ? [LINK_ATTACHMENT, item.joint] : 'body' in item ? [LINK_BODY, item.body] : [LINK_PARTICLE, this.particleBase + item.particle];
    this.linkIds.set([kind, target, slot, 0], o + TL_IDS);
    this.links.set([...position, 0], o + TL_LOCAL);
    this.links.set(rotation, o + TL_LOCAL_ROT);
    this.byItem.set(key(item), l);
    this.linkTop = Math.max(this.linkTop, l + 1);
    // A new buffer takes every record, and a group over it; else this record
    if (grew) {
      this.device.queue.writeBuffer(this.storage.targetLinkBuffer!, 0, this.links);
      this.bind();
    } else this.device.queue.writeBuffer(this.storage.targetLinkBuffer!, o * 4, this.links, o, TARGET_LINK_WORDS);
  }

  /** Free the item's link record; false if it had none. */
  unlink(item: TargetItem): boolean {
    const l = this.byItem.get(key(item));
    if (l === undefined) return false;
    this.byItem.delete(key(item));
    const o = l * TARGET_LINK_WORDS;
    this.links.fill(0, o, o + TARGET_LINK_WORDS);
    while (this.linkTop > 0 && this.linkIds[(this.linkTop - 1) * TARGET_LINK_WORDS + TL_IDS] === 0) this.linkTop--;
    this.device.queue.writeBuffer(this.storage.targetLinkBuffer!, o * 4, this.links, o, TARGET_LINK_WORDS);
    return true;
  }
}
