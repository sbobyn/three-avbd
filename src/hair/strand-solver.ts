// Host side of the per-strand Stable Cosserat Rods kernel (./strand-wgsl.ts; STE-3657, docs/RODS_DESIGN.md §8.12). A
// kernel shared by World.addStrands and the standalone evaluation: it owns its own buffers and pipeline, takes a head pose a frame, and runs every strand's
// K substeps × N iterations in one dispatch. It runs independently of the AVBD constraint passes.
//
// Buffers (6 storage, 1 uniform; never ±Infinity): positions and masses, velocities, orientations, rest Darboux
// quaternions, segment records, roots. The groom's frames and rest quaternions come from the library rod element's own
// construction (chainRest, ../avbd3d/ref/rod.ts), so a strand starts exactly as World.addRods would build it.

import { BODY_FLOATS, B_POS, B_ROT, B_INITIAL_POS, B_INITIAL_ROT } from '../avbd3d/gpu/layout.ts';
import { unitsWGSL, type WorldUnits } from '../avbd3d/gpu/units.ts';
import { chainRest } from '../avbd3d/ref/rod.ts';
import { MAX_STRAND_COLLIDERS, STRAND_PARAMS_FLOATS, strandWGSL } from './strand-wgsl.ts';

export type V3 = [number, number, number];
export type Q = [number, number, number, number];

/** A sphere (b omitted or equal to a) or capsule (segment a–b) the strands collide with. */
export interface StrandCollider {
  a: V3;
  b: V3;
  radius: number;
  /** true: a and b are in the head frame, relative to the head position; false: world. */
  attached: boolean;
}

/** The kernel's host-side records, vec4 per slot (what the GPU buffers hold). */
export interface StrandBuffers {
  /** xyz, mass (0 at each strand's root) */
  pos: Float32Array;
  /** xyz, the last substep's starting velocity along g */
  vel: Float32Array;
  quat: Float32Array;
  restQ: Float32Array;
  /** rest length, k_ss, k_bt of the joint before, 0 */
  seg: Float32Array;
  /** a strand's root in the head frame (relative to the head position), 0 */
  roots: Float32Array;
}

/** Everything one frame's dispatch reads besides the buffers (the uniform block, unpacked). */
export interface StrandFrameParams {
  strands: number;
  verts: number;
  substeps: number;
  iterations: number;
  /** substep (s) */
  h: number;
  /** exp(−damping h) */
  damp: number;
  contact: number;
  friction: number;
  gravity: V3;
  /** The iterations' start: VBD's adaptive guess (true) or the full inertial prediction (false). */
  adaptive: boolean;
  refineContacts?: boolean;
  headPos0: V3;
  headRot0: Q;
  headPos1: V3;
  headRot1: Q;
  colliders: StrandCollider[];
}

export interface StrandGroom {
  /** Vertices a strand (2 to 64): the first is the root. */
  verts: number;
  /** strands × verts × 3, at the head pose `head` */
  positions: Float32Array;
  /** strands × verts; each root's is ignored (kinematic) */
  masses: Float32Array;
  /** k̃_ss (N) and k̃_bt (N·m²), one each a strand (or one for all) */
  stretchShear: Float32Array | number;
  bendTwist: Float32Array | number;
  /** The head pose the groom is given in. */
  head: { position: V3; rotation: Q };
}

export interface StrandSolverOptions {
  device: GPUDevice;
  refineContacts?: boolean;
  /** Seconds a frame (one dispatch). */
  frameDt: number;
  substeps: number;
  iterations: number;
  gravity?: V3;
  /** Particle damping (1/s), as ParticleOptions.damping: v ← v·exp(−damping h) each substep. Default 0. */
  damping?: number;
  /**
   * Where each substep's iterations start: 'inertial' (default), the full prediction x_t + h v + h² g; or 'adaptive', VBD's
   * x_t + h v + h² ã (Chen et al. 2024; Hsu et al. 2025's Algorithm 2 writes ã; AVBD's warmStartBodies uses it), with ã
   * g scaled by the last substep's acceleration along g, clamped to [0, 1]. The inertia term always uses the full prediction.
   */
  initialGuess?: 'inertial' | 'adaptive';
  /** Contact radius (m) added to each collider's. */
  contactRadius: number;
  friction: number;
  colliders: StrandCollider[];
  /** Take GPU timestamps of each frame's pass when the device has 'timestamp-query' (default true). */
  timestamps?: boolean;
  /**
   * The positions buffer, made by the caller (2026-12-11, the hair viewer: a three.js storage attribute's buffer, so the
   * renderer draws from what the kernel writes, with no copy and no readback). At least strands × verts × 16 bytes, with
   * STORAGE, COPY_DST and COPY_SRC usage. The solver writes the groom into it and never destroys it. Default: its own.
   */
  positions?: GPUBuffer;
  /** The World's units (WorldOptions.units), for the kernel's few numbers that have one. */
  units?: WorldUnits | null;
  /** Internal one-way root attachment. Read only after the rigid solve. */
  parent?: { buffer: GPUBuffer; index: number };
}

/**
 * The settings `StrandSolver.configure` may change between frames. Gravity and the colliders since 2026-12-11 (the hair
 * gallery page: wind as a uniform acceleration added to gravity, and shoulders that move with the bust): both are read
 * into each frame's uniform block, so changing them changes no shader or buffer.
 */
export type StrandSettings = Partial<Pick<StrandSolverOptions, 'frameDt' | 'substeps' | 'iterations' | 'damping' | 'initialGuess' | 'gravity' | 'colliders'>>;

/** The host records for `groom`: every strand's frames and rests made as the library's rod element makes them. */
export function strandBuffers(groom: StrandGroom): StrandBuffers {
  const n = groom.verts;
  if (!(Number.isInteger(n) && n >= 2 && n <= 64)) throw new RangeError(`strandBuffers: 2 to 64 vertices a strand, not ${n}`);
  const strands = groom.positions.length / (3 * n);
  if (!Number.isInteger(strands) || strands < 1) throw new RangeError('strandBuffers: positions are strands × verts × 3');
  const out: StrandBuffers = {
    pos: new Float32Array(4 * strands * n),
    vel: new Float32Array(4 * strands * n),
    quat: new Float32Array(4 * strands * n),
    restQ: new Float32Array(4 * strands * n),
    seg: new Float32Array(4 * strands * n),
    roots: new Float32Array(4 * strands),
  };
  const per = (v: Float32Array | number, s: number) => (typeof v === 'number' ? v : v[s]);
  const hp = groom.head.position, hq = groom.head.rotation;
  const inv: Q = [-hq[0], -hq[1], -hq[2], hq[3]];
  for (let s = 0; s < strands; s++) {
    const pts: V3[] = [];
    for (let k = 0; k < n; k++) {
      const o = 3 * (s * n + k);
      pts.push([groom.positions[o], groom.positions[o + 1], groom.positions[o + 2]]);
      out.pos.set([pts[k][0], pts[k][1], pts[k][2], k === 0 ? 0 : groom.masses[s * n + k]], 4 * (s * n + k));
    }
    const rest = chainRest(pts, { stretchShear: per(groom.stretchShear, s), bendTwist: per(groom.bendTwist, s) }, hq);
    rest.forEach((r, i) => {
      const o = 4 * (s * n + i);
      out.quat.set(r.q, o);
      out.restQ.set(r.restPrev, o);
      out.seg.set([r.length, r.kSS, r.kPrev, 0], o);
    });
    const rel = rotateV(inv, [pts[0][0] - hp[0], pts[0][1] - hp[1], pts[0][2] - hp[2]]);
    out.roots.set([rel[0], rel[1], rel[2], 0], 4 * s);
  }
  return out;
}

/** `base` (made for `count0` strands) repeated to `strands` strands: a groom of any size for timing (identical strands). */
export function tileStrandBuffers(base: StrandBuffers, verts: number, strands: number): StrandBuffers {
  const count0 = base.roots.length / 4;
  const tile = (src: Float32Array, per: number) => {
    const dst = new Float32Array(strands * per);
    for (let s = 0; s < strands; s += count0) dst.set(src.subarray(0, Math.min(count0, strands - s) * per), s * per);
    return dst;
  };
  const per = 4 * verts;
  return { pos: tile(base.pos, per), vel: tile(base.vel, per), quat: tile(base.quat, per), restQ: tile(base.restQ, per), seg: tile(base.seg, per), roots: tile(base.roots, 4) };
}

function checkSettings(o: StrandSettings): void {
  if (o.frameDt !== undefined && !(o.frameDt > 0 && Number.isFinite(o.frameDt))) throw new RangeError('StrandSolver: invalid frameDt');
  if (!(Number.isInteger(o.substeps) && o.substeps! >= 1 && Number.isInteger(o.iterations) && o.iterations! >= 1)) throw new RangeError('StrandSolver: substeps and iterations are whole numbers, at least 1');
  if (o.damping !== undefined && !(o.damping >= 0 && Number.isFinite(o.damping))) throw new RangeError('StrandSolver: damping is finite and at least 0');
  if (o.initialGuess !== undefined && o.initialGuess !== 'inertial' && o.initialGuess !== 'adaptive') throw new RangeError("StrandSolver: initialGuess is 'inertial' or 'adaptive'");
  if (o.gravity !== undefined && !(o.gravity.length === 3 && o.gravity.every((g) => Number.isFinite(Math.fround(g))))) throw new RangeError('StrandSolver: gravity is three finite numbers');
  if (o.colliders !== undefined) {
    if (o.colliders.length > MAX_STRAND_COLLIDERS) throw new RangeError(`StrandSolver: at most ${MAX_STRAND_COLLIDERS} colliders`);
    for (const c of o.colliders) if (![...c.a, ...c.b, c.radius].every((x) => Number.isFinite(Math.fround(x))) || !(c.radius >= 0)) throw new RangeError('StrandSolver: a collider is finite, with a radius of at least 0');
  }
}

function rotateV(q: ArrayLike<number>, v: ArrayLike<number>): V3 {
  const t: V3 = [2 * (q[1] * v[2] - q[2] * v[1]), 2 * (q[2] * v[0] - q[0] * v[2]), 2 * (q[0] * v[1] - q[1] * v[0])];
  return [v[0] + q[3] * t[0] + (q[1] * t[2] - q[2] * t[1]), v[1] + q[3] * t[1] + (q[2] * t[0] - q[0] * t[2]), v[2] + q[3] * t[2] + (q[0] * t[1] - q[1] * t[0])];
}

export class StrandSolver {
  readonly device: GPUDevice;
  readonly strands: number;
  readonly verts: number;
  readonly workgroup: number;
  /** The options it was made with, as `configure` has changed them since. */
  readonly options: StrandSolverOptions;
  /** Whether frames are timestamped on the GPU (the device has 'timestamp-query' and it was asked for). */
  readonly timestamped: boolean;
  private readonly buffers: Record<'pos' | 'vel' | 'quat' | 'restQ' | 'seg' | 'roots', GPUBuffer>;
  private readonly uniform: GPUBuffer;
  private readonly pipeline: GPUComputePipeline;
  private readonly bindGroup: GPUBindGroup;
  private readonly params = new Float32Array(STRAND_PARAMS_FLOATS);
  private readonly words = new Uint32Array(this.params.buffer);
  private readonly dispatch: [number, number];
  private head: { position: V3; rotation: Q };
  private readonly query: GPUQuerySet | null = null;
  private readonly queryResolve: GPUBuffer | null = null;
  private readonly queryRead: GPUBuffer | null = null;
  /** Frames timed between gpuTimes() calls: 2 queries each, within WebGPU's 4,096 a query set. */
  private readonly queryCapacity = 2048;
  private queryCount = 0;
  /** Frames dispatched. */
  frames = 0;

  constructor(options: StrandSolverOptions, groom: StrandGroom | { verts: number; buffers: StrandBuffers; head: { position: V3; rotation: Q } }) {
    const { device } = options;
    if (!(options.frameDt > 0)) throw new RangeError('StrandSolver: frameDt above 0');
    checkSettings(options);
    const data = 'buffers' in groom ? groom.buffers : strandBuffers(groom);
    this.device = device;
    this.options = { ...options };
    this.verts = groom.verts;
    this.strands = data.roots.length / 4;
    this.workgroup = this.verts <= 32 ? 32 : 64;
    this.head = { position: [...groom.head.position], rotation: [...groom.head.rotation] };
    for (const v of Object.values(data)) if (!(v as Float32Array).every(Number.isFinite)) throw new RangeError('StrandSolver: every record is finite');
    const usage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC;
    const allocated: GPUBuffer[] = [];
    const allocate = (descriptor: GPUBufferDescriptor) => {
      const buffer = device.createBuffer(descriptor);
      allocated.push(buffer);
      return buffer;
    };
    try {
      const make = (label: string, src: Float32Array) => {
        const b = allocate({ label, size: Math.max(16, src.byteLength), usage, mappedAtCreation: true });
        new Float32Array(b.getMappedRange()).set(src);
        b.unmap();
        return b;
      };
      const given = options.positions;
      if (given && given.size < data.pos.byteLength) throw new RangeError(`StrandSolver: the positions buffer holds ${given.size} bytes, not ${data.pos.byteLength}`);
      this.buffers = { pos: given ?? make('strand pos', data.pos), vel: make('strand vel', data.vel), quat: make('strand quat', data.quat), restQ: make('strand restQ', data.restQ), seg: make('strand seg', data.seg), roots: make('strand roots', data.roots) };
      this.uniform = allocate({ label: 'strand params', size: this.params.byteLength, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
      const module = device.createShaderModule({ label: `strand solver ${this.workgroup}`, code: unitsWGSL(strandWGSL(this.workgroup, options.refineContacts), options.units) });
      this.pipeline = device.createComputePipeline({ label: 'strand solver', layout: 'auto', compute: { module, entryPoint: 'solveStrands' } });
      this.bindGroup = device.createBindGroup({
        layout: this.pipeline.getBindGroupLayout(0),
        entries: [this.uniform, this.buffers.pos, this.buffers.vel, this.buffers.quat, this.buffers.restQ, this.buffers.seg, this.buffers.roots].map((buffer, binding) => ({ binding, resource: { buffer } })),
      });
      const x = Math.min(this.strands, 32768);
      this.dispatch = [x, Math.ceil(this.strands / x)];
      this.timestamped = options.timestamps !== false && device.features.has('timestamp-query');
      if (this.timestamped) {
        this.query = device.createQuerySet({ type: 'timestamp', count: 2 * this.queryCapacity });
        this.queryResolve = allocate({ size: 16 * this.queryCapacity, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC });
        this.queryRead = allocate({ size: 16 * this.queryCapacity, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
      }
      if (given) device.queue.writeBuffer(given, 0, data.pos as Float32Array<ArrayBuffer>);
    } catch (error) {
      for (const buffer of allocated) buffer.destroy();
      this.query?.destroy();
      throw error;
    }
  }

  get orientationBuffer(): GPUBuffer { return this.buffers.quat; }
  get positionBuffer(): GPUBuffer { return this.buffers.pos; }

  /** Change frame duration, substeps, iterations, damping, the initial guess, gravity or the colliders from the next frame on (the state carries over). */
  configure(change: StrandSettings): void {
    const next = { ...this.options, ...change };
    checkSettings(next);
    Object.assign(this.options, change);
  }

  /** The uniform block for a frame from the current head pose to `head`. */
  frameParams(head: { position: V3; rotation: Q }): StrandFrameParams {
    const o = this.options;
    const h = o.frameDt / o.substeps;
    return { strands: this.strands, verts: this.verts, substeps: o.substeps, iterations: o.iterations, h, damp: Math.exp(-(o.damping ?? 0) * h), refineContacts: o.refineContacts, adaptive: o.initialGuess === 'adaptive', contact: o.contactRadius, friction: o.friction, gravity: o.gravity ?? [0, -9.81, 0], headPos0: this.head.position, headRot0: this.head.rotation, headPos1: head.position, headRot1: head.rotation, colliders: o.colliders };
  }

  /** Borrowed vec4 records for pre-step GPU forces. Keep the mass and velocity history in w intact. */
  get particles() { return { pos: this.buffers.pos, vel: this.buffers.vel }; }

  /** One frame, optionally encoding external forces in the same timed pass before the strand dispatch. */
  step(head: { position: V3; rotation: Q }, before?: (pass: GPUComputePassEncoder) => void): void {
    const p = this.frameParams(head);
    const f = this.params, w = this.words;
    f.fill(0);
    w.set([p.strands, p.verts, p.substeps, p.iterations], 0);
    f.set([p.h, p.damp, p.contact, p.friction], 4);
    f.set([...p.gravity, 0], 8);
    f.set([...p.headPos0, 0], 12);
    f.set(p.headRot0, 16);
    f.set([...p.headPos1, 0], 20);
    f.set(p.headRot1, 24);
    w.set([p.colliders.length, this.dispatch[0], p.adaptive ? 1 : 0, 0], 28);
    p.colliders.forEach((c, i) => {
      f.set([...c.a, c.radius], 32 + 4 * i);
      f.set([...c.b, c.attached ? 1 : 0], 32 + 4 * MAX_STRAND_COLLIDERS + 4 * i);
    });
    this.device.queue.writeBuffer(this.uniform, 0, f);
    const encoder = this.device.createCommandEncoder({ label: 'strand frame' });
    // The copies overwrite the two frame poses on the GPU. xyz ignores
    // friction and lifecycle bits in w. No readback or extra shader binding.
    const parent = this.options.parent;
    if (parent) {
      const base = parent.index * BODY_FLOATS;
      encoder.copyBufferToBuffer(parent.buffer, (base+B_INITIAL_POS)*4, this.uniform, 12*4, 12);
      encoder.copyBufferToBuffer(parent.buffer, (base+B_INITIAL_ROT)*4, this.uniform, 16*4, 16);
      encoder.copyBufferToBuffer(parent.buffer, (base+B_POS)*4, this.uniform, 20*4, 12);
      encoder.copyBufferToBuffer(parent.buffer, (base+B_ROT)*4, this.uniform, 24*4, 16);
    }
    const stamp = this.query && this.queryCount < this.queryCapacity ? this.queryCount++ : -1;
    const pass = encoder.beginComputePass(stamp >= 0 ? { timestampWrites: { querySet: this.query!, beginningOfPassWriteIndex: 2 * stamp, endOfPassWriteIndex: 2 * stamp + 1 } } : {});
    before?.(pass);
    pass.setPipeline(this.pipeline);
    pass.setBindGroup(0, this.bindGroup);
    pass.dispatchWorkgroups(this.dispatch[0], this.dispatch[1]);
    pass.end();
    this.device.queue.submit([encoder.finish()]);
    this.head = { position: [...head.position], rotation: [...head.rotation] };
    this.frames++;
  }

  /** Each timestamped frame's pass time (ms) since the last call, then the record restarts; [] without timestamps. */
  async gpuTimes(): Promise<number[]> {
    if (!this.query || this.queryCount === 0) return [];
    const count = this.queryCount;
    const encoder = this.device.createCommandEncoder();
    encoder.resolveQuerySet(this.query, 0, 2 * count, this.queryResolve!, 0);
    encoder.copyBufferToBuffer(this.queryResolve!, 0, this.queryRead!, 0, 16 * count);
    this.device.queue.submit([encoder.finish()]);
    await this.queryRead!.mapAsync(GPUMapMode.READ, 0, 16 * count);
    const t = new BigUint64Array(this.queryRead!.getMappedRange(0, 16 * count).slice(0));
    this.queryRead!.unmap();
    this.queryCount = 0;
    const out: number[] = [];
    for (let i = 0; i < count; i++) out.push(Number(t[2 * i + 1] - t[2 * i]) / 1e6);
    return out;
  }

  /** The current records (positions with masses, velocities, orientations). */
  async read(): Promise<{ pos: Float32Array; vel: Float32Array; quat: Float32Array }> {
    const size = this.verts * this.strands * 16;
    const staging: GPUBuffer[] = [];
    try {
      const encoder = this.device.createCommandEncoder();
      for (const key of ['pos', 'vel', 'quat'] as const) {
        const buffer = this.device.createBuffer({ size, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
        staging.push(buffer);
        encoder.copyBufferToBuffer(this.buffers[key], 0, buffer, 0, size);
      }
      this.device.queue.submit([encoder.finish()]);
      await Promise.all(staging.map(b => b.mapAsync(GPUMapMode.READ)));
      const [pos, vel, quat] = staging.map(b => new Float32Array(b.getMappedRange().slice(0)));
      return { pos, vel, quat };
    } finally {
      for (const b of staging) b.destroy();
    }
  }

  /** Bytes of every GPU buffer this solver holds. */
  get gpuBytes(): number {
    return Object.values(this.buffers).reduce((s, b) => s + b.size, 0) + this.uniform.size + (this.queryResolve ? this.queryResolve.size + this.queryRead!.size : 0);
  }

  destroy(): void {
    for (const b of Object.values(this.buffers)) if (b !== this.options.positions) b.destroy();
    this.uniform.destroy();
    this.query?.destroy();
    this.queryResolve?.destroy();
    this.queryRead?.destroy();
  }
}
