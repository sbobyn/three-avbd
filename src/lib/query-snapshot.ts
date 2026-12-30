// Synchronous queries against a CPU copy of the world's bodies, read back once (World.querySnapshot).
// The GPU cannot answer synchronously, so the contract is a snapshot: poses and shapes as of a
// stated step, answered on the CPU until disposed, never called current (docs/API.md "Queries").
// Pure TypeScript over read-back data: no shader, no CPU physics.

import type { Ray } from '../avbd3d/gpu/raycast.ts';
import { BodyBvh } from '../queries/snapshot/body-bvh.ts';
import type { ConcaveOps, EncodeContext, HullSource, SnapshotData, SnapshotShapeSource } from '../queries/snapshot/data.ts';
import { copyHull } from '../queries/snapshot/hull.ts';
import { Gjk } from '../queries/snapshot/gjk.ts';
import { KERNELS, KERNEL_INDEX } from '../queries/snapshot/kernels.ts';
import type { CookedMesh } from '../queries/mesh-cook.ts';
import type { StaticMeshInfo } from './static-mesh.ts';
import { BOX, BodySupport, CAPSULE, QuerySupport, SPHERE, rotationMatrix } from '../queries/snapshot/support.ts';
import type { Body, Quat, Vec3 } from './world.ts';

/** A sphere query shape. */
export interface QuerySphere { type: 'sphere'; radius: number }
/** A box query shape: full widths, as `addBox`'s `size`. */
export interface QueryBox { type: 'box'; size: ArrayLike<number> }
/** A capsule query shape along its local y axis: `height` is the distance between its cap centres (the straight part). */
export interface QueryCapsule { type: 'capsule'; radius: number; height: number }
export type QueryShape = QuerySphere | QueryBox | QueryCapsule;
/** The shapes a sweep takes. */
export type SweepShape = QuerySphere | QueryCapsule;
/** Where a query shape is: its centre and orientation (x, y, z, w; default none). */
export interface QueryPose { position: ArrayLike<number>; rotation?: ArrayLike<number> }

/** Which bodies a query considers. */
export interface QueryFilter {
  /** Only bodies whose collision group is in this mask (as `World.raycast`'s `collidesWith`). */
  collidesWith?: number;
  /** Bodies to skip (by identity: a removed body's handle excludes nothing else). */
  ignore?: readonly Body[];
}
export interface ListQueryOptions extends QueryFilter {
  /** At most this many results (up to the snapshot's `capacity`, its default). */
  maxResults?: number;
}
export interface ClosestPointOptions extends QueryFilter {
  /** Ignore bodies farther than this from the point (default: no limit). */
  maxDistance?: number;
}

export interface QuerySnapshotOptions {
  /** Only these bodies (their poses are the only ones read); default every enabled body. */
  bodies?: readonly Body[];
  /** Queries throw once the world is more than this many steps past the snapshot's (default: never). */
  maxAge?: number;
  /** Most results of one list query (default 256). */
  maxResults?: number;
}

/** What every result says of the body it found. */
export interface SnapshotBodyRef {
  /** The body as captured: still resolves after removal (check `alive`). */
  readonly body: Body;
  readonly bodyId: number;
  /** The simulation step the snapshot reflects. */
  readonly step: number;
  /**
   * The part of the body that was hit or touched: a mesh body's input triangle, a heightfield's triangle, a
   * compound's part (its index in `CompoundOptions.parts`). Absent on every other body.
   */
  readonly subshape?: number;
}
export interface SnapshotRayHit extends SnapshotBodyRef {
  /** Along the ray; 0 when it starts inside. */
  readonly distance: number;
  readonly point: Vec3;
  /** The surface's outward normal in the world; -direction when the ray starts inside. */
  readonly normal: Vec3;
}
export type SnapshotOverlapHit = SnapshotBodyRef;
export interface SnapshotSweepHit extends SnapshotBodyRef {
  /** How far the shape travels before touching (time of impact in distance: the direction is a unit vector). */
  readonly distance: number;
  /** `distance / maxDistance`. */
  readonly fraction: number;
  /** Where it touches the body's surface. */
  readonly point: Vec3;
  /** The body's surface normal there, pointing at the swept shape (-direction when it starts with its core inside). */
  readonly normal: Vec3;
  /** The shape already touched or overlapped the body at its start (distance 0). */
  readonly startedOverlapping: boolean;
}
export interface SnapshotClosestHit extends SnapshotBodyRef {
  /** From the point to the body's solid (0 inside). */
  readonly distance: number;
  /** The nearest point of the solid (the query point itself when inside). */
  readonly point: Vec3;
  /** Outside: from the nearest surface point to the query point. Inside: the nearest surface's outward normal. */
  readonly normal: Vec3;
  readonly inside: boolean;
}
/** One near surface of `QuerySnapshot.contacts`. */
export interface SnapshotContact extends SnapshotBodyRef {
  /** The gap between the shape and the surface: negative when they overlap. */
  readonly distance: number;
  /** The surface's point nearest the shape. */
  readonly point: Vec3;
  /** From the surface to the shape (a mesh triangle's front normal, or a solid's nearest way out, once the shape's core is inside). */
  readonly normal: Vec3;
}
/** A list query's results: `complete` is false when more matched than fit (which are kept is unspecified for overlaps; the nearest for rays). */
export interface SnapshotList<T> {
  readonly hits: readonly T[];
  readonly complete: boolean;
}

/** A query on a snapshot more than `maxAge` steps old. */
export class QuerySnapshotStaleError extends Error {
  readonly age: number;
  readonly maxAge: number;
  constructor(age: number, maxAge: number) {
    super(`QuerySnapshot is ${age} steps old (maxAge ${maxAge}): take a new one with World.querySnapshot`);
    this.name = 'QuerySnapshotStaleError';
    this.age = age;
    this.maxAge = maxAge;
  }
}
/** A query on a disposed snapshot. */
export class QuerySnapshotDisposedError extends Error {
  constructor() {
    super('QuerySnapshot is disposed');
    this.name = 'QuerySnapshotDisposedError';
  }
}

export const DEFAULT_SNAPSHOT_RESULTS = 256;
const MAX_SNAPSHOT_RESULTS = 65536;
const BOUND_PAD = 1e-9;
/** The default options of every query: one frozen object, so a call allocates none. */
const IDENTITY: readonly number[] = Object.freeze([0, 0, 0, 1]);
const NO_OPTIONS: Readonly<ListQueryOptions & ClosestPointOptions> = Object.freeze({});
const EMPTY_LIST: SnapshotList<never> = Object.freeze({ hits: Object.freeze([]) as readonly never[], complete: true });

/** Check snapshot options (before a read is spent on them). */
export function checkSnapshotOptions(options: QuerySnapshotOptions): { maxAge: number; capacity: number } {
  const maxAge = options.maxAge ?? Infinity;
  if (typeof maxAge !== 'number' || !(maxAge >= 0)) throw new RangeError('querySnapshot: maxAge must be a number of steps, 0 or more (or Infinity)');
  const capacity = options.maxResults ?? DEFAULT_SNAPSHOT_RESULTS;
  if (!Number.isInteger(capacity) || capacity < 1 || capacity > MAX_SNAPSHOT_RESULTS) throw new RangeError(`querySnapshot: maxResults must be an integer in [1, ${MAX_SNAPSHOT_RESULTS}]`);
  return { maxAge, capacity };
}

/** What a snapshot is built from (World.querySnapshot, and tests with bodies that need no GPU). */
export interface SnapshotInit {
  /** What it is a snapshot of: the world. Its `stepCount` ages the snapshot. */
  source: { readonly stepCount: number };
  /** The step the poses are of (the read's stamp). */
  step: number;
  /** The bodies, as captured. */
  handles: readonly Body[];
  /** Position (xyz) then rotation (xyzw) of each, in order. */
  pose: ArrayLike<number>;
  /** Hulls collide as hulls (World.hullCollisions); else as their bounding box. */
  hullsCollide: boolean;
  options?: QuerySnapshotOptions;
}

type Hit = { t: number; i: number };

/** A handle's cooked mesh: a World body keeps it in its `StaticMeshInfo`, a hand-built handle (`QuerySnapshot.create`) gives the cook itself. */
function cookOf(mesh: StaticMeshInfo | CookedMesh | null | undefined): CookedMesh | null {
  if (!mesh) return null;
  return 'cooked' in mesh ? mesh.cooked : mesh;
}

export class QuerySnapshot {
  /** The simulation step the snapshot reflects (the `step` of the read it was made from). */
  readonly step: number;
  /** Bodies in the snapshot (a compound counts once). */
  readonly bodyCount: number;
  /** Most results of a list query. */
  readonly capacity: number;
  readonly maxAge: number;

  private readonly source: { readonly stepCount: number };
  /**
   * Per entry. A compound is one entry per part (a box, sphere, capsule or hull at the part's world pose), the
   * entries of one body adjacent; every other body is one entry.
   */
  private handles: Body[];
  /** The bodies and their poses as captured (a compound's own, not its parts'), and where each is, made by the first `poseOf`. */
  private captured: { handles: readonly Body[]; pose: ArrayLike<number> };
  private at: Map<Body, number> | null = null;
  private data: SnapshotData;
  private ids: Int32Array;
  private groups: Int32Array;
  /** World boxes, min xyz then max xyz per body. */
  private boxes: Float64Array;
  private bvh: BodyBvh;
  private gone = false;

  // Scratch, so a query allocates only the result it returns
  private readonly bs: BodySupport;
  private readonly qs = new QuerySupport();
  private readonly gjk = new Gjk();
  private readonly stackNode: Int32Array;
  private readonly stackT: Float64Array;
  private readonly vec = new Float64Array(8);
  private readonly normalScratch = new Float64Array(3);
  private readonly localRay = new Float64Array(7);
  private readonly hitOut = new Float64Array(5);
  private readonly concaveOut = new Float64Array(8);
  /** The part of each concave body the last overlap touched (empty with no concave body). */
  private parts: Int32Array;
  private concave = false;
  /** Per entry: its compound part, or -1 for a body that is not a compound. */
  private partOf: Int8Array;
  /** Per entry: the body's first entry (itself unless a compound's later part). */
  private owner: Int32Array;
  /** Per entry: the overlap query that last found its body (a compound is listed once). */
  private seen: Int32Array;
  private query = 0;
  private readonly localPoint = new Float64Array(3);
  private readonly box = new Float64Array(6);
  private readonly ro = new Float64Array(3);
  private readonly rd = new Float64Array(3);
  private readonly rinv = new Float64Array(3);
  private mask = 0;
  private ignored = new Int32Array(16);
  private ignoredCount = 0;
  private readonly listT: Float64Array;
  private readonly listI: Int32Array;
  private listCount = 0;
  private overflow = false;
  private readonly found: Int32Array;
  // Sweep result of the best candidate so far
  private readonly sweepPoint = new Float64Array(3);
  private readonly sweepNormal = new Float64Array(3);
  private sweepStarted = false;
  private readonly cand = { t: 0, i: 0 } as Hit;
  private sweepPart = 0;

  private constructor(init: SnapshotInit, capacity: number, maxAge: number) {
    // A compound becomes one entry per part, at the part's world pose; every other body one entry
    const entries = expandCompounds(init);
    const n = entries.handles.length;
    this.step = init.step;
    this.bodyCount = init.handles.length;
    this.capacity = capacity;
    this.maxAge = maxAge;
    this.source = init.source;
    this.handles = entries.handles;
    this.captured = { handles: init.handles, pose: init.pose };
    this.partOf = entries.partOf;
    this.owner = entries.owner;
    this.seen = new Int32Array(n);
    const data: SnapshotData = {
      count: n,
      kinds: new Uint8Array(n),
      pose: new Float64Array(7 * n),
      params: new Float64Array(3 * n),
      radius: new Float64Array(n),
      hulls: [],
      meshes: [],
    };
    const ids = new Int32Array(n);
    const groups = new Int32Array(n);
    const boxes = new Float64Array(6 * n);
    const hullIndex = new Map<HullSource, number>();
    const meshIndex = new Map<CookedMesh, number>();
    const ctx: EncodeContext = {
      mesh(source) {
        let index = meshIndex.get(source);
        if (index === undefined) {
          index = data.meshes.length;
          data.meshes.push(source);
          meshIndex.set(source, index);
        }
        return index;
      },
      hull(source) {
        let index = hullIndex.get(source);
        if (index === undefined) {
          index = data.hulls.length;
          data.hulls.push(copyHull(source));
          hullIndex.set(source, index);
        }
        return index;
      },
    };
    const local = new Float64Array(6);
    const m = new Float64Array(9);
    for (let i = 0; i < n; i++) {
      const h = entries.handles[i];
      const part = entries.partOf[i] >= 0 ? h.compound!.shape.children[entries.partOf[i]] : null;
      const asBox = h.shape === 'hull' && !init.hullsCollide;
      // A static mesh's body pose is `cookedMeshPose`'s already (World.addStaticMesh puts the body at the box centre)
      // (A hull part is a hull wherever: the geometry path collides it as one on every device)
      const source: SnapshotShapeSource = part ? { shape: part.shape, size: part.size, hull: part.hull ?? null }
        : asBox ? { shape: 'box', size: h.size, hull: null }
        : { shape: h.shape, size: h.size, hull: h.hull, mesh: cookOf(h.mesh) ?? h.heightfield?.queryMesh() ?? null };
      const kind = KERNEL_INDEX.get(source.shape);
      if (kind === undefined) throw new Error(`querySnapshot: no query kernel for the '${source.shape}' shape (every shape needs one in src/queries/snapshot before queries support it)`);
      data.kinds[i] = kind;
      if (KERNELS[kind].concave) this.concave = true;
      const q = [entries.pose[7 * i + 3], entries.pose[7 * i + 4], entries.pose[7 * i + 5], entries.pose[7 * i + 6]];
      const ql = Math.hypot(q[0], q[1], q[2], q[3]) || 1;
      for (let k = 0; k < 3; k++) data.pose[7 * i + k] = entries.pose[7 * i + k];
      for (let k = 0; k < 4; k++) data.pose[7 * i + 3 + k] = q[k] / ql;
      const kernel = KERNELS[kind];
      kernel.encode(source, data, i, ctx);
      rotationMatrix(data.pose[7 * i + 3], data.pose[7 * i + 4], data.pose[7 * i + 5], data.pose[7 * i + 6], m);
      if (kernel.worldBounds) {
        // The kernel's own world bounds (about the body's position)
        kernel.worldBounds(data, i, m, local);
        for (let k = 0; k < 3; k++) {
          boxes[6 * i + k] = data.pose[7 * i + k] + local[k] - BOUND_PAD;
          boxes[6 * i + 3 + k] = data.pose[7 * i + k] + local[3 + k] + BOUND_PAD;
        }
      } else {
        kernel.localBounds(data, i, local);
        // The local box (centre c, half e) turned: centre R c, half |R| e
        for (let k = 0; k < 3; k++) {
          let centre = data.pose[7 * i + k];
          let half = BOUND_PAD;
          for (let j = 0; j < 3; j++) {
            const c = 0.5 * (local[j] + local[3 + j]);
            const e = 0.5 * (local[3 + j] - local[j]);
            centre += m[3 * k + j] * c;
            half += Math.abs(m[3 * k + j]) * e;
          }
          boxes[6 * i + k] = centre - half;
          boxes[6 * i + 3 + k] = centre + half;
        }
      }
      ids[i] = h.id;
      groups[i] = h.group | 0;
    }
    this.data = data;
    this.ids = ids;
    this.groups = groups;
    this.boxes = boxes;
    this.bvh = new BodyBvh(boxes, n);
    this.bs = new BodySupport(data);
    const depth = this.bvh.depth + 2;
    this.stackNode = new Int32Array(depth);
    this.stackT = new Float64Array(depth);
    this.listT = new Float64Array(capacity);
    this.listI = new Int32Array(capacity);
    this.found = new Int32Array(capacity + 1);
    this.parts = new Int32Array(this.concave ? n : 0);
  }

  /** @internal Use World.querySnapshot. */
  static create(init: SnapshotInit): QuerySnapshot {
    const { maxAge, capacity } = checkSnapshotOptions(init.options ?? {});
    if (init.pose.length < 7 * init.handles.length) throw new RangeError('QuerySnapshot: a pose (7 numbers) for each body');
    return new QuerySnapshot(init, capacity, maxAge);
  }

  /** Steps the world has taken since the snapshot's step. */
  age(world: { readonly stepCount: number } = this.source): number {
    if (world !== this.source) throw new Error('QuerySnapshot.age: the snapshot is of another World');
    return world.stepCount - this.step;
  }

  get disposed(): boolean {
    return this.gone;
  }

  /** Free the copy: later queries throw. Calling it again does nothing. */
  dispose(): void {
    if (this.gone) return;
    this.gone = true;
    this.handles = [];
    this.captured = { handles: [], pose: [] };
    this.at = null;
    this.data = { count: 0, kinds: new Uint8Array(0), pose: new Float64Array(0), params: new Float64Array(0), radius: new Float64Array(0), hulls: [], meshes: [] };
    this.ids = new Int32Array(0);
    this.groups = new Int32Array(0);
    this.boxes = new Float64Array(0);
    this.bvh = new BodyBvh(this.boxes, 0);
    this.parts = new Int32Array(0);
    this.partOf = new Int8Array(0);
    this.owner = new Int32Array(0);
    this.seen = new Int32Array(0);
  }

  // --- Rays -------------------------------------------------------------------------------------

  /** The nearest body a ray hits, or null. Ties go to the lower-slotted body. */
  raycast(ray: Ray, options: QueryFilter = NO_OPTIONS): SnapshotRayHit | null {
    this.ready();
    const max = this.prepareRay(ray);
    this.prepareFilter(options);
    const hit = this.cand;
    hit.i = -1;
    hit.t = max;
    this.traceRay(max, hit, false);
    return hit.i < 0 ? null : this.rayHit(hit.i, hit.t);
  }

  /** Every body a ray hits, nearest first; with more than `maxResults`, the nearest ones and `complete: false`. */
  raycastAll(ray: Ray, options: ListQueryOptions = NO_OPTIONS): SnapshotList<SnapshotRayHit> {
    this.ready();
    const max = this.prepareRay(ray);
    this.prepareFilter(options);
    const limit = this.limit(options.maxResults);
    this.listCount = 0;
    this.overflow = false;
    this.traceRay(max, this.cand, true, limit);
    const hits: SnapshotRayHit[] = [];
    for (let k = 0; k < this.listCount; k++) hits.push(this.rayHit(this.listI[k], this.listT[k]));
    return Object.freeze({ hits: Object.freeze(hits), complete: !this.overflow });
  }

  private prepareRay(ray: Ray): number {
    const { ro, rd, rinv } = this;
    if (!ray || ray.origin.length !== 3 || ray.direction.length !== 3) throw new RangeError('QuerySnapshot ray: origin and direction need three components');
    let l = 0;
    for (let k = 0; k < 3; k++) {
      ro[k] = ray.origin[k];
      rd[k] = ray.direction[k];
      l += rd[k] * rd[k];
    }
    l = Math.sqrt(l);
    if (!(l > 0) || !Number.isFinite(l) || !Number.isFinite(ro[0] + ro[1] + ro[2])) throw new RangeError('QuerySnapshot ray: a finite origin and a nonzero finite direction');
    for (let k = 0; k < 3; k++) {
      rd[k] /= l;
      rinv[k] = rd[k] === 0 ? Infinity : 1 / rd[k];
    }
    const max = ray.maxDistance ?? Infinity;
    if (typeof max !== 'number' || !(max >= 0)) throw new RangeError('QuerySnapshot ray: maxDistance is 0 or more');
    return max;
  }

  /** Distance along the ray at which it enters the node's box (0 inside), or Infinity beyond `limit` or on a miss. */
  private enters(node: number, limit: number): number {
    const { ro, rd, rinv } = this;
    const b = this.bvh.bounds;
    let lo = 0;
    let hi = limit;
    for (let k = 0; k < 3; k++) {
      const mn = b[6 * node + k];
      const mx = b[6 * node + 3 + k];
      if (rd[k] === 0) {
        if (ro[k] < mn || ro[k] > mx) return Infinity;
        continue;
      }
      let a = (mn - ro[k]) * rinv[k];
      let c = (mx - ro[k]) * rinv[k];
      if (a > c) {
        const t = a;
        a = c;
        c = t;
      }
      if (a > lo) lo = a;
      if (c < hi) hi = c;
      if (lo > hi) return Infinity;
    }
    return lo;
  }

  /**
   * Walk the hierarchy along the ray, nearer child first. Closest (`list` false): `hit` holds the best
   * so far and shrinks the reach. List: bodies go into the sorted capacity-limited list.
   */
  private traceRay(max: number, hit: Hit, list: boolean, limit = 1): void {
    const bvh = this.bvh;
    if (!bvh.nodes) return;
    const { stackNode, stackT } = this;
    const bs = this.bs;
    let top = 0;
    const t0 = this.enters(0, max);
    if (t0 === Infinity) return;
    stackNode[top] = 0;
    stackT[top++] = t0;
    while (top) {
      top--;
      const node = stackNode[top];
      if (!list && stackT[top] > hit.t) continue;
      if (bvh.left[node] < 0) {
        const first = bvh.first[node];
        for (let s = first; s < first + bvh.count[node]; s++) {
          const i = bvh.order[s];
          if (!this.passes(i)) continue;
          bs.set(i);
          this.toBodyFrame(bs);
          this.localRay[6] = list ? max : hit.t;
          if (!KERNELS[this.data.kinds[i]].ray(this.data, i, this.localRay, this.hitOut)) continue;
          const t = this.hitOut[3];
          if (list) this.listInsert(t, i, limit);
          else if (t < hit.t || (t === hit.t && (hit.i < 0 || i < hit.i))) {
            hit.t = t;
            hit.i = i;
          }
        }
        continue;
      }
      const reach = list ? max : hit.t;
      const a = bvh.left[node];
      const b = bvh.right[node];
      const ta = this.enters(a, reach);
      const tb = this.enters(b, reach);
      // The nearer on top of the stack
      if (ta <= tb) {
        if (tb !== Infinity) { stackNode[top] = b; stackT[top++] = tb; }
        if (ta !== Infinity) { stackNode[top] = a; stackT[top++] = ta; }
      } else {
        if (ta !== Infinity) { stackNode[top] = a; stackT[top++] = ta; }
        if (tb !== Infinity) { stackNode[top] = b; stackT[top++] = tb; }
      }
    }
  }

  /** Keep the `limit` nearest (distance, then slot): insertion into the sorted list. A compound is listed once, at its nearest part. */
  private listInsert(t: number, i: number, limit: number): void {
    const { listT, listI } = this;
    if (this.partOf[i] >= 0) {
      const body = this.owner[i];
      for (let k = 0; k < this.listCount; k++) {
        if (this.owner[listI[k]] !== body) continue;
        if (listT[k] < t || (listT[k] === t && listI[k] < i)) return;
        // Nearer than the part listed: take that one out, then insert this
        for (let j = k + 1; j < this.listCount; j++) {
          listT[j - 1] = listT[j];
          listI[j - 1] = listI[j];
        }
        this.listCount--;
        break;
      }
    }
    let k = this.listCount;
    if (k >= limit) {
      this.overflow = true;
      const last = limit - 1;
      if (t > listT[last] || (t === listT[last] && i > listI[last])) return;
      k = last;
    } else this.listCount++;
    while (k > 0 && (listT[k - 1] > t || (listT[k - 1] === t && listI[k - 1] > i))) {
      listT[k] = listT[k - 1];
      listI[k] = listI[k - 1];
      k--;
    }
    listT[k] = t;
    listI[k] = i;
  }

  /** The query ray in the frame of body `bs`, into localRay (the reach, [6], is the caller's). */
  private toBodyFrame(bs: BodySupport): void {
    const { ro, rd, localRay } = this;
    const { r, p } = bs;
    const dx = ro[0] - p[0];
    const dy = ro[1] - p[1];
    const dz = ro[2] - p[2];
    localRay[0] = r[0] * dx + r[3] * dy + r[6] * dz;
    localRay[1] = r[1] * dx + r[4] * dy + r[7] * dz;
    localRay[2] = r[2] * dx + r[5] * dy + r[8] * dz;
    localRay[3] = r[0] * rd[0] + r[3] * rd[1] + r[6] * rd[2];
    localRay[4] = r[1] * rd[0] + r[4] * rd[1] + r[7] * rd[2];
    localRay[5] = r[2] * rd[0] + r[5] * rd[1] + r[8] * rd[2];
  }

  private rayHit(i: number, t: number): SnapshotRayHit {
    const { ro, rd, bs, normalScratch } = this;
    bs.set(i);
    this.toBodyFrame(bs);
    this.localRay[6] = Infinity;
    const kernel = KERNELS[this.data.kinds[i]];
    kernel.ray(this.data, i, this.localRay, this.hitOut);
    for (let k = 0; k < 3; k++) normalScratch[k] = this.hitOut[k];
    const hit: SnapshotRayHit = {
      body: this.handles[i],
      bodyId: this.ids[i],
      step: this.step,
      distance: t,
      point: Object.freeze([ro[0] + rd[0] * t, ro[1] + rd[1] * t, ro[2] + rd[2] * t]) as Vec3,
      // From inside the normal is -direction, exactly (not turned out of the body's frame and back); a mesh has no inside
      normal: t === 0 && !kernel.subshapes ? (Object.freeze([-rd[0], -rd[1], -rd[2]]) as Vec3) : this.worldNormal(normalScratch[0], normalScratch[1], normalScratch[2]),
    };
    return Object.freeze(kernel.subshapes ? { ...hit, subshape: this.hitOut[4] } : this.partOf[i] >= 0 ? { ...hit, subshape: this.partOf[i] } : hit);
  }

  // --- Overlaps ---------------------------------------------------------------------------------

  /** The bodies a shape at a pose overlaps (touching counts), by slot order. */
  overlap(shape: QueryShape, pose: QueryPose, options: ListQueryOptions = NO_OPTIONS): SnapshotList<SnapshotOverlapHit> {
    this.ready();
    const { qs, gjk, bs, box, found } = this;
    this.placeShape(shape, pose);
    this.prepareFilter(options);
    const limit = this.limit(options.maxResults);
    qs.bounds(box);
    const bvh = this.bvh;
    let count = 0;
    const query = ++this.query;
    if (bvh.nodes) {
      const { stackNode } = this;
      let top = 0;
      stackNode[top++] = 0;
      while (top && count <= limit) {
        const node = stackNode[--top];
        if (!this.nodeTouches(node, box)) continue;
        if (bvh.left[node] >= 0) {
          stackNode[top++] = bvh.right[node];
          stackNode[top++] = bvh.left[node];
          continue;
        }
        const first = bvh.first[node];
        for (let s = first; s < first + bvh.count[node] && count <= limit; s++) {
          const i = bvh.order[s];
          if (!this.bodyTouches(i, box) || !this.passes(i)) continue;
          // A compound found through one part is not tried again through another
          if (this.partOf[i] >= 0 && this.seen[this.owner[i]] === query) continue;
          const concave = KERNELS[this.data.kinds[i]].concave;
          if (concave) {
            // A surface (a mesh): the part it touches, side-independent
            const part = concave.overlap(this.data, i, bs.set(i), qs);
            if (part >= 0) {
              this.parts[i] = part;
              found[count++] = i;
            }
          } else if (gjk.within(qs, bs.set(i), qs.radius + this.data.radius[i])) {
            found[count++] = i;
            this.seen[this.owner[i]] = query;
          }
        }
      }
    }
    if (count === 0) return EMPTY_LIST;
    const complete = count <= limit;
    const kept = Math.min(count, limit);
    // By slot order: insertion for the few, the typed sort for a crowd
    if (kept > 32) found.subarray(0, kept).sort();
    else {
      for (let a = 1; a < kept; a++) {
        const v = found[a];
        let b = a;
        for (; b > 0 && found[b - 1] > v; b--) found[b] = found[b - 1];
        found[b] = v;
      }
    }
    const hits: SnapshotOverlapHit[] = [];
    for (let k = 0; k < kept; k++) hits.push(this.ref(found[k]));
    return Object.freeze({ hits: Object.freeze(hits), complete });
  }

  /**
   * Every surface within `margin` of a sphere or capsule, nearest first: one contact per solid (a compound's part), one
   * per triangle of a mesh or heightfield (front sides only, unless it is `doubleSided`). What a character controller,
   * a probe or a sticky hand needs: where the surfaces are, which way they face and how far off or how deep.
   */
  contacts(shape: SweepShape, pose: QueryPose, margin: number, options: ListQueryOptions = NO_OPTIONS): SnapshotList<SnapshotContact> {
    this.ready();
    if (!shape || (shape.type !== 'sphere' && shape.type !== 'capsule')) throw new RangeError("QuerySnapshot.contacts: a 'sphere' or 'capsule' shape");
    if (typeof margin !== 'number' || !Number.isFinite(margin) || margin < 0) throw new RangeError('QuerySnapshot.contacts: margin is finite and 0 or more');
    const { qs, gjk, bs, box, bvh, stackNode, concaveOut: out } = this;
    this.placeShape(shape, pose);
    this.prepareFilter(options);
    const limit = this.limit(options.maxResults);
    qs.bounds(box);
    for (let k = 0; k < 3; k++) {
      box[k] -= margin;
      box[3 + k] += margin;
    }
    const hits: SnapshotContact[] = [];
    const add = (i: number, distance: number, px: number, py: number, pz: number, nx: number, ny: number, nz: number, part: number): void => {
      const hit: SnapshotContact = {
        body: this.handles[i], bodyId: this.ids[i], step: this.step, distance,
        point: Object.freeze([px, py, pz]) as Vec3,
        normal: Object.freeze([nx, ny, nz]) as Vec3,
      };
      hits.push(Object.freeze(part >= 0 ? { ...hit, subshape: part } : this.withPart(i, hit)));
    };
    if (!bvh.nodes) return EMPTY_LIST;
    let top = 0;
    stackNode[top++] = 0;
    while (top) {
      const node = stackNode[--top];
      if (!this.nodeTouches(node, box)) continue;
      if (bvh.left[node] >= 0) {
        stackNode[top++] = bvh.right[node];
        stackNode[top++] = bvh.left[node];
        continue;
      }
      const first = bvh.first[node];
      for (let s = first; s < first + bvh.count[node]; s++) {
        const i = bvh.order[s];
        if (!this.bodyTouches(i, box) || !this.passes(i)) continue;
        const { concave } = KERNELS[this.data.kinds[i]];
        if (concave) {
          concave.contacts(this.data, i, bs.set(i), qs, margin, out, () => add(i, out[6], out[0], out[1], out[2], out[3], out[4], out[5], out[7]));
          continue;
        }
        const radius = this.data.radius[i];
        gjk.between(qs, bs.set(i));
        if (!gjk.intersect) {
          const gap = gjk.distance - qs.radius - radius;
          const { normal: n, pointB: b } = gjk;
          if (gap <= margin) add(i, gap, b[0] + n[0] * radius, b[1] + n[1] * radius, b[2] + n[2] * radius, n[0], n[1], n[2], -1);
          continue;
        }
        // The core is inside: out by the way nearest the point of the core that is nearest the body's middle
        const { r, p } = bs;
        const ax = qs.r[1], ay = qs.r[4], az = qs.r[7];
        const h = qs.type === CAPSULE ? qs.hy : 0;
        const t = Math.max(-h, Math.min(h, ax * (p[0] - qs.c[0]) + ay * (p[1] - qs.c[1]) + az * (p[2] - qs.c[2])));
        const x = qs.c[0] + ax * t, y = qs.c[1] + ay * t, z = qs.c[2] + az * t;
        const { localPoint: local, normalScratch: n } = this;
        local[0] = r[0] * (x - p[0]) + r[3] * (y - p[1]) + r[6] * (z - p[2]);
        local[1] = r[1] * (x - p[0]) + r[4] * (y - p[1]) + r[7] * (z - p[2]);
        local[2] = r[2] * (x - p[0]) + r[5] * (y - p[1]) + r[8] * (z - p[2]);
        KERNELS[this.data.kinds[i]].exitNormal(this.data, i, local, n);
        const [nx, ny, nz] = this.worldNormal(n[0], n[1], n[2]);
        // At least this deep: the core touches the solid
        add(i, -qs.radius - radius, x, y, z, nx, ny, nz, -1);
      }
    }
    if (!hits.length) return EMPTY_LIST;
    hits.sort((a, b) => a.distance - b.distance || a.bodyId - b.bodyId || (a.subshape ?? 0) - (b.subshape ?? 0));
    const complete = hits.length <= limit;
    if (!complete) hits.length = limit;
    return Object.freeze({ hits: Object.freeze(hits), complete });
  }

  /** Where a body was at the snapshot's step (position, then rotation x, y, z, w), or null when it is not in the snapshot. */
  poseOf(body: Body): { readonly position: Vec3; readonly rotation: Quat } | null {
    this.ready();
    const { handles, pose } = this.captured;
    this.at ??= new Map(handles.map((b, k) => [b, 7 * k]));
    const o = this.at.get(body);
    return o === undefined ? null : { position: [pose[o], pose[o + 1], pose[o + 2]], rotation: [pose[o + 3], pose[o + 4], pose[o + 5], pose[o + 6]] };
  }

  // --- Sweeps -----------------------------------------------------------------------------------

  /**
   * The first body a sphere or capsule hits moving `maxDistance` along `direction` (without
   * turning), or null: where it touches, and the surface normal there. A shape that starts touching
   * or overlapping a body hits it at distance 0.
   */
  sweep(shape: SweepShape, pose: QueryPose, direction: ArrayLike<number>, maxDistance: number, options: QueryFilter = NO_OPTIONS): SnapshotSweepHit | null {
    this.ready();
    if (!shape || (shape.type !== 'sphere' && shape.type !== 'capsule')) throw new RangeError("QuerySnapshot.sweep: a 'sphere' or 'capsule' shape");
    if (typeof maxDistance !== 'number' || !Number.isFinite(maxDistance) || maxDistance < 0) throw new RangeError('QuerySnapshot.sweep: maxDistance is finite and 0 or more');
    if (!direction || direction.length !== 3) throw new RangeError('QuerySnapshot.sweep: direction needs three components');
    const l = Math.sqrt(direction[0] * direction[0] + direction[1] * direction[1] + direction[2] * direction[2]);
    if (!(l > 0) || !Number.isFinite(l)) throw new RangeError('QuerySnapshot.sweep: a nonzero finite direction');
    const ux = direction[0] / l;
    const uy = direction[1] / l;
    const uz = direction[2] / l;
    const { qs, bs, box } = this;
    this.placeShape(shape, pose);
    this.prepareFilter(options);
    qs.bounds(box, ux * maxDistance, uy * maxDistance, uz * maxDistance);
    const bvh = this.bvh;
    let bestT = Infinity;
    let bestI = -1;
    const keepPoint = this.vec;
    if (bvh.nodes) {
      const { stackNode } = this;
      let top = 0;
      stackNode[top++] = 0;
      while (top) {
        const node = stackNode[--top];
        if (!this.nodeTouches(node, box)) continue;
        if (bvh.left[node] >= 0) {
          stackNode[top++] = bvh.right[node];
          stackNode[top++] = bvh.left[node];
          continue;
        }
        const first = bvh.first[node];
        for (let s = first; s < first + bvh.count[node]; s++) {
          const i = bvh.order[s];
          if (!this.bodyTouches(i, box) || !this.passes(i)) continue;
          const limit = bestI < 0 ? maxDistance : bestT;
          const concave = KERNELS[this.data.kinds[i]].concave;
          const t = concave ? this.concaveSweep(concave, bs.set(i), ux, uy, uz, limit) : this.timeOfImpact(bs.set(i), ux, uy, uz, limit);
          if (t < 0) continue;
          if (bestI < 0 || t < bestT || (t === bestT && i < bestI)) {
            bestT = t;
            bestI = i;
            keepPoint[0] = this.sweepPoint[0];
            keepPoint[1] = this.sweepPoint[1];
            keepPoint[2] = this.sweepPoint[2];
            keepPoint[3] = this.sweepNormal[0];
            keepPoint[4] = this.sweepNormal[1];
            keepPoint[5] = this.sweepNormal[2];
            keepPoint[6] = this.sweepStarted ? 1 : 0;
            keepPoint[7] = this.sweepPart;
          }
        }
      }
    }
    if (bestI < 0) return null;
    const hit: SnapshotSweepHit = {
      body: this.handles[bestI],
      bodyId: this.ids[bestI],
      step: this.step,
      distance: bestT,
      fraction: maxDistance > 0 ? bestT / maxDistance : 0,
      point: Object.freeze([keepPoint[0], keepPoint[1], keepPoint[2]]) as Vec3,
      normal: Object.freeze([keepPoint[3], keepPoint[4], keepPoint[5]]) as Vec3,
      startedOverlapping: keepPoint[6] === 1,
    };
    return Object.freeze(KERNELS[this.data.kinds[bestI]].subshapes ? { ...hit, subshape: keepPoint[7] } : this.withPart(bestI, hit));
  }

  /** A concave body's first touch (its travel, or -1); the details go where `timeOfImpact`'s do. */
  private concaveSweep(ops: ConcaveOps, bs: BodySupport, ux: number, uy: number, uz: number, limit: number): number {
    const out = this.concaveOut;
    const t = ops.sweep(this.data, bs.index, bs, this.qs, ux, uy, uz, limit, out);
    if (t < 0) return -1;
    for (let k = 0; k < 3; k++) {
      this.sweepPoint[k] = out[k];
      this.sweepNormal[k] = out[3 + k];
    }
    this.sweepStarted = out[6] === 1;
    this.sweepPart = out[7];
    return t;
  }

  /**
   * Conservative advancement: step the shape by the gap to the body divided by how fast it closes on
   * the closest-point normal (a separating plane, so it cannot overshoot), until they touch. The
   * touch is within `TOUCH` of exact; -1 for a miss beyond `limit`. Result details go to sweepPoint,
   * sweepNormal and sweepStarted.
   */
  private timeOfImpact(bs: BodySupport, ux: number, uy: number, uz: number, limit: number): number {
    const { qs, gjk } = this;
    const radius = this.data.radius[bs.index];
    const rSum = qs.radius + radius;
    const off = qs.offset;
    let t = 0;
    let gap = Infinity;
    for (let iteration = 0; iteration < ADVANCE_ITERATIONS; iteration++) {
      off[0] = ux * t;
      off[1] = uy * t;
      off[2] = uz * t;
      gjk.between(qs, bs);
      if (gjk.intersect) {
        // The cores overlap (the sphere's centre, the capsule's axis, is inside the body)
        this.sweepStarted = t === 0;
        this.sweepPoint[0] = qs.c[0] + off[0];
        this.sweepPoint[1] = qs.c[1] + off[1];
        this.sweepPoint[2] = qs.c[2] + off[2];
        this.sweepNormal[0] = -ux;
        this.sweepNormal[1] = -uy;
        this.sweepNormal[2] = -uz;
        off.fill(0);
        return t;
      }
      gap = gjk.distance - rSum;
      if (gap <= TOUCH) return this.touched(t, radius, t === 0);
      // Body-to-shape normal n: the plane's normal; the shape approaches at -u·n
      const closing = -(ux * gjk.normal[0] + uy * gjk.normal[1] + uz * gjk.normal[2]);
      if (!(closing > 1e-12)) {
        off.fill(0);
        return -1;
      }
      t += gap / closing;
      if (t > limit) {
        off.fill(0);
        return -1;
      }
    }
    // Slow convergence (a grazing edge): a hit if it all but touches
    if (gap <= 1e3 * TOUCH) return this.touched(t, radius, false);
    off.fill(0);
    return -1;
  }

  /** Record the touch at travel t: the body's closest point (grown by its radius) and normal. */
  private touched(t: number, radius: number, started: boolean): number {
    const { gjk, sweepPoint, sweepNormal } = this;
    for (let k = 0; k < 3; k++) {
      sweepNormal[k] = gjk.normal[k];
      sweepPoint[k] = gjk.pointB[k] + gjk.normal[k] * radius;
    }
    this.sweepStarted = started;
    this.qs.offset.fill(0);
    return t;
  }

  // --- Closest point ----------------------------------------------------------------------------

  /** The nearest body to a point, and the nearest point of its solid. */
  closestPoint(point: ArrayLike<number>, options: ClosestPointOptions = NO_OPTIONS): SnapshotClosestHit | null {
    this.ready();
    if (!point || point.length !== 3 || !Number.isFinite(point[0] + point[1] + point[2])) throw new RangeError('QuerySnapshot.closestPoint: a finite point');
    const reach = options.maxDistance ?? Infinity;
    if (typeof reach !== 'number' || !(reach >= 0)) throw new RangeError('QuerySnapshot.closestPoint: maxDistance is 0 or more');
    this.prepareFilter(options);
    const { qs, gjk, bs, stackNode, stackT } = this;
    const px = point[0];
    const py = point[1];
    const pz = point[2];
    qs.type = SPHERE;
    qs.radius = 0;
    qs.c[0] = px;
    qs.c[1] = py;
    qs.c[2] = pz;
    qs.offset.fill(0);
    const bvh = this.bvh;
    let best = reach;
    let bestI = -1;
    if (bvh.nodes) {
      let top = 0;
      stackNode[top] = 0;
      stackT[top++] = this.distanceToNode(0, px, py, pz);
      while (top) {
        top--;
        const node = stackNode[top];
        if (stackT[top] > best) continue;
        if (bvh.left[node] < 0) {
          const first = bvh.first[node];
          for (let s = first; s < first + bvh.count[node]; s++) {
            const i = bvh.order[s];
            if (!this.passes(i)) continue;
            const concave = KERNELS[this.data.kinds[i]].concave;
            let d: number;
            if (concave) {
              d = concave.closest(this.data, i, bs.set(i), px, py, pz, best, this.concaveOut);
              if (d === Infinity) continue;
            } else {
              gjk.between(qs, bs.set(i));
              d = gjk.intersect ? 0 : Math.max(0, gjk.distance - this.data.radius[i]);
            }
            if (d < best || (d === best && (bestI < 0 || i < bestI))) {
              best = d;
              bestI = i;
            }
          }
          continue;
        }
        const a = bvh.left[node];
        const b = bvh.right[node];
        const da = this.distanceToNode(a, px, py, pz);
        const db = this.distanceToNode(b, px, py, pz);
        if (da <= db) {
          if (db <= best) { stackNode[top] = b; stackT[top++] = db; }
          if (da <= best) { stackNode[top] = a; stackT[top++] = da; }
        } else {
          if (da <= best) { stackNode[top] = a; stackT[top++] = da; }
          if (db <= best) { stackNode[top] = b; stackT[top++] = db; }
        }
      }
    }
    if (bestI < 0) return null;
    const winner = KERNELS[this.data.kinds[bestI]].concave;
    if (winner) {
      // A surface: no inside; the nearest point, and the normal from it to the point
      const out = this.concaveOut;
      winner.closest(this.data, bestI, bs.set(bestI), px, py, pz, Infinity, out);
      return Object.freeze({
        body: this.handles[bestI],
        bodyId: this.ids[bestI],
        step: this.step,
        distance: best,
        point: Object.freeze([out[0], out[1], out[2]]) as Vec3,
        normal: Object.freeze([out[3], out[4], out[5]]) as Vec3,
        inside: false,
        subshape: out[6],
      });
    }
    // Redo the winner for its point and normal (the scratch holds the last one tried)
    gjk.between(qs, bs.set(bestI));
    const radius = this.data.radius[bestI];
    const inside = gjk.intersect || gjk.distance <= radius;
    if (inside) {
      const { r, p } = bs;
      const dx = px - p[0];
      const dy = py - p[1];
      const dz = pz - p[2];
      const n = this.normalScratch;
      const local = this.localPoint;
      local[0] = r[0] * dx + r[3] * dy + r[6] * dz;
      local[1] = r[1] * dx + r[4] * dy + r[7] * dz;
      local[2] = r[2] * dx + r[5] * dy + r[8] * dz;
      KERNELS[this.data.kinds[bestI]].exitNormal(this.data, bestI, local, n);
      return Object.freeze(this.withPart(bestI, {
        body: this.handles[bestI],
      bodyId: this.ids[bestI],
      step: this.step,
        distance: 0,
        point: Object.freeze([px, py, pz]) as Vec3,
        normal: this.worldNormal(n[0], n[1], n[2]),
        inside: true,
      }));
    }
    const n = gjk.normal;
    return Object.freeze(this.withPart(bestI, {
      body: this.handles[bestI],
      bodyId: this.ids[bestI],
      step: this.step,
      distance: gjk.distance - radius,
      point: Object.freeze([gjk.pointB[0] + n[0] * radius, gjk.pointB[1] + n[1] * radius, gjk.pointB[2] + n[2] * radius]) as Vec3,
      normal: Object.freeze([n[0], n[1], n[2]]) as Vec3,
      inside: false,
    }));
  }

  private distanceToNode(node: number, px: number, py: number, pz: number): number {
    const b = this.bvh.bounds;
    const dx = Math.max(b[6 * node] - px, 0, px - b[6 * node + 3]);
    const dy = Math.max(b[6 * node + 1] - py, 0, py - b[6 * node + 4]);
    const dz = Math.max(b[6 * node + 2] - pz, 0, pz - b[6 * node + 5]);
    return Math.sqrt(dx * dx + dy * dy + dz * dz);
  }

  // --- Shared -----------------------------------------------------------------------------------

  private ready(): void {
    if (this.gone) throw new QuerySnapshotDisposedError();
    const age = this.source.stepCount - this.step;
    if (age > this.maxAge) throw new QuerySnapshotStaleError(age, this.maxAge);
  }

  private limit(requested: number | undefined): number {
    if (requested === undefined) return this.capacity;
    if (!Number.isInteger(requested) || requested < 1 || requested > this.capacity) throw new RangeError(`QuerySnapshot: maxResults is an integer in [1, ${this.capacity}] (the snapshot's capacity)`);
    return requested;
  }

  private prepareFilter(options: QueryFilter): void {
    const mask = options.collidesWith ?? 0xffffffff;
    if (!Number.isInteger(mask) || mask < 0 || mask > 0xffffffff) throw new RangeError('QuerySnapshot: collidesWith must be a u32 mask');
    this.mask = mask | 0;
    const ignore = options.ignore;
    this.ignoredCount = 0;
    if (!ignore) return;
    if (this.ignored.length < ignore.length) this.ignored = new Int32Array(ignore.length);
    for (const body of ignore) {
      if (!body || (body as { world?: unknown }).world !== this.source) throw new Error('QuerySnapshot: ignore takes bodies of the snapshot\'s World');
      this.ignored[this.ignoredCount++] = body.id;
    }
  }

  private passes(i: number): boolean {
    if ((this.groups[i] & this.mask) === 0) return false;
    for (let k = 0; k < this.ignoredCount; k++) if (this.ignored[k] === this.ids[i]) return false;
    return true;
  }

  private nodeTouches(node: number, box: Float64Array): boolean {
    const b = this.bvh.bounds;
    const o = 6 * node;
    return b[o] <= box[3] && b[o + 3] >= box[0] && b[o + 1] <= box[4] && b[o + 4] >= box[1] && b[o + 2] <= box[5] && b[o + 5] >= box[2];
  }

  private bodyTouches(i: number, box: Float64Array): boolean {
    const b = this.boxes;
    const o = 6 * i;
    return b[o] <= box[3] && b[o + 3] >= box[0] && b[o + 1] <= box[4] && b[o + 4] >= box[1] && b[o + 2] <= box[5] && b[o + 5] >= box[2];
  }

  private ref(i: number): SnapshotBodyRef {
    if (KERNELS[this.data.kinds[i]].subshapes) return Object.freeze({ body: this.handles[i], bodyId: this.ids[i], step: this.step, subshape: this.parts[i] });
    return Object.freeze(this.withPart(i, { body: this.handles[i], bodyId: this.ids[i], step: this.step }));
  }

  /** A result on a compound's part gains `subshape`, the part (absent on every other body). */
  private withPart<T extends SnapshotBodyRef>(i: number, hit: T): T {
    return this.partOf[i] >= 0 ? { ...hit, subshape: this.partOf[i] } : hit;
  }

  /** A body-frame direction as a world unit vector (the last body set on `bs`). */
  private worldNormal(x: number, y: number, z: number): Vec3 {
    const { r } = this.bs;
    const nx = r[0] * x + r[1] * y + r[2] * z;
    const ny = r[3] * x + r[4] * y + r[5] * z;
    const nz = r[6] * x + r[7] * y + r[8] * z;
    const l = Math.sqrt(nx * nx + ny * ny + nz * nz) || 1;
    return Object.freeze([nx / l, ny / l, nz / l]) as Vec3;
  }

  /** Validate a query shape and pose, and set it on the query support. */
  private placeShape(shape: QueryShape, pose: QueryPose): void {
    const { qs } = this;
    if (!shape || !pose || !pose.position || pose.position.length !== 3) throw new RangeError('QuerySnapshot: a query shape and a pose with a three-component position');
    if (shape.type === 'sphere') {
      qs.type = SPHERE;
      qs.radius = finite(shape.radius, 'a sphere radius');
      qs.hx = qs.hy = qs.hz = 0;
    } else if (shape.type === 'capsule') {
      qs.type = CAPSULE;
      qs.radius = finite(shape.radius, 'a capsule radius');
      qs.hy = 0.5 * finite(shape.height, 'a capsule height');
      qs.hx = qs.hz = 0;
    } else if (shape.type === 'box') {
      if (!shape.size || shape.size.length !== 3) throw new RangeError('QuerySnapshot: a box size needs three components');
      qs.type = BOX;
      qs.radius = 0;
      qs.hx = 0.5 * finite(shape.size[0], 'a box size');
      qs.hy = 0.5 * finite(shape.size[1], 'a box size');
      qs.hz = 0.5 * finite(shape.size[2], 'a box size');
    } else throw new RangeError("QuerySnapshot: a query shape is 'sphere', 'box' or 'capsule'");
    const q = pose.rotation ?? IDENTITY;
    if (q.length !== 4) throw new RangeError('QuerySnapshot: a rotation needs four components (x, y, z, w)');
    const ql = Math.sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]);
    if (!(ql > 0) || !Number.isFinite(ql)) throw new RangeError('QuerySnapshot: a finite nonzero rotation');
    for (let k = 0; k < 3; k++) qs.c[k] = finite(pose.position[k], 'a position', -Infinity);
    rotationMatrix(q[0] / ql, q[1] / ql, q[2] / ql, q[3] / ql, qs.r);
    qs.offset.fill(0);
  }
}

/**
 * The snapshot's entries: each body's handle and pose, but a compound's parts (box, sphere, capsule or hull, in the
 * compound's principal frame: `Body.compound`) each as an entry of its own at its world pose, adjacent.
 */
function expandCompounds(init: SnapshotInit): { handles: Body[]; pose: Float64Array; partOf: Int8Array; owner: Int32Array } {
  let n = 0;
  for (const h of init.handles) n += h.shape === 'compound' && h.compound ? h.compound.shape.children.length : 1;
  const handles: Body[] = new Array(n);
  const pose = new Float64Array(7 * n);
  const partOf = new Int8Array(n).fill(-1);
  const owner = new Int32Array(n);
  let e = 0;
  for (let b = 0; b < init.handles.length; b++) {
    const h = init.handles[b];
    const o = 7 * b;
    const children = h.shape === 'compound' && h.compound ? h.compound.shape.children : null;
    if (!children) {
      handles[e] = h;
      owner[e] = e;
      for (let k = 0; k < 7; k++) pose[7 * e + k] = init.pose[o + k];
      e++;
      continue;
    }
    const first = e;
    const ql = Math.hypot(init.pose[o + 3], init.pose[o + 4], init.pose[o + 5], init.pose[o + 6]) || 1;
    const x = init.pose[o + 3] / ql;
    const y = init.pose[o + 4] / ql;
    const z = init.pose[o + 5] / ql;
    const w = init.pose[o + 6] / ql;
    for (let c = 0; c < children.length; c++) {
      const { position: p, rotation: r } = children[c];
      handles[e] = h;
      owner[e] = first;
      partOf[e] = c;
      // The part's centre: the body's position plus its offset turned (v + 2w(u × v) + 2u × (u × v))
      const tx = 2 * (y * p[2] - z * p[1]);
      const ty = 2 * (z * p[0] - x * p[2]);
      const tz = 2 * (x * p[1] - y * p[0]);
      pose[7 * e] = init.pose[o] + (p[0] + w * tx + (y * tz - z * ty));
      pose[7 * e + 1] = init.pose[o + 1] + (p[1] + w * ty + (z * tx - x * tz));
      pose[7 * e + 2] = init.pose[o + 2] + (p[2] + w * tz + (x * ty - y * tx));
      // Its turn: the body's then the part's (q_body q_part)
      pose[7 * e + 3] = w * r[0] + x * r[3] + y * r[2] - z * r[1];
      pose[7 * e + 4] = w * r[1] - x * r[2] + y * r[3] + z * r[0];
      pose[7 * e + 5] = w * r[2] + x * r[1] - y * r[0] + z * r[3];
      pose[7 * e + 6] = w * r[3] - x * r[0] - y * r[1] - z * r[2];
      e++;
    }
  }
  return { handles, pose, partOf, owner };
}

function finite(v: number, what: string, floor = 0): number {
  if (typeof v !== 'number' || !Number.isFinite(v) || v < floor) throw new RangeError(`QuerySnapshot: ${what} must be a finite number, ${floor} or more`);
  return v;
}

/** A swept shape and a body count as touching within this distance. */
const TOUCH = 1e-9;
const ADVANCE_ITERATIONS = 64;
