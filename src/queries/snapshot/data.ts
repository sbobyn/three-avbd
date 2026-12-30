// The CPU-side copy of the bodies a query snapshot answers from, as flat typed arrays (no object per
// body), and the contract a per-shape kernel fulfils. Every shape lives in its own file (box.ts,
// sphere.ts, capsule.ts, hull.ts, mesh.ts) with one entry in the table in kernels.ts: adding a world shape is a new
// file and that entry, nothing else (docs/API.md "Queries").

import type { CookedMesh } from '../mesh-cook.ts';
import type { QuerySupport } from './query-shape.ts';
import type { BodySupport } from './support.ts';

/** What the snapshot needs of a body handle to copy its shape (a structural subset of `Body`). */
export interface SnapshotShapeSource {
  /** The shape's name: 'box', 'sphere', 'capsule', 'hull', 'mesh' (and later shapes: their kernel's `shape`). */
  readonly shape: string;
  /** Full widths, as `Body.size`. */
  readonly size: ArrayLike<number>;
  readonly hull: HullSource | null;
  /** A 'mesh' body's cooked triangle mesh (`cookTriangleMesh`), shared by every snapshot and never copied; its pose is `cookedMeshPose`'s. A 'heightfield' body's grid as one (`heightfieldQueryMesh`), at the body's pose. */
  readonly mesh?: CookedMesh | null;
}

/** A hull's faces and vertices in the body's own (principal) frame, as `HullShape` holds them. */
export interface HullSource {
  readonly vertices: ArrayLike<number>;
  readonly faces: ReadonlyArray<{ readonly normal: ArrayLike<number>; readonly d: number }>;
}

/** A hull copied to f64, once per distinct `HullShape`. */
export interface HullData {
  vertices: Float64Array;
  count: number;
  /** Outward unit normals (3 a face) and plane offsets (n·x = d). */
  normals: Float64Array;
  offsets: Float64Array;
  faces: number;
  min: [number, number, number];
  max: [number, number, number];
}

export interface SnapshotData {
  count: number;
  /** Per body: its kernel's index in KERNELS. */
  kinds: Uint8Array;
  /** Position (xyz) and unit rotation (xyzw) per body. */
  pose: Float64Array;
  /** Three numbers per body, the kernel's own (a box's half extents; a capsule's half segment; a hull's index into `hulls`). */
  params: Float64Array;
  /** Radius around the body's core: a sphere's or capsule's; 0 for polytopes. */
  radius: Float64Array;
  hulls: HullData[];
  /** Cooked meshes, once per distinct mesh (referenced, not copied). */
  meshes: CookedMesh[];
}

/** Everything a kernel writes goes to caller-owned scratch: nothing here allocates. */
export interface ShapeKernel {
  readonly shape: string;
  /** Copy the body's shape into slot i (`ctx.hull` finds or adds a hull's data). */
  encode(source: SnapshotShapeSource, d: SnapshotData, i: number, ctx: EncodeContext): void;
  /** The shape's bounds in its own frame: min xyz, max xyz into out[0..6]. */
  localBounds(d: SnapshotData, i: number, out: Float64Array): void;
  /**
   * Optional: the shape's bounds in world axes about the body's position, for the body turned by
   * the row-major rotation m: min xyz, max xyz into out[0..6]. Without it the snapshot turns
   * `localBounds`' box, which is exact only for a box; a shape that is tighter than its local box
   * once turned (a capsule) gives its own.
   */
  worldBounds?(d: SnapshotData, i: number, m: Float64Array, out: Float64Array): void;
  /**
   * The point of the convex core farthest along dir[0..3], in the body's frame (out[0..3]). The core
   * is the shape less its `radius`: a sphere's is its centre, a capsule's its segment, a box's the box.
   */
  support(d: SnapshotData, i: number, dir: Float64Array, out: Float64Array): void;
  /**
   * A ray (ray[0..3] origin, ray[3..6] unit direction, ray[6] the farthest distance; all in the body's
   * frame) against the solid. A hit sets out[3] to the distance to the surface (0 from inside, with
   * the normal -direction) and out[0..3] to the outward normal there, and returns true.
   * (Arguments go in scratch arrays, not parameters, so a call boxes no numbers.)
   */
  ray(d: SnapshotData, i: number, ray: Float64Array, out: Float64Array): boolean;
  /** The outward unit normal of the surface nearest a point inside the solid (p[0..3], body frame), into out[0..3]. */
  exitNormal(d: SnapshotData, i: number, p: Float64Array, out: Float64Array): void;
  /** Results carry `subshape` (this body's part that was hit: a mesh's source triangle). */
  readonly subshapes?: boolean;
  /**
   * A shape that is not a convex core (a mesh) answers overlaps, sweeps and closest points itself
   * instead of through `support` and GJK. A body of such a shape is a surface: it has no inside.
   */
  readonly concave?: ConcaveOps;
}

/** A body that answers the snapshot's queries without a convex core. Every query shape is in the world frame. */
export interface ConcaveOps {
  /** The part (source triangle) of body i the query shape touches, or -1. */
  overlap(d: SnapshotData, i: number, bs: BodySupport, qs: QuerySupport): number;
  /**
   * The shape moved along the unit direction (ux, uy, uz) against body i: the travel at which it first
   * touches (no more than `limit`), or -1. `out`: touch point xyz, normal xyz (body to shape), 1 when it
   * started touching, the part hit.
   */
  sweep(d: SnapshotData, i: number, bs: BodySupport, qs: QuerySupport, ux: number, uy: number, uz: number, limit: number, out: Float64Array): number;
  /**
   * The nearest point of body i to a world point, no farther than `limit`: the distance (Infinity if
   * none), and into `out` the point xyz, the normal xyz (from the point toward the query point) and the part.
   */
  closest(d: SnapshotData, i: number, bs: BodySupport, px: number, py: number, pz: number, limit: number, out: Float64Array): number;
  /**
   * Every part (triangle) of body i within `margin` of the sphere or capsule `qs`, one `emit` each with `out` holding the
   * part's nearest point xyz, the normal xyz (part to shape), the gap (negative when they overlap) and the part.
   */
  contacts(d: SnapshotData, i: number, bs: BodySupport, qs: QuerySupport, margin: number, out: Float64Array, emit: () => void): void;
}

export interface EncodeContext {
  /** The index in `hulls` of this hull's data, copying it on first sight. */
  hull(source: HullSource): number;
  /** The index in `meshes` of this cooked mesh, adding it on first sight. */
  mesh(source: CookedMesh): number;
}
