// Static triangle meshes for World.addStaticMesh (docs/WORLD_COLLIDERS_DESIGN.md §7.1, STE-3343 WC-4): the
// input (a three.js BufferGeometry or plain arrays) read into cook input, the options checked, and the cooked
// mesh's body box. The cook is src/queries/mesh-cook.ts; the record and its upload, ../avbd3d/gpu/geometry-buffer.ts.

import type { CookInput, CookReport, CookedMesh } from '../queries/mesh-cook.ts';
import type { Quat, Vec3 } from './world.ts';

/** A triangle mesh as arrays: x, y, z per vertex, and three indices per triangle (omitted: every three vertices). */
export interface StaticMeshArrays {
  positions: ArrayLike<number>;
  indices?: ArrayLike<number>;
}

/** What addStaticMesh reads of a three.js BufferGeometry: its position attribute (interleaved too) and index. */
export interface StaticMeshBufferGeometry {
  getAttribute(name: 'position'): { readonly count: number; getX(i: number): number; getY(i: number): number; getZ(i: number): number } | undefined;
  readonly index: { readonly count: number; getX(i: number): number } | null;
}

export type StaticMeshGeometry = StaticMeshArrays | StaticMeshBufferGeometry;

export interface StaticMeshOptions {
  /** Where the geometry's own frame goes (default the origin, unturned). */
  position?: Vec3;
  rotation?: Quat;
  friction?: number;
  restitution?: number;
  group?: number;
  collidesWith?: number;
  reportContacts?: boolean;
  /** As BodyOptions.minContactImpulse: begins below this impulse (N·s) are not delivered. Default 0. */
  minContactImpulse?: number;
  /** Report positive normal loads at or above this force (N) each solved step via World.onContactForce.
   * Independent of reportContacts. Either body can request the event. Default null (off). */
  contactForceThreshold?: number | null;
  /** Every triangle collides from both sides (§1.5). Default false: from the side its winding faces (counter-clockwise seen from the front). */
  doubleSided?: boolean;
  /** Degrees: a convex crease sharper than this is an active edge (§1.4). Default 5. */
  edgeAngle?: number;
  /** Weld tolerance, relative to the bounding box diagonal. Default 1e-5. */
  weld?: number;
  /**
   * The id a scene spec names this geometry by (STE-3733, docs/SCENE_SPEC.md "Version 4"): `world.describe()`
   * writes the mesh as `{ asset, hash }`, the hash `sceneAssetHash` of its positions and indices. Without one, a
   * World holding the mesh does not describe (a spec does not hold triangles).
   */
  asset?: string;
}

/** What a mesh body keeps: the cook's report, and where its record is. */
export interface StaticMeshInfo {
  readonly cook: Readonly<CookReport>;
  /** The cooked arrays, kept for query snapshots (`World.querySnapshot`), which share and never copy them. */
  readonly cooked: CookedMesh;
  /** The record's header in the geometry buffer (vec4s) and its size. */
  readonly offset: number;
  readonly vec4s: number;
  /** Mesh-local position of the input frame's point p is p - center. */
  readonly center: Readonly<Vec3>;
  /** The cook options as given (doubleSided as cooked), for `world.describe()`. */
  readonly options: Readonly<{ doubleSided: boolean; edgeAngle?: number; weld?: number }>;
}

/** The cook input of a geometry (copied), or a TypeError naming what is wrong. */
export function staticMeshInput(geometry: StaticMeshGeometry, what: string): CookInput {
  if (!geometry || typeof geometry !== 'object') throw new TypeError(`${what}: a BufferGeometry or { positions, indices? }`);
  if ('getAttribute' in geometry && typeof geometry.getAttribute === 'function') {
    const position = geometry.getAttribute('position');
    if (!position) throw new TypeError(`${what}: the geometry has no position attribute`);
    const positions = new Float64Array(3 * position.count);
    for (let i = 0; i < position.count; i++) {
      positions[3 * i] = position.getX(i);
      positions[3 * i + 1] = position.getY(i);
      positions[3 * i + 2] = position.getZ(i);
    }
    const index = geometry.index;
    if (!index) return { positions };
    const indices = new Uint32Array(index.count);
    for (let i = 0; i < index.count; i++) indices[i] = index.getX(i);
    return { positions, indices };
  }
  const { positions, indices } = geometry as StaticMeshArrays;
  if (!positions || typeof positions.length !== 'number') throw new TypeError(`${what}: positions must be an array of x, y, z per vertex`);
  return { positions: Float64Array.from(positions), ...(indices !== undefined ? { indices: Array.from(indices) } : {}) };
}

/** The options addStaticMesh refuses, and the cook's own options checked. */
export function checkStaticMeshOptions(options: StaticMeshOptions & Record<string, unknown>, what: string): void {
  if (!options || typeof options !== 'object') throw new TypeError(`${what}: options must be an object`);
  for (const key of ['sensor', 'density', 'massProperties', 'velocity', 'angularVelocity', 'gravityScale', 'damping']) {
    if (options[key] !== undefined) throw new Error(`${what}: static meshes are fixed and never sensors; '${key}' does not apply`);
  }
  if (options.fixed === false) throw new Error(`${what}: static meshes are fixed (dynamic meshes are not supported)`);
  if (options.doubleSided !== undefined && typeof options.doubleSided !== 'boolean') throw new TypeError(`${what}: doubleSided must be a boolean`);
  if (options.edgeAngle !== undefined && !(typeof options.edgeAngle === 'number' && options.edgeAngle >= 0 && options.edgeAngle <= 180)) throw new RangeError(`${what}: edgeAngle must be degrees from 0 to 180`);
  if (options.weld !== undefined && !(typeof options.weld === 'number' && options.weld >= 0 && Number.isFinite(options.weld))) throw new RangeError(`${what}: weld must be finite and at least 0`);
  checkAssetId(options.asset, what);
}

/** An `asset` id (addStaticMesh, addHeightfield): a non-empty string when given. */
export function checkAssetId(asset: unknown, what: string): void {
  if (asset !== undefined && !(typeof asset === 'string' && asset.length > 0)) throw new TypeError(`${what}: asset must be a non-empty string (the id a scene spec names the geometry by)`);
}

/**
 * A mesh body's box from the cooked local bounds (vertices are relative to the cook's `center`): full widths,
 * symmetric about the body's centre, at least a micrometre so a flat mesh keeps a positive, normal f32 size.
 */
export function staticMeshSize(boxMin: readonly number[], boxMax: readonly number[]): Vec3 {
  return [0, 1, 2].map((a) => Math.max(2 * Math.max(Math.abs(boxMin[a]), Math.abs(boxMax[a])), 1e-6)) as Vec3;
}
