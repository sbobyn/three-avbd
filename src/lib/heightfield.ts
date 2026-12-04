// Heightfields for World.addHeightfield (docs/WORLD_COLLIDERS_DESIGN.md §2, §7.2, STE-3343 WC-8): the options
// checked, and what a heightfield body keeps. The grid, quantisation and the snapshot's mesh are
// src/queries/heightfield.ts; the record, ../avbd3d/gpu/geometry-buffer.ts packHeightfieldRecord.

import { heightfieldQueryMesh, type Heightfield } from '../queries/heightfield.ts';
import type { CookedMesh } from '../queries/mesh-cook.ts';
import { checkAssetId } from './static-mesh.ts';
import type { Quat, Vec3 } from './world.ts';

export interface HeightfieldOptions {
  /** rows × columns heights in metres, row-major: row i along z, column j along x. */
  heights: ArrayLike<number>;
  /** Samples along z and along x, 2 to 1025 each. */
  rows: number;
  columns: number;
  /** [x, z] extent in metres: the grid is centred on its own origin (local up +y). */
  size: [number, number] | readonly [number, number];
  /** Where the heightfield's own frame goes (its grid centre at height 0; default the origin, unturned). */
  position?: Vec3;
  rotation?: Quat;
  /** One per cell ((rows - 1) × (columns - 1), row-major): nonzero is a hole (no triangles; its sides are borders). */
  holes?: ArrayLike<number>;
  /** 'u16' quanta (default when they are 1 mm or finer; else f32, with a warning) or 'f32'. */
  precision?: 'u16' | 'f32';
  friction?: number;
  group?: number;
  collidesWith?: number;
  reportContacts?: boolean;
  /**
   * The id a scene spec names this grid by (STE-3733, docs/SCENE_SPEC.md "Version 4"): `world.describe()` writes
   * the heightfield as `{ asset, hash }`, the hash `sceneAssetHash` of its rows, columns, heights and holes.
   * Without one, a World holding it does not describe (a spec does not hold heights).
   */
  asset?: string;
}

/** What a heightfield body keeps: the prepared grid, and where its record is. */
export interface HeightfieldInfo {
  readonly heightfield: Heightfield;
  /** The record's header in the geometry buffer (vec4s) and its size. */
  readonly offset: number;
  readonly vec4s: number;
  /** The heightfield's own frame's point p is at local p - center (center = (0, yc, 0)). */
  readonly center: Readonly<Vec3>;
  /** The grid as a cooked triangle mesh, for query snapshots: made on the first snapshot that has the body, then shared. */
  queryMesh(): CookedMesh;
}

/** A heightfield body's info (its query mesh made lazily, once). */
export function heightfieldInfo(heightfield: Heightfield, offset: number, vec4s: number): HeightfieldInfo {
  let mesh: CookedMesh | null = null;
  return Object.freeze({
    heightfield, offset, vec4s,
    center: Object.freeze([...heightfield.center]) as Readonly<Vec3>,
    queryMesh: () => (mesh ??= heightfieldQueryMesh(heightfield)),
  });
}

/** The options addHeightfield refuses (the grid's own are checked by prepareHeightfield). */
export function checkHeightfieldOptions(options: HeightfieldOptions & Record<string, unknown>, what: string): void {
  if (!options || typeof options !== 'object') throw new TypeError(`${what}: options { heights, rows, columns, size, ... }`);
  for (const key of ['sensor', 'density', 'massProperties', 'velocity', 'angularVelocity', 'gravityScale', 'damping']) {
    if (options[key] !== undefined) throw new Error(`${what}: heightfields are fixed and never sensors; '${key}' does not apply`);
  }
  if (options.fixed === false) throw new Error(`${what}: heightfields are fixed (dynamic heightfields are not supported)`);
  checkAssetId(options.asset, what);
}
