// The collider sidecar (docs/MESH_INGEST_DESIGN.md §4.2, decision 6; STE-3770): `chair.glb` → `chair.collider.json`,
// a cooked collider as the scene spec's own records (HullSpec, CompoundPartSpec), with the hash of the mesh it was
// cooked from, the options and the error report. Plain objects and JSON text only: writing and reading the file is
// the caller's (scripts/cook-collider.ts does it in Node; a page fetches it).
//
// One sidecar holds the colliders of one model file by name. This slice writes one collider a sidecar; the cook's
// times are left out, so cooking the same mesh with the same options twice gives the same bytes.

import type { HullShape } from '../avbd3d/hull.ts';
import { sceneAssetHash } from '../scene/asset-hash.ts';
import { validateSceneSpec, type CompoundPartSpec, type HullSpec, type SceneSpec3D } from '../scene/spec.ts';
import type { ColliderReport, CookedCollider, ResolvedCookOptions, UnitMass } from './collider.ts';
import { sourceArrays, type CookSource, type Quat, type SolidMass, type Vec3 } from './mesh.ts';
import type { ColliderShape, Frame } from './report.ts';

export const SIDECAR_FORMAT = 'three-avbd-collider';
export const SIDECAR_VERSION = 1;
/** The cook's own version: bumped when the same mesh and options would cook to different numbers. */
export const COOKER_VERSION = 1;

export interface SidecarCollider {
  /** The collider's parts in the mesh's frame: the scene spec's records (`hull` indexes the sidecar's `hulls`). */
  parts: CompoundPartSpec[];
  /** The mesh's own volume, centre of mass and inertia tensor (unit density, mesh frame, row-major), or null for an open mesh. */
  mass: SolidMass | null;
  /** What a body takes in place of the collider's mass: volume and moments along the body's axes at unit density, or null. */
  massProperties: UnitMass | null;
  /** The cook's report, without its times. */
  report: Omit<ColliderReport, 'timeMs'>;
}

export interface ColliderSidecar {
  format: typeof SIDECAR_FORMAT;
  version: typeof SIDECAR_VERSION;
  cooker: { name: 'three-avbd/cook'; version: number; decomposer: null };
  /** The mesh the colliders were cooked from: the model file's name if given, sceneAssetHash of its arrays, and its counts. */
  source: { file: string | null; hash: string; vertices: number; triangles: number };
  options: ResolvedCookOptions;
  /** HullSpec, exactly the scene spec's. */
  hulls: HullSpec[];
  /** By name (a glTF node's, later): one dynamic body each. */
  colliders: Record<string, SidecarCollider>;
}

/** Why a sidecar was refused: not one, a version this build does not read, cooked from a different mesh, or malformed. */
export class ColliderSidecarError extends Error {
  readonly reason: 'format' | 'version' | 'stale' | 'invalid';
  constructor(reason: ColliderSidecarError['reason'], message: string) {
    super(message);
    this.name = 'ColliderSidecarError';
    this.reason = reason;
  }
}

/** A model file's sidecar name: `chair.glb` → `chair.collider.json`. */
export const sidecarName = (file: string): string => `${file.replace(/\.[^./\\]+$/, '')}.collider.json`;

const hullSpec = (h: HullShape): HullSpec => ({
  vertices: Array.from(h.vertices), faces: h.faces.map((f) => ({ normal: [...f.normal], d: f.d, verts: [...f.verts] })),
  edges: h.edges.map((e) => [...e] as [number, number, number, number]), volume: h.volume, moments: [...h.moments], size: [...h.size], radius: h.radius,
  center: [...h.center], rotation: [...h.rotation],
});

/**
 * A cooked collider as a sidecar document. `name` is the collider's key (a model's node name); `file` the model
 * file it belongs to, if there is one. The parts' `density` (default 1) and `friction` (default 0.5, the library's)
 * are the spec record's fields: a loader may override both.
 */
export function colliderSidecar(cooked: CookedCollider, options: { name: string; file?: string; density?: number; friction?: number }): ColliderSidecar {
  if (typeof options?.name !== 'string' || !options.name) throw new TypeError('colliderSidecar: pass a name for the collider');
  const density = options.density ?? 1, friction = options.friction ?? 0.5;
  if (!(density > 0 && Number.isFinite(density))) throw new RangeError('colliderSidecar: density must be finite and above 0');
  if (!(friction >= 0 && Number.isFinite(friction))) throw new RangeError('colliderSidecar: friction must be finite and at least 0');
  const s = cooked.shape, f = cooked.frame;
  const part: CompoundPartSpec = s.shape === 'hull' ? { shape: 'hull', position: [0, 0, 0], rotation: [0, 0, 0, 1], hull: 0, density, friction }
    : s.shape === 'box' ? { shape: 'box', position: [...f.position], rotation: [...f.rotation], size: [...s.size], density, friction }
    : s.shape === 'sphere' ? { shape: 'sphere', position: [...f.position], rotation: [...f.rotation], radius: s.radius, density, friction }
    : { shape: 'capsule', position: [...f.position], rotation: [...f.rotation], radius: s.radius, halfLength: s.halfLength, density, friction };
  const { timeMs: _times, ...report } = cooked.report;
  return {
    format: SIDECAR_FORMAT, version: SIDECAR_VERSION,
    cooker: { name: 'three-avbd/cook', version: COOKER_VERSION, decomposer: null },
    source: { file: options.file ?? null, ...cooked.source },
    options: { ...cooked.options },
    hulls: cooked.hulls.map(hullSpec),
    colliders: { [options.name]: { parts: [part], mass: cooked.mass && { volume: cooked.mass.volume, centerOfMass: [...cooked.mass.centerOfMass], inertia: [...cooked.mass.inertia] }, massProperties: cooked.massProperties && { volume: cooked.massProperties.volume, moments: [...cooked.massProperties.moments] }, report: structuredClone(report) } },
  };
}

/** The sidecar's text: JSON, one-space indent, a final newline. The same document always gives the same bytes. */
export const sidecarToJSON = (sidecar: ColliderSidecar): string => `${JSON.stringify(sidecar, null, 1)}\n`;

const finite = (v: unknown): v is number => typeof v === 'number' && Number.isFinite(v);
const vec = (v: unknown, n: number): v is number[] => Array.isArray(v) && v.length === n && v.every(finite);

/** A hull record checked enough that building its GPU record cannot go out of bounds, as a HullShape. */
function hullShape(h: HullSpec, at: string): HullShape {
  const bad = (what: string): never => { throw new ColliderSidecarError('invalid', `collider sidecar: ${at}.${what}`); };
  if (!h || typeof h !== 'object') bad(' must be an object');
  if (!Array.isArray(h.vertices) || h.vertices.length % 3 || h.vertices.length < 12 || h.vertices.length > 96 || !h.vertices.every(finite)) bad('vertices must be 4 to 32 points of finite numbers');
  const count = h.vertices.length / 3;
  const index = (i: unknown) => Number.isInteger(i) && (i as number) >= 0 && (i as number) < count;
  if (!Array.isArray(h.faces) || h.faces.length < 4 || !h.faces.every((f) => f && vec(f.normal, 3) && finite(f.d) && Array.isArray(f.verts) && f.verts.length >= 3 && f.verts.every(index))) bad('faces must each have a normal, d and three or more vertex indices');
  if (!Array.isArray(h.edges) || !h.edges.every((e) => Array.isArray(e) && e.length === 4 && index(e[0]) && index(e[1]) && [e[2], e[3]].every((k) => Number.isInteger(k) && k >= 0 && k < h.faces.length))) bad('edges must each be [vertex, vertex, face, face]');
  if (!(finite(h.volume) && h.volume > 0) || !(finite(h.radius) && h.radius > 0)) bad('volume and radius must be above 0');
  if (!vec(h.moments, 3) || !h.moments.every((m) => m > 0) || !vec(h.size, 3) || !h.size.every((m) => m > 0)) bad('moments and size must be three numbers above 0');
  if (!vec(h.center, 3) || !vec(h.rotation, 4)) bad('center and rotation must be [x, y, z] and [x, y, z, w]');
  return {
    vertices: Float32Array.from(h.vertices), faces: h.faces.map((f) => ({ normal: [...f.normal] as Vec3, d: f.d, verts: [...f.verts] })),
    edges: h.edges.map((e) => [...e] as [number, number, number, number]), volume: h.volume, moments: [...h.moments] as Vec3, size: [...h.size] as Vec3, radius: h.radius,
    center: [...h.center] as Vec3, rotation: [...h.rotation] as Quat,
  };
}

/**
 * Read a sidecar (its JSON text or the parsed object) back into cooked colliders by name, ready for `addCollider`:
 * hull parts of one sidecar hull share one HullShape object, so their bodies share one GPU record. With `source`
 * (the mesh the page has), a sidecar cooked from a different mesh is refused, naming the file, as a stale asset is.
 * Throws ColliderSidecarError; the parts are checked by the scene spec's own validator.
 */
export function readColliderSidecar(input: string | unknown, options: { source?: CookSource } = {}): { sidecar: ColliderSidecar; colliders: Record<string, CookedCollider> } {
  let doc: ColliderSidecar;
  try {
    doc = (typeof input === 'string' ? JSON.parse(input) : input) as ColliderSidecar;
  } catch (e) {
    throw new ColliderSidecarError('format', `collider sidecar: not JSON (${e instanceof Error ? e.message : String(e)})`);
  }
  if (!doc || typeof doc !== 'object' || doc.format !== SIDECAR_FORMAT) throw new ColliderSidecarError('format', `collider sidecar: format must be "${SIDECAR_FORMAT}"`);
  if (doc.version !== SIDECAR_VERSION) throw new ColliderSidecarError('version', `collider sidecar: version ${String(doc.version)} is not read by this build (it reads ${SIDECAR_VERSION})`);
  const file = typeof doc.source?.file === 'string' ? doc.source.file : null;
  if (!doc.source || typeof doc.source.hash !== 'string' || !/^sha256:[0-9a-f]{64}$/.test(doc.source.hash)) throw new ColliderSidecarError('invalid', 'collider sidecar: source.hash must be sha256: and 64 hex digits');
  if (options.source) {
    const arrays = sourceArrays(options.source, 'readColliderSidecar');
    const hash = sceneAssetHash({ type: 'mesh', positions: arrays.positions, indices: arrays.indices ?? undefined });
    if (hash !== doc.source.hash) throw new ColliderSidecarError('stale', `collider sidecar${file ? ` for ${file}` : ''}: cooked from a different mesh (${doc.source.hash}, the mesh given is ${hash}); cook it again`);
  }
  if (!doc.options || typeof doc.options !== 'object' || !['box', 'sphere', 'capsule', 'hull'].includes(doc.options.level)) throw new ColliderSidecarError('invalid', 'collider sidecar: options.level must be a cook level');
  if (!Array.isArray(doc.hulls)) throw new ColliderSidecarError('invalid', 'collider sidecar: hulls must be an array');
  if (!doc.colliders || typeof doc.colliders !== 'object' || Array.isArray(doc.colliders)) throw new ColliderSidecarError('invalid', 'collider sidecar: colliders must be an object of colliders by name');
  const hulls = doc.hulls.map((h, i) => hullShape(h, `hulls[${i}]`));
  const colliders: Record<string, CookedCollider> = Object.create(null);
  for (const [name, c] of Object.entries(doc.colliders)) {
    const at = `colliders[${JSON.stringify(name)}]`;
    if (!c || typeof c !== 'object' || !Array.isArray(c.parts) || c.parts.length !== 1) throw new ColliderSidecarError('invalid', `collider sidecar: ${at}.parts must hold one part (this build reads one-part colliders)`);
    // The scene spec's validator checks the part records: the collider as the one compound body of a spec
    const spec: SceneSpec3D = {
      version: 4, dimension: '3d', name, seed: null, up: 'z', gravity: -9.81, hulls: doc.hulls, constraints: [],
      bodies: [{ shape: 'compound', size: [1, 1, 1], position: [0, 0, 0], rotation: [0, 0, 0, 1], velocity: [0, 0, 0], angularVelocity: [0, 0, 0], mass: 1, inertia: [1, 1, 1], friction: 0.5, radius: 1, compound: { parts: c.parts } }],
    };
    try {
      validateSceneSpec(spec);
    } catch (e) {
      throw new ColliderSidecarError('invalid', `collider sidecar: ${at}: ${e instanceof Error ? e.message.replace(/^scene spec: bodies\[0\]\.compound\./, '') : String(e)}`);
    }
    const p = c.parts[0];
    const frame: Frame = p.shape === 'hull' ? { position: [...hulls[p.hull!].center], rotation: [...hulls[p.hull!].rotation] } : { position: [...p.position] as Vec3, rotation: [...p.rotation] as Quat };
    if (p.shape === 'hull' && !(p.position.every((x) => x === 0) && p.rotation[0] === 0 && p.rotation[1] === 0 && p.rotation[2] === 0 && p.rotation[3] === 1)) throw new ColliderSidecarError('invalid', `collider sidecar: ${at}.parts[0]: a one-part hull collider sits in the mesh's frame (position 0, no rotation)`);
    const shape: ColliderShape = p.shape === 'hull' ? { shape: 'hull', hull: hulls[p.hull!] }
      : p.shape === 'box' ? { shape: 'box', size: [...p.size!] as Vec3 }
      : p.shape === 'sphere' ? { shape: 'sphere', radius: p.radius! } : { shape: 'capsule', radius: p.radius!, halfLength: p.halfLength! };
    if (shape.shape !== doc.options.level) throw new ColliderSidecarError('invalid', `collider sidecar: ${at}.parts[0] is a ${shape.shape}, but options.level is ${doc.options.level}`);
    if (c.mass !== null && !(c.mass && finite(c.mass.volume) && c.mass.volume > 0 && vec(c.mass.centerOfMass, 3) && vec(c.mass.inertia, 9))) throw new ColliderSidecarError('invalid', `collider sidecar: ${at}.mass must be null or { volume, centerOfMass, inertia }`);
    if (c.massProperties !== null && !(c.massProperties && finite(c.massProperties.volume) && c.massProperties.volume > 0 && vec(c.massProperties.moments, 3) && c.massProperties.moments.every((m) => m > 0))) throw new ColliderSidecarError('invalid', `collider sidecar: ${at}.massProperties must be null or { volume, moments }, each above 0`);
    if (!c.report || typeof c.report !== 'object') throw new ColliderSidecarError('invalid', `collider sidecar: ${at}.report is missing`);
    const part = shape.shape === 'hull' ? { shape: 'hull' as const, hull: shape.hull }
      : shape.shape === 'box' ? { shape: 'box' as const, size: [...shape.size] as Vec3, position: [...frame.position] as Vec3, rotation: [...frame.rotation] as Quat }
      : shape.shape === 'sphere' ? { shape: 'sphere' as const, radius: shape.radius, position: [...frame.position] as Vec3, rotation: [...frame.rotation] as Quat }
      : { shape: 'capsule' as const, radius: shape.radius, halfLength: shape.halfLength, position: [...frame.position] as Vec3, rotation: [...frame.rotation] as Quat };
    colliders[name] = {
      level: doc.options.level, shape, frame, parts: [part], hulls: shape.shape === 'hull' ? [shape.hull] : [],
      mass: c.mass && { volume: c.mass.volume, centerOfMass: [...c.mass.centerOfMass] as Vec3, inertia: [...c.mass.inertia] },
      massProperties: c.massProperties && { volume: c.massProperties.volume, moments: [...c.massProperties.moments] as Vec3 },
      report: { ...structuredClone(c.report), timeMs: { cook: 0, report: 0 } },
      source: { hash: doc.source.hash, vertices: doc.source.vertices, triangles: doc.source.triangles },
      options: { ...doc.options },
    };
  }
  return { sidecar: doc, colliders };
}
