// The scene spec (docs/SCENE_SPEC.md): what is simulated, as plain versioned data that can be
// hashed and saved as JSON. It holds no solver settings (dt, iterations: those belong to a
// trial) and nothing about how a scene is drawn. This file imports no solver code.
//
// Every number is finite, so a spec survives JSON: an unbounded value (a hard stiffness, a
// joint that never breaks) is null.

export const SCENE_SPEC_VERSION = 1;

export type Vec3 = [number, number, number];
/** Rotation quaternion (x, y, z, w). */
export type Quat4 = [number, number, number, number];

/** A convex hull in its principal frame, as the solver collides it (src/avbd3d/hull.ts HullShape). */
export interface HullSpec {
  /** x, y, z per vertex. */
  vertices: number[];
  faces: { normal: Vec3; d: number; verts: number[] }[];
  /** Vertex a, vertex b, the face on each side. */
  edges: [number, number, number, number][];
  volume: number;
  /** Principal moments of inertia per unit density. */
  moments: Vec3;
  size: Vec3;
  radius: number;
  center: Vec3;
  rotation: Quat4;
}

/**
 * A signed distance field a body collides as (the SDF collision backend), in the field's own
 * frame. An analytic field is its parameters (src/avbd3d/ref/sdf/shapes.ts AnalyticSpec). A
 * mesh field is named, not embedded: `asset` identifies the mesh and `bake` the settings its
 * grid is baked with, so the hash covers both without holding the grid.
 */
export type FieldSpec = { centerOfMass?: Vec3; seeds?: Vec3[] } & (
  | { type: 'analytic'; shape: { kind: string } & Record<string, number | number[] | string> }
  | { type: 'mesh'; asset: string; bake: { resolution: number; normalize: boolean } }
);

/** A scene that collides through signed distance fields instead of the standard shapes. */
export interface SdfSpec {
  fields: FieldSpec[];
  /** Collision settings that differ from the backend's defaults. */
  params: Record<string, number | boolean>;
}

export interface BodySpec3D {
  shape: 'box' | 'sphere' | 'hull';
  /** Index into SceneSpec3D.hulls, for a hull. */
  hull?: number;
  /** Full widths along the local axes (a sphere's is its diameter three times). */
  size: Vec3;
  position: Vec3;
  rotation: Quat4;
  velocity: Vec3;
  angularVelocity: Vec3;
  /** 0: fixed. */
  mass: number;
  /** Principal moments of inertia. */
  inertia: Vec3;
  friction: number;
  /** Bounding radius. */
  radius: number;
  /** Wind pushes on its local z faces (GPU solver). */
  sail?: true;
  /** Index into SceneSpec3D.sdf.fields. Without one, a body in an SDF scene collides as its box. */
  field?: number;
}

export interface JointSpec3D {
  type: 'joint';
  /** Body index; null attaches b to the world, and anchorA is then a world point. */
  a: number | null;
  b: number;
  anchorA: Vec3;
  anchorB: Vec3;
  /** null: hard. 0: off. */
  stiffnessLin: number | null;
  stiffnessAng: number | null;
  /** Force past which it breaks; null: never. */
  fracture: number | null;
  fractureLinear: boolean;
  torqueArm: number;
  /** Relative rotation the angle lock holds; null: none. */
  rest: Quat4 | null;
  restStart: Quat4 | null;
  /** Angular force past which it yields; null: never. */
  yield: number | null;
  /** Bend (rad) past which a plastic joint breaks; null: never. */
  breakBend: number | null;
}

export interface SpringSpec3D {
  type: 'spring';
  a: number;
  b: number;
  anchorA: Vec3;
  anchorB: Vec3;
  stiffness: number | null;
  rest: number;
}

export interface IgnoreCollisionSpec {
  type: 'ignoreCollision';
  a: number | null;
  b: number;
}

export type ConstraintSpec3D = JointSpec3D | SpringSpec3D | IgnoreCollisionSpec;

export interface SceneSpec3D {
  version: typeof SCENE_SPEC_VERSION;
  dimension: '3d';
  name: string;
  /** The seed the scene was built from, when it has one. */
  seed: number | null;
  up: 'z';
  /** Acceleration along up (negative: down). */
  gravity: number;
  hulls: HullSpec[];
  /** In creation order, which the solvers' results depend on. */
  bodies: BodySpec3D[];
  constraints: ConstraintSpec3D[];
  /** Present: the scene uses the SDF collision backend. */
  sdf?: SdfSpec;
  /**
   * Bodies added while running. Each entry adds `count` bodies starting at `bodies[first]`
   * before step `step` (the first step is 0). Entries are in step order and their ranges are
   * contiguous and end at the last body, so `bodies[0 .. spawns[0].first)` is the starting state.
   * Constraints refer only to starting bodies. Absent: every body is there from the start.
   */
  spawns?: SpawnSpec[];
}

export interface SpawnSpec {
  step: number;
  first: number;
  count: number;
}

/** How many of a spec's bodies exist before the first step. */
export const initialBodyCount = (spec: SceneSpec): number =>
  (spec.dimension === '3d' && spec.spawns?.length ? spec.spawns[0].first : spec.bodies.length);

export interface BodySpec2D {
  shape: 'box';
  /** Full width and height. */
  size: [number, number];
  /** x, y, angle. */
  position: Vec3;
  /** Linear x, y, then angular. */
  velocity: Vec3;
  /** 0: fixed. */
  mass: number;
  inertia: number;
  friction: number;
  radius: number;
}

/** Four values, one per constraint row (the 2D solver's rows per constraint). */
export type Rows = [number | null, number | null, number | null, number | null];

/**
 * The per-row settings every 2D constraint carries. null is unbounded: +∞ for stiffness,
 * fmax and fracture, −∞ for fmin.
 */
export interface RowSpec2D {
  stiffness: Rows;
  fmin: Rows;
  fmax: Rows;
  fracture: Rows;
}

export type ConstraintSpec2D = RowSpec2D & { a: number | null; b: number } & (
  | { type: 'joint'; anchorA: [number, number]; anchorB: [number, number]; torqueArm: number; restAngle: number }
  | { type: 'spring'; anchorA: [number, number]; anchorB: [number, number]; rest: number }
  | { type: 'motor'; speed: number }
  | { type: 'ignoreCollision' }
);

export interface SceneSpec2D {
  version: typeof SCENE_SPEC_VERSION;
  dimension: '2d';
  name: string;
  seed: number | null;
  up: 'y';
  gravity: number;
  bodies: BodySpec2D[];
  constraints: ConstraintSpec2D[];
}

export type SceneSpec = SceneSpec2D | SceneSpec3D;

const scratch = new DataView(new ArrayBuffer(8));

/**
 * A deterministic identity for a spec: two 32-bit FNV-1a hashes over its values in a fixed
 * order (object keys sorted, numbers as their 64-bit floats), 16 hex digits. It catches
 * accidental scene differences; it is not a cryptographic signature.
 */
export function sceneHash(spec: SceneSpec): string {
  let h1 = 0x811c9dc5;
  let h2 = 0x01000193 ^ 0x9e3779b9;
  const byte = (b: number) => {
    h1 = Math.imul(h1 ^ b, 16777619);
    h2 = Math.imul(h2 ^ b, 0x85ebca6b) ^ (h2 >>> 13);
  };
  const walk = (v: unknown): void => {
    if (v === null || v === undefined) byte(0);
    else if (typeof v === 'number') {
      byte(1);
      scratch.setFloat64(0, v);
      for (let i = 0; i < 8; i++) byte(scratch.getUint8(i));
    } else if (typeof v === 'boolean') byte(v ? 3 : 2);
    else if (typeof v === 'string') {
      byte(4);
      for (let i = 0; i < v.length; i++) { byte(v.charCodeAt(i) & 0xff); byte(v.charCodeAt(i) >>> 8); }
      byte(0);
    } else if (Array.isArray(v)) {
      byte(5);
      for (const x of v) walk(x);
      byte(6);
    } else {
      byte(7);
      const o = v as Record<string, unknown>;
      for (const k of Object.keys(o).sort()) {
        if (o[k] === undefined) continue;
        walk(k);
        walk(o[k]);
      }
      byte(8);
    }
  };
  walk(spec);
  const hex = (h: number) => (h >>> 0).toString(16).padStart(8, '0');
  return hex(h1) + hex(h2);
}

/** Throws unless `value` is a spec this version reads: right version and dimension, all numbers finite, indices in range. */
export function validateSceneSpec(value: unknown): SceneSpec {
  const spec = value as SceneSpec;
  if (!spec || typeof spec !== 'object') throw new Error('scene spec: not an object');
  if (spec.version !== SCENE_SPEC_VERSION) throw new Error(`scene spec: version ${String(spec.version)} (this build reads ${SCENE_SPEC_VERSION})`);
  if (spec.dimension !== '3d' && spec.dimension !== '2d') throw new Error(`scene spec: dimension ${String((spec as { dimension?: unknown }).dimension)} is not supported`);
  if (!Array.isArray(spec.bodies) || !Array.isArray(spec.constraints) || (spec.dimension === '3d' && !Array.isArray(spec.hulls))) throw new Error('scene spec: bodies, constraints and hulls must be arrays');
  const finite = (v: unknown, path: string): void => {
    if (typeof v === 'number') {
      if (!Number.isFinite(v)) throw new Error(`scene spec: ${path} is not finite`);
    } else if (Array.isArray(v)) v.forEach((x, i) => finite(x, `${path}[${i}]`));
    else if (v && typeof v === 'object') for (const [k, x] of Object.entries(v)) finite(x, `${path}.${k}`);
  };
  finite(spec, 'spec');
  if (spec.dimension === '3d' && spec.spawns !== undefined) {
    if (!Array.isArray(spec.spawns)) throw new Error('scene spec: spawns must be an array');
    let next = spec.spawns.length ? spec.spawns[0].first : spec.bodies.length, step = -1;
    spec.spawns.forEach((w, i) => {
      const ok = Number.isInteger(w.step) && Number.isInteger(w.first) && Number.isInteger(w.count) && w.step >= 0 && w.step >= step && w.first >= 0 && w.count > 0 && w.first === next;
      if (!ok) throw new Error(`scene spec: spawns[${i}] is out of order or not contiguous`);
      next = w.first + w.count;
      step = w.step;
    });
    if (next !== spec.bodies.length) throw new Error('scene spec: spawns do not end at the last body');
  }
  const initial = initialBodyCount(spec);
  const body = (i: number | null, path: string, world: boolean): void => {
    if (i === null && world) return;
    if (!Number.isInteger(i) || i! < 0 || i! >= initial) throw new Error(`scene spec: ${path} is not a body index`);
  };
  if (spec.dimension === '3d') spec.bodies.forEach((b, i) => {
    if (b.field !== undefined && !(Number.isInteger(b.field) && b.field >= 0 && b.field < (spec.sdf?.fields.length ?? 0))) throw new Error(`scene spec: bodies[${i}].field is not a field index`);
    if (b.shape === 'hull' && !(Number.isInteger(b.hull) && b.hull! >= 0 && b.hull! < spec.hulls.length)) throw new Error(`scene spec: bodies[${i}].hull is not a hull index`);
  });
  spec.constraints.forEach((c, i) => {
    body(c.a, `constraints[${i}].a`, c.type !== 'spring');
    body(c.b, `constraints[${i}].b`, false);
  });
  return spec;
}

export const sceneSpecToJSON = (spec: SceneSpec): string => JSON.stringify(validateSceneSpec(spec));
export const sceneSpecFromJSON = (json: string): SceneSpec => validateSceneSpec(JSON.parse(json));
