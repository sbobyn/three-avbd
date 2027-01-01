// The scene spec (docs/SCENE_SPEC.md): what is simulated, as plain versioned data that can be
// hashed and saved as JSON. It holds no solver settings (dt, iterations: those belong to a
// trial) and nothing about how a scene is drawn. This file imports no solver code.
//
// Every number is finite, so a spec survives JSON: an unbounded value (a hard stiffness, a
// joint that never breaks) is null.

import { ASSET_HASH } from './asset-hash.ts';

/** The version of every 2D spec, and of a 3D spec without particles, elements, materials, targets or any version 3 feature. */
export const SCENE_SPEC_VERSION = 1;
/**
 * The version of a 3D spec with particles, elements, materials or targets (docs/SCENE_SPEC.md,
 * version 2). Only those specs are written as version 2, so every other spec keeps its bytes and hash.
 */
export const SCENE_SPEC_VERSION_DEFORMABLES = 2;
/**
 * The version of a 3D spec that uses a skeleton-coupling feature (docs/SCENE_SPEC.md, version 3, D2-7 of
 * docs/SKELETON_COUPLING_DESIGN.md): capsule bodies, hinges, target tracks, target groups, drives, particle
 * sets, pin or skinned attachments, or `particleContactDistance`. Only those specs are written as
 * version 3, so every other spec keeps its version, bytes and hash.
 */
export const SCENE_SPEC_VERSION_SKELETON = 3;
/**
 * The version of a 3D spec that uses a World feature of version 4 (docs/SCENE_SPEC.md, version 4, STE-3733):
 * a body's collision groups, gravity scale, damping, `allowSleep: false` or `sensor`; a joint's torque thresholds
 * (`fractureTorque`, `yieldTorque`), swing-twist limits or world-anchor policy; a hinge position motor; a
 * distance element's strain limit or damping; bending and aero elements; the wind. Only those specs are
 * written as version 4, so every other spec keeps its version, bytes and hash.
 */
export const SCENE_SPEC_VERSION_WORLD = 4;

export type Vec3 = [number, number, number];
/** Rotation quaternion (x, y, z, w). */
export type Quat4 = [number, number, number, number];

/** A convex hull in its principal frame, as the solver collides it (src/avbd3d/hull.ts HullShape). */
export interface HullSpec {
  /** Version 4. A native cylinder body rolls on a circular tread on box faces, static meshes and heightfields. */
  rollingCylinder?: true;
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
  /**
   * 'capsule' (version 3): the points within r of a segment along local y; `size` is its bounding box,
   * [2r, 2(h + r), 2r] for half segment h (the solver's record, src/avbd3d/ref/capsule.ts), `radius` the
   * reference's bounding radius h + r. Fixed, kinematic (a drive moves it) or dynamic, with the mass and
   * inertia the spec states, as for any body. It has no `hull`, `sail` or `field`.
   */
  shape: 'box' | 'sphere' | 'hull' | 'capsule' | 'mesh' | 'heightfield' | 'compound';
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
  /**
   * Version 4: collision groups (bitmasks, whole numbers 0 to 2³² − 1; the World's BodyOptions.group and
   * collidesWith): two bodies collide when each is in a group the other collides with. Absent: group 1,
   * colliding with every group (0xffffffff).
   */
  group?: number;
  collidesWith?: number;
  /** Version 4: multiplier of the scene's gravity for this body, within [-1000, 1000]. Absent: 1. */
  gravityScale?: number;
  /** Version 4: velocity damping rates (1/s, each within [0, 1000]; BodyOptions.damping). Absent: none. */
  damping?: { linear: number; angular: number };
  /** Version 4: false keeps the body, and so its island, awake when the World sleeps (Body.allowSleep). Absent: it may sleep. */
  allowSleep?: false;
  /**
   * Version 4: a sensor (BodyOptions.sensor, Body.sensor): it reports what it overlaps and pushes nothing. A box,
   * sphere or hull only (the World refuses a sensor in a World with meshes, heightfields or compounds). Absent: not one.
   */
  sensor?: true;
  /**
   * Version 4, `shape: 'mesh'`: a static triangle mesh (World.addStaticMesh) named by asset (see `MeshSpec`). Its
   * `position` and `rotation` place the mesh's own frame (as addStaticMesh takes them), not its box centre; `size`
   * and `radius` are its box's, for reading only; mass 0, no velocity (a kinematic mesh's velocity is not authored
   * content), no gravity scale or damping.
   */
  mesh?: MeshSpec;
  /** Version 4, `shape: 'heightfield'`: a heightfield (World.addHeightfield) named by asset (see `HeightfieldSpec`), placed as a mesh is. */
  heightfield?: HeightfieldSpec;
  /**
   * Version 4, `shape: 'compound'`: a compound body (World.addCompound) of 1 to 16 parts, written inline (see
   * `CompoundSpec`). Its `position` and `rotation` place the parts' frame (as addCompound takes them), not the
   * body's centre of mass; `velocity` and `angularVelocity` are the body's; `mass` and `inertia` are its
   * principal mass properties as stated (0 when fixed); `size` and `radius` are its box's, for reading only.
   */
  compound?: CompoundSpec;
}

/** A compound's parts (version 4), in the parts' frame, each with its density and friction resolved. */
export interface CompoundSpec {
  parts: CompoundPartSpec[];
}

/**
 * One part of a compound: a box (`size`, full widths), a sphere (`radius`), a capsule (`radius`, `halfLength`, along
 * its local y) or a hull (`hull`, an index into `hulls`, whose `center` and `rotation` place its principal frame in
 * the points' frame, as convexHull gives them). `position` and `rotation` place the part's own frame (a hull's: its
 * points' frame) in the parts' frame. `density` (kg/m³, its mass and inertia) and `friction` are the part's.
 */
export interface CompoundPartSpec {
  shape: 'box' | 'sphere' | 'capsule' | 'hull';
  position: Vec3;
  rotation: Quat4;
  size?: Vec3;
  radius?: number;
  halfLength?: number;
  hull?: number;
  density: number;
  friction: number;
}

/** A static mesh's geometry by reference (version 4): the asset World.load resolves, its content hash, and the cook options given. */
export interface MeshSpec {
  /** The id World.load's `assets` resolves to the mesh's { type: 'mesh', positions, indices? }. */
  asset: string;
  /** sceneAssetHash of that asset: `sha256:` and 64 hex digits. */
  hash: string;
  /** StaticMeshOptions: both sides collide (absent: false), the active-edge angle (degrees), the weld tolerance; absent, the World's defaults. */
  doubleSided?: true;
  edgeAngle?: number;
  weld?: number;
}

/** A heightfield's grid by reference (version 4): the asset, its hash, its grid and extent, and its storage. */
export interface HeightfieldSpec {
  /** The id World.load's `assets` resolves to { type: 'heightfield', rows, columns, heights, holes? }. */
  asset: string;
  hash: string;
  /** Samples along z and along x (2 to 1025), as the asset's. */
  rows: number;
  columns: number;
  /** [x, z] extent in metres, the grid centred on its own origin, local up +y whatever gravity is. */
  size: [number, number];
  /** How heights are stored ('u16' quanta or 'f32'); absent, the World's choice (u16 when 1 mm or finer). describe states it. */
  precision?: 'u16' | 'f32';
}

/**
 * A ball joint's swing-twist limits (version 4; the World's JointOptions.swingTwist), from the joint's
 * `rest`: a cone `axisA` may swing in and a range b may twist about it. At least one of `swing` and `twist`.
 */
export interface SwingTwistSpec {
  /** The twist axis in a's frame (any length but 0). */
  axisA: Vec3;
  /** The axis the first swing half-angle turns about, in a's frame (made perpendicular to axisA). Absent: the solver's choice. */
  swingAxisA?: Vec3;
  /** Half-angles [about y, about z] (rad, each inside (0, π)): an elliptical cone, circular when equal. Absent: swing is free. */
  swing?: [number, number];
  /** [lower, upper] (rad), each inside (-π, π) or null for none on that side, lower at most upper. Absent: twist is free. */
  twist?: [number | null, number | null];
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
  /**
   * Version 4: the break threshold as a torque (N·m, at least 0; JointOptions.breakTorque), with `fracture`
   * null and `fractureLinear` false. On a ball joint only with `swingTwist` (a plain one has no angle lock).
   * On a fixed joint, also with `fracture` above 0 and `fractureLinear` true: `fracture` is then the
   * pull alone, in newtons (STE-3338, 2026-12-04; JointOptions.breakOnPull).
   */
  fractureTorque?: number;
  /**
   * Version 4: a fixed joint's yield as a torque (N·m, at least 0; JointOptions.yieldTorque), with `yield`
   * null and `fracture` null, or `fracture` above 0 with `fractureLinear` true: the pull alone, in newtons
   * (STE-3338, 2026-12-04), so a joint can bend at a torque, tear past `breakBend` and tear on a pull.
   */
  yieldTorque?: number;
  /** Version 4: a ball joint's (`stiffnessAng` 0) swing-twist limits; `rest` is then their pose with no swing and no twist. */
  swingTwist?: SwingTwistSpec;
  /**
   * Version 4, on a world joint only (`a` null, a hard ball joint that never breaks: World.addWorldJoint): its
   * world-anchor policy 'inertial-hard' (WorldJointOptions.policy). Absent: 'legacy', the World's default, which is
   * the version 1 world joint every loader reads.
   */
  worldAnchorPolicy?: 'inertial-hard';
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

/**
 * A hinge (version 3; src/avbd3d/ref/hinge.ts): the anchors hold together and `b` turns about `axisA` (a's
 * frame) only. `rest` is b's orientation in a's frame at angle 0, always stated (the World's default
 * 'current' depends on the bodies' state when it is built). An absent `limits` has none; a null side of it
 * is open (no number is infinite in a spec). `motor` is a velocity motor. The off-axis rows and the anchors
 * are hard; there is no yield or bend.
 */
export interface HingeSpec3D {
  type: 'hinge';
  /** Body index; null attaches b to the world, and anchorA is then a world point (the World cannot load that). */
  a: number | null;
  b: number;
  anchorA: Vec3;
  anchorB: Vec3;
  /** Any length but 0. */
  axisA: Vec3;
  /** Nonzero quaternion (x, y, z, w); loaders normalise it. */
  rest: Quat4;
  /** [lower, upper] in rad, each inside (-π, π) or null for none on that side; lower <= upper. */
  limits?: [number | null, number | null];
  /**
   * A velocity motor, or (version 4) a position motor: it holds the angle at `targetAngle` (rad, from the
   * angle-0 pose) with at most `maxTorque` (above 0); hard without `stiffness`, else a PD servo with
   * `stiffness` (above 0) and `damping` (at least 0; above 0 needs a stiffness).
   */
  motor?: { type: 'velocity'; speed: number; maxTorque: number } | { type: 'position'; targetAngle: number; maxTorque: number; stiffness?: number; damping?: number };
  /** Angular force past which it breaks (with `fractureLinear`, its pull in newtons too); null: never. */
  fracture: number | null;
  fractureLinear: boolean;
  /** Version 4: the break threshold as a torque (N·m, at least 0), as a joint's: with `fracture` null and `fractureLinear` false. */
  fractureTorque?: number;
}

export type ConstraintSpec3D = JointSpec3D | SpringSpec3D | IgnoreCollisionSpec | HingeSpec3D;

/** A block with 3 DOF, position only (src/avbd3d/ref/body.ts Particle). It never rotates. */
export interface ParticleSpec {
  position: Vec3;
  velocity: Vec3;
  /** 0: pinned. */
  mass: number;
  radius: number;
  friction: number;
}

/** A block an element acts on: a starting body (index into bodies) or a particle (index into particles). */
export type BlockRef = { body: number } | { particle: number };

/**
 * Two blocks, or one block and a fixed point: `blocks[0]` null is the world (`anchors[0]` a world
 * point) or, with `target`, that target (`anchors[0]` in the target's frame). Anchors are
 * body-local and 0 on a particle; absent, both are 0.
 */
interface TwoEndpoints {
  blocks: [BlockRef | null, BlockRef];
  /** Index into SceneSpec3D.targets. */
  target?: number;
  anchors?: [Vec3, Vec3];
}

/** Holds the anchors' distance (src/avbd3d/ref/forces.ts DistanceConstraint): a rope or rod between a particle and anything. */
export interface DistanceElementSpec extends TwoEndpoints {
  type: 'distance';
  /** null: hard (a multiplier λ, paper Eq. 12). A number: the penalty ramps up to it (Eq. 16). 0: off. */
  stiffness: number | null;
  /** Absent: the distance at the start. */
  rest?: number;
  /**
   * Version 4: the strain limit ε (DistanceOptions.strainLimit, above 0): a one-sided row pulls the ends together
   * past (1 + ε)·rest. With a finite stiffness, on particle or world-point ends. Absent: none.
   */
  strainLimit?: number;
  /** Version 4: Rayleigh damping β (s, above 0; DistanceOptions.damping), on the same ends as `strainLimit`. Absent: none. */
  damping?: number;
}

/**
 * A particle's follow of several targets (version 3; World.attach with a Skin): Σ wᵢ Tᵢ(anchorᵢ) over 1 to 4
 * distinct targets, each interpolated across the frame's steps before blending. `weights` are finite, at
 * least 0, and sum to more than 0 (the World normalises them); `anchors` are the particle's point in each
 * target's frame, which a spec always states.
 */
export interface SkinSpec {
  /** Indices into SceneSpec3D.targets. */
  targets: number[];
  weights: number[];
  anchors: Vec3[];
}

/**
 * Pins the anchors together, as a ball joint with no angle lock. It touches a particle or a
 * target; between rigid bodies (or a rigid body and the world) it is a joint constraint.
 */
export interface AttachmentElementSpec extends TwoEndpoints {
  type: 'attachment';
  /**
   * null: hard (a multiplier λ, paper Eq. 12). A number: the penalty ramps up to it (Eq. 16). 0: off.
   * 'pin' (version 3): the particle has mass 0 and its target (or skin) puts it on its point at the end of
   * every step, with no lag; `blocks` is [null, particle] with a `target` or a `skin`.
   */
  stiffness: number | null | 'pin';
  /**
   * Version 3: the particle follows a blend of targets instead of one. `blocks` is [null, particle], and
   * there is no `target` or `anchors` (the skin holds the points).
   */
  skin?: SkinSpec;
}

/**
 * Version 4: a quadratic bending element (World.addBending; Bergou et al. 2006) on four particles of one particle
 * set: the shared edge's two, then the two vertices opposite it. `weights` are its cotangent weights K (four) and
 * c = 3 / (A0 + A1), as f32 values, of the shape it was added in: absent, the loader takes them from where the
 * particles are, which a writer leaves out only when that gives the same values to the bit.
 */
export interface BendingElementSpec {
  type: 'bending';
  particles: [number, number, number, number];
  /** k (N·m), above 0. */
  stiffness: number;
  /** Rayleigh damping β (s, above 0). Absent: none. */
  damping?: number;
  weights?: { K: [number, number, number, number]; c: number };
}

/** Version 4: an aerodynamic triangle (World.addAero) on three particles of one particle set, pushed by `wind`. */
export interface AeroElementSpec {
  type: 'aero';
  particles: [number, number, number];
  /** The scale on the wind's pressure coefficient, above 0. Absent: 1. */
  drag?: number;
}

/** Anything that touches a particle or a target, the distance element between any blocks, and (version 4) bending and aero elements on particles. */
export type ElementSpec = DistanceElementSpec | AttachmentElementSpec | BendingElementSpec | AeroElementSpec;
/** An element with two endpoints (`blocks`): a distance element or an attachment. */
export type TwoEndedElementSpec = DistanceElementSpec | AttachmentElementSpec;
export const twoEnded = (e: ElementSpec): e is TwoEndedElementSpec => e.type === 'distance' || e.type === 'attachment';

/**
 * Version 4: the wind aero elements feel (World.wind): `velocity` (m/s, world axes), `gust` (a fraction of its
 * speed, at least 0), `pressure` (½ρC_d, kg/m³, at least 0) and `up` (nonzero; the aero frame's up while gravity is
 * zero, STE-3736; absent: +y). Only with aero elements: nothing else feels it.
 */
export interface WindSpec {
  velocity: Vec3;
  gust: number;
  pressure: number;
  up?: Vec3;
}

/** Element types the design names for later phases (docs/DEFORMABLES_DESIGN.md §3.5); this version rejects them ('bending' is version 4's; a strain limit is a distance element's `strainLimit`). */
const LATER_ELEMENTS = ['triangle', 'strainLimit', 'tet', 'rod', 'muscle'];

/** Named material parameters, for the energy elements of later phases. */
export interface MaterialSpec {
  name: string;
  params: Record<string, number>;
}

/**
 * A kinematic target's poses frame by frame (version 3). Frame f is written before step f·stepsPerFrame,
 * and step k of its `stepsPerFrame` ends (k + 1)/stepsPerFrame of the way from the last frame's pose to it
 * (World.step's `targetFraction`). Past the last frame a target holds still. Every track in a spec has the
 * same `stepsPerFrame`.
 */
export interface TrackSpec {
  stepsPerFrame: number;
  /** 7 per frame: position xyz, rotation xyzw (nonzero; the World normalises it). */
  poses: number[];
  /** Frame indices written as a teleport (a respawn or cut: driven bodies and pins are set there at rest), ascending. */
  teleport?: number[];
}

/** A kinematic target: a pose set from outside the solver. A spec holds its starting pose, and from version 3 optionally a track. */
export interface TargetSpec {
  name: string;
  position: Vec3;
  rotation: Quat4;
  track?: TrackSpec;
}

/** A run of `count` targets from `first` made and posed together (World.addTargets, version 3): a skeleton's bones. */
export interface TargetGroupSpec {
  first: number;
  count: number;
}

/** A run of `count` particles from `first` that share a radius and friction (World.addParticles, version 3). */
export interface ParticleSetSpec {
  first: number;
  count: number;
  /**
   * Version 4 (STE-3737): the set's particles collide with each other and with every other self-colliding set's
   * (World.setSelfCollision). Pairs joined by a distance or bending element never do. Absent: they do not.
   */
  selfCollision?: true;
  /**
   * Version 4 (STE-3737): `[element, a, b]` triples (World.excludeWhileHeld): particles a and b (particle indices, both
   * in this set, different) do not collide while distance element `element` holds; a hinge's opposite vertices, kept
   * apart by its interior edge. Omitted when empty.
   */
  excludeWhileHeld?: [number, number, number][];
  /**
   * Version 4 (STE-3657, 2026-12-06): the set's velocity damping rate (ParticleOptions.damping), 1/s, above 0 and at
   * most 1000. Absent: none.
   */
  damping?: number;
}

/**
 * A target drives a fixed body (Target.drive, version 3): each step's velocity takes the body onto the
 * target's pose times `offset` (default none). A body has one target.
 */
export interface DriveSpec {
  target: number;
  body: number;
  offset?: { position: Vec3; rotation: Quat4 };
}

export interface SceneSpec3D {
  /** SCENE_SPEC_VERSION_WORLD when it uses a version 4 feature; else SCENE_SPEC_VERSION_SKELETON when it uses a version 3 feature; else SCENE_SPEC_VERSION_DEFORMABLES when it has particles, elements, materials or targets; otherwise SCENE_SPEC_VERSION. */
  version: typeof SCENE_SPEC_VERSION | typeof SCENE_SPEC_VERSION_DEFORMABLES | typeof SCENE_SPEC_VERSION_SKELETON | typeof SCENE_SPEC_VERSION_WORLD;
  dimension: '3d';
  name: string;
  /** The seed the scene was built from, when it has one. */
  seed: number | null;
  /** The axis a number `gravity` is along (a vector gravity is in world axes). */
  up: 'z';
  /**
   * m/s²: a number is the acceleration along up (negative: down). Version 4: a vector in world axes, for
   * gravity off z (a World's default is [0, -9.81, 0]); a writer writes the number whenever it is [0, 0, g].
   */
  gravity: number | Vec3;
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
  /**
   * Version 2 (all absent in version 1, never empty arrays). The reference solver holds the
   * particles after every starting body, and creates the elements after the constraints.
   */
  particles?: ParticleSpec[];
  elements?: ElementSpec[];
  materials?: MaterialSpec[];
  targets?: TargetSpec[];
  /**
   * Version 3 (absent otherwise, never empty arrays). Sets partition `particles` in order and
   * groups are runs of `targets`: how the World is asked for them, with no effect on the solver's
   * result (slots are given in order either way). Without `particleSets` the World loader makes
   * a set of each run of particles that share a radius and friction. A set's version 4 fields
   * (`selfCollision`, `excludeWhileHeld`, `damping`) do change the result: they are the set's collisions and
   * its velocity damping.
   */
  particleSets?: ParticleSetSpec[];
  targetGroups?: TargetGroupSpec[];
  drives?: DriveSpec[];
  /**
   * Version 3: the World's `particleContactDistance` (m, at least 0; docs/API.md "Speculative
   * particle contacts"): a collision setting of the scene, as `sdf.params` is. Needs particles.
   */
  particleContactDistance?: number;
  /** Version 4: the wind (see `WindSpec`). Only with aero elements. */
  wind?: WindSpec;
}

export interface SpawnSpec {
  step: number;
  first: number;
  count: number;
}

/** How many of a spec's bodies exist before the first step. */
export const initialBodyCount = (spec: SceneSpec): number =>
  (spec.dimension === '3d' && spec.spawns?.length ? spec.spawns[0].first : spec.bodies.length);

const DEFORMABLES = ['particles', 'elements', 'materials', 'targets'] as const;

/** Whether a spec has particles, elements, materials or targets: what makes it version 2. */
export const hasDeformables = (spec: SceneSpec): boolean =>
  spec.dimension === '3d' && DEFORMABLES.some((k) => (spec[k]?.length ?? 0) > 0);

/**
 * The version 3 features a spec uses, each as the first entry and field that uses it (`bodies[2].shape
 * (capsule)`), in a fixed order. Empty for a spec of version 1 or 2 content.
 */
export function skeletonFeatures(spec: SceneSpec): string[] {
  if (spec.dimension !== '3d') return [];
  const found: string[] = [];
  const first = <T>(list: T[] | undefined, test: (x: T) => boolean, at: (i: number) => string) => {
    const i = Array.isArray(list) ? list.findIndex((x) => x && typeof x === 'object' && test(x)) : -1;
    if (i >= 0) found.push(at(i));
  };
  first(spec.bodies, (b) => b.shape === 'capsule', (i) => `bodies[${i}].shape (capsule)`);
  first(spec.constraints, (c) => c.type === 'hinge', (i) => `constraints[${i}].type (hinge)`);
  first(spec.targets, (t) => t.track !== undefined, (i) => `targets[${i}].track`);
  first(spec.elements, (e) => e.type === 'attachment' && e.stiffness === 'pin', (i) => `elements[${i}].stiffness (pin)`);
  first(spec.elements, (e) => e.type === 'attachment' && e.skin !== undefined, (i) => `elements[${i}].skin`);
  for (const k of ['particleSets', 'targetGroups', 'drives', 'particleContactDistance'] as const) if (spec[k] !== undefined) found.push(k);
  return found;
}

/** Whether a spec uses a version 3 feature: what makes it version 3. */
export const hasSkeletonFeatures = (spec: SceneSpec): boolean => skeletonFeatures(spec).length > 0;

/**
 * The version 4 features a spec uses, each as the first entry and field that uses it (`bodies[2].group`,
 * `constraints[0].motor (position)`), in a fixed order. Empty for a spec of version 1 to 3 content.
 */
export function worldFeatures(spec: SceneSpec): string[] {
  if (spec.dimension !== '3d') return [];
  const found: string[] = [];
  if (Array.isArray(spec.gravity)) found.push('gravity (vector)');
  const tread = Array.isArray(spec.hulls) ? spec.hulls.findIndex(h => h?.rollingCylinder !== undefined) : -1;
  if (tread >= 0) found.push(`hulls[${tread}].rollingCylinder`);
  const has = (x: unknown, k: string) => !!x && typeof x === 'object' && (x as Record<string, unknown>)[k] !== undefined;
  for (const shape of ['mesh', 'heightfield', 'compound'] as const) {
    const i = Array.isArray(spec.bodies) ? spec.bodies.findIndex((b) => b && b.shape === shape) : -1;
    if (i >= 0) found.push(`bodies[${i}].shape (${shape})`);
  }
  for (const k of ['group', 'collidesWith', 'gravityScale', 'damping', 'allowSleep'] as const) {
    const i = Array.isArray(spec.bodies) ? spec.bodies.findIndex((b) => has(b, k)) : -1;
    if (i >= 0) found.push(`bodies[${i}].${k}`);
  }
  const constraints: ConstraintSpec3D[] = Array.isArray(spec.constraints) ? spec.constraints : [];
  for (const k of ['fractureTorque', 'yieldTorque', 'swingTwist'] as const) {
    const i = constraints.findIndex((c) => has(c, k));
    if (i >= 0) found.push(`constraints[${i}].${k}`);
  }
  const position = constraints.findIndex((c) => c && c.type === 'hinge' && has(c, 'motor') && (c.motor as { type?: unknown }).type === 'position');
  if (position >= 0) found.push(`constraints[${position}].motor (position)`);
  // Sensors, world-anchor policies, strain limits and damping, bending and aero elements, wind (STE-3733's last slice)
  const sensor = Array.isArray(spec.bodies) ? spec.bodies.findIndex((b) => has(b, 'sensor')) : -1;
  if (sensor >= 0) found.push(`bodies[${sensor}].sensor`);
  const policy = constraints.findIndex((c) => has(c, 'worldAnchorPolicy'));
  if (policy >= 0) found.push(`constraints[${policy}].worldAnchorPolicy`);
  const elements: ElementSpec[] = Array.isArray(spec.elements) ? spec.elements : [];
  for (const k of ['strainLimit', 'damping'] as const) {
    const i = elements.findIndex((e) => has(e, k));
    if (i >= 0) found.push(`elements[${i}].${k}`);
  }
  for (const type of ['bending', 'aero'] as const) {
    const i = elements.findIndex((e) => e && e.type === type);
    if (i >= 0) found.push(`elements[${i}].type (${type})`);
  }
  if (spec.wind !== undefined) found.push('wind');
  // Self-collision per particle set (STE-3737) and a set's damping rate (STE-3657)
  for (const k of ['selfCollision', 'excludeWhileHeld', 'damping'] as const) {
    const i = Array.isArray(spec.particleSets) ? spec.particleSets.findIndex((p) => has(p, k)) : -1;
    if (i >= 0) found.push(`particleSets[${i}].${k}`);
  }
  return found;
}

/** A 3D spec's gravity as a vector in world axes: [0, 0, gravity] for a number. */
export const gravityVector = (spec: SceneSpec3D): Vec3 => (Array.isArray(spec.gravity) ? [spec.gravity[0], spec.gravity[1], spec.gravity[2]] : [0, 0, spec.gravity]);

/**
 * For a loader whose gravity is a number along z (the CPU reference, Rapier): the spec's gravity as that
 * number, or null when it is a vector off z (which such a loader refuses, naming `gravityOffZ`).
 */
export const gravityAlongZ = (spec: SceneSpec3D): number | null => {
  const [x, y, z] = gravityVector(spec);
  return x === 0 && y === 0 ? z : null;
};

/** How a loader that takes gravity along z names a spec's gravity it refuses. */
export const gravityOffZ = (spec: SceneSpec3D): string => `gravity [${gravityVector(spec).join(', ')}] (off z)`;

/**
 * `worldFeatures` as a loader whose gravity is a number along z sees them: a vector gravity along z is no
 * feature (it is that number), and one off z is named with its value (`gravityOffZ`).
 */
export const worldFeaturesAlongZ = (spec: SceneSpec3D): string[] =>
  worldFeatures(spec).flatMap((f) => (f !== 'gravity (vector)' ? [f] : gravityAlongZ(spec) === null ? [gravityOffZ(spec)] : []));

/** Whether a spec uses a version 4 feature: what makes it version 4. */
export const hasWorldFeatures = (spec: SceneSpec): boolean => worldFeatures(spec).length > 0;

/** The version a writer gives `spec`: the lowest that holds its content. */
export const sceneSpecVersion = (spec: SceneSpec): SceneSpec3D['version'] =>
  (hasWorldFeatures(spec) ? SCENE_SPEC_VERSION_WORLD : hasSkeletonFeatures(spec) ? SCENE_SPEC_VERSION_SKELETON : hasDeformables(spec) ? SCENE_SPEC_VERSION_DEFORMABLES : SCENE_SPEC_VERSION);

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

/** Throws unless `value` is a spec this build reads: right version and dimension, all numbers finite, indices in range. */
export function validateSceneSpec(value: unknown): SceneSpec {
  const spec = value as SceneSpec;
  if (!spec || typeof spec !== 'object') throw new Error('scene spec: not an object');
  const version: unknown = spec.version;
  const v2 = version === SCENE_SPEC_VERSION_DEFORMABLES, v3 = version === SCENE_SPEC_VERSION_SKELETON, v4 = version === SCENE_SPEC_VERSION_WORLD;
  if (version !== SCENE_SPEC_VERSION && !v2 && !v3 && !v4) throw new Error(`scene spec: version ${String(version)} (this build reads ${SCENE_SPEC_VERSION}, ${SCENE_SPEC_VERSION_DEFORMABLES}, ${SCENE_SPEC_VERSION_SKELETON} and ${SCENE_SPEC_VERSION_WORLD})`);
  if (spec.dimension !== '3d' && spec.dimension !== '2d') throw new Error(`scene spec: dimension ${String((spec as { dimension?: unknown }).dimension)} is not supported`);
  const present = DEFORMABLES.filter((k) => (spec as SceneSpec3D)[k] !== undefined);
  if (!v2 && !v3 && !v4 && present.length) throw new Error(`scene spec: ${present.join(', ')} need version ${SCENE_SPEC_VERSION_DEFORMABLES}`);
  for (const k of present) if (!Array.isArray((spec as SceneSpec3D)[k]) || !(spec as SceneSpec3D)[k]!.length) throw new Error(`scene spec: ${k} must be a non-empty array (omit it when empty)`);
  const skeleton = skeletonFeatures(spec);
  if (!v3 && !v4 && skeleton.length) throw new Error(`scene spec: ${skeleton.join(', ')} need version ${SCENE_SPEC_VERSION_SKELETON}`);
  const world = worldFeatures(spec);
  if (!v4 && world.length) throw new Error(`scene spec: ${world.join(', ')} need version ${SCENE_SPEC_VERSION_WORLD}`);
  if (spec.dimension === '3d' && Array.isArray(spec.gravity) && !isVec3(spec.gravity)) throw new Error('scene spec: gravity must be a number or [x, y, z]');
  if (v4 && !world.length) throw new Error(`scene spec: version ${SCENE_SPEC_VERSION_WORLD} is for a 3D spec that uses a version 4 feature (gravity as a vector; mesh, heightfield and compound bodies; a body's group, collidesWith, gravityScale, damping, allowSleep or sensor; a joint's fractureTorque, yieldTorque, swingTwist or worldAnchorPolicy; a hinge position motor; a distance element's strainLimit or damping; bending and aero elements; wind; a particle set's selfCollision, excludeWhileHeld or damping); write version ${spec.dimension === '3d' ? sceneSpecVersion(spec) : SCENE_SPEC_VERSION}`);
  if (v2 && !hasDeformables(spec)) throw new Error(`scene spec: version ${SCENE_SPEC_VERSION_DEFORMABLES} is for a 3D spec with particles, elements, materials or targets; write version ${SCENE_SPEC_VERSION}`);
  if (v3 && !skeleton.length) throw new Error(`scene spec: version ${SCENE_SPEC_VERSION_SKELETON} is for a 3D spec that uses a version 3 feature (capsule bodies, hinges, target tracks, particleSets, targetGroups, drives, pin or skinned attachments, particleContactDistance); write version ${spec.dimension === '3d' ? sceneSpecVersion(spec) : SCENE_SPEC_VERSION}`);
  for (const k of ['particleSets', 'targetGroups', 'drives'] as const) {
    const list = (spec as SceneSpec3D)[k];
    if (list !== undefined && (!Array.isArray(list) || !list.length)) throw new Error(`scene spec: ${k} must be a non-empty array (omit it when empty)`);
  }
  if (!Array.isArray(spec.bodies) || !Array.isArray(spec.constraints) || (spec.dimension === '3d' && !Array.isArray(spec.hulls))) throw new Error('scene spec: bodies, constraints and hulls must be arrays');
  const finite = (v: unknown, path: string): void => {
    if (typeof v === 'number') {
      if (!Number.isFinite(v)) throw new Error(`scene spec: ${path} is not finite`);
    } else if (Array.isArray(v)) v.forEach((x, i) => finite(x, `${path}[${i}]`));
    else if (v && typeof v === 'object') for (const [k, x] of Object.entries(v)) finite(x, `${path}.${k}`);
  };
  finite(spec, 'spec');
  if (spec.dimension === '3d') spec.hulls.forEach((h, i) => {
    if (h?.rollingCylinder === undefined) return;
    if (h.rollingCylinder !== true || !isVec3(h.size) || h.size[0] !== h.size[2] || h.size[0] <= 0 || h.size[1] <= 0) {
      throw new Error(`scene spec: hulls[${i}].rollingCylinder requires true and a positive cylinder size [diameter, height, diameter]`);
    }
  });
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
    if (b.shape === 'capsule') checkCapsule(b, i);
    if (b.field !== undefined && !(Number.isInteger(b.field) && b.field >= 0 && b.field < (spec.sdf?.fields.length ?? 0))) throw new Error(`scene spec: bodies[${i}].field is not a field index`);
    if (b.shape === 'hull' && !(Number.isInteger(b.hull) && b.hull! >= 0 && b.hull! < spec.hulls.length)) throw new Error(`scene spec: bodies[${i}].hull is not a hull index`);
  });
  spec.constraints.forEach((c, i) => {
    body(c.a, `constraints[${i}].a`, c.type !== 'spring');
    body(c.b, `constraints[${i}].b`, false);
    if (c.type === 'hinge') checkHinge(c, `constraints[${i}]`);
  });
  if (spec.dimension === '3d' && (v2 || v3 || v4)) checkDeformables(spec, initial);
  if (spec.dimension === '3d' && (v3 || v4)) checkSkeleton(spec, initial);
  if (spec.dimension === '3d' && v4) checkWorldFeatures(spec);
  return spec;
}

const isVec3 = (v: unknown): boolean => Array.isArray(v) && v.length === 3 && v.every((x) => typeof x === 'number');
const isQuat = (v: unknown): boolean => Array.isArray(v) && v.length === 4 && v.every((x) => typeof x === 'number');
const nonzero = (v: number[]): boolean => v.some((x) => x !== 0);

/** A capsule body: its size is [2r, 2(h + r), 2r], and none of a hull's, a sail's or a field's. */
function checkCapsule(b: BodySpec3D, i: number): void {
  const at = `scene spec: bodies[${i}]`;
  if (!isVec3(b.size) || !(b.size[0] > 0) || b.size[0] !== b.size[2] || !(b.size[1] >= b.size[0])) throw new Error(`${at}.size must be [2r, 2(h + r), 2r] for a capsule (r above 0, h at least 0)`);
  for (const k of ['hull', 'sail', 'field'] as const) if (b[k] !== undefined) throw new Error(`${at}.${k} does not apply to a capsule`);
}

/** A hinge: finite vectors, a nonzero axis and rest, limits inside (-π, π) or null, a velocity or (version 4) position motor with a torque cap above 0. */
function checkHinge(h: HingeSpec3D, at: string): void {
  at = `scene spec: ${at}`;
  for (const k of ['anchorA', 'anchorB', 'axisA'] as const) if (!isVec3(h[k])) throw new Error(`${at}.${k} must be [x, y, z]`);
  if (!nonzero(h.axisA)) throw new Error(`${at}.axisA must not be zero`);
  if (!isQuat(h.rest) || !nonzero(h.rest)) throw new Error(`${at}.rest must be a nonzero quaternion [x, y, z, w] (the angle-0 pose is always stated)`);
  if (h.limits !== undefined) {
    const [lo, hi] = Array.isArray(h.limits) && h.limits.length === 2 ? h.limits : [NaN, NaN];
    const side = (x: unknown) => x === null || (typeof x === 'number' && x > -Math.PI && x < Math.PI);
    if (!side(lo) || !side(hi) || (lo !== null && hi !== null && lo > hi)) throw new Error(`${at}.limits must be [lower, upper], each an angle inside (-π, π) or null, lower at most upper`);
  }
  if (h.motor !== undefined) {
    const m = h.motor as { type?: unknown; speed?: unknown; maxTorque?: unknown } | null;
    // A position motor (version 4: what makes the spec version 4, so it is checked in checkWorldFeatures)
    if (m && typeof m === 'object' && m.type === 'position') checkPositionMotor(h.motor as Extract<NonNullable<HingeSpec3D['motor']>, { type: 'position' }>, `${at}.motor`);
    else if (!m || typeof m !== 'object' || m.type !== 'velocity' || typeof m.speed !== 'number' || !(typeof m.maxTorque === 'number' && m.maxTorque > 0)) throw new Error(`${at}.motor must be { type: 'velocity', speed, maxTorque } with maxTorque above 0`);
  }
  if (h.fracture !== null && !(typeof h.fracture === 'number' && h.fracture >= 0)) throw new Error(`${at}.fracture must be null (never) or at least 0`);
  if (typeof h.fractureLinear !== 'boolean') throw new Error(`${at}.fractureLinear must be true or false`);
}

/** A hinge position motor (version 4): a target angle, a torque cap above 0, an optional stiffness above 0 and damping at least 0 (above 0 only with a stiffness). */
function checkPositionMotor(m: { targetAngle: number; maxTorque: number; stiffness?: number; damping?: number }, at: string): void {
  const shape = `${at} must be { type: 'position', targetAngle, maxTorque, stiffness?, damping? }`;
  if (typeof m.targetAngle !== 'number' || !(typeof m.maxTorque === 'number' && m.maxTorque > 0)) throw new Error(`${shape} with maxTorque above 0`);
  if (m.stiffness !== undefined && !(typeof m.stiffness === 'number' && m.stiffness > 0)) throw new Error(`${at}.stiffness must be above 0 (leave it out for a hard motor)`);
  if (m.damping !== undefined) {
    if (!(typeof m.damping === 'number' && m.damping >= 0)) throw new Error(`${at}.damping must be at least 0`);
    if (m.damping > 0 && m.stiffness === undefined) throw new Error(`${at}.damping above 0 needs a stiffness (a hard motor has no damping)`);
  }
}

/** A swing or twist limit side: an angle strictly inside (lo, hi). */
const inside = (x: unknown, lo: number, hi: number): boolean => typeof x === 'number' && x > lo && x < hi;

/**
 * Version 4 content: a body's collision groups, gravity scale, damping and allowSleep; a joint's torque
 * thresholds and swing-twist limits (a hinge's position motor is checked with the hinge). The bounds are the
 * World's (BodyOptions, JointOptions), so a spec that passes does not fail at load on them.
 */
function checkWorldFeatures(spec: SceneSpec3D): void {
  const mask = (x: unknown) => Number.isInteger(x) && (x as number) >= 0 && (x as number) <= 0xffffffff;
  spec.bodies.forEach((b, i) => {
    const at = `scene spec: bodies[${i}]`;
    for (const k of ['group', 'collidesWith'] as const) if (b[k] !== undefined && !mask(b[k])) throw new Error(`${at}.${k} must be a bitmask: a whole number from 0 to 4294967295 (2³² − 1)`);
    if (b.gravityScale !== undefined && !(typeof b.gravityScale === 'number' && b.gravityScale >= -1000 && b.gravityScale <= 1000)) throw new Error(`${at}.gravityScale must be within [-1000, 1000]`);
    if (b.damping !== undefined) {
      const d = b.damping as Partial<{ linear: unknown; angular: unknown }> | null;
      const rate = (x: unknown) => typeof x === 'number' && x >= 0 && x <= 1000;
      if (!d || typeof d !== 'object' || !rate(d.linear) || !rate(d.angular)) throw new Error(`${at}.damping must be { linear, angular }, each a rate within [0, 1000] (1/s)`);
    }
    if (b.allowSleep !== undefined && (b.allowSleep as unknown) !== false) throw new Error(`${at}.allowSleep is false or absent (a body may sleep by default)`);
    if (b.shape === 'mesh' || b.shape === 'heightfield') checkGeometryBody(b, at);
    else if (b.shape === 'compound') checkCompoundBody(b, at, spec.hulls.length);
    for (const k of ['mesh', 'heightfield', 'compound'] as const) if (b[k] !== undefined && b.shape !== k) throw new Error(`${at}.${k} is for a body of shape '${k}'`);
  });
  spec.constraints.forEach((c, i) => {
    const at = `scene spec: constraints[${i}]`;
    if (c.type !== 'joint' && c.type !== 'hinge') {
      for (const k of ['fractureTorque', 'yieldTorque', 'swingTwist']) if ((c as unknown as Record<string, unknown>)[k] !== undefined) throw new Error(`${at}.${k} is for joints${k === 'fractureTorque' ? ' and hinges' : ''}`);
      return;
    }
    const torque = (k: 'fractureTorque' | 'yieldTorque', v: unknown) => {
      if (v !== undefined && !(typeof v === 'number' && v >= 0)) throw new Error(`${at}.${k} must be a torque of at least 0 (N·m)`);
    };
    torque('fractureTorque', c.fractureTorque);
    // A fixed joint's fracture with fractureLinear beside a torque threshold is its pull alone, in newtons (JointOptions.breakOnPull)
    const pull = c.type === 'joint' && c.stiffnessAng === null && c.swingTwist === undefined && c.fractureLinear && c.fracture !== null && (c.fractureTorque !== undefined || c.yieldTorque !== undefined);
    if (pull && !(typeof c.fracture === 'number' && c.fracture > 0)) throw new Error(`${at}.fracture with fractureLinear beside a torque threshold is the pull that breaks the joint, a force above 0 (N)`);
    if (c.fractureTorque !== undefined && !pull && (c.fracture !== null || c.fractureLinear)) throw new Error(`${at}.fractureTorque replaces fracture: give fracture null and fractureLinear false (a pull is in newtons: only a fixed joint holds one beside a torque, as fracture with fractureLinear)`);
    if (c.type === 'hinge') {
      for (const k of ['yieldTorque', 'swingTwist']) if ((c as unknown as Record<string, unknown>)[k] !== undefined) throw new Error(`${at}.${k} does not apply to a hinge`);
      return;
    }
    const ball = c.stiffnessAng === 0;
    torque('yieldTorque', c.yieldTorque);
    if (c.yieldTorque !== undefined) {
      if (ball) throw new Error(`${at}.yieldTorque is for a fixed joint (stiffnessAng null); a ball joint has no angle lock to bend`);
      if (c.yield !== null || (c.fracture !== null && !pull)) throw new Error(`${at}.yieldTorque replaces yield: give yield null, and fracture null (mixed units: give fractureTorque), or fracture with fractureLinear for the pull in newtons`);
    }
    if (c.swingTwist !== undefined) checkSwingTwist(c, at);
    else if (ball && c.fractureTorque !== undefined) throw new Error(`${at}.fractureTorque on a ball joint needs swingTwist (a plain ball joint has no angle lock to carry a torque)`);
    if (c.worldAnchorPolicy !== undefined) {
      if ((c.worldAnchorPolicy as unknown) !== 'inertial-hard') throw new Error(`${at}.worldAnchorPolicy is 'inertial-hard' or absent ('legacy')`);
      const plain = c.a === null && ball && c.stiffnessLin === null && c.fracture === null && !c.fractureLinear && c.rest === null && c.restStart === null && c.yield === null && c.breakBend === null
        && c.fractureTorque === undefined && c.yieldTorque === undefined && c.swingTwist === undefined;
      if (!plain) throw new Error(`${at}.worldAnchorPolicy is for a world joint: a null, a hard ball joint (stiffnessLin null, stiffnessAng 0) that never breaks, with no rest, yield or limits`);
    }
  });
  if (spec.constraints.some((c) => c.type !== 'joint' && c.type !== 'ignoreCollision' && (c as { worldAnchorPolicy?: unknown }).worldAnchorPolicy !== undefined)) throw new Error('scene spec: worldAnchorPolicy is for world joints');
  // Sensors (BodyOptions.sensor): boxes, spheres and hulls, in a spec with no mesh, heightfield or compound (the World refuses them together)
  const sensor = spec.bodies.findIndex((b) => b.sensor !== undefined);
  if (sensor >= 0) {
    spec.bodies.forEach((b, i) => {
      if (b.sensor === undefined) return;
      const at = `scene spec: bodies[${i}].sensor`;
      if ((b.sensor as unknown) !== true) throw new Error(`${at} is true or absent`);
      if ((b.shape !== 'box' && b.shape !== 'sphere' && b.shape !== 'hull') || b.sail || b.field !== undefined) throw new Error(`${at}: a sensor is a box, sphere or hull (the World's native sensors)`);
    });
    const geometry = spec.bodies.findIndex((b) => b.shape === 'mesh' || b.shape === 'heightfield' || b.shape === 'compound');
    if (geometry >= 0) throw new Error(`scene spec: bodies[${geometry}] is a ${spec.bodies[geometry].shape} in a spec with sensors (bodies[${sensor}]); the World holds no meshes, heightfields or compounds with sensors`);
  }
  checkWorldElements(spec);
  checkSelfCollision(spec);
}

/** A particle set's self-collision and its pairs kept apart while a distance element holds (version 4, STE-3737). */
function checkSelfCollision(spec: SceneSpec3D): void {
  const elements = spec.elements ?? [];
  spec.particleSets?.forEach((s, i) => {
    const at = `scene spec: particleSets[${i}]`;
    if (s.selfCollision !== undefined && (s.selfCollision as unknown) !== true) throw new Error(`${at}.selfCollision is true or absent`);
    const rate = s.damping as unknown;
    if (rate !== undefined && !(typeof rate === 'number' && rate > 0 && Number.isFinite(Math.fround(rate)) && Math.fround(rate) <= 1000)) throw new Error(`${at}.damping must be a rate above 0 and at most 1000 (1/s; omit it for none)`);
    if (s.excludeWhileHeld === undefined) return;
    const list = s.excludeWhileHeld as unknown;
    if (!Array.isArray(list) || !list.length) throw new Error(`${at}.excludeWhileHeld must be a non-empty array (omit it when empty)`);
    const inSet = (p: unknown) => Number.isInteger(p) && (p as number) >= s.first && (p as number) < s.first + s.count;
    list.forEach((t: unknown, k) => {
      const ok = Array.isArray(t) && t.length === 3 && Number.isInteger(t[0]) && t[0] >= 0 && t[0] < elements.length && inSet(t[1]) && inSet(t[2]) && t[1] !== t[2];
      if (!ok) throw new Error(`${at}.excludeWhileHeld[${k}] must be [element, a, b]: an element index (of ${elements.length}) and two different particles of the set (${s.first} to ${s.first + s.count - 1})`);
      if (elements[t[0]].type !== 'distance') throw new Error(`${at}.excludeWhileHeld[${k}]: elements[${t[0]}] is a ${elements[t[0]].type} element; a pair is held apart by a distance element`);
    });
  });
}

/** Version 4 elements: a distance element's strain limit and damping, bending and aero elements; and the wind they feel. */
function checkWorldElements(spec: SceneSpec3D): void {
  const particles = spec.particles?.length ?? 0;
  const above0 = (x: unknown) => typeof x === 'number' && x > 0;
  const indices = (list: unknown, n: number, at: string) => {
    if (!Array.isArray(list) || list.length !== n || !list.every((i) => Number.isInteger(i) && i >= 0 && i < particles) || new Set(list).size !== n) {
      throw new Error(`${at}.particles must be ${n} different particle indices (of ${particles})`);
    }
  };
  let aero = false;
  (spec.elements ?? []).forEach((e, i) => {
    const at = `scene spec: elements[${i}]`;
    if (e.type === 'distance') {
      for (const k of ['strainLimit', 'damping'] as const) {
        if (e[k] === undefined) continue;
        if (!above0(e[k])) throw new Error(`${at}.${k} must be above 0 (absent: none)`);
        if (e.stiffness === null) throw new Error(`${at}.${k} needs a finite stiffness (a hard element already holds its length)`);
        if (e.blocks.some((r) => r !== null && 'body' in r)) throw new Error(`${at}.${k} needs particle or world-point ends, not a rigid body`);
      }
    } else if (e.type === 'attachment') {
      for (const k of ['strainLimit', 'damping']) if ((e as unknown as Record<string, unknown>)[k] !== undefined) throw new Error(`${at}.${k} is for distance elements`);
    } else if (e.type === 'bending') {
      indices(e.particles, 4, at);
      if (!above0(e.stiffness)) throw new Error(`${at}.stiffness must be above 0 (N·m)`);
      if (e.damping !== undefined && !above0(e.damping)) throw new Error(`${at}.damping must be above 0 (absent: none)`);
      if (e.weights !== undefined) {
        const w = e.weights as Partial<{ K: unknown; c: unknown }> | null;
        if (!w || typeof w !== 'object' || !Array.isArray(w.K) || w.K.length !== 4 || !w.K.every((x) => typeof x === 'number') || !above0(w.c)) throw new Error(`${at}.weights must be { K: [four numbers], c } with c above 0`);
      }
    } else if (e.type === 'aero') {
      indices(e.particles, 3, at);
      if (e.drag !== undefined && !above0(e.drag)) throw new Error(`${at}.drag must be above 0 (absent: 1)`);
      aero = true;
    }
  });
  if (spec.wind === undefined) return;
  const w = spec.wind as Partial<WindSpec> | null;
  if (!w || typeof w !== 'object' || !isVec3(w.velocity) || !(typeof w.gust === 'number' && w.gust >= 0) || !(typeof w.pressure === 'number' && w.pressure >= 0)) throw new Error('scene spec: wind must be { velocity: [x, y, z], gust, pressure, up? }, gust and pressure at least 0');
  if (w.up !== undefined && (!isVec3(w.up) || !nonzero(w.up))) throw new Error('scene spec: wind.up must be [x, y, z], not zero');
  if (!aero) throw new Error('scene spec: wind needs aero elements (nothing else feels it)');
}

/** A mesh or heightfield body (version 4): fixed and still, its asset named with a hash, and its own fields in range. */
function checkGeometryBody(b: BodySpec3D, at: string): void {
  const shape = b.shape as 'mesh' | 'heightfield', other = shape === 'mesh' ? 'heightfield' : 'mesh';
  if (b.mass !== 0 || nonzero(b.velocity) || nonzero(b.angularVelocity)) throw new Error(`${at}: a ${shape} is fixed: mass 0, velocity and angularVelocity 0 (a kinematic mesh's velocity is not authored content)`);
  for (const k of ['hull', 'sail', 'field', 'gravityScale', 'damping', other] as const) if (b[k] !== undefined) throw new Error(`${at}.${k} does not apply to a ${shape}`);
  const g = b[shape] as Partial<MeshSpec & HeightfieldSpec> | undefined;
  if (!g || typeof g !== 'object') throw new Error(`${at}.${shape} must be { asset, hash, ... }: a ${shape} is named by asset`);
  if (typeof g.asset !== 'string' || !g.asset) throw new Error(`${at}.${shape}.asset must be a non-empty string (the id World.load's assets resolve)`);
  if (typeof g.hash !== 'string' || !ASSET_HASH.test(g.hash)) throw new Error(`${at}.${shape}.hash must be 'sha256:' and 64 lowercase hex digits (sceneAssetHash)`);
  if (shape === 'mesh') {
    if (g.doubleSided !== undefined && g.doubleSided !== true) throw new Error(`${at}.mesh.doubleSided is true or absent`);
    if (g.edgeAngle !== undefined && !(typeof g.edgeAngle === 'number' && g.edgeAngle >= 0 && g.edgeAngle <= 180)) throw new Error(`${at}.mesh.edgeAngle must be degrees from 0 to 180`);
    if (g.weld !== undefined && !(typeof g.weld === 'number' && g.weld >= 0)) throw new Error(`${at}.mesh.weld must be at least 0`);
    return;
  }
  const side = (n: unknown) => Number.isInteger(n) && (n as number) >= 2 && (n as number) <= 1025;
  if (!side(g.rows) || !side(g.columns)) throw new Error(`${at}.heightfield.rows and columns must be whole numbers from 2 to 1025`);
  if (!Array.isArray(g.size) || g.size.length !== 2 || !g.size.every((x) => typeof x === 'number' && x > 0)) throw new Error(`${at}.heightfield.size must be [x, z], each above 0 (metres)`);
  if (g.precision !== undefined && g.precision !== 'u16' && g.precision !== 'f32') throw new Error(`${at}.heightfield.precision is 'u16', 'f32' or absent`);
}

/** A compound body (version 4): 1 to 16 parts of the four shapes, each with its own fields in range and nothing else. */
function checkCompoundBody(b: BodySpec3D, at: string, hulls: number): void {
  for (const k of ['hull', 'sail', 'field'] as const) if (b[k] !== undefined) throw new Error(`${at}.${k} does not apply to a compound (its hull parts name hulls)`);
  const parts = (b.compound as Partial<CompoundSpec> | undefined)?.parts;
  if (!Array.isArray(parts) || parts.length < 1 || parts.length > 16) throw new Error(`${at}.compound must be { parts: [...] } with 1 to 16 parts`);
  const positive = (x: unknown) => typeof x === 'number' && x > 0;
  parts.forEach((p: Partial<CompoundPartSpec>, i) => {
    const pt = `${at}.compound.parts[${i}]`;
    if (!p || typeof p !== 'object') throw new Error(`${pt} must be an object`);
    if (p.shape !== 'box' && p.shape !== 'sphere' && p.shape !== 'capsule' && p.shape !== 'hull') throw new Error(`${pt}.shape must be 'box', 'sphere', 'capsule' or 'hull'`);
    if (!isVec3(p.position)) throw new Error(`${pt}.position must be [x, y, z]`);
    if (!isQuat(p.rotation) || !nonzero(p.rotation!)) throw new Error(`${pt}.rotation must be a nonzero quaternion [x, y, z, w]`);
    if (!positive(p.density)) throw new Error(`${pt}.density must be above 0 (kg/m³)`);
    if (!(typeof p.friction === 'number' && p.friction >= 0)) throw new Error(`${pt}.friction must be at least 0`);
    const own: Record<string, readonly string[]> = { box: ['size'], sphere: ['radius'], capsule: ['radius', 'halfLength'], hull: ['hull'] };
    for (const k of ['size', 'radius', 'halfLength', 'hull'] as const) if (p[k] !== undefined && !own[p.shape].includes(k)) throw new Error(`${pt}.${k} does not apply to a ${p.shape} part`);
    if (p.shape === 'box' && !(isVec3(p.size) && p.size!.every(positive))) throw new Error(`${pt}.size must be [x, y, z], each above 0`);
    if ((p.shape === 'sphere' || p.shape === 'capsule') && !positive(p.radius)) throw new Error(`${pt}.radius must be above 0`);
    if (p.shape === 'capsule' && !(typeof p.halfLength === 'number' && p.halfLength >= 0)) throw new Error(`${pt}.halfLength must be at least 0`);
    if (p.shape === 'hull' && !(Number.isInteger(p.hull) && p.hull! >= 0 && p.hull! < hulls)) throw new Error(`${pt}.hull is not a hull index`);
  });
}

/** A ball joint's swing-twist limits: on a ball joint with a stated rest, a nonzero twist axis, a swing axis off it, at least one limit. */
function checkSwingTwist(c: JointSpec3D, at: string): void {
  const st = c.swingTwist as Partial<SwingTwistSpec> | null;
  if (c.stiffnessAng !== 0) throw new Error(`${at}.swingTwist is for a ball joint (stiffnessAng 0)`);
  if (c.yield !== null || c.breakBend !== null || c.restStart !== null) throw new Error(`${at}: a ball joint with swingTwist neither yields nor bends (yield, breakBend and restStart null)`);
  if (!isQuat(c.rest) || !nonzero(c.rest!)) throw new Error(`${at}.rest must be a nonzero quaternion [x, y, z, w] with swingTwist (the pose with no swing and no twist is always stated)`);
  if (!st || typeof st !== 'object' || !isVec3(st.axisA) || !nonzero(st.axisA!)) throw new Error(`${at}.swingTwist.axisA must be [x, y, z], not zero`);
  if (st.swingAxisA !== undefined) {
    if (!isVec3(st.swingAxisA) || !nonzero(st.swingAxisA)) throw new Error(`${at}.swingTwist.swingAxisA must be [x, y, z], not zero`);
    const u = st.axisA!, v = st.swingAxisA;
    const cos = (u[0] * v[0] + u[1] * v[1] + u[2] * v[2]) / (Math.hypot(...u) * Math.hypot(...v));
    if (Math.abs(cos) > 1 - 1e-6) throw new Error(`${at}.swingTwist.swingAxisA lies along axisA: it must point off the twist axis`);
  }
  if (st.swing !== undefined && !(Array.isArray(st.swing) && st.swing.length === 2 && st.swing.every((x) => inside(x, 0, Math.PI)))) throw new Error(`${at}.swingTwist.swing must be [about y, about z], half-angles inside (0, π)`);
  if (st.twist !== undefined) {
    const [lo, hi] = Array.isArray(st.twist) && st.twist.length === 2 ? st.twist : [NaN, NaN];
    const side = (x: unknown) => x === null || inside(x, -Math.PI, Math.PI);
    if (!side(lo) || !side(hi) || (lo !== null && hi !== null && lo > hi)) throw new Error(`${at}.swingTwist.twist must be [lower, upper], each an angle inside (-π, π) or null, lower at most upper`);
  }
  if (st.swing === undefined && st.twist === undefined) throw new Error(`${at}.swingTwist needs swing or twist (without either, a plain ball joint)`);
}

/** Version 3 content that is not an element: target tracks and groups, particle sets, drives, `particleContactDistance`. */
function checkSkeleton(spec: SceneSpec3D, initial: number): void {
  const targets = spec.targets ?? [], particles = spec.particles ?? [];
  const frames = (t: TargetSpec): number => t.track!.poses.length / 7;
  let clock: { stepsPerFrame: number; at: number } | null = null;
  targets.forEach((t, i) => {
    const k = t.track;
    if (k === undefined) return;
    const at = `scene spec: targets[${i}].track`;
    if (!k || typeof k !== 'object') throw new Error(`${at} must be { stepsPerFrame, poses, teleport? }`);
    if (!Number.isInteger(k.stepsPerFrame) || k.stepsPerFrame < 1) throw new Error(`${at}.stepsPerFrame must be a positive whole number`);
    if (clock && clock.stepsPerFrame !== k.stepsPerFrame) throw new Error(`${at}.stepsPerFrame is ${k.stepsPerFrame}, targets[${clock.at}].track's is ${clock.stepsPerFrame}: every track shares one frame clock`);
    clock ??= { stepsPerFrame: k.stepsPerFrame, at: i };
    if (!Array.isArray(k.poses) || !k.poses.length || k.poses.length % 7 || !k.poses.every((x) => typeof x === 'number')) throw new Error(`${at}.poses must be numbers, 7 per frame (position xyz, rotation xyzw), at least one frame`);
    for (let f = 0; f < k.poses.length / 7; f++) if (!nonzero(k.poses.slice(7 * f + 3, 7 * f + 7))) throw new Error(`${at}.poses: the rotation of frame ${f} is zero`);
    if (k.teleport !== undefined) {
      const n = k.poses.length / 7;
      if (!Array.isArray(k.teleport) || !k.teleport.length || !k.teleport.every((f, j) => Number.isInteger(f) && f >= 0 && f < n && (j === 0 || f > k.teleport![j - 1]))) throw new Error(`${at}.teleport must be frame indices below ${n}, ascending, no repeats (omit it when empty)`);
    }
  });
  const grouped = new Map<number, number>();
  spec.targetGroups?.forEach((g, i) => {
    const at = `scene spec: targetGroups[${i}]`;
    if (!g || !Number.isInteger(g.first) || !Number.isInteger(g.count) || g.first < 0 || g.count < 1 || g.first + g.count > targets.length) throw new Error(`${at} must be { first, count }: a run of targets (${targets.length})`);
    for (let j = g.first; j < g.first + g.count; j++) {
      if (grouped.has(j)) throw new Error(`${at} overlaps targetGroups[${grouped.get(j)}] at targets[${j}]`);
      grouped.set(j, i);
    }
    const members = targets.slice(g.first, g.first + g.count);
    const tracked = members.filter((t) => t.track !== undefined).length;
    if (tracked !== 0 && tracked !== g.count) throw new Error(`${at}: its targets must all have a track, or none (a group is posed whole)`);
    if (tracked) members.forEach((t, k) => {
      const lead = members[0];
      if (frames(t) !== frames(lead) || JSON.stringify(t.track!.teleport) !== JSON.stringify(lead.track!.teleport)) throw new Error(`scene spec: targets[${g.first + k}].track must have the frames and teleport of targets[${g.first}].track (targetGroups[${i}] is posed whole)`);
    });
  });
  let next = 0;
  spec.particleSets?.forEach((s, i) => {
    const at = `particleSets[${i}]`;
    if (!s || !Number.isInteger(s.first) || !Number.isInteger(s.count) || s.count < 1 || s.first + s.count > particles.length) throw new Error(`scene spec: ${at} must be { first, count }: a run of particles (${particles.length})`);
    if (s.first !== next) throw new Error(`scene spec: ${at}.first must be ${next}: sets partition the particles in order`);
    for (let j = s.first + 1; j < s.first + s.count; j++) {
      for (const k of ['radius', 'friction'] as const) if (particles[j][k] !== particles[s.first][k]) throw new Error(`scene spec: particles[${j}].${k} differs from particles[${s.first}] in ${at}: a set shares one radius and friction`);
    }
    next = s.first + s.count;
  });
  if (spec.particleSets && next !== particles.length) throw new Error(`scene spec: particleSets cover ${next} of ${particles.length} particles`);
  const driven = new Map<number, number>();
  spec.drives?.forEach((d, i) => {
    const at = `scene spec: drives[${i}]`;
    if (!d || !Number.isInteger(d.target) || d.target < 0 || d.target >= targets.length) throw new Error(`${at}.target is not a target index`);
    if (!Number.isInteger(d.body) || d.body < 0 || d.body >= initial) throw new Error(`${at}.body is not a body index`);
    if (spec.bodies[d.body].mass !== 0) throw new Error(`${at}.body: a target drives a fixed body, and bodies[${d.body}].mass is not 0`);
    if (driven.has(d.body)) throw new Error(`${at}.body is already driven by drives[${driven.get(d.body)}]`);
    driven.set(d.body, i);
    if (d.offset !== undefined && (!d.offset || !isVec3(d.offset.position) || !isQuat(d.offset.rotation) || !nonzero(d.offset.rotation))) throw new Error(`${at}.offset must be { position: [x, y, z], rotation: [x, y, z, w] }, rotation nonzero`);
  });
  if (spec.particleContactDistance !== undefined) {
    if (!(typeof spec.particleContactDistance === 'number' && spec.particleContactDistance >= 0)) throw new Error('scene spec: particleContactDistance must be at least 0');
    if (!particles.length) throw new Error('scene spec: particleContactDistance needs particles');
  }
}

/** An attachment's skin: one to four distinct targets, weights, a point in each target's frame; on a particle, with no target or anchors of its own. */
function checkSkin(e: AttachmentElementSpec, at: string, a: string | null, b: string, targets: number): void {
  const skin = e.skin as Partial<SkinSpec> | null;
  if (a !== null || !b.startsWith('particle')) throw new Error(`scene spec: ${at}.skin needs blocks [null, a particle]`);
  if (e.target !== undefined) throw new Error(`scene spec: ${at} has a target and a skin; give one`);
  if (e.anchors !== undefined) throw new Error(`scene spec: ${at}.anchors must be absent with a skin (skin.anchors hold the points)`);
  if (!skin || typeof skin !== 'object' || !Array.isArray(skin.targets) || !Array.isArray(skin.weights) || !Array.isArray(skin.anchors)) throw new Error(`scene spec: ${at}.skin must be { targets, weights, anchors }, arrays`);
  const n = skin.targets.length;
  if (n < 1 || n > 4) throw new Error(`scene spec: ${at}.skin.targets holds 1 to 4 targets, not ${n}`);
  skin.targets.forEach((t, k) => {
    if (!Number.isInteger(t) || t < 0 || t >= targets) throw new Error(`scene spec: ${at}.skin.targets[${k}] is not a target index`);
    if (skin.targets!.indexOf(t) !== k) throw new Error(`scene spec: ${at}.skin.targets[${k}] repeats target ${t}`);
  });
  if (skin.weights.length !== n || !skin.weights.every((w) => typeof w === 'number' && w >= 0) || !(skin.weights.reduce((x, w) => x + w, 0) > 0)) throw new Error(`scene spec: ${at}.skin.weights must be ${n} numbers, each at least 0, summing above 0`);
  if (skin.anchors.length !== n || !skin.anchors.every(isVec3)) throw new Error(`scene spec: ${at}.skin.anchors must be ${n} points [x, y, z], one per target`);
}

/** Version 2 content: particles, element types, arity, block and target references, anchors. */
function checkDeformables(spec: SceneSpec3D, initial: number): void {
  const particles = spec.particles ?? [], targets = spec.targets ?? [];
  if (particles.length && spec.spawns?.length) throw new Error('scene spec: spawns in a scene with particles are not supported yet');
  if (particles.length && spec.sdf) throw new Error('scene spec: particles in an SDF scene are not supported yet');
  particles.forEach((p, i) => {
    if (!(p.mass >= 0)) throw new Error(`scene spec: particles[${i}].mass must be at least 0`);
    if (!(p.radius >= 0)) throw new Error(`scene spec: particles[${i}].radius must be at least 0`);
  });
  for (const [k, list] of [['materials', spec.materials], ['targets', spec.targets]] as const) {
    (list ?? []).forEach((m, i) => { if (typeof m.name !== 'string') throw new Error(`scene spec: ${k}[${i}].name must be a string`); });
  }
  const block = (r: unknown, path: string): string => {
    const o = r as Record<string, unknown>;
    const index = (key: string, n: number) => Object.keys(o).length === 1 && Number.isInteger(o[key]) && (o[key] as number) >= 0 && (o[key] as number) < n;
    if (o && typeof o === 'object' && (index('body', initial) || index('particle', particles.length))) return `${Object.keys(o)[0]} ${Object.values(o)[0]}`;
    throw new Error(`scene spec: ${path} is not a body or particle index`);
  };
  (spec.elements ?? []).forEach((e, i) => {
    const at = `elements[${i}]`, type: unknown = e.type;
    if (LATER_ELEMENTS.includes(type as string)) throw new Error(`scene spec: ${at}.type ${String(type)} is not supported yet`);
    // Bending and aero elements make the spec version 4, so they are checked in checkWorldFeatures
    if (type === 'bending' || type === 'aero') return;
    if (!twoEnded(e)) throw new Error(`scene spec: ${at}.type ${String(type)} is not an element type`);
    if (!Array.isArray(e.blocks) || e.blocks.length !== 2) throw new Error(`scene spec: ${at} (${type}) needs 2 blocks, the first may be null`);
    const a = e.blocks[0] === null ? null : block(e.blocks[0], `${at}.blocks[0]`), b = block(e.blocks[1], `${at}.blocks[1]`);
    if (a === b) throw new Error(`scene spec: ${at} joins a block to itself`);
    if (e.target !== undefined) {
      if (!(Number.isInteger(e.target) && e.target >= 0 && e.target < targets.length)) throw new Error(`scene spec: ${at}.target is not a target index`);
      if (a !== null) throw new Error(`scene spec: ${at} has a target, so blocks[0] must be null`);
    }
    if (e.anchors !== undefined) {
      if (!Array.isArray(e.anchors) || e.anchors.length !== 2 || !e.anchors.every((v) => Array.isArray(v) && v.length === 3)) throw new Error(`scene spec: ${at}.anchors must be two points, one per endpoint`);
      [a, b].forEach((k, j) => {
        if (k?.startsWith('particle') && e.anchors![j].some((x) => x !== 0)) throw new Error(`scene spec: ${at}.anchors[${j}] must be 0 on a particle (a particle does not rotate)`);
      });
    }
    if (e.stiffness === 'pin') {
      if (e.type !== 'attachment') throw new Error(`scene spec: ${at}.stiffness 'pin' is for attachments`);
      if (a !== null || !b.startsWith('particle') || (e.target === undefined) === (e.skin === undefined)) throw new Error(`scene spec: ${at}.stiffness 'pin' needs blocks [null, a particle] and a target or a skin (not both)`);
    } else if (e.stiffness !== null && !(e.stiffness >= 0)) throw new Error(`scene spec: ${at}.stiffness must be null (hard)${e.type === 'attachment' ? ", 'pin'" : ''} or at least 0`);
    if (e.type === 'attachment' && e.skin !== undefined) checkSkin(e, at, a, b, targets.length);
    if (e.type === 'distance' && e.rest !== undefined && !(e.rest >= 0)) throw new Error(`scene spec: ${at}.rest must be at least 0`);
    if (e.type === 'attachment' && e.target === undefined && !a?.startsWith('particle') && !b.startsWith('particle')) {
      throw new Error(`scene spec: ${at} is an attachment between rigid bodies or to the world; that is a joint constraint`);
    }
  });
}

export const sceneSpecToJSON = (spec: SceneSpec): string => JSON.stringify(validateSceneSpec(spec));
export const sceneSpecFromJSON = (json: string): SceneSpec => validateSceneSpec(JSON.parse(json));
