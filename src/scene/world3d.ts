// The scene spec loaded into a World (D2-7, docs/SCENE_SPEC.md "Version 3"; docs/SKELETON_COUPLING_DESIGN.md §8):
// every entity is made with the World's public calls and nothing else, so a spec document and the same
// World written out call by call are the same World. This file imports no solver code.
//
// Creation order (documented because slot and record order follow it): bodies in spec order, particle
// sets in order, targets in spec order (a group's run at its first target), drives, constraints in order,
// then elements in order. Per element and per constraint, one World call each.
//
// Hulls (STE-3664, 2026-12-04) are `addHull` bodies at the spec's pose, which is the hull's principal
// frame (the spec's vertices are in it, as the reference's): each spec hull is one shape with no centre
// or rotation offset, shared by the bodies that use it.
//
// What it refuses, naming the entry: SDF fields, materials, spawns, sails, hulls with capsules in one
// spec (a World with native hulls does not collide capsule-hull pairs; `addHull` refuses them); a constraint on
// the world (`a: null`) other than a hard ball joint that never breaks (a World joint, `addWorldJoint`), soft or plastic joints
// beyond what `addJoint` takes, springs with no stiffness, ignoreCollision (groups are the World's way),
// and elements the World's `attach` and `addDistanceConstraints` have no form for.
//
// Meshes and heightfields (version 4, STE-3733, 2026-12-04) name their geometry by asset id and content hash;
// the caller hands the geometry over in `assets` (a record, a map or a resolver). Every asset is resolved
// and checked against its hash before the World is made, and one SceneAssetError lists every missing,
// mismatched or malformed one. A mesh or heightfield is then `addStaticMesh` / `addHeightfield` with the spec's
// pose (its own frame's), cook options or grid, and its asset id, so the World describes it again.
//
// Compounds (version 4, STE-3733, 2026-12-04) are `addCompound` with the spec's parts as written (each with its
// density and friction; a hull part's hull is the spec hull with its own centre and rotation), the parts' frame
// pose, and the stated mass and inertia (as for any body). Capsules and hulls, as bodies or parts, are refused
// together.
//
// STE-3733's last slice (version 4 but for world joints, 2026-12-04): sensors are the `sensor` body option; a world
// joint (`a` null, a hard ball joint that never breaks) is `addWorldJoint` with its `worldAnchorPolicy`, placed by the
// World after the other joints of its step; a distance element's strain limit and damping are its options, with the
// element's own rest length; bending elements are `addBending` on their particles' set with their weights when stated
// (else from where the particles are), and aero elements `addAero` with their drag, one call per run of consecutive
// ones on one set with the same parameters (and, for bending, weights stated in all or none): the solver sizes its
// colouring by each call's elements, so one call per element would not step as a cloth's one call does. The wind
// is `World.wind`.

import { World, type Body, type Joint, type Quat, type Vec3, type WorldJoint, type WorldOptions } from '../lib/world.ts';
import type { HullShape } from '../avbd3d/hull.ts';
import type { AeroElements, Attachment, BendingElements, DistanceConstraints, DistanceEnd, ParticleSet, Target, TargetGroup } from '../lib/particles.ts';
import { sceneAssetHash, type SceneAsset } from './asset-hash.ts';
import { gravityVector, sceneSpecFromJSON, twoEnded, validateSceneSpec, type BlockRef, type ElementSpec, type SceneSpec, type SceneSpec3D, type TargetSpec } from './spec.ts';

/** The World options a spec determines: capacities and the collision setting it carries. Add a device or renderer, `dt` and `iterations`. */
export type SceneWorldOptions = Pick<WorldOptions, 'maxBodies' | 'maxParticles' | 'maxTargets' | 'gravity' | 'particleContactDistance'>;

/** What `loadSceneIntoWorld` made, in the spec's orders, and the clock that plays its tracks. */
export interface SceneWorld {
  readonly world: World;
  readonly spec: SceneSpec3D;
  /** `spec.bodies[i]`. */
  readonly bodies: readonly Body[];
  /** The sets (`spec.particleSets`, else runs of particles sharing a radius and friction), in order. */
  readonly particleSets: readonly ParticleSet[];
  /** `spec.targets[i]`; a group's members are its run. */
  readonly targets: readonly Target[];
  /** `spec.targetGroups[i]`. */
  readonly groups: readonly TargetGroup[];
  /** `spec.constraints[i]` (a joint, a hinge or a spring; a WorldJoint for a world joint, `a` null). */
  readonly joints: readonly (Joint | WorldJoint)[];
  /** `spec.elements[i]` that is a distance element (its handle holds that one), else null. */
  readonly distances: readonly (DistanceConstraints | null)[];
  /** `spec.elements[i]` that is an attachment, else null. */
  readonly attachments: readonly (Attachment | null)[];
  /** `spec.elements[i]` that is a bending element (its handle holds that one), else null. */
  readonly bends: readonly (BendingElements | null)[];
  /** `spec.elements[i]` that is an aero element (its handle holds that one), else null. */
  readonly aeros: readonly (AeroElements | null)[];
  /** Where `spec.particles[i]` is: its set and its index in it. */
  particle(i: number): { set: ParticleSet; index: number };
  /** Steps taken through `step`. */
  readonly steps: number;
  /**
   * One fixed step of the spec's clock. With tracks, frame f's poses are written before step
   * f·stepsPerFrame and step k of a frame ends (k + 1)/stepsPerFrame of the way (`targetFraction`); a
   * track that has run out holds still. Without tracks it is `world.step()`.
   */
  step(): void;
  /** Reads the World and returns every body then every particle: position, rotation xyzw, velocity, angular velocity (13 numbers each; a particle's rotation is the identity and its angular velocity 0). */
  snapshot(): Promise<Float64Array>;
}

/** What the capacities, gravity and collision setting of a spec are, with `headroom` more bodies than the spec's. */
export function sceneWorldOptions(spec: SceneSpec3D, headroom = 0): SceneWorldOptions {
  const particles = spec.particles?.length ?? 0, targets = spec.targets?.length ?? 0;
  return {
    maxBodies: Math.max(1, spec.bodies.length + headroom),
    ...(particles ? { maxParticles: particles } : {}),
    ...(targets ? { maxTargets: targets } : {}),
    gravity: gravityVector(spec),
    ...(spec.particleContactDistance !== undefined ? { particleContactDistance: spec.particleContactDistance } : {}),
  };
}

/** The assets a spec's meshes and heightfields name, by id: a record, a map, or a resolver (which may return a promise). */
export type SceneAssets =
  | Readonly<Record<string, SceneAsset>>
  | ReadonlyMap<string, SceneAsset>
  | ((id: string) => SceneAsset | undefined | null | Promise<SceneAsset | undefined | null>);

/** Assets already in hand, as `loadSceneIntoWorld` takes them (synchronously). */
export type ResolvedSceneAssets = Readonly<Record<string, SceneAsset>> | ReadonlyMap<string, SceneAsset>;

/** One asset a spec names that cannot be used: the body (`bodies[3]`), the asset id, and why. */
export interface SceneAssetProblem {
  at: string;
  asset: string;
  why: string;
}

/** What loading a spec throws when its assets do not resolve or match: every problem, before anything is made. */
export class SceneAssetError extends Error {
  readonly problems: readonly SceneAssetProblem[];
  constructor(problems: readonly SceneAssetProblem[]) {
    super(`scene spec assets: ${problems.length} asset${problems.length === 1 ? '' : 's'} cannot be used (nothing was made):\n${problems.map((p) => `  - ${p.at} '${p.asset}': ${p.why}`).join('\n')}`);
    this.name = 'SceneAssetError';
    this.problems = problems;
  }
}

/** What `World.load` and `createSceneWorld` take besides the spec: every World option but those the spec sets (`SceneWorldOptions`), `headroom`, body slots beyond the spec's, and `assets`, the geometry its meshes and heightfields name. */
export type SceneLoadOptions = Omit<WorldOptions, keyof SceneWorldOptions> & { headroom?: number; assets?: SceneAssets };

const lookup = (assets: ResolvedSceneAssets | undefined, id: string): SceneAsset | undefined =>
  !assets ? undefined : assets instanceof Map ? assets.get(id) : Object.hasOwn(assets, id) ? (assets as Record<string, SceneAsset>)[id] : undefined;

/**
 * Every problem with the assets `spec`'s meshes and heightfields name, in body order: an id `assets` does not
 * hold, an asset of the other type, one that is not a valid asset, a heightfield whose rows and columns are not
 * the spec's, and an asset whose `sceneAssetHash` is not the spec's hash. Empty when every one can be loaded.
 */
export function sceneAssetProblems(spec: SceneSpec3D, assets: ResolvedSceneAssets | undefined, missing = 'is not in the assets (World.load\'s `assets` option)'): SceneAssetProblem[] {
  const problems: SceneAssetProblem[] = [];
  const hashes = new Map<SceneAsset, string | Error>();
  spec.bodies.forEach((b, i) => {
    if (b.shape !== 'mesh' && b.shape !== 'heightfield') return;
    const ref = (b.shape === 'mesh' ? b.mesh : b.heightfield)!;
    const problem = (why: string) => problems.push({ at: `bodies[${i}]`, asset: ref.asset, why });
    const asset = lookup(assets, ref.asset);
    if (asset == null) return problem(missing);
    if (typeof asset !== 'object' || asset.type !== b.shape) return problem(`is ${typeof asset === 'object' && typeof asset.type === 'string' ? `a ${asset.type} asset` : 'not an asset'}; the body is a ${b.shape}`);
    if (asset.type === 'heightfield' && (asset.rows !== b.heightfield!.rows || asset.columns !== b.heightfield!.columns)) return problem(`has ${asset.rows} rows and ${asset.columns} columns; the spec's heightfield has ${b.heightfield!.rows} and ${b.heightfield!.columns}`);
    if (!hashes.has(asset)) {
      try {
        hashes.set(asset, sceneAssetHash(asset));
      } catch (error) {
        hashes.set(asset, error as Error);
      }
    }
    const hash = hashes.get(asset)!;
    if (hash instanceof Error) return problem(`is not a valid asset (${hash.message.replace(/^sceneAssetHash: /, '')})`);
    if (hash !== ref.hash) problem(`hashes to ${hash}; the spec names ${ref.hash} (the geometry is not the one the spec was written with)`);
  });
  return problems;
}

/**
 * The assets `spec` names, resolved through `assets` (a resolver is called once per id, all at once) and
 * checked (`sceneAssetProblems`; a resolver that throws or rejects is a problem too): a map by id, or a
 * SceneAssetError listing every problem. A spec with no mesh or heightfield resolves nothing.
 */
export async function resolveSceneAssets(spec: SceneSpec3D, assets: SceneAssets | undefined): Promise<Map<string, SceneAsset>> {
  const ids = [...new Set(spec.bodies.flatMap((b) => (b.shape === 'mesh' ? [b.mesh!.asset] : b.shape === 'heightfield' ? [b.heightfield!.asset] : [])))];
  const resolved = new Map<string, SceneAsset>();
  if (!ids.length) return resolved;
  const failed = new Map<string, string>();
  if (typeof assets === 'function') {
    await Promise.all(ids.map(async (id) => {
      try {
        const asset = await assets(id);
        if (asset != null) resolved.set(id, asset);
      } catch (error) {
        failed.set(id, `could not be resolved (${(error as Error)?.message ?? String(error)})`);
      }
    }));
  } else for (const id of ids) {
    const asset = lookup(assets, id);
    if (asset != null) resolved.set(id, asset);
  }
  const problems = sceneAssetProblems(spec, resolved, typeof assets === 'function' ? 'the assets resolver gave nothing for it' : undefined)
    .map((p) => (failed.has(p.asset) ? { ...p, why: failed.get(p.asset)! } : p));
  if (problems.length) throw new SceneAssetError(problems);
  return resolved;
}

/** Creates the World a spec needs (`options`: a device or renderer, dt, iterations, ...) and loads the spec into it. Its assets are resolved and checked first: a SceneAssetError makes no World. */
export async function createSceneWorld(spec: SceneSpec3D, options: SceneLoadOptions): Promise<SceneWorld> {
  validateSceneSpec(spec);
  const { headroom, assets, ...rest } = options;
  const resolved = await resolveSceneAssets(spec, assets);
  // A spec holds no solver setting, so no clashFallback: a load takes the World's default ('parallel') as World.create
  // does; pass clashFallback: 'serial' in the options for a load that must repeat (lead's ruling, 2026-12-06, STE-3768)
  const world = await World.create({ ...rest, ...sceneWorldOptions(spec, headroom) });
  try {
    return loadSceneIntoWorld(world, spec, resolved);
  } catch (error) {
    world.destroy();
    throw error;
  }
}

const refuse = (what: string, why: string): never => { throw new Error(`loadSceneIntoWorld: ${what} ${why}`); };

/** The World options a spec sets, refused in `World.load`'s options rather than overridden. */
const SPEC_SETS: readonly (keyof SceneWorldOptions)[] = ['maxBodies', 'maxParticles', 'maxTargets', 'gravity', 'particleContactDistance'];

/**
 * `World.load` (STE-3346, 2026-12-04): a spec (an object, or its JSON) into a new World, through the public
 * calls `createSceneWorld` makes. Everything is checked before the World is made, and each refusal says why:
 * a spec this build does not read (`validateSceneSpec`: version, dimension, numbers, indices), a 2D spec, an
 * option the spec sets, a headroom that is not a count, and the first entry a World cannot hold
 * (`worldUnsupported`). A load that fails
 * part way after that destroys its World.
 */
export async function loadWorld(input: SceneSpec3D | string, options: SceneLoadOptions): Promise<SceneWorld> {
  let spec: SceneSpec;
  try {
    spec = typeof input === 'string' ? sceneSpecFromJSON(input) : validateSceneSpec(input);
  } catch (error) {
    throw new Error(`World.load: ${(error as Error).message}`, { cause: error });
  }
  if (spec.dimension !== '3d') throw new Error('World.load: a 2D spec (dimension "2d"); the World is 3D');
  const set = SPEC_SETS.filter((k) => (options as Record<string, unknown>)[k] !== undefined);
  if (set.length) throw new Error(`World.load: ${set.join(', ')} ${set.length > 1 ? 'come' : 'comes'} from the spec, not the options (headroom adds body slots)`);
  if (options.headroom !== undefined && !(Number.isInteger(options.headroom) && options.headroom >= 0)) throw new Error(`World.load: headroom is a count of body slots (an integer, 0 or more), not ${String(options.headroom)}`);
  const unsupported = worldUnsupported(spec);
  if (unsupported) throw new Error(`World.load: ${unsupported.at} ${unsupported.why}`);
  return createSceneWorld(spec, options);
}

/**
 * The first thing in `spec` that a World cannot hold, as the entry and why, or null: checked before the
 * World is touched, so a refused spec leaves nothing behind. (A World without room for the spec still
 * fails part way: see `loadSceneIntoWorld`.)
 */
export function worldUnsupported(spec: SceneSpec3D): { at: string; why: string } | null {
  if (spec.sdf) return { at: 'sdf', why: 'the World loads standard collisions; SDF fields are not supported through the scene spec yet' };
  if (spec.materials?.length) return { at: 'materials', why: 'are not supported through the scene spec yet' };
  if (spec.spawns?.length) return { at: 'spawns', why: 'are not supported by the World loader (bodies are added with the World)' };
  for (const [i, b] of spec.bodies.entries()) {
    if (b.sail) return { at: `bodies[${i}]`, why: 'is a sail; the World loader makes boxes, spheres, capsules, hulls, meshes, heightfields and compounds' };
  }
  // Capsules and hulls, as bodies or compound parts, never meet in a World (addHull and addCompound refuse them together)
  const has = (b: SceneSpec3D['bodies'][number], shape: 'hull' | 'capsule') => b.shape === shape || (b.shape === 'compound' && !!b.compound?.parts.some((p) => p.shape === shape));
  const hullAt = spec.bodies.findIndex((b) => has(b, 'hull'));
  const capsuleAt = spec.bodies.findIndex((b) => has(b, 'capsule'));
  if (hullAt >= 0 && capsuleAt >= 0) {
    const later = hullAt > capsuleAt ? 'hull' : 'capsule', at = Math.max(hullAt, capsuleAt);
    const what = spec.bodies[at].shape === 'compound' ? `compound with ${later} parts` : later;
    return { at: `bodies[${at}]`, why: `is a ${what} in a spec with ${later === 'hull' ? 'capsules' : 'hulls'}; a World with native hulls does not collide capsule-hull pairs` };
  }
  for (const [i, c] of spec.constraints.entries()) {
    const at = `constraints[${i}]`;
    if (c.type === 'ignoreCollision') return { at, why: 'is ignoreCollision; the World uses collision groups' };
    if (c.a === null) {
      // A world joint (addWorldJoint) is a hard ball joint to a point that never breaks
      const world = c.type === 'joint' && c.stiffnessLin === null && c.stiffnessAng === 0 && c.fracture === null && !c.fractureLinear && c.rest === null && c.restStart === null
        && c.yield === null && c.breakBend === null && c.fractureTorque === undefined && c.yieldTorque === undefined && c.swingTwist === undefined;
      if (!world) return { at, why: 'is attached to the world (a: null) and is not a hard ball joint that never breaks; the World holds a body to a point with addWorldJoint, which is only that' };
      continue;
    }
    if (c.type === 'spring' && c.stiffness === null) return { at, why: 'is a hard spring; the World takes a stiffness' };
    if (c.type === 'joint') {
      if (c.stiffnessLin !== null) return { at, why: 'is a soft joint (stiffnessLin); the World takes hard joints' };
      if (c.restStart) return { at, why: 'has restStart (a plastic joint that has already yielded); the World cannot start one' };
      if (c.stiffnessAng !== null && c.stiffnessAng !== 0) return { at, why: `has stiffnessAng ${c.stiffnessAng}; the World takes a ball joint (0) or a fixed one (null)` };
    }
  }
  const isParticle = (r: BlockRef | null) => r !== null && 'particle' in r;
  for (const [i, e] of (spec.elements ?? []).entries()) {
    const at = `elements[${i}]`;
    if (!twoEnded(e)) continue;
    if (e.type === 'distance') {
      if (e.target !== undefined) return { at, why: 'is a distance element on a target; the World has no target end for a distance constraint' };
      if (!isParticle(e.blocks[0]) && !isParticle(e.blocks[1])) return { at, why: 'is a distance element between rigid bodies; the World needs a particle at one end' };
    } else if (isParticle(e.blocks[0]) && isParticle(e.blocks[1])) return { at, why: 'is an attachment between two particles; the World attaches a particle to a target, a body or a point' };
  }
  return null;
}

/**
 * Loads `spec` into `world`, which has the capacities `sceneWorldOptions` names (and no bodies, particles
 * or targets yet: the spec's indices are slots of an empty World). Sets the World's gravity and
 * particleContactDistance from the spec. Its meshes' and heightfields' assets come from `assets`, checked
 * before the World is touched (a SceneAssetError lists every problem). Throws, naming the entry, for what a
 * World cannot hold (see the top of this file); the World is then partly loaded, so destroy it.
 */
export function loadSceneIntoWorld(world: World, spec: SceneSpec3D, assets?: ResolvedSceneAssets): SceneWorld {
  validateSceneSpec(spec);
  const unsupported = worldUnsupported(spec);
  if (unsupported) refuse(unsupported.at, unsupported.why);
  const problems = sceneAssetProblems(spec, assets);
  if (problems.length) throw new SceneAssetError(problems);
  world.gravity = gravityVector(spec);
  if (spec.particleContactDistance !== undefined) world.particleContactDistance = spec.particleContactDistance;
  if (spec.wind) world.wind = { velocity: spec.wind.velocity, gust: spec.wind.gust, pressure: spec.wind.pressure, ...(spec.wind.up ? { up: spec.wind.up } : {}) };

  // Each spec hull once, made on first use, in its own principal frame (the body's pose is that frame)
  const hullShapes: (HullShape | undefined)[] = [];
  const hullShape = (k: number): HullShape => hullShapes[k] ??= (({ vertices, faces, edges, volume, moments, size, radius }) => ({
    vertices: Float32Array.from(vertices),
    faces: faces.map((f) => ({ normal: [...f.normal] as Vec3, d: f.d, verts: [...f.verts] })),
    edges: edges.map((e) => [...e] as [number, number, number, number]),
    volume, moments: [...moments] as Vec3, size: [...size] as Vec3, radius, center: [0, 0, 0], rotation: [0, 0, 0, 1],
  }))(spec.hulls[k]);
  // A compound's hull part: the spec hull with its own centre and rotation (they place its principal frame in the
  // part's points' frame, as convexHull gives them); the body's shape when those are none
  const partHulls: (HullShape | undefined)[] = [];
  const partHull = (k: number): HullShape => partHulls[k] ??= (() => {
    const h = spec.hulls[k];
    if (h.center.every((x) => x === 0) && h.rotation[0] === 0 && h.rotation[1] === 0 && h.rotation[2] === 0 && h.rotation[3] === 1) return hullShape(k);
    return { ...hullShape(k), center: [...h.center] as Vec3, rotation: [...h.rotation] as Quat };
  })();

  const bodies = spec.bodies.map((b, i): Body => {
    const options = {
      position: b.position, rotation: b.rotation, velocity: b.velocity, angularVelocity: b.angularVelocity, friction: b.friction,
      ...(b.mass > 0 ? { massProperties: { mass: b.mass, moments: b.inertia } } : { fixed: true }),
      // Version 4: what a body was made with (allowSleep is a Body property, set below)
      ...(b.group !== undefined ? { group: b.group } : {}), ...(b.collidesWith !== undefined ? { collidesWith: b.collidesWith } : {}),
      ...(b.gravityScale !== undefined ? { gravityScale: b.gravityScale } : {}), ...(b.damping ? { damping: { linear: b.damping.linear, angular: b.damping.angular } } : {}),
      ...(b.sensor ? { sensor: true } : {}),
    };
    const radius = b.size[0] / 2;
    // A mesh or heightfield: fixed and still (the validator holds it so), placed by its own frame's pose
    const placed = { position: b.position, rotation: b.rotation, friction: b.friction, ...(b.group !== undefined ? { group: b.group } : {}), ...(b.collidesWith !== undefined ? { collidesWith: b.collidesWith } : {}) };
    const body = b.shape === 'mesh' ? (({ asset, doubleSided, edgeAngle, weld }) => {
      const a = lookup(assets, asset) as Extract<SceneAsset, { type: 'mesh' }>;
      return world.addStaticMesh({ positions: a.positions, ...(a.indices !== undefined ? { indices: a.indices } : {}) }, {
        ...placed, asset, ...(doubleSided ? { doubleSided } : {}), ...(edgeAngle !== undefined ? { edgeAngle } : {}), ...(weld !== undefined ? { weld } : {}),
      });
    })(b.mesh!)
      : b.shape === 'compound' ? world.addCompound({
        ...options,
        parts: b.compound!.parts.map(({ shape, position, rotation, size, radius, halfLength, hull, density, friction }) => {
          const part = { position, rotation, density, friction };
          return shape === 'box' ? { ...part, shape, size: size! } : shape === 'sphere' ? { ...part, shape, radius: radius! }
            : shape === 'capsule' ? { ...part, shape, radius: radius!, halfLength: halfLength! } : { ...part, shape, hull: partHull(hull!) };
        }),
      })
      : b.shape === 'heightfield' ? (({ asset, rows, columns, size, precision }) => {
        const a = lookup(assets, asset) as Extract<SceneAsset, { type: 'heightfield' }>;
        return world.addHeightfield({ ...placed, asset, heights: a.heights, rows, columns, size, ...(a.holes !== undefined ? { holes: a.holes } : {}), ...(precision ? { precision } : {}) });
      })(b.heightfield!)
      : b.shape === 'capsule' ? world.addCapsule({ ...options, radius, halfLength: b.size[1] / 2 - radius })
      : b.shape === 'sphere' ? world.addSphere({ ...options, radius })
        : b.shape === 'hull' ? world.addHull({ ...options, shape: hullShape(b.hull!) })
          : world.addBox({ ...options, size: b.size });
    if (!body) return refuse(`bodies[${i}]`, 'does not fit: the World has no free body slot (maxBodies)');
    if (b.allowSleep === false) body.allowSleep = false;
    return body;
  });

  // Particle sets: the spec's, else maximal runs of particles that share a radius and friction
  const particles = spec.particles ?? [];
  const runs = spec.particleSets ?? (() => {
    const out: { first: number; count: number }[] = [];
    particles.forEach((p, i) => {
      const last = out[out.length - 1];
      if (last && particles[last.first].radius === p.radius && particles[last.first].friction === p.friction) last.count++;
      else out.push({ first: i, count: 1 });
    });
    return out;
  })();
  const setOf = new Int32Array(particles.length), indexIn = new Int32Array(particles.length);
  const particleSets = runs.map((run: { first: number; count: number; damping?: number }, s): ParticleSet => {
    const own = particles.slice(run.first, run.first + run.count);
    own.forEach((_, k) => { setOf[run.first + k] = s; indexIn[run.first + k] = k; });
    let set: ParticleSet | null;
    try {
      set = world.addParticles({
        positions: own.flatMap((p) => p.position), masses: own.map((p) => p.mass), velocities: own.flatMap((p) => p.velocity),
        radius: own[0].radius, friction: own[0].friction, ...(run.damping !== undefined ? { damping: run.damping } : {}),
      });
    } catch (error) {
      // A damping rate this World cannot take (a custom solve module, or a dt its product with the rate overflows)
      if (run.damping === undefined) throw error;
      return refuse(`particleSets[${s}].damping`, `is refused by this World: ${(error as Error).message}`);
    }
    return set ?? refuse(`particles[${run.first}]`, 'do not fit: the World has no free run of particle slots (maxParticles)');
  });
  const particle = (i: number) => ({ set: particleSets[setOf[i]], index: indexIn[i] });

  // Targets: a group's run through addTargets (at its first target), the rest one by one, in spec order
  const specTargets = spec.targets ?? [];
  const targets: Target[] = new Array(specTargets.length);
  const groupAt = new Map((spec.targetGroups ?? []).map((g, i) => [g.first, i]));
  const groups: TargetGroup[] = [];
  const pose = (t: TargetSpec) => [...t.position, ...t.rotation];
  for (let i = 0; i < specTargets.length; i++) {
    if (targets[i]) continue;
    const g = groupAt.get(i);
    if (g === undefined) {
      const t = world.addTarget({ position: specTargets[i].position, rotation: specTargets[i].rotation });
      targets[i] = t ?? refuse(`targets[${i}]`, 'does not fit: the World has no free target record (maxTargets)');
      continue;
    }
    const { first, count } = spec.targetGroups![g];
    const group = world.addTargets(count, specTargets.slice(first, first + count).flatMap(pose));
    if (!group) refuse(`targetGroups[${g}]`, 'does not fit: the World has no free run of target records (maxTargets)');
    groups[g] = group!;
    for (let k = 0; k < count; k++) targets[first + k] = group!.target(k);
  }

  for (const d of spec.drives ?? []) targets[d.target].drive(bodies[d.body], d.offset ? { position: d.offset.position, rotation: d.offset.rotation } : undefined);

  const joints = spec.constraints.map((c): Joint | WorldJoint => {
    if (c.type === 'ignoreCollision') throw new Error('unreachable: refused by worldUnsupported');
    // A world joint (worldUnsupported let only a hard, unbreaking ball joint through)
    if (c.a === null) return world.addWorldJoint(bodies[c.b], { anchorWorld: c.anchorA, anchorBody: c.anchorB, ...(c.type === 'joint' && c.worldAnchorPolicy ? { policy: c.worldAnchorPolicy } : {}) });
    const a = bodies[c.a!], b = bodies[c.b];
    if (c.type === 'spring') return world.addSpring(a, b, { anchorA: c.anchorA, anchorB: c.anchorB, stiffness: c.stiffness!, rest: c.rest });
    const common = {
      anchorA: c.anchorA, anchorB: c.anchorB, ...(c.fracture !== null ? { breakForce: c.fracture } : {}), ...(c.fractureLinear ? { breakOnPull: true } : {}),
      ...(c.fractureTorque !== undefined ? { breakTorque: c.fractureTorque } : {}),
    };
    if (c.type === 'hinge') {
      const m = c.motor;
      return world.addJoint(a, b, {
        ...common, type: 'hinge', axisA: c.axisA, rest: c.rest,
        ...(c.limits ? { limits: [c.limits[0] ?? -Infinity, c.limits[1] ?? Infinity] as [number, number] } : {}),
        ...(m?.type === 'velocity' ? { motor: { type: 'velocity' as const, speed: m.speed, maxTorque: m.maxTorque } } : {}),
        ...(m?.type === 'position' ? {
          motor: {
            type: 'position' as const, targetAngle: m.targetAngle, maxTorque: m.maxTorque,
            ...(m.stiffness !== undefined ? { stiffness: m.stiffness } : {}), ...(m.damping !== undefined ? { damping: m.damping } : {}),
          },
        } : {}),
      });
    }
    if (c.stiffnessAng === 0 && c.swingTwist) {
      const st = c.swingTwist;
      return world.addJoint(a, b, {
        ...common, type: 'ball', rest: c.rest!,
        swingTwist: {
          axisA: st.axisA, ...(st.swingAxisA ? { swingAxisA: st.swingAxisA } : {}), ...(st.swing ? { swing: [st.swing[0], st.swing[1]] as [number, number] } : {}),
          ...(st.twist ? { twist: [st.twist[0] ?? -Infinity, st.twist[1] ?? Infinity] as [number, number] } : {}),
        },
      });
    }
    if (c.stiffnessAng === 0) return world.addJoint(a, b, { ...common, type: 'ball' });
    return world.addJoint(a, b, {
      ...common, type: 'fixed', ...(c.rest ? { rest: c.rest } : {}),
      ...(c.yield !== null ? { yieldForce: c.yield } : {}), ...(c.yieldTorque !== undefined ? { yieldTorque: c.yieldTorque } : {}),
      ...(c.breakBend !== null ? { breakBend: c.breakBend } : {}),
    });
  });

  const distances: (DistanceConstraints | null)[] = [], attachments: (Attachment | null)[] = [];
  const bends: (BendingElements | null)[] = [], aeros: (AeroElements | null)[] = [];
  const stiffnessOf = (e: Exclude<ElementSpec, { type: 'aero' }>): number | 'hard' | 'pin' => (e.stiffness === null ? 'hard' : e.stiffness);
  /** The particle set all of `list` are in, and their indices in it, else a refusal naming the element. */
  const inOneSet = (list: number[], i: number): { set: ParticleSet; indices: number[] } => {
    const set = particle(list[0]).set;
    if (list.some((p) => particle(p).set !== set)) refuse(`elements[${i}]`, `has particles in more than one particle set; the World's ${spec.elements![i].type} elements are on one set`);
    return { set, indices: list.map((p) => particle(p).index) };
  };
  // Bending and aero elements: one call per run of them that one call can make (the solver sizes its colouring by
  // each call's elements, so a cloth's elements loaded one by one would colour differently from the cloth's one call)
  const elements = spec.elements ?? [];
  const runKey = (e: ElementSpec): string | null => e.type === 'bending' ? `bending ${e.stiffness} ${e.damping ?? 0} ${e.weights ? 'weights' : 'positions'}` : e.type === 'aero' ? `aero ${e.drag ?? 1}` : null;
  for (let i = 0; i < elements.length;) {
    const e = elements[i];
    if (e.type !== 'bending' && e.type !== 'aero') {
      i++;
      continue;
    }
    const { set } = inOneSet(e.particles, i);
    const key = runKey(e);
    let end = i + 1;
    while (end < elements.length && runKey(elements[end]) === key && inOneSet((elements[end] as { particles: number[] }).particles, end).set === set) end++;
    const run = elements.slice(i, end), indices = run.flatMap((r) => inOneSet((r as { particles: number[] }).particles, i).indices);
    if (e.type === 'bending') {
      const weights = e.weights ? { K: run.flatMap((r) => (r as typeof e).weights!.K), c: run.map((r) => (r as typeof e).weights!.c) } : undefined;
      const handle = world.addBending(set, indices, { stiffness: e.stiffness, ...(e.damping !== undefined ? { damping: e.damping } : {}), ...(weights ? { weights } : {}) });
      for (let k = i; k < end; k++) bends[k] = handle;
    } else {
      const handle = world.addAero(set, indices, e.drag !== undefined ? { drag: e.drag } : {});
      for (let k = i; k < end; k++) aeros[k] = handle;
    }
    i = end;
  }
  elements.forEach((e, i) => {
    bends[i] ??= null;
    aeros[i] ??= null;
    if (e.type === 'bending' || e.type === 'aero') {
      distances.push(null);
      attachments.push(null);
      return;
    }
    const [rA, rB] = e.blocks;
    const zero: Vec3 = [0, 0, 0];
    const anchors = e.anchors ?? [zero, zero];
    if (e.type === 'distance') {
      const end = (r: BlockRef | null, anchor: Vec3): DistanceEnd => {
        if (r === null) return { point: anchor };
        if ('body' in r) return { body: bodies[r.body], anchor };
        return particle(r.particle);
      };
      distances.push(world.addDistanceConstraints([[end(rA, anchors[0]), end(rB, anchors[1])]], {
        stiffness: stiffnessOf(e) as number | 'hard', ...(e.rest !== undefined ? { rest: e.rest } : {}),
        ...(e.strainLimit !== undefined ? { strainLimit: e.strainLimit } : {}), ...(e.damping !== undefined ? { damping: e.damping } : {}),
      }));
      attachments.push(null);
      return;
    }
    // An attachment holds one particle: the one end that is a particle (the second end for a skin, a target or the world)
    const pB = 'particle' in rB;
    const held = pB ? rB : rA;
    const { set, index } = particle((held as { particle: number }).particle);
    const other = pB ? rA : rB, local = anchors[pB ? 0 : 1];
    let handle: Attachment;
    if (e.skin) {
      handle = world.attach(set, index, { targets: e.skin.targets.map((t) => targets[t]), weights: e.skin.weights }, { stiffness: stiffnessOf(e), local: e.skin.anchors.flat() });
    } else if (other === null) {
      handle = e.target !== undefined ? world.attach(set, index, targets[e.target], { stiffness: stiffnessOf(e), local }) : world.attach(set, index, local, { stiffness: stiffnessOf(e) });
    } else {
      handle = world.attach(set, index, bodies[(other as { body: number }).body], { stiffness: stiffnessOf(e), local });
    }
    distances.push(null);
    attachments.push(handle);
  });

  // Self-collision per set and its pairs kept apart while a distance element holds (version 4, STE-3737), after the
  // elements: each element is its own one-record DistanceConstraints, so record 0 of it
  (spec.particleSets ?? []).forEach((s, i) => {
    if (s.selfCollision) {
      try {
        world.setSelfCollision(particleSets[i], true);
      } catch (error) {
        refuse(`particleSets[${i}].selfCollision`, `is refused by this World: ${(error as Error).message}`);
      }
    }
    if (!s.excludeWhileHeld) return;
    const byElement = new Map<number, number[]>();
    for (const [e, a, b] of s.excludeWhileHeld) {
      let list = byElement.get(e);
      if (!list) byElement.set(e, (list = []));
      list.push(0, a - s.first, b - s.first);
    }
    for (const [e, list] of byElement) world.excludeWhileHeld(particleSets[i], distances[e]!, Uint32Array.from(list));
  });

  // The clock: one frame clock for every track (the validator requires it)
  const tracked = specTargets.map((t, i) => (t.track ? i : -1)).filter((i) => i >= 0);
  const clock = tracked.length ? specTargets[tracked[0]].track!.stepsPerFrame : 0;
  const groupOf = new Map<number, number>();
  (spec.targetGroups ?? []).forEach((g, gi) => { for (let k = 0; k < g.count; k++) groupOf.set(g.first + k, gi); });
  const scratch = (spec.targetGroups ?? []).map((g) => new Float64Array(7 * g.count));
  /** Frame f's poses, written before its first step. */
  const writeFrame = (f: number): void => {
    for (const i of tracked) {
      const track = specTargets[i].track!;
      if (f >= track.poses.length / 7) continue;
      const teleport = track.teleport?.includes(f) ?? false;
      const g = groupOf.get(i);
      if (g === undefined) {
        const p = track.poses.slice(7 * f, 7 * f + 7);
        targets[i].set({ position: [p[0], p[1], p[2]], rotation: [p[3], p[4], p[5], p[6]] as Quat }, { teleport });
      } else {
        const first = spec.targetGroups![g].first;
        scratch[g].set(track.poses.slice(7 * f, 7 * f + 7), 7 * (i - first));
        // The group's last member to be copied writes the whole run (members have equal frames and teleports)
        if (i === first + spec.targetGroups![g].count - 1) groups[g].setPoses(scratch[g], { teleport });
      }
    }
  };

  let steps = 0;
  return {
    world, spec, bodies, particleSets, targets, groups, joints, distances, attachments, bends, aeros, particle,
    get steps() { return steps; },
    step() {
      if (!clock) world.step();
      else {
        const k = steps % clock;
        if (k === 0) writeFrame((steps - k) / clock);
        world.step({ targetFraction: (k + 1) / clock });
      }
      steps++;
    },
    async snapshot() {
      await world.read();
      const out = new Float64Array((bodies.length + particles.length) * 13);
      bodies.forEach((b, i) => out.set([...b.position, ...b.rotation, ...b.velocity, ...b.angularVelocity], 13 * i));
      const positions = particleSets.map((s) => s.positions), velocities = particleSets.map((s) => s.velocities);
      for (let i = 0; i < particles.length; i++) {
        const o = 13 * (bodies.length + i), s = setOf[i], k = 3 * indexIn[i];
        out.set([positions[s][k], positions[s][k + 1], positions[s][k + 2], 0, 0, 0, 1, velocities[s][k], velocities[s][k + 1], velocities[s][k + 2], 0, 0, 0], o);
      }
      return out;
    },
  };
}
