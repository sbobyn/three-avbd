// cookCollider (docs/MESH_INGEST_DESIGN.md §3, slices MI-1 and MI-2; STE-3770): from a triangle mesh to a box, a
// sphere, a capsule or a convex hull the World already collides, with the mesh's own mass properties and a report of
// what the collider lost. A pure CPU function over plain arrays: no World, no GPU, and nothing of three.js is
// imported here (a BufferGeometry is read by its shape).
//
// Frames. The collider is described in the mesh's own frame: `frame` is where the body sits in it (the collider's
// centre, turned to the collider's axes). A body always sits at its collider's centre: the library cannot yet give a
// body the mesh's centre of mass (design §6, decision 7; slice MI-6). So with `mass: 'mesh'` a body gets the mesh's
// mass and its moments about the mesh's own centre of mass, read along the body's axes, and the report says how far
// the two centres are apart and how much of the tensor that reading drops.

import { capsuleMassProperties } from '../avbd3d/ref/capsule.ts';
import { MAX_HULL_VERTICES, simplifiedHull, type HullShape } from '../avbd3d/hull.ts';
import type { CompoundPart } from '../lib/compound.ts';
import { principalInertia } from '../lib/inertia.ts';
import type { BodyTemplate } from '../lib/pool.ts';
import type { Body, BodyOptions, BoxOptions, CapsuleOptions, HullOptions, SphereOptions } from '../lib/world.ts';
import { sceneAssetHash } from '../scene/asset-hash.ts';
import { axesOf, fitBox, fitCapsule, fitSphere, qmul, qnorm, qrot } from './fit.ts';
import { sourceArrays, weldedMassProperties, weldMesh, type CookSource, type Quat, type SolidMass, type Vec3 } from './mesh.ts';
import { surfaceReport, type ColliderShape, type Frame, type SurfaceReport } from './report.ts';

export type CookLevel = 'box' | 'sphere' | 'capsule' | 'hull';
export const COOK_LEVELS: readonly CookLevel[] = ['box', 'sphere', 'capsule', 'hull'];
/** How a box or a capsule is turned: along the mesh's principal axes, along the mesh frame's own axes, or whichever of the two gives the smaller collider. */
export type CookFit = 'best' | 'principal' | 'axes';

export interface CookOptions {
  /** The collider, cheapest first: a fitted box, the smallest enclosing sphere, a fitted capsule, or a convex hull. */
  level: CookLevel;
  /** 'hull': the most vertices it keeps, 4 to 32 (the library's limit, the default). */
  maxVertices?: number;
  /** 'box' and 'capsule': how it is turned. Default 'principal'. */
  fit?: CookFit;
  /** Whose mass properties a body gets: the mesh's own when it is closed ('mesh', the default), or the collider's. An open mesh always gets the collider's. */
  mass?: 'mesh' | 'collider';
  /** Vertices closer than this are one. Default 1e-6 of the bounding-box diagonal. */
  weldTolerance?: number;
  /** Surface samples drawn on the mesh and on the collider for the report (16 to 65,536, default 1,024). */
  samples?: number;
  /** The seed of the samples (a whole number, default 1): the same mesh and options give the same report. */
  seed?: number;
}

export type ResolvedCookOptions = Required<Omit<CookOptions, 'weldTolerance'>> & { weldTolerance: number };

/** Volume and principal moments at unit density (multiply by a density for a mass in kg and moments in kg m²). */
export interface UnitMass { volume: number; moments: Vec3 }

export interface ColliderReport {
  level: CookLevel;
  /** How a box or capsule was turned (the one chosen, for 'best'); null for a sphere or a hull. */
  fit: 'principal' | 'axes' | null;
  /** Shapes in the collider (1 for these levels), and each hull's vertex count. */
  parts: number;
  hullVertices: number[];
  /** A hull that was simplified: the full hull's vertices, those kept, and the share of the full hull's volume kept. Null: nothing was dropped. */
  simplified: { from: number; to: number; volumeKept: number } | null;
  /** Vertices and triangles: as given, and after welding and dropping degenerate triangles. */
  vertices: { source: number; welded: number };
  triangles: { source: number; welded: number };
  /** The collider's volume against the mesh's (null for an open mesh). */
  volume: { mesh: number | null; collider: number; ratio: number | null };
  surface: SurfaceReport;
  mass: {
    /** Whose mass and moments a body gets, and why. */
    source: 'mesh' | 'collider';
    reason: string;
    /** Always 'collider': a body sits at its collider's centre (design §6; slice MI-6 closes this). */
    centerOfMass: 'collider';
    /** How far the collider's centre is from the mesh's centre of mass (null for an open mesh). */
    centerOfMassShift: number | null;
    /** The mesh's own volume and principal moments, and the collider's, at unit density. */
    mesh: UnitMass | null;
    collider: UnitMass;
    /** Mass of the collider over the mesh's at one density (the volume ratio). */
    massRatio: number | null;
    /** The greatest relative error of the collider's principal moments against the mesh's, at equal mass. */
    momentError: number | null;
    /** With the mesh's mass: the largest product of inertia left out by reading its tensor along the body's axes, over its largest moment (0 when the axes are the mesh's principal axes). */
    productsDropped: number;
  };
  mesh: { closed: boolean; openEdges: number; nonManifoldEdges: number; inconsistentEdges: number; degenerateTriangles: number; flipped: boolean };
  notes: string[];
  /** Wall-clock milliseconds: the cook itself (weld, mass, fit) and the report's sampling. Not content: two cooks of one input differ only here. */
  timeMs: { cook: number; report: number };
}

export interface CookedCollider {
  level: CookLevel;
  /** The collider: a box's full widths, a sphere's radius, a capsule's radius and half length (along its own y), or a hull. */
  shape: ColliderShape;
  /** Where the body sits in the mesh's frame: the collider's centre, turned to its axes. */
  frame: Frame;
  /** The collider as parts in the mesh's frame: exactly what World.addCompound takes (one part for these levels). */
  parts: CompoundPart[];
  /** The hull shapes the parts share: give the same object to every body and they share one GPU record. */
  hulls: HullShape[];
  /** The mesh's own volume, centre of mass and inertia tensor (unit density, mesh frame); null when it is open. */
  mass: SolidMass | null;
  /** What a body takes in place of its collider's mass: volume and the moments along the body's axes at unit density. Null: the collider's own (`mass: 'collider'`, or an open mesh). */
  massProperties: UnitMass | null;
  report: ColliderReport;
  /** The mesh it was cooked from: sceneAssetHash of { type: 'mesh', positions, indices } as given, and its counts. */
  source: { hash: string; vertices: number; triangles: number };
  options: ResolvedCookOptions;
}

const IDENTITY: Quat = [0, 0, 0, 1];

function resolve(options: CookOptions): Omit<ResolvedCookOptions, 'weldTolerance'> & { weldTolerance?: number } {
  if (!options || typeof options !== 'object') throw new TypeError("cookCollider: pass options with a level ('box', 'sphere', 'capsule' or 'hull')");
  if (!COOK_LEVELS.includes(options.level)) throw new TypeError(`cookCollider: level must be 'box', 'sphere', 'capsule' or 'hull', not ${String(options.level)}`);
  const maxVertices = options.maxVertices ?? MAX_HULL_VERTICES;
  if (!Number.isInteger(maxVertices) || maxVertices < 4 || maxVertices > MAX_HULL_VERTICES) throw new RangeError(`cookCollider: maxVertices must be a whole number from 4 to ${MAX_HULL_VERTICES}`);
  const fit = options.fit ?? 'principal';
  if (fit !== 'best' && fit !== 'principal' && fit !== 'axes') throw new TypeError("cookCollider: fit must be 'best', 'principal' or 'axes'");
  const mass = options.mass ?? 'mesh';
  if (mass !== 'mesh' && mass !== 'collider') throw new TypeError("cookCollider: mass must be 'mesh' or 'collider'");
  const samples = options.samples ?? 1024;
  if (!Number.isInteger(samples) || samples < 16 || samples > 65536) throw new RangeError('cookCollider: samples must be a whole number from 16 to 65536');
  const seed = options.seed ?? 1;
  if (!Number.isInteger(seed) || seed < 0 || seed > 0xffffffff) throw new RangeError('cookCollider: seed must be a whole number from 0 to 4294967295');
  if (options.weldTolerance !== undefined && !(options.weldTolerance >= 0 && Number.isFinite(options.weldTolerance))) throw new RangeError('cookCollider: weldTolerance must be finite and at least 0');
  return { level: options.level, maxVertices, fit, mass, samples, seed, weldTolerance: options.weldTolerance };
}

/** The collider's own volume and principal moments along its axes, at unit density. */
export function colliderMass(shape: ColliderShape): UnitMass {
  switch (shape.shape) {
    case 'box': {
      const [x, y, z] = shape.size;
      const v = x * y * z;
      return { volume: v, moments: [(v * (y * y + z * z)) / 12, (v * (x * x + z * z)) / 12, (v * (x * x + y * y)) / 12] };
    }
    case 'sphere': {
      const v = (4 / 3) * Math.PI * shape.radius ** 3;
      const i = 0.4 * v * shape.radius ** 2;
      return { volume: v, moments: [i, i, i] };
    }
    case 'capsule': {
      const { mass, moments } = capsuleMassProperties(shape.radius, shape.halfLength, 1);
      return { volume: mass, moments };
    }
    case 'hull': return { volume: shape.hull.volume, moments: [...shape.hull.moments] };
  }
}

/** The size the solver records for a body of this shape (full widths along its axes): what BodyMesh scales a unit geometry by. */
export function bodySize(shape: ColliderShape): Vec3 {
  switch (shape.shape) {
    case 'box': return [...shape.size];
    case 'sphere': return [2 * shape.radius, 2 * shape.radius, 2 * shape.radius];
    case 'capsule': return [2 * shape.radius, 2 * (shape.halfLength + shape.radius), 2 * shape.radius];
    case 'hull': return [...shape.hull.size];
  }
}

/** A row-major tensor read along the axes of `rotation`: its diagonal there, and the largest off-diagonal over the largest diagonal. */
function alongAxes(tensor: number[], rotation: Quat): { moments: Vec3; dropped: number } {
  const axes = axesOf(rotation);
  const apply = (v: Vec3): Vec3 => [tensor[0] * v[0] + tensor[1] * v[1] + tensor[2] * v[2], tensor[3] * v[0] + tensor[4] * v[1] + tensor[5] * v[2], tensor[6] * v[0] + tensor[7] * v[1] + tensor[8] * v[2]];
  const dot = (a: Vec3, b: Vec3) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
  const t = axes.map(apply);
  const moments: Vec3 = [dot(axes[0], t[0]), dot(axes[1], t[1]), dot(axes[2], t[2])];
  const off = Math.max(Math.abs(dot(axes[0], t[1])), Math.abs(dot(axes[0], t[2])), Math.abs(dot(axes[1], t[2])));
  return { moments, dropped: off / Math.max(...moments) };
}

/**
 * Cook a collider from a triangle mesh: `{ positions, indices? }` or a three.js BufferGeometry (its position
 * attribute and index; apply any scale to the positions first, the solver has no scaled shapes).
 *
 * - `'box'`: the box of the vertices along the mesh's principal axes (`fit`: or the frame's own, or the smaller of the two).
 * - `'sphere'`: the smallest sphere holding every vertex.
 * - `'capsule'`: along the principal axis of greatest extent (`fit` as for a box); the radius reaches the farthest
 *   vertex off its line, the segment is the shortest that then holds every vertex.
 * - `'hull'`: `convexHull` of the vertices. A hull of more than `maxVertices` is the hull of that many of its own
 *   vertices, chosen by farthest-point sampling, so it lies inside the full hull; the report says what that lost.
 *
 * Every level holds every vertex except a simplified hull. The result is plain data: `colliderBody` and
 * `addCollider` turn it into the options of World.addBox, addSphere, addCapsule and addHull; `parts` is what
 * World.addCompound takes; `colliderSidecar` writes it as the scene spec's records.
 */
export function cookCollider(source: CookSource, options: CookOptions): CookedCollider {
  const started = performance.now();
  const o = resolve(options);
  const arrays = sourceArrays(source);
  const hash = sceneAssetHash({ type: 'mesh', positions: arrays.positions, indices: arrays.indices ?? undefined });
  const mesh = weldMesh(arrays.positions, arrays.indices, o.weldTolerance);
  if (mesh.indices.length === 0) throw new RangeError('cookCollider: every triangle of the mesh is degenerate');
  if (!(mesh.diagonal > 0)) throw new RangeError('cookCollider: the mesh is a single point');
  const topology = weldedMassProperties(mesh);
  const own = topology.mass;
  const notes: string[] = [];
  if (topology.flipped) notes.push('the mesh was wound inward: counted flipped');
  if (mesh.degenerateTriangles) notes.push(`${mesh.degenerateTriangles} degenerate triangle${mesh.degenerateTriangles === 1 ? '' : 's'} dropped`);

  // The mesh's principal axes: its own tensor's when it is closed, else its hull's
  const fullHull = () => simplifiedHull(mesh.positions, o.level === 'hull' ? o.maxVertices : MAX_HULL_VERTICES);
  let hulled: ReturnType<typeof simplifiedHull> | undefined;
  let principal: Quat = IDENTITY;
  if (own) {
    // A tensor already diagonal along the mesh's own axes (a lathed or boxy model, or equal moments, where any axes
    // are principal): those axes, not whichever the eigen-solver's rounding picks
    const i = own.inertia;
    const products = Math.max(Math.abs(i[1]), Math.abs(i[2]), Math.abs(i[5])) / Math.max(i[0], i[4], i[8]);
    if (products > 1e-9) principal = principalInertia(own.inertia).rotation;
  }
  else if (o.level !== 'hull' && (o.level !== 'sphere') && o.fit !== 'axes') {
    hulled = fullHull();
    if (hulled) principal = hulled.hull.rotation;
    else notes.push('the mesh is flat and open: no principal axes, fitted along its own axes');
  }

  let shape: ColliderShape;
  let frame: Frame;
  let fit: 'principal' | 'axes' | null = null;
  let simplified: ColliderReport['simplified'] = null;
  const hulls: HullShape[] = [];
  if (o.level === 'box') {
    const candidates = (o.fit === 'best' ? ['principal', 'axes'] as const : [o.fit] as const).map((kind) => ({ kind, box: fitBox(mesh.positions, kind === 'principal' ? principal : IDENTITY) }));
    // The smaller box; the mesh frame's own axes on a tie (a cube's principal axes are any axes)
    const volume = (c: (typeof candidates)[number]) => c.box.size[0] * c.box.size[1] * c.box.size[2];
    const best = candidates.reduce((a, b) => (volume(b) < volume(a) * (1 - 1e-9) || (b.kind === 'axes' && volume(b) <= volume(a) * (1 + 1e-9)) ? b : a));
    fit = best.kind;
    // A flat mesh: a box needs some thickness
    const floor = 1e-3 * mesh.diagonal;
    const size = best.box.size.map((s) => Math.max(s, floor)) as Vec3;
    if (size.some((s, k) => s !== best.box.size[k])) notes.push(`the mesh is flat: the box is given a thickness of ${floor.toPrecision(3)} (a thousandth of the diagonal)`);
    shape = { shape: 'box', size };
    frame = { position: best.box.center, rotation: qnorm(best.box.rotation) };
  } else if (o.level === 'sphere') {
    const sphere = fitSphere(mesh.positions, o.seed);
    shape = { shape: 'sphere', radius: sphere.radius };
    // A sphere collides the same however it is turned: its body takes the mesh's principal axes, so the moments are principal
    frame = { position: sphere.center, rotation: own && o.mass === 'mesh' ? qnorm(principal) : IDENTITY };
  } else if (o.level === 'capsule') {
    const candidates = (o.fit === 'best' ? ['principal', 'axes'] as const : [o.fit] as const).map((kind) => {
      const rotation = kind === 'principal' ? principal : IDENTITY;
      // Along the axis the vertices reach farthest along
      const extent = fitBox(mesh.positions, rotation).size;
      const axis = (extent[0] >= extent[1] && extent[0] >= extent[2] ? 0 : extent[1] >= extent[2] ? 1 : 2) as 0 | 1 | 2;
      return { kind, capsule: fitCapsule(mesh.positions, rotation, axis, o.seed) };
    });
    const volume = (c: (typeof candidates)[number]) => capsuleMassProperties(c.capsule.radius, c.capsule.halfLength, 1).mass;
    const best = candidates.reduce((a, b) => (volume(b) < volume(a) * (1 - 1e-9) || (b.kind === 'axes' && volume(b) <= volume(a) * (1 + 1e-9)) ? b : a));
    fit = best.kind;
    shape = { shape: 'capsule', radius: best.capsule.radius, halfLength: best.capsule.halfLength };
    frame = { position: best.capsule.center, rotation: best.capsule.rotation };
  } else {
    hulled ??= fullHull();
    if (!hulled) throw new RangeError('cookCollider: the mesh spans no volume, so it has no convex hull (cook a box instead)');
    const hull = hulled.hull;
    hulls.push(hull);
    shape = { shape: 'hull', hull };
    frame = { position: [...hull.center], rotation: [...hull.rotation] };
    const kept = hull.vertices.length / 3;
    if (kept < hulled.full.vertices) {
      simplified = { from: hulled.full.vertices, to: kept, volumeKept: hull.volume / hulled.full.volume };
      notes.push(`hull simplified from ${hulled.full.vertices} to ${kept} vertices by farthest-point sampling: it keeps ${(100 * simplified.volumeKept).toFixed(1)}% of the full hull's volume and lies inside it`);
    }
  }

  const collider = colliderMass(shape);
  let massProperties: UnitMass | null = null;
  let productsDropped = 0;
  let reason: string;
  if (!own) reason = `the mesh is not closed (${topology.openEdges} open, ${topology.nonManifoldEdges} non-manifold and ${topology.inconsistentEdges} inconsistently wound edges): its volume is undefined`;
  else if (o.mass === 'collider') reason = "asked for (mass: 'collider')";
  else {
    const read = alongAxes(own.inertia, frame.rotation);
    massProperties = { volume: own.volume, moments: read.moments };
    productsDropped = read.dropped < 1e-12 ? 0 : read.dropped;
    reason = 'the mesh is closed: its volume, and its inertia about its own centre of mass read along the body\'s axes';
    if (productsDropped > 1e-3) notes.push(`the body's axes are not the mesh's principal axes: products of inertia up to ${(100 * productsDropped).toFixed(1)}% of the largest moment are left out`);
  }
  const shift = own ? Math.hypot(frame.position[0] - own.centerOfMass[0], frame.position[1] - own.centerOfMass[1], frame.position[2] - own.centerOfMass[2]) : null;
  if (own) notes.push(`the body sits at the collider's centre, ${(100 * shift! / mesh.diagonal).toFixed(2)}% of the diagonal from the mesh's centre of mass (a body cannot take a centre of mass yet)`);
  let meshUnit: UnitMass | null = null;
  let momentError: number | null = null;
  if (own) {
    meshUnit = { volume: own.volume, moments: principalInertia(own.inertia).moments };
    const a = [...meshUnit.moments].sort((x, y) => x - y), b = [...collider.moments].sort((x, y) => x - y);
    momentError = Math.max(...a.map((m, i) => Math.abs((b[i] / collider.volume) / (m / own.volume) - 1)));
  }
  const cooked = performance.now();

  const surface = surfaceReport(mesh, own !== null, shape, frame, o.samples, o.seed);
  const part: CompoundPart = shape.shape === 'hull' ? { shape: 'hull', hull: shape.hull }
    : shape.shape === 'box' ? { shape: 'box', size: [...shape.size], position: [...frame.position], rotation: [...frame.rotation] }
    : shape.shape === 'sphere' ? { shape: 'sphere', radius: shape.radius, position: [...frame.position], rotation: [...frame.rotation] }
    : { shape: 'capsule', radius: shape.radius, halfLength: shape.halfLength, position: [...frame.position], rotation: [...frame.rotation] };
  const report: ColliderReport = {
    level: o.level, fit, parts: 1, hullVertices: hulls.map((h) => h.vertices.length / 3), simplified,
    vertices: { source: mesh.sourceVertices, welded: mesh.positions.length / 3 },
    triangles: { source: mesh.sourceTriangles, welded: mesh.indices.length / 3 },
    volume: { mesh: own?.volume ?? null, collider: collider.volume, ratio: own ? collider.volume / own.volume : null },
    surface,
    mass: {
      source: massProperties ? 'mesh' : 'collider', reason, centerOfMass: 'collider', centerOfMassShift: shift,
      mesh: meshUnit, collider, massRatio: own ? collider.volume / own.volume : null, momentError, productsDropped,
    },
    mesh: { closed: topology.closed, openEdges: topology.openEdges, nonManifoldEdges: topology.nonManifoldEdges, inconsistentEdges: topology.inconsistentEdges, degenerateTriangles: mesh.degenerateTriangles, flipped: topology.flipped },
    notes,
    timeMs: { cook: cooked - started, report: performance.now() - cooked },
  };
  return {
    level: o.level, shape, frame, parts: [part], hulls, mass: own, massProperties, report,
    source: { hash, vertices: mesh.sourceVertices, triangles: mesh.sourceTriangles },
    options: { ...o, weldTolerance: mesh.tolerance },
  };
}

/** Where a body sits when the mesh's frame is placed at `pose`: the collider's centre and axes, as Body.position and Body.rotation read (and as a BodyPool spawn state wants). */
export function bodyPose(cooked: Pick<CookedCollider, 'frame'>, pose: { position?: ArrayLike<number>; rotation?: ArrayLike<number> } = {}): { position: Vec3; rotation: Quat } {
  const q = qnorm(pose.rotation ?? IDENTITY);
  const p = pose.position ?? [0, 0, 0];
  const c = qrot(q, cooked.frame.position);
  return { position: [p[0] + c[0], p[1] + c[1], p[2] + c[2]], rotation: qnorm(qmul(q, cooked.frame.rotation)) };
}

/** A body's options minus its mass override: `position` and `rotation` place the MESH's frame (as you would place the render mesh). */
export type ColliderBodyOptions = Omit<BodyOptions, 'massProperties'>;
export type ColliderBody =
  | { shape: 'box'; options: BoxOptions }
  | { shape: 'sphere'; options: SphereOptions }
  | { shape: 'capsule'; options: CapsuleOptions }
  | { shape: 'hull'; options: HullOptions };

/** Mass in kg and moments in kg m² at `density`, or undefined to leave the collider's own. */
function massOverride(cooked: Pick<CookedCollider, 'massProperties'>, density: number): BodyOptions['massProperties'] {
  const m = cooked.massProperties;
  return m ? { mass: density * m.volume, moments: [density * m.moments[0], density * m.moments[1], density * m.moments[2]] } : undefined;
}

/**
 * The options of the World call that adds this collider (`shape` says which: addBox, addSphere, addCapsule or
 * addHull). `options.position` and `options.rotation` place the mesh's frame; the body sits at the collider's centre
 * (`bodyPose`). The mass is `density` (default 1 kg/m³) times the mesh's volume when the cook used the mesh's mass.
 */
export function colliderBody(cooked: CookedCollider, options: ColliderBodyOptions = {}): ColliderBody {
  const massProperties = massOverride(cooked, options.density ?? 1);
  const s = cooked.shape;
  // addHull places the points' frame itself (the hull carries its centre and rotation)
  if (s.shape === 'hull') return { shape: 'hull', options: { ...options, shape: s.hull, massProperties } };
  const placed = { ...options, ...bodyPose(cooked, options), massProperties };
  if (s.shape === 'box') return { shape: 'box', options: { ...placed, size: [...s.size] } };
  if (s.shape === 'sphere') return { shape: 'sphere', options: { ...placed, radius: s.radius } };
  return { shape: 'capsule', options: { ...placed, radius: s.radius, halfLength: s.halfLength } };
}

/** The World calls `addCollider` makes. */
export interface ColliderWorld {
  addBox(options: BoxOptions): Body | null;
  addSphere(options: SphereOptions): Body | null;
  addCapsule(options: CapsuleOptions): Body | null;
  addHull(options: HullOptions): Body | null;
}

/**
 * Add a cooked collider to a World as one body (null when the World is full): `world.addBox`, `addSphere`,
 * `addCapsule` or `addHull` with `colliderBody`'s options. The World's own rules apply: capsules and hulls cannot
 * share a World where hulls are native, and a native hull needs nine storage buffers (docs/API.md).
 */
export function addCollider(world: ColliderWorld, cooked: CookedCollider, options: ColliderBodyOptions = {}): Body | null {
  const body = colliderBody(cooked, options);
  return body.shape === 'box' ? world.addBox(body.options) : body.shape === 'sphere' ? world.addSphere(body.options)
    : body.shape === 'capsule' ? world.addCapsule(body.options) : world.addHull(body.options);
}

/**
 * A `BodyPool` template (three-avbd/pool) of a cooked box, sphere or hull, so one cooked shape serves thousands of
 * churning bodies; spawn each at `bodyPose(cooked, pose)`. A capsule throws: body pools take no capsules.
 */
export function poolTemplate(cooked: CookedCollider, options: Omit<ColliderBodyOptions, 'position' | 'rotation' | 'velocity' | 'angularVelocity' | 'enabled'> = {}): BodyTemplate {
  const massProperties = massOverride(cooked, options.density ?? 1);
  const s = cooked.shape;
  const rest = massProperties ? { ...options, massProperties } : { ...options };
  if (s.shape === 'box') return { kind: 'box', options: { ...rest, size: [...s.size] } };
  if (s.shape === 'sphere') return { kind: 'sphere', options: { ...rest, radius: s.radius } };
  if (s.shape === 'hull') return { kind: 'hull', shape: s.hull, options: rest };
  throw new Error('poolTemplate: body pools take boxes, spheres and hulls, not capsules (add capsules with addCollider)');
}
