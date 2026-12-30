// Cloth (D3-1, 2026-12-03, STE-3653, docs/CLOTH_DESIGN.md §5): `World.addCloth(geometry, options)`
// builds a particle set and distance constraints from a Three.js triangle mesh, through the public
// World API only (particles, `addDistanceConstraints`, pins and attachments): no solver, shader or
// buffer layout is touched, and a World that never calls it is the World it was. The mesh is welded
// into particles (keeping the map back to render vertices, so UV seams still draw), masses come from
// area density, and per-vertex painted attributes (stiffness scale, pin weight, mass scale) are
// resolved into the elements once, at build time. `ClothMesh` (mesh.ts) draws it.

import type * as THREE from 'three/webgpu';
import { buildClothTopology, type ClothTopology } from './cloth-topology.ts';
import { clothTethers, type TetherRest } from './cloth-tethers.ts';
import { checkRayleighDamping, checkStrainLimit } from '../avbd3d/gpu/solver.ts';
import { unitScale } from '../avbd3d/gpu/units.ts';
import type { AeroElements, Attachment, BendingElements, DistanceConstraints, ParticleSet } from './particles.ts';
import type { SkeletonBinding } from './skeleton-binding.ts';
import type { Vec3, World } from './world.ts';

/** A geometry-to-world transform: a Three.js Matrix4, or 16 numbers (column-major). */
export type ClothMatrix = { readonly elements: ArrayLike<number> } | ArrayLike<number>;

/** A per-vertex painted value: the name of a one-component geometry attribute, or one number per render vertex. */
export type ClothPaint = string | ArrayLike<number>;

/** Per-vertex painted attributes (docs/CLOTH_DESIGN.md §5.1); a particle takes the mean over its render vertices (the pin: the largest). */
export interface ClothPaintOptions {
  /** A scale, at least 0, on stretch and bend stiffness: an element takes the mean of its two ends' (0: no element). Default 1 everywhere. */
  stiffness?: ClothPaint;
  /** In [0, 1]: 1 or more pins the particle (in place, or on the skin with `skin`); between, a soft follow of `pin × followStiffness`; 0: free. Default 0. */
  pin?: ClothPaint;
  /** A scale, above 0, on the particle's mass. Default 1. */
  mass?: ClothPaint;
}

/** Hold the pinned particles to a skeleton's skin instead of in place (docs/CLOTH_DESIGN.md §5.2). */
export interface ClothSkin {
  binding: SkeletonBinding;
  /** The SkinnedMesh whose geometry is the cloth's geometry (its skinIndex and skinWeight are read at each particle's first render vertex). */
  mesh: THREE.SkinnedMesh;
}

export interface ClothOptions {
  /** Geometry to world (a Matrix4 or 16 numbers). Default: the geometry's positions are world positions. */
  matrix?: ClothMatrix;
  /** m: render vertices closer than this are one particle (default 1e-5; 0: exactly equal positions). */
  weld?: number;
  /** kg/m²: each particle's mass is density × a third of the area of its triangles (default 1). Not with `massPerVertex`. */
  density?: number;
  /** kg: every particle's mass, instead of by area. */
  massPerVertex?: number;
  /** N/m per edge, ramped (AVBD Eq. 16; default 2e4), or 'hard'. */
  stretch?: number | 'hard';
  /**
   * Opt-in strain limit ε on every stretch edge (D3-2, DistanceOptions.strainLimit): a fraction of the
   * rest length past which a one-sided row pulls the ends together. Default 0: none (the 2% default the
   * design proposed is deferred, docs/CLOTH_DESIGN.md "D3-2 follow-up"). Validated as
   * `addDistanceConstraints` validates it; not with `stretch: 'hard'` (a hard edge already holds its
   * length; throws). Every triangle edge is a stretch edge, so on a triangulated grid the diagonals are
   * limited too, which also bounds shear; bend springs never take it.
   */
  strainLimit?: number;
  /**
   * N/m of a cross spring between the two vertices opposite each interior edge (today's bend
   * elements, zero to first order when the cloth is flat); 0 or left out: none. `bending` is the
   * quadratic bending of D3-4; the two may be combined.
   */
  bend?: number;
  /**
   * Opt-in quadratic bending (2026-12-03, STE-3653 D3-4, docs/CLOTH_DESIGN.md §1.3): k (N·m) of a
   * bending element on every hinge (`topology.hinges`: an interior edge and the vertices opposite
   * it; World.addBending), times the mean painted stiffness scale of its four particles. Unlike the
   * cross springs of `bend` it resists a fold of a flat sheet to first order. The rest shape is
   * flat (a cloth made curved is pulled flat by it). 0 or left out: none, and nothing is compiled.
   * Measured on the M4 Max only (docs/FINDINGS.md).
   */
  bending?: number;
  /**
   * Opt-in Rayleigh damping β (2026-12-04, STE-3653 D3-6, docs/CLOTH_DESIGN.md §1.4), in seconds, on
   * every finite stretch edge, cross spring (`bend`) and bending element (`bending`): each resists its
   * own rate of stretch or fold by β times its stiffness (DistanceOptions.damping,
   * BendingOptions.damping), so ripples and swinging folds settle sooner while the cloth still falls
   * and swings as a whole. A hard stretch edge takes none (it already holds its length). 0 or left
   * out: none, and nothing is compiled. Measured on the M4 Max only (docs/FINDINGS.md).
   */
  damping?: number;
  /**
   * Opt-in aerodynamics (2026-12-04, STE-3653 D3-5, docs/CLOTH_DESIGN.md §5.5; default none): an aero
   * element on every triangle (World.addAero), pushed by the World's wind (World.wind) with pressure
   * drag along its normal and skin friction along it. `true` or `{ drag }` (the scale on the wind's
   * pressure coefficient, default 1); `lift` other than 0 throws (not built). `cloth.aero` holds the
   * elements. Measured on the M4 Max only (docs/FINDINGS.md).
   */
  aero?: boolean | { drag?: number; lift?: number };
  /**
   * Opt-in particle self-collision (2026-12-04, STE-3653 D3-7, docs/CLOTH_DESIGN.md §4.3 C1; default
   * false): its particles collide with each other and with every other self-colliding cloth's, as
   * spheres of `thickness`, vertex against vertex. Pairs joined by an edge or a cross spring stay apart
   * while it holds, and so do the two vertices opposite each interior edge, while that edge holds (a disabled
   * cloth's do collide). No vertex–triangle or edge–edge contact: a vertex passes between the spheres of
   * another layer where they leave a gap (`thickness` ≥ 0.36 × spacing closes it at rest). Detected
   * once a step, so layers moving apart by more than 2 × `thickness` a step can pass. Refused in a
   * World made with `sleep`. Measured on the M4 Max only (docs/FINDINGS.md).
   */
  selfCollision?: boolean;
  /**
   * Opt-in vertex–triangle self-contact (STE-3691 S1, docs/SELF_CONTACT_DESIGN.md; World.setSelfContact): 'triangles'
   * keeps each vertex `selfThickness` from every triangle of this cloth and of every other cloth or set in
   * self-contact, on the side it came from. Not with `selfCollision` (spheres). Vertex–triangle rows only: two edges
   * can still pass through each other (edge–edge rows are S2). Measured on the M4 Max only.
   */
  selfContact?: 'triangles';
  /** m, the self-contact thickness (`selfContact`): default a fifth of the particle radius (a tenth of the median edge with 'auto' `thickness`). */
  selfThickness?: number;
  /**
   * Opt-in tethers (long-range attachments; 2026-12-04, STE-3653, docs/FINDINGS.md "Cloth tethers";
   * default none): one-sided distances from the cloth's anchors to the particles they hold, made by
   * World.addDistanceConstraints at a negligible stiffness (TETHER_STIFFNESS) with a strain limit, so
   * each particle stays within (1 + `limit`) times its rest distance from its `perParticle` nearest
   * anchors and is otherwise free. A pinned or swung cloth then follows its anchors within the step
   * instead of stretching and overshooting (Gauss-Seidel at 10 iterations leaves a long chain far from
   * converged). `true` is `{}`. `anchors`: render vertices (default the pinned ones, pin weight 1;
   * give them when the cloth is held by something made after it, such as Binding.pin); `limit`: ε
   * (default `strainLimit` if above 0, else 0.02); `rest`: 'geodesic' (default: the shortest path
   * along the edges at rest, never shorter than any later shape of an unstretched cloth) or 'straight'
   * (the distance at rest: exact on a flat cloth, too short once a curved one flattens); `perParticle`:
   * at most this many anchors a particle (default 1). A tether's two particles do not collide with
   * each other under `selfCollision` (every distance pair is excluded). Not touched by `repaint`;
   * Cloth.setEnabled turns them off and on with the rest. Measured on the M4 Max only.
   */
  tethers?: boolean | { anchors?: ArrayLike<number>; limit?: number; rest?: TetherRest; perParticle?: number };
  /** m, every particle's collision radius, or 'auto' (default): half the median edge length. */
  thickness?: number | 'auto';
  /** Every particle's friction (default the World's particle default). */
  friction?: number;
  paint?: ClothPaintOptions;
  /** Render vertices pinned in place (pin weight 1); with `skin`, pinned to it. */
  pins?: ArrayLike<number>;
  /** N/m a particle with pin weight 1 would be held at when the weight is between 0 and 1 (default `stretch` if a number, else 2e4). */
  followStiffness?: number;
  skin?: ClothSkin;
  /** An edge of three or more triangles: 'error' (default; the edge is named) or 'allow' (a structural edge with no bend pair). */
  nonManifold?: 'error' | 'allow';
  /**
   * Most distinct stiffnesses a painted stiffness makes (default 16): each is one DistanceConstraints,
   * so more distinct values than this are rounded to this many geometric levels between the least and the greatest.
   */
  stiffnessLevels?: number;
}

/**
 * N/m, a tether element's stiffness: negligible (at most 1 mN for a tether a metre short of its rest,
 * folded), so a tether only acts through its strain limit, a one-sided pull past (1 + ε) times its rest.
 */
export const TETHER_STIFFNESS = 1e-3;

/** Options named in docs/CLOTH_DESIGN.md §5.1 that a later step adds; naming one now throws. */
const LATER = new Map<string, string>([]);
const KNOWN = new Set(['matrix', 'weld', 'density', 'massPerVertex', 'stretch', 'strainLimit', 'bend', 'bending', 'damping', 'aero', 'tethers', 'selfCollision', 'selfContact', 'selfThickness', 'thickness', 'friction', 'paint', 'pins', 'followStiffness', 'skin', 'nonManifold', 'stiffnessLevels']);

/** One DistanceConstraints the cloth made, and what its pairs are. */
export interface ClothConstraints {
  readonly constraints: DistanceConstraints;
  readonly kind: 'stretch' | 'bend';
  /** The stiffness's scale on the option (1: unpainted). */
  readonly scale: number;
  /** Its pairs' indices: into `topology.edges` (stretch) or `topology.hinges` (bend), one per constraint. */
  readonly elements: Uint32Array;
}

/** One BendingElements the cloth made (`bending`), and its hinges. */
export interface ClothBending {
  readonly bending: BendingElements;
  /** The stiffness's scale on the option (1: unpainted). */
  readonly scale: number;
  /** Its elements' hinges: indices into `topology.hinges` (four particles each), one per element. */
  readonly hinges: Uint32Array;
}

/** A cloth: a particle set and the distance constraints and attachments made with it, with the mesh topology and the maps back to the geometry. */
export class Cloth {
  readonly world: World;
  /** The particles (one per welded vertex group, in order of their first render vertex). */
  readonly set: ParticleSet;
  /** The welded mesh: particles, edges, triangles, hinges and bend pairs, and the render-vertex map. */
  readonly topology: ClothTopology;
  /** The geometry it was made from (not copied: it must not change while a ClothMesh draws it). */
  readonly geometry: THREE.BufferGeometry;
  /** The stretch constraints then the bend constraints, in groups of one stiffness (replaced by `repaint`). */
  get groups(): readonly ClothConstraints[] {
    return this.made;
  }
  private made: readonly ClothConstraints[];
  /** The bending elements (`bending`), in groups of one stiffness (replaced by `repaint`); empty without the option. */
  get bending(): readonly ClothBending[] {
    return this.madeBending;
  }
  /** Whether its particles collide with each other (`selfCollision`, D3-7). */
  get selfCollision(): boolean {
    return this.world.isSelfColliding(this.set);
  }
  /** Whether its particles are in vertex–triangle self-contact (`selfContact`; World.setSelfContact). */
  get selfContact(): boolean {
    return this.world.selfContactOf(this.set) !== null;
  }
  private madeBending: readonly ClothBending[];
  private readonly build: { stretch: number | 'hard'; strainLimit: number; bend: number; bending: number; damping: number; levels: number };
  /** Its tethers (`tethers`; null without): one per (anchor, particle) pair, [anchor, particle] in `tethers.pairs`. */
  readonly tethers: DistanceConstraints | null;
  /** The attachments of pinned and soft-followed particles made with it (skin attachments belong to the binding too). */
  readonly attachments: readonly Attachment[];
  /** Each particle's mass (kg) before f32: their sum is density × total area (within f64 rounding) when unpainted. */
  readonly masses: Float64Array;
  /** The sum of `masses`. */
  readonly totalMass: number;
  /** The particle radius used (m). */
  readonly radius: number;

  /** @internal Made by World.addCloth. */
  /** Its aero elements (`aero`; null without): `setEnabled` on them turns the wind on it off and on. Not touched by Cloth.setEnabled or repaint. */
  readonly aero: AeroElements | null;
  constructor(world: World, set: ParticleSet, topology: ClothTopology, geometry: THREE.BufferGeometry, groups: ClothConstraints[], attachments: Attachment[], masses: Float64Array, build: { stretch: number | 'hard'; strainLimit: number; bend: number; bending: number; damping: number; levels: number }, bending: ClothBending[] = [], aero: AeroElements | null = null, tethers: DistanceConstraints | null = null) {
    this.world = world;
    this.aero = aero;
    this.tethers = tethers;
    this.set = set;
    this.topology = topology;
    this.geometry = geometry;
    this.made = Object.freeze(groups);
    this.madeBending = Object.freeze(bending);
    this.build = build;
    this.attachments = Object.freeze(attachments);
    this.masses = masses;
    let total = 0;
    for (const m of masses) total += m;
    this.totalMass = total;
    this.radius = set.radius;
  }

  get alive(): boolean {
    return this.set.alive;
  }
  /** Every distance constraint made, stretch first. */
  get constraints(): DistanceConstraints[] {
    return this.groups.map((g) => g.constraints);
  }
  /** Render vertex → particle (-1: in no kept triangle). */
  get renderToParticle(): Int32Array {
    return this.topology.renderToParticle;
  }
  /**
   * Paint the stiffness again (`{ stiffness }`, as `paint.stiffness`): the stretch and bend constraints
   * (and bending elements) are replaced by new ones at the new stiffnesses, which ramp up afresh from the next step (a finite
   * constraint's stiffness is fixed once made; there is no per-element rewrite through the public
   * World). Checked before anything changes. Pins, masses and attachments are not repainted.
   */
  repaint(paint: { stiffness: ClothPaint }): void {
    this.world.assertLive('Cloth.repaint');
    if (!this.alive) throw new Error('Cloth.repaint: the cloth was removed');
    if (paint === null || typeof paint !== 'object' || !('stiffness' in paint) || Object.keys(paint).length !== 1) throw new TypeError('Cloth.repaint: paint is { stiffness }');
    const values = paintValues(this.geometry, paint.stiffness, this.topology.vertexCount, 'stiffness', 0, Infinity, false);
    const stiffnessOf = particleValues(this.topology, values, 1, false);
    const enabled = this.made.length ? this.made[0].constraints.enabled : true;
    const next = makeGroups(this.world, this.set, this.topology, stiffnessOf, this.build.stretch, this.build.strainLimit, this.build.bend, this.build.levels, this.build.damping);
    let nextBending: ClothBending[];
    try {
      nextBending = makeBending(this.world, this.set, this.topology, stiffnessOf, this.build.bending, this.build.levels, this.build.damping);
    } catch (error) {
      for (const g of next) g.constraints.remove();
      throw error;
    }
    for (const g of this.made) g.constraints.remove();
    for (const g of this.madeBending) g.bending.remove();
    if (this.selfCollision && this.build.bend === 0) excludeHingePairs(this.world, this.set, this.topology, next);
    this.made = Object.freeze(next);
    this.madeBending = Object.freeze(nextBending);
    if (!enabled) this.setEnabled(false);
  }
  /** Stop its constraints acting (they stay, at no stiffness) or start them again, ramping afresh, from the next step. */
  setEnabled(enabled: boolean): void {
    for (const g of this.groups) g.constraints.setEnabled(enabled);
    for (const g of this.madeBending) g.bending.setEnabled(enabled);
    this.tethers?.setEnabled(enabled);
  }
  /** Take it out of the world: its particles, constraints and attachments. */
  remove(): void {
    this.set.remove();
  }
}

/** A matrix as 16 f64 numbers, checked; null for the identity. */
function matrixElements(matrix: ClothMatrix | undefined): ArrayLike<number> | null {
  if (matrix === undefined) return null;
  const e = matrix !== null && typeof matrix === 'object' && 'elements' in matrix ? matrix.elements : matrix;
  if (e == null || typeof e.length !== 'number' || e.length !== 16) throw new TypeError('addCloth: matrix is a Matrix4 or 16 numbers');
  for (let k = 0; k < 16; k++) if (!Number.isFinite(e[k])) throw new TypeError('addCloth: matrix holds finite numbers');
  return e;
}

/** A paint resolved to one finite number per render vertex, in [min, max]. */
function paintValues(geometry: THREE.BufferGeometry, paint: ClothPaint | undefined, count: number, what: string, min: number, max: number, minOpen: boolean): Float64Array | null {
  if (paint === undefined) return null;
  let source: ArrayLike<number>;
  if (typeof paint === 'string') {
    const attribute = geometry.getAttribute(paint);
    if (!attribute) throw new TypeError(`addCloth: paint.${what} names the geometry attribute '${paint}', which it does not have`);
    if (attribute.itemSize !== 1) throw new TypeError(`addCloth: paint.${what}'s attribute '${paint}' has ${attribute.itemSize} components (one per vertex is painted)`);
    if (attribute.count !== count) throw new TypeError(`addCloth: paint.${what}'s attribute '${paint}' has ${attribute.count} values for ${count} vertices`);
    const values = new Float64Array(count);
    for (let v = 0; v < count; v++) values[v] = attribute.getX(v);
    source = values;
  } else {
    if (paint == null || typeof paint.length !== 'number' || paint.length !== count) throw new TypeError(`addCloth: paint.${what} is an attribute name or one number per vertex (${count})`);
    source = paint;
  }
  const out = new Float64Array(count);
  for (let v = 0; v < count; v++) {
    const x = source[v];
    if (!(typeof x === 'number' && Number.isFinite(x) && (minOpen ? x > min : x >= min) && x <= max)) {
      throw new RangeError(`addCloth: paint.${what} at vertex ${v} is ${String(x)}: finite, ${minOpen ? 'above' : 'at least'} ${min}${max < Infinity ? ` and at most ${max}` : ''}`);
    }
    out[v] = x;
  }
  return out;
}

/** The positions of a geometry's vertices after `matrix`, in f64. */
function worldPositions(geometry: THREE.BufferGeometry, matrix: ArrayLike<number> | null): Float64Array {
  const position = geometry.getAttribute('position');
  if (!position || position.itemSize < 3) throw new TypeError('addCloth: the geometry has no position attribute of three components');
  const n = position.count;
  const out = new Float64Array(3 * n);
  const array = position.array as ArrayLike<number>;
  const plain = !('isInterleavedBufferAttribute' in position && position.isInterleavedBufferAttribute) && !position.normalized && (array instanceof Float32Array || array instanceof Float64Array);
  const stride = position.itemSize;
  for (let v = 0; v < n; v++) {
    let x: number, y: number, z: number;
    if (plain) {
      x = array[stride * v];
      y = array[stride * v + 1];
      z = array[stride * v + 2];
    } else {
      x = position.getX(v);
      y = position.getY(v);
      z = position.getZ(v);
    }
    if (matrix) {
      const m = matrix;
      const w = m[3] * x + m[7] * y + m[11] * z + m[15];
      out[3 * v] = (m[0] * x + m[4] * y + m[8] * z + m[12]) / w;
      out[3 * v + 1] = (m[1] * x + m[5] * y + m[9] * z + m[13]) / w;
      out[3 * v + 2] = (m[2] * x + m[6] * y + m[10] * z + m[14]) / w;
    } else {
      out[3 * v] = x;
      out[3 * v + 1] = y;
      out[3 * v + 2] = z;
    }
  }
  return out;
}

/**
 * Edge (or bend) stiffnesses from a base value and per-element scales: elements of scale 0 are
 * left out, and the rest grouped by stiffness (exactly, or rounded to `levels` geometric levels
 * when there are more distinct values than that). Returns the groups' scales and elements.
 */
function groupByScale(scales: Float64Array, levels: number): { scale: number; elements: number[] }[] {
  const distinct = new Map<number, number[]>();
  let lo = Infinity;
  let hi = 0;
  for (let e = 0; e < scales.length; e++) {
    const s = scales[e];
    if (!(s > 0)) continue;
    const key = Math.fround(s);
    let list = distinct.get(key);
    if (!list) distinct.set(key, (list = []));
    list.push(e);
    lo = Math.min(lo, s);
    hi = Math.max(hi, s);
  }
  if (distinct.size <= levels) return [...distinct.entries()].sort((a, b) => a[0] - b[0]).map(([scale, elements]) => ({ scale, elements }));
  if (levels === 1) return [{ scale: Math.sqrt(lo * hi), elements: [...distinct.values()].flat().sort((a, b) => a - b) }];
  const step = Math.log(hi / lo) / (levels - 1);
  const rounded = new Map<number, number[]>();
  for (let e = 0; e < scales.length; e++) {
    const s = scales[e];
    if (!(s > 0)) continue;
    const level = Math.round(Math.log(s / lo) / step);
    let list = rounded.get(level);
    if (!list) rounded.set(level, (list = []));
    list.push(e);
  }
  return [...rounded.entries()].sort((a, b) => a[0] - b[0]).map(([level, elements]) => ({ scale: lo * Math.exp(level * step), elements }));
}

/** @internal World.addCloth: everything is checked and computed before a particle slot is taken; a failure after is rolled back. */
export function buildCloth(world: World, geometry: THREE.BufferGeometry, options: ClothOptions = {}): Cloth | null {
  const what = 'addCloth';
  world.assertLive(what);
  if (!world.maxParticles) throw new Error('World.addCloth: this World has no particle region: create it with maxParticles');
  if (geometry === null || typeof geometry !== 'object' || typeof geometry.getAttribute !== 'function') throw new TypeError(`${what}: geometry is a Three.js BufferGeometry`);
  if (options === null || typeof options !== 'object') throw new TypeError(`${what}: options are an object`);
  for (const key of Object.keys(options)) {
    const later = LATER.get(key);
    if (later) throw new Error(`${what}: ${key} is not available yet (${later}, docs/CLOTH_DESIGN.md)`);
    if (!KNOWN.has(key)) throw new TypeError(`${what}: unknown option '${key}'`);
  }
  // The defaults below that have a unit are in the World's (WorldOptions.units)
  const [metre, areal, spring] = world.units ? [world.units.length, unitScale(world.units, -2, 1, 0), unitScale(world.units, 0, 1, -2)] : [1, 1, 1];
  const stretch = options.stretch ?? 2e4 * spring;
  if (!(stretch === 'hard' || (typeof stretch === 'number' && stretch > 0 && Number.isFinite(Math.fround(stretch))))) throw new RangeError(`${what}: stretch is 'hard' or a finite stiffness above 0 (N/m)`);
  const strainLimit = options.strainLimit ?? 0;
  checkStrainLimit(strainLimit, what);
  if (strainLimit > 0 && stretch === 'hard') throw new Error(`${what}: a strainLimit is for finite stretch stiffness; a hard edge already holds its length`);
  const bend = options.bend ?? 0;
  if (!(typeof bend === 'number' && bend >= 0 && Number.isFinite(Math.fround(bend)))) throw new RangeError(`${what}: bend is a finite stiffness of at least 0 (N/m; 0: none)`);
  const bending = options.bending ?? 0;
  if (!(typeof bending === 'number' && bending >= 0 && Number.isFinite(Math.fround(bending)))) throw new RangeError(`${what}: bending is a finite stiffness of at least 0 (N·m; 0: none)`);
  const damping = options.damping ?? 0;
  checkRayleighDamping(damping, what);
  const aeroOption = options.aero ?? false;
  let aeroDrag = 0;
  if (aeroOption === true) aeroDrag = 1;
  else if (aeroOption !== false) {
    if (aeroOption === null || typeof aeroOption !== 'object') throw new TypeError(`${what}: aero is true, false or { drag? }`);
    for (const key of Object.keys(aeroOption)) if (key !== 'drag' && key !== 'lift') throw new TypeError(`${what}: aero has no option '${key}' (drag)`);
    if (aeroOption.lift !== undefined && aeroOption.lift !== 0) throw new Error(`${what}: aero.lift is not built (D3-5 makes pressure drag and skin friction only)`);
    aeroDrag = aeroOption.drag ?? 1;
    if (!(typeof aeroDrag === 'number' && aeroDrag > 0 && Number.isFinite(Math.fround(aeroDrag)))) throw new RangeError(`${what}: aero.drag is finite and above 0`);
  }
  const tetherOption = options.tethers ?? false;
  let tethers: { anchors?: ArrayLike<number>; limit: number; rest: TetherRest; perParticle: number } | null = null;
  if (tetherOption !== false) {
    const t = tetherOption === true ? {} : tetherOption;
    if (t === null || typeof t !== 'object') throw new TypeError(`${what}: tethers is true, false or { anchors?, limit?, rest?, perParticle? }`);
    for (const key of Object.keys(t)) if (!['anchors', 'limit', 'rest', 'perParticle'].includes(key)) throw new TypeError(`${what}: tethers has no option '${key}' (anchors, limit, rest, perParticle)`);
    const limit = t.limit ?? (strainLimit > 0 ? strainLimit : 0.02);
    if (!(typeof limit === 'number' && limit > 0 && Number.isFinite(Math.fround(limit)))) throw new RangeError(`${what}: tethers.limit is a finite fraction above 0`);
    const rest = t.rest ?? 'geodesic';
    if (rest !== 'geodesic' && rest !== 'straight') throw new TypeError(`${what}: tethers.rest is 'geodesic' or 'straight'`);
    const perParticle = t.perParticle ?? 1;
    if (!(Number.isInteger(perParticle) && perParticle >= 1)) throw new RangeError(`${what}: tethers.perParticle is a whole number of at least 1`);
    if (t.anchors !== undefined && (t.anchors === null || typeof t.anchors.length !== 'number')) throw new TypeError(`${what}: tethers.anchors is a list of vertex indices`);
    tethers = { anchors: t.anchors, limit, rest, perParticle };
  }
  const selfCollision = options.selfCollision ?? false;
  if (typeof selfCollision !== 'boolean') throw new TypeError(`${what}: selfCollision is true or false`);
  const selfContact = options.selfContact;
  if (selfContact !== undefined && selfContact !== 'triangles') throw new TypeError(`${what}: selfContact is 'triangles'`);
  if (selfContact && selfCollision) throw new TypeError(`${what}: selfContact or selfCollision, not both (triangles or spheres)`);
  const selfThickness = options.selfThickness;
  if (selfThickness !== undefined && !(selfContact && typeof selfThickness === 'number' && selfThickness > 0 && Number.isFinite(Math.fround(selfThickness)))) throw new RangeError(`${what}: selfThickness is a distance above 0 (m), with selfContact`);
  const levels = options.stiffnessLevels ?? 16;
  if (!(Number.isInteger(levels) && levels >= 1)) throw new RangeError(`${what}: stiffnessLevels is a whole number of at least 1`);
  if (options.density !== undefined && options.massPerVertex !== undefined) throw new TypeError(`${what}: density or massPerVertex, not both`);
  const density = options.density ?? areal;
  if (!(typeof density === 'number' && density > 0 && Number.isFinite(density))) throw new RangeError(`${what}: density is a finite mass per area above 0 (kg/m²)`);
  const perVertex = options.massPerVertex;
  if (perVertex !== undefined && !(typeof perVertex === 'number' && perVertex > 0 && Number.isFinite(perVertex))) throw new RangeError(`${what}: massPerVertex is a finite mass above 0 (kg)`);
  const thickness = options.thickness ?? 'auto';
  if (thickness !== 'auto' && !(typeof thickness === 'number' && thickness > 0 && Number.isFinite(thickness))) throw new RangeError(`${what}: thickness is 'auto' or a radius above 0 (m)`);
  const follow = options.followStiffness ?? (typeof stretch === 'number' ? stretch : 2e4 * spring);
  if (!(typeof follow === 'number' && follow > 0 && Number.isFinite(Math.fround(follow)))) throw new RangeError(`${what}: followStiffness is a finite stiffness above 0 (N/m)`);
  const skin = options.skin;
  if (skin !== undefined) {
    if (skin === null || typeof skin !== 'object' || !skin.binding || !skin.mesh) throw new TypeError(`${what}: skin is { binding, mesh }`);
    if (skin.binding.world !== world || !skin.binding.alive) throw new Error(`${what}: skin.binding must be a live binding of this World`);
    if (skin.mesh.geometry !== geometry) throw new Error(`${what}: skin.mesh must be a SkinnedMesh drawing the cloth's geometry`);
  }
  const matrix = matrixElements(options.matrix);
  const paint = options.paint ?? {};
  if (paint === null || typeof paint !== 'object') throw new TypeError(`${what}: paint is { stiffness?, pin?, mass? }`);
  const vertexCount = geometry.getAttribute('position')?.count ?? 0;
  const stiffnessPaint = paintValues(geometry, paint.stiffness, vertexCount, 'stiffness', 0, Infinity, false);
  const pinPaint = paintValues(geometry, paint.pin, vertexCount, 'pin', 0, 1, false);
  const massPaint = paintValues(geometry, paint.mass, vertexCount, 'mass', 0, Infinity, true);
  const pinList = options.pins;
  if (pinList !== undefined && (pinList == null || typeof pinList.length !== 'number')) throw new TypeError(`${what}: pins is a list of vertex indices`);
  for (let k = 0; k < (pinList?.length ?? 0); k++) {
    const v = pinList![k];
    if (!(Number.isInteger(v) && v >= 0 && v < vertexCount)) throw new RangeError(`${what}: pins[${k}] is ${String(v)}, not one of the ${vertexCount} vertices`);
  }

  // Extraction (host, once, f64)
  const index = geometry.index ? (geometry.index.array as ArrayLike<number>) : null;
  const topology = buildClothTopology(worldPositions(geometry, matrix), index, { weld: options.weld ?? 1e-5 * metre, nonManifold: options.nonManifold });
  const P = topology.particleCount;

  // Per-particle painted values: the mean over a particle's render vertices (the pin: the largest)
  const stiffnessOf = particleValues(topology, stiffnessPaint, 1, false);
  const massScale = particleValues(topology, massPaint, 1, false);
  const pinOf = particleValues(topology, pinPaint, 0, true);
  for (let k = 0; k < (pinList?.length ?? 0); k++) {
    const p = topology.renderToParticle[pinList![k]];
    if (p < 0) throw new RangeError(`${what}: pins[${k}] is vertex ${pinList![k]}, which is in no kept triangle`);
    pinOf[p] = 1;
  }

  // Masses: area density (or a fixed mass), scaled by the painted mass
  const masses = new Float64Array(P);
  for (let p = 0; p < P; p++) {
    masses[p] = (perVertex ?? density * topology.vertexArea[p]) * massScale[p];
    if (!(Math.fround(masses[p]) > 0 && Number.isFinite(Math.fround(masses[p])))) throw new RangeError(`${what}: particle ${p} (vertex ${topology.particleVertex[p]}) has mass ${masses[p]} kg, which is not above 0 as f32: check the density, area and mass paint`);
  }

  // Radius
  const E = topology.edges.length / 2;
  let radius: number;
  if (thickness === 'auto') {
    const lengths = new Float64Array(E);
    const pos = topology.positions;
    for (let e = 0; e < E; e++) {
      const a = topology.edges[2 * e];
      const b = topology.edges[2 * e + 1];
      lengths[e] = Math.hypot(pos[3 * a] - pos[3 * b], pos[3 * a + 1] - pos[3 * b + 1], pos[3 * a + 2] - pos[3 * b + 2]);
    }
    lengths.sort();
    radius = 0.5 * (E % 2 ? lengths[(E - 1) / 2] : 0.5 * (lengths[E / 2 - 1] + lengths[E / 2]));
  } else radius = thickness;

  // Tether anchors: the listed render vertices' particles, else the fully pinned ones
  const tetherAnchors: number[] = [];
  if (tethers) {
    if (tethers.anchors !== undefined) {
      const list = tethers.anchors;
      for (let k = 0; k < list.length; k++) {
        const v = list[k];
        if (!(Number.isInteger(v) && v >= 0 && v < vertexCount)) throw new RangeError(`${what}: tethers.anchors[${k}] is ${String(v)}, not one of the ${vertexCount} vertices`);
        const p = topology.renderToParticle[v];
        if (p < 0) throw new RangeError(`${what}: tethers.anchors[${k}] is vertex ${v}, which is in no kept triangle`);
        tetherAnchors.push(p);
      }
    } else for (let p = 0; p < P; p++) if (pinOf[p] >= 1) tetherAnchors.push(p);
    if (!tetherAnchors.length) throw new Error(`${what}: tethers need anchors: pin some vertices (weight 1) or list tethers.anchors`);
  }

  const set = world.addParticles({
    positions: Float32Array.from(topology.positions),
    masses: Float32Array.from(masses),
    radius,
    ...(options.friction !== undefined ? { friction: options.friction } : {}),
  });
  if (!set) return null;
  const groups: ClothConstraints[] = [];
  const bendingGroups: ClothBending[] = [];
  const attachments: Attachment[] = [];
  let aero: AeroElements | null = null;
  let tetherConstraints: DistanceConstraints | null = null;
  try {
    groups.push(...makeGroups(world, set, topology, stiffnessOf, stretch, strainLimit, bend, levels, damping));
    bendingGroups.push(...makeBending(world, set, topology, stiffnessOf, bending, levels, damping));
    if (aeroDrag > 0) aero = world.addAero(set, topology.triangles, { drag: aeroDrag });
    if (tethers) {
      // Rest lengths from the f32 positions the set holds, as the stretch edges' are
      const made = clothTethers(P, topology.edges, set.initial.positions, tetherAnchors, tethers);
      if (made.pairs.length) tetherConstraints = world.addDistanceConstraints(set, made.pairs, { stiffness: TETHER_STIFFNESS * spring, rest: made.rest, strainLimit: tethers.limit });
    }
    // Pins: weight 1 holds the particle (in place, or on the skin); a weight between is a soft follow
    const full: number[] = [];
    const weights = new Float64Array(P);
    for (let p = 0; p < P; p++) {
      if (pinOf[p] >= 1) full.push(p);
      else weights[p] = pinOf[p];
    }
    const soft = groupByScale(weights, levels).map((g) => ({ stiffness: Math.fround(g.scale * follow), list: g.elements }));
    if (skin) {
      const vertices = (list: number[]) => list.map((p) => topology.particleVertex[p]);
      if (full.length) attachments.push(skin.binding.pin(set, full, { mesh: skin.mesh, vertices: vertices(full) }));
      for (const { stiffness, list } of soft) attachments.push(skin.binding.attach(set, list, { mesh: skin.mesh, vertices: vertices(list) }, { stiffness }));
    } else {
      for (const p of full) set.pin(p);
      for (const { stiffness, list } of soft) for (const p of list) {
        const at: Vec3 = [topology.positions[3 * p], topology.positions[3 * p + 1], topology.positions[3 * p + 2]];
        attachments.push(world.attach(set, p, at, { stiffness }));
      }
    }
    if (selfCollision) {
      world.setSelfCollision(set, true);
      if (bend === 0) excludeHingePairs(world, set, topology, groups);
    }
    // Its triangles for World.setSelfContact (host side only); with selfContact, on now
    world.registerTriangles(set, topology.triangles);
    if (selfContact) world.setSelfContact(set, { thickness: selfThickness ?? 0.2 * radius });
  } catch (error) {
    set.remove();
    throw error;
  }
  return new Cloth(world, set, topology, geometry, groups, attachments, masses, { stretch, strainLimit, bend, bending, damping, levels }, bendingGroups, aero, tetherConstraints);
}

/**
 * The pairs of the listed elements, two particles each, from `source` (two numbers an element), and
 * their rest lengths: the distance between the f32 positions the set holds, worked out as
 * `addDistanceConstraints` works out its default (so the constraints are the same bit for bit),
 * without that default's copy of the whole set at every end of every pair.
 */
function pairsOf(list: number[], source: Uint32Array, p: Float32Array): { pairs: number[]; rest: Float64Array } {
  const pairs: number[] = new Array(2 * list.length);
  const rest = new Float64Array(list.length);
  for (let k = 0; k < list.length; k++) {
    const a = source[2 * list[k]];
    const b = source[2 * list[k] + 1];
    pairs[2 * k] = a;
    pairs[2 * k + 1] = b;
    rest[k] = Math.hypot(p[3 * a] - p[3 * b], p[3 * a + 1] - p[3 * b + 1], p[3 * a + 2] - p[3 * b + 2]);
  }
  return { pairs, rest };
}

/**
 * Make the stretch constraints (the topology's edges) and the bend constraints (its cross springs),
 * their stiffnesses the options' times the mean of their ends' painted scale, one DistanceConstraints
 * for each distinct stiffness; `damping` (D3-6, opt-in) on each finite one.
 */
function makeGroups(world: World, set: ParticleSet, topology: ClothTopology, stiffnessOf: Float64Array, stretch: number | 'hard', strainLimit: number, bend: number, levels: number, damping = 0): ClothConstraints[] {
  const at = set.initial.positions;
  const E = topology.edges.length / 2;
  const stretchScales = new Float64Array(E);
  for (let e = 0; e < E; e++) stretchScales[e] = 0.5 * (stiffnessOf[topology.edges[2 * e]] + stiffnessOf[topology.edges[2 * e + 1]]);
  const bendScales = new Float64Array(bend > 0 ? topology.bendPairs.length / 2 : 0);
  for (let h = 0; h < bendScales.length; h++) bendScales[h] = 0.5 * (stiffnessOf[topology.bendPairs[2 * h]] + stiffnessOf[topology.bendPairs[2 * h + 1]]);
  const groups: ClothConstraints[] = [];
  try {
    // The strain limit (D3-2, opt-in) on the stretch groups only; without one their options are what they were
    const limit = strainLimit > 0 ? { strainLimit } : {};
    // Damping (D3-6, opt-in) likewise, on the finite groups; without it their options are what they were
    const damped = damping > 0 ? { damping } : {};
    for (const g of stretch === 'hard' ? hardGroup(stretchScales) : groupByScale(stretchScales, levels)) {
      const { pairs, rest } = pairsOf(g.elements, topology.edges, at);
      const constraints = world.addDistanceConstraints(set, pairs, { stiffness: stretch === 'hard' ? 'hard' : stretch * g.scale, rest, ...limit, ...(stretch === 'hard' ? {} : damped) });
      groups.push({ constraints, kind: 'stretch', scale: g.scale, elements: Uint32Array.from(g.elements) });
    }
    for (const g of groupByScale(bendScales, levels)) {
      const { pairs, rest } = pairsOf(g.elements, topology.bendPairs, at);
      const constraints = world.addDistanceConstraints(set, pairs, { stiffness: bend * g.scale, rest, ...damped });
      groups.push({ constraints, kind: 'bend', scale: g.scale, elements: Uint32Array.from(g.elements) });
    }
  } catch (error) {
    for (const g of groups) g.constraints.remove();
    throw error;
  }
  return groups;
}

/**
 * With self-collision (D3-7, docs/CLOTH_DESIGN.md §4.3: "edges and bending pairs"), each hinge's two
 * opposite vertices do not collide while its interior edge's stretch constraint holds, so a fold
 * along one edge is not pushed open by its own triangles. With `bend` its cross springs already join
 * them (the no-collide list takes every distance constraint's pair).
 */
function excludeHingePairs(world: World, set: ParticleSet, topology: ClothTopology, groups: readonly ClothConstraints[]): void {
  const at = new Map<number, [DistanceConstraints, number]>();
  for (const g of groups) if (g.kind === 'stretch') g.elements.forEach((e, k) => at.set(e, [g.constraints, k]));
  const lists = new Map<DistanceConstraints, number[]>();
  const q = topology.hinges;
  for (let h = 0; h < q.length / 4; h++) {
    const [d, k] = at.get(topology.hingeEdges[h])!;
    let list = lists.get(d);
    if (!list) lists.set(d, (list = []));
    list.push(k, q[4 * h + 2], q[4 * h + 3]);
  }
  for (const [d, list] of lists) world.excludeWhileHeld(set, d, Uint32Array.from(list));
}

/**
 * Make the bending elements (`bending`, N·m) on the topology's hinges, their stiffnesses the option's
 * times the mean of their four particles' painted scale, one BendingElements for each distinct
 * stiffness, with `damping` (D3-6, opt-in). None (and nothing compiled) for 0.
 */
function makeBending(world: World, set: ParticleSet, topology: ClothTopology, stiffnessOf: Float64Array, bending: number, levels: number, damping = 0): ClothBending[] {
  const H = bending > 0 ? topology.hinges.length / 4 : 0;
  const scales = new Float64Array(H);
  const q = topology.hinges;
  for (let h = 0; h < H; h++) scales[h] = 0.25 * (stiffnessOf[q[4 * h]] + stiffnessOf[q[4 * h + 1]] + stiffnessOf[q[4 * h + 2]] + stiffnessOf[q[4 * h + 3]]);
  const groups: ClothBending[] = [];
  try {
    for (const g of groupByScale(scales, levels)) {
      const quads = new Uint32Array(4 * g.elements.length);
      g.elements.forEach((h, k) => quads.set(q.subarray(4 * h, 4 * h + 4), 4 * k));
      groups.push({ bending: world.addBending(set, quads, { stiffness: bending * g.scale, ...(damping > 0 ? { damping } : {}) }), scale: g.scale, hinges: Uint32Array.from(g.elements) });
    }
  } catch (error) {
    for (const g of groups) g.bending.remove();
    throw error;
  }
  return groups;
}

/** Per-particle values from per-render-vertex ones: the mean over a particle's render vertices (`largest`: their maximum); `fallback` everywhere without values. */
function particleValues(topology: ClothTopology, values: Float64Array | null, fallback: number, largest: boolean): Float64Array {
  const P = topology.particleCount;
  const out = new Float64Array(P).fill(values ? 0 : fallback);
  if (!values) return out;
  const seen = new Uint32Array(P);
  for (let v = 0; v < topology.vertexCount; v++) {
    const p = topology.renderToParticle[v];
    if (p < 0) continue;
    if (largest) out[p] = Math.max(out[p], values[v]);
    else out[p] += values[v];
    seen[p]++;
  }
  if (!largest) for (let p = 0; p < P; p++) out[p] /= seen[p];
  return out;
}

/** Every edge of scale above 0 in one hard group. */
function hardGroup(scales: Float64Array): { scale: number; elements: number[] }[] {
  const elements: number[] = [];
  for (let e = 0; e < scales.length; e++) if (scales[e] > 0) elements.push(e);
  return elements.length ? [{ scale: 1, elements }] : [];
}
