// Particles, distance constraints, attachments and kinematic targets on a World (D1-7,
// docs/DEFORMABLES_DESIGN.md §9): handles over the solver's particle region, distance elements,
// particle ball joints and target records. As with Body and Joint, the World batches what they
// add, change and remove into the solver before its next step; these classes hold the handle
// state and forward to the World's @internal methods.

import type { RodSegmentRest } from '../avbd3d/ref/rod.ts';
import type { Body, Quat, Vec3, World } from './world.ts';

/** A set of particles: `positions` xyz per particle (m), each a sphere of `radius` that collides with rigid bodies. */
export interface ParticleOptions {
  /** x, y, z per particle. */
  positions: ArrayLike<number>;
  /** kg per particle (0 pins it). Default: `mass` for each. */
  masses?: ArrayLike<number>;
  /** kg for every particle when `masses` is left out (default 1). */
  mass?: number;
  /** m, every particle's. */
  radius: number;
  /** Default 0.5. */
  friction?: number;
  /** x, y, z per particle (m/s). Default at rest. */
  velocities?: ArrayLike<number>;
  /**
   * Opt-in velocity damping rate (2026-12-06, STE-3657, docs/RODS_DESIGN.md §6 decision 8), 1/s, within [0, 1000]:
   * every step each particle's incoming velocity decays by exp(-damping × dt) before the step uses it, so a hanging
   * rope's swing dies away. It is a body's `damping.linear` (BodyOptions.damping) for particles: the same record,
   * the same shader lines, the same bounds. It damps every motion, a free fall and a rigid swing included (a
   * distance, bending or tet element's `damping`, in seconds, damps its own strain rate only and never a swing). A
   * pinned particle has no velocity to damp. Needs the built-in solve shaders (throws with a custom solve module).
   * Default 0: none, the World exactly as without the option (nothing is written and no shader changes).
   * Measured on the M4 Max only.
   */
  damping?: number;
}

/** One end of a distance constraint: a particle of a set, a point on a rigid body (body-local), or a point in the world. */
export type DistanceEnd = { set: ParticleSet; index: number } | { body: Body; anchor?: Vec3 } | { point: Vec3 };

export interface DistanceOptions {
  /** N/m, ramped up to (AVBD Eq. 16), or 'hard': held by a multiplier (Eq. 12). */
  stiffness: number | 'hard';
  /** The length held (m): one for all, or one per pair. Default: how far apart the ends are when added (as the World knows them). */
  rest?: number | ArrayLike<number>;
  /**
   * Opt-in strain limit ε (2026-12-03, STE-3653 D3-2, docs/CLOTH_DESIGN.md §1.2 E): a fraction of
   * the rest length. Each pair also gets a one-sided row that pulls its ends together only while
   * they are more than (1 + ε)·rest apart, with a penalty that ramps 100 times faster than the
   * element's own, and adds nothing while they are not, so a soft cloth edge stays soft in its working
   * range and stretches little past the limit (how little depends on iterations and step rate:
   * docs/FINDINGS.md). Not with `stiffness: 'hard'` (a hard element already holds its length: throws).
   * Ends must be particles or world points (a rigid-body end throws). The World compiles the limit's
   * shader variant at the first such call. Default 0: none (exactly as without the option). Measured
   * on the M4 Max only (docs/FINDINGS.md, STE-3653 D3-2).
   */
  strainLimit?: number;
  /**
   * Opt-in Rayleigh damping β (2026-12-04, STE-3653 D3-6, docs/CLOTH_DESIGN.md §1.4), in seconds: each
   * pair's stretch rate is resisted by β times its stiffness, a force −β k (n·(v_a − v_b)) along the
   * pair (v over the step, solved implicitly with it), so a mode of angular frequency ω loses about a
   * damping ratio βω/2 more than the step's own (docs/FINDINGS.md). It damps stretching only, never a
   * rigid motion or a swing. Not with `stiffness: 'hard'` (throws: a hard element already holds its
   * length). Ends must be particles or world points (a rigid-body end throws). The World compiles the
   * damping variant at the first such call. Default 0: none (exactly as without the option). Measured
   * on the M4 Max only.
   */
  damping?: number;
}

/**
 * World.addRods (2026-12-08, STE-3657, docs/RODS_DESIGN.md §8): Cosserat rods (Stable Cosserat Rods) on chains of a
 * particle set's particles.
 */
export interface RodOptions {
  /**
   * k̃_ss (N): stretch-shear stiffness, per segment k_ss = k̃_ss × its rest length. Holds each segment's frame to its
   * edge (and, with the hard distance rows a rod is meant to sit beside, acts as shear). Finite and at least 0.
   */
  stretchShear: number;
  /** k̃_bt (N·m²): bend-twist stiffness, per joint k_bt = 4 k̃_bt / l. Finite and at least 0. */
  bendTwist: number;
  /**
   * A body each chain's first frame is joined to at a bend-twist joint (a head the strands grow from): its rest is
   * the body's rotation to the first frame as made, and the frame follows the body's turns. Default none. Keep the
   * body while the rods hold.
   */
  parent?: Body;
}

export interface BendingOptions {
  /**
   * k (N·m): each element's bending stiffness, its energy ½ k c |s|² (Bergou et al. 2006's quadratic
   * bending; docs/CLOTH_DESIGN.md §1.3). Finite and above 0. Its penalty ramps up to k (AVBD Eq. 16)
   * with no multiplier, as a finite distance constraint's.
   */
  stiffness: number;
  /**
   * Opt-in Rayleigh damping β (2026-12-04, STE-3653 D3-6), in seconds: each element's bending rate is
   * resisted by β times its stiffness (the force −β k c K_i Σ K_l v_l, solved implicitly), so a fold
   * swings out less; a rigid motion is not damped. The World compiles the damping variant at the first
   * such call. Default 0: none (exactly as without the option).
   */
  damping?: number;
  /**
   * Opt-in (2026-12-04, STE-3733): the elements' weights as given, instead of from where the particles are now:
   * `K`, four per element (the cotangent weights, in the quad's order), and `c`, one per element (3 / (A0 + A1), above 0), each
   * finite as f32: what BendingElements.K and .c hold, so elements made on one World bend about the same shape on
   * another (World.load passes a spec's). Absent: from the particles' positions, exactly as without the option.
   */
  weights?: { K: ArrayLike<number>; c: ArrayLike<number> };
}

export interface AeroOptions {
  /**
   * The scale on the World's air pressure coefficient (World.wind.pressure, ½ρC_d) for each triangle:
   * 1 (default) is a flat plate's. Finite and above 0.
   */
  drag?: number;
}

export interface TetOptions {
  /** Young's modulus E (Pa), finite and above 0. */
  youngs: number;
  /** Poisson's ratio ν, in [0, 0.5). */
  poisson: number;
  /**
   * The rest shape: x, y, z for every particle of the set (3 × its count), so a body can start deformed.
   * Default: where the particles are now (as the World knows them).
   */
  rest?: ArrayLike<number>;
  /**
   * Opt-in, default false (2026-12-04, STE-3658 slice 3): the body collides with other colliding tet bodies and with
   * self-colliding cloth, particle against particle as spheres of the particles' radii (it collides with rigid
   * bodies either way). It makes the set self-colliding (World.setSelfCollision) and keeps every two particles that
   * share a tet apart while that tet acts; removing the tets turns the set's self-collision off. It does not set
   * the World's `particlePairMarginFraction`, which colliding bodies need (docs/API.md "Tet contact").
   */
  collide?: boolean;
  /**
   * Opt-in strain-rate damping β (2026-12-05, STE-3658 roadmap item 2), in seconds, finite and at least 0: each tet
   * resists its rate of strain with β times its stiffness about rest (Kelvin–Voigt; the CPU reference is
   * TetElement.damping, docs/SOFT_BODY_DESIGN.md §8 item 2), so a jiggling body settles. It never damps rigid
   * motion: with damping on, a body keeps whatever rigid drift the solve leaks, because the damping never damps
   * rigid motion (STE-3758). That leak is mm/s at ordinary strains (at most 1.6 mm/s after a 2% release) and grows
   * about quadratically with the strain. The World compiles the damping variant at the first damped call. Default 0: none
   * (exactly as without the option).
   */
  damping?: number;
}

export interface AttachOptions {
  /**
   * Where the particle is held, in the frame of what it is attached to: a target's or a body's
   * (body-local). Default: where the particle is now in that frame (as the World knows both; a
   * target's frame as its last step left it, so a pose set this frame then carries the particle),
   * so attaching moves nothing. Not for a world point. With a list of particles (2026-12-03,
   * D2-2), one per particle: a list of points or x, y, z each, flat. With a skin (2026-12-03,
   * D2-3): the particle's point in each influence's frame, x, y, z per influence slot (4 per
   * particle with `bones`, else one per target), flat; default where it is now in each.
   */
  local?: Vec3 | readonly Vec3[] | ArrayLike<number>;
  /**
   * N/m, ramped up to, 'hard' (default), or 'pin' (2026-12-03, D2-2; a target only): the particle
   * has mass 0 while pinned and the target moves it, landing exactly on the target's pose applied to
   * `local` at the end of every step; a teleport puts it there at rest. Removing the attachment
   * gives it back its mass (from rest). With a skin (2026-12-03, D2-3), a pin lands on the blend
   * (set there at rest when any of its targets teleports), and 'hard' or a stiffness holds the
   * particle to a world anchor that the blend moves.
   */
  stiffness?: number | 'hard' | 'pin';
}

/**
 * What `World.attach` holds particles to when they follow several targets (2026-12-03, D2-3,
 * docs/SKELETON_COUPLING_DESIGN.md §5.2): linear blend skinning, each particle at Σ wᵢ Tᵢ(localᵢ)
 * over up to four targets, each target interpolated across the frame's steps before blending.
 * - Without `bones`: `targets` (1 to 4) are every particle's influences, `weights` one per target.
 * - With `bones`: four bone indices into `targets` per particle and `weights` four per particle,
 *   as a Three.js geometry's `skinIndex` and `skinWeight` attributes hold them (`.array`).
 * Weights are finite and at least 0; each particle's are normalised (a sum of 0 throws), and
 * influences of weight 0 are left out (their bone index is not read).
 */
export interface Skin {
  /** The targets the influences name: a target group (a skeleton's bones) or a list. */
  targets: TargetGroup | readonly Target[];
  weights: ArrayLike<number>;
  /** Four indices into `targets` per particle. */
  bones?: ArrayLike<number>;
}

/** One influence of a skinned particle, as an Attachment holds it: an index into `skin.targets`, its normalised weight and the particle's point in that target's frame. */
export interface AttachmentInfluence {
  readonly target: number;
  readonly weight: number;
  readonly local: Vec3;
}

/** A skinned attachment's skin (Attachment.skin): its targets, and each particle's influences (weight above 0 only). */
export interface AttachmentSkin {
  readonly targets: readonly Target[];
  readonly influences: readonly (readonly AttachmentInfluence[])[];
}

/** A target's pose: position, and a rotation (x, y, z, w; default none). */
export interface TargetPose {
  position: Vec3;
  rotation?: Quat;
}

export class ParticleSet {
  readonly world: World;
  readonly count: number;
  readonly radius: number;
  private frictionValue: number;
  private dampingValue: number;
  /** @internal The rate its slots' records hold on the GPU (0 until written; the World's bookkeeping). */
  dampingWritten = 0;
  /** @internal First slot in the particle region (the GPU slot is world.solver.particleBase + offset). */
  readonly offset: number;
  /** @internal Masses as added (a pin keeps it, for unpin). */
  readonly masses: Float32Array;
  /** @internal Pinned (mass 0 on the GPU) per particle. */
  readonly pinned: Uint8Array;
  /** @internal Held by a pin attachment per particle (mass 0 on the GPU while it lasts, whatever `pinned` says). */
  readonly pinHeld: Uint8Array;
  /** @internal Positions and velocities as added. */
  readonly initial: { positions: Float32Array; velocities: Float32Array };
  /** @internal The world's write count when it was added. */
  written = 0;
  /** @internal Its last known state, kept at removal (its slots' readbacks then belong to others). */
  frozen: { positions: Float32Array; velocities: Float32Array } | null = null;
  private live = true;

  /** @internal Made by World.addParticles. */
  constructor(world: World, offset: number, masses: Float32Array, positions: Float32Array, velocities: Float32Array, radius: number, friction: number, damping = 0) {
    this.world = world;
    this.offset = offset;
    this.count = masses.length;
    this.masses = masses;
    this.pinned = Uint8Array.from(masses, (m) => (m === 0 ? 1 : 0));
    this.pinHeld = new Uint8Array(masses.length);
    this.initial = { positions, velocities };
    this.radius = radius;
    this.frictionValue = friction;
    this.dampingValue = damping;
  }

  get alive(): boolean {
    return this.live && !this.world.isDestroyed;
  }

  /**
   * Every particle's friction (ParticleOptions.friction). Settable while the set lives (2026-12-06, STE-3658):
   * finite and at least 0, as addParticles checks it; contacts found from the next step on use it (a contact's
   * friction is the geometric mean of its two bodies', read each step). World.describe states the value it has, and
   * a snapshot restores into a World whose set has the same.
   */
  get friction(): number {
    return this.frictionValue;
  }
  set friction(friction: number) {
    this.world.setParticleFriction(this, friction);
  }
  /** @internal */
  setFrictionValue(friction: number): void {
    this.frictionValue = friction;
  }

  /**
   * Every particle's velocity damping rate (ParticleOptions.damping), 1/s. Settable while the set lives: within
   * [0, 1000], as addParticles checks it, from the next step (as Body.setDamping). A snapshot restores into a World
   * whose set has the same rate.
   */
  get damping(): number {
    return this.dampingValue;
  }
  set damping(damping: number) {
    this.world.setParticleDamping(this, damping);
  }
  /** @internal */
  setDampingValue(damping: number): void {
    this.dampingValue = damping;
  }

  /** Particle `i`'s slot in the GPU body buffer (for custom shaders and ParticleMesh): stable for the set's life. */
  slot(i: number): number {
    return this.world.solver.particleBase + this.offset + i;
  }

  /**
   * x, y, z per particle as of the last readback that read particles (`await world.read()`
   * with no list, or `readbackEvery` tracking every body), or as added if none has since. A copy.
   */
  get positions(): Float32Array {
    return this.world.particleState(this, 'positions');
  }
  /** x, y, z per particle (m/s), as `positions`. */
  get velocities(): Float32Array {
    return this.world.particleState(this, 'velocities');
  }

  /**
   * Whether particle `i` is pinned (mass 0) by pin/unpin or by being added with mass 0. A pin
   * attachment (`world.attach(..., { stiffness: 'pin' })`) holds it at mass 0 as well, while it
   * lasts, without changing this.
   */
  isPinned(i: number): boolean {
    this.world.checkParticle(this, i, 'ParticleSet.isPinned');
    return this.pinned[i] === 1;
  }
  /** Hold particle `i` where it is (mass 0, velocity 0) from the next step. */
  pin(i: number): void {
    this.world.pinParticle(this, i, true);
  }
  /** Let particle `i` go with the mass it was added with (a particle added with mass 0 takes `mass`, kg). */
  unpin(i: number, mass?: number): void {
    this.world.pinParticle(this, i, false, mass);
  }

  /** Take the set out of the world, with its distance constraints and attachments. Its slots are reused by later sets. */
  remove(): void {
    if (!this.live) return;
    this.world.removeParticles(this);
  }
  /** @internal */
  markRemoved(): void {
    this.live = false;
  }
}

/** @internal An end as placed in the solver: a particle (set, index), a rigid body (anchor body-local), or the world (point). */
export type PlacedEnd = { set: ParticleSet; index: number } | { body: Body; anchor: Vec3 } | { point: Vec3 };

export class DistanceConstraints {
  readonly world: World;
  readonly count: number;
  readonly stiffness: number | 'hard';
  /** Each pair's rest length (m). */
  readonly rest: Float32Array;
  /** The strain limit ε (DistanceOptions.strainLimit; 0: none). */
  readonly strainLimit: number;
  /** Rayleigh damping β (s; DistanceOptions.damping; 0: none). */
  readonly damping: number;
  /** @internal Each pair's ends. */
  readonly ends: [PlacedEnd, PlacedEnd][];
  /** @internal Its place in the order joints, distance constraints and attachments were made (World.describe). */
  readonly made: number;
  /** @internal Solver slots once placed (empty until the next step). */
  slots: number[] = [];
  private state: 'held' | 'removed' = 'held';
  private on = true;

  /** @internal Made by World.addDistanceConstraints. */
  constructor(world: World, ends: [PlacedEnd, PlacedEnd][], stiffness: number | 'hard', rest: Float32Array, strainLimit = 0, damping = 0) {
    this.world = world;
    this.made = world.nextOrdinal();
    this.ends = ends;
    this.count = ends.length;
    this.stiffness = stiffness;
    this.rest = rest;
    this.strainLimit = strainLimit;
    this.damping = damping;
  }

  /** Still in the world (not removed, nor its particles or bodies). */
  get holding(): boolean {
    return this.state === 'held' && !this.world.isDestroyed;
  }
  /** Acting (holding and not disabled). */
  get enabled(): boolean {
    return this.holding && this.on;
  }
  /** Stop them acting (they stay in place, at no stiffness) or start them again, ramping afresh, from the next step. */
  setEnabled(enabled: boolean): void {
    if (typeof enabled !== 'boolean') throw new TypeError('DistanceConstraints.setEnabled: enabled must be boolean');
    this.world.enableDistances(this, enabled);
  }
  /** @internal */
  setOn(on: boolean): void {
    this.on = on;
  }
  /** Take them out of the world. */
  remove(): void {
    if (this.state !== 'held') return;
    this.world.removeDistances(this);
  }
  /** @internal */
  markRemoved(): void {
    this.state = 'removed';
  }
}

/**
 * Bending elements on a particle set (World.addBending, 2026-12-03, STE-3653 D3-4): one per hinge
 * (an interior edge of a triangle mesh), four particles each.
 */
export class BendingElements {
  readonly world: World;
  readonly set: ParticleSet;
  readonly count: number;
  /** k (N·m). */
  readonly stiffness: number;
  /** Rayleigh damping β (s; BendingOptions.damping; 0: none). */
  readonly damping: number;
  /** @internal Each element's particles in the set: the edge, then the two vertices opposite it (4 a hinge). */
  readonly quads: Uint32Array;
  /** Each element's cotangent weights (4 a hinge) and c = 3 / (A0 + A1), of the shape it was added in (BendingOptions.weights takes them). */
  readonly K: Float32Array;
  readonly c: Float32Array;
  /** @internal Solver slots once placed (empty until the next step). */
  slots: number[] = [];
  private state: 'held' | 'removed' = 'held';
  private on = true;

  /** @internal Made by World.addBending. */
  constructor(world: World, set: ParticleSet, quads: Uint32Array, K: Float32Array, c: Float32Array, stiffness: number, damping = 0) {
    this.world = world;
    this.set = set;
    this.quads = quads;
    this.count = quads.length / 4;
    this.K = K;
    this.c = c;
    this.stiffness = stiffness;
    this.damping = damping;
  }

  /** Still in the world (not removed, nor its particles). */
  get holding(): boolean {
    return this.state === 'held' && !this.world.isDestroyed;
  }
  /** Acting (holding and not disabled). */
  get enabled(): boolean {
    return this.holding && this.on;
  }
  /** Stop them acting (they stay in place, at no stiffness) or start them again, ramping afresh, from the next step. */
  setEnabled(enabled: boolean): void {
    if (typeof enabled !== 'boolean') throw new TypeError('BendingElements.setEnabled: enabled must be boolean');
    this.world.enableBending(this, enabled);
  }
  /** @internal */
  setOn(on: boolean): void {
    this.on = on;
  }
  /** Take them out of the world. */
  remove(): void {
    if (this.state !== 'held') return;
    this.world.removeBending(this);
  }
  /** @internal */
  markRemoved(): void {
    this.state = 'removed';
  }
}

/**
 * Cosserat rods on a particle set (World.addRods, 2026-12-08, STE-3657): one element per segment of each chain, each
 * with its frame (an orientation the solver updates in closed form after every iteration).
 */
export class RodElements {
  readonly world: World;
  readonly set: ParticleSet;
  /** Each chain's particles in the set, in order. */
  readonly chains: readonly Uint32Array[];
  /** Segments (elements) over all chains. */
  readonly count: number;
  readonly stretchShear: number;
  readonly bendTwist: number;
  readonly parent: Body | null;
  /** @internal Each segment's record as made (chainRest), chain after chain. */
  readonly rest: readonly RodSegmentRest[];
  /** @internal Solver slots once placed (empty until the next step), one per segment in `rest`'s order. */
  slots: number[] = [];
  private state: 'held' | 'removed' = 'held';
  private on = true;

  /** @internal Made by World.addRods. */
  constructor(world: World, set: ParticleSet, chains: Uint32Array[], rest: RodSegmentRest[], material: { stretchShear: number; bendTwist: number }, parent: Body | null) {
    this.world = world;
    this.set = set;
    this.chains = chains;
    this.rest = rest;
    this.count = rest.length;
    this.stretchShear = material.stretchShear;
    this.bendTwist = material.bendTwist;
    this.parent = parent;
  }

  /** Still in the world (not removed, nor its particles). */
  get holding(): boolean {
    return this.state === 'held' && !this.world.isDestroyed;
  }
  /** Acting (holding and not disabled). */
  get enabled(): boolean {
    return this.holding && this.on;
  }
  /** Stop them acting (their frames stay where they are) or start them again, from the next step. */
  setEnabled(enabled: boolean): void {
    if (typeof enabled !== 'boolean') throw new TypeError('RodElements.setEnabled: enabled must be boolean');
    this.world.enableRods(this, enabled);
  }
  /** @internal */
  setOn(on: boolean): void {
    this.on = on;
  }
  /** Take them out of the world. */
  remove(): void {
    if (this.state !== 'held') return;
    this.world.removeRods(this);
  }
  /** @internal */
  markRemoved(): void {
    this.state = 'removed';
  }
}

/**
 * Aerodynamic triangles (World.addAero, STE-3653 D3-5): each pushed by the World's wind with pressure
 * drag along its normal and skin friction along it, a third on each vertex.
 */
export class AeroElements {
  readonly world: World;
  readonly set: ParticleSet;
  readonly count: number;
  /** The scale on the wind's pressure coefficient. */
  readonly drag: number;
  /** @internal Each triangle's particles in the set (3 a triangle). */
  readonly triangles: Uint32Array;
  /** @internal Solver slots once placed (empty until the next step). */
  slots: number[] = [];
  private state: 'held' | 'removed' = 'held';
  private on = true;

  /** @internal Made by World.addAero. */
  constructor(world: World, set: ParticleSet, triangles: Uint32Array, drag: number) {
    this.world = world;
    this.set = set;
    this.triangles = triangles;
    this.count = triangles.length / 3;
    this.drag = drag;
  }

  /** Still in the world (not removed, nor its particles). */
  get holding(): boolean {
    return this.state === 'held' && !this.world.isDestroyed;
  }
  /** Acting (holding and not disabled). */
  get enabled(): boolean {
    return this.holding && this.on;
  }
  /** Stop them acting (they stay in place) or start them again, from the next step. */
  setEnabled(enabled: boolean): void {
    if (typeof enabled !== 'boolean') throw new TypeError('AeroElements.setEnabled: enabled must be boolean');
    this.world.enableAero(this, enabled);
  }
  /** @internal */
  setOn(on: boolean): void {
    this.on = on;
  }
  /** Take them out of the world. */
  remove(): void {
    if (this.state !== 'held') return;
    this.world.removeAero(this);
  }
  /** @internal */
  markRemoved(): void {
    this.state = 'removed';
  }
}

/**
 * Stable Neo-Hookean tetrahedra (World.addTets, STE-3658 D5 slice 2, docs/SOFT_BODY_DESIGN.md): each an
 * elastic energy on four particles whose rest shape is where they were when added.
 */
export class TetElements {
  readonly world: World;
  readonly set: ParticleSet;
  readonly count: number;
  private material: { youngs: number; poisson: number; mu: number; lambda: number; damping: number };
  /** @internal Each tet's particles in the set (4 a tet, positively oriented at rest). */
  readonly tets: Uint32Array;
  /** @internal Each tet's D_m⁻¹, row-major (9 a tet), rest edges X_l − X_0 (9 a tet) and rest volume V₀ (m³), as f32. */
  readonly inverse: Float32Array;
  readonly edges: Float32Array;
  readonly volume: Float32Array;
  /** Whether the body collides with other colliding tet bodies and self-colliding cloth (TetOptions.collide). */
  readonly collide: boolean;
  /** @internal Solver slots once placed (empty until the next step). */
  slots: number[] = [];
  private state: 'held' | 'removed' = 'held';
  private on = true;

  /** @internal Made by World.addTets. */
  constructor(world: World, set: ParticleSet, tets: Uint32Array, inverse: Float32Array, edges: Float32Array, volume: Float32Array, options: TetOptions, material: { mu: number; lambda: number }) {
    this.world = world;
    this.set = set;
    this.tets = tets;
    this.count = tets.length / 4;
    this.inverse = inverse;
    this.edges = edges;
    this.volume = volume;
    this.collide = options.collide ?? false;
    this.material = { youngs: options.youngs, poisson: options.poisson, mu: material.mu, lambda: material.lambda, damping: options.damping ?? 0 };
  }

  /** Young's modulus (Pa) and Poisson's ratio: as made, or as setMaterial last set them. */
  get youngs(): number {
    return this.material.youngs;
  }
  get poisson(): number {
    return this.material.poisson;
  }
  /** The energy's μ and λ (Pa): snhParameters(youngs, poisson). */
  get mu(): number {
    return this.material.mu;
  }
  get lambda(): number {
    return this.material.lambda;
  }
  /** Strain-rate damping β (s; TetOptions.damping; 0: none). */
  get damping(): number {
    return this.material.damping;
  }
  /**
   * Change the material of every tet here (2026-12-06, STE-3658), while the World runs: any of `youngs` (Pa),
   * `poisson` and `damping` (β, s), each checked as World.addTets checks it; one left out keeps its value. The tets
   * act with the new material from the next step; nothing else changes (rest shape, positions, velocities: a tet
   * holds no solver state), so tets set to a material step exactly as tets made with it would from the same state.
   * A β above 0 on a World with no damped tet yet compiles the damping variant at this call (once a World, as the
   * first damped addTets does: a pause of a shader compile); it stays compiled when β returns to 0. A throw changes
   * nothing. World.save's snapshot restores into a World whose tets have the same material.
   */
  setMaterial(material: { youngs?: number; poisson?: number; damping?: number }): void {
    this.world.setTetMaterial(this, material);
  }
  /** @internal */
  setMaterialValues(material: { youngs: number; poisson: number; mu: number; lambda: number; damping: number }): void {
    this.material = material;
  }

  /** Still in the world (not removed, nor its particles). */
  get holding(): boolean {
    return this.state === 'held' && !this.world.isDestroyed;
  }
  /** Acting (holding and not disabled). */
  get enabled(): boolean {
    return this.holding && this.on;
  }
  /** Stop them acting (they stay in place) or start them again, from the next step. */
  setEnabled(enabled: boolean): void {
    if (typeof enabled !== 'boolean') throw new TypeError('TetElements.setEnabled: enabled must be boolean');
    this.world.enableTets(this, enabled);
  }
  /** @internal */
  setOn(on: boolean): void {
    this.on = on;
  }
  /** Take them out of the world. */
  remove(): void {
    if (this.state !== 'held') return;
    this.world.removeTets(this);
  }
  /** @internal */
  markRemoved(): void {
    this.state = 'removed';
  }
}

export class Attachment {
  readonly world: World;
  readonly set: ParticleSet;
  /** The particle held (the first, for an attachment of several: `indices`). */
  readonly index: number;
  /** The particles held, in the order given (2026-12-03, D2-2: one for `attach(set, index, ...)`). */
  readonly indices: readonly number[];
  /** What it holds the particle to: a target, a rigid body, or (null) a point in the world or a skin (`skin`). */
  readonly to: Target | Body | null;
  /** The point held: in the target's or body's frame, or in the world (the first particle's, for several: `locals`); for a skin, where the blend put it when attached (world). */
  readonly local: Vec3;
  /** The points held, one per particle of `indices`. */
  readonly locals: readonly Vec3[];
  /** Its skin when it follows several targets (2026-12-03, D2-3; `to` is then null), else null. */
  readonly skin: AttachmentSkin | null;
  /** @internal The targets its influences use (each holds it, so removing any lets go). */
  readonly held: readonly Target[];
  readonly stiffness: number | 'hard' | 'pin';
  /** @internal Its place in the order joints, distance constraints and attachments were made (World.describe). */
  readonly made: number;
  /** @internal Solver joint slots, one per particle, once placed (none until the next step, and none for a pin). */
  slots: number[] = [];
  /** @internal Whether its pins are linked in the solver. */
  linked = false;
  private state: 'held' | 'removed' = 'held';

  /** @internal Made by World.attach. */
  constructor(world: World, set: ParticleSet, indices: readonly number[], to: Target | Body | null, locals: readonly Vec3[], stiffness: number | 'hard' | 'pin', skin: AttachmentSkin | null = null) {
    this.world = world;
    this.made = world.nextOrdinal();
    this.set = set;
    this.indices = Object.freeze([...indices]);
    this.index = indices[0];
    this.to = to;
    this.locals = Object.freeze(locals.map((l) => Object.freeze([...l]) as Vec3));
    this.local = [...this.locals[0]] as Vec3;
    this.stiffness = stiffness;
    this.skin = skin && Object.freeze({
      targets: Object.freeze([...skin.targets]),
      influences: Object.freeze(skin.influences.map((p) => Object.freeze(p.map((i) => Object.freeze({ target: i.target, weight: i.weight, local: Object.freeze([...i.local]) as Vec3 }))))),
    });
    this.held = Object.freeze(skin ? [...new Set(skin.influences.flatMap((p) => p.map((i) => skin.targets[i.target])))] : to instanceof Target ? [to] : []);
  }

  /** How many particles it holds. */
  get count(): number {
    return this.indices.length;
  }
  /** @internal Solver slot of its first particle's joint once placed (-1 until the next step, and for a pin). */
  get slot(): number {
    return this.slots[0] ?? -1;
  }

  get holding(): boolean {
    return this.state === 'held' && !this.world.isDestroyed;
  }
  /** Let go of the particle. */
  remove(): void {
    if (this.state !== 'held') return;
    this.world.removeAttachment(this);
  }
  /** @internal */
  markRemoved(): void {
    this.state = 'removed';
  }
}

export class Target {
  readonly world: World;
  /** Its record in the GPU targets buffer (world.solver.buffers().targets): stable for its life. */
  readonly index: number;
  /** The group it belongs to (World.addTargets), else null. A member is posed by its group alone. */
  readonly group: TargetGroup | null;
  /** @internal The pose last set (a member's is its group's). */
  private lastPose: { position: Vec3; rotation: Quat } | null;
  /** @internal The pose its GPU record holds when the next step starts (before the motion set this frame). */
  private steppedPose: { position: Vec3; rotation: Quat } | null;
  /** @internal Its place in its group. */
  private readonly slot: number;
  /** @internal Fixed bodies it drives, and their poses in its frame. */
  readonly drives = new Map<Body, { position: Vec3; rotation: Quat }>();
  /** @internal Attachments held to it. */
  readonly attachments = new Set<Attachment>();
  private live = true;

  /** @internal Made by World.addTarget, and World.addTargets (with `group`: its pose is the group's, so `pose` is null). */
  constructor(world: World, index: number, pose: { position: Vec3; rotation: Quat } | null, group: TargetGroup | null = null, slot = 0) {
    this.world = world;
    this.index = index;
    this.lastPose = pose;
    this.steppedPose = pose;
    this.group = group;
    this.slot = slot;
  }

  /** @internal The pose last set. */
  get pose(): { position: Vec3; rotation: Quat } {
    return this.group ? this.group.poseOf(this.slot, false) : this.lastPose!;
  }
  set pose(pose: { position: Vec3; rotation: Quat }) {
    this.lastPose = pose;
  }
  /** @internal The pose its GPU record holds when the next step starts (before the motion set this frame). */
  get stepped(): { position: Vec3; rotation: Quat } {
    return this.group ? this.group.poseOf(this.slot, true) : this.steppedPose!;
  }
  set stepped(pose: { position: Vec3; rotation: Quat }) {
    this.steppedPose = pose;
  }

  get alive(): boolean {
    return this.live && !this.world.isDestroyed;
  }
  /** As last set (never read back). */
  get position(): Vec3 {
    return [...this.pose.position];
  }
  get rotation(): Quat {
    return [...this.pose.rotation];
  }
  /** The fixed bodies it drives. */
  get driven(): Body[] {
    return [...this.drives.keys()];
  }

  /**
   * This frame's pose: the next `update`'s steps carry what it drives there from the last pose,
   * step by step. Call it once per frame (the last call before a step wins). `teleport`: a real
   * discontinuity (a respawn), not motion: driven bodies are set there at rest, and attached
   * particles are pulled across the jump over a few steps rather than in one. A member of a target
   * group is set through its group (TargetGroup.setPoses / setMatrices) and refuses this.
   */
  set(pose: TargetPose, options: { teleport?: boolean } = {}): void {
    this.world.setTarget(this, pose, options.teleport === true);
  }

  /**
   * Drive a fixed body from the next step: each step it is given the velocity that takes it onto
   * the target's pose times `offset` (its pose in the target's frame; default the target's own),
   * so what it touches is pushed and carried, as by Body.moveTo. A body made dynamic is left alone
   * until it is fixed again. A body has one target.
   */
  drive(body: Body, offset: { position?: Vec3; rotation?: Quat } = {}): void {
    this.world.driveBody(this, body, offset);
  }
  /** Stop driving the body; it stops where the last step left it. */
  release(body: Body): void {
    this.world.releaseBody(this, body);
  }

  /** Take it out of the world: its attachments go, and the bodies it drives stop where they are. Its record is reused by later targets. A member of a group is removed with its group. */
  remove(): void {
    if (!this.live) return;
    this.world.removeTarget(this);
  }
  /** @internal */
  markRemoved(): void {
    this.live = false;
  }
}

/**
 * A run of contiguous target records made together (World.addTargets), posed with one call a
 * frame: `setPoses` or `setMatrices` (one validation loop over typed arrays, no allocation per
 * target) and one buffer upload of the whole run at the next step. Its members are ordinary
 * `Target`s for `attach` and `drive`, but they take their poses from the group only.
 */
export class TargetGroup {
  readonly world: World;
  /** The record of its first member; the members' records follow it. */
  readonly first: number;
  readonly count: number;
  /** @internal Its members, in order. */
  readonly members: Target[] = [];
  /** @internal The poses last set, 7 per member (position xyz, normalised rotation xyzw). */
  readonly poses: Float64Array;
  /** @internal The poses its records hold as the next step starts (those last written). */
  readonly written: Float64Array;
  /** @internal A call's poses are packed here first, so a refused call changes nothing. */
  readonly scratch: Float64Array;
  /** @internal Set since the last step, a teleport among them. */
  dirty = false;
  teleport = false;
  /** @internal The poses it was made with, until the first step places them (by a jump). */
  placement: Float64Array | null;
  /** @internal Written in the frame last begun, and so held still by the next step unless set again. */
  framed = false;
  settle = false;
  private live = true;

  /** @internal Made by World.addTargets. */
  constructor(world: World, first: number, count: number, poses: Float64Array) {
    this.world = world;
    this.first = first;
    this.count = count;
    this.poses = poses;
    this.written = poses.slice();
    this.scratch = new Float64Array(poses.length);
    this.placement = poses.slice();
  }

  get alive(): boolean {
    return this.live && !this.world.isDestroyed;
  }

  /** @internal Member `slot`'s pose as last set (or, `written`, as last written). */
  poseOf(slot: number, written: boolean): { position: Vec3; rotation: Quat } {
    const a = written ? this.written : this.poses;
    const o = 7 * slot;
    return { position: [a[o], a[o + 1], a[o + 2]], rotation: [a[o + 3], a[o + 4], a[o + 5], a[o + 6]] };
  }

  /** Member `i` (0 to count - 1). */
  target(i: number): Target {
    if (!(Number.isInteger(i) && i >= 0 && i < this.count)) throw new RangeError(`TargetGroup.target: no member ${i} (${this.count} targets)`);
    return this.members[i];
  }
  /** The members, in order. */
  get targets(): Target[] {
    return [...this.members];
  }

  /**
   * This frame's poses: 7 numbers per member (position xyz, rotation xyzw, normalised), `count`
   * members long; the next `update`'s steps move what the members hold and drive from the last
   * poses to these, as Target.set does. All or nothing: a pose that is not finite f32, or a zero
   * quaternion, throws and changes nothing. `teleport` jumps every member (a respawn); the flag of
   * several calls before a step is their OR. One upload of the whole run at the next step.
   */
  setPoses(poses: ArrayLike<number>, options: { teleport?: boolean } = {}): void {
    this.world.setTargetGroup(this, poses, options.teleport === true, false);
  }

  /**
   * This frame's poses from world matrices: 16 numbers per member, column-major 4x4 (a Three.js
   * `Object3D.matrixWorld.elements`, or `Skeleton.bones[i].matrixWorld`, `count` of them in a
   * row). The position is elements 12 to 14 and the rotation that of the upper 3x3 with each
   * column divided by its length: a uniform scale is dropped (a target has none: what it holds is
   * given in world units), a non-uniform scale, a skew, a zero column or a mirror throws. The last
   * row is not read. Otherwise as setPoses.
   */
  setMatrices(matrices: ArrayLike<number>, options: { teleport?: boolean } = {}): void {
    this.world.setTargetGroup(this, matrices, options.teleport === true, true);
  }

  /** Take every member out of the world (as Target.remove does each): their attachments go, the bodies they drive stop where they are, and their records are reused by later targets. */
  remove(): void {
    if (!this.live) return;
    this.world.removeTargetGroup(this);
  }
  /** @internal */
  markRemoved(): void {
    this.live = false;
  }
}
