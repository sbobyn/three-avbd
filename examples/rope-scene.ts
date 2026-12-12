// The rope page's scene (STE-3785), apart from its drawing so the GPU test runs the same World setup
// (tests-gpu/rope-scene.gpu.test.ts): one long rope tied to a heavy crate, a beam on two legs, a post and
// the ground. The rope is a chain of particles joined by strain-limited distance constraints (the rope
// field's build, tests-gpu/rope-field.gpu.test.ts); the crate is a dynamic box and the rope's first
// particle is hard-attached to it (World.attach to a body). The pointer holds a particle through a hard
// attachment to a Target (World.addTarget, World.attach), moved each frame; letting go removes the
// attachment, so the rope keeps its speed and can be thrown. Public API only (three-avbd).
//
// What the library has for a rope today (docs/RODS_DESIGN.md §1 and §3): particles with distance rows, or
// rigid capsules joined by ball joints. Neither has bending stiffness or twist through the public API, and hung
// at rest the two are the same rope (RODS_DESIGN §1). This first version has one method, particles: a capsule
// chain would need its own hold for the pointer (World.attach takes particles; a rigid segment needs a driven
// fixed body and a joint) and its own checks, and is left for later. Spheres of half a segment's length touch
// along the rope, so there is no gap for the beam, the post or another part of the rope (World.setSelfCollision)
// to slip through.
//
// Settings chosen by a probe of the GPU test's cases before it was written (its header gives the numbers): the
// post's size and friction (POST) and the particle iterations (WORLD).

import type { Attachment, Body, DistanceConstraints, DistanceOptions, ParticleSet, Target, Vec3, World } from 'three-avbd';

/** The rope: segments of `segment` m, `density` kg/m, spheres of `radius` (half a segment: they touch), `friction`. */
export const ROPE = { segment: 0.05, radius: 0.025, density: 0.1, friction: 0.5 } as const;
/** The constraints: ramped to `stiffness` N/m, with a one-sided limit past `strainLimit` of the rest length. */
export const LINK = { stiffness: 2e4, strainLimit: 0.01 } as const;
/** The segment-count control: its choices and where the page starts. */
export const SEGMENTS = { choices: [60, 120, 240] as readonly number[], start: 120 } as const;
/** The crate's mass as a multiple of the rope's: the mass-ratio control's choices and where the page starts. */
export const RATIOS = { choices: [10, 100, 1000] as readonly number[], start: 100 } as const;
/** The crate: a box of `size` m, its friction on the ground. */
export const CRATE = { size: 0.5, friction: 0.5, x: -2.2 } as const;
/** The beam: a capsule along z at `height` (its axis), `radius`, `halfLength`, at `x`; on two box legs. */
export const BEAM = { x: 0.9, height: 2, radius: 0.06, halfLength: 1.65, leg: 0.1, friction: 0.4 } as const;
/**
 * The post: an upright capsule of `radius` and `height` (its top's height, ground at 0) at x, z. First 8 cm at
 * friction 0.4: a rope pulled half round it cut through, because its friction multiplies the pull the hand
 * needs (the capstan effect, about 4 times at 180°) past what 30 particle iterations hold. 12 cm at 0.25 holds
 * with the 100× crate (tests-gpu/rope-scene.gpu.test.ts).
 */
export const POST = { x: 2.3, z: -0.9, radius: 0.12, height: 1.1, friction: 0.25 } as const;
/** The rope is laid on the ground in lanes along x of at most this length (m), `lane` m apart in z. */
export const LAY = { length: 4, lane: 0.3 } as const;
/**
 * Two steps per 60 Hz frame. The particle solve runs `particleIterations` (the rope carries a load many times
 * its own weight, and load travels a few segments an iteration: RODS_DESIGN §1); the crate and ground run
 * `iterations`. Particles rest a tenth of their radius into a shape (particleMarginFraction), contacts with
 * fixed shapes are made `particleContactDistance` ahead (a thrown rope's travel in a step), and fast particle
 * pairs get speculative contacts (particleCcd).
 */
export const WORLD = {
  dt: 1 / 120,
  iterations: 10,
  particleIterations: 30,
  particleMarginFraction: 0.1,
  particleContactDistance: 0.05,
  particleCcd: true,
  maxBodies: 16,
  maxTargets: 1,
} as const;
/** The rope's velocity damping rate (1/s): enough that a swing dies in seconds, not minutes. */
export const DAMPING = 0.3;

export const worldOptions = (segments: number) => ({ ...WORLD, maxParticles: segments + 1 }) as const;

export const ropeLength = (segments: number) => segments * ROPE.segment;
export const ropeMass = (segments: number) => ropeLength(segments) * ROPE.density;

/** Where the rope is tied on the crate, in the crate's frame: just outside the middle of its +x face. */
export const TIE: Vec3 = [CRATE.size / 2 + ROPE.radius, 0, 0];

/**
 * The page's starting layout: `n` + 1 points from the crate's tie along the ground, in lanes of LAY.length
 * along x joined by half circles, each lane LAY.lane further in +z. Exactly `ROPE.segment` apart along the path
 * except across a turn, where the chord is a little shorter.
 */
export function layOnGround(segments: number): Vec3[] {
  const start: Vec3 = [CRATE.x + TIE[0], ROPE.radius, 0];
  const r = LAY.lane / 2;
  const straight = LAY.length;
  const turn = Math.PI * r;
  const period = straight + turn;
  const points: Vec3[] = [];
  for (let i = 0; i <= segments; i++) {
    const s = i * ROPE.segment;
    const k = Math.floor(s / period); // lane
    const u = s - k * period;
    const dir = k % 2 === 0 ? 1 : -1;
    const x0 = k % 2 === 0 ? start[0] : start[0] + straight;
    const z0 = k * LAY.lane;
    if (u <= straight) points.push([x0 + dir * u, start[1], z0]);
    else {
      const a = (u - straight) / r; // 0 to π
      const cx = x0 + dir * straight;
      points.push([cx + dir * r * Math.sin(a), start[1], z0 + r - r * Math.cos(a)]);
    }
  }
  return points;
}

export interface RopeScene {
  segments: number;
  set: ParticleSet;
  links: DistanceConstraints;
  crate: Body;
  /** The rope's first particle tied to the crate (null when built untied). */
  tie: Attachment | null;
  ground: Body;
  beam: Body;
  legs: Body[];
  post: Body;
  /** The pointer's target, and the attachment holding a particle to it (null while nothing is held). */
  hand: Target;
  held: { index: number; attachment: Attachment } | null;
  /** Hold particle `index` where it is now (the World's last readback): the hand jumps there first. */
  grab(index: number, at: Vec3): void;
  /** Move the hand for the frame about to be stepped. */
  moveHand(to: Vec3): void;
  /** Let go: the rope keeps its speed. */
  release(): void;
  /** Rope particles collide with each other (World.setSelfCollision), from the next step. */
  selfContact: boolean;
}

export interface RopeOptions {
  overGuide?: boolean;
  segments?: number;
  /** The crate's mass over the rope's. */
  ratio?: number;
  selfContact?: boolean;
  /** The rope's starting points (segments + 1), its first at the crate's tie. Default layOnGround. */
  path?: readonly Vec3[];
  /** The crate's centre. Default on the ground at CRATE.x. */
  crateAt?: Vec3;
  /** The rope's velocity damping rate (1/s). Default DAMPING. */
  damping?: number;
  /** Tie the rope's first particle to the crate. Default true (the GPU test hangs its own weights). */
  tied?: boolean;
  /** The links' options. Default LINK (ramped, strain-limited). */
  link?: DistanceOptions;
}

/** Build the scene in `world` (made with worldOptions(segments)). */
export function buildRope(world: World, options: RopeOptions = {}): RopeScene {
  const segments = options.segments ?? SEGMENTS.start;
  const ratio = options.ratio ?? RATIOS.start;
  const n = segments + 1;
  const path = options.path ?? layOnGround(segments);
  if (path.length !== n) throw new RangeError(`buildRope: path has ${path.length} points, not ${n}`);

  const ground = world.addBox({ size: [12, 1, 12], position: [0, -0.5, 0], fixed: true, friction: 0.6 })!;
  // The beam along z on two legs, the legs' tops under the beam's ends
  const beam = world.addCapsule({ position: [BEAM.x, BEAM.height, 0], rotation: [Math.SQRT1_2, 0, 0, Math.SQRT1_2], radius: BEAM.radius, halfLength: BEAM.halfLength, fixed: true, friction: options.overGuide ? 0.02 : BEAM.friction })!;
  const legs = [-1, 1].map((side) => world.addBox({
    size: [BEAM.leg, BEAM.height, BEAM.leg], position: [BEAM.x, BEAM.height / 2, side * (BEAM.halfLength + BEAM.radius + BEAM.leg / 2)], fixed: true, friction: BEAM.friction,
  })!);
  const postHalf = (POST.height - POST.radius) / 2;
  const post = world.addCapsule({ position: [POST.x, postHalf, POST.z], radius: POST.radius, halfLength: postHalf, fixed: true, friction: POST.friction })!;
  const crateMass = ratio * ropeMass(segments);
  const crateAt = options.crateAt ?? [CRATE.x, CRATE.size / 2, 0];
  const crate = world.addBox({ size: [CRATE.size, CRATE.size, CRATE.size], position: crateAt, rotation: options.overGuide ? [0, 0, Math.SQRT1_2, Math.SQRT1_2] : undefined, density: crateMass / CRATE.size ** 3, friction: CRATE.friction });
  if (!ground || !beam || !post || !crate || legs.some((l) => !l)) throw new Error('buildRope: the World has no room for the scene');

  const positions = new Float32Array(3 * n);
  path.forEach((p, i) => positions.set(p, 3 * i));
  const pairs = new Uint32Array(2 * segments);
  for (let i = 0; i < segments; i++) pairs.set([i, i + 1], 2 * i);
  const set = world.addParticles({ positions, mass: ROPE.density * ROPE.segment, radius: ROPE.radius, friction: ROPE.friction, damping: options.damping ?? DAMPING });
  if (!set) throw new Error('buildRope: the World has no room for the rope');
  const links = world.addDistanceConstraints(set, pairs, { ...(options.link ?? LINK), rest: ROPE.segment });
  const tie = options.tied === false ? null : world.attach(set, 0, crate, { local: TIE });
  const hand = world.addTarget({ position: path[n - 1] });
  if (!hand) throw new Error('buildRope: the World has no room for the hand');

  let selfContact = false;
  const scene: RopeScene = {
    segments, set, links, crate, tie, ground, beam, legs, post, hand, held: null,
    grab(index, at) {
      scene.release();
      hand.set({ position: at }, { teleport: true });
      // Where the particle is now in the hand's frame: the hand is there, so a zero offset
      scene.held = { index, attachment: world.attach(set, index, hand, { local: [0, 0, 0] }) };
    },
    moveHand(to) {
      hand.set({ position: to });
    },
    release() {
      if (!scene.held) return;
      scene.held.attachment.remove();
      scene.held = null;
    },
    get selfContact() {
      return selfContact;
    },
    set selfContact(on: boolean) {
      selfContact = on;
      world.setSelfCollision(set, on);
    },
  };
  if (options.selfContact) scene.selfContact = true;
  return scene;
}

/** A low-friction fixed guide, not a powered winch. Lay the short rope over
 * the top tangent, leaving a hanging tail for a downward pull. */
export function overBeam() {
  const r = BEAM.radius + ROPE.radius + .003;
  const tieY = CRATE.size + ROPE.radius;
  const bend = .14;
  const span = .6, rise = BEAM.height - tieY;
  const lead = Math.sqrt(span ** 2 + rise ** 2 - r ** 2);
  const angle = Math.atan2(rise, span) + Math.atan2(r, lead);
  const arc = angle + Math.PI / 2;
  const path: Vec3[] = [];
  for (let i = 0; i <= 60; i++) {
    let s = i * ROPE.segment;
    if (s <= lead) { path.push([BEAM.x - span + s * Math.cos(angle), tieY + s * Math.sin(angle), 0]); continue; }
    s -= lead;
    if (s <= arc * r) {
      path.push([BEAM.x - r * Math.sin(angle - s / r), BEAM.height + r * Math.cos(angle - s / r), 0]);
      continue;
    }
    s -= arc * r;
    const x = BEAM.x + r, drop = BEAM.height - ROPE.radius - bend;
    if (s <= drop) { path.push([x, BEAM.height - s, 0]); continue; }
    s -= drop;
    const a = Math.min(Math.PI / 2, s / bend);
    path.push([x + bend * (1 - Math.cos(a)) + Math.max(0, s - bend * a), ROPE.radius + bend * (1 - Math.sin(a)), 0]);
  }
  return { path, crateAt: [BEAM.x - span, CRATE.size / 2, 0] as Vec3, overGuide: true };
}
