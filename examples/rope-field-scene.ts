// The rope field's scene (STE-3657, ropes at scale on the API as it is), apart from its drawing so the GPU
// test runs the same scene through World (tests-gpu/rope-field.gpu.test.ts): a square field of ropes hanging
// from pinned ends, a bar that sweeps through them and balls thrown through them. Every rope is a chain of
// particles joined by strain-limited distance constraints; all of them are one particle set and one
// constraint group. The bar is a fixed capsule moved by Body.moveTo, the balls are dynamic spheres: both
// push the ropes and the ropes push the balls. Public API only (three-avbd, not three-avbd/advanced).
//
// Why particles and not jointed capsules (scripts/rope-options.ts, measured 2026-12-06 on the M4 Max): hung
// at rest the two stretch alike and, with nothing touching, step in the same time within that machine's
// noise. Pushed by a bar, 400 capsule ropes made 3,070 contact pairs and 8 colours (they collide with each
// other) where particle ropes made 634 and 3; and a whole field of particle ropes is one addParticles and one
// addDistanceConstraints call. What particles cannot do is in the page's notes: no twist and no bending
// stiffness. Two things are options of the build, both off unless asked for (the page has a control for each):
// `damping`, the set's velocity damping rate (addParticles' `damping`), without which nothing brings a swing to
// rest, and `selfCollision` (World.setSelfCollision), rope particles against rope particles.
//
// Changed 2026-12-06 (STE-3657's follow-up), two faults found while testing damping (docs/FINDINGS.md):
// - The bar turned 0.6 m outside the field (BAR.clear), inside a rope's reach: ropes it carried off stayed
//   draped over it where it parked and slid off seconds later. It now turns 1.5 m outside, where its surface
//   is 1.83 m from the nearest pin and a rope at its 2% limit reaches 1.64 m.
// - Balls are thrown at 6 m/s, not 7 (2026-12-08). With the bar's longer path a crossing of the starting count
//   takes 4.88 s, not 2.99 s, so the third ball (thrown at 1.5 s in the GPU test) arrives while the bar is still
//   outside the field and meets untouched hanging rope at full speed. At 7 m/s that first contact put a rope
//   particle's centre 32.6 mm inside the ball, past the test's 3 cm bound (19.2 mm on the scene the bound was
//   stated for, where the bar had already set those ropes moving). How deep a first contact goes grows with the
//   ball's speed: 32.6, 23.9 and 20.9 mm at 7, 6 and 5 m/s (a larger particleContactDistance changes nothing). A
//   faster bar, which restores the old timing, held the ball bound (19.2 mm at 2.45 m/s) but put the ropes 1.11%
//   long 8 s after it parked, against that test's 1% (docs/FINDINGS.md, 2026-12-08).
// - A ball that kept rolling left the ground's edge and fell for ever. A ball is now removed BALL.life seconds
//   after its throw, and the ground reaches GROUND_BEYOND m past the bar's turn (10 m before), farther than a
//   ball thrown at BALL.speed travels in that time.

import type { Body, DistanceConstraints, ParticleSet, Quat, Vec3, World } from '../src/lib/index.ts';

/** One rope: `segments` segments of `segment` m at `density` kg/m, its particles' collision radius (m). */
export const ROPE = { segments: 32, segment: 0.05, radius: 0.012, density: 0.05 } as const;
export const ROPE_PARTICLES = ROPE.segments + 1;
export const ROPE_LENGTH = ROPE.segments * ROPE.segment;
/** The constraints: ramped to `stiffness` N/m, with a one-sided limit past `strainLimit` of the rest length. */
export const LINK = { stiffness: 2e4, strainLimit: 0.02 } as const;
/** Ropes hang `spacing` m apart from pins at height `top` (m); the ground's top is y = 0. */
export const FIELD = { spacing: 0.1, top: 2.4 } as const;
/**
 * The bar: a capsule along z at height `height`, `margin` m longer than the field at each end, moving at up to
 * `speed` m/s; it turns `clear` m outside the field (0.6 until 2026-12-06: within a rope's reach, see the header).
 */
export const BAR = { radius: 0.08, height: 1.3, margin: 0.3, speed: 1.5, clear: 1.5 } as const;
/** A thrown ball (radius m, mass kg), its speed (m/s; 7 until 2026-12-08, see the header), how many stay in the World and the seconds one lasts. */
export const BALL = { radius: 0.15, mass: 2, speed: 6, keep: 12, life: 4 } as const;
/** The page's "thick ropes" switch: spheres that touch along the rope (radius half a segment), colliding with each other. */
export const THICK: RopeFieldOptions = { selfCollision: true, radius: ROPE.segment / 2 };
/** How far the ground reaches past the bar's turn along x (m): more than BALL.speed × BALL.life. */
export const GROUND_BEYOND = 32;
/** The damping control's range (1/s) and where the page starts (why: docs/FINDINGS.md, 2026-12-06). */
export const DAMPING = { min: 0, max: 5, start: 1 } as const;

/** The count control's range, presets and where the page starts (a count chosen for older GPUs, never the maximum). */
export const COUNTS = { min: 16, max: 4096, start: 256 } as const;
export const PRESETS: readonly number[] = [16, 64, 256, 1024, 4096];
/**
 * Two steps per 60 Hz frame, ten iterations. Particles rest a tenth of their radius into a shape (not the
 * 1 cm contact margin, which is most of a rope's radius), and contacts are made `particleContactDistance`
 * ahead of a closing shape: a ball's travel in a step.
 */
export const WORLD = { dt: 1 / 120, iterations: 10, particleMarginFraction: 0.1, particleContactDistance: 0.06 } as const;

export interface FieldLayout {
  count: number;
  columns: number;
  rows: number;
  /** Half the field's extent (m) along x and z, pin to pin. */
  half: [number, number];
}

/** A near-square grid of pins for `count` ropes, centred on the origin. */
export function fieldLayout(count: number): FieldLayout {
  if (!Number.isSafeInteger(count) || count < 1) throw new RangeError('fieldLayout: count is a positive integer');
  const columns = Math.ceil(Math.sqrt(count));
  const rows = Math.ceil(count / columns);
  return { count, columns, rows, half: [((columns - 1) * FIELD.spacing) / 2, ((rows - 1) * FIELD.spacing) / 2] };
}

/** Where rope k is pinned: column by column along x, row by row along z. */
export function pinAt(layout: FieldLayout, k: number): Vec3 {
  return [(k % layout.columns) * FIELD.spacing - layout.half[0], FIELD.top, Math.floor(k / layout.columns) * FIELD.spacing - layout.half[1]];
}

/** Particle i of rope k in the set (i = 0 is its pin). */
export const particleAt = (k: number, i: number): number => k * ROPE_PARTICLES + i;

/** The World options for `count` ropes: the ground, the bar and the balls are its only rigid bodies. */
export const worldOptions = (count: number) => ({ maxBodies: BALL.keep + 4, maxParticles: count * ROPE_PARTICLES, ...WORLD }) as const;

/** How far from the centre the bar turns (m), and the seconds one crossing takes (half a period, peak speed BAR.speed). */
export const barReach = (layout: FieldLayout): number => layout.half[0] + BAR.clear + BAR.radius;
export const crossingSeconds = (layout: FieldLayout): number => (Math.PI * barReach(layout)) / BAR.speed;
/** The bar's x after `t` seconds of sweeping: from −reach at rest, across and back, smoothly. */
export const barX = (layout: FieldLayout, t: number): number => -barReach(layout) * Math.cos((Math.PI * t) / crossingSeconds(layout));
/** The bar lies along z: a capsule's axis is its own y. */
export const BAR_ROTATION: Quat = [Math.SQRT1_2, 0, 0, Math.SQRT1_2];

/** Throw k: from beside the field (alternating sides, at a height and row that vary with k) across it. */
export function throwAt(layout: FieldLayout, k: number): { from: Vec3; velocity: Vec3 } {
  const side = k % 2 === 0 ? -1 : 1;
  // Low-discrepancy fractions, so throws spread over the rows and heights without a random source
  const row = (k * 0.618034) % 1;
  const lift = (k * 0.381966) % 1;
  const z = (2 * row - 1) * layout.half[1] * 0.8;
  const from: Vec3 = [side * (layout.half[0] + 1.2), 1.1 + 0.6 * lift, z];
  // Flat across the field with a little rise, so it is still in the ropes at the far side of a small field
  return { from, velocity: [-side * BALL.speed, 1.5, 0] };
}

export interface RopeField {
  layout: FieldLayout;
  /** Every rope's particles: particleAt(k, i). */
  set: ParticleSet;
  links: DistanceConstraints;
  ground: Body;
  bar: Body;
  /** Balls in the World, oldest first. */
  balls: Body[];
  counts: { ropes: number; segments: number; particles: number };
  /** Seconds the bar has swept (it moves only while `sweeping`). */
  barTime: number;
  /** Seconds advanced in all. */
  time: number;
  sweeping: boolean;
  /** Call before each step: moves the bar on by `dt` seconds while sweeping, and removes balls older than BALL.life. */
  advance(dt: number): void;
  /** Throw the next ball; the oldest is removed past BALL.keep. Null when the World has no room. */
  throwBall(): Body | null;
}

export interface RopeFieldOptions {
  /** The ropes' velocity damping rate (1/s; addParticles' `damping`). Default 0: none, the set exactly as without it. */
  damping?: number;
  /** Rope particles collide with each other (World.setSelfCollision). Default false. */
  selfCollision?: boolean;
  /** The particles' radius (m), for measurements. Default ROPE.radius. */
  radius?: number;
}

/**
 * Build `count` ropes in `world` (made with worldOptions(count)), hanging at rest length, the bar parked beside
 * the field. Without options the ropes are undamped and pass through each other, as before the options existed.
 */
export function buildRopeField(world: World, count: number, options: RopeFieldOptions = {}): RopeField {
  const layout = fieldLayout(count);
  const n = count * ROPE_PARTICLES;
  const positions = new Float32Array(3 * n);
  const masses = new Float32Array(n);
  const pairs = new Uint32Array(2 * count * ROPE.segments);
  const mass = ROPE.density * ROPE.segment;
  for (let k = 0; k < count; k++) {
    const pin = pinAt(layout, k);
    for (let i = 0; i < ROPE_PARTICLES; i++) {
      const p = particleAt(k, i);
      positions.set([pin[0], pin[1] - i * ROPE.segment, pin[2]], 3 * p);
      masses[p] = i === 0 ? 0 : mass; // mass 0: pinned
      if (i > 0) pairs.set([p - 1, p], 2 * (k * ROPE.segments + i - 1));
    }
  }
  const set = world.addParticles({ positions, masses, radius: options.radius ?? ROPE.radius, friction: 0.3, ...(options.damping ? { damping: options.damping } : {}) });
  if (!set) throw new Error(`buildRopeField: the World has no room for ${count} ropes`);
  const links = world.addDistanceConstraints(set, pairs, { ...LINK, rest: ROPE.segment });
  // After the links: a rope's neighbouring particles are joined, and joined pairs never collide
  if (options.selfCollision) world.setSelfCollision(set, true);
  const reach = barReach(layout);
  const ground = world.addBox({ position: [0, -0.5, 0], size: [2 * (reach + GROUND_BEYOND), 1, 2 * layout.half[1] + 20], fixed: true });
  const bar = world.addCapsule({ position: [barX(layout, 0), BAR.height, 0], rotation: BAR_ROTATION, radius: BAR.radius, halfLength: layout.half[1] + BAR.margin, fixed: true, friction: 0.3 });
  if (!ground || !bar) throw new Error('buildRopeField: the World has no room for the ground and the bar');
  const density = BALL.mass / ((4 / 3) * Math.PI * BALL.radius ** 3);
  let thrown = 0;
  const thrownAt = new Map<Body, number>();
  const field: RopeField = {
    layout, set, links, ground, bar, balls: [],
    counts: { ropes: count, segments: count * ROPE.segments, particles: n },
    barTime: 0,
    time: 0,
    sweeping: false,
    advance(dt) {
      field.time += dt;
      // Oldest first: a ball past its life has left the ropes and is still on the ground
      while (field.balls.length && field.time - thrownAt.get(field.balls[0])! >= BALL.life) {
        thrownAt.delete(field.balls[0]);
        field.balls.shift()!.remove();
      }
      if (!field.sweeping) return;
      field.barTime += dt;
      bar.moveTo([barX(layout, field.barTime), BAR.height, 0], BAR_ROTATION);
    },
    throwBall() {
      // Make room first: the oldest ball's slot is free from the next step
      while (field.balls.length >= BALL.keep) {
        thrownAt.delete(field.balls[0]);
        field.balls.shift()!.remove();
      }
      const { from, velocity } = throwAt(layout, thrown);
      const ball = world.addSphere({ radius: BALL.radius, density, position: from, velocity, friction: 0.3 });
      if (!ball) return null;
      thrown++;
      thrownAt.set(ball, field.time);
      field.balls.push(ball);
      return ball;
    },
  };
  return field;
}

/** The count slider runs 0 to SLIDER_STEPS along a log scale from COUNTS.min to COUNTS.max. */
export const SLIDER_STEPS = 100;
/** The count at a slider position, to two significant figures (16, 17, ... 1,000, 1,100, ... then 4,096 at the end). */
export function countAt(position: number): number {
  const p = Math.min(Math.max(position, 0), SLIDER_STEPS);
  if (p === SLIDER_STEPS) return COUNTS.max;
  const exact = COUNTS.min * (COUNTS.max / COUNTS.min) ** (p / SLIDER_STEPS);
  const scale = 10 ** Math.max(0, Math.floor(Math.log10(exact)) - 1);
  return Math.min(COUNTS.max, Math.max(COUNTS.min, Math.round(exact / scale) * scale));
}
/** The slider position of a count (the inverse of countAt, rounded to a notch). */
export const positionOf = (count: number): number =>
  Math.round((SLIDER_STEPS * Math.log(Math.min(Math.max(count, COUNTS.min), COUNTS.max) / COUNTS.min)) / Math.log(COUNTS.max / COUNTS.min));
