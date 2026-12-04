// The scale showcase's scene, apart from its drawing so the GPU tests run the same scene through
// World (tests-gpu/showcase-scale.gpu.test.ts): a walled arena into which boxes and spheres are
// poured as a loose lattice, and heavy balls to fire through the pile. The arena grows with the
// count so the pile is always about as wide as it is tall, whatever the slider says. Public API
// only (three-avbd, not three-avbd/advanced).

import type { Body, Vec3, World } from '../src/lib/index.ts';

/** The slider's range and where it starts (a count safe on old GPUs; never the maximum). */
export const COUNTS = { min: 1_000, max: 500_000, start: 20_000 } as const;
/** The preset buttons. */
export const PRESETS: readonly number[] = [1_000, 5_000, 20_000, 50_000, 100_000, 250_000, 500_000];
/** One step of 1/60 s, four solver iterations: the paper's setting for large scenes (docs/API.md, Choosing settings). */
export const WORLD = { dt: 1 / 60, iterations: 4 } as const;
/**
 * Contact storage to start with, per body slot (WorldOptions.storage.perBody, STE-3699). The settled pile needs about
 * 2.7 manifolds and 3.8 contacts a body, past the 1 and 4 adaptive storage starts with; growing them from readbacks
 * held the pour (321 of its first 600 steps at 10,000 bodies, 100 steps between yields), and with these none is held.
 * The page's World takes it; worldOptions leaves it out, so the GPU tests' Worlds keep the default (docs/FINDINGS.md).
 */
export const STORAGE = { growth: 'adaptive', perBody: { manifolds: 4, contacts: 6 } } as const;
/** Bodies in the lattice are this far apart (m): boxes about 0.5 m a side, spheres 0.55 m across, so the pile is loose until it lands. */
export const PITCH = 0.8;
/** Box edges 0.4 to 0.6 m; sphere radius. */
export const SIZES = { boxMin: 0.4, boxMax: 0.6, sphereRadius: 0.275 } as const;
/** Pile bodies: density kg/m³ and friction. */
export const PILE = { density: 1, friction: 0.5 } as const;
/** The fired balls: radius (m), density (kg/m³), speed (m/s), and how many stay (the oldest goes). A ball is hundreds of times heavier than a box. */
export const BALL = { radius: 1, density: 20, speed: 28, keep: 8 } as const;
/** The floor and walls: slab thickness (m). */
const SLAB = 2;
/** Bodies besides the pile: the floor, four walls and the fired balls. */
export const EXTRA_BODIES = 5 + BALL.keep;
/** Bytes of one body's record in the solver's buffer (docs/API.md, Choosing settings). */
export const BODY_BYTES = 160;

export interface ScaleLayout {
  /** Pile bodies. */
  count: number;
  /** Lattice columns along x and z, and layers up. */
  columns: number;
  layers: number;
  /** The arena inside the walls: half-width (m) in x and z, wall height (m), and the lattice's height (m). */
  half: number;
  wallHeight: number;
  latticeHeight: number;
}

/** The arena and lattice for `count` bodies: about three times as wide as the lattice is tall. */
export function scaleLayout(count: number): ScaleLayout {
  if (!Number.isSafeInteger(count) || count < 1) throw new Error('scaleLayout: count must be a positive integer');
  const columns = Math.max(2, Math.ceil(Math.cbrt(3 * count)));
  const layers = Math.ceil(count / (columns * columns));
  const latticeHeight = layers * PITCH;
  return { count, columns, layers, half: (columns * PITCH) / 2 + 0.5, wallHeight: Math.max(4, 0.6 * latticeHeight), latticeHeight };
}

export interface Clamp {
  /** The count the page will build. */
  count: number;
  /** What was asked for. */
  requested: number;
  /** Null when not clamped; otherwise what held it down. */
  reason: string | null;
}

/**
 * The most pile bodies the device's buffer limits allow: the body buffer (BODY_BYTES a body, with
 * the arena and balls) must fit one storage binding and one buffer. This bounds the body buffer
 * only: the solver's contact buffers grow on their own within the same binding limit and, past it,
 * saturate (docs/API.md), so a count within the limit can still run slowly or lose contacts on a
 * small device; `world.error` reports a failed allocation.
 */
export function clampCount(requested: number, limits: { maxStorageBufferBindingSize: number; maxBufferSize: number }): Clamp {
  const binding = Math.min(limits.maxStorageBufferBindingSize, limits.maxBufferSize);
  const room = Math.max(0, Math.floor(binding / BODY_BYTES) - EXTRA_BODIES);
  const wanted = Math.min(Math.max(Math.round(requested), COUNTS.min), COUNTS.max);
  if (wanted <= room) return { count: wanted, requested, reason: wanted === requested ? null : `limited to ${COUNTS.min.toLocaleString('en-US')} to ${COUNTS.max.toLocaleString('en-US')}` };
  return {
    count: Math.max(1, room),
    requested,
    reason: `the device's largest buffer (${(binding / 2 ** 20).toFixed(0)} MB) holds ${room.toLocaleString('en-US')} bodies of ${BODY_BYTES} bytes`,
  };
}

/** The slider runs 0 to SLIDER_STEPS along a log scale from COUNTS.min to COUNTS.max, so each notch is the same factor. */
export const SLIDER_STEPS = 1000;
/** The count at a slider position, to three significant figures (it reads 1,000 ... 500,000, never 18,727). */
export function countAt(position: number): number {
  const exact = COUNTS.min * (COUNTS.max / COUNTS.min) ** (Math.min(Math.max(position, 0), SLIDER_STEPS) / SLIDER_STEPS);
  const scale = 10 ** (Math.floor(Math.log10(exact)) - 2);
  return Math.min(COUNTS.max, Math.max(COUNTS.min, Math.round(exact / scale) * scale));
}
/** The slider position of a count (the inverse of countAt, rounded to a notch). */
export const positionOf = (count: number): number =>
  Math.round((SLIDER_STEPS * Math.log(Math.min(Math.max(count, COUNTS.min), COUNTS.max) / COUNTS.min)) / Math.log(COUNTS.max / COUNTS.min));

/** The World options for a layout: room for the pile, the arena and the balls. */
export const worldOptions = (layout: ScaleLayout) => ({ maxBodies: layout.count + EXTRA_BODIES, ...WORLD }) as const;

/** A small deterministic generator (mulberry32), so a count always builds the same pile. */
function random(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export interface ScaleScene {
  layout: ScaleLayout;
  /** The pile's bodies so far, in the order they were added (box or sphere alternating at random). */
  pile: Body[];
  /** The fixed floor and walls. */
  arena: Body[];
  /** Balls fired and still in the world, oldest first. */
  balls: Body[];
  /** Bodies still to add. */
  readonly remaining: number;
  /** Add up to `n` more bodies of the pile (all of them by default); returns how many were added. */
  fill(n?: number): Body[];
  /** Fire a ball from `from` to arrive at `to` (straight-line time at BALL.speed, gravity allowed for). */
  fire(from: Vec3, to: Vec3): Body | null;
}

export function buildScale(world: World, count: number): ScaleScene {
  const layout = scaleLayout(count);
  const { columns, layers, half, wallHeight } = layout;
  const arena: Body[] = [];
  // The floor's top face is y = 0; the walls stand on it and enclose the lattice's footprint
  const floor = world.addBox({ size: [2 * half + 2 * SLAB, SLAB, 2 * half + 2 * SLAB], position: [0, -SLAB / 2, 0], fixed: true, friction: PILE.friction });
  if (floor) arena.push(floor);
  for (const [sx, sz] of [[1, 0], [-1, 0], [0, 1], [0, -1]]) {
    const along = sx !== 0;
    const wall = world.addBox({
      size: [along ? SLAB : 2 * half + 2 * SLAB, wallHeight, along ? 2 * half + 2 * SLAB : SLAB],
      position: [sx * (half + SLAB / 2), wallHeight / 2, sz * (half + SLAB / 2)],
      fixed: true,
      friction: PILE.friction,
    });
    if (wall) arena.push(wall);
  }

  const rand = random(count);
  const pile: Body[] = [];
  const balls: Body[] = [];
  const total = count;
  const g = world.gravity;
  // Cell k: column (i, j) across, layer l up, filled layer by layer from the bottom
  const place = (k: number): Body | null => {
    const per = columns * columns;
    const layer = Math.floor(k / per);
    const i = k % columns;
    const j = Math.floor((k % per) / columns);
    // Each cell's body is jittered inside its cell, so the lattice does not stay a lattice
    const position: Vec3 = [
      (i - (columns - 1) / 2) * PITCH + (rand() - 0.5) * 0.1,
      0.6 + layer * PITCH + rand() * 0.1,
      (j - (columns - 1) / 2) * PITCH + (rand() - 0.5) * 0.1,
    ];
    if (rand() < 0.5) {
      const q = [rand() - 0.5, rand() - 0.5, rand() - 0.5, rand() - 0.5];
      const l = Math.hypot(...q) || 1;
      const edge = () => SIZES.boxMin + rand() * (SIZES.boxMax - SIZES.boxMin);
      return world.addBox({ size: [edge(), edge(), edge()], position, rotation: q.map(c => c / l) as [number, number, number, number], ...PILE });
    }
    return world.addSphere({ radius: SIZES.sphereRadius, position, ...PILE });
  };

  return {
    layout, pile, arena, balls,
    get remaining() { return total - pile.length; },
    fill(n = total) {
      const added: Body[] = [];
      for (let k = pile.length; k < total && added.length < n && layers > 0; k++) {
        const body = place(k);
        if (!body) break;
        pile.push(body);
        added.push(body);
      }
      return added;
    },
    fire(from, to) {
      const d: Vec3 = [to[0] - from[0], to[1] - from[1], to[2] - from[2]];
      const t = Math.max(Math.hypot(...d) / BALL.speed, 1e-3);
      // Aimed so that it arrives at `to` after t under gravity
      const velocity: Vec3 = [0, 1, 2].map(a => d[a] / t - (g[a] * t) / 2) as Vec3;
      const ball = world.addSphere({ radius: BALL.radius, density: BALL.density, position: from, velocity, friction: PILE.friction });
      if (!ball) return null;
      balls.push(ball);
      while (balls.length > BALL.keep) balls.shift()!.remove();
      return ball;
    },
  };
}
