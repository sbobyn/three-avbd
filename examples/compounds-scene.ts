// The compounds page's scene, apart from its drawing so the GPU tests run the same scene through World
// (tests-gpu/compounds-page.gpu.test.ts): chairs, tables, jacks and L-blocks, each one compound body
// (World.addCompound) of boxes, capsules and spheres, poured as a loose lattice over a 257 × 257 heightfield of
// gentle hills made in code (no downloaded assets), 128 m across with a raised rim. Public API only (three-avbd,
// not three-avbd/advanced).

import type { Body, CompoundPart, Quat, Vec3, World } from '../src/lib/index.ts';

/** The slider's range and where it starts (a few thousand; never the maximum). */
export const COUNTS = { min: 250, max: 10_000, start: 2_000 } as const;
/** The preset buttons. */
export const PRESETS: readonly number[] = [250, 1_000, 2_000, 4_000, 10_000];
/** One step of 1/60 s at the World's default 10 iterations: what the compound tests were measured at (docs/FINDINGS.md). */
export const WORLD = { dt: 1 / 60, iterations: 10 } as const;
/** The terrain: samples a side, extent (m), friction; the hills' height (m) and the rim's. */
export const TERRAIN = { samples: 257, size: 128, friction: 0.6, hills: 2.5, rim: 8 } as const;
/**
 * Compounds in the lattice are this far apart (m), across and up: less the JITTER, more than twice the largest
 * bounding radius (a table's 0.74 m about its centre of mass), so none start touching whatever the columns put side
 * by side. The lowest layer starts DROP above the ground.
 */
export const PITCH = 1.6;
/** Each compound's lattice cell is moved by up to half this (m) along x and z. */
export const JITTER = 0.1;
export const DROP = 1.2;
/**
 * The lattice covers at most this square (m) in the middle of the terrain, inside the rim. Pours are two layers deep
 * until they fill it (10,000 are three): the top layer of ten fell up to 15 m and lost tables and a jack through the
 * ground on landing (docs/FINDINGS.md, WC-10 slice 4).
 */
export const SPREAD = 96;
/** Compound density (kg/m³) and friction. */
export const PILE = { density: 500, friction: 0.6 } as const;

const roll = (a: number): Quat => [0, 0, Math.sin(a / 2), Math.cos(a / 2)];
const pitch = (a: number): Quat => [Math.sin(a / 2), 0, 0, Math.cos(a / 2)];

export type Kind = 'chair' | 'table' | 'jack' | 'lBlock';
/** The furniture and toys, in their own frames (y up), each at most 16 parts. */
export const KINDS: Readonly<Record<Kind, readonly CompoundPart[]>> = {
  /** A seat, a back and four capsule legs (6 parts). */
  chair: [
    { shape: 'box', size: [0.45, 0.1, 0.45], position: [0, 0.47, 0] },
    { shape: 'box', size: [0.45, 0.45, 0.1], position: [0, 0.745, -0.175] },
    ...[[-0.18, -0.18], [0.18, -0.18], [-0.18, 0.18], [0.18, 0.18]].map(([x, z]): CompoundPart => ({ shape: 'capsule', radius: 0.04, halfLength: 0.19, position: [x, 0.23, z] })),
  ],
  /** A top and four box legs (5 parts). */
  table: [
    { shape: 'box', size: [1, 0.1, 0.6], position: [0, 0.52, 0] },
    ...[[-0.45, -0.25], [0.45, -0.25], [-0.45, 0.25], [0.45, 0.25]].map(([x, z]): CompoundPart => ({ shape: 'box', size: [0.08, 0.47, 0.08], position: [x, 0.235, z] })),
  ],
  /** Three capsule arms crossed at the centre, a ball on each end (9 parts). */
  jack: [
    { shape: 'capsule', radius: 0.03, halfLength: 0.16, rotation: roll(Math.PI / 2) },
    { shape: 'capsule', radius: 0.03, halfLength: 0.16 },
    { shape: 'capsule', radius: 0.03, halfLength: 0.16, rotation: pitch(Math.PI / 2) },
    ...([[0.19, 0, 0], [-0.19, 0, 0], [0, 0.19, 0], [0, -0.19, 0], [0, 0, 0.19], [0, 0, -0.19]] as Vec3[]).map((position): CompoundPart => ({ shape: 'sphere', radius: 0.055, position })),
  ],
  /** A bar and a post standing on its end (2 parts). */
  lBlock: [
    { shape: 'box', size: [0.6, 0.2, 0.2], position: [0, 0, 0] },
    { shape: 'box', size: [0.2, 0.4, 0.2], position: [-0.2, 0.3, 0] },
  ],
};
/** The pour's mix, in turn: chairs and L-blocks twice as often as tables and jacks. */
export const MIX: readonly Kind[] = ['chair', 'lBlock', 'table', 'chair', 'jack', 'lBlock'];

/** A small deterministic generator (mulberry32), so a count always builds the same pour. */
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

const smoothstep = (a: number, b: number, x: number) => {
  const t = Math.min(Math.max((x - a) / (b - a), 0), 1);
  return t * t * (3 - 2 * t);
};

/** Ground height (m) at (x, z) (the heightfield's frame, the grid centred on the origin). */
export function groundHeight(x: number, z: number): number {
  const h = TERRAIN.hills;
  // Gentle hills 30-60 m across and bumps a few metres across: furniture rests on the slopes rather than rolling away
  const hills = 0.6 * h * Math.sin(x / 11 + 0.4) * Math.cos(z / 9 - 0.2) + 0.4 * h * Math.sin((x - 1.5 * z) / 17);
  const bumps = 0.15 * Math.sin(x / 1.7 + 0.8) * Math.sin(z / 2.1 - 0.3);
  // A rim in the outer 12% keeps what slides to the edge on the terrain
  const edge = Math.max(Math.abs(x), Math.abs(z)) / (TERRAIN.size / 2);
  return hills + bumps + TERRAIN.rim * smoothstep(0.86, 1, edge);
}

/** The grid's heights, row-major (row i along z, column j along x), as World.addHeightfield takes them. */
export function groundHeights(): Float32Array {
  const n = TERRAIN.samples, s = TERRAIN.size;
  const heights = new Float32Array(n * n);
  for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) heights[i * n + j] = groundHeight((j / (n - 1) - 0.5) * s, (i / (n - 1) - 0.5) * s);
  return heights;
}

/** The highest sample of the grid cells within `r` of (x, z) (spawn heights clear it). */
function areaTop(heights: ArrayLike<number>, x: number, z: number, r: number): number {
  const n = TERRAIN.samples, cell = TERRAIN.size / (n - 1);
  const at = (v: number) => Math.min(Math.max(Math.floor((v + TERRAIN.size / 2) / cell), 0), n - 1);
  let top = -Infinity;
  for (let i = at(z - r); i <= Math.min(at(z + r) + 1, n - 1); i++) for (let j = at(x - r); j <= Math.min(at(x + r) + 1, n - 1); j++) top = Math.max(top, heights[i * n + j]);
  return top;
}

export interface PileLayout {
  /** Compounds. */
  count: number;
  /** Lattice columns along x and z, and layers up. */
  columns: number;
  layers: number;
  /** Half the lattice's width (m). */
  half: number;
}

/** The lattice for `count` compounds: two layers as wide as they need, up to SPREAD, then more layers. */
export function pileLayout(count: number): PileLayout {
  if (!Number.isSafeInteger(count) || count < 1) throw new Error('pileLayout: count must be a positive integer');
  const columns = Math.max(2, Math.min(Math.floor(SPREAD / PITCH), Math.ceil(Math.sqrt(count / 2))));
  const layers = Math.ceil(count / (columns * columns));
  return { count, columns, layers, half: ((columns - 1) * PITCH) / 2 };
}

/** The slider runs 0 to SLIDER_STEPS along a log scale from COUNTS.min to COUNTS.max, so each notch is the same factor. */
export const SLIDER_STEPS = 1000;
/** The count at a slider position, to three significant figures. */
export function countAt(position: number): number {
  const exact = COUNTS.min * (COUNTS.max / COUNTS.min) ** (Math.min(Math.max(position, 0), SLIDER_STEPS) / SLIDER_STEPS);
  const scale = 10 ** (Math.floor(Math.log10(exact)) - 2);
  return Math.min(COUNTS.max, Math.max(COUNTS.min, Math.round(exact / scale) * scale));
}
/** The slider position of a count (the inverse of countAt, rounded to a notch). */
export const positionOf = (count: number): number =>
  Math.round((SLIDER_STEPS * Math.log(Math.min(Math.max(count, COUNTS.min), COUNTS.max) / COUNTS.min)) / Math.log(COUNTS.max / COUNTS.min));

/** The World options for a layout: room for the pour and the terrain, at the WORLD settings. */
export const worldOptions = (layout: PileLayout) => ({ maxBodies: layout.count + 1, ...WORLD }) as const;

/**
 * The solver options the page turns on (STE-3765, 2026-12-06), both opt-in on World and both off in worldOptions, so
 * the scene's own tests run what they ran: `stepStartArms` removed the pour's energy-gaining spin-ups and
 * `stickByForce` holds most of its creeping tables (docs/FINDINGS.md 2026-12-05, "What keeps the pour moving" and
 * "`stickByForce` on the GPU"). tests-gpu/compounds-page-options.gpu.test.ts runs the pour with and without them.
 */
export const PAGE_OPTIONS = { stepStartArms: true, stickByForce: true } as const;
export type PageOption = keyof typeof PAGE_OPTIONS;
const flag = (v: string | null, fallback: boolean) => v === null ? fallback : v === '1' || v === 'true' || v === 'on';
/**
 * The page's options from its query string: `?stepStartArms=0` or `?stickByForce=0` turns one off for comparison
 * (`1`, `true` and `on` are on; any other value is off; absent is PAGE_OPTIONS).
 */
export function pageOptions(query: string): Record<PageOption, boolean> {
  const q = new URLSearchParams(query);
  return { stepStartArms: flag(q.get('stepStartArms'), PAGE_OPTIONS.stepStartArms), stickByForce: flag(q.get('stickByForce'), PAGE_OPTIONS.stickByForce) };
}

export interface CompoundScene {
  layout: PileLayout;
  /** The heightfield body (its grid, `terrain.heightfield.heightfield`, is what the page draws). */
  terrain: Body;
  heights: Float32Array;
  /** The pour's compounds so far, in the order they were added, and the kind of each. */
  pile: Body[];
  kinds: Kind[];
  /** Compounds still to add. */
  readonly remaining: number;
  /** Add up to `n` more compounds of the pour (all of them by default); returns those added. */
  fill(n?: number): Body[];
  /** Put every compound back where it started, at rest (pour again). */
  restack(): void;
}

/** The terrain and, through fill(), the pour. `heights` may be passed in to share one grid between runs. */
export function buildCompounds(world: World, count: number, heights = groundHeights()): CompoundScene {
  const layout = pileLayout(count);
  const { columns, half } = layout;
  const n = TERRAIN.samples;
  const terrain = world.addHeightfield({ heights, rows: n, columns: n, size: [TERRAIN.size, TERRAIN.size], friction: TERRAIN.friction });
  if (!terrain) throw new Error('buildCompounds: the World refused the heightfield');
  const rand = random(count);
  const pile: Body[] = [];
  const kinds: Kind[] = [];
  const starts: { position: Vec3; rotation: Quat }[] = [];
  // Cell k: column (i, j) across, layer l up, filled layer by layer from the bottom; a random turn about a random axis
  const place = (k: number): Body | null => {
    const per = columns * columns;
    const layer = Math.floor(k / per);
    const x = (k % columns) * PITCH - half + (rand() - 0.5) * JITTER;
    const z = Math.floor((k % per) / columns) * PITCH - half + (rand() - 0.5) * JITTER;
    const position: Vec3 = [x, areaTop(heights, x, z, 0.8) + DROP + layer * PITCH, z];
    const q = [rand() - 0.5, rand() - 0.5, rand() - 0.5, rand() - 0.5];
    const l = Math.hypot(...q) || 1;
    const rotation = q.map((c) => c / l) as Quat;
    const kind = MIX[k % MIX.length];
    const body = world.addCompound({ parts: [...KINDS[kind]], position, rotation, ...PILE });
    if (body) {
      // The body sits at its centre of mass, turned to its principal frame: restack puts it back there
      starts.push({ position: [...body.position] as Vec3, rotation: [...body.rotation] as Quat });
      kinds.push(kind);
    }
    return body;
  };
  return {
    layout, terrain, heights, pile, kinds,
    get remaining() { return count - pile.length; },
    fill(n = count) {
      const added: Body[] = [];
      for (let k = pile.length; k < count && added.length < n; k++) {
        const body = place(k);
        if (!body) break;
        pile.push(body);
        added.push(body);
      }
      return added;
    },
    restack() {
      pile.forEach((body, k) => body.reset({ position: starts[k].position, rotation: starts[k].rotation, velocity: [0, 0, 0], angularVelocity: [0, 0, 0] }));
    },
  };
}
