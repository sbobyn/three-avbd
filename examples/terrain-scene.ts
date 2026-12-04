// The terrain page's scene, apart from its drawing so the GPU tests run the same scene through World
// (tests-gpu/terrain.gpu.test.ts): a 513 × 513 heightfield of rolling hills made in code (no downloaded
// assets), 256 m across with a raised rim, and spheres and capsules poured over it as a loose lattice to roll
// into the valleys. One heightfield body (World.addHeightfield) holds the 524,288 triangles. Public API only
// (three-avbd, not three-avbd/advanced).

import type { Body, World } from '../src/lib/index.ts';

/** The slider's range and where it starts (a count safe on old GPUs; never the maximum). */
export const COUNTS = { min: 500, max: 64_000, start: 4_000 } as const;
/** The preset buttons. */
export const PRESETS: readonly number[] = [500, 2_000, 4_000, 16_000, 32_000, 64_000];
/** One step of 1/60 s, four solver iterations: the paper's setting for large scenes (docs/API.md, Choosing settings). */
export const WORLD = { dt: 1 / 60, iterations: 4 } as const;
/** The terrain: samples a side, extent (m), friction; the hills' height (m) and the rim's. */
export const TERRAIN = { samples: 513, size: 256, friction: 0.6, hills: 6, rim: 16 } as const;
/** Bodies in the lattice are this far apart (m), across and up, the lowest layer this far above the ground. */
export const PITCH = 1.6;
export const DROP = 1.5;
/** The lattice covers at most this square (m) in the middle of the terrain, inside the rim. */
export const SPREAD = 200;
/** Sphere radius, capsule radius and half segment (m): ranges. */
export const SIZES = { sphere: [0.3, 0.5], capsuleRadius: [0.2, 0.32], capsuleHalf: [0.25, 0.55] } as const;
/** Pile bodies: density kg/m³ and friction. */
export const PILE = { density: 1, friction: 0.6 } as const;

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
export function terrainHeight(x: number, z: number): number {
  const h = TERRAIN.hills;
  // Rolling hills 40-90 m across, ridges, and bumps a few metres across
  const hills = 0.5 * h * Math.sin(x / 14 + 0.6) * Math.cos(z / 11 - 0.3) + 0.3 * h * Math.sin((x + 2 * z) / 23) + 0.2 * h * Math.cos((x - z) / 9);
  const ridges = 0.15 * h * (1 - Math.abs(Math.sin(x / 7 + Math.cos(z / 13))));
  const bumps = 0.25 * Math.sin(x / 1.9 + 1.3) * Math.sin(z / 2.3 - 0.4);
  // A rim in the outer 10% keeps what rolls to the edge on the terrain
  const edge = Math.max(Math.abs(x), Math.abs(z)) / (TERRAIN.size / 2);
  return hills + ridges + bumps + TERRAIN.rim * smoothstep(0.88, 1, edge);
}

/** The grid's heights, row-major (row i along z, column j along x), as World.addHeightfield takes them. */
export function terrainHeights(): Float32Array {
  const n = TERRAIN.samples, s = TERRAIN.size;
  const heights = new Float32Array(n * n);
  for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) heights[i * n + j] = terrainHeight((j / (n - 1) - 0.5) * s, (i / (n - 1) - 0.5) * s);
  return heights;
}

/** The highest sample of the grid cell under (x, z) (spawn heights clear it). */
function cellTop(heights: ArrayLike<number>, x: number, z: number): number {
  const n = TERRAIN.samples, cell = TERRAIN.size / (n - 1);
  const j = Math.min(Math.max(Math.floor((x + TERRAIN.size / 2) / cell), 0), n - 2);
  const i = Math.min(Math.max(Math.floor((z + TERRAIN.size / 2) / cell), 0), n - 2);
  return Math.max(heights[i * n + j], heights[i * n + j + 1], heights[(i + 1) * n + j], heights[(i + 1) * n + j + 1]);
}

export interface TerrainLayout {
  /** Pile bodies. */
  count: number;
  /** Lattice columns along x and z, and layers up. */
  columns: number;
  layers: number;
  /** Half the lattice's width (m). */
  half: number;
}

/** The lattice for `count` bodies: as wide as SPREAD allows, then layered. */
export function terrainLayout(count: number): TerrainLayout {
  if (!Number.isSafeInteger(count) || count < 1) throw new Error('terrainLayout: count must be a positive integer');
  const columns = Math.max(2, Math.min(Math.floor(SPREAD / PITCH), Math.ceil(Math.sqrt(count))));
  const layers = Math.ceil(count / (columns * columns));
  return { count, columns, layers, half: ((columns - 1) * PITCH) / 2 };
}

/** The slider runs 0 to SLIDER_STEPS along a log scale from COUNTS.min to COUNTS.max, so each notch is the same factor. */
export const SLIDER_STEPS = 1000;
/** The count at a slider position, to three significant figures (it reads 4,000 ... 64,000, never 18,727). */
export function countAt(position: number): number {
  const exact = COUNTS.min * (COUNTS.max / COUNTS.min) ** (Math.min(Math.max(position, 0), SLIDER_STEPS) / SLIDER_STEPS);
  const scale = 10 ** (Math.floor(Math.log10(exact)) - 2);
  return Math.min(COUNTS.max, Math.max(COUNTS.min, Math.round(exact / scale) * scale));
}
/** The slider position of a count (the inverse of countAt, rounded to a notch). */
export const positionOf = (count: number): number =>
  Math.round((SLIDER_STEPS * Math.log(Math.min(Math.max(count, COUNTS.min), COUNTS.max) / COUNTS.min)) / Math.log(COUNTS.max / COUNTS.min));

/** The World options for a layout: room for the pour and the terrain. */
export const worldOptions = (layout: TerrainLayout) => ({ maxBodies: layout.count + 1, ...WORLD }) as const;

export interface TerrainScene {
  layout: TerrainLayout;
  /** The heightfield body (its grid, `terrain.heightfield.heightfield`, is what the page draws). */
  terrain: Body;
  /** The heights given to addHeightfield. */
  heights: Float32Array;
  /** The pour's bodies so far, in the order they were added (sphere or capsule at random). */
  pile: Body[];
  /** Bodies still to add. */
  readonly remaining: number;
  /** Add up to `n` more bodies of the pour (all of them by default); returns those added. */
  fill(n?: number): Body[];
  /** Put every body of the pour back where it started, at rest (pour again). */
  restack(): void;
}

/** The terrain and, through fill(), the pour. `heights` may be passed in to share one grid between runs. */
export function buildTerrain(world: World, count: number, heights = terrainHeights()): TerrainScene {
  const layout = terrainLayout(count);
  const { columns, half } = layout;
  const n = TERRAIN.samples;
  const terrain = world.addHeightfield({ heights, rows: n, columns: n, size: [TERRAIN.size, TERRAIN.size], friction: TERRAIN.friction });
  if (!terrain) throw new Error('buildTerrain: the World refused the heightfield');
  const rand = random(count);
  const pile: Body[] = [];
  const starts: { position: [number, number, number]; rotation: [number, number, number, number] }[] = [];
  // Cell k: column (i, j) across, layer l up, filled layer by layer from the bottom
  const place = (k: number): Body | null => {
    const per = columns * columns;
    const layer = Math.floor(k / per);
    const x = (k % columns) * PITCH - half + (rand() - 0.5) * 0.2;
    const z = Math.floor((k % per) / columns) * PITCH - half + (rand() - 0.5) * 0.2;
    const position: [number, number, number] = [x, cellTop(heights, x, z) + DROP + layer * PITCH, z];
    const q = [rand() - 0.5, rand() - 0.5, rand() - 0.5, rand() - 0.5];
    const l = Math.hypot(...q) || 1;
    const rotation = q.map(c => c / l) as [number, number, number, number];
    const span = (r: readonly [number, number]) => r[0] + rand() * (r[1] - r[0]);
    starts.push({ position, rotation });
    if (rand() < 0.5) return world.addSphere({ radius: span(SIZES.sphere), position, ...PILE });
    return world.addCapsule({ radius: span(SIZES.capsuleRadius), halfLength: span(SIZES.capsuleHalf), position, rotation, ...PILE });
  };
  return {
    layout, terrain, heights, pile,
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
