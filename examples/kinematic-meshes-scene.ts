// The kinematic meshes page's scene, apart from its drawing so the GPU tests run the same scene through World
// (tests-gpu/kinematic-meshes-page.gpu.test.ts): two moving static meshes, each a pan made in code (no downloaded
// assets), carrying columns of boxes. A square tray with sloped walls shuttles out and back along z by Body.moveTo;
// a round dish with a sloped rim turns about its axis by Body.set({ angularVelocity }). A flat box platform carries
// boxes as well (WC-11 showed it, to round-off), but its edge drops what slides to it: a pan's wall is one mesh,
// moved as one body. A ground box under them catches anything that leaves. Public API only (three-avbd, not
// three-avbd/advanced).

import type { Body, Quat, Vec3, World } from '../src/lib/index.ts';

/** The slider's range and where it starts (a few thousand; never the maximum): boxes in all, half in each pan. */
export const COUNTS = { min: 250, max: 10_000, start: 2_000 } as const;
/** The preset buttons. */
export const PRESETS: readonly number[] = [250, 1_000, 2_000, 4_000, 10_000];
/** One step of 1/60 s at the World's default 10 iterations: what WC-11 was measured at (docs/FINDINGS.md). */
export const WORLD = { dt: 1 / 60, iterations: 10 } as const;
/** The boxes: edge (m), the spacing of their columns (m), boxes a column, density and friction. */
export const BOXES = { size: 0.5, gap: 0.75, layers: 4, density: 1, friction: 0.5 } as const;
/**
 * The pans: grid cell (m), the wall's width across (m) and the rim's height (m) over the floor, the floor's height
 * over the ground (m), the space between the pans (m) and their friction. The floor's half width is the columns'
 * square's half diagonal plus `margin` (m).
 */
export const PAN = { cell: 0.5, wall: 1.5, rim: 1.2, floor: 1, between: 4, margin: 1, friction: 0.6 } as const;
/** The tray's shuttle along z, from rest: z(t) = reach (1 - cos 2πt/period), out 2·reach and back. */
export const SHUTTLE = { reach: 3, period: 8 } as const;
/** The dish's spin about y (rad/s), reached over `ramp` seconds. */
export const SPIN = { speed: 0.2, ramp: 6 } as const;

export type Pan = 'tray' | 'dish';

const smoothstep = (a: number, b: number, x: number) => {
  const t = Math.min(Math.max((x - a) / (b - a), 0), 1);
  return t * t * (3 - 2 * t);
};

/** A pan's surface height over its floor at (x, z) in its own frame: flat inside `half`, the wall rising to the rim. */
export function panHeight(pan: Pan, half: number, x: number, z: number): number {
  const s = pan === 'tray' ? Math.max(Math.abs(x), Math.abs(z)) : Math.hypot(x, z);
  return PAN.rim * smoothstep(half, half + PAN.wall, s);
}

/** A pan's triangles in its own frame (floor at y = 0, centred on the origin, front faces up), as World.addStaticMesh takes them. */
export function panGeometry(pan: Pan, half: number): { positions: Float32Array; indices: Uint32Array } {
  const extent = half + PAN.wall;
  const n = Math.ceil((2 * extent) / PAN.cell);
  const step = (2 * extent) / n;
  const v = n + 1;
  const positions = new Float32Array(3 * v * v);
  for (let j = 0; j <= n; j++) for (let i = 0; i <= n; i++) {
    const x = -extent + i * step, z = -extent + j * step;
    positions.set([x, panHeight(pan, half, x, z), z], 3 * (j * v + i));
  }
  const indices = new Uint32Array(6 * n * n);
  let k = 0;
  for (let j = 0; j < n; j++) for (let i = 0; i < n; i++) {
    const a = j * v + i, b = a + 1, c = a + v, d = c + 1;
    // (a, c, b) faces +y: (c - a) × (b - a) = +z × +x = +y; the diagonal alternates so the dish's rim is even
    if ((i + j) % 2 === 1) indices.set([a, c, d, a, d, b], k);
    else indices.set([a, c, b, b, c, d], k);
    k += 6;
  }
  return { positions, indices };
}

export interface PanLayout {
  /** Boxes in all, and in each pan. */
  count: number;
  perPan: [number, number];
  /** Columns along x and z in each pan (square, the last ones partly filled). */
  columns: number;
  /** Half the floor's width (m); the pan's half extent is half + PAN.wall. */
  half: number;
  /** Where each pan's frame starts (its floor's centre). */
  origins: Record<Pan, Vec3>;
}

/** The pans and their columns for `count` boxes, half in each pan (the tray takes the odd one). */
export function panLayout(count: number): PanLayout {
  if (!Number.isSafeInteger(count) || count < 2) throw new Error('panLayout: count must be an integer of at least 2');
  const perPan: [number, number] = [Math.ceil(count / 2), Math.floor(count / 2)];
  const columns = Math.max(2, Math.ceil(Math.sqrt(perPan[0] / BOXES.layers)));
  // The dish's floor is round: the square of columns fits inside it by its diagonal
  const half = Math.ceil((columns * BOXES.gap * Math.SQRT2) / 2 + PAN.margin);
  const x = half + PAN.wall + PAN.between / 2;
  return { count, perPan, columns, half, origins: { tray: [-x, PAN.floor, 0], dish: [x, PAN.floor, 0] } };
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

/** The World options for a layout: room for the boxes, the pans and the ground, at the WORLD settings. */
export const worldOptions = (layout: PanLayout) => ({ maxBodies: layout.count + 3, ...WORLD }) as const;

/** The tray's offset along z from its start at time t (s). */
export const shuttleAt = (t: number) => SHUTTLE.reach * (1 - Math.cos((2 * Math.PI * Math.max(t, 0)) / SHUTTLE.period));
/** The dish's spin (rad/s) at time t (s). */
export const spinAt = (t: number) => SPIN.speed * Math.min(Math.max(t, 0) / SPIN.ramp, 1);

export interface PanScene {
  layout: PanLayout;
  ground: Body;
  pans: Record<Pan, Body>;
  /** Each pan's geometry, in its own frame (what the page draws, and the tests measure against). */
  geometry: Record<Pan, { positions: Float32Array; indices: Uint32Array }>;
  /** Each pan body's position less its frame's origin, in the frame (World.addStaticMesh puts the body at the mesh box's centre). */
  centers: Record<Pan, Vec3>;
  /** The boxes, in the order they were added, and the pan each started in. */
  boxes: Body[];
  homes: Pan[];
  /** Boxes still to add. */
  readonly remaining: number;
  /** Add up to `n` more boxes (all of them by default); returns those added. */
  fill(n?: number): Body[];
  /** Set the pans moving for step `step` (1 the first after the start or a restack): call it before each step. */
  drive(step: number): void;
  /** Put the pans and every box back where they started, at rest; the next drive(1) starts the motion again. */
  restack(): void;
}

/** The ground, the two pans and, through fill(), the boxes. */
export function buildPans(world: World, count: number): PanScene {
  const layout = panLayout(count);
  const { columns, half, origins } = layout;
  const ground = world.addBox({ size: [4 * (half + PAN.wall) + PAN.between + 40, 1, 2 * (half + PAN.wall) + 2 * SHUTTLE.reach + 40], position: [0, -0.5, SHUTTLE.reach], fixed: true, friction: 0.6 });
  if (!ground) throw new Error('buildPans: the World refused the ground');
  const geometry = { tray: panGeometry('tray', half), dish: panGeometry('dish', half) };
  const add = (pan: Pan) => {
    const body = world.addStaticMesh(geometry[pan], { position: origins[pan], friction: PAN.friction });
    if (!body) throw new Error(`buildPans: the World refused the ${pan}`);
    return body;
  };
  const pans = { tray: add('tray'), dish: add('dish') };
  const centers = {} as Record<Pan, Vec3>;
  const starts = {} as Record<Pan, { position: Vec3; rotation: Quat }>;
  for (const pan of ['tray', 'dish'] as Pan[]) {
    const p = pans[pan].position;
    centers[pan] = [p[0] - origins[pan][0], p[1] - origins[pan][1], p[2] - origins[pan][2]];
    starts[pan] = { position: [...p] as Vec3, rotation: [...pans[pan].rotation] as Quat };
  }
  const boxes: Body[] = [];
  const homes: Pan[] = [];
  const boxStarts: Vec3[] = [];
  // Box k: pan k % 2 (the tray first), then column c and layer l in it, columns filled from the middle out
  const place = (k: number): Body | null => {
    const pan: Pan = k % 2 === 0 ? 'tray' : 'dish';
    const m = k >> 1;
    const l = m % BOXES.layers, c = Math.floor(m / BOXES.layers);
    const i = c % columns, j = Math.floor(c / columns);
    const o = origins[pan];
    const position: Vec3 = [o[0] + (i - (columns - 1) / 2) * BOXES.gap, o[1] + BOXES.size / 2 + 0.005 + l * (BOXES.size + 0.01), o[2] + (j - (columns - 1) / 2) * BOXES.gap];
    const body = world.addBox({ size: [BOXES.size, BOXES.size, BOXES.size], position, density: BOXES.density, friction: BOXES.friction });
    if (body) {
      boxStarts.push(position);
      homes.push(pan);
    }
    return body;
  };
  return {
    layout, ground, pans, geometry, centers, boxes, homes,
    get remaining() { return count - boxes.length; },
    fill(n = count) {
      const added: Body[] = [];
      for (let k = boxes.length; k < count && added.length < n; k++) {
        const body = place(k);
        if (!body) break;
        boxes.push(body);
        added.push(body);
      }
      return added;
    },
    drive(step: number) {
      const t = step * world.dt;
      const s = starts.tray.position;
      pans.tray.moveTo([s[0], s[1], s[2] + shuttleAt(t)]);
      // The spin is a velocity the dish keeps: set while it ramps, then left alone
      if (t <= SPIN.ramp + world.dt) pans.dish.set({ angularVelocity: [0, spinAt(t), 0] });
    },
    restack() {
      pans.tray.set({ position: starts.tray.position, rotation: starts.tray.rotation, velocity: [0, 0, 0], angularVelocity: [0, 0, 0] });
      pans.dish.set({ position: starts.dish.position, rotation: starts.dish.rotation, velocity: [0, 0, 0], angularVelocity: [0, 0, 0] });
      boxes.forEach((body, k) => body.reset({ position: boxStarts[k], rotation: [0, 0, 0, 1], velocity: [0, 0, 0], angularVelocity: [0, 0, 0] }));
    },
  };
}
