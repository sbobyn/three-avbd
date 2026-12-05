// The tablecloth pull's scene (STE-3653 D3-10, docs/CLOTH_DESIGN.md §7 row 2), apart from its drawing so
// the GPU tests run the same scene through World (tests-gpu/tablecloth.gpu.test.ts): tables laid with a
// cloth and 30 props each (plates, cups and bowls as convex hulls, small boxes), the cloth's near edge
// pinned to a target that pulls it off the table at a chosen speed. Every tablecloth is one cloth
// (World.addCloth on one geometry of many separate sheets) with a 2% strain limit and quadratic bending;
// every grip is one member of one target group. Slow, the cloth carries the props off. Fast, a real cloth
// slides out from under them; this one overshoots its grip, bunches and drags most of them off (§7's
// 5 cm missed: docs/FINDINGS.md "The tablecloth pull"). One table, or many in a grid. Public API only
// (three-avbd, not three-avbd/advanced).

import * as THREE from 'three/webgpu';
import { type Body, type Cloth, convexHull, type HullShape, type TargetGroup, type Vec3, type World } from '../src/lib/index.ts';

/** A table: its top's width (x, along the pull) and depth (z), the top surface's height and the top's thickness (m). */
export const TABLE = { width: 1.2, depth: 1.2, top: 0.75, thickness: 0.04, friction: 0.4 } as const;
/**
 * The tablecloth: n × n particles over `size` m square, centred on the table (3 cm over each edge), with
 * area density (kg/m²), edge stretch (N/m), quadratic bending (N·m), a 2% strain limit and friction. Its
 * particle radius is addCloth's 'auto', half the median edge (1 cm).
 */
export const CLOTH = { n: 64, size: 1.26, density: 0.2, stretch: 2e4, bending: 1e-4, strainLimit: 0.02, friction: 0.4 } as const;
export const CLOTH_PARTICLES = CLOTH.n * CLOTH.n;
export const CLOTH_TRIANGLES = 2 * (CLOTH.n - 1) * (CLOTH.n - 1);
/** The particle radius addCloth gives the cloth ('auto': half the median edge, the grid spacing's half). */
export const CLOTH_RADIUS = CLOTH.size / (CLOTH.n - 1) / 2;

/**
 * The props, laid on a grid of PROPS.columns (along x) × PROPS.rows (along z), PROPS.spacing m apart and
 * centred on the table, kinds in turn: plate, cup, bowl, box. Dimensions in m, density kg/m³ (each
 * weighs about 0.3 kg).
 */
export const PROPS = { columns: 6, rows: 5, spacing: 0.19, friction: 0.4 } as const;
export const PROPS_PER_TABLE = PROPS.columns * PROPS.rows;
export const PROP_KINDS = ['plate', 'cup', 'bowl', 'box'] as const;
export type PropKind = (typeof PROP_KINDS)[number];
export const PLATE = { radius: 0.085, height: 0.015, sides: 16, density: 1000 } as const;
export const CUP = { radius: 0.04, height: 0.1, sides: 12, density: 600 } as const;
export const BOWL = { bottom: 0.045, top: 0.075, height: 0.06, sides: 16, density: 450 } as const;
export const BOX = { size: 0.09, density: 400 } as const;

/**
 * The pull: the grip (the cloth's −x edge, pinned to a target) moves along −x at `speed` m/s for
 * `distance` m in all, reaching its speed over `ramp` s and stopping over `stop` s; `fast` and `slow`
 * are §7 row 2's two speeds, `max` the speed slider's largest. The scene settles for `settle` s first.
 */
export const PULL = { fast: 6, slow: 0.5, max: 6, distance: 2.2, ramp: 0.05, stop: 0.15, settle: 0.5 } as const;

/** Tables stand this far apart (m) along the pull (x) and across it (z): a pulled cloth clears the next table. */
export const SPACING = { x: 4.4, z: 2.2 } as const;

/** The count control's range, presets and where the page starts (a count chosen for older GPUs, never the maximum). */
export const COUNTS = { min: 1, max: 64, start: 4 } as const;
export const PRESETS: readonly number[] = [1, 4, 16, 64];
/** Two steps per 60 Hz frame (§7 row 2's 1/120), ten iterations. */
export const WORLD = { dt: 1 / 120, iterations: 10 } as const;

export interface TableLayout {
  count: number;
  columns: number;
  rows: number;
  /** Half the grid's extent (m) along x and z, table centre to table centre. */
  half: [number, number];
}

/** A near-square grid of tables for `count`, centred on the origin. */
export function tableLayout(count: number): TableLayout {
  if (!Number.isSafeInteger(count) || count < 1) throw new RangeError('tableLayout: count is a positive integer');
  const columns = Math.ceil(Math.sqrt(count));
  const rows = Math.ceil(count / columns);
  return { count, columns, rows, half: [((columns - 1) * SPACING.x) / 2, ((rows - 1) * SPACING.z) / 2] };
}

/** Table k's centre on the floor (y = 0). */
export function tableAt(layout: TableLayout, k: number): Vec3 {
  const c = k % layout.columns;
  const r = Math.floor(k / layout.columns);
  return [c * SPACING.x - layout.half[0], 0, r * SPACING.z - layout.half[1]];
}

/** Bodies besides the tables and props: the floor. */
export const EXTRA_BODIES = 1;
/** The World options for `count` tables. */
export const worldOptions = (count: number) => ({
  maxBodies: EXTRA_BODIES + count * (1 + PROPS_PER_TABLE),
  maxParticles: count * CLOTH_PARTICLES,
  maxTargets: count,
  ...WORLD,
  // Each cloth particle touches the table and often a prop: 1.12 touching pairs a slot at the most (measured),
  // over adaptive storage's default of 1, so the first steps would be held while it grew
  storage: { growth: 'adaptive', perBody: { manifolds: 2 } },
}) as const;

/** Render vertex (i, j) of tablecloth t: i along x from the grip (i = 0, at −x), j along z. */
export const vertexAt = (t: number, i: number, j: number): number => t * CLOTH_PARTICLES + j * CLOTH.n + i;

/** Where the cloth's particle centres start: on the top, touching it (the margin lets them settle 1 cm into it). */
export const CLOTH_Y = TABLE.top + CLOTH_RADIUS;

/** Cloth colours, one a table in turn. */
export const COLORS: readonly number[] = [0xf2efe6, 0xc8553d, 0x3d6fc8, 0x6aa86b, 0xe0b44a, 0x9b6bb5];

/** Every tablecloth as one geometry of separate sheets, flat on its table, with a uv and colour a sheet; the grip column of each. */
export function clothGeometry(layout: TableLayout, shift = 0): { geometry: THREE.BufferGeometry; grips: Uint32Array[] } {
  const { n, size } = CLOTH;
  const total = layout.count * CLOTH_PARTICLES;
  const positions = new Float32Array(3 * total);
  const uvs = new Float32Array(2 * total);
  const colors = new Float32Array(3 * total);
  const index = new Uint32Array(3 * layout.count * CLOTH_TRIANGLES);
  const grips: Uint32Array[] = [];
  const color = new THREE.Color();
  let t = 0;
  for (let k = 0; k < layout.count; k++) {
    const [cx, , cz] = tableAt(layout, k);
    color.setHex(COLORS[k % COLORS.length]);
    const grip = new Uint32Array(n);
    for (let j = 0; j < n; j++) {
      grip[j] = vertexAt(k, 0, j);
      for (let i = 0; i < n; i++) {
        const v = vertexAt(k, i, j);
        positions.set([cx + shift - size / 2 + (i * size) / (n - 1), CLOTH_Y, cz - size / 2 + (j * size) / (n - 1)], 3 * v);
        uvs.set([i / (n - 1), j / (n - 1)], 2 * v);
        color.toArray(colors, 3 * v);
        if (i < n - 1 && j < n - 1) {
          // Counter-clockwise seen from above (+y)
          const [a, b, c, d] = [v, v + 1, v + n, v + n + 1];
          index.set([a, c, b, b, c, d], t);
          t += 6;
        }
      }
    }
    grips.push(grip);
  }
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute('position', new THREE.BufferAttribute(positions, 3));
  geometry.setAttribute('uv', new THREE.BufferAttribute(uvs, 2));
  geometry.setAttribute('color', new THREE.BufferAttribute(colors, 3));
  geometry.setIndex(new THREE.BufferAttribute(index, 1));
  return { geometry, grips };
}

/** A prism's points: a `sides`-gon of radius `bottom` on y = 0 and one of radius `top` on y = height. */
function prism(bottom: number, top: number, height: number, sides: number): number[] {
  const out: number[] = [];
  for (let s = 0; s < sides; s++) {
    const a = (2 * Math.PI * s) / sides;
    out.push(bottom * Math.cos(a), 0, bottom * Math.sin(a), top * Math.cos(a), height, top * Math.sin(a));
  }
  return out;
}

/** The hull shapes (made once, shared by every prop of a kind), in a frame with the base on y = 0. */
export interface PropShapes { plate: HullShape; cup: HullShape; bowl: HullShape }
export function propShapes(): PropShapes {
  const make = (points: number[]) => {
    const shape = convexHull(points);
    if (!shape) throw new Error('propShapes: a degenerate hull');
    return shape;
  };
  return {
    plate: make(prism(PLATE.radius, PLATE.radius, PLATE.height, PLATE.sides)),
    cup: make(prism(CUP.radius, CUP.radius, CUP.height, CUP.sides)),
    bowl: make(prism(BOWL.bottom, BOWL.top, BOWL.height, BOWL.sides)),
  };
}

/** Prop p's kind and its place on its table (x, z from the table's centre). */
export function propAt(p: number): { kind: PropKind; x: number; z: number } {
  const c = p % PROPS.columns;
  const r = Math.floor(p / PROPS.columns);
  return {
    kind: PROP_KINDS[(c + r) % PROP_KINDS.length],
    x: (c - (PROPS.columns - 1) / 2) * PROPS.spacing,
    z: (r - (PROPS.rows - 1) / 2) * PROPS.spacing,
  };
}

/** Where a prop's base starts: on the cloth's particles, touching them. */
export const PROP_Y = CLOTH_Y + CLOTH_RADIUS;

/** How far along −x the grip has moved at `time` (s) of a pull begun at `start` at `speed` m/s (PULL's profile). */
export function pullDistance(time: number, start: number, speed: number): number {
  const t = time - start;
  if (!(t > 0) || !(speed > 0)) return 0;
  const { ramp, stop, distance } = PULL;
  const rampDistance = 0.5 * speed * ramp;
  const stopDistance = 0.5 * speed * stop;
  // A pull too short for its speed's ramps keeps them and cruises for no time
  const cruise = Math.max(0, (distance - rampDistance - stopDistance) / speed);
  if (t < ramp) return (0.5 * speed * t * t) / ramp;
  if (t < ramp + cruise) return rampDistance + speed * (t - ramp);
  const s = t - ramp - cruise;
  const before = rampDistance + speed * cruise;
  if (s < stop) return before + speed * s - (0.5 * speed * s * s) / stop;
  return before + stopDistance;
}

/** A pull: when it starts (s, the scene's time) and how fast (m/s). */
export interface Pull { start: number; speed: number }

export interface Tablecloth {
  layout: TableLayout;
  /** Every tablecloth, as one cloth (render vertex vertexAt(t, i, j) is that table's particle). */
  cloth: Cloth;
  geometry: THREE.BufferGeometry;
  /** The tabletops (fixed boxes), one a table. */
  tables: Body[];
  /** Every table's props, PROPS_PER_TABLE a table, table by table (prop p of table t is props[t * PROPS_PER_TABLE + p]). */
  props: Body[];
  kinds: PropKind[];
  shapes: PropShapes;
  floor: Body;
  /** The grips' targets, one a table, and where each grip starts (its target's position at time 0). */
  grips: TargetGroup;
  gripStart: Vec3[];
  /** Each table's grip column (cloth particle indices). */
  gripParticles: Uint32Array[];
  counts: { tables: number; props: number; particles: number; triangles: number; bodies: number };
  /** Pose every grip at `time` (s) for `pull` (null: still): call before world.update. */
  frame(time: number, pull: Pull | null): void;
}

/** Opt-in variations of the scene (measurement only; the page uses neither). */
export interface TableclothOptions {
  /** The cloth's friction coefficient (default CLOTH.friction); the props' and table's stay 0.4. */
  clothFriction?: number;
  /**
   * Tethers (long-range attachments, scripts/cloth-pull.ts): from each grip particle to every particle of
   * its row, a 1 N/m element of their starting distance with this strain limit, a one-sided pull past
   * (1 + ε) times it. 0 (the default): none.
   */
  tethers?: number;
  /** Move every cloth (and its grip) this far along x (m; default 0, centred on its table). */
  shift?: number;
  /** The cloth collides with itself (addCloth `selfCollision`; default false). scripts/tablecloth.ts `scope` only. */
  selfCollision?: boolean;
}

/** Build `count` laid tables in `world` (made with worldOptions(count)). Throws if the World runs out of room. */
export function buildTablecloth(world: World, count: number, options: TableclothOptions = {}): Tablecloth {
  const layout = tableLayout(count);
  const [hx, hz] = layout.half;
  const floor = world.addBox({ size: [2 * hx + SPACING.x + 4, 1, 2 * hz + SPACING.z + 4], position: [0, -0.5, 0], fixed: true, friction: 0.6 });
  if (!floor) throw new Error('buildTablecloth: no room for the floor');
  const tables: Body[] = [];
  const props: Body[] = [];
  const kinds: PropKind[] = [];
  const shapes = propShapes();
  for (let k = 0; k < count; k++) {
    const [cx, , cz] = tableAt(layout, k);
    const top = world.addBox({ size: [TABLE.width, TABLE.thickness, TABLE.depth], position: [cx, TABLE.top - TABLE.thickness / 2, cz], fixed: true, friction: TABLE.friction });
    if (!top) throw new Error(`buildTablecloth: the World has no room for table ${k}`);
    tables.push(top);
  }
  const { geometry, grips: gripParticles } = clothGeometry(layout, options.shift ?? 0);
  const cloth = world.addCloth(geometry, {
    density: CLOTH.density, stretch: CLOTH.stretch, bending: CLOTH.bending, strainLimit: CLOTH.strainLimit, friction: options.clothFriction ?? CLOTH.friction,
    ...(options.selfCollision ? { selfCollision: true } : {}),
  });
  if (!cloth) throw new Error(`buildTablecloth: the World has no room for ${count} tablecloths`);
  if (cloth.set.count !== count * CLOTH_PARTICLES) throw new Error('buildTablecloth: tablecloths must not weld');
  for (let k = 0; k < count; k++) {
    const [cx, , cz] = tableAt(layout, k);
    for (let p = 0; p < PROPS_PER_TABLE; p++) {
      const { kind, x, z } = propAt(p);
      const position: Vec3 = [cx + x, PROP_Y, cz + z];
      const common = { friction: PROPS.friction };
      const body = kind === 'box'
        ? world.addBox({ ...common, size: [BOX.size, BOX.size, BOX.size], position: [position[0], PROP_Y + BOX.size / 2, position[2]], density: BOX.density })
        : world.addHull({ ...common, shape: shapes[kind], position, density: kind === 'plate' ? PLATE.density : kind === 'cup' ? CUP.density : BOWL.density });
      if (!body) throw new Error(`buildTablecloth: the World has no room for prop ${p} of table ${k}`);
      props.push(body);
      kinds.push(kind);
    }
  }
  // The grips: one target a table at the middle of its cloth's −x edge, the edge pinned to it where it lies
  const gripStart = Array.from({ length: count }, (_, k): Vec3 => {
    const [cx, , cz] = tableAt(layout, k);
    return [cx + (options.shift ?? 0) - CLOTH.size / 2, CLOTH_Y, cz];
  });
  const poses = new Float32Array(7 * count);
  const pose = (time: number, pull: Pull | null) => {
    const d = pull ? pullDistance(time, pull.start, pull.speed) : 0;
    gripStart.forEach((g, k) => poses.set([g[0] - d, g[1], g[2], 0, 0, 0, 1], 7 * k));
    return poses;
  };
  const grips = world.addTargets(count, pose(0, null));
  if (!grips) throw new Error(`buildTablecloth: the World has no room for ${count} grip targets`);
  gripParticles.forEach((indices, k) => world.attach(cloth.set, Array.from(indices, (v) => cloth.topology.renderToParticle[v]), grips.target(k), { stiffness: 'pin' }));
  if (options.tethers) {
    const map = cloth.topology.renderToParticle;
    const p = cloth.set.positions;
    const pairs: number[] = [];
    const rest: number[] = [];
    for (let k = 0; k < count; k++) {
      for (let j = 0; j < CLOTH.n; j++) {
        for (let i = 2; i < CLOTH.n; i++) {
          const [a, b] = [map[vertexAt(k, 0, j)], map[vertexAt(k, i, j)]];
          pairs.push(a, b);
          rest.push(Math.hypot(p[3 * b] - p[3 * a], p[3 * b + 1] - p[3 * a + 1], p[3 * b + 2] - p[3 * a + 2]));
        }
      }
    }
    world.addDistanceConstraints(cloth.set, pairs, { stiffness: 1, rest, strainLimit: options.tethers });
  }
  return {
    layout, cloth, geometry, tables, props, kinds, shapes, floor, grips, gripStart, gripParticles,
    counts: { tables: count, props: props.length, particles: cloth.set.count, triangles: CLOTH_TRIANGLES * count, bodies: EXTRA_BODIES + tables.length + props.length },
    frame(time, pull) {
      grips.setPoses(pose(time, pull));
    },
  };
}

/** The count slider runs 0 to SLIDER_STEPS along a log scale from COUNTS.min to COUNTS.max (1, 2, ... 64). */
export const SLIDER_STEPS = 36;
export function countAt(position: number): number {
  const p = Math.min(Math.max(position, 0), SLIDER_STEPS);
  return Math.round(COUNTS.min * (COUNTS.max / COUNTS.min) ** (p / SLIDER_STEPS));
}
/** The slider position of a count (the inverse of countAt, rounded to a notch). */
export const positionOf = (count: number): number =>
  Math.round((SLIDER_STEPS * Math.log(Math.min(Math.max(count, COUNTS.min), COUNTS.max) / COUNTS.min)) / Math.log(COUNTS.max / COUNTS.min));
