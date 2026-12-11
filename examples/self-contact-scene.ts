// Triangle self-contact (STE-3288, the gallery page for STE-3691's opt-in): stacks of three cloth sheets dropped onto
// a sphere that then turns, with cloth self-contact off, on (vertex–triangle and edge–edge rows), or on with the
// 'directional' pad. Shared by the page (self-contact.ts), its tests (tests/self-contact.test.ts,
// tests-gpu/self-contact.gpu.test.ts) and scripts/self-contact-page.ts. Public API only (three-avbd).
//
// One stack is the "3-layer" scene of docs/SELF_CONTACT_DESIGN.md (§4.1; scripts/self-contact-measure.ts `layers`), so
// the counts its measurements recorded apply to it: three 1.1 m sheets of 31 × 31 vertices, 8 mm apart, each turned
// 18° from the one below, the lowest 0.1 m over the top of a sphere of radius 0.2 m on the ground; particles of 2 mm
// radius, self-contact thickness τ 4 mm; the sphere, ground, cloth material, step (1/300 s), iterations (12) and
// timeline (settle 2 s, one turn over 2 s, hold 2 s) of examples/nedo-sheets-scene.ts. The page sets several such
// stacks side by side in one World ("at scale"); a stack never reaches another.
//
// The modes (MODES):
// - 'off': no self-contact, a cloth's default. Each particle is a sphere against the sphere and the ground only.
// - 'triangles': addCloth({ selfContact: 'triangles', selfThickness }): vertex–triangle and edge–edge rows.
// - 'directional': the same, with the candidate tests' pad 'directional' (docs/SELF_CONTACT_DESIGN.md §15). The World
//   has no option for it: it is the solver's `meshPad` (three-avbd/advanced, `world.solver`), set before the first
//   cloth turns self-contact on, which compiles it.
//
// LIMITS, measured on this scene (docs/FINDINGS.md 2026-12-08 and 2026-12-09, STE-3691; headless Dawn on an M4 Max
// only): edges through triangles at 2 s are about 4,600 with self-contact off, 184 to 214 with it on, and 49 to 52
// with the 'directional' pad (84 at 4 s, after the turn). Folds still cross. And runs with edge–edge rows repeat bit
// for bit only with clashFallback 'serial' (the World's default 'parallel' solves a colour clash in a race; the rows
// need more colours than the cap leaves).
//
// This page's own runs (scripts/self-contact-page.ts, 2026-12-10, M4 Max with other work keeping the GPU 70 to 97%
// busy; docs/measurements/self-contact-page-2026-12-10.json), one stack, edges through triangles at 2 s and 6 s and
// the median frame: 300 Hz off 4,593 and 6,281 (18 ms), on 194 and 194 (51 to 53 ms), 'directional' 18 and 48 (57 to
// 58 ms); 120 Hz with 10 iterations off 4,711 and 5,193 (8 ms), on 571 and 577 (20 ms), 'directional' 36 and 75
// (26 ms). Four stacks at 300 Hz: the worst stack 210 (on) and 52 ('directional') at 2 s, 88 to 89 ms a frame. Nine
// stacks with self-contact are refused at setSelfContact: a contacts buffer of 141 MB over the 128 MiB binding.
//
// `crossings` counts the edges through triangles of a stack's three sheets, each against itself and the others, from
// the last readback: the measurements' count (examples/nedo-twist-scene.ts countCrossings on the stack), found through
// a spatial hash so a page can take it every second.

import * as THREE from 'three/webgpu';
import type { Body, Cloth, Vec3, World } from 'three-avbd';
import { GROUND, SHEET as NEDO_SHEET, SPHERE, sphereAngleAt, TIMELINE, turnAboutY, WORLD as NEDO_WORLD } from './nedo-sheets-scene.ts';

export { DURATION, SPHERE, sphereAngleAt, TIMELINE } from './nedo-sheets-scene.ts';

/** One sheet: n × n vertices over `size` m; particle radius (m); the NeDO sheets' density, friction, edge springs and bending. */
export const SHEET = { n: 31, size: 1.1, radius: 0.002, density: NEDO_SHEET.density, friction: NEDO_SHEET.friction, stretch: NEDO_SHEET.stretch, bending: NEDO_SHEET.bending } as const;
export const SHEET_PARTICLES = SHEET.n * SHEET.n;
/** Sheets a stack, the turn between layers (rad), the gap between layers (m) and the lowest layer's height over the sphere's top (m). */
export const LAYER = { count: 3, turn: (18 * Math.PI) / 180, gap: 0.008, drop: 0.1 } as const;
export const PARTICLES_PER_STACK = LAYER.count * SHEET_PARTICLES;
/** The self-contact thickness τ (m): a vertex keeps half of each set's, τ in all, from a triangle. */
export const SELF_THICKNESS = 0.004;
/** The measured scene's step and iterations, and the margins (a particle rests this fraction of its radius into what it touches). */
export const WORLD = { dt: NEDO_WORLD.dt, iterations: NEDO_WORLD.iterations, particleMarginFraction: 0.1, particlePairMarginFraction: 0.1 } as const;
/**
 * The step rates the page offers: 'hz300' is the measured scene (WORLD); 'hz120' takes 2 steps a 60 Hz frame against
 * 5, with 10 iterations, for older GPUs. At 120 Hz the rows without the pad let about three times as many edges
 * through (scripts/self-contact-page.ts; the page's caption has the counts).
 */
export const RATES = {
  hz120: { label: '120 Hz', dt: 1 / 120, iterations: 10 },
  hz300: { label: '300 Hz (as measured)', dt: WORLD.dt, iterations: WORLD.iterations },
} as const;
export type Rate = keyof typeof RATES;
/** Stacks stand this far apart (m): a sheet's half diagonal is 0.78 m. */
export const SPACING = 1.8;

export const MODES = ['off', 'triangles', 'directional'] as const;
export type Mode = (typeof MODES)[number];
export const MODE_LABELS: Record<Mode, string> = {
  off: 'Off',
  triangles: 'Triangles and edges',
  directional: "Triangles and edges, pad 'directional'",
};
/**
 * The stack counts the page offers, and where it starts. Four is the most: with self-contact on, nine stacks (26K
 * particles at this storage) are refused, a contact buffer over the 128 MiB binding that mesh contact asserts. Not
 * measured on the M1 or GTX 1080: on the M4 Max see scripts/self-contact-page.ts and the page's caption.
 */
export const COUNTS = [1, 2, 4] as const;
export const START = 1;
export const START_MODE: Mode = 'directional';
export const START_RATE: Rate = 'hz120';

export interface StackLayout { count: number; columns: number; rows: number }
/** A near-square grid for `count` stacks, centred on the origin. */
export function stackLayout(count: number): StackLayout {
  if (!Number.isSafeInteger(count) || count < 1) throw new RangeError('stackLayout: count is a positive integer');
  const columns = Math.ceil(Math.sqrt(count));
  return { count, columns, rows: Math.ceil(count / columns) };
}
/** Stack k's sphere centre. */
export function stackAt(layout: StackLayout, k: number): Vec3 {
  const c = k % layout.columns, r = Math.floor(k / layout.columns);
  return [(c - (layout.columns - 1) / 2) * SPACING, SPHERE.radius, (r - (layout.rows - 1) / 2) * SPACING];
}
/** Layer j's height (particle centres, m). */
export const layerHeight = (j: number): number => 2 * SPHERE.radius + LAYER.drop + j * LAYER.gap;
/** Layer j of the stack at `centre`: flat, turned LAYER.turn·j about y. */
export function sheetMatrix(centre: Vec3, j: number): THREE.Matrix4 {
  return new THREE.Matrix4().makeTranslation(centre[0], layerHeight(j), centre[2])
    .multiply(new THREE.Matrix4().makeRotationY(LAYER.turn * j))
    .multiply(new THREE.Matrix4().makeRotationX(-Math.PI / 2));
}

/** Options a test or script may add (the page passes none): `clashFallback: 'serial'` for runs that repeat bit for bit; the step and iterations. */
export interface Variation { clashFallback?: 'serial' | 'parallel'; dt?: number; iterations?: number }

/** World options for `count` stacks at `rate` (default 'hz300', the measured scene). */
export function worldOptions(count: number, rate: Rate = 'hz300', vary: Variation = {}) {
  return {
    maxBodies: count + 1,
    maxParticles: count * PARTICLES_PER_STACK,
    ...WORLD,
    dt: RATES[rate].dt,
    iterations: RATES[rate].iterations,
    ...vary,
    // Stacked layers: a particle touches several of the layer above and below, more than adaptive storage's start
    storage: { growth: 'adaptive', perBody: { pairs: 8, manifolds: 8, contacts: 16 } },
  } as const;
}

export interface SelfContactScene {
  layout: StackLayout;
  mode: Mode;
  ground: Body;
  spheres: Body[];
  centres: Vec3[];
  /** stacks[k][j]: layer j (0 the lowest) of stack k. */
  stacks: Cloth[][];
  geometry: THREE.PlaneGeometry;
  counts: { stacks: number; sheets: number; particles: number; triangles: number };
}

/** Build `count` stacks in `world` (made with worldOptions(count)), with self-contact as `mode` says. */
export function buildSelfContact(world: World, count: number, mode: Mode): SelfContactScene {
  if (!MODES.includes(mode)) throw new RangeError(`buildSelfContact: mode is one of ${MODES.join(', ')}, not ${String(mode)}`);
  // Compiled by the first cloth's self-contact (three-avbd/advanced; World.setSelfContact has no pad option)
  if (mode === 'directional') world.solver.meshPad = 'directional';
  const layout = stackLayout(count);
  const extent = Math.max(layout.columns, layout.rows) * SPACING + 2;
  const ground = world.addBox({ size: [extent, GROUND.thickness, extent], position: [0, -GROUND.thickness / 2, 0], fixed: true, friction: GROUND.friction });
  if (!ground) throw new Error('buildSelfContact: the World has no room for the ground');
  const geometry = new THREE.PlaneGeometry(SHEET.size, SHEET.size, SHEET.n - 1, SHEET.n - 1);
  const self = mode === 'off' ? {} : { selfContact: 'triangles' as const, selfThickness: SELF_THICKNESS };
  const spheres: Body[] = [], centres: Vec3[] = [], stacks: Cloth[][] = [];
  for (let k = 0; k < count; k++) {
    const centre = stackAt(layout, k);
    const sphere = world.addSphere({ radius: SPHERE.radius, position: [...centre], fixed: true, friction: SPHERE.friction });
    if (!sphere) throw new Error(`buildSelfContact: the World has no room for sphere ${k + 1} of ${count}`);
    const layers: Cloth[] = [];
    for (let j = 0; j < LAYER.count; j++) {
      const cloth = world.addCloth(geometry, {
        matrix: sheetMatrix(centre, j), density: SHEET.density, thickness: SHEET.radius, stretch: SHEET.stretch, bending: SHEET.bending, friction: SHEET.friction, ...self,
      });
      if (!cloth) throw new Error(`buildSelfContact: the World has no room for sheet ${j + 1} of stack ${k + 1}`);
      layers.push(cloth);
    }
    spheres.push(sphere);
    centres.push(centre);
    stacks.push(layers);
  }
  const triangles = count * LAYER.count * 2 * (SHEET.n - 1) ** 2;
  return { layout, mode, ground, spheres, centres, stacks, geometry, counts: { stacks: count, sheets: count * LAYER.count, particles: count * PARTICLES_PER_STACK, triangles } };
}

/** Turn every sphere to its angle at time t (s): the kinematic move the next update's steps slide through. */
export function turnSpheres(scene: SelfContactScene, t: number): void {
  const rotation = turnAboutY(sphereAngleAt(t));
  for (let k = 0; k < scene.spheres.length; k++) scene.spheres[k].moveTo(scene.centres[k], rotation);
}

/** The phase of the timeline at time t (s). */
export const phaseAt = (t: number): 'settling' | 'turning' | 'holding' | 'done' =>
  t < TIMELINE.settle ? 'settling' : t < TIMELINE.settle + TIMELINE.spin ? 'turning' : t < TIMELINE.settle + TIMELINE.spin + TIMELINE.hold ? 'holding' : 'done';

/**
 * Edges through triangles over stack k's sheets (each against itself and the others), from the last readback; -1 if a
 * coordinate is not finite.
 */
export function crossings(scene: SelfContactScene, k: number): number {
  const sheets = scene.stacks[k];
  const sum = (f: (c: Cloth) => number) => sheets.reduce((a, c) => a + f(c), 0);
  const p = new Float64Array(sum((c) => c.set.positions.length));
  const edges = new Uint32Array(sum((c) => c.topology.edges.length));
  const triangles = new Uint32Array(sum((c) => c.topology.triangles.length));
  let n = 0, pe = 0, ee = 0, te = 0;
  for (const c of sheets) {
    p.set(c.set.positions, pe);
    pe += c.set.positions.length;
    for (const e of c.topology.edges) edges[ee++] = n + e;
    for (const t of c.topology.triangles) triangles[te++] = n + t;
    n += c.set.count;
  }
  return countCrossingsHashed(p, edges, triangles);
}

/** Past this many cells a box is not hashed: its triangle is tested against every edge, or its edge against every triangle. */
const CELL_CAP = 512;

/**
 * examples/nedo-twist-scene.ts countCrossings (the same pairs, the same test, the same count), with the triangles
 * hashed into cells of the mean edge's length so each edge tests only the triangles near it. -1 if a coordinate is
 * not finite. Positions x, y, z each; edges two particles each; triangles three each.
 */
export function countCrossingsHashed(p: ArrayLike<number>, edges: ArrayLike<number>, triangles: ArrayLike<number>): number {
  for (let i = 0; i < p.length; i++) if (!Number.isFinite(p[i])) return -1;
  const T = triangles.length / 3;
  if (T === 0 || edges.length === 0) return 0;
  let length = 0;
  for (let e = 0; e < edges.length; e += 2) {
    const a = 3 * edges[e], b = 3 * edges[e + 1];
    length += Math.hypot(p[a] - p[b], p[a + 1] - p[b + 1], p[a + 2] - p[b + 2]);
  }
  const inv = 1 / Math.max(length / (edges.length / 2), 1e-6);
  const box = new Float64Array(6 * T);
  const range = new Int32Array(6 * T);
  for (let t = 0; t < T; t++) {
    for (let c = 0; c < 3; c++) {
      const a = p[3 * triangles[3 * t] + c], b = p[3 * triangles[3 * t + 1] + c], d = p[3 * triangles[3 * t + 2] + c];
      box[6 * t + c] = Math.min(a, b, d);
      box[6 * t + 3 + c] = Math.max(a, b, d);
      range[6 * t + c] = Math.floor(box[6 * t + c] * inv);
      range[6 * t + 3 + c] = Math.floor(box[6 * t + 3 + c] * inv);
    }
  }
  const cells = (r: Int32Array, o: number) => (r[o + 3] - r[o] + 1) * (r[o + 4] - r[o + 1] + 1) * (r[o + 5] - r[o + 2] + 1);
  // A hash table of buckets (collisions only add candidates: the test is exact), filled by a counting sort
  let entries = 0;
  for (let t = 0; t < T; t++) { const n = cells(range, 6 * t); if (n <= CELL_CAP) entries += n; }
  let size = 1;
  while (size < 2 * entries) size *= 2;
  const mask = size - 1;
  const bucket = (x: number, y: number, z: number) => (Math.imul(x, 73856093) ^ Math.imul(y, 19349663) ^ Math.imul(z, 83492791)) & mask;
  const start = new Int32Array(size + 1);
  const big: number[] = [];
  for (let t = 0, o = 0; t < T; t++, o += 6) {
    if (cells(range, o) > CELL_CAP) { big.push(t); continue; }
    for (let x = range[o]; x <= range[o + 3]; x++) for (let y = range[o + 1]; y <= range[o + 4]; y++) for (let z = range[o + 2]; z <= range[o + 5]; z++) start[bucket(x, y, z) + 1]++;
  }
  for (let b = 0; b < size; b++) start[b + 1] += start[b];
  const fill = start.slice(0, size);
  const list = new Int32Array(entries);
  for (let t = 0, o = 0; t < T; t++, o += 6) {
    if (cells(range, o) > CELL_CAP) continue;
    for (let x = range[o]; x <= range[o + 3]; x++) for (let y = range[o + 1]; y <= range[o + 4]; y++) for (let z = range[o + 2]; z <= range[o + 5]; z++) list[fill[bucket(x, y, z)]++] = t;
  }
  const seen = new Int32Array(T).fill(-1);
  const edge = new Int32Array(6);
  let count = 0;
  for (let e = 0; e < edges.length; e += 2) {
    const i = edges[e], j = edges[e + 1];
    for (let c = 0; c < 3; c++) {
      edge[c] = Math.floor(Math.min(p[3 * i + c], p[3 * j + c]) * inv);
      edge[c + 3] = Math.floor(Math.max(p[3 * i + c], p[3 * j + c]) * inv);
    }
    if (cells(edge, 0) > CELL_CAP) {
      for (let t = 0; t < T; t++) if (segmentCrossesTriangle(p, i, j, box, t, triangles)) count++;
      continue;
    }
    for (let x = edge[0]; x <= edge[3]; x++) for (let y = edge[1]; y <= edge[4]; y++) for (let z = edge[2]; z <= edge[5]; z++) {
      const b = bucket(x, y, z);
      for (let k = start[b]; k < start[b + 1]; k++) {
        const t = list[k];
        if (seen[t] === e) continue;
        seen[t] = e;
        if (segmentCrossesTriangle(p, i, j, box, t, triangles)) count++;
      }
    }
    for (const t of big) if (seen[t] !== e && segmentCrossesTriangle(p, i, j, box, t, triangles)) count++;
  }
  return count;
}

/** countCrossings' test, line for line: whether edge (i, j) passes through triangle t (sharing no particle). */
function segmentCrossesTriangle(p: ArrayLike<number>, i: number, j: number, box: Float64Array, t: number, triangles: ArrayLike<number>): boolean {
  const ax = p[3 * i], ay = p[3 * i + 1], az = p[3 * i + 2];
  const dx = p[3 * j] - ax, dy = p[3 * j + 1] - ay, dz = p[3 * j + 2] - az;
  const lx = Math.min(ax, ax + dx), hx = Math.max(ax, ax + dx), ly = Math.min(ay, ay + dy), hy = Math.max(ay, ay + dy), lz = Math.min(az, az + dz), hz = Math.max(az, az + dz);
  const o = 6 * t;
  if (hx < box[o] || lx > box[o + 3] || hy < box[o + 1] || ly > box[o + 4] || hz < box[o + 2] || lz > box[o + 5]) return false;
  const a = triangles[3 * t], b = triangles[3 * t + 1], c = triangles[3 * t + 2];
  if (a === i || a === j || b === i || b === j || c === i || c === j) return false;
  // Möller–Trumbore, the segment as a ray with t in (0, 1)
  const e1x = p[3 * b] - p[3 * a], e1y = p[3 * b + 1] - p[3 * a + 1], e1z = p[3 * b + 2] - p[3 * a + 2];
  const e2x = p[3 * c] - p[3 * a], e2y = p[3 * c + 1] - p[3 * a + 1], e2z = p[3 * c + 2] - p[3 * a + 2];
  const px = dy * e2z - dz * e2y, py = dz * e2x - dx * e2z, pz = dx * e2y - dy * e2x;
  const det = e1x * px + e1y * py + e1z * pz;
  if (Math.abs(det) < 1e-18) return false;
  const sx = ax - p[3 * a], sy = ay - p[3 * a + 1], sz = az - p[3 * a + 2];
  const u = (sx * px + sy * py + sz * pz) / det;
  if (u <= 0 || u >= 1) return false;
  const qx = sy * e1z - sz * e1y, qy = sz * e1x - sx * e1z, qz = sx * e1y - sy * e1x;
  const v = (dx * qx + dy * qy + dz * qz) / det;
  if (v <= 0 || u + v >= 1) return false;
  const s = (e2x * qx + e2y * qy + e2z * qz) / det;
  return s > 0 && s < 1;
}
