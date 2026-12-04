// Ragdolls on a cloth's scene (STE-3653 D3-11, docs/CLOTH_DESIGN.md §7 row 5): the capsule ragdolls of
// capsule-ragdolls-scene.ts dropped in layers onto a 100 × 100 cloth pinned along its four edges (a trampoline),
// with a rim of fixed walls around it and a floor below, through the public World API. Shared by the page
// (ragdoll-cloth.ts), its tests (tests/ragdoll-cloth.test.ts, tests-gpu/ragdoll-cloth.gpu.test.ts) and
// scripts/ragdoll-cloth.ts, which also has the measure (throughCloth).
//
// The rim is the loaded-sheet bench case's (src/avbd3d/bench-deformables.ts loadedSheet): without one, bodies slide
// off the sheet's edge, which is not what this scene is for. Rigid–particle pairs rest `particleMarginFraction` 0.1
// of the particle's radius deep (FINDINGS "Particle contact margin"), not the World's 1 cm margin.

import * as THREE from 'three/webgpu';
import type { Body, Cloth, Quat, Vec3, World } from '../src/lib/index.ts';
import { buildCapsuleRagdoll, CAPSULE_RAGDOLL_BODIES, CAPSULE_RAGDOLL_JOINTS, type CapsuleRagdoll, capsuleFootToPelvis } from './capsule-ragdolls-scene.ts';

/** The cloth: n × n particles over `size` metres, pinned on its edges `height` m above the floor. */
export const SHEET = { n: 100, size: 10, height: 2.5, density: 0.5, strainLimit: 0.03, friction: 0.6 } as const;
export const SHEET_PARTICLES = SHEET.n * SHEET.n;
/** The rim: walls `thickness` m thick standing `above` m over the pinned edge and down to `below` m under it, `gap` m outside it. */
export const RIM = { thickness: 0.2, above: 3, below: 0.2, gap: 0.05 } as const;
/** Ragdolls `spacing` m apart, inset from the edge, layers `layer` m apart, the lowest `drop` m above the cloth (soles). */
export const STACK = { spacing: 0.75, inset: 0.6, layer: 1.6, drop: 0.4 } as const;
export const WORLD = { dt: 1 / 120, iterations: 30, particleMarginFraction: 0.1 } as const;
/** The counts the page offers (ragdolls; 11 bodies each) and starts at. §7 row 5 asks 1k to 5k bodies. */
export const COUNTS = [10, 50, 100, 200, 450] as const;
export const START = 100;
const FRICTION = 0.6;

export { CAPSULE_RAGDOLL_BODIES as RAGDOLL_BODIES, CAPSULE_RAGDOLL_JOINTS as RAGDOLL_JOINTS };

/** Fixed bodies: the floor and the four rim walls. */
export const FIXED_BODIES = 5;

/** How ragdolls start: standing (feet first) or lying on their backs (head towards −z). */
export type Pose = 'standing' | 'lying';
/** Lying: rows `along` m apart (a ragdoll is 1.75 m long), a layer `layer` m above the last. */
export const LYING = { along: 1.9, length: 1.8, layer: 0.6, back: 0.15 } as const;

/** Ragdolls across one layer (x, then z), and the layers `count` ragdolls need, on a sheet `size` m square. */
export function stackLayout(count: number, size: number = SHEET.size, pose: Pose = 'lying'): { columns: number; rows: number; perLayer: number; layers: number } {
  if (!Number.isInteger(count) || count < 1) throw new RangeError(`stackLayout: count must be a positive integer, not ${count}`);
  const columns = Math.floor((size - 2 * STACK.inset) / STACK.spacing) + 1;
  const rows = pose === 'standing' ? columns : Math.max(1, Math.floor((size - 2 * STACK.inset - LYING.length) / LYING.along) + 1);
  const perLayer = columns * rows;
  return { columns, rows, perLayer, layers: Math.ceil(count / perLayer) };
}

/** Ragdoll n's pelvis at the start, and its push. */
export function ragdollStart(n: number, count: number, size: number = SHEET.size, pose: Pose = 'lying'): { at: Vec3; push: Vec3 } {
  const { columns, rows, perLayer } = stackLayout(count, size, pose);
  const layer = Math.floor(n / perLayer);
  const k = n % perLayer;
  // A layer that is not full is spread over the whole sheet, every (perLayer / its count)-th cell
  const inLayer = Math.min(perLayer, count - layer * perLayer);
  const cell = Math.floor((k * perLayer) / inLayer);
  const x = ((cell % columns) - (columns - 1) / 2) * STACK.spacing;
  const row = Math.floor(cell / columns) - (rows - 1) / 2;
  const z = pose === 'standing' ? row * STACK.spacing : row * LYING.along + (LYING.length / 2 - 0.85);
  const y = pose === 'standing'
    ? SHEET.height + STACK.drop + capsuleFootToPelvis() + layer * STACK.layer
    : SHEET.height + STACK.drop + LYING.back + layer * LYING.layer;
  return { at: [x, y, z], push: [0.4 * Math.sin(n * 1.7), 0, 0.4 * Math.cos(n * 0.9)] };
}

/** a·b for quaternions [x, y, z, w]. */
function mul(a: Quat, b: Quat): Quat {
  return [
    a[3] * b[0] + a[0] * b[3] + a[1] * b[2] - a[2] * b[1],
    a[3] * b[1] - a[0] * b[2] + a[1] * b[3] + a[2] * b[0],
    a[3] * b[2] + a[0] * b[1] - a[1] * b[0] + a[2] * b[3],
    a[3] * b[3] - a[0] * b[0] - a[1] * b[1] - a[2] * b[2],
  ];
}
/** v turned by q. */
function turn(q: Quat, v: Vec3): Vec3 {
  const [x, y, z, w] = q;
  const t = [2 * (y * v[2] - z * v[1]), 2 * (z * v[0] - x * v[2]), 2 * (x * v[1] - y * v[0])];
  return [v[0] + w * t[0] + (y * t[2] - z * t[1]), v[1] + w * t[1] + (z * t[0] - x * t[2]), v[2] + w * t[2] + (x * t[1] - y * t[0])];
}
/** Lying on the back: −90° about x (the head, +y, to −z; the face, +z, up). */
const ON_BACK: Quat = [-Math.SQRT1_2, 0, 0, Math.SQRT1_2];

/** World options for `count` ragdolls. */
export const worldOptions = (count: number) => ({
  maxBodies: FIXED_BODIES + count * CAPSULE_RAGDOLL_BODIES,
  maxParticles: SHEET_PARTICLES,
  ...WORLD,
  // A cloth particle under a heap touches several limbs
  storage: { growth: 'adaptive', perBody: { manifolds: 2 } },
}) as const;

export interface RagdollCloth {
  cloth: Cloth;
  geometry: THREE.PlaneGeometry;
  ragdolls: CapsuleRagdoll[];
  /** Every ragdoll's bodies, in ragdoll order. */
  bodies: Body[];
  floor: Body;
  walls: Body[];
  /** The sheet's side (m). */
  size: number;
  counts: { ragdolls: number; bodies: number; joints: number; particles: number };
}

/** Measurement options (scripts/ragdoll-cloth.ts); the page uses none. */
export interface RagdollClothOptions { stretch?: number | 'hard'; strainLimit?: number; density?: number; drop?: number; size?: number; pose?: Pose }

/** Build the floor, the pinned cloth, the rim and `count` ragdolls in `world` (made with worldOptions(count)). Throws if it runs out of room. */
export function buildRagdollCloth(world: World, count: number, options: RagdollClothOptions = {}): RagdollCloth {
  const fixed = (size: Vec3, position: Vec3) => {
    const b = world.addBox({ size, position, fixed: true, friction: FRICTION });
    if (!b) throw new Error('buildRagdollCloth: the World has no room for the arena');
    return b;
  };
  const size = options.size ?? SHEET.size;
  const pose = options.pose ?? 'lying';
  const half = size / 2;
  const floor = fixed([size + 8, 0.2, size + 8], [0, -0.1, 0]);
  const wallHeight = RIM.above + RIM.below;
  const wallY = SHEET.height + (RIM.above - RIM.below) / 2;
  const offset = half + RIM.gap + RIM.thickness / 2;
  const long = size + 2 * (RIM.gap + RIM.thickness);
  const walls = [
    fixed([long, wallHeight, RIM.thickness], [0, wallY, -offset]),
    fixed([long, wallHeight, RIM.thickness], [0, wallY, offset]),
    fixed([RIM.thickness, wallHeight, long], [-offset, wallY, 0]),
    fixed([RIM.thickness, wallHeight, long], [offset, wallY, 0]),
  ];
  const geometry = new THREE.PlaneGeometry(size, size, SHEET.n - 1, SHEET.n - 1);
  const pins: number[] = [];
  for (let j = 0; j < SHEET.n; j++) for (let i = 0; i < SHEET.n; i++) if (i === 0 || j === 0 || i === SHEET.n - 1 || j === SHEET.n - 1) pins.push(j * SHEET.n + i);
  const matrix = new THREE.Matrix4().makeTranslation(0, SHEET.height, 0).multiply(new THREE.Matrix4().makeRotationX(-Math.PI / 2));
  const cloth = world.addCloth(geometry, {
    matrix, density: options.density ?? SHEET.density, strainLimit: options.strainLimit ?? SHEET.strainLimit, friction: SHEET.friction, pins,
    ...(options.stretch !== undefined ? { stretch: options.stretch } : {}),
  });
  if (!cloth) throw new Error('buildRagdollCloth: the World has no room for the cloth');
  const ragdolls: CapsuleRagdoll[] = [];
  for (let n = 0; n < count; n++) {
    const { at, push } = ragdollStart(n, count, size, pose);
    if (options.drop !== undefined) at[1] += options.drop - STACK.drop;
    const doll = buildCapsuleRagdoll(world, at);
    for (const b of doll.bodies) {
      if (pose === 'lying') {
        // Turned rigidly about the pelvis: the joints' anchors are in the bodies' frames, so they still meet
        const d = turn(ON_BACK, [b.position[0] - at[0], b.position[1] - at[1], b.position[2] - at[2]]);
        b.set({ position: [at[0] + d[0], at[1] + d[1], at[2] + d[2]], rotation: mul(ON_BACK, b.rotation), velocity: push });
      } else b.set({ velocity: push });
    }
    ragdolls.push(doll);
  }
  const bodies = ragdolls.flatMap((d) => d.bodies);
  return {
    cloth, geometry, ragdolls, bodies, floor, walls, size,
    counts: { ragdolls: count, bodies: bodies.length, joints: count * CAPSULE_RAGDOLL_JOINTS, particles: SHEET_PARTICLES },
  };
}

/**
 * Bodies through the cloth (§7 row 5): every ragdoll body whose centre is over the cloth's plan (inside the pinned
 * edge by a particle radius), with the cloth's surface under or over it found by interpolating the particle centres
 * of the triangle whose plan holds it; a body whose centre is below that surface less a particle radius is through.
 * Also: the lowest (centre − surface) over the bodies on the cloth, bodies off it (outside its plan: over the rim), whether everything is finite, and the farthest body from the origin.
 */
export function throughCloth(scene: RagdollCloth): { through: number; lowest: number; off: number; finite: boolean; farthest: number } {
  const { cloth, bodies } = scene;
  const p = cloth.set.positions;
  const r = cloth.set.radius;
  const t = cloth.topology.triangles;
  // Triangles binned by plan cell
  const cell = (2 * scene.size) / SHEET.n;
  const bins = new Map<string, number[]>();
  const key = (x: number, z: number) => `${Math.floor(x / cell)},${Math.floor(z / cell)}`;
  for (let k = 0; k < t.length; k += 3) {
    const xs = [p[3 * t[k]], p[3 * t[k + 1]], p[3 * t[k + 2]]];
    const zs = [p[3 * t[k] + 2], p[3 * t[k + 1] + 2], p[3 * t[k + 2] + 2]];
    for (let bx = Math.floor(Math.min(...xs) / cell); bx <= Math.floor(Math.max(...xs) / cell); bx++) {
      for (let bz = Math.floor(Math.min(...zs) / cell); bz <= Math.floor(Math.max(...zs) / cell); bz++) {
        const list = bins.get(`${bx},${bz}`);
        if (list) list.push(k);
        else bins.set(`${bx},${bz}`, [k]);
      }
    }
  }
  const surfaceAt = (x: number, z: number): number | null => {
    for (const k of bins.get(key(x, z)) ?? []) {
      const [i, j, l] = [t[k], t[k + 1], t[k + 2]];
      const [x0, z0, x1, z1, x2, z2] = [p[3 * i], p[3 * i + 2], p[3 * j], p[3 * j + 2], p[3 * l], p[3 * l + 2]];
      const det = (z1 - z2) * (x0 - x2) + (x2 - x1) * (z0 - z2);
      if (Math.abs(det) < 1e-12) continue;
      const u = ((z1 - z2) * (x - x2) + (x2 - x1) * (z - z2)) / det;
      const v = ((z2 - z0) * (x - x2) + (x0 - x2) * (z - z2)) / det;
      if (u < 0 || v < 0 || u + v > 1) continue;
      return u * p[3 * i + 1] + v * p[3 * j + 1] + (1 - u - v) * p[3 * l + 1];
    }
    return null;
  };
  let finite = p.every(Number.isFinite);
  let through = 0;
  let off = 0;
  let lowest = Infinity;
  let farthest = 0;
  const edge = scene.size / 2 - r;
  for (const b of bodies) {
    const [x, y, z] = b.position;
    if (![x, y, z].every(Number.isFinite)) { finite = false; continue; }
    farthest = Math.max(farthest, Math.hypot(x, y, z));
    if (Math.abs(x) > edge || Math.abs(z) > edge) { off++; continue; }
    const s = surfaceAt(x, z);
    if (s === null) { off++; continue; }
    lowest = Math.min(lowest, y - s);
    if (y < s - r) through++;
  }
  return { through, lowest, off, finite, farthest };
}
