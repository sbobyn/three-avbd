// Five sheets on a spinning sphere: a scene after NeDO's example (https://github.com/zhojyu/nedo, Apache-2.0; a
// neural solver for cloth and soft bodies), rebuilt from the parameters its release publishes and run by this
// library's solver (STE-3691). No code and no assets are copied: the sheets are THREE.PlaneGeometry, the sphere and
// ground are World bodies. Shared by the page (nedo-sheets.ts), its tests (tests/nedo-sheets.test.ts,
// tests-gpu/nedo-sheets.gpu.test.ts) and scripts/nedo-sheets.ts. Public API only (three-avbd).
//
// The scene, as NeDO states it (THEIRS): five square sheets, side 1.1 m, 51 × 51 vertices, each turned 18° about y
// from the one below, 8 mm apart, the lowest 0.1 m above the top of a sphere of radius 0.2 m resting on the ground.
// Settle 2 s; the sphere turns one full turn about y over 2 s (smootherstep); hold 2 s. Cloth 0.4 kg/m², friction
// 0.6, contact radius 2 mm, dt 1/300 s, 15 iterations; membrane stiffness tri_ke 20 and tri_ka 40, bending edge_ke
// 0.003 (their units).
//
// What differs here, and why (SHEET, LAYER, WORLD below hold the values; measurements in docs/FINDINGS.md, "NeDO
// sheets on a sphere", headless Dawn on an M4 Max only):
// - Contact radius and layer gap. This library's cloth contact is vertex against vertex, particles as spheres
//   (docs/API.md "Self-collision"): a radius under 0.36 × the 22 mm vertex spacing lets a vertex pass between another
//   layer's spheres, so a 2 mm radius cannot keep layers apart here. The radius is SHEET.radius (11 mm, half the
//   spacing) and the layers start LAYER.gap apart, two radii (22 mm against their 8 mm), so that they start touching
//   and not overlapped. The margins (WORLD) let a particle rest a tenth of its radius into what it touches, where the
//   default 1 cm would leave the layers 12 mm apart and let vertices through.
// - The cloth model: a spring on every triangle edge (SHEET.stretch, N/m) and quadratic bending, not NeDO's
//   membrane. Theirs is very soft (20 to 40 in their units), and that matters: with this library's usual 2e4 N/m the
//   sheet is too stiff in shear to be wound up, the sphere slips under it and the sheets turn 0 to 2°. At 40 N/m the
//   lowest sheet turns about 220° of the sphere's 360° and the top one about 165°. No strain limit (it would stiffen
//   the sheet again); edges stretch up to about 30% where the sheets wind up.
// - Step and iterations: dt 1/300 s as theirs, 12 iterations against their 15. The winding is a threshold: at 300 Hz,
//   10, 12, 15 and 40 iterations wind the sheets up alike (217 to 221°), 5 and 8 let the sphere slip (19 to 26°); at
//   240 Hz with 10 it slips, and at 120 Hz particles also pass under the ground. 12 is two above the fewest that hold.
//
// How the sphere's turn reaches the cloth: the sphere is a fixed body moved by Body.moveTo each frame (a kinematic
// body: it slides from its pose to the new one over the frame's steps), so its surface has a velocity in each step
// and the contacts' friction rows drag the particles resting on it; the sheets above are dragged by the particle
// pairs' friction, layer by layer. Nothing is attached.

import * as THREE from 'three/webgpu';
import type { Body, Cloth, Quat, Vec3, World } from '../src/lib/index.ts';

/** NeDO's published values for this scene, for the page and the record (never read by the solver). */
export const THEIRS = { radius: 0.002, gap: 0.008, dt: 1 / 300, iterations: 15, triKe: 20, triKa: 40, edgeKe: 0.003 } as const;

/** One sheet: n × n vertices over `size` m, area density (kg/m²), friction, particle radius (m), and our cloth model's edge stiffness (N/m) and bending (N·m). */
export const SHEET = { n: 51, size: 1.1, density: 0.4, friction: 0.6, radius: 0.011, stretch: 40, bending: 1e-4 } as const;
export const SHEET_PARTICLES = SHEET.n * SHEET.n;
/** Sheets a sphere, the turn between layers (rad), the gap between layers (m) and the lowest layer's height over the sphere's top (m). */
export const LAYER = { count: 5, turn: (18 * Math.PI) / 180, gap: 2 * SHEET.radius, drop: 0.1 } as const;
export const PARTICLES_PER_SPHERE = LAYER.count * SHEET_PARTICLES;
/** The sphere (kinematic), resting on the ground at y = 0. */
export const SPHERE = { radius: 0.2, friction: 0.6 } as const;
export const GROUND = { friction: 0.6, thickness: 0.2 } as const;
/** The timeline (s): settle, one full turn about y with a smootherstep profile, hold. */
export const TIMELINE = { settle: 2, spin: 2, hold: 2, turns: 1 } as const;
export const DURATION = TIMELINE.settle + TIMELINE.spin + TIMELINE.hold;
/** Spheres stand this far apart (m): a sheet's half diagonal is 0.78 m. */
export const SPACING = 1.8;
/** The World's step and iterations, and the margins: a particle rests this fraction of its radius into what it touches. */
export const WORLD = { dt: 1 / 300, iterations: 12, particleMarginFraction: 0.1, particlePairMarginFraction: 0.1 } as const;
/**
 * The sphere counts the page offers and starts at (one sphere: NeDO's scene). Nine is the most offered: headless on
 * an M4 Max with other work on the GPU, a 60 Hz frame of five steps took 26 ms at 1 sphere, 37 at 2, 66 at 4 and
 * 163 at 9 (docs/FINDINGS.md), so none of them reaches real time there and more would be a slide show.
 */
export const COUNTS = [1, 2, 4, 9] as const;
export const START = 1;

/** The sphere's angle about y (rad) at time t (s): 0 through the settle, 2π(6f⁵ − 15f⁴ + 10f³) through the spin, then held. */
export function sphereAngleAt(t: number): number {
  const f = Math.min(Math.max((t - TIMELINE.settle) / TIMELINE.spin, 0), 1);
  return 2 * Math.PI * TIMELINE.turns * f * f * f * (f * (6 * f - 15) + 10);
}
/** A turn of `angle` rad about y as a quaternion. */
export const turnAboutY = (angle: number): Quat => [0, Math.sin(angle / 2), 0, Math.cos(angle / 2)];

export interface SphereLayout { count: number; columns: number; rows: number }
/** A near-square grid for `count` spheres, centred on the origin. */
export function sphereLayout(count: number): SphereLayout {
  if (!Number.isSafeInteger(count) || count < 1) throw new RangeError('sphereLayout: count is a positive integer');
  const columns = Math.ceil(Math.sqrt(count));
  return { count, columns, rows: Math.ceil(count / columns) };
}
/** Sphere k's centre. */
export function sphereAt(layout: SphereLayout, k: number): Vec3 {
  const c = k % layout.columns, r = Math.floor(k / layout.columns);
  return [(c - (layout.columns - 1) / 2) * SPACING, SPHERE.radius, (r - (layout.rows - 1) / 2) * SPACING];
}
/** Layer j's height (particle centres, m): the lowest LAYER.drop above the sphere's top. */
export const layerHeight = (j: number): number => 2 * SPHERE.radius + LAYER.drop + j * LAYER.gap;
/** Layer j of the sphere at `centre`: flat, turned LAYER.turn·j about y. */
export function sheetMatrix(centre: Vec3, j: number): THREE.Matrix4 {
  return new THREE.Matrix4().makeTranslation(centre[0], layerHeight(j), centre[2])
    .multiply(new THREE.Matrix4().makeRotationY(LAYER.turn * j))
    .multiply(new THREE.Matrix4().makeRotationX(-Math.PI / 2));
}

/** Options the measurement script varies; the page and the tests pass none. */
export interface Variation { dt?: number; iterations?: number; particleCcd?: boolean | 'particles'; particleIterations?: number }
/** Cloth values the measurement script varies. */
export interface ClothVariation { stretch?: number; bending?: number; strainLimit?: number; friction?: number }

/** World options for `count` spheres. */
export function worldOptions(count: number, vary: Variation = {}) {
  return {
    maxBodies: count + 1,
    maxParticles: count * PARTICLES_PER_SPHERE,
    ...WORLD,
    ...vary,
    // Stacked layers: a particle touches several of the layer above and below, more than adaptive storage's start
    storage: { growth: 'adaptive', perBody: { pairs: 8, manifolds: 8, contacts: 16 } },
  } as const;
}

export interface NedoSheets {
  layout: SphereLayout;
  ground: Body;
  spheres: Body[];
  centres: Vec3[];
  /** sheets[k][j]: layer j (0 the lowest) of sphere k. */
  sheets: Cloth[][];
  geometry: THREE.PlaneGeometry;
  radius: number;
  counts: { spheres: number; sheets: number; particles: number };
}

/** Build `count` spheres, each under its five sheets, in `world` (made with worldOptions(count)). */
export function buildNedoSheets(world: World, count: number, vary: ClothVariation = {}): NedoSheets {
  const material = { stretch: SHEET.stretch, bending: SHEET.bending, friction: SHEET.friction, ...vary };
  const layout = sphereLayout(count);
  const extent = Math.max(layout.columns, layout.rows) * SPACING + 2;
  const ground = world.addBox({ size: [extent, GROUND.thickness, extent], position: [0, -GROUND.thickness / 2, 0], fixed: true, friction: GROUND.friction });
  if (!ground) throw new Error('buildNedoSheets: the World has no room for the ground');
  const geometry = new THREE.PlaneGeometry(SHEET.size, SHEET.size, SHEET.n - 1, SHEET.n - 1);
  const spheres: Body[] = [], centres: Vec3[] = [], sheets: Cloth[][] = [];
  for (let k = 0; k < count; k++) {
    const centre = sphereAt(layout, k);
    const sphere = world.addSphere({ radius: SPHERE.radius, position: [...centre], fixed: true, friction: SPHERE.friction });
    if (!sphere) throw new Error(`buildNedoSheets: the World has no room for sphere ${k + 1} of ${count}`);
    const layers: Cloth[] = [];
    for (let j = 0; j < LAYER.count; j++) {
      const cloth = world.addCloth(geometry, {
        matrix: sheetMatrix(centre, j), density: SHEET.density, thickness: SHEET.radius, ...material, selfCollision: true,
      });
      if (!cloth) throw new Error(`buildNedoSheets: the World has no room for sheet ${j + 1} of sphere ${k + 1}`);
      layers.push(cloth);
    }
    spheres.push(sphere);
    centres.push(centre);
    sheets.push(layers);
  }
  return { layout, ground, spheres, centres, sheets, geometry, radius: SHEET.radius, counts: { spheres: count, sheets: count * LAYER.count, particles: count * PARTICLES_PER_SPHERE } };
}

/** Turn every sphere to its angle at time t (s): the kinematic move the next update's steps slide through. */
export function turnSpheres(scene: NedoSheets, t: number): void {
  const rotation = turnAboutY(sphereAngleAt(t));
  for (let k = 0; k < scene.spheres.length; k++) scene.spheres[k].moveTo(scene.centres[k], rotation);
}

/**
 * How far particle centres are inside sphere k and under the ground, from the last readback (m, the deepest; negative:
 * none is): sphere, its radius less the nearest centre's distance from its centre; ground, the lowest centre's depth
 * under y = 0. `finite`: every coordinate is.
 */
export function depths(scene: NedoSheets, k: number): { sphere: number; ground: number; finite: boolean } {
  const [cx, cy, cz] = scene.centres[k];
  let sphere = -Infinity, ground = -Infinity, finite = true;
  for (const sheet of scene.sheets[k]) {
    const p = sheet.set.positions;
    for (let i = 0; i < p.length; i += 3) {
      if (!Number.isFinite(p[i]) || !Number.isFinite(p[i + 1]) || !Number.isFinite(p[i + 2])) finite = false;
      sphere = Math.max(sphere, SPHERE.radius - Math.hypot(p[i] - cx, p[i + 1] - cy, p[i + 2] - cz));
      ground = Math.max(ground, -p[i + 1]);
    }
  }
  return { sphere, ground, finite };
}

/** The edges of sphere k's sheets against their rest lengths, from the last readback: the largest and the mean stretch (0.1: 10% longer). */
export function strains(scene: NedoSheets, k: number): { max: number; mean: number } {
  let max = -Infinity, sum = 0, count = 0;
  for (const sheet of scene.sheets[k]) {
    const p = sheet.set.positions, rest = sheet.topology.positions, e = sheet.topology.edges;
    for (let i = 0; i < e.length; i += 2) {
      const [a, b] = [3 * e[i], 3 * e[i + 1]];
      const strain = Math.hypot(p[a] - p[b], p[a + 1] - p[b + 1], p[a + 2] - p[b + 2]) / Math.hypot(rest[a] - rest[b], rest[a + 1] - rest[b + 1], rest[a + 2] - rest[b + 2]) - 1;
      max = Math.max(max, strain);
      sum += strain;
      count++;
    }
  }
  return { max, mean: sum / count };
}

/**
 * Layer order over sphere k, from the last readback: for each vertex of each layer but the lowest, the layer below
 * is looked up in the vertical line through the vertex. Where that line crosses the layer below exactly once (no
 * fold there), the vertex is `measured`, and `ordered` when it is above the crossing. Returns the counts over the
 * four layer pairs and the number of vertices looked at.
 */
export function layerOrder(scene: NedoSheets, k: number): { vertices: number; measured: number; ordered: number } {
  const layers = scene.sheets[k];
  let vertices = 0, measured = 0, ordered = 0;
  const cell = 2 * SHEET.size / (SHEET.n - 1);
  for (let j = 1; j < layers.length; j++) {
    const below = layers[j - 1].set.positions, t = layers[j - 1].topology.triangles;
    // The lower layer's triangles by the plan cells their boxes cover
    const grid = new Map<number, number[]>();
    const key = (x: number, z: number) => Math.floor(x / cell) * 65536 + Math.floor(z / cell);
    for (let f = 0; f < t.length; f += 3) {
      const [a, b, c] = [3 * t[f], 3 * t[f + 1], 3 * t[f + 2]];
      const x0 = Math.min(below[a], below[b], below[c]), x1 = Math.max(below[a], below[b], below[c]);
      const z0 = Math.min(below[a + 2], below[b + 2], below[c + 2]), z1 = Math.max(below[a + 2], below[b + 2], below[c + 2]);
      for (let gx = Math.floor(x0 / cell); gx <= Math.floor(x1 / cell); gx++) for (let gz = Math.floor(z0 / cell); gz <= Math.floor(z1 / cell); gz++) {
        const list = grid.get(gx * 65536 + gz);
        if (list) list.push(f);
        else grid.set(gx * 65536 + gz, [f]);
      }
    }
    const p = layers[j].set.positions;
    for (let i = 0; i < p.length; i += 3) {
      vertices++;
      const x = p[i], z = p[i + 2];
      let crossings = 0, y = 0;
      for (const f of grid.get(key(x, z)) ?? []) {
        const [a, b, c] = [3 * t[f], 3 * t[f + 1], 3 * t[f + 2]];
        const det = (below[b + 2] - below[c + 2]) * (below[a] - below[c]) + (below[c] - below[b]) * (below[a + 2] - below[c + 2]);
        if (Math.abs(det) < 1e-12) continue;
        const u = ((below[b + 2] - below[c + 2]) * (x - below[c]) + (below[c] - below[b]) * (z - below[c + 2])) / det;
        const v = ((below[c + 2] - below[a + 2]) * (x - below[c]) + (below[a] - below[c]) * (z - below[c + 2])) / det;
        const w = 1 - u - v;
        // Half-open, so a line through a shared edge counts one triangle
        if (u < 0 || v < 0 || w <= 0) continue;
        crossings++;
        y = u * below[a + 1] + v * below[b + 1] + w * below[c + 1];
      }
      if (crossings !== 1) continue;
      measured++;
      if (p[i + 1] > y) ordered++;
    }
  }
  return { vertices, measured, ordered };
}

/**
 * How far a layer has turned about its sphere's axis, summed over readbacks (so more than half a turn is counted;
 * read at least every 0.25 s): the mean turn of the particles that started TURN_PATCH from the axis, which lie on
 * the sphere's cap.
 */
export const TURN_PATCH = { inner: 0.03, outer: 0.12 } as const;
export class TurnTracker {
  /** Radians about +y, the way the sphere turns for a positive angle. */
  angle = 0;
  private readonly patch: number[] = [];
  private last: Float32Array;
  private readonly cloth: Cloth;
  private readonly centre: Vec3;
  constructor(cloth: Cloth, centre: Vec3) {
    this.cloth = cloth;
    this.centre = centre;
    const p = cloth.set.positions;
    for (let i = 0; i < p.length / 3; i++) {
      const rho = Math.hypot(p[3 * i] - centre[0], p[3 * i + 2] - centre[2]);
      if (rho >= TURN_PATCH.inner && rho <= TURN_PATCH.outer) this.patch.push(i);
    }
    this.last = p;
  }
  /** After a readback: add the turn since the last call. */
  update(): number {
    const p = this.cloth.set.positions;
    let sin = 0, cos = 0;
    for (const i of this.patch) {
      const ax = this.last[3 * i] - this.centre[0], az = this.last[3 * i + 2] - this.centre[2];
      const bx = p[3 * i] - this.centre[0], bz = p[3 * i + 2] - this.centre[2];
      // A turn of θ about +y takes (x, z) to (x cos θ + z sin θ, z cos θ − x sin θ)
      sin += az * bx - ax * bz;
      cos += ax * bx + az * bz;
    }
    this.angle += Math.atan2(sin, cos);
    this.last = p;
    return this.angle;
  }
}
