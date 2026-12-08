// The twisting cloth (STE-3691): a scene after NeDO's example "twist" (https://github.com/zhojyu/nedo, Apache-2.0),
// rebuilt from its published parameters (examples/configs/twist.yaml and the scene's set-up in examples/scenes.py) and
// run by this library's solver through the public World API. No code or assets of theirs: their sheet is a mesh they
// ship (its size and vertex count are not in the configuration); this one is a THREE.PlaneGeometry. Shared by the
// page (nedo-twist.ts), the tests and scripts/nedo-twist.ts.
//
// NeDO's scene (THEIRS): a sheet whose lowest and highest rows (along y) are held; each held row turns about the y
// axis, the two in opposite senses, 3 turns each at 60°/s (18 s, 6 turns between the ends), then stops. No gravity.
// Cloth 0.4 kg/m², friction 0.2, contact radius 1.5 mm, membrane stiffness tri_ke 50 and tri_ka 50, bending edge_ke
// 0.005 (their units); dt 1/600 s, 10 iterations.
//
// This is a test of cloth against itself: wrung six turns, the sheet has to wind into a rope without passing
// through itself.
//
// LIMIT, stated plainly: this library's cloth self-contact is vertex against vertex only (addCloth
// `selfCollision`: each particle a sphere of `thickness`; docs/API.md "Self-collision"). There is no vertex–triangle
// and no edge–edge contact, and contact is found once a step. A sheet's own particles do not collide at all unless
// `selfCollision` is asked for. What that does to this scene is measured, not hidden: selfIntersections below counts
// the edges of the sheet that pierce one of its triangles, and docs/FINDINGS.md "NeDO twisting cloth" has the
// counts with self-collision off and on, and what a self-contact slice would need.
//
// What differs from NeDO's values, and why (SHEET, WORLD):
// - Contact radius: SHEET.radius, half the vertex spacing, against their 1.5 mm. Vertex spheres under 0.36 × the
//   spacing leave gaps a vertex passes through, so a 1.5 mm radius cannot keep two layers apart here. The wrung rope
//   is therefore thicker than theirs.
// - The cloth model: a spring on every triangle edge (SHEET.stretch, N/m) and quadratic bending, not their membrane;
//   as soft as theirs (50), as examples/nedo-sheets-scene.ts found it must be.
// - The held rows are pinned to two kinematic targets (World.addTargets, attach with stiffness 'pin') that the scene
//   turns each frame (TwistScene.frame), where they prescribe the vertices.
// - Step and iterations (WORLD): 1/240 s against their 1/600 s, 10 iterations as theirs. At 600 Hz, at 20
//   iterations, and with a cloth 4 and 10 times stiffer, the sheet still passed through itself (the stiffer ones
//   sooner): the twist stretches the edges whatever the stiffness, since the held rows stay 1 m apart.

import * as THREE from 'three/webgpu';
import type { Cloth, TargetGroup, World } from '../src/lib/index.ts';

type Vec3 = [number, number, number];

/** NeDO's published values (for the page and the record; never read by the solver). */
export const THEIRS = { turns: 3, rate: (60 * Math.PI) / 180, density: 0.4, friction: 0.2, radius: 0.0015, triKe: 50, triKa: 50, edgeKe: 0.005, dt: 1 / 600, iterations: 10 } as const;
/** The sheet: n × n vertices over `size` m, held along its two rows at y = ±size/2. Area density (kg/m²), friction, particle radius (m), edge stiffness (N/m), bending (N·m). */
export const SHEET = { n: 41, size: 1, density: THEIRS.density, friction: THEIRS.friction, radius: 0.0125, stretch: 50, bending: 1e-4 } as const;
export const SHEET_PARTICLES = SHEET.n * SHEET.n;
/** The twist: turns each end makes, its rate (rad/s), and how long it takes (s). */
export const TWIST = { turns: THEIRS.turns, rate: THEIRS.rate, seconds: (2 * Math.PI * THEIRS.turns) / THEIRS.rate } as const;
export const WORLD = { dt: 1 / 240, iterations: 10, gravity: [0, 0, 0] as Vec3, particleMarginFraction: 0.1, particlePairMarginFraction: 0.1 } as const;
/**
 * The sheet counts the page offers and starts at (one: NeDO's scene). Four is the most: headless on an M4 Max with
 * other work on the GPU one wrung sheet took 7 to 21 ms a step, four steps a frame (docs/FINDINGS.md).
 */
export const COUNTS = [1, 2, 4] as const;
export const START = 1;
/** Sheets stand this far apart (m). */
export const SPACING = 1.6;

/** The angle (rad) each end has turned by time t (s): TWIST.rate until TWIST.turns turns, then held. The top end turns by +angle about y, the bottom by −angle. */
export const twistAngleAt = (t: number): number => TWIST.rate * Math.min(Math.max(t, 0), TWIST.seconds);

/** Sheet k's centre: a near-square grid in x and z. */
export function sheetAt(count: number, k: number): Vec3 {
  const columns = Math.ceil(Math.sqrt(count));
  const rows = Math.ceil(count / columns);
  return [((k % columns) - (columns - 1) / 2) * SPACING, 0, (Math.floor(k / columns) - (rows - 1) / 2) * SPACING];
}

/** Options the measurement script varies; the page and the tests pass none but `selfCollision`. */
export interface Variation { dt?: number; iterations?: number }
export interface ClothVariation { selfCollision?: boolean; stretch?: number; bending?: number; radius?: number; strainLimit?: number }

/** World options for `count` sheets. */
export function worldOptions(count: number, vary: Variation = {}) {
  return {
    maxBodies: 1,
    maxParticles: count * SHEET_PARTICLES,
    maxTargets: 2 * count,
    ...WORLD,
    ...vary,
    // Wrung tight, a particle touches many others: more than adaptive storage's start
    storage: { growth: 'adaptive', perBody: { pairs: 8, manifolds: 8, contacts: 16 } },
  } as const;
}

export interface NedoTwist {
  sheets: Cloth[];
  centres: Vec3[];
  geometry: THREE.PlaneGeometry;
  /** Two targets a sheet: sheet k's bottom row is pinned to target 2k, its top row to 2k + 1. */
  targets: TargetGroup;
  /** Each sheet's held particles (bottom row then top row). */
  held: Uint32Array;
  selfCollision: boolean;
  counts: { sheets: number; particles: number; triangles: number };
  /** Pose every target for time t (s): call before world.update or world.step. */
  frame(t: number): void;
}

/** Build `count` sheets in `world` (made with worldOptions(count)), each held by its two rows; `selfCollision` default true. */
export function buildNedoTwist(world: World, count: number, vary: ClothVariation = {}): NedoTwist {
  const { selfCollision = true, radius = SHEET.radius, ...material } = vary;
  const geometry = new THREE.PlaneGeometry(SHEET.size, SHEET.size, SHEET.n - 1, SHEET.n - 1);
  const centres = Array.from({ length: count }, (_, k) => sheetAt(count, k));
  const poses = new Float32Array(7 * 2 * count);
  const pose = (t: number) => {
    const half = twistAngleAt(t) / 2;
    centres.forEach((c, k) => {
      poses.set([c[0], -SHEET.size / 2, c[2], 0, Math.sin(-half), 0, Math.cos(-half)], 14 * k);
      poses.set([c[0], SHEET.size / 2, c[2], 0, Math.sin(half), 0, Math.cos(half)], 14 * k + 7);
    });
    return poses;
  };
  const targets = world.addTargets(2 * count, pose(0));
  if (!targets) throw new Error(`buildNedoTwist: the World has no room for ${2 * count} targets`);
  const sheets: Cloth[] = [];
  // PlaneGeometry's vertex j·n + i: row j runs from the top (y = +size/2) down
  const top = Array.from({ length: SHEET.n }, (_, i) => i);
  const bottom = Array.from({ length: SHEET.n }, (_, i) => (SHEET.n - 1) * SHEET.n + i);
  centres.forEach((c, k) => {
    const cloth = world.addCloth(geometry, {
      matrix: new THREE.Matrix4().makeTranslation(c[0], c[1], c[2]), density: SHEET.density, friction: SHEET.friction, thickness: radius,
      stretch: SHEET.stretch, bending: SHEET.bending, ...material, ...(selfCollision ? { selfCollision: true } : {}),
    });
    if (!cloth) throw new Error(`buildNedoTwist: the World has no room for sheet ${k + 1} of ${count}`);
    const map = cloth.topology.renderToParticle;
    world.attach(cloth.set, bottom.map((v) => map[v]), targets.target(2 * k), { stiffness: 'pin' });
    world.attach(cloth.set, top.map((v) => map[v]), targets.target(2 * k + 1), { stiffness: 'pin' });
    sheets.push(cloth);
  });
  return {
    sheets, centres, geometry, targets, held: Uint32Array.from([...bottom, ...top]), selfCollision,
    counts: { sheets: count, particles: count * SHEET_PARTICLES, triangles: count * 2 * (SHEET.n - 1) ** 2 },
    frame(t) { targets.setPoses(pose(t)); },
  };
}

/**
 * How many of a sheet's edges pierce one of its triangles (as last read back): the count of (edge, triangle) pairs,
 * sharing no particle, where the edge's segment crosses the triangle. 0 for a sheet that has not passed through
 * itself; every crossing of two layers leaves some. Brute force behind a bounding-box test (a 41 × 41 sheet: 4,880
 * edges against 3,200 triangles).
 */
export const selfIntersections = (cloth: Cloth): number => countCrossings(cloth.set.positions, cloth.topology.edges, cloth.topology.triangles);

/** selfIntersections on plain arrays: positions x, y, z each; edges two particles each; triangles three each. */
export function countCrossings(p: ArrayLike<number>, edges: ArrayLike<number>, triangles: ArrayLike<number>): number {
  const T = triangles.length / 3;
  const box = new Float64Array(6 * T);
  for (let t = 0; t < T; t++) {
    for (let c = 0; c < 3; c++) {
      const [a, b, d] = [p[3 * triangles[3 * t] + c], p[3 * triangles[3 * t + 1] + c], p[3 * triangles[3 * t + 2] + c]];
      box[6 * t + c] = Math.min(a, b, d);
      box[6 * t + 3 + c] = Math.max(a, b, d);
    }
  }
  let count = 0;
  for (let e = 0; e < edges.length; e += 2) {
    const i = edges[e], j = edges[e + 1];
    const ax = p[3 * i], ay = p[3 * i + 1], az = p[3 * i + 2];
    const dx = p[3 * j] - ax, dy = p[3 * j + 1] - ay, dz = p[3 * j + 2] - az;
    const lx = Math.min(ax, ax + dx), hx = Math.max(ax, ax + dx), ly = Math.min(ay, ay + dy), hy = Math.max(ay, ay + dy), lz = Math.min(az, az + dz), hz = Math.max(az, az + dz);
    for (let t = 0; t < T; t++) {
      const o = 6 * t;
      if (hx < box[o] || lx > box[o + 3] || hy < box[o + 1] || ly > box[o + 4] || hz < box[o + 2] || lz > box[o + 5]) continue;
      const a = triangles[3 * t], b = triangles[3 * t + 1], c = triangles[3 * t + 2];
      if (a === i || a === j || b === i || b === j || c === i || c === j) continue;
      // Möller–Trumbore, the segment as a ray with t in (0, 1)
      const e1x = p[3 * b] - p[3 * a], e1y = p[3 * b + 1] - p[3 * a + 1], e1z = p[3 * b + 2] - p[3 * a + 2];
      const e2x = p[3 * c] - p[3 * a], e2y = p[3 * c + 1] - p[3 * a + 1], e2z = p[3 * c + 2] - p[3 * a + 2];
      const px = dy * e2z - dz * e2y, py = dz * e2x - dx * e2z, pz = dx * e2y - dy * e2x;
      const det = e1x * px + e1y * py + e1z * pz;
      if (Math.abs(det) < 1e-18) continue;
      const sx = ax - p[3 * a], sy = ay - p[3 * a + 1], sz = az - p[3 * a + 2];
      const u = (sx * px + sy * py + sz * pz) / det;
      if (u <= 0 || u >= 1) continue;
      const qx = sy * e1z - sz * e1y, qy = sz * e1x - sx * e1z, qz = sx * e1y - sy * e1x;
      const v = (dx * qx + dy * qy + dz * qz) / det;
      if (v <= 0 || u + v >= 1) continue;
      const s = (e2x * qx + e2y * qy + e2z * qz) / det;
      if (s > 0 && s < 1) count++;
    }
  }
  return count;
}

/**
 * A sheet as last read back: finiteness, its largest edge strain (rest lengths from the flat sheet), its waist (m: the
 * farthest from the axis of the particles that started in the middle fifth of its height; half the sheet's width
 * flat, the rope's radius wrung), the fastest particle (m/s).
 */
export function sheetState(cloth: Cloth, centre: Vec3): { finite: boolean; strain: number; reach: number; speed: number } {
  const p = cloth.set.positions, v = cloth.set.velocities, rest = cloth.topology.positions, { edges } = cloth.topology;
  let finite = true, strain = 0, reach = 0, speed = 0;
  for (let i = 0; i < p.length; i += 3) {
    if (!Number.isFinite(p[i] + p[i + 1] + p[i + 2])) finite = false;
    if (Math.abs(rest[i + 1] - centre[1]) <= SHEET.size / 10) reach = Math.max(reach, Math.hypot(p[i] - centre[0], p[i + 2] - centre[2]));
    speed = Math.max(speed, Math.hypot(v[i], v[i + 1], v[i + 2]));
  }
  for (let e = 0; e < edges.length; e += 2) {
    const a = 3 * edges[e], b = 3 * edges[e + 1];
    const now = Math.hypot(p[a] - p[b], p[a + 1] - p[b + 1], p[a + 2] - p[b + 2]);
    const was = Math.hypot(rest[a] - rest[b], rest[a + 1] - rest[b + 1], rest[a + 2] - rest[b + 2]);
    strain = Math.max(strain, now / was - 1);
  }
  return { finite, strain, reach, speed };
}
