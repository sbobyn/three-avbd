// The cloth pile's scene (STE-3653 D3-11, docs/CLOTH_DESIGN.md §7 row 4): self-colliding 32 × 32 sheets dropped in a
// column onto a fixed sphere and a fixed box on a floor, through the public World API. Shared by the page
// (cloth-pile.ts), its tests (tests/cloth-pile.test.ts, tests-gpu/cloth-pile.gpu.test.ts) and scripts/cloth-pile.ts,
// which also has the measures (closestPair, pileOverBox).
//
// The setup is scripts/cloth-self-collision.ts' `pile` (the C1 measurement at the design's scale): 1 m sheets of
// 32 × 32 particles (3.2 cm apart, radius 'auto': 16.1 mm), 0.2 kg/m², friction 0.5, `selfCollision`, each turned
// 0.65 rad about y from the last and 7 cm above it. The C1 measurement ran dt 1/60 and 20 iterations; here, from 32
// sheets up, the settled pile at 60 Hz kept pairs closer than a radius and at 64 sheets sank to 0.73 of its stacked
// height, where dt 1/120 and 10 iterations (the same iterations a second) held every bound at every count
// (docs/FINDINGS.md, "The cloth pile").
//
// Since STE-3737 (2026-12-04) the page also offers 60 Hz with 20 iterations and particleCcd 'particles' (STE-3728:
// speculative contacts for moving particle pairs, between particles only), which held the 60 Hz pile's bounds at 32
// and 64 sheets (docs/FINDINGS.md, "The particle-pair scope"); and it turns self-collision off and on mid-run through
// the public World.setSelfCollision (setPileSelfCollision).

import * as THREE from 'three/webgpu';
import type { Body, Cloth, World } from 'three-avbd';

/** One sheet: n × n particles over `size` metres, its area density, friction. */
export const SHEET = { n: 32, size: 1, density: 0.2, friction: 0.5 } as const;
export const SHEET_PARTICLES = SHEET.n * SHEET.n;
/** The props the pile falls on (fixed), and the floor's top at y 0. */
export const SPHERE = { radius: 0.3, position: [-0.35, 0.3, 0] as const };
export const BOX = { size: 0.5, position: [0.4, 0.25, 0] as const };
export const FLOOR = { size: 4, friction: 0.5 } as const;
/** The first sheet's height, the height between sheets (m) and the turn between sheets (rad). */
export const DROP = { first: 0.75, step: 0.07, turn: 0.65, jitter: 0.05 } as const;
export const WORLD = { dt: 1 / 120, iterations: 10 } as const;
/**
 * The rates the page offers: 'hz120' (WORLD, the default) and 'hz60', at half the steps a second with twice the
 * iterations and particleCcd 'particles' (pads only particle pairs: the sheets against each other and themselves).
 */
export const RATES = {
  hz120: { label: '120 Hz', ...WORLD },
  hz60: { label: '60 Hz + particleCcd', dt: 1 / 60, iterations: 20, particleCcd: 'particles' },
} as const;
export type Rate = keyof typeof RATES;
/** The World's contact margin (default; particle pairs rest this far past touching). */
export const MARGIN = 0.01;
/** The counts the page offers and starts at. */
export const COUNTS = [4, 8, 16, 32, 64] as const;
export const START = 8;

/** A repeatable four-sheet landing. At 60 Hz the top sheet can fall about 72 mm in a
 * step before reaching the floor. Predict contacts with the props as well as between
 * sheets. A 20 mm radius leaves 18 mm after the prop margin, just over half the
 * grid spacing, so a diagonal can bend around the box edge (STE-3752). */
export const REPLAY = {
  count: 4, rate: 'hz60', thickness: 0.02,
  options: {
    particleContactDistance: 0.08, particleMarginFraction: 0.1, clashFallback: 'serial',
    storage: { growth: 'adaptive', perBody: { pairs: 6, manifolds: 4, contacts: 16 } },
  },
} as const;

/** World options for `sheets` sheets at `rate` (default 'hz120': WORLD). */
export function worldOptions(sheets: number, rate: Rate = 'hz120') {
  const base = { maxBodies: 8, maxParticles: sheets * SHEET_PARTICLES };
  if (rate === 'hz120') return { ...base, ...WORLD };
  const { dt, iterations, particleCcd } = RATES[rate];
  return { ...base, dt, iterations, particleCcd };
}

/** Sheet k's placement: flat, turned DROP.turn·k about y, DROP.step·k above the first, nudged by the jitter. */
export function sheetMatrix(k: number): THREE.Matrix4 {
  const jitter = DROP.jitter * Math.sin(1.7 * k);
  return new THREE.Matrix4().makeTranslation(jitter, DROP.first + DROP.step * k, -jitter)
    .multiply(new THREE.Matrix4().makeRotationY(DROP.turn * k))
    .multiply(new THREE.Matrix4().makeRotationX(-Math.PI / 2));
}

export interface ClothPile {
  sheets: Cloth[];
  geometry: THREE.PlaneGeometry;
  floor: Body;
  sphere: Body;
  box: Body;
  /** Every sheet's particle radius (m). */
  radius: number;
  counts: { sheets: number; particles: number; bodies: number };
}

/** Build `count` sheets and the props in `world` (made with worldOptions(count)). Throws if the World runs out of room. */
export function buildClothPile(world: World, count: number, thickness: number | 'auto' = 'auto'): ClothPile {
  const floor = world.addBox({ size: [FLOOR.size, 0.2, FLOOR.size], position: [0, -0.1, 0], fixed: true, friction: FLOOR.friction });
  const sphere = world.addSphere({ radius: SPHERE.radius, position: [...SPHERE.position], fixed: true, friction: SHEET.friction });
  const box = world.addBox({ size: [BOX.size, BOX.size, BOX.size], position: [...BOX.position], fixed: true, friction: SHEET.friction });
  if (!floor || !sphere || !box) throw new Error('buildClothPile: the World has no room for the props');
  const geometry = new THREE.PlaneGeometry(SHEET.size, SHEET.size, SHEET.n - 1, SHEET.n - 1);
  const sheets: Cloth[] = [];
  for (let k = 0; k < count; k++) {
    const cloth = world.addCloth(geometry, { matrix: sheetMatrix(k), density: SHEET.density, friction: SHEET.friction, selfCollision: true, thickness });
    if (!cloth) throw new Error(`buildClothPile: the World has no room for sheet ${k + 1} of ${count}`);
    sheets.push(cloth);
  }
  return { sheets, geometry, floor, sphere, box, radius: sheets[0].set.radius, counts: { sheets: count, particles: count * SHEET_PARTICLES, bodies: 3 } };
}

/**
 * Turn every sheet's self-collision off or on from the next step, through the public World.setSelfCollision (STE-3737).
 * The pairs addCloth keeps apart (edges; a hinge's opposite vertices while its edge holds) stay registered, so turning
 * it back on keeps them apart again. Returns whether the sheets now self-collide (World.isSelfColliding).
 */
export function setPileSelfCollision(world: World, pile: ClothPile, on: boolean): boolean {
  for (const sheet of pile.sheets) world.setSelfCollision(sheet.set, on);
  return pile.sheets.every((sheet) => world.isSelfColliding(sheet.set));
}

/**
 * The closest two particles over the sheets that no edge joins and that are not a hinge's two opposite vertices
 * (the pairs `selfCollision` excludes), and how many such pairs are closer than `under`. A grid of `cell`-sized
 * cells (≥ the largest distance asked about); pairs farther than `cell` count as `cell`.
 */
export function closestPair(sheets: readonly Cloth[], cell: number, under: number): { min: number; under: number; finite: boolean } {
  const pos: number[] = [];
  const sheetOf: number[] = [];
  const excluded = sheets.map((c) => {
    const set = new Set<number>();
    const n = c.set.count;
    const e = c.topology.edges;
    for (let k = 0; k < e.length; k += 2) set.add(Math.min(e[k], e[k + 1]) * n + Math.max(e[k], e[k + 1]));
    const h = c.topology.bendPairs;
    for (let k = 0; k < h.length; k += 2) set.add(Math.min(h[k], h[k + 1]) * n + Math.max(h[k], h[k + 1]));
    return set;
  });
  const local: number[] = [];
  sheets.forEach((c, s) => {
    const p = c.set.positions;
    for (let i = 0; i < c.set.count; i++) {
      pos.push(p[3 * i], p[3 * i + 1], p[3 * i + 2]);
      sheetOf.push(s);
      local.push(i);
    }
  });
  let finite = true;
  for (const v of pos) if (!Number.isFinite(v)) finite = false;
  const grid = new Map<string, number[]>();
  const key = (x: number, y: number, z: number) => `${x},${y},${z}`;
  const n = pos.length / 3;
  for (let i = 0; i < n; i++) {
    const k = key(Math.floor(pos[3 * i] / cell), Math.floor(pos[3 * i + 1] / cell), Math.floor(pos[3 * i + 2] / cell));
    const list = grid.get(k);
    if (list) list.push(i);
    else grid.set(k, [i]);
  }
  let min = cell;
  let count = 0;
  for (let i = 0; i < n; i++) {
    const [cx, cy, cz] = [Math.floor(pos[3 * i] / cell), Math.floor(pos[3 * i + 1] / cell), Math.floor(pos[3 * i + 2] / cell)];
    for (let dx = -1; dx <= 1; dx++) for (let dy = -1; dy <= 1; dy++) for (let dz = -1; dz <= 1; dz++) {
      for (const j of grid.get(key(cx + dx, cy + dy, cz + dz)) ?? []) {
        if (j <= i) continue;
        if (sheetOf[i] === sheetOf[j]) {
          const [a, b] = [Math.min(local[i], local[j]), Math.max(local[i], local[j])];
          if (excluded[sheetOf[i]].has(a * sheets[sheetOf[i]].set.count + b)) continue;
        }
        const d = Math.hypot(pos[3 * i] - pos[3 * j], pos[3 * i + 1] - pos[3 * j + 1], pos[3 * i + 2] - pos[3 * j + 2]);
        if (d < min) min = d;
        if (d < under) count++;
      }
    }
  }
  return { min, under: count, finite };
}

/**
 * The pile over the box's top, column by column (§7 row 4's "pile height within 20% of the stacked thickness"): at a
 * grid of points over the top (inset by a particle radius), every sheet triangle whose plan contains the point gives
 * a layer at its interpolated height; a column of L ≥ 2 layers (one with the box's top under it) should have its top
 * layer's centre at the stacked height (r − margin) + (L − 1)·(2r − margin) above the top: a layer resting on the
 * box sits r − margin above it, and each one on another 2r − margin above that one. Returns each column's ratio of
 * measured to stacked height, and the layer counts.
 */
export function pileOverBox(pile: ClothPile, samples = 9): { ratios: number[]; layers: number[] } {
  const top = BOX.position[1] + BOX.size / 2;
  const r = pile.radius;
  const inset = BOX.size / 2 - r;
  const ratios: number[] = [];
  const layers: number[] = [];
  for (let a = 0; a < samples; a++) for (let b = 0; b < samples; b++) {
    const x = BOX.position[0] - inset + (2 * inset * a) / (samples - 1);
    const z = BOX.position[2] - inset + (2 * inset * b) / (samples - 1);
    const ys: number[] = [];
    for (const sheet of pile.sheets) {
      const p = sheet.set.positions;
      const t = sheet.topology.triangles;
      for (let k = 0; k < t.length; k += 3) {
        const [i, j, l] = [t[k], t[k + 1], t[k + 2]];
        const [x0, z0, x1, z1, x2, z2] = [p[3 * i], p[3 * i + 2], p[3 * j], p[3 * j + 2], p[3 * l], p[3 * l + 2]];
        if (x < Math.min(x0, x1, x2) || x > Math.max(x0, x1, x2) || z < Math.min(z0, z1, z2) || z > Math.max(z0, z1, z2)) continue;
        const det = (z1 - z2) * (x0 - x2) + (x2 - x1) * (z0 - z2);
        if (Math.abs(det) < 1e-9) continue;
        const u = ((z1 - z2) * (x - x2) + (x2 - x1) * (z - z2)) / det;
        const v = ((z2 - z0) * (x - x2) + (x0 - x2) * (z - z2)) / det;
        const w = 1 - u - v;
        if (u < 0 || v < 0 || w < 0) continue;
        const y = u * p[3 * i + 1] + v * p[3 * j + 1] + w * p[3 * l + 1];
        if (y > top) ys.push(y);
      }
    }
    if (ys.length < 2) continue;
    const L = ys.length;
    const stacked = r - MARGIN + (L - 1) * (2 * r - MARGIN);
    ratios.push((Math.max(...ys) - top) / stacked);
    layers.push(L);
  }
  return { ratios, layers };
}
