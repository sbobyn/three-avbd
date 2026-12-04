// The mass-ratio showcase's scene, apart from its drawing so the GPU tests run the same scene through
// World (tests-gpu/showcase-mass-ratio.gpu.test.ts): a field of towers, each a heavy slab resting on
// a 4 × 4 cluster of piers of small light blocks. The ratio is the slab's mass over ONE light block's
// mass; the sixteen piers share the slab, so each pier carries a sixteenth of it. Taking out the lower
// half of a tower's piers lets its slab come down on what is left. Public API only (three-avbd, not
// three-avbd/advanced).
//
// Why a slab on piers, not one column (M4 Max, 2026-12-03, 600 steps at dt 1/60, 20 iterations):
// a single column of light blocks under a heavy block held 1,000:1 only when it was one or two
// blocks tall, and one block under 10,000:1 was thrown out sideways. A slab on 3 x 3 or 4 x 4 piers
// held 10,000:1 at every height tried. The ratio is honest as heavy slab : one light block; per pier
// it is a sixteenth of that.

import type { Body, Vec3, World } from '../src/lib/index.ts';

/** The mass ratios on offer: the heavy slab over one light block. */
export const RATIOS: readonly number[] = [10, 100, 1_000, 10_000];
/** The ratio the page starts at. */
export const START_RATIO = 1_000;
/** Towers per side of the field, the pitch between them (m), and piers per side of a tower's cluster (the slab is 1.7 m across). */
export const FIELD = { side: 8, pitch: 2.4, piers: 4 } as const;
/** The light blocks: edge (m), density (kg/m³), friction, and how many a pier stacks (from min to max, by tower). */
export const LIGHT = { edge: 0.4, density: 1, friction: 0.7, minCount: 3, maxCount: 5 } as const;
/** The heavy slab: thickness (m) and how far it overhangs the piers all round (m). */
export const SLAB = { thickness: 0.3, overhang: 0.05, friction: 0.7 } as const;
/** Piers in a tower's cluster, which share its slab. */
export const PIERS = FIELD.piers ** 2;
/** One step of 1/60 s, 20 solver iterations (10 held 1,000:1 on a single block only; measured, 2026-12-03). */
export const WORLD = { dt: 1 / 60, iterations: 20 } as const;
/**
 * How deep a resting contact sits (m): the solver's default contact margin (docs/API.md, Choosing
 * settings; 10.1 to 10.8 mm a contact measured here). Bodies are placed already that deep in each
 * other, so the field starts at rest and a slab's drift from where it was placed is real drift:
 * placed just touching, a tower first sinks about this much a contact.
 */
export const RESTING_DEPTH = 0.01;
/** Mass (kg) of one light block. */
export const LIGHT_MASS = LIGHT.density * LIGHT.edge ** 3;
/** The slab's edge (m) over a cluster of `piers` × `piers`, and the density that gives it `ratio` times one light block's mass. */
export const slabEdge = (piers: number = FIELD.piers): number => piers * LIGHT.edge + 2 * SLAB.overhang;
export const slabDensity = (ratio: number): number => (ratio * LIGHT_MASS) / (slabEdge() ** 2 * SLAB.thickness);

/** Blocks in each pier of the tower at (i, j): 3 to 5, by a fixed pattern (not random: a field always builds the same). */
export const pierHeight = (i: number, j: number): number => LIGHT.minCount + ((i * 7 + j * 13 + ((i * j) % 5)) % (LIGHT.maxCount - LIGHT.minCount + 1));

export interface Tower {
  i: number;
  j: number;
  /** Blocks in each pier. */
  height: number;
  /** The piers, each from the ground up. */
  piers: Body[][];
  slab: Body;
  /** Where the slab was placed (m), at rest: its sink is measured from here. */
  home: Vec3;
  /** Set once its supports have been taken out. */
  knocked: boolean;
}

export interface MassRatioScene {
  ratio: number;
  ground: Body;
  towers: Tower[];
  /** Every light block, and every slab. */
  light: Body[];
  slabs: Body[];
  /** The field's half-width (m), and the tallest tower's top (m). */
  half: number;
  top: number;
  /** Remove the lower half of every pier of `tower` (rounded up): its slab and the rest come down on what is left. False if already done. */
  knock(tower: Tower): boolean;
  /** The tower, still standing, whose centre is nearest (x, z); null if none is. */
  nearest(x: number, z: number): Tower | null;
}

/** Bodies the scene adds for the whole field: the ground, every block and every slab. */
export function bodyCount(side: number = FIELD.side): number {
  let n = 1;
  for (let i = 0; i < side; i++) for (let j = 0; j < side; j++) n += FIELD.piers ** 2 * pierHeight(i, j) + 1;
  return n;
}

/**
 * Room for 8 times the bodies. The solver sizes its first contact and manifold storage from
 * maxBodies, for a scene that starts apart (a falling pile); a field that starts in contact needs
 * about three manifolds a body at once, and until the first readback grows the storage (a few
 * steps) the contacts that do not fit are dropped. With maxBodies at the body count (4,049) towers
 * collapsed in 41 to 56 of 64 runs of the same field; at 5 times it held in 3 of 3 (M4 Max,
 * 2026-12-03). Unused slots cost 160 bytes each and no step time. A library gap, not this page's.
 */
export const worldOptions = () => ({ maxBodies: 8 * bodyCount(), ...WORLD }) as const;

export function buildMassRatio(world: World, ratio: number): MassRatioScene {
  if (!(ratio > 0) || !Number.isFinite(ratio)) throw new Error('buildMassRatio: ratio must be positive and finite');
  const { side, pitch, piers: n } = FIELD;
  const half = (side * pitch) / 2;
  const ground = world.addBox({ size: [2 * half + 8, 1, 2 * half + 8], position: [0, -0.5, 0], fixed: true, friction: 0.8 })!;
  const towers: Tower[] = [];
  const light: Body[] = [];
  const slabs: Body[] = [];
  let top = 0;
  const edge = slabEdge();
  for (let i = 0; i < side; i++) {
    for (let j = 0; j < side; j++) {
      const x = (i - (side - 1) / 2) * pitch;
      const z = (j - (side - 1) / 2) * pitch;
      const height = pierHeight(i, j);
      const piers: Body[][] = [];
      // Placed bottom up, each already at its resting depth in the one below
      for (let a = 0; a < n; a++) {
        for (let c = 0; c < n; c++) {
          const pier: Body[] = [];
          for (let k = 0; k < height; k++) {
            const block = world.addBox({
              size: [LIGHT.edge, LIGHT.edge, LIGHT.edge],
              position: [x + (a - (n - 1) / 2) * LIGHT.edge, LIGHT.edge * (k + 0.5) - RESTING_DEPTH * (k + 1), z + (c - (n - 1) / 2) * LIGHT.edge],
              density: LIGHT.density, friction: LIGHT.friction,
            })!;
            pier.push(block);
            light.push(block);
          }
          piers.push(pier);
        }
      }
      const y = LIGHT.edge * height + SLAB.thickness / 2 - RESTING_DEPTH * (height + 1);
      const slab = world.addBox({ size: [edge, SLAB.thickness, edge], position: [x, y, z], density: slabDensity(ratio), friction: SLAB.friction })!;
      slabs.push(slab);
      towers.push({ i, j, height, piers, slab, home: [x, y, z], knocked: false });
      top = Math.max(top, y + SLAB.thickness / 2);
    }
  }
  return {
    ratio, ground, towers, light, slabs, half, top,
    knock(tower) {
      if (tower.knocked) return false;
      tower.knocked = true;
      const cut = Math.ceil(tower.height / 2);
      for (const pier of tower.piers) for (const block of pier.slice(0, cut)) block.remove();
      return true;
    },
    nearest(x, z) {
      let best: Tower | null = null;
      let bestD = Infinity;
      for (const t of towers) {
        if (t.knocked) continue;
        const d = (t.home[0] - x) ** 2 + (t.home[2] - z) ** 2;
        if (d < bestD) { bestD = d; best = t; }
      }
      return best;
    },
  };
}
