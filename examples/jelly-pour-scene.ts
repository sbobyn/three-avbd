// The jelly pour's scene (STE-3658 D5 slice 3 item 3, docs/SOFT_BODY_DESIGN.md): soft cubes of Stable Neo-Hookean
// tets (World.addTets with `collide`) poured in waves into a fixed open box, through the public World API. Shared by
// the page (jelly-pour.ts). The physics is tests-gpu/tet-contact.gpu.test.ts (q)'s, at 64 cubes released at once;
// the page pours waves instead, each placed just above what is already in the box (after a readback), so no cube
// falls far enough to cross more than about a particle radius a step (detection runs once a step; docs/API.md
// "Tet contact"). Each cube is 0.1 m, 3 × 3 × 3 cells (64 particles of half a cell's radius, 135 tets, 1 kg),
// E = 1e5 Pa, ν = 0.3. The World runs 120 Hz with 10 iterations and particlePairMarginFraction 0.1, so two cubes'
// particles rest 2r − 0.1 r apart (above a lattice face's centre-to-corner distance; the World's 1 cm margin would
// let a particle through a face). An optional tet damping β (s; TetOptions.damping, default 0: none, exactly the scene
// it was) is given to every cube's tets (the page's `?damping=`, in ms). The page's other controls (2026-12-06) come
// the same way, each optional and absent by default: JellyOptions for a cube's material and worldOptions' second
// argument for the World's, so with none given the scene is exactly the one it was (what the GPU tests run).

import { latticeTets, type ParticleSet, type TetElements, type Body, type World } from 'three-avbd';

/** One cube: cells a side, side (m), Young's modulus (Pa), Poisson's ratio, density (kg/m³). */
export const JELLY = { cells: 3, side: 0.1, youngs: 1e5, poisson: 0.3, density: 1000 } as const;
/** Particle radius: half a cell. */
export const RADIUS = JELLY.side / JELLY.cells / 2;
export const WORLD = { dt: 1 / 120, iterations: 10, particlePairMarginFraction: 0.1 } as const;
/** Four-piece tasting tray, larger pour presets, and fallback for invalid counts. */
export const TRAY = 4;
// A small, nearly incompressible gel needs better temporal resolution at impact.
// The normal World floor margin (10 mm) otherwise hides 7.5% of the sweet.
// Particle-pair margin affects other sweets only, never this rigid ceramic plate.
export const TRAY_POISSON = .46;
export const TRAY_WORLD = { dt: 1 / 240, particleMarginFraction: .02 } as const;
export const TRAY_PULSE = 16; // 1/15 s as on the original 120 Hz tray
export const COUNTS = [64, 128, 256, 512] as const;
export const START = 64;
/** Grid pitch of a wave (m), seconds of simulation between waves, gap above the pile a wave is placed at (m). */
export const POUR = { pitch: 0.18, every: 0.5, gap: 0.05, wall: 0.1, height: 1.4, jitter: 0.01, sideways: 0.2 } as const;

/** One cube's lattice: its particles' rest positions (from its minimum corner) and its tets. */
export const LATTICE = latticeTets(JELLY.cells, JELLY.cells, JELLY.cells, JELLY.side / JELLY.cells);
const MASSES = (() => {
  // A quarter of each tet's mass on each of its corners (volume from the lattice's rest shape)
  const p = LATTICE.positions;
  const m = new Float64Array(p.length / 3);
  for (let t = 0; t < LATTICE.tets.length; t += 4) {
    const [a, b, c, d] = [0, 1, 2, 3].map((k) => 3 * LATTICE.tets[t + k]);
    const e = [[p[b] - p[a], p[b + 1] - p[a + 1], p[b + 2] - p[a + 2]], [p[c] - p[a], p[c + 1] - p[a + 1], p[c + 2] - p[a + 2]], [p[d] - p[a], p[d + 1] - p[a + 1], p[d + 2] - p[a + 2]]];
    const v = (e[0][0] * (e[1][1] * e[2][2] - e[1][2] * e[2][1]) - e[0][1] * (e[1][0] * e[2][2] - e[1][2] * e[2][0]) + e[0][2] * (e[1][0] * e[2][1] - e[1][1] * e[2][0])) / 6;
    for (let k = 0; k < 4; k++) m[LATTICE.tets[t + k]] += (JELLY.density * v) / 4;
  }
  return m;
})();
export const PARTICLES_PER_CUBE = LATTICE.positions.length / 3;

/** The box for `count` cubes: waves of `across` × `across`, inner width, and the number of waves. */
export function layout(count: number) {
  const across = count === TRAY ? 2 : Math.max(4, Math.ceil(Math.sqrt(count / 8)));
  const perWave = across * across;
  return { across, perWave, waves: Math.ceil(count / perWave), inner: across * POUR.pitch + 0.08 };
}

/** World options for `count` cubes; `overrides` (default none) replace the World's iterations or particle pair margin. */
export function worldOptions(count: number, overrides: { iterations?: number; particlePairMarginFraction?: number } = {}) {
  return { maxBodies: 8, maxParticles: count * PARTICLES_PER_CUBE, ...WORLD, ...(count === TRAY ? TRAY_WORLD : {}), ...overrides };
}

/** A cube's material, each absent by default (the scene's own: JELLY, RADIUS, no damping, the library's friction). */
export interface JellyOptions {
  /** Tet damping β (s; TetOptions.damping), default 0: none. */
  damping?: number;
  /** Young's modulus (Pa), default JELLY.youngs. */
  youngs?: number;
  /** Poisson's ratio, default JELLY.poisson. */
  poisson?: number;
  /** kg/m³, default JELLY.density. */
  density?: number;
  /** The particles' friction; default: not given (ParticleOptions.friction's own default). */
  friction?: number;
  /** The particles' radius (m), default RADIUS. */
  radius?: number;
}

export class JellyPour {
  readonly world: World;
  readonly count: number;
  readonly layout: ReturnType<typeof layout>;
  readonly walls: Body[];
  readonly cubes: { set: ParticleSet; tets: TetElements }[] = [];
  /** Every cube's tet damping β (s; TetOptions.damping), 0: none. */
  damping: number;
  /** Young's modulus (Pa) and Poisson's ratio of the cubes poured from now on (as `damping` and `friction`: see setMaterial). */
  youngs: number;
  poisson: number;
  /** The particles' radius (m). */
  readonly radius: number;
  /** The particles' friction, or undefined: the library's default. */
  friction: number | undefined;
  private readonly masses: Float64Array;
  private seed = 3658;

  /** The fixed open box in `world` (made with worldOptions(count)); the cubes come with pourWave, their tets damped by `damping` (s, default 0) and of the material `options` gives (default the scene's). */
  constructor(world: World, count: number, options: JellyOptions = {}) {
    this.world = world;
    this.count = count;
    this.damping = options.damping ?? 0;
    this.youngs = options.youngs ?? JELLY.youngs;
    this.poisson = options.poisson ?? (count === TRAY ? TRAY_POISSON : JELLY.poisson);
    this.radius = options.radius ?? RADIUS;
    this.friction = options.friction;
    const density = options.density ?? JELLY.density;
    this.masses = density === JELLY.density ? MASSES : MASSES.map((m) => (m * density) / JELLY.density);
    this.layout = layout(count);
    const { inner } = this.layout;
    const { wall, height } = POUR;
    const floor = world.addBox({ size: [inner + 2 * wall, 0.2, inner + 2 * wall], position: [0, -0.1, 0], fixed: true });
    const sides = ([[-(inner + wall) / 2, 0, wall, inner], [(inner + wall) / 2, 0, wall, inner], [0, -(inner + wall) / 2, inner + 2 * wall, wall], [0, (inner + wall) / 2, inner + 2 * wall, wall]] as const)
      .map(([x, z, sx, sz]) => world.addBox({ size: [sx, height, sz], position: [x, height / 2, z], fixed: true }));
    this.walls = [floor, ...sides].filter((b): b is Body => b !== null);
    if (this.walls.length !== 5) throw new Error('JellyPour: the World has no room for the box');
  }

  /**
   * Change the material of every cube already poured (TetElements.setMaterial, ParticleSet.friction: from the next
   * step) and of those poured from now on. Each value is optional; one left out stands.
   */
  setMaterial(material: { youngs?: number; poisson?: number; damping?: number; friction?: number }): void {
    const { friction, ...tets } = material;
    for (const cube of this.cubes) {
      cube.tets.setMaterial(tets);
      if (friction !== undefined) cube.set.friction = friction;
    }
    this.youngs = material.youngs ?? this.youngs;
    this.poisson = material.poisson ?? this.poisson;
    this.damping = material.damping ?? this.damping;
    if (friction !== undefined) this.friction = friction;
  }

  get remaining(): number {
    return this.count - this.cubes.length;
  }

  /** The highest particle centre of the cubes in the box (as last read back), or the floor. */
  top(): number {
    let y = 0;
    for (const { set } of this.cubes) {
      const p = set.positions;
      for (let i = 1; i < p.length; i += 3) y = Math.max(y, p[i]);
    }
    return y;
  }

  /** The next wave: up to `across` × `across` cubes, their lowest particles `POUR.gap` above `above` (m). */
  pourWave(above: number): number {
    const { across, perWave } = this.layout;
    const n = Math.min(perWave, this.remaining);
    const bottom = above + POUR.gap + 2 * this.radius;
    for (let k = 0; k < n; k++) {
      const i = k % across;
      const j = Math.floor(k / across);
      const at = [(i - (across - 1) / 2) * POUR.pitch - JELLY.side / 2 + POUR.jitter * (2 * this.random() - 1), bottom, (j - (across - 1) / 2) * POUR.pitch - JELLY.side / 2 + POUR.jitter * (2 * this.random() - 1)];
      // The four-piece tray drops straight down so each mould has room to wobble.
      const positions = Float64Array.from(LATTICE.positions, (v, q) => v + at[q % 3]);
      const v = this.count === TRAY ? [0, 0, 0] : [POUR.sideways * (2 * this.random() - 1), 0, POUR.sideways * (2 * this.random() - 1)];
      const velocities = Float64Array.from(positions, (_, q) => v[q % 3]);
      const set = this.world.addParticles({ positions, masses: this.masses, radius: this.radius, velocities, ...(this.friction !== undefined ? { friction: this.friction } : {}) });
      if (!set) throw new Error('JellyPour: the World has no room for another cube');
      const tets = this.world.addTets(set, LATTICE.tets, { youngs: this.youngs, poisson: this.poisson, collide: true, ...(this.damping > 0 ? { damping: this.damping } : {}) });
      this.cubes.push({ set, tets });
    }
    return n;
  }

  private random(): number {
    this.seed = (Math.imul(this.seed, 1664525) + 1013904223) >>> 0;
    return this.seed / 2 ** 32;
  }
}

/** Split a frame crossing the end of a jiggle. The input is capped to a frame
 * budget of world.maxSubsteps * dt, with less than one step of carry. */
export function advanceTray(world: Pick<World, 'stepCount' | 'dt' | 'gravity' | 'update'>,
  elapsed: number, releaseAt: number, gravity: [number, number, number]) {
  const before = world.stepCount;
  const first = before < releaseAt ? Math.min(elapsed, (releaseAt - before) * world.dt) : elapsed;
  world.update(first);
  if (before < releaseAt && world.stepCount >= releaseAt) world.gravity = gravity;
  if (elapsed > first) world.update(elapsed - first);
}

/** Rebuilding destroys the old World and rejects its pending read. Only the
 * current batch can add another wave or report a readback failure. */
export async function readWave(run: { world: Pick<World, 'read'>; reading: boolean },
  current: () => boolean, ready: () => void) {
  run.reading = true;
  try {
    await run.world.read();
  } catch (error) {
    if (current()) throw error;
    return;
  } finally {
    run.reading = false;
  }
  if (current()) ready();
}
