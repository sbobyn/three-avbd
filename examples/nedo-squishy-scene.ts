// The squishy ball (STE-3658): a scene after NeDO's example "squishy-ball" (https://github.com/zhojyu/nedo,
// Apache-2.0), rebuilt from its published parameters (examples/configs/squishy-ball.yaml and the scene's set-up in
// examples/scenes.py) and run by this library's solver through the public World API. No code or assets of theirs:
// their ball is a tet mesh they ship; this one is made here (ballMesh). Shared by the page (nedo-squishy.ts), the GPU
// test and scripts/nedo-squishy.ts.
//
// NeDO's scene (THEIRS): one soft ball 0.3 m across, tilted 20° about x and 35° about z, released from rest with its
// lowest point 0.5 m above a 3 m ground slab; density 1,000 kg/m³, E 1e5 Pa, ν 0.4, friction 0.6; dt 1/300 s, 15
// iterations, 4 s.
//
// What is the same here: the ball's size, mass (14.14 kg: 1,000 kg/m³ over a 0.3 m sphere), E, ν, friction, tilt
// and drop, and the ground.
// What differs, and why:
// - The mesh. A cube of BALL.cells³ cells, five tets a cell (latticeTets), pushed out to a ball: each nested cube
//   of nodes goes to a nested sphere by the even cube-to-sphere map (x → x·√(1 − y²/2 − z²/2 + y²z²/3)), so the
//   cube's faces become the sphere. 125 particles and 320 tets at 4 cells. Corner tets are flatter than face tets
//   (MESH.smallest is the smallest tet's volume over the largest's; tests/nedo-squishy.test.ts).
// - Contact is the particles': a sphere of RADIUS at every node, so the nodes sit on a sphere RADIUS inside the
//   ball's surface and the ball is as wide as theirs where a node is. Between nodes the surface is not there for
//   contact: a small enough thing could pass between them. Two balls rest on each other node against node.
// - The masses are a quarter of each tet's on its corners, scaled so the ball weighs what a 0.3 m sphere of their
//   density does (the tets fill only the nodes' sphere).
// - Step and iterations (WORLD): 1/120 s and 10 against their 1/300 s and 15, so that hundreds can be poured (two
//   steps a frame, not five). It costs the bounce: the ball comes back up 69 mm here and 95 mm at their settings
//   (docs/FINDINGS.md "NeDO squishy ball").
// - The World's start-at-rest rule (STE-3773) is left as it is. The ball is released from rest, which is where the
//   rule holds a tet body back, but this ball's particles are heavy for its stiffness and it loses little: its
//   centre has dropped 1.005 of ½gt² at 0.25 s with the rule and 1.023 without (the integrator's own figure is
//   1.033), and it touches down at 0.317 s either way.
//
// The scale control (COUNTS): one ball is their scene. More are poured in waves into an open box, each wave
// released their 0.5 m above what is already there (after a readback), which their scene does not have.

import { latticeTets, type Body, type ParticleSet, type TetElements, type World } from '../src/lib/index.ts';

type Vec3 = [number, number, number];

/** NeDO's published values (for the page and the record). */
export const THEIRS = { diameter: 0.3, drop: 0.5, tilt: [20, 0, 35] as const, density: 1000, youngs: 1e5, poisson: 0.4, friction: 0.6, dt: 1 / 300, iterations: 15, seconds: 4, ground: [3, 0.5] as const } as const;
/** The ball: cells a side of the cube it is made from, and NeDO's size and material. */
export const BALL = { cells: 4, diameter: THEIRS.diameter, youngs: THEIRS.youngs, poisson: THEIRS.poisson, density: THEIRS.density, friction: THEIRS.friction } as const;
/** Particle radius (m): the nodes sit this far inside the ball's surface. */
export const RADIUS = 0.028;
/** The sphere the outer nodes lie on (m). */
export const NODE_RADIUS = BALL.diameter / 2 - RADIUS;
/** The ball's mass (kg): NeDO's density over a sphere of NeDO's diameter. */
export const MASS = BALL.density * (4 / 3) * Math.PI * (BALL.diameter / 2) ** 3;
/** Strain-rate damping β (s) of every tet. */
export const DAMPING = 0;
export const WORLD = { dt: 1 / 120, iterations: 10, particlePairMarginFraction: 0.1 } as const;
/** The counts the page offers and starts at (1: NeDO's scene). */
export const COUNTS = [1, 16, 64, 256] as const;
export const START = 1;
/** Pouring: a wave's grid pitch (m), seconds between waves, wall thickness and height (m), jitter (m). */
export const POUR = { pitch: 0.36, every: 0.75, wall: 0.1, height: 1.6, jitter: 0.02 } as const;

const volumeOf = (p: ArrayLike<number>, tets: ArrayLike<number>, t: number): number => {
  const [a, b, c, d] = [0, 1, 2, 3].map((k) => 3 * tets[t + k]);
  const e = [[p[b] - p[a], p[b + 1] - p[a + 1], p[b + 2] - p[a + 2]], [p[c] - p[a], p[c + 1] - p[a + 1], p[c + 2] - p[a + 2]], [p[d] - p[a], p[d + 1] - p[a + 1], p[d + 2] - p[a + 2]]];
  return (e[0][0] * (e[1][1] * e[2][2] - e[1][2] * e[2][1]) - e[0][1] * (e[1][0] * e[2][2] - e[1][2] * e[2][0]) + e[0][2] * (e[1][0] * e[2][1] - e[1][1] * e[2][0])) / 6;
};

export interface BallMesh {
  /** Rest positions about the ball's centre, tilted as NeDO's (m). */
  positions: Float64Array;
  tets: Uint32Array;
  masses: Float64Array;
  /** The tets' volume at rest (m³), the smallest tet's volume over the largest's, and the lowest node's height (m, negative). */
  volume: number;
  smallest: number;
  lowest: number;
}

/** The ball's tet mesh, made here: a lattice cube pushed out to a sphere, tilted, its masses summing to MASS. */
export function ballMesh(cells: number = BALL.cells): BallMesh {
  const lattice = latticeTets(cells, cells, cells, 2 / cells);
  const positions = new Float64Array(lattice.positions.length);
  const [ax, , az] = THEIRS.tilt.map((degrees) => (degrees * Math.PI) / 180);
  for (let i = 0; i < positions.length; i += 3) {
    const p = [lattice.positions[i] - 1, lattice.positions[i + 1] - 1, lattice.positions[i + 2] - 1];
    // On its shell's cube (side 2s) the node is s·q with q on the unit cube's surface; q goes to the unit sphere by
    // the even cube-to-sphere map, which spreads the corners' nodes (pushing q straight out crowds them)
    const s = Math.max(Math.abs(p[0]), Math.abs(p[1]), Math.abs(p[2]));
    const q = s > 0 ? [p[0] / s, p[1] / s, p[2] / s] : [0, 0, 0];
    const even = (a: number, b: number, c: number) => a * Math.sqrt(1 - (b * b) / 2 - (c * c) / 2 + (b * b * c * c) / 3);
    let [x, y, z] = [even(q[0], q[1], q[2]), even(q[1], q[2], q[0]), even(q[2], q[0], q[1])].map((v) => v * s * NODE_RADIUS);
    // NeDO's tilt: about x, then about z (its y tilt is 0)
    [y, z] = [y * Math.cos(ax) - z * Math.sin(ax), y * Math.sin(ax) + z * Math.cos(ax)];
    [x, y] = [x * Math.cos(az) - y * Math.sin(az), x * Math.sin(az) + y * Math.cos(az)];
    positions.set([x, y, z], i);
  }
  const tets = Uint32Array.from(lattice.tets);
  const masses = new Float64Array(positions.length / 3);
  let volume = 0, least = Infinity, most = 0, lowest = Infinity;
  for (let t = 0; t < tets.length; t += 4) {
    const v = volumeOf(positions, tets, t);
    volume += v; least = Math.min(least, v); most = Math.max(most, v);
    for (let k = 0; k < 4; k++) masses[tets[t + k]] += v / 4;
  }
  for (let i = 0; i < masses.length; i++) masses[i] *= MASS / volume;
  for (let i = 1; i < positions.length; i += 3) lowest = Math.min(lowest, positions[i]);
  return { positions, tets, masses, volume, smallest: least / most, lowest };
}
export const MESH = ballMesh();
export const PARTICLES_PER_BALL = MESH.positions.length / 3;
export const TETS_PER_BALL = MESH.tets.length / 4;

/** The box for `count` balls: waves of `across` × `across`, its inner width (m), and the number of waves. One ball has no box. */
export function layout(count: number) {
  const across = count === 1 ? 1 : Math.max(2, Math.ceil(Math.sqrt(count / 8)));
  const perWave = across * across;
  return { across, perWave, waves: Math.ceil(count / perWave), inner: across * POUR.pitch + 0.1 };
}

/** World options for `count` balls; `vary` (default none) replaces the World's step or iterations. */
export function worldOptions(count: number, vary: { dt?: number; iterations?: number } = {}) {
  return { maxBodies: 8, maxParticles: count * PARTICLES_PER_BALL, ...WORLD, ...vary };
}

export interface Ball { set: ParticleSet; tets: TetElements }

/** What the measurement script varies. */
export interface SquishyOptions { damping?: number }

export class NedoSquishy {
  readonly world: World;
  readonly count: number;
  readonly layout: ReturnType<typeof layout>;
  /** The ground, then the box's four walls (none for one ball). */
  readonly walls: Body[];
  readonly balls: Ball[] = [];
  readonly damping: number;
  private seed = 3658;

  /** The ground (NeDO's slab for one ball, an open box for more) in `world` (made with worldOptions(count)); the balls come with pourWave. */
  constructor(world: World, count: number, options: SquishyOptions = {}) {
    this.world = world;
    this.count = count;
    this.damping = options.damping ?? DAMPING;
    this.layout = layout(count);
    const { inner } = this.layout;
    const { wall, height } = POUR;
    const [side, thickness] = count === 1 ? THEIRS.ground : [inner + 2 * wall, 0.5];
    const ground = world.addBox({ size: [side, thickness, side], position: [0, -thickness / 2, 0], fixed: true, friction: BALL.friction });
    const sides = count === 1 ? [] : ([[-(inner + wall) / 2, 0, wall, inner], [(inner + wall) / 2, 0, wall, inner], [0, -(inner + wall) / 2, inner + 2 * wall, wall], [0, (inner + wall) / 2, inner + 2 * wall, wall]] as const)
      .map(([x, z, sx, sz]) => world.addBox({ size: [sx, height, sz], position: [x, height / 2, z], fixed: true, friction: BALL.friction }));
    this.walls = [ground, ...sides].filter((b): b is Body => b !== null);
    if (this.walls.length !== (count === 1 ? 1 : 5)) throw new Error('NedoSquishy: the World has no room for the ground');
  }

  get remaining(): number {
    return this.count - this.balls.length;
  }

  /** The highest particle surface of the balls poured (as last read back), or the ground. */
  top(): number {
    let y = 0;
    for (const { set } of this.balls) {
      const p = set.positions;
      for (let i = 1; i < p.length; i += 3) y = Math.max(y, p[i] + RADIUS);
    }
    return y;
  }

  /** The next wave: up to `across` × `across` balls at rest, their lowest points NeDO's drop above `above` (m). */
  pourWave(above: number): number {
    const { across, perWave } = this.layout;
    const n = Math.min(perWave, this.remaining);
    const centre = above + THEIRS.drop + RADIUS - MESH.lowest;
    for (let k = 0; k < n; k++) {
      const jitter = this.count === 1 ? 0 : POUR.jitter;
      const at: Vec3 = [((k % across) - (across - 1) / 2) * POUR.pitch + jitter * (2 * this.random() - 1), centre, (Math.floor(k / across) - (across - 1) / 2) * POUR.pitch + jitter * (2 * this.random() - 1)];
      const positions = Float64Array.from(MESH.positions, (v, q) => v + at[q % 3]);
      const set = this.world.addParticles({ positions, masses: MESH.masses, radius: RADIUS, friction: BALL.friction });
      if (!set) throw new Error('NedoSquishy: the World has no room for another ball');
      const tets = this.world.addTets(set, MESH.tets, { youngs: BALL.youngs, poisson: BALL.poisson, collide: true, ...(this.damping > 0 ? { damping: this.damping } : {}) });
      this.balls.push({ set, tets });
    }
    return n;
  }

  private random(): number {
    this.seed = (Math.imul(this.seed, 1664525) + 1013904223) >>> 0;
    return this.seed / 2 ** 32;
  }
}

/** A ball as last read back: its centre, lowest and highest surface points (m), its tets' volume over rest, its fastest particle (m/s). */
export function ballState(ball: Ball): { centre: Vec3; low: number; high: number; volume: number; speed: number; finite: boolean } {
  const p = ball.set.positions, v = ball.set.velocities;
  const centre: Vec3 = [0, 0, 0];
  let low = Infinity, high = -Infinity, speed = 0, finite = true, mass = 0;
  for (let i = 0; i < p.length; i += 3) {
    if (!Number.isFinite(p[i] + p[i + 1] + p[i + 2])) finite = false;
    const m = MESH.masses[i / 3];
    for (let c = 0; c < 3; c++) centre[c] += m * p[i + c];
    mass += m;
    low = Math.min(low, p[i + 1] - RADIUS); high = Math.max(high, p[i + 1] + RADIUS);
    speed = Math.max(speed, Math.hypot(v[i], v[i + 1], v[i + 2]));
  }
  let volume = 0;
  for (let t = 0; t < MESH.tets.length; t += 4) volume += volumeOf(p, MESH.tets, t);
  return { centre: [centre[0] / mass, centre[1] / mass, centre[2] / mass], low, high, volume: volume / MESH.volume, speed, finite };
}
