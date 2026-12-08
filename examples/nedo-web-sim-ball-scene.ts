// NeDO-Web-Sim's squishy-ball benchmark scene, run by this library's solver for a same-scene benchmark (STE-3774). The
// scene is their `npm run bench` workload "Squishy Ball" (tests/browser/benchmark.spec.ts at v0.3.0, commit 444eb53:
// https://github.com/scottstts/NeDO-Web-Sim, Apache-2.0), built from their mesh generator as ported in
// nedo-web-sim-meshes.ts. Their code is not run here. Shared by the page (nedo-web-sim.ts), the tests
// (tests/nedo-web-sim-ball.test.ts, tests-gpu/nedo-web-sim-ball.gpu.test.ts) and scripts/nedo-web-sim-ball.ts.
//
// Theirs (THEIRS): createTetSphere({ radius 0.15, resolution 10, center [0, 0.35, 0] }), 1,331 vertices and 6,000
// tets, its lowest point 0.2 m above a plane at y = 0; SoftBodyPresets.rubber (ρ 1,100 kg/m³, E 1e5 Pa, ν 0.4, Lamé
// shift on, friction 0.6, velocity damping rate 0.3 /s, no strain damping); the plane's friction 0.6 (their default);
// dt 1/300 s, 5 iterations, gravity −9.81; vertex-to-collider contact radius 2 mm (their default bodyContactRadius).
//
// The same here: the mesh to the bit, the masses as their World makes them (a quarter of each tet's ρV on its
// corners, Float32; 15.38 kg), E, ν, ρ, the Lamé shift (our Stable Neo-Hookean uses λ + μ too), friction 0.6 on both
// sides (their combine is min, ours the geometric mean: 0.6 either way), damping 0.3 /s (`addParticles({ damping })`:
// v decays by exp(−0.3·dt) each step, their form), dt 1/300 s, gravity, zero initial velocity.
// What differs, and why:
// - The plane is a fixed box, GROUND.size, its top at y = 0: this library has no plane collider.
// - Contact. Theirs is a barrier on each vertex with a 2 mm radius; ours is a particle sphere at each vertex, RADIUS =
//   2 mm, so both keep the vertices about 2 mm off the floor. The World's particle margin (WORLD.particleMarginFraction
//   0.1) lets a particle rest 0.2 mm into the box, where the default 1 cm margin would sink it 8 mm. Between vertices
//   neither side has a surface against the plane (theirs is vertex-to-plane too).
// - Self-contact: theirs is on in their headline row (it finds 0 pairs on this ball, by their README), off in their
//   "no-self" row; ours is off (`collide: false`): a lone ball has nothing to collide with but itself.
// - Start at rest: WORLD.startAtRest 'rigid', so the solver's rest start (which holds a soft body released from
//   rest; docs/API.md "Start at rest") does not apply to the particles. Theirs has no such rule.
// - The solver: a learned optimizer (theirs) against AVBD (ours). An iteration is not the same unit on both sides.

import type { Body, ParticleSet, TetElements, World } from '../src/lib/index.ts';
import { BENCH_MESHES, tetMasses, tetSphere } from './nedo-web-sim-meshes.ts';

type Vec3 = [number, number, number];

/** Their scene and the numbers they publish (README.md at v0.3.0, measured before 6 behaviour-changing commits: re-measure before comparing). */
export const THEIRS = {
  mesh: BENCH_MESHES.ball, density: 1100, youngs: 1e5, poisson: 0.4, friction: 0.6, planeFriction: 0.6, dampingRate: 0.3,
  dt: 1 / 300, iterations: 5, contactRadius: 0.002, gravity: 9.81,
  /** Their timed window: step(10) warm-up, then 12 × step(5) back to back and one wait. */
  window: { warmup: 10, steps: 60, perFrame: 5 },
  published: { device: 'Apple M5, macOS, Chrome 158', msPerStep: { 'dat-exact fp32': 1.743, 'dat-exact f16': 1.487, 'substep fp32': 1.488, 'no-self fp32': 1.155 } },
} as const;

/** Their mesh, their masses. */
export const MESH = tetSphere(THEIRS.mesh);
export const MASSES = tetMasses(MESH, THEIRS.density);
export const MASS = MASSES.reduce((a, b) => a + b, 0);
/** Rest volume of the tets (m³), in double on the Float32 positions. */
export const REST_VOLUME = (() => { let v = 0; for (let t = 0; t < MESH.tetCount; t++) v += tetVolume(MESH.positions, MESH.tetrahedra, t); return v; })();
/** Particle radius (m): their contact radius. */
export const RADIUS = THEIRS.contactRadius;
/** The plane as a fixed box, its top at y = 0. */
export const GROUND = { size: [4, 0.5, 4] as Vec3, friction: THEIRS.planeFriction } as const;
export const WORLD = { dt: THEIRS.dt, iterations: THEIRS.iterations, particleMarginFraction: 0.1, startAtRest: 'rigid' as const } as const;
/** The timeline the script and the page run (s): the drop (0.2 s), landing, bounce and settling. */
export const SECONDS = 2;

/** World options; `iterations` replaces WORLD.iterations. */
export function worldOptions(iterations: number = WORLD.iterations) {
  return { maxBodies: 4, maxParticles: MESH.vertexCount, ...WORLD, iterations };
}

export interface NwsBall { ground: Body; set: ParticleSet; tets: TetElements }

/** The plane (a box) and the ball, at rest, in `world` (made with worldOptions()). */
export function buildBall(world: World): NwsBall {
  const ground = world.addBox({ size: GROUND.size, position: [0, -GROUND.size[1] / 2, 0], fixed: true, friction: GROUND.friction });
  if (!ground) throw new Error('nedo-web-sim ball: no room for the ground');
  const set = world.addParticles({ positions: MESH.positions, masses: MASSES, radius: RADIUS, friction: THEIRS.friction, damping: THEIRS.dampingRate });
  if (!set) throw new Error('nedo-web-sim ball: no room for the ball');
  const tets = world.addTets(set, MESH.tetrahedra, { youngs: THEIRS.youngs, poisson: THEIRS.poisson, collide: false });
  return { ground, set, tets };
}

function tetVolume(p: ArrayLike<number>, k: ArrayLike<number>, t: number): number {
  const [a, b, c, d] = [0, 1, 2, 3].map((q) => 3 * k[4 * t + q]);
  const e1 = [p[b] - p[a], p[b + 1] - p[a + 1], p[b + 2] - p[a + 2]];
  const e2 = [p[c] - p[a], p[c + 1] - p[a + 1], p[c + 2] - p[a + 2]];
  const e3 = [p[d] - p[a], p[d + 1] - p[a + 1], p[d + 2] - p[a + 2]];
  return (e1[0] * (e2[1] * e3[2] - e2[2] * e3[1]) - e1[1] * (e2[0] * e3[2] - e2[2] * e3[0]) + e1[2] * (e2[0] * e3[1] - e2[1] * e3[0])) / 6;
}

export interface BallState {
  finite: boolean;
  /** Tets with volume ≤ 0. */
  inverted: number;
  /** Tet volume over rest. */
  volume: number;
  /** Centre of mass (m). */
  com: Vec3;
  /** Lowest and highest vertex heights (m). */
  low: number;
  high: number;
  /** Kinetic energy (J) and fastest vertex (m/s), when velocities are given. */
  kinetic: number;
  speed: number;
}

/** The report's tet metrics on read-back positions (and velocities): inverted tets, volume ratio, centre of mass, extent, energy. */
export function ballState(positions: ArrayLike<number>, velocities?: ArrayLike<number>): BallState {
  const p = positions;
  let finite = true, low = Infinity, high = -Infinity, kinetic = 0, speed = 0;
  const com: Vec3 = [0, 0, 0];
  for (let i = 0; i < MESH.vertexCount; i++) {
    const m = MASSES[i];
    for (let c = 0; c < 3; c++) com[c] += m * p[3 * i + c];
    if (!Number.isFinite(p[3 * i] + p[3 * i + 1] + p[3 * i + 2])) finite = false;
    low = Math.min(low, p[3 * i + 1]); high = Math.max(high, p[3 * i + 1]);
    if (velocities) {
      const v2 = velocities[3 * i] ** 2 + velocities[3 * i + 1] ** 2 + velocities[3 * i + 2] ** 2;
      kinetic += 0.5 * m * v2; speed = Math.max(speed, Math.sqrt(v2));
    }
  }
  let volume = 0, inverted = 0;
  for (let t = 0; t < MESH.tetCount; t++) {
    const v = tetVolume(p, MESH.tetrahedra, t);
    volume += v;
    if (!(v > 0)) inverted++;
  }
  return { finite, inverted, volume: volume / REST_VOLUME, com: [com[0] / MASS, com[1] / MASS, com[2] / MASS], low, high, kinetic, speed };
}

/** Free-fall drop (m) after t seconds under gravity g with velocity decay `rate` (1/s), from rest: (g/c)(t − (1 − e^(−ct))/c). */
export function dampedDrop(t: number, rate: number = THEIRS.dampingRate, g: number = THEIRS.gravity): number {
  return rate === 0 ? 0.5 * g * t * t : (g / rate) * (t - (1 - Math.exp(-rate * t)) / rate);
}

/** When the lowest vertex, 0.2 m up at rest, falls to RADIUS above the plane in continuous damped free fall (s). */
export const TOUCHDOWN = (() => {
  const target = MESH.positions.reduce((low, v, i) => (i % 3 === 1 ? Math.min(low, v) : low), Infinity) - RADIUS;
  let lo = 0, hi = 1;
  for (let k = 0; k < 60; k++) { const mid = (lo + hi) / 2; if (dampedDrop(mid) < target) lo = mid; else hi = mid; }
  return lo;
})();
