// NeDO-Web-Sim's 10K hanging-cloth benchmark scene, run by this library's solver for a same-scene benchmark
// (STE-3774). The scene is their `npm run bench` workload "High-Res Cloth (10K)" (tests/browser/benchmark.spec.ts at
// v0.3.0, commit 444eb53: https://github.com/scottstts/NeDO-Web-Sim, Apache-2.0), built from their grid generator as
// ported in nedo-web-sim-meshes.ts. Their code is not run here. Shared by the page (nedo-web-sim.ts), the tests
// (tests/nedo-web-sim-cloth.test.ts, tests-gpu/nedo-web-sim-cloth.gpu.test.ts) and scripts/nedo-web-sim-cloth.ts.
//
// Theirs (THEIRS): createClothGrid({ width 1.2, height 1.2, segments 100 × 100, center [0, 0.7, 0] }), 10,201
// vertices, 20,000 triangles on alternating diagonals, 12 mm apart; pinnedVertices [0, 100], the two corners of the
// z = −0.6 edge; ClothPresets.cotton (0.2 kg/m², membrane triKe 10 and triKa 20 N/m, dihedral bending edgeKe 3e-4 N,
// friction 0.6, velocity damping rate 0.2 /s); a plane at y = 0; dt 1/300 s, 5 iterations; contact
// { dat, selfContact, queryRadius 0.015 }, cloth contact radius 2 mm (their default).
//
// The same here: the mesh to the bit, the masses (a third of each triangle's area × 0.2 kg/m²: addCloth's density
// rule; theirs round them to Float32), the pins, friction 0.6, velocity damping 0.2 /s (`cloth.set.damping`, their
// exp(−rate·dt) form), dt 1/300 s, gravity, zero initial velocity.
// What differs, and why:
// - The material. Theirs is a membrane and a dihedral bending energy; ours is a spring on every triangle edge and
//   Bergou quadratic bending, which cannot be made equal to theirs. CALIBRATED holds the values fitted by
//   scripts/nedo-web-sim-cloth-calibrate.ts (CPU, analytic, on their mesh at 12 mm): the edge stiffness that gives a
//   strip their strain under the 10K cloth's mean top-edge load (ρgH = 2.35 N/m), and the bending stiffness that gives
//   a cylindrical bend their energy. The residual, stated there and in docs/FINDINGS.md: a spring net's in-plane
//   Poisson ratio is 1/3 where their membrane's is 0.5, so at the fitted k ours contracts less sideways, is about 12%
//   stiffer in shear and 25% softer in area change; the fitted k moves with the load (the membrane is nonlinear).
// - The plane is a fixed box, GROUND.size, its top at y = 0: this library has no plane collider.
// - Contact. Theirs is a 2 mm barrier on vertices (against the plane, and VT/EE self-contact between triangles);
//   ours is a particle sphere at each vertex. Two arms (ARMS): 'off', no self-contact and a 2 mm radius (their
//   radius against the plane); 'on', vertex-against-vertex self-collision, which needs a radius of at least 0.36 ×
//   the 12 mm spacing to close the gaps at rest, so 5 mm (the floor then holds the cloth 5 mm up, not 2). Theirs has
//   VT and EE self-contact; ours has neither (docs/API.md "Self-collision").
// - Start at rest: WORLD.startAtRest 'rigid' (a cloth falls the same either way; docs/API.md "Start at rest").

import * as THREE from 'three/webgpu';
import type { Body, Cloth, World } from '../src/lib/index.ts';
import { BENCH_MESHES, clothGrid } from './nedo-web-sim-meshes.ts';

type Vec3 = [number, number, number];

/** Their scene and the numbers they publish (README.md at v0.3.0, measured before 6 behaviour-changing commits: re-measure before comparing). */
export const THEIRS = {
  mesh: BENCH_MESHES.cloth10k, pins: [0, 100] as const, density: 0.2, triKe: 10, triKa: 20, edgeKe: 3e-4, friction: 0.6, dampingRate: 0.2,
  dt: 1 / 300, iterations: 5, contactRadius: 0.002, queryRadius: 0.015, gravity: 9.81,
  window: { warmup: 10, steps: 60, perFrame: 5 },
  published: { device: 'Apple M5, macOS, Chrome 158', msPerStep: { fp32: 7.183, f16: 5.153 }, pairs: { vt: 8, ee: 18 } },
} as const;

/** Our cloth's material, fitted to theirs by scripts/nedo-web-sim-cloth-calibrate.ts (docs/measurements/nedo-web-sim-cloth-calibration-2026-12-08.json). */
export const CALIBRATED = { stretch: 19.4, bending: 1.08e-6 } as const;

export const GRID = clothGrid(THEIRS.mesh);
/** The grid as a Three.js geometry (positions and indices as theirs). */
export function geometry(): THREE.BufferGeometry {
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.BufferAttribute(GRID.positions.slice(), 3));
  g.setIndex(new THREE.BufferAttribute(GRID.triangles.slice(), 1));
  return g;
}

/** The plane as a fixed box, its top at y = 0. */
export const GROUND = { size: [4, 0.5, 4] as Vec3, friction: THEIRS.friction } as const;
/** Contact arms: self-collision and the particle radius (m). */
export const ARMS = { off: { selfCollision: false, thickness: THEIRS.contactRadius }, on: { selfCollision: true, thickness: 0.005 } } as const;
export type Arm = keyof typeof ARMS;
export const WORLD = { dt: THEIRS.dt, iterations: THEIRS.iterations, particleMarginFraction: 0.1, particlePairMarginFraction: 0.1, startAtRest: 'rigid' as const } as const;
/** The timeline the script and the page run (s): the cloth falls, swings from its two corners and lands on the plane. */
export const SECONDS = 2;

/** World options; `iterations` replaces WORLD.iterations. */
export function worldOptions(iterations: number = WORLD.iterations) {
  return { maxBodies: 4, maxParticles: GRID.vertexCount, ...WORLD, iterations, storage: { growth: 'adaptive', perBody: { pairs: 8, manifolds: 8, contacts: 16 } } } as const;
}

export interface NwsCloth { ground: Body; cloth: Cloth; geometry: THREE.BufferGeometry }

/** The plane (a box) and the cloth, at rest, in `world` (made with worldOptions()). */
export function buildCloth(world: World, arm: Arm = 'off', material: { stretch?: number; bending?: number } = {}): NwsCloth {
  const ground = world.addBox({ size: GROUND.size, position: [0, -GROUND.size[1] / 2, 0], fixed: true, friction: GROUND.friction });
  if (!ground) throw new Error('nedo-web-sim cloth: no room for the ground');
  const g = geometry();
  const cloth = world.addCloth(g, {
    weld: 0, density: THEIRS.density, stretch: material.stretch ?? CALIBRATED.stretch, bending: material.bending ?? CALIBRATED.bending,
    friction: THEIRS.friction, pins: THEIRS.pins, ...ARMS[arm],
  });
  if (!cloth) throw new Error('nedo-web-sim cloth: no room for the cloth');
  cloth.set.damping = THEIRS.dampingRate;
  return { ground, cloth, geometry: g };
}

export interface ClothState {
  finite: boolean;
  /** Largest and mean edge strain (length over rest − 1). */
  maxStrain: number;
  meanStrain: number;
  /** The pinned corners' largest distance from where they were pinned (m). */
  pinDrift: number;
  /** Lowest particle surface (m; under 0: into the plane). */
  low: number;
  /** Centre of mass height (m) and the fastest particle (m/s). */
  comY: number;
  speed: number;
}

/** The report's cloth metrics on read-back positions (and velocities); `radius` the particle radius. */
export function clothState(cloth: Cloth, radius: number): ClothState {
  const p = cloth.set.positions, v = cloth.set.velocities, rest = cloth.topology.positions, { edges } = cloth.topology, m = cloth.masses;
  let finite = true, low = Infinity, comY = 0, speed = 0;
  for (let i = 0; i < p.length; i += 3) {
    if (!Number.isFinite(p[i] + p[i + 1] + p[i + 2])) finite = false;
    low = Math.min(low, p[i + 1] - radius);
    comY += m[i / 3] * p[i + 1];
    speed = Math.max(speed, Math.hypot(v[i], v[i + 1], v[i + 2]));
  }
  let maxStrain = 0, sum = 0;
  for (let e = 0; e < edges.length; e += 2) {
    const a = 3 * edges[e], b = 3 * edges[e + 1];
    const now = Math.hypot(p[a] - p[b], p[a + 1] - p[b + 1], p[a + 2] - p[b + 2]);
    const was = Math.hypot(rest[a] - rest[b], rest[a + 1] - rest[b + 1], rest[a + 2] - rest[b + 2]);
    const s = now / was - 1;
    maxStrain = Math.max(maxStrain, s); sum += s;
  }
  let pinDrift = 0;
  for (const i of THEIRS.pins) pinDrift = Math.max(pinDrift, Math.hypot(p[3 * i] - rest[3 * i], p[3 * i + 1] - rest[3 * i + 1], p[3 * i + 2] - rest[3 * i + 2]));
  return { finite, maxStrain, meanStrain: sum / (edges.length / 2), pinDrift, low, comY: comY / cloth.totalMass, speed };
}
