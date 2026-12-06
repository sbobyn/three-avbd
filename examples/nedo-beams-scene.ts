// Two banded beams: scenes after NeDO's examples (https://github.com/zhojyu/nedo, Apache-2.0; a neural solver for
// cloth and soft bodies), rebuilt from the parameters its release publishes (examples/configs/beam-mass-ratio.yaml
// and beam-stiffness-ratio.yaml) and run by this library's solver (STE-3658). No code and no assets are copied: the
// mesh is made here. Shared by the page (nedo-beams.ts), its tests (tests/nedo-beams.test.ts,
// tests-gpu/nedo-beams.gpu.test.ts) and scripts/nedo-beams.ts. Public API only (three-avbd).
//
// The scenes, as NeDO states them: a soft beam of 16 × 2 × 2 cells of 0.025 m (0.4 m long, 0.05 m square), 6 tets a
// cell, in 8 bands along its length that alternate two materials, pinned at one end face.
//   (a) Mass ratio: hanging from its pinned end; band densities 10 and 1,000 kg/m³; E 100 kPa, ν 0.3.
//   (b) Stiffness ratio: a horizontal cantilever; band E 10 kPa and 1 MPa; 1,000 kg/m³, ν 0.3.
// dt 1/120 s, 15 iterations, a velocity damping rate of 8 /s, 2 s.
//
// How one body takes two materials here (no per-tet material exists): the beam is one ParticleSet; each band
// material's tets are one World.addTets call on that set (two TetElements handles sharing the set's particles, each
// with its own Young's modulus), and a band's density goes into the particle masses, a quarter of each tet's mass on
// each of its corners (addParticles' `masses`). The pinned face is ParticleSet.pin on its nine particles.
//
// What differs from NeDO's, and why (measurements in docs/FINDINGS.md, "NeDO beams", headless Dawn on an M4 Max
// only):
// - Damping. Their rate (8 /s) damps every velocity, so their beams are at rest in 2 s. This library has no velocity
//   damping for particles; the tets' strain-rate damping β (TetOptions.damping, DAMPING) damps deformation only, so
//   the cantilever, which falls and swings from its soft band by the wall, keeps swinging for seconds.
// - Iterations: 30 against their 15 (WORLD). At 15 the cantilever's swing gains energy at 100:1 (its tip reaches
//   1.0 to 1.1 m below the wall, on a 0.4 m beam that hangs 0.42 m when still); at 30 it stays bounded.
// - The solver's start-at-rest rule is turned off (START_AT_REST), by `world.solver.params.startAtRest`: the route
//   docs/API.md gives, since it is not a World option, and the one thing here that is not the plain World API. With
//   the rule on (the World's default) a body slower than 0.1 m/s starts each step's solve from where it was, and the
//   banded cantilever then creeps instead of falling: 26 mm of deflection after 6 s at 15 iterations, 62 at 30, 317
//   at 120, where it should hang 420 mm down. The page has a switch to show it.

import type { ParticleSet, TetElements, Vec3, World } from '../src/lib/index.ts';

/** The beam: cells along its length and across, the cell (m), the bands along its length, Poisson's ratio. */
export const BEAM = { cells: [16, 2, 2] as const, cell: 0.025, bands: 8, poisson: 0.3 } as const;
export const LENGTH = BEAM.cells[0] * BEAM.cell;
export const WIDTH = BEAM.cells[1] * BEAM.cell;
/** (a): Young's modulus (Pa) and the heavy bands' density (kg/m³); the light bands' is `heavy / ratio`. The band at the pinned end is light. */
export const MASS_BEAM = { youngs: 1e5, heavy: 1000 } as const;
/** (b): density (kg/m³) and the soft bands' Young's modulus (Pa); the stiff bands' is `soft × ratio`. The band at the pinned end is soft. */
export const STIFFNESS_BEAM = { density: 1000, soft: 1e4 } as const;
/** The ratio the page starts at (NeDO's, for both beams) and the slider's range. */
export const RATIO = { start: 100, min: 1, max: 1000 } as const;
export const GRAVITY = 9.81;
/** The World's step and iterations (NeDO's: THEIRS). */
export const WORLD = { dt: 1 / 120, iterations: 30 } as const;
/** NeDO's published values (for the page and the record). */
export const THEIRS = { dt: 1 / 120, iterations: 15, dampingRate: 8, seconds: 2 } as const;
/** Whether the solver's start-at-rest rule stays on (the World's default is on; the beams need it off: see the header). */
export const START_AT_REST = false;
/** Strain-rate damping β (s) of every tet. */
export const DAMPING = 0.005;
/** Particle radius (m): the beams touch nothing but the ground far below. */
export const RADIUS = BEAM.cell / 4;
/** Where a pair's pinned faces are (m): the hanging beam's top, the cantilever's root; pairs stand `pitch` apart. */
export const PLACE = { height: 2, between: 0.6, pitch: [2, 0.25] as const } as const;
/**
 * The pair counts the page offers and starts at. 1,024 pairs (313,344 particles, 786,432 tets) took 1.36 s a frame
 * headless on an M4 Max under load (docs/FINDINGS.md), so 256 is the most offered.
 */
export const COUNTS = [1, 16, 64, 256] as const;
export const START = 16;

export interface BeamMesh {
  /** Rest positions, x along the length from the pinned face (x = 0), y and z across from 0. */
  positions: Float64Array;
  tets: Uint32Array;
  /** Each tet's band (0 at the pinned end). */
  band: Uint8Array;
  /** The particles of the pinned face and of the free end face. */
  pinned: number[];
  tip: number[];
}

/** The beam's mesh: 6 tets a cell (the cell's diagonal from its lowest to its highest corner in every tet), positively oriented. */
export function beamMesh(): BeamMesh {
  const [nx, ny, nz] = BEAM.cells;
  const id = (i: number, j: number, k: number) => i + (nx + 1) * (j + (ny + 1) * k);
  const positions = new Float64Array(3 * (nx + 1) * (ny + 1) * (nz + 1));
  for (let k = 0; k <= nz; k++) for (let j = 0; j <= ny; j++) for (let i = 0; i <= nx; i++) positions.set([i * BEAM.cell, j * BEAM.cell, k * BEAM.cell], 3 * id(i, j, k));
  const paths = [[0, 1, 2], [0, 2, 1], [1, 0, 2], [1, 2, 0], [2, 0, 1], [2, 1, 0]];
  const tets: number[] = [];
  const band: number[] = [];
  const bandCells = nx / BEAM.bands;
  for (let k = 0; k < nz; k++) for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) {
    for (const path of paths) {
      // From the cell's corner (i, j, k) one axis at a time to the opposite corner
      const at = [i, j, k];
      const q = [id(at[0], at[1], at[2])];
      for (const axis of path) {
        at[axis]++;
        q.push(id(at[0], at[1], at[2]));
      }
      const e = [1, 2, 3].map((l) => [0, 1, 2].map((c) => positions[3 * q[l] + c] - positions[3 * q[0] + c]));
      const det = e[0][0] * (e[1][1] * e[2][2] - e[1][2] * e[2][1]) - e[0][1] * (e[1][0] * e[2][2] - e[1][2] * e[2][0]) + e[0][2] * (e[1][0] * e[2][1] - e[1][1] * e[2][0]);
      tets.push(...(det > 0 ? q : [q[0], q[2], q[1], q[3]]));
      band.push(Math.floor(i / bandCells));
    }
  }
  const pinned: number[] = [], tip: number[] = [];
  for (let k = 0; k <= nz; k++) for (let j = 0; j <= ny; j++) {
    pinned.push(id(0, j, k));
    tip.push(id(nx, j, k));
  }
  return { positions, tets: Uint32Array.from(tets), band: Uint8Array.from(band), pinned, tip };
}
export const MESH = beamMesh();
export const PARTICLES_PER_BEAM = MESH.positions.length / 3;
export const TETS_PER_BEAM = MESH.tets.length / 4;
export const TET_VOLUME = BEAM.cell ** 3 / 6;

export type BeamKind = 'mass' | 'stiffness';
/** The two band materials of a beam at `ratio`: [the band at the pinned end, the next], alternating. */
export function bandMaterials(kind: BeamKind, ratio: number): [{ density: number; youngs: number }, { density: number; youngs: number }] {
  if (!(ratio >= 1 && Number.isFinite(ratio))) throw new RangeError(`bandMaterials: ratio is at least 1, not ${ratio}`);
  return kind === 'mass'
    ? [{ density: MASS_BEAM.heavy / ratio, youngs: MASS_BEAM.youngs }, { density: MASS_BEAM.heavy, youngs: MASS_BEAM.youngs }]
    : [{ density: STIFFNESS_BEAM.density, youngs: STIFFNESS_BEAM.soft }, { density: STIFFNESS_BEAM.density, youngs: STIFFNESS_BEAM.soft * ratio }];
}

/** Particle masses (kg): a quarter of each tet's mass on each of its corners, the tet's density its band's. */
export function beamMasses(kind: BeamKind, ratio: number): Float64Array {
  const materials = bandMaterials(kind, ratio);
  const m = new Float64Array(PARTICLES_PER_BEAM);
  for (let t = 0; t < TETS_PER_BEAM; t++) {
    const share = (materials[MESH.band[t] % 2].density * TET_VOLUME) / 4;
    for (let c = 0; c < 4; c++) m[MESH.tets[4 * t + c]] += share;
  }
  return m;
}

/** The tets of the bands with material `which` (0: the pinned end's, 1: the other), flat. */
export function bandTets(which: 0 | 1): Uint32Array {
  const out: number[] = [];
  for (let t = 0; t < TETS_PER_BEAM; t++) if (MESH.band[t] % 2 === which) out.push(...MESH.tets.subarray(4 * t, 4 * t + 4));
  return Uint32Array.from(out);
}

/** A rest position in the world: the hanging beam's length runs down from `root`, the cantilever's along +x from it. */
export function place(kind: BeamKind, root: Vec3, x: number, y: number, z: number): Vec3 {
  return kind === 'mass' ? [root[0] + y - WIDTH / 2, root[1] - x, root[2] + z - WIDTH / 2] : [root[0] + x, root[1] + y - WIDTH / 2, root[2] + z - WIDTH / 2];
}

/**
 * The hanging beam's static stretch (m) from a bar's theory: the stress at s along it is the weight below over the
 * area, so the free end moves (g / E) ∫ ρ(s) s ds, each band's density at its centre. Small strains (about 1% at
 * 100:1), the sides free; the pinned face holding its width is left out.
 */
export function hangingStretch(ratio: number): number {
  const materials = bandMaterials('mass', ratio);
  const l = LENGTH / BEAM.bands;
  let sum = 0;
  for (let b = 0; b < BEAM.bands; b++) sum += materials[b % 2].density * (b + 0.5) * l * l;
  return (GRAVITY * sum) / MASS_BEAM.youngs;
}

/**
 * Where the same beams rest in the CPU reference solver (m; src/avbd3d/ref, f64, 100 iterations at 1/120 s with every
 * velocity damped at 8 /s until at rest: scripts/nedo-beams-reference.ts, 2026-12-06): the hanging beam's stretch and
 * the cantilever's tip deflection, by ratio. At 1,000:1 the reference's cantilever was still moving at 5 s: no value.
 */
export const REFERENCE = {
  mass: { 1: 7.8330e-3, 10: 4.7222e-3, 100: 4.4135e-3, 1000: 4.3826e-3 },
  stiffness: { 1: 0.491689, 10: 0.449471, 100: 0.444360 },
} as const;

export interface Beam {
  kind: BeamKind;
  root: Vec3;
  set: ParticleSet;
  /** The two band materials' tets (the pinned end's first). */
  tets: [TetElements, TetElements];
}
export interface NedoBeams {
  ratio: number;
  /** pairs[k]: the hanging beam and the cantilever of pair k. */
  pairs: { mass: Beam; stiffness: Beam }[];
  counts: { pairs: number; particles: number; tets: number };
}

/** Pair k's two roots for `count` pairs: a near-square grid, columns along x. */
export function rootsOf(count: number, k: number): { mass: Vec3; stiffness: Vec3 } {
  const columns = Math.ceil(Math.sqrt(count / 4));
  const rows = Math.ceil(count / columns);
  const x = ((k % columns) - (columns - 1) / 2) * PLACE.pitch[0];
  const z = (Math.floor(k / columns) - (rows - 1) / 2) * PLACE.pitch[1];
  return { mass: [x - PLACE.between, PLACE.height, z], stiffness: [x, PLACE.height, z] };
}

/** World options for `count` pairs. */
export function worldOptions(count: number, vary: { dt?: number; iterations?: number } = {}) {
  return { maxBodies: 1, maxParticles: 2 * count * PARTICLES_PER_BEAM, gravity: [0, -GRAVITY, 0] as Vec3, ...WORLD, ...vary };
}

function addBeam(world: World, kind: BeamKind, root: Vec3, ratio: number, damping: number): Beam {
  const positions = new Float64Array(MESH.positions.length);
  for (let i = 0; i < PARTICLES_PER_BEAM; i++) positions.set(place(kind, root, MESH.positions[3 * i], MESH.positions[3 * i + 1], MESH.positions[3 * i + 2]), 3 * i);
  const set = world.addParticles({ positions, masses: beamMasses(kind, ratio), radius: RADIUS });
  if (!set) throw new Error('buildNedoBeams: the World has no room for another beam');
  const materials = bandMaterials(kind, ratio);
  const tets = ([0, 1] as const).map((which) => world.addTets(set, orient(bandTets(which), positions), { youngs: materials[which].youngs, poisson: BEAM.poisson, ...(damping > 0 ? { damping } : {}) })) as [TetElements, TetElements];
  for (const i of MESH.pinned) set.pin(i);
  return { kind, root, set, tets };
}

/** Tets positively oriented at `positions` (placing the hanging beam mirrors the mesh). */
function orient(tets: Uint32Array, positions: Float64Array): Uint32Array {
  const out = Uint32Array.from(tets);
  for (let t = 0; t < out.length; t += 4) {
    const e = [1, 2, 3].map((l) => [0, 1, 2].map((c) => positions[3 * out[t + l] + c] - positions[3 * out[t] + c]));
    const det = e[0][0] * (e[1][1] * e[2][2] - e[1][2] * e[2][1]) - e[0][1] * (e[1][0] * e[2][2] - e[1][2] * e[2][0]) + e[0][2] * (e[1][0] * e[2][1] - e[1][1] * e[2][0]);
    if (det < 0) [out[t + 1], out[t + 2]] = [out[t + 2], out[t + 1]];
  }
  return out;
}

/** What the page's switch and the measurement script vary. */
export interface BeamOptions { damping?: number; startAtRest?: boolean }

/** Build `count` pairs of beams at `ratio` in `world` (made with worldOptions(count)); `damping` β in s. */
export function buildNedoBeams(world: World, count: number, ratio: number = RATIO.start, options: BeamOptions = {}): NedoBeams {
  const damping = options.damping ?? DAMPING;
  // Not a World option: docs/API.md gives this route (GpuSolver3D's parameter, read each step)
  world.solver.params.startAtRest = options.startAtRest ?? START_AT_REST;
  const pairs = [];
  for (let k = 0; k < count; k++) {
    const roots = rootsOf(count, k);
    pairs.push({ mass: addBeam(world, 'mass', roots.mass, ratio, damping), stiffness: addBeam(world, 'stiffness', roots.stiffness, ratio, damping) });
  }
  return { ratio, pairs, counts: { pairs: count, particles: 2 * count * PARTICLES_PER_BEAM, tets: 2 * count * TETS_PER_BEAM } };
}

/** The free end face's mean position, from the last readback. */
export function tipOf(beam: Beam): Vec3 {
  const p = beam.set.positions;
  const sum: Vec3 = [0, 0, 0];
  for (const i of MESH.tip) for (let c = 0; c < 3; c++) sum[c] += p[3 * i + c] / MESH.tip.length;
  return sum;
}
/** The hanging beam's stretch (m): how far its free end is below where it started. */
export const stretchOf = (beam: Beam): number => beam.root[1] - LENGTH - tipOf(beam)[1];
/** The cantilever's tip deflection (m): how far its free end is below its root's height. */
export const deflectionOf = (beam: Beam): number => beam.root[1] - tipOf(beam)[1];
/** Whether every coordinate of the beam is finite, and its fastest particle (m/s). */
export function stateOf(beam: Beam): { finite: boolean; speed: number } {
  const p = beam.set.positions, v = beam.set.velocities;
  let finite = true, speed = 0;
  for (let i = 0; i < p.length; i += 3) {
    if (!Number.isFinite(p[i]) || !Number.isFinite(p[i + 1]) || !Number.isFinite(p[i + 2])) finite = false;
    speed = Math.max(speed, Math.hypot(v[i], v[i + 1], v[i + 2]));
  }
  return { finite, speed };
}
