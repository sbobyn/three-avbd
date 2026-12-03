// Deformable cases for the 3D GPU benchmark (docs/DEFORMABLES_DESIGN.md §10, STE-3654): mass-spring
// cloth of particles and distance elements, on their own tier. They are not in BENCH_CASES, so the
// small, paper, large and steady sets, the harness scenes and the results page see no change; the
// headless script runs them by name (`pnpm bench3d:gpu deformable`). They are tracking numbers for
// later work, not stand-ins for a paper scene. A particle collides with rigid bodies only, never
// with another particle (no self-contact), and by its centre (vertex-only contact).

import type { BenchCase } from './bench-cases.ts';
import { Particle, Rigid } from './ref/body.ts';
import { DistanceConstraint, Joint } from './ref/forces.ts';
import type { Solver } from './ref/solver.ts';
import { sphere } from './shapes.ts';

/** Vertex spacing (m). Particles of radius SPACING/2 just touch; nothing collides them with each other. */
const SPACING = 0.05;
/** 1 kg/m² of fabric. */
const MASS = SPACING * SPACING;
/** Steps every case runs before timing (its lead-in; the timed window follows). */
const LEAD = 120;

/** Deterministic pseudo-random numbers in [0, 1). */
function random(seed: number): () => number {
  let s = seed >>> 0;
  return () => ((s = (Math.imul(s, 1103515245) + 12345) >>> 0) / 2 ** 32);
}

/** A static slab, top face at z = 0. */
function floor(solver: Solver): Rigid {
  return new Rigid(solver, [100, 100, 1], 0, 0.5, [0, 0, -0.5]);
}

export interface ClothOptions {
  /** Structural and shear element stiffness (N/m); bend elements take `bend`. */
  stiffness: number;
  bend: number;
  /** Particle mass (kg), default one square metre of fabric at 1 kg. */
  mass?: number;
  /** Particles that are held (mass 0). */
  pinned?: (i: number, j: number) => boolean;
}

/**
 * An nx × ny mass-spring cloth: a particle per vertex (row-major, so neighbours are near in
 * memory), structural elements to the four neighbours, shear along both diagonals, and bend
 * elements two vertices apart in each direction, all at their starting length. About 6 elements
 * per particle. Elements between two held particles are left out.
 */
export function cloth(solver: Solver, nx: number, ny: number, at: (i: number, j: number) => number[], { stiffness, bend, mass = MASS, pinned = () => false }: ClothOptions): Particle[][] {
  const grid: Particle[][] = [];
  for (let i = 0; i < nx; i++) {
    grid.push([]);
    for (let j = 0; j < ny; j++) grid[i].push(new Particle(solver, pinned(i, j) ? 0 : mass, SPACING / 2, at(i, j)));
  }
  const link = (i: number, j: number, di: number, dj: number, k: number) => {
    const [a, b] = [grid[i][j], grid[i + di]?.[j + dj]];
    if (b && (a.mass > 0 || b.mass > 0)) new DistanceConstraint(solver, a, b, [0, 0, 0], [0, 0, 0], k);
  };
  for (let i = 0; i < nx; i++) {
    for (let j = 0; j < ny; j++) {
      link(i, j, 1, 0, stiffness);
      link(i, j, 0, 1, stiffness);
      link(i, j, 1, 1, stiffness);
      link(i, j, 1, -1, stiffness);
      link(i, j, 2, 0, bend);
      link(i, j, 0, 2, bend);
    }
  }
  return grid;
}

/** A sheet nx × ny in the xz plane (z up), centred on x = 0, its top row at z = top and held. */
export function hangingSheet(solver: Solver, nx: number, ny: number, top: number): void {
  solver.clear();
  floor(solver);
  cloth(solver, nx, ny, (i, j) => [(i - (nx - 1) / 2) * SPACING, 0, top - j * SPACING], { stiffness: 2000, bend: 500, pinned: (_i, j) => j === 0 });
}

/** A flat sheet n × n, `height` above the floor, falling onto a fixed box and a fixed sphere. */
export function drapedSheet(solver: Solver, n: number, height: number): void {
  solver.clear();
  floor(solver);
  new Rigid(solver, [1.2, 1.2, 1], 0, 0.5, [-0.9, 0.1, 0.5]);
  sphere(solver, 0.7, 0, 0.5, [1.0, -0.1, 0.7]);
  cloth(solver, n, n, (i, j) => [(i - (n - 1) / 2) * SPACING, (j - (n - 1) / 2) * SPACING, height], { stiffness: 2000, bend: 500 });
}

/**
 * A sheet n × n held all round (a trampoline) with `layers` layers of `cell` × `cell` boxes of
 * `side` each, dropped onto it from just above. A static rim 3 m high stands around the sheet: the
 * first version had none, and a third of the boxes bounced or slid off the sheet's edge (see
 * docs/DEFORMABLES_DESIGN.md §10), which is not what this case is for.
 */
export function loadedSheet(solver: Solver, n: number, side: number, cell: number, layers: number): void {
  solver.clear();
  floor(solver);
  const top = 4;
  const edge = (i: number, j: number) => i === 0 || j === 0 || i === n - 1 || j === n - 1;
  cloth(solver, n, n, (i, j) => [(i - (n - 1) / 2) * SPACING, (j - (n - 1) / 2) * SPACING, top], { stiffness: 20000, bend: 5000, pinned: edge });
  const half = ((n - 1) * SPACING) / 2 + 0.05;
  for (const sign of [-1, 1]) {
    new Rigid(solver, [2 * half + 0.1, 0.1, 3], 0, 0.5, [0, sign * half, top + 1]);
    new Rigid(solver, [0.1, 2 * half + 0.1, 3], 0, 0.5, [sign * half, 0, top + 1]);
  }
  const rand = random(2026);
  const pitch = ((n - 1) * SPACING * 0.9) / cell;
  for (let layer = 0; layer < layers; layer++) {
    for (let x = 0; x < cell; x++) {
      for (let y = 0; y < cell; y++) {
        const position = [(x - (cell - 1) / 2) * pitch + (rand() - 0.5) * 0.05, (y - (cell - 1) / 2) * pitch + (rand() - 0.5) * 0.05, top + 0.3 + layer * side * 1.3];
        new Rigid(solver, [side, side, side], 1, 0.5, position);
      }
    }
  }
}

/**
 * A flag of nx × ny particles on a pole of rigid segments: the pole stands on the floor, its
 * segments ball-jointed with a finite angular stiffness (so it can sway), and two particles of the
 * flag's pole edge are hard-jointed to its top segment (the particle at the joint's anchor, 0).
 * The flag starts flat and horizontal out from the pole, and falls to hang from it.
 */
export function flag(solver: Solver, nx: number, ny: number, segments: number): void {
  solver.clear();
  floor(solver);
  const seg = 1;
  const width = 0.1;
  let prev: Rigid | null = null;
  const poles: Rigid[] = [];
  for (let s = 0; s < segments; s++) {
    const pole = new Rigid(solver, [width, width, seg], 50, 0.5, [0, 0, seg * (s + 0.5)]);
    new Joint(solver, prev, pole, prev ? [0, 0, seg / 2] : [0, 0, 0], [0, 0, -seg / 2], Infinity, 20000);
    poles.push(pole);
    prev = pole;
  }
  const height = segments * seg;
  const x0 = width / 2 + SPACING;
  const grid = cloth(solver, nx, ny, (i, j) => [x0 + i * SPACING, 0, height - 0.1 - j * SPACING], { stiffness: 2000, bend: 500 });
  // Hard attachments: the pole edge's top particle and one a third of the flag's height down
  const top = poles[poles.length - 1];
  for (const j of [0, Math.round(ny / 3)]) {
    const p = grid[0][j];
    new Joint(solver, top, p, [x0, 0, p.positionLin[2] - top.positionLin[2]], [0, 0, 0], Infinity, 0);
  }
}

// An iteration count of 10 (the jointed cases'), 120 steps (2 s) before timing; bound is a sanity
// limit on how far from the origin anything may be at the end (m), far past any sane result.
export const DEFORMABLE_CASES: BenchCase[] = [
  { name: 'Hanging sheet 2.5k', tier: 'deformable', iterations: 10, build: (s) => hangingSheet(s, 50, 50, 5), lead: LEAD, bound: 50 },
  { name: 'Hanging sheet 10k', tier: 'deformable', iterations: 10, build: (s) => hangingSheet(s, 100, 100, 8), lead: LEAD, bound: 50 },
  { name: 'Hanging sheet 40k', tier: 'deformable', iterations: 10, build: (s) => hangingSheet(s, 200, 200, 14), lead: LEAD, bound: 50 },
  { name: 'Draped sheet 10k', tier: 'deformable', iterations: 10, build: (s) => drapedSheet(s, 100, 2), lead: LEAD, bound: 50 },
  { name: 'Loaded sheet 10k + 2.6k boxes', tier: 'deformable', iterations: 10, build: (s) => loadedSheet(s, 100, 0.2, 16, 10), lead: LEAD, bound: 50 },
  { name: 'Flag 1.5k on a jointed pole', tier: 'deformable', iterations: 10, build: (s) => flag(s, 50, 30, 4), lead: LEAD, bound: 50 },
];
