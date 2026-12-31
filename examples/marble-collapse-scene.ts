// The marble collapse page's scene, apart from its drawing so the GPU tests run the same scene through World
// (tests-gpu/marble-collapse.gpu.test.ts): a marble block cut at load time into convex Voronoi cells, each one
// convex hull body, standing on a floor, and heavy balls to throw at it. Three break-ups of the same volume:
//
//   loose   the cells at rest, touching, held by nothing but friction
//   glued   the same cells, neighbours held by breakable fixed joints (World.addJoint breakForce) that snap on impact
//   bricks  the block as the same number of boxes in a grid, the like-for-like cost of the simplest shape
//
// The Voronoi cut is written here (no dependency): seeds on a jittered grid, one per brick, and each seed's cell is
// the block clipped by the bisector half-space with every nearer seed. Cells are convex, so each is one hull body.
// Public API only (three-avbd; hullFromTriangles from three-avbd/advanced, which builds a hull from the cell's own
// faces about three times faster than convexHull finds them again).

import { convexHull, type Body, type HullShape, type Joint, type Vec3, type World } from 'three-avbd';
import { hullFromTriangles, MAX_HULL_VERTICES } from 'three-avbd/advanced';

export type Mode = 'loose' | 'glued' | 'bricks';
export const MODES: readonly Mode[] = ['loose', 'glued', 'bricks'];
export const MODE_LABELS: Record<Mode, string> = { loose: 'Loose shards', glued: 'Glued shards', bricks: 'Bricks' };

/** Piece counts offered (the grid is rounded to the block's proportions, so the count built is close to these). */
export const COUNTS: readonly number[] = [1_000, 4_000, 10_000];
export const START = { count: 1_000, mode: 'loose' as Mode };

/**
 * The block: full widths (m) along x, y (up) and z, standing on the floor (its bottom at y = 0). Squat on purpose: a
 * 3 × 4.5 × 2 m block of loose cells (24 to 32 layers at 4,000 and 10,000) crumbled from its top within 2 s, and its
 * bricks leaned and toppled at 10 iterations (scripts/marble-collapse-page.ts).
 */
export const BLOCK: Vec3 = [4, 3, 2.5];
/**
 * The pieces' density (kg/m³) and friction. Density 1, as the other pages' piles, not marble's 2,700: at 2,700 the loose
 * 1,000-cell block slumped to half its height within 2 s at 10 and at 30 iterations, and the glued block sagged 0.3 m
 * before its joints took the load; at 1 it stands (measured headless, scripts/marble-collapse-page.ts). Only mass
 * ratios matter to what the page shows, and the balls keep theirs (BALL).
 */
export const MARBLE = { density: 1, friction: 0.6 } as const;
/**
 * Seeds sit up to half this (a fraction of the grid pitch, each axis) from their grid cell's centre. At 0.7 the cells
 * are more irregular, and the loose block slumped where at 0.5 it stands.
 */
export const JITTER = 0.5;
/** The cut's seed. */
export const SEED = 7;
/** One millimetre of permitted overlap per layer keeps settlement small across the full stack. */
export const WORLD = { dt: 1 / 60, iterations: 10, contactMargin: 0.001 } as const;
/** The floor slab: half-width (m) and thickness. */
export const FLOOR = { half: 30, slab: 1, friction: 0.6 } as const;
/** Thrown balls: radius (m), density (kg/m³), speed (m/s), and how many stay (the oldest goes). */
export const BALL = { radius: 0.45, density: 10, speed: 18, keep: 6 } as const;
/** Bodies besides the pieces: the floor and the balls. */
export const EXTRA_BODIES = 1 + BALL.keep;
/**
 * Glue: neighbours sharing a face of at least this fraction of pitch² get one fixed joint at the face's centre, which
 * breaks (and stays broken) at GLUE.strength times the lighter piece's weight, pull or torque (breakOnPull).
 */
export const GLUE = { minFaceArea: 0.15, strength: 150 } as const;

type V3 = [number, number, number];
const sub = (a: V3, b: V3): V3 => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const dot = (a: V3, b: V3) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const cross = (a: V3, b: V3): V3 => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const norm = (a: V3): V3 => { const l = Math.hypot(a[0], a[1], a[2]) || 1; return [a[0] / l, a[1] / l, a[2] / l]; };

/** A small deterministic generator (mulberry32), so a count always cuts the same block. */
export function random(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export interface Grid {
  /** Cells along x, y and z, and the pitch (m) of each axis. */
  n: [number, number, number];
  pitch: Vec3;
  /** Pieces: n[0] · n[1] · n[2]. */
  count: number;
}

/** The grid for about `count` pieces: cells as near cubes as the block's proportions allow. */
export function gridFor(count: number): Grid {
  if (!Number.isSafeInteger(count) || count < 1) throw new Error('gridFor: count must be a positive integer');
  const edge = Math.cbrt((BLOCK[0] * BLOCK[1] * BLOCK[2]) / count);
  const n = BLOCK.map(w => Math.max(1, Math.round(w / edge))) as [number, number, number];
  return { n, pitch: [BLOCK[0] / n[0], BLOCK[1] / n[1], BLOCK[2] / n[2]], count: n[0] * n[1] * n[2] };
}

/** A face of a cell: a convex polygon, counter-clockwise from outside; `with` the neighbouring cell, or -1 on the block's surface. */
export interface CellFace {
  points: V3[];
  with: number;
}
export interface Cell {
  seed: V3;
  faces: CellFace[];
}

/** The block's six faces, as polygons (the block from (-x/2, 0, -z/2) to (x/2, y, z/2)). */
function blockFaces(): CellFace[] {
  const [x, y, z] = [BLOCK[0] / 2, BLOCK[1], BLOCK[2] / 2];
  const c = (i: number): V3 => [i & 1 ? x : -x, i & 2 ? y : 0, i & 4 ? z : -z];
  // Corner indices of each side, counter-clockwise seen from outside
  const sides = [[0, 4, 6, 2], [1, 3, 7, 5], [0, 1, 5, 4], [2, 6, 7, 3], [0, 2, 3, 1], [4, 5, 7, 6]];
  return sides.map(s => ({ points: s.map(c), with: -1 }));
}

/**
 * Clip a convex cell to the half-space n·x <= d (n unit), the new face marked `tag`. `eps` (m) is how close to the
 * plane counts as on it. Returns the faces unchanged when nothing is outside.
 */
export function clipCell(faces: CellFace[], n: V3, d: number, tag: number, eps: number): CellFace[] {
  let outside = false;
  for (const f of faces) for (const p of f.points) if (dot(n, p) - d > eps) { outside = true; break; }
  if (!outside) return faces;
  const kept: CellFace[] = [];
  const cap: V3[] = [];
  for (const f of faces) {
    const out: V3[] = [];
    const pts = f.points;
    for (let i = 0; i < pts.length; i++) {
      const a = pts[i], b = pts[(i + 1) % pts.length];
      const da = dot(n, a) - d, db = dot(n, b) - d;
      if (da <= eps) out.push(a);
      if (Math.abs(da) <= eps) cap.push(a);
      if ((da < -eps && db > eps) || (da > eps && db < -eps)) {
        const t = da / (da - db);
        const p: V3 = [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t];
        out.push(p);
        cap.push(p);
      }
    }
    const clean = dedupe(out, eps);
    if (clean.length >= 3) kept.push({ points: clean, with: f.with });
  }
  const ring = dedupeSet(cap, eps);
  if (ring.length >= 3) {
    // Around the ring's centre, counter-clockwise about n (seen from outside the cell)
    const c: V3 = [0, 0, 0];
    for (const p of ring) { c[0] += p[0] / ring.length; c[1] += p[1] / ring.length; c[2] += p[2] / ring.length; }
    const u = norm(Math.abs(n[0]) < 0.9 ? cross(n, [1, 0, 0]) : cross(n, [0, 1, 0]));
    const v = cross(n, u);
    ring.sort((p, q) => Math.atan2(dot(sub(p, c), v), dot(sub(p, c), u)) - Math.atan2(dot(sub(q, c), v), dot(sub(q, c), u)));
    kept.push({ points: ring, with: tag });
  }
  return kept;
}

/** Consecutive points (and the last and first) closer than eps merged. */
function dedupe(points: V3[], eps: number): V3[] {
  const out: V3[] = [];
  for (const p of points) if (!out.length || Math.hypot(...sub(p, out[out.length - 1])) > eps) out.push(p);
  while (out.length > 1 && Math.hypot(...sub(out[0], out[out.length - 1])) <= eps) out.pop();
  return out;
}
/** Points closer than eps merged, in any order. */
function dedupeSet(points: V3[], eps: number): V3[] {
  const out: V3[] = [];
  for (const p of points) if (!out.some(q => Math.hypot(...sub(p, q)) <= eps)) out.push(p);
  return out;
}

/**
 * The seeds: one per grid cell, jittered inside it (deterministic in `seed`), except along an axis on which the cell
 * is at the block's surface: there it stays centred, so the outer cells' inner faces stand square to the surface
 * (loose at 10,000, the pieces sliding off the edges in 3 s went from 78 to 41).
 */
export function seedsFor(grid: Grid, seed = SEED): V3[] {
  const rand = random(seed * 7919 + grid.count);
  const out: V3[] = [];
  const [nx, ny, nz] = grid.n;
  for (let k = 0; k < nz; k++) for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) {
    const at = [i, j, k].map((c, a) => {
      const r = (rand() - 0.5) * JITTER;
      return (c + 0.5 + (c === 0 || c === grid.n[a] - 1 ? 0 : r)) * grid.pitch[a];
    });
    out.push([at[0] - BLOCK[0] / 2, at[1], at[2] - BLOCK[2] / 2]);
  }
  return out;
}

/**
 * The block's Voronoi cells, one per seed: each seed's cell is the block clipped by the bisector plane with every
 * seed that can reach it (nearest first; a seed farther than twice the cell's farthest point from its own seed cannot
 * cut it). Seed i of the grid's cell (a, b, c) is i = a + nx (b + ny c).
 */
export function voronoiCells(grid: Grid, seeds: V3[] = seedsFor(grid)): Cell[] {
  const [nx, ny, nz] = grid.n;
  const minPitch = Math.min(...grid.pitch);
  const eps = 1e-7 * Math.max(...BLOCK);
  const cells: Cell[] = [];
  for (let k = 0; k < nz; k++) for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) {
    const self = i + nx * (j + ny * k);
    const s = seeds[self];
    let faces: CellFace[] = [];
    // Candidates within `reach` grid cells, nearest first; widened if the cell could still reach past them
    for (let reach = 2; ; reach++) {
      const near: { at: number; d2: number }[] = [];
      for (let c = Math.max(0, k - reach); c <= Math.min(nz - 1, k + reach); c++)
        for (let b = Math.max(0, j - reach); b <= Math.min(ny - 1, j + reach); b++)
          for (let a = Math.max(0, i - reach); a <= Math.min(nx - 1, i + reach); a++) {
            const at = a + nx * (b + ny * c);
            if (at === self) continue;
            const q = seeds[at];
            near.push({ at, d2: (q[0] - s[0]) ** 2 + (q[1] - s[1]) ** 2 + (q[2] - s[2]) ** 2 });
          }
      near.sort((p, q) => p.d2 - q.d2 || p.at - q.at);
      faces = blockFaces();
      let radius2 = farthest2(faces, s);
      for (const { at, d2 } of near) {
        if (d2 > 4 * radius2) break;
        const q = seeds[at];
        const n = norm(sub(q, s));
        const mid: V3 = [(q[0] + s[0]) / 2, (q[1] + s[1]) / 2, (q[2] + s[2]) / 2];
        faces = clipCell(faces, n, dot(n, mid), at, eps);
        radius2 = farthest2(faces, s);
      }
      // A seed past `reach` cells along an axis is at least reach + 1 - JITTER pitches away along it
      if (4 * radius2 <= ((reach + 1 - JITTER) * minPitch) ** 2 || reach >= Math.max(nx, ny, nz)) break;
    }
    cells.push({ seed: s, faces });
  }
  return cells;
}

function farthest2(faces: CellFace[], s: V3): number {
  let r = 0;
  for (const f of faces) for (const p of f.points) r = Math.max(r, (p[0] - s[0]) ** 2 + (p[1] - s[1]) ** 2 + (p[2] - s[2]) ** 2);
  return r;
}

/** A cell's corners, each once (eps apart), and its faces fanned into triangles over them (outward-wound). */
export function cellMesh(cell: Cell, eps = 1e-6): { positions: number[]; indices: number[] } {
  const corners: V3[] = [];
  const indices: number[] = [];
  const id = (p: V3) => {
    for (let i = 0; i < corners.length; i++) if (Math.hypot(...sub(p, corners[i])) <= eps) return i;
    corners.push(p);
    return corners.length - 1;
  };
  for (const f of cell.faces) {
    const v = f.points.map(id);
    for (let k = 1; k + 1 < v.length; k++) indices.push(v[0], v[k], v[k + 1]);
  }
  return { positions: corners.flat(), indices };
}

/** A polygon's area and centre. */
export function polygonArea(points: V3[]): { area: number; centre: V3 } {
  let area = 0;
  const c: V3 = [0, 0, 0];
  for (let i = 1; i + 1 < points.length; i++) {
    const t = cross(sub(points[i], points[0]), sub(points[i + 1], points[0]));
    const a = Math.hypot(...t) / 2;
    area += a;
    for (let e = 0; e < 3; e++) c[e] += (a * (points[0][e] + points[i][e] + points[i + 1][e])) / 3;
  }
  return { area, centre: area > 0 ? [c[0] / area, c[1] / area, c[2] / area] : points[0] };
}

/** What the cut came to: the cells' hulls, how many were simplified to fit a hull's vertex limit, and the glue. */
export interface Cut {
  grid: Grid;
  cells: Cell[];
  /** One hull per cell, in the block's frame (hullFromTriangles of the cell's faces; convexHull of its corners if they don't close up). */
  hulls: HullShape[];
  /** Corner counts of the cells before convexHull (the hull keeps at most MAX_HULL_VERTICES, 32). */
  corners: number[];
  /** Cells whose hull was simplified (more corners than a hull keeps): their hull is a little smaller than the cell. */
  simplified: number;
  /** Pairs of neighbouring cells to glue (i < j): the shared face's centre and area. */
  glue: { a: number; b: number; at: V3; area: number }[];
  /** Milliseconds the cut took. */
  ms: number;
}

/** Cut the block for about `count` pieces. Deterministic: the same count always cuts the same cells. */
export function cutBlock(count: number): Cut {
  const t = performance.now();
  const grid = gridFor(count);
  const cells = voronoiCells(grid);
  const hulls: HullShape[] = [];
  const corners: number[] = [];
  let simplified = 0;
  for (const cell of cells) {
    const mesh = cellMesh(cell);
    const n = mesh.positions.length / 3;
    corners.push(n);
    // More corners than a hull keeps: both simplify to MAX_HULL_VERTICES of them, spread out
    if (n > MAX_HULL_VERTICES) simplified++;
    const hull = hullFromTriangles(mesh.positions, mesh.indices) ?? convexHull(mesh.positions);
    if (!hull) throw new Error('cutBlock: a cell with no volume');
    hulls.push(hull);
  }
  const p2 = grid.pitch[0] * grid.pitch[1] * grid.pitch[2] / Math.max(...grid.pitch);
  const glue: Cut['glue'] = [];
  cells.forEach((cell, a) => {
    for (const f of cell.faces) {
      if (f.with <= a) continue;
      const { area, centre } = polygonArea(f.points);
      if (area >= GLUE.minFaceArea * p2) glue.push({ a, b: f.with, at: centre, area });
    }
  });
  return { grid, cells, hulls, corners, simplified, glue, ms: performance.now() - t };
}

export interface MarbleScene {
  mode: Mode;
  grid: Grid;
  /** The cut (null for bricks). */
  cut: Cut | null;
  /** The pieces, in cell order. */
  pieces: Body[];
  floor: Body;
  /** The glue joints (glued only). */
  joints: Joint[];
  balls: Body[];
  /** Throw a ball from `from` to arrive at `to` (straight-line time at BALL.speed, gravity allowed for). */
  fire(from: Vec3, to: Vec3): Body | null;
  /** A small push: the top quarter of the block gets `speed` (m/s) along x. */
  nudge(speed?: number): void;
}

/**
 * Contact storage to start with, per body slot (WorldOptions.storage.perBody): a packed block touches all its
 * neighbours from the first step, past the 1 manifold and 4 contacts a body adaptive storage starts with, and the
 * first steps were held while it grew (bricks: 20 steps at 1,000).
 */
export const STORAGE = { growth: 'adaptive', perBody: { pairs: 16, manifolds: 8, contacts: 32 } } as const;

/** Beyond ten layers, two short steps keep the pile standing where even 30 iterations of one long step did not.
 * Six iterations per short step also let a ball break through the 3,900-piece glued block (STE-4405). */
export function worldOptions(count: number) {
  const grid = gridFor(count);
  const settings = grid.n[1] > 10 ? { ...WORLD, dt: 1 / 120, iterations: 6 } : WORLD;
  return { maxBodies: grid.count + EXTRA_BODIES, ...settings, storage: STORAGE } as const;
}

/** Build the scene in `world`: the floor, then the pieces (and the glue), all at rest. `cut` is reused if given. */
export function buildMarble(world: World, mode: Mode, count: number, cut: Cut | null = null): MarbleScene {
  const grid = gridFor(count);
  const floor = world.addBox({ size: [2 * FLOOR.half, FLOOR.slab, 2 * FLOOR.half], position: [0, -FLOOR.slab / 2, 0], fixed: true, friction: FLOOR.friction });
  if (!floor) throw new Error('buildMarble: no room for the floor');
  const pieces: Body[] = [];
  const joints: Joint[] = [];
  if (mode === 'bricks') {
    const [nx, ny, nz] = grid.n;
    for (let k = 0; k < nz; k++) for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) {
      const position: Vec3 = [(i + 0.5) * grid.pitch[0] - BLOCK[0] / 2, (j + 0.5) * grid.pitch[1], (k + 0.5) * grid.pitch[2] - BLOCK[2] / 2];
      const body = world.addBox({ size: [...grid.pitch], position, ...MARBLE });
      if (!body) throw new Error('buildMarble: the world is full');
      pieces.push(body);
    }
  } else {
    cut ??= cutBlock(count);
    for (const shape of cut.hulls) {
      const body = world.addHull({ shape, ...MARBLE });
      if (!body) throw new Error('buildMarble: the world is full');
      pieces.push(body);
    }
    if (mode === 'glued') {
      const g = Math.hypot(...world.gravity);
      for (const { a, b, at } of cut.glue) {
        const A = pieces[a], B = pieces[b];
        const weight = Math.min(cut.hulls[a].volume, cut.hulls[b].volume) * MARBLE.density * g;
        joints.push(world.addJoint(A, B, { anchorA: toLocal(A, at), anchorB: toLocal(B, at), rest: 'current', breakForce: GLUE.strength * weight, breakOnPull: true }));
      }
    }
  }
  const balls: Body[] = [];
  return {
    mode, grid, cut: mode === 'bricks' ? null : cut, pieces, floor, joints, balls,
    fire(from, to) {
      const d: Vec3 = [to[0] - from[0], to[1] - from[1], to[2] - from[2]];
      const t = Math.max(Math.hypot(...d) / BALL.speed, 1e-3);
      const gv = world.gravity;
      const velocity = [0, 1, 2].map(a => d[a] / t - (gv[a] * t) / 2) as Vec3;
      const ball = world.addSphere({ radius: BALL.radius, density: BALL.density, position: from, velocity, friction: MARBLE.friction });
      if (!ball) return null;
      balls.push(ball);
      while (balls.length > BALL.keep) balls.shift()!.remove();
      return ball;
    },
    nudge(speed = 1.5) {
      for (const body of pieces) if (body.position[1] > 0.75 * BLOCK[1]) body.set({ velocity: [speed, 0, 0] });
    },
  };
}

/** A world point in a body's own frame (its pose as added). */
export function toLocal(body: Body, p: V3): Vec3 {
  const [x, y, z, w] = body.rotation;
  const d = sub(p, body.position as V3);
  // The inverse turn: q* = (-x, -y, -z, w)
  const u: V3 = [-x, -y, -z];
  const t = cross(u, d).map(c => 2 * c) as V3;
  const r = cross(u, t);
  return [d[0] + w * t[0] + r[0], d[1] + w * t[1] + r[1], d[2] + w * t[2] + r[2]];
}

/** v turned by the unit quaternion q (x, y, z, w). */
function turn(q: readonly number[], v: V3): V3 {
  const u: V3 = [q[0], q[1], q[2]];
  const t = cross(u, v).map(c => 2 * c) as V3;
  const r = cross(u, t);
  return [v[0] + q[3] * t[0] + r[0], v[1] + q[3] * t[1] + r[1], v[2] + q[3] * t[2] + r[2]];
}

/** The block's six sides as planes n·x = d (outward n). */
const SIDES: { n: V3; d: number }[] = [
  { n: [1, 0, 0], d: BLOCK[0] / 2 }, { n: [-1, 0, 0], d: BLOCK[0] / 2 }, { n: [0, 1, 0], d: BLOCK[1] },
  { n: [0, -1, 0], d: 0 }, { n: [0, 0, 1], d: BLOCK[2] / 2 }, { n: [0, 0, -1], d: BLOCK[2] / 2 },
];

/**
 * Every piece's faces as flat-shaded triangles for one merged draw: per vertex its position and normal in the
 * piece's own frame (as the solver turns and moves it), the piece's body slot, where the vertex was in the
 * block at rest (so a pattern drawn from it runs on unbroken across the cuts), and whether its face is on the
 * block's polished surface (0) or a cut inside it (1). Read from the pieces as added (before any step).
 */
export function pieceFaces(pieces: readonly Body[]): { positions: Float32Array; normals: Float32Array; slots: Float32Array; rest: Float32Array; cut: Float32Array; area: { outer: number; cut: number } } {
  const polys: { body: Body; points: V3[]; normal: V3 }[] = [];
  for (const body of pieces) {
    if (body.hull) {
      const v = body.hull.vertices;
      for (const f of body.hull.faces) polys.push({ body, points: f.verts.map(i => [v[3 * i], v[3 * i + 1], v[3 * i + 2]] as V3), normal: f.normal });
    } else {
      const [x, y, z] = body.size.map(s => s / 2);
      const c = (i: number): V3 => [i & 1 ? x : -x, i & 2 ? y : -y, i & 4 ? z : -z];
      const normals: V3[] = [[-1, 0, 0], [1, 0, 0], [0, -1, 0], [0, 1, 0], [0, 0, -1], [0, 0, 1]];
      [[0, 4, 6, 2], [1, 3, 7, 5], [0, 1, 5, 4], [2, 6, 7, 3], [0, 2, 3, 1], [4, 5, 7, 6]].forEach((s, k) => polys.push({ body, points: s.map(c), normal: normals[k] }));
    }
  }
  let triangles = 0;
  for (const p of polys) triangles += p.points.length - 2;
  const positions = new Float32Array(9 * triangles), normals = new Float32Array(9 * triangles), rest = new Float32Array(9 * triangles);
  const slots = new Float32Array(3 * triangles), cut = new Float32Array(3 * triangles);
  const area = { outer: 0, cut: 0 };
  const tol = 1e-4 * Math.max(...BLOCK);
  let t = 0;
  for (const { body, points, normal } of polys) {
    const q = body.rotation, at = body.position as V3;
    const world = points.map(p => { const r = turn(q, p); return [r[0] + at[0], r[1] + at[1], r[2] + at[2]] as V3; });
    const n = turn(q, normal);
    const outer = SIDES.some(s => dot(s.n, n) > 1 - 1e-6 && world.every(p => Math.abs(dot(s.n, p) - s.d) < tol));
    const a = polygonArea(world).area;
    if (outer) area.outer += a; else area.cut += a;
    for (let k = 1; k + 1 < points.length; k++) {
      for (const i of [0, k, k + 1]) {
        positions.set(points[i], 3 * t);
        normals.set(normal, 3 * t);
        rest.set(world[i], 3 * t);
        slots[t] = body.index;
        cut[t] = outer ? 0 : 1;
        t++;
      }
    }
  }
  return { positions, normals, slots, rest, cut, area };
}
