// The hair evaluation's scene (STE-3657, docs/RODS_DESIGN.md §8.3), apart from its metrics and its drawing, so the
// measurement script (scripts/hair-eval.ts) and the viewer page (examples/hair-eval.ts) build the same thing: the
// head, neck and shoulder proxies on a target, the groom, the head-shake timeline, and arm A (guide strands), arm B
// (a hair mesh's columns, as read from Yuksel and Youksell 2026 and Wu and Yuksel 2016) or H. Arm B is for
// measurement and the owner's review only (§8.7: the hair-mesh method carries a patent notice the owner rules on).
// Moved here unchanged from the script on 2026-12-10; the scene-level damping below is the one addition.

import type { Body, ParticleSet, RodElements, Target, TetElements, World, WorldOptions } from '../src/lib/index.ts';

export type V3 = [number, number, number];
export type Q = [number, number, number, number];
export type Arm = 'A' | 'B' | 'H';
export type Size = 'small' | 'large';

// ---- §8.3, fixed 2026-12-08 ----
export const DT = 1 / 120, ITERATIONS = 10, HZ = 120;
export const R = 0.1, HEAD: V3 = [0, 1.6, 0], PIVOT: V3 = [0, 1.45, 0];
export const NECK = { r: 0.05, a: [0, 1.3, 0] as V3, b: [0, 1.52, 0] as V3 };
export const SHOULDER = { r: 0.07, a: [-0.18, 1.25, 0] as V3, b: [0.18, 1.25, 0] as V3 };
export const L = 0.3, SEGMENTS = 24, SEG = L / SEGMENTS, VERTS = SEGMENTS + 1;
export const THETA = [0.2, 1.25] as const, PSI = [(-150 * Math.PI) / 180, (150 * Math.PI) / 180] as const;
export const V = 20000, MASS = 0.03, EI = 3.5e-9, GA = 3.8, CONTACT = 0.003;
export const SAMPLES = 1000; // drawn strands sampled for M5 and M6
export const GUIDE_COUNTS: Record<Size, number> = { small: 2000, large: 5000 };
export const GRIDS: Record<Size, [number, number]> = { small: [8, 24], large: [16, 48] };

/**
 * Particle damping (ParticleOptions.damping, 1/s) when the scene's damping is on: 2 /s, the value of §8.8's unscored
 * sensitivity. Approved for the scene by the owner on 2026-12-10; the scored runs (§8.8) had none, and the default
 * below stays 0 so they reproduce. A rerun with it is pending the owner's review.
 */
export const APPROVED_DAMPING = 2;

/** What one run of the scene is built with: §8.3, plus the settings §8.8 fixed for both arms, plus tuning. */
export interface HairEvalSpec {
  arm: Arm;
  size: Size;
  /** Scales on the §8.3 starting material (§8.5 tuning): 1 each is the frozen parameters. */
  tune: { bend: number; shear: number; lateral: number; volume: number };
  /** World startAtRest: 'rigid' (§8.8's deviation, held for both arms) or the World's default. */
  restStart: 'rigid' | 'default';
  /** World particleMarginFraction (§8.8: 0.25), or null for the World's default. */
  margin: number | null;
  /** Particle damping (1/s) on every particle, both arms. 0 (§8.3, the scored runs) or APPROVED_DAMPING. */
  damping: number;
  /** Arm A's and H's guide count (a diagnostic override; default GUIDE_COUNTS[size]). */
  guides?: number;
  /** Build the strands with rod elements (default true; false is a diagnostic: plain strands). */
  rods?: boolean;
  /**
   * Arm B's grid of columns (θ rows, ψ columns; default GRIDS[size]). The viewer's coarse hair mesh
   * (examples/hair-look-mesh.ts) sets it, with its own groom as `start`; unscored.
   */
  grid?: [number, number];
}

/** The spec the committed results (§8.8) were measured with: every scale 1, rigid rest start, margin 0.25, no damping. */
export function scoredSpec(arm: Arm, size: Size): HairEvalSpec {
  return { arm, size, tune: { bend: 1, shear: 1, lateral: 1, volume: 1 }, restStart: 'rigid', margin: 0.25, damping: 0 };
}

// ---- small vector and quaternion helpers ----
export const add = (a: V3, b: V3): V3 => [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
export const sub = (a: ArrayLike<number>, b: ArrayLike<number>): V3 => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
export const scale = (a: V3, s: number): V3 => [a[0] * s, a[1] * s, a[2] * s];
export const dot = (a: ArrayLike<number>, b: ArrayLike<number>) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
export const norm = (a: ArrayLike<number>) => Math.sqrt(dot(a, a));
export const cross = (a: V3, b: V3): V3 => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
export const qaxis = (axis: V3, angle: number): Q => { const s = Math.sin(angle / 2); return [axis[0] * s, axis[1] * s, axis[2] * s, Math.cos(angle / 2)]; };
export const rotate = (q: ArrayLike<number>, v: V3): V3 => {
  const u: V3 = [q[0], q[1], q[2]], w = q[3];
  const t = scale(cross(u, v), 2);
  return add(add(v, scale(t, w)), cross(u, t));
};
export const round = (v: number, digits = 4) => Number(v.toPrecision(digits));

// ---- the timeline: 0–3 s still, 3–5 s yaw ±45° at 1.5 Hz, 5–6 s pitch ±20° at 1 Hz, 6–10 s still; sin² envelopes of 0.25 s ----
const envelope = (t: number, span: number) => (t < 0.25 ? Math.sin((Math.PI / 2) * (t / 0.25)) ** 2 : t > span - 0.25 ? Math.sin((Math.PI / 2) * ((span - t) / 0.25)) ** 2 : 1);
export function headRotation(time: number): Q {
  const t = time % 10;
  if (t >= 3 && t < 5) return qaxis([0, 1, 0], ((45 * Math.PI) / 180) * envelope(t - 3, 2) * Math.sin(2 * Math.PI * 1.5 * (t - 3)));
  if (t >= 5 && t < 6) return qaxis([1, 0, 0], ((20 * Math.PI) / 180) * envelope(t - 5, 1) * Math.sin(2 * Math.PI * (t - 5)));
  return [0, 0, 0, 1];
}
/** The timeline's phase at `time` (s), as §8.3 names it. */
export function phaseAt(time: number): string {
  const t = time % 10;
  return t < 3 ? 'still (settling)' : t < 5 ? 'yaw ±45° at 1.5 Hz' : t < 6 ? 'pitch ±20° at 1 Hz' : 'still (final hold)';
}

// ---- the groom (§8.3): a root's path, sampled at SEG ----
export const normalAt = (theta: number, psi: number): V3 => [Math.sin(theta) * Math.sin(psi), Math.cos(theta), -Math.sin(theta) * Math.cos(psi)];
export function strand(theta0: number, psi: number): V3[] {
  const h = 0.004 + (0.036 * (THETA[1] - theta0)) / (THETA[1] - THETA[0]);
  const at = (s: number): V3 => {
    // Along the normal to R + h, along the meridian at R + h to the equator, then straight down
    if (s <= h) return add(HEAD, scale(normalAt(theta0, psi), R + s));
    const arc = (R + h) * (Math.PI / 2 - theta0);
    if (s <= h + arc) return add(HEAD, scale(normalAt(theta0 + (s - h) / (R + h), psi), R + h));
    const eq = add(HEAD, scale(normalAt(Math.PI / 2, psi), R + h));
    return [eq[0], eq[1] - (s - h - arc), eq[2]];
  };
  // Vertices 1.25 cm apart along the path's length (a fine walk of the path, then chords of SEG)
  const pts: V3[] = [at(0)];
  let s = 0;
  let last = pts[0];
  // The path has unit speed, so a chord is never longer than the path between its ends: points less than SEG along
  // from the last vertex (with a 0.1% margin for rounding) cannot be the next one, and are stepped over unevaluated
  // (the same sum of 1e-5 steps, so the same vertices as evaluating every one; 2026-12-10, 50× faster)
  let lastS = 0;
  while (pts.length < VERTS) {
    s += 1e-5;
    if (s - lastS < 0.999 * SEG) continue;
    const p = at(s);
    if (norm(sub(p, last)) >= SEG) { pts.push(p); last = p; lastS = s; }
  }
  return pts;
}
/**
 * The `count` smallest of `n` distances, as indices, nearest first; equal distances keep index order. The same list as
 * sorting all n stably by distance and taking the first `count`, without the sort (A at 5,000 guides sorted 5,000 lists of
 * 5,000 for its neighbours, seconds of CPU).
 */
function nearest(n: number, count: number, distance: (o: number) => number, skip = -1): [number, number][] {
  const best: [number, number][] = [];
  for (let o = 0; o < n; o++) {
    if (o === skip) continue;
    const d = distance(o);
    if (best.length === count && !(d < best[count - 1][1])) continue;
    // After every entry no farther than d, so ties stay in index order
    let at = best.length;
    while (at > 0 && best[at - 1][1] > d) at--;
    best.splice(at, 0, [o, d]);
    if (best.length > count) best.pop();
  }
  return best;
}

/**
 * Rest lengths for `pairs` of particles at `positions`, exactly as World.addDistanceConstraints makes them when given
 * none (Math.hypot of the same f32 positions, stored as f32). Given explicitly because the World, measuring each end, copies
 * every position of the set (World.endPosition → particleState, src/lib/world.ts; 2026-12-10): rows × particles of work,
 * 4.3 s for A at 2,000 guides and 22 s at 5,000. A library cost, reported, not changed here.
 */
function restLengths(positions: Float32Array, pairs: readonly (readonly [number, number])[]): Float32Array {
  const rest = new Float32Array(pairs.length);
  pairs.forEach(([a, b], k) => { rest[k] = Math.hypot(positions[3 * a] - positions[3 * b], positions[3 * a + 1] - positions[3 * b + 1], positions[3 * a + 2] - positions[3 * b + 2]); });
  return rest;
}

/** Roots evenly by area on the scalp patch (a spherical Fibonacci set over the patch): n of them, the i-th. */
const PHI = (Math.sqrt(5) - 1) / 2;
export function rootAt(i: number, n: number): [number, number] {
  const c0 = Math.cos(THETA[0]), c1 = Math.cos(THETA[1]);
  const theta = Math.acos(c0 - ((i + 0.5) / n) * (c0 - c1));
  const psi = PSI[0] + (PSI[1] - PSI[0]) * ((i * PHI) % 1);
  return [theta, psi];
}

// ---- building an arm ----
/** One drawn sample strand: a weighted sum of simulated curves' vertices (curve indices `idx`), plus `offset` in the head frame. */
export interface DrawWeights { idx: number[]; w: number[]; offset: V3 }

export interface Built {
  world: World;
  set: ParticleSet;
  head: Body;
  neck: Body;
  shoulders: Body;
  target: Target;
  /** Every rod element's solver slot (once placed). */
  rodSlots: () => number[];
  tets: TetElements | null;
  curves: number;
  /** The tets, as particle indices (B), for M7's inverted count. */
  tetList: number[];
  /** Neighbouring curve pairs for M7. */
  pairs: [number, number][];
  /** The drawn sample strands' weights (SAMPLES of them), which `draw` applies. */
  weights: DrawWeights[];
  /**
   * Weights for `count` drawn strands spread evenly over the V roots, as the samples are (weightsFor(SAMPLES) is
   * `weights`; weightsFor(V) is every drawn strand), those from `first` to before `end` (to spread the work).
   */
  weightsFor: (count: number, first?: number, end?: number) => DrawWeights[];
  /** Each drawn sample strand's vertices, a weighted sum of simulated vertices plus a head-frame offset: `draw(x, q)`. */
  draw: (x: Float32Array, q: ArrayLike<number>) => Float32Array;
  params: Record<string, number | string>;
  drawBytes: number;
}

/** The World options a spec needs for `curves` curves (no device or renderer). */
export function hairWorldOptions(spec: HairEvalSpec, curves: number): WorldOptions {
  return { maxBodies: 4, maxParticles: curves * VERTS, maxTargets: 1, dt: DT, iterations: ITERATIONS, ...(spec.restStart === 'rigid' ? { startAtRest: 'rigid' as const } : {}), ...(spec.margin !== null ? { particleMarginFraction: spec.margin } : {}), storage: { growth: 'adaptive', perBody: { pairs: 8, manifolds: 8, contacts: 16 } } };
}

/** The stages of a build, in order, as `stage` is told them (each is the work about to start). */
export type BuildStage = 'groom' | 'world' | 'bodies' | 'particles' | 'pins' | 'rows' | 'rods' | 'neighbours' | 'mesh' | 'lateral' | 'tets' | 'addTets' | 'samples';

/**
 * Build `spec` in a new World made by `create` (given hairWorldOptions; the caller adds its device or renderer);
 * `start` (positions of every vertex, flat) replaces the authored groom (the settled start). `stage`, if given, is
 * awaited before each stage: a page yields there to draw its progress (A at 5,000 guides spends seconds in the CPU
 * stages). It changes nothing built.
 */
export async function buildHairEval(create: (options: WorldOptions) => Promise<World>, spec: HairEvalSpec, start: Float32Array | null = null, stage?: (name: BuildStage) => unknown): Promise<Built> {
  const which = spec.arm, tune = spec.tune, damping = spec.damping;
  await stage?.('groom');
  const GUIDES = spec.guides ?? GUIDE_COUNTS[spec.size];
  const roots: [number, number][] = [];
  const nCurve: number[] = [];
  let grid: [number, number] | null = null;
  if (which === 'B') {
    grid = spec.grid ?? GRIDS[spec.size];
    const [nt, np] = grid;
    const dTheta = (THETA[1] - THETA[0]) / (nt - 1), dPsi = (PSI[1] - PSI[0]) / (np - 1);
    let total = 0;
    for (let i = 0; i < nt; i++) for (let j = 0; j < np; j++) {
      roots.push([THETA[0] + i * dTheta, PSI[0] + j * dPsi]);
      // Scalp area a column stands for: sin θ dθ dψ, half at a border row or column
      const w = Math.sin(THETA[0] + i * dTheta) * (i === 0 || i === nt - 1 ? 0.5 : 1) * (j === 0 || j === np - 1 ? 0.5 : 1);
      nCurve.push(w);
      total += w;
    }
    for (let k = 0; k < nCurve.length; k++) nCurve[k] = (V * nCurve[k]) / total;
  } else {
    for (let i = 0; i < GUIDES; i++) { roots.push(rootAt(i, GUIDES)); nCurve.push(V / GUIDES); }
  }
  const curves = roots.length;
  const positions = new Float32Array(curves * VERTS * 3);
  if (start) positions.set(start);
  else roots.forEach(([t, p], c) => strand(t, p).forEach((x, k) => positions.set(x, 3 * (c * VERTS + k))));
  const masses = new Float32Array(curves * VERTS);
  for (let c = 0; c < curves; c++) for (let k = 1; k < VERTS; k++) masses[c * VERTS + k] = (MASS * (nCurve[c] / V)) / SEGMENTS;
  await stage?.('world');
  const world = await create(hairWorldOptions(spec, curves));
  await stage?.('bodies');
  const head = world.addSphere({ radius: R, position: HEAD, fixed: true })!;
  const neck = world.addCapsule({ radius: NECK.r, halfLength: (NECK.b[1] - NECK.a[1]) / 2, position: [0, (NECK.a[1] + NECK.b[1]) / 2, 0], fixed: true })!;
  const shoulders = world.addCapsule({ radius: SHOULDER.r, halfLength: SHOULDER.b[0], position: [0, SHOULDER.a[1], 0], rotation: qaxis([0, 0, 1], Math.PI / 2), fixed: true })!;
  const target = world.addTarget({ position: PIVOT })!;
  target.drive(head, { position: sub(HEAD, PIVOT) });
  target.drive(neck, { position: [0, (NECK.a[1] + NECK.b[1]) / 2 - PIVOT[1], 0] });
  await stage?.('particles');
  const set = world.addParticles({ positions, masses, radius: CONTACT, ...(damping > 0 ? { damping } : {}) })!;
  const chains = Array.from({ length: curves }, (_, c) => Array.from({ length: VERTS }, (_, k) => c * VERTS + k));
  await stage?.('pins');
  world.attach(set, chains.map((ch) => ch[0]), target, { stiffness: 'pin' });
  await stage?.('rows');
  const along: [number, number][] = [];
  for (const ch of chains) for (let k = 0; k < SEGMENTS; k++) along.push([ch[k], ch[k + 1]]);
  world.addDistanceConstraints(set, along, { stiffness: 'hard', rest: restLengths(positions, along) });
  // Rods: one material per curve (n drawn hairs a curve), so one addRods call a distinct n
  const byN = new Map<number, number[][]>();
  chains.forEach((ch, c) => { const n = round(nCurve[c], 6); const list = byN.get(n); if (list) list.push(ch); else byN.set(n, [ch]); });
  await stage?.('rods');
  const rodSets: RodElements[] = [];
  if (spec.rods !== false) for (const [n, list] of byN) rodSets.push(world.addRods(set, list, { stretchShear: tune.shear * n * GA, bendTwist: tune.bend * n * EI, parent: head }));
  const params: Record<string, number | string> = { curves, particles: curves * VERTS, bendScale: tune.bend, shearScale: tune.shear };
  const pairs: [number, number][] = [];
  let tets: TetElements | null = null;
  const tetList: number[] = [];
  const nCurveMean = nCurve.reduce((a, b) => a + b, 0) / curves;
  // Hessian scale of the bending element at a vertex (k̃_bt / l³), B's and H's starting lateral stiffness (§8.3)
  const bendHessian = (nCurveMean * EI * tune.bend) / SEG ** 3;
  await stage?.(which === 'B' ? 'mesh' : 'neighbours');
  if (which === 'B') {
    const [nt, np] = grid!;
    const id = (i: number, j: number) => i * np + j;
    for (let i = 0; i < nt; i++) for (let j = 0; j < np; j++) { if (i + 1 < nt) pairs.push([id(i, j), id(i + 1, j)]); if (j + 1 < np) pairs.push([id(i, j), id(i, j + 1)]); }
    // Lateral rows on every layer's quad edges and both diagonals (not on the pinned root layer)
    const lateral = new Map<string, [number, number]>();
    const link = (a: number, b: number) => { const key = a < b ? `${a},${b}` : `${b},${a}`; lateral.set(key, [a, b]); };
    for (let k = 1; k < VERTS; k++) for (let i = 0; i + 1 < nt; i++) for (let j = 0; j + 1 < np; j++) {
      const v = (ii: number, jj: number) => id(ii, jj) * VERTS + k;
      link(v(i, j), v(i + 1, j)); link(v(i, j), v(i, j + 1)); link(v(i + 1, j), v(i + 1, j + 1)); link(v(i, j + 1), v(i + 1, j + 1));
      link(v(i, j), v(i + 1, j + 1)); link(v(i + 1, j), v(i, j + 1));
    }
    const kLat = bendHessian * tune.lateral;
    await stage?.('lateral');
    const lateralRows = [...lateral.values()];
    world.addDistanceConstraints(set, lateralRows, { stiffness: kLat, rest: restLengths(positions, lateralRows) });
    await stage?.('tets');
    // Volume: eight overlapping corner tets a prism (Wu and Yuksel 2016), as Stable Neo-Hookean tets with a small μ
    let edgeSum = 0, volSum = 0, skipped = 0;
    for (let k = 0; k < SEGMENTS; k++) for (let i = 0; i + 1 < nt; i++) for (let j = 0; j + 1 < np; j++) {
      const v = (ii: number, jj: number, kk: number) => id(ii, jj) * VERTS + kk;
      const quad = (kk: number) => [v(i, j, kk), v(i + 1, j, kk), v(i + 1, j + 1, kk), v(i, j + 1, kk)];
      const lo = quad(k), hi = quad(k + 1);
      for (const [layer, other] of [[lo, hi], [hi, lo]]) for (let c = 0; c < 4; c++) {
        let t = [layer[c], layer[(c + 1) % 4], layer[(c + 3) % 4], other[c]];
        const p = (n: number) => positions.subarray(3 * t[n], 3 * t[n] + 3);
        let vol = dot(sub(p(1), p(0)), cross(sub(p(2), p(0)), sub(p(3), p(0)))) / 6;
        if (vol < 0) { t = [t[0], t[2], t[1], t[3]]; vol = -vol; }
        if (vol < 1e-12) { skipped++; continue; }
        tetList.push(...t);
        volSum += vol;
        edgeSum += norm(sub(p(1), p(0)));
      }
    }
    const tetCount = tetList.length / 4;
    const edge = edgeSum / tetCount, vol = volSum / tetCount;
    // Young's modulus so a tet's per-vertex Hessian scale E·V₀/edge² matches the bending element's, ν 0.45 (λ ≈ 6.4 μ)
    const youngs = ((bendHessian * edge * edge) / vol) * tune.volume;
    await stage?.('addTets');
    tets = world.addTets(set, tetList, { youngs, poisson: 0.45 });
    Object.assign(params, { lateralScale: tune.lateral, volumeScale: tune.volume, lateralRows: lateral.size, lateralStiffness: round(kLat), tets: tetCount, tetsSkipped: skipped, youngs: round(youngs), poisson: 0.45 });
  } else {
    // A's and H's neighbours: each guide's 6 nearest by root (chord distance on the unit sphere)
    const rootDir = roots.map(([t, p]) => normalAt(t, p));
    const near = (c: number, count: number) => nearest(curves, count, (o) => norm(sub(rootDir[o], rootDir[c])), c).map(([o]) => o);
    const seen = new Set<string>();
    const nearest6 = rootDir.map((_, c) => near(c, 6));
    nearest6.forEach((list, c) => list.forEach((o) => { const key = c < o ? `${c},${o}` : `${o},${c}`; if (!seen.has(key)) { seen.add(key); pairs.push([Math.min(c, o), Math.max(c, o)]); } }));
    if (which === 'H') {
      // H: soft rows at every layer between each guide and its three nearest guides by root; no tets
      const rows = new Map<string, [number, number]>();
      nearest6.forEach((list, c) => list.slice(0, 3).forEach((o) => { for (let k = 1; k < VERTS; k++) { const a = c * VERTS + k, b = o * VERTS + k; rows.set(a < b ? `${a},${b}` : `${b},${a}`, [a, b]); } }));
      const kLat = bendHessian * tune.lateral;
      const softRows = [...rows.values()];
      world.addDistanceConstraints(set, softRows, { stiffness: kLat, rest: restLengths(positions, softRows) });
      Object.assign(params, { lateralScale: tune.lateral, lateralRows: rows.size, lateralStiffness: round(kLat) });
    }
  }
  // Drawn sample strands: SAMPLES of the V roots, evenly (every V/SAMPLES-th of the V sequence)
  await stage?.('samples');
  const rest = positions.slice();
  const restRoot = (c: number): V3 => [rest[3 * c * VERTS], rest[3 * c * VERTS + 1], rest[3 * c * VERTS + 2]];
  const rootNormal = roots.map(([t, p]) => normalAt(t, p));
  // `count` strands evenly over the V roots (every V/count-th of the V sequence), those from `first` to before `end`
  const weightsFor = (count: number, first = 0, end = count): DrawWeights[] => {
    const weights: DrawWeights[] = [];
    for (let s = first; s < end; s++) {
      const [theta, psi] = rootAt(Math.floor((s + 0.5) * (V / count)), V);
      const root = add(HEAD, scale(normalAt(theta, psi), R));
      let idx: number[], w: number[];
      if (which === 'B') {
        // Bilinear over the face's four columns, at (u, v) in the face
        const [nt, np] = grid!;
        const ft = ((theta - THETA[0]) / (THETA[1] - THETA[0])) * (nt - 1), fp = ((psi - PSI[0]) / (PSI[1] - PSI[0])) * (np - 1);
        const i = Math.min(nt - 2, Math.floor(ft)), j = Math.min(np - 2, Math.floor(fp)), u = ft - i, v = fp - j;
        idx = [i * np + j, (i + 1) * np + j, (i + 1) * np + j + 1, i * np + j + 1];
        w = [(1 - u) * (1 - v), u * (1 - v), u * v, (1 - u) * v];
        weights.push({ idx, w, offset: [0, 0, 0] });
      } else {
        // A child: its three nearest guides by root, inverse-distance weights, plus its root's offset in the head frame
        const d = normalAt(theta, psi);
        const near3 = nearest(curves, 3, (c) => norm(sub(rootNormal[c], d)));
        idx = near3.map(([c]) => c);
        const inv = near3.map(([, dist]) => 1 / Math.max(dist, 1e-9));
        const sum = inv.reduce((a, b) => a + b, 0);
        w = inv.map((x) => x / sum);
        let blend: V3 = [0, 0, 0];
        idx.forEach((c, k) => { blend = add(blend, scale(restRoot(c), w[k])); });
        weights.push({ idx, w, offset: sub(root, blend) });
      }
    }
    return weights;
  };
  const weights = weightsFor(SAMPLES);
  const out = new Float32Array(SAMPLES * VERTS * 3);
  const draw = (x: Float32Array, q: ArrayLike<number>) => {
    weights.forEach(({ idx, w, offset }, s) => {
      const off = rotate(q, offset);
      for (let k = 0; k < VERTS; k++) {
        let p: V3 = [0, 0, 0];
        idx.forEach((c, m) => { const o = 3 * (c * VERTS + k); p = add(p, [x[o] * w[m], x[o + 1] * w[m], x[o + 2] * w[m]]); });
        out.set(add(p, off), 3 * (s * VERTS + k));
      }
    });
    return out;
  };
  const drawBytes = which === 'B' ? 4 * (grid![0] - 1) * (grid![1] - 1) : 36 * V;
  return { world, set, head, neck, shoulders, target, rodSlots: () => rodSets.flatMap((r) => r.slots), tets, curves, tetList, pairs, weights, weightsFor, draw, params, drawBytes };
}

/** Set the head's pose for step `n` (its time) and step. */
export function stepTo(b: Built, n: number) {
  b.target.set({ position: PIVOT, rotation: headRotation(n * DT) });
  b.world.step();
}

/** Each segment's length in `x` (flat positions), curve by curve: the rest lengths M3's stretch is read against. */
export function segmentLengths(b: Built, x: Float32Array): number[] {
  const lengths: number[] = [];
  for (let c = 0; c < b.curves; c++) for (let k = 0; k < SEGMENTS; k++) { const o = 3 * (c * VERTS + k); lengths.push(norm(sub(x.subarray(o + 3, o + 6), x.subarray(o, o + 3)))); }
  return lengths;
}
