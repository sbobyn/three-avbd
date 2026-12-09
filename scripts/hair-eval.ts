// Hair evaluation (STE-3657, docs/RODS_DESIGN.md §8): the shared head-shake scene (§8.3), built for arm A (guide
// strands) or arm B (a hair mesh's columns, as read from Yuksel and Youksell 2026 and Wu and Yuksel 2016; a
// measurement script only, §8.7: the hair-mesh method carries a patent notice the owner rules on), and the metrics
// of §8.4 read from readbacks. Headless Dawn, M4 Max only: nothing here is a claim for the M1 or the GTX 1080.
//
// Modes (each writes its JSON with --json):
// - quality: one 10 s run: M4 (naive sag, and the settled-start creep from a second World), M5, M6, M7.
// - stability: M3, 36,000 steps (the timeline 30 times), read every 1 s.
// - timing: M1, 5 runs from new Worlds, steps 360–719 in samples of 10, under the GPU quiet lock with no other node
//   GPU process running (waits for both); also M2 (bytes of every live GPU buffer after the first step).
// - memory: M2 alone (one World, one step; no timing, so no lock).
//
// Diagnostics used once (2026-12-08), not metrics: DEBUG=1 prints the deepest vertex every 0.5 s of a quality run,
// NO_RODS=1 builds the strands without rod elements, GUIDES=n overrides arm A's guide count.
//
// Run: node --experimental-transform-types --no-warnings scripts/hair-eval.ts <A|B|H> <small|large> <quality|stability|timing|memory>
//        [--bend s] [--shear s] [--lateral s] [--volume s] [--rest-start rigid|default] [--margin fraction|default] [--damping rate] [--json <file>]
import { execSync } from 'node:child_process';
import { existsSync, unlinkSync, writeFileSync } from 'node:fs';
import { loadavg } from 'node:os';
import { J_ROD_Q, JOINT_FLOATS } from '../src/avbd3d/gpu/layout.ts';
import { World } from '../src/lib/index.ts';
import type { Body, ParticleSet, RodElements, Target, TetElements } from '../src/lib/index.ts';
import { device, skip } from '../tests-gpu/device.ts';

if (!device) {
  console.log(`skipped: ${skip}`);
  process.exit(0);
}
const gpu: GPUDevice = device;
const args = process.argv.slice(2);
const take = (flag: string) => { const at = args.indexOf(flag); return at >= 0 ? args.splice(at, 2)[1] : undefined; };
const jsonPath = take('--json') ?? null;
// The rest start (World startAtRest): §8.3 left it unset. Its default holds a released soft body up (docs/FINDINGS.md
// 2026-12-06), which would hide M4's sag, so both arms run with 'rigid' (particles never started at rest) unless
// --rest-start default is given.
const restStart = take('--rest-start') ?? 'rigid';
// The particle–body contact margin (World particleMarginFraction): §8.3 left it unset too. At the World's default a
// contact rests 1 cm deep (the method's COLLISION_MARGIN), so every resting vertex would read 10 mm against G3's 3 mm
// whatever the arm; both arms run with contacts resting at most this fraction of the 3 mm radius deep ('default': the margin).
const marginArg = take('--margin') ?? '0.25';
const margin = marginArg === 'default' ? null : Number(marginArg);
// Particle damping (ParticleOptions.damping, 1/s): §8.3 fixed none (0). A non-zero value is a scene sensitivity, held equal
// between arms and reported apart from the scored runs.
const damping = Number(take('--damping') ?? 0);
const tune = { bend: Number(take('--bend') ?? 1), shear: Number(take('--shear') ?? 1), lateral: Number(take('--lateral') ?? 1), volume: Number(take('--volume') ?? 1) };
const [arm, size, mode] = args as ['A' | 'B' | 'H', 'small' | 'large', 'quality' | 'stability' | 'timing' | 'memory'];
if (!['A', 'B', 'H'].includes(arm) || !['small', 'large'].includes(size) || !['quality', 'stability', 'timing', 'memory'].includes(mode)) throw new Error('usage: hair-eval.ts <A|B|H> <small|large> <quality|stability|timing>');

type V3 = [number, number, number];
type Q = [number, number, number, number];

// ---- §8.3, fixed 2026-12-08 ----
const DT = 1 / 120, ITERATIONS = 10, HZ = 120;
const R = 0.1, HEAD: V3 = [0, 1.6, 0], PIVOT: V3 = [0, 1.45, 0];
const NECK = { r: 0.05, a: [0, 1.3, 0] as V3, b: [0, 1.52, 0] as V3 };
const SHOULDER = { r: 0.07, a: [-0.18, 1.25, 0] as V3, b: [0.18, 1.25, 0] as V3 };
const L = 0.3, SEGMENTS = 24, SEG = L / SEGMENTS, VERTS = SEGMENTS + 1;
const THETA = [0.2, 1.25] as const, PSI = [(-150 * Math.PI) / 180, (150 * Math.PI) / 180] as const;
const V = 20000, MASS = 0.03, EI = 3.5e-9, GA = 3.8, CONTACT = 0.003;
const SAMPLES = 1000; // drawn strands sampled for M5 and M6
const GUIDES = Number(process.env.GUIDES ?? { small: 2000, large: 5000 }[size]);
const GRID = { small: [8, 24], large: [16, 48] }[size] as [number, number];

// ---- small vector and quaternion helpers ----
const add = (a: V3, b: V3): V3 => [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
const sub = (a: ArrayLike<number>, b: ArrayLike<number>): V3 => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const scale = (a: V3, s: number): V3 => [a[0] * s, a[1] * s, a[2] * s];
const dot = (a: ArrayLike<number>, b: ArrayLike<number>) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const norm = (a: ArrayLike<number>) => Math.sqrt(dot(a, a));
const cross = (a: V3, b: V3): V3 => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const qaxis = (axis: V3, angle: number): Q => { const s = Math.sin(angle / 2); return [axis[0] * s, axis[1] * s, axis[2] * s, Math.cos(angle / 2)]; };
const rotate = (q: ArrayLike<number>, v: V3): V3 => {
  const u: V3 = [q[0], q[1], q[2]], w = q[3];
  const t = scale(cross(u, v), 2);
  return add(add(v, scale(t, w)), cross(u, t));
};
const percentile = (xs: number[], p: number) => { if (!xs.length) return 0; const s = [...xs].sort((a, b) => a - b); return s[Math.min(s.length - 1, Math.floor(p * s.length))]; };
const round = (v: number, digits = 4) => Number(v.toPrecision(digits));

// ---- the timeline: 0–3 s still, 3–5 s yaw ±45° at 1.5 Hz, 5–6 s pitch ±20° at 1 Hz, 6–10 s still; sin² envelopes of 0.25 s ----
const envelope = (t: number, span: number) => (t < 0.25 ? Math.sin((Math.PI / 2) * (t / 0.25)) ** 2 : t > span - 0.25 ? Math.sin((Math.PI / 2) * ((span - t) / 0.25)) ** 2 : 1);
function headRotation(time: number): Q {
  const t = time % 10;
  if (t >= 3 && t < 5) return qaxis([0, 1, 0], ((45 * Math.PI) / 180) * envelope(t - 3, 2) * Math.sin(2 * Math.PI * 1.5 * (t - 3)));
  if (t >= 5 && t < 6) return qaxis([1, 0, 0], ((20 * Math.PI) / 180) * envelope(t - 5, 1) * Math.sin(2 * Math.PI * (t - 5)));
  return [0, 0, 0, 1];
}

// ---- the groom (§8.3): a root's path, sampled at SEG ----
const normalAt = (theta: number, psi: number): V3 => [Math.sin(theta) * Math.sin(psi), Math.cos(theta), -Math.sin(theta) * Math.cos(psi)];
function strand(theta0: number, psi: number): V3[] {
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
  while (pts.length < VERTS) {
    s += 1e-5;
    const p = at(s);
    if (norm(sub(p, last)) >= SEG) { pts.push(p); last = p; }
  }
  return pts;
}
/** Roots evenly by area on the scalp patch (a spherical Fibonacci set over the patch): n of them, the i-th. */
const PHI = (Math.sqrt(5) - 1) / 2;
function rootAt(i: number, n: number): [number, number] {
  const c0 = Math.cos(THETA[0]), c1 = Math.cos(THETA[1]);
  const theta = Math.acos(c0 - ((i + 0.5) / n) * (c0 - c1));
  const psi = PSI[0] + (PSI[1] - PSI[0]) * ((i * PHI) % 1);
  return [theta, psi];
}

// ---- building an arm ----
interface Built {
  world: World;
  set: ParticleSet;
  head: Body;
  neck: Body;
  target: Target;
  /** Every rod element's solver slot (once placed). */
  rodSlots: () => number[];
  tets: TetElements | null;
  curves: number;
  /** The tets, as particle indices (B), for M7's inverted count. */
  tetList: number[];
  /** Neighbouring curve pairs for M7. */
  pairs: [number, number][];
  /** Each drawn sample strand's vertices, a weighted sum of simulated vertices plus a head-frame offset: `draw(x, q)`. */
  draw: (x: Float32Array, q: ArrayLike<number>) => Float32Array;
  params: Record<string, number | string>;
  drawBytes: number;
}

/** Build arm `which` at `size` in a new World; `start` (positions of every vertex, flat) replaces the authored groom (the settled start). */
async function build(which: 'A' | 'B' | 'H', start: Float32Array | null = null): Promise<Built> {
  const roots: [number, number][] = [];
  const nCurve: number[] = [];
  let grid: [number, number] | null = null;
  if (which === 'B') {
    grid = GRID;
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
  const world = await World.create({ device: gpu, maxBodies: 4, maxParticles: curves * VERTS, maxTargets: 1, dt: DT, iterations: ITERATIONS, ...(restStart === 'rigid' ? { startAtRest: 'rigid' as const } : {}), ...(margin !== null ? { particleMarginFraction: margin } : {}), storage: { growth: 'adaptive', perBody: { pairs: 8, manifolds: 8, contacts: 16 } } });
  const head = world.addSphere({ radius: R, position: HEAD, fixed: true })!;
  const neck = world.addCapsule({ radius: NECK.r, halfLength: (NECK.b[1] - NECK.a[1]) / 2, position: [0, (NECK.a[1] + NECK.b[1]) / 2, 0], fixed: true })!;
  world.addCapsule({ radius: SHOULDER.r, halfLength: SHOULDER.b[0], position: [0, SHOULDER.a[1], 0], rotation: qaxis([0, 0, 1], Math.PI / 2), fixed: true });
  const target = world.addTarget({ position: PIVOT })!;
  target.drive(head, { position: sub(HEAD, PIVOT) });
  target.drive(neck, { position: [0, (NECK.a[1] + NECK.b[1]) / 2 - PIVOT[1], 0] });
  const set = world.addParticles({ positions, masses, radius: CONTACT, ...(damping > 0 ? { damping } : {}) })!;
  const chains = Array.from({ length: curves }, (_, c) => Array.from({ length: VERTS }, (_, k) => c * VERTS + k));
  world.attach(set, chains.map((ch) => ch[0]), target, { stiffness: 'pin' });
  const along: [number, number][] = [];
  for (const ch of chains) for (let k = 0; k < SEGMENTS; k++) along.push([ch[k], ch[k + 1]]);
  world.addDistanceConstraints(set, along, { stiffness: 'hard' });
  // Rods: one material per curve (n drawn hairs a curve), so one addRods call a distinct n
  const byN = new Map<number, number[][]>();
  chains.forEach((ch, c) => { const n = round(nCurve[c], 6); byN.set(n, [...(byN.get(n) ?? []), ch]); });
  const rodSets: RodElements[] = [];
  if (!process.env.NO_RODS) for (const [n, list] of byN) rodSets.push(world.addRods(set, list, { stretchShear: tune.shear * n * GA, bendTwist: tune.bend * n * EI, parent: head }));
  const params: Record<string, number | string> = { curves, particles: curves * VERTS, bendScale: tune.bend, shearScale: tune.shear };
  const pairs: [number, number][] = [];
  let tets: TetElements | null = null;
  const tetList: number[] = [];
  const nCurveMean = nCurve.reduce((a, b) => a + b, 0) / curves;
  // Hessian scale of the bending element at a vertex (k̃_bt / l³), B's and H's starting lateral stiffness (§8.3)
  const bendHessian = (nCurveMean * EI * tune.bend) / SEG ** 3;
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
    world.addDistanceConstraints(set, [...lateral.values()], { stiffness: kLat });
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
    tets = world.addTets(set, tetList, { youngs, poisson: 0.45 });
    Object.assign(params, { lateralScale: tune.lateral, volumeScale: tune.volume, lateralRows: lateral.size, lateralStiffness: round(kLat), tets: tetCount, tetsSkipped: skipped, youngs: round(youngs), poisson: 0.45 });
  } else {
    // A's and H's neighbours: each guide's 6 nearest by root (chord distance on the unit sphere)
    const rootDir = roots.map(([t, p]) => normalAt(t, p));
    const near = (c: number, count: number) => rootDir.map((d, o) => [o, norm(sub(d, rootDir[c]))] as [number, number]).filter(([o]) => o !== c).sort((a, b) => a[1] - b[1]).slice(0, count).map(([o]) => o);
    const seen = new Set<string>();
    const nearest6 = rootDir.map((_, c) => near(c, 6));
    nearest6.forEach((list, c) => list.forEach((o) => { const key = c < o ? `${c},${o}` : `${o},${c}`; if (!seen.has(key)) { seen.add(key); pairs.push([Math.min(c, o), Math.max(c, o)]); } }));
    if (which === 'H') {
      // H: soft rows at every layer between each guide and its three nearest guides by root; no tets
      const rows = new Map<string, [number, number]>();
      nearest6.forEach((list, c) => list.slice(0, 3).forEach((o) => { for (let k = 1; k < VERTS; k++) { const a = c * VERTS + k, b = o * VERTS + k; rows.set(a < b ? `${a},${b}` : `${b},${a}`, [a, b]); } }));
      const kLat = bendHessian * tune.lateral;
      world.addDistanceConstraints(set, [...rows.values()], { stiffness: kLat });
      Object.assign(params, { lateralScale: tune.lateral, lateralRows: rows.size, lateralStiffness: round(kLat) });
    }
  }
  // Drawn sample strands: SAMPLES of the V roots, evenly (every V/SAMPLES-th of the V sequence)
  const weights: { idx: number[]; w: number[]; offset: V3 }[] = [];
  const rest = positions.slice();
  const restRoot = (c: number): V3 => [rest[3 * c * VERTS], rest[3 * c * VERTS + 1], rest[3 * c * VERTS + 2]];
  for (let s = 0; s < SAMPLES; s++) {
    const [theta, psi] = rootAt(Math.floor((s + 0.5) * (V / SAMPLES)), V);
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
      const near3 = roots.map(([t, p], c) => [c, norm(sub(normalAt(t, p), d))] as [number, number]).sort((a, b) => a[1] - b[1]).slice(0, 3);
      idx = near3.map(([c]) => c);
      const inv = near3.map(([, dist]) => 1 / Math.max(dist, 1e-9));
      const sum = inv.reduce((a, b) => a + b, 0);
      w = inv.map((x) => x / sum);
      let blend: V3 = [0, 0, 0];
      idx.forEach((c, k) => { blend = add(blend, scale(restRoot(c), w[k])); });
      weights.push({ idx, w, offset: sub(root, blend) });
    }
  }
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
  return { world, set, head, neck, target, rodSlots: () => rodSets.flatMap((r) => r.slots), tets, curves, tetList, pairs, draw, params, drawBytes };
}

/** Set the head's pose for step `n` (its time) and step. */
function stepTo(b: Built, n: number) {
  b.target.set({ position: PIVOT, rotation: headRotation(n * DT) });
  b.world.step();
}

/** Depth of a point inside the proxies (their radii plus `margin`), at the head's rotation q. */
function depth(p: ArrayLike<number>, q: ArrayLike<number>, margin: number): number {
  const head = add(PIVOT, rotate(q, sub(HEAD, PIVOT)));
  const seg = (a: V3, b: V3) => { const ab = sub(b, a); const t = Math.max(0, Math.min(1, dot(sub(p, a), ab) / dot(ab, ab))); return norm(sub(p, add(a, scale(ab, t)))); };
  const na = add(PIVOT, rotate(q, sub(NECK.a, PIVOT))), nb = add(PIVOT, rotate(q, sub(NECK.b, PIVOT)));
  return Math.max(0, R + margin - norm(sub(p, head)), NECK.r + margin - seg(na, nb), SHOULDER.r + margin - seg(SHOULDER.a, SHOULDER.b));
}

/** Read positions (and the head's rotation as the World holds it). */
async function snapshot(b: Built) {
  await b.world.read();
  if (b.world.error) throw b.world.error;
  return { x: b.set.positions.slice(), v: b.set.velocities.slice(), q: b.head.rotation };
}

function displacement(a: Float32Array, b: Float32Array, skipRoots = true) {
  let sum = 0, max = 0, n = 0;
  for (let i = 0; i < a.length / 3; i++) {
    if (skipRoots && i % VERTS === 0) continue;
    const d = Math.hypot(a[3 * i] - b[3 * i], a[3 * i + 1] - b[3 * i + 1], a[3 * i + 2] - b[3 * i + 2]);
    sum += d * d; max = Math.max(max, d); n++;
  }
  return { rms: Math.sqrt(sum / n), max, mean: 0 };
}
function meanDisplacement(a: Float32Array, b: Float32Array) {
  let sum = 0, max = 0, n = 0;
  for (let i = 0; i < a.length / 3; i++) {
    if (i % VERTS === 0) continue;
    const d = Math.hypot(a[3 * i] - b[3 * i], a[3 * i + 1] - b[3 * i + 1], a[3 * i + 2] - b[3 * i + 2]);
    sum += d; max = Math.max(max, d); n++;
  }
  return { mean: sum / n, max };
}

/** M7: the fraction of (pair, vertex) whose separation turned past 90° from its value in `ref`. */
function inversions(b: Built, x: Float32Array, ref: Float32Array) {
  let inv = 0, n = 0;
  for (const [c, o] of b.pairs) for (let k = 1; k < VERTS; k++) {
    const a = 3 * (c * VERTS + k), d = 3 * (o * VERTS + k);
    const now = sub(x.subarray(a, a + 3), x.subarray(d, d + 3)), then = sub(ref.subarray(a, a + 3), ref.subarray(d, d + 3));
    if (dot(now, then) < 0) inv++;
    n++;
  }
  return inv / n;
}
function invertedTets(b: Built, x: Float32Array) {
  let n = 0;
  for (let t = 0; t < b.tetList.length; t += 4) {
    const p = (m: number) => x.subarray(3 * b.tetList[t + m], 3 * b.tetList[t + m] + 3);
    if (dot(sub(p(1), p(0)), cross(sub(p(2), p(0)), sub(p(3), p(0)))) < 0) n++;
  }
  return n;
}

const result: Record<string, unknown> = { arm, size, mode, tune, restStart, margin: marginArg, damping, date: new Date().toISOString().slice(0, 10), adapter: gpu.adapterInfo?.description ?? 'unknown' };

if (mode === 'quality') {
  const b = await build(arm);
  result.params = b.params;
  const authored = (await snapshot(b)).x;
  const depthsSim: number[] = [], depthsDrawn: number[] = [];
  let at3: Float32Array | null = null, drawn3: Float32Array | null = null;
  const m7: Record<string, number> = {};
  for (let n = 1; n <= 10 * HZ; n++) {
    stepTo(b, n);
    if (n % 5 === 0) {
      const { x, q } = await snapshot(b);
      // M6 (roots excluded: pinned on the scalp by construction)
      for (let i = 0; i < x.length / 3; i++) if (i % VERTS) depthsSim.push(depth(x.subarray(3 * i, 3 * i + 3), q, CONTACT));
      if (process.env.DEBUG && n % 60 === 0) {
        const worst = { d: 0, i: -1 };
        for (let i = 0; i < x.length / 3; i++) if (i % VERTS) { const d = depth(x.subarray(3 * i, 3 * i + 3), q, CONTACT); if (d > worst.d) { worst.d = d; worst.i = i; } }
        const p = x.subarray(3 * worst.i, 3 * worst.i + 3);
        console.log(n / HZ, 'worst', round(1000 * worst.d), 'mm at vertex', worst.i % VERTS, 'of curve', Math.floor(worst.i / VERTS), Array.from(p).map((v) => round(v)), 'head q', q.map((v) => round(v)), 'head body', b.head.position.map((v) => round(v)));
      }
      const d = b.draw(x, q);
      for (let s = 0; s < SAMPLES; s++) for (let k = 4; k < VERTS; k += 4) depthsDrawn.push(depth(d.subarray(3 * (s * VERTS + k), 3 * (s * VERTS + k) + 3), q, 0));
      if (n === 3 * HZ) {
        at3 = x;
        drawn3 = d.slice();
        const sag = meanDisplacement(x, authored);
        let drop = 0;
        for (let c = 0; c < b.curves; c++) drop += authored[3 * (c * VERTS + SEGMENTS) + 1] - x[3 * (c * VERTS + SEGMENTS) + 1];
        result.M4_naive = { meanMm: round(1000 * sag.mean), maxMm: round(1000 * sag.max), tipDropMeanMm: round((1000 * drop) / b.curves) };
      }
      if (n === 5 * HZ || n === 10 * HZ) {
        m7[`inversions${n / HZ}s`] = round(inversions(b, x, at3!));
        if (b.tets) m7[`invertedTets${n / HZ}s`] = invertedTets(b, x);
      }
      if (n === 10 * HZ) {
        const sim = displacement(x, at3!);
        let sum = 0, max = 0, cnt = 0;
        for (let s = 0; s < SAMPLES; s++) for (let k = 4; k < VERTS; k += 4) {
          const o = 3 * (s * VERTS + k);
          const dd = Math.hypot(d[o] - drawn3![o], d[o + 1] - drawn3![o + 1], d[o + 2] - drawn3![o + 2]);
          sum += dd * dd; max = Math.max(max, dd); cnt++;
        }
        result.M5 = { simRmsMm: round(1000 * sim.rms), simMaxMm: round(1000 * sim.max), drawnRmsMm: round(1000 * Math.sqrt(sum / cnt)), drawnMaxMm: round(1000 * max), drawnRmsPctL: round((100 * Math.sqrt(sum / cnt)) / L) };
      }
    }
  }
  result.M6 = { simMaxMm: round(1000 * depthsSim.reduce((a, b) => Math.max(a, b), 0)), simP99Mm: round(1000 * percentile(depthsSim, 0.99)), drawnMaxMm: round(1000 * depthsDrawn.reduce((a, b) => Math.max(a, b), 0)), drawnP99Mm: round(1000 * percentile(depthsDrawn, 0.99)) };
  result.M7 = m7;
  const counters = await b.world.solver.readCounters();
  result.counters = { overflowSteps: counters.overflowSteps, heldSteps: counters.heldSteps };
  b.world.destroy();
  // M4's settled start: the 3 s state as the start (rest shapes made there), then 3 s still
  const s = await build(arm, at3!);
  const start = (await snapshot(s)).x;
  for (let n = 1; n <= 3 * HZ; n++) { s.target.set({ position: PIVOT, rotation: [0, 0, 0, 1] }); s.world.step(); }
  const creep = meanDisplacement((await snapshot(s)).x, start);
  result.M4_settled = { creepMeanMm: round(1000 * creep.mean), creepMaxMm: round(1000 * creep.max) };
  s.world.destroy();
}

if (mode === 'stability') {
  const b = await build(arm);
  result.params = b.params;
  const { x: x0 } = await snapshot(b);
  const restLen: number[] = [];
  for (let c = 0; c < b.curves; c++) for (let k = 0; k < SEGMENTS; k++) { const o = 3 * (c * VERTS + k); restLen.push(norm(sub(x0.subarray(o + 3, o + 6), x0.subarray(o, o + 3)))); }
  let finite = true, farthest = 0, stretch = 0, qerr = 0;
  const stretchByK = new Array(SEGMENTS).fill(0);
  const slots = b.rodSlots();
  for (let sec = 1; sec <= 300; sec++) {
    for (let n = (sec - 1) * HZ + 1; n <= sec * HZ; n++) stepTo(b, n);
    const { x, q } = await snapshot(b);
    const head = add(PIVOT, rotate(q, sub(HEAD, PIVOT)));
    finite &&= x.every(Number.isFinite);
    for (let i = 0; i < x.length / 3; i++) farthest = Math.max(farthest, norm(sub(x.subarray(3 * i, 3 * i + 3), head)));
    for (let c = 0, m = 0; c < b.curves; c++) for (let k = 0; k < SEGMENTS; k++, m++) { const o = 3 * (c * VERTS + k); const e = norm(sub(x.subarray(o + 3, o + 6), x.subarray(o, o + 3))) / restLen[m] - 1; stretch = Math.max(stretch, e); stretchByK[k] = Math.max(stretchByK[k], e); }
    const joints = await b.world.solver.readJoints();
    for (const slot of slots) { const o = slot * JOINT_FLOATS + J_ROD_Q; qerr = Math.max(qerr, Math.abs(Math.hypot(joints[o], joints[o + 1], joints[o + 2], joints[o + 3]) - 1)); }
    if (!finite) break;
  }
  const { v } = await snapshot(b);
  let fastest = 0, fastestK = -1;
  for (let i = 0; i < v.length; i += 3) { const sp = Math.hypot(v[i], v[i + 1], v[i + 2]); if (sp > fastest) { fastest = sp; fastestK = (i / 3) % VERTS; } }
  const pass = finite && farthest <= 1 && stretch <= 0.02 && qerr <= 1e-4 && fastest < 0.05;
  result.M3 = { pass, finite, farthestM: round(farthest), stretchPct: round(100 * stretch), qNormErr: round(qerr), fastestEndMs: round(fastest), fastestVertex: fastestK, stretchPctBySegment: stretchByK.map((e) => round(100 * e, 3)) };
  b.world.destroy();
}

if (mode === 'memory') {
  let live = 0;
  const sizes = new WeakMap<GPUBuffer, number>();
  const create = gpu.createBuffer.bind(gpu);
  gpu.createBuffer = (descriptor: GPUBufferDescriptor) => {
    const buffer = create(descriptor);
    sizes.set(buffer, descriptor.size);
    live += descriptor.size;
    const destroy = buffer.destroy.bind(buffer);
    buffer.destroy = () => { if (sizes.has(buffer)) { live -= sizes.get(buffer)!; sizes.delete(buffer); } destroy(); };
    return buffer;
  };
  const b = await build(arm);
  result.params = b.params;
  stepTo(b, 1);
  await gpu.queue.onSubmittedWorkDone();
  result.M2 = { gpuBytes: live, drawBytes: b.drawBytes, totalBytes: live + b.drawBytes };
  b.world.destroy();
}

if (mode === 'timing') {
  // The GPU quiet lock (shared by workers on this machine) and no other node GPU process
  const LOCK = '/private/tmp/claude-501/-Users-stevenbobyn--t3-worktrees-three-avbd-night-ste-3282-quality-20261108/050cef09-a2a2-426a-b726-b65454c61460/scratchpad/gpu-quiet.lock';
  const others = () => execSync('ps -axo pid=,command=').toString().split('\n').filter((l) => /\bnode\b/.test(l) && /(tests-gpu|scripts\/|vitest|playwright)/.test(l) && !l.trim().startsWith(String(process.pid))).length;
  const sleep = (ms: number) => new Promise((r) => setTimeout(r, ms));
  for (;;) {
    while (existsSync(LOCK) || others() > 0) await sleep(5000);
    try {
      writeFileSync(LOCK, `STE-3657 hair-eval ${arm} ${size} timing, pid ${process.pid}, taken ${new Date().toTimeString().slice(0, 8)}; about 5 minutes\n`, { flag: 'wx' });
      break;
    } catch {
      // Someone took it first: wait again
    }
  }
  const release = () => { try { unlinkSync(LOCK); } catch { /* gone */ } };
  process.on('exit', release);
  try {
    result.loadBefore = loadavg().map((l) => round(l, 3));
    // M2: live GPU buffer bytes (createBuffer minus destroy), after the first step
    let live = 0;
    const sizes = new WeakMap<GPUBuffer, number>();
    const create = gpu.createBuffer.bind(gpu);
    gpu.createBuffer = (descriptor: GPUBufferDescriptor) => {
      const buffer = create(descriptor);
      sizes.set(buffer, descriptor.size);
      live += descriptor.size;
      const destroy = buffer.destroy.bind(buffer);
      buffer.destroy = () => { if (sizes.has(buffer)) { live -= sizes.get(buffer)!; sizes.delete(buffer); } destroy(); };
      return buffer;
    };
    const samples: number[] = [];
    const runMedians: number[] = [];
    for (let run = 0; run < 5; run++) {
      const before = live;
      const b = await build(arm);
      result.params = b.params;
      stepTo(b, 1);
      await gpu.queue.onSubmittedWorkDone();
      if (run === 0) result.M2 = { gpuBytes: live - before, drawBytes: b.drawBytes, totalBytes: live - before + b.drawBytes };
      for (let n = 2; n < 360; n++) { stepTo(b, n); if (n % 10 === 0) await gpu.queue.onSubmittedWorkDone(); }
      await gpu.queue.onSubmittedWorkDone();
      const mine: number[] = [];
      for (let n = 360; n < 720; n += 10) {
        const t0 = performance.now();
        for (let s = 0; s < 10; s++) stepTo(b, n + s);
        await gpu.queue.onSubmittedWorkDone();
        mine.push((performance.now() - t0) / 10);
      }
      samples.push(...mine);
      runMedians.push(round(percentile(mine, 0.5)));
      b.world.destroy();
    }
    result.M1 = { medianMs: round(percentile(samples, 0.5)), p95Ms: round(percentile(samples, 0.95)), runMedians, samples: samples.length };
    result.loadAfter = loadavg().map((l) => round(l, 3));
  } finally {
    release();
  }
}

console.log(JSON.stringify(result));
if (jsonPath) writeFileSync(jsonPath, JSON.stringify(result, null, 2) + '\n');
process.exit(0);
