// STE-3767: why a chair creeps downhill on a tilted heightfield and not on a box plane (docs/FINDINGS.md 2026-12-05 "The
// pour's surface drift": one chair on a flat heightfield tilted 6°, μ 0.6, creeps 4.6 mm per 600 steps; nothing creeps on
// the box plane). Measurement only: no solver change. Headless Dawn on the M4 Max only; poses and contact records, no
// timings.
//
//   node --experimental-transform-types --no-warnings scripts/creep-mechanism-probe.ts [reduce] [trace] [disc] [body=<name>]
//
// Each part's candidates and predictions were written in this header before the part first ran (the commit that adds a
// part precedes its run); results and misses are in docs/FINDINGS.md 2026-12-05 "Why a chair creeps on a heightfield".
//
// The scene, as scripts/pour-drift-probe.ts `small`: World defaults (dt 1/60, 10 iterations, sleep off, reuseContacts
// and matchNearest as the World sets them), gravity −9.81 y; one surface, μ 0.6, tilted θ = 6° so that its fall line
// runs along g (a unit xz direction; default +x): a fixed 40 × 1 × 40 box turned θ ("box plane"), or a 64 m heightfield of
// 129² samples (0.5 m cells) with heights −tan θ · (g · (x, z)) ("heightfield"). Up (sin θ g_x, cos θ, sin θ g_z),
// downhill (cos θ g_x, −sin θ, cos θ g_z). Bodies 4 m apart across the slope, each turned with the surface (its x along
// the fall line), its lowest point 1 mm above it; density 500, μ 0.6 (the pour's). Downhill move per window of 600
// steps (600-1,200, 1,200-1,800, 1,800-2,400). Creep: at least 0.5 mm downhill in each window, the last against the
// first 0.5-2.
//
// What the code says, read before writing the candidates (2026-12-05):
//   - A round part's contact (a sphere or capsule part of a compound, or a sphere or capsule body) never keeps its
//     static-friction anchors: each step its points are taken fresh from the narrowphase (wgsl-geometry.ts emitStaged:
//     `(key & SDF_ROLLING_BIT) == 0u`; wgsl-collision.ts: `!anySphere`). Its friction rows then start each step at
//     C0_t ≈ 0 and hold the body only through the warm-started λ_t (× α γ = 0.989 a step).
//   - A compound child against a body (the box plane) keeps its last manifold whole, points, keys and anchors, while
//     both bodies have moved less than 2 mm and 0.002 since their reference pose (reuseContacts, emitStaged `reuse`;
//     REUSE_LIN_TOL). A compound child against a mesh or heightfield (STAGED_COMPOUND_MESH) never does: `childPair`
//     excludes it.
//   - A compound child's mesh or heightfield contact key holds the triangle id (compound-keys.ts compoundMeshKey); the
//     warm start is matched by key within the child's previous manifold (normal within the merge angle).
//   - A heightfield stores u16 height quanta by default (a 6.7 m range: about 0.1 mm a quantum), so a tilted plane is
//     planar only to the quantum.
//
// reduce (stated before the run, 2026-12-05): which smallest body creeps on the 6° heightfield and not on the 6° box
//   plane. Bodies: a 0.3 m box (control); a capsule (r 0.04, half length 0.15) lying along the fall line (it can roll
//   only across the slope, which gravity does not drive); a sphere (r 0.04; it may roll, which is legitimate: its turn
//   is reported, and a rolling sphere is not creep); compounds: two spheres (r 0.04, 0.3 m apart along the fall line),
//   three spheres (a tripod, which cannot roll), two capsules lying along the fall line 0.3 m apart (a sled), a box
//   with one capsule lying beside it (both on the surface), the chair's four legs alone, and the chair.
//   Predictions: with the code above, every body whose ground contacts are all round parts creeps on the heightfield
//   (the tripod, the sled, the legs, the chair, the lone capsule: 1-10 mm a window) and the box and the box-and-capsule
//   do not (a box keeps its anchors; with one box on the ground the box's anchors hold the body); on the box plane
//   nothing creeps. The sphere rolls on both (turn ≈ path / r). Alternative: only compounds creep (the plain capsule
//   does not), which would point at the compound path rather than at round parts.
//
// trace (stated before the run, 2026-12-05): the chosen body (body=<name>, default the chair) on the heightfield and on
//   the box plane, steps 1,201-1,320 every step: each ground contact's child, key (triangle, feature), whether that key
//   was in the child's manifold the step before (persisted: warm start kept) or not (fresh), its manifold's generating
//   step (an old one: the manifold was reused), the contact point on the surface, the normal's angle from the plane's
//   normal and from its last step's, C0 along the normal and tangentially (|C0_t|, and its part along the fall line from
//   the step-start poses), λ_n, |λ_t| / μ|λ_n|, the stick bit; and the body's downhill move each step.
//   Candidates and what each predicts:
//     (A) contacts re-created (the leading question): on the heightfield more than 5% of the contact-steps are fresh,
//       on the box plane about none; at a fresh contact |λ_t| / μ|λ_n| is lower than at a persisted one; the body moves
//       further downhill on steps with a fresh contact than on steps without (mean at least 2×).
//     (B) normal flicker or another triangle winning on a planar field: leg normals change from step to step by more
//       than 1e-4 rad, or a leg's triangle id alternates while its point stays inside one cell.
//     (C) anchors re-taken every step (the code above): keys persist on both surfaces (fresh under 1%); on the
//       heightfield every manifold is generated in its own step, |C0_t| at most a few times the per-step slip (about
//       0.008 mm at 4.6 mm per 600 steps) and |λ_t| under μ|λ_n|, stick set; the body moves downhill a near-constant
//       amount every step (no step over 5× the median). On the box plane the manifolds' generating step stays fixed
//       (reused), C0_t holds a fixed offset (anchors kept) and the body does not move.
//     (D) a biased fresh pair: the heightfield's two points are offset tangentially when made (C0_t along the fall
//       line of one sign, at least the per-step slip), so each fresh anchor starts already displaced.
//     (E) the u16 quanta: the field's triangles are not coplanar (normals differ by about quantum / cell = 2e-4 rad);
//       shows in (B)'s readout and in disc's precision 'f32'.
//     (F) the margin approach (the Lead's "point moving under the margin approach"): the body still moving along the
//       normal each step (C0_n not at its steady value), the downhill move falling with it. #362 found the normal move
//       under 0.2 mm a window, so I do not expect it.
//   My guess: (C), with the box plane held by reuseContacts.
//
// disc (stated before the run, 2026-12-05): the chosen body (and the chair) per variant, downhill per window: heightfield
//   default; precision 'f32'; solidHeightfields 'columns'; cells halved (257², 0.25 m) and doubled (65², 1 m); the fall
//   line along the cell diagonal (g = (1, 1)/√2, the bodies turned with it); a flat tilted static mesh of two triangles
//   (64 m square) and one of the heightfield's 0.5 m grid; reuseContacts off (World.solver.params) on the heightfield and
//   on the box plane; the box plane default.
//   Predictions: (C) the creep within 30% of the default's on every heightfield and mesh variant (the same staged path,
//     no reuse), unchanged by reuseContacts off on the heightfield (identical to 0.001 mm), and the box plane with
//     reuseContacts off creeping at a heightfield-like rate (within 2×). (A) the creep falling with coarser cells (about
//     half at 1 m), rising with finer, none on the two-triangle mesh, and the box plane still at rest with reuse off.
//     (E) none with 'f32' or on either mesh. (B) without (E): changed by the diagonal. 'columns' changes only how deep
//     the field reaches: no change under any candidate.
//
// Added 2026-12-05 after reduce, trace and disc, which found (C): round parts' contacts are re-anchored every step on
// the heightfield and on the box plane alike, and the box plane holds only because reuseContacts keeps the manifold.
//
// Added 2026-12-05 after pile's runs found its first pass frozen by the overflow guard (no read, no turn of the event
//   loop, so storage never grew): reduce, disc and hold17 step without yielding too, so each scene now also prints the
//   overflow guard's overflowing and held steps after its 2,400 steps (counted over the whole run), and trace before
//   its window and after it. No prediction: a held step would make a still body an artifact.
//
// hold17 (stated before the run): the chair alone on the heightfield tilted 17°, as #362's `small`, which found it hold
//   (0.14, 0.08, 0.03 mm a window). Readout at steps 600, 1,200, 1,800 and 2,400: the downhill move per window, the
//   chair's tilt (its y against the surface's up), and its ground contacts by child (seat 0, back 1, legs 2-5), each
//   child's |λ_n| share, whether its key has the rolling bit, its stick bit and |λ_t| / μ|λ_n|.
//   Predictions: under (C) round parts cannot hold the chair still, so at 17° a box part (seat or back) carries some of
//   the load by step 600 (the chair tipped backwards onto the back's edge), its contact not rolling and stuck, holding
//   the anchors; the legs' share falls below 100%. Alternative: all of the load on the legs (a box part carries none),
//   which (C) cannot explain.
//
// pile (stated before the run): the pour of 2,000 (default World, as #362's `drift`), steps 1-2,400; contacts at step
//   1,800, moves over 1,800-2,400. For each table (box parts only): movers (> 10 mm) and still ones (< 1 mm); the support
//   of a manifold is Σ|λ_n| times the up component of its normal onto the table (0 if negative). Per table: the share of
//   support from manifolds with a rolling key (a capsule or sphere part on the other side), whether its support is the
//   terrain alone, and its main supporter (largest support) and whether that supporter moved more than 10 mm.
//   Predictions: (i) the Lead's guess, which (C) explains: at least 80% of the moving tables take at least 20% of their
//   support through round parts, against at most 30% of the still ones. (ii) carried: the moving tables' main supporter
//   is itself a mover (> 10 mm) for at least 70% of them, through box parts (rolling share under 20%). (iii) neither:
//   the moving tables stand on the terrain alone. (i) and (ii) can both hold. My guess: (i).
//   Added 2026-12-05 after the first run, which found no table moving more than 10 mm where #362's drift found 155 in
//   the same window: the movers by kind (> 1 mm, > 10 mm), and the same pour again reading every 10 steps (`await
//   World.read()`, as #362's drift did) besides the default (no read but at steps 1,800 and 2,400). No prediction.
//   Added after the second run, which found nothing moving in the first pass: the counters at step 1,800 (the
//   overflow guard's held steps: storage grows only from a counters readback landing between steps,
//   overflow-guard.ts). No prediction.
//
// ref (stated before the run): the CPU reference (src/avbd3d/ref) has capsules and compounds but no heightfield or mesh,
//   and no contact reuse (each step's manifold is collided afresh; anchors kept only while stuck and not rolling,
//   manifold.ts `keep = !this.rolling`). So its capsule on a fixed tilted box is the analogue of the GPU's heightfield
//   path (and of its box plane with reuseContacts off). The scene: z up, gravity −10 (the reference's default), dt 1/60,
//   10 iterations, a 40 × 40 × 1 fixed box turned 6° about y; a capsule (r 0.04, half length 0.15, density 500, μ 0.6)
//   lying along the fall line, and a 0.3 m box (density 500) as the control, 1 mm above it; downhill per window as above.
//   Predictions: (C) the reference's capsule creeps, within 2× of the GPU's 0.70-0.75 mm a window (gravity −10 against
//   −9.81 is under 2%), and its box does not (under 0.1 mm a window). Alternative: the reference's capsule holds, which
//   would make the creep a GPU-only effect (the staged path or f32) rather than the anchors.

import { buildCompounds, COUNTS, groundHeights, KINDS, pileLayout, worldOptions } from '../examples/compounds-scene.ts';
import { B_POS, B_ROT, BODY_FLOATS, CONTACT_WORDS, K_LAM, K_PEN, K_RA, K_RB, M_GEO, MANIFOLD_WORDS, SDF_ROLLING_BIT, STICK_BIT } from '../src/avbd3d/gpu/layout.ts';
import { Rigid } from '../src/avbd3d/ref/body.ts';
import { Capsule } from '../src/avbd3d/ref/capsule.ts';
import { Solver } from '../src/avbd3d/ref/solver.ts';
import type { CompoundPart } from '../src/lib/compound.ts';
import { World } from '../src/lib/index.ts';
import { device, skip } from '../tests-gpu/device.ts';

const args = process.argv.slice(2);
const parts = args.filter((a) => !a.includes('='));
const want = (p: string) => parts.length === 0 || parts.includes(p);
const bodyArg = args.find((a) => a.startsWith('body='))?.slice(5) ?? 'chair';
if (!device) {
  console.log(`skipped: ${skip}`);
  process.exit(0);
}
const gpu = device;
{
  const info = gpu.adapterInfo;
  const adapter = [info?.vendor, info?.architecture, info?.description].filter(Boolean).join(' · ') || 'unknown';
  console.log(`adapter: ${adapter}`);
  if (/swiftshader|llvmpipe|softpipe|software|cpu/i.test(adapter)) {
    console.log('STOP: a software adapter');
    process.exit(1);
  }
}

const G = 9.81, MU = 0.6, DEG = 6;
type V = number[];
type Q = [number, number, number, number];
const dot = (a: ArrayLike<number>, b: ArrayLike<number>) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const sub = (a: ArrayLike<number>, b: ArrayLike<number>) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const add = (a: ArrayLike<number>, b: ArrayLike<number>) => [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
const median = (xs: number[]) => { const s = [...xs].sort((a, b) => a - b); return s.length ? s[s.length >> 1] : NaN; };
const len3 = (a: ArrayLike<number>) => Math.hypot(a[0], a[1], a[2]);
const mean = (xs: number[]) => (xs.length ? xs.reduce((a, b) => a + b, 0) / xs.length : NaN);
const f = (x: number, d = 2) => (Number.isFinite(x) ? x.toFixed(d) : String(x));
const e = (x: number) => (Number.isFinite(x) ? x.toExponential(1) : String(x));
function qrot(q: ArrayLike<number>, v: ArrayLike<number>): V {
  const [x, y, z, w] = [q[0], q[1], q[2], q[3]], tx = 2 * (y * v[2] - z * v[1]), ty = 2 * (z * v[0] - x * v[2]), tz = 2 * (x * v[1] - y * v[0]);
  return [v[0] + w * tx + (y * tz - z * ty), v[1] + w * ty + (z * tx - x * tz), v[2] + w * tz + (x * ty - y * tx)];
}
function qmul(a: ArrayLike<number>, b: ArrayLike<number>): Q {
  return [
    a[3] * b[0] + a[0] * b[3] + a[1] * b[2] - a[2] * b[1],
    a[3] * b[1] - a[0] * b[2] + a[1] * b[3] + a[2] * b[0],
    a[3] * b[2] + a[0] * b[1] - a[1] * b[0] + a[2] * b[3],
    a[3] * b[3] - a[0] * b[0] - a[1] * b[1] - a[2] * b[2],
  ];
}
const qangle = (a: ArrayLike<number>, b: ArrayLike<number>) => 2 * Math.acos(Math.min(1, Math.abs(a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3])));
const aboutZ = (a: number): Q => [0, 0, Math.sin(a / 2), Math.cos(a / 2)];

// ---- bodies -------------------------------------------------------------------------------------------------------------

type Added = { index: number; position: ArrayLike<number>; rotation: ArrayLike<number> };
type Spec = { name: string; lowest: number; add: (w: World, position: [number, number, number], rotation: Q) => Added | null };
const alongX = aboutZ(Math.PI / 2); // a capsule's local y turned onto x
const ball = (x: number, z: number): CompoundPart => ({ shape: 'sphere', radius: 0.04, position: [x, 0.04, z] });
const rail = (z: number): CompoundPart => ({ shape: 'capsule', radius: 0.04, halfLength: 0.15, position: [0, 0.04, z], rotation: alongX });
const compound = (name: string, parts: CompoundPart[]): Spec => ({ name, lowest: 0, add: (w, position, rotation) => w.addCompound({ parts, position, rotation, density: 500, friction: MU }) });
const SPECS: Spec[] = [
  { name: 'box', lowest: 0.15, add: (w, position, rotation) => w.addBox({ size: [0.3, 0.3, 0.3], position, rotation, density: 500, friction: MU }) },
  { name: 'capsule', lowest: 0.04, add: (w, position, rotation) => w.addCapsule({ radius: 0.04, halfLength: 0.15, position, rotation: qmul(rotation, alongX), density: 500, friction: MU }) },
  { name: 'sphere', lowest: 0.04, add: (w, position, rotation) => w.addSphere({ radius: 0.04, position, rotation, density: 500, friction: MU }) },
  compound('two spheres', [ball(-0.15, 0), ball(0.15, 0)]),
  compound('tripod', [ball(0.15, 0), ball(-0.1, -0.15), ball(-0.1, 0.15)]),
  compound('sled', [rail(-0.15), rail(0.15)]),
  compound('box and capsule', [{ shape: 'box', size: [0.3, 0.3, 0.3], position: [0, 0.15, 0] }, rail(0.19)]),
  compound('legs', KINDS.chair.filter((p) => p.shape === 'capsule')),
  compound('chair', [...KINDS.chair]),
];
const specOf = (name: string) => {
  const s = SPECS.find((x) => x.name === name);
  if (!s) throw new Error(`no body ${name}: ${SPECS.map((x) => x.name).join(', ')}`);
  return s;
};

// ---- scenes -------------------------------------------------------------------------------------------------------------

type Surface =
  | { kind: 'box plane' }
  | { kind: 'heightfield'; n?: number; precision?: 'u16' | 'f32'; columns?: boolean }
  | { kind: 'mesh'; cells: number };
type Variant = { name: string; surface: Surface; g?: [number, number]; reuse?: boolean; deg?: number };

/** A World holding the surface and the bodies, each turned with the surface (x along the fall line), 1 mm above it. */
async function scene(v: Variant, specs: Spec[]) {
  const th = ((v.deg ?? DEG) * Math.PI) / 180;
  const gl = Math.hypot(...(v.g ?? [1, 0])), g = (v.g ?? [1, 0]).map((x) => x / gl);
  const up = [Math.sin(th) * g[0], Math.cos(th), Math.sin(th) * g[1]], down = [Math.cos(th) * g[0], -Math.sin(th), Math.cos(th) * g[1]];
  const across = [-g[1], 0, g[0]];
  // Turn y onto up (about y × up by θ), after a yaw that turns x onto g
  const axis = [up[2], 0, -up[0]].map((x) => x / Math.hypot(up[2], up[0]));
  const tilt: Q = [axis[0] * Math.sin(th / 2), 0, axis[2] * Math.sin(th / 2), Math.cos(th / 2)];
  const yawA = Math.atan2(-g[1], g[0]);
  const rot = qmul(tilt, [0, Math.sin(yawA / 2), 0, Math.cos(yawA / 2)]);
  const solid = v.surface.kind === 'heightfield' && v.surface.columns;
  const w = await World.create({ device: gpu, maxBodies: 16, sleep: false, dt: 1 / 60, iterations: 10, gravity: [0, -G, 0], ...(solid ? { solidHeightfields: 'columns' as const } : {}) });
  if (v.reuse === false) w.solver.params.reuseContacts = false;
  let surfaceBody: Added | null;
  let origin = [0, 0, 0];
  const height = (x: number, z: number) => -Math.tan(th) * (g[0] * x + g[1] * z);
  if (v.surface.kind === 'box plane') {
    surfaceBody = w.addBox({ size: [40, 1, 40], position: up.map((u) => -0.5 * u) as [number, number, number], rotation: tilt, fixed: true, friction: MU });
  } else if (v.surface.kind === 'heightfield') {
    const n = v.surface.n ?? 129, size = 64, heights = new Float32Array(n * n);
    for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) heights[i * n + j] = height((j / (n - 1) - 0.5) * size, (i / (n - 1) - 0.5) * size);
    surfaceBody = w.addHeightfield({ heights, rows: n, columns: n, size: [size, size], friction: MU, ...(v.surface.precision ? { precision: v.surface.precision } : {}) });
  } else {
    const c = v.surface.cells, size = 64, positions: number[] = [], indices: number[] = [];
    for (let i = 0; i <= c; i++) for (let j = 0; j <= c; j++) { const x = (j / c - 0.5) * size, z = (i / c - 0.5) * size; positions.push(x, height(x, z), z); }
    const at = (i: number, j: number) => i * (c + 1) + j;
    for (let i = 0; i < c; i++) for (let j = 0; j < c; j++) {
      // Counter-clockwise seen from above (normal +y): (x0, z0), (x0, z1), (x1, z0) and (x1, z0), (x0, z1), (x1, z1)
      indices.push(at(i, j), at(i + 1, j), at(i, j + 1), at(i, j + 1), at(i + 1, j), at(i + 1, j + 1));
    }
    surfaceBody = w.addStaticMesh({ positions, indices }, { friction: MU });
  }
  origin = [0, height(0, 0), 0];
  const bodies = specs.map((sp, k) => {
    const shift = across.map((a) => a * (k - (specs.length - 1) / 2) * 4);
    const p = [0, 1, 2].map((i) => origin[i] + shift[i] + up[i] * (sp.lowest + 0.001)) as [number, number, number];
    const b = sp.add(w, p, rot);
    if (!b) throw new Error(`${sp.name}: not added`);
    return b;
  });
  return { w, bodies, surface: surfaceBody!, up, down, across };
}

/** Downhill move per 600-step window (mm), the normal move, and the turn (rad), over 2,400 steps. */
async function windows(v: Variant, specs: Spec[]) {
  const { w, bodies, up, down } = await scene(v, specs);
  try {
    const at = new Map<number, { p: V[]; q: V[] }>();
    for (let step = 1; step <= 2400; step++) {
      w.step();
      if (step % 600 === 0) { await w.read(); at.set(step, { p: bodies.map((b) => Array.from(b.position)), q: bodies.map((b) => Array.from(b.rotation)) }); }
    }
    const c = await w.solver.readCounters();
    console.log(`  (${v.name}: overflowing steps ${c.overflowSteps ?? '-'}, held steps ${c.heldSteps ?? '-'} over 2,400)`);
    return specs.map((sp, k) => {
      const win = [600, 1200, 1800].map((w0) => {
        const d = sub(at.get(w0 + 600)!.p[k], at.get(w0)!.p[k]);
        return { down: dot(d, down) * 1000, normal: dot(d, up) * 1000, turn: qangle(at.get(w0 + 600)!.q[k], at.get(w0)!.q[k]) };
      });
      const creeps = win.every((x) => x.down >= 0.5) && win[2].down / win[0].down >= 0.5 && win[2].down / win[0].down <= 2;
      return { name: sp.name, win, creeps };
    });
  } finally {
    w.destroy();
  }
}
const showWindows = (rows: Awaited<ReturnType<typeof windows>>) => rows.forEach((r) => console.log(
  `  ${r.name}: downhill ${r.win.map((x) => f(x.down, 3)).join(', ')} mm; normal ${r.win.map((x) => f(x.normal, 3)).join(', ')} mm; turn ${r.win.map((x) => e(x.turn)).join(', ')} rad; ${r.creeps ? 'CREEPS' : 'no creep'}`));

// ---- reduce -------------------------------------------------------------------------------------------------------------

if (want('reduce')) {
  for (const surface of [{ kind: 'box plane' }, { kind: 'heightfield' }] as Surface[]) {
    console.log(`reduce, ${surface.kind}, ${DEG}°:`);
    showWindows(await windows({ name: surface.kind, surface }, SPECS));
  }
}

// ---- trace --------------------------------------------------------------------------------------------------------------

interface Internals { read(b: GPUBuffer, size: number, offset?: number): Promise<ArrayBuffer>; storage: { parity: number; manifoldBuffers: GPUBuffer[]; contactBuffers: GPUBuffer[] }; manifoldCapacity: number; contactCapacity: number }
type Point = { key: number; child: number; rA: V; rB: V; c0: V; lam: V; stick: boolean };
type Manifold = { a: number; b: number; n: V; mu: number; made: number; points: Point[] };
/** The last step's manifolds between slots i and j: as spin-probe's contactsOf, with anchors, C0 and the generating step. */
const manifolds = (world: World, i: number, j: number) => readManifolds(world, (a, b) => (a === i && b === j) || (a === j && b === i));
/** The last step's manifolds whose pair passes `keep`. */
async function readManifolds(world: World, keep: (a: number, b: number) => boolean): Promise<Manifold[]> {
  const s = world.solver as unknown as Internals;
  const c = await world.solver.readCounters();
  const pairs = Math.min(c.manifolds, s.manifoldCapacity), count = Math.min(c.contacts, s.contactCapacity);
  const last = 1 - s.storage.parity;
  const [mw, cw] = await Promise.all([s.read(s.storage.manifoldBuffers[last], Math.max(1, pairs) * MANIFOLD_WORDS * 4), s.read(s.storage.contactBuffers[last], Math.max(1, count) * CONTACT_WORDS * 4)]);
  const mu = new Uint32Array(mw), mf = new Float32Array(mw), cf = new Float32Array(cw), cu = new Uint32Array(cw);
  const out: Manifold[] = [];
  for (let m = 0; m < pairs; m++) {
    const o = m * MANIFOLD_WORDS;
    if (!keep(mu[o], mu[o + 1])) continue;
    const points: Point[] = [];
    for (let k = mu[o + 2]; k < mu[o + 2] + (mu[o + 3] & 15) && k < count; k++) {
      const wd = k * CONTACT_WORDS, key = cu[wd + K_RA + 3];
      points.push({
        key: (key & ~STICK_BIT) >>> 0, child: (key >>> 22) & 15, stick: (key & STICK_BIT) !== 0,
        rA: Array.from(cf.subarray(wd + K_RA, wd + K_RA + 3)), rB: Array.from(cf.subarray(wd + K_RB, wd + K_RB + 3)),
        c0: [cf[wd + K_RB + 3], cf[wd + K_PEN + 3], cf[wd + K_LAM + 3]], lam: Array.from(cf.subarray(wd + K_LAM, wd + K_LAM + 3)),
      });
    }
    out.push({ a: mu[o], b: mu[o + 1], n: Array.from(mf.subarray(o + M_GEO, o + M_GEO + 3)), mu: mf[o + M_GEO + 3], made: mu[o + 3] >>> 4, points });
  }
  return out;
}
const pose = (b: Float32Array, i: number) => ({ p: Array.from(b.subarray(i * BODY_FLOATS + B_POS, i * BODY_FLOATS + B_POS + 3)), q: Array.from(b.subarray(i * BODY_FLOATS + B_ROT, i * BODY_FLOATS + B_ROT + 4)) });

async function trace(v: Variant, spec: Spec) {
  const T0 = 1201, T1 = 1320;
  const { w, bodies, surface, up, down } = await scene(v, [spec]);
  const body = bodies[0].index, ground = surface.index;
  try {
    for (let step = 1; step < T0; step++) w.step();
    const held0 = (await w.solver.readCounters()).heldSteps;
    let before = pose(await w.solver.readBodies(), body);
    const groundPose = pose(await w.solver.readBodies(), ground);
    let prevKeys = new Map<number, Set<number>>();
    let prevNormal = new Map<number, V>();
    const mm = (x: number) => f(x * 1000, 4);
    const rows: { fresh: boolean; old: boolean; ratio: number; stick: boolean; c0t: number; c0tDown: number; c0n: number; dn: number; dnStep: number; tri: number; child: number; lamN: number; stepDown: number; step: number }[] = [];
    const steps: { step: number; down: number; normal: number; fresh: number; contacts: number }[] = [];
    const tris = new Map<number, Set<number>>();
    const surfacePoints = new Map<number, V[]>();
    const detail: string[] = [];
    for (let step = T0; step <= T1; step++) {
      w.step();
      const after = pose(await w.solver.readBodies(), body);
      const ms = await manifolds(w, body, ground);
      const d = sub(after.p, before.p);
      const keys = new Map<number, Set<number>>();
      let fresh = 0, contacts = 0;
      for (const m of ms) {
        const onBody = m.a === body;
        const n = onBody ? m.n : m.n.map((x) => -x); // onto the body
        for (const pt of m.points) {
          contacts++;
          const isFresh = !(prevKeys.get(pt.child)?.has(pt.key) ?? false);
          if (isFresh && step > T0) fresh++;
          (keys.get(pt.child) ?? keys.set(pt.child, new Set()).get(pt.child)!).add(pt.key);
          (tris.get(pt.child) ?? tris.set(pt.child, new Set()).get(pt.child)!).add((pt.key >>> 5) & 0x1ffff);
          // The anchors at the step-start poses: their offset is C0 (less the margin on the normal row)
          const rBody = onBody ? pt.rA : pt.rB, rGround = onBody ? pt.rB : pt.rA;
          const xBody = add(before.p, qrot(before.q, rBody)), xGround = add(groundPose.p, qrot(groundPose.q, rGround));
          const off = sub(xBody, xGround);
          const tang = sub(off, n.map((x) => x * dot(off, n)));
          (surfacePoints.get(pt.child) ?? surfacePoints.set(pt.child, []).get(pt.child)!).push(xGround);
          const pn = prevNormal.get(pt.child);
          rows.push({
            fresh: isFresh, old: m.made < step, step, child: pt.child, tri: (pt.key >>> 5) & 0x1ffff,
            ratio: Math.hypot(pt.lam[1], pt.lam[2]) / (m.mu * Math.abs(pt.lam[0])), stick: pt.stick,
            c0t: Math.hypot(pt.c0[1], pt.c0[2]), c0tDown: dot(tang, down), c0n: pt.c0[0], lamN: pt.lam[0],
            dn: Math.acos(Math.min(1, dot(n, up))), dnStep: pn ? Math.acos(Math.min(1, dot(n, pn))) : NaN, stepDown: dot(d, down),
          });
          prevNormal.set(pt.child, n);
          if (step < T0 + 4) detail.push(`    ${step}: child ${pt.child}, key 0x${pt.key.toString(16)}, ${isFresh ? 'fresh' : 'persisted'}, made ${m.made}, C0 ${pt.c0.map((x) => mm(x)).join(', ')} mm, λ ${pt.lam.map((x) => f(x, 3)).join(', ')}, ${pt.stick ? 'stick' : 'slip'}`);
        }
      }
      steps.push({ step, down: dot(d, down), normal: dot(d, up), fresh, contacts });
      prevKeys = keys;
      before = after;
    }
    console.log(`trace, ${v.name}, ${spec.name}, steps ${T0}-${T1}:`);
    console.log(`  held steps ${held0 ?? '-'} before the window, ${(await w.solver.readCounters()).heldSteps ?? '-'} after it`);
    const downs = steps.map((s) => s.down);
    console.log(`  body: downhill ${mm(downs.reduce((a, b) => a + b, 0))} mm over ${steps.length} steps; per step median ${mm(median(downs))} mm, min ${mm(Math.min(...downs))}, max ${mm(Math.max(...downs))}; steps over 5× the median ${downs.filter((x) => Math.abs(x) > 5 * Math.abs(median(downs))).length}; normal per step median ${mm(median(steps.map((s) => s.normal)))} mm`);
    const counted = rows.filter((r) => r.step > T0);
    console.log(`  contacts per step ${median(steps.map((s) => s.contacts))} (min ${Math.min(...steps.map((s) => s.contacts))}, max ${Math.max(...steps.map((s) => s.contacts))}); fresh ${counted.filter((r) => r.fresh).length} of ${counted.length} contact-steps; manifolds made in an earlier step (reused) ${rows.filter((r) => r.old).length} of ${rows.length}`);
    const withFresh = steps.filter((s) => s.step > T0 && s.fresh > 0).map((s) => s.down), without = steps.filter((s) => s.step > T0 && s.fresh === 0).map((s) => s.down);
    console.log(`  downhill per step with a fresh contact ${mm(mean(withFresh))} mm (${withFresh.length} steps), without ${mm(mean(without))} mm (${without.length} steps)`);
    for (const child of [...new Set(rows.map((r) => r.child))].sort((a, b) => a - b)) {
      const r = rows.filter((x) => x.child === child), pts = surfacePoints.get(child)!;
      const slide = sub(pts[pts.length - 1], pts[0]);
      console.log(`  child ${child}: ${r.length} contact-steps, triangles ${[...tris.get(child)!].join(', ')}; fresh ${r.filter((x) => x.fresh && x.step > T0).length}; stick ${r.filter((x) => x.stick).length}; |λ_t|/μ|λ_n| median ${f(median(r.map((x) => x.ratio)), 4)} max ${f(Math.max(...r.map((x) => x.ratio)), 4)}; λ_n median ${f(median(r.map((x) => x.lamN)), 2)}`);
      console.log(`    C0_n median ${mm(median(r.map((x) => x.c0n)))} mm; |C0_t| median ${mm(median(r.map((x) => x.c0t)))} mm max ${mm(Math.max(...r.map((x) => x.c0t)))} mm; C0_t along the fall line (step-start anchors) median ${mm(median(r.map((x) => x.c0tDown)))} mm`);
      console.log(`    normal from the plane's: median ${e(median(r.map((x) => x.dn)))} max ${e(Math.max(...r.map((x) => x.dn)))} rad; from its last step's: median ${e(median(r.filter((x) => Number.isFinite(x.dnStep)).map((x) => x.dnStep)))} max ${e(Math.max(...r.filter((x) => Number.isFinite(x.dnStep)).map((x) => x.dnStep)))} rad; surface point moved ${mm(dot(slide, down))} mm downhill over the window`);
    }
    console.log('  first 4 steps, each contact: child, key, fresh or persisted, generating step, C0 (n, t1, t2), λ (n, t1, t2), stick bit');
    for (const line of detail) console.log(line);
  } finally {
    w.destroy();
  }
}

if (want('trace')) {
  const spec = specOf(bodyArg);
  for (const surface of [{ kind: 'heightfield' }, { kind: 'box plane' }] as Surface[]) await trace({ name: surface.kind, surface }, spec);
}

// ---- disc ---------------------------------------------------------------------------------------------------------------

if (want('disc')) {
  const specs = bodyArg === 'chair' ? [specOf('chair')] : [specOf(bodyArg), specOf('chair')];
  const variants: Variant[] = [
    { name: 'heightfield', surface: { kind: 'heightfield' } },
    { name: "heightfield, precision 'f32'", surface: { kind: 'heightfield', precision: 'f32' } },
    { name: "heightfield, solidHeightfields 'columns'", surface: { kind: 'heightfield', columns: true } },
    { name: 'heightfield, cells halved (257², 0.25 m)', surface: { kind: 'heightfield', n: 257 } },
    { name: 'heightfield, cells doubled (65², 1 m)', surface: { kind: 'heightfield', n: 65 } },
    { name: 'heightfield, fall line along the cell diagonal', surface: { kind: 'heightfield' }, g: [1, 1] },
    { name: 'mesh, two triangles', surface: { kind: 'mesh', cells: 1 } },
    { name: 'mesh, 0.5 m grid', surface: { kind: 'mesh', cells: 128 } },
    { name: 'heightfield, reuseContacts off', surface: { kind: 'heightfield' }, reuse: false },
    { name: 'box plane', surface: { kind: 'box plane' } },
    { name: 'box plane, reuseContacts off', surface: { kind: 'box plane' }, reuse: false },
  ];
  for (const v of variants) {
    console.log(`disc, ${v.name}, ${DEG}°:`);
    showWindows(await windows(v, specs));
  }
}

// ---- hold17 -------------------------------------------------------------------------------------------------------------

if (want('hold17')) {
  const v: Variant = { name: 'heightfield', surface: { kind: 'heightfield' }, deg: 17 };
  const { w, bodies, surface, up, down } = await scene(v, [specOf('chair')]);
  const body = bodies[0].index;
  const names = ['seat', 'back', 'leg', 'leg', 'leg', 'leg'];
  try {
    console.log('hold17, heightfield, 17°, chair:');
    let last: V | null = null;
    for (let step = 1; step <= 2400; step++) {
      w.step();
      if (step % 600) continue;
      const p = pose(await w.solver.readBodies(), body);
      const tilt = Math.acos(Math.min(1, dot(qrot(p.q, [0, 1, 0]), up)));
      const ms = await manifolds(w, body, surface.index);
      const byChild = new Map<number, { lam: number; rolling: boolean; stick: number; n: number; ratio: number[] }>();
      let total = 0;
      for (const m of ms) for (const pt of m.points) {
        const r = byChild.get(pt.child) ?? byChild.set(pt.child, { lam: 0, rolling: false, stick: 0, n: 0, ratio: [] }).get(pt.child)!;
        r.lam += Math.abs(pt.lam[0]); r.n++; r.stick += pt.stick ? 1 : 0; r.rolling ||= (pt.key & SDF_ROLLING_BIT) !== 0;
        r.ratio.push(Math.hypot(pt.lam[1], pt.lam[2]) / (m.mu * Math.abs(pt.lam[0])));
        total += Math.abs(pt.lam[0]);
      }
      const moved = last ? `${f(dot(sub(p.p, last), down) * 1000, 3)} mm downhill since step ${step - 600}` : 'first read';
      console.log(`  step ${step}: ${moved}; tilt ${f((tilt * 180) / Math.PI, 2)}°; Σ|λ_n| ${f(total, 1)}; held steps so far ${(await w.solver.readCounters()).heldSteps ?? '-'}`);
      for (const [child, r] of [...byChild].sort((a, b) => a[0] - b[0])) {
        console.log(`    child ${child} (${names[child] ?? '?'}): ${r.n} points, |λ_n| share ${f((100 * r.lam) / total, 1)}%, ${r.rolling ? 'rolling' : 'not rolling'}, stick ${r.stick}/${r.n}, |λ_t|/μ|λ_n| ${r.ratio.map((x) => f(x, 3)).join(', ')}`);
      }
      last = p.p;
    }
  } finally {
    w.destroy();
  }
}

// ---- pile ---------------------------------------------------------------------------------------------------------------

for (const every of want('pile') ? [0, 10] : []) {
  const T = 1800, END = 2400;
  const w = await World.create({ device: gpu, ...worldOptions(pileLayout(COUNTS.start)) });
  const built = buildCompounds(w, COUNTS.start, groundHeights());
  built.fill();
  const { pile, kinds } = built;
  const indexOf = new Map(pile.map((b, i) => [b.index, i]));
  try {
    let ms: Manifold[] = [];
    let at: Float32Array | null = null;
    let counters = '';
    for (let step = 1; step <= END; step++) {
      w.step();
      if (every && step % every === 0 && step !== T) await w.read();
      if (step === T) {
        ms = await readManifolds(w, (a, b) => indexOf.has(a) || indexOf.has(b));
        const c = await w.solver.readCounters(), sv = w.solver as unknown as Internals;
        counters = `manifolds ${c.manifolds} of ${sv.manifoldCapacity}, contacts ${c.contacts} of ${sv.contactCapacity}, overflow ${c.overflow}, overflowing steps ${c.overflowSteps ?? '-'}, held steps ${c.heldSteps ?? '-'}`;
        await w.read();
        at = new Float32Array(pile.flatMap((b) => Array.from(b.position)));
      }
    }
    await w.read();
    const move = pile.map((b, i) => len3(sub(Array.from(b.position), at!.subarray(3 * i, 3 * i + 3))) * 1000);
    type Support = { total: number; rolling: number; terrain: number; by: Map<number, number> };
    const support = new Map<number, Support>();
    for (const m of ms) for (const [self, other, sign] of [[m.a, m.b, 1], [m.b, m.a, -1]] as const) {
      const i = indexOf.get(self);
      if (i === undefined || kinds[i] !== 'table') continue;
      // The manifold's normal points from b onto a
      const weight = Math.max(0, sign * m.n[1]) * m.points.reduce((a, pt) => a + Math.abs(pt.lam[0]), 0);
      if (weight <= 0) continue;
      const s = support.get(i) ?? support.set(i, { total: 0, rolling: 0, terrain: 0, by: new Map() }).get(i)!;
      s.total += weight;
      if (m.points.some((pt) => (pt.key & SDF_ROLLING_BIT) !== 0)) s.rolling += weight;
      if (!indexOf.has(other)) s.terrain += weight;
      s.by.set(other, (s.by.get(other) ?? 0) + weight);
    }
    console.log(`pile, the pour of ${pile.length}, ${every ? `read every ${every} steps` : 'read at steps 1,800 and 2,400 only'}, contacts at step ${T}, moves ${T}-${END}:`);
    console.log(`  counters at step ${T}: ${counters}`);
    for (const kind of [...new Set(kinds)]) {
      const own = pile.map((_, i) => i).filter((i) => kinds[i] === kind);
      console.log(`  ${kind}: ${own.length}; > 1 mm ${own.filter((i) => move[i] > 1).length}, > 10 mm ${own.filter((i) => move[i] > 10).length}, median ${f(median(own.map((i) => move[i])), 3)} mm`);
    }
    for (const [label, pick] of [['moving tables (> 10 mm)', (x: number) => x > 10], ['still tables (< 1 mm)', (x: number) => x < 1]] as const) {
      const tables = pile.map((_, i) => i).filter((i) => kinds[i] === 'table' && pick(move[i]));
      const rows = tables.map((i) => {
        const s = support.get(i);
        if (!s) return { none: true, rollingShare: 0, terrainOnly: false, mainMoves: false, mainTerrain: false };
        const main = [...s.by].sort((a, b) => b[1] - a[1])[0][0];
        const mi = indexOf.get(main);
        return { none: false, rollingShare: s.rolling / s.total, terrainOnly: s.terrain >= 0.999 * s.total, mainMoves: mi !== undefined && move[mi] > 10, mainTerrain: mi === undefined };
      });
      const n = rows.length, pc = (k: number) => `${k} (${n ? ((100 * k) / n).toFixed(0) : '-'}%)`;
      console.log(`  ${label}: ${n}; no upward support ${pc(rows.filter((r) => r.none).length)}; rolling share ≥ 20% ${pc(rows.filter((r) => r.rollingShare >= 0.2).length)}, median rolling share ${f(median(rows.map((r) => r.rollingShare)), 3)}; terrain alone ${pc(rows.filter((r) => r.terrainOnly).length)}; main supporter the terrain ${pc(rows.filter((r) => r.mainTerrain).length)}, a mover (> 10 mm) ${pc(rows.filter((r) => r.mainMoves).length)}`);
      console.log(`    carried by a mover with a rolling share under 20%: ${pc(rows.filter((r) => r.mainMoves && r.rollingShare < 0.2).length)}`);
    }
  } finally {
    w.destroy();
  }
}

// ---- ref ----------------------------------------------------------------------------------------------------------------

if (want('ref')) {
  const th = (DEG * Math.PI) / 180;
  const s = new Solver();
  s.dt = 1 / 60;
  s.iterations = 10;
  // z up; the box turned θ about y: up (sin θ, 0, cos θ), downhill (cos θ, 0, −sin θ)
  const tilt: Q = [0, Math.sin(th / 2), 0, Math.cos(th / 2)];
  const up = [Math.sin(th), 0, Math.cos(th)], down = [Math.cos(th), 0, -Math.sin(th)];
  const ground = new Rigid(s, [40, 40, 1], 0, MU, up.map((u) => -0.5 * u));
  ground.positionAng.set(tilt);
  // The capsule's y turned onto x (about z by −90°), then tilted: its axis along the fall line; 4 m apart across (y)
  const capsule = new Capsule(s, 0.04, 0.15, 500, MU, [0, 1, 2].map((i) => up[i] * 0.041 - (i === 1 ? 2 : 0)), qmul(tilt, aboutZ(-Math.PI / 2)));
  const box = new Rigid(s, [0.3, 0.3, 0.3], 500, MU, [0, 1, 2].map((i) => up[i] * 0.151 + (i === 1 ? 2 : 0)));
  box.positionAng.set(tilt);
  const bodies: [string, Rigid][] = [['capsule', capsule], ['box', box]];
  const at = new Map<number, V[]>();
  for (let step = 1; step <= 2400; step++) {
    s.step();
    if (step % 600 === 0) at.set(step, bodies.map(([, b]) => Array.from(b.positionLin)));
  }
  console.log(`ref, the CPU reference, a fixed box turned ${DEG}° about y (z up, gravity ${s.gravity}):`);
  bodies.forEach(([name], k) => {
    const win = [600, 1200, 1800].map((w0) => { const d = sub(at.get(w0 + 600)![k], at.get(w0)![k]); return { down: dot(d, down) * 1000, normal: dot(d, up) * 1000 }; });
    console.log(`  ${name}: downhill ${win.map((x) => f(x.down, 3)).join(', ')} mm; normal ${win.map((x) => f(x.normal, 3)).join(', ')} mm`);
  });
}

process.exit(0);
