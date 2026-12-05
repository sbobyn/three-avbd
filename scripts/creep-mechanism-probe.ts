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

import { KINDS } from '../examples/compounds-scene.ts';
import { B_POS, B_ROT, BODY_FLOATS, CONTACT_WORDS, K_LAM, K_PEN, K_RA, K_RB, M_GEO, MANIFOLD_WORDS, STICK_BIT } from '../src/avbd3d/gpu/layout.ts';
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
type Variant = { name: string; surface: Surface; g?: [number, number]; reuse?: boolean };

/** A World holding the surface and the bodies, each turned with the surface (x along the fall line), 1 mm above it. */
async function scene(v: Variant, specs: Spec[]) {
  const th = (DEG * Math.PI) / 180;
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
async function manifolds(world: World, i: number, j: number): Promise<Manifold[]> {
  const s = world.solver as unknown as Internals;
  const c = await world.solver.readCounters();
  const pairs = Math.min(c.manifolds, s.manifoldCapacity), count = Math.min(c.contacts, s.contactCapacity);
  const last = 1 - s.storage.parity;
  const [mw, cw] = await Promise.all([s.read(s.storage.manifoldBuffers[last], Math.max(1, pairs) * MANIFOLD_WORDS * 4), s.read(s.storage.contactBuffers[last], Math.max(1, count) * CONTACT_WORDS * 4)]);
  const mu = new Uint32Array(mw), mf = new Float32Array(mw), cf = new Float32Array(cw), cu = new Uint32Array(cw);
  const out: Manifold[] = [];
  for (let m = 0; m < pairs; m++) {
    const o = m * MANIFOLD_WORDS;
    if (!((mu[o] === i && mu[o + 1] === j) || (mu[o] === j && mu[o + 1] === i))) continue;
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

process.exit(0);
