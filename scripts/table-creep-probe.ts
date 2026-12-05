// STE-3767, second slice: why box-legged tables creep in the compound pour (docs/FINDINGS.md 2026-12-05 "Why a chair
// creeps on a heightfield": 155 of the pour's 333 tables move more than 10 mm over steps 1,800-2,400, 89% of them resting
// mainly on the terrain, while one table alone on a planar 6° heightfield holds). Measurement only: no solver change.
// Headless Dawn on the M4 Max only; poses and contact records, no timings.
//
//   node --experimental-transform-types --no-warnings scripts/table-creep-probe.ts [alone] [trace] [situ] [thin] [census] [lock]
//
// Each part's candidates and predictions were written in this header before the part first ran (the commit that adds
// a part precedes its run); results and misses are in docs/FINDINGS.md 2026-12-05 "Why the pour's tables creep".
//
// The pour: the compounds page's 2,000 (default World, dt 1/60, 10 iterations, sleep off), all added before the first
// step, stepped with `await World.read()` every 10 steps (#364: a pour stepped without yielding is frozen by the overflow
// guard, which grows storage only from a readback that lands between steps). Every part prints the guard's held steps.
// Downhill: gravity's part along the terrain's plane under the body's centre (the analytic groundHeight's gradient).
//
// What the code says, read before the candidates (2026-12-05):
//   - A table is five box parts; a box part's contact with the heightfield has key (triangle << 5) | feature with the
//     child in bits 22-25 (compound-keys.ts compoundMeshKey), and no rolling bit. Its points come from polyContacts
//     (wgsl-geometry-poly.ts): the leg's triangles grouped into slots by normal (5°, GEOMETRY_MERGE_COS), each slot's
//     normal one triangle's face normal, its points the clipped extremes and, when 1e-4 m deeper than those, the
//     deepest (POLY_DEEPEST_MARGIN).
//   - emitStaged (wgsl-geometry.ts) keeps a stuck, non-rolling contact's anchors when its key is found in the child's
//     previous manifold (normal within 5°), or with matchNearest (on by default) the previous point nearest in A-local
//     position within 5% of the compound's smallest side; contact reuse (reuseContacts) never applies to a mesh or
//     heightfield pair. So on a planar heightfield a table's legs keep their anchors through their keys alone.
//   - The pour's terrain (examples/compounds-scene.ts groundHeight): hills 30-60 m across and bumps 0.15 m high, 1.7-2.1
//     m across, sampled every 0.5 m; a table's legs stand 0.9 × 0.5 m apart, on different cells.
//
// pick (runs with alone, trace and situ): the pour to step 1,200; at step 600 each table's contacts. Picked: tables
//   moving more than 10 mm over 600-1,200 whose upward support at 600 is the terrain's alone and that touch no other
//   compound with more than 1 N (up to 8, at least 3 m apart); controls: tables so supported moving under 1 mm (up to 4).
//   Their step-600 poses are the starting poses of `alone`.
//
// alone (stated before the run, 2026-12-05): the picked tables and controls alone on the pour's terrain (the same
//   heightfield, nothing else), each at its step-600 pose, at rest; 2,400 steps; move (mm, |d| and its downhill part)
//   per window 600-1,200, 1,200-1,800, 1,800-2,400 against its pour move 600-1,200.
//   Candidates:
//     (T) the terrain: at least half the picked tables creep alone (at least 0.5 mm a window, the last window against
//       the first 0.5-2), within 2× of their pour rate; the controls hold.
//     (N) the neighbours or the load: the picked tables hold alone (under 0.1 mm a window, or decaying).
//   My guess: (T): the picked tables had no neighbour pushing them at step 600.
//
// trace (stated before the run): the picked table moving most alone (or, if none creeps, the one moving most in the
//   pour), alone, steps 601-720 every step; and the reference: one table on #364's planar 6° heightfield (129², 0.5 m
//   cells, turned with the surface, 1 mm above it), the same steps. Per contact with the terrain: leg (child), key,
//   persisted (its key in the child's previous step) or fresh, re-anchored (|C0_t| under 1e-6 m: points taken this
//   step) or held, the manifold's normal and its change from the child's nearest previous normal (atan2(|a×b|, a·b),
//   no acos floor), C0_n, |C0_t|, λ_n, |λ_t| / μ|λ_n|, the stick bit; per leg its manifolds and points per step; the
//   body's move per step.
//   Candidates and what each predicts for the terrain table:
//     (T1) keys change: more than 5% of contact-steps fresh, the fresh ones re-anchored, the body moving further on
//       steps with a fresh contact than without (mean at least 2×).
//     (T2) normals switch on non-planar support: keys persist (fresh under 1%) but a leg's slot normal changes by more
//       than 1e-4 rad between steps (a leg standing across two triangles, the slot's normal one or the other's), and
//       the anchors held.
//     (T3) slipping at the cone: keys persist and anchors held, but some leg at |λ_t| ≥ 0.99 μ|λ_n| with its |C0_t|
//       growing every step (the body sliding against fixed anchors).
//     (T4) a leg's point set changing: its points per step varying (the deepest point in and out at 1e-4 m, or a
//       slot appearing), the new points fresh and re-anchored.
//   For the planar reference (the Lead's question: what keeps box anchors there without reuse): keys persist, every
//   manifold made in its own step, |C0_t| held at a fixed non-zero offset (anchors kept by key), normals unchanged.
//   My guess: (T1), since only a lost anchor lets a stuck box move steadily.
//
// situ (stated before the run): the picked table moving most in the pour, steps 1,201-1,320 of the pour, every step:
//   its manifolds by partner (terrain or a compound's kind), each partner's share of Σ|λ_t| and of Σ|λ_n|, fresh and
//   re-anchored shares, rolling keys, and the partner's own move over the window.
//   Predictions: under (T) the terrain carries over 90% of the table's |λ_t| and its contacts show (T1)-(T4) as alone;
//   under (N) a compound partner carries at least 20% of |λ_t|.
//
// thin (stated before the run): the pour with the chairs and jacks removed (Body.remove before the first step: tables
//   and L-blocks only, the same places) against the full pour, both to step 2,400; per kind the movers (> 1 mm,
//   > 10 mm) over 600-1,200 and 1,800-2,400.
//   Predictions: under (T) the tables move as in the full pour (> 10 mm counts within 2×); under (N1), pushes from
//   round-part neighbours, the table movers fall by more than half; under (N2), load or other neighbours, as (T).
//
// Added 2026-12-05 after alone and trace, which found (T), and a traced table (1166, the largest alone mover over
// 600-1,200) lying on its top and two legs, sliding at the cone with its stick bits clear:
//
// census (stated before the run): the same alone World (picked tables and controls), steps 1,201-1,320 every step,
//   per table: which parts touch the terrain (top 0, legs 1-4) and their |λ_n| shares, its posture (the top's up axis
//   against world up), contact-steps, the share with the stick bit set, at the cone (|λ_t| ≥ 0.99 μ|λ_n|, λ_n ≠ 0),
//   fresh, re-anchored (|C0_t| < 1e-6 m), the |λ_t| share carried by contacts at the cone, and the body's |d| per step
//   (median, max / median). Also pick's tables at step 600 in the pour: movers (> 10 mm over 600-1,200) and still ones
//   (< 1 mm) by posture (upright: legs only on the terrain; else tipped).
//   Candidates:
//     (S) sliding at the cone: the creeping tables carry over half their |λ_t| in contacts at the cone, their stick
//       share under 50%; their motion jerky (max / median over 5).
//     (A) anchored creep through fresh keys: stick share over 90%, fresh over 5%, motion steady (max / median under 3).
//     (P) posture: the creeping tables are tipped (the top or a leg's side on the terrain) and those that hold stand
//       upright; in the pour, movers tipped more often than still tables (by at least 2×).
//   My guess: (S) with (P), from the one trace.
//
// Added 2026-12-05 after census, which found 313 of the pour's 333 tables tipped at step 600 (151 of 153 movers), and
// stick bits mostly clear on contacts that are seldom at the cone. The code: the dual update sets the stick bit only
// inside the cone and only when |C_t| < STICK_THRESH = 1e-5 m (wgsl-solve.ts dualManifold; reference manifold.ts,
// STICK_THRESH in body.ts), and anchors are kept only for stuck contacts. census counted unloaded points (λ_n = 0) too.
//
// lock (stated before the run): (1) the alone World as census, steps 1,201-1,320, load-weighted per table: the share of
//   Σ|λ_n| on contacts with the stick bit set, at the cone, re-anchored, fresh; the share of steps whose body |d| is
//   under 1e-5 m. Then at step 1,320 every table reset to zero velocity (Body.reset with velocities only, its pose
//   kept), and its move over 1,321-1,920 against census's 1,201-1,320 rate. (2) The same tables alone with friction 1.0
//   on the terrain and the tables (μ 1.0 against 0.6), steps 1-2,400, per window as alone.
//   Candidates:
//     (K) a stick lock-out: a table moving more than 1e-5 m a step never gets the stick bit, so its anchors are taken
//       afresh each step (as round parts' are) and nothing pins it: under 50% of the creeping tables' load stuck, under
//       20% at the cone, |d| above 1e-5 m in over 90% of steps; after the reset most creeping tables hold (under 0.5 mm
//       over 600 steps); μ 1.0 changes their creep by under 2×.
//     (S) sliding at the cone: over 50% of the load at the cone; μ 1.0 stops them (under 0.1 mm a window); after the
//       reset they slide again.
//     (R) unsettled support: over 20% of the load on fresh contacts; they move again after the reset and at μ 1.0.
//   My guess: (K).

import { buildCompounds, COUNTS, groundHeight, groundHeights, KINDS, PILE, pileLayout, TERRAIN, worldOptions } from '../examples/compounds-scene.ts';
import { B_POS, B_ROT, BODY_FLOATS, CONTACT_WORDS, K_LAM, K_PEN, K_RA, K_RB, M_GEO, MANIFOLD_WORDS, SDF_ROLLING_BIT, STICK_BIT } from '../src/avbd3d/gpu/layout.ts';
import { type Body, World } from '../src/lib/index.ts';
import { device, skip } from '../tests-gpu/device.ts';

const parts = process.argv.slice(2);
const want = (p: string) => parts.length === 0 || parts.includes(p);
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

type V = number[];
type Q = [number, number, number, number];
const dot = (a: ArrayLike<number>, b: ArrayLike<number>) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const sub = (a: ArrayLike<number>, b: ArrayLike<number>) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const cross = (a: ArrayLike<number>, b: ArrayLike<number>) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const len = (a: ArrayLike<number>) => Math.hypot(a[0], a[1], a[2]);
const angle = (a: ArrayLike<number>, b: ArrayLike<number>) => Math.atan2(len(cross(a, b)), dot(a, b));
const median = (xs: number[]) => { const s = [...xs].sort((a, b) => a - b); return s.length ? s[s.length >> 1] : NaN; };
const mean = (xs: number[]) => (xs.length ? xs.reduce((a, b) => a + b, 0) / xs.length : NaN);
const f = (x: number, d = 2) => (Number.isFinite(x) ? x.toFixed(d) : String(x));
const e = (x: number) => (Number.isFinite(x) ? x.toExponential(1) : String(x));
const mm = (x: number, d = 3) => f(x * 1000, d);
/** Gravity's part along the terrain's plane under (x, z), unit (the analytic surface's gradient). */
function downhillAt(x: number, z: number): V {
  const h = 1e-3, hx = (groundHeight(x + h, z) - groundHeight(x - h, z)) / (2 * h), hz = (groundHeight(x, z + h) - groundHeight(x, z - h)) / (2 * h);
  const n = [-hx, 1, -hz].map((c) => c / Math.hypot(hx, 1, hz));
  const t = [n[1] * n[0], -1 + n[1] * n[1], n[1] * n[2]];
  const l = len(t);
  return l > 1e-9 ? t.map((c) => c / l) : [0, 0, 0];
}
/** The angle between a table's top normal (its parts frame's y) and world up (over 90°: upside down). TOP_Y is that normal in the body's principal frame. */
let TOP_Y: V = [0, 1, 0];
const angleOf = (q: ArrayLike<number>) => Math.acos(Math.max(-1, Math.min(1, rotv(q, TOP_Y)[1])));
function rotv(q: ArrayLike<number>, v: ArrayLike<number>): V {
  const [x, y, z, w] = [q[0], q[1], q[2], q[3]], tx = 2 * (y * v[2] - z * v[1]), ty = 2 * (z * v[0] - x * v[2]), tz = 2 * (x * v[1] - y * v[0]);
  return [v[0] + w * tx + (y * tz - z * ty), v[1] + w * ty + (z * tx - x * tz), v[2] + w * tz + (x * ty - y * tx)];
}
const slopeAt = (x: number, z: number) => { const h = 1e-3; return (Math.atan(Math.hypot((groundHeight(x + h, z) - groundHeight(x - h, z)) / (2 * h), (groundHeight(x, z + h) - groundHeight(x, z - h)) / (2 * h))) * 180) / Math.PI; };

{
  // A table added unturned: its principal frame's turn q0, so the parts' y is q0⁻¹ y in that frame
  const w = await World.create({ device: gpu, maxBodies: 2 });
  const q0 = Array.from(w.addCompound({ parts: [...KINDS.table], ...PILE })!.rotation);
  TOP_Y = rotv([-q0[0], -q0[1], -q0[2], q0[3]], [0, 1, 0]);
  w.destroy();
}

// ---- buffers ----------------------------------------------------------------------------------------------------------

interface Internals { read(b: GPUBuffer, size: number, offset?: number): Promise<ArrayBuffer>; storage: { parity: number; manifoldBuffers: GPUBuffer[]; contactBuffers: GPUBuffer[] }; manifoldCapacity: number; contactCapacity: number }
type Point = { key: number; child: number; rA: V; rB: V; c0: V; lam: V; stick: boolean };
type Manifold = { a: number; b: number; n: V; mu: number; made: number; points: Point[] };
/** The last step's manifolds whose pair passes `keep` (as #364's creep-mechanism-probe). */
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
const held = async (w: World) => { const c = await w.solver.readCounters(); return `overflowing steps ${c.overflowSteps ?? '-'}, held steps ${c.heldSteps ?? '-'}`; };

// ---- the pour ---------------------------------------------------------------------------------------------------------

async function pour(without: string[] = []) {
  const w = await World.create({ device: gpu, ...worldOptions(pileLayout(COUNTS.start)) });
  const built = buildCompounds(w, COUNTS.start, groundHeights());
  built.fill();
  const { pile, kinds } = built;
  const keep = pile.map((_, i) => !without.includes(kinds[i]));
  pile.forEach((b, i) => { if (!keep[i]) b.remove(); });
  return { w, pile, kinds, keep, terrain: built.terrain };
}
/** Steps from..to, reading every 10 steps (yielding: the overflow guard's storage grows from those readbacks). */
async function run(w: World, from: number, to: number, each?: (step: number) => Promise<void>) {
  for (let step = from; step <= to; step++) {
    w.step();
    if (step % 10 === 0) await w.read();
    if (each) await each(step);
  }
}
const positions = (pile: Body[]) => pile.map((b) => Array.from(b.position));

type Pick = { i: number; slot: number; p: V; q: V; pourMove: number; pourDown: number; slope: number };
let picked: Pick[] = [], controls: Pick[] = [];
let pickedPour: { mover: Pick } | null = null;

if (want('alone') || want('trace') || want('situ') || want('census') || want('lock')) {
  const { w, pile, kinds, terrain } = await pour();
  const indexOf = new Map(pile.map((b, i) => [b.index, i]));
  try {
    let at600: V[] = [], rot600: V[] = [], ms: Manifold[] = [];
    await run(w, 1, 1200, async (step) => {
      if (step === 600) {
        ms = await readManifolds(w, (a, b) => indexOf.has(a) || indexOf.has(b));
        at600 = positions(pile);
        rot600 = pile.map((b) => Array.from(b.rotation));
      }
    });
    const at1200 = positions(pile);
    console.log(`pick, the pour to step 1,200 (${await held(w)}):`);
    const up = new Map<number, { terrain: number; total: number; others: number }>();
    const topDown = new Set<number>();
    for (const m of ms) for (const [self, other, sign] of [[m.a, m.b, 1], [m.b, m.a, -1]] as const) {
      const i = indexOf.get(self);
      if (i === undefined || kinds[i] !== 'table') continue;
      const lam = m.points.reduce((a, pt) => a + Math.abs(pt.lam[0]), 0);
      const r = up.get(i) ?? up.set(i, { terrain: 0, total: 0, others: 0 }).get(i)!;
      const weight = Math.max(0, sign * m.n[1]) * lam;
      r.total += weight;
      if (other === terrain.index) { r.terrain += weight; if (m.points.some((pt) => pt.child === 0 && Math.abs(pt.lam[0]) > 0)) topDown.add(i); }
      else r.others = Math.max(r.others, lam);
    }
    const rows = pile.map((_, i) => i).filter((i) => kinds[i] === 'table').map((i) => {
      const d = sub(at1200[i], at600[i]);
      const s = up.get(i);
      const alone = !!s && s.total > 0 && s.terrain >= 0.999 * s.total && s.others <= 1;
      return { i, slot: pile[i].index, p: at600[i], q: rot600[i], pourMove: len(d), pourDown: dot(d, downhillAt(at600[i][0], at600[i][2])), slope: slopeAt(at600[i][0], at600[i][2]), alone };
    });
    const movers = rows.filter((r) => r.pourMove > 0.01), still = rows.filter((r) => r.pourMove < 0.001);
    console.log(`  tables ${rows.length}: moving > 10 mm ${movers.length} (on the terrain alone ${movers.filter((r) => r.alone).length}); under 1 mm ${still.length} (on the terrain alone ${still.filter((r) => r.alone).length})`);
    if (want('census')) {
      const tipped = (list: typeof rows) => list.filter((r) => topDown.has(r.i) || angleOf(r.q) > 0.35).length;
      console.log(`  posture at step 600 (tipped: the top carrying terrain load, or the top more than 20° from level): movers ${tipped(movers)} of ${movers.length} tipped, still ${tipped(still)} of ${still.length}, all tables ${tipped(rows)} of ${rows.length}`);
    }
    const spaced = (list: typeof rows, n: number, taken: Pick[]) => {
      const out: Pick[] = [];
      for (const r of list) {
        if (out.length >= n) break;
        if ([...taken, ...out].every((o) => Math.hypot(o.p[0] - r.p[0], o.p[2] - r.p[2]) >= 3)) out.push(r);
      }
      return out;
    };
    picked = spaced(movers.filter((r) => r.alone).sort((a, b) => b.pourMove - a.pourMove), 8, []);
    controls = spaced(still.filter((r) => r.alone), 4, picked);
    for (const [label, list] of [['picked', picked], ['control', controls]] as const) for (const r of list) {
      console.log(`  ${label} table ${r.i} (slot ${r.slot}) at (${f(r.p[0], 2)}, ${f(r.p[1], 2)}, ${f(r.p[2], 2)}), slope ${f(r.slope, 1)}°: pour move 600-1,200 ${mm(r.pourMove, 2)} mm, downhill ${mm(r.pourDown, 2)} mm`);
    }
    if (picked.length) pickedPour = { mover: picked[0] };
  } finally {
    w.destroy();
  }
}

// ---- alone ------------------------------------------------------------------------------------------------------------

/** A World with the pour's terrain and tables at the given poses (centre of mass and principal frame, as Body.position/rotation), at rest. */
async function terrainWith(list: Pick[], friction?: number) {
  const w = await World.create({ device: gpu, ...worldOptions(pileLayout(COUNTS.start)), maxBodies: list.length + 1 });
  const n = TERRAIN.samples;
  const terrain = w.addHeightfield({ heights: groundHeights(), rows: n, columns: n, size: [TERRAIN.size, TERRAIN.size], friction: friction ?? TERRAIN.friction })!;
  const bodies = list.map((r, k) => {
    const b = w.addCompound({ parts: [...KINDS.table], position: [0, 40 + 3 * k, 0], ...PILE, ...(friction !== undefined ? { friction } : {}) })!;
    b.reset({ position: r.p as [number, number, number], rotation: r.q as Q, velocity: [0, 0, 0], angularVelocity: [0, 0, 0] });
    return b;
  });
  return { w, terrain, bodies };
}
let aloneMover: Pick | null = null;

if (want('alone') && picked.length) {
  const list = [...picked, ...controls];
  const { w, bodies } = await terrainWith(list);
  try {
    const at = new Map<number, V[]>();
    at.set(0, positions(bodies));
    await run(w, 1, 2400, async (step) => { if (step % 600 === 0) at.set(step, positions(bodies)); });
    console.log(`alone, the picked tables and controls alone on the pour's terrain from their step-600 poses (${await held(w)}):`);
    let best = -1;
    list.forEach((r, k) => {
      const down = downhillAt(r.p[0], r.p[2]);
      const win = [0, 600, 1200, 1800].map((w0) => { const d = sub(at.get(w0 + 600)![k], at.get(w0)![k]); return { all: len(d), down: dot(d, down) }; });
      const tail = win.slice(1);
      const creeps = tail.every((x) => x.all >= 0.0005) && tail[2].all / tail[0].all >= 0.5 && tail[2].all / tail[0].all <= 2;
      if (k < picked.length && tail[0].all > best) { best = tail[0].all; aloneMover = r; }
      console.log(`  ${k < picked.length ? 'picked' : 'control'} table ${r.i}: |d| ${win.map((x) => mm(x.all)).join(', ')} mm (0-600, 600-1,200, 1,200-1,800, 1,800-2,400), downhill ${win.map((x) => mm(x.down)).join(', ')} mm; pour 600-1,200 ${mm(r.pourMove, 2)} mm; ${creeps ? 'CREEPS' : 'no creep'}`);
    });
  } finally {
    w.destroy();
  }
}

// ---- census ------------------------------------------------------------------------------------------------------------

if (want('census') && picked.length) {
  const list = [...picked, ...controls];
  const { w, terrain, bodies } = await terrainWith(list);
  type Row = { steps: number; stick: number; cone: number; fresh: number; reanchored: number; t: number; tCone: number; byChild: Map<number, number>; n: number; moves: number[] };
  const stats: Row[] = list.map(() => ({ steps: 0, stick: 0, cone: 0, fresh: 0, reanchored: 0, t: 0, tCone: 0, byChild: new Map(), n: 0, moves: [] }));
  try {
    await run(w, 1, 1200);
    const slots = bodies.map((b) => b.index);
    let prevKeys = new Map<number, Set<number>>();
    let before = positions(bodies);
    for (let step = 1201; step <= 1320; step++) {
      w.step();
      if (step % 10 === 0) await w.read();
      const ms = await readManifolds(w, (a, b) => a === terrain.index || b === terrain.index);
      const now = (await w.solver.readBodies());
      const after = slots.map((sl) => pose(now, sl).p);
      const keys = new Map<number, Set<number>>();
      for (const m of ms) {
        const body = m.a === terrain.index ? m.b : m.a;
        const k = slots.indexOf(body);
        if (k < 0) continue;
        const r = stats[k];
        for (const pt of m.points) {
          const id = body * 64 + pt.child;
          const isFresh = step > 1201 && !(prevKeys.get(id)?.has(pt.key) ?? false);
          (keys.get(id) ?? keys.set(id, new Set()).get(id)!).add(pt.key);
          const lt = Math.hypot(pt.lam[1], pt.lam[2]), ln = Math.abs(pt.lam[0]);
          const atCone = ln > 0 && lt >= 0.99 * m.mu * ln;
          r.steps++; r.stick += pt.stick ? 1 : 0; r.cone += atCone ? 1 : 0; r.fresh += isFresh ? 1 : 0;
          r.reanchored += Math.hypot(pt.c0[1], pt.c0[2]) < 1e-6 ? 1 : 0;
          r.t += lt; r.tCone += atCone ? lt : 0; r.n += ln;
          r.byChild.set(pt.child, (r.byChild.get(pt.child) ?? 0) + ln);
        }
      }
      after.forEach((p, k) => stats[k].moves.push(len(sub(p, before[k]))));
      before = after;
      prevKeys = keys;
    }
    console.log(`census, the alone tables, steps 1,201-1,320 (${await held(w)}):`);
    const rot = bodies.map((b) => Array.from(b.rotation));
    list.forEach((r, k) => {
      const s = stats[k];
      const pc = (x: number) => `${f((100 * x) / Math.max(1, s.steps), 0)}%`;
      const shares = [...s.byChild].sort((a, b) => a[0] - b[0]).map(([c, x]) => `${c ? `leg ${c}` : 'top'} ${f((100 * x) / s.n, 0)}%`).join(', ');
      const tilt = (angleOf(rot[k]) * 180) / Math.PI;
      const med = median(s.moves);
      console.log(`  ${k < picked.length ? 'picked' : 'control'} table ${r.i}: tilt ${f(tilt, 1)}°; touching: ${shares || 'nothing'}; ${s.steps} contact-steps, stick ${pc(s.stick)}, at the cone ${pc(s.cone)}, fresh ${pc(s.fresh)}, re-anchored ${pc(s.reanchored)}; |λ_t| at the cone ${f((100 * s.tCone) / Math.max(1e-12, s.t), 0)}%; |d| per step median ${mm(med, 4)} mm, max/median ${f(Math.max(...s.moves) / med, 1)}, over the window ${mm(s.moves.reduce((a, b) => a + b, 0), 3)} mm`);
    });
  } finally {
    w.destroy();
  }
}

// ---- lock --------------------------------------------------------------------------------------------------------------

if (want('lock') && picked.length) {
  const list = [...picked, ...controls];
  {
    const { w, terrain, bodies } = await terrainWith(list);
    type Row = { n: number; stuck: number; cone: number; reanchored: number; fresh: number; moves: number[] };
    const stats: Row[] = list.map(() => ({ n: 0, stuck: 0, cone: 0, reanchored: 0, fresh: 0, moves: [] }));
    try {
      await run(w, 1, 1200);
      const slots = bodies.map((b) => b.index);
      let prevKeys = new Map<number, Set<number>>();
      let before = positions(bodies);
      for (let step = 1201; step <= 1320; step++) {
        w.step();
        if (step % 10 === 0) await w.read();
        const ms = await readManifolds(w, (a, b) => a === terrain.index || b === terrain.index);
        const now = await w.solver.readBodies();
        const after = slots.map((sl) => pose(now, sl).p);
        const keys = new Map<number, Set<number>>();
        for (const m of ms) {
          const body = m.a === terrain.index ? m.b : m.a;
          const k = slots.indexOf(body);
          if (k < 0) continue;
          const r = stats[k];
          for (const pt of m.points) {
            const id = body * 64 + pt.child;
            const isFresh = step > 1201 && !(prevKeys.get(id)?.has(pt.key) ?? false);
            (keys.get(id) ?? keys.set(id, new Set()).get(id)!).add(pt.key);
            const ln = Math.abs(pt.lam[0]), lt = Math.hypot(pt.lam[1], pt.lam[2]);
            r.n += ln;
            if (pt.stick) r.stuck += ln;
            if (ln > 0 && lt >= 0.99 * m.mu * ln) r.cone += ln;
            if (Math.hypot(pt.c0[1], pt.c0[2]) < 1e-6) r.reanchored += ln;
            if (isFresh) r.fresh += ln;
          }
        }
        after.forEach((p, k) => stats[k].moves.push(len(sub(p, before[k]))));
        before = after;
        prevKeys = keys;
      }
      const at1320 = positions(bodies);
      for (const b of bodies) b.reset({ velocity: [0, 0, 0], angularVelocity: [0, 0, 0] });
      const firsts: number[][] = bodies.map(() => []);
      let prev = at1320;
      await run(w, 1321, 1920, async (step) => {
        if (step > 1330) return;
        const now = await w.solver.readBodies();
        const p = bodies.map((b) => pose(now, b.index).p);
        p.forEach((x, k) => firsts[k].push(len(sub(x, prev[k]))));
        prev = p;
      });
      const at1920 = positions(bodies);
      console.log(`lock (1), the alone tables load-weighted over 1,201-1,320, then reset to rest at 1,320 (${await held(w)}):`);
      list.forEach((r, k) => {
        const s = stats[k], pc = (x: number) => `${f((100 * x) / Math.max(1e-12, s.n), 0)}%`;
        const rate = s.moves.reduce((a, b) => a + b, 0) * 5; // 120 steps × 5 = 600
        console.log(`  ${k < picked.length ? 'picked' : 'control'} table ${r.i}: load stuck ${pc(s.stuck)}, at the cone ${pc(s.cone)}, re-anchored ${pc(s.reanchored)}, fresh ${pc(s.fresh)}; steps with |d| < 1e-5 m ${s.moves.filter((x) => x < 1e-5).length} of ${s.moves.length}; rate ${mm(rate, 3)} mm per 600 steps; after the reset: first steps |d| ${firsts[k].map((x) => mm(x, 4)).join(', ')} mm; 1,321-1,920 ${mm(len(sub(at1920[k], at1320[k])), 3)} mm`);
      });
    } finally {
      w.destroy();
    }
  }
  {
    const { w, bodies } = await terrainWith(list, 1.0);
    try {
      const at = new Map<number, V[]>();
      at.set(0, positions(bodies));
      await run(w, 1, 2400, async (step) => { if (step % 600 === 0) at.set(step, positions(bodies)); });
      console.log(`lock (2), the same tables alone at friction 1.0 (${await held(w)}):`);
      list.forEach((r, k) => {
        const win = [0, 600, 1200, 1800].map((w0) => len(sub(at.get(w0 + 600)![k], at.get(w0)![k])));
        console.log(`  ${k < picked.length ? 'picked' : 'control'} table ${r.i}: |d| ${win.map((x) => mm(x)).join(', ')} mm (0-600, 600-1,200, 1,200-1,800, 1,800-2,400)`);
      });
    } finally {
      w.destroy();
    }
  }
}

// ---- trace ------------------------------------------------------------------------------------------------------------

/** Per-step contacts of `body` with `ground`, steps t0..t1 of `w` (already stepped to t0 - 1). */
async function traceBody(label: string, w: World, body: number, ground: number, down: V, t0: number, t1: number, stepper: (step: number) => Promise<void>) {
  let before = pose(await w.solver.readBodies(), body);
  const groundPose = pose(await w.solver.readBodies(), ground);
  let prevKeys = new Map<number, Set<number>>(), prevNormals = new Map<number, V[]>();
  const rows: { child: number; step: number; fresh: boolean; reanchored: boolean; dn: number; c0t: number; c0n: number; ratio: number; stick: boolean; key: number }[] = [];
  const steps: { step: number; d: number; down: number; fresh: number; points: Map<number, number>; manifolds: Map<number, number> }[] = [];
  const detail: string[] = [];
  for (let step = t0; step <= t1; step++) {
    await stepper(step);
    const after = pose(await w.solver.readBodies(), body);
    const ms = await readManifolds(w, (a, b) => (a === body && b === ground) || (a === ground && b === body));
    const keys = new Map<number, Set<number>>(), normals = new Map<number, V[]>();
    const points = new Map<number, number>(), manifolds = new Map<number, number>();
    let fresh = 0;
    for (const m of ms) {
      const onBody = m.a === body;
      const n = onBody ? m.n : m.n.map((x) => -x);
      const child = m.points[0]?.child ?? -1;
      manifolds.set(child, (manifolds.get(child) ?? 0) + 1);
      (normals.get(child) ?? normals.set(child, []).get(child)!).push(n);
      const prevN = prevNormals.get(child);
      const dn = prevN ? Math.min(...prevN.map((p) => angle(p, n))) : NaN;
      for (const pt of m.points) {
        points.set(pt.child, (points.get(pt.child) ?? 0) + 1);
        const isFresh = step > t0 && !(prevKeys.get(pt.child)?.has(pt.key) ?? false);
        if (isFresh) fresh++;
        (keys.get(pt.child) ?? keys.set(pt.child, new Set()).get(pt.child)!).add(pt.key);
        const c0t = Math.hypot(pt.c0[1], pt.c0[2]);
        const ratio = Math.hypot(pt.lam[1], pt.lam[2]) / (m.mu * Math.abs(pt.lam[0]));
        rows.push({ child: pt.child, step, fresh: isFresh, reanchored: c0t < 1e-6, dn, c0t, c0n: pt.c0[0], ratio, stick: pt.stick, key: pt.key });
        if ((isFresh || step < t0 + 2) && detail.length < 24) detail.push(`    ${step}: leg ${pt.child}, key 0x${pt.key.toString(16)} (triangle ${(pt.key >>> 5) & 0x1ffff}, feature ${pt.key & 31}), ${isFresh ? 'fresh' : step > t0 ? 'persisted' : 'first'}, made ${m.made}, C0 ${pt.c0.map((x) => mm(x, 4)).join(', ')} mm, λ ${pt.lam.map((x) => f(x, 3)).join(', ')}, ${pt.stick ? 'stick' : 'slip'}, normal change ${e(dn)} rad`);
      }
    }
    const d = sub(after.p, before.p);
    steps.push({ step, d: len(d), down: dot(d, down), fresh, points, manifolds });
    prevKeys = keys; prevNormals = normals; before = after;
  }
  void groundPose;
  const counted = rows.filter((r) => r.step > t0);
  const moves = steps.map((s) => s.d);
  console.log(`  ${label}: body |d| per step median ${mm(median(moves), 4)} mm (min ${mm(Math.min(...moves), 4)}, max ${mm(Math.max(...moves), 4)}), downhill over the window ${mm(steps.reduce((a, s) => a + s.down, 0), 4)} mm; steps over 5× the median ${moves.filter((x) => x > 5 * median(moves)).length}`);
  const withF = steps.filter((s) => s.step > t0 && s.fresh > 0).map((s) => s.d), withoutF = steps.filter((s) => s.step > t0 && s.fresh === 0).map((s) => s.d);
  console.log(`    fresh ${counted.filter((r) => r.fresh).length} of ${counted.length} contact-steps (re-anchored among them ${counted.filter((r) => r.fresh && r.reanchored).length}); re-anchored overall ${counted.filter((r) => r.reanchored).length}; per-step |d| with a fresh contact ${mm(mean(withF), 4)} mm (${withF.length} steps), without ${mm(mean(withoutF), 4)} mm (${withoutF.length})`);
  for (const child of [...new Set(rows.map((r) => r.child))].sort((a, b) => a - b)) {
    const r = counted.filter((x) => x.child === child);
    const pts = steps.map((s) => s.points.get(child) ?? 0), mfs = steps.map((s) => s.manifolds.get(child) ?? 0);
    const dns = r.map((x) => x.dn).filter(Number.isFinite);
    const first = r.filter((x) => x.step === t0 + 1).map((x) => x.c0t), last = r.filter((x) => x.step === t1).map((x) => x.c0t);
    console.log(`    leg ${child}: points per step ${Math.min(...pts)}-${Math.max(...pts)}, manifolds ${Math.min(...mfs)}-${Math.max(...mfs)}; keys ${new Set(r.map((x) => x.key)).size}; fresh ${r.filter((x) => x.fresh).length}, re-anchored ${r.filter((x) => x.reanchored).length} of ${r.length}; stick ${r.filter((x) => x.stick).length}; |λ_t|/μ|λ_n| median ${f(median(r.map((x) => x.ratio)), 3)} max ${f(Math.max(...r.map((x) => x.ratio)), 3)} (≥ 0.99: ${r.filter((x) => x.ratio >= 0.99).length})`);
    console.log(`      normal change per step median ${e(median(dns))} max ${e(Math.max(...dns))} rad; C0_n median ${mm(median(r.map((x) => x.c0n)), 4)} mm; |C0_t| median ${mm(median(r.map((x) => x.c0t)), 4)} mm, max ${mm(Math.max(...r.map((x) => x.c0t)), 4)} mm, first step ${first.map((x) => mm(x, 4)).join('/')} → last ${last.map((x) => mm(x, 4)).join('/')} mm`);
  }
  console.log('    contacts of the first two steps, and fresh ones after (at most 24 lines):');
  for (const line of detail) console.log(line);
}

if (want('trace')) {
  const target = aloneMover ?? pickedPour?.mover ?? null;
  if (!target) console.log('trace: no picked table');
  else {
    const { w, terrain, bodies } = await terrainWith([target]);
    try {
      await run(w, 1, 600);
      console.log(`trace, table ${target.i} alone on the pour's terrain from its step-600 pose, steps 601-720 (${await held(w)}):`);
      await traceBody(`table ${target.i}`, w, bodies[0].index, terrain.index, downhillAt(target.p[0], target.p[2]), 601, 720, async (step) => { w.step(); if (step % 10 === 0) await w.read(); });
      console.log(`  (after: ${await held(w)})`);
    } finally {
      w.destroy();
    }
  }
  // The planar reference: #364's 6° heightfield, a table turned with it, 1 mm above it
  const th = (6 * Math.PI) / 180;
  const w = await World.create({ device: gpu, maxBodies: 4, sleep: false, dt: 1 / 60, iterations: 10, gravity: [0, -9.81, 0] });
  try {
    const n = 129, size = 64, heights = new Float32Array(n * n);
    for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) heights[i * n + j] = -((j / (n - 1) - 0.5) * size) * Math.tan(th);
    const ground = w.addHeightfield({ heights, rows: n, columns: n, size: [size, size], friction: 0.6 })!;
    const up = [Math.sin(th), Math.cos(th), 0];
    const table = w.addCompound({ parts: [...KINDS.table], position: up.map((u) => u * 0.001) as [number, number, number], rotation: [0, 0, -Math.sin(th / 2), Math.cos(th / 2)], ...PILE })!;
    await run(w, 1, 600);
    console.log(`trace, the planar reference: a table on #364's 6° heightfield, steps 601-720 (${await held(w)}):`);
    await traceBody('planar table', w, table.index, ground.index, [Math.cos(th), -Math.sin(th), 0], 601, 720, async (step) => { w.step(); if (step % 10 === 0) await w.read(); });
  } finally {
    w.destroy();
  }
}

// ---- situ -------------------------------------------------------------------------------------------------------------

if (want('situ')) {
  const target = pickedPour?.mover;
  if (!target) console.log('situ: no picked table');
  else {
    const { w, pile, kinds, terrain } = await pour();
    const indexOf = new Map(pile.map((b, i) => [b.index, i]));
    const body = target.slot;
    try {
      await run(w, 1, 1200);
      const start = positions(pile);
      console.log(`situ, table ${target.i} in the pour, steps 1,201-1,320 (${await held(w)}):`);
      let prevKeys = new Map<number, Set<number>>();
      const share = new Map<string, { t: number; n: number; points: number; fresh: number; reanchored: number; rolling: number; partners: Set<number> }>();
      for (let step = 1201; step <= 1320; step++) {
        w.step();
        if (step % 10 === 0) await w.read();
        const ms = await readManifolds(w, (a, b) => a === body || b === body);
        const keys = new Map<number, Set<number>>();
        for (const m of ms) {
          const other = m.a === body ? m.b : m.a;
          const oi = indexOf.get(other);
          const label = other === terrain.index ? 'terrain' : oi !== undefined ? kinds[oi] : `slot ${other}`;
          const s = share.get(label) ?? share.set(label, { t: 0, n: 0, points: 0, fresh: 0, reanchored: 0, rolling: 0, partners: new Set() }).get(label)!;
          s.partners.add(other);
          for (const pt of m.points) {
            const id = other * 64 + pt.child;
            const isFresh = step > 1201 && !(prevKeys.get(id)?.has(pt.key) ?? false);
            (keys.get(id) ?? keys.set(id, new Set()).get(id)!).add(pt.key);
            s.t += Math.hypot(pt.lam[1], pt.lam[2]); s.n += Math.abs(pt.lam[0]); s.points++;
            if (isFresh) s.fresh++;
            if (Math.hypot(pt.c0[1], pt.c0[2]) < 1e-6) s.reanchored++;
            if ((pt.key & SDF_ROLLING_BIT) !== 0) s.rolling++;
          }
        }
        prevKeys = keys;
      }
      const end = positions(pile);
      const tSum = [...share.values()].reduce((a, s) => a + s.t, 0), nSum = [...share.values()].reduce((a, s) => a + s.n, 0);
      const ti = indexOf.get(body)!;
      console.log(`  table move over the window ${mm(len(sub(end[ti], start[ti])), 3)} mm`);
      for (const [label, s] of share) {
        const moves = [...s.partners].map((o) => indexOf.get(o)).filter((x) => x !== undefined).map((x) => len(sub(end[x!], start[x!])));
        console.log(`  ${label} (${s.partners.size}): Σ|λ_t| share ${f((100 * s.t) / tSum, 1)}%, Σ|λ_n| share ${f((100 * s.n) / nSum, 1)}%; ${s.points} contact-steps, fresh ${s.fresh}, re-anchored ${s.reanchored}, rolling ${s.rolling}${moves.length ? `; partners moved ${moves.map((x) => mm(x, 2)).join(', ')} mm` : ''}`);
      }
    } finally {
      w.destroy();
    }
  }
}

// ---- thin -------------------------------------------------------------------------------------------------------------

if (want('thin')) {
  for (const without of [[], ['chair', 'jack']]) {
    const { w, pile, kinds, keep } = await pour(without);
    try {
      const at = new Map<number, V[]>();
      await run(w, 1, 2400, async (step) => { if (step % 600 === 0) at.set(step, positions(pile)); });
      console.log(`thin, the pour ${without.length ? `without ${without.join(' and ')}s` : 'whole'} (${await held(w)}):`);
      for (const kind of [...new Set(kinds)]) {
        const own = pile.map((_, i) => i).filter((i) => kinds[i] === kind && keep[i]);
        if (!own.length) continue;
        const win = [600, 1800].map((w0) => own.map((i) => len(sub(at.get(w0 + 600)![i], at.get(w0)![i]))));
        console.log(`  ${kind} ${own.length}: ${win.map((ms, k) => `${k ? '1,800-2,400' : '600-1,200'} > 1 mm ${ms.filter((x) => x > 0.001).length}, > 10 mm ${ms.filter((x) => x > 0.01).length}, median ${mm(median(ms), 2)} mm`).join('; ')}`);
      }
    } finally {
      w.destroy();
    }
  }
}

process.exit(0);
