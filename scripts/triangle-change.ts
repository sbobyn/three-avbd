// STE-3769: a flat face resting on a heightfield loses its friction state when its support point moves to the next
// triangle (found tracing table 1166 for STE-3767, #372). Measurement only: no solver change; default World (no
// stickByForce). Headless Dawn on the M4 Max only; poses and contact records, no timings.
//
//   node --experimental-transform-types --no-warnings scripts/triangle-change.ts [match] [census] [rock margin|beta|plane] [slab]
//
// Each part's readouts and predictions were written in this header before the part first ran (the commit that adds a
// part precedes its run); results and misses are in docs/FINDINGS.md 2026-12-05 "Friction state lost at a heightfield
// triangle change".
//
// The pour: the compounds page's 2,000 (default World, dt 1/60, 10 iterations, sleep off), all added before the first
// step, stepped with `await World.read()` every 10 steps (#364; the reads yield, so the overflow guard can grow storage).
//
// What the code says, read before the predictions (2026-12-05):
//   - emitStaged (src/avbd3d/gpu/wgsl-geometry.ts) warm-starts a compound child's heightfield contact from the child's
//     previous manifold with this pair whose first point has the same child and whose normal is nearest the new one,
//     if within 5° (previousChildManifold, GEOMETRY_MERGE_COS). In it: the exact key (child bits 22-25, triangle
//     5-21, feature 0-4); else a lone point follows a lone point (previous and new manifold one point each); else
//     with matchNearest (on by default) the nearest previous point by |rA_prev − rA| within NEAREST_FRACTION (0.05)
//     × the compound's smallest side (Body.size, its symmetric box). A match carries penalty, λ and the stick bit
//     (and with the bit the anchors). rA is the pair's body A's (the higher index; the heightfield is index 0).
//   - Box parts on a triangle (wgsl-geometry-poly.ts) take their key feature from three places: the triangle's face as
//     reference (polyTriFace): a shape vertex POLY_TRI_FACE + v mod 15 (1-15), a clipped point of the shape's
//     incident face POLY_SHAPE_FACE + (incident face, clip index) mod 14 (16-29); the shape's face as reference
//     (polyShapeFace): a clipped triangle point POLY_SHAPE_FACE + clip index (16-29); an edge pair POLY_EDGE (30).
//     So 16-29 alone does not say which face is the reference: the manifold's normal does (the triangle's normal for
//     polyTriFace, the box face's for polyShapeFace). STE-3767's #372 entry read 28/29 as polyShapeFace's; that was
//     from the feature value alone.
//   - The pour's heightfield (257 × 257 samples, 0.5 m cells): triangle id 2 (i × 256 + j) + half, half 0 the corners
//     (i, j), (i, j+1), (i+1, j+1), half 1 (i, j), (i+1, j+1), (i+1, j); row i along z, column j along x, from −64 m.
//     1166's two triangles 46836 and 47350 are half 0 of cells (91, 122) and (92, 123): diagonal neighbours sharing
//     the sample (92, 123).
//
// pick (runs with match): #366's pick (scripts/table-creep-probe.ts `pick`, the same code): the pour to step 1,200;
//   the 8 tables moving most over 600-1,200 supported by the terrain alone (at least 3 m apart) and 4 still controls.
//
// match (item 1): #366's alone World: those 12 tables alone on the pour's terrain at their step-600 poses, at rest,
//   steps 1-2,400, World.read() every 10 steps, the body buffer and every manifold read after every step (reads only).
//   Check: each table's |d| per 600-step window reproduces #366's alone table (1166: 60.7, 59.9, 48.5, 28.7 mm) to
//   0.1 mm, or the difference is reported.
//   For table 1166, every step: its loaded terrain points (|λ_n| > 0); per loaded point carrying more than 10% of its
//   |λ_n| total, when its key is fresh (absent from the same child's keys the step before), the code's match
//   recomputed from the buffers: the previous manifolds of the pair with that child, the angle from the new
//   manifold's normal to each and the one chosen (largest cosine, at least cos 5°); whether the key is in it; the lone
//   rule; the distance |rA_prev − rA| to each of its points and the nearest against the threshold; the verdict (no
//   manifold within 5°; key absent and nearest beyond the threshold; matched). Beside it, what the buffers show: the
//   point's tangential penalty (max of pen.y, pen.z) against the previous step's same-child point nearest in world
//   space ("restarted": fallen more than 5×). Per such point also: the angle from its manifold's normal to its
//   triangle's normal and to the top face's normal (which face is the reference), its world position and the
//   distance to the nearest grid sample. Summaries per 600-step window, and every event of steps 1,150-1,185 listed.
//   Also per step its loaded-point count, for item 3: the landings (a step with at least 6 loaded points after one
//   with at most 4) per window and the median interval between them, and the counts over steps 1,150-1,185. The same
//   verdict counts for the other seven picked tables, summarised.
//   Predictions (stated before the run, 2026-12-05):
//     - The check holds (the read cadence of #366, which did not change its figures).
//     - 1166 rocks with the default too: at least 20 landings per 600-step window over 600-1,800, median interval
//       8-14 steps (#372's listing, with stickByForce, had 10-11).
//     - At its fresh-key loaded points with the penalty restarted, the previous manifold is found (the normal changes
//       about 1.1° at the switch, #366's 2e-2 rad, under 5°), the key is absent, and the nearest previous point is
//       beyond the threshold: the distance test fails, in at least 90% of them.
//     - The recomputed match agrees with the buffers in at least 95% of fresh loaded points: "no match" where the
//       penalty restarted, "matched" where it carried.
//     - The manifold's normal at those points is its triangle's normal (within 1e-3 rad), not the top face's: the
//       triangle's face is the reference (polyTriFace), 28/29 clipped points of the table's incident face.
//
// census (item 2): the pour, steps 601-1,200 read every step (the body buffer and every manifold; World.read() every
//   10 steps as above). Check: the movers over 600-1,200 reproduce #362 (1,823 over 1 mm, 584 over 10 mm), or the
//   difference is reported. Per step, each body's normal load: Σ|λ_n| over its points (both sides of a pair). A
//   loaded contact-step: a point carrying more than 10% of either dynamic body's load, its pair and child (bits 22-25
//   for terrain, 18-25 for two compounds) in contact the step before. Its counterpart: that pair and child's point the
//   step before nearest in world space (the point on body A). An event: its tangential penalty under a fifth of the
//   counterpart's. Classes: the partner (terrain, another compound); for terrain the reference face by the normal
//   (within 1e-3 rad of its triangle's: the terrain's; else the body's) and the feature (1-15 a shape vertex, 16-29 a
//   clipped point, 30 an edge pair, rolling: SDF_ROLLING_BIT); for two compounds the box feature's kind (face of A,
//   face of B, edge, sphere or capsule). Per class: loaded contact-steps, events, events with a fresh key, the
//   counterpart's median distance. Per body, its events (a point counts for each body it loads over 10%); the share
//   of the movers over 10 mm (600-1,200) with at least one event per 100 steps (6 or more), and the same for bodies
//   under 1 mm.
//   Predictions (stated before the run, 2026-12-05):
//     - The check holds.
//     - Events are terrain contacts: at least 80% of all events. Two compounds' keys are box features with no
//       triangle in them, so under 10%.
//     - On the terrain, the terrain's face as reference (polyTriFace) holds most events, at least 60%: the triangle's
//       face is preferred (the face-bias rule), and its clipped points move with the triangle.
//     - Clipped points (16-29) have an event rate per loaded contact-step at least 5× the shape vertices' (1-15): a
//       vertex's rA stays the same body point, so the nearest-point match finds it across a triangle change.
//     - Fresh keys in at least 90% of events.
//     - Of the movers over 10 mm, 20-60% have at least one event per 100 steps; of the bodies under 1 mm, under 10%.
//
// Added 2026-12-05 after the first run of match and census, before their one rerun (readouts only; the first run's
// other figures stand):
//   - census's reference label was wrong: it called a terrain point's reference "the terrain's face" only when its
//     manifold's normal was within 1e-3 rad of the point's own triangle's normal, but a slot's normal is its first
//     triangle's, and the slot holds other triangles within 5°, so triangle-referenced points were labelled "the body's
//     face" (969,934 shape-vertex contact-steps, a feature only polyTriFace and polyTriVertices make). Now: the body's
//     face when the normal is within 1e-3 rad of one of the compound's box axes (KINDS' box parts are unturned in the
//     parts frame, so their face normals are its axes), else the terrain's; and the count of shape-vertex points so
//     labelled is printed (expected 0).
//   - match's "agrees" counted (matched and carried) plus (unmatched and restarted), but a point with no match whose
//     nearest world predecessor was also soft does not show as restarted, so that count mixes the two. Now the 2 × 2
//     tally (recomputed match: matched or not) × (penalty: restarted or not), and for 1166's restarted points the
//     largest share of the table's load the point (its key) reaches while it persists.
//
// Added 2026-12-05 after match's rerun, stated before rock and slab first ran:
//   What match showed (default): 1166 rocks on an exact 10-step cycle of loaded points (4 3 3 3 8 6 6 6 4 5), landing
//   on 8 every 10-11 steps; at each landing two clipped points of the top on triangles 47350 and 46836 (polyTriFace,
//   the terrain's face the reference) appear with fresh keys and restarted penalties, 186-316 mm from any previous
//   point against the 30 mm threshold.
// rock (item 3): why 1166 rocks. #366's alone World again (the same 12 tables, steps 1-1,800), one change per run, in
//   this order (each is one setting or one terrain edit, so the cost is the same; the order is the lead's list), and
//   stop after the first that explains it:
//     margin (#357's margin approach): World contact margin 0.005 m instead of 0.01 (solver.params.contactMargin);
//     beta (the heaviest point's friction restart letting it slip): solver.params.betaLin 1e5 instead of 1e4, so a
//       restarted friction row stiffens 10× faster within its first step (normal rows too);
//     plane (a flat slab across a crease): the heightfield samples within 1.5 m (across) of 1166's step-600 centre
//       replaced by their least-squares plane, so no crease under it.
//   Per run for 1166: landings (a step with at least 6 loaded points after one with at most 4) per 600-step window and
//   the median interval; |d| per window; fresh loaded points (over 10% of its load) with the penalty restarted (under
//   a fifth of the nearest previous same-child point's) per window. Base (match): landings 52, 57, 60 over 0-1,800,
//   interval 10-11; |d| 60.7, 59.9, 48.5 mm.
//   It explains the rocking if 1166's landings fall under 5 in each window over 600-1,800, or (margin only) the
//   median interval changes by at least 2×.
//   Predictions: margin does not explain it (landings at least 40 a window, interval 9-13: a margin approach is a
//   1%-a-step settle, about 100 steps, not 10); beta does not stop the rocking (at least 40 a window) but the restarted
//   rows stiffen (|d| per window at most half the base's); plane explains it (under 5 landings a window).
// slab (item 4): one box slab (1 × 0.1 × 0.6 m, 1166's top; density 500, friction 0.6) on a 3 × 3-sample heightfield
//   (2 m cells, friction 0.6) tilted 6° (heights −tan 6° z); in cell (0, 0) sample (0, 1) moved by δ so that the
//   cell's two triangles meet at 1.13° (1166's normal turn) along its diagonal: lowered, a ridge (convex); raised, a
//   valley (concave); and δ = 0 (coplanar, the control). The slab lies in the base plane's tilt, its centre over the
//   cell's centre (on the diagonal), turned 20° about the normal, its lowest corner 1 mm above the surface; 1,800 steps.
//   Per run: landings (a step whose loaded-point count rises by at least 2) per 600-step window; |d| per window; fresh
//   loaded points with the penalty restarted per window; the loaded points over steps 1,000-1,030.
//   It reproduces the rocking if it lands at least 20 times a window over 600-1,800, and the slide if it moves at
//   least 1 mm a window there (1166 alone: 28-60 mm).
//   Predictions: the ridge reproduces both, with restarts; the valley and the coplanar control hold (no landings, under
//   0.1 mm a window, no restarts after 600).
//
// Results (2026-12-05, M4 Max; docs/FINDINGS.md "Friction state lost at a heightfield triangle change"):
//   match (rerun): the check held (all 12 to 0.1 mm). 1166 lands 52, 57, 60, 64 times a window, every 10-11 steps,
//     held. All 435 restarts: manifold found (normal turn 1.13°), key absent, nearest 185-317 mm against 30.0 mm: the
//     distance test, held. Reference the terrain's face (normal within 2.7e-4-3.6e-4 rad of the triangle's), held.
//     Agreement 438 of 469 (93%), MISSED as written (at least 95%): matched and restarted 0, unmatched and not
//     restarted 31 (a soft predecessor). The restarted point carries 15-16% when it appears, at most 24% (median).
//   census (rerun): the check held. Events 10,644: terrain clipped points on the triangle's face 10,265 (96%; 1.9% of
//     their contact-steps), shape vertices 377 (0.02%), between compounds 2; all fresh keys. Held: terrain at least
//     80%, compounds under 10%, the terrain's face at least 60%, clipped at least 5× vertices (92×), fresh at least
//     90%, still bodies under 10% (0 of 177). MISSED: movers 20-60% (68 of 584, 12%). The body's-face label still
//     takes 23,931 shape-vertex contact-steps (a box parallel to its triangle), with no events.
//   rock: margin landings 53, 55, 60 (interval 10-11): not it, held. beta landings 53, 55, 58: still rocks, held;
//     |d| 38.0, 40.9, 42.8 mm against 60.7, 59.9, 48.5, at most half MISSED. plane (27 samples, 6.66°, largest change
//     14.8 mm): landings 0, restarts 0, |d| 16.1, 7.8, 7.6 mm: explains it, held.
//   slab: coplanar 0.02, 0.00 mm a window over 600-1,800, held. Ridge 5.94, 6.62 mm, keys alternating every step
//     (clipped points at penalty 1.7-2.4, 5-7% of the load, under the 10% count): slide reproduced, rocking MISSED (no
//     landings), restarts as counted MISSED (0). Valley 8.44, 7.81 mm on three steady points: holds MISSED.

import { buildCompounds, COUNTS, groundHeights, KINDS, PILE, pileLayout, TERRAIN, worldOptions } from '../examples/compounds-scene.ts';
import { B_POS, B_ROT, BODY_FLOATS, CONTACT_WORDS, K_LAM, K_PEN, K_RA, K_RB, M_GEO, MANIFOLD_WORDS, SDF_ROLLING_BIT, STICK_BIT } from '../src/avbd3d/gpu/layout.ts';
import { type Body, type Quat, World } from '../src/lib/index.ts';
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
const dot = (a: ArrayLike<number>, b: ArrayLike<number>) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const sub = (a: ArrayLike<number>, b: ArrayLike<number>) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const cross = (a: ArrayLike<number>, b: ArrayLike<number>) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const len = (a: ArrayLike<number>) => Math.hypot(a[0], a[1], a[2]);
/** The angle between two lines (sign ignored), without an acos floor. */
const lineAngle = (a: ArrayLike<number>, b: ArrayLike<number>) => { const t = Math.atan2(len(cross(a, b)), dot(a, b)); return Math.min(t, Math.PI - t); };
const median = (xs: number[]) => { const s = [...xs].sort((a, b) => a - b); return s.length ? s[s.length >> 1] : NaN; };
const f = (x: number, d = 2) => (Number.isFinite(x) ? x.toFixed(d) : String(x));
const e = (x: number) => (Number.isFinite(x) ? x.toExponential(1) : String(x));
const mm = (x: number, d = 2) => f(x * 1000, d);
const pc = (a: number, b: number) => (b > 0 ? `${((100 * a) / b).toFixed(0)}%` : '-');
function qrot(q: ArrayLike<number>, v: ArrayLike<number>): V {
  const [x, y, z, w] = [q[0], q[1], q[2], q[3]], tx = 2 * (y * v[2] - z * v[1]), ty = 2 * (z * v[0] - x * v[2]), tz = 2 * (x * v[1] - y * v[0]);
  return [v[0] + w * tx + (y * tz - z * ty), v[1] + w * ty + (z * tx - x * tz), v[2] + w * tz + (x * ty - y * tx)];
}
const COS5 = Math.cos((5 * Math.PI) / 180), NEAREST_FRACTION = 0.05;

// ---- the heightfield ----------------------------------------------------------------------------------------------------

const HEIGHTS = groundHeights(), NS = TERRAIN.samples, CELL = TERRAIN.size / (NS - 1), LO = -TERRAIN.size / 2;
const sample = (i: number, j: number): V => [LO + j * CELL, HEIGHTS[i * NS + j], LO + i * CELL];
/** A triangle's corners (as wgsl-heightfield.ts hfCorner) and its upward unit normal. */
function triangle(t: number): { corners: V[]; n: V; cell: [number, number, number] } {
  const half = t & 1, c = t >>> 1, i = Math.floor(c / (NS - 1)), j = c % (NS - 1);
  const ij = half === 0 ? [[i, j], [i, j + 1], [i + 1, j + 1]] : [[i, j], [i + 1, j + 1], [i + 1, j]];
  const corners = ij.map(([a, b]) => sample(a, b));
  let n = cross(sub(corners[1], corners[0]), sub(corners[2], corners[0]));
  if (n[1] < 0) n = n.map((x) => -x);
  const l = len(n);
  return { corners, n: n.map((x) => x / l), cell: [i, j, half] };
}
const nearestSample = (p: V) => { const j = Math.round((p[0] - LO) / CELL), i = Math.round((p[2] - LO) / CELL); return { i, j, d: len(sub(p, sample(i, j))) }; };

// ---- buffers ------------------------------------------------------------------------------------------------------------

interface Internals { read(b: GPUBuffer, size: number, offset?: number): Promise<ArrayBuffer>; storage: { parity: number; manifoldBuffers: GPUBuffer[]; contactBuffers: GPUBuffer[] }; manifoldCapacity: number; contactCapacity: number }
type Pt = { key: number; rA: V; rB: V; lam: V; pen: V };
type Mf = { a: number; b: number; n: V; points: Pt[] };
/** The last step's manifolds and points (key without the stick bit, anchors, λ, penalties). */
async function readFull(world: World): Promise<Mf[]> {
  const s = world.solver as unknown as Internals;
  const c = await world.solver.readCounters();
  const pairs = Math.min(c.manifolds, s.manifoldCapacity), count = Math.min(c.contacts, s.contactCapacity);
  const last = 1 - s.storage.parity;
  const [mw, cw] = await Promise.all([s.read(s.storage.manifoldBuffers[last], Math.max(1, pairs) * MANIFOLD_WORDS * 4), s.read(s.storage.contactBuffers[last], Math.max(1, count) * CONTACT_WORDS * 4)]);
  const mu = new Uint32Array(mw), mf = new Float32Array(mw), cf = new Float32Array(cw), cu = new Uint32Array(cw);
  const out: Mf[] = [];
  for (let m = 0; m < pairs; m++) {
    const o = m * MANIFOLD_WORDS;
    const points: Pt[] = [];
    for (let k = mu[o + 2]; k < mu[o + 2] + (mu[o + 3] & 15) && k < count; k++) {
      const wd = k * CONTACT_WORDS;
      points.push({
        key: (cu[wd + K_RA + 3] & ~STICK_BIT) >>> 0,
        rA: Array.from(cf.subarray(wd + K_RA, wd + K_RA + 3)), rB: Array.from(cf.subarray(wd + K_RB, wd + K_RB + 3)),
        lam: Array.from(cf.subarray(wd + K_LAM, wd + K_LAM + 3)), pen: Array.from(cf.subarray(wd + K_PEN, wd + K_PEN + 3)),
      });
    }
    out.push({ a: mu[o], b: mu[o + 1], n: Array.from(mf.subarray(o + M_GEO, o + M_GEO + 3)), points });
  }
  return out;
}
type Pose = { p: V; q: V };
const poseOf = (b: Float32Array, i: number): Pose => ({ p: Array.from(b.subarray(i * BODY_FLOATS + B_POS, i * BODY_FLOATS + B_POS + 3)), q: Array.from(b.subarray(i * BODY_FLOATS + B_ROT, i * BODY_FLOATS + B_ROT + 4)) });
const toWorld = (pose: Pose, r: V) => { const x = qrot(pose.q, r); return [x[0] + pose.p[0], x[1] + pose.p[1], x[2] + pose.p[2]]; };
const penT = (pt: Pt) => Math.max(pt.pen[1], pt.pen[2]);
const childOf = (key: number) => (key >>> 22) & 15;
const triOf = (key: number) => (key >>> 5) & 0x1ffff;
const featureOf = (key: number) => key & 31;
const held = async (w: World) => { const c = await w.solver.readCounters(); return `held steps ${c.heldSteps ?? '-'}`; };

/** Steps from..to, reading every 10 steps (yielding: the overflow guard's storage grows from those readbacks). */
async function run(w: World, from: number, to: number, each?: (step: number) => Promise<void>) {
  for (let step = from; step <= to; step++) {
    w.step();
    if (step % 10 === 0) await w.read();
    if (each) await each(step);
  }
}
const positions = (pile: Body[]) => pile.map((b) => Array.from(b.position));

// ---- the pour: pick (as #366) and census --------------------------------------------------------------------------------

type Pick = { i: number; p: V; q: V; pourMove: number };
let picked: Pick[] = [], controls: Pick[] = [];

type Cls = { steps: number; events: number; fresh: number; dist: number[] };
/** Each kind's principal-frame turn (a compound added unturned): its parts frame's axes are q0⁻¹ of the body's. */
const KIND_Q0 = new Map<string, V>();
{
  const w = await World.create({ device: gpu, maxBodies: 8 });
  for (const kind of Object.keys(KINDS) as (keyof typeof KINDS)[]) KIND_Q0.set(kind, Array.from(w.addCompound({ parts: [...KINDS[kind]], position: [0, 10 * KIND_Q0.size, 0], ...PILE })!.rotation));
  w.destroy();
}
async function pour(census: boolean) {
  const w = await World.create({ device: gpu, ...worldOptions(pileLayout(COUNTS.start)) });
  const built = buildCompounds(w, COUNTS.start, groundHeights());
  built.fill();
  const { pile, kinds, terrain } = built;
  const T = terrain.index;
  const indexOf = new Map(pile.map((b, i) => [b.index, i]));
  const classes = new Map<string, Cls>();
  const bodyEvents = new Int32Array(pile.length);
  try {
    let at600: V[] = [], rot600: V[] = [], ms600: Mf[] = [];
    let prev: Map<string, { pos: V; pen: number; key: number }[]> | null = null;
    await run(w, 1, 1200, async (step) => {
      if (step === 600) {
        ms600 = await readFull(w);
        at600 = positions(pile);
        rot600 = pile.map((b) => Array.from(b.rotation));
      }
      if (!census || step < 600) return;
      const [buf, ms] = await Promise.all([w.solver.readBodies(), readFull(w)]);
      const load = new Map<number, number>();
      for (const m of ms) for (const pt of m.points) {
        const l = Math.abs(pt.lam[0]);
        if (m.a !== T) load.set(m.a, (load.get(m.a) ?? 0) + l);
        if (m.b !== T) load.set(m.b, (load.get(m.b) ?? 0) + l);
      }
      const next = new Map<string, { pos: V; pen: number; key: number }[]>();
      const poseA = new Map<number, Pose>();
      for (const m of ms) {
        const terrainPair = m.a === T || m.b === T;
        const mask = terrainPair ? 0xf << 22 : 0xff << 18;
        const pa = poseA.get(m.a) ?? poseA.set(m.a, poseOf(buf, m.a)).get(m.a)!;
        for (const pt of m.points) {
          const id = `${m.a}|${m.b}|${(pt.key & mask) >>> 0}`;
          const pos = toWorld(pa, pt.rA);
          (next.get(id) ?? next.set(id, []).get(id)!).push({ pos, pen: penT(pt), key: pt.key });
          if (step === 600 || !prev) continue;
          const l = Math.abs(pt.lam[0]);
          const loads = [m.a, m.b].filter((x) => x !== T && l > 0.1 * (load.get(x) ?? Infinity));
          if (!loads.length) continue;
          const before = prev.get(id);
          if (!before?.length) continue;
          let near = before[0], nd = Infinity;
          for (const c of before) { const d = len(sub(c.pos, pos)); if (d < nd) { nd = d; near = c; } }
          let cls: string;
          if (terrainPair) {
            const ft = featureOf(pt.key);
            const tri = triangle(triOf(pt.key));
            const dyn = m.a === T ? m.b : m.a, di = indexOf.get(dyn);
            const q = poseOf(buf, dyn).q, q0 = di !== undefined ? KIND_Q0.get(kinds[di]) : undefined;
            const axes = q0 ? [[1, 0, 0], [0, 1, 0], [0, 0, 1]].map((ax) => qrot(q, qrot([-q0[0], -q0[1], -q0[2], q0[3]], ax))) : [];
            const ref = axes.some((ax) => lineAngle(m.n, ax) < 1e-3) ? "body's face" : "terrain's face";
            void tri;
            const kind = (pt.key & SDF_ROLLING_BIT) !== 0 ? 'rolling' : ft >= 1 && ft <= 15 ? 'shape vertex (1-15)' : ft >= 16 && ft <= 29 ? 'clipped point (16-29)' : ft === 30 ? 'edge pair (30)' : `feature ${ft}`;
            cls = `terrain, ${(pt.key & SDF_ROLLING_BIT) !== 0 ? 'rolling' : `${ref} reference`}, ${kind}`;
          } else {
            const kindBits = ((pt.key & 0x3ffff) >>> 7) & 3;
            cls = `compound, ${(pt.key & SDF_ROLLING_BIT) !== 0 ? 'rolling' : ['face of A', 'face of B', 'edge', 'sphere/capsule tag'][kindBits]}`;
          }
          const c = classes.get(cls) ?? classes.set(cls, { steps: 0, events: 0, fresh: 0, dist: [] }).get(cls)!;
          c.steps++;
          if (penT(pt) < near.pen / 5) {
            c.events++;
            if (!before.some((x) => x.key === pt.key)) c.fresh++;
            c.dist.push(nd);
            for (const x of loads) { const i = indexOf.get(x); if (i !== undefined) bodyEvents[i]++; }
          }
        }
      }
      prev = next;
    });
    const at1200 = positions(pile);
    const move = pile.map((_, i) => len(sub(at1200[i], at600[i])));
    console.log(`pour to step 1,200 (${await held(w)}): moved over 600-1,200 > 1 mm ${move.filter((d) => d > 0.001).length}, > 10 mm ${move.filter((d) => d > 0.01).length} (#362: 1,823 and 584)`);
    // #366's pick
    const up = new Map<number, { terrain: number; total: number; others: number }>();
    for (const m of ms600) for (const [self, other, sign] of [[m.a, m.b, 1], [m.b, m.a, -1]] as const) {
      const i = indexOf.get(self);
      if (i === undefined || kinds[i] !== 'table') continue;
      const lam = m.points.reduce((a, pt) => a + Math.abs(pt.lam[0]), 0);
      const r = up.get(i) ?? up.set(i, { terrain: 0, total: 0, others: 0 }).get(i)!;
      const weight = Math.max(0, sign * m.n[1]) * lam;
      r.total += weight;
      if (other === T) r.terrain += weight;
      else r.others = Math.max(r.others, lam);
    }
    const rows = pile.map((_, i) => i).filter((i) => kinds[i] === 'table').map((i) => {
      const s = up.get(i);
      return { i, p: at600[i], q: rot600[i], pourMove: move[i], alone: !!s && s.total > 0 && s.terrain >= 0.999 * s.total && s.others <= 1 };
    });
    const spaced = (list: typeof rows, n: number, taken: Pick[]) => {
      const out: Pick[] = [];
      for (const r of list) {
        if (out.length >= n) break;
        if ([...taken, ...out].every((o) => Math.hypot(o.p[0] - r.p[0], o.p[2] - r.p[2]) >= 3)) out.push(r);
      }
      return out;
    };
    picked = spaced(rows.filter((r) => r.alone && r.pourMove > 0.01).sort((a, b) => b.pourMove - a.pourMove), 8, []);
    controls = spaced(rows.filter((r) => r.alone && r.pourMove < 0.001), 4, picked);
    console.log(`  pick: ${picked.map((r) => `${r.i} (${mm(r.pourMove, 1)} mm)`).join(', ')}; controls ${controls.map((r) => r.i).join(', ')}`);
    if (census) {
      console.log('census, steps 601-1,200: loaded contact-steps (a point over 10% of a dynamic body\'s load, its pair and child in contact the step before); events (its tangential penalty under a fifth of the nearest same-pair, same-child point\'s the step before):');
      const all = [...classes.values()].reduce((a, c) => a + c.events, 0);
      console.log(`  shape-vertex points labelled the body's face: ${[...classes].filter(([k]) => k.includes("body's face") && k.includes('shape vertex')).reduce((a, [, c]) => a + c.steps, 0)} contact-steps (expected 0)`);
      for (const [k, c] of [...classes].sort((x, y) => y[1].events - x[1].events)) {
        console.log(`  ${k}: loaded contact-steps ${c.steps}, events ${c.events} (${pc(c.events, all)} of all; ${pc(c.events, c.steps)} of its contact-steps), fresh key ${pc(c.fresh, c.events)}, counterpart distance median ${mm(median(c.dist), 1)} mm`);
      }
      const movers = move.map((d, i) => [d, i]).filter(([d]) => d > 0.01).map(([, i]) => i), still = move.map((d, i) => [d, i]).filter(([d]) => d < 0.001).map(([, i]) => i);
      const rate = (list: number[]) => list.filter((i) => bodyEvents[i] >= 6).length;
      console.log(`  bodies with at least one event per 100 steps (6 or more over 600): movers over 10 mm ${rate(movers)} of ${movers.length} (${pc(rate(movers), movers.length)}); under 1 mm ${rate(still)} of ${still.length} (${pc(rate(still), still.length)})`);
      const byKind = new Map<string, [number, number]>();
      for (const i of movers) { const r = byKind.get(kinds[i]) ?? byKind.set(kinds[i], [0, 0]).get(kinds[i])!; r[1]++; if (bodyEvents[i] >= 6) r[0]++; }
      console.log(`  movers with one per 100 steps, by kind: ${[...byKind].map(([k, [a, b]]) => `${k} ${a} of ${b}`).join(', ')}`);
    }
  } finally {
    w.destroy();
  }
}

if (want('match') || want('census') || want('rock')) await pour(want('census'));

// ---- match (item 1) -------------------------------------------------------------------------------------------------------

/** #366's alone World: the pour's terrain and the tables at the given poses, at rest. */
async function terrainWith(list: Pick[]) {
  const w = await World.create({ device: gpu, ...worldOptions(pileLayout(COUNTS.start)), maxBodies: list.length + 1 });
  const terrain = w.addHeightfield({ heights: HEIGHTS, rows: NS, columns: NS, size: [TERRAIN.size, TERRAIN.size], friction: TERRAIN.friction })!;
  const bodies = list.map((r, k) => {
    const b = w.addCompound({ parts: [...KINDS.table], position: [0, 40 + 3 * k, 0], ...PILE })!;
    b.reset({ position: r.p as [number, number, number], rotation: r.q as Quat, velocity: [0, 0, 0], angularVelocity: [0, 0, 0] });
    return b;
  });
  return { w, terrain, bodies };
}

/** The top face's normal (the parts frame's y) in the body's principal frame. */
let TOP_Y: V = [0, 1, 0];
{
  const w = await World.create({ device: gpu, maxBodies: 2 });
  const q0 = Array.from(w.addCompound({ parts: [...KINDS.table], ...PILE })!.rotation);
  TOP_Y = qrot([-q0[0], -q0[1], -q0[2], q0[3]], [0, 1, 0]);
  w.destroy();
}

type Ev = { step: number; line: string; verdict: string; restarted: boolean; codeMatched: boolean; ref: string; normalTurn: number; key: number };
if (want('match') && picked.length) {
  const list = [...picked, ...controls];
  const { w, terrain, bodies } = await terrainWith(list);
  const T = terrain.index;
  const minSide = (b: Body) => Math.min(...b.size);
  try {
    const at = new Map<number, V[]>([[0, positions(bodies)]]);
    const prevMs: Mf[][] = list.map(() => []);
    let prevBuf: Float32Array | null = null;
    const events: Ev[][] = list.map(() => []);
    const counts: number[][] = list.map(() => []);
    const shares: Map<number, number>[][] = list.map(() => []);
    for (let step = 1; step <= 2400; step++) {
      w.step();
      if (step % 10 === 0) await w.read();
      if (step % 600 === 0) at.set(step, positions(bodies));
      const [buf, ms] = await Promise.all([w.solver.readBodies(), readFull(w)]);
      list.forEach((_, k) => {
        const slot = bodies[k].index;
        const mine = ms.filter((m) => (m.a === slot && m.b === T) || (m.b === slot && m.a === T));
        const total = mine.reduce((a, m) => a + m.points.reduce((x, pt) => x + Math.abs(pt.lam[0]), 0), 0);
        counts[k].push(mine.reduce((a, m) => a + m.points.filter((pt) => Math.abs(pt.lam[0]) > 0).length, 0));
        shares[k].push(new Map(mine.flatMap((m) => m.points.map((pt) => [pt.key, total > 0 ? Math.abs(pt.lam[0]) / total : 0] as [number, number]))));
        const pose = poseOf(buf, slot), before = prevMs[k], oldPose = prevBuf ? poseOf(prevBuf, slot) : null;
        const top = qrot(pose.q, TOP_Y);
        for (const m of mine) {
          const tableIsA = m.a === slot;
          for (const pt of m.points) {
            const l = Math.abs(pt.lam[0]);
            if (!(l > 0.1 * total) || step === 1 || !oldPose) continue;
            const child = childOf(pt.key);
            const prevSame = before.flatMap((pm) => pm.points.filter((x) => childOf(x.key) === child).map((x) => ({ x, pm })));
            if (prevSame.some(({ x }) => x.key === pt.key)) continue;
            // The code's match: previous manifolds of the pair whose first point has this child, nearest normal within 5°
            const cands = before.filter((pm) => pm.points.length > 0 && childOf(pm.points[0].key) === child);
            let best: Mf | null = null, bestCos = COS5;
            for (const pm of cands) { const c = dot(pm.n, m.n); if (c >= bestCos) { bestCos = c; best = pm; } }
            const angles = cands.map((pm) => (Math.atan2(len(cross(pm.n, m.n)), dot(pm.n, m.n)) * 180) / Math.PI);
            const thr = NEAREST_FRACTION * minSide(bodies[k]);
            const dists = best ? best.points.map((x) => len(sub(x.rA, pt.rA))) : [];
            const nearest = dists.length ? Math.min(...dists) : Infinity;
            const lone = !!best && best.points.length === 1 && m.points.length === 1;
            const exact = !!best && best.points.some((x) => x.key === pt.key);
            const codeMatched = !!best && (exact || lone || nearest <= thr);
            const verdict = !best ? 'no manifold within 5°' : exact ? 'exact key' : lone ? 'lone rule' : nearest <= thr ? 'nearest within the threshold' : 'key absent, nearest beyond the threshold';
            // What the buffers show: the penalty against the previous same-child point nearest in world space
            const here = toWorld(tableIsA ? pose : poseOf(buf, T), tableIsA ? pt.rA : pt.rB);
            let near: Pt | null = null, nd = Infinity;
            for (const { x, pm } of prevSame) {
              const there = toWorld(pm.a === slot ? oldPose : poseOf(prevBuf!, T), pm.a === slot ? x.rA : x.rB);
              const d = len(sub(there, here));
              if (d < nd) { nd = d; near = x; }
            }
            const restarted = !!near && penT(pt) < penT(near) / 5;
            const tri = triangle(triOf(pt.key));
            const toTri = lineAngle(m.n, tri.n), toTop = lineAngle(m.n, top);
            const ref = toTri < 1e-3 ? "terrain's face" : toTop < 1e-3 ? "body's face" : 'neither';
            const ns = nearestSample(here);
            const turn = best ? (Math.atan2(len(cross(best.n, m.n)), dot(best.n, m.n)) * 180) / Math.PI : NaN;
            events[k].push({
              step, restarted, codeMatched, verdict, ref, normalTurn: turn, key: pt.key,
              line: `step ${step}: ${child}/${triOf(pt.key)}/${featureOf(pt.key)} (cell ${tri.cell.join(',')}) λn ${f(l, 0)} N (${pc(l, total)}), penalty ${e(penT(pt))} against ${near ? e(penT(near)) : '-'} (${near ? `${childOf(near.key)}/${triOf(near.key)}/${featureOf(near.key)}` : '-'}, ${mm(nd, 1)} mm away in the world); previous manifolds of child ${child}: ${angles.map((a) => `${f(a, 3)}°`).join(', ') || 'none'}; chosen ${best ? `(${best.points.length} points; turn ${f(turn, 3)}°)` : 'none'}; |rA_prev − rA| ${dists.map((d) => mm(d, 1)).join(', ') || '-'} mm, threshold ${mm(thr, 1)} mm; table is ${tableIsA ? 'A' : 'B'}; normal to its triangle ${e(toTri)} rad, to the top face ${e(toTop)} rad (${ref}); at (${f(here[0], 3)}, ${f(here[1], 3)}, ${f(here[2], 3)}), ${mm(ns.d, 1)} mm from sample (${ns.i}, ${ns.j}); verdict: ${verdict}; ${restarted ? 'penalty restarted' : 'penalty carried'}`,
            });
          }
        }
        prevMs[k] = mine;
      });
      prevBuf = buf;
    }
    console.log(`match, #366's alone World, default (${await held(w)}):`);
    list.forEach((r, k) => {
      const win = [0, 600, 1200, 1800].map((w0) => len(sub(at.get(w0 + 600)![k], at.get(w0)![k])));
      const evs = events[k];
      const restarted = evs.filter((x) => x.restarted);
      const tally = (xs: Ev[], by: (x: Ev) => string) => { const m = new Map<string, number>(); for (const x of xs) m.set(by(x), (m.get(by(x)) ?? 0) + 1); return [...m].map(([a, b]) => `${a} ${b}`).join(', ') || '-'; };
      const agree = evs.filter((x) => x.codeMatched !== x.restarted).length;
      const cell = (m: boolean, r: boolean) => evs.filter((x) => x.codeMatched === m && x.restarted === r).length;
      console.log(`  ${k < picked.length ? 'picked' : 'control'} table ${r.i}: |d| ${win.map((x) => mm(x, 1)).join(', ')} mm per window; fresh loaded points ${evs.length}, penalty restarted ${restarted.length}; at the restarts: ${tally(restarted, (x) => x.verdict)}; reference ${tally(restarted, (x) => x.ref)}; the recomputed match agrees with the buffers at ${agree} of ${evs.length}; matched and carried ${cell(true, false)}, matched and restarted ${cell(true, true)}, unmatched and restarted ${cell(false, true)}, unmatched and not restarted ${cell(false, false)}`);
    });
    const k = list.findIndex((r) => r.i === 1166);
    if (k < 0) console.log('  1166 not in the pick');
    else {
      const evs = events[k];
      for (let w0 = 0; w0 < 2400; w0 += 600) {
        const inW = evs.filter((x) => x.step > w0 && x.step <= w0 + 600), r = inW.filter((x) => x.restarted);
        const c = counts[k].slice(w0, w0 + 600);
        const landings: number[] = [];
        for (let s = 1; s < c.length; s++) if (c[s] >= 6 && c[s - 1] <= 4) landings.push(w0 + s + 1);
        const gaps = landings.slice(1).map((s, j) => s - landings[j]);
        console.log(`  1166, ${w0}-${w0 + 600}: fresh loaded points ${inW.length}, restarted ${r.length}; verdicts at the restarts: ${[...new Set(r.map((x) => x.verdict))].map((v) => `${v} ${r.filter((x) => x.verdict === v).length}`).join(', ') || '-'}; the chosen manifold's normal turn at the restarts: median ${f(median(r.map((x) => x.normalTurn).filter(Number.isFinite)), 3)}°; landings ${landings.length}, interval median ${median(gaps)} (${Math.min(...gaps)}-${Math.max(...gaps)})`);
      }
      console.log(`  1166, loaded points per step 1,150-1,185: ${counts[k].slice(1149, 1185).join(' ')}`);
      const peak = evs.filter((x) => x.restarted).map((x) => { let best = 0; for (let s = x.step - 1; s < shares[k].length; s++) { const v = shares[k][s].get(x.key); if (v === undefined) break; best = Math.max(best, v); } return best; });
      console.log(`  1166, its restarted points' largest share of the table's load while their key persists: median ${pc(median(peak), 1)}, range ${pc(Math.min(...peak), 1)}-${pc(Math.max(...peak), 1)}`);
      console.log('  1166, the fresh loaded points of steps 1,150-1,185:');
      for (const x of evs.filter((x) => x.step >= 1150 && x.step <= 1185)) console.log(`    ${x.line}`);
    }
  } finally {
    w.destroy();
  }
}

// ---- rock (item 3) and slab (item 4) -------------------------------------------------------------------------------------

type Track = { counts: number[]; restarts: number[]; at: V[] };
/** Per step for one body against the terrain: loaded points, and fresh loaded points (over 10%) whose penalty restarted. */
function tracker() {
  let prevMs: Mf[] = [], prevBuf: Float32Array | null = null;
  const t: Track = { counts: [], restarts: [], at: [] };
  return {
    t,
    see(buf: Float32Array, ms: Mf[], slot: number, T: number) {
      const mine = ms.filter((m) => (m.a === slot && m.b === T) || (m.b === slot && m.a === T));
      const total = mine.reduce((a, m) => a + m.points.reduce((x, pt) => x + Math.abs(pt.lam[0]), 0), 0);
      t.counts.push(mine.reduce((a, m) => a + m.points.filter((pt) => Math.abs(pt.lam[0]) > 0).length, 0));
      const pose = poseOf(buf, slot);
      t.at.push(pose.p);
      let r = 0;
      if (prevBuf) {
        const oldPose = poseOf(prevBuf, slot), tp = poseOf(buf, T), otp = poseOf(prevBuf, T);
        for (const m of mine) for (const pt of m.points) {
          if (!(Math.abs(pt.lam[0]) > 0.1 * total)) continue;
          const child = childOf(pt.key);
          const prevSame = prevMs.flatMap((pm) => pm.points.filter((x) => childOf(x.key) === child).map((x) => ({ x, pm })));
          if (!prevSame.length || prevSame.some(({ x }) => x.key === pt.key)) continue;
          const here = toWorld(m.a === slot ? pose : tp, m.a === slot ? pt.rA : pt.rB);
          let near: Pt | null = null, nd = Infinity;
          for (const { x, pm } of prevSame) { const d = len(sub(toWorld(pm.a === slot ? oldPose : otp, pm.a === slot ? x.rA : x.rB), here)); if (d < nd) { nd = d; near = x; } }
          if (near && penT(pt) < penT(near) / 5) r++;
        }
      }
      t.restarts.push(r);
      prevMs = mine;
      prevBuf = buf;
    },
  };
}
function summary(t: Track, from: number, to: number, landing: (c: number[], s: number) => boolean) {
  const out: string[] = [];
  for (let w0 = from; w0 < to; w0 += 600) {
    const land: number[] = [];
    for (let s = Math.max(1, w0); s < w0 + 600; s++) if (landing(t.counts, s)) land.push(s);
    const gaps = land.slice(1).map((x, j) => x - land[j]);
    const d = len(sub(t.at[w0 + 599], t.at[Math.max(0, w0 - 1)]));
    const rs = t.restarts.slice(w0, w0 + 600).reduce((a, b) => a + b, 0);
    out.push(`${w0}-${w0 + 600}: landings ${land.length} (interval median ${gaps.length ? median(gaps) : '-'}), |d| ${mm(d, 2)} mm, restarts ${rs}`);
  }
  return out.join('; ');
}

if (want('rock') && picked.length) {
  const variant = parts.find((p) => ['margin', 'beta', 'plane'].includes(p)) ?? 'margin';
  const list = [...picked, ...controls];
  const k = list.findIndex((r) => r.i === 1166);
  let heights = HEIGHTS;
  if (variant === 'plane') {
    // Least-squares plane h = a x + b z + c through the samples within 1.5 m (across) of 1166's step-600 centre
    const c = list[k].p, idx: number[] = [];
    for (let i = 0; i < NS; i++) for (let j = 0; j < NS; j++) { const q = sample(i, j); if (Math.hypot(q[0] - c[0], q[2] - c[2]) <= 1.5) idx.push(i * NS + j); }
    const A = [[0, 0, 0], [0, 0, 0], [0, 0, 0]], B = [0, 0, 0];
    for (const id of idx) { const q = sample(Math.floor(id / NS), id % NS), r = [q[0], q[2], 1]; for (let a = 0; a < 3; a++) { B[a] += r[a] * q[1]; for (let b = 0; b < 3; b++) A[a][b] += r[a] * r[b]; } }
    const det = (m: number[][]) => m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1]) - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0]) + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]);
    const D = det(A), sol = [0, 1, 2].map((col) => det(A.map((row, r) => row.map((v, cc) => (cc === col ? B[r] : v)))) / D);
    heights = HEIGHTS.slice();
    let worst = 0;
    for (const id of idx) { const q = sample(Math.floor(id / NS), id % NS), h = sol[0] * q[0] + sol[1] * q[2] + sol[2]; worst = Math.max(worst, Math.abs(h - q[1])); heights[id] = h; }
    console.log(`plane: ${idx.length} samples replaced by h = ${f(sol[0], 4)} x + ${f(sol[1], 4)} z + ${f(sol[2], 3)} (slope ${f((Math.atan(Math.hypot(sol[0], sol[1])) * 180) / Math.PI, 2)}°), largest change ${mm(worst, 1)} mm`);
  }
  const w = await World.create({ device: gpu, ...worldOptions(pileLayout(COUNTS.start)), maxBodies: list.length + 1 });
  const terrain = w.addHeightfield({ heights, rows: NS, columns: NS, size: [TERRAIN.size, TERRAIN.size], friction: TERRAIN.friction })!;
  const bodies = list.map((r, j) => {
    const b = w.addCompound({ parts: [...KINDS.table], position: [0, 40 + 3 * j, 0], ...PILE })!;
    b.reset({ position: r.p as [number, number, number], rotation: r.q as Quat, velocity: [0, 0, 0], angularVelocity: [0, 0, 0] });
    return b;
  });
  if (variant === 'margin') w.solver.params.contactMargin = 0.005;
  if (variant === 'beta') w.solver.params.betaLin = 1e5;
  const tr = tracker();
  try {
    for (let step = 1; step <= 1800; step++) {
      w.step();
      if (step % 10 === 0) await w.read();
      const [buf, ms] = await Promise.all([w.solver.readBodies(), readFull(w)]);
      tr.see(buf, ms, bodies[k].index, terrain.index);
    }
    console.log(`rock, ${variant} (${await held(w)}): 1166 ${summary(tr.t, 0, 1800, (c, s) => c[s] >= 6 && c[s - 1] <= 4)}`);
    console.log(`  1166, loaded points per step 1,150-1,185: ${tr.t.counts.slice(1149, 1185).join(' ')}`);
  } finally {
    w.destroy();
  }
}

if (want('slab')) {
  const tilt = Math.tan((6 * Math.PI) / 180), cell = 2, n = 3, size = cell * (n - 1), lo = -size / 2;
  const turn = (1.13 * Math.PI) / 180, delta = (cell / Math.SQRT2) * Math.tan(turn);
  for (const [name, d] of [['coplanar (control)', 0], ['ridge (sample lowered)', -delta], ['valley (sample raised)', delta]] as const) {
    const heights = new Float32Array(n * n);
    for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) heights[i * n + j] = -tilt * (lo + i * cell);
    heights[0 * n + 1] += d;
    const h = (x: number, z: number) => {
      // The surface under (x, z) in cell (0, 0) or elsewhere, as the two triangles of its cell
      const fj = (x - lo) / cell, fi = (z - lo) / cell, j = Math.min(n - 2, Math.max(0, Math.floor(fj))), i = Math.min(n - 2, Math.max(0, Math.floor(fi)));
      const u = fj - j, v = fi - i, H = (a: number, b: number) => heights[a * n + b];
      return u >= v ? H(i, j) + u * (H(i, j + 1) - H(i, j)) + v * (H(i + 1, j + 1) - H(i, j + 1)) : H(i, j) + v * (H(i + 1, j) - H(i, j)) + u * (H(i + 1, j + 1) - H(i + 1, j));
    };
    const w = await World.create({ device: gpu, maxBodies: 4, dt: 1 / 60, iterations: 10 });
    const terrain = w.addHeightfield({ heights, rows: n, columns: n, size: [size, size], friction: 0.6 })!;
    // Base plane's tilt: about x by atan(tilt) (z downhill), then 20° about the normal
    const ax = Math.atan(tilt), qTilt: V = [Math.sin(ax / 2), 0, 0, Math.cos(ax / 2)];
    const nrm = qrot(qTilt, [0, 1, 0]), qYaw: V = [nrm[0] * Math.sin(Math.PI / 18), nrm[1] * Math.sin(Math.PI / 18), nrm[2] * Math.sin(Math.PI / 18), Math.cos(Math.PI / 18)];
    const qm = (a: V, b: V): V => [a[3] * b[0] + a[0] * b[3] + a[1] * b[2] - a[2] * b[1], a[3] * b[1] - a[0] * b[2] + a[1] * b[3] + a[2] * b[0], a[3] * b[2] + a[0] * b[1] - a[1] * b[0] + a[2] * b[3], a[3] * b[3] - a[0] * b[0] - a[1] * b[1] - a[2] * b[2]];
    const q = qm(qYaw, qTilt);
    const centre = [lo + cell / 2, 0, lo + cell / 2];
    // Lowest corner 1 mm above the surface: the largest lift needed over the bottom face's corners and centre
    let lift = -Infinity;
    for (const [sx, sz] of [[-0.5, -0.3], [0.5, -0.3], [-0.5, 0.3], [0.5, 0.3], [0, 0]]) { const c = qrot(q, [sx, -0.05, sz]); lift = Math.max(lift, h(centre[0] + c[0], centre[2] + c[2]) - c[1]); }
    const slab = w.addBox({ size: [1, 0.1, 0.6], position: [centre[0], lift + 0.001, centre[2]], rotation: q as Quat, density: 500, friction: 0.6 })!;
    const tr = tracker();
    try {
      const keys: string[] = [];
      for (let step = 1; step <= 1800; step++) {
        w.step();
        if (step % 10 === 0) await w.read();
        const [buf, ms] = await Promise.all([w.solver.readBodies(), readFull(w)]);
        tr.see(buf, ms, slab.index, terrain.index);
        if (step >= 1000 && step <= 1005) keys.push(`${step}: ${ms.filter((m) => m.a === slab.index || m.b === slab.index).flatMap((m) => m.points.filter((pt) => Math.abs(pt.lam[0]) > 0).map((pt) => `${triOf(pt.key)}/${featureOf(pt.key)} ${f(Math.abs(pt.lam[0]), 0)} N pen ${e(penT(pt))}`)).join(', ')}`);
      }
      console.log(`slab, ${name} (δ ${mm(d, 1)} mm; ${await held(w)}): ${summary(tr.t, 0, 1800, (c, s) => c[s] >= c[s - 1] + 2)}`);
      console.log(`  loaded points per step 1,000-1,030: ${tr.t.counts.slice(999, 1030).join(' ')}`);
      for (const x of keys) console.log(`  ${x}`);
    } finally {
      w.destroy();
    }
  }
}

process.exit(0);
