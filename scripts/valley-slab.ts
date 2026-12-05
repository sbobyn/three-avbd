// STE-3769, follow-up: why a box slab slides on a creased heightfield cell whose contacts keep their keys (#374's
// `slab`: the valley, 1.13°, slides 7.8-8.4 mm per 600-step window on three points with steady keys, where the
// coplanar slab holds). Measurement only: no solver change. Headless Dawn on the M4 Max only; poses and contact records,
// no timings.
//
//   node --experimental-transform-types --no-warnings scripts/valley-slab.ts [trace] [one] [angles] [sbf]
//
// Each part's readouts and predictions were written in this header before the part first ran (the commit that adds a
// part precedes its run); results and misses are in docs/FINDINGS.md 2026-12-05 "Why a slab slides on a creased cell".
// `sbf` needs the World option stickByForce, which exists only on #372's branch (STE-3767, a draft): it was run from a
// detached scratch worktree of that branch with this file copied in, uncommitted there; nothing of it is on main.
//
// The scene (#374's `slab`, scripts/triangle-change.ts, the same code): a box slab 1 × 0.1 × 0.6 m (density 500,
//   friction 0.6) on a 3 × 3-sample heightfield with 2 m cells (friction 0.6) tilted 6° (heights −tan 6° z, z downhill);
//   in cell (0, 0) sample (0, 1) moved by δ = (2 / √2) tan θ so the cell's two triangles meet at θ along its diagonal
//   (raised: a valley; lowered: a ridge; δ = 0: coplanar). The slab lies in the base plane's tilt, its centre over the
//   cell's centre (on the diagonal), turned 20° about the normal, its lowest corner 1 mm above the surface. Default
//   World options (dt 1/60, 10 iterations, contact margin 0.01 m).
//
// trace: the valley at 1.13°, 1,800 steps, every step read (bodies and manifolds). Check: |d| per window reproduces
//   #374 (600-1,200 8.44 mm, 1,200-1,800 7.81 mm) to 0.01 mm, or the difference is reported. Per step over steps
//   1,200-1,230 (inside the steady slide), every contact: its key (triangle/feature), its manifold's normal and the
//   triangle it is (half 0, the raised one, or half 1), the stored C0_n (gap plus the margin; under the margin is
//   depth), λ_n, |λ_t| / μ|λ_n|, the stick bit, its anchor age (steps its rA and rB have stayed the same under the
//   same key), the anchor offset at the step's start |C0_t| (the stored C0's tangential part), and the friction penalty
//   (the larger of pen.y, pen.z); and the slab's move that step, along the base plane's downhill and across. Over
//   600-1,800, load-weighted: the share with the stick bit set, the share re-anchored (age 0), the share at the cone
//   (ratio ≥ 0.99), each point's mean ratio and the change of its |C0_t| per step; the steps the slab moves more than
//   10 µm; per manifold its normal's angle to each triangle's.
//   Candidates (the lead's) and what each predicts here:
//     (a) #366's stick lock-out: the slab moves more than 10 µm on at least 95% of steps, the stick bit is clear on at
//       least 95% of the load and the anchors are re-taken (age 0) on at least 95%; then stickByForce (sbf) holds the
//       valley (under 0.1 mm a window over 600-1,800).
//     (b) the two triangles' manifolds, normals 1.13° apart, fight or leave a direction unconstrained: the valley's
//       manifolds are one per triangle with normals 1.13° apart; then a slab on one of the two triangles alone (one)
//       holds, as the coplanar control does.
//     (c) uneven load, the 224 pattern: one point at the cone (ratio ≥ 0.99) on at least half the steps, re-anchored,
//       while the others' |C0_t| grows.
//     (d) the margin approach (#357) along two normals with a net downhill part: the rate per 100 steps rises with the
//       crease angle (angles) and falls over time as C0_n approaches the margin.
//   Predictions: (a): its three signs hold (moving 13 µm a step on average, over the 10 µm threshold). Not (c): the
//   two heavy points under 0.9 of the cone. The valley's points sit in two manifolds, one per triangle.
//
// one: (b)'s variant. The same heightfield with 4 m cells (δ scaled so the two triangles still meet at 1.13°), the
//   slab wholly on the raised triangle (half 0), centred at its incentre, in that triangle's plane, turned 20° about
//   its normal, 1 mm above it; and the same on the base triangle (half 1) as its control. 1,800 steps; |d| per window.
//   Prediction: both hold (under 0.1 mm a window over 600-1,800): one plane, as the coplanar slab.
//
// angles: (d). The valley at 0.5°, 1.13°, 2° and 4°, 3,000 steps; per window |d| (and per 100 steps), and at each
//   window's end the loaded points' stored C0_n. (d) predicts a rate rising with the angle (4° at least 4× 0.5°) and
//   each window's rate at most 0.7× the one before.
//   Prediction: not (d): the rates within 2× of each other at every angle that slides, and not falling over time.
//
// sbf (comparison only, from #372's branch): the coplanar, ridge and valley slabs at 1.13°, without and with
//   stickByForce, 1,800 steps; per window |d|; the valley's loaded contact-steps with the stick bit, over 600-1,800.
//   Check: the default runs reproduce #374 (0.02/0.00, 5.94/6.62, 8.44/7.81 mm) on that branch's solver.
//   Predictions: with stickByForce the coplanar and the valley hold (under 0.1 mm a window over 600-1,800); the ridge
//   still slides (its two clipped points change key every step, so no rule keeps their anchors).

import { CONTACT_WORDS, K_LAM, K_PEN, K_RA, K_RB, M_GEO, MANIFOLD_WORDS, STICK_BIT, B_POS, B_ROT, BODY_FLOATS } from '../src/avbd3d/gpu/layout.ts';
import { type Quat, World } from '../src/lib/index.ts';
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
const deg = (a: ArrayLike<number>, b: ArrayLike<number>) => (Math.atan2(len(cross(a, b)), dot(a, b)) * 180) / Math.PI;
const f = (x: number, d = 2) => (Number.isFinite(x) ? x.toFixed(d) : String(x));
const e = (x: number) => (Number.isFinite(x) ? x.toExponential(1) : String(x));
const mm = (x: number, d = 2) => f(x * 1000, d);
const um = (x: number, d = 1) => f(x * 1e6, d);
const pc = (a: number, b: number) => (b > 0 ? `${((100 * a) / b).toFixed(0)}%` : '-');
function qrot(q: ArrayLike<number>, v: ArrayLike<number>): V {
  const [x, y, z, w] = [q[0], q[1], q[2], q[3]], tx = 2 * (y * v[2] - z * v[1]), ty = 2 * (z * v[0] - x * v[2]), tz = 2 * (x * v[1] - y * v[0]);
  return [v[0] + w * tx + (y * tz - z * ty), v[1] + w * ty + (z * tx - x * tz), v[2] + w * tz + (x * ty - y * tx)];
}
const qm = (a: V, b: V): V => [a[3] * b[0] + a[0] * b[3] + a[1] * b[2] - a[2] * b[1], a[3] * b[1] - a[0] * b[2] + a[1] * b[3] + a[2] * b[0], a[3] * b[2] + a[0] * b[1] - a[1] * b[0] + a[2] * b[3], a[3] * b[3] - a[0] * b[0] - a[1] * b[1] - a[2] * b[2]];
/** The shortest turn taking unit a to unit b. */
function between(a: V, b: V): V {
  const c = cross(a, b), w = 1 + dot(a, b), l = Math.hypot(c[0], c[1], c[2], w);
  return [c[0] / l, c[1] / l, c[2] / l, w / l];
}
const axisAngle = (n: V, a: number): V => [n[0] * Math.sin(a / 2), n[1] * Math.sin(a / 2), n[2] * Math.sin(a / 2), Math.cos(a / 2)];

// ---- buffers ------------------------------------------------------------------------------------------------------------

interface Internals { read(b: GPUBuffer, size: number, offset?: number): Promise<ArrayBuffer>; storage: { parity: number; manifoldBuffers: GPUBuffer[]; contactBuffers: GPUBuffer[] }; manifoldCapacity: number; contactCapacity: number }
type Pt = { key: number; stick: boolean; rA: V; rB: V; c0n: number; c0t: number; lam: V; pen: V };
type Mf = { a: number; b: number; n: V; mu: number; points: Pt[] };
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
      const wd = k * CONTACT_WORDS, key = cu[wd + K_RA + 3];
      points.push({
        key: (key & ~STICK_BIT) >>> 0, stick: (key & STICK_BIT) !== 0,
        rA: Array.from(cf.subarray(wd + K_RA, wd + K_RA + 3)), rB: Array.from(cf.subarray(wd + K_RB, wd + K_RB + 3)),
        c0n: cf[wd + K_RB + 3], c0t: Math.hypot(cf[wd + K_PEN + 3], cf[wd + K_LAM + 3]),
        lam: Array.from(cf.subarray(wd + K_LAM, wd + K_LAM + 3)), pen: Array.from(cf.subarray(wd + K_PEN, wd + K_PEN + 3)),
      });
    }
    out.push({ a: mu[o], b: mu[o + 1], n: Array.from(mf.subarray(o + M_GEO, o + M_GEO + 3)), mu: mf[o + M_GEO + 3], points });
  }
  return out;
}
const posOf = (b: Float32Array, i: number): V => Array.from(b.subarray(i * BODY_FLOATS + B_POS, i * BODY_FLOATS + B_POS + 3));
void B_ROT;
const triOf = (key: number) => (key >>> 5) & 0x1ffff;
const featureOf = (key: number) => key & 31;

// ---- the scene ----------------------------------------------------------------------------------------------------------

const TILT = Math.tan((6 * Math.PI) / 180), N = 3;
type Kind = 'coplanar' | 'ridge' | 'valley';
type Place = 'diagonal' | 'raised' | 'base';
/** The grid, its two triangles' normals in cell (0, 0), and the surface height (as the heightfield's triangles). */
function grid(kind: Kind, angleDeg: number, cell: number) {
  const size = cell * (N - 1), lo = -size / 2, delta = (cell / Math.SQRT2) * Math.tan((angleDeg * Math.PI) / 180) * (kind === 'valley' ? 1 : kind === 'ridge' ? -1 : 0);
  const heights = new Float32Array(N * N);
  for (let i = 0; i < N; i++) for (let j = 0; j < N; j++) heights[i * N + j] = -TILT * (lo + i * cell);
  heights[1] += delta;
  const H = (i: number, j: number) => heights[i * N + j], P = (i: number, j: number): V => [lo + j * cell, H(i, j), lo + i * cell];
  const normal = (a: V, b: V, c: V) => { let n = cross(sub(b, a), sub(c, a)); if (n[1] < 0) n = n.map((x) => -x); const l = len(n); return n.map((x) => x / l); };
  const n0 = normal(P(0, 0), P(0, 1), P(1, 1)), n1 = normal(P(0, 0), P(1, 1), P(1, 0));
  const h = (x: number, z: number) => {
    const fj = (x - lo) / cell, fi = (z - lo) / cell, j = Math.min(N - 2, Math.max(0, Math.floor(fj))), i = Math.min(N - 2, Math.max(0, Math.floor(fi)));
    const u = fj - j, v = fi - i;
    return u >= v ? H(i, j) + u * (H(i, j + 1) - H(i, j)) + v * (H(i + 1, j + 1) - H(i, j + 1)) : H(i, j) + v * (H(i + 1, j) - H(i, j)) + u * (H(i + 1, j + 1) - H(i + 1, j));
  };
  return { heights, size, lo, delta, n0, n1, h };
}
async function slabWorld(kind: Kind, angleDeg: number, opts: { cell?: number; place?: Place; extra?: Record<string, unknown> } = {}) {
  const cell = opts.cell ?? 2, place = opts.place ?? 'diagonal';
  const g = grid(kind, angleDeg, cell);
  const w = await World.create({ device: gpu, maxBodies: 4, dt: 1 / 60, iterations: 10, ...(opts.extra ?? {}) });
  const terrain = w.addHeightfield({ heights: g.heights, rows: N, columns: N, size: [g.size, g.size], friction: 0.6 })!;
  let q: V, centre: V;
  if (place === 'diagonal') {
    // #374's: the base plane's tilt (about x), then 20° about its normal; over the cell's centre
    const ax = Math.atan(TILT), qTilt: V = [Math.sin(ax / 2), 0, 0, Math.cos(ax / 2)];
    q = qm(axisAngle(qrot(qTilt, [0, 1, 0]), Math.PI / 9), qTilt);
    centre = [g.lo + cell / 2, 0, g.lo + cell / 2];
  } else {
    // Wholly on one triangle: its plane, 20° about its normal, at its incentre (half 0: (u, v) = (0.707, 0.293); half 1 mirrored)
    const n = place === 'raised' ? g.n0 : g.n1, qn = between([0, 1, 0], n);
    q = qm(axisAngle(n, Math.PI / 9), qn);
    const [u, v] = place === 'raised' ? [1 / Math.SQRT2, 1 - 1 / Math.SQRT2] : [1 - 1 / Math.SQRT2, 1 / Math.SQRT2];
    centre = [g.lo + u * cell, 0, g.lo + v * cell];
  }
  let lift = -Infinity;
  for (const [sx, sz] of [[-0.5, -0.3], [0.5, -0.3], [-0.5, 0.3], [0.5, 0.3], [0, 0]]) { const c = qrot(q, [sx, -0.05, sz]); lift = Math.max(lift, g.h(centre[0] + c[0], centre[2] + c[2]) - c[1]); }
  const slab = w.addBox({ size: [1, 0.1, 0.6], position: [centre[0], lift + 0.001, centre[2]], rotation: q as Quat, density: 500, friction: 0.6 })!;
  return { w, terrain, slab, g };
}
/** Steps 1..to (World.read() every 10 steps), every step's bodies and manifolds to `each`. */
async function run(w: World, to: number, each: (step: number, buf: Float32Array, ms: Mf[]) => void) {
  for (let step = 1; step <= to; step++) {
    w.step();
    if (step % 10 === 0) await w.read();
    const [buf, ms] = await Promise.all([w.solver.readBodies(), readFull(w)]);
    each(step, buf, ms);
  }
}
const windows = (at: V[], to: number) => { const out: number[] = []; for (let w0 = 0; w0 < to; w0 += 600) out.push(len(sub(at[w0 + 599], at[Math.max(0, w0 - 1)]))); return out; };

// ---- trace --------------------------------------------------------------------------------------------------------------

if (want('trace')) {
  const { w, terrain, slab, g } = await slabWorld('valley', 1.13);
  const T = terrain.index, S = slab.index, down: V = [0, -Math.sin(Math.atan(TILT)), Math.cos(Math.atan(TILT))];
  const at: V[] = [];
  const prev = new Map<number, { rA: V; rB: V; age: number }>();
  let load = 0, stuck = 0, fresh = 0, cone = 0, steps = 0, over10 = 0;
  const perKey = new Map<number, { ratio: number; n: number; dc0t: number; lastC0t: number; w: number }>();
  const mfNormals = new Map<string, number>();
  const lines: string[] = [];
  try {
    await run(w, 1800, (step, buf, ms) => {
      const p = posOf(buf, S), d = at.length ? sub(p, at[at.length - 1]) : [0, 0, 0];
      at.push(p);
      const mine = ms.filter((m) => (m.a === S && m.b === T) || (m.b === S && m.a === T));
      const next = new Map<number, { rA: V; rB: V; age: number }>();
      const rows: string[] = [];
      for (const m of mine) {
        const which = deg(m.n, g.n0) < 1e-3 ? 'half 0 (raised)' : deg(m.n, g.n1) < 1e-3 ? 'half 1' : 'neither';
        if (step > 600) { const k = `${which}: ${f(deg(m.n, g.n0), 4)}° from half 0, ${f(deg(m.n, g.n1), 4)}° from half 1, ${m.points.length} points`; mfNormals.set(k, (mfNormals.get(k) ?? 0) + 1); }
        for (const pt of m.points) {
          const old = prev.get(pt.key);
          const kept = !!old && old.rA.every((x, j) => x === pt.rA[j]) && old.rB.every((x, j) => x === pt.rB[j]);
          const age = kept ? old!.age + 1 : 0;
          next.set(pt.key, { rA: pt.rA, rB: pt.rB, age });
          const ln = Math.abs(pt.lam[0]), lt = Math.hypot(pt.lam[1], pt.lam[2]), ratio = ln > 0 ? lt / (m.mu * ln) : 0;
          if (step > 600 && ln > 0) {
            load += ln;
            if (pt.stick) stuck += ln;
            if (age === 0) fresh += ln;
            if (ratio >= 0.99) cone += ln;
            const r = perKey.get(pt.key) ?? perKey.set(pt.key, { ratio: 0, n: 0, dc0t: 0, lastC0t: NaN, w: 0 }).get(pt.key)!;
            r.ratio += ratio; r.n++; r.w += ln;
            if (Number.isFinite(r.lastC0t)) r.dc0t += pt.c0t - r.lastC0t;
            r.lastC0t = pt.c0t;
          }
          if (step >= 1200 && step <= 1230) rows.push(`[${triOf(pt.key)}/${featureOf(pt.key)} ${which.split(' ')[0] === 'half' ? which.slice(0, 6) : which} C0n ${mm(pt.c0n, 3)} mm λn ${f(ln, 1)} N ratio ${f(ratio, 3)} stick ${pt.stick ? 1 : 0} age ${age} |C0t| ${um(pt.c0t)} µm pen ${e(Math.max(pt.pen[1], pt.pen[2]))}]`);
        }
      }
      prev.clear();
      for (const [k, v] of next) prev.set(k, v);
      if (step > 600) { steps++; if (len(d) > 1e-5) over10++; }
      if (step >= 1200 && step <= 1230) lines.push(`    step ${step}: move ${um(len(d))} µm (downhill ${um(dot(d, down))}, across ${um(d[0])}); ${rows.join(' ')}`);
    });
    const win = windows(at, 1800);
    console.log(`trace, the valley at 1.13° (δ ${mm(g.delta, 1)} mm): |d| per window ${win.map((x) => mm(x)).join(', ')} mm (#374: 600-1,200 8.44, 1,200-1,800 7.81)`);
    console.log(`  over 600-1,800, load-weighted: stick bit ${pc(stuck, load)}, re-anchored (age 0) ${pc(fresh, load)}, at the cone ${pc(cone, load)}; steps moving more than 10 µm ${over10} of ${steps}; mean move ${um(len(sub(at[1799], at[599])) / 1200)} µm a step net`);
    for (const [k, r] of perKey) console.log(`  point ${triOf(k)}/${featureOf(k)}: steps loaded ${r.n}, mean λn ${f(r.w / r.n, 1)} N, mean ratio ${f(r.ratio / r.n, 3)}, |C0t| change ${um(r.dc0t / Math.max(1, r.n - 1), 2)} µm a step`);
    for (const [k, n] of mfNormals) console.log(`  manifold ${k}: ${n} steps`);
    console.log(`  the two triangles' normals: ${f(deg(g.n0, g.n1), 3)}° apart`);
    for (const x of lines) console.log(x);
  } finally {
    w.destroy();
  }
}

// ---- one ----------------------------------------------------------------------------------------------------------------

if (want('one')) {
  for (const place of ['raised', 'base'] as const) {
    const { w, slab, g } = await slabWorld('valley', 1.13, { cell: 4, place });
    const at: V[] = [];
    try {
      await run(w, 1800, (_, buf) => { at.push(posOf(buf, slab.index)); });
      console.log(`one, the slab wholly on the ${place === 'raised' ? 'raised triangle (half 0)' : 'base triangle (half 1)'} (4 m cells, δ ${mm(g.delta, 1)} mm, triangles ${f(deg(g.n0, g.n1), 3)}° apart): |d| per window ${windows(at, 1800).map((x) => mm(x)).join(', ')} mm`);
    } finally {
      w.destroy();
    }
  }
}

// ---- angles -------------------------------------------------------------------------------------------------------------

if (want('angles')) {
  for (const angle of [0.5, 1.13, 2, 4]) {
    const { w, terrain, slab, g } = await slabWorld('valley', angle);
    const at: V[] = [], c0: string[] = [];
    try {
      await run(w, 3000, (step, buf, ms) => {
        at.push(posOf(buf, slab.index));
        if (step % 600 === 0) {
          const pts = ms.filter((m) => (m.a === slab.index && m.b === terrain.index) || (m.b === slab.index && m.a === terrain.index)).flatMap((m) => m.points.filter((pt) => Math.abs(pt.lam[0]) > 0));
          c0.push(`${step}: ${pts.map((pt) => mm(pt.c0n, 3)).join('/')}`);
        }
      });
      const win = windows(at, 3000);
      console.log(`angles, the valley at ${angle}° (δ ${mm(g.delta, 1)} mm): |d| per window ${win.map((x) => mm(x)).join(', ')} mm; per 100 steps ${win.map((x) => mm(x / 6, 3)).join(', ')} mm; loaded points' C0_n (mm) at ${c0.join('; ')}`);
    } finally {
      w.destroy();
    }
  }
}

// ---- sbf (comparison, #372's branch only) -------------------------------------------------------------------------------

if (want('sbf')) {
  for (const on of [false, true]) for (const kind of ['coplanar', 'ridge', 'valley'] as const) {
    const { w, terrain, slab } = await slabWorld(kind, 1.13, { extra: on ? { stickByForce: true } : {} });
    const at: V[] = [];
    let load = 0, stuck = 0;
    try {
      await run(w, 1800, (step, buf, ms) => {
        at.push(posOf(buf, slab.index));
        if (step <= 600) return;
        for (const m of ms) if ((m.a === slab.index && m.b === terrain.index) || (m.b === slab.index && m.a === terrain.index)) for (const pt of m.points) { const l = Math.abs(pt.lam[0]); load += l; if (pt.stick) stuck += l; }
      });
      console.log(`sbf, ${kind}, ${on ? 'stickByForce' : 'default'}: |d| per window ${windows(at, 1800).map((x) => mm(x)).join(', ')} mm; over 600-1,800 the load with the stick bit ${pc(stuck, load)}`);
    } finally {
      w.destroy();
    }
  }
}

process.exit(0);
