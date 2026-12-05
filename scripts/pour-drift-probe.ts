// STE-3765, fourth slice: the slow surface drift in the settled compound pour, and jack 628's one-step jump with ccd on
// (docs/FINDINGS.md 2026-12-05 "What keeps the pour moving"). Measurement only: no solver change. Headless Dawn on the
// M4 Max only; poses, velocities, contact records and energies, no timings.
//
//   node --experimental-transform-types --no-warnings scripts/pour-drift-probe.ts [drift] [jack] [small]
//
// Each part's candidates and predictions were written in this header before the part first ran (the commit that adds
// a part precedes its run); results and misses are in docs/FINDINGS.md 2026-12-05 "The pour's surface drift".
//
// The scene, as scripts/pour-unrest-probe.ts: the compounds page's pour of 2,000 with its World options (dt 1/60, 10
// iterations, sleep off), all added before the first step; World.read() every 10 steps (#360 found the read cadence
// leaves this pour's trajectory unchanged to 0.1 mm).
//
// drift (question 1): the default World, steps 1-6,000. Positions every 10 steps; at every 600th step the contact list
//   (each compound's mean contact normal onto it, weighted by |λ_n|, its contacts and how many end at the cone with the
//   stick bit set); velocities every step over 2,401-3,000. Per 600-step window from 600 to 6,000:
//     the compounds moving more than 1 mm and more than 10 mm (window start to end), the largest, the movers' median;
//     for the >10 mm movers (with a contact at the window's start): the median of d·n/|d| (n the mean contact normal
//       at the start, onto the body: negative is into the support), of d·t/|d| (t the local downhill, gravity's part
//       along the contact plane: positive is downhill), of d_y/|d|; the share with |d·n| > 0.7|d|, with d·t > 0.7|d|,
//       with d_y < −0.7|d|;
//     decay within the window: the median of |d| over its second half against its first;
//     decay across windows: for movers in both, the median of |d| in this window against the window before;
//     where they are (surface, in the pile, alone, rim, off the terrain; from centres, as pour-unrest), against the
//       population; their kinds against the population;
//     the share of their contacts at the cone with the stick bit set, against the non-movers';
//   and, over 2,401-3,000 only, slips: per mover the path Σ|v|dt and the share of it in its top 5% of steps (30).
//   Candidates and what each predicts (stated before the run, 2026-12-05):
//     (a) margin approach (#357): along the contact normal into the support, |d·n| > 0.7|d| for most movers, d·n < 0;
//       decaying as 0.99^k from a disturbance: second half against first under 0.2, window against window under 0.2.
//     (b) the friction build-up of #359 releasing: tangential (|d·n| under 0.5|d| for most), in slips: the top 5% of
//       steps over half the path for most movers; movers' contacts at the cone with the stick bit set more often than
//       non-movers'; not decaying (window against window 0.5-2); direction not reliably downhill.
//     (c) downhill creep: tangential and downhill (d·t > 0.7|d| for most), steady: the top 5% of steps under 20% of
//       the path, second half against first and window against window 0.5-2.
//     (d) compaction under load: downward (d_y < −0.7|d| for most), decaying (window against window under 0.5), the
//       movers inside the pile at least as often as the population is.
//   Rest: the pile is at rest in a window if no compound moves more than 1 mm in it.
//   My guess: (c), steady creep: the same bodies moved 10-100 mm in each of #360's four windows without falling off,
//   which a 1% a step approach (a) cannot do, and their energy stayed under 1 J.
//
// jack (question 2): the same pour with ccd: true (as #360's `ccd` run: read every 10 steps to 600, every step after),
//   to step 2,100; over steps 2,090-2,098 per step: jack 628's speed, spin, kinetic and potential energy and height;
//   its contacts read from the step's buffers (partner, normal onto the jack, C0, λ_n, |λ_t|, the key's CCD impact
//   bit 2^30 and stick bit), each partner's speed, spin and kinetic energy; and over each step the energy (kinetic +
//   potential) of the jack and its partners. Check: step 2,095 reproduces #360 (the jack from about 0 to 81.98 J), or
//   the part reports the mismatch and stops. Then the same with ccdTurnCompounds: true as a comparison (its trajectory
//   may part from the first run's before 2,095; reported either way), and in both runs the compounds that gained more
//   than 50 J in one step over 601-3,000.
//   Candidates (stated before the run):
//     the turn check's push: the turn check pushes boxes and hulls (not compounds, without ccdTurnCompounds) out of
//       fixed bodies' contact planes after the solve, so a jack's own jump cannot come from it by default; a push on a
//       box or hull partner could only reach it through a contact. Predicts a partner that is not a compound.
//     a speculative point: a CCD contact (impact bit set) on the jack or a partner with a large λ at 2,095.
//     a struck jack: a dynamic partner arriving fast (discrete contact, no CCD between two dynamic bodies), the pair's
//       energy about conserved or lost over the step.
//     something else: the pair's energy rising with none of the above.
//   My guess: a speculative point (ccd changes the pour only through its CCD contacts and the jack's jump appeared
//   only with ccd on), the pair gaining energy over the step.
//
// small (question 1's smallest scene, added 2026-12-05 after drift's run, which found steady downhill creep, (c)): single
//   bodies, far apart, on a fixed 40 × 1 × 40 box plane turned θ about z, and on a flat 64 m heightfield (129² samples)
//   tilted θ by its heights; θ 6°, 12° (the movers' median path, d_y/|d| = −0.21) and 17°; each surface μ 0.6. Bodies,
//   each placed 1 mm above the surface turned with it: a plain 0.3 m box (density 500), a compound of that one box,
//   and the pour's table, chair, L-block and jack (density 500, μ 0.6, as the pour). World defaults, dt 1/60, 10
//   iterations, sleep off. Readout per body: the move downhill and along the normal over steps 600-1,200, 1,200-1,800
//   and 1,800-2,400 (mm), and over 1,800-2,400 against 600-1,200.
//   Creep: downhill at least 1 mm in each window and the last against the first 0.5-2.
//   Predictions (stated before the run): #357's box on a 20° box plane moved 0.01 mm along it, so the plain box on the
//   box plane does not creep (under 0.1 mm a window) at any θ. My guess: the creep is the heightfield's (the
//   geometry path's contacts), not the compounds': every body creeps on the heightfield at 12°, 5-20 mm a window
//   (the pour's movers: median 12.4-13.6 mm), more at 17° than at 6°, and none on the box plane. The alternative,
//   compound-specific: the compounds creep on both surfaces and the plain box on neither.

import { buildCompounds, COUNTS, groundHeight, groundHeights, pileLayout, worldOptions } from '../examples/compounds-scene.ts';
import { B_ANGVEL, B_MOMENT, B_POS, B_ROT, B_SIZE, B_VEL, BODY_FLOATS, CONTACT_WORDS, K_LAM, K_RA, K_RB, M_GEO, MANIFOLD_WORDS } from '../src/avbd3d/gpu/layout.ts';
import { CCD_IMPACT_BIT } from '../src/avbd3d/gpu/wgsl-ccd.ts';
import { World } from '../src/lib/index.ts';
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

const G = 9.81, MU = 0.6, CONE = 0.999, WIN = 600, HALF = 64, RIM = 0.86 * 64;
type V = number[];
const dot = (a: ArrayLike<number>, b: ArrayLike<number>) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const median = (xs: number[]) => { const s = [...xs].sort((a, b) => a - b); return s.length ? s[s.length >> 1] : NaN; };
const pct = (k: number, n: number) => (n ? `${((100 * k) / n).toFixed(0)}%` : '-');
const f = (x: number, d = 2) => (Number.isFinite(x) ? x.toFixed(d) : String(x));
function qrot(q: ArrayLike<number>, v: ArrayLike<number>): V {
  const [x, y, z, w] = [q[0], q[1], q[2], q[3]], tx = 2 * (y * v[2] - z * v[1]), ty = 2 * (z * v[0] - x * v[2]), tz = 2 * (x * v[1] - y * v[0]);
  return [v[0] + w * tx + (y * tz - z * ty), v[1] + w * ty + (z * tx - x * tz), v[2] + w * tz + (x * ty - y * tx)];
}
const qinv = (q: ArrayLike<number>) => [-q[0], -q[1], -q[2], q[3]];

async function pour(extra: Record<string, unknown>) {
  const w = await World.create({ device: gpu, ...worldOptions(pileLayout(COUNTS.start)), ...extra });
  const scene = buildCompounds(w, COUNTS.start, groundHeights());
  scene.fill();
  return { w, pile: scene.pile, kinds: scene.kinds };
}

/** From centres: off the terrain, rim, alone (no centre within 1.2 m), surface (none within 0.8 m across and 0.2 m above), in the pile. */
function whereAll(p: Float32Array, n: number): string[] {
  const r = 1.2, cell = new Map<string, number[]>();
  const key = (x: number, y: number, z: number) => `${Math.floor(x / r)},${Math.floor(y / r)},${Math.floor(z / r)}`;
  for (let i = 0; i < n; i++) { const k = key(p[3 * i], p[3 * i + 1], p[3 * i + 2]); (cell.get(k) ?? cell.set(k, []).get(k)!).push(i); }
  const out: string[] = [];
  for (let i = 0; i < n; i++) {
    const x = p[3 * i], y = p[3 * i + 1], z = p[3 * i + 2];
    if (Math.abs(x) > HALF || Math.abs(z) > HALF || y < groundHeight(x, z) - 1) { out.push('off the terrain'); continue; }
    if (Math.max(Math.abs(x), Math.abs(z)) > RIM) { out.push('rim'); continue; }
    const near: number[] = [];
    const [cx, cy, cz] = [x, y, z].map((c) => Math.floor(c / r));
    for (let a = -1; a <= 1; a++) for (let b = -1; b <= 1; b++) for (let c = -1; c <= 1; c++) for (const j of cell.get(`${cx + a},${cy + b},${cz + c}`) ?? []) {
      if (j !== i && Math.hypot(p[3 * j] - x, p[3 * j + 1] - y, p[3 * j + 2] - z) <= r) near.push(j);
    }
    if (!near.length) out.push('alone');
    else out.push(near.some((j) => p[3 * j + 1] > y + 0.2 && Math.hypot(p[3 * j] - x, p[3 * j + 2] - z) < 0.8) ? 'in the pile' : 'surface');
  }
  return out;
}
const tally = (xs: string[]) => { const m = new Map<string, number>(); for (const x of xs) m.set(x, (m.get(x) ?? 0) + 1); return m; };
const showTally = (m: Map<string, number>, n: number) => [...m].sort().map(([k, v]) => `${k} ${v} (${pct(v, n)})`).join(', ');

// ---- drift ------------------------------------------------------------------------------------------------------------

if (want('drift')) {
  const STEPS = 6000, V0 = 2400, V1 = 3000;
  const { w, pile, kinds } = await pour({});
  const n = pile.length, slotOf = pile.map((b) => b.index), pileIndex = new Map(slotOf.map((s, i) => [s, i]));
  const pos = new Map<number, Float32Array>();
  const normals = new Map<number, (V | null)[]>(), cone = new Map<number, { atCone: number; all: number }[]>();
  const vel: Float32Array[] = [];
  try {
    for (let step = 1; step <= STEPS; step++) {
      w.step();
      const everyStep = step > V0 && step <= V1;
      if (step % 10 && !everyStep) continue;
      await w.read();
      if (step % 10 === 0) { const p = new Float32Array(3 * n); pile.forEach((b, i) => p.set(b.position, 3 * i)); pos.set(step, p); }
      if (everyStep) { const v = new Float32Array(3 * n); pile.forEach((b, i) => v.set(b.velocity, 3 * i)); vel.push(v); }
      if (step % WIN === 0) {
        const sum: V[] = Array.from({ length: n }, () => [0, 0, 0]);
        const counts = Array.from({ length: n }, () => ({ atCone: 0, all: 0 }));
        for (const c of await w.solver.readContactList()) {
          const t = Math.hypot(c.lam[1], c.lam[2]), at = c.stick && t > 0 && t >= Math.fround(CONE) * MU * Math.abs(c.lam[0]);
          for (const [slot, sign] of [[c.a, 1], [c.b, -1]] as const) {
            const i = pileIndex.get(slot);
            if (i === undefined) continue;
            const wgt = Math.abs(c.lam[0]);
            for (let k = 0; k < 3; k++) sum[i][k] += sign * wgt * c.normal[k];
            counts[i].all++;
            if (at) counts[i].atCone++;
          }
        }
        normals.set(step, sum.map((s) => { const l = Math.hypot(...s); return l > 0 ? s.map((x) => x / l) : null; }));
        cone.set(step, counts);
      }
    }
  } finally {
    w.destroy();
  }
  const kindsPop = tally(kinds);
  console.log(`drift, default World, the pour of 2,000, steps 600-6,000 (population: ${showTally(kindsPop, n)})`);
  let prevD: number[] | null = null;
  for (let w0 = WIN; w0 < STEPS; w0 += WIN) {
    const a = pos.get(w0)!, m = pos.get(w0 + WIN / 2)!, b = pos.get(w0 + WIN)!;
    const d = (i: number, p: Float32Array, q: Float32Array) => [q[3 * i] - p[3 * i], q[3 * i + 1] - p[3 * i + 1], q[3 * i + 2] - p[3 * i + 2]];
    const D = Array.from({ length: n }, (_, i) => Math.hypot(...d(i, a, b)));
    const movers = D.flatMap((x, i) => (x > 0.01 ? [i] : []));
    const nrm = normals.get(w0)!;
    const withN = movers.filter((i) => nrm[i]);
    const comp = withN.map((i) => {
      const v = d(i, a, b), l = Math.hypot(...v), nn = nrm[i]!;
      const g = [0, -1, 0], gt = g.map((x, k) => x - dot(g, nn) * nn[k]), gl = Math.hypot(...gt);
      return { n: dot(v, nn) / l, t: gl > 1e-9 ? dot(v, gt) / gl / l : 0, y: v[1] / l };
    });
    const halves = movers.map((i) => Math.hypot(...d(i, m, b)) / Math.max(Math.hypot(...d(i, a, m)), 1e-9));
    const both = prevD ? movers.filter((i) => prevD![i] > 0.01) : [];
    const places = whereAll(a, n), cnt = cone.get(w0)!;
    const coneShare = (ids: number[]) => { const s = ids.reduce((x, i) => ({ at: x.at + cnt[i].atCone, all: x.all + cnt[i].all }), { at: 0, all: 0 }); return pct(s.at, s.all); };
    const others = D.flatMap((x, i) => (x <= 0.01 ? [i] : []));
    console.log(`  ${w0}-${w0 + WIN}: > 1 mm ${D.filter((x) => x > 0.001).length}, > 10 mm ${movers.length}, largest ${f(Math.max(...D) * 1000, 1)} mm, movers' median ${f(median(movers.map((i) => D[i])) * 1000, 1)} mm`);
    if (!movers.length) { prevD = D; continue; }
    console.log(`    direction (${withN.length} with a contact): median d·n/|d| ${f(median(comp.map((c) => c.n)))}, d·t/|d| ${f(median(comp.map((c) => c.t)))}, d_y/|d| ${f(median(comp.map((c) => c.y)))}; |d·n| > 0.7|d| ${pct(comp.filter((c) => Math.abs(c.n) > 0.7).length, comp.length)}, d·t > 0.7|d| ${pct(comp.filter((c) => c.t > 0.7).length, comp.length)}, d_y < −0.7|d| ${pct(comp.filter((c) => c.y < -0.7).length, comp.length)}`);
    console.log(`    decay: second half / first, median ${f(median(halves))}; this window / the one before for the ${both.length} in both, median ${both.length ? f(median(both.map((i) => D[i] / prevD![i]))) : '-'}`);
    console.log(`    where: ${showTally(tally(movers.map((i) => places[i])), movers.length)}; population ${showTally(tally(places), n)}`);
    console.log(`    kinds: ${showTally(tally(movers.map((i) => kinds[i])), movers.length)}; contacts at the cone with the stick bit: movers ${coneShare(movers)}, the rest ${coneShare(others)}`);
    if (w0 === V0) {
      const shares = movers.map((i) => {
        const s = vel.map((v) => Math.hypot(v[3 * i], v[3 * i + 1], v[3 * i + 2]) / 60).sort((x, y) => y - x), path = s.reduce((x, y) => x + y, 0);
        return { path, top: s.slice(0, 30).reduce((x, y) => x + y, 0) / (path || 1) };
      });
      console.log(`    slips (steps 2,401-3,000): median path ${f(median(shares.map((s) => s.path)) * 1000, 1)} mm against a median displacement ${f(median(movers.map((i) => D[i])) * 1000, 1)} mm; top 5% of steps' share of the path, median ${f(median(shares.map((s) => s.top)))}; over half in ${pct(shares.filter((s) => s.top > 0.5).length, shares.length)}, under 20% in ${pct(shares.filter((s) => s.top < 0.2).length, shares.length)}`);
    }
    prevD = D;
  }
}

// ---- jack -------------------------------------------------------------------------------------------------------------

interface Internals { read(b: GPUBuffer, size: number, offset?: number): Promise<ArrayBuffer>; storage: { parity: number; manifoldBuffers: GPUBuffer[]; contactBuffers: GPUBuffer[] }; manifoldCapacity: number; contactCapacity: number }
/** Slot i's state from the body buffer. */
function state(b: Float32Array, i: number) {
  const o = i * BODY_FLOATS, m = b[o + B_SIZE + 3];
  const q = [...b.subarray(o + B_ROT, o + B_ROT + 4)], v = [...b.subarray(o + B_VEL, o + B_VEL + 3)], w = [...b.subarray(o + B_ANGVEL, o + B_ANGVEL + 3)];
  const moments = [...b.subarray(o + B_MOMENT, o + B_MOMENT + 3)], local = qrot(qinv(q), w);
  const ke = 0.5 * m * dot(v, v) + 0.5 * local.reduce((a, x, k) => a + moments[k] * x * x, 0);
  const y = b[o + B_POS + 1];
  return { m, v, w, ke, pe: m * G * y, y, x: b[o + B_POS], z: b[o + B_POS + 2] };
}
/** The last step's manifolds touching slot i (spin-probe's contactsOf): partner, normal onto i, per point C0, λ and key. */
async function contactsOf(world: World, i: number) {
  const s = world.solver as unknown as Internals;
  const c = await world.solver.readCounters();
  const pairs = Math.min(c.manifolds, s.manifoldCapacity), points = Math.min(c.contacts, s.contactCapacity);
  const last = 1 - s.storage.parity;
  const [mw, cw] = await Promise.all([s.read(s.storage.manifoldBuffers[last], Math.max(1, pairs) * MANIFOLD_WORDS * 4), s.read(s.storage.contactBuffers[last], Math.max(1, points) * CONTACT_WORDS * 4)]);
  const mu = new Uint32Array(mw), mf = new Float32Array(mw), cf = new Float32Array(cw), cu = new Uint32Array(cw);
  const out: { other: number; n: V; c0: number[]; lam: V[]; key: number[] }[] = [];
  for (let m = 0; m < pairs; m++) {
    const o = m * MANIFOLD_WORDS;
    if (mu[o] !== i && mu[o + 1] !== i) continue;
    const isA = mu[o] === i;
    const n = [...mf.subarray(o + M_GEO, o + M_GEO + 3)].map((x) => (isA ? x : -x));
    const c0: number[] = [], lam: V[] = [], key: number[] = [];
    for (let k = mu[o + 2]; k < mu[o + 2] + (mu[o + 3] & 15) && k < points; k++) {
      const wd = k * CONTACT_WORDS;
      c0.push(cf[wd + K_RB + 3]);
      lam.push([...cf.subarray(wd + K_LAM, wd + K_LAM + 3)]);
      key.push(cu[wd + K_RA + 3]);
    }
    out.push({ other: isA ? mu[o + 1] : mu[o], n, c0, lam, key });
  }
  return out;
}

async function jackRun(name: string, extra: Record<string, unknown>) {
  const JACK = 628, T0 = 2090, T1 = 2098, END = 3000;
  const { w, pile, kinds } = await pour(extra);
  const slot = pile[JACK].index, kindOf = new Map(pile.map((b, i) => [b.index, `${kinds[i]} ${i}`]));
  const best = new Map<number, { gain: number; step: number }>();
  let prevKe: Float64Array | null = null;
  let prevBodies: Float32Array | null = null;
  let reproduced = true;
  console.log(`${name}: jack ${JACK} (slot ${slot}, ${kinds[JACK]})`);
  try {
    for (let step = 1; step <= END; step++) {
      w.step();
      if (step < 600 && step % 10) continue;
      await w.read();
      if (step > 600) {
        const ke = new Float64Array(pile.length);
        pile.forEach((b, i) => {
          const c = b.compound!, v = b.velocity, wl = qrot(qinv(b.rotation), b.angularVelocity);
          ke[i] = 0.5 * c.mass * dot(v, v) + 0.5 * (c.moments[0] * wl[0] ** 2 + c.moments[1] * wl[1] ** 2 + c.moments[2] * wl[2] ** 2);
          if (prevKe && ke[i] - prevKe[i] > 50 && ke[i] - prevKe[i] > (best.get(i)?.gain ?? 0)) best.set(i, { gain: ke[i] - prevKe[i], step });
        });
        prevKe = ke;
      }
      if (step < T0 - 1 || step > T1) continue;
      const bodies = await w.solver.readBodies();
      const j = state(bodies, slot);
      if (step === T0 - 1) { prevBodies = bodies; continue; }
      const cs = await contactsOf(w, slot);
      const partners = [...new Set(cs.map((c) => c.other))].filter((o) => kindOf.has(o));
      const group = (b: Float32Array) => [slot, ...partners].reduce((a, s) => a + state(b, s).ke + state(b, s).pe, 0);
      const dE = group(bodies) - group(prevBodies!);
      console.log(`  step ${step}: jack |v| ${f(Math.hypot(...j.v), 3)} m/s, |ω| ${f(Math.hypot(...j.w))} rad/s, KE ${f(j.ke)} J, PE ${f(j.pe)} J, centre ${f(j.y - groundHeight(j.x, j.z), 3)} m above the ground; it and its ${partners.length} compound partners: energy over the step ${dE >= 0 ? '+' : ''}${f(dE)} J`);
      for (const c of cs) {
        const p = kindOf.has(c.other) ? state(bodies, c.other) : null;
        const ccd = c.key.filter((k) => (k & CCD_IMPACT_BIT) !== 0).length, stick = c.key.filter((k) => (k >>> 31) !== 0).length;
        console.log(`    ${p ? `${kindOf.get(c.other)} (|v| ${f(Math.hypot(...p.v), 3)}, |ω| ${f(Math.hypot(...p.w))}, KE ${f(p.ke)} J)` : `slot ${c.other} (not a compound: the terrain)`}: n onto the jack (${c.n.map((x) => f(x, 3)).join(', ')}); C0 [${c.c0.map((x) => f(x, 4)).join(' ')}]; λ_n [${c.lam.map((l) => f(l[0], 1)).join(' ')}]; |λ_t| [${c.lam.map((l) => f(Math.hypot(l[1], l[2]), 1)).join(' ')}]; CCD impact bit on ${ccd} of ${c.key.length}, stick ${stick}`);
      }
      if (step === 2095 && !extra.ccdTurnCompounds && Math.abs(j.ke - 81.98) > 0.01) {
        reproduced = false;
        console.log(`  STOP: step 2,095 does not reproduce #360 (jack KE ${f(j.ke)} J against 81.98)`);
        break;
      }
      prevBodies = bodies;
    }
  } finally {
    w.destroy();
  }
  if (reproduced) console.log(`  compounds gaining more than 50 J in one step over 601-${END}: ${[...best].sort((x, y) => y[1].gain - x[1].gain).map(([i, e]) => `${kinds[i]} ${i} +${f(e.gain, 1)} J at ${e.step}`).join('; ') || 'none'}`);
  return reproduced;
}

if (want('jack')) {
  if (await jackRun('jack, ccd: true', { ccd: true })) await jackRun('jack, ccd: true and ccdTurnCompounds: true (comparison)', { ccd: true, ccdTurnCompounds: true });
}

// ---- small ------------------------------------------------------------------------------------------------------------

if (want('small')) {
  const { KINDS } = await import('../examples/compounds-scene.ts');
  type Spec = { name: string; lowest: number; add: (w: World, position: [number, number, number], rotation: [number, number, number, number]) => { position: ArrayLike<number> } | null };
  const box = { shape: 'box' as const, size: [0.3, 0.3, 0.3] as [number, number, number] };
  const specs: Spec[] = [
    { name: 'plain box', lowest: 0.15, add: (w, position, rotation) => w.addBox({ size: [0.3, 0.3, 0.3], position, rotation, density: 500, friction: MU }) },
    { name: 'one-box compound', lowest: 0.15, add: (w, position, rotation) => w.addCompound({ parts: [box], position, rotation, density: 500, friction: MU }) },
    { name: 'table', lowest: 0, add: (w, position, rotation) => w.addCompound({ parts: [...KINDS.table], position, rotation, density: 500, friction: MU }) },
    { name: 'chair', lowest: 0, add: (w, position, rotation) => w.addCompound({ parts: [...KINDS.chair], position, rotation, density: 500, friction: MU }) },
    { name: 'L-block', lowest: 0.1, add: (w, position, rotation) => w.addCompound({ parts: [...KINDS.lBlock], position, rotation, density: 500, friction: MU }) },
    { name: 'jack', lowest: 0.245, add: (w, position, rotation) => w.addCompound({ parts: [...KINDS.jack], position, rotation, density: 500, friction: MU }) },
  ];
  for (const surface of ['box plane', 'heightfield'] as const) {
    for (const deg of [6, 12, 17]) {
      const th = (deg * Math.PI) / 180;
      const w = await World.create({ device: gpu, maxBodies: 16, sleep: false, dt: 1 / 60, iterations: 10, gravity: [0, -G, 0] });
      try {
        // Box plane turned +θ about z: up (−sin, cos, 0), downhill (−cos, −sin, 0). Heightfield y = −x tan θ: up (sin, cos, 0), downhill (cos, −sin, 0).
        const s = surface === 'box plane' ? -1 : 1;
        const up = [s * Math.sin(th), Math.cos(th), 0], down = [s * Math.cos(th), -Math.sin(th), 0];
        const rot: [number, number, number, number] = [0, 0, Math.sin((-s * th) / 2), Math.cos((-s * th) / 2)];
        let top: (x: number) => number;
        if (surface === 'box plane') {
          w.addBox({ size: [40, 1, 40], position: [0, 0, 0], rotation: [0, 0, Math.sin(th / 2), Math.cos(th / 2)], fixed: true, friction: MU });
          top = () => 0.5;
        } else {
          const n = 129, size = 64, heights = new Float32Array(n * n);
          for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) heights[i * n + j] = -((j / (n - 1) - 0.5) * size) * Math.tan(th);
          w.addHeightfield({ heights, rows: n, columns: n, size: [size, size], friction: MU });
          top = (x) => -x * Math.tan(th) * Math.cos(th);
        }
        const bodies = specs.map((sp, k) => {
          const z = (k - 2.5) * 4;
          // A point on the surface (the plane through the origin along `up`, offset `top` along it), then lowest + 1 mm out
          const base = surface === 'box plane' ? up.map((u) => u * top(0)) : [0, 0, 0];
          const p = [0, 1, 2].map((i) => base[i] + up[i] * (sp.lowest + 0.001) + (i === 2 ? z : 0)) as [number, number, number];
          return sp.add(w, p, rot);
        });
        const at = new Map<number, V[]>();
        for (let step = 1; step <= 2400; step++) {
          w.step();
          if (step % 600 === 0) { await w.read(); at.set(step, bodies.map((b) => Array.from(b!.position))); }
        }
        console.log(`small, ${surface}, ${deg}°:`);
        specs.forEach((sp, k) => {
          const win = [600, 1200, 1800].map((w0) => { const d = [0, 1, 2].map((i) => at.get(w0 + 600)![k][i] - at.get(w0)![k][i]); return { down: dot(d, down) * 1000, normal: dot(d, up) * 1000 }; });
          console.log(`  ${sp.name}: downhill ${win.map((x) => f(x.down, 3)).join(', ')} mm, along the normal ${win.map((x) => f(x.normal, 3)).join(', ')} mm (600-1,200, 1,200-1,800, 1,800-2,400); last against first ${f(win[2].down / win[0].down)}`);
        });
      } finally {
        w.destroy();
      }
    }
  }
}

process.exit(0);
