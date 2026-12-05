// STE-3765, third slice: what keeps the compounds page's pour of 2,000 moving after step 600 (docs/FINDINGS.md
// 2026-12-05 "Static pile contacts at the friction limit", C: bodies moving up to 1 m in a 600-step window and kinetic
// energy samples up to 1.6 kJ through step 3,000). Measurement only: no solver change. Headless Dawn on the M4 Max only;
// poses, velocities and energies, no timings.
//
//   node --experimental-transform-types --no-warnings scripts/pour-unrest-probe.ts [shape] [arms] [ccd]
//
// Each part's predictions were written in this header before the part first ran (the commit that adds a part precedes
// its run); results and misses are in docs/FINDINGS.md 2026-12-05 "What keeps the pour moving".
//
// The scene: examples/compounds-scene.ts, the pour of 2,000 with its World options (dt 1/60, 10 iterations, sleep off,
// ccd off), all 2,000 added before the first step (the page adds 1,000 a frame for two frames, stepping after). The
// World reads its counters every 10 steps on its own, as on the page. This probe also calls World.read() every 10
// steps to step 600 and every step after it; the page never calls it, and read cadence decides when contact storage
// grows (scripts/spin-probe.ts), so these runs are the page's pour, not its exact trajectory.
//
// shape (questions 1 and 2), the default World; arms, the same with stepStartArms: true; ccd, with ccd: true
// (comparisons, not bounds). Each prints, per 600-step window over steps 600-3,000:
//   the compounds whose centre moved more than 10 mm and more than 100 mm from the window's start to its end;
//   the total kinetic energy (linear and rotational) per step: its median and largest, the largest over the median,
//     the steps above 10× the median, and the share of the window's summed energy in its top 1% of steps (events
//     against a steady level);
//   of the >10 mm movers, how many also moved >10 mm in the window before (the same bodies or not);
//   where the movers are at the window's end, from centres only: off the terrain (|x| or |z| beyond 64 m, or the
//     centre 1 m under the ground), at the rim (beyond 0.86 × 64 m, where the rim rises), alone (no other centre within
//     1.2 m), on the pile's surface (neighbours, none within 0.8 m across and 0.2 m above), in it (otherwise);
//   the steps contact storage held (World.contactStorage.heldSteps, as of the last readback).
// And over steps 601-3,000 the five compounds with the largest one-step kinetic energy gain, each traced from 3 steps
//   before that step to 3 after: speed, spin, kinetic and potential energy (m g y), height of the centre above the
//   ground, neighbours within 1.5 m; and over the event step the energy (kinetic + potential) of the body and of the
//   group of it and the compounds whose centres were within 1.5 m at the step's start (a proxy for the bodies it
//   touches; no contact buffer is read).
// Classes for an event (fixed before the run):
//   (a) a spin or energy-gain event of the STE-3762/STE-3760 kind: the group's energy rises over the event step by more
//       than 0.5 J and more than 1% of its kinetic energy before it, and the body's spin by more than 10 rad/s;
//   (b) an ordinary slide or roll: the group's energy does not rise by that much (it is conserved or lost; the body's
//       kinetic energy comes from potential, its own or a neighbour's);
//   (c) a body that left the ground or the scene: off the terrain, or its centre more than 1 m above the ground with
//       no neighbour within 1.5 m (in flight);
//   (d) something else: the energy rises but not with the spin (a gain without a spin jump).
// Predictions (stated before the run, 2026-12-05):
//   shape: few movers (under 30 compounds over 100 mm in each window from 1,200), not the same each window (under half
//     of a window's >10 mm movers also in the window before), the energy in isolated events (largest over median above
//     100 in every window, the top 1% of steps holding over half the summed energy), the movers on the pile's surface
//     or alone, none off the terrain. My guess for the five largest events: (a), spin-and-energy events of the
//     recorded kind (the 1.6 kJ sample is far above what a 10-40 kg compound gets by sliding down 2.5 m hills,
//     m g h ≤ 1 kJ at 40 kg, and it came as one sample), so this links to STE-3760/3762.
//   The alternative, a steady level of slow slides and rolls down the hills: largest over median under 10, over half
//     the movers the same bodies window after window, the events (b).
//   arms: if (a), the five largest gains lower than the default's and fewer steps above 10× the median; if (b), the
//     >100 mm counts within a factor 2 of the default's. ccd: as arms (ccd removes deep arrivals, STE-3760).

import { buildCompounds, COUNTS, groundHeight, groundHeights, pileLayout, worldOptions } from '../examples/compounds-scene.ts';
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

const G = 9.81, STEPS = 3000, FROM = 600, WIN = 600;
const HALF = 64, RIM = 0.86 * 64;
type V = number[];
/** Rotate v by the conjugate of the unit quaternion q ([x, y, z, w]): world to body frame. */
function rotInv(q: ArrayLike<number>, v: ArrayLike<number>): V {
  const [x, y, z, w] = [-q[0], -q[1], -q[2], q[3]], tx = 2 * (y * v[2] - z * v[1]), ty = 2 * (z * v[0] - x * v[2]), tz = 2 * (x * v[1] - y * v[0]);
  return [v[0] + w * tx + (y * tz - z * ty), v[1] + w * ty + (z * tx - x * tz), v[2] + w * tz + (x * ty - y * tx)];
}
const median = (xs: ArrayLike<number>) => { const s = Array.from(xs).sort((a, b) => a - b); return s.length ? s[s.length >> 1] : NaN; };

/** One step's state of every compound: position, velocity, spin, and kinetic and potential energy. */
class State {
  p: Float64Array; v: Float64Array; w: Float64Array; ke: Float64Array; pe: Float64Array;
  constructor(n: number) { this.p = new Float64Array(3 * n); this.v = new Float64Array(3 * n); this.w = new Float64Array(3 * n); this.ke = new Float64Array(n); this.pe = new Float64Array(n); }
}
function capture(pile: Body[], into: State) {
  pile.forEach((b, i) => {
    const comp = b.compound!, m = comp.mass, I = comp.moments;
    const p = b.position, v = b.velocity, w = b.angularVelocity, wb = rotInv(b.rotation, w);
    for (let k = 0; k < 3; k++) { into.p[3 * i + k] = p[k]; into.v[3 * i + k] = v[k]; into.w[3 * i + k] = w[k]; }
    into.ke[i] = 0.5 * m * (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]) + 0.5 * (I[0] * wb[0] * wb[0] + I[1] * wb[1] * wb[1] + I[2] * wb[2] * wb[2]);
    into.pe[i] = m * G * p[1];
  });
}
const len3 = (a: ArrayLike<number>, i: number) => Math.hypot(a[3 * i], a[3 * i + 1], a[3 * i + 2]);

/** Neighbour lists from centres (a uniform grid of `r` cells). */
function neighbours(p: Float64Array, n: number, r: number): number[][] {
  const cell = new Map<string, number[]>();
  const key = (x: number, y: number, z: number) => `${Math.floor(x / r)},${Math.floor(y / r)},${Math.floor(z / r)}`;
  for (let i = 0; i < n; i++) { const k = key(p[3 * i], p[3 * i + 1], p[3 * i + 2]); (cell.get(k) ?? cell.set(k, []).get(k)!).push(i); }
  const out: number[][] = [];
  for (let i = 0; i < n; i++) {
    const [cx, cy, cz] = [0, 1, 2].map((k) => Math.floor(p[3 * i + k] / r));
    const near: number[] = [];
    for (let a = -1; a <= 1; a++) for (let b = -1; b <= 1; b++) for (let c = -1; c <= 1; c++) {
      for (const j of cell.get(`${cx + a},${cy + b},${cz + c}`) ?? []) {
        if (j !== i && Math.hypot(p[3 * j] - p[3 * i], p[3 * j + 1] - p[3 * i + 1], p[3 * j + 2] - p[3 * i + 2]) <= r) near.push(j);
      }
    }
    out.push(near);
  }
  return out;
}
type Where = 'off the terrain' | 'rim' | 'alone' | 'surface' | 'in the pile';
function where(p: Float64Array, i: number, near: number[]): Where {
  const x = p[3 * i], y = p[3 * i + 1], z = p[3 * i + 2];
  if (Math.abs(x) > HALF || Math.abs(z) > HALF || y < groundHeight(x, z) - 1) return 'off the terrain';
  if (Math.max(Math.abs(x), Math.abs(z)) > RIM) return 'rim';
  if (near.length === 0) return 'alone';
  const above = near.some((j) => p[3 * j + 1] > y + 0.2 && Math.hypot(p[3 * j] - x, p[3 * j + 2] - z) < 0.8);
  return above ? 'in the pile' : 'surface';
}

/** An event: a compound's largest one-step kinetic energy gain, with its trace. */
type Event = { body: number; step: number; gain: number; trace: string[]; group: string; cls: string };

async function run(name: string, extra: Record<string, unknown>) {
  const count = COUNTS.start;
  const w = await World.create({ device: gpu, ...worldOptions(pileLayout(count)), ...extra });
  const scene = buildCompounds(w, count, groundHeights());
  scene.fill();
  const pile = scene.pile, kinds = scene.kinds, n = pile.length;
  const mass = pile.map((b) => b.compound!.mass);
  // A ring of the last 4 steps' states, and the per-step total kinetic energy from FROM
  const ring = Array.from({ length: 4 }, () => new State(n));
  const keTotal = new Float64Array(STEPS + 1);
  const windowStart = new Map<number, Float64Array>();
  const held = new Map<number, number | null>();
  // Per body, its largest one-step gain and that event's record (traces filled 3 steps after)
  const best: (Event | null)[] = new Array(n).fill(null);
  let pending: { ev: Event; until: number }[] = [];
  const traceLine = (s: State, i: number, step: number) => {
    const x = s.p[3 * i], y = s.p[3 * i + 1], z = s.p[3 * i + 2];
    return `    step ${step}: |v| ${len3(s.v, i).toFixed(3)} m/s, |ω| ${len3(s.w, i).toFixed(2)} rad/s, KE ${s.ke[i].toFixed(2)} J, PE ${s.pe[i].toFixed(2)} J, centre ${(y - groundHeight(x, z)).toFixed(3)} m above the ground at (${x.toFixed(2)}, ${z.toFixed(2)})`;
  };
  try {
    for (let step = 1; step <= STEPS; step++) {
      w.step();
      if (step < FROM && step % 10) continue;
      await w.read();
      const cur = ring[step % 4], prev = ring[(step + 3) % 4];
      capture(pile, cur);
      if (step >= FROM) keTotal[step] = cur.ke.reduce((a, b) => a + b, 0);
      if (step % WIN === 0) { windowStart.set(step, cur.p.slice()); held.set(step, w.contactStorage.heldSteps); }
      pending = pending.filter((x) => x.until >= step);
      for (const pnd of pending) pnd.ev.trace.push(traceLine(cur, pnd.ev.body, step));
      if (step <= FROM) continue;
      // Candidates: a gain above the body's best so far and above 1 J
      let near: number[][] | null = null;
      for (let i = 0; i < n; i++) {
        const gain = cur.ke[i] - prev.ke[i];
        if (gain <= 1 || (best[i] && gain <= best[i]!.gain)) continue;
        near ??= neighbours(prev.p, n, 1.5);
        const group = [i, ...near[i]];
        const e = (s: State, j: number) => s.ke[j] + s.pe[j];
        const before = group.reduce((a, j) => a + e(prev, j), 0), after = group.reduce((a, j) => a + e(cur, j), 0);
        const keBefore = group.reduce((a, j) => a + prev.ke[j], 0);
        const dw = len3(cur.w, i) - len3(prev.w, i), dE = after - before;
        const x = cur.p[3 * i], y = cur.p[3 * i + 1], z = cur.p[3 * i + 2];
        const off = Math.abs(x) > HALF || Math.abs(z) > HALF || y < groundHeight(x, z) - 1;
        const flying = near[i].length === 0 && y - groundHeight(x, z) > 1;
        const rises = dE > 0.5 && dE > 0.01 * keBefore;
        const cls = off || flying ? '(c) left the ground or the scene' : rises && dw > 10 ? '(a) spin and energy gain' : rises ? '(d) energy gain without a spin jump' : '(b) slide or roll';
        const ev: Event = {
          body: i, step, gain,
          group: `over the step: the body KE ${prev.ke[i].toFixed(2)} → ${cur.ke[i].toFixed(2)} J, PE ${(cur.pe[i] - prev.pe[i]).toFixed(2)} J, spin ${len3(prev.w, i).toFixed(2)} → ${len3(cur.w, i).toFixed(2)} rad/s; the group of ${group.length} (it and the compounds within 1.5 m): energy ${before.toFixed(2)} → ${after.toFixed(2)} J (${dE >= 0 ? '+' : ''}${dE.toFixed(2)} J, kinetic before ${keBefore.toFixed(2)} J)`,
          trace: [-3, -2, -1].filter((d) => step + d > FROM - 1 || d === -1).map((d) => traceLine(ring[(step + d + 4) % 4], i, step + d)).concat(traceLine(cur, i, step)),
          cls,
        };
        best[i] = ev;
        pending.push({ ev, until: step + 3 });
      }
    }
  } finally {
    w.destroy();
  }
  // Window table
  const last = ring[STEPS % 4];
  console.log(`${name}:`);
  let prevMovers = new Set<number>();
  for (let w0 = FROM; w0 < STEPS; w0 += WIN) {
    const a = windowStart.get(w0)!, b = w0 + WIN === STEPS ? last.p : windowStart.get(w0 + WIN)!;
    const moved = Array.from({ length: n }, (_, i) => Math.hypot(b[3 * i] - a[3 * i], b[3 * i + 1] - a[3 * i + 1], b[3 * i + 2] - a[3 * i + 2]));
    const m10 = new Set(moved.flatMap((d, i) => (d > 0.01 ? [i] : []))), m100 = moved.filter((d) => d > 0.1).length;
    const ke = keTotal.slice(w0 + 1, w0 + WIN + 1), med = median(ke), max = Math.max(...ke);
    const sorted = Array.from(ke).sort((x, y) => y - x), sum = sorted.reduce((x, y) => x + y, 0), top = sorted.slice(0, Math.ceil(ke.length / 100)).reduce((x, y) => x + y, 0);
    const near = neighbours(b, n, 1.2);
    const places = new Map<Where, number>();
    for (const i of m10) places.set(where(b, i, near[i]), (places.get(where(b, i, near[i])) ?? 0) + 1);
    const kindsOf = new Map<string, number>();
    for (const i of m10) kindsOf.set(kinds[i], (kindsOf.get(kinds[i]) ?? 0) + 1);
    const heldA = held.get(w0), heldB = held.get(w0 + WIN);
    console.log(`  ${w0}-${w0 + WIN}: moved > 10 mm ${m10.size}, > 100 mm ${m100} (largest ${(Math.max(...moved) * 1000).toFixed(1)} mm); KE per step median ${med.toExponential(2)} J, largest ${max.toExponential(2)} J (${(max / med).toFixed(0)}× the median), steps above 10× the median ${ke.filter((x) => x > 10 * med).length}, top 1% of steps ${((100 * top) / sum).toFixed(1)}% of the summed energy; > 10 mm movers also in the window before ${[...m10].filter((i) => prevMovers.has(i)).length}; where: ${[...places].map(([k, v]) => `${k} ${v}`).join(', ') || '-'}; kinds: ${[...kindsOf].map(([k, v]) => `${k} ${v}`).join(', ') || '-'}; held steps ${heldA !== null && heldA !== undefined && heldB !== null && heldB !== undefined ? heldB - heldA : 'n/a'}`);
    prevMovers = m10;
  }
  const events = best.filter((e): e is Event => e !== null).sort((x, y) => y.gain - x.gain).slice(0, 5);
  console.log(`  the five largest one-step kinetic energy gains after step ${FROM} (of ${best.filter(Boolean).length} compounds with a gain above 1 J):`);
  for (const ev of events) {
    console.log(`  body ${ev.body} (${kinds[ev.body]}, ${mass[ev.body].toFixed(1)} kg), step ${ev.step}, +${ev.gain.toFixed(2)} J: ${ev.cls}; ${ev.group}`);
    for (const t of ev.trace) console.log(t);
  }
}

if (want('shape')) await run('shape, default World', {});
if (want('arms')) await run('arms, stepStartArms: true', { stepStartArms: true });
if (want('ccd')) await run('ccd, ccd: true', { ccd: true });

process.exit(0);
