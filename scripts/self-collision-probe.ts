// STE-3728 probe (not a bench; docs/FINDINGS.md "The cloth pile at 60 Hz"): why the pile at 60 Hz ends with
// self-colliding pairs closer than r and stacked low. Runs the pile (examples/cloth-pile-scene.ts) and records every
// non-excluded pair closer than r at each read: when it first went under r, how long it stayed, how close it got; the
// pairs that first go deeper than r / 2, with their distance at the previous read (read every step: the step's start;
// at 2r or more no contact could exist that step, since particles pair only when they overlap); the median height over
// the box (pileOverBox) every 0.5 s; at the end, the closest pairs with their contacts, and held and overflowed steps.
//
// Options: --hz and --iterations (default 60 and 20, the issue's), --seconds (10), --read-every k (steps between reads;
// 1 by default; scripts/cloth-pile.ts reads every 30 frames), --yield (let the event loop turn after every step, as a
// page's animation frame does: the World's storage readbacks resolve only then), --guard rewind|off
// (contactOverflowGuard), --param name=value (a solver parameter, e.g. alpha=0.95), --switch hz,iterations,seconds
// (change the rate and iterations at that time: land at one, rest at the other; reads every 0.5 s then).
//
// Run: node --experimental-transform-types --no-warnings scripts/self-collision-probe.ts [sheets] [--hz n] [--iterations n] [--seconds s] [--read-every k] [--guard rewind|off] [--yield] [--param name=value ...] [--switch hz,iterations,seconds] [--json <file>]
import { writeFileSync } from 'node:fs';
import { buildClothPile, pileOverBox, worldOptions } from '../examples/cloth-pile-scene.ts';
import { World, type Cloth } from '../src/lib/index.ts';
import { device, skip } from '../tests-gpu/device.ts';

if (!device) {
  console.log(`skipped: ${skip}`);
  process.exit(0);
}
const gpu: GPUDevice = device;
const args = process.argv.slice(2);
const option = (name: string): string | null => {
  const at = args.indexOf(name);
  return at >= 0 ? args.splice(at, 2)[1] : null;
};
const jsonPath = option('--json');
const HZ = Number(option('--hz') ?? 60);
const ITERATIONS = Number(option('--iterations') ?? 20);
const SECONDS = Number(option('--seconds') ?? 10);
const READ_EVERY = Number(option('--read-every') ?? 1);
const guardArg = option('--guard');
const GUARD = guardArg === 'rewind' ? 'rewind' as const : guardArg === 'off' ? false : null;
const yieldAt = args.indexOf('--yield');
const YIELD = yieldAt >= 0 && args.splice(yieldAt, 1).length > 0;
// --switch <hz>,<iterations>,<seconds>: change the World's rate and iterations at that time (landing at one, resting at the other)
const switchArg = option('--switch');
const S = Number(args[0] ?? 32);

/** Every non-excluded pair closer than `under`, as [global i, global j, distance]. */
function pairsUnder(sheets: readonly Cloth[], under: number, excluded: Set<number>[], n: number): Array<[number, number, number]> {
  const pos = new Float32Array(sheets.length * n * 3);
  sheets.forEach((c, s) => pos.set(c.set.positions, s * n * 3));
  const cell = under;
  const grid = new Map<number, number[]>();
  const key = (x: number, y: number, z: number) => ((x + 512) * 1024 + (y + 512)) * 1024 + (z + 512);
  const total = pos.length / 3;
  const cx = new Int32Array(total), cy = new Int32Array(total), cz = new Int32Array(total);
  for (let i = 0; i < total; i++) {
    cx[i] = Math.floor(pos[3 * i] / cell); cy[i] = Math.floor(pos[3 * i + 1] / cell); cz[i] = Math.floor(pos[3 * i + 2] / cell);
    const k = key(cx[i], cy[i], cz[i]);
    const list = grid.get(k);
    if (list) list.push(i); else grid.set(k, [i]);
  }
  const out: Array<[number, number, number]> = [];
  for (let i = 0; i < total; i++) {
    for (let dx = -1; dx <= 1; dx++) for (let dy = -1; dy <= 1; dy++) for (let dz = -1; dz <= 1; dz++) {
      for (const j of grid.get(key(cx[i] + dx, cy[i] + dy, cz[i] + dz)) ?? []) {
        if (j <= i) continue;
        const si = Math.floor(i / n), sj = Math.floor(j / n);
        if (si === sj && excluded[si].has((i % n) * n + (j % n))) continue;
        const d = Math.hypot(pos[3 * i] - pos[3 * j], pos[3 * i + 1] - pos[3 * j + 1], pos[3 * i + 2] - pos[3 * j + 2]);
        if (d < under) out.push([i, j, d]);
      }
    }
  }
  return out;
}

const world = await World.create({ device: gpu, ...worldOptions(S), dt: 1 / HZ, iterations: ITERATIONS, ...(GUARD !== null ? { contactOverflowGuard: GUARD } : {}) });
// --param name=value (repeatable): a solver parameter (world.solver.params) changed for this probe
for (let at = args.indexOf('--param'); at >= 0; at = args.indexOf('--param')) {
  const [name, value] = args.splice(at, 2)[1].split('=');
  (world.solver.params as unknown as Record<string, number>)[name] = Number(value);
}
const pile = buildClothPile(world, S);
const r = pile.radius;
const n = pile.sheets[0].set.count;
const side = Math.round(Math.sqrt(n));
const excluded = pile.sheets.map((c) => {
  const set = new Set<number>();
  const e = c.topology.edges;
  for (let k = 0; k < e.length; k += 2) set.add(Math.min(e[k], e[k + 1]) * n + Math.max(e[k], e[k + 1]));
  const h = c.topology.bendPairs;
  for (let k = 0; k < h.length; k += 2) set.add(Math.min(h[k], h[k + 1]) * n + Math.max(h[k], h[k + 1]));
  return set;
});
const steps = Math.round(SECONDS * HZ);
interface Track { i: number; j: number; first: number; last: number; stepsUnder: number; min: number; minAt: number }
const tracks = new Map<string, Track>();
// Pairs that first go deeper than r / 2: their distance at the previous read (read every step: the step's start), and
// whether a contact could exist then (detection pairs particles only when they overlap, d < 2r)
let prevPos: Float32Array | null = null;
const deepEvents: Array<{ at: number; prev: number; now: number }> = [];
const deepSeen = new Set<string>();
const flat = () => { const out = new Float32Array(pile.sheets.length * n * 3); pile.sheets.forEach((c, k) => out.set(c.set.positions, k * n * 3)); return out; };
const perStepMin: number[] = [];
let switched: { hz: number; iterations: number; at: number } | null = null;
const heights: Array<[number, number | null]> = [];
const medianHeight = () => {
  const column = pileOverBox(pile);
  const ratios = column.ratios.filter((_, k) => column.layers[k] >= 2).sort((x, y) => x - y);
  return ratios.length ? ratios[ratios.length >> 1] : null;
};
let time = 0;
let lastStep = 0;
for (let s = 1; s <= 4 * steps; s++) {
  if (switchArg && !switched && time >= Number(switchArg.split(',')[2]) - 1e-9) {
    const [hz, iterations, at] = switchArg.split(',').map(Number);
    world.dt = 1 / hz;
    world.iterations = iterations;
    switched = { hz, iterations, at };
  }
  time += world.dt;
  if (time > SECONDS + 1e-9) break;
  world.step();
  lastStep = s;
  // --yield: let the event loop turn after each step, as a page's animation frame does (the World's storage
  // readbacks resolve only then)
  if (YIELD) await new Promise((resolve) => setImmediate(resolve));
  const last = time > SECONDS - 1e-9;
  if (switchArg ? !last && Math.abs(time * 2 - Math.round(time * 2)) > 1e-6 : s % READ_EVERY && !last) continue;
  await world.read();
  const under = pairsUnder(pile.sheets, r, excluded, n);
  let m = Infinity;
  for (const [i, j, d] of under) {
    m = Math.min(m, d);
    const k = `${i},${j}`;
    const t = tracks.get(k);
    if (!t) tracks.set(k, { i, j, first: s, last: s, stepsUnder: 1, min: d, minAt: s });
    else {
      t.last = s;
      t.stepsUnder++;
      if (d < t.min) { t.min = d; t.minAt = s; }
    }
  }
  perStepMin.push(m);
  if (prevPos) {
    for (const [i, j, d] of under) {
      if (d >= r / 2) continue;
      const k = `${i},${j}`;
      if (deepSeen.has(k)) continue;
      deepSeen.add(k);
      const prev = Math.hypot(prevPos[3 * i] - prevPos[3 * j], prevPos[3 * i + 1] - prevPos[3 * j + 1], prevPos[3 * i + 2] - prevPos[3 * j + 2]);
      deepEvents.push({ at: time, prev, now: d });
    }
  }
  prevPos = flat();
  if (switchArg || s % Math.round(0.5 * HZ) === 0 || last) heights.push([Number(time.toFixed(3)), medianHeight()]);
}
if (world.error) throw world.error;
const where = (g: number) => { const sheet = Math.floor(g / n); const l = g % n; return { sheet, col: l % side, row: Math.floor(l / side) }; };
// The end: pairs under r at the last step, with their contacts
const final = pairsUnder(pile.sheets, r, excluded, n).sort((a, b) => a[2] - b[2]);
const contacts = await world.solver.readContactList();
const bySlots = new Map<string, (typeof contacts)[number][]>();
for (const c of contacts) {
  const k = `${Math.max(c.a, c.b)},${Math.min(c.a, c.b)}`;
  const list = bySlots.get(k);
  if (list) list.push(c); else bySlots.set(k, [c]);
}
const slot = (g: number) => pile.sheets[Math.floor(g / n)].set.slot(g % n);
const endRows = final.slice(0, 12).map(([i, j, d]) => {
  const a = slot(i), b = slot(j);
  const t = tracks.get(`${i},${j}`)!;
  const cs = bySlots.get(`${Math.max(a, b)},${Math.min(a, b)}`) ?? [];
  return { i: where(i), j: where(j), d, firstUnderAt: t.first / HZ, stepsUnder: t.stepsUnder, contact: cs.map((c) => ({ pen: c.pen, lam: c.lam, normal: c.normal, stick: c.stick })) };
});
const all = [...tracks.values()];
const endStep = lastStep;
const stuck = all.filter((t) => t.last === endStep);
const deepFromApart = deepEvents.filter((e) => e.prev >= 2 * r);
const summary = {
  deepEvents: deepEvents.length, deepFromApart: deepFromApart.length,
  deepPrevQuantiles: [0, 0.1, 0.5, 0.9, 1].map((q) => { const xs = deepEvents.map((e) => e.prev).sort((a, b) => a - b); return xs.length ? Number((1e3 * xs[Math.min(xs.length - 1, Math.floor(q * xs.length))]).toFixed(1)) : null; }),
  deepTimes: [0, 0.5, 1].map((q) => { const xs = deepEvents.map((e) => e.at).sort((a, b) => a - b); return xs.length ? Number(xs[Math.min(xs.length - 1, Math.floor(q * xs.length))].toFixed(2)) : null; }),
  sheets: S, hz: HZ, iterations: ITERATIONS, radius: r, pairsEverUnder: all.length,
  underAtEnd: stuck.length,
  underAtEndFirstUnder: stuck.map((t) => t.first / HZ).sort((x, y) => x - y),
  underAtEndContinuous: stuck.filter((t) => t.stepsUnder === endStep - t.first + 1).length,
  underAtEndSameSheet: stuck.filter((t) => Math.floor(t.i / n) === Math.floor(t.j / n)).length,
  firstUnder: all.length ? Math.min(...all.map((t) => t.first)) / HZ : null,
  minPerSecond: Array.from({ length: SECONDS }, (_, k) => Math.min(...perStepMin.slice(Math.floor(k * HZ / READ_EVERY), Math.floor((k + 1) * HZ / READ_EVERY)))),
};
const storage = await world.readContactStorage();
const column = pileOverBox(pile);
const ratios = column.ratios.filter((_, k) => column.layers[k] >= 2).sort((x, y) => x - y);
const heightMedian = ratios.length ? ratios[ratios.length >> 1] : null;
console.log(JSON.stringify({ ...summary, readEvery: READ_EVERY, yieldEachStep: YIELD, guard: GUARD, switched, heights, heightMedian, overflowSteps: storage.overflowSteps, heldSteps: storage.heldSteps, capacity: storage.capacity, demand: storage.demand }));
for (const row of endRows) console.log(JSON.stringify(row));
if (jsonPath) writeFileSync(jsonPath, JSON.stringify({ summary, endRows }, null, 1));
world.destroy();
