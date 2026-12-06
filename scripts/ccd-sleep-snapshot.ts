// STE-3772: with `ccd` on and sleep, a World's snapshot does not resume to the same contact events every time
// (docs/FINDINGS.md 2026-12-06: tests-gpu/world-snapshot.gpu.test.ts:314 with `ccd: true` added fails 4 of 10 runs on
// main; the saved-and-continued run and the restored run differ in `contactEvents: 2 bytes`). Measurement first.
// Headless Dawn on the M4 Max only; bytes and events, no timings. No M1 or GTX 1080 figures.
//
//   node --experimental-transform-types --no-warnings scripts/ccd-sleep-snapshot.ts [trials] [control] [steps]
//
// The scene (`busy`, the sleep variant), `run`, `drain`, `diff` and `strict` are copied from the test as it is at this
// commit (its lines 26-65 and 236-262, 270-282), with World options added.
// trials:  10 trials each of `ccd: true` and `ccd: false`: the test's two runs (61 steps, save, 300 more; a second
//          World restores the save and steps the same 300), the sections that differ at the end, and for
//          contactEvents each differing record decoded (type, bodies, step, point, impulse, normal) from both runs;
//          and whether the events the listeners were given differ.
// control: 10 trials of two uninterrupted `ccd: true` runs (no restore), compared the same way.
// steps:   `ccd: true`, both runs saved after every step of the 300 (a save lands every readback first, as the
//          test's drain does), until a trial differs: the first step whose snapshots differ, in which sections, and
//          the decoded records.
// Predictions (stated before the first run, 2026-12-06):
//   S1 `ccd: true` differs in at least 2 of 10 trials and `ccd: false` in none.
//   S2 what differs is one float: a begin event's impulse (word 7 of its 12), in its low bytes; type, bodies, step,
//      point and normal are equal, and so is every other strict section (bodies included). My guess at the cause: the
//      begin's impulse is the contact's own plus the pair's pending speculative pushes (contacts.ts pendingSum), and
//      a pair whose pending entry was made twice (the race pendingSlot's comment allows) is summed in another order.
//   S3 it is not the restore: two uninterrupted runs differ the same way, in at least 2 of 10.
//   S4 the first differing step is a step with a begin event of a pair that had speculative contacts before it.
// (2026-12-06, the first run: its `ccd: true` trials ran, then it stopped: on main `ccd: false` is refused, so the
// `ccd: false` arm is a World made without `ccd`. Nothing else changed; rerun whole.)

import { type Body, World, type WorldOptions, type WorldSnapshot } from '../src/lib/index.ts';
import { device, skip } from '../tests-gpu/device.ts';

if (skip || !device) {
  console.log(`skipped: ${skip}`);
  process.exit(0);
}
const gpu = device;
const parts = process.argv.slice(2);
const want = (p: string) => parts.length === 0 || parts.includes(p);

// ---- Copied from tests-gpu/world-snapshot.gpu.test.ts -------------------------------------------------------------------

const drain = (world: World) => (world as unknown as { drain(): Promise<void> }).drain();
async function run(world: World, n: number, at?: (k: number) => void | Promise<void>): Promise<void> {
  for (let k = 0; k < n; k++) {
    await at?.(k);
    world.step();
    await drain(world);
  }
}
function diff(a: WorldSnapshot, b: WorldSnapshot): string[] {
  const out: string[] = [];
  for (const { name } of a.header.sections) {
    const x = a.sections[name], y = b.sections[name];
    if (!y || x.byteLength !== y.byteLength) {
      out.push(`${name}: size ${x.byteLength} vs ${y?.byteLength}`);
      continue;
    }
    let n = 0;
    for (let i = 0; i < x.length; i++) if (x[i] !== y[i]) n++;
    if (n) out.push(`${name}: ${n} bytes`);
  }
  const wa = a.header.world, wb = b.header.world;
  for (const key of ['steps', 'sleepStep', 'broken', 'joints', 'cold'] as const) {
    if (JSON.stringify(wa[key]) !== JSON.stringify(wb[key])) out.push(`world.${key}`);
  }
  const sa = a.header.solver, sb = b.header.solver;
  for (const key of ['stepCount', 'skippedSteps', 'colorCap', 'parity', 'capacities', 'freeSlots'] as const) {
    if (JSON.stringify(sa[key]) !== JSON.stringify(sb[key])) out.push(`solver.${key}`);
  }
  return out;
}
const APPEND_ORDERED = new Set(['grid', 'pairs', 'adjacency', 'contacts0', 'contacts1', 'manifolds0', 'manifolds1', 'manifoldHash', 'parked']);
const strict = (d: string[]) => d.filter((line) => !APPEND_ORDERED.has(line.split(':')[0]));

async function busy(extra: Partial<WorldOptions>) {
  const world = await World.create({ device: gpu, maxBodies: 48, sleep: true, ...extra });
  world.readbackEvery = 1;
  world.addBox({ size: [20, 1, 20], position: [0, -0.5, 0], fixed: true });
  const gate = world.addBox({ size: [2, 0.5, 2], position: [3, 1.5, 0], fixed: true, sensor: true, reportContacts: true })!;
  const platform = world.addBox({ size: [2, 0.2, 2], position: [-3, 1, 0], fixed: true })!;
  const boxes: Body[] = [];
  for (let i = 0; i < 8; i++) {
    const position: [number, number, number] = i < 2 ? [3 + 0.3 * i, 6 + 4 * i, 0.2 * i] : i < 4 ? [-3 + 0.4 * (i - 2), 2 + 1.1 * (i - 2), 0] : [-6 + 1.5 * (i - 4), 0.5, 4];
    boxes.push(world.addBox({ size: [0.6, 0.6, 0.6], position, reportContacts: i % 2 === 0 })!);
  }
  boxes[4].applyForce([2, 0, 0]);
  return { world, gate, platform, boxes };
}
type Scene = Awaited<ReturnType<typeof busy>>;
const N = 61, M = 300;
const act = (s: Scene, k: number) => {
  if (k % 50 === 10) s.boxes[5].applyImpulse([0, 2, 0.3], s.boxes[5].position);
  if (k === 90) s.platform.moveTo([-3, 1.5, 0.5]);
  if (k === 150) s.boxes[4].clearForces();
};
const listen = (world: World, after: number) => {
  const events: string[] = [];
  world.onContact((e) => { if (e.step > after) events.push(JSON.stringify([e.type, e.a.id, e.b.id, e.step, e.point, e.normal, e.impulse])); });
  return events;
};

// ---- The measurement ----------------------------------------------------------------------------------------------------

/** The contactEvents records (12 words each) that differ, decoded from both. */
function records(a: WorldSnapshot, b: WorldSnapshot): string[] {
  const x = a.sections.contactEvents, y = b.sections.contactEvents;
  if (!x || !y) return [];
  const out: string[] = [];
  const decode = (s: Uint8Array, r: number) => {
    const u = new Uint32Array(s.buffer, s.byteOffset + r * 48, 12), f = new Float32Array(s.buffer, s.byteOffset + r * 48, 12);
    return `${u[0] === 1 ? 'begin' : u[0] === 2 ? 'end' : u[0]} ${u[1]}-${u[2]} step ${u[3]} point ${[f[4], f[5], f[6]]} impulse ${f[7]} (0x${u[7].toString(16)}) normal ${[f[8], f[9], f[10]]}`;
  };
  for (let r = 0; r * 48 < x.length; r++) {
    const words: number[] = [];
    for (let i = 0; i < 48; i++) if (x[r * 48 + i] !== y[r * 48 + i] && !words.includes(i >> 2)) words.push(i >> 2);
    if (words.length) out.push(`record ${r}, words ${words.join(' ')}: [${decode(x, r)}] vs [${decode(y, r)}]`);
  }
  return out;
}

/** `everyStep`: a snapshot after every step of the M (index k: after step N + k + 1). */
async function original(extra: Partial<WorldOptions>, everyStep: boolean) {
  const a = await busy(extra);
  const events = listen(a.world, N);
  await run(a.world, N);
  a.boxes[6].applyImpulse([0.5, 1, 0]);
  a.platform.moveTo([-3, 1.3, 0]);
  const saved = await a.world.save();
  const each: WorldSnapshot[] = [];
  await run(a.world, M, async (k) => { if (everyStep && k) each.push(await a.world.save()); act(a, k); });
  const end = await a.world.save();
  each.push(end);
  a.world.destroy();
  return { saved, end, each, events };
}
async function resumed(extra: Partial<WorldOptions>, saved: WorldSnapshot, everyStep: boolean) {
  const b = await busy(extra);
  await b.world.restore(structuredClone(saved));
  const events = listen(b.world, N);
  const each: WorldSnapshot[] = [];
  await run(b.world, M, async (k) => { if (everyStep && k) each.push(await b.world.save()); act(b, k); });
  const end = await b.world.save();
  each.push(end);
  b.world.destroy();
  return { end, each, events };
}
const eventDiff = (x: string[], y: string[]) => {
  if (x.length !== y.length) return `${x.length} against ${y.length} events given`;
  const sx = [...x].sort(), sy = [...y].sort();
  const n = sx.filter((e, i) => e !== sy[i]).length;
  return n ? `${n} of ${x.length} events given differ, the first: ${sx.find((e, i) => e !== sy[i])} vs ${sy.find((e, i) => e !== sx[i])}` : `${x.length} events given, the same`;
};

if (want('trials')) for (const [name, extra] of [['ccd: true', { ccd: true }], ['ccd: false', {}]] as [string, Partial<WorldOptions>][]) {
  let differed = 0;
  for (let t = 0; t < 10; t++) {
    const a = await original(extra, false), b = await resumed(extra, a.saved, false);
    const d = strict(diff(a.end, b.end));
    if (d.length) differed++;
    console.log(`${name}, trial ${t}: ${d.length ? d.join('; ') : 'identical'}; ${eventDiff(a.events, b.events)}${d.length ? `\n    ${records(a.end, b.end).join('\n    ')}` : ''}`);
  }
  console.log(`${name}: ${differed} of 10 trials differ`);
}
if (want('control')) {
  let differed = 0;
  for (let t = 0; t < 10; t++) {
    const a = await original({ ccd: true }, false), b = await original({ ccd: true }, false);
    const d = strict(diff(a.end, b.end));
    if (d.length) differed++;
    console.log(`control (two uninterrupted runs, ccd: true), trial ${t}: ${d.length ? d.join('; ') : 'identical'}; ${eventDiff(a.events, b.events)}${d.length ? `\n    ${records(a.end, b.end).join('\n    ')}` : ''}`);
  }
  console.log(`control: ${differed} of 10 trials differ`);
}
if (want('steps')) for (let t = 0; t < 12; t++) {
  const a = await original({ ccd: true }, true), b = await resumed({ ccd: true }, a.saved, true);
  const first = a.each.findIndex((s, k) => strict(diff(s, b.each[k])).length > 0);
  if (first < 0) { console.log(`steps, trial ${t}: identical after every step`); continue; }
  console.log(`steps, trial ${t}: first differ after step ${N + first + 1}: ${strict(diff(a.each[first], b.each[first])).join('; ')}; all sections that differ there: ${diff(a.each[first], b.each[first]).join('; ')}\n    ${records(a.each[first], b.each[first]).join('\n    ')}`);
  const last = a.each.length - 1;
  console.log(`    steps that differ: ${a.each.map((s, k) => (strict(diff(s, b.each[k])).length ? N + k + 1 : 0)).filter(Boolean).length} of ${a.each.length}; at the end: ${strict(diff(a.each[last], b.each[last])).join('; ') || 'identical'}; ${eventDiff(a.events, b.events)}`);
  break;
}
process.exit(0);
