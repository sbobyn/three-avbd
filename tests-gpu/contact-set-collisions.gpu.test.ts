// STE-3772 (2026-12-06): the second item left open there. The touching sets, the held slots and CCD's pending sets are
// hash tables filled by compare-and-exchange (`insert` and `pendingSlot` in src/lib/contacts.ts), every step anew, so
// two pairs with one home slot land in either order by thread timing. Can that change anything observable?
//
// The scene is made to collide: 196 boxes over a floor, apart from each other; only the boxes whose pair with the floor
// shares its home slot with at least two other boxes' pairs report (95 boxes in 29 chains, sets of 128 slots), so every
// pair in a set is in a chain. Four variants: plain, with sleep (the held slots), with `ccd` and boxes fired down at
// 30 m/s (the pending sets), and both. `clashFallback: 'serial'` so that the simulation itself repeats to the bit.
//
// Measured before the fix (2026-12-06, 9 later runs against a first, headless Dawn on an M4 Max): the events
// delivered and the bodies never differed; the saved contactSets section differed in 9 of 9 runs in every variant,
// contactHeld in 9 of 9 with sleep, contactPending in 9 of 9 with `ccd` (saved every step). So: saved bytes only.
// World.save now writes the three sections in one form (ContactWatch.canonicalSets; tests/contact-sets-canonical.test.ts).
//
// Stated before the first run with the fix: with it, 0 of 4 later runs differ in any section outside the append-ordered
// ones, in every variant, and a World restored from a mid-run save ends with the saver's snapshot and events.

import assert from 'node:assert/strict';
import { type Body, World, type WorldOptions, type WorldSnapshot } from '../src/lib/index.ts';
import { gpuTest } from './device.ts';

/** The World's readbacks in flight, landed (World.save does the same). */
const drain = (world: World) => (world as unknown as { drain(): Promise<void> }).drain();

/** The sets' hashing (HASH_WGSL and `insert` in src/lib/contacts.ts): the home slot of the pair (a, b). */
const hash32 = (x0: number): number => {
  let x = x0 >>> 0;
  x = Math.imul(x ^ (x >>> 16), 0x7feb352d) >>> 0;
  x = Math.imul(x ^ (x >>> 15), 0x846ca68b) >>> 0;
  return (x ^ (x >>> 16)) >>> 0;
};
const home = (a: number, b: number, mask: number) => hash32((Math.imul(a, 0x9e3779b1) ^ hash32(b)) >>> 0) & mask;
/** maxContactPairs 64: sets of 128 slots. */
const PAIRS = 64, MASK = 127;

/** Sections whose bytes differ (sizes compared too), as world-snapshot.gpu.test.ts's diff. */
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
  return out;
}
/** Written by atomic appends, in an order that is thread timing's (world-snapshot.gpu.test.ts APPEND_ORDERED). */
const APPEND_ORDERED = new Set(['grid', 'pairs', 'adjacency', 'contacts0', 'contacts1', 'manifolds0', 'manifolds1', 'manifoldHash', 'parked']);
const strict = (d: string[]) => d.filter((line) => !APPEND_ORDERED.has(line.split(':')[0]));

interface Variant { options: Partial<WorldOptions>; fired: boolean; steps: number; every: number }

async function build(device: GPUDevice, v: Variant) {
  const world = await World.create({ device, maxBodies: 256, maxContactPairs: PAIRS, clashFallback: 'serial', ...v.options });
  world.readbackEvery = 1;
  const floor = world.addBox({ size: [80, 1, 80], position: [0, -0.5, 0], fixed: true })!;
  const boxes: Body[] = [];
  for (let i = 0; i < 14; i++) {
    for (let j = 0; j < 14; j++) boxes.push(world.addBox({ size: [0.5, 0.5, 0.5], position: [2 * (i - 7), v.fired ? 3 : 0.75, 2 * (j - 7)], velocity: v.fired ? [0, -30, 0] : [0, 0, 0] })!);
  }
  // Only pairs whose home slot at least two other pairs share report: every pair in a set is in a chain
  const homes = new Map<number, Body[]>();
  for (const b of boxes) homes.set(home(b.id, floor.id, MASK), [...(homes.get(home(b.id, floor.id, MASK)) ?? []), b]);
  const chains = [...homes.values()].filter((list) => list.length >= 3);
  for (const b of chains.flat()) b.reportContacts = true;
  const events: string[] = [];
  world.onContact((e) => events.push(JSON.stringify([e.type, e.a.id, e.b.id, e.step, e.point, e.normal, e.impulse])));
  return { world, events, chains: chains.length, reporting: chains.flat().length };
}

/** `steps` steps saved every `every`; from `from` (a save of this scene at its step), the steps after it. */
async function run(device: GPUDevice, v: Variant, from?: WorldSnapshot) {
  const s = await build(device, v);
  if (from) await s.world.restore(structuredClone(from));
  const saves: WorldSnapshot[] = [];
  for (let k = from ? from.header.world.steps : 0; k < v.steps; k++) {
    s.world.step();
    await drain(s.world);
    if (k % v.every === v.every - 1) saves.push(await s.world.save());
  }
  s.world.destroy();
  return { ...s, saves };
}

const VARIANTS: Record<string, Variant> = {
  plain: { options: {}, fired: false, steps: 60, every: 5 },
  sleep: { options: { sleep: true }, fired: false, steps: 300, every: 20 },
  ccd: { options: { ccd: true }, fired: true, steps: 40, every: 1 },
  'ccd and sleep': { options: { ccd: true, sleep: true }, fired: true, steps: 300, every: 20 },
};

for (const [name, v] of Object.entries(VARIANTS)) {
  gpuTest(`contact sets made to collide (${name}): five runs save the same sets, held slots and pending sets, deliver the same events, and a restored World ends as the saver`, async (device) => {
    const first = await run(device, v);
    assert.equal(first.reporting, 95, 'reporting boxes');
    assert.equal(first.chains, 29, 'home slots shared by three pairs or more');
    assert.equal(first.events.filter((e) => e.startsWith('["begin"')).length, 95, 'every reporting box lands');
    for (let r = 1; r < 5; r++) {
      const next = await run(device, v);
      assert.deepEqual(next.events, first.events, `run ${r}: events`);
      first.saves.forEach((save, k) => assert.deepEqual(strict(diff(save, next.saves[k])), [], `run ${r}, save ${k}`));
    }
    // A World restored from a save in the middle, with its sets in the one form, goes on as the saver did
    const mid = Math.floor(first.saves.length / 2);
    const resumed = await run(device, v, first.saves[mid]);
    assert.deepEqual(strict(diff(first.saves.at(-1)!, resumed.saves.at(-1)!)), [], 'restored: the last save');
    const after = (events: string[]) => events.filter((e) => JSON.parse(e)[3] > first.saves[mid].header.world.steps);
    assert.deepEqual(resumed.events, after(first.events), 'restored: the events after the save');
  });
}
