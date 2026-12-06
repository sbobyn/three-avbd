// STE-3772 (2026-12-06): with `ccd` on and sleep, a World's snapshot resumes to the same snapshot every time. The busy
// scene of tests-gpu/world-snapshot.gpu.test.ts (its sleep variant: a sensor gate, a moved platform, reporting
// boxes, a standing force, impulses) with `ccd: true`: at step 118 two contacts end in one step, and the steps append
// events with an atomic counter, so the two records are stored in either order by thread timing. They were read and
// given to listeners that step (which sort nothing they should not), but stayed in the buffer World.save copies, so
// the saved-and-continued run and the restored run ended with contactEvents sections 2 bytes apart in 4 to 7 of 10
// runs (scripts/ccd-sleep-snapshot.ts; two uninterrupted runs the same, 5 of 10). World.save now writes the section in
// one form (ContactWatch.canonicalEvents; tests/contact-events-canonical.test.ts).
//
// Stated before the first run (2026-12-06): without the fix this file fails in at least 4 of 10 runs (each test
// compares two pairs of runs); with it, it passes 20 of 20.

import assert from 'node:assert/strict';
import { type Body, World, type WorldSnapshot } from '../src/lib/index.ts';
import { gpuTest } from './device.ts';

/** The World's readbacks in flight, landed (World.save does the same). */
const drain = (world: World) => (world as unknown as { drain(): Promise<void> }).drain();
async function run(world: World, n: number, at?: (k: number) => void): Promise<void> {
  for (let k = 0; k < n; k++) {
    at?.(k);
    world.step();
    await drain(world);
  }
}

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

async function busy(device: GPUDevice) {
  const world = await World.create({ device, maxBodies: 48, sleep: true, ccd: true });
  world.readbackEvery = 1;
  world.addBox({ size: [20, 1, 20], position: [0, -0.5, 0], fixed: true });
  world.addBox({ size: [2, 0.5, 2], position: [3, 1.5, 0], fixed: true, sensor: true, reportContacts: true });
  const platform = world.addBox({ size: [2, 0.2, 2], position: [-3, 1, 0], fixed: true })!;
  const boxes: Body[] = [];
  for (let i = 0; i < 8; i++) {
    const position: [number, number, number] = i < 2 ? [3 + 0.3 * i, 6 + 4 * i, 0.2 * i] : i < 4 ? [-3 + 0.4 * (i - 2), 2 + 1.1 * (i - 2), 0] : [-6 + 1.5 * (i - 4), 0.5, 4];
    boxes.push(world.addBox({ size: [0.6, 0.6, 0.6], position, reportContacts: i % 2 === 0 })!);
  }
  boxes[4].applyForce([2, 0, 0]);
  return { world, platform, boxes };
}
type Scene = Awaited<ReturnType<typeof busy>>;
const N = 61, M = 300;
const act = (s: Scene, k: number) => {
  if (k % 50 === 10) s.boxes[5].applyImpulse([0, 2, 0.3], s.boxes[5].position);
  if (k === 90) s.platform.moveTo([-3, 1.5, 0.5]);
  if (k === 150) s.boxes[4].clearForces();
};
const listen = (world: World) => {
  const events: string[] = [];
  world.onContact((e) => { if (e.step > N) events.push(JSON.stringify([e.type, e.a.id, e.b.id, e.step, e.point, e.normal, e.impulse])); });
  return events;
};

/** N steps, a save, M more and a save; a second World restores the first save and steps the same M. */
async function pair(device: GPUDevice) {
  const a = await busy(device);
  const eventsA = listen(a.world);
  await run(a.world, N);
  a.boxes[6].applyImpulse([0.5, 1, 0]);
  a.platform.moveTo([-3, 1.3, 0]);
  const saved = await a.world.save();
  await run(a.world, M, (k) => act(a, k));
  const end = await a.world.save();
  a.world.destroy();
  const b = await busy(device);
  await b.world.restore(structuredClone(saved));
  const eventsB = listen(b.world);
  await run(b.world, M, (k) => act(b, k));
  const resumed = await b.world.save();
  b.world.destroy();
  return { end, resumed, eventsA, eventsB };
}

gpuTest('ccd with sleep: a restored World ends with the snapshot the saved one ends with, contact events section and all, twice over', async (device) => {
  for (let t = 0; t < 2; t++) {
    const r = await pair(device);
    assert.deepEqual(strict(diff(r.end, r.resumed)), [], `pair ${t}`);
    assert.deepEqual([...r.eventsB].sort(), [...r.eventsA].sort());
    // Two contacts end at step 118: the step whose two records were stored in either order
    assert.equal(r.eventsA.filter((e) => JSON.parse(e)[0] === 'end' && JSON.parse(e)[3] === 118).length, 2, 'two ends at step 118');
    // Every readback landed and every event was given, so no record is unread and the section is empty
    assert.ok(r.end.sections.contactEvents.every((x) => x === 0), 'no record already read is saved');
  }
});
