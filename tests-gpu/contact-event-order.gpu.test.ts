// STE-3772 (2026-12-06): the contact events of one step reach listeners in a fixed order. The event pass appends with
// an atomic counter (`emit` in src/lib/contacts.ts), so two events of one step are stored in either order by thread
// timing, and listeners got them in the buffer's order: two identical runs could deliver them differently
// (docs/FINDINGS.md 2026-12-06, "`ccd` with sleep: a snapshot's contact events section", "Not fixed, for the owner").
// The read now puts each step's events in order: ends before begins (as documented before), then the bodies' ids
// (a, then b), then the rest of the record.
//
// The scene: 64 reporting boxes over a floor, apart from each other, all at one height. They land in one step (64
// begins), are thrown up together (64 ends in one step) and land again (64 begins). `clashFallback: 'serial'` so that
// the simulation itself repeats to the bit (the boxes never touch each other, so nothing clashes; asked for anyway).
//
// Stated before the change was applied (2026-12-06): without it, the delivered sequence differs from the first run's
// in at least 10 of the 19 runs after it, and the order assertion fails in every run; with it, 20 of 20 runs deliver
// one sequence.

import assert from 'node:assert/strict';
import { type Body, World } from '../src/lib/index.ts';
import { gpuTest } from './device.ts';

/** The World's readbacks in flight, landed (World.save does the same). */
const drain = (world: World) => (world as unknown as { drain(): Promise<void> }).drain();

const SIDE = 8, STEPS = 150, THROW = 60;
/** A 0.5 m box at the default density of 1. */
const MASS = 0.125;

interface Delivered { key: string; type: 'begin' | 'end'; a: number; b: number; step: number }

async function run(device: GPUDevice): Promise<Delivered[]> {
  const world = await World.create({ device, maxBodies: 128, clashFallback: 'serial' });
  world.readbackEvery = 1;
  world.addBox({ size: [40, 1, 40], position: [0, -0.5, 0], fixed: true });
  const boxes: Body[] = [];
  for (let i = 0; i < SIDE; i++) {
    for (let j = 0; j < SIDE; j++) boxes.push(world.addBox({ size: [0.5, 0.5, 0.5], position: [2 * (i - SIDE / 2), 0.75, 2 * (j - SIDE / 2)], reportContacts: true })!);
  }
  const delivered: Delivered[] = [];
  world.onContact((e) => delivered.push({ key: JSON.stringify([e.type, e.a.id, e.b.id, e.step, e.point, e.normal, e.impulse]), type: e.type, a: e.a.id, b: e.b.id, step: e.step }));
  for (let k = 0; k < STEPS; k++) {
    if (k === THROW) for (const b of boxes) b.applyImpulse([0, 3 * MASS, 0]);
    world.step();
    await drain(world);
  }
  await world.read();
  world.destroy();
  return delivered;
}

gpuTest('contact events of one step are delivered in a fixed order: 20 runs of 64 boxes landing, thrown and landing again deliver one sequence', async (device) => {
  const first = await run(device);
  // Many at once: a step with 64 begins, one with 64 ends
  const count = (type: string) => {
    const steps = new Map<number, number>();
    for (const e of first) if (e.type === type) steps.set(e.step, (steps.get(e.step) ?? 0) + 1);
    return Math.max(0, ...steps.values());
  };
  assert.equal(count('begin'), SIDE * SIDE, 'a step with 64 begins');
  assert.equal(count('end'), SIDE * SIDE, 'a step with 64 ends');
  // The order: steps, within a step ends before begins, within a type the bodies' ids (a, then b)
  for (let k = 1; k < first.length; k++) {
    const x = first[k - 1], y = first[k];
    const d = x.step - y.step || (x.type === y.type ? 0 : x.type === 'end' ? -1 : 1) || x.a - y.a || x.b - y.b;
    assert.ok(d < 0, `events ${k - 1} and ${k} out of order: ${x.key} before ${y.key}`);
  }
  let differing = 0;
  for (let r = 1; r < 20; r++) {
    const next = await run(device);
    if (next.length !== first.length || next.some((e, k) => e.key !== first[k].key)) differing++;
  }
  assert.equal(differing, 0, `${differing} of 19 later runs delivered another sequence than the first`);
});
