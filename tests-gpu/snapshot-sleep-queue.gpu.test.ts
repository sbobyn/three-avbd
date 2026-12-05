// World.save keeps the sleep stage's queue (STE-3759 save option (b), 2026-12-05; src/avbd3d/gpu/sleeping.ts queue and
// restoreQueue, GpuSolver3D snapshotState / checkSleepQueue / restoreBuffers, docs/API.md "Save and restore"): a
// wake, probe, cold or allowSleep request queued for the next step, and a wake of every island, are saved in the
// header (`header.solver.sleep.requests`, `wakeAll`, each left out when empty) and put back by restore in place of
// whatever the restoring World has queued. Headless Dawn, M4 Max only.
//
// Bounds, stated before the first run (the design note the lead approved; the addition is the lead's):
//   1. Arrival: World with sleep, a fixed platform moved by moveTo every step, a rider on it and a 3-box stack beside
//      it. After step 200 the queue is not empty (the arrival's wake) and save succeeds. World A continues 100 steps;
//      World B, built alike, restores and takes the same 100 steps with the same moveTo calls: every body record
//      bit-identical after every step, and the snapshots at step 300 equal (every section but the append-ordered
//      ones, which differ between any two runs: tests-gpu/world-snapshot.gpu.test.ts APPEND_ORDERED; and the CPU
//      header fields that test compares).
//   2. wakeAll: a fixed shelf removed in a sleeping World (a box asleep on it, a stack asleep beside), then saved
//      (the header holds wakeAll: true): the same continuation equality over 100 steps.
//   3. An empty queue: the header's sleep record holds exactly the fields it held before this change (epoch, encoded,
//      quiet, paramsKey, step), so it encodes byte for byte as before; the existing snapshot tests pass, but for the
//      one assertion that save refused a queued wake, which the design removes (it now checks the wake is saved).
//   4. Replacement: World B queues a request of its own the saved World did not have (solver.wake of a stack box)
//      before it restores; after the restore it holds exactly the saved queue, and the continuation is bound 1's.
//   5. Validation: a header whose queue names a slot outside the block slots, holds unknown bits, repeats or
//      reorders a slot, or holds a wakeAll other than true is refused with World.SnapshotError.
//   Addition: what a reader without this change does with the fields. By reading (main at bfff8df): checkSnapshot
//      checks only the header fields it names and World.restore reads only those, so unknown header fields are
//      dropped silently and that reader would continue without the queue. Checked here: a snapshot with unknown
//      fields added restores; and bound 2's snapshot with its wakeAll deleted (what such a reader does) restores and
//      continues differently: the box that slept on the shelf is still asleep at its height after 100 steps, where
//      World A's has fallen.
//   First run (2026-12-05), two errors in this file, no bound or measure changed: bound 4 never ran (solver.wake before
//      the World's first flush, when it has no block slots: a RangeError); bound 2's step-300 snapshots differed in
//      solver.colorCap only (records bit-identical at every step) because World B read its bodies (world.read) before
//      its save and World A after, and a readback adapts the colour capacity (a scratch run reproduced it: 5 against 8).
//      Fixed: B flushes before its own request; B reads after its save, as A does.

import assert from 'node:assert/strict';
import { type Body, World, type WorldSnapshot } from '../src/lib/index.ts';
import { gpuTest } from './device.ts';

const drain = (world: World) => (world as unknown as { drain(): Promise<void> }).drain();
const words = (r: Float32Array) => new Uint32Array(r.buffer, r.byteOffset, r.length).slice();
const APPEND_ORDERED = new Set(['grid', 'pairs', 'adjacency', 'contacts0', 'contacts1', 'manifolds0', 'manifolds1', 'manifoldHash', 'parked']);
type Queue = { requests: [number, number][]; wakeAll: boolean };
const queueOf = (world: World) => (world.solver as unknown as { sleepStage: { queue: Queue } }).sleepStage.queue;

/** Sections (not append-ordered) and compared CPU header fields that differ. */
function diff(a: WorldSnapshot, b: WorldSnapshot): string[] {
  const out: string[] = [];
  for (const { name } of a.header.sections) {
    if (APPEND_ORDERED.has(name)) continue;
    const x = a.sections[name], y = b.sections[name];
    if (!y || x.byteLength !== y.byteLength || x.some((v, i) => v !== y[i])) out.push(name);
  }
  for (const key of ['steps', 'sleepStep', 'broken', 'joints', 'cold'] as const) if (JSON.stringify(a.header.world[key]) !== JSON.stringify(b.header.world[key])) out.push(`world.${key}`);
  for (const key of ['stepCount', 'skippedSteps', 'colorCap', 'parity', 'capacities', 'freeSlots', 'sleep'] as const) if (JSON.stringify(a.header.solver[key]) !== JSON.stringify(b.header.solver[key])) out.push(`solver.${key}`);
  return out;
}

/** `n` steps, `before(k)` ahead of each (k from `from`), every body record after each. */
async function steps(world: World, from: number, n: number, before: (k: number) => void): Promise<Uint32Array[]> {
  const out: Uint32Array[] = [];
  for (let k = from; k < from + n; k++) {
    before(k);
    world.step();
    await drain(world);
    out.push(words(await world.solver.readBodies()));
  }
  return out;
}

function firstDiffering(a: Uint32Array[], b: Uint32Array[]): number {
  for (let k = 0; k < a.length; k++) if (a[k].length !== b[k].length || a[k].some((w, i) => w !== b[k][i])) return k + 1;
  return 0;
}

// --- Bound 1's scene: a platform moved every step, a rider, a stack ---------------------------------------------------

async function arrival(device: GPUDevice) {
  const world = await World.create({ device, maxBodies: 16, sleep: true });
  world.addBox({ size: [20, 1, 20], position: [0, -0.5, 0], fixed: true });
  const platform = world.addBox({ size: [2, 0.2, 2], position: [-4, 1, -4], fixed: true })!;
  world.addBox({ size: [0.3, 0.3, 0.3], position: [-4, 1.25, -4] });
  const stack: Body[] = [];
  for (let i = 0; i < 3; i++) stack.push(world.addBox({ size: [0.5, 0.5, 0.5], position: [3, 0.25 + 0.5 * i, 3] })!);
  const drive = (k: number) => platform.moveTo([-4 + 0.5 * Math.sin(k / 30), 1, -4]);
  return { world, platform, stack, drive };
}

async function arrivalSaved(device: GPUDevice) {
  const a = await arrival(device);
  await steps(a.world, 1, 200, a.drive);
  assert.ok(a.world.solver.sleepRequestsPending, 'bound 1: the queue is not empty after step 200');
  const saved = await a.world.save();
  return { a, saved };
}

gpuTest('sleep queue: bound 1, an arrival\'s queued wake is saved and the continuation is bit-identical', async (device) => {
  const { a, saved } = await arrivalSaved(device);
  try {
    console.log(`  arrival: saved at 200 with requests ${JSON.stringify(saved.header.solver.sleep?.requests)}, wakeAll ${saved.header.solver.sleep?.wakeAll ?? 'absent'}; stack asleep ${a.stack.filter((b) => b.sleeping).length} of 3`);
    assert.ok(saved.header.solver.sleep?.requests?.length, 'requests saved');
    const ra = await steps(a.world, 201, 100, a.drive);
    const endA = await a.world.save();
    const b = await arrival(device);
    try {
      await b.world.restore(structuredClone(saved));
      const rb = await steps(b.world, 201, 100, b.drive);
      const endB = await b.world.save();
      const at = firstDiffering(ra, rb);
      console.log(`  arrival: records ${at ? `differ from step ${200 + at}` : 'bit-identical at every step 201-300'}; snapshots at 300 differ in ${diff(endA, endB).join(', ') || 'nothing compared'}`);
      assert.equal(at, 0);
      assert.deepEqual(diff(endA, endB), []);
    } finally {
      b.world.destroy();
    }
  } finally {
    a.world.destroy();
  }
});

gpuTest('sleep queue: bound 4, a restoring World\'s own queued request is replaced by the saved queue', async (device) => {
  const { a, saved } = await arrivalSaved(device);
  try {
    const ra = await steps(a.world, 201, 100, a.drive);
    const b = await arrival(device);
    try {
      // Its bodies reach the solver at the World's flush (restore flushes first too)
      (b.world as unknown as { flush(): void }).flush();
      b.world.solver.wake([(b.stack[1] as unknown as { index: number }).index]);
      const own = queueOf(b.world);
      await b.world.restore(structuredClone(saved));
      const held = queueOf(b.world);
      console.log(`  replacement: queued before the restore ${JSON.stringify(own)}, after ${JSON.stringify(held)}, saved ${JSON.stringify(saved.header.solver.sleep?.requests)}`);
      assert.deepEqual(held, { requests: saved.header.solver.sleep!.requests!, wakeAll: saved.header.solver.sleep!.wakeAll === true });
      const rb = await steps(b.world, 201, 100, b.drive);
      assert.equal(firstDiffering(ra, rb), 0, 'the continuation is bound 1\'s');
    } finally {
      b.world.destroy();
    }
  } finally {
    a.world.destroy();
  }
});

gpuTest('sleep queue: bounds 3 and 5, an empty queue writes the old header; a bad queue is refused', async (device) => {
  const { a, saved } = await arrivalSaved(device);
  try {
    // Bound 3: with the queue applied (one step, no new command) the sleep record has its old fields only
    a.world.step();
    await drain(a.world);
    assert.ok(!a.world.solver.sleepRequestsPending);
    const empty = await a.world.save();
    assert.deepEqual(Object.keys(empty.header.solver.sleep!), ['epoch', 'encoded', 'quiet', 'paramsKey', 'step']);
    assert.ok(!new TextDecoder().decode(World.encodeSnapshot(empty)).includes('"requests"'));
    // Bound 5
    const blocks = a.world.solver.blockSlots;
    const bad = (alter: (sleep: Record<string, unknown>) => void) => {
      const s = structuredClone(saved);
      alter(s.header.solver.sleep as unknown as Record<string, unknown>);
      return s;
    };
    const cases: [string, WorldSnapshot, RegExp][] = [
      ['a slot past the block slots', bad((s) => { s.requests = [[blocks, 1]]; }), /names slot \d+, not one of this World's \d+ block slots/],
      ['a negative slot', bad((s) => { s.requests = [[-1, 1]]; }), /names slot -1/],
      ['unknown bits', bad((s) => { s.requests = [[1, 128]]; }), /request bits 128/],
      ['no bits', bad((s) => { s.requests = [[1, 0]]; }), /request bits 0/],
      ['a slot twice', bad((s) => { s.requests = [[1, 1], [1, 2]]; }), /not ascending and distinct/],
      ['slots out of order', bad((s) => { s.requests = [[2, 1], [1, 1]]; }), /not ascending and distinct/],
      ['an empty list', bad((s) => { s.requests = []; }), /malformed/],
      ['a malformed request', bad((s) => { s.requests = [[1]]; }), /malformed request/],
      ['wakeAll false', bad((s) => { s.wakeAll = false; }), /wakeAll is false/],
    ];
    for (const [what, snapshot, message] of cases) {
      const b = await arrival(device);
      try {
        await assert.rejects(b.world.restore(snapshot), (e: Error) => e instanceof World.SnapshotError && message.test(e.message), what);
      } finally {
        b.world.destroy();
      }
    }
    console.log(`  validation: ${cases.length} bad queues refused with World.SnapshotError`);
  } finally {
    a.world.destroy();
  }
});

// --- Bound 2's scene: a shelf with a box asleep on it, removed --------------------------------------------------------

async function shelf(device: GPUDevice) {
  const world = await World.create({ device, maxBodies: 16, sleep: true });
  world.addBox({ size: [20, 1, 20], position: [0, -0.5, 0], fixed: true });
  const board = world.addBox({ size: [2, 0.2, 2], position: [0, 1.5, 0], fixed: true })!;
  const box = world.addBox({ size: [0.5, 0.5, 0.5], position: [0, 1.85, 0] })!;
  for (let i = 0; i < 3; i++) world.addBox({ size: [0.5, 0.5, 0.5], position: [3, 0.25 + 0.5 * i, 3] });
  return { world, board, box };
}

async function shelfSaved(device: GPUDevice) {
  const a = await shelf(device);
  await steps(a.world, 1, 200, () => {});
  await a.world.readSleep();
  assert.ok(a.box.sleeping, 'the box is asleep on the shelf at step 200');
  a.board.remove();
  const saved = await a.world.save();
  assert.equal(saved.header.solver.sleep?.wakeAll, true, 'bound 2: wakeAll saved');
  return { a, saved };
}

gpuTest('sleep queue: bound 2 and the addition, a queued wake of every island; what a reader without the fields does', async (device) => {
  const { a, saved } = await shelfSaved(device);
  try {
    const ra = await steps(a.world, 201, 100, () => {});
    const endA = await a.world.save();
    await a.world.read();
    const boxA = a.box.position[1];
    const restored = async (snapshot: WorldSnapshot) => {
      const b = await shelf(device);
      b.board.remove(); // the same commands, in order
      await b.world.restore(snapshot);
      const rb = await steps(b.world, 201, 100, () => {});
      return { b, rb };
    };
    // Bound 2
    const { b, rb } = await restored(structuredClone(saved));
    try {
      const endB = await b.world.save();
      const at = firstDiffering(ra, rb);
      console.log(`  removal: saved with wakeAll ${saved.header.solver.sleep?.wakeAll} and requests ${JSON.stringify(saved.header.solver.sleep?.requests ?? [])}; records ${at ? `differ from step ${200 + at}` : 'bit-identical at every step 201-300'}; snapshots at 300 differ in ${diff(endA, endB).join(', ') || 'nothing compared'}; the box at ${boxA.toFixed(3)} m`);
      assert.equal(at, 0);
      assert.deepEqual(diff(endA, endB), []);
    } finally {
      b.world.destroy();
    }
    // The addition: unknown header fields are accepted silently
    const extra = structuredClone(saved);
    (extra.header.solver.sleep as unknown as Record<string, unknown>).later = [1, 2];
    (extra.header as unknown as Record<string, unknown>).later = true;
    const x = await restored(extra);
    x.b.world.destroy();
    // ... so a reader without this change drops the queue: bound 2's snapshot without wakeAll
    const dropped = structuredClone(saved);
    delete dropped.header.solver.sleep!.wakeAll;
    const d = await restored(dropped);
    try {
      await d.b.world.read();
      const boxD = d.b.box.position[1];
      console.log(`  without wakeAll: records ${firstDiffering(ra, d.rb) ? `differ from step ${200 + firstDiffering(ra, d.rb)}` : 'the same'}; the box at ${boxD.toFixed(3)} m (World A's ${boxA.toFixed(3)} m)`);
      assert.ok(boxD > 1.8 && boxA < 0.5, `box ${boxD} m, World A's ${boxA} m`);
    } finally {
      d.b.world.destroy();
    }
  } finally {
    a.world.destroy();
  }
});
