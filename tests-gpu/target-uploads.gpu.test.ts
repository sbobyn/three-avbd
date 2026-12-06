// Coalesced target-group uploads (STE-3690, docs/FINDINGS.md "Cape crowd host cost"): World stages
// every target group's per-frame write (a set, or the hold after one) and uploads the staged records
// once per run of adjacent records, where it made one upload per group before. The GPU state must
// not change by a bit: each World here steps beside a control built the same way whose solver
// uploads each group at once, as before (its stageTargets made writeTargets again), with no awaits
// between steps (so counter readbacks land at the same points in both), and the two Worlds' body,
// joint and particle records and target records are compared word for word.
//   1. The cape crowd (examples/cape-crowd-scene.ts), 16 figures: walking, frames that set only
//      every other skeleton (the others held still: their holds staged between sets, runs split),
//      a teleport of some, and a figure removed and bound again (its run reused out of order).
//   2. Target groups through the public API: groups made, removed and made again so their runs are
//      out of order in the World's list, some set and some held each frame, with a single target
//      between two of them; uploads are counted (one per run of adjacent records staged).

import assert from 'node:assert/strict';
import { buildCrowd, type CapeCrowd, PROXIES, worldOptions } from '../examples/cape-crowd-scene.ts';
import { TARGET_FLOATS } from '../src/avbd3d/gpu/layout.ts';
import { World, type TargetGroup } from '../src/lib/index.ts';
import { gpuTest } from './device.ts';

/** The per-group upload World used before STE-3690: each staged write uploaded at once. */
function uploadEachGroup(world: World): void {
  const solver = world.solver as unknown as { stageTargets(first: number, poses: ArrayLike<number>, teleport: boolean): void };
  solver.stageTargets = (first, poses, teleport) => world.solver.writeTargets(first, poses, { teleport });
}

async function readBuffer(device: GPUDevice, buffer: GPUBuffer): Promise<Uint32Array> {
  const staging = device.createBuffer({ size: buffer.size, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
  const encoder = device.createCommandEncoder();
  encoder.copyBufferToBuffer(buffer, 0, staging, 0, buffer.size);
  device.queue.submit([encoder.finish()]);
  await staging.mapAsync(GPUMapMode.READ);
  const words = new Uint32Array(staging.getMappedRange().slice(0));
  staging.unmap();
  staging.destroy();
  return words;
}

async function assertSame(device: GPUDevice, a: World, b: World, what: string): Promise<void> {
  const read = async (w: World) => {
    const s = w.solver;
    return {
      body: new Uint32Array((await s.readBodies()).buffer),
      joint: new Uint32Array((await s.readJoints()).buffer),
      particle: s.particleCount > 0 ? new Uint32Array((await s.readParticles()).buffer) : new Uint32Array(0),
      target: await readBuffer(device, s.buffers().targets!),
    };
  };
  const [x, y] = [await read(a), await read(b)];
  for (const k of ['body', 'joint', 'particle', 'target'] as const) {
    assert.equal(x[k].length, y[k].length, `${what}: ${k} words`);
    let differing = 0;
    for (let i = 0; i < x[k].length; i++) if (x[k][i] !== y[k][i]) differing++;
    assert.equal(differing, 0, `${what}: ${k} words differing`);
  }
}

/** Writes to the targets buffer while `fn` runs, as [first record, records]. */
function targetWrites(device: GPUDevice, world: World, fn: () => void): [number, number][] {
  const queue = device.queue;
  const original = queue.writeBuffer;
  const out: [number, number][] = [];
  const buffer = world.solver.buffers().targets;
  queue.writeBuffer = function (this: GPUQueue, ...args: Parameters<GPUQueue['writeBuffer']>) {
    if (args[0] === buffer) out.push([args[1], args[4] ?? -1]);
    return original.apply(this, args);
  } as GPUQueue['writeBuffer'];
  try {
    fn();
  } finally {
    queue.writeBuffer = original;
  }
  // The offset is in bytes, the size in floats (of the Float32Array of records written from)
  return out.map(([offset, size]) => [offset / (TARGET_FLOATS * 4), size / TARGET_FLOATS]);
}

gpuTest('target group uploads coalesced into runs leave the cape crowd bit-identical to one upload per group, through sets, holds, teleports and a figure bound again', async (device) => {
  const count = 16;
  const make = async () => {
    // clashFallback: 'serial': this is an exact-equality test over scenes that leave bodies pending; it pins the serial path (lead's ruling, 2026-12-06, STE-3768)
    const world = await World.create({ clashFallback: 'serial', device, ...worldOptions(count) });
    return { world, crowd: buildCrowd(world, count) };
  };
  const a = await make();
  const b = await make();
  uploadEachGroup(b.world);
  const start = new Float32Array(a.crowd.figures[0].cape.positions);
  let writes: [number, number][] = [];
  const frame = (c: { world: World; crowd: CapeCrowd }, f: number, counted = false) => {
    const time = f / 60;
    c.crowd.pose(time);
    // Frames 40-59: every other figure only (the rest held still, then left); frame 70: a teleport of the first four
    c.crowd.figures.forEach((fig, k) => {
      if (f >= 40 && f < 60 && k % 2) return;
      fig.binding.update(f === 70 && k < 4 ? { teleport: true } : undefined);
    });
    if (counted) writes = targetWrites(device, c.world, () => c.world.update(1 / 60));
    else c.world.update(1 / 60);
  };
  for (let f = 1; f <= 120; f++) {
    frame(a, f, f === 30 || f === 40 || f === 41);
    if (f === 30) assert.deepEqual(writes, [[0, 14 * count]], 'every skeleton set: one upload of the whole run in the frame');
    if (f === 40) assert.deepEqual(writes, [[0, 14 * count]], 'every other skeleton set, the rest held still: still one run');
    if (f === 41) assert.deepEqual(writes, Array.from({ length: count / 2 }, (_, k) => [28 * k, 14]), 'every other skeleton set, the rest left: one upload per set skeleton');
    frame(b, f);
  }
  await assertSame(device, a.world, b.world, 'cape crowd after 120 frames');
  // A figure removed and bound again: its run is reused, last in the World's list of groups
  for (const c of [a, b]) {
    const fig = c.crowd.figures[3];
    fig.binding.remove();
    const again = c.world.bindSkeleton({ skeleton: fig.skeleton, proxies: PROXIES, friction: 0.5 })!;
    assert.equal(again.targets.first, 3 * 14);
    fig.binding = again;
  }
  for (let f = 121; f <= 150; f++) {
    frame(a, f, f === 140);
    if (f === 140) assert.deepEqual(writes, [[0, 14 * count]], 'out of order in the list, still one run');
    frame(b, f);
  }
  await assertSame(device, a.world, b.world, 'cape crowd after a figure was bound again');
  // It ran: the first cape went along with its figure (1.25 m/s for 2.5 s)
  await a.world.read();
  const cape = a.crowd.figures[0].cape.positions;
  assert.ok(Math.hypot(cape[0] - start[0], cape[2] - start[2]) > 1, 'the crowd walked');
  assert.equal(a.world.error, null);
  assert.equal(b.world.error, null);
  a.world.destroy();
  b.world.destroy();
});

gpuTest('target groups made, removed and made again, a single target between them, some set and some held: uploads one per run of adjacent records and bit-identical to one per group', async (device) => {
  const N = 8;
  const pose = (k: number, t: number) => [Math.sin(t + k), 1 + 0.1 * k, Math.cos(t - k), Math.sin(0.3 * t + k), 0.2, 0.1 * k, 1];
  const posesOf = (group: TargetGroup, t: number) => Array.from({ length: group.count }, (_, k) => pose(group.first + k, t)).flat();
  const make = async () => {
    const world = await World.create({ device, maxBodies: 64, maxTargets: 64, dt: 1 / 120 });
    world.addBox({ size: [20, 1, 20], position: [0, -0.5, 0], fixed: true });
    const groups: TargetGroup[] = [];
    for (let g = 0; g < 4; g++) groups.push(world.addTargets(N, posesOf({ first: g * N, count: N } as TargetGroup, 0))!);
    // Records 0-7, 8-15, 16-23, 24-31; the second removed and made again in two smaller groups (8-11, 12-15), last in the list
    groups[1].remove();
    groups.splice(1, 1, world.addTargets(4)!, world.addTargets(4)!);
    const single = world.addTarget({ position: [0, 3, 0] })!; // record 32
    const tail = world.addTargets(N)!; // 33-40
    groups.push(tail);
    // Each member drives a box resting on the floor (fixed bodies, driven) and one dynamic box falls on each group's first
    for (const g of groups) for (let k = 0; k < g.count; k++) {
      const body = world.addBox({ size: [0.2, 0.2, 0.2], position: [g.first + k, 1, 0], fixed: true })!;
      if (k < 2) g.target(k).drive(body);
    }
    for (let k = 0; k < 6; k++) world.addBox({ size: [0.3, 0.3, 0.3], position: [8 * k, 2, 0] });
    single.drive(world.addBox({ size: [0.2, 0.2, 0.2], position: [0, 3, 0], fixed: true })!);
    return { world, groups, single };
  };
  const a = await make();
  const b = await make();
  uploadEachGroup(b.world);
  assert.deepEqual(a.groups.map((g) => [g.first, g.count]), [[0, 8], [8, 4], [12, 4], [16, 8], [24, 8], [33, 8]]);
  const frame = (c: Awaited<ReturnType<typeof make>>, f: number, counted = false): [number, number][] => {
    const t = f / 30;
    // Every group set in frames 1-9; from 10 on the first and fourth only (the others held, then left)
    c.groups.forEach((g, k) => {
      if (f < 10 || k === 0 || k === 3) g.setPoses(posesOf(g, t), { teleport: f === 5 && k === 2 });
    });
    c.single.set({ position: [0.1 * Math.sin(t), 3, 0] });
    if (!counted) {
      c.world.update(1 / 60);
      return [];
    }
    return targetWrites(device, c.world, () => c.world.update(1 / 60));
  };
  for (let f = 1; f <= 30; f++) {
    const writes = frame(a, f, f === 6 || f === 10 || f === 11);
    // The single target's own write first, then the staged runs, sorted by record
    if (f === 6) assert.deepEqual(writes, [[32, 1], [0, 32], [33, 8]], 'records 0-31 are one run (groups out of order in the list), the single target between them its own write');
    if (f === 10) assert.deepEqual(writes, [[32, 1], [0, 32], [33, 8]], 'sets and holds of adjacent groups are one run');
    if (f === 11) assert.deepEqual(writes, [[32, 1], [0, 8], [16, 8]], 'the groups set; those held last frame are left');
    frame(b, f);
  }
  await assertSame(device, a.world, b.world, 'target groups after 30 frames');
  a.world.destroy();
  b.world.destroy();
});
