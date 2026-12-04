// World snapshot size and save / restore time (STE-3347, docs/API.md "Save and restore"). Node + Dawn,
// no browser. Columns of 10 unit boxes on a ground (sleep on, adaptive storage), stepped 60 times so
// contact storage has adapted; then World.save (median of 5), encodeSnapshot, and World.restore into a
// World rebuilt by the same code and flushed (median of 3; building and its first flush are not
// counted; the structure fingerprint, part of restore, is also timed alone). Run from the repo root:
//   node --experimental-transform-types --no-warnings tools/snapshot-measure.ts [bodies...]
// Numbers are this machine's (the M4 Max's) only.
import { create, globals } from 'webgpu';

Object.assign(globalThis, globals);
const { World } = await import('../src/lib/index.ts');

const counts = process.argv.slice(2).map(Number);
if (!counts.length) counts.push(10_000, 100_000);

const gpu = create([]);
const adapter = await gpu.requestAdapter();
if (!adapter) throw new Error('no WebGPU adapter');
const device = await adapter.requestDevice({
  requiredLimits: {
    maxStorageBufferBindingSize: adapter.limits.maxStorageBufferBindingSize,
    maxBufferSize: adapter.limits.maxBufferSize,
    maxStorageBuffersPerShaderStage: adapter.limits.maxStorageBuffersPerShaderStage,
  },
});
(globalThis as { __keep?: unknown }).__keep = [gpu, adapter, device];

type W = Awaited<ReturnType<typeof World.create>>;
async function build(n: number): Promise<W> {
  const world = await World.create({ device, maxBodies: n + 1, sleep: true });
  const columns = Math.ceil(n / 10);
  const side = Math.ceil(Math.sqrt(columns));
  world.addBox({ size: [side * 1.5 + 4, 1, side * 1.5 + 4], position: [0, -0.5, 0], fixed: true });
  for (let k = 0; k < n; k++) {
    const c = Math.floor(k / 10), i = k % 10;
    world.addBox({ size: [1, 1, 1], position: [((c % side) - side / 2) * 1.5, 0.5 + i, (Math.floor(c / side) - side / 2) * 1.5] });
  }
  return world;
}
const median = (xs: number[]) => [...xs].sort((a, b) => a - b)[xs.length >> 1];

for (const n of counts) {
  const world = await build(n);
  for (let s = 0; s < 60; s++) world.step();
  await world.readContactStorage();
  const saves: number[] = [];
  let snapshot = await world.save();
  for (let r = 0; r < 5; r++) {
    const t = performance.now();
    snapshot = await world.save();
    saves.push(performance.now() - t);
  }
  const t0 = performance.now();
  const bytes = World.encodeSnapshot(snapshot);
  const encodeMs = performance.now() - t0;
  const t1 = performance.now();
  World.decodeSnapshot(bytes);
  const decodeMs = performance.now() - t1;
  world.destroy();
  const restores: number[] = [];
  const prints: number[] = [];
  for (let r = 0; r < 3; r++) {
    const fresh = await build(n);
    fresh.flushCommands();
    await device.queue.onSubmittedWorkDone();
    const tf = performance.now();
    (fresh as unknown as { fingerprint(broken: Set<number>): string }).fingerprint(new Set());
    prints.push(performance.now() - tf);
    const t = performance.now();
    await fresh.restore(snapshot);
    // The restore's writes, done on the GPU
    await device.queue.onSubmittedWorkDone();
    restores.push(performance.now() - t);
    fresh.destroy();
  }
  const largest = [...snapshot.header.sections].sort((a, b) => b.bytes - a.bytes).slice(0, 4).map((s) => `${s.name} ${(s.bytes / 2 ** 20).toFixed(1)}`).join(', ');
  console.log(`${n} bodies: ${(bytes.byteLength / 2 ** 20).toFixed(1)} MiB encoded (${snapshot.header.sections.length} sections; largest MiB: ${largest}); save ${median(saves).toFixed(1)} ms (median of 5; ${saves.map((x) => x.toFixed(1)).join(' ')}), restore ${median(restores).toFixed(1)} ms (median of 3; ${restores.map((x) => x.toFixed(1)).join(' ')}; fingerprint ${median(prints).toFixed(1)} of it), encode ${encodeMs.toFixed(1)} ms, decode ${decodeMs.toFixed(1)} ms`);
}
