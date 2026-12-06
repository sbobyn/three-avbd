// World.save records the World's clashFallback, and World.restore does not check it (STE-3768, 2026-12-06): the rule
// of the other options fixed at construction and outside the fingerprint (stepStartArms, stickByForce), so a snapshot
// restores into a World with either setting and continues with that World's. Where no body is left pending the two
// settings step alike, so a 'serial' save restored into a 'parallel' World continues bit for bit here.
import assert from 'node:assert/strict';
import { World, type WorldOptions } from '../src/lib/index.ts';
import { gpuTest } from './device.ts';

async function build(device: GPUDevice, extra: Partial<WorldOptions>): Promise<World> {
  const world = await World.create({ device, maxBodies: 16, ...extra });
  world.addBox({ size: [10, 1, 10], position: [0, -0.5, 0], fixed: true });
  for (let i = 0; i < 6; i++) world.addBox({ size: [0.4, 0.4, 0.4], position: [(i % 3) * 0.6 - 0.6, 0.3 + Math.floor(i / 3) * 0.5, 0] });
  return world;
}
const bits = (a: Float32Array) => [...new Uint32Array(a.buffer, a.byteOffset, a.length)];

gpuTest("World.save records clashFallback; restore takes a snapshot of either setting and continues with the World's own", async (device) => {
  const made: World[] = [];
  const make = async (extra: Partial<WorldOptions>) => { const w = await build(device, extra); made.push(w); return w; };
  try {
    const byDefault = await make({});
    assert.equal(byDefault.solver.clashFallback, 'parallel', 'the default');
    for (let k = 0; k < 30; k++) byDefault.step();
    assert.equal((await byDefault.save()).header.world.clashFallback, 'parallel');

    const serial = await make({ clashFallback: 'serial' });
    for (let k = 0; k < 30; k++) serial.step();
    const saved = await serial.save();
    assert.equal(saved.header.world.clashFallback, 'serial');
    for (let k = 0; k < 30; k++) serial.step();
    const want = await serial.solver.readBodies();

    for (const into of ['serial', 'parallel'] as const) {
      const other = await make({ clashFallback: into });
      await other.restore(saved);
      assert.equal(other.solver.clashFallback, into, 'restore does not change the setting');
      for (let k = 0; k < 30; k++) other.step();
      assert.deepEqual(bits(await other.solver.readBodies()), bits(want), `restored into '${into}': the saved World's next 30 steps (nothing is pending in this scene)`);
    }
    // A snapshot saved before the field existed restores as before
    const old = structuredClone(saved);
    delete old.header.world.clashFallback;
    const last = await make({});
    await last.restore(old);
  } finally { for (const w of made) w.destroy(); }
});
