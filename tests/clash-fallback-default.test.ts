// clashFallback's default is 'parallel' since 2026-12-06 (STE-3768; docs/API.md "Clashing-colour fallback"), and what
// must repeat stays 'serial' without being asked: the picture scenes (createGpuSim3D with a scene `capacity`), the
// harness backends, the determinism tools and the flag-pole page. World.load follows the default as World.create does
// (lead's ruling, 2026-12-06: a spec records no solver setting). On a recording fake device (no GPU, no
// shader compilation): which fallback a solver was made with shows in the modules it compiles (the 'parallel' rewrite
// of clashingColor, src/avbd3d/gpu/wgsl-clash-parallel.ts). GPU behaviour is tests-gpu/clash-parallel.gpu.test.ts and
// tests-gpu/clash-fallback-snapshot.gpu.test.ts.

import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { test } from 'node:test';
import { PAGE_WORLD as FLAG_POLE_WORLD } from '../examples/flag-pole-scene.ts';
import { createGpuSim3D } from '../src/avbd3d/gpu/sim.ts';
import { GpuSolver3D } from '../src/avbd3d/gpu/solver.ts';
import { CLASH_PARALLEL_REWRITE } from '../src/avbd3d/gpu/wgsl-clash-parallel.ts';
import { solveWGSL } from '../src/avbd3d/gpu/wgsl-solve.ts';
import { Rigid } from '../src/avbd3d/ref/body.ts';
import { Solver } from '../src/avbd3d/ref/solver.ts';
import { allScenes3D, sceneData3D } from '../src/avbd3d/sim.ts';
import { avbdGpu3D, avbdWorld3D } from '../src/harness/backend.ts';
import { World } from '../src/lib/world.ts';
import { worldFactory } from '../tools/world-determinism.ts';
import { worldSetupFor } from '../tools/world-determinism-core.ts';
import { fakeDevice, type FakeDevice } from './helpers/fake-gpu-log.ts';

const { from: SERIAL_TEST, to: NEVER_SERIAL, bounded: BOUNDED } = CLASH_PARALLEL_REWRITE;
/** 'parallel' if the modules compiled on `f` hold the rewrite, 'serial' if they hold the serial test; both or neither fails. */
function compiled(f: FakeDevice): 'serial' | 'parallel' {
  const modules = f.log.filter((l) => l.startsWith('module '));
  const parallel = modules.some((m) => m.includes(NEVER_SERIAL) || m.includes(BOUNDED)), serial = modules.some((m) => m.includes(SERIAL_TEST));
  assert.notEqual(parallel, serial, 'the modules hold one form of clashingColor');
  return parallel ? 'parallel' : 'serial';
}
const ground = () => {
  const ref = new Solver();
  new Rigid(ref, [10, 10, 1], 0, 0.5, [0, 0, 0]);
  new Rigid(ref, [1, 1, 1], 1, 0.5, [0, 0, 2]);
  return ref;
};
const spec = () => sceneData3D('Ground').spec;

test("GpuSolver3D: 'parallel' by default, 'serial' when asked, and 'serial' by default with a custom solve module", () => {
  const f = fakeDevice(8);
  assert.equal(new GpuSolver3D(f.device, ground()).clashFallback, 'parallel');
  assert.equal(new GpuSolver3D(f.device, ground(), { clashFallback: 'serial' }).clashFallback, 'serial');
  assert.equal(new GpuSolver3D(f.device, ground(), { clashFallback: 'parallel' }).clashFallback, 'parallel');
  assert.equal(new GpuSolver3D(f.device, ground(), { shaders: { solve: solveWGSL } }).clashFallback, 'serial');
  assert.throws(() => new GpuSolver3D(f.device, ground(), { shaders: { solve: solveWGSL }, clashFallback: 'parallel' }), /clashFallback 'parallel' needs the built-in solve shaders/);
});

test("World.create: 'parallel' by default, 'serial' when asked", async () => {
  for (const [options, want] of [[{}, 'parallel'], [{ clashFallback: 'serial' }, 'serial'], [{ clashFallback: 'parallel' }, 'parallel']] as const) {
    const f = fakeDevice(8);
    const world = await World.create({ device: f.device, maxBodies: 8, ...options });
    assert.equal(world.solver.clashFallback, want);
    world.addBox({ size: [10, 1, 10], position: [0, -0.5, 0], fixed: true });
    world.addBox({ size: [0.3, 0.3, 0.3], position: [0, 0.15, 0] });
    world.step();
    world.destroy();
    assert.equal(compiled(f), want);
  }
});

test("World.load: 'parallel' by default as World.create, 'serial' when its options ask (a spec holds no clashFallback)", async () => {
  for (const [options, want] of [[{}, 'parallel'], [{ clashFallback: 'serial' }, 'serial'], [{ clashFallback: 'parallel' }, 'parallel']] as const) {
    const f = fakeDevice(8);
    const { world } = await World.load(spec(), { device: f.device, ...options });
    assert.equal(world.solver.clashFallback, want);
    world.destroy();
  }
});

test("the picture scenes stay 'serial'; the playground's other scenes take the default", () => {
  const pictures = allScenes3D.filter((s) => s.capacity).map((s) => s.name);
  assert.deepEqual(pictures.sort(), ['Mona Lisa Tower (50k)', 'Starry Night (20k)']);
  // Small options, so the reference builds quickly: the rule is the scene's `capacity`, not its size
  const small: Record<string, Record<string, number>> = { 'Starry Night (20k)': { bodies: 64 }, 'Mona Lisa Tower (50k)': { bricks: 64 } };
  for (const name of pictures) {
    const f = fakeDevice(8);
    const sim = createGpuSim3D(f.device, name, {}, undefined, small[name]);
    assert.equal(sim.solver.clashFallback, 'serial', name);
    sim.destroy();
    const asked = createGpuSim3D(fakeDevice(8).device, name, {}, undefined, small[name], undefined, { clashFallback: 'parallel' });
    assert.equal(asked.solver.clashFallback, 'parallel', `${name}: the caller's word wins`);
    asked.destroy();
  }
  const f = fakeDevice(8);
  const sim = createGpuSim3D(f.device, 'Ground');
  assert.equal(sim.solver.clashFallback, 'parallel');
  sim.destroy();
});

test("the harness's GPU and World backends compile the serial fallback", async () => {
  for (const factory of [avbdGpu3D, avbdWorld3D]) {
    const f = fakeDevice(8);
    const b = await factory.create(spec(), { dt: 1 / 60, iterations: 10 }, { device: f.device });
    b.step();
    assert.equal(compiled(f), 'serial', factory.id);
    b.dispose();
  }
});

test("the determinism tools ask for 'serial'", async () => {
  const f = fakeDevice(8);
  const make = await worldFactory(f.device);
  const world = (await make(worldSetupFor({ steps: 1, bodies: 4, pacing: 'sync' }))) as unknown as World;
  assert.equal(world.solver.clashFallback, 'serial');
  world.destroy();
  // tools/determinism.ts runs on import (it makes a device), so it is read, not run
  const tool = readFileSync(new URL('../tools/determinism.ts', import.meta.url), 'utf8');
  assert.match(tool, /new GpuSolver3D\(device, ref, \{ clashFallback: 'serial',/);
  const preview = readFileSync(new URL('../tools/painting-preview.ts', import.meta.url), 'utf8');
  assert.match(preview, /clashFallback: 'serial'/);
});

test("the flag-pole page asks for 'serial' and says so", () => {
  assert.equal(FLAG_POLE_WORLD.clashFallback, 'serial', "the scene's World options, which the page and its test spread");
  const page = readFileSync(new URL('../examples/flag-pole.ts', import.meta.url), 'utf8');
  assert.match(page, /World\.create\(\{ renderer, \.\.\.PAGE_WORLD \}\)/);
  const html = readFileSync(new URL('../examples/flag-pole.html', import.meta.url), 'utf8');
  assert.match(html, /clashFallback: 'serial'/);
});
