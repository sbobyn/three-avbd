import assert from 'node:assert/strict';
import { test } from 'node:test';
import { GpuSolver3D } from '../src/avbd3d/gpu/solver.ts';
import { solveWGSL } from '../src/avbd3d/gpu/wgsl-solve.ts';
import { Solver } from '../src/avbd3d/ref/solver.ts';
import { compoundHullKey, HULL_MAX_FACES } from '../src/avbd3d/gpu/compound-keys.ts';
import { CCD_IMPACT_BIT } from '../src/avbd3d/gpu/wgsl-ccd.ts';
import { SDF_ROLLING_BIT } from '../src/avbd3d/gpu/layout.ts';
import { rotationImpact } from '../src/avbd3d/gpu/wgsl-ccd-rotation.ts';
import { World, type WorldOptions } from '../src/lib/world.ts';
import { fakeDevice } from './helpers/fake-gpu-log.ts';

async function modules(options: Partial<WorldOptions>): Promise<string[]> {
  const f = fakeDevice(8);
  const world = await World.create({ device: f.device, maxBodies: 16, ...options });
  try {
    world.addBox({ fixed: true, size: [1, 1, 1] });
    world.addBox({ size: [0.1, 0.1, 1], position: [0, 1, 0], angularVelocity: [30, 0, 0] });
    world.step();
    return f.log.filter(l => l.startsWith('module '));
  } finally {
    world.destroy();
  }
}

test('rotational CCD is optional, validates its shaders and shares the current bindings', async () => {
  const f = fakeDevice(8);
  await assert.rejects(World.create({ device: f.device, maxBodies: 8, ccdRotation: 1 as unknown as boolean }), /ccdRotation must be true or false/);
  assert.throws(() => new GpuSolver3D(f.device, new Solver(), { ccdRotation: 'on' as unknown as boolean }), /ccdRotation must be boolean/);
  for (const key of ['contacts', 'solve']) {
    assert.throws(() => new GpuSolver3D(f.device, new Solver(), { ccdRotation: true, shaders: { [key]: solveWGSL } }), /ccdRotation needs the built-in/);
  }
  const base = await modules({ ccd: true, ccdDynamic: true });
  assert.deepEqual(await modules({ ccd: true, ccdDynamic: true, ccdRotation: false }), base);
  assert.ok(!base.some(code => code.includes('fn turnSweep(')));
  const on = await modules({ ccd: true, ccdDynamic: true, ccdRotation: true });
  const bindings = (list: string[]) => list.map(s => s.match(/@group\(\d+\) @binding\(\d+\)/g));
  assert.deepEqual(bindings(on), bindings(base));
  assert.ok(on.some(code => code.includes('fn turnSweep(')));
  assert.ok(on.some(code => code.includes('let t = turnFraction(k.key)')));
  assert.ok(!(await modules({ ccdRotation: true })).some(code => code.includes('fn turnSweep(')));
});

test('compound turns reuse the emit argument slot and fall back on smaller workgroups', async () => {
  for (const [enabled, limit] of [[false, 256], [true, 128], [true, 256]] as const) {
    const f = fakeDevice(8);
    Object.assign(f.device.limits, { maxComputeWorkgroupSizeX: limit, maxComputeInvocationsPerWorkgroup: limit });
    const world = await World.create({ device: f.device, maxBodies: 16, ccdRotation: enabled });
    try {
      world.addBox({ fixed: true, size: [1, 1, 1] });
      world.addCompound({ parts: [{ shape: 'sphere', radius: 0.1, position: [0, 0, 0] }] });
      world.step();
      assert.ok(!f.log.includes('pipe turnChildren'));
      world.ccd = true;
      world.addCapsule({ radius: 0.1, halfLength: 0.3 });
      f.log.length = 0;
      world.step();
      const order = f.log.filter(l => l.startsWith('pipe ') || l.startsWith('i '));
      const start = order.indexOf('pipe geometryContacts');
      const end = order.indexOf('pipe emitStaged');
      const extra = enabled && limit === 256 ? ['pipe turnChildren', 'i 12'] : [];
      assert.deepEqual(order.slice(start, end + 2), ['pipe geometryContacts', 'i 0', ...extra, 'pipe stagedArgs', 'pipe emitStaged', 'i 12']);
    } finally { world.destroy(); }
  }
});

test('rotational CCD times cannot alias a long convex clip or either child index', () => {
  assert.ok(HULL_MAX_FACES <= 60);
  for (const k of [0, 1]) for (let f = 0; f < HULL_MAX_FACES; f++) for (let p = 0; p < 64; p++) {
    const key = compoundHullKey((k << 24) | (f << 16) | (59 << 8) | p, 15, 15, false);
    assert.equal(rotationImpact(key | SDF_ROLLING_BIT | CCD_IMPACT_BIT), undefined);
  }
});
