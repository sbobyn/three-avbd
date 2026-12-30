import assert from 'node:assert/strict';
import { test } from 'node:test';
import { World, type RestitutionCombine } from '../src/lib/index.ts';
import { fakeDevice } from './helpers/fake-gpu-log.ts';

async function scene(restitution?: number, restitutionCombine?: RestitutionCombine) {
  const f = fakeDevice(8);
  const w = await World.create({ device: f.device, maxBodies: 2, restitutionCombine });
  w.addBox({ size: [10, 1, 10], fixed: true });
  const b = w.addSphere({ radius: 0.5, position: [0, 1, 0], restitution })!;
  assert.equal(b.restitution, restitution ?? 0);
  w.step();
  const first = f.log.slice();
  b.remove();
  w.addSphere({ radius: 0.5 });
  w.step();
  w.destroy();
  return { first, second: f.log.slice(first.length), layouts: f.layouts };
}

test('zero restitution adds no module, binding, write or dispatch, even with a combine rule', async () => {
  const off = await scene();
  assert.ok(!off.first.some(line => line.includes('chooseImpact')));
  for (const rule of ['min', 'max', 'average', 'multiply'] as const) {
    assert.deepEqual((await scene(0, rule)).first, off.first);
    const on = await scene(0.5, rule);
    const modules = (log: string[]) => log.filter(line => line.startsWith('module '));
    assert.deepEqual(modules(on.first).filter(line => !line.includes('chooseImpact')), modules(off.first));
    assert.equal(modules(on.first).length, modules(off.first).length + 1);
    assert.ok(on.first.includes('pipe applyImpact'));
    assert.ok(!on.second.includes('pipe applyImpact'), 'a reused slot lost its bounce');
    assert.ok(on.layouts.every(l => l.entries.filter(e => e.buffer?.type?.includes('storage')).length <= 8));
  }
});

test('invalid material and rule inputs fail before taking a slot', async () => {
  const { device } = fakeDevice();
  for (const rule of ['geometric', '', 1, null]) {
    await assert.rejects(World.create({ device, maxBodies: 1, restitutionCombine: rule as never }), /restitutionCombine/);
  }
  const w = await World.create({ device, maxBodies: 1 });
  try {
    for (const value of [NaN, Infinity, -0.1, 1.01, '1', true, null]) {
      assert.throws(() => w.addBox({ size: [1, 1, 1], restitution: value as never }), /restitution/);
    }
    assert.ok(w.addSphere({ radius: 1, restitution: 1 }));
  } finally { w.destroy(); }
});
