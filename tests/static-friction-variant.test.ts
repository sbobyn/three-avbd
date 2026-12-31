// STE-4407. Check the modules actually selected by World, including lazy recompilation.
import assert from 'node:assert/strict';
import { test } from 'node:test';
import { GpuSolver3D } from '../src/avbd3d/gpu/solver.ts';
import { contactsWGSL } from '../src/avbd3d/gpu/wgsl-collision.ts';
import { staticFrictionFloorWGSL } from '../src/avbd3d/gpu/wgsl-static-friction.ts';
import { Solver } from '../src/avbd3d/ref/solver.ts';
import { World, type WorldOptions } from '../src/lib/world.ts';
import { fakeDevice } from './helpers/fake-gpu-log.ts';

async function compile(options: Partial<WorldOptions>) {
  const f = fakeDevice(8);
  const world = await World.create({ device: f.device, maxBodies: 8, ...options });
  try {
    world.addHeightfield({ heights: new Float32Array(9), rows: 3, columns: 3, size: [4, 4] });
    world.addCapsule({ radius: 0.1, halfLength: 0.2, position: [0, 1, 0] });
    world.addCompound({ parts: [{ shape: 'box', size: [1, 1, 1], position: [0, 0, 0] }], position: [1, 1, 0] });
    world.step();
    return {
      modules: f.log.filter(line => line.startsWith('module ')).map(line => line.slice(7)),
      layouts: f.layouts, floor: world.solver.staticFrictionFloor, release: world.solver.releaseSlidingAnchors,
    };
  } finally { world.destroy(); }
}

test('staticFrictionFloor reaches every warm start and composes with anchor release, CCD and friction combining', async () => {
  const off = await compile({});
  assert.equal(off.floor, false);
  assert.equal(off.release, false);
  assert.ok(off.modules.every(code => !code.includes('staticContactPenalty')));
  assert.deepEqual(await compile({ staticFrictionFloor: false }), off);

  for (const extra of [{}, { ccd: true, maxParticles: 2, particleMarginFraction: 0.1, stickByForce: true, frictionCombine: 'min' }] as const) {
    const anchors = await compile({ ...extra, releaseSlidingAnchors: true });
    const on = await compile({ ...extra, staticFrictionFloor: true });
    assert.ok(on.floor && on.release);
    assert.deepEqual(on.layouts, anchors.layouts);
    assert.equal(on.modules.length, anchors.modules.length);
    let direct = 0, staged = 0;
    for (const [i, code] of on.modules.entries()) {
      const matched = code.includes('fn copyContacts('), emitted = code.includes('fn emitStaged(');
      if (matched) direct++;
      if (emitted) staged++;
      if (!matched && !emitted) { assert.equal(code, anchors.modules[i]); continue; }
      assert.equal(code.split(' = staticContactPenalty(').length - 1, matched ? 2 : 1);
      assert.ok(code.includes('fn slidingAtCone('));
      if (emitted) assert.ok(code.includes('stick, lam, geo.w)'));
      if (matched && 'frictionCombine' in extra) assert.ok(code.includes('stick, lam, min(bodies[a].pos.w, bodies[b].pos.w))'));
    }
    assert.ok(direct && staged);
  }
});

test('staticFrictionFloor rejects invalid flags, custom contacts and a missing warm start', async () => {
  const { device } = fakeDevice(8);
  await assert.rejects(World.create({ device, maxBodies: 4, staticFrictionFloor: 1 as never }), /staticFrictionFloor must be true or false/);
  assert.throws(() => new GpuSolver3D(device, new Solver(), { staticFrictionFloor: null as never }), /staticFrictionFloor must be boolean/);
  assert.throws(() => new GpuSolver3D(device, new Solver(), { staticFrictionFloor: true, shaders: { contacts: contactsWGSL } }), /staticFrictionFloor needs the built-in contact shaders/);
  assert.throws(() => staticFrictionFloorWGSL('', false), /staticFrictionFloorWGSL: .*found 0/);
});
