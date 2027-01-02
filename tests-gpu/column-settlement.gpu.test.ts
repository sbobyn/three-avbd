// STE-4518. Check the full Q1 transient and the opt-in's boundary with other
// contacts. Keep the baseline measurements, even where the old setting fails.
import assert from 'node:assert/strict';
import { World } from '../src/lib/world.ts';
import { AVBD_CONFIGS } from '../tools/qualification-core.ts';
import { FLIGHT_STEPS, LIMITS, loadScene, SECONDS, WallTrace } from '../tools/stability-core.ts';
import { traceStack } from '../tools/stack-load.ts';
import { gpuTest } from './device.ts';

gpuTest('gravityWarmStart keeps all ten Q1 columns within the original centre and overlap limits', async device => {
  const scene = loadScene('rest-grid-100', 1);
  for (const { margin } of Object.values(AVBD_CONFIGS)) for (const gravityWarmStart of [false, true]) {
    const result = await traceStack(device, scene, margin, { gravityWarmStart });
    const { verdict, metrics, layers, firstDepth, firstUnloaded, firstMissing } = result;
    const label = `grid ${margin} m support=${gravityWarmStart}`;
    assert.ok('firstDrift' in result);
    console.log(label, verdict, JSON.stringify({ ...metrics, firstDepth, firstDrift: result.firstDrift, firstUnloaded, firstMissing }));
    const mm = (v: number) => +(v * 1000).toFixed(5);
    console.log('peak mm per layer [drop, closure, lateral]', JSON.stringify(layers.map(l => [mm(l.drop), mm(l.closure), mm(l.lateral)])));
    assert.deepEqual(result.unknown, [], label);
    assert.equal(metrics.outsideFloor, 0, label);
    assert.equal(firstMissing, null, label);
    if (!gravityWarmStart) {
      // B already meets the overlap limits. Both settings settle.
      assert.ok(!result.failed.includes('finalSpeed'), label);
      if (margin === 0.001) assert.equal(firstDepth, null, label);
      continue;
    }
    assert.equal(verdict, 'pass', label);
    assert.equal(firstUnloaded, null, label);
    assert.equal(result.firstDrift, null, label);
    for (let j = 0; j < 100; j++) {
      const weight = (10 - j % 10) * Math.abs(scene.gravity);
      for (const force of [result.initial[j], result.final[j]]) {
        assert.ok(Math.abs(force - weight) <= 0.001 * weight, `${label} body ${j + 1}: ${force} N vs ${weight} N`);
      }
    }
  }
});

// One World, disjoint contacts. Only the isolated resting box qualifies.
// The branched pile, frictionless incline and CCD shot must follow the ordinary solve.
gpuTest('gravityWarmStart preserves a pile, a sliding box and a 200 m/s wall shot beside a resting box', async device => {
  async function run(gravityWarmStart: boolean) {
    const w = await World.create({ device, gravity: [0, -9.81, 0], dt: 1 / 60, iterations: 10,
      ccd: { minSpeed: 2 }, maxBodies: 16, gravityWarmStart });
    try {
      w.addBox({ size: [24, 1, 24], position: [0, -0.5, 0], fixed: true });
      const rest = w.addBox({ size: [1, 1, 1], position: [-3, 0.5, 0] })!;
      const pile = [-0.65, 0.65].map(x => w.addBox({ size: [1, 1, 1], position: [x, 0.5, -6] })!);
      const bridge = w.addBox({ size: [2.4, 1, 1], position: [0, 1.5, -6] })!;
      const a = Math.PI / 6, rotation: [number, number, number, number] = [0, 0, Math.sin(a / 2), Math.cos(a / 2)];
      w.addBox({ size: [6, 1, 3], position: [0, 2, 6], fixed: true, rotation, friction: 0 });
      const slide = w.addBox({ size: [1, 1, 1], position: [-Math.sin(a), 2 + Math.cos(a), 6], rotation, friction: 0 })!;
      w.addBox({ size: [0.02, 4, 4], position: [0, 2, 0], fixed: true });
      const shot = w.addBox({ size: [0.1, 0.1, 0.1], position: [2 + 100 / 60, 2, 0], velocity: [-200, 0, 0] })!;
      const wall = new WallTrace(), motion: number[] = [];
      for (let step = 1; step <= 30; step++) {
        w.step();
        await w.read();
        if (w.error) throw w.error;
        if (step <= FLIGHT_STEPS) wall.add(shot, 'box', 200);
        for (const b of [...pile, bridge, slide, shot]) motion.push(...b.position, ...b.rotation, ...b.velocity, ...b.angularVelocity);
      }
      assert.equal(wall.summary().verdict, 'pass');
      assert.ok(bridge.position[1] > 1.45 && bridge.position[1] <= 1.5);
      assert.ok(slide.position[0] < -0.9 && slide.position[1] < 2.7);
      // Contacts retain 99% of the unspent margin per step. Check the
      // transient here and the settled centre over G7's last full second.
      const height30 = rest.position[1];
      console.log('rest support', gravityWarmStart, 'height at 30', height30);
      assert.ok(Math.abs(height30 - (gravityWarmStart ? 0.5 : 0.49 + 0.01 * 0.99 ** 30)) < 0.0005);
      let error = 0, speed = 0;
      for (let step = 31; step <= SECONDS * 60; step++) {
        w.step();
        if (step <= (SECONDS - 1) * 60) continue;
        await w.read();
        if (w.error) throw w.error;
        error = Math.max(error, Math.abs(rest.position[1] - (gravityWarmStart ? 0.5 : 0.49)));
        speed = Math.max(speed, Math.hypot(...rest.velocity));
      }
      console.log('rest support', gravityWarmStart, 'height at 480', rest.position[1], 'peak error', error, 'speed', speed);
      assert.ok(error < LIMITS.restError && speed <= LIMITS.finalSpeed);
      return motion;
    } finally { w.destroy(); }
  }
  const before = await run(false), after = await run(true);
  assert.equal(after.length, before.length);
  for (let i = 0; i < before.length; i++) assert.ok(Math.abs(before[i] - after[i]) < 1e-5,
    `component ${i}: ${after[i]} vs ${before[i]}`);
});
