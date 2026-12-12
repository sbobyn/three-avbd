import assert from 'node:assert/strict';
import { buildFold, finishStep, foldOptions, releaseStep } from '../examples/towel-fold-scene.ts';
import { World } from '../src/lib/index.ts';
import { gpuTest } from './device.ts';

gpuTest('assisted towel fold: release both edges and bring opposite corners together', async device => {
  const world = await World.create({ device, ...foldOptions });
  try {
    const run = buildFold(world);
    const crossings: number[] = [];
    while (run.step < finishStep) {
      run.advance();
      if (run.step % 30 === 0) {
        await world.read();
        crossings.push(run.crossings());
      }
      if (run.step === releaseStep) assert.equal(run.cloth.set.pinHeld.filter(Boolean).length, 6);
    }
    assert.ok(run.cloth.set.positions.every(Number.isFinite));
    assert.equal(run.cloth.set.pinHeld.filter(Boolean).length, 0);
    const stats = await world.readContactStorage();
    assert.equal(stats.overflowSteps, 0);
    assert.equal(stats.heldSteps, 0);
    const gaps = run.edgeGaps();
    console.log('Crossings every 30 steps', crossings);
    assert.deepEqual(crossings, Array(16).fill(0));
    console.log('Released edge gaps (m)', gaps.map(g => g.toFixed(3)));
    assert.ok(Math.max(...gaps) < .15);
    run.geometry.dispose();
  } finally { world.destroy(); }
});
