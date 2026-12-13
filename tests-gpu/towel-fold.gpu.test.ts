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
    assert.ok(Math.max(...gaps) < .03);
    // A compressed heap can also put the edges close together. Check that
    // the fold retains its width, half-depth and layer order across the towel.
    const { topology, set } = run.cloth;
    const at = (row: number, col: number, axis: number) =>
      set.positions[3 * topology.renderToParticle[25 * row + col] + axis];
    for (const row of [0, 12, 24]) assert.ok(at(row, 24, 0) - at(row, 0, 0) > .9);
    for (let col = 0; col < 25; col++) {
      assert.ok(at(12, col, 2) - at(0, col, 2) > .43);
      assert.ok(at(18, col, 1) > at(6, col, 1));
      assert.ok(at(24, col, 1) > at(0, col, 1));
    }
    run.geometry.dispose();
  } finally { world.destroy(); }
});
