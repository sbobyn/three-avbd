import { gripPlayback } from '../examples/cloth-grip-scene.ts';
import assert from 'node:assert/strict';
import { buildTableGrip, tableGripOptions, tableGripStartHeight, tableGripSteps, tablePadSize } from '../examples/table-grip-scene.ts';
import { World } from '../src/lib/index.ts';
import { gpuTest } from './device.ts';

gpuTest('table pickup: friction raises the unpinned tail, then release returns it to the table', async device => {
  for (const mode of ['grip', 'open', 'frictionless'] as const) {
    const world = await World.create({ device, ...tableGripOptions });
    try {
      const run = buildTableGrip(world, mode);
      try {
        const { lifted, release, end } = tableGripSteps;
        let minY = Infinity, maxY = -Infinity, maxPadOverlap = 0, minHoldY = Infinity;
        const heights = [tableGripStartHeight];
        while (run.step < end) {
          run.advance();
          await world.read();
          const { positions, pinHeld } = run.cloth.set;
          assert.ok(!pinHeld.some(Boolean));
          assert.ok(positions.every(Number.isFinite));
          heights.push(run.height());
          for (let i = 0; i < positions.length; i += 3) {
            const y = positions[i + 1];
            minY = Math.min(minY, y);
            maxY = Math.max(maxY, y);
            if (run.step >= lifted && run.step <= release) minHoldY = Math.min(minHoldY, y);
            assert.ok(Math.abs(positions[i]) < .5 && Math.abs(positions[i + 2]) < .5, 'inside tabletop footprint');
            for (const pad of run.pads) {
              const distance = Math.hypot(...tablePadSize.map((size, j) =>
                Math.max(0, Math.abs(positions[i + j] - pad.position[j]) - size / 2)));
              maxPadOverlap = Math.max(maxPadOverlap, run.cloth.radius - distance);
            }
          }
        }
        const stats = await world.readContactStorage();
        assert.equal(stats.heldSteps, 0);
        assert.equal(stats.overflowSteps, 0);
        console.log(mode, { lifted: heights[lifted], release: heights[release], end: heights[end],
          minHoldY, minY, maxY, maxPadOverlap });
        // Particle centres can briefly dip below the surface on landing.
        assert.ok(minY > -.004 && maxY < .3 && maxPadOverlap < .004);
        assert.ok(heights[end] > 0 && heights[end] < .03);
        if (mode === 'grip') {
          assert.ok(heights[12] < tableGripStartHeight, 'rest before lifting');
          assert.ok(minHoldY > .05 + run.cloth.radius, 'entire swatch clears the table');
          for (const height of heights.slice(lifted, release + 1)) assert.ok(height > tableGripStartHeight + .1);
          assert.ok(heights[release] - heights[end] > .1);
        } else {
          assert.ok(Math.max(...heights) < tableGripStartHeight + .015);
          assert.ok(heights[lifted] < .015 && heights[release] < .015);
        }
      } finally { run.geometry.dispose(); }
    } finally { world.destroy(); }
  }
});

gpuTest('table pickup playback pauses at the tabletop measurement steps', async device => {
  const world = await World.create({ device, ...tableGripOptions });
  try {
    const run = buildTableGrip(world, 'grip');
    try {
      const playback = gripPlayback(world, run, tableGripSteps);
      for (let frame = 0; frame < 180 && run.step < tableGripSteps.end; frame++) {
        const read = playback.tick(frame % 2 ? .05 : .009);
        if (read) {
          const before = run.step;
          playback.tick(.033);
          assert.equal(run.step, before);
          await read;
        }
      }
      assert.deepEqual([...playback.samples.keys()], [84, 180, 300]);
      const [lift, hold, end] = playback.samples.values();
      assert.ok(lift > .15 && hold > .15 && end < .03);
    } finally { run.geometry.dispose(); }
  } finally { world.destroy(); }
});
