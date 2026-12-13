import assert from 'node:assert/strict';
import { buildGrip, gripOptions, gripPlayback, gripSteps, padSize } from '../examples/cloth-grip-scene.ts';
import { World } from '../src/lib/index.ts';
import { gpuTest } from './device.ts';

gpuTest('unpinned swatch: lifting needs both pad closure and friction, opening releases it', async device => {
  for (const mode of ['open', 'frictionless', 'grip'] as const) {
    const world = await World.create({ device, ...gripOptions });
    try {
      const run = buildGrip(world, mode);
      try {
        const heights = [0.5];
        let overlap = 0;
        while (run.step < gripSteps.end) {
          run.advance();
          await world.read();
          const set = run.cloth.set;
          assert.ok(!set.pinHeld.some(Boolean));
          assert.ok(set.positions.every(Number.isFinite));
          heights.push(run.height());
          for (const pad of run.pads) {
            const centre = pad.position;
            const p = set.positions;
            for (let i = 0; i < p.length; i += 3) {
              const distance = Math.hypot(...padSize.map((size, j) =>
                Math.max(0, Math.abs(p[i + j] - centre[j]) - size / 2)));
              overlap = Math.max(overlap, run.cloth.radius - distance);
            }
          }
        }
        const stats = await world.readContactStorage();
        assert.equal(stats.overflowSteps, 0);
        assert.equal(stats.heldSteps, 0);
        const { lifted, release, end } = gripSteps;
        const drop = heights[release] - heights[end];
        console.log(mode, { lift: heights[lifted] - .5, hold: heights[release] - .5, drop, overlap });
        assert.ok(overlap < .0022);
        if (mode === 'grip') {
          for (const height of heights.slice(lifted, release + 1)) assert.ok(Math.abs(height - .68) < .01);
          assert.ok(drop > 2.4 && drop < 3, 'near free fall after opening');
        } else {
          assert.ok(heights[lifted] < 0, 'unsupported cloth must fall away');
        }
      } finally { run.geometry.dispose(); }
    } finally { world.destroy(); }
  }
});

gpuTest('grip lab: uneven frames and pauses retain exact samples across trial resets', async device => {
  for (const mode of ['grip', 'open', 'frictionless', 'grip'] as const) {
    const world = await World.create({ device, ...gripOptions });
    try {
      const run = buildGrip(world, mode);
      try {
        const playback = gripPlayback(world, run);
        assert.equal(playback.samples.size, 0);
        const deltas = [.05, .017, .009, .032];
        for (let i = 0; i < 150 && run.step < gripSteps.end; i++) {
          const before = run.step;
          playback.tick(0);
          assert.equal(run.step, before);
          const read = playback.tick(deltas[i % deltas.length]);
          if (read) {
            const step = run.step;
            playback.tick(.05);
            assert.equal(run.step, step);
            await read;
          }
        }
        assert.deepEqual([...playback.samples.keys()], [84, 150, 240]);
        const [lift, hold, end] = playback.samples.values();
        console.log('grip lab', mode, { lift: lift - .5, hold: hold - .5, drop: hold - end });
        if (mode === 'grip') {
          assert.ok(Math.abs(lift - .68) < .01 && Math.abs(hold - .68) < .01);
          assert.ok(hold - end > 2.4 && hold - end < 3);
        } else assert.ok(lift < 0 && hold < lift);
        playback.tick(.05);
        assert.equal(run.step, 240);
      } finally { run.geometry.dispose(); }
    } finally { world.destroy(); }
  }
});
