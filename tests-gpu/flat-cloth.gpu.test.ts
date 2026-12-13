import { countCrossings } from '../examples/nedo-twist-scene.ts';
import assert from 'node:assert/strict';
import { Quaternion, Vector3 } from 'three';
import { World } from '../src/lib/index.ts';
import { flatClothOptions, flatClothSteps, buildFlatCloth, jawSize, tableTop } from '../examples/flat-cloth-scene.ts';
import { gripPlayback } from '../examples/cloth-grip-scene.ts';
import { gpuTest } from './device.ts';

const { lifted, release, end } = flatClothSteps;
for (const mode of ['grip', 'open', 'frictionless'] as const) {
  gpuTest('motorized flat cloth pickup with ' + mode + ' jaws', async device => {
    const world = await World.create({ device, ...flatClothOptions });
    try {
      const run = buildFlatCloth(world, mode);
      try {
        const v = new Vector3(), q = new Quaternion(), center = new Vector3();
        const heights = [.011];
        const initial = run.geometry.attributes.position;
        assert.equal(initial.count, 77);
        for (let i = 0; i < initial.count; i++) assert.equal(initial.getY(i), Math.fround(tableTop + .011));
        let maxCross = 0;
        let minHold = Infinity, minCenter = Infinity, maxOverlap = 0, minBilateral = Infinity;
        while (run.step < end) {
          run.advance();
          await world.read();
          const { positions, pinHeld } = run.cloth.set;
          assert.ok(!pinHeld.some(Boolean) && positions.every(Number.isFinite));
          heights.push(run.height());
          maxCross = Math.max(maxCross,countCrossings(positions,run.cloth.topology.edges,run.cloth.topology.triangles));
          const holding = run.step >= lifted && run.step <= release;
          for (const { jaw } of run.fingers) {
            q.fromArray(jaw.rotation).invert();
            center.fromArray(jaw.position);
            let near = 0;
            for (let i = 0; i < positions.length; i += 3) {
              v.fromArray(positions, i);
              assert.ok(Math.abs(v.x-.64) < .5 && Math.abs(v.z) < .5);
              minCenter = Math.min(minCenter, v.y-tableTop);
              if (holding) minHold = Math.min(minHold, v.y-tableTop);
              v.sub(center).applyQuaternion(q);
              const gap = Math.hypot(...jawSize.map((d,j) => Math.max(0, Math.abs(v.getComponent(j))-d/2))) - run.cloth.radius;
              maxOverlap = Math.max(maxOverlap,-gap);
              if (gap < .001) near++;
            }
            if (holding) minBilateral = Math.min(minBilateral, near);
          }
          if (holding) assert.ok(run.beam.position[1] > .50, 'arm reaches the raised position with any jaw mode');
        }
        const stats = await world.readContactStorage();
        assert.equal(stats.heldSteps, 0);
        assert.equal(stats.overflowSteps, 0);
        assert.equal(maxCross, 0, 'no sampled self crossings');
        assert.ok(minCenter > -.004 && maxOverlap < .004);
        assert.ok(heights[end] > 0 && heights[end] < .03);
        if (mode === 'grip') {
          assert.ok(minHold > .05 + run.cloth.radius, 'all particles clear the table');
          assert.ok(minBilateral > 0, 'both jaws remain next to cloth');
          assert.ok(heights.slice(lifted,release+1).every(h => h > .13));
          assert.ok(heights[release] - heights[end] > .1);
        } else {
          assert.ok(Math.max(...heights) < .011 + .015);
          assert.ok(heights[lifted] < .015 && heights[release] < .015);
        }
      } finally { run.geometry.dispose(); }
    } finally { world.destroy(); }
  });
}

gpuTest('arm raises and releases flat cloth through variable display cadence', async device => {
  const world = await World.create({ device, ...flatClothOptions });
  try {
    const run = buildFlatCloth(world);
    try {
      const playback = gripPlayback(world,run,flatClothSteps);
      for (let frame = 0; frame < 180 && run.step < end; frame++) {
        const read = playback.tick(frame % 2 ? .05 : .009);
        if (read) await read;
      }
      assert.deepEqual([...playback.samples.keys()], [lifted,release,end]);
      const [lift,hold,drop] = playback.samples.values();
      assert.ok(lift > .13 && hold > .13 && drop < .03);
    } finally { run.geometry.dispose(); }
  } finally { world.destroy(); }
});
