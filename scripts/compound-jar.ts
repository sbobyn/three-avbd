// STE-4441. Compare one 16-part jar with its separate staves under the same 255 sweets.
// node --experimental-transform-types --import ./scripts/use-source.ts scripts/compound-jar.ts
import assert from 'node:assert/strict';
import { BODIES, buildSweets, JAR, WORLD } from '../examples/sweets-scene.ts';
import { World } from '../src/lib/index.ts';
import type { StepProfile } from '../src/avbd3d/gpu/solver.ts';
import { device, skip } from '../tests-gpu/device.ts';

if (!device || skip || !device.features.has('timestamp-query')) {
  console.log('Skipped', skip || 'GPU timestamps unavailable');
  process.exit(0);
}
const middle = (a: number[]) => a.slice().sort((a, b) => a - b)[a.length >> 1];
const modes = ['separate', 'compound'] as const;
const worlds: World[] = [];
try {
  for (const mode of modes) {
    const w = await World.create({ device, maxBodies: BODIES, ...WORLD });
    worlds.push(w);
    const scene = await buildSweets(w, undefined, mode);
    assert.equal(scene.jar.length, mode === 'separate' ? JAR.staves + 1 : 1);
    const stats = await w.solver.readCounters();
    assert.equal(stats.heldSteps, 0);
    assert.equal(stats.overflowSteps, 0);
    assert.equal(stats.geometryTruncated ?? 0, 0);
    console.log(mode, scene.jar.length, 'jar bodies', stats);
  }
  // Alternate the order to distribute changes in GPU load. The fill above warms the pipelines.
  const profiles: StepProfile[][] = [[], []];
  for (let r = 0; r < 81; r++) {
    for (const i of [r % 2, 1 - r % 2]) {
      const w = worlds[i];
      const profile = new Promise<StepProfile>((resolve) => w.solver.profileNextStep(resolve));
      w.step();
      profiles[i].push(await profile);
    }
  }
  const costs = profiles.map((p, i) => {
    const collision = middle(p.map((t) => t.collision));
    assert.ok(collision > 0, 'nonzero collision timestamps');
    console.log(modes[i], p.length, 'steps, median ms', { collision, total: middle(p.map((t) => t.total)) });
    return collision;
  });
  console.log('Compound / separate collision time', (costs[1] / costs[0]).toFixed(3));
} finally {
  for (const w of worlds) w.destroy();
}
