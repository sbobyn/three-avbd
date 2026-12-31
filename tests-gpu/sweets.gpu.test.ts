// The sweets page (STE-4440, 2026-12-30; examples/sweets-scene.ts): a jar made of hull parts holds jelly beans (capsules) and
// cut gems (hulls) at their true size, and pours them onto a tray. Bounds, written before the first run:
//   1. Filled: every sweet inside the jar's glass or resting on those that are, none under its floor or through its wall.
//   2. Poured (tipped to 120° over 3 s, then 3 s more): none under the tray, at most 5 % still in the jar or off the tray, and at
//      the end the fastest is under 10 cm/s.
//   3. Refilled: a second later every sweet is inside the glass again.
import assert from 'node:assert/strict';
import { BODIES, buildSweets, JAR, RATE, SWEETS, TRAY, WORLD } from '../examples/sweets-scene.ts';
import { World } from '../src/lib/index.ts';
import { gpuTest } from './device.ts';

gpuTest('the sweets page: the jar holds its beans and gems, and pours them out', async (device) => {
  const world = await World.create({ device, maxBodies: BODIES, ...WORLD });
  try {
    const { beans, gems, tip, refill } = await buildSweets(world), all = [...beans, ...gems.flatMap((g) => g.bodies)];
    assert.equal(all.length, SWEETS);
    assert.ok(beans.length > 100 && gems.every((g) => g.bodies.length > 10), 'both kinds');
    const inside = (when: string) => {
      const cm = all.map((b) => b.position.map((x) => x * 100));
      const reach = Math.max(...cm.map(([x, , z]) => Math.hypot(x - JAR.x, z))), low = Math.min(...cm.map((p) => p[1])), top = Math.max(...cm.map((p) => p[1]));
      console.log(`${when}: farthest from the axis ${reach.toFixed(2)} cm of ${JAR.radius}, lowest ${low.toFixed(2)}, highest ${top.toFixed(2)} of ${JAR.height}; ${beans.length} beans`);
      assert.ok(reach < JAR.radius && low > JAR.floor + 0.3, `${when}: inside the glass`);
    };
    inside('filled');
    for (let i = 0; i < 6 * RATE; i += 4) {
      tip(Math.min(1, i / (3 * RATE)) * (120 * Math.PI) / 180);
      world.update(4 / RATE);
      if (i % 40 === 0) await world.read();
    }
    await world.read();
    const end = all.map((b) => b.position.map((x) => x * 100)), fast = Math.max(...all.map((b) => Math.hypot(...b.velocity)));
    // Over the board or its rims; one that rolled over a rim lies on the table, lower than the board, and counts as off the tray
    const over = end.filter((p) => Math.abs(p[0]) < TRAY.long / 2 + 1 && Math.abs(p[2]) < TRAY.wide / 2 + 1);
    const under = over.filter((p) => p[1] < 0.3).length, out = over.filter((p) => p[1] < 4).length - under;
    console.log(`poured: ${out} of ${SWEETS} on the tray, ${under} under it, the fastest at ${(fast * 100).toFixed(1)} cm/s`);
    assert.equal(under, 0);
    assert.ok(out >= 0.95 * SWEETS && fast < 0.1);
    refill();
    for (let i = 0; i < RATE; i += 4) { tip(0); world.update(4 / RATE); }
    await world.read();
    inside('refilled');
  } finally {
    world.destroy();
  }
});
