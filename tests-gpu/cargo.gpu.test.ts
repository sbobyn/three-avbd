// A gameplay regression for the imported sample. Bounds from the initial M4 Max
// trial (2026-12-14) distinguish a real impact from a ball sailing over the crate.
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import { World } from 'three-avbd';
import { addCollider, cookCollider } from 'three-avbd/cook';
import { readProps } from '../examples/mesh-import.ts';
import { defaultTuning, readPreset, savePreset } from '../examples/mesh-settings.ts';
import { gpuTest } from './device.ts';

gpuTest('mesh lab: rolling cargo displaces the crate less after quadrupling its density', async device => {
  const bytes = await readFile(new URL('../public/samples/cargo.glb', import.meta.url));
  const parts = await readProps(Uint8Array.from(bytes).buffer);
  try {
    const [ramp, ball, crate] = parts;
    assert.deepEqual(parts.map(p => p.mode), ['static', 'sphere', 'box']);
    const settings = parts.map(p => defaultTuning(p.mode));
    for (const multiplier of [1, 4]) {
      settings[2].density = defaultTuning(crate.mode).density * multiplier;
      const [surface, rolling, target] = readPreset(parts, savePreset(parts, settings));
      const world = await World.create({ device, maxBodies: 40, dt: 1 / 120 });
      try {
        world.addBox({ fixed: true, size: [4, .1, 4], position: [0, -.05, 0] });
        assert.ok(world.addStaticMesh(ramp.geometry, { friction: surface.friction }));
        const sphere = addCollider(world, cookCollider(ball.geometry, { level: 'sphere' }),
          { density: rolling.density, friction: rolling.friction });
        const box = addCollider(world, cookCollider(crate.geometry, { level: 'box' }),
          { density: target.density, friction: target.friction });
        assert.ok(sphere && box);
        const start = box.position[0];
        for (let step = 0; step < 240; step++) world.step();
        await world.read();
        const travel = box.position[0] - start;
        assert.ok(sphere.position[0] > .3 && sphere.position[0] < box.position[0]);
        assert.ok(Math.abs(travel) < 1 && (multiplier === 1 ? travel > .08 : Math.abs(travel) < .05), String(travel));
      } finally { world.destroy(); }
    }
  } finally { for (const part of parts) part.geometry.dispose(); }
});
