// The scene file page's samples (examples/scenes/*.scene.json; STE-3288, 2026-12-08) load with World.load from
// their JSON, as the page loads them, and step: every body stays finite, the pyramid's ball reaches it, and the
// hinged door turns under its motor. A check that the files run, not a quality claim; headless Dawn only.

import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { gpuTest } from './device.ts';
import { World } from '../src/lib/index.ts';

const sample = (name: string) => readFileSync(new URL(`../examples/scenes/${name}.scene.json`, import.meta.url), 'utf8');

async function run(device: GPUDevice, name: string, steps: number) {
  const loaded = await World.load(sample(name), { device });
  for (let k = 0; k < steps; k++) loaded.world.step();
  await loaded.world.read();
  for (const [i, b] of loaded.bodies.entries()) assert.ok([...b.position, ...b.rotation].every(Number.isFinite), `${name}: body ${i} is not finite`);
  return loaded;
}

gpuTest('scene file samples: the pyramid sample loads and its ball rolls into the pyramid', async (device) => {
  const { world, bodies, spec } = await run(device, 'pyramid', 90);
  try {
    assert.equal(bodies.length, spec.bodies.length);
    const ball = bodies[bodies.length - 1];
    assert.ok(ball.position[1] > -10 + 5, `the ball moved toward the pyramid (y ${ball.position[1]})`);
  } finally { world.destroy(); }
});

gpuTest('scene file samples: the joints sample loads its chain and motorized hinge, and the door turns', async (device) => {
  const { world, bodies, joints, spec } = await run(device, 'joints', 60);
  try {
    assert.equal(joints.length, spec.constraints.length);
    const door = bodies[bodies.length - 1];
    const turn = 2 * Math.acos(Math.min(1, Math.abs(door.rotation[3])));
    assert.ok(turn > 0.3, `the door turned ${turn} rad in 1 s under a 1 rad/s motor`);
  } finally { world.destroy(); }
});
