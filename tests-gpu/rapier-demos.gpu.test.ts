// The Rapier demo page's scenes in both engines (examples/rapier-demos-*.ts): at its smallest size each builds in a World,
// runs a second and a half without a GPU error or a lost contact, and its moving bodies are, on average, where Rapier has
// them: within 3% of the camera's distance (set before measuring; the engines differ in detail, not in what happens).
import assert from 'node:assert/strict';
import { AvbdSide } from '../examples/rapier-demos-avbd.ts';
import { RapierSide } from '../examples/rapier-demos-rapier.ts';
import { DEMOS, turnBy, type V3 } from '../examples/rapier-demos-scenes.ts';
import { gpuTest } from './device.ts';

const STEPS = 90, dt = 1 / 60;
for (const d of DEMOS) gpuTest(`rapier demos: ${d.name} ends up in the same place in both engines`, async device => {
  const stage = d.build(d.counts[0]), rapier = await RapierSide.create(d.build(d.counts[0]), { dt, sleep: true });
  const avbd = await AvbdSide.create(stage, { device, dt, sleep: true, spare: 4 });
  try {
    for (let i = 0; i < STEPS; i++) {
      rapier.step();
      avbd.step();
      if (i % 4 === 3) await avbd.world.read();
    }
    await avbd.world.read();
    const counters = await avbd.world.solver.readCounters();
    assert.equal(avbd.world.error, null);
    assert.equal(counters.overflow, 0, 'contacts lost');
    const poses = new Float32Array(stage.bodies.length * 8), mean = { rapier: [0, 0, 0], avbd: [0, 0, 0] };
    rapier.poses(poses);
    let count = 0;
    stage.bodies.forEach((b, i) => {
      if ((b.type ?? 'dynamic') !== 'dynamic') return;
      // A World body's frame is its centre of mass; Rapier's is the scene's
      const [piece] = avbd.bodies[i], at = [...poses.subarray(i * 8, i * 8 + 3)] as V3, turn = [...poses.subarray(i * 8 + 4, i * 8 + 8)] as [number, number, number, number];
      const centre = turnBy(turn, piece.at);
      for (let k = 0; k < 3; k++) { mean.rapier[k] += at[k] + centre[k]; mean.avbd[k] += piece.body.position[k]; }
      count++;
    });
    const apart = Math.hypot(...mean.rapier.map((v, k) => v - mean.avbd[k])) / count, reach = Math.hypot(...stage.view[0].map((v, k) => v - stage.view[1][k]));
    assert.ok(apart <= 0.03 * reach, `${apart.toFixed(3)} m apart, ${(0.03 * reach).toFixed(3)} allowed`);
  } finally { avbd.destroy(); rapier.destroy(); }
});
