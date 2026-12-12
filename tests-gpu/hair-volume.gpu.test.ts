import assert from 'node:assert/strict';
import { buildHairVolume } from '../examples/hair-volume.ts';
import { StrandSolver } from '../src/hair/strand-solver.ts';
import { gpuTest } from './device.ts';

gpuTest('hair volume repels close and coincident vertices without pulling apart distant ones', async device => {
  // Two roots 1 cm apart. Free vertices are separated, compressed, then coincident.
  const rest = new Float32Array([0,0,0, 0,-.02,0, 0,-.04,0, 0,-.06,0,
    .01,0,0, .012,-.02,0, .007,-.04,0, 0,-.06,0]);
  const solver = new StrandSolver({ device, frameDt: 1 / 120, substeps: 8, iterations: 8, contactRadius: .003, friction: 0, colliders: [] },
    { positions: rest, verts: 4, masses: new Float32Array(8).fill(1e-6), stretchShear: 38, bendTwist: 3.5e-8, head: { position: [0,0,0], rotation: [0,0,0,1] } });
  const volume = buildHairVolume(device, solver.particles, rest, 4, [[0, 1]]);
  try {
    const history = new Float32Array(32);
    for (let i = 3; i < history.length; i += 4) history[i] = .25;
    device.queue.writeBuffer(solver.particles.vel, 0, history);
    const encoder = device.createCommandEncoder();
    const pass = encoder.beginComputePass();
    volume.encode(pass);
    pass.end();
    device.queue.submit([encoder.finish()]);
    const { vel } = await solver.read();
    for (let i = 0; i < 8; i++) {
      const vx = vel[4 * i];
      if (i % 4 < 2) assert.equal(vx, 0);
      else {
        assert.ok((i < 4 ? -vx : vx) > 0 && Math.abs(vx) <= .050001);
        assert.ok(Math.abs(vx + vel[4 * ((i + 4) % 8)]) < 1e-6);
      }
      assert.deepEqual([...vel.slice(4 * i + 1, 4 * i + 4)], [0, 0, .25]);
    }
  } finally {
    volume.destroy();
    solver.destroy();
  }
});
