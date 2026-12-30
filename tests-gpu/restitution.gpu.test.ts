import assert from 'node:assert/strict';
import { B_VEL, BODY_FLOATS } from '../src/avbd3d/gpu/layout.ts';
import { GpuSolver3D } from '../src/avbd3d/gpu/solver.ts';
import { Capsule } from '../src/avbd3d/ref/capsule.ts';
import { Joint } from '../src/avbd3d/ref/forces.ts';
import { Solver } from '../src/avbd3d/ref/solver.ts';
import { sphere } from '../src/avbd3d/shapes.ts';
import { gpuTest } from './device.ts';

function train(n: number, gpu: boolean) {
  const s = new Solver();
  if (n === 2) s.gravity = 0;
  for (let i = 0; i < n; i++) {
    const b = gpu ? sphere(s, 0.5, 1, 0.5, [i, 0, 0]) : new Capsule(s, 0.5, 0, 1, 0.5, [i, 0, 0]);
    b.restitution = 1;
    if (n === 5) new Joint(s, null, b, [i, 0, 4], [0, 0, 4]);
  }
  if (n === 5) {
    s.bodies[0].velocityLin[0] = 4;
    s.bodies[0].velocityAng[1] = -1;
  } else {
    s.bodies[0].velocityLin[0] = 3;
    s.bodies[1].velocityLin[0] = -1;
  }
  return s;
}

gpuTest('elastic exchange and a five-ball cradle agree with the reference', async device => {
  for (const n of [2, 5]) {
    const s = train(n, false);
    s.step();
    const g = new GpuSolver3D(device, train(n, true), { spatialSort: false });
    try {
      g.step();
      const data = await g.readBodies();
      const velocities = s.bodies.map((_, i) => data.slice(i * BODY_FLOATS + B_VEL, i * BODY_FLOATS + B_VEL + 3));
      console.log('exchange', n, velocities);
      for (const [i, v] of velocities.entries()) assert.ok(Math.abs(v[0] - s.bodies[i].velocityLin[0]) < 1e-5);
      if (n === 2) assert.ok(Math.abs(velocities[0][0] + velocities[1][0] - 2) <= 0.002);
      else {
        assert.ok(velocities[4][0] >= 3.6);
        assert.ok(velocities.slice(0, 4).every(v => Math.hypot(...v) < 0.4));
      }
    } finally { g.destroy(); }
  }
});
