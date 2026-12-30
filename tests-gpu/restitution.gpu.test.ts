import assert from 'node:assert/strict';
import { B_ANGVEL, B_POS, B_ROT, B_VEL, BODY_FLOATS } from '../src/avbd3d/gpu/layout.ts';
import { GpuSolver3D } from '../src/avbd3d/gpu/solver.ts';
import { Capsule } from '../src/avbd3d/ref/capsule.ts';
import { Joint } from '../src/avbd3d/ref/forces.ts';
import { Solver } from '../src/avbd3d/ref/solver.ts';
import { sphere } from '../src/avbd3d/shapes.ts';
import { Rigid } from '../src/avbd3d/ref/body.ts';
import { energy, tiltedPlank } from '../tests/helpers/plank.ts';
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

gpuTest('a tilted plank keeps its energy in an elastic hit, with the moments about its own axes', async device => {
  const s = new Solver();
  s.gravity = 0;
  new Rigid(s, [40, 40, 1], 0, 0, [0, 0, -0.5]).restitution = 1;
  const plank = tiltedPlank(s), before = energy(plank);
  const g = new GpuSolver3D(device, s, { bodyFrameInertia: true, spatialSort: false });
  try {
    let v = [0, 0, -4], w = [0, 0, 0], kept = 1;
    for (let i = 0; i < 60 && !(v[2] > -3.9); i++) {
      g.step();
      const b = (await g.readBodies()).slice(BODY_FLOATS), at = (k: number, n: number) => [...b.slice(k, k + n)];
      v = at(B_VEL, 3); w = at(B_ANGVEL, 3);
      kept = energy({ mass: plank.mass, moment: plank.moment, velocityLin: v, velocityAng: w, positionAng: at(B_ROT, 4) }) / before;
    }
    console.log('plank', { kept, spin: Math.hypot(...w) });
    assert.ok(Math.hypot(...w) > 1, 'it hit, and turns');
    assert.ok(Math.abs(kept - 1) < 0.01, String(kept));
  } finally { g.destroy(); }
});

gpuTest('a tumbling plank bouncing under gravity for 5 s never builds up energy', async device => {
  for (const mu of [0, 0.5]) {
    const make = () => {
      const s = new Solver();
      s.bodyFrameInertia = true;
      const floor = new Rigid(s, [40, 40, 1], 0, mu, [0, 0, -0.5]), plank = tiltedPlank(s);
      floor.restitution = 1;
      plank.friction = mu;
      plank.positionLin[2] = 2;
      plank.initialLin.set(plank.positionLin);
      return { s, plank };
    };
    const { s, plank } = make(), ref = make();
    const total = (b: Parameters<typeof energy>[0], z: number) => energy(b) - plank.mass * s.gravity * z;
    const start = total(plank, 2), g = new GpuSolver3D(device, s, { bodyFrameInertia: true, spatialSort: false });
    try {
      let peak = 0, left = 0, hits = 0, falling = true;
      for (let i = 0; i < 300; i++) {
        g.step();
        ref.s.step();
        const b = (await g.readBodies()).slice(BODY_FLOATS), at = (k: number, n: number) => [...b.slice(k, k + n)], v = at(B_VEL, 3);
        left = total({ mass: plank.mass, moment: plank.moment, velocityLin: v, velocityAng: at(B_ANGVEL, 3), positionAng: at(B_ROT, 4) }, at(B_POS, 3)[2]) / start;
        peak = Math.max(peak, left);
        if (falling && v[2] > 0) hits++;
        falling = v[2] < 0;
      }
      console.log('tumbling', { mu, peak, left, hits, reference: total(ref.plank, ref.plank.positionLin[2]) / start });
      assert.ok(peak < 1.0005, `${mu}: ${peak}`);
      assert.ok(hits > 4, `it bounced ${hits} times`);
    } finally { g.destroy(); }
  }
});
