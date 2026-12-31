// STE-4405. The car yard's time step, solve budget and brick dimensions. The collision
// boxes here have exactly the drawn dimensions. Nothing holds the courses together.
import assert from 'node:assert/strict';
import { World, type Body, type Vec3 } from '../src/lib/index.ts';
import { random } from '../tests/helpers/meshes.ts';
import { gpuTest } from './device.ts';

async function settling(device: GPUDevice, margin: number) {
  const world = await World.create({ device, maxBodies: 192, dt: 1 / 240, iterations: 5, contactMargin: margin,
    bodyFrameInertia: true, sharedFrictionPenalty: true, startAtRestHeldUp: true });
  try {
    world.addBox({ fixed: true, size: [30, 1, 30], position: [0, -0.5, 0], friction: 1 });
    const stacks: Body[] = [];
    // Stagger the bricks by half a length. A 1 mm horizontal joint separates neighbours.
    const stack = (x: number, courses: number, columns: number, size: Vec3, density: number) => {
      const [width, height] = size;
      const top: Body[] = [];
      for (let row = 0; row < courses; row++) {
        const stagger = columns > 1 && row % 2 === 1;
        // On alternate courses use a half brick at each end, as in the car yard.
        for (let i = 0; i < columns + Number(stagger); i++) {
          const half = stagger && (i === 0 || i === columns);
          const centre = !stagger ? i + 0.5 : i === 0 ? 0.25 : i === columns ? columns - 0.25 : i;
          const position: Vec3 = [x + centre * (width + 0.001), (row + 0.5) * height, 0];
          const body = world.addBox({ size: half ? [(width - 0.001) / 2, height, size[2]] : size, position, density, friction: 0.7 })!;
          stacks.push(body);
          if (row === courses - 1) top.push(body);
        }
      }
      return () => top.map(b => (courses - 0.5) * height - b.position[1]);
    };
    const drops = [
      stack(-6, 15, 6, [0.44, 0.15, 0.22], 1700),
      stack(-2, 8, 1, [0.6, 0.3, 0.3], 1300),
      stack(0, 5, 1, [0.8, 0.8, 0.8], 100),
    ];
    // A separate unstructured pile. Drop 3 layers of 4×4 cubes into a 1.2 m square bin.
    for (const sign of [-1, 1]) {
      world.addBox({ fixed: true, size: [0.2, 2, 1.6], position: [4 + sign * 0.7, 1, 0] });
      world.addBox({ fixed: true, size: [1.2, 2, 0.2], position: [4, 1, sign * 0.7] });
    }
    const rand = random(37), pile: Body[] = [];
    for (let i = 0; i < 48; i++) {
      const angle = rand() * Math.PI;
      const position: Vec3 = [4 + (i % 4 - 1.5) * 0.28, 0.4 + 0.36 * Math.floor(i / 16), (Math.floor(i / 4) % 4 - 1.5) * 0.28];
      pile.push(world.addBox({ size: [0.19, 0.19, 0.19], position, rotation: [0, Math.sin(angle), 0, Math.cos(angle)],
        velocity: [rand() - 0.5, -1, rand() - 0.5], friction: 0.6 })!);
    }
    const speed = (bodies: Body[]) => Math.max(...bodies.map(b => Math.hypot(...b.velocity)));
    let stackSpeed = 0, pileSpeed = 0;
    for (let step = 30; step <= 1440; step += 30) {
      for (let i = 0; i < 30; i++) world.step();
      await world.read();
      if (step >= 1200) {
        stackSpeed = Math.max(stackSpeed, speed(stacks));
        pileSpeed = Math.max(pileSpeed, speed(pile));
      }
      for (const { position: [x, y, z] } of pile) {
        assert.ok(Math.abs(x - 4) < 0.6 && Math.abs(z) < 0.6 && y > 0 && y < 2, `escape at step ${step}, margin ${margin}`);
      }
    }
    const { heldSteps, overflowSteps } = await world.readContactStorage();
    assert.equal(heldSteps, 0);
    assert.equal(overflowSteps, 0);
    return { drops: drops.map(drop => drop()), stackSpeed, pileSpeed };
  } finally {
    world.destroy();
  }
}

gpuTest('contact margin: a wall, stacks and a dropped pile at the car yard step size', async device => {
  for (const margin of [0.01, 0.001]) {
    const { drops, stackSpeed, pileSpeed } = await settling(device, margin);
    // The whole stack should lose one margin per course, plus a small solver residual.
    for (const [i, courses] of [15, 8, 5].entries()) {
      for (const drop of drops[i]) {
        assert.ok(Math.abs(drop - courses * margin) < 0.002, `${courses} courses at ${margin} m lost ${drop} m`);
      }
    }
    assert.ok(stackSpeed < 0.01, `stacks at ${margin} m still moving at ${stackSpeed} m/s`);
    assert.ok(pileSpeed < 0.02, `pile at ${margin} m still moving at ${pileSpeed} m/s`);
  }
});

gpuTest('contact margin: rigid, particle and particle-pair contacts share a World and respect their caps', async device => {
  const world = await World.create({ device, maxBodies: 4, maxParticles: 8, dt: 1 / 120,
    contactMargin: 0.002, particleMarginFraction: 0.05, particlePairMarginFraction: 0.025 });
  try {
    world.addBox({ fixed: true, size: [12, 1, 12], position: [0, -0.5, 0] });
    // Start 0.1 mm inside contact to avoid selecting a side of a zero-gap tie.
    const rigid = world.addSphere({ radius: 0.2, position: [-2, 0.1999, 0] })!;
    const large = world.addParticles({ radius: 0.06, positions: [-1, 0.0599, 0] })!;
    const small = world.addParticles({ radius: 0.02, positions: [0, 0.0199, 0] })!;
    const pair = world.addParticles({ radius: 0.02, positions: [1, 0.1, 0, 1, 0.1399, 0], masses: [0, 1] })!;
    world.setSelfCollision(pair, true);
    for (let i = 0; i < 480; i++) world.step();
    await world.read();
    const depths = [0.2 - rigid.position[1], 0.06 - large.positions[1], 0.02 - small.positions[1], 0.14 - pair.positions[4]];
    for (const [i, expected] of [0.002, 0.002, 0.001, 0.0005].entries()) {
      assert.ok(Math.abs(depths[i] - expected) < 5e-5, `contact ${i}, expected ${expected} m, got ${depths[i]} m`);
    }
    const snapshot = await world.save();
    const { heldSteps, overflowSteps } = await world.readContactStorage();
    assert.equal(heldSteps, 0);
    assert.equal(overflowSteps, 0);
    world.solver.params.contactMargin = 0.01;
    await world.restore(snapshot);
    assert.equal(world.contactMargin, 0.002);
  } finally {
    world.destroy();
  }
});
