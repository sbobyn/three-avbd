// Fake-device scenarios whose recorded logs are pinned from origin/main before GPU sleeping (S3,
// STE-3332) touched the source: a solver or World made without `sleep` must make, write, compile,
// bind and dispatch exactly what they record (tests/sleeping-gpu-host.test.ts).

import { GpuSolver3D, type GpuSolverOptions } from '../../src/avbd3d/gpu/solver.ts';
import { Particle, Rigid } from '../../src/avbd3d/ref/body.ts';
import { Capsule } from '../../src/avbd3d/ref/capsule.ts';
import { DistanceConstraint, Joint, Spring } from '../../src/avbd3d/ref/forces.ts';
import { Hinge } from '../../src/avbd3d/ref/hinge.ts';
import { Solver } from '../../src/avbd3d/ref/solver.ts';
import { SwingTwist } from '../../src/avbd3d/ref/swing-twist.ts';
import { sphere } from '../../src/avbd3d/shapes.ts';
import { World, type WorldOptions } from '../../src/lib/world.ts';
import { fakeDevice } from './fake-gpu-log.ts';

/** Rigid bodies: a ground, three boxes, a sphere, a joint, a spring and a world joint. */
export function rigidScene(): Solver {
  const ref = new Solver();
  new Rigid(ref, [10, 10, 1], 0, 0.5, [0, 0, -0.5]);
  const bs = [0, 1, 2].map((i) => new Rigid(ref, [0.5, 0.5, 0.5], 1, 0.5, [i * 0.6, 0, 0.3]));
  sphere(ref, 0.2, 1, 0.5, [0, 1, 0.2]);
  new Joint(ref, bs[0], bs[1], [0.3, 0, 0], [-0.3, 0, 0]);
  new Spring(ref, bs[1], bs[2], [0, 0, 0], [0, 0, 0], 100);
  new Joint(ref, null, bs[2], [1.2, 0, 1], [0, 0, 0], Infinity, 0);
  return ref;
}

/** The rigid scene with three particles, one on a distance element to a box, two on one between them. */
export function particleScene(): Solver {
  const ref = rigidScene();
  const p = [0, 1, 2].map((i) => new Particle(ref, 1, 0.05, [i * 0.3, -1, 0.2]));
  new DistanceConstraint(ref, ref.bodies[1], p[0], [0, 0, 0], [0, 0, 0], null);
  new DistanceConstraint(ref, p[1], p[2], [0, 0, 0], [0, 0, 0], 1000);
  return ref;
}

/** A ground, a capsule, two boxes on a hinge and two on a swing-twist ball joint. */
export function jointScene(): Solver {
  const ref = new Solver();
  new Rigid(ref, [10, 10, 1], 0, 0.5, [0, 0, -0.5]);
  new Capsule(ref, 0.1, 0.3, 1, 0.5, [2, 0, 0.2]);
  const h = [0, 1].map((i) => new Rigid(ref, [0.4, 0.4, 0.4], 1, 0.5, [i * 0.5, 0, 0.3]));
  new Hinge(ref, h[0], h[1], [0.25, 0, 0], [-0.25, 0, 0], [0, 0, 1]);
  const s = [0, 1].map((i) => new Rigid(ref, [0.4, 0.4, 0.4], 1, 0.5, [i * 0.5, 1, 0.3]));
  new SwingTwist(ref, s[0], s[1], [0.25, 0, 0], [-0.25, 0, 0], [0, 0, 0, 1]);
  return ref;
}

/** Each solver scenario's whole recorded log, with `extra` solver options. */
export const solverScenarios: Record<string, (extra: GpuSolverOptions) => string[]> = {
  // Steps through the dense colours, a body and a joint added, a disabled body, manifold reuse and fixed colours
  rigid: (extra) => {
    const f = fakeDevice(8);
    // clashFallback: 'serial': this pins the pre-2026-12-06 default (lead's ruling, 2026-12-06, STE-3768)
    const gpu = new GpuSolver3D(f.device, rigidScene(), { clashFallback: 'serial', spatialSort: false, ...extra });
    gpu.step();
    gpu.addBody(new Rigid(new Solver(), [0.5, 0.5, 0.5], 1, 0.5, [0, 0, 2]));
    gpu.appendJoint(4, 5, [0, 0, 0.3], [0, 0, -0.3], Infinity, Infinity);
    gpu.step();
    gpu.setLifecycle(2, 2);
    gpu.step({ reuseManifolds: true });
    gpu.fixedColors = gpu.sequentialColors();
    gpu.step();
    return f.log;
  },
  // A particle region with distance elements, at 9 storage buffers (the hull narrowphase)
  particles: (extra) => {
    const f = fakeDevice(9);
    // clashFallback: 'serial': this pins the pre-2026-12-06 default (lead's ruling, 2026-12-06, STE-3768)
    const gpu = new GpuSolver3D(f.device, particleScene(), { clashFallback: 'serial', spatialSort: false, hulls: true, ...extra });
    gpu.step();
    gpu.step();
    return f.log;
  },
  // Capsules, hinges, swing-twist limits, kinematic targets and the holding overflow guard
  joints: (extra) => {
    const f = fakeDevice(8);
    // clashFallback: 'serial': this pins the pre-2026-12-06 default (lead's ruling, 2026-12-06, STE-3768)
    const gpu = new GpuSolver3D(f.device, jointScene(), { clashFallback: 'serial', spatialSort: false, maxTargets: 2, overflowGuard: 'hold', ...extra });
    gpu.step();
    gpu.writeTargets(0, [1, 1, 1, 0, 0, 0, 1]);
    gpu.linkTarget(0, { body: 0 });
    gpu.step();
    gpu.step({ targetFraction: 0.5 });
    return f.log;
  },
};

/**
 * A rigid World's life (tests/world-particles.test.ts rigidWorld): bodies, a joint, a spring, a
 * world joint, a reporting body, a kinematic move, bare and reusing steps, an update, a removal
 * and a reuse of its slot, then destroy.
 */
export async function rigidWorld(extra: Partial<WorldOptions>): Promise<string[]> {
  const f = fakeDevice();
  // clashFallback: 'serial': this pins the pre-2026-12-06 default (lead's ruling, 2026-12-06, STE-3768)
  const world = await World.create({ clashFallback: 'serial', device: f.device, maxBodies: 300, ...extra });
  world.addBox({ size: [10, 1, 10], position: [0, -0.5, 0], fixed: true });
  const boxes = [0, 1, 2].map((i) => world.addBox({ size: [0.5, 0.5, 0.5], position: [i * 0.6, 0.3, 0], reportContacts: i === 0 })!);
  const ball = world.addSphere({ radius: 0.2, position: [0, 1, 1] })!;
  world.addJoint(boxes[0], boxes[1], { anchorA: [0.3, 0, 0], anchorB: [-0.3, 0, 0] });
  world.addSpring(boxes[1], boxes[2], { stiffness: 100 });
  world.addWorldJoint(ball, { anchorWorld: [0, 2, 1] });
  const paddle = world.addBox({ size: [1, 0.2, 1], position: [3, 0.1, 0], fixed: true })!;
  world.step();
  paddle.moveTo([3.5, 0.1, 0]);
  world.update(3 / 60);
  boxes[2].set({ velocity: [1, 0, 0] });
  boxes[1].applyImpulse([0, 1, 0]);
  world.step({ reuseManifolds: true });
  boxes[2].remove();
  world.addBox({ size: [0.5, 0.5, 0.5], position: [0, 2, 0] });
  world.update(2 / 60);
  world.destroy();
  return f.log;
}
