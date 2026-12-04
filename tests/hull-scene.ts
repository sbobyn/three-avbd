// The hull scene of tests/scene-world-hulls.test.ts and tests-gpu/scene-world-hulls.gpu.test.ts
// (STE-3664, 2026-12-04): a reference scene with hulls off their principal frames, written out as a spec.

import { convexHull, type HullShape } from '../src/avbd3d/hull.ts';
import { Rigid } from '../src/avbd3d/ref/body.ts';
import { Joint as RefJoint } from '../src/avbd3d/ref/forces.ts';
import { Solver } from '../src/avbd3d/ref/solver.ts';
import { hull } from '../src/avbd3d/shapes.ts';
import type { Quat, Vec3 } from '../src/lib/world.ts';
import { specFromSolver3D } from '../src/scene/reference3d.ts';
import type { SceneSpec3D } from '../src/scene/spec.ts';

/** v turned by unit quaternion q. */
export function rotate(q: Quat, v: Vec3): Vec3 {
  const [x, y, z, w] = q;
  const t = [2 * (y * v[2] - z * v[1]), 2 * (z * v[0] - x * v[2]), 2 * (x * v[1] - y * v[0])];
  return [v[0] + w * t[0] + (y * t[2] - z * t[1]), v[1] + w * t[1] + (z * t[0] - x * t[2]), v[2] + w * t[2] + (x * t[1] - y * t[0])];
}
export function multiply(a: Quat, b: Quat): Quat {
  return [
    a[3] * b[0] + a[0] * b[3] + a[1] * b[2] - a[2] * b[1],
    a[3] * b[1] - a[0] * b[2] + a[1] * b[3] + a[2] * b[0],
    a[3] * b[2] + a[0] * b[1] - a[1] * b[0] + a[2] * b[3],
    a[3] * b[3] - a[0] * b[0] - a[1] * b[1] - a[2] * b[2],
  ];
}
const turn = (axis: Vec3, angle: number): Quat => {
  const n = Math.hypot(...axis);
  return [axis[0] / n * Math.sin(angle / 2), axis[1] / n * Math.sin(angle / 2), axis[2] / n * Math.sin(angle / 2), Math.cos(angle / 2)];
};

/** Two hull shapes whose points are off their centre of mass and off their principal axes. */
export const HULL_POINTS: number[][] = [
  // A wedge
  [0.2, 0.1, 0.3, 1.4, 0.1, 0.3, 0.2, 0.9, 0.3, 0.2, 0.1, 0.8, 1.4, 0.1, 0.8, 0.2, 0.9, 0.8],
  // A skewed tetrahedron with a cut corner
  [-0.3, -0.2, 0.1, 0.9, -0.1, 0.0, 0.1, 0.8, 0.2, 0.2, 0.1, 0.9, 0.6, 0.5, 0.6],
];

/** The bodies of the hull scene: which shape (-1: a box), where its points' frame is placed, and its mass. */
export const HULL_BODIES: { shape: number; position: Vec3; rotation: Quat; mass: number }[] = [
  { shape: -1, position: [0, 0, -0.5], rotation: [0, 0, 0, 1], mass: 0 },
  { shape: 0, position: [-1.5, 0.3, 0.6], rotation: turn([1, 2, 0.5], 0.7), mass: 3 },
  { shape: 1, position: [0.4, -0.2, 0.7], rotation: turn([0, 1, 1], -1.1), mass: 2 },
  { shape: 0, position: [1.6, 0.5, 1.4], rotation: turn([1, 0, 0], 0.3), mass: 3 },
  { shape: -1, position: [-0.2, 1.4, 0.8], rotation: turn([0, 0, 1], 0.4), mass: 1 },
];

/** The scene in the reference, each hull at its principal frame (points' frame placement plus its centre and rotation), as a spec. */
export function hullSceneSpec(): { spec: SceneSpec3D; shapes: HullShape[] } {
  const shapes = HULL_POINTS.map((p) => convexHull(p)!);
  const solver = new Solver();
  const bodies = HULL_BODIES.map((b) => {
    let body: Rigid;
    if (b.shape < 0) {
      body = new Rigid(solver, b.mass ? [0.6, 0.4, 0.3] : [8, 8, 1], b.mass ? 1 : 0, 0.5, b.position);
      body.positionAng.set(b.rotation);
    } else {
      const s = shapes[b.shape];
      const c = rotate(b.rotation, s.center);
      body = hull(solver, s, 1, 0.5, [b.position[0] + c[0], b.position[1] + c[1], b.position[2] + c[2]], multiply(b.rotation, s.rotation));
    }
    if (b.mass) {
      const k = b.mass / body.mass;
      body.mass = b.mass;
      body.moment.set([body.moment[0] * k, body.moment[1] * k, body.moment[2] * k]);
    }
    return body;
  });
  new RefJoint(solver, bodies[1], bodies[2], [0.3, 0, 0], [-0.2, 0.1, 0], Infinity, 0, Infinity);
  const spec = specFromSolver3D(solver, 'hulls');
  return { spec, shapes };
}
