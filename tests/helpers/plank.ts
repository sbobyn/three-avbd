// A frictionless plank falling corner-first, its long axis along no world axis: whether an impact turns it by its own moments.
import { Rigid } from '../../src/avbd3d/ref/body.ts';
import { rotateInv, vec3 } from '../../src/avbd3d/ref/math.ts';
import type { Solver } from '../../src/avbd3d/ref/solver.ts';

export function tiltedPlank(s: Solver): Rigid {
  const plank = new Rigid(s, [1.6, 0.3, 0.2], 100, 0, [0, 0, 0.9], [0, 0, -4]);
  // Yaw 40 degrees, then pitch 30 (z up)
  const a = (40 * Math.PI) / 360, b = (30 * Math.PI) / 360, [cz, sz, cy, sy] = [Math.cos(a), Math.sin(a), Math.cos(b), Math.sin(b)];
  plank.positionAng.set([-sz * sy, cz * sy, sz * cy, cz * cy]);
  plank.initialAng.set(plank.positionAng);
  plank.restitution = 1;
  return plank;
}

/** Its kinetic energy, the moments about its own axes. */
export function energy(b: { mass: number; moment: ArrayLike<number>; velocityLin: ArrayLike<number>; velocityAng: ArrayLike<number>; positionAng: ArrayLike<number> }): number {
  const w = rotateInv(vec3(), b.positionAng, b.velocityAng), v = b.velocityLin;
  return 0.5 * b.mass * (v[0] ** 2 + v[1] ** 2 + v[2] ** 2) + 0.5 * (b.moment[0] * w[0] ** 2 + b.moment[1] * w[1] ** 2 + b.moment[2] * w[2] ** 2);
}
