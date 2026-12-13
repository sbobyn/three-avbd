// Planar, elbow-down inverse kinematics. Only the motors may move the links.
import type { World } from 'three-avbd';

export const reachOptions = { maxBodies: 4, dt: 1/120, iterations: 20 } as const;
const length = .32;
export const pivotY = .38;

export function solveReach(x: number, y: number) {
  const dy = y - pivotY;
  const radius = Math.hypot(x, dy);
  // Preserve boundary targets after converting from polar coordinates.
  const roundoff = 4 * Number.EPSILON;
  if (!Number.isFinite(radius) || x <= 0 || radius > 2*length + roundoff || radius < .1 - roundoff) throw new RangeError('Target outside the arm workspace');
  const half = Math.acos(Math.min(1, radius / (2*length)));
  return { shoulder: Math.atan2(dy, x) - half, elbow: 2*half };
}

export function buildReach(world: World) {
  const base = world.addBox({ fixed: true, size: [.09,.09,.12], position: [0,pivotY,0] });
  const link = (x: number) => world.addBox({ size: [length,.045,.06], position: [x,pivotY,0], density: 600 });
  const upper = link(length/2), fore = link(1.5*length);
  if (!base || !upper || !fore) throw new Error('No room for the arm');
  const shoulder = world.addJoint(base, upper, { type: 'hinge', axisA: [0,0,1], anchorA: [0,0,0], anchorB: [-length/2,0,0] });
  const elbow = world.addJoint(upper, fore, { type: 'hinge', axisA: [0,0,1], anchorA: [length/2,0,0], anchorB: [-length/2,0,0] });
  let a = 0, b = 0;
  const approach = (now: number, goal: number) => now + Math.max(-3*world.dt, Math.min(3*world.dt, goal-now));
  return {
    base, upper, fore, shoulder, elbow,
    advance(x: number, y: number) {
      const target = solveReach(x,y);
      a = approach(a, target.shoulder);
      b = approach(b, target.elbow);
      shoulder.setMotor({ type: 'position', targetAngle: a, maxTorque: 20 });
      elbow.setMotor({ type: 'position', targetAngle: b, maxTorque: 10 });
      world.step();
    },
    // Actual endpoint after world.read(), independent of motor target and joint telemetry.
    error(x: number, y: number) {
      const [i,j,k,w] = fore.rotation;
      const [px,py,pz] = fore.position;
      return Math.hypot(px + length/2*(1-2*(j*j+k*k)) - x, py + length*(i*j+w*k) - y, pz + length*(i*k-w*j));
    },
  };
}
