// One open-loop pick cycle. All five hinges have finite torque. Only contact can move the payload.
import type { World } from 'three-avbd';
import { buildReach, pivotY, reachOptions, solveReach } from './reach-scene.ts';

export const pickPlaceOptions = { ...reachOptions, maxBodies: 8, iterations: 35 } as const;
export const pickPlaceSteps = 300;
export type PickPlaceMode = 'grip' | 'open' | 'frictionless';

function ramp(t: number) {
  const u = Math.max(0, Math.min(1, t));
  return u*u*(3-2*u);
}

export function pickPlaceTarget(step: number, mode: PickPlaceMode) {
  const carry = ramp((step-60)/100);
  const lower = ramp((step-143)/52);
  const retract = ramp((step-230)/60);
  const close = mode === 'open' ? 0 : .32 * ramp((step-12)/32);
  const release = ramp((step-195)/30);
  return {
    x: .64 - .14*carry,
    y: pivotY + .17*carry - .15*lower + .12*retract,
    jawAngle: close*(1-release) - .2*release,
  };
}

/** Use a fresh World with pickPlaceOptions for each cycle. Dimensions are metres. */
export function buildPickPlace(world: World, mode: PickPlaceMode = 'grip') {
  const arm = buildReach(world);
  const friction = mode === 'frictionless' ? 0 : 1;
  const beam = world.addBox({ size: [.07,.035,.22], position: [.64,pivotY,0], density: 250 });
  if (!beam) throw new Error('No room for the wrist');
  const wrist = world.addJoint(arm.fore, beam, { type: 'hinge', axisA: [0,0,1], anchorA: [.16,0,0] });
  const fingers = [-1,1].map(side => {
    const jaw = world.addBox({ size: [.07,.22,.035], position: [.64,pivotY-.11,.09*side], density: 150, friction });
    if (!jaw) throw new Error('No room for both gripper jaws');
    const hinge = world.addJoint(beam, jaw, {
      type: 'hinge', axisA: [1,0,0], anchorA: [0,0,.09*side], anchorB: [0,.11,0],
    });
    return { side, jaw, hinge };
  });
  // The narrow rail supports the centre of the box, leaving clearance beside it for both jaws.
  const payload = world.addBox({ size: [.075,.08,.12], position: [.64,.23,0], density: 100, friction: 1, reportContacts: true });
  const rail = world.addBox({ fixed: true, size: [.28,.19,.045], position: [.55,.095,0] });
  if (!payload || !rail) throw new Error('No room for the payload and rail');

  return {
    arm, wrist, beam, fingers, payload, rail,
    advance() {
      const { x, y, jawAngle } = pickPlaceTarget(world.stepCount+1, mode);
      const { shoulder, elbow } = solveReach(x,y);
      // Counter-rotate the wrist to keep the beam level as the forearm swings.
      wrist.setMotor({ type: 'position', targetAngle: -shoulder-elbow, maxTorque: 4 });
      for (const { side, hinge } of fingers) {
        hinge.setMotor({ type: 'position', targetAngle: side*jawAngle, maxTorque: .27 });
      }
      arm.advance(x,y);
    },
  };
}
