// The two signals below come from the same pair. Nothing in the display estimates load from travel.
import type { Vec3, World } from 'three-avbd';

export const DT = 1 / 60;
export const SHOE: Vec3 = [1.18, 0.32, 1.18];
export const PLATE: Vec3 = [1.7, 0.14, 1.7];
export const CAP: Vec3 = [1.12, 0.18, 1.12];
const TRAVEL = 1.4, TOP = 2.5, REST = 1.64, STIFFNESS = 75;
export const PERIOD = 10;
/** Two different strokes. The first backs off and presses again without leaving the plate. */
export function stroke(seconds: number): number {
  const t = seconds % PERIOD;
  const ramp = (start: number, duration: number) => (1 - Math.cos(Math.PI * Math.min(1, Math.max(0, (t - start) / duration)))) / 2;
  return 0.84 * ramp(0, 2.1) - 0.37 * ramp(2.1, 1.2) + 0.53 * ramp(3.3, 1.65) - ramp(5.1, 1.65)
    + 0.73 * (ramp(6.75, 1.5) - ramp(8.35, 1.65));
}

export function buildPress(world: World) {
  const plate = world.addBox({ size: PLATE, position: [0, -PLATE[1] / 2, 0], fixed: true,
    reportContacts: true, contactForceThreshold: 0 })!;
  const cap = world.addBox({ size: CAP, position: [0, TOP, 0], fixed: true })!;
  const shoe = world.addBox({ size: SHOE, density: 1 / (SHOE[0] * SHOE[1] * SHOE[2]), damping: { linear: 6 },
    position: [0, TOP - REST - 9.81 / STIFFNESS, 0] })!;
  world.addJoint(cap, shoe, { type: 'slider', axisA: [0, 1, 0] });
  world.addSpring(cap, shoe, { stiffness: STIFFNESS, rest: REST });

  let load = 0, edge: 'begin' | 'end' | null = null;
  const offTouch = world.onContact(e => { edge = e.type; });
  const offLoad = world.onContactForce(e => {
    // Project the reaction onto the plate's downward axis, whichever slot the plate occupies.
    load = (e.a === plate ? -1 : 1) * e.forceOnA[1];
  });
  return {
    async advance(travel: number) {
      load = 0;
      edge = null;
      cap.moveTo([0, TOP - TRAVEL * travel, 0]);
      world.step();
      await world.read([cap, shoe]);
      return { cap: cap.position[1], shoe: shoe.position[1], load, edge: edge as 'begin' | 'end' | null };
    },
    dispose() { offTouch(); offLoad(); },
  };
}
export type Sample = Awaited<ReturnType<ReturnType<typeof buildPress>['advance']>>;
