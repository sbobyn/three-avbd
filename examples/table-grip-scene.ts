// Tabletop pickup from an authored upright edge. The 12 cm tail rests on the
// table. The 8 cm flap starts between the pads, with no pin or attachment.
import { PlaneGeometry } from 'three';
import type { Vec3, World } from 'three-avbd';
import { gripOptions, type GripMode } from './cloth-grip-scene.ts';

export const tableGripOptions = gripOptions;
export const tableGripSteps = { lifted: 84, release: 180, end: 300 } as const;
export const tableSize: Vec3 = [1, .1, 1];
export const tablePosition: Vec3 = [0, -.05, 0];
export const tablePadSize: Vec3 = [.04, .065, .16];
// Four of the eleven columns rise by 2, 4, 6 and 8 cm above the flat tail.
export const tableGripStartHeight = .011 + .2 / 11;

function ramp(t: number) {
  const u = Math.max(0, Math.min(1, t));
  return u * u * (3 - 2 * u);
}

export function tablePadPose(mode: GripMode, step: number, side: -1 | 1): Vec3 {
  const close = mode === 'open' ? 0 : .006 * ramp(step / 3);
  const x = .034 - close + .04 * ramp((step - tableGripSteps.release) / 12);
  return [side * x, .085 + .18 * ramp((step - 12) / 72), 0];
}

export function buildTableGrip(world: World, mode: GripMode) {
  if (world.dt !== tableGripOptions.dt) throw new Error('Table pickup requires a 120 Hz world');
  const table = world.addBox({ fixed: true, size: tableSize, position: tablePosition, friction: .4 });
  if (!table) throw new Error('No room for the table');
  const sides = [-1, 1] as const;
  const pads = sides.map(side => {
    const pad = world.addBox({ fixed: true, position: tablePadPose(mode, 0, side), size: tablePadSize,
      friction: mode === 'frictionless' ? 0 : .8 });
    if (!pad) throw new Error('No room for gripper pads');
    return pad;
  });
  const geometry = new PlaneGeometry(.2, .12, 10, 6).rotateX(-Math.PI / 2);
  try {
    const p = geometry.attributes.position;
    for (let i = 0; i < p.count; i++) {
      const x = p.getX(i) + .02;
      p.setXYZ(i, Math.max(x, 0), .011 + Math.max(0, -x), p.getZ(i));
    }
    geometry.computeVertexNormals();
    const cloth = world.addCloth(geometry, { density: .3, stretch: 12000, bending: .00001, thickness: .01, friction: .8 });
    if (!cloth) throw new Error('No room for the tabletop swatch');
    let step = 0;
    return {
      geometry, cloth, pads, table,
      get step() { return step; },
      advance() {
        if (step >= tableGripSteps.end) return;
        step++;
        pads.forEach((pad, i) => pad.moveTo(tablePadPose(mode, step, sides[i])));
        world.step();
      },
      // Mean vertex height in metres after world.read().
      height() {
        const positions = cloth.set.positions;
        let sum = 0;
        for (let i = 1; i < positions.length; i += 3) sum += positions[i];
        return sum / (positions.length / 3);
      },
    };
  } catch (error) {
    geometry.dispose();
    throw error;
  }
}
