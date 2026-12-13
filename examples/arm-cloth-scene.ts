// Torque-limited lift of a swatch with a prepared edge. No prescribed pad motion.
import { PlaneGeometry } from 'three';
import type { World } from 'three-avbd';
import { buildReach, pivotY, solveReach } from './reach-scene.ts';
import { gripOptions, type GripMode } from './cloth-grip-scene.ts';
import { tableSize } from './table-grip-scene.ts';

export const armClothOptions = { ...gripOptions, iterations: 45, particleContactDistance: .03, particleCcd: true };
export const armClothSteps = { lifted: 114, release: 160, end: 300 } as const;
export const tableTop = .025;
export const jawSize = [.16,.22,.04] as const;

function ramp(t: number) {
  const s = Math.max(0, Math.min(1, t));
  return s*s*(3-2*s);
}

export function buildArmCloth(world: World, mode: GripMode = 'grip') {
  if (world.dt !== armClothOptions.dt) throw new Error('Arm pickup requires 120 Hz');
  const arm = buildReach(world);
  const beam = world.addBox({ size: [.16,.08,.12], position: [.64,pivotY-.04,0], density: 110 });
  if (!beam) throw new Error('No room for the wrist');
  const wrist = world.addJoint(arm.fore, beam, { type: 'hinge', axisA: [0,0,1], anchorA: [.16,0,0], anchorB: [0,.04,0] });
  const fingers = [-1,1].map(side => {
    const jaw = world.addBox({ size: [...jawSize], position: [.64,pivotY-.19,.034*side], density: 150,
      friction: mode === 'frictionless' ? 0 : .8 });
    if (!jaw) throw new Error('No room for the jaw');
    const hinge = world.addJoint(beam, jaw, { type: 'hinge', axisA: [1,0,0], anchorA: [0,-.04,.034*side], anchorB: [0,.11,0] });
    return { side, jaw, hinge };
  });
  const table = world.addBox({ fixed: true, size: tableSize, position: [.64,tableTop-.05,0], friction: .4 });
  if (!table) throw new Error('No room for the table');

  // Same 77-particle L profile as table-grip, rotated about Y for the wrist.
  const geometry = new PlaneGeometry(.2,.12,10,6).rotateX(-Math.PI/2);
  try {
    const p = geometry.attributes.position;
    for (let i = 0; i < p.count; i++) {
      const z = p.getX(i)+.02;
      p.setXYZ(i, .64-p.getZ(i), tableTop+.011+Math.max(0,-z), Math.max(z,0));
    }
    geometry.computeVertexNormals();
    const cloth = world.addCloth(geometry, { density: .3, stretch: 12000, bending: .00001, thickness: .01, friction: .8 });
    if (!cloth) throw new Error('No room for the swatch');
    return {
      geometry, cloth, table, arm, beam, wrist, fingers,
      get step() { return world.stepCount; },
      advance() {
        if (world.stepCount >= armClothSteps.end) return;
        const t = world.stepCount+1;
        const lift = ramp((t-14)/94);
        const x = .64-.09*lift, y = pivotY+.18*lift;
        const { shoulder, elbow } = solveReach(x,y);
        wrist.setMotor({ type: 'position', targetAngle: -shoulder-elbow, maxTorque: 4 });
        const close = mode === 'open' ? 0 : .024*ramp(t/6);
        const open = ramp((t-armClothSteps.release)/18);
        for (const { side, hinge } of fingers) {
          hinge.setMotor({ type: 'position', targetAngle: side*(close*(1-open)-.2*open), maxTorque: 1.2 });
        }
        arm.advance(x,y);
      },
      height() {
        const positions = cloth.set.positions;
        let sum = 0;
        for (let i = 1; i < positions.length; i += 3) sum += positions[i];
        return sum / (positions.length/3) - tableTop;
      },
    };
  } catch (error) { geometry.dispose(); throw error; }
}
