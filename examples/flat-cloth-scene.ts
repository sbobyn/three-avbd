// Torque-limited lift of a flat swatch by gathering a crease. No prescribed pad motion.
import { PlaneGeometry } from 'three';
import type { World } from 'three-avbd';
import { buildReach, pivotY, solveReach } from './reach-scene.ts';
import { gripOptions, type GripMode } from './cloth-grip-scene.ts';
import { tableSize } from './table-grip-scene.ts';

export const flatClothOptions = { ...gripOptions, iterations: 45, particleContactDistance: .03, particleCcd: true };
export const flatClothSteps = { lifted: 114, release: 160, end: 300 } as const;
export const tableTop = .063;
export const jawSize = [.16,.22,.04] as const;

function ramp(t: number) {
  const s = Math.max(0, Math.min(1, t));
  return s*s*(3-2*s);
}

export function buildFlatCloth(world: World, mode: GripMode = 'grip') {
  if (world.dt !== flatClothOptions.dt) throw new Error('Arm pickup requires 120 Hz');
  const arm = buildReach(world);
  const beam = world.addBox({ size: [.16,.08,.12], position: [.64,pivotY-.04,0], density: 110 });
  if (!beam) throw new Error('No room for the wrist');
  const wrist = world.addJoint(arm.fore, beam, { type: 'hinge', axisA: [0,0,1], anchorA: [.16,0,0], anchorB: [0,.04,0] });
  const fingers = [-1,1].map(side => {
    const jaw = world.addBox({ size: [...jawSize], position: [.64,pivotY-.08-.11*Math.cos(.25),(.031+.11*Math.sin(.25))*side], rotation: [-side*Math.sin(.125),0,0,Math.cos(.125)], density: 150,
      friction: mode === 'frictionless' ? 0 : 1.2 });
    if (!jaw) throw new Error('No room for the jaw');
    const hinge = world.addJoint(beam, jaw, { type: 'hinge', axisA: [1,0,0], anchorA: [0,-.04,.031*side], anchorB: [0,.11,0] });
    return { side, jaw, hinge };
  });
  const table = world.addBox({ fixed: true, size: tableSize, position: [.64,tableTop-.05,0], friction: .4 });
  if (!table) throw new Error('No room for the table');

  // All 77 points start in one horizontal plane, entirely over the table.
  const geometry = new PlaneGeometry(.2,.12,10,6).rotateX(-Math.PI/2);
  try {
    const p = geometry.attributes.position;
    for (let i = 0; i < p.count; i++) {
      const z = p.getX(i);
      p.setXYZ(i, .64-p.getZ(i), tableTop+.011, z);
    }
    geometry.computeVertexNormals();
    const cloth = world.addCloth(geometry, { density: .3, stretch: 12000, bending: .00005, thickness: .01, friction: 1.2, selfCollision: true });
    if (!cloth) throw new Error('No room for the swatch');
    return {
      geometry, cloth, table, arm, beam, wrist, fingers,
      get step() { return world.stepCount; },
      advance() {
        if (world.stepCount >= flatClothSteps.end) return;
        const t = world.stepCount+1;
        const lift = ramp((t-35)/75);
        const x = .64-.09*lift, y = pivotY+.18*lift;
        const { shoulder, elbow } = solveReach(x,y);
        wrist.setMotor({ type: 'position', targetAngle: -shoulder-elbow, maxTorque: 4 });
        // Gather fabric against the table first, then pinch the crease during lift.
        const close = mode === 'open' ? -.25 : -.25+.14*ramp((t-4)/25)+(.246-.14)*ramp((t-39)/8);
        const open = ramp((t-flatClothSteps.release)/18);
        for (const { side, hinge } of fingers) {
          hinge.setMotor({ type: 'position', targetAngle: side*(.25+close*(1-open)-.2*open), maxTorque: 2.4 });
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
