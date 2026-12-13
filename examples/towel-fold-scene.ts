// Two kinematic two-link arms. Pins supply the grasp, not friction or contact with the visual links.
import { PlaneGeometry } from 'three';
import type { Vec3, World } from 'three-avbd';
import { countCrossingsHashed } from './self-contact-scene.ts';

export const foldOptions = {
  maxBodies: 8, maxParticles: 25 * 25, maxTargets: 3, dt: 1 / 120,
  storage: { growth: 'adaptive', perBody: { pairs: 8, manifolds: 4, contacts: 8, staged: 1 } },
} as const;
export const releaseStep = 360;
export const finishStep = 480;
export function armPose(side: -1 | 1, step: number) {
  const u = Math.max(0, Math.min(1, (step - 36) / (releaseStep - 96)));
  const a = Math.PI * (u * u * (3 - 2 * u));
  const base: Vec3 = [side * .86, .18, 0];
  // Leave 6 cm for the two layers to settle after release. The path
  // runs from z = +.48 to −.42 before the grippers retract vertically.
  const retract = Math.min(1, Math.max(0, (step - releaseStep) / 60));
  const hand: Vec3 = [side * .46, .025 + .31 * Math.sin(a) + .025 * (1 - Math.cos(a)) + .26 * retract, .03 + .45 * Math.cos(a)];
  // Equal links: raise the midpoint in the plane spanned by reach and vertical.
  const dx = hand[0] - base[0], dy = hand[1] - base[1], dz = hand[2];
  const r = Math.hypot(dx, dz), d = Math.hypot(r, dy);
  const h = Math.sqrt(.51 ** 2 - d * d / 4);
  const elbow: Vec3 = [base[0] + dx / 2 - h * dy * dx / (d * r), base[1] + dy / 2 + h * r / d, dz / 2 - h * dy * dz / (d * r)];
  return { base, elbow, hand };
}

export function buildFold(world: World) {
  const geometry = new PlaneGeometry(.96, .96, 24, 24).rotateX(-Math.PI / 2).translate(0, .025, 0);
  world.addBox({ fixed: true, size: [2.1, .1, 1.5], position: [0, -.05, 0], friction: .8 });
  const cloth = world.addCloth(geometry, { density: .3, friction: .8, stretch: 12000, bending: .0001, strainLimit: .02, selfCollision: true });
  if (!cloth) throw new Error('No room for towel');
  const sides = [-1, 1] as const;
  const poses = new Float32Array(14);
  function pose(step: number) {
    sides.forEach((side, i) => poses.set([...armPose(side, step).hand, 0, 0, 0, 1], i * 7));
    return poses;
  }
  const targets = world.addTargets(2, pose(0))!;
  const particle = (v: number) => cloth.topology.renderToParticle[v];
  const clamp = world.attach(cloth.set, [0, 24].map(particle), world.addTargets(1)!.target(0), { stiffness: 'pin' });
  const pins = [[600, 601], [623, 624]].map((edge, i) => world.attach(cloth.set, edge.map(particle), targets.target(i), { stiffness: 'pin' }));
  let step = 0;
  return {
    cloth, geometry,
    get step() { return step; },
    advance() {
      if (step >= finishStep) return;
      if (step === releaseStep) { clamp.remove(); pins.forEach(pin => pin.remove()); }
      targets.setPoses(pose(++step));
      world.step();
    },
    // After world.read(), compare the full released edge with the opposite edge.
    crossings() { return countCrossingsHashed(cloth.set.positions, cloth.topology.edges, cloth.topology.triangles); },
    edgeGaps() {
      const p = cloth.set.positions;
      return Array.from({ length: 25 }, (_, v) => {
        const a = 3 * particle(v), b = 3 * particle(v + 600);
        return Math.hypot(p[a] - p[b], p[a + 2] - p[b + 2]);
      });
    },
  };
}
