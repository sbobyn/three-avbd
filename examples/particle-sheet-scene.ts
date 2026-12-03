// The particle-sheet example's scene, apart from its drawing so the GPU tests run the same scene
// through World (tests-gpu/world-particles.gpu.test.ts): a sheet of particles on distance
// constraints (structural, shear and bend), one corner pinned and the opposite one along its edge
// attached to a kinematic target moving on a circle, falling onto a few rigid shapes.

import type { ParticleSet, Target, World } from '../src/lib/index.ts';

/** The sheet: n × n particles `spacing` apart, flat at `height`; `mass` kg and `radius` m each. */
export const SHEET = { n: 14, spacing: 0.12, height: 2.0, mass: 0.02, radius: 0.03 } as const;
/** The target's circle: centre, radius (m) and turns per second. */
export const CIRCLE = { centre: [SHEET.spacing * (SHEET.n - 1) / 2, SHEET.height, -SHEET.spacing * (SHEET.n - 1) / 2], radius: 0.35, rate: 0.25 } as const;
/** The fixed sphere the sheet falls onto, its top 0.3 m below the sheet. */
export const SPHERE = { radius: 0.45, position: [0.05, 1.25, 0.1] as [number, number, number], fixed: true } as const;
/** The fixed block under the pinned side, its top 0.6 m below the sheet. */
export const BLOCK = { size: [0.5, 1.4, 1.4] as [number, number, number], position: [-0.75, 0.7, 0.1] as [number, number, number], fixed: true } as const;
/** The World options the scene needs: two steps per 60 Hz frame. */
export const WORLD = { maxBodies: 16, maxParticles: SHEET.n * SHEET.n, maxTargets: 1, dt: 1 / 120 } as const;

export interface ParticleSheet {
  sheet: ParticleSet;
  target: Target;
  /** Where the target is at `time` (s). */
  targetAt(time: number): [number, number, number];
  /** Set the target for the frame ending at `time`: call before world.update. */
  frame(time: number): void;
}

/** Particle (i, j)'s index (i along x, j along z). */
export const at = (i: number, j: number): number => j * SHEET.n + i;

export function buildParticleSheet(world: World): ParticleSheet {
  const { n, spacing, height, mass, radius } = SHEET;
  // The ground, a fixed sphere and a fixed block under the sheet, and a loose crate
  world.addBox({ size: [12, 1, 12], position: [0, -0.5, 0], fixed: true });
  world.addSphere(SPHERE);
  world.addBox(BLOCK);
  world.addBox({ size: [0.4, 0.4, 0.4], position: [0.55, 0.2, 0.6], density: 200 });

  // Centred in x and z
  const half = (spacing * (n - 1)) / 2;
  const positions: number[] = [];
  for (let j = 0; j < n; j++) for (let i = 0; i < n; i++) positions.push(i * spacing - half, height, j * spacing - half);
  const sheet = world.addParticles({ positions, mass, radius, friction: 0.4 })!;
  // The corner at (0, 0) pinned where it is
  sheet.pin(at(0, 0));

  // Structural (neighbours), shear (diagonals) and bend (two along) constraints
  const pairs = (di: number, dj: number) => {
    const out: [number, number][] = [];
    for (let j = 0; j < n; j++) for (let i = 0; i < n; i++) {
      const [k, l] = [i + di, j + dj];
      if (k >= 0 && k < n && l < n) out.push([at(i, j), at(k, l)]);
    }
    return out;
  };
  world.addDistanceConstraints(sheet, [...pairs(1, 0), ...pairs(0, 1)], { stiffness: 2e4 });
  world.addDistanceConstraints(sheet, [...pairs(1, 1), ...pairs(-1, 1)], { stiffness: 2e3 });
  world.addDistanceConstraints(sheet, [...pairs(2, 0), ...pairs(0, 2)], { stiffness: 200 });

  // The corner at (n - 1, 0) held hard to a target that circles about where it starts
  const targetAt = (time: number): [number, number, number] => {
    const a = 2 * Math.PI * CIRCLE.rate * time;
    return [CIRCLE.centre[0] + CIRCLE.radius * (Math.cos(a) - 1), CIRCLE.centre[1] + CIRCLE.radius * Math.sin(a), CIRCLE.centre[2]];
  };
  const target = world.addTarget({ position: targetAt(0) })!;
  world.attach(sheet, at(n - 1, 0), target);
  return { sheet, target, targetAt, frame: (time) => target.set({ position: targetAt(time) }) };
}
