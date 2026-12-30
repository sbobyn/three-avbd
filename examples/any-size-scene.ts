// The scene of examples/any-size.html at any size: a round tower of wooden blocks, filled with marbles, and a steel ball
// to throw at it. One block is `size` metres wide. No DOM, no Three.js, so tests-gpu can run it.
import type { Body, World } from 'three-avbd';

export type V3 = [number, number, number];
/** In block widths. */
export const BLOCK: V3 = [1.3, 0.62, 0.7], MARBLE = 0.33, BALL = 0.85;
const AROUND = 10, COURSES = 11, RADIUS = 2.35;
/** Physics steps in the time a 1 m scene takes for one second. */
export const RATE = 120;
/** Bodies a World of this scene needs. */
export const BODIES = 320;

export interface Tower { blocks: Body[]; marbles: Body[]; balls: Body[] }

/** How much faster things move at this size than at 1 m, for their size. */
export const pace = (size: number): number => 1 / Math.sqrt(size);

export function buildTower(world: World, size: number): Tower {
  const at = (v: readonly number[]): V3 => v.map((x) => x * size) as V3;
  world.addBox({ size: at([400, 1, 400]), position: at([0, -0.5, 0]), fixed: true, friction: 0.6 });
  const tower: Tower = { blocks: [], marbles: [], balls: [] };
  for (let course = 0; course < COURSES; course++) for (let i = 0; i < AROUND; i++) {
    const turn = ((i + (course % 2) / 2) / AROUND) * 2 * Math.PI;
    tower.blocks.push(world.addBox({
      size: at(BLOCK), position: at([RADIUS * Math.sin(turn), (course + 0.5) * BLOCK[1], RADIUS * Math.cos(turn)]),
      rotation: [0, Math.sin(turn / 2), 0, Math.cos(turn / 2)], friction: 0.6,
    })!);
  }
  // Layers of marbles, each set down in the hollows of the one below
  const step = MARBLE * 2.08;
  for (let layer = 0; tower.marbles.length < 150; layer++) for (let i = -2; i <= 2; i++) for (let j = -2; j <= 2; j++) {
    const x = (i + (layer % 2) / 2) * step, z = (j + (layer % 2) / 2) * step;
    if (Math.hypot(x, z) > RADIUS - BLOCK[2] / 2 - MARBLE * 1.35 || tower.marbles.length >= 150) continue;
    tower.marbles.push(world.addSphere({ radius: MARBLE * size, position: at([x, MARBLE + layer * step * 0.8, z]), friction: 0.35 })!);
  }
  return tower;
}

/** Throw a steel ball from `from` with `velocity`, both in block widths and in the time of a 1 m scene. */
export function throwBall(world: World, tower: Tower, size: number, from: V3, velocity: V3): void {
  if (tower.balls.length >= 6) tower.balls.shift()!.remove();
  tower.balls.push(world.addSphere({
    radius: BALL * size, density: 7, friction: 0.4, position: from.map((x) => x * size) as V3, velocity: velocity.map((x) => x * size * pace(size)) as V3,
  })!);
}
