// Ragdoll pile (STE-3697), apart from its drawing so a GPU test runs the same scene through World
// (tests-gpu/ragdoll-pile.gpu.test.ts): the capsule ragdolls of capsule-ragdolls-scene.ts (capsule
// limbs, a sphere head, limited hinges at elbows and knees, swing-twist limits at spine, neck,
// shoulders and hips) dropped in rows over a walled staircase and the floor below it, pushed down
// the stairs onto the floor, its fixed blocks and each other, and a kinematic wrecking arm (a fixed
// blade moved with Body.moveTo) that sweeps the floor. The arena widens with the count so the
// ragdolls start in one layer (a stack of layers landing on each other crushed the lowest into the
// steps: a shin 0.5 m into one at 4,000 in five layers). Public World API only (three-avbd, not
// three-avbd/advanced).

import type { Body, Quat, Vec3, World } from '../src/lib/index.ts';
import { buildCapsuleRagdoll, CAPSULE_RAGDOLL_BODIES, CAPSULE_RAGDOLL_JOINTS, type CapsuleRagdoll, capsuleFootToPelvis } from './capsule-ragdolls-scene.ts';

/** The count control's range and where it starts (conservative for older GPUs; never the maximum). */
export const COUNTS = { min: 1, max: 4_000, start: 200 } as const;
/** The preset buttons. */
export const PRESETS: readonly number[] = [1, 50, 200, 500, 1_000, 2_000, 4_000];
/** The count control runs 0 to SLIDER_STEPS along a log scale from COUNTS.min to COUNTS.max, so each notch is the same factor. */
export const SLIDER_STEPS = 400;
/** The count at a slider position, to two significant figures (it reads 1, 2, ... 190, 200, ... 4,000). */
export function countAt(position: number): number {
  const exact = COUNTS.min * (COUNTS.max / COUNTS.min) ** (Math.min(Math.max(position, 0), SLIDER_STEPS) / SLIDER_STEPS);
  const scale = 10 ** Math.max(0, Math.floor(Math.log10(exact)) - 1);
  return Math.min(COUNTS.max, Math.max(COUNTS.min, Math.round(exact / scale) * scale));
}
/** The slider position of a count (the inverse of countAt, rounded to a notch). */
export const positionOf = (count: number): number =>
  Math.round((SLIDER_STEPS * Math.log(Math.min(Math.max(count, COUNTS.min), COUNTS.max) / COUNTS.min)) / Math.log(COUNTS.max / COUNTS.min));
/** One step of 1/60 s, 10 iterations: the World defaults the capsule ragdolls were measured at. */
export const WORLD = { dt: 1 / 60, iterations: 10 } as const;
/** The staircase: steps, each `rise` m high and `run` m deep, the floor's length beyond it at least `floor` m, walls `wall` m above what they hold in. */
export const STAIRS = { steps: 10, rise: 0.3, run: 0.9, floor: 12, wall: 2.5 } as const;
/** Ragdolls `spacing` m apart across, one row each `run` m along (stairs, then floor), layers `layer` m apart (past one full layer), each `drop` m above what is under it. */
export const STACK = { spacing: 0.75, layer: 1.6, drop: 0.6 } as const;
/**
 * The wrecking arm: a blade `length` m long at most, `height` m tall standing `clearance` m above
 * the floor (so it pushes what lies there, not pins it down) and `thickness` m thick, turning about
 * the floor's middle with its tips at `tipSpeed` m/s; it keeps `gap` m from the walls, the last
 * step and the blocks.
 */
export const ARM = { length: 16, height: 0.6, clearance: 0.03, thickness: 0.3, tipSpeed: 5, gap: 2 } as const;
/** Fixed blocks standing in the floor's corners, outside the arm's reach: their size (m) and inset from the walls and the last step. */
export const BLOCK = { size: [1.2, 0.8, 1.2] as const, inset: 1.5 };
const SLAB = 1;
const FRICTION = 0.6;

export { CAPSULE_RAGDOLL_BODIES as RAGDOLL_BODIES, CAPSULE_RAGDOLL_JOINTS as RAGDOLL_JOINTS };

export interface PileLayout {
  count: number;
  /** Ragdolls across a step, and layers of the stack. */
  columns: number;
  layers: number;
  /** Rows along z (the steps, then the floor), ragdolls a layer, and the rows a layer fills (spread evenly over the `rows`). */
  rows: number;
  perLayer: number;
  usedRows: number;
  /** Inner half-width of the arena (m, walls at ±half in x). */
  half: number;
  /** The top step's height (m); the stairs run from z = 0 to `stairsEnd`, the floor (y = 0) from there to `end`. */
  top: number;
  stairsEnd: number;
  end: number;
  /** Height of the highest ragdoll's pelvis at the start (m). */
  stackTop: number;
  /** Side and end walls' height above y = 0 (m). */
  wallHeight: number;
  /** The arm's pivot (on the floor's middle line) and half-length (m), and its turn rate (rad/s). */
  pivot: Vec3;
  armHalf: number;
  armRate: number;
}

/**
 * The arena and rows for `count` ragdolls: √(2·count) across, the floor as long as the arena is
 * half-wide (at least STAIRS.floor m), the rows a layer needs spread evenly from the top step down
 * the stairs and along the floor (so some land where the arm sweeps); up to 4,000 that is one layer
 * (4,230 cells at 4,000).
 */
export function pileLayout(count: number): PileLayout {
  if (!Number.isSafeInteger(count) || count < 1) throw new Error('pileLayout: count must be a positive integer');
  const { steps, rise, run } = STAIRS;
  const columns = Math.max(4, Math.ceil(Math.sqrt(2 * count)));
  // At least as wide as the floor is long, so the arm has room at small counts
  const half = Math.max(STAIRS.floor / 2, (columns * STACK.spacing) / 2 + 0.5);
  const top = steps * rise;
  const stairsEnd = steps * run;
  const floor = Math.max(STAIRS.floor, half);
  const end = stairsEnd + floor;
  // Rows a run apart, none closer than a run to the end wall
  const rows = Math.floor(end / run) - 1;
  const perLayer = columns * rows;
  const layers = Math.ceil(count / perLayer);
  const usedRows = Math.ceil(Math.min(count, perLayer) / columns);
  // The highest pelvis: on the top step (row 0, filled first), in the top layer
  const stackTop = rowHeight(0) + (layers - 1) * STACK.layer;
  const armHalf = Math.min(ARM.length / 2, half - ARM.gap, floor / 2 - ARM.gap);
  return {
    count, columns, layers, rows, perLayer, usedRows, half, top, stairsEnd, end, stackTop,
    wallHeight: stackTop + STAIRS.wall,
    pivot: [0, ARM.clearance + ARM.height / 2, stairsEnd + floor / 2],
    armHalf,
    armRate: ARM.tipSpeed / armHalf,
  };
}

/** A ragdoll's pelvis height (m) in row `row` of the lowest layer: `drop` m above its step's tread, or above the floor past the stairs. */
function rowHeight(row: number): number {
  const { steps, rise } = STAIRS;
  const under = row < steps ? (steps - row) * rise : 0;
  return under + STACK.drop + capsuleFootToPelvis();
}

/** World options for a layout: the ragdolls, the stairs, floor, walls, blocks and the arm. */
export function worldOptions(layout: PileLayout) {
  // Steps, floor, two side walls, two end walls, four blocks, the arm
  return { maxBodies: layout.count * CAPSULE_RAGDOLL_BODIES + STAIRS.steps + 10, ...WORLD } as const;
}

export interface PileCounts { ragdolls: number; bodies: number; joints: number; hinges: number; swingTwist: number }

export interface RagdollPile {
  layout: PileLayout;
  ragdolls: CapsuleRagdoll[];
  /** The ragdolls' bodies and joints, in ragdoll order. */
  bodies: Body[];
  /** Fixed: steps, floor, walls, blocks (the arm not included); the walls alone. */
  arena: Body[];
  walls: Body[];
  /** The wrecking arm (a fixed body moved with moveTo). */
  arm: Body;
  counts: PileCounts;
  /** Put every ragdoll back in the stack, at rest but for its push, and the arm at angle 0. */
  dropAgain(): void;
  /** Move the arm to its pose at `seconds` of sweeping (call before each step or update; it slides there). */
  sweep(seconds: number): void;
}

/** A turn of `angle` about y. */
const yaw = (angle: number): Quat => [0, Math.sin(angle / 2), 0, Math.cos(angle / 2)];

/**
 * The staircase (its top step at y = `top`, descending towards +z), the floor beyond it at y = 0,
 * walls on both sides and at both ends, the blocks, the arm, and `count` ragdolls stacked above
 * the steps and pushed down them as the capsule ragdoll scene pushes its own.
 */
export function buildRagdollPile(world: World, count: number): RagdollPile {
  const layout = pileLayout(count);
  const { steps, rise, run } = STAIRS;
  const { half, top, stairsEnd, end, wallHeight } = layout;
  const width = 2 * half;
  const fixed = (size: Vec3, position: Vec3) => world.addBox({ size, position, fixed: true, friction: FRICTION })!;
  const arena: Body[] = [];
  // Each step a block from below the floor to its tread
  for (let k = 0; k < steps; k++) {
    const y = top - k * rise;
    arena.push(fixed([width, y + SLAB, run], [0, (y - SLAB) / 2, (k + 0.5) * run]));
  }
  // The floor (top face y = 0), the side walls, the back wall behind the top step and the end wall
  arena.push(fixed([width + 2 * SLAB, SLAB, end - stairsEnd + SLAB], [0, -SLAB / 2, (stairsEnd + end + SLAB) / 2]));
  const walls: Body[] = [];
  for (const side of [-1, 1]) walls.push(fixed([SLAB, wallHeight + SLAB, end + 2 * SLAB], [side * (half + SLAB / 2), (wallHeight - SLAB) / 2, end / 2]));
  walls.push(fixed([width + 2 * SLAB, wallHeight + SLAB, SLAB], [0, (wallHeight - SLAB) / 2, -SLAB / 2]));
  walls.push(fixed([width + 2 * SLAB, wallHeight + SLAB, SLAB], [0, (wallHeight - SLAB) / 2, end + SLAB / 2]));
  arena.push(...walls);
  const { size, inset } = BLOCK;
  for (const sx of [-1, 1]) for (const z of [stairsEnd + inset + size[2] / 2, end - inset - size[2] / 2]) {
    arena.push(fixed([...size], [sx * (half - inset - size[0] / 2), size[1] / 2, z]));
  }
  const arm = fixed([2 * layout.armHalf, ARM.height, ARM.thickness], layout.pivot);

  // Ragdoll n: column across, row along (the steps, then the floor; spread over them), layer up
  const start = (n: number): { at: Vec3; push: Vec3 } => {
    const col = n % layout.columns;
    const row = Math.floor(((Math.floor(n / layout.columns) % layout.usedRows) * layout.rows) / layout.usedRows);
    const layer = Math.floor(n / layout.perLayer);
    const x = (col - (layout.columns - 1) / 2) * STACK.spacing;
    const z = (row + 0.5) * run;
    // Above a block, higher by its height
    const block = row >= steps && arena.slice(-4).some((b) => Math.abs(b.position[0] - x) < size[0] / 2 + 0.3 && Math.abs(b.position[2] - z) < size[2] / 2 + 0.3);
    const y = rowHeight(row) + (block ? size[1] : 0) + layer * STACK.layer;
    return { at: [x, y, z], push: [0.3 * Math.sin(n * 1.7), 0, 1 + 0.5 * Math.cos(n * 0.9)] };
  };
  const ragdolls: CapsuleRagdoll[] = [];
  /** Each body's pose relative to its ragdoll's pelvis position at the start (they are built unturned). */
  const offsets: Vec3[][] = [];
  for (let n = 0; n < count; n++) {
    const { at, push } = start(n);
    const doll = buildCapsuleRagdoll(world, at);
    offsets.push(doll.bodies.map((b) => [b.position[0] - at[0], b.position[1] - at[1], b.position[2] - at[2]] as Vec3));
    for (const b of doll.bodies) b.set({ velocity: push });
    ragdolls.push(doll);
  }
  const rotations = ragdolls.map((d) => d.bodies.map((b) => [...b.rotation] as Quat));
  const bodies = ragdolls.flatMap((d) => d.bodies);
  const joints = ragdolls.flatMap((d) => d.joints);
  const counts: PileCounts = {
    ragdolls: count,
    bodies: bodies.length,
    joints: joints.length,
    hinges: joints.filter((j) => j.type === 'hinge').length,
    swingTwist: joints.filter((j) => j.swingTwist !== null).length,
  };

  return {
    layout, ragdolls, bodies, arena, walls, arm, counts,
    dropAgain() {
      ragdolls.forEach((doll, n) => {
        const { at, push } = start(n);
        doll.bodies.forEach((b, k) => {
          const o = offsets[n][k];
          b.set({ position: [at[0] + o[0], at[1] + o[1], at[2] + o[2]], rotation: rotations[n][k], velocity: push, angularVelocity: [0, 0, 0] });
        });
      });
      arm.set({ position: layout.pivot, rotation: yaw(0) });
    },
    sweep(seconds) {
      arm.moveTo(layout.pivot, yaw(layout.armRate * seconds));
    },
  };
}
