// Random worlds of boxes, spheres and hulls for the query snapshot tests: reference bodies and the
// handles and poses a snapshot is built from, with no GPU.

import type { Body } from '../../src/lib/world.ts';
import { QuerySnapshot, type QuerySnapshotOptions } from '../../src/lib/query-snapshot.ts';
import { hullBody, refBody, turn, type RefBody, type Vec3 } from './query-reference.ts';

export function rng(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export type Quat4 = [number, number, number, number];

export function randomRotation(r: () => number): Quat4 {
  const q: Quat4 = [r() - 0.5, r() - 0.5, r() - 0.5, r() - 0.5];
  const l = Math.hypot(...q) || 1;
  return [q[0] / l, q[1] / l, q[2] / l, q[3] / l];
}

export interface FakeWorld { stepCount: number }

export interface RandomWorld {
  bodies: RefBody[];
  handles: Body[];
  pose: number[];
  world: FakeWorld;
  snapshot(options?: QuerySnapshotOptions, step?: number, hullsCollide?: boolean): QuerySnapshot;
}

export interface WorldOptions {
  bodies?: number;
  /** Half width of the cube the bodies' centres are in. */
  spread?: number;
  kinds?: Array<'box' | 'sphere' | 'hull'>;
}

/** A world of random bodies; ids are 1..n. */
export function randomWorld(seed: number, options: WorldOptions = {}): RandomWorld {
  const r = rng(seed);
  const n = options.bodies ?? 64;
  const spread = options.spread ?? 7;
  const kinds = options.kinds ?? ['box', 'sphere', 'hull'];
  const world: FakeWorld = { stepCount: 100 };
  const bodies: RefBody[] = [];
  const handles: Body[] = [];
  const pose: number[] = [];
  for (let k = 0; k < n; k++) {
    const shape = kinds[Math.floor(r() * kinds.length)];
    const position: Vec3 = [(r() * 2 - 1) * spread, (r() * 2 - 1) * spread, (r() * 2 - 1) * spread];
    const rotation = randomRotation(r);
    let size: Vec3;
    let hull = null;
    if (shape === 'box') size = [0.4 + r() * 2.2, 0.4 + r() * 2.2, 0.4 + r() * 2.2];
    else if (shape === 'sphere') {
      const d = 0.5 + r() * 2;
      size = [d, d, d];
    } else {
      const points: number[] = [];
      const s = 0.4 + r() * 1.2;
      for (let i = 0; i < 6 + Math.floor(r() * 10); i++) points.push((r() * 2 - 1) * s, (r() * 2 - 1) * s, (r() * 2 - 1) * s);
      hull = hullBody(points);
      size = hull.size;
    }
    const group = 1 << Math.floor(r() * 3);
    const id = k + 1;
    bodies.push(refBody({ id, shape, position, rotation, size, hull, group }));
    handles.push({ id, shape, size, hull, group, alive: true, world } as unknown as Body);
    pose.push(...position, ...rotation);
  }
  return {
    bodies,
    handles,
    pose,
    world,
    snapshot: (options, step = world.stepCount, hullsCollide = true) => QuerySnapshot.create({ source: world, step, handles, pose, hullsCollide, options }),
  };
}

export function randomUnit(r: () => number): Vec3 {
  for (;;) {
    const v: Vec3 = [r() * 2 - 1, r() * 2 - 1, r() * 2 - 1];
    const l = Math.hypot(...v);
    if (l > 0.1 && l <= 1) return [v[0] / l, v[1] / l, v[2] / l];
  }
}

export { turn };
