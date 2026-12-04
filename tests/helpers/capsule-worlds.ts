// Random worlds with capsules for the query snapshot tests (and its bench): the capsule bodies,
// as the handles and poses a snapshot is built from, beside the boxes, spheres and hulls of
// query-worlds.ts. Kept apart from it so the worlds of the existing tests are unchanged.

import type { Body } from '../../src/lib/world.ts';
import { QuerySnapshot, type QuerySnapshotOptions } from '../../src/lib/query-snapshot.ts';
import { refCapsule, type AnyBody, type RefCapsule } from './capsule-reference.ts';
import { randomRotation, randomWorld, rng } from './query-worlds.ts';
import type { Vec3 } from './query-reference.ts';

export interface CapsuleWorldOptions {
  capsules?: number;
  /** Boxes, spheres and hulls beside them. */
  others?: number;
  /** Half width of the cube the centres are in. */
  spread?: number;
  /** The share of capsules with no straight part (h = 0). */
  sphereShare?: number;
}

export interface CapsuleWorld {
  bodies: AnyBody[];
  handles: Body[];
  pose: number[];
  world: { stepCount: number };
  snapshot(options?: QuerySnapshotOptions, step?: number): QuerySnapshot;
}

/** A capsule body's handle, as `addCapsule` records it: size [2r, 2(h + r), 2r]. */
export function capsuleHandle(id: number, radius: number, half: number, group: number, world: unknown): Body {
  return { id, shape: 'capsule', size: [2 * radius, 2 * (half + radius), 2 * radius], hull: null, group, alive: true, world } as unknown as Body;
}

/** Others first (ids 1..others), then the capsules. */
export function capsuleWorld(seed: number, options: CapsuleWorldOptions = {}): CapsuleWorld {
  const nCapsules = options.capsules ?? 24;
  const nOthers = options.others ?? 6;
  const spread = options.spread ?? 5;
  const sphereShare = options.sphereShare ?? 0.15;
  const base = randomWorld(seed + 5000, { bodies: nOthers, spread });
  const r = rng(seed);
  const bodies: AnyBody[] = [...base.bodies];
  const handles: Body[] = [...base.handles];
  const pose: number[] = [...base.pose];
  for (let k = 0; k < nCapsules; k++) {
    const id = nOthers + k + 1;
    const position: Vec3 = [(r() * 2 - 1) * spread, (r() * 2 - 1) * spread, (r() * 2 - 1) * spread];
    const rotation = randomRotation(r);
    const radius = 0.15 + r() * 0.7;
    const half = r() < sphereShare ? 0 : 0.1 + r() * 1.5;
    const group = 1 << Math.floor(r() * 3);
    const c: RefCapsule = refCapsule(id, position, rotation, radius, half, group);
    bodies.push(c);
    handles.push(capsuleHandle(id, radius, half, group, base.world));
    pose.push(...position, ...rotation);
  }
  const world = base.world;
  return {
    bodies,
    handles,
    pose,
    world,
    snapshot: (opts, step = world.stepCount) => QuerySnapshot.create({ source: world, step, handles, pose, hullsCollide: true, options: opts }),
  };
}
