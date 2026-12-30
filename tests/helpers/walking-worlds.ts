// Worlds for a walking character with no GPU: fixed and loose boxes, meshes and moving platforms, as query snapshots see them.

import type { Body, World } from '../../src/lib/world.ts';
import { CharacterController, type CharacterInput, type CharacterOptions } from '../../src/lib/character.ts';
import { QuerySnapshot } from '../../src/lib/query-snapshot.ts';
import { cookTriangleMesh } from '../../src/queries/mesh-cook.ts';
import { cookedMeshPose } from '../../src/queries/snapshot/mesh.ts';

export type V = [number, number, number];
export type Q = [number, number, number, number];
export interface Item { body: Body; position: V; rotation: Q; impulses: Array<{ impulse: V; point?: V }> }

/** A turn of `a` radians about x, y or z. */
export const about = (axis: 0 | 1 | 2, a: number): Q => {
  const q: Q = [0, 0, 0, Math.cos(a / 2)];
  q[axis] = Math.sin(a / 2);
  return q;
};

export class WalkingWorld {
  readonly world = { gravity: [0, -9.81, 0] as V, stepCount: 0 };
  readonly items: Item[] = [];
  readonly dt = 1 / 60;

  private put(shape: string, size: V, position: V, rotation: Q, extra: object): Item {
    const impulses: Item['impulses'] = [];
    const body = {
      id: this.items.length + 1, shape, size, hull: null, group: 1, alive: true, fixed: true, mass: 0, velocity: [0, 0, 0], world: this.world,
      applyImpulse: (impulse: V, point?: V) => impulses.push({ impulse, point }), ...extra,
    } as unknown as Body;
    const item = { body, position, rotation, impulses };
    this.items.push(item);
    return item;
  }

  box(size: V, position: V, rotation: Q = [0, 0, 0, 1], mass = 0): Item {
    return this.put('box', size, position, rotation, { fixed: !mass, mass });
  }

  mesh(positions: number[], indices: number[], doubleSided = false): Item {
    const mesh = cookTriangleMesh({ positions, indices, doubleSided } as Parameters<typeof cookTriangleMesh>[0]);
    const pose = cookedMeshPose(mesh);
    return this.put('mesh', [1, 1, 1], pose.slice(0, 3) as V, pose.slice(3) as Q, { mesh });
  }

  walker(options: Partial<CharacterOptions> = {}): CharacterController {
    return new CharacterController(this.world as unknown as World, { position: [0, 0.02, 0], collider: false, ...options });
  }

  snapshot(): QuerySnapshot {
    return QuerySnapshot.create({ source: this.world, step: this.world.stepCount, handles: this.items.map((i) => i.body), pose: this.items.flatMap((i) => [...i.position, ...i.rotation]), hullsCollide: true });
  }

  /** Steps with one input (or one a step), `each` after every step. */
  run(who: CharacterController, steps: number, input: CharacterInput | ((k: number) => CharacterInput) = {}, each?: (k: number) => void, move?: (k: number) => void): void {
    let snapshot = this.snapshot();
    for (let k = 0; k < steps; k++) {
      if (move) {
        move(k);
        this.world.stepCount++;
        snapshot = this.snapshot();
      }
      who.step(snapshot, this.dt, typeof input === 'function' ? input(k) : input);
      each?.(k);
    }
  }
}
