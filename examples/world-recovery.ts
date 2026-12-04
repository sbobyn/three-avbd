// Recovering from `world.error` (STE-3346, docs/API.md "Describing a World"): a World whose device was lost
// (or whose readback failed) cannot step again, but its host side still holds the last readback. Two ways back,
// on a new device:
// - from a checkpoint (exact): the spec the World was loaded from and a snapshot saved from it. Load the spec
//   with the same options, then restore: the run continues where the save was.
// - from `world.describe()` (approximate): the World as it last read, as a spec. Loading it starts afresh: the
//   bodies, particles and joints where they were, with no warm start, contacts or ramped penalties.
// Headless and renderer-free; tests-gpu/world-describe.gpu.test.ts runs it after a real device loss.

import { World, type SceneLoadOptions, type SceneSpec3D, type SceneWorld, type WorldSnapshot } from '../src/lib/index.ts';

/** A run to come back to: the spec its World was loaded from, and a snapshot saved from that World. */
export interface Checkpoint {
  spec: SceneSpec3D;
  snapshot: WorldSnapshot;
}

/**
 * A new World for one that failed (`lost.error` set): from `checkpoint` when there is one, else from
 * `lost.describe()`. `options` are the World options the failed World was loaded with, on a new device or
 * renderer. Destroys `lost`.
 */
export async function rebuild(lost: World, options: SceneLoadOptions, checkpoint?: Checkpoint): Promise<SceneWorld> {
  const spec = checkpoint?.spec ?? lost.describe({ name: 'rebuilt' });
  lost.destroy();
  const scene = await World.load(spec, options);
  if (checkpoint) {
    try {
      await scene.world.restore(checkpoint.snapshot);
    } catch (error) {
      scene.world.destroy();
      throw error;
    }
  }
  return scene;
}
