// The pairs `solidHeightfields: 'columns'` adds by deepening a heightfield body's box (STE-3747 PR 2,
// src/lib/heightfield.ts heightfieldColumnsDepth), counted on the CPU for scripts/heightfield-gaps.ts pour and
// scripts/solid-heightfields-cost.ts --pairs. A helper module: it runs nothing on its own.
//
// The broadphase pairs a body with the heightfield when their bounding spheres, world boxes and face axes all meet
// (src/avbd3d/gpu/wgsl-collision.ts testPair). Over an unturned heightfield whose plan covers the scene, only its up
// axis can separate them: a body is paired when |its centre's y - the heightfield's| <= the heightfield box's half
// height + the body's own half height along y + 1 mm. The added pairs are those within the deep box's half height
// and not the shallow one's (the heights' range alone): below it (bodies under the surface) or above it (the box's
// upward growth). Each is counted as finding a contact when this step's manifolds hold one between it and the
// heightfield. An estimate: it assumes the body's box as the broadphase's (spheres their radius).

import { MANIFOLD_WORDS } from '../src/avbd3d/gpu/layout.ts';
import { staticMeshSize } from '../src/lib/static-mesh.ts';
import type { Body, World } from '../src/lib/index.ts';

export interface AddedPairs {
  steps: number;
  below: number;
  belowFound: number;
  above: number;
  aboveFound: number;
  /** The most added in one step. */
  most: number;
}

export const addedPairs = (): AddedPairs => ({ steps: 0, below: 0, belowFound: 0, above: 0, aboveFound: 0, most: 0 });

/** A body's half height along y: a sphere's radius, else its box's (size full widths, turned by its rotation). */
function halfHeight(b: Body): number {
  if (b.shape === 'sphere') return b.size[0] / 2;
  const [x, y, z, w] = b.rotation;
  // The y row of the rotation matrix: each body axis's y component
  const ry = [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)];
  return (Math.abs(ry[0]) * b.size[0] + Math.abs(ry[1]) * b.size[1] + Math.abs(ry[2]) * b.size[2]) / 2;
}

/** The bodies with a manifold against body `h` in the last step. */
async function pairedWith(world: World, h: number): Promise<Set<number>> {
  const sv = world.solver as any; // eslint-disable-line @typescript-eslint/no-explicit-any
  const counters = await world.solver.readCounters();
  const n = Math.min(counters.manifolds, sv.manifoldCapacity);
  const mu = new Uint32Array(await sv.read(sv.storage.manifoldBuffers[1 - sv.storage.parity], n * MANIFOLD_WORDS * 4));
  const out = new Set<number>();
  for (let m = 0; m < n; m++) {
    const a = mu[m * MANIFOLD_WORDS], b = mu[m * MANIFOLD_WORDS + 1];
    if ((mu[m * MANIFOLD_WORDS + 3] & 15) === 0) continue;
    if (a === h) out.add(b);
    else if (b === h) out.add(a);
  }
  return out;
}

/**
 * Count the last step's added pairs into `t`: `before` the poses its broadphase saw (poses(), read before the step),
 * the manifolds the step's.
 */
export async function countAddedPairs(world: World, terrain: Body, before: Map<number, { y: number; half: number }>, t: AddedPairs): Promise<void> {
  const hf = terrain.heightfield!.heightfield;
  const deep = terrain.size[1] / 2;
  const shallow = staticMeshSize(hf.boxMin, hf.boxMax)[1] / 2;
  const found = await pairedWith(world, terrain.index);
  const cy = terrain.position[1];
  let added = 0;
  for (const [index, { y, half }] of before) {
    const d = Math.abs(y - cy) - half - 1e-3;
    if (!(d > shallow && d <= deep)) continue;
    added++;
    if (y < cy) { t.below++; if (found.has(index)) t.belowFound++; }
    else { t.above++; if (found.has(index)) t.aboveFound++; }
  }
  t.steps++;
  t.most = Math.max(t.most, added);
}

/** The dynamic bodies' centre heights and half heights, as the next step's broadphase will see them. */
export function poses(world: World): Map<number, { y: number; half: number }> {
  const out = new Map<number, { y: number; half: number }>();
  for (const b of world.bodies) if (!b.fixed && b.alive) out.set(b.index, { y: b.position[1], half: halfHeight(b) });
  return out;
}

export const showAddedPairs = (t: AddedPairs): string =>
  `${t.steps} steps: ${(t.below / t.steps).toFixed(2)} a step below (${t.belowFound} of ${t.below} found a contact), ${(t.above / t.steps).toFixed(2)} above (${t.aboveFound} of ${t.above}); at most ${t.most} in a step`;
