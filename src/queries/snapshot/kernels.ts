// The table of world shapes a snapshot answers for. A new world shape is one new
// file beside box.ts and one line here; until it has its kernel it is not supported by queries
// (the snapshot refuses a body of a shape with no kernel rather than skipping it).

import type { ShapeKernel } from './data.ts';
import { boxKernel } from './box.ts';
import { capsuleKernel } from './capsule.ts';
import { hullKernel } from './hull.ts';
import { meshKernel } from './mesh.ts';
import { sphereKernel } from './sphere.ts';

export const KERNELS: readonly ShapeKernel[] = [boxKernel, sphereKernel, hullKernel, capsuleKernel, meshKernel];

export const KERNEL_INDEX: ReadonlyMap<string, number> = new Map(KERNELS.map((k, i) => [k.shape, i]));
