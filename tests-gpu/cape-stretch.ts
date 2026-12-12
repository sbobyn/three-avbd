import type { ParticleSet } from '../src/lib/index.ts';
import { CAPE } from '../examples/cape-crowd-scene.ts';

// The shoulder arc and flared hem give each structural edge its own rest length.
// Include the pinned row, just as in the flat pattern.
export function capeStretch(cape: ParticleSet): number {
  const { nx, ny } = CAPE;
  const length = (p: Float32Array, a: number, b: number) =>
    Math.hypot(p[a] - p[b], p[a + 1] - p[b + 1], p[a + 2] - p[b + 2]);
  const strain = (a: number, b: number) =>
    length(cape.positions, a, b) / length(cape.initial.positions, a, b) - 1;
  let worst = 0;
  for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) {
    const a = 3 * (j * nx + i);
    if (i + 1 < nx) worst = Math.max(worst, strain(a, a + 3));
    if (j + 1 < ny) worst = Math.max(worst, strain(a, a + 3 * nx));
  }
  return worst;
}
