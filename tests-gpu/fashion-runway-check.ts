// The fashion runway's invariants (examples/fashion-runway-scene.ts), shared by
// tests-gpu/fashion-runway.gpu.test.ts and scripts/fashion-runway.ts, read after world.read(): non-finite
// state, the largest edge stretch of the outfit (every triangle edge: now over rest), free cloth particle
// centres inside a body proxy (and the deepest), whether the outfit is still on the body (its farthest
// particle from the hips bone), and the accessories' chains (largest link stretch, the purse's distance
// below the shoulder).

import { Vector3 } from 'three/webgpu';
import type { Runway } from '../examples/fashion-runway-scene.ts';
import { proxyShapes, segmentDistance } from '../examples/fashion-runway-shapes.ts';

export interface Worst {
  /** Non-finite positions or velocities seen (cloth and chains). */
  bad: number;
  /** Largest edge stretch ratio of the outfit (now / rest; 1.02 is 2% past rest). */
  stretch: number;
  /** Most free cloth particle centres inside a proxy at one readback, and the deepest any went (m past the surface). */
  inside: number;
  deepest: number;
  /** Farthest cloth particle from the hips bone (m): an outfit that fell off would be metres away. */
  farthest: number;
  /** Largest chain link stretch ratio of each accessory (strap, necklace, earrings), and the purse's largest distance from the strap's pinned end (m). */
  chain: Record<string, number>;
  purse: number;
  samples: number;
}
export const worstStart = (): Worst => ({ bad: 0, stretch: 0, inside: 0, deepest: 0, farthest: 0, chain: {}, purse: 0, samples: 0 });

const hips = new Vector3();
/** Fold one readback of `run` into `worst`. */
export function check(run: Runway, worst: Worst): void {
  worst.samples++;
  const { cloth } = run;
  const p = cloth.set.positions;
  const v = cloth.set.velocities;
  for (let i = 0; i < p.length; i++) if (!Number.isFinite(p[i]) || !Number.isFinite(v[i])) worst.bad++;
  // Stretch: every edge against its rest length (the cloth's own topology positions)
  const e = cloth.topology.edges;
  const r = cloth.topology.positions;
  for (let k = 0; k < e.length; k += 2) {
    const [a, b] = [e[k], e[k + 1]];
    const now = Math.hypot(p[3 * a] - p[3 * b], p[3 * a + 1] - p[3 * b + 1], p[3 * a + 2] - p[3 * b + 2]);
    const rest = Math.hypot(r[3 * a] - r[3 * b], r[3 * a + 1] - r[3 * b + 1], r[3 * a + 2] - r[3 * b + 2]);
    worst.stretch = Math.max(worst.stretch, now / rest);
  }
  // Penetration: free particle centres inside a proxy, at the bones' current pose (the pose the World was given)
  const shapes = proxyShapes(run.bones, run.options.fit?.proxies);
  const pinned = new Uint8Array(cloth.set.count);
  for (const i of run.pinned) pinned[i] = 1;
  hips.setFromMatrixPosition(run.bones[0].matrixWorld);
  let inside = 0;
  for (let i = 0; i < cloth.set.count; i++) {
    const q = p.subarray(3 * i, 3 * i + 3);
    worst.farthest = Math.max(worst.farthest, Math.hypot(q[0] - hips.x, q[1] - hips.y, q[2] - hips.z));
    if (pinned[i]) continue;
    for (const s of shapes) {
      const d = segmentDistance(q, s);
      if (d < s.r) {
        inside++;
        worst.deepest = Math.max(worst.deepest, s.r - d);
        break;
      }
    }
  }
  worst.inside = Math.max(worst.inside, inside);
  for (const acc of run.accessories) {
    for (const set of acc.sets) {
      const x = set.positions;
      for (let i = 0; i < x.length; i++) if (!Number.isFinite(x[i])) worst.bad++;
    }
    for (const l of acc.links) {
      const x = l.set.positions;
      const now = Math.hypot(x[3 * l.a] - x[3 * l.b], x[3 * l.a + 1] - x[3 * l.b + 1], x[3 * l.a + 2] - x[3 * l.b + 2]);
      worst.chain[acc.name] = Math.max(worst.chain[acc.name] ?? 0, now / l.rest);
    }
    if (acc.name === 'purse') {
      const x = acc.sets[0].positions;
      const b = acc.bodies[0].position;
      if (!b.every(Number.isFinite)) worst.bad++;
      worst.purse = Math.max(worst.purse, Math.hypot(b[0] - x[0], b[1] - x[1], b[2] - x[2]));
    }
  }
}
