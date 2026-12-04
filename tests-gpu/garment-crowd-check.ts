// The garment crowd's invariants (examples/garment-crowd-scene.ts), shared by
// tests-gpu/garment-crowd.gpu.test.ts and scripts/garment-crowd.ts: pinned particles against the
// linear-blend skin computed in f64 from the bones' matrixWorld (tests-gpu/cape-crowd.gpu.test.ts's
// method), particle centres against every proxy, the largest edge strain of every garment, and
// non-finite state.

import { Matrix4, Quaternion, Vector3 } from 'three/webgpu';
import { type GarmentCrowd, GARMENT, GARMENT_PARTICLES } from '../examples/garment-crowd-scene.ts';
import type { Body } from '../src/lib/index.ts';

export const MARGIN = 0.01;
/** Where a particle centre rests against a proxy: proxy radius plus particle radius less the margin. */
export const REST = GARMENT.thickness - MARGIN;

interface Shape { a: number[]; b: number[]; r: number }
function shapeOf(body: Body): Shape {
  const p = body.position;
  const r = body.size[0] / 2;
  if (body.shape === 'sphere') return { a: [...p], b: [...p], r };
  const h = body.size[1] / 2 - r;
  const axis = new Vector3(0, h, 0).applyQuaternion(new Quaternion(...body.rotation));
  return { a: [p[0] - axis.x, p[1] - axis.y, p[2] - axis.z], b: [p[0] + axis.x, p[1] + axis.y, p[2] + axis.z], r };
}
function segmentDistance(q: ArrayLike<number>, s: Shape): number {
  const d = [s.b[0] - s.a[0], s.b[1] - s.a[1], s.b[2] - s.a[2]];
  const l2 = d[0] ** 2 + d[1] ** 2 + d[2] ** 2;
  const t = l2 > 0 ? Math.min(1, Math.max(0, ((q[0] - s.a[0]) * d[0] + (q[1] - s.a[1]) * d[1] + (q[2] - s.a[2]) * d[2]) / l2)) : 0;
  return Math.hypot(q[0] - s.a[0] - t * d[0], q[1] - s.a[1] - t * d[1], q[2] - s.a[2] - t * d[2]);
}

/** A pinned particle's point in each of its bones' rigid frames at bind time, in f64. */
export interface PinLocal { index: number; bones: number[]; weights: number[]; locals: Vector3[] }
const scratch = new Vector3();
function rigid(m: Matrix4): { position: Vector3; rotation: Quaternion } {
  const position = new Vector3();
  const rotation = new Quaternion();
  m.decompose(position, rotation, scratch);
  return { position, rotation };
}
/** Every figure's pins, from the positions as added (call before the first step). */
export function pinLocals(crowd: GarmentCrowd): PinLocal[][] {
  const p = crowd.cloth.set.positions;
  return crowd.figures.map((f) => f.pinned.map((index, k) => {
    const out: PinLocal = { index, bones: [], weights: [], locals: [] };
    for (let s = 0; s < 4; s++) {
      const w = f.skin.weights[4 * k + s];
      if (w === 0) continue;
      const b = f.skin.bones[4 * k + s];
      const { position, rotation } = rigid(f.bones[b].matrixWorld);
      out.bones.push(b);
      out.weights.push(w);
      out.locals.push(new Vector3(p[3 * index], p[3 * index + 1], p[3 * index + 2]).sub(position).applyQuaternion(rotation.invert()));
    }
    return out;
  }));
}
function skinned(f: GarmentCrowd['figures'][number], c: PinLocal): Vector3 {
  const out = new Vector3();
  let sum = 0;
  c.bones.forEach((b, s) => {
    const { position, rotation } = rigid(f.bones[b].matrixWorld);
    out.addScaledVector(c.locals[s].clone().applyQuaternion(rotation).add(position), c.weights[s]);
    sum += c.weights[s];
  });
  return out.divideScalar(sum);
}

export interface Worst {
  /** Largest pinned particle's distance from its skin (m). */
  pin: number;
  /** Deepest free particle centre past resting contact with a proxy (m), and samples with a centre inside one. */
  depth: number;
  inside: number;
  /** The same for skirt particles alone (also in depth and inside). */
  skirtDepth: number;
  skirtInside: number;
  /** Largest edge strain (every triangle edge: warp, weft and diagonal), capes and skirts apart. */
  capeStrain: number;
  skirtStrain: number;
  lowest: number;
  bad: number;
}
export const worstStart = (): Worst => ({ pin: 0, depth: -Infinity, inside: 0, skirtDepth: -Infinity, skirtInside: 0, capeStrain: 0, skirtStrain: 0, lowest: Infinity, bad: 0 });

/** The scene's invariants at one readback (after world.read()), folded into `worst`. */
export function check(crowd: GarmentCrowd, pins: PinLocal[][] | null, worst: Worst): void {
  const shapes = crowd.figures.flatMap((f) => f.binding.proxies.map(shapeOf));
  const { cloth } = crowd;
  const p = cloth.set.positions;
  const v = cloth.set.velocities;
  for (let i = 0; i < p.length; i++) if (!Number.isFinite(p[i]) || !Number.isFinite(v[i])) worst.bad++;
  const pinned = new Uint8Array(cloth.set.count);
  crowd.figures.forEach((f, n) => {
    for (const index of f.pinned) pinned[index] = 1;
    if (pins) for (const c of pins[n]) {
      const e = skinned(f, c);
      worst.pin = Math.max(worst.pin, Math.hypot(p[3 * c.index] - e.x, p[3 * c.index + 1] - e.y, p[3 * c.index + 2] - e.z));
    }
  });
  for (let i = 0; i < cloth.set.count; i++) {
    const q = p.subarray(3 * i, 3 * i + 3);
    const skirt = crowd.figures[Math.floor(i / GARMENT_PARTICLES)].skirt;
    worst.lowest = Math.min(worst.lowest, q[1] - REST);
    if (pinned[i]) continue; // pinned by the collar or waistband, beside their bones by construction
    for (const s of shapes) {
      if (Math.abs(q[0] - s.a[0]) > 1.2 || Math.abs(q[2] - s.a[2]) > 1.2) continue;
      const d = segmentDistance(q, s);
      worst.depth = Math.max(worst.depth, s.r + REST - d);
      if (d < s.r) worst.inside++;
      if (skirt) {
        worst.skirtDepth = Math.max(worst.skirtDepth, s.r + REST - d);
        if (d < s.r) worst.skirtInside++;
      }
    }
  }
  const e = cloth.topology.edges;
  const r = cloth.topology.positions;
  for (let k = 0; k < e.length; k += 2) {
    const [a, b] = [e[k], e[k + 1]];
    const now = Math.hypot(p[3 * a] - p[3 * b], p[3 * a + 1] - p[3 * b + 1], p[3 * a + 2] - p[3 * b + 2]);
    const rest = Math.hypot(r[3 * a] - r[3 * b], r[3 * a + 1] - r[3 * b + 1], r[3 * a + 2] - r[3 * b + 2]);
    const strain = now / rest - 1;
    if (crowd.figures[Math.floor(a / GARMENT_PARTICLES)].skirt) worst.skirtStrain = Math.max(worst.skirtStrain, strain);
    else worst.capeStrain = Math.max(worst.capeStrain, strain);
  }
}
