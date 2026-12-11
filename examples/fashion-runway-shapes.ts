// Proxy shapes of the fashion runway's mannequin in world space, from its bones' matrixWorld (f64): the
// clearance check at build (tests/fashion-runway.test.ts) and the penetration count while it walks
// (tests-gpu/fashion-runway.gpu.test.ts, scripts/fashion-runway.ts). No World needed.

import * as THREE from 'three/webgpu';
import { BONES, type BoneName } from './cape-crowd-scene.ts';
import { PROXIES } from './fashion-runway-scene.ts';

/** A capsule (a sphere when a = b) in world: segment ends and radius. */
export interface ProxyShape { a: [number, number, number]; b: [number, number, number]; r: number; bone: string }

const p = new THREE.Vector3();
/** Every proxy of PROXIES at the bones' current matrixWorld. */
export function proxyShapes(bones: readonly THREE.Bone[]): ProxyShape[] {
  return PROXIES.map((spec) => {
    const m = bones[BONES.indexOf(spec.bone as BoneName)].matrixWorld;
    const at = (v: readonly number[]) => { p.set(v[0], v[1], v[2]).applyMatrix4(m); return [p.x, p.y, p.z] as [number, number, number]; };
    if ('capsule' in spec && spec.capsule) return { a: at(spec.capsule.from), b: at(spec.capsule.to), r: spec.capsule.radius, bone: String(spec.bone) };
    const s = (spec as { sphere: { center?: readonly number[]; radius: number } }).sphere;
    const c = at(s.center ?? [0, 0, 0]);
    return { a: c, b: c, r: s.radius, bone: String(spec.bone) };
  });
}

/** Distance from point q to a proxy's segment (subtract r for the surface). */
export function segmentDistance(q: ArrayLike<number>, s: ProxyShape): number {
  const d = [s.b[0] - s.a[0], s.b[1] - s.a[1], s.b[2] - s.a[2]];
  const l2 = d[0] ** 2 + d[1] ** 2 + d[2] ** 2;
  const t = l2 > 0 ? Math.min(1, Math.max(0, ((q[0] - s.a[0]) * d[0] + (q[1] - s.a[1]) * d[1] + (q[2] - s.a[2]) * d[2]) / l2)) : 0;
  return Math.hypot(q[0] - s.a[0] - t * d[0], q[1] - s.a[1] - t * d[1], q[2] - s.a[2] - t * d[2]);
}

/** The smallest gap (m) between a point's sphere of radius `radius` and any proxy, and that proxy's bone. */
export function nearestGap(q: ArrayLike<number>, radius: number, shapes: readonly ProxyShape[]): { gap: number; bone: string } {
  let gap = Infinity;
  let bone = '';
  for (const s of shapes) {
    const g = segmentDistance(q, s) - s.r - radius;
    if (g < gap) { gap = g; bone = s.bone; }
  }
  return { gap, bone };
}
