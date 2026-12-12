import * as THREE from 'three/webgpu';
import type { ProxySpec } from 'three-avbd';

/** A capsule (a sphere when a = b) in world: segment ends and radius. */
export interface ProxyShape { a: [number, number, number]; b: [number, number, number]; r: number; bone: string }

const p = new THREE.Vector3();
/** Every proxy of PROXIES at the bones' current matrixWorld. */
export function posedCapsules(bones: readonly THREE.Bone[], proxies: readonly ProxySpec[]): ProxyShape[] {
  return proxies.map((spec) => {
    const m = (typeof spec.bone === 'number' ? bones[spec.bone] : bones.find(b => b.name === spec.bone)!).matrixWorld;
    const at = (v: readonly number[]) => { p.set(v[0], v[1], v[2]).applyMatrix4(m); return [p.x, p.y, p.z] as [number, number, number]; };
    if ('capsule' in spec && spec.capsule) return { a: at(spec.capsule.from), b: at(spec.capsule.to), r: spec.capsule.radius, bone: String(spec.bone) };
    if (!('sphere' in spec)) throw new Error('Expected a capsule or sphere');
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

// Relax the authored surface out of the posed collision volume before computing
// rest lengths and pins. The correction is never applied to simulated positions.
export function clearPattern(positions: number[], shapes: ProxyShape[], margin: number) {
  const point = new THREE.Vector3(), origin = new THREE.Vector3(), delta = new THREE.Vector3();
  const segments = shapes.map(s => ({
    line:new THREE.Line3(new THREE.Vector3(...s.a),new THREE.Vector3(...s.b)),
    radius:s.r+margin, sphere:s.a===s.b,
  }));
  for (let i=0; i<positions.length; i+=3) {
    point.fromArray(positions,i);
    for (let pass=0; pass<16; pass++) {
      let changed = false;
      for (const {line,radius,sphere} of segments) {
        if (sphere) origin.copy(line.start);
        else line.closestPointToPoint(point,true,origin);
        delta.subVectors(point,origin);
        if (delta.lengthSq() >= radius*radius) continue;
        if (delta.lengthSq() < 1e-15) delta.set(0,0,1);
        point.copy(origin).add(delta.setLength(radius+.0005));
        changed = true;
      }
      if (!changed) break;
    }
    point.toArray(positions,i);
  }
}
