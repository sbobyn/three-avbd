// Proxy shapes of the fashion runway's mannequin in world space, from its bones' matrixWorld (f64): the
// clearance check at build (tests/fashion-runway.test.ts) and the penetration count while it walks
// (tests-gpu/fashion-runway.gpu.test.ts, scripts/fashion-runway.ts). No World needed.

import * as THREE from 'three/webgpu';
import { posedCapsules } from './posed-capsules.ts';
export { nearestGap, segmentDistance, type ProxyShape } from './posed-capsules.ts';
import { PROXIES } from './fashion-runway-scene.ts';

export function proxyShapes(bones: readonly THREE.Bone[], proxies = PROXIES) {
  return posedCapsules(bones, proxies);
}
