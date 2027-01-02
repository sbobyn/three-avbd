import * as THREE from 'three';

/**
 * An n × n sheet `size` wide at height y, a little crumpled, and centred a little off z = 0: round-off leaves a particle
 * that should be at 0 some 1e-24 away, which no longer fits an f32 once a mass multiplies it at the smaller scale.
 */
export function sheet(length: number, n: number, size: number, x: number, y: number): THREE.BufferGeometry {
  const p: number[] = [], t: number[] = [];
  for (let i = 0; i <= n; i++) for (let j = 0; j <= n; j++) p.push(
    (x + 0.011 + (j / n - 0.5) * size) * length,
    (y + 0.1 * i / n + 0.013 * ((i * 7 + j * 3) % 5)) * length,
    (0.017 + (i / n - 0.5) * size) * length);
  for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) { const a = i * (n + 1) + j; t.push(a, a + n + 1, a + 1, a + 1, a + n + 1, a + n + 2); }
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.BufferAttribute(Float32Array.from(p), 3));
  g.setIndex(t);
  return g;
}
