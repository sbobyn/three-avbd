// A hull's faces as a three.js geometry at its true size, in its own principal frame (the main entry's hullGeometry
// is the same fan at unit size, for BodyMesh, and comes with the WebGPU build of three.js; this one needs only the core).

import * as THREE from 'three';
import type { HullShape } from '../avbd3d/hull.ts';

export function hullGeometry(shape: HullShape): THREE.BufferGeometry {
  const v = shape.vertices;
  const positions: number[] = [];
  const normals: number[] = [];
  for (const face of shape.faces) {
    // A fan from the first vertex (the face is convex, counter-clockwise from outside), flat-shaded
    for (let k = 1; k + 1 < face.verts.length; k++) {
      for (const i of [face.verts[0], face.verts[k], face.verts[k + 1]]) {
        positions.push(v[3 * i], v[3 * i + 1], v[3 * i + 2]);
        normals.push(face.normal[0], face.normal[1], face.normal[2]);
      }
    }
  }
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
  g.setAttribute('normal', new THREE.Float32BufferAttribute(normals, 3));
  return g;
}
