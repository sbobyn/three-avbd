// Debug drawing of a cooked collider (docs/MESH_INGEST_DESIGN.md §3 "Preview", STE-3770): its surface as a three.js
// geometry in the mesh's frame, so it sits on the render mesh with no transform; a wireframe or translucent object of
// it; and a mesh-frame geometry re-expressed for BodyMesh, which draws thousands of bodies of one cooked shape.

import * as THREE from 'three';
import { hullGeometry } from './hull-geometry.ts';
import { bodySize, type CookedCollider } from './collider.ts';

type Placed = Pick<CookedCollider, 'shape' | 'frame'>;

/**
 * The collider's surface as triangles with normals, in the mesh's own frame: draw it where the render mesh is drawn.
 * `segments` sets how round a sphere or capsule is drawn (default 16 around).
 */
export function colliderGeometry(cooked: Placed, options: { segments?: number } = {}): THREE.BufferGeometry {
  const s = cooked.shape;
  const around = Math.max(6, Math.floor(options.segments ?? 16));
  const geometry: THREE.BufferGeometry = s.shape === 'box' ? new THREE.BoxGeometry(s.size[0], s.size[1], s.size[2])
    : s.shape === 'sphere' ? new THREE.SphereGeometry(s.radius, around, Math.max(4, around >> 1))
    : s.shape === 'capsule' ? new THREE.CapsuleGeometry(s.radius, 2 * s.halfLength, Math.max(2, around >> 2), around)
    : hullGeometry(s.hull);
  const { position, rotation } = cooked.frame;
  geometry.applyMatrix4(new THREE.Matrix4().compose(new THREE.Vector3(...position), new THREE.Quaternion(...rotation), new THREE.Vector3(1, 1, 1)));
  return geometry;
}

export interface ColliderPreviewOptions {
  /** 'wireframe' (the default): the collider's edges as lines. 'translucent': its surface, see-through. */
  style?: 'wireframe' | 'translucent';
  color?: THREE.ColorRepresentation;
  /** 'translucent' only (default 0.35). */
  opacity?: number;
  segments?: number;
}

/**
 * A debug object of the cooked collider to draw over the render mesh: add it to the render mesh (or give it the
 * same transform). Wireframe: a box's and a hull's edges, a sphere's and a capsule's triangles. Dispose its geometry
 * and material when done.
 */
export function colliderPreview(cooked: Placed, options: ColliderPreviewOptions = {}): THREE.LineSegments | THREE.Mesh {
  const surface = colliderGeometry(cooked, options);
  const color = options.color ?? 0x35e0c0;
  if ((options.style ?? 'wireframe') === 'translucent') {
    return new THREE.Mesh(surface, new THREE.MeshBasicMaterial({ color, transparent: true, opacity: options.opacity ?? 0.35, depthWrite: false }));
  }
  const flat = cooked.shape.shape === 'box' || cooked.shape.shape === 'hull';
  const lines = flat ? new THREE.EdgesGeometry(surface, 1) : new THREE.WireframeGeometry(surface);
  surface.dispose();
  return new THREE.LineSegments(lines, new THREE.LineBasicMaterial({ color }));
}

/**
 * A geometry given in the mesh's frame (the render mesh, or `colliderGeometry`) as BodyMesh draws a body of this
 * cooked collider: in the body's own frame, divided by the body's size (BodyMesh scales a unit geometry by it).
 * Give the result as `geometry` to a BodyMesh over a list of the bodies (`bodies: Body[]`, the default 'box' parts):
 * every body then draws the mesh where its collider says it is. Positions and normals only.
 */
export function bodyMeshGeometry(cooked: Placed, geometry: THREE.BufferGeometry): THREE.BufferGeometry {
  const size = bodySize(cooked.shape);
  const inverse = new THREE.Quaternion(...cooked.frame.rotation).invert();
  const centre = new THREE.Vector3(...cooked.frame.position);
  const source = geometry.getAttribute('position');
  const normals = geometry.getAttribute('normal');
  const positions = new Float32Array(3 * source.count);
  const outNormals = normals ? new Float32Array(3 * source.count) : null;
  const v = new THREE.Vector3();
  for (let i = 0; i < source.count; i++) {
    v.fromBufferAttribute(source, i).sub(centre).applyQuaternion(inverse);
    positions.set([v.x / size[0], v.y / size[1], v.z / size[2]], 3 * i);
    if (outNormals) {
      // A unit geometry's normal is the true one times the size (BodyMesh divides by it again)
      v.fromBufferAttribute(normals!, i).applyQuaternion(inverse);
      v.set(v.x * size[0], v.y * size[1], v.z * size[2]).normalize();
      outNormals.set([v.x, v.y, v.z], 3 * i);
    }
  }
  const out = new THREE.BufferGeometry();
  out.setAttribute('position', new THREE.BufferAttribute(positions, 3));
  if (outNormals) out.setAttribute('normal', new THREE.BufferAttribute(outNormals, 3));
  if (geometry.index) out.setIndex(geometry.index.clone());
  return out;
}
