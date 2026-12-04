// A procedural Three.js skeleton for the skeleton-binding tests (no character asset): a chain of
// bones with a branch, a non-identity bind pose (every bone offset and turned from its parent), under
// a root Object3D that may carry a uniform scale, and a SkinnedMesh whose vertices sit around the
// bones with two to four influences each. `pose(t)` animates every bone about its own axis and moves
// the root; matrices are updated before it returns.

import { Bone, BufferGeometry, Float32BufferAttribute, Matrix4, MeshBasicMaterial, Object3D, Quaternion, Skeleton, SkinnedMesh, Uint16BufferAttribute, Vector3 } from 'three';

export interface TestSkeleton {
  root: Object3D;
  bones: Bone[];
  skeleton: Skeleton;
  /** Each bone's parent bone (-1 for the first). */
  parents: number[];
  /** Bind rotations (local), to animate about. */
  bind: Quaternion[];
  pose(t: number, shift?: Vector3): void;
}

/**
 * `chain` bones in a row (the spine), then `branch` bones in a row from bone `at` (an arm). Bone k's
 * local offset and bind rotation vary with k; the root sits at `origin` with a uniform `scale`.
 */
export function makeSkeleton({ chain = 16, branch = 8, at = 6, scale = 1, length = 0.08 }: { chain?: number; branch?: number; at?: number; scale?: number; length?: number } = {}): TestSkeleton {
  const root = new Object3D();
  root.position.set(0.2, 1, -0.3);
  root.quaternion.setFromAxisAngle(new Vector3(0, 1, 0), 0.4);
  root.scale.setScalar(scale);
  const bones: Bone[] = [];
  const parents: number[] = [];
  const bind: Quaternion[] = [];
  const add = (parent: number, offset: Vector3, axis: Vector3, angle: number) => {
    const bone = new Bone();
    bone.name = `bone${bones.length}`;
    bone.position.copy(offset);
    bone.quaternion.setFromAxisAngle(axis.normalize(), angle);
    (parent < 0 ? root : bones[parent]).add(bone);
    parents.push(parent);
    bind.push(bone.quaternion.clone());
    bones.push(bone);
  };
  for (let k = 0; k < chain; k++) add(k - 1, new Vector3(0.01 * Math.sin(k), k === 0 ? 0 : length, 0.005 * k), new Vector3(1, 0.3 * k, 0.2), 0.05 + 0.02 * k);
  for (let k = 0; k < branch; k++) add(k === 0 ? at : chain + k - 1, new Vector3(k === 0 ? 0.06 : length, 0.01, 0), new Vector3(0.2, 0.1 * k, 1), k === 0 ? -1.2 : 0.1);
  root.updateMatrixWorld(true);
  const skeleton = new Skeleton(bones);
  const base = root.position.clone();
  const pose = (t: number, shift = new Vector3()) => {
    bones.forEach((bone, k) => {
      const axis = new Vector3(Math.sin(k), Math.cos(1.3 * k), 0.5).normalize();
      bone.quaternion.copy(bind[k]).multiply(new Quaternion().setFromAxisAngle(axis, 0.6 * Math.sin(2 * t + 0.7 * k)));
    });
    root.position.copy(base).add(new Vector3(0.3 * Math.sin(t), 0.1 * Math.sin(3 * t), 0)).add(shift);
    root.updateMatrixWorld(true);
  };
  return { root, bones, skeleton, parents, bind, pose };
}

/**
 * A SkinnedMesh on the skeleton (a child of its root, attached bind mode, bound at the current pose):
 * per bone, `perBone` vertices a few centimetres around it, each skinned to the bone, its parent, its
 * first child and a second neighbour with weights summing to 1 (two to four nonzero).
 */
export function makeSkinnedMesh(s: TestSkeleton, perBone = 3): SkinnedMesh {
  const positions: number[] = [];
  const indices: number[] = [];
  const weights: number[] = [];
  const children = s.bones.map((_, k) => s.parents.indexOf(k));
  const p = new Vector3();
  s.root.updateMatrixWorld(true);
  const toMesh = new Matrix4().copy(s.root.matrixWorld).invert();
  s.bones.forEach((bone, k) => {
    for (let j = 0; j < perBone; j++) {
      // Around the bone, in world space, then into the mesh's (the root's) frame
      p.set(0.03 * Math.cos(2.1 * j + k), 0.02 * j, 0.03 * Math.sin(2.1 * j + k)).applyMatrix4(bone.matrixWorld).applyMatrix4(toMesh);
      positions.push(p.x, p.y, p.z);
      const parent = Math.max(s.parents[k], 0);
      const child = Math.max(children[k], 0);
      const other = Math.max(s.parents[parent], 0);
      const n = 2 + ((k + j) % 3);
      const w = [[0.7, 0.3, 0, 0], [0.5, 0.3, 0.2, 0], [0.4, 0.3, 0.2, 0.1]][n - 2];
      indices.push(k, parent, child, other);
      weights.push(...w);
    }
  });
  const geometry = new BufferGeometry();
  geometry.setAttribute('position', new Float32BufferAttribute(positions, 3));
  geometry.setAttribute('skinIndex', new Uint16BufferAttribute(indices, 4));
  geometry.setAttribute('skinWeight', new Float32BufferAttribute(weights, 4));
  const mesh = new SkinnedMesh(geometry, new MeshBasicMaterial());
  s.root.add(mesh);
  mesh.bind(s.skeleton);
  return mesh;
}

/** Where Three.js skins vertex `i` (applyBoneTransform, then the mesh's matrixWorld), in world space. */
export function skinnedVertex(mesh: SkinnedMesh, i: number): [number, number, number] {
  const v = new Vector3().fromBufferAttribute(mesh.geometry.getAttribute('position') as Float32BufferAttribute, i);
  mesh.applyBoneTransform(i, v).applyMatrix4(mesh.matrixWorld);
  return [v.x, v.y, v.z];
}
