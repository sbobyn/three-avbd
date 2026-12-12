// Blender Studio bodies have already been posed and weighted to the crowd rig in metres.
import type * as THREE from 'three/webgpu';
import { rotate, SKIN_FLOATS, type HumanoidRig, type Role, type Vec3, type Quat } from './smpl-retarget.ts';

export function readStudio(scene: THREE.Object3D) {
  const meshes: THREE.SkinnedMesh[] = [];
  scene.traverse(o => { if ((o as THREE.SkinnedMesh).isSkinnedMesh) meshes.push(o as THREE.SkinnedMesh); });
  if (meshes.length !== 1) throw new Error('Expected one studio skin');
  scene.updateMatrixWorld(true);
  const mesh = meshes[0], g = mesh.geometry;
  try {
    if (!g.index) throw new Error('Missing studio triangles');
    return {
      positions: Float32Array.from(g.attributes.position.array),
      normals: Float32Array.from(g.attributes.normal.array),
      pivots: new Map(mesh.skeleton.bones.map(b => [b.name, b.matrixWorld.elements.slice(12,15) as Vec3])),
      joints: mesh.skeleton.bones.map(b => b.name as Role),
      indices: Uint16Array.from(g.attributes.skinIndex.array),
      weights: Float32Array.from(g.attributes.skinWeight.array),
      index: Uint32Array.from(g.index.array),
    };
  } finally {
    g.dispose();
    mesh.skeleton.dispose();
    for (const m of [mesh.material].flat()) m.dispose();
  }
}

export type StudioModel = ReturnType<typeof readStudio>;

export function fitStudio(model: StudioModel, rig: HumanoidRig) {
  const { positions, normals, weights, indices, index } = model;
  const slots = model.joints.map(name => rig.roles.indexOf(name));
  if (slots.includes(-1)) throw new Error('Unknown studio driver');
  const inv = rig.rest.map(({ rotation: [x,y,z,w] }): Quat => [-x,-y,-z,w]);
  const skin = new Float32Array(positions.length / 3 * SKIN_FLOATS);
  const { crown, soleL } = rig.points;
  const scale = (crown[1] - soleL[1]) / (1.81 - .015);
  // Sleeve clearance belongs to the collision rig. Keep the authored shoulder
  // span and slope, even when the arm drivers sit farther apart on the runway.
  for (let i = 0; i < positions.length / 3; i++) {
    const x = positions[i*3], y = positions[i*3+1], z = positions[i*3+2];
    const point = [x*scale, (y-.015)*scale + soleL[1], z*scale];
    const normal: Vec3 = [normals[i*3], normals[i*3+1], normals[i*3+2]];
    for (let k = 0; k < 4; k++) {
      const j = i*4+k, slot = slots[indices[j]];
      if (!weights[j]) continue;
      const p = rig.rest[slot].position;
      const local = rotate(inv[slot], [point[0]-p[0],point[1]-p[1],point[2]-p[2]]);
      skin.set([...local,weights[j]], i*SKIN_FLOATS+4*k);
      skin.set([...rotate(inv[slot],normal),slot], i*SKIN_FLOATS+16+4*k);
    }
  }
  return { positions, skin, full: index, coarse: index };
}

// Hide the interior of opaque garments while preserving hands at hip height.
const coveredBands: Record<string, [number,number]> = {
  dress: [.35,1.255], shorts: [.49,.98], trousers: [.13,.98], skirt: [.55,.98], shirt: [.98,1.29],
};
export function outfitIndex(model: StudioModel, outfit: string) {
  if (!Object.hasOwn(coveredBands, outfit)) return model.index;
  const [low,high] = coveredBands[outfit];
  const covered = new Uint8Array(model.positions.length / 3);
  for (let i = 0; i < covered.length; i++) {
    const y = model.positions[3*i+1];
    if (y < low || y > high) continue;
    let arm = 0;
    for (let k = i*4; k < i*4+4; k++) {
      if (/^(upperArm|forearm)/.test(model.joints[model.indices[k]])) arm += model.weights[k];
    }
    if (arm < .25) covered[i] = 1;
  }
  const out = [];
  for (let i = 0; i < model.index.length; i += 3) {
    const a = model.index[i], b = model.index[i+1], c = model.index[i+2];
    if (!(covered[a] && covered[b] && covered[c])) out.push(a,b,c);
  }
  return Uint32Array.from(out);
}
