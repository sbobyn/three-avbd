// An independently skinned hero. The collision capsules are siblings driven
// by the same bone matrices. Their radii, offsets and count never enter here.
import * as THREE from 'three/webgpu';
import { type StudioModel } from './studio-skin.ts';
import type { Role } from './smpl-retarget.ts';

const driver: Record<Role,string> = {
  pelvis:'hips', torso:'spine', head:'head', upperArmL:'armL', upperArmR:'armR',
  forearmL:'forearmL', forearmR:'forearmR', thighL:'thighL', thighR:'thighR', shinL:'shinL', shinR:'shinR',
};

export function runwaySkin(model: StudioModel, skeleton: THREE.Skeleton) {
  const slots = model.joints.map(role => skeleton.bones.findIndex(b => b.name === driver[role]));
  if (slots.includes(-1)) throw new Error('Missing a studio bone');
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute('position', new THREE.BufferAttribute(model.positions,3));
  geometry.setAttribute('normal', new THREE.BufferAttribute(model.normals,3));
  geometry.setAttribute('skinIndex', new THREE.Uint16BufferAttribute(model.indices.map(i => slots[i]),4));
  geometry.setAttribute('skinWeight', new THREE.BufferAttribute(model.weights,4));
  geometry.setIndex(new THREE.BufferAttribute(model.index,1));
  const material = new THREE.MeshPhysicalNodeMaterial({
    color:0xb8b8b8, roughness:.82, metalness:0, specularIntensity:.18,
    sheen:.09, sheenColor:new THREE.Color(0xb8becb), sheenRoughness:.55,
  });
  const mesh = new THREE.SkinnedMesh(geometry,material);
  mesh.bindMode = THREE.DetachedBindMode;
  mesh.bind(skeleton, new THREE.Matrix4());
  mesh.frustumCulled = false;
  return { meshes:[mesh], materials:[material], set visible(value:boolean) { mesh.visible = value; } };
}
