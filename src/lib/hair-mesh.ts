import * as THREE from 'three/webgpu';
import { storage, vertexIndex } from 'three/tsl';
import { bindHairOutput, type HairRig } from './hair-deformation.ts';
import { releaseStorageAttribute } from './storage.ts';
import { strandSources, type StrandSet } from './strands.ts';

/** The caller retains geometry and source material. Dispose before removing the
 * strands. Attach at identity and call update after the final step each frame. */
export function createHairMesh(renderer: THREE.WebGPURenderer, strands: StrandSet,
  geometry: THREE.BufferGeometry, rig: HairRig, source?: THREE.MeshStandardNodeMaterial) {
  const { mesh, update, dispose } = buildHairMesh(renderer,strands,geometry,rig,source);
  return { mesh, update, dispose };
}

// Internal bridge for postprocessing the borrowed output before drawing.
export function buildHairMesh(renderer: THREE.WebGPURenderer, strands: StrandSet,
  geometry: THREE.BufferGeometry, rig: HairRig, source?: THREE.MeshStandardNodeMaterial) {
  const backend = renderer.backend as unknown as {
    device?: GPUDevice;
    createStorageAttribute(attribute: THREE.BufferAttribute): void;
    get(attribute: THREE.BufferAttribute): { buffer?: GPUBuffer };
  };
  const state = strandSources.get(strands);
  if (!state || state.device !== backend.device) throw new Error('Hair requires a live set on this renderer');
  const count = ('bindingA' in rig ? rig.bindingA : rig).starts.length;
  if (count !== geometry.attributes.position?.count) throw new Error('Hair vertex count mismatch');
  const attribute = new THREE.StorageInstancedBufferAttribute(new Float32Array(count*4),4);
  const material = source?.clone() ?? new THREE.MeshStandardNodeMaterial({ color: 0x43261c, roughness: .68, side: THREE.DoubleSide });
  let kernel: ReturnType<typeof bindHairOutput> | undefined;
  let disposed = false;
  function dispose() {
    if (disposed) return;
    disposed = true;
    state?.releases.delete(dispose);
    kernel?.dispose();
    material.dispose();
    releaseStorageAttribute(renderer,attribute);
  }
  try {
    backend.createStorageAttribute(attribute);
    const buffer = backend.get(attribute).buffer;
    if (!buffer) throw new Error('Hair storage unavailable');
    kernel = bindHairOutput(strands,rig,buffer);
    material.positionNode = storage(attribute,'vec4',count).toReadOnly().element(vertexIndex).xyz;
    material.flatShading = true;
    const mesh = new THREE.Mesh(geometry,material);
    mesh.frustumCulled = false;
    kernel.update();
    state.releases.add(dispose);
    return { mesh, update: kernel.update, dispose, output: buffer };
  } catch (e) { dispose(); throw e; }
}
