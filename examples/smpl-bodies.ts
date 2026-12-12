import { alignStudio, studioContact, type CrowdFits } from './studio-contact.ts';
import { makeSkeleton } from './cape-crowd-scene.ts';
import { skeletonRig } from './smpl-retarget.ts';
// The fitting and skinning maths are examples/smpl-retarget.ts. Here: reading the mesh and skeleton from the file,
// and HumanoidMeshes, which draws every figure of a page in one instanced draw per body model (male, female),
// skinned in the vertex shader from the bodies' poses in the solver's buffer (as BodyMesh draws them): nothing is
// read back. Rendering only: the bodies, colliders and solver are the page's, unchanged.

import { outfitIndex, fitStudio, readStudio, type StudioModel } from './studio-skin.ts';
import { mannequin } from './mannequin.ts';
import { cross, instanceIndex, normalize, storage, transformNormalToView, uint, varying, vec3, vertexIndex } from 'three/tsl';
import * as THREE from 'three/webgpu';
import type { Body, World } from 'three-avbd';
import { B_POS, B_ROT, BODY_FLOATS } from 'three-avbd/advanced';
import { type BodyModel, bodyModelOf, clusterIndex, heaviestBody, type HumanoidRig, SKIN_FLOATS, skinToBodies } from './smpl-retarget.ts';

export type Sex = 'male' | 'female';
type StudioPair = Record<Sex, StudioModel>;
type Detail = 'hero-male' | 'hero' | 'standard' | 'crowd';
export type BodyModels = Record<Sex, BodyModel> | 'studio' | { full: Partial<StudioPair>; coarse: Partial<StudioPair> };

async function loadStudio(preset: Detail): Promise<BodyModels> {
  const { GLTFLoader } = await import('three/addons/loaders/GLTFLoader.js');
  const loader = new GLTFLoader();
  const load = async (sex: Sex, detail: Detail) => readStudio((await loader.loadAsync(`/mannequins/${sex}-${detail}.glb`)).scene);
  const pair = async (detail: Detail) => {
    const [male, female] = await Promise.all([load('male', detail), load('female', detail)]);
    return { male, female };
  };
  if (preset === 'hero' || preset === 'hero-male') {
    const sex = preset === 'hero' ? 'female' : 'male';
    const full = { [sex]: await load(sex, 'hero') };
    return { full, coarse: full };
  }
  const coarse = await pair('crowd');
  return { full: preset === 'crowd' ? coarse : await pair('standard'), coarse };
}

export function loadBodyModels(preset: Detail = 'standard'): Promise<BodyModels | null> {
  if (new URLSearchParams(location.search).get('body') === 'proxy') return Promise.resolve('studio');
  return loadStudio(preset).catch(error => {
    console.warn('Could not load Blender mannequins. Showing proxies.', error);
    return 'studio' as const;
  });
}

/**
 * The first skinned mesh under `root` at rest, in the figure frame BodyModel asks for: vertices skinned and placed
 * as Three.js draws them (so the armature's scale and turn from the exporter are taken in), turned so the hips run
 * along x (left +x) and the neck is up (y), its feet at y = 0. Joint names lose their prefix (m_avg_, f_avg_).
 */
export function modelFromScene(root: THREE.Object3D): BodyModel {
  let mesh: THREE.SkinnedMesh | null = null;
  root.traverse((o) => { if (!mesh && (o as THREE.SkinnedMesh).isSkinnedMesh) mesh = o as THREE.SkinnedMesh; });
  if (!mesh) throw new Error('no skinned mesh in the file');
  const skinned: THREE.SkinnedMesh = mesh;
  root.updateMatrixWorld(true);
  skinned.skeleton.update();
  const g = skinned.geometry;
  const position = g.getAttribute('position');
  const normal = g.getAttribute('normal');
  const skinIndex = g.getAttribute('skinIndex');
  const skinWeight = g.getAttribute('skinWeight');
  if (!position || !normal || !skinIndex || !skinWeight) throw new Error('the mesh lacks positions, normals or skin weights');
  const count = position.count;
  const raw = new Float32Array(3 * count);
  const rawNormals = new Float32Array(3 * count);
  const v = new THREE.Vector3();
  const e = new THREE.Vector3();
  const n = new THREE.Vector3();
  for (let i = 0; i < count; i++) {
    skinned.getVertexPosition(i, v).applyMatrix4(skinned.matrixWorld);
    // The normal through the same (affine) skinning: the skinned point a little way along it, less the point
    n.fromBufferAttribute(normal, i);
    e.fromBufferAttribute(position, i).addScaledVector(n, 1e-3);
    skinned.applyBoneTransform(i, e).applyMatrix4(skinned.matrixWorld).sub(v).normalize();
    v.toArray(raw, 3 * i);
    e.toArray(rawNormals, 3 * i);
  }
  const names = skinned.skeleton.bones.map((b) => b.name.replace(/^[a-z]+_avg_/, ''));
  const joints = skinned.skeleton.bones.map((b) => b.getWorldPosition(new THREE.Vector3()));
  const find = (name: string) => {
    const k = names.indexOf(name);
    if (k < 0) throw new Error(`the skeleton has no ${name} joint`);
    return joints[k];
  };
  // The figure frame: left from the right hip to the left, up from the pelvis to the neck (made square to left)
  const left = find('L_Hip').clone().sub(find('R_Hip')).normalize();
  const up = find('Neck').clone().sub(find('Pelvis'));
  up.addScaledVector(left, -up.dot(left)).normalize();
  const forward = new THREE.Vector3().crossVectors(left, up);
  const turn = new THREE.Matrix4().makeBasis(left, up, forward).transpose();
  const positions = new Float32Array(3 * count);
  const normals = new Float32Array(3 * count);
  let floor = Infinity;
  for (let i = 0; i < count; i++) {
    v.fromArray(raw, 3 * i).applyMatrix4(turn).toArray(positions, 3 * i);
    floor = Math.min(floor, positions[3 * i + 1]);
    n.fromArray(rawNormals, 3 * i).applyMatrix4(turn).toArray(normals, 3 * i);
  }
  for (let i = 1; i < positions.length; i += 3) positions[i] -= floor;
  const jointPositions = new Float32Array(3 * joints.length);
  joints.forEach((j, k) => {
    j.applyMatrix4(turn).toArray(jointPositions, 3 * k);
    jointPositions[3 * k + 1] -= floor;
  });
  const index = g.index ? Uint32Array.from(g.index.array) : Uint32Array.from({ length: count }, (_, i) => i);
  return { positions, normals, skinIndex: Uint16Array.from(skinIndex.array), skinWeight: Float32Array.from(skinWeight.array), index, joints: names, jointPositions };
}

/** A model fitted to a rig: its per-vertex skin data and its full and coarse indices. */
interface Prepared { skin: Float32Array; full: Uint32Array; coarse: Uint32Array }
const prepared = new WeakMap<HumanoidRig, WeakMap<BodyModel, Prepared>>();

/** The coarse index's weld cell (m, in the mesh's rest pose). */
export const COARSE_CELL = 0.035;

function prepare(model: BodyModel, rig: HumanoidRig): Prepared {
  let byModel = prepared.get(rig);
  if (!byModel) prepared.set(rig, (byModel = new WeakMap()));
  let p = byModel.get(model);
  if (!p) {
    const skin = skinToBodies(model, rig);
    p = { skin, full: model.index, coarse: clusterIndex(model.positions, model.index, COARSE_CELL, heaviestBody(skin)) };
    byModel.set(model, p);
  }
  return p;
}

// Conservative visual budget for Blender meshes. Historical SMPL timings apply only to SMPL.
export const COARSE_ABOVE = 40;

export function studioCrowd(models: BodyModels | null) {
  if (!models || models === 'studio' || !('full' in models) || !models.full.male || !models.full.female) return;
  const fits: CrowdFits = [studioContact(models.full.male),studioContact(models.full.female)];
  const makeRig = (fit: CrowdFits[number]) => {
    const { bones } = makeSkeleton();
    alignStudio(bones,fit);
    const rig = skeletonRig(bones,fit.compact);
    // The compact shin/head proxies end inside the character.
    rig.points = { ...rig.points, crown:[0,1.81,0], soleL:[.1,.015,0], soleR:[-.1,.015,0] };
    return rig;
  };
  return { fits, rigs:{ male:makeRig(fits[0]), female:makeRig(fits[1]) } };
}

export interface HumanoidMeshesOptions {
  rigs?: Record<Sex,HumanoidRig>;
  /** Hide covered faces under the runway's opaque garments. */
  outfit?: string;
  detail?: 'full' | 'coarse';
  /** Colours of the two models' matte material. */
  colors?: Partial<Record<Sex, THREE.ColorRepresentation>>;
  /** Which model figure n wears. Default bodyModelOf: alternately male and female. */
  wear?: (figure: number) => Sex;
}

type V3 = THREE.Node<'vec3'>;
type V4 = THREE.Node<'vec4'>;

/** v turned by the unit quaternion q = (u, w), as BodyMesh turns a vertex. */
function rotateNode(q: V4, v: V3): V3 {
  const t = cross(q.xyz, v).mul(2);
  return v.add(t.mul(q.w)).add(cross(q.xyz, t));
}

/**
 * Every figure of a page drawn as a skinned body mesh: two meshes (male, female; figures alternate by index), each
 * one instanced draw of the figures wearing it. `figures[n]` lists figure n's bodies in `rig.roles` order. Add
 * `meshes` to the scene; disposing a mesh's geometry releases its storage (as a BodyMesh's does).
 */
export class HumanoidMeshes {
  readonly meshes: THREE.Mesh<THREE.InstancedBufferGeometry, THREE.MeshStandardNodeMaterial>[] = [];
  readonly detail: 'full' | 'coarse';
  private readonly world: World;
  private readonly slots: { attribute: THREE.StorageInstancedBufferAttribute; figures: (readonly Body[])[] }[] = [];
  private drawnVersion = -1;

  constructor(world: World, models: BodyModels, rig: HumanoidRig, figures: readonly (readonly Body[])[], options: HumanoidMeshesOptions = {}) {
    world.assertLive('HumanoidMeshes');
    if (!world.bodyAttribute) throw new Error('HumanoidMeshes: the world has no body attribute (create it with a renderer)');
    if (world.interpolate) throw new Error('HumanoidMeshes: draws the bodies\' current poses only (a World made without interpolate)');
    for (const f of figures) if (f.length !== rig.roles.length) throw new Error(`HumanoidMeshes: each figure is ${rig.roles.length} bodies`);
    this.world = world;
    this.detail = options.detail ?? (figures.length > (models !== 'studio' && !('full' in models) ? 150 : COARSE_ABOVE) ? 'coarse' : 'full');
    const perFigure = rig.roles.length;
    const bodies = storage(world.bodyAttribute, 'vec4', world.maxBodies * (BODY_FLOATS / 4)).toReadOnly();
    const colors: Record<Sex, THREE.ColorRepresentation> = { male: 0xb8aa9c, female: 0xc6b8aa, ...options.colors };
    // Both colours share a single procedural shape. Build it once per batch.
    const studio = models === 'studio' ? mannequin(rig, this.detail === 'coarse') : null;
    for (const sex of ['male', 'female'] as const) {
      const wearing = figures.filter((_, n) => (options.wear ?? bodyModelOf)(n) === sex);
      if (wearing.length === 0) continue;
      const blender = models !== 'studio' && 'full' in models ? models[this.detail][sex] : null;
      const model = models === 'studio' || 'full' in models ? null : models[sex];
      const p = blender ? fitStudio(blender, options.rigs?.[sex] ?? rig) : model ? prepare(model, rig) : { skin: studio!.skin, full: studio!.index, coarse: studio!.index };
      const geometry = new THREE.InstancedBufferGeometry();
      geometry.setIndex(new THREE.BufferAttribute(blender && options.outfit ? outfitIndex(blender, options.outfit) : p[this.detail], 1));
      geometry.setAttribute('position', new THREE.BufferAttribute(blender?.positions ?? model?.positions ?? studio!.positions, 3));
      geometry.instanceCount = wearing.length;
      const skinAttribute = new THREE.StorageInstancedBufferAttribute(p.skin, 4);
      const slotAttribute = new THREE.StorageInstancedBufferAttribute(new Uint32Array(wearing.length * perFigure), 1);
      const releases = [world.ownStorageAttribute(skinAttribute), world.ownStorageAttribute(slotAttribute)];
      geometry.addEventListener('dispose', () => { for (const release of releases) release(); });
      this.slots.push({ attribute: slotAttribute, figures: wearing });

      // Per vertex: up to four bodies (weight, point and normal in the body's frame); per instance its bodies' slots
      const skin = storage(skinAttribute, 'vec4', (p.skin.length / 4)).toReadOnly();
      const slots = storage(slotAttribute, 'uint', wearing.length * perFigure).toReadOnly();
      const base = vertexIndex.mul(SKIN_FLOATS / 4);
      let position: V3 = vec3(0, 0, 0);
      let normal: V3 = vec3(0, 0, 0);
      for (let k = 0; k < (studio ? 1 : 4); k++) {
        const point = skin.element(base.add(k)) as unknown as V4;
        const along = skin.element(base.add(4 + k)) as unknown as V4;
        const slot = slots.element(instanceIndex.mul(perFigure).add(uint(along.w)));
        const record = slot.mul(BODY_FLOATS / 4);
        const at = bodies.element(record.add(B_POS / 4)).xyz as unknown as V3;
        const turn = bodies.element(record.add(B_ROT / 4)) as unknown as V4;
        position = position.add(rotateNode(turn, point.xyz).add(at).mul(point.w));
        normal = normal.add(rotateNode(turn, along.xyz).mul(point.w));
      }
      const material = new THREE.MeshStandardNodeMaterial({ color: options.colors?.[sex] ?? (studio || blender ? 0xb8b8b8 : colors[sex]), roughness: 0.85, metalness: 0 });
      material.positionNode = position;
      material.normalNode = transformNormalToView(normalize(varying(normal)));
      const mesh = new THREE.Mesh(geometry, material);
      mesh.name = `${studio || blender ? "studio" : "smpl"}-${sex}`;
      mesh.frustumCulled = false;
      mesh.onBeforeRender = () => this.beforeRender();
      this.meshes.push(mesh);
    }
  }

  /** Triangles one figure is drawn with (the index in use), for each model. */
  get trianglesPerFigure(): number[] {
    return this.meshes.map((m) => m.geometry.index!.count / 3);
  }

  set visible(on: boolean) {
    for (const m of this.meshes) m.visible = on;
  }

  set castShadow(on: boolean) {
    for (const m of this.meshes) m.castShadow = on;
  }

  set receiveShadow(on: boolean) {
    for (const m of this.meshes) m.receiveShadow = on;
  }

  /** The materials, for the page to dispose with its own. */
  get materials(): THREE.MeshStandardNodeMaterial[] {
    return this.meshes.map((m) => m.material);
  }

  /** Write each instance's body slots (again after bodies come or go). */
  private beforeRender(): void {
    this.world.assertLive('HumanoidMeshes render');
    this.world.flushCommands();
    if (this.drawnVersion === this.world.version) return;
    for (const { attribute, figures } of this.slots) {
      const a = attribute.array as Uint32Array;
      figures.forEach((bodies, n) => bodies.forEach((b, k) => { a[n * bodies.length + k] = b.index; }));
      attribute.needsUpdate = true;
    }
    this.drawnVersion = this.world.version;
  }
}

/**
 * A "Body: mesh | capsules" choice, placed before `before` in the page's panel. Calls `onChange` with true for the
 * mesh; returns a function setting it from code. Only made where the body models loaded.
 */
export function addBodyToggle(before: Element, initial: boolean, onChange: (mesh: boolean) => void): (mesh: boolean) => void {
  const row = document.createElement('div');
  row.className = 'row';
  row.setAttribute('role', 'group');
  row.setAttribute('aria-label', 'Body drawing');
  const label = document.createElement('span');
  label.textContent = 'Body';
  const make = (text: string) => {
    const b = document.createElement('button');
    b.type = 'button';
    b.textContent = text;
    return b;
  };
  const mesh = make('mesh');
  const capsules = make('capsules');
  row.append(label, mesh, capsules);
  before.before(row);
  const set = (on: boolean) => {
    mesh.setAttribute('aria-pressed', String(on));
    capsules.setAttribute('aria-pressed', String(!on));
  };
  mesh.addEventListener('click', () => { set(true); onChange(true); });
  capsules.addEventListener('click', () => { set(false); onChange(false); });
  set(initial);
  return (on) => { set(on); onChange(on); };
}
