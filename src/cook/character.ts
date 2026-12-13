// Character authoring is CPU-only. World keeps ownership of targets, collision and constraints.
import { Mesh, Quaternion, SkinnedMesh, Vector3, type Object3D } from 'three';
import { packMatrices } from '../lib/target-poses.ts';
import { buildClothTopology } from '../lib/cloth-topology.ts';
import type { World } from '../lib/world.ts';
import type { Cloth } from '../lib/cloth.ts';
import type { TetElements } from '../lib/particles.ts';
import type { ProxySpec, SkeletonBinding } from '../lib/skeleton-binding.ts';
import { sha256, sceneAssetHash } from '../scene/asset-hash.ts';
import { fitBoneProxies } from './bone-proxies.ts';
import { cookCage } from './soft-volume.ts';
import { sourceArrays } from './mesh.ts';
import { preparePhysicsMesh, readPhysicsMesh, type PhysicsMesh } from './physics-mesh.ts';
import type { ColliderSidecar } from './sidecar.ts';
import { readGeometryGLB } from './glb.ts';

type Pin = { bone: string; vertices: number[]; weight?: number };
export type CharacterRegion =
  | { mesh: string; kind: 'rigid'; bone: string; preset: 'leather' | 'metal'; material?: Partial<typeof materials.leather> }
  | { mesh: string; kind: 'cloth'; pins: Pin[]; preset: 'silk' | 'canvas'; material?: Partial<typeof materials.silk> }
  | { mesh: string; kind: 'soft'; pins: Pin[]; preset: 'foam' | 'rubber'; material?: Partial<typeof materials.foam> };

export interface CharacterRecipe {
  skin: string;
  inset?: number;
  regions: CharacterRegion[];
}

// Starting values in SI units. Store the actual values in the asset so future presets cannot change it.
const materials = {
  leather: { density: 850, friction: .6 }, metal: { density: 7800, friction: .35 },
  silk: { density: .09, bending: .00002, stretch: 12000 }, canvas: { density: .4, bending: .0004, stretch: 30000 },
  foam: { density: 120, youngs: 30000, poisson: .3, damping: .004 },
  rubber: { density: 950, youngs: 120000, poisson: .4, damping: .003 },
};

export function characterMaterial(spec: CharacterRegion) {
  const preset = materials[spec.preset];
  if (!Object.hasOwn(materials, spec.preset)) throw new Error('Unknown material preset');
  if (spec.material !== undefined && (!spec.material || typeof spec.material !== 'object' || Array.isArray(spec.material)))
    throw new Error('Expected material parameters');
  const values = { ...preset, ...spec.material };
  for (const [key, value] of Object.entries(values)) {
    if (!Object.hasOwn(preset, key) || typeof value !== 'number' || !Number.isFinite(Math.fround(value)) ||
        value < 0 || (['density', 'stretch', 'youngs'].includes(key) && Math.fround(value) === 0) ||
        (key === 'poisson' && Math.fround(value) >= .5)) throw new Error('Invalid material parameter: ' + key);
  }
  return values;
}

type Region = { mesh: string; hash: string } & (
  | { kind: 'rigid'; bone: string; sidecar: ColliderSidecar }
  | { kind: 'cloth'; pins: Pin[]; material: typeof materials.silk }
  | { kind: 'soft'; pins: Pin[]; material: typeof materials.foam; positions: number[]; tets: number[]; masses: number[] }
);

export interface CharacterAsset {
  format: 'three-avbd-character';
  version: 1 | 2;
  skin: string;
  hash: string;
  proxies: ProxySpec[];
  skipped: number[];
  regions: Region[];
}

export interface CharacterPhysics {
  binding: SkeletonBinding;
  rigid: ReadonlyMap<string, PhysicsMesh>;
  cloth: ReadonlyMap<string, Cloth>;
  soft: ReadonlyMap<string, TetElements>;
  /** After animation and matrix updates, before stepping. */
  update(options?: { teleport?: boolean }): void;
  remove(): void;
}

function unitPose(node: Object3D) {
  const m = node.matrixWorld.elements, pose = new Float64Array(7);
  packMatrices(m, 1, pose, node.name);
  if (Math.abs(Math.hypot(m[0], m[1], m[2]) - 1) > 1e-5) throw new Error('Apply scale before character cooking: ' + node.name);
  return pose;
}

function geometryHash(mesh: Mesh) {
  const { positions, indices } = sourceArrays(mesh.geometry);
  return sceneAssetHash({ type: 'mesh', positions, indices: indices ?? undefined });
}

function rig(root: Object3D, skin: string) {
  root.updateWorldMatrix(true, true);
  unitPose(root);
  const names = new Map<string, Mesh | null>();
  const nodes = new Set<Object3D>();
  root.traverse(node => {
    nodes.add(node);
    if (node instanceof Mesh && node.name) names.set(node.name, names.has(node.name) ? null : node);
  });
  function find(name: string) {
    const node = names.get(name);
    if (!node) throw new Error('Expected a unique mesh: ' + name);
    return node;
  }
  const mesh = find(skin);
  if (!(mesh instanceof SkinnedMesh) || mesh.bindMode !== 'attached') throw new Error('Expected an attached SkinnedMesh');
  const { bones, boneInverses } = mesh.skeleton;
  const boneNames = bones.map(b => b.name);
  if (!bones.length || boneNames.includes('') || new Set(boneNames).size !== bones.length) throw new Error('Expected unique named bones');
  const bone = (name: string) => {
    const i = boneNames.indexOf(name);
    if (i < 0) throw new Error('Unknown bone: ' + name);
    return bones[i];
  };
  for (const b of bones) {
    if (!nodes.has(b)) throw new Error('Bone is outside character root: ' + b.name);
    unitPose(b);
  }
  const influences = ['skinIndex', 'skinWeight'].map(key => {
    const a = mesh.geometry.getAttribute(key);
    if (a?.itemSize !== 4 || a.count !== mesh.geometry.attributes.position.count) throw new Error('Expected four skin influences');
    const values = new Float64Array(a.count * 4);
    for (let i = 0; i < values.length; i++) values[i] = a.getComponent(i >> 2, i % 4);
    return sha256(new Uint8Array(values.buffer));
  });
  const hash = sha256(new TextEncoder().encode(JSON.stringify([geometryHash(mesh), influences, boneNames,
    mesh.bindMatrix.elements, boneInverses.map(m => m.elements)])));
  const used = new Set<string>();
  function region(name: string) {
    const node = find(name);
    if (used.has(name) || node instanceof SkinnedMesh || 'isInstancedMesh' in node || node.geometry.morphAttributes.position?.length)
      throw new Error('Expected one plain mesh per region: ' + name);
    used.add(name);
    unitPose(node);
    return node;
  }
  return { mesh, bone, region, hash };
}

// Resolve render indices once, including UV seam duplicates. A welded particle has exactly one owner.
function pins(input: Pin[], map: ArrayLike<number>, bone: (name: string) => Object3D) {
  if (!Array.isArray(input) || !input.length) throw new Error('Specify at least one bone attachment');
  const used = new Set<number>();
  return input.map(pin => {
    bone(pin.bone);
    if (!Array.isArray(pin.vertices) || !pin.vertices.length) throw new Error('Empty pin group');
    const vertices = [...new Set(pin.vertices.map(i => {
      if (!Number.isInteger(i) || i < 0 || i >= map.length || map[i] < 0) throw new Error('Invalid attachment vertex');
      return map[i];
    }))];
    for (const i of vertices) {
      if (used.has(i)) throw new Error('Conflicting attachments at welded vertex');
      used.add(i);
    }
    const w = pin.weight;
    if (w !== undefined && !(typeof w === 'number' && Math.fround(w * 20000) > 0 && w <= 1))
      throw new Error('Attachment weight must be in (0, 1]');
    return w === undefined ? { bone: pin.bone, vertices } : { bone: pin.bone, vertices, weight: w };
  });
}

/** Author in the character's starting pose. Region names select separate meshes under root. */
export function cookCharacter(root: Object3D, recipe: CharacterRecipe): CharacterAsset {
  if (!Array.isArray(recipe.regions)) throw new Error('Expected character regions');
  const r = rig(root, recipe.skin);
  const { proxies, skipped } = fitBoneProxies(r.mesh, recipe.inset);
  const regions = recipe.regions.map((spec): Region => {
    const mesh = r.region(spec.mesh);
    const base = { mesh: spec.mesh, hash: geometryHash(mesh) };
    if (spec.kind === 'rigid' && (spec.preset === 'leather' || spec.preset === 'metal')) {
      r.bone(spec.bone);
      const sidecar = preparePhysicsMesh(mesh, { level: 'box', ...characterMaterial(spec) }).toJSON();
      return { ...base, kind: spec.kind, bone: spec.bone, sidecar };
    }
    if (spec.kind === 'cloth' && (spec.preset === 'silk' || spec.preset === 'canvas')) {
      const { positions, indices } = sourceArrays(mesh.geometry);
      const topology = buildClothTopology(positions, indices, { weld: 0 });
      return { ...base, kind: spec.kind, material: characterMaterial(spec) as typeof materials.silk, pins: pins(spec.pins, topology.renderToParticle, r.bone) };
    }
    if (spec.kind === 'soft' && (spec.preset === 'foam' || spec.preset === 'rubber')) {
      const material = characterMaterial(spec) as typeof materials.foam;
      const { volumeData: cage, remap: map } = cookCage(mesh.geometry, material.density);
      return { ...base, kind: spec.kind, material, pins: pins(spec.pins, map, r.bone),
        positions: Array.from(cage.positions), tets: Array.from(cage.tets), masses: Array.from(cage.masses) };
    }
    throw new Error('Unknown character region or incompatible material preset');
  });
  const weighted = regions.some(r => r.kind !== 'rigid' && r.pins.some(p => p.weight !== undefined && p.weight !== 1));
  return { format: 'three-avbd-character', version: weighted ? 2 : 1, skin: recipe.skin, hash: r.hash, proxies, skipped, regions };
}

export async function cookCharacterGLB(bytes: ArrayBuffer, recipe: CharacterRecipe) {
  const asset = await readGeometryGLB(bytes, true);
  try { return cookCharacter(asset.root, recipe); } finally { asset.dispose(); }
}

/** Instantiate a trusted build artifact on a separately loaded rig. No render objects are replaced. */
export function addCharacterPhysics(world: World, root: Object3D, asset: CharacterAsset): CharacterPhysics {
  if (asset.format !== 'three-avbd-character' || (asset.version !== 1 && asset.version !== 2)) throw new Error('Unsupported character asset');
  const r = rig(root, asset.skin);
  if (r.hash !== asset.hash) throw new Error('Character skin or bind data changed');
  const entries = asset.regions.map(spec => {
    const node = r.region(spec.mesh);
    if (geometryHash(node) !== spec.hash) throw new Error('Character geometry changed: ' + spec.mesh);
    if (spec.kind === 'rigid') r.bone(spec.bone);
    else for (const pin of spec.pins) {
      r.bone(pin.bone);
      const w = pin.weight;
      if (w !== undefined && !(typeof w === 'number' && Math.fround(w * 20000) > 0 && w <= 1 && (w === 1 || asset.version === 2)))
        throw new Error('Invalid attachment weight or character version');
    }
    return { spec, node };
  });
  const acquired = world.bindSkeleton({ skeleton: r.mesh.skeleton, proxies: asset.proxies });
  if (!acquired) throw new Error('Character target or proxy capacity exceeded');
  const binding = acquired;
  const rigid = new Map<string, PhysicsMesh>(), cloth = new Map<string, Cloth>(), soft = new Map<string, TetElements>();
  function attach(set: Cloth['set'], pin: Pin) {
    if (pin.weight === undefined || pin.weight === 1) binding.pin(set, pin.vertices, { bone: pin.bone });
    else binding.attach(set, pin.vertices, { bone: pin.bone }, { stiffness: pin.weight * 20000 });
  }
  const releases: (() => void)[] = [() => binding.remove()];
  function remove() {
    while (releases.length) {
      releases[releases.length - 1]();
      releases.pop();
    }
  }
  try {
    for (const { spec, node } of entries) {
      if (spec.kind === 'rigid') {
        const item = readPhysicsMesh(node, spec.sidecar).add(world, node, { fixed: true });
        if (!item) throw new Error('Rigid body capacity exceeded');
        releases.push(item.remove);
        const pose = unitPose(r.bone(spec.bone));
        const inverse = new Quaternion().fromArray(pose, 3).invert();
        binding.bone(spec.bone)!.drive(item.body, {
          position: new Vector3().fromArray(item.body.position).sub(new Vector3().fromArray(pose)).applyQuaternion(inverse).toArray(),
          rotation: inverse.multiply(new Quaternion().fromArray(item.body.rotation)).toArray(),
        });
        rigid.set(spec.mesh, item);
        continue;
      }
      if (spec.kind === 'cloth') {
        const fabric = world.addCloth(node.geometry, { matrix: node.matrixWorld, weld: 0, density: spec.material.density,
          bending: spec.material.bending, stretch: spec.material.stretch });
        if (!fabric) throw new Error('Cloth capacity exceeded');
        releases.push(() => fabric.remove());
        cloth.set(spec.mesh, fabric);
        for (const pin of spec.pins) attach(fabric.set, pin);
      } else if (spec.kind === 'soft') {
        const positions = Float64Array.from(spec.positions);
        const v = new Vector3();
        for (let i = 0; i < positions.length; i += 3) v.fromArray(positions, i).applyMatrix4(node.matrixWorld).toArray(positions, i);
        const set = world.addParticles({ positions, masses: spec.masses, radius: .015 });
        if (!set) throw new Error('Soft cage capacity exceeded');
        releases.push(() => set.remove());
        const { youngs, poisson, damping } = spec.material;
        soft.set(spec.mesh, world.addTets(set, spec.tets, { youngs, poisson, damping, collide: true }));
        for (const pin of spec.pins) attach(set, pin);
      } else throw new Error('Unknown character region');
    }
    return { binding, rigid, cloth, soft, update: options => binding.update(options), remove };
  } catch (error) {
    remove();
    throw error;
  }
}
