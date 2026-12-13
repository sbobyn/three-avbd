// Three.js owns the render tree. World owns the body. Only this adapter knows both frames.
import { Quaternion, Vector3, type Mesh } from 'three';
import { packMatrices } from '../lib/target-poses.ts';
import { checkBodyMaterial } from '../lib/world-validation.ts';
import type { Body } from '../lib/world.ts';
import { addCollider, cookCollider, type ColliderBodyOptions, type ColliderWorld, type CookedCollider, type CookOptions } from './collider.ts';
import { sourceArrays } from './mesh.ts';
import { colliderSidecar, readColliderSidecar, type ColliderSidecar } from './sidecar.ts';

export type PhysicsMeshOptions = Omit<ColliderBodyOptions, 'position' | 'rotation'>;
export type PhysicsMeshRecipe = CookOptions & Pick<PhysicsMeshOptions, 'density' | 'friction'>;

export interface PhysicsMesh {
  readonly body: Body;
  /** Apply the last observed pose to the original mesh. No implicit step or readback. */
  sync(): void;
  /** Release just the body. The caller still owns the Three.js object and resources. */
  remove(): void;
}

export interface PreparedPhysicsMesh {
  readonly collider: CookedCollider;
  /** Share the original geometry between clones. Returns null at World capacity. */
  add(world: ColliderWorld, mesh: Mesh, options?: PhysicsMeshOptions): PhysicsMesh | null;
  toJSON(): ColliderSidecar;
}

function placement(mesh: Mesh) {
  const parentPose = new Float64Array(7);
  const parentRotation = new Quaternion(), parentPosition = new Vector3();
  const scale = new Vector3();
  function update() {
    if (!mesh.isMesh || 'isSkinnedMesh' in mesh || 'isInstancedMesh' in mesh || 'isBatchedMesh' in mesh ||
        mesh.geometry.morphAttributes.position?.length || !mesh.matrixAutoUpdate || !mesh.matrixWorldAutoUpdate)
      throw new TypeError('Expected a rigid Mesh with automatic transforms');
    let s = 1;
    if (mesh.parent) {
      mesh.parent.updateWorldMatrix(true, false);
      const m = mesh.parent.matrixWorld.elements;
      packMatrices(m, 1, parentPose, 'physics mesh parent');
      parentPosition.fromArray(parentPose);
      parentRotation.fromArray(parentPose, 3);
      s = Math.hypot(m[0], m[1], m[2]);
    } else {
      parentPosition.set(0, 0, 0);
      parentRotation.identity();
    }
    // Quantize scale independently of placement to keep hashes stable under parent rotation.
    scale.copy(mesh.scale).multiplyScalar(s);
    scale.set(Math.fround(scale.x), Math.fround(scale.y), Math.fround(scale.z));
    if (Math.min(scale.x, scale.y, scale.z) <= 0 || !Number.isFinite(scale.lengthSq()))
      throw new RangeError('Physics meshes require positive finite scale');
    return s;
  }
  const s = update();
  const position = mesh.position.clone().multiplyScalar(s).applyQuaternion(parentRotation).add(parentPosition);
  const rotation = parentRotation.clone().multiply(mesh.quaternion);
  if (Math.abs(rotation.lengthSq() - 1) > 1e-5 || !Number.isFinite(rotation.lengthSq()))
    throw new RangeError('Expected a unit mesh rotation');
  return { scale, position, rotation: rotation.normalize(), parentPosition, parentRotation, update };
}

function scaledSource(mesh: Mesh, scale: Vector3) {
  const source = sourceArrays(mesh.geometry);
  const p = source.positions;
  for (let i = 0; i < p.length; i += 3) {
    p[i] *= scale.x;
    p[i + 1] *= scale.y;
    p[i + 2] *= scale.z;
  }
  return source;
}

function version(p: Mesh['geometry']['attributes'][string]) {
  return 'data' in p ? p.data.version : p.version;
}

function prepare(mesh: Mesh, scale: Vector3, collider: CookedCollider, name: string, density = 1, friction = .5): PreparedPhysicsMesh {
  checkBodyMaterial({ density, friction }, 'physics mesh');
  if (!(Math.fround(density) > 0)) throw new RangeError('Use positive density and fixed for static bodies');
  const geometry = mesh.geometry, p = geometry.attributes.position, index = geometry.index;
  const pv = version(p), iv = index?.version;
  const offset = new Vector3().fromArray(collider.frame.position);
  const inverse = new Quaternion().fromArray(collider.frame.rotation).normalize().invert();

  return {
    collider,
    toJSON: () => colliderSidecar(collider, { name, density, friction }),
    add(world, target, options = {}) {
      const pose = placement(target);
      function check() {
        if (target.geometry !== geometry || geometry.attributes.position !== p || geometry.index !== index ||
            version(p) !== pv || index?.version !== iv || !pose.scale.equals(scale))
          throw new Error('Physics mesh geometry or scale changed. Prepare it again');
      }
      check();
      const body = addCollider(world, collider, {
        ...options, density: options.density ?? density, friction: options.friction ?? friction,
        position: pose.position.toArray(), rotation: pose.rotation.toArray(),
      });
      if (!body) return null;
      const temp = new Vector3();
      return {
        body,
        sync() {
          if (!body.alive) throw new Error('Physics mesh was removed');
          const s = pose.update();
          check();
          // B = parent * localRigid * colliderFrame, with scale already baked into the offset.
          const q = pose.rotation.fromArray(body.rotation).normalize().multiply(inverse);
          pose.position.fromArray(body.position).sub(temp.copy(offset).applyQuaternion(q));
          const inv = pose.parentRotation.invert();
          target.position.copy(pose.position).sub(pose.parentPosition).applyQuaternion(inv).divideScalar(s);
          target.quaternion.copy(inv).multiply(q);
          target.updateMatrix();
        },
        remove() { body.remove(); },
      };
    },
  };
}

/** Fit once in metres, retaining the original pivot and material for every spawn. */
export function preparePhysicsMesh(mesh: Mesh, recipe: PhysicsMeshRecipe): PreparedPhysicsMesh {
  const { scale } = placement(mesh);
  const { density, friction, ...options } = recipe;
  return prepare(mesh, scale, cookCollider(scaledSource(mesh, scale), options), mesh.name || 'mesh', density, friction);
}

/** Validate one offline collider against the render geometry and effective scale once. */
export function readPhysicsMesh(mesh: Mesh, input: unknown): PreparedPhysicsMesh {
  const { scale } = placement(mesh);
  const { sidecar, colliders } = readColliderSidecar(input, { source: scaledSource(mesh, scale) });
  const names = Object.keys(colliders);
  if (names.length !== 1) throw new Error('Expected one physics mesh collider');
  const name = names[0], part = sidecar.colliders[name].parts[0];
  return prepare(mesh, scale, colliders[name], name, part.density, part.friction);
}

/** Convenience for one-off props. Prepare once instead for repeated spawns. */
export function addPhysicsMesh(world: ColliderWorld, mesh: Mesh, options: PhysicsMeshOptions & CookOptions): PhysicsMesh | null {
  const { level, fit, mass, maxVertices, samples, seed, weldTolerance, ...body } = options;
  return preparePhysicsMesh(mesh, { level, fit, mass, maxVertices, samples, seed, weldTolerance }).add(world, mesh, body);
}
