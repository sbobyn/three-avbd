// Skeleton binding (D2-6, docs/SKELETON_COUPLING_DESIGN.md §7.2): a Three.js Skeleton (or any
// skeleton given as world matrices) bound to a World through the public API only. Each bound bone
// is one member of a target group (D2-1), posed once a frame from the bones' world matrices with
// no allocation; collision proxies are fixed capsules, spheres and boxes driven by their bone's
// target (Target.drive, D2-4 capsules); and particles are pinned or attached to one bone or to a
// skin (D2-2 pins, D2-3 skinned links), with a SkinnedMesh's skinIndex/skinWeight remapped from
// skeleton bones to the bound targets. No solver, shader or buffer layout is touched.

import * as THREE from 'three/webgpu';
import type { Attachment, ParticleSet, Target, TargetGroup } from './particles.ts';
import { packMatrices } from './target-poses.ts';
import type { Body, Quat, Vec3, World } from './world.ts';

/** A bone of the skeleton: its index in `skeleton.bones`, or its name (a bound Skeleton only; a name held by two bones is refused). */
export type BoneRef = number | string;

/** A capsule proxy: the segment `from`–`to` in the bone's frame (world units: a bone's scale is dropped), and its radius (m). */
export interface CapsuleProxy {
  from: Vec3;
  to: Vec3;
  radius: number;
}
/** A sphere proxy: its centre in the bone's frame (default the bone's origin), and its radius (m). */
export interface SphereProxy {
  center?: Vec3;
  radius: number;
}
/** A box proxy: full widths (m), and its pose in the bone's frame (default the bone's own). */
export interface BoxProxy {
  size: Vec3;
  position?: Vec3;
  rotation?: Quat;
}
/** A collision proxy on a bound bone: a fixed body of one shape that the bone's target drives. */
export type ProxySpec = { bone: BoneRef; friction?: number } & ({ capsule: CapsuleProxy } | { sphere: SphereProxy } | { box: BoxProxy });

export interface SkeletonBindingOptions {
  /** A Three.js Skeleton (bones read from `bone.matrixWorld`), or the number of bones of a skeleton posed by `setMatrices` / `setPoses`. */
  skeleton: THREE.Skeleton | number;
  /** The bones to bind (indices or names), in the order their targets take; default every bone. Only bound bones get a target record. */
  bones?: readonly BoneRef[];
  /** The starting pose: 16 numbers per skeleton bone (column-major world matrices). Required with a bone count; default the Skeleton's `matrixWorld`s. */
  pose?: ArrayLike<number>;
  /** Collision proxies, each on a bound bone. */
  proxies?: readonly ProxySpec[];
  /** The proxies' collision groups (BodyOptions.group, collidesWith; default in group 1, colliding with every group) and friction (default the World's body default). */
  group?: number;
  collidesWith?: number;
  friction?: number;
}

/**
 * What `SkeletonBinding.attach` and `pin` hold particles to:
 * - `{ bone }`: one bone (its target; `local` as `World.attach` takes it for a target).
 * - `{ bones, weights }`: four skeleton bone indices and four weights per particle, in the order of
 *   the particles given (Three.js `skinIndex.array` and `skinWeight.array` for those vertices);
 *   remapped to the bound targets. `local` as `World.attach` takes it with a skin (4 slots).
 * - `{ mesh, vertices? }`: a SkinnedMesh bound to this skeleton; each particle takes its vertex's
 *   `skinIndex` and `skinWeight` (vertex `vertices[k]` for particle `indices[k]`, default the
 *   particle's own index: a set made from the geometry's vertices in order), and its point in each
 *   bone's frame from the geometry's bind position, so it lands on the position Three.js skins the
 *   vertex to (`SkinnedMesh.applyBoneTransform`, then `matrixWorld`). Morph targets are not read.
 */
export type SkeletonSkin =
  | { bone: BoneRef }
  | { bones: ArrayLike<number>; weights: ArrayLike<number> }
  | { mesh: THREE.SkinnedMesh; vertices?: ArrayLike<number> };

export interface SkeletonAttachOptions {
  /** N/m (a soft follow, ramped), 'hard' (default) or 'pin', as World.attach. */
  stiffness?: number | 'hard' | 'pin';
  /** As World.attach (not with `mesh`, whose points come from the geometry). */
  local?: Vec3 | readonly Vec3[] | ArrayLike<number>;
  /** An influence of weight above 0 on a bone that is not bound: 'throw' (default, naming the particle and bone) or 'drop' (left out, the others renormalised; a particle left with none throws). */
  unbound?: 'throw' | 'drop';
}

const STILL = Object.freeze({ teleport: false });
const JUMP = Object.freeze({ teleport: true });

const finite3 = (v: unknown, what: string): Vec3 => {
  if (!Array.isArray(v) || v.length !== 3 || !v.every((x) => typeof x === 'number' && Number.isFinite(x))) throw new TypeError(`${what} is [x, y, z], finite`);
  return [v[0], v[1], v[2]];
};
const qmul = (a: Quat, b: Quat): Quat => [
  a[3] * b[0] + a[0] * b[3] + a[1] * b[2] - a[2] * b[1],
  a[3] * b[1] - a[0] * b[2] + a[1] * b[3] + a[2] * b[0],
  a[3] * b[2] + a[0] * b[1] - a[1] * b[0] + a[2] * b[3],
  a[3] * b[3] - a[0] * b[0] - a[1] * b[1] - a[2] * b[2],
];
const rotate = (q: Quat, v: Vec3): Vec3 => {
  // v + 2w(u × v) + 2u × (u × v)
  const tx = 2 * (q[1] * v[2] - q[2] * v[1]);
  const ty = 2 * (q[2] * v[0] - q[0] * v[2]);
  const tz = 2 * (q[0] * v[1] - q[1] * v[0]);
  return [v[0] + q[3] * tx + q[1] * tz - q[2] * ty, v[1] + q[3] * ty + q[2] * tx - q[0] * tz, v[2] + q[3] * tz + q[0] * ty - q[1] * tx];
};
/** The shortest rotation taking +y to the unit vector u. */
const fromY = (u: Vec3): Quat => {
  const w = 1 + u[1];
  if (w < 1e-12) return [1, 0, 0, 0];
  const n = Math.hypot(u[2], u[0], w);
  return [u[2] / n, 0, -u[0] / n, w / n];
};

/**
 * A skeleton bound to a World (World.bindSkeleton). Per frame, after the animation and
 * `root.updateMatrixWorld(true)`: `update()` (a bound Skeleton) or `setMatrices` / `setPoses`
 * (16 or 7 numbers per skeleton bone; only the bound bones' are read), then `world.update`.
 * `{ teleport: true }` on any of them jumps every bound bone (an animation cut or a respawn):
 * proxies and pins are set on the new pose at rest. `remove()` takes out its targets, proxies and
 * attachments.
 */
export class SkeletonBinding {
  readonly world: World;
  /** The Three.js Skeleton it reads in `update()`, or null when bound by a bone count. */
  readonly skeleton: THREE.Skeleton | null;
  /** The skeleton's bone count (setMatrices takes 16 numbers per bone, setPoses 7). */
  readonly boneCount: number;
  /** The bound bones' skeleton indices, in target order: bone `bound[k]` is `targets.target(k)`. */
  readonly bound: readonly number[];
  /** The bound bones' targets, one run of records. */
  readonly targets: TargetGroup;
  /** The proxies' bodies, in the order given. */
  readonly proxies: readonly Body[];
  /** Skeleton bone index to target index (-1: not bound). */
  private readonly map: Int32Array;
  private readonly indices: Int32Array;
  /** The bound bones' matrices (16 each) or poses (7 each), gathered without allocation. */
  private readonly matrices: Float64Array;
  private readonly poses: Float64Array;
  private readonly made = new Set<Attachment>();
  private live = true;

  private constructor(world: World, skeleton: THREE.Skeleton | null, boneCount: number, bound: number[], targets: TargetGroup, proxies: Body[]) {
    this.world = world;
    this.skeleton = skeleton;
    this.boneCount = boneCount;
    this.bound = Object.freeze(bound);
    this.targets = targets;
    this.proxies = Object.freeze(proxies);
    this.map = new Int32Array(boneCount).fill(-1);
    bound.forEach((b, k) => (this.map[b] = k));
    this.indices = Int32Array.from(bound);
    this.matrices = new Float64Array(16 * bound.length);
    this.poses = new Float64Array(7 * bound.length);
  }

  /** @internal World.bindSkeleton: everything checked first; anything made is taken back if a record or slot runs out (null) or a proxy is refused (throws). */
  static create(world: World, options: SkeletonBindingOptions): SkeletonBinding | null {
    const what = 'bindSkeleton';
    world.assertLive(what);
    if (options === null || typeof options !== 'object') throw new TypeError(`${what}: options are { skeleton, bones?, pose?, proxies?, group?, collidesWith?, friction? }`);
    const source = options.skeleton;
    const skeleton = typeof source === 'number' ? null : source;
    if (skeleton !== null && !(typeof skeleton === 'object' && skeleton && Array.isArray(skeleton.bones))) throw new TypeError(`${what}: skeleton is a Three.js Skeleton or a bone count`);
    const boneCount = skeleton ? skeleton.bones.length : (source as number);
    if (!(Number.isSafeInteger(boneCount) && boneCount > 0)) throw new RangeError(`${what}: a skeleton has at least one bone`);
    const resolve = (ref: BoneRef, of: string) => boneIndex(skeleton, boneCount, ref, `${what}: ${of}`);
    let bound: number[];
    if (options.bones === undefined) bound = Array.from({ length: boneCount }, (_, i) => i);
    else {
      if (!Array.isArray(options.bones) || options.bones.length < 1) throw new TypeError(`${what}: bones is a list of at least one bone (index or name)`);
      bound = options.bones.map((b) => resolve(b, 'bones'));
      if (new Set(bound).size !== bound.length) throw new RangeError(`${what}: a bone is listed twice`);
    }
    // The starting matrices, gathered for the bound bones and checked as setMatrices checks them
    const n = bound.length;
    const gathered = new Float64Array(16 * n);
    if (options.pose !== undefined) {
      const pose = options.pose;
      if (pose === null || typeof pose !== 'object' || pose.length !== 16 * boneCount) throw new TypeError(`${what}: pose is 16 numbers per skeleton bone (${16 * boneCount})`);
      for (let k = 0; k < n; k++) for (let j = 0; j < 16; j++) gathered[16 * k + j] = pose[16 * bound[k] + j];
    } else if (skeleton) {
      for (let k = 0; k < n; k++) gathered.set(skeleton.bones[bound[k]].matrixWorld.elements, 16 * k);
    } else throw new TypeError(`${what}: a skeleton given by its bone count needs its starting pose (16 numbers per bone)`);
    const initial = new Float64Array(7 * n);
    packMatrices(gathered, n, initial, what);
    // Proxies: each on a bound bone, its body's pose in the bone's frame and its shape
    const proxies = (options.proxies ?? []).map((spec, i) => {
      if (spec === null || typeof spec !== 'object') throw new TypeError(`${what}: proxy ${i} is { bone, capsule | sphere | box }`);
      const bone = resolve(spec.bone, `proxy ${i}'s bone`);
      const target = bound.indexOf(bone);
      if (target < 0) throw new RangeError(`${what}: proxy ${i} is on bone ${bone}, which is not bound`);
      const shapes = ['capsule', 'sphere', 'box'].filter((s) => s in spec);
      if (shapes.length !== 1) throw new TypeError(`${what}: proxy ${i} has one shape: capsule, sphere or box`);
      let position: Vec3;
      let rotation: Quat = [0, 0, 0, 1];
      let add: (world: World, base: Record<string, unknown>) => Body | null;
      if ('capsule' in spec) {
        const c = spec.capsule;
        const from = finite3(c?.from, `${what}: proxy ${i}'s capsule from`);
        const to = finite3(c?.to, `${what}: proxy ${i}'s capsule to`);
        const d: Vec3 = [to[0] - from[0], to[1] - from[1], to[2] - from[2]];
        const length = Math.hypot(...d);
        position = [(from[0] + to[0]) / 2, (from[1] + to[1]) / 2, (from[2] + to[2]) / 2];
        if (length > 0) rotation = fromY([d[0] / length, d[1] / length, d[2] / length]);
        add = (w, base) => w.addCapsule({ ...base, radius: c.radius, halfLength: length / 2 });
      } else if ('sphere' in spec) {
        const s = spec.sphere;
        position = s?.center === undefined ? [0, 0, 0] : finite3(s.center, `${what}: proxy ${i}'s sphere center`);
        add = (w, base) => w.addSphere({ ...base, radius: s.radius });
      } else {
        const b = spec.box;
        position = b?.position === undefined ? [0, 0, 0] : finite3(b.position, `${what}: proxy ${i}'s box position`);
        if (b?.rotation !== undefined) {
          const r = b.rotation;
          if (!Array.isArray(r) || r.length !== 4 || !r.every((x) => typeof x === 'number' && Number.isFinite(x)) || !(Math.hypot(...r) > 0)) throw new TypeError(`${what}: proxy ${i}'s box rotation is [x, y, z, w], finite, not zero`);
          const l = Math.hypot(...r);
          rotation = [r[0] / l, r[1] / l, r[2] / l, r[3] / l];
        }
        add = (w, base) => w.addBox({ ...base, size: b.size });
      }
      return { target, offset: { position, rotation }, add, friction: spec.friction };
    });
    // Made in order; taken back whole when a record or slot runs out or a body is refused
    const targets = world.addTargets(n, initial);
    if (!targets) return null;
    const bodies: Body[] = [];
    try {
      for (const p of proxies) {
        const o = 7 * p.target;
        const q: Quat = [initial[o + 3], initial[o + 4], initial[o + 5], initial[o + 6]];
        const r = rotate(q, p.offset.position);
        const base: Record<string, unknown> = { fixed: true, position: [initial[o] + r[0], initial[o + 1] + r[1], initial[o + 2] + r[2]], rotation: qmul(q, p.offset.rotation) };
        const friction = p.friction ?? options.friction;
        if (friction !== undefined) base.friction = friction;
        if (options.group !== undefined) base.group = options.group;
        if (options.collidesWith !== undefined) base.collidesWith = options.collidesWith;
        const body = p.add(world, base);
        if (!body) {
          for (const b of bodies) b.remove();
          targets.remove();
          return null;
        }
        bodies.push(body);
        targets.target(p.target).drive(body, p.offset);
      }
    } catch (error) {
      for (const b of bodies) if (b.alive) b.remove();
      targets.remove();
      throw error;
    }
    return new SkeletonBinding(world, skeleton, boneCount, bound, targets, bodies);
  }

  /** Fill `out` with every bone's `matrixWorld` (16 numbers each, in bone order), with no allocation; returns `out`. */
  static matricesOf<T extends { length: number; [i: number]: number }>(skeleton: THREE.Skeleton, out: T): T {
    const bones = skeleton.bones;
    if (out.length < 16 * bones.length) throw new RangeError(`SkeletonBinding.matricesOf: out holds ${out.length} numbers; ${bones.length} bones take ${16 * bones.length}`);
    for (let i = 0; i < bones.length; i++) {
      const e = bones[i].matrixWorld.elements;
      for (let j = 0; j < 16; j++) out[16 * i + j] = e[j];
    }
    return out;
  }

  get alive(): boolean {
    return this.live && this.targets.alive;
  }

  /** Bone `ref`'s target, or null when that bone is not bound. */
  bone(ref: BoneRef): Target | null {
    const b = boneIndex(this.skeleton, this.boneCount, ref, 'SkeletonBinding.bone');
    const k = this.map[b];
    return k < 0 ? null : this.targets.target(k);
  }

  /** The attachments made through this binding that still hold. */
  get attachments(): Attachment[] {
    return [...this.made].filter((a) => a.holding);
  }

  private assertAlive(what: string): void {
    if (!this.alive) throw new Error(`${what}: the skeleton binding was removed`);
  }

  /**
   * This frame's pose from the bound Skeleton's `bone.matrixWorld` (bound bones only; call it after
   * the animation and `updateMatrixWorld`). Allocates nothing. `teleport`: jump (an animation cut,
   * a respawn), as TargetGroup.setMatrices.
   */
  update(options?: { teleport?: boolean }): void {
    if (!this.alive) this.assertAlive('SkeletonBinding.update');
    const skeleton = this.skeleton;
    if (!skeleton) throw new Error('SkeletonBinding.update: this binding was made from a bone count; pose it with setMatrices or setPoses');
    const bones = skeleton.bones;
    const out = this.matrices;
    const idx = this.indices;
    for (let k = 0; k < idx.length; k++) {
      const e = bones[idx[k]].matrixWorld.elements;
      const o = 16 * k;
      for (let j = 0; j < 16; j++) out[o + j] = e[j];
    }
    this.targets.setMatrices(out, options?.teleport === true ? JUMP : STILL);
  }

  /** This frame's pose: 16 numbers per skeleton bone (column-major world matrices, all `boneCount` of them; only the bound bones' are read). As TargetGroup.setMatrices (a uniform scale is dropped). */
  setMatrices(matrices: ArrayLike<number>, options?: { teleport?: boolean }): void {
    if (!this.alive) this.assertAlive('SkeletonBinding.setMatrices');
    if (matrices === null || typeof matrices !== 'object' || matrices.length !== 16 * this.boneCount) throw new TypeError(`SkeletonBinding.setMatrices: 16 numbers per skeleton bone (${16 * this.boneCount})`);
    const out = this.matrices;
    const idx = this.indices;
    for (let k = 0; k < idx.length; k++) {
      const m = 16 * idx[k];
      const o = 16 * k;
      for (let j = 0; j < 16; j++) out[o + j] = matrices[m + j];
    }
    this.targets.setMatrices(out, options?.teleport === true ? JUMP : STILL);
  }

  /** This frame's pose: 7 numbers per skeleton bone (position xyz, rotation xyzw; only the bound bones' are read). As TargetGroup.setPoses. */
  setPoses(poses: ArrayLike<number>, options?: { teleport?: boolean }): void {
    if (!this.alive) this.assertAlive('SkeletonBinding.setPoses');
    if (poses === null || typeof poses !== 'object' || poses.length !== 7 * this.boneCount) throw new TypeError(`SkeletonBinding.setPoses: 7 numbers per skeleton bone (${7 * this.boneCount})`);
    const out = this.poses;
    const idx = this.indices;
    for (let k = 0; k < idx.length; k++) {
      const m = 7 * idx[k];
      const o = 7 * k;
      for (let j = 0; j < 7; j++) out[o + j] = poses[m + j];
    }
    this.targets.setPoses(out, options?.teleport === true ? JUMP : STILL);
  }

  /** `attach` with stiffness 'pin': each particle has mass 0 and lands exactly on its bone's (or skin's) point at the end of every step. */
  pin(set: ParticleSet, indices: number | ArrayLike<number>, skin: SkeletonSkin, options: Omit<SkeletonAttachOptions, 'stiffness'> = {}): Attachment {
    return this.attach(set, indices, skin, { ...options, stiffness: 'pin' });
  }

  /**
   * Hold particles of `set` to one bone or to a skin over bound bones (SkeletonSkin), hard
   * (default), ramped to a stiffness (a soft follow) or pinned: World.attach with the skeleton's
   * bone indices remapped to this binding's targets. Checked whole before anything changes.
   * Removed with the binding.
   */
  attach(set: ParticleSet, indices: number | ArrayLike<number>, skin: SkeletonSkin, options: SkeletonAttachOptions = {}): Attachment {
    const what = 'SkeletonBinding.attach';
    this.assertAlive(what);
    if (skin === null || typeof skin !== 'object') throw new TypeError(`${what}: skin is { bone }, { bones, weights } or { mesh, vertices? }`);
    const unbound = options.unbound ?? 'throw';
    if (unbound !== 'throw' && unbound !== 'drop') throw new TypeError(`${what}: unbound is 'throw' or 'drop'`);
    const stiffness = options.stiffness;
    let attachment: Attachment;
    if ('bone' in skin) {
      const b = boneIndex(this.skeleton, this.boneCount, skin.bone, `${what}: bone`);
      const target = this.map[b];
      if (target < 0) throw new RangeError(`${what}: bone ${this.boneName(b)} is not bound`);
      attachment = this.world.attach(set, indices, this.targets.target(target), { local: options.local, stiffness });
    } else {
      const list = typeof indices === 'number' ? [indices] : indices;
      if (list == null || typeof list.length !== 'number' || list.length < 1) throw new TypeError(`${what}: indices is a particle or a list of at least one`);
      const count = list.length;
      let sourceBones: ArrayLike<number>;
      let sourceWeights: ArrayLike<number>;
      let local: ArrayLike<number> | Vec3 | readonly Vec3[] | undefined = options.local;
      let mesh: THREE.SkinnedMesh | null = null;
      let vertices: ArrayLike<number> | null = null;
      if ('mesh' in skin) {
        if (options.local !== undefined) throw new TypeError(`${what}: with a mesh, each particle's points come from the geometry (no local)`);
        ({ mesh, vertices } = this.checkMesh(skin.mesh, skin.vertices, list, what));
        const skinIndex = mesh.geometry.getAttribute('skinIndex');
        const skinWeight = mesh.geometry.getAttribute('skinWeight');
        const b = new Float64Array(4 * count);
        const w = new Float64Array(4 * count);
        for (let k = 0; k < count; k++) for (let s = 0; s < 4; s++) {
          b[4 * k + s] = skinIndex.getComponent(vertices[k], s);
          w[4 * k + s] = skinWeight.getComponent(vertices[k], s);
        }
        sourceBones = b;
        sourceWeights = w;
      } else if ('bones' in skin && 'weights' in skin) {
        sourceBones = skin.bones;
        sourceWeights = skin.weights;
        if (sourceBones == null || typeof sourceBones.length !== 'number' || sourceBones.length !== 4 * count) throw new TypeError(`${what}: bones are 4 skeleton bone indices per particle (${4 * count})`);
        if (sourceWeights == null || typeof sourceWeights.length !== 'number' || sourceWeights.length !== 4 * count) throw new TypeError(`${what}: weights are 4 per particle (${4 * count})`);
      } else throw new TypeError(`${what}: skin is { bone }, { bones, weights } or { mesh, vertices? }`);
      // Skeleton bones to bound targets; influences on unbound bones refused or dropped
      const bones = new Array<number>(4 * count).fill(0);
      const weights = new Array<number>(4 * count).fill(0);
      for (let k = 0; k < count; k++) {
        let kept = false;
        for (let s = 0; s < 4; s++) {
          const weight = sourceWeights[4 * k + s];
          if (weight === 0) continue;
          const b = sourceBones[4 * k + s];
          if (!(Number.isInteger(b) && b >= 0 && b < this.boneCount)) throw new RangeError(`${what}: particle ${list[k]}'s bone ${b} is not a bone of the skeleton (${this.boneCount})`);
          const target = this.map[b];
          if (target < 0) {
            if (unbound === 'throw') throw new RangeError(`${what}: particle ${list[k]} is skinned to bone ${this.boneName(b)} (weight ${weight}), which is not bound: bind it, or pass unbound: 'drop'`);
            continue;
          }
          bones[4 * k + s] = target;
          weights[4 * k + s] = weight;
          kept = true;
        }
        if (!kept && unbound === 'drop') throw new RangeError(`${what}: particle ${list[k]} has no influence on a bound bone`);
      }
      if (mesh) local = this.meshLocals(mesh, vertices!, sourceBones, weights);
      attachment = this.world.attach(set, indices, { targets: this.targets, bones, weights }, { local, stiffness });
    }
    this.made.add(attachment);
    return attachment;
  }

  /** A SkinnedMesh on this skeleton, with the skin attributes, and each particle's vertex. */
  private checkMesh(mesh: THREE.SkinnedMesh, given: ArrayLike<number> | undefined, list: ArrayLike<number>, what: string): { mesh: THREE.SkinnedMesh; vertices: ArrayLike<number> } {
    if (mesh === null || typeof mesh !== 'object' || !mesh.skeleton || !mesh.geometry) throw new TypeError(`${what}: mesh is a SkinnedMesh with a skeleton`);
    if (this.skeleton ? mesh.skeleton !== this.skeleton : mesh.skeleton.bones.length !== this.boneCount) throw new Error(`${what}: the mesh is skinned to another skeleton`);
    const geometry = mesh.geometry;
    const position = geometry.getAttribute('position');
    if (!position || !geometry.getAttribute('skinIndex') || !geometry.getAttribute('skinWeight')) throw new TypeError(`${what}: the mesh's geometry has no position, skinIndex or skinWeight attribute`);
    const vertices = given ?? list;
    if (vertices == null || typeof vertices.length !== 'number' || vertices.length !== list.length) throw new TypeError(`${what}: vertices are one per particle (${list.length})`);
    for (let k = 0; k < vertices.length; k++) if (!(Number.isInteger(vertices[k]) && vertices[k] >= 0 && vertices[k] < position.count)) throw new RangeError(`${what}: vertex ${vertices[k]} is not a vertex of the mesh (${position.count})`);
    return { mesh, vertices };
  }

  /**
   * Each particle's point in each kept influence's frame, from the vertex's bind position: the
   * vertex skinned by that bone alone, as Three.js does it (matrixWorld · bindMatrixInverse ·
   * boneMatrixWorld · boneInverse · bindMatrix · v), in the bone's target frame (its matrixWorld
   * without scale). Their blend is the mesh's skinned vertex while the bones keep their scale and
   * the mesh's matrixWorld · bindMatrixInverse its value now (the identity in attached bind mode).
   */
  private meshLocals(mesh: THREE.SkinnedMesh, vertices: ArrayLike<number>, sourceBones: ArrayLike<number>, weights: readonly number[]): Float64Array {
    const skeleton = mesh.skeleton;
    const position = mesh.geometry.getAttribute('position');
    const outer = new THREE.Matrix4().multiplyMatrices(mesh.matrixWorld, mesh.bindMatrixInverse);
    const m = new THREE.Matrix4();
    const v = new THREE.Vector3();
    const pose = new Float64Array(7);
    const local = new Float64Array(12 * vertices.length);
    for (let k = 0; k < vertices.length; k++) for (let s = 0; s < 4; s++) {
      if (weights[4 * k + s] === 0) continue;
      const b = sourceBones[4 * k + s];
      const bone = skeleton.bones[b].matrixWorld;
      m.multiplyMatrices(bone, skeleton.boneInverses[b]).premultiply(outer).multiply(mesh.bindMatrix);
      v.fromBufferAttribute(position, vertices[k]).applyMatrix4(m);
      packMatrices(bone.elements, 1, pose, 'SkeletonBinding.attach: the bone');
      const p = rotate([-pose[3], -pose[4], -pose[5], pose[6]], [v.x - pose[0], v.y - pose[1], v.z - pose[2]]);
      local.set(p, 12 * k + 3 * s);
    }
    return local;
  }

  private boneName(b: number): string {
    const name = this.skeleton?.bones[b]?.name;
    return name ? `${b} ('${name}')` : `${b}`;
  }

  /** Take everything it made out of the world: its attachments, its proxies (bodies) and its targets, whose records and slots later bindings and bodies reuse. */
  remove(): void {
    if (!this.live) return;
    this.live = false;
    if (this.world.isDestroyed) return;
    for (const a of this.made) a.remove();
    this.made.clear();
    for (const body of this.proxies) if (body.alive) body.remove();
    this.targets.remove();
  }
}

/** A bone's index from its index or name. */
function boneIndex(skeleton: THREE.Skeleton | null, count: number, ref: BoneRef, what: string): number {
  if (typeof ref === 'number') {
    if (!(Number.isInteger(ref) && ref >= 0 && ref < count)) throw new RangeError(`${what}: no bone ${ref} (${count} bones)`);
    return ref;
  }
  if (typeof ref !== 'string') throw new TypeError(`${what}: a bone is an index or a name`);
  if (!skeleton) throw new TypeError(`${what}: bones are named only in a binding made from a Skeleton (bone '${ref}')`);
  let found = -1;
  for (let i = 0; i < skeleton.bones.length; i++) if (skeleton.bones[i].name === ref) {
    if (found >= 0) throw new RangeError(`${what}: two bones are named '${ref}' (${found} and ${i}): give its index`);
    found = i;
  }
  if (found < 0) throw new RangeError(`${what}: no bone named '${ref}'`);
  return found;
}
