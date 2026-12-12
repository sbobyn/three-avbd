import { Matrix4, Quaternion, Vector3, type SkinnedMesh, type Object3D } from 'three';
import { packMatrices } from '../lib/target-poses.ts';
import type { CapsuleProxy, SphereProxy } from '../lib/skeleton-binding.ts';
import type { CapsuleOptions, SphereOptions, JointOptions } from '../lib/world.ts';

type Fit = { bone: number } & ({ capsule: CapsuleProxy } | { sphere: SphereProxy });

/** Fit the dominant-weight surface of each bone in the attached mesh's bind pose.
 * Inset is a radius multiplier. Always inspect the fit, especially at joints. */
export function fitBoneProxies(mesh: SkinnedMesh, inset = .85) {
  if (!(inset > 0 && inset <= 1)) throw new RangeError('Proxy inset must be in (0, 1]');
  if (mesh.bindMode !== 'attached') throw new Error('Expected attached bind mode');
  const { geometry, skeleton } = mesh;
  const p = geometry.getAttribute('position'), ids = geometry.getAttribute('skinIndex'), weights = geometry.getAttribute('skinWeight');
  if (p?.itemSize !== 3 || ids?.itemSize !== 4 || weights?.itemSize !== 4 || ids.count !== p.count || weights.count !== p.count) throw new Error('Expected xyz and four skin influences');
  const frames = skeleton.bones.map((_, i) => {
    const inverse = skeleton.boneInverses[i];
    packMatrices(inverse.elements, 1, new Float64Array(7), 'fitBoneProxies');
    const scale = 1 / new Vector3().setFromMatrixColumn(inverse, 0).length();
    return new Matrix4().makeScale(scale, scale, scale).multiply(inverse).multiply(mesh.bindMatrix);
  });
  const clouds = frames.map(() => [] as Vector3[]);

  for (let i = 0; i < p.count; i++) {
    let best = 0, sum = 0, owner = -1;
    for (let k = 0; k < 4; k++) {
      const w = weights.getComponent(i, k), id = ids.getComponent(i, k);
      if (!(w >= 0 && w <= 1 && Number.isInteger(id) && id >= 0 && id < frames.length)) throw new RangeError('Invalid skin influence');
      sum += w;
      if (w >= .5 && w > best) { best = w; owner = id; }
    }
    if (Math.abs(sum - 1) > .001) throw new RangeError('Skin weights must sum to one');
    const v = new Vector3().fromBufferAttribute(p, i);
    if (!v.toArray().every(Number.isFinite)) throw new RangeError('Invalid skin vertex');
    if (owner < 0) continue;
    v.applyMatrix4(frames[owner]);
    if (!v.toArray().every(Number.isFinite)) throw new RangeError('Invalid bind vertex');
    clouds[owner].push(v);
  }
  const proxies: Fit[] = [], skipped: number[] = [];
  clouds.forEach((points, bone) => {
    if (points.length < 4) { skipped.push(bone); return; }
    // Longest extent chooses an axis in the rigid bone frame. Trim cap centres
    // so the capsule's tips stay inside the measured axial extent.
    const lo = points[0].clone(), hi = lo.clone();
    for (const v of points) { lo.min(v); hi.max(v); }
    const spans = hi.clone().sub(lo).toArray();
    const axis = spans.indexOf(Math.max(...spans));
    const radius = Math.min(...spans.filter((_, i) => i !== axis)) * .5 * inset;
    if (!(Math.fround(radius) > 0 && Number.isFinite(Math.fround(radius)))) { skipped.push(bone); return; }
    const center = lo.clone().lerp(hi, .5);
    const half = spans[axis] / 2 - radius;
    if (half < radius * .25) proxies.push({ bone, sphere: { center: center.toArray(), radius } });
    else {
      const from = center.toArray(), to = center.toArray();
      from[axis] -= half;
      to[axis] += half;
      proxies.push({ bone, capsule: { from, to, radius } });
    }
  });
  return { proxies, skipped };
}

/** A passive ragdoll recipe at the current pose. Joint endpoints index the returned
 * bodies, not the skeleton. Inspect and edit the recipes before adding them to a World. */
export function cookRagdoll(mesh: SkinnedMesh, inset = .85) {
  const { proxies, skipped } = fitBoneProxies(mesh, inset);
  const index = new Map<Object3D, number>();
  const bodies = proxies.map((fit, i) => {
    const bone = mesh.skeleton.bones[fit.bone];
    index.set(bone, i);
    const pose = new Float64Array(7);
    packMatrices(bone.matrixWorld.elements, 1, pose, 'cookRagdoll');
    const turn = new Quaternion().fromArray(pose, 3);
    const origin = new Vector3().fromArray(pose);
    if ('sphere' in fit) {
      const position = new Vector3().fromArray(fit.sphere.center!).applyQuaternion(turn).add(origin).toArray();
      const options: SphereOptions = { position, rotation: turn.toArray(), radius: fit.sphere.radius };
      return { bone: fit.bone, shape: 'sphere' as const, options };
    }
    const from = new Vector3().fromArray(fit.capsule.from), to = new Vector3().fromArray(fit.capsule.to);
    const position = from.clone().lerp(to, .5).applyQuaternion(turn).add(origin).toArray();
    const direction = to.sub(from);
    const halfLength = direction.length() / 2;
    turn.multiply(new Quaternion().setFromUnitVectors(new Vector3(0, 1, 0), direction.normalize()));
    const options: CapsuleOptions = { position, rotation: turn.toArray(), halfLength, radius: fit.capsule.radius };
    return { bone: fit.bone, shape: 'capsule' as const, options };
  });
  const joints: { a: number; b: number; options: JointOptions }[] = [];
  bodies.forEach(({ bone }, b) => {
    const child = mesh.skeleton.bones[bone];
    let parent = child.parent;
    while (parent && !index.has(parent)) parent = parent.parent;
    if (!parent) return;
    const a = index.get(parent)!;
    const anchor = (i: number) => {
      const o = bodies[i].options;
      return new Vector3().setFromMatrixPosition(child.matrixWorld).sub(new Vector3().fromArray(o.position!))
        .applyQuaternion(new Quaternion().fromArray(o.rotation!).invert()).toArray();
    };
    joints.push({ a, b, options: { type: 'ball', anchorA: anchor(a), anchorB: anchor(b) } });
  });
  return { bodies, joints, skipped };
}
