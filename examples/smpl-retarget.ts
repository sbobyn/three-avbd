// SMPL body meshes fitted to the demos' humanoids (STE-3785): the pure part, apart from any GPU work or asset, so
// tests run it without the SMPL files (which are local-only: never in this repository, see docs/GALLERY_DESIGN.md).
// examples/smpl-bodies.ts loads the mesh at run time and draws it.
//
// A humanoid here is 11 bodies (pelvis, torso, head, upper arms, forearms, thighs, shins) standing in a rest pose in
// its own frame: y up, facing +z, its left along +x. The mesh's skeleton (read from the file, never copied here) is
// mapped onto them in three parts:
//  - fit: the T-posed mesh's joints are moved to the figure's pivots. Each limb segment is turned from the figure's
//    rest direction to the T-pose's about its upper pivot ("unbent") and stretched along its length to the figure's;
//    the spine is stretched upright from the pelvis to the figure's neck, the head scaled to reach its crown, and
//    everything else scaled by the figure's height over the mesh's;
//  - drive: each mesh bone follows one body or a blend of two (the lower spine between pelvis and torso, the neck
//    between torso and head); collars follow the torso, wrists and hands the forearm, ankles and feet the shin;
//  - regroup: linear blend skinning is linear in the bone matrices, so a vertex is Σ W_d (q_d u_d + p_d) over the
//    bodies d driving it (pose p_d, q_d), with u_d its fitted point in body d's frame. The vertex shader needs only
//    the bodies' poses, straight from the solver's buffer: no bone matrices and no readback.

import * as THREE from 'three/webgpu';
import type { ProxySpec } from 'three-avbd';
import { CAPSULE_RAGDOLL, capsuleRagdollLayout } from './capsule-ragdolls-scene.ts';
import { makeSkeleton, PROXIES } from './cape-crowd-scene.ts';

export type Vec3 = [number, number, number];
export type Quat = [number, number, number, number];
export interface Pose { position: Vec3; rotation: Quat }

/** The bodies of a humanoid. L is the figure's left (+x standing), R its right. */
export const ROLES = ['pelvis', 'torso', 'head', 'upperArmL', 'upperArmR', 'forearmL', 'forearmR', 'thighL', 'thighR', 'shinL', 'shinR'] as const;
export type Role = (typeof ROLES)[number];
type Side = 'L' | 'R';
export type RigPoint = 'neck' | 'crown' | `${'shoulder' | 'elbow' | 'wrist' | 'hip' | 'knee' | 'sole'}${Side}`;

/** A humanoid's bodies at rest, in its own frame (y up, facing +z, its left +x). */
export interface HumanoidRig {
  /** Each body's role, in the order a figure's bodies are handed over to draw it (each role once). */
  roles: readonly Role[];
  /** Each body's rest pose, in the same order. */
  rest: readonly Pose[];
  /**
   * Where the mesh is fitted: the neck's pivot, the top of the head, each shoulder, elbow, hip and knee pivot, the
   * wrist (the forearm's far end) and the sole under each shin.
   */
  points: Readonly<Record<RigPoint, Vec3>>;
}

/** A skinned mesh at rest, read from its file: y up, facing +z, its left +x, metres. */
export interface BodyModel {
  /** 3 per vertex. */
  positions: Float32Array;
  normals: Float32Array;
  /** 4 per vertex: joint (an index into `joints`) and weight. */
  skinIndex: ArrayLike<number>;
  skinWeight: ArrayLike<number>;
  index: Uint32Array;
  /** Joint names without the model's prefix (root, Pelvis, L_Hip, ...), and their rest positions (3 each). */
  joints: readonly string[];
  jointPositions: Float32Array;
}

// --- Small vector and quaternion helpers (quaternions [x, y, z, w]) ---------------------------------------------

const add = (a: Vec3, b: Vec3): Vec3 => [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
const sub = (a: Vec3, b: Vec3): Vec3 => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const scale = (a: Vec3, k: number): Vec3 => [a[0] * k, a[1] * k, a[2] * k];
const dot = (a: Vec3, b: Vec3): number => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const len = (a: Vec3): number => Math.hypot(a[0], a[1], a[2]);
const unit = (a: Vec3): Vec3 => scale(a, 1 / (len(a) || 1));
const conj = (q: Quat): Quat => [-q[0], -q[1], -q[2], q[3]];
const mul = (a: Quat, b: Quat): Quat => [
  a[3] * b[0] + a[0] * b[3] + a[1] * b[2] - a[2] * b[1],
  a[3] * b[1] - a[0] * b[2] + a[1] * b[3] + a[2] * b[0],
  a[3] * b[2] + a[0] * b[1] - a[1] * b[0] + a[2] * b[3],
  a[3] * b[3] - a[0] * b[0] - a[1] * b[1] - a[2] * b[2],
];
const IDENTITY: Quat = [0, 0, 0, 1];

/** v turned by the unit quaternion q. */
export function rotate(q: Quat, v: Vec3): Vec3 {
  const [x, y, z, w] = q;
  const t = [2 * (y * v[2] - z * v[1]), 2 * (z * v[0] - x * v[2]), 2 * (x * v[1] - y * v[0])];
  return [v[0] + w * t[0] + (y * t[2] - z * t[1]), v[1] + w * t[1] + (z * t[0] - x * t[2]), v[2] + w * t[2] + (x * t[1] - y * t[0])];
}

/** The shortest turn taking direction a to direction b (about any axis square to a when they are opposite). */
export function turnBetween(a: Vec3, b: Vec3): Quat {
  const u = unit(a);
  const v = unit(b);
  const c = dot(u, v);
  if (c < -1 + 1e-9) {
    const axis = unit(Math.abs(u[0]) < 0.9 ? [0, -u[2], u[1]] : [-u[1], u[0], 0]);
    return [axis[0], axis[1], axis[2], 0];
  }
  const x: Vec3 = [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]];
  const q: Quat = [x[0], x[1], x[2], 1 + c];
  const n = Math.hypot(...q);
  return [q[0] / n, q[1] / n, q[2] / n, q[3] / n];
}

// --- The mapping from mesh joints to bodies -------------------------------------------------------------------

type Base = 'root' | 'Pelvis' | 'Spine1' | 'Spine2' | 'Spine3' | 'Neck' | 'Head' | 'Collar' | 'Shoulder' | 'Elbow' | 'Wrist' | 'Hand' | 'Hip' | 'Knee' | 'Ankle' | 'Foot';
type Part = 'pelvis' | 'torso' | 'head' | 'upperArm' | 'forearm' | 'thigh' | 'shin';

/**
 * Which bodies drive each mesh bone, and how much (the weights of a blend of their poses). The mesh's spine joint
 * sits at about the ragdolls' pelvis–torso pivot, so the bone above it is mostly torso; the neck bends half with the
 * torso and half with the head.
 */
export const DRIVERS: Readonly<Record<Base, readonly (readonly [Part, number])[]>> = {
  root: [['pelvis', 1]], Pelvis: [['pelvis', 1]],
  Spine1: [['pelvis', 0.35], ['torso', 0.65]], Spine2: [['torso', 1]], Spine3: [['torso', 1]],
  Neck: [['torso', 0.5], ['head', 0.5]], Head: [['head', 1]],
  Collar: [['torso', 1]], Shoulder: [['upperArm', 1]], Elbow: [['forearm', 1]], Wrist: [['forearm', 1]], Hand: [['forearm', 1]],
  Hip: [['thigh', 1]], Knee: [['shin', 1]], Ankle: [['shin', 1]], Foot: [['shin', 1]],
};
/** The joint each bone runs to, where it has one along a chain: the bone is stretched to reach it. */
const CHAIN: Partial<Record<Base, Base>> = {
  Spine1: 'Spine2', Spine2: 'Spine3', Spine3: 'Neck', Neck: 'Head',
  Collar: 'Shoulder', Shoulder: 'Elbow', Elbow: 'Wrist', Wrist: 'Hand',
  Hip: 'Knee', Knee: 'Ankle', Ankle: 'Foot',
};
const SIDED: readonly Base[] = ['Collar', 'Shoulder', 'Elbow', 'Wrist', 'Hand', 'Hip', 'Knee', 'Ankle', 'Foot'];
const SIDED_PARTS: readonly Part[] = ['upperArm', 'forearm', 'thigh', 'shin'];

/** A joint name's base and side: 'L_Knee' is Knee on the left. Unknown names are null. */
export function parseJoint(name: string): { base: Base; side: Side | null } | null {
  const m = /^(?:([LR])_)?(\w+)$/.exec(name);
  if (!m || !(m[2] in DRIVERS)) return null;
  const base = m[2] as Base;
  const side = (m[1] as Side | undefined) ?? null;
  if (SIDED.includes(base) !== (side !== null)) return null;
  return { base, side };
}

const roleOf = (part: Part, side: Side | null): Role => (SIDED_PARTS.includes(part) ? `${part}${side!}` : part) as Role;
const jointName = (base: Base, side: Side | null) => (side ? `${side}_${base}` : base);

/** A rigid map x ↦ at + rotation (x − from): from the figure's rest frame to the fitted T-pose ("unbending" a limb). */
interface Unbend { from: Vec3; at: Vec3; rotation: Quat }

/** The mesh fitted to a rig: every joint's place in the fitted T-pose, how each body is unbent to it, and the scale. */
export interface Fit {
  targets: Map<string, Vec3>;
  unbend: Record<Role, Unbend>;
  /** The rig's height over the mesh's: how much everything not stretched to a pivot is scaled. */
  scale: number;
  /** The head's scale: its crown reaches the rig's. */
  headScale: number;
}

/** Check a rig: each role once, as many rest poses. */
export function checkRig(rig: HumanoidRig): void {
  if (rig.roles.length !== ROLES.length || new Set(rig.roles).size !== ROLES.length || !rig.roles.every((r) => ROLES.includes(r))) {
    throw new Error(`HumanoidRig: roles must be the ${ROLES.length} roles, each once`);
  }
  if (rig.rest.length !== rig.roles.length) throw new Error('HumanoidRig: one rest pose per role');
}

/** Fit `model`'s joints to `rig` (see the file's comment). */
export function fitBody(model: BodyModel, rig: HumanoidRig): Fit {
  checkRig(rig);
  const J = (name: string): Vec3 => {
    const k = model.joints.indexOf(name);
    if (k < 0) throw new Error(`fitBody: the model has no joint ${name}`);
    return [model.jointPositions[3 * k], model.jointPositions[3 * k + 1], model.jointPositions[3 * k + 2]];
  };
  const P = rig.points;
  let low = Infinity;
  let high = -Infinity;
  for (let i = 1; i < model.positions.length; i += 3) {
    low = Math.min(low, model.positions[i]);
    high = Math.max(high, model.positions[i]);
  }
  const s = (P.crown[1] - Math.min(P.soleL[1], P.soleR[1])) / (high - low);
  const targets = new Map<string, Vec3>();
  const unbend = {} as Record<Role, Unbend>;
  for (const role of ['pelvis', 'torso', 'head'] as const) unbend[role] = { from: [0, 0, 0], at: [0, 0, 0], rotation: IDENTITY };

  // The trunk keeps the rig's frame: the pelvis joint above the hips' middle, the neck at the rig's, the spine
  // between them stretched upright to fit, the head scaled above the neck
  const hipMid = scale(add(P.hipL, P.hipR), 0.5);
  const pelvis = add(hipMid, scale(sub(J('Pelvis'), scale(add(J('L_Hip'), J('R_Hip')), 0.5)), s));
  targets.set('Pelvis', pelvis);
  targets.set('root', add(pelvis, scale(sub(J('root'), J('Pelvis')), s)));
  targets.set('Neck', P.neck);
  const rise = (P.neck[1] - pelvis[1]) / (J('Neck')[1] - J('Pelvis')[1]);
  for (const spine of ['Spine1', 'Spine2', 'Spine3']) {
    const d = sub(J(spine), J('Pelvis'));
    targets.set(spine, add(pelvis, [s * d[0], rise * d[1], s * d[2]]));
  }
  const headScale = (P.crown[1] - P.neck[1]) / (high - J('Neck')[1]);
  targets.set('Head', add(P.neck, scale(sub(J('Head'), J('Neck')), headScale)));

  // A limb: turned about its upper pivot from the rig's direction to the mesh's, so its far pivot lands where the
  // mesh's T-pose points (at the rig's length)
  const limb = (role: Role, from: Vec3, to: Vec3, at: Vec3, a: string, b: string): Vec3 => {
    const rotation = turnBetween(sub(to, from), sub(J(b), J(a)));
    unbend[role] = { from, at, rotation };
    return add(at, rotate(rotation, sub(to, from)));
  };
  for (const side of ['L', 'R'] as const) {
    const j = (base: Base) => J(jointName(base, side));
    const hip = P[`hip${side}`];
    const knee = P[`knee${side}`];
    const sole = P[`sole${side}`];
    // The ankle on the shin's axis, as high above the sole as the mesh's (scaled)
    const shin = len(sub(knee, sole));
    const ankle = add(sole, scale(sub(knee, sole), Math.min(1, (s * (j('Ankle')[1] - low)) / shin)));
    targets.set(`${side}_Hip`, hip);
    const kneeT = limb(`thigh${side}`, hip, knee, hip, `${side}_Hip`, `${side}_Knee`);
    targets.set(`${side}_Knee`, kneeT);
    const ankleT = limb(`shin${side}`, knee, ankle, kneeT, `${side}_Knee`, `${side}_Ankle`);
    targets.set(`${side}_Ankle`, ankleT);
    targets.set(`${side}_Foot`, add(ankleT, scale(sub(j('Foot'), j('Ankle')), s)));
    const shoulder = P[`shoulder${side}`];
    targets.set(`${side}_Collar`, add(targets.get('Spine3')!, scale(sub(j('Collar'), J('Spine3')), s)));
    targets.set(`${side}_Shoulder`, shoulder);
    const elbowT = limb(`upperArm${side}`, shoulder, P[`elbow${side}`], shoulder, `${side}_Shoulder`, `${side}_Elbow`);
    targets.set(`${side}_Elbow`, elbowT);
    const wristT = limb(`forearm${side}`, P[`elbow${side}`], P[`wrist${side}`], elbowT, `${side}_Elbow`, `${side}_Wrist`);
    targets.set(`${side}_Wrist`, wristT);
    targets.set(`${side}_Hand`, add(wristT, scale(sub(j('Hand'), j('Wrist')), s)));
  }
  return { targets, unbend, scale: s, headScale };
}

/** Floats per vertex in skinToBodies' output: 4 × (point in the body's frame xyz, weight), then 4 × (normal xyz, body). */
export const SKIN_FLOATS = 32;

/**
 * Each vertex's influences regrouped by driving body (the most 4, weights summing to 1): its fitted point and normal
 * in that body's rest frame, the weight, and the body's place in `rig.roles`. Unused slots have weight 0.
 */
export function skinToBodies(model: BodyModel, rig: HumanoidRig, fit: Fit = fitBody(model, rig)): Float32Array {
  const count = model.positions.length / 3;
  const out = new Float32Array(count * SKIN_FLOATS);
  const s = fit.scale;
  // Per joint: its bone's map (an origin, a target, a turn, a stretch along a direction and s across it) and drivers
  const bones = model.joints.map((name) => {
    const parsed = parseJoint(name);
    if (!parsed) return null;
    const at = model.jointPositions.subarray(model.joints.indexOf(name) * 3);
    const origin: Vec3 = [at[0], at[1], at[2]];
    const target = fit.targets.get(name)!;
    const next = CHAIN[parsed.base];
    let along: Vec3 = [0, 1, 0];
    const across = parsed.base === 'Head' ? fit.headScale : s;
    let stretch = across;
    let rotation = IDENTITY;
    if (next) {
      const child = jointName(next, parsed.side);
      const k = model.joints.indexOf(child);
      const d: Vec3 = [model.jointPositions[3 * k] - origin[0], model.jointPositions[3 * k + 1] - origin[1], model.jointPositions[3 * k + 2] - origin[2]];
      const D = sub(fit.targets.get(child)!, target);
      along = unit(d);
      stretch = len(D) / len(d);
      rotation = turnBetween(d, D);
    }
    const drivers = DRIVERS[parsed.base].map(([part, w]) => {
      const role = roleOf(part, parsed.side);
      return { body: rig.roles.indexOf(role), weight: w, unbend: fit.unbend[role], rest: rig.rest[rig.roles.indexOf(role)] };
    });
    return { origin, target, along, stretch, across, rotation, drivers };
  });

  const weight = new Float64Array(ROLES.length);
  const point = new Float64Array(3 * ROLES.length);
  const normal = new Float64Array(3 * ROLES.length);
  for (let v = 0; v < count; v++) {
    weight.fill(0);
    point.fill(0);
    normal.fill(0);
    const x: Vec3 = [model.positions[3 * v], model.positions[3 * v + 1], model.positions[3 * v + 2]];
    const n: Vec3 = [model.normals[3 * v], model.normals[3 * v + 1], model.normals[3 * v + 2]];
    for (let i = 0; i < 4; i++) {
      const w = model.skinWeight[4 * v + i];
      const bone = w > 0 ? bones[model.skinIndex[4 * v + i]] : null;
      if (!bone) continue;
      // The bone's map: stretched along its direction, scaled across, turned onto its target's direction; normals
      // by the inverse transpose (the turn, divided by the stretch along and the scale across)
      const y = sub(x, bone.origin);
      const ya = scale(bone.along, dot(y, bone.along));
      const fitted = add(bone.target, rotate(bone.rotation, add(scale(ya, bone.stretch), scale(sub(y, ya), bone.across))));
      const na = scale(bone.along, dot(n, bone.along));
      const fittedNormal = unit(rotate(bone.rotation, add(scale(na, 1 / bone.stretch), scale(sub(n, na), 1 / bone.across))));
      for (const d of bone.drivers) {
        // Back from the fitted T-pose to the rig's rest pose (the body's unbend undone), then into the body's frame
        const u = d.unbend;
        const rest = add(u.from, rotate(conj(u.rotation), sub(fitted, u.at)));
        const local = rotate(conj(d.rest.rotation), sub(rest, d.rest.position));
        const localNormal = rotate(conj(d.rest.rotation), rotate(conj(u.rotation), fittedNormal));
        const wd = w * d.weight;
        weight[d.body] += wd;
        for (let c = 0; c < 3; c++) {
          point[3 * d.body + c] += wd * local[c];
          normal[3 * d.body + c] += wd * localNormal[c];
        }
      }
    }
    // The heaviest four bodies, renormalised
    const order = Array.from(weight.keys()).filter((b) => weight[b] > 0).sort((a, b) => weight[b] - weight[a]).slice(0, 4);
    const total = order.reduce((t, b) => t + weight[b], 0);
    const o = v * SKIN_FLOATS;
    order.forEach((b, k) => {
      const W = weight[b];
      const nl = Math.hypot(normal[3 * b], normal[3 * b + 1], normal[3 * b + 2]) || 1;
      out.set([point[3 * b] / W, point[3 * b + 1] / W, point[3 * b + 2] / W, W / total], o + 4 * k);
      out.set([normal[3 * b] / nl, normal[3 * b + 1] / nl, normal[3 * b + 2] / nl, b], o + 16 + 4 * k);
    });
  }
  return out;
}

/** Where skinToBodies' data puts vertex `v` for bodies at `poses` (indexed as rig.roles): the vertex shader's sum, in f64. */
export function placeVertex(skin: Float32Array, v: number, poses: readonly Pose[]): Vec3 {
  let p: Vec3 = [0, 0, 0];
  for (let k = 0; k < 4; k++) {
    const o = v * SKIN_FLOATS + 4 * k;
    const w = skin[o + 3];
    if (!(w > 0)) continue;
    const pose = poses[skin[v * SKIN_FLOATS + 16 + 4 * k + 3]];
    p = add(p, scale(add(rotate(pose.rotation, [skin[o], skin[o + 1], skin[o + 2]]), pose.position), w));
  }
  return p;
}

/**
 * A coarser index for far or crowded figures, made in memory at load (nothing written anywhere): vertices welded on
 * a grid of `cell` m in the rest pose, only within the same `group` (each vertex's heaviest body, so a thigh never
 * welds to the other), each cell drawn at its first vertex; triangles that collapse, or repeat, are dropped.
 */
export function clusterIndex(positions: ArrayLike<number>, index: ArrayLike<number>, cell: number, group?: ArrayLike<number>): Uint32Array {
  const keyOf = new Map<string, number>();
  const rep = new Uint32Array(positions.length / 3);
  for (let v = 0; v < rep.length; v++) {
    const key = `${Math.floor(positions[3 * v] / cell)},${Math.floor(positions[3 * v + 1] / cell)},${Math.floor(positions[3 * v + 2] / cell)},${group ? group[v] : 0}`;
    let r = keyOf.get(key);
    if (r === undefined) keyOf.set(key, (r = v));
    rep[v] = r;
  }
  const seen = new Set<string>();
  const out: number[] = [];
  for (let t = 0; t + 2 < index.length; t += 3) {
    const a = rep[index[t]];
    const b = rep[index[t + 1]];
    const c = rep[index[t + 2]];
    if (a === b || b === c || a === c) continue;
    // The same triangle either way round is drawn once (its first winding kept)
    const key = [a, b, c].sort((x, y) => x - y).join(',');
    if (seen.has(key)) continue;
    seen.add(key);
    out.push(a, b, c);
  }
  return Uint32Array.from(out);
}

/** Each vertex's heaviest driving body, from skinToBodies' data (clusterIndex's groups). */
export function heaviestBody(skin: Float32Array): Uint8Array {
  const out = new Uint8Array(skin.length / SKIN_FLOATS);
  for (let v = 0; v < out.length; v++) out[v] = skin[v * SKIN_FLOATS + 16 + 3];
  return out;
}

/** Which body model a figure wears, by its index: alternately male and female. */
export const bodyModelOf = (figure: number): 'male' | 'female' => (figure % 2 === 0 ? 'male' : 'female');

// --- The demos' humanoids ------------------------------------------------------------------------------------

/** The capsule ragdoll (examples/capsule-ragdolls-scene.ts), its bodies in buildCapsuleRagdoll's order, pelvis centre at the origin. */
export function capsuleRagdollRig(): HumanoidRig {
  const R = CAPSULE_RAGDOLL;
  const L = capsuleRagdollLayout();
  const across: Quat = [0, 0, Math.SQRT1_2, Math.SQRT1_2];
  const at = (position: Vec3, rotation: Quat = IDENTITY): Pose => ({ position, rotation });
  // buildCapsuleRagdoll makes each pair right (-x) then left (+x)
  const pair = (x: number, y: number): Pose[] => [at([-x, y, 0]), at([x, y, 0])];
  const wristY = L.elbowY - 2 * R.forearm.halfLength;
  const soleY = L.kneeY - 2 * R.shin.halfLength - R.shin.radius;
  return {
    roles: ['pelvis', 'torso', 'head', 'upperArmR', 'upperArmL', 'forearmR', 'forearmL', 'thighR', 'thighL', 'shinR', 'shinL'],
    rest: [
      at([0, 0, 0], across), at([0, L.torsoY, 0]), at([0, L.neckY + 0.01 + R.head, 0]),
      ...pair(L.shoulderX, L.shoulderY - R.upperArm.halfLength), ...pair(L.shoulderX, L.elbowY - R.forearm.halfLength),
      ...pair(L.hipX, L.hipY - R.thigh.halfLength), ...pair(L.hipX, L.kneeY - R.shin.halfLength),
    ],
    points: {
      neck: [0, L.neckY, 0], crown: [0, L.neckY + 0.01 + 2 * R.head, 0],
      shoulderL: [L.shoulderX, L.shoulderY, 0], shoulderR: [-L.shoulderX, L.shoulderY, 0],
      elbowL: [L.shoulderX, L.elbowY, 0], elbowR: [-L.shoulderX, L.elbowY, 0],
      wristL: [L.shoulderX, wristY, 0], wristR: [-L.shoulderX, wristY, 0],
      hipL: [L.hipX, L.hipY, 0], hipR: [-L.hipX, L.hipY, 0],
      kneeL: [L.hipX, L.kneeY, 0], kneeR: [-L.hipX, L.kneeY, 0],
      soleL: [L.hipX, soleY, 0], soleR: [-L.hipX, soleY, 0],
    },
  };
}

/** The shortest turn taking +y to the unit vector u, as World.bindSkeleton turns a capsule proxy. */
const fromY = (u: Vec3): Quat => {
  const w = 1 + u[1];
  if (w < 1e-12) return [1, 0, 0, 0];
  const n = Math.hypot(u[2], u[0], w);
  return [u[2] / n, 0, -u[0] / n, w / n];
};

/** Which bone of the demos' code-built skeletons (cape-crowd-scene's BONES) carries each body. */
const SKELETON_ROLES: Readonly<Record<string, Role>> = {
  hips: 'pelvis', spine: 'torso', head: 'head', armL: 'upperArmL', forearmL: 'forearmL', armR: 'upperArmR', forearmR: 'forearmR',
  thighL: 'thighL', shinL: 'shinL', thighR: 'thighR', shinR: 'shinR',
};

/**
 * A figure on one of the demos' code-built skeletons (cape-crowd-scene's bones, in their rest pose under a root at
 * the origin) with collision proxies bound by World.bindSkeleton: each role's body is the first capsule or sphere
 * proxy on its bone (SKELETON_ROLES), posed as bindSkeleton poses it. `proxyIndex` lists those proxies' places in
 * `proxies` (SkeletonBinding.proxies' order), in `roles` order; proxies on other bones are not drawn by the mesh.
 */
export function skeletonRig(bones: readonly THREE.Bone[], proxies: readonly ProxySpec[]): HumanoidRig & { proxyIndex: readonly number[] } {
  const named = (ref: string | number) => (typeof ref === 'number' ? bones[ref] : bones.find((b) => b.name === ref));
  const world = (bone: THREE.Bone): Pose => {
    bone.updateWorldMatrix(true, false);
    const p = new THREE.Vector3();
    const q = new THREE.Quaternion();
    bone.matrixWorld.decompose(p, q, new THREE.Vector3());
    return { position: [p.x, p.y, p.z], rotation: [q.x, q.y, q.z, q.w] };
  };
  const bonePoint = (name: string): Vec3 => world(named(name)!).position;
  const roles: Role[] = [];
  const rest: Pose[] = [];
  const proxyIndex: number[] = [];
  const ends = new Map<Role, { to: Vec3; radius: number }>();
  proxies.forEach((spec, k) => {
    const bone = named(spec.bone);
    const role = bone ? SKELETON_ROLES[bone.name] : undefined;
    if (!bone || !role || roles.includes(role)) return;
    const b = world(bone);
    const at = (local: Vec3): Vec3 => add(b.position, rotate(b.rotation, local));
    if ('capsule' in spec) {
      const { from, to, radius } = spec.capsule;
      rest.push({ position: at(scale(add(from as Vec3, to as Vec3), 0.5)), rotation: mul(b.rotation, fromY(unit(sub(to as Vec3, from as Vec3)))) });
      ends.set(role, { to: at(to as Vec3), radius });
    } else if ('sphere' in spec) {
      rest.push({ position: at(spec.sphere.center as Vec3), rotation: b.rotation });
      ends.set(role, { to: add(at(spec.sphere.center as Vec3), [0, spec.sphere.radius, 0]), radius: spec.sphere.radius });
    } else return;
    roles.push(role);
    proxyIndex.push(k);
  });
  const missing = ROLES.filter((r) => !roles.includes(r));
  if (missing.length) throw new Error(`skeletonRig: no capsule or sphere proxy for ${missing.join(', ')}`);
  const end = (role: Role) => ends.get(role)!;
  const sole = (side: Side): Vec3 => {
    const e = end(`shin${side}`);
    return [e.to[0], e.to[1] - e.radius, e.to[2]];
  };
  return {
    roles,
    rest,
    proxyIndex,
    points: {
      neck: bonePoint('neck'), crown: end('head').to,
      shoulderL: bonePoint('armL'), shoulderR: bonePoint('armR'), elbowL: bonePoint('forearmL'), elbowR: bonePoint('forearmR'),
      wristL: end('forearmL').to, wristR: end('forearmR').to,
      hipL: bonePoint('thighL'), hipR: bonePoint('thighR'), kneeL: bonePoint('shinL'), kneeR: bonePoint('shinR'),
      soleL: sole('L'), soleR: sole('R'),
    },
  };
}

/** A crowd figure (examples/cape-crowd-scene.ts, also the garment crowd's): its 11 proxies, in PROXIES order. */
export function crowdRig(): HumanoidRig {
  const rig = skeletonRig(makeSkeleton().bones, PROXIES);
  if (rig.proxyIndex.some((p, k) => p !== k)) throw new Error('crowdRig: every crowd proxy is a body of the mesh, in order');
  return rig;
}
