// The body-mesh fitting and skinning maths (examples/smpl-retarget.ts, STE-3785), on a made-up stick figure: the SMPL
// files are local-only and never used by a test. Checked: the mesh's joints land on the rig's pivots and stay on them
// as the bodies turn about those pivots; a figure moved whole moves its mesh rigidly; the per-vertex data is
// well-formed (at most four bodies, weights summing to 1, unit normals); the two demo rigs list each body once with
// their left on +x; the coarse index drops only collapsed triangles and never welds across bodies.
import assert from 'node:assert/strict';
import { test } from 'node:test';
import { capsuleRagdollRig, clusterIndex, crowdRig, DRIVERS, fitBody, heaviestBody, type BodyModel, bodyModelOf, type HumanoidRig, parseJoint, placeVertex, type Pose, type Quat, ROLES, rotate, SKIN_FLOATS, skinToBodies, turnBetween, type Vec3 } from '../examples/smpl-retarget.ts';

/** A made-up T-posed stick figure (not any real model's numbers): joint, parent-free positions, y up, facing +z, left +x. */
const STICK: Record<string, Vec3> = {
  root: [0, 0, 0], Pelvis: [0, 1.0, 0], Spine1: [0, 1.1, 0], Spine2: [0, 1.22, 0], Spine3: [0, 1.32, 0], Neck: [0, 1.5, 0], Head: [0, 1.6, 0.02],
  L_Hip: [0.1, 0.95, 0], L_Knee: [0.1, 0.52, 0], L_Ankle: [0.1, 0.09, -0.02], L_Foot: [0.1, 0.02, 0.12],
  L_Collar: [0.08, 1.4, 0], L_Shoulder: [0.2, 1.43, 0], L_Elbow: [0.46, 1.42, 0], L_Wrist: [0.71, 1.42, 0], L_Hand: [0.8, 1.42, 0],
};
for (const name of Object.keys(STICK)) if (name.startsWith('L_')) STICK[`R_${name.slice(2)}`] = [-STICK[name][0], STICK[name][1], STICK[name][2]];
const CHILD: Record<string, string> = { Spine1: 'Spine2', Spine2: 'Spine3', Spine3: 'Neck', Neck: 'Head', Collar: 'Shoulder', Shoulder: 'Elbow', Elbow: 'Wrist', Wrist: 'Hand', Hip: 'Knee', Knee: 'Ankle', Ankle: 'Foot' };

interface StickVertex { at: Vec3; bones: [string, number][] }

/** Vertices at each joint, half way along each bone and at each bone's far joint shared with the next, a sole and a crown. */
function stickModel(): { model: BodyModel; vertices: StickVertex[] } {
  const joints = Object.keys(STICK);
  const vertices: StickVertex[] = [];
  const childOf = (name: string) => {
    const side = /^([LR])_/.exec(name)?.[1];
    const base = side ? name.slice(2) : name;
    const c = CHILD[base];
    return c ? (side ? `${side}_${c}` : c) : null;
  };
  for (const name of joints) {
    vertices.push({ at: STICK[name], bones: [[name, 1]] });
    const child = childOf(name);
    if (!child) continue;
    const a = STICK[name];
    const b = STICK[child];
    vertices.push({ at: [(a[0] + b[0]) / 2 + 0.01, (a[1] + b[1]) / 2, (a[2] + b[2]) / 2 + 0.02], bones: [[name, 1]] });
    vertices.push({ at: b, bones: [[name, 0.5], [child, 0.5]] });
  }
  vertices.push({ at: [0.1, 0, 0.05], bones: [['L_Foot', 1]] }, { at: [0, 1.75, 0], bones: [['Head', 1]] });
  // A vertex with four influences, three of them driving the same two bodies
  vertices.push({ at: [0.02, 1.15, 0.05], bones: [['Pelvis', 0.4], ['Spine1', 0.3], ['Spine2', 0.2], ['L_Hip', 0.1]] });
  const n = vertices.length;
  const positions = new Float32Array(3 * n);
  const normals = new Float32Array(3 * n);
  const skinIndex = new Uint16Array(4 * n);
  const skinWeight = new Float32Array(4 * n);
  vertices.forEach((v, i) => {
    positions.set(v.at, 3 * i);
    normals.set([0, 0, 1], 3 * i);
    v.bones.forEach(([bone, w], k) => {
      skinIndex[4 * i + k] = joints.indexOf(bone);
      skinWeight[4 * i + k] = w;
    });
  });
  const jointPositions = new Float32Array(joints.flatMap((j) => STICK[j]));
  return { model: { positions, normals, skinIndex, skinWeight, index: Uint32Array.from({ length: n - (n % 3) }, (_, i) => i), joints, jointPositions }, vertices };
}

const near = (a: ArrayLike<number>, b: ArrayLike<number>, tol: number, what: string) =>
  assert.ok(Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]) <= tol, `${what}: [${Array.from(a).map((x) => x.toFixed(4))}] vs [${Array.from(b).map((x) => x.toFixed(4))}]`);
const mul = (a: Quat, b: Quat): Quat => [
  a[3] * b[0] + a[0] * b[3] + a[1] * b[2] - a[2] * b[1],
  a[3] * b[1] - a[0] * b[2] + a[1] * b[3] + a[2] * b[0],
  a[3] * b[2] + a[0] * b[1] - a[1] * b[0] + a[2] * b[3],
  a[3] * b[3] - a[0] * b[0] - a[1] * b[1] - a[2] * b[2],
];
const axisAngle = (axis: Vec3, angle: number): Quat => {
  const l = Math.hypot(...axis);
  const s = Math.sin(angle / 2) / l;
  return [axis[0] * s, axis[1] * s, axis[2] * s, Math.cos(angle / 2)];
};
/** Pose `p` moved by the rigid map x ↦ q (x − pivot) + pivot + shift. */
const moved = (p: Pose, q: Quat, pivot: Vec3, shift: Vec3 = [0, 0, 0]): Pose => {
  const r = rotate(q, [p.position[0] - pivot[0], p.position[1] - pivot[1], p.position[2] - pivot[2]]);
  return { position: [r[0] + pivot[0] + shift[0], r[1] + pivot[1] + shift[1], r[2] + pivot[2] + shift[2]], rotation: mul(q, p.rotation) };
};
const indexOf = (stick: StickVertex[], at: Vec3, bones: string[]) => stick.findIndex((v) => v.at === at && v.bones.length === bones.length && v.bones.every(([b], k) => b === bones[k]));

for (const [name, rig] of [['capsule ragdoll', capsuleRagdollRig()], ['crowd figure', crowdRig()]] as [string, HumanoidRig][]) {
  test(`body mesh, ${name}: the rig lists each body once, its left on +x, and its pivots in reach of its bodies`, () => {
    assert.deepEqual([...rig.roles].sort(), [...ROLES].sort());
    assert.equal(rig.rest.length, rig.roles.length);
    for (const part of ['upperArm', 'forearm', 'thigh', 'shin']) {
      assert.ok(rig.rest[rig.roles.indexOf(`${part}L` as never)].position[0] > 0, `${part}L on +x`);
      assert.ok(rig.rest[rig.roles.indexOf(`${part}R` as never)].position[0] < 0, `${part}R on -x`);
    }
    for (const q of rig.rest.map((r) => r.rotation)) assert.ok(Math.abs(Math.hypot(...q) - 1) < 1e-12);
    const P = rig.points;
    assert.ok(P.crown[1] > P.neck[1] && P.neck[1] > P.shoulderL[1] && P.shoulderL[1] > P.elbowL[1] && P.elbowL[1] > P.wristL[1]);
    assert.ok(P.hipL[1] > P.kneeL[1] && P.kneeL[1] > P.soleL[1]);
  });

  test(`body mesh, ${name}: the mesh's joints land on the rig's pivots and stay there as each limb turns about its pivot`, () => {
    const { model, vertices } = stickModel();
    const skin = skinToBodies(model, rig);
    const rest = rig.rest;
    const P = rig.points;
    for (const side of ['L', 'R'] as const) {
      // The joint each limb pivots at, shared by the bone above and the bone below (half each)
      const cases: [string, string, Vec3, string, string][] = [
        [`${side}_Shoulder`, `${side}_Elbow`, P[`elbow${side}`], `upperArm${side}`, `forearm${side}`],
        [`${side}_Hip`, `${side}_Knee`, P[`knee${side}`], `thigh${side}`, `shin${side}`],
      ];
      for (const [upper, lower, pivot, upperBody, lowerBody] of cases) {
        const v = indexOf(vertices, STICK[lower], [upper, lower]);
        assert.ok(v >= 0);
        near(placeVertex(skin, v, rest), pivot, 1e-5, `${lower} at rest`);
        // Turn the lower body 1.1 rad about the pivot (as its hinge would), and the whole limb about the upper pivot
        const poses = [...rest];
        const k = rig.roles.indexOf(lowerBody as never);
        poses[k] = moved(rest[k], axisAngle([1, 0.3, 0.2], 1.1), pivot);
        near(placeVertex(skin, v, poses), pivot, 1e-5, `${lower} with the lower limb turned`);
        const top = upper.endsWith('Shoulder') ? P[`shoulder${side}`] : P[`hip${side}`];
        const swing = axisAngle([0.2, 0.1, 1], -0.8);
        const u = rig.roles.indexOf(upperBody as never);
        poses[u] = moved(rest[u], swing, top);
        poses[k] = moved(poses[k], swing, top);
        near(placeVertex(skin, v, poses), moved({ position: pivot, rotation: [0, 0, 0, 1] }, swing, top).position, 1e-5, `${lower} with the whole limb swung`);
      }
      // The far ends: the wrist on the forearm's far point, the hip and shoulder joints on their pivots
      near(placeVertex(skin, indexOf(vertices, STICK[`${side}_Wrist`], [`${side}_Elbow`, `${side}_Wrist`]), rest), P[`wrist${side}`], 1e-5, `${side} wrist`);
      near(placeVertex(skin, indexOf(vertices, STICK[`${side}_Hip`], [`${side}_Hip`]), rest), P[`hip${side}`], 1e-5, `${side} hip`);
      near(placeVertex(skin, indexOf(vertices, STICK[`${side}_Shoulder`], [`${side}_Shoulder`]), rest), P[`shoulder${side}`], 1e-5, `${side} shoulder`);
    }
    near(placeVertex(skin, indexOf(vertices, STICK.Neck, ['Neck']), rest), P.neck, 1e-5, 'neck');
    // The crown at the rig's (the head's fit), the sole on its floor
    near([0, placeVertex(skin, vertices.length - 2, rest)[1], 0], [0, P.crown[1], 0], 1e-5, 'crown');
    assert.ok(Math.abs(placeVertex(skin, vertices.length - 3, rest)[1] - P.soleL[1]) < 0.01, 'sole');
  });

  test(`body mesh, ${name}: a figure moved whole moves its mesh rigidly, and the data is four weighted bodies a vertex`, () => {
    const { model } = stickModel();
    const skin = skinToBodies(model, rig);
    const q = axisAngle([0.3, -1, 0.5], 2.3);
    const shift: Vec3 = [4, -1, 2];
    const poses = rig.rest.map((p) => moved(p, q, [0, 0, 0], shift));
    const count = model.positions.length / 3;
    for (let v = 0; v < count; v++) {
      const r = moved({ position: placeVertex(skin, v, rig.rest), rotation: [0, 0, 0, 1] }, q, [0, 0, 0], shift).position;
      near(placeVertex(skin, v, poses), r, 1e-5, `vertex ${v}`);
      let total = 0;
      for (let k = 0; k < 4; k++) {
        const w = skin[v * SKIN_FLOATS + 4 * k + 3];
        assert.ok(w >= 0);
        total += w;
        const body = skin[v * SKIN_FLOATS + 16 + 4 * k + 3];
        assert.ok(Number.isInteger(body) && body >= 0 && body < rig.roles.length);
        if (w > 0) assert.ok(Math.abs(Math.hypot(...skin.subarray(v * SKIN_FLOATS + 16 + 4 * k, v * SKIN_FLOATS + 16 + 4 * k + 3)) - 1) < 1e-5, 'unit normal');
      }
      assert.ok(Math.abs(total - 1) < 1e-6, `vertex ${v}'s weights sum to 1`);
    }
  });
}

test('body mesh: the spine and neck blend two bodies; every mesh joint is driven by weights summing to 1', () => {
  const rig = capsuleRagdollRig();
  const { model, vertices } = stickModel();
  const skin = skinToBodies(model, rig);
  const v = indexOf(vertices, STICK.Spine1, ['Spine1']);
  const bodies = [0, 1].map((k) => [rig.roles[skin[v * SKIN_FLOATS + 16 + 4 * k + 3]], skin[v * SKIN_FLOATS + 4 * k + 3]]);
  assert.deepEqual(bodies.map(([r]) => r).sort(), ['pelvis', 'torso']);
  for (const [base, drivers] of Object.entries(DRIVERS)) assert.ok(Math.abs(drivers.reduce((t, [, w]) => t + w, 0) - 1) < 1e-12, base);
  assert.deepEqual(parseJoint('L_Knee'), { base: 'Knee', side: 'L' });
  assert.equal(parseJoint('Knee'), null);
  assert.equal(parseJoint('L_Spine1'), null);
  assert.equal(parseJoint('Tail'), null);
  assert.throws(() => fitBody({ ...model, joints: model.joints.map((j) => (j === 'L_Elbow' ? 'L_Elbo' : j)) }, rig), /L_Elbow/);
  assert.throws(() => skinToBodies(model, { ...rig, roles: [...rig.roles.slice(0, 10), 'pelvis'] }), /each once/);
});

test('body mesh: turnBetween takes a direction to another, opposite ones included', () => {
  for (const [a, b] of [[[0, -1, 0], [1, 0, 0]], [[0, 1, 0], [0, -1, 0]], [[1, 0, 0], [-1, 0, 0]], [[0.3, 0.4, -0.2], [0.3, 0.4, -0.2]]] as [Vec3, Vec3][]) {
    const q = turnBetween(a, b);
    const r = rotate(q, a);
    const l = Math.hypot(...a) / Math.hypot(...b);
    near(r, b.map((x) => x * l) as Vec3, 1e-12, `${a} to ${b}`);
  }
});

test('body mesh: the coarse index drops collapsed and repeated triangles and welds only within a group', () => {
  // Two strips of thin triangles, 1 cm apart, in two groups
  const positions: number[] = [];
  const index: number[] = [];
  const group: number[] = [];
  for (let strip = 0; strip < 2; strip++) {
    for (let i = 0; i <= 20; i++) for (const y of [0, 0.004]) { positions.push(i * 0.004, y, strip * 0.01); group.push(strip); }
    const o = strip * 42;
    for (let i = 0; i < 20; i++) index.push(o + 2 * i, o + 2 * i + 2, o + 2 * i + 1, o + 2 * i + 1, o + 2 * i + 2, o + 2 * i + 3);
  }
  const coarse = clusterIndex(positions, index, 0.02, group);
  assert.ok(coarse.length < index.length && coarse.length % 3 === 0);
  for (let t = 0; t < coarse.length; t += 3) {
    const [a, b, c] = [coarse[t], coarse[t + 1], coarse[t + 2]];
    assert.ok(a !== b && b !== c && a !== c, 'no collapsed triangle');
    assert.ok(group[a] === group[b] && group[b] === group[c], 'no triangle across groups');
  }
  const full = clusterIndex(positions, index, 1e-6, group);
  assert.deepEqual(Array.from(full), index, 'a cell smaller than any edge keeps every triangle');
  assert.deepEqual(Array.from(heaviestBody(new Float32Array(2 * SKIN_FLOATS).fill(3))), [3, 3]);
});

test('body mesh: figures alternate male and female by index', () => {
  assert.deepEqual([0, 1, 2, 3, 4].map(bodyModelOf), ['male', 'female', 'male', 'female', 'male']);
});
