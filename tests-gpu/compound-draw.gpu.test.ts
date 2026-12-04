// Compounds drawn and queried (STE-3343 WC-10 slice 3b) through a real World:
//   - BodyMesh draws a compound's parts of its shape as an instance each. The instances' data (body slot, the part's
//     centre, turn and size in the body's frame) placed as the vertex shader places a vertex (mirrored here in f64)
//     must put every box part's corners, sphere part's centre and capsule part's segment where the parts were given
//     to addCompound. The shader itself is not run: drawing is not browser- or render-verified here.
//   - Its instance storage grows past maxBodies for parts, and lists, tests and `parts` choose the parts drawn.
//   - querySnapshot on a settled pile of compounds answers rays as World.raycast does on the GPU.
// Bounds, fixed before the first run: placement within 1e-5 m (f32 part data); snapshot rays within 1e-4 m of the
// GPU's distance (f32 poses and f32 ray maths), the same body unless the GPU's two nearest are within 1e-3 m.

import assert from 'node:assert/strict';
import * as THREE from 'three/webgpu';
import { BodyMesh, type Body, type CompoundPart, type Quat, type Vec3, World } from '../src/lib/index.ts';
import { axisAngle, DUMBBELL_PARTS, L_PARTS, turn } from '../tests/helpers/compounds.ts';
import { gpuTest } from './device.ts';

type V = ArrayLike<number>;
const dist = (a: V, b: V) => Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);
const add = (a: V, b: V): number[] => [a[0] + b[0], a[1] + b[1], a[2] + b[2]];

/** A table: a top and four box legs. */
const TABLE: CompoundPart[] = [
  { shape: 'box', size: [1, 0.06, 0.6], position: [0, 0.5, 0] },
  ...[[-0.45, -0.25], [0.45, -0.25], [-0.45, 0.25], [0.45, 0.25]].map(([x, z]) => ({ shape: 'box', size: [0.05, 0.47, 0.05], position: [x, 0.235, z] }) as CompoundPart),
];

const load = (path: string) => import(`three/src/renderers/${path}.js`);

async function stubRenderer(device: GPUDevice): Promise<THREE.WebGPURenderer> {
  const [{ default: Backend }, { default: Attributes }, { default: Info }] = await Promise.all([load('webgpu/WebGPUBackend'), load('common/Attributes'), load('common/Info')]);
  const backend = new Backend();
  backend.device = device;
  const info = new Info();
  return { init: async () => {}, backend, _attributes: new Attributes(backend, info), info } as unknown as THREE.WebGPURenderer;
}

interface Instances { ids: Uint32Array; poses: Float32Array; count: number; capacity: number }
function instances(mesh: BodyMesh): Instances {
  const m = mesh as unknown as { ids: THREE.StorageInstancedBufferAttribute; partPoses: THREE.StorageInstancedBufferAttribute; capacity: number };
  return { ids: m.ids.array as Uint32Array, poses: m.partPoses.array as Float32Array, count: mesh.geometry.instanceCount, capacity: m.capacity };
}

/** A vertex `v` of instance k (unit geometry, before sizing) where the vertex shader puts it, for a box or sphere mesh. */
function placed(world: World, inst: Instances, k: number, v: V): number[] {
  const body = world.bodies.find((b) => b.index === inst.ids[k])!;
  const p = inst.poses.subarray(12 * k, 12 * k + 12);
  const size = p[3] > 0.5 ? [p[8], p[9], p[10]] : body.size;
  const local = add(turn([...p.subarray(4, 8)], [v[0] * size[0], v[1] * size[1], v[2] * size[2]]), p);
  return add(turn([...body.rotation], local), body.position);
}

/** The same for a capsule mesh: a unit capsule's vertex (straight part |y| <= 0.5) stretched to the part's segment. */
function placedCapsule(world: World, inst: Instances, k: number, v: V): number[] {
  const body = world.bodies.find((b) => b.index === inst.ids[k])!;
  const p = inst.poses.subarray(12 * k, 12 * k + 12);
  const size = p[3] > 0.5 ? [p[8], p[9], p[10]] : body.size;
  const diameter = size[0];
  const segment = Math.max(size[1] - diameter, 0);
  const along = Math.sign(v[1]) * (Math.min(Math.abs(v[1]), 0.5) * segment + Math.max(Math.abs(v[1]) - 0.5, 0) * diameter);
  const local = add(turn([...p.subarray(4, 8)], [v[0] * diameter, along, v[2] * diameter]), p);
  return add(turn([...body.rotation], local), body.position);
}

/** Where a part given to addCompound at `pose` puts a point of its own frame. */
const given = (part: CompoundPart, pose: { position: number[]; rotation: number[] }, v: number[]) =>
  add(pose.position, turn(pose.rotation, add(part.position ?? [0, 0, 0], turn(part.rotation ?? [0, 0, 0, 1], v))));

const CORNERS = Array.from({ length: 8 }, (_, k) => [k & 1 ? 0.5 : -0.5, k & 2 ? 0.5 : -0.5, k & 4 ? 0.5 : -0.5]);

gpuTest('BodyMesh draws each compound part of its shape where addCompound put it, growing its storage past maxBodies', async (device) => {
  const world = await World.create({ renderer: await stubRenderer(device), maxBodies: 4 });
  try {
    const box = world.addBox({ size: [1, 2, 3], position: [5, 1, 0] })!;
    const poses = [
      { position: [0, 1, 0], rotation: axisAngle([1, 2, 3], 0.7) },
      { position: [2, 0.5, -1], rotation: axisAngle([0, 1, 0], 2.1) },
      { position: [-2, 2, 1], rotation: axisAngle([1, 0, 1], -1.2) },
    ];
    const kinds = [L_PARTS, TABLE, DUMBBELL_PARTS];
    const compounds = kinds.map((parts, k) => world.addCompound({ parts, position: poses[k].position as Vec3, rotation: poses[k].rotation as Quat, density: 400 })!);
    const boxes = new BodyMesh(world);
    const spheres = new BodyMesh(world, { bodies: 'sphere' });
    const capsules = new BodyMesh(world, { bodies: 'capsule' });
    for (const m of [boxes, spheres, capsules]) m.refresh();
    const b = instances(boxes);
    // 1 box + 2 L parts + 5 table parts: past maxBodies (4), so the storage grew
    assert.equal(b.count, 8);
    assert.ok(b.capacity >= 8, `capacity ${b.capacity}`);
    assert.deepEqual([...b.ids.slice(0, 8)], [box.index, ...[0, 0].map(() => compounds[0].index), ...[0, 0, 0, 0, 0].map(() => compounds[1].index)]);
    // The plain box: the identity part, its own size
    let worst = 0;
    for (const c of CORNERS) worst = Math.max(worst, dist(placed(world, b, 0, c), add(box.position, [c[0], 2 * c[1], 3 * c[2]])));
    // Each box part: its 8 corners where the part's own corners were given (as a set: the principal frame may turn a part)
    let k = 1;
    for (const [n, parts] of kinds.entries()) {
      for (const part of parts) {
        if (part.shape !== 'box') continue;
        const want = CORNERS.map((c) => given(part, poses[n], [c[0] * part.size[0], c[1] * part.size[1], c[2] * part.size[2]]));
        for (const c of CORNERS) {
          const got = placed(world, b, k, c);
          worst = Math.max(worst, Math.min(...want.map((w) => dist(w, got))));
        }
        k++;
      }
    }
    const s = instances(spheres);
    assert.equal(s.count, 2);
    for (let i = 0; i < 2; i++) {
      const part = DUMBBELL_PARTS[i] as Extract<CompoundPart, { shape: 'sphere' }>;
      worst = Math.max(worst, dist(placed(world, s, i, [0, 0, 0]), given(part, poses[2], [0, 0, 0])));
      // Radius: a unit sphere's top at the part's radius from its centre
      assert.ok(Math.abs(dist(placed(world, s, i, [0, 0.5, 0]), placed(world, s, i, [0, 0, 0])) - part.radius) < 1e-6);
    }
    const c = instances(capsules);
    assert.equal(c.count, 1);
    const bar = DUMBBELL_PARTS[2] as Extract<CompoundPart, { shape: 'capsule' }>;
    // The unit capsule's cap tips (y ±1) at the segment's ends plus the radius; its rim at the radius
    for (const sign of [1, -1]) worst = Math.max(worst, dist(placedCapsule(world, c, 0, [0, sign, 0]), given(bar, poses[2], [0, sign * (bar.halfLength + bar.radius), 0])));
    worst = Math.max(worst, dist(placedCapsule(world, c, 0, [0.5, 0.5, 0]), given(bar, poses[2], [bar.radius, bar.halfLength, 0])));
    console.log(`BodyMesh compound placement: worst ${worst.toExponential(2)} m`);
    assert.ok(worst < 1e-5, `placement off by ${worst}`);

    // A removed compound's parts go; the storage keeps its size
    compounds[1].remove();
    boxes.refresh();
    assert.equal(instances(boxes).count, 3);
    assert.ok(instances(boxes).capacity >= 8);

    // Lists and tests draw the parts named by `parts` (box by default); a shape mesh may not name another shape
    const bars = new BodyMesh(world, { bodies: [compounds[2]], parts: 'capsule' });
    bars.refresh();
    assert.equal(instances(bars).count, 1);
    const balls = new BodyMesh(world, { bodies: (body: Body) => body.shape === 'compound', parts: 'sphere' });
    balls.refresh();
    assert.equal(instances(balls).count, 2);
    const listed = new BodyMesh(world, { bodies: [box, compounds[0]] });
    listed.refresh();
    assert.equal(instances(listed).count, 3);
    assert.throws(() => new BodyMesh(world, { bodies: 'sphere', parts: 'box' }), /parts is for a list or test/);
    assert.throws(() => new BodyMesh(world, { bodies: [box], parts: 'hull' as 'box' }), /parts is 'box', 'sphere' or 'capsule'/);
    for (const m of [boxes, spheres, capsules, bars, balls, listed]) m.geometry.dispose();
  } finally {
    world.destroy();
  }
});

gpuTest('querySnapshot on a settled pile of compounds answers rays as World.raycast does', async (device) => {
  const world = await World.create({ device, maxBodies: 128 });
  try {
    world.addBox({ size: [12, 1, 12], position: [0, -0.5, 0], fixed: true });
    let seed = 5;
    const rand = () => ((seed = (Math.imul(seed, 1103515245) + 12345) >>> 0) / 2 ** 32);
    const compounds: Body[] = [];
    for (let k = 0; k < 96; k++) {
      const position: Vec3 = [(k % 8) - 3.5 + (rand() - 0.5) * 0.2, 0.8 + Math.floor(k / 64) * 1.2, (Math.floor(k / 8) % 8) - 3.5 + (rand() - 0.5) * 0.2];
      const rotation = axisAngle([rand() - 0.5, rand() - 0.5, rand() - 0.5], rand() * Math.PI) as Quat;
      compounds.push(world.addCompound({ parts: [...[L_PARTS, DUMBBELL_PARTS, TABLE][k % 3]], position, rotation, density: 500 })!);
    }
    for (let k = 0; k < 120; k++) world.step();
    const snap = await world.querySnapshot();
    assert.equal(snap.bodyCount, 97);
    // Down onto the compounds as read (the snapshot's poses), from 4 m up, slightly slanted
    const rays = Array.from({ length: 400 }, (_, i) => {
      const p = compounds[i % compounds.length].position;
      return { origin: [p[0] + (rand() - 0.5) * 0.4, 4, p[2] + (rand() - 0.5) * 0.4] as Vec3, direction: [(rand() - 0.5) * 0.2, -1, (rand() - 0.5) * 0.2] as Vec3 };
    });
    const gpu = await world.raycasts(rays);
    let compared = 0;
    let onCompounds = 0;
    let worst = 0;
    let ties = 0;
    for (const [i, ray] of rays.entries()) {
      const g = gpu[i];
      const c = snap.raycast(ray);
      assert.equal(c === null, g === null, `ray ${i}: hit or miss`);
      if (!c || !g) continue;
      compared++;
      worst = Math.max(worst, Math.abs(c.distance - g.distance));
      if (c.body !== g.body) {
        // Allowed only where another body is within 1e-3 of the GPU's hit along the ray
        const other = snap.raycastAll(ray).hits;
        assert.ok(other.length > 1 && other[1].distance - other[0].distance < 1e-3, `ray ${i}: ${c.bodyId} vs ${g.body?.id}`);
        ties++;
      }
      if (c.body.shape === 'compound') {
        onCompounds++;
        assert.ok(Number.isInteger(c.subshape) && c.subshape! >= 0 && c.subshape! < c.body.compound!.shape.children.length);
      } else assert.equal(c.subshape, undefined);
    }
    console.log(`snapshot vs GPU rays: ${compared} compared, ${onCompounds} on compounds, worst ${worst.toExponential(2)} m, ${ties} ties`);
    assert.ok(worst < 1e-4, `distance off by ${worst}`);
    assert.ok(onCompounds > 200, `${onCompounds} rays on compounds`);
    snap.dispose();
  } finally {
    world.destroy();
  }
});
