// Static triangle meshes on the GPU (STE-3343 WC-4, docs/WORLD_COLLIDERS_DESIGN.md §9.2), through World.addStaticMesh:
//   - case 2: sphere-triangle contacts (normal, depth, point; face, edge and vertex regions, active and inactive
//     features, one-sided thickness) against an f64 oracle written here over every triangle (no BVH);
//   - case 3: no ghost collisions (rolling and sliding over seams, against the same floor as one box), resting,
//     rolling down a triangulated ramp, settling in a triangulated bowl, a particle sheet draped on a mesh;
//   - case 4: thousands of spheres poured into a closed room of 10k+ triangles, against box walls (since 2026-12-05,
//     STE-3756, both rooms are held at once and their step times measured in alternating blocks: timed one after the
//     other, the gate's other test files ran beside one room and not the other, docs/FINDINGS.md);
//   - case 5: one-sided and doubleSided;
//   - case 6: rays against meshRayClosest (the cook's CPU ray).
// Test meshes are generated in code (tests/helpers/meshes.ts). Bounds are stated before measuring and are for
// the M4 Max only (docs/FINDINGS.md "Static meshes").

import assert from 'node:assert/strict';
import { cookTriangleMesh, meshRayClosest, type CookedMesh } from '../src/queries/mesh-cook.ts';
import { PHASES, type StepProfile } from '../src/avbd3d/gpu/solver.ts';
import { type Body, type Quat, type Vec3, World } from '../src/lib/index.ts';
import { gridMesh, random, roomMesh, roughSphereMesh, terrainMesh, type GeneratedMesh } from '../tests/helpers/meshes.ts';
import { gpuTest } from './device.ts';

type V = ArrayLike<number>;
const sub = (a: V, b: V): Vec3 => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const add = (a: V, b: V): Vec3 => [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
const scale = (a: V, s: number): Vec3 => [a[0] * s, a[1] * s, a[2] * s];
const dot = (a: V, b: V) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const cross = (a: V, b: V): Vec3 => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const norm = (a: V) => Math.hypot(a[0], a[1], a[2]);
const unit = (a: V): Vec3 => scale(a, 1 / norm(a));
const angle = (a: V, b: V) => Math.acos(Math.min(1, Math.max(-1, dot(a, b) / (norm(a) * norm(b)))));
/** v turned by unit quaternion q (x, y, z, w), and by its inverse. */
const turn = (q: V, v: V): Vec3 => {
  const t = scale(cross(q, v), 2);
  return add(add(v, scale(t, q[3])), cross(q, t));
};
const unturn = (q: V, v: V): Vec3 => turn([-q[0], -q[1], -q[2], q[3]], v);
const axisAngle = (axis: V, a: number): Quat => {
  const u = unit(axis);
  return [u[0] * Math.sin(a / 2), u[1] * Math.sin(a / 2), u[2] * Math.sin(a / 2), Math.cos(a / 2)];
};
const MARGIN = 0.01;
const steps = (world: World, n: number) => {
  for (let k = 0; k < n; k++) world.step();
};
/**
 * `n` steps, waiting for the GPU every 10: the World's counters readback (every 10 steps) then lands and contact
 * storage grows as the pour needs it, instead of holding steps until the next read (STE-3746)
 */
const stepsWaiting = async (world: World, n: number) => {
  for (let k = 1; k <= n; k++) {
    world.step();
    if (k % 10 === 0) await world.device.queue.onSubmittedWorkDone();
  }
};

// --- The oracle (f64): a sphere against every triangle, by the rules of WORLD_COLLIDERS_DESIGN §1.3-§1.5 -----------

const FACE = 1, EDGE_0 = 2, VERTEX_0 = 5;
interface OracleHit { key: number; n: Vec3; depth: number; onTri: Vec3 }

/** Closest point of triangle abc to p and its region (Ericson 5.1.5, written out again here in f64). */
function closest(p: V, a: V, b: V, c: V): [Vec3, number] {
  const ab = sub(b, a), ac = sub(c, a), ap = sub(p, a);
  const d1 = dot(ab, ap), d2 = dot(ac, ap);
  if (d1 <= 0 && d2 <= 0) return [[a[0], a[1], a[2]], VERTEX_0];
  const bp = sub(p, b);
  const d3 = dot(ab, bp), d4 = dot(ac, bp);
  if (d3 >= 0 && d4 <= d3) return [[b[0], b[1], b[2]], VERTEX_0 + 1];
  const vc = d1 * d4 - d3 * d2;
  if (vc <= 0 && d1 >= 0 && d3 <= 0) return [add(a, scale(ab, d1 / (d1 - d3))), EDGE_0];
  const cp = sub(p, c);
  const d5 = dot(ab, cp), d6 = dot(ac, cp);
  if (d6 >= 0 && d5 <= d6) return [[c[0], c[1], c[2]], VERTEX_0 + 2];
  const vb = d5 * d2 - d1 * d6;
  if (vb <= 0 && d2 >= 0 && d6 <= 0) return [add(a, scale(ac, d2 / (d2 - d6))), EDGE_0 + 2];
  const va = d3 * d6 - d5 * d4;
  if (va <= 0 && d4 - d3 >= 0 && d5 - d6 >= 0) return [add(b, scale(sub(c, b), (d4 - d3) / (d4 - d3 + (d5 - d6)))), EDGE_0 + 1];
  const den = 1 / (va + vb + vc);
  return [add(a, add(scale(ab, vb * den), scale(ac, vc * den))), FACE];
}

/** Every triangle the sphere (mesh-local centre p, radius r) touches, as geometryContacts would find it. */
function oracle(mesh: CookedMesh, p: V, r: number): OracleHit[] {
  const out: OracleHit[] = [];
  const v = (i: number): Vec3 => [mesh.vertices[4 * i], mesh.vertices[4 * i + 1], mesh.vertices[4 * i + 2]];
  const thickness = Math.min(r, 0.1);
  for (let t = 0; t < mesh.triangleCount; t++) {
    const flags = mesh.triangles[4 * t + 3];
    const a = v(mesh.triangles[4 * t]), b = v(mesh.triangles[4 * t + 1]), c = v(mesh.triangles[4 * t + 2]);
    let nf = unit(cross(sub(b, a), sub(c, a)));
    let s = dot(sub(p, a), nf);
    if ((mesh.doubleSided || flags & 64) && s < 0) { nf = scale(nf, -1); s = -s; }
    if (s < -thickness || s > r) continue;
    const [q, feature] = closest(p, a, b, c);
    const d = sub(p, q);
    const dist = norm(d);
    if (dist > r) continue;
    const active = feature >= VERTEX_0 ? (flags & (8 << (feature - VERTEX_0))) !== 0 : feature >= EDGE_0 ? (flags & (1 << (feature - EDGE_0))) !== 0 : false;
    const key = (t << 5) | feature;
    if (!active || dist <= 1e-6 * r) out.push({ key, n: nf, depth: r - s, onTri: sub(p, scale(nf, s)) });
    else out.push({ key, n: scale(d, 1 / dist), depth: r - dist, onTri: q });
  }
  return out;
}

interface Placed { mesh: CookedMesh; body: Body; q: Quat; origin: Vec3 }

/** A mesh added at `position`, turned by `rotation`, with its cook (the same input and options) for the oracle. */
function place(world: World, g: GeneratedMesh, position: Vec3, rotation: Quat, options: { doubleSided?: boolean; friction?: number; group?: number; collidesWith?: number } = {}): Placed {
  const mesh = cookTriangleMesh(g, { doubleSided: options.doubleSided ?? false });
  const body = world.addStaticMesh(g, { position, rotation, ...options })!;
  // The body is at the box centre: mesh-local x is turn⁻¹(x - origin)
  return { mesh, body, q: rotation, origin: add(position, turn(rotation, mesh.center)) };
}

gpuTest('case 2: sphere-triangle contacts agree with an f64 oracle on 2,000 random spheres (face, edge and vertex regions)', async (device) => {
  // A bumpy patch (active convex creases, inactive flat and concave ones, an active boundary), turned and moved
  const g = terrainMesh(200, 4, 0.4, 3);
  const world = await World.create({ device, maxBodies: 2048, gravity: [0, 0, 0], iterations: 0 });
  try {
    const placed = place(world, g, [1.5, -0.5, 2], axisAngle([1, 0, 1], 0.35), { group: 1 });
    const { mesh, q, origin } = placed;
    const rand = random(17);
    const v = (i: number): Vec3 => [mesh.vertices[4 * i], mesh.vertices[4 * i + 1], mesh.vertices[4 * i + 2]];
    const spheres: { body: Body; local: Vec3; r: number }[] = [];
    for (let k = 0; k < 2000; k++) {
      const t = Math.floor(rand() * mesh.triangleCount);
      const [a, b, c] = [0, 1, 2].map((i) => v(mesh.triangles[4 * t + i]));
      // A third on the face, a third on an edge, a third at a corner
      let u = rand(), w = rand();
      if (u + w > 1) [u, w] = [1 - u, 1 - w];
      const kind = k % 3;
      if (kind === 1) w = 0;
      if (kind === 2) [u, w] = [[0, 0], [1, 0], [0, 1]][Math.floor(rand() * 3)];
      const onTri = add(a, add(scale(sub(b, a), u), scale(sub(c, a), w)));
      const nf = unit(cross(sub(b, a), sub(c, a)));
      const r = 0.05 + rand() * 0.25;
      const dir = unit(add(scale(nf, 1.5 * rand() - 0.3), [rand() - 0.5, rand() - 0.5, rand() - 0.5]));
      const local = add(onTri, scale(dir, r * (1.6 * rand() - 0.4)));
      const world_ = add(origin, turn(q, local));
      // Spheres collide with the mesh only (group 2 meets group 1)
      const body = world.addSphere({ radius: r, position: world_, group: 2, collidesWith: 1 })!;
      // The oracle from the f32 position the GPU has
      const f = Float32Array.from(world_);
      spheres.push({ body, local: unturn(q, sub(f, Float32Array.from(origin))), r });
    }
    // Grow storage until a step fits (the first ones overflow the initial staging and contact storage)
    for (let k = 0; k < 6; k++) {
      world.step();
      const c = await world.solver.readCounters();
      if (c.overflow === 0 && k > 0) break;
      world.solver.adapt(c);
    }
    const counters = await world.solver.readCounters();
    assert.equal(counters.overflow, 0, 'no overflow');
    const contacts = await world.solver.readContactList();
    const stats = { spheres: 0, touching: 0, contacts: 0, matched: 0, borderline: 0, featureMismatch: 0, normal: 0, depth: 0, point: 0, deepest: 0, manifolds: [0, 0, 0, 0, 0], truncated: counters.geometryTruncated };
    const byBody = new Map<number, typeof contacts>();
    for (const c of contacts) {
      assert.equal(c.b, placed.body.index, 'the mesh is body b (the lower slot)');
      assert.ok(c.rolling, 'mesh contacts roll (anchors not pinned)');
      byBody.set(c.a, [...(byBody.get(c.a) ?? []), c]);
    }
    for (const s of spheres) {
      stats.spheres++;
      const hits = oracle(mesh, s.local, s.r);
      const mine = byBody.get(s.body.index) ?? [];
      const deepestOracle = Math.max(-Infinity, ...hits.map((h) => h.depth));
      // GPU depth and points, mesh-local; xA on the sphere (body a), xB on the mesh
      const gpu = mine.map((c) => {
        const xA = add(s.body.position, c.rA);
        const xB = add(Float32Array.from(origin), turn(Float32Array.from(q), c.rB));
        return { key: c.feature, n: unturn(q, c.normal), depth: -dot(c.normal, sub(xA, xB)), onTri: unturn(q, sub(xB, Float32Array.from(origin))) };
      });
      const deepestGpu = Math.max(-Infinity, ...gpu.map((h) => h.depth));
      stats.manifolds[Math.min(4, new Set(mine.map((c) => c.normal.join())).size)]++;
      if (deepestOracle > 1e-4) {
        stats.touching++;
        assert.ok(gpu.length > 0, `sphere ${s.body.index}: the oracle touches (depth ${deepestOracle}), the GPU does not`);
        stats.deepest = Math.max(stats.deepest, Math.abs(deepestGpu - deepestOracle));
      } else if (hits.length === 0) {
        assert.ok(gpu.every((h) => h.depth < 1e-4), `sphere ${s.body.index}: GPU contacts ${gpu.map((h) => h.depth)} where the oracle has none`);
      }
      for (const h of gpu) {
        stats.contacts++;
        const o = hits.find((x) => x.key === h.key);
        if (!o) {
          // f32 near a region's boundary: a neighbouring feature of the same triangle, or a graze
          if (h.depth < 1e-4) stats.borderline++;
          else {
            stats.featureMismatch++;
            assert.ok(hits.some((x) => x.key >> 5 === h.key >> 5 && angle(x.n, h.n) < 1e-2), `sphere ${s.body.index}: GPU feature ${h.key & 31} of triangle ${h.key >> 5} (depth ${h.depth}) is not the oracle's: ${hits.map((x) => `${x.key >> 5}:${x.key & 31}`)}`);
          }
          continue;
        }
        stats.matched++;
        stats.normal = Math.max(stats.normal, angle(h.n, o.n));
        stats.depth = Math.max(stats.depth, Math.abs(h.depth - o.depth));
        stats.point = Math.max(stats.point, norm(sub(h.onTri, o.onTri)));
      }
    }
    console.log(`case 2 (sphere-triangle against the oracle): ${JSON.stringify(stats)}`);
    // Bounds stated before measuring (f32 at a few metres from the origin): normal 1e-3 rad, depth and point
    // 2e-5 m, the deepest contact 2e-5 m from the oracle's, other features than the oracle's at most 1%
    assert.ok(stats.touching > 1000, `${stats.touching} touching spheres`);
    assert.ok(stats.normal < 1e-3, `normal ${stats.normal} rad`);
    assert.ok(stats.depth < 2e-5, `depth ${stats.depth} m`);
    assert.ok(stats.point < 2e-5, `point ${stats.point} m`);
    assert.ok(stats.deepest < 2e-5, `deepest ${stats.deepest} m`);
    assert.ok(stats.featureMismatch <= 0.01 * stats.matched, `${stats.featureMismatch} feature mismatches`);
  } finally {
    world.destroy();
  }
});

// --- Case 3: no ghost collisions, resting, ramp, bowl, sheet ---------------------------------------------------

/** One sphere's run over a floor at y = 0: height and speed every 5 steps. */
async function run(floor: 'mesh' | 'box', device: GPUDevice, velocity: Vec3, angularVelocity: Vec3, stepsTotal: number) {
  const world = await World.create({ device, maxBodies: 4 });
  try {
    // 20 m × 6 m: 0.5 m cells, every other split flipped (seams along x, z and both diagonals)
    if (floor === 'mesh') world.addStaticMesh(gridMesh(40, 12, 0.5, () => 0, true), { friction: 0.5 });
    else world.addBox({ size: [20, 1, 6], position: [0, -0.5, 0], fixed: true, friction: 0.5 });
    const r = 0.25;
    const ball = world.addSphere({ radius: r, position: [-8, r - MARGIN, -2], velocity, angularVelocity, friction: 0.5 })!;
    const trace: { y: number; speed: number; vy: number; x: number }[] = [];
    for (let k = 0; k < stepsTotal; k += 5) {
      steps(world, 5);
      await world.read();
      trace.push({ y: ball.position[1], speed: norm(ball.velocity), vy: ball.velocity[1], x: ball.position[0] });
    }
    return trace;
  } finally {
    world.destroy();
  }
}

gpuTest('case 3: a sphere rolling and sliding over a triangulated floor keeps the height and speed it has on one box (no ghost collisions)', async (device) => {
  const runs: [string, Vec3, Vec3][] = [
    ['sliding along x', [4, 0, 0], [0, 0, 0]],
    ['rolling along x', [4, 0, 0], [0, 0, -4 / 0.25]],
    ['sliding diagonally', [3, 0, 1], [0, 0, 0]],
    ['rolling diagonally', [3, 0, 1], [1 / 0.25, 0, -3 / 0.25]],
  ];
  for (const [name, velocity, spin] of runs) {
    const mesh = await run('mesh', device, velocity, spin, 240);
    const box = await run('box', device, velocity, spin, 240);
    let height = 0, speed = 0, vy = 0, x = 0;
    for (let i = 0; i < mesh.length; i++) {
      height = Math.max(height, Math.abs(mesh[i].y - box[i].y));
      speed = Math.max(speed, Math.abs(mesh[i].speed - box[i].speed));
      vy = Math.max(vy, Math.abs(mesh[i].vy));
      x = Math.max(x, Math.abs(mesh[i].x - box[i].x));
    }
    console.log(`case 3, ${name} over seams for 4 s: height within ${height.toExponential(2)} m of the box floor's, speed within ${speed.toExponential(2)} m/s, |vy| at most ${vy.toExponential(2)} m/s, x within ${x.toExponential(2)} m; final speed ${mesh[mesh.length - 1].speed.toFixed(4)} (box ${box[box.length - 1].speed.toFixed(4)})`);
    // Bounds stated before measuring: height 1e-3 m, speed 1e-2 m/s, vertical speed 2e-2 m/s
    assert.ok(height < 1e-3, `${name}: height ${height}`);
    assert.ok(speed < 1e-2, `${name}: speed ${speed}`);
    assert.ok(vy < 2e-2, `${name}: vertical speed ${vy}`);
  }
});

gpuTest('case 3: spheres rest on a mesh as on a box, and roll down a triangulated ramp at 5/7 g sin θ', async (device) => {
  const world = await World.create({ device, maxBodies: 8 });
  try {
    const theta = (10 * Math.PI) / 180;
    // The ramp: a flat grid turned about z, so its normal is (sin θ, cos θ, 0) and downhill is +x
    const q = axisAngle([0, 0, 1], -theta);
    world.addStaticMesh(gridMesh(40, 6, 1, () => 0, true), { rotation: q, friction: 0.8 });
    const n = [Math.sin(theta), Math.cos(theta), 0];
    const down = [Math.cos(theta), -Math.sin(theta), 0];
    const r = 0.2;
    const start = add(scale(n, r - MARGIN), scale(down, -10));
    const ball = world.addSphere({ radius: r, position: start, friction: 0.8 })!;
    // The same ramp as one box, 40 m away along z, for comparison
    world.addBox({ size: [40, 1, 6], position: add(scale(n, -0.5), [0, 0, 40]), rotation: q, fixed: true, friction: 0.8 });
    const twin = world.addSphere({ radius: r, position: add(start, [0, 0, 40]), friction: 0.8 })!;
    // And a resting one on a flat floor of the same mesh kind, below
    world.addStaticMesh(gridMesh(8, 8, 1), { position: [0, -20, 0] });
    const rest = world.addSphere({ radius: 0.25, position: [0.3, -20 + 0.25 - MARGIN, 0.2] })!;
    const T = 2;
    steps(world, T * 60);
    await world.read();
    const a = (5 / 7) * 9.81 * Math.sin(theta);
    const travelled = dot(sub(ball.position, start), down);
    const v = dot(ball.velocity, down);
    const spin = norm(ball.angularVelocity);
    const twinTravelled = dot(sub(twin.position, add(start, [0, 0, 40])), down);
    const twinV = dot(twin.velocity, down);
    console.log(`case 3 ramp: rolled ${travelled.toFixed(4)} m in ${T} s (rolling ${(0.5 * a * T * T).toFixed(4)}); v ${v.toFixed(4)} (rolling ${(a * T).toFixed(4)}), ω r / v ${(spin * r / v).toFixed(4)}; on the box ramp ${twinTravelled.toFixed(4)} m, v ${twinV.toFixed(4)}; resting at y ${(rest.position[1] + 20).toFixed(5)} (expected ${0.25 - MARGIN}), |v| ${norm(rest.velocity).toExponential(2)}`);
    // Bounds stated before measuring: 5% (the capsule ramp's), resting within 1e-3 m and 1e-2 m/s
    assert.ok(Math.abs(travelled / (0.5 * a * T * T) - 1) < 0.05, `travelled ${travelled}`);
    assert.ok(Math.abs(v / (a * T) - 1) < 0.05, `speed ${v}`);
    assert.ok(Math.abs((spin * r) / v - 1) < 0.05, 'rolls without slipping');
    assert.ok(Math.abs(rest.position[1] + 20 - (0.25 - MARGIN)) < 1e-3, `resting height ${rest.position[1] + 20}`);
    assert.ok(norm(rest.velocity) < 1e-2, `at rest, ${rest.velocity}`);
  } finally {
    world.destroy();
  }
});

gpuTest('case 3: spheres settle in a triangulated bowl, and a particle sheet drapes over a mesh sphere without passing through', async (device) => {
  const world = await World.create({ device, maxBodies: 8, maxParticles: 400 });
  try {
    // A bowl y = 0.25 (x² + z²) over 6 m × 6 m in 0.2 m cells (1,800 triangles)
    world.addStaticMesh(gridMesh(30, 30, 0.2, (x, z) => 0.25 * (x * x + z * z), true), { friction: 0.6 });
    const balls = [[1.5, 1.2, 0], [-1, 1.5, 1], [0.3, 2, -1.4]].map((p) => world.addSphere({ radius: 0.2, position: p as Vec3, friction: 0.6 })!);
    // A rough sphere of radius 1 at (8, 1, 0), and a 20 × 20 sheet (0.1 m spacing) dropped on it from 0.3 m above
    const R = 1;
    world.addStaticMesh(roughSphereMesh(24, 48, R, 0, 2), { position: [8, 1, 0] });
    const positions: number[] = [];
    for (let j = 0; j < 20; j++) for (let i = 0; i < 20; i++) positions.push(8 + (i - 9.5) * 0.1, 1 + R + 0.3, (j - 9.5) * 0.1);
    const sheet = world.addParticles({ positions, mass: 0.01, radius: 0.03, friction: 0.5 })!;
    const pairs: [number, number][] = [];
    for (let j = 0; j < 20; j++) for (let i = 0; i < 20; i++) {
      if (i < 19) pairs.push([20 * j + i, 20 * j + i + 1]);
      if (j < 19) pairs.push([20 * j + i, 20 * j + i + 20]);
    }
    world.addDistanceConstraints(sheet, pairs, { stiffness: 'hard' });
    let inside = Infinity;
    for (let k = 0; k < 10; k++) {
      steps(world, 60);
      await world.read();
      const ps = sheet.positions;
      for (let i = 0; i < 400; i++) inside = Math.min(inside, norm(sub([ps[3 * i], ps[3 * i + 1], ps[3 * i + 2]], [8, 1, 0])) - R);
    }
    const ps = sheet.positions;
    const top = norm(sub([ps[3 * 210], ps[3 * 210 + 1], ps[3 * 210 + 2]], [8, 1, 0])) - R;
    const lowest = Math.min(...Array.from({ length: 400 }, (_, i) => ps[3 * i + 1]));
    const bowl = balls.map((b) => ({ r: Math.hypot(b.position[0], b.position[2]), y: b.position[1], v: norm(b.velocity) }));
    console.log(`case 3 bowl after 10 s: ${bowl.map((b) => `r ${b.r.toFixed(3)} y ${b.y.toFixed(3)} |v| ${b.v.toExponential(2)}`).join('; ')}`);
    console.log(`case 3 sheet: closest any particle came to the mesh sphere's centre ${(inside + R).toFixed(4)} m (radius ${R}, particle 0.03), the centre one rests ${top.toFixed(4)} m out, the lowest particle at y ${lowest.toFixed(3)}`);
    // Bounds stated before measuring: the balls end within 0.5 m of the bottom (three balls of 0.2 m touch
    // each other there), below 0.2 m/s; no particle centre ever inside the mesh sphere (the polygon's faces
    // lie inside its radius by 1 - cos(π/24), 0.9%: 9 mm); the sheet drapes: its lowest particle well below
    // the 2.33 m it would lie at flat. (First written as "below the sphere's centre", which a 1.9 m sheet on
    // a 1 m sphere cannot reach: its edge lies 0.95 rad round, at 1.58 m. Corrected, not loosened.)
    for (const b of bowl) {
      assert.ok(b.r < 0.5 && b.v < 0.2, `a bowl ball at r ${b.r}, |v| ${b.v}`);
    }
    assert.ok(inside > -0.012, `a particle came ${-inside} m inside the mesh sphere`);
    assert.ok(Math.abs(top - 0.03 + MARGIN) < 0.02, `the centre particle rests ${top} m from the surface`);
    assert.ok(lowest < 1.6, `the sheet drapes (lowest y ${lowest})`);
  } finally {
    world.destroy();
  }
});

// --- Case 4: scale ------------------------------------------------------------------------------------------

async function pour(device: GPUDevice, walls: 'mesh' | 'box') {
  const N = 4096;
  const world = await World.create({ device, maxBodies: N + 8 });
  try {
    const half = 4;
    if (walls === 'mesh') world.addStaticMesh(roomMesh([2 * half, 2 * half, 2 * half], 30), { friction: 0.4 });
    else {
      for (const a of [0, 1, 2]) for (const s of [-1, 1]) {
        const size: Vec3 = [2 * half + 2, 2 * half + 2, 2 * half + 2];
        size[a] = 1;
        const position: Vec3 = [0, 0, 0];
        position[a] = s * (half + 0.5);
        world.addBox({ size, position, fixed: true, friction: 0.4 });
      }
    }
    const balls: Body[] = [];
    const rand = random(29);
    for (let k = 0; k < N; k++) {
      const i = k % 16, j = Math.floor(k / 16) % 16, l = Math.floor(k / 256);
      balls.push(world.addSphere({ radius: 0.1, position: [-1.9 + 0.25 * i + 0.02 * rand(), -1.9 + 0.35 * l, -1.9 + 0.25 * j + 0.02 * rand()], velocity: [3 * (rand() - 0.5), -2, 3 * (rand() - 0.5)], friction: 0.4 })!);
    }
    // Lost (escaped or tunnelled): not finite, a centre past a wall's plane by more than the one-sided
    // thickness (min(r, 10 cm): a mesh lets it go there) at any read, or past the plane at the end. Crossed:
    // a centre past the plane at some read (pile compression, see below). Then how deep the deepest sphere
    // is past its resting line (radius less the contact margin) at the end
    const lost = new Set<Body>();
    const crossed = new Set<Body>();
    let crossing = 0;
    let worst = 0;
    // Until 2026-12-04 these 100-step blocks never waited, so storage grew only at each read: the mesh room held 51 of
    // its 1,100 steps and the box walls 347 (STE-3746), and "at 15 s" was up to 0.85 s and 5.8 s short of simulated
    // time there. Now they wait every 10 steps
    const reads = 9;
    for (let k = 0; k < reads; k++) {
      await stepsWaiting(world, 100);
      await world.read();
      worst = 0;
      for (const b of balls) {
        const out = Math.max(...b.position.map((x) => Math.abs(x)));
        if (!(out < half + 0.1) || (k === reads - 1 && out >= half)) lost.add(b);
        if (out >= half) crossed.add(b);
        crossing = Math.max(crossing, out - half);
        worst = Math.max(worst, out - (half - 0.1 + MARGIN));
      }
    }
    // The World is kept: its step time is measured beside the other room's (wallStepMs, gpuStepMs) and its counters
    // read after them
    return { world, lost: lost.size, crossed: crossed.size, crossing, worst };
  } catch (error) {
    world.destroy();
    throw error;
  }
}

/**
 * Each World's step time once settled, its steps timed in turn with the other's so that other work on a shared GPU
 * falls on both alike (STE-3756): 20 blocks of 10 steps each, alternating (200 steps a World, as the single timed run
 * before them), wall clock to `onSubmittedWorkDone`, the median block's ms a step: the bound's. Then, after the counters
 * are read, with timestamp queries: 20 single steps each, alternating, the median GPU time a step (the sum of its
 * phases, each from its pass's start to its end; tests-gpu/box-hull-mesh.gpu.test.ts' gpuStepMs), printed only; null
 * without them.
 */
async function wallStepMs(device: GPUDevice, worlds: World[]): Promise<number[]> {
  const samples = worlds.map(() => [] as number[]);
  for (let k = 0; k < 20; k++) {
    for (const [i, world] of worlds.entries()) {
      await device.queue.onSubmittedWorkDone();
      const t0 = performance.now();
      steps(world, 10);
      await device.queue.onSubmittedWorkDone();
      samples[i].push((performance.now() - t0) / 10);
    }
  }
  return samples.map((s) => [...s].sort((a, b) => a - b)[s.length >> 1]);
}
async function gpuStepMs(device: GPUDevice, worlds: World[]): Promise<number[] | null> {
  if (!device.features.has('timestamp-query')) return null;
  const samples = worlds.map(() => [] as number[]);
  for (let k = 0; k < 20; k++) {
    for (const [i, world] of worlds.entries()) {
      let got: StepProfile | null = null;
      world.solver.profileNextStep((profile) => (got = profile));
      world.step();
      await device.queue.onSubmittedWorkDone();
      for (let wait = 0; !got && wait < 1000; wait++) await new Promise((r) => setTimeout(r, 1));
      assert.ok(got, 'the step was profiled');
      samples[i].push(PHASES.reduce((sum, phase) => sum + got![phase], 0));
    }
  }
  return samples.map((s) => [...s].sort((a, b) => a - b)[s.length >> 1]);
}

gpuTest('case 4: 4,096 spheres poured into a closed room of 10,800 triangles stay in, without overflow, against box walls', async (device) => {
  const meshPour = await pour(device, 'mesh');
  const boxPour = await pour(device, 'box').catch((error) => (meshPour.world.destroy(), Promise.reject(error)));
  const worlds = [meshPour.world, boxPour.world];
  let wall: number[], gpu: number[] | null;
  let counters: Awaited<ReturnType<World['solver']['readCounters']>>[], storage: Awaited<ReturnType<World['readContactStorage']>>[];
  try {
    wall = await wallStepMs(device, worlds);
    counters = await Promise.all(worlds.map((w) => w.solver.readCounters()));
    storage = await Promise.all(worlds.map((w) => w.readContactStorage()));
    gpu = await gpuStepMs(device, worlds);
  } finally {
    for (const w of worlds) w.destroy();
  }
  // The bound's ms a step: the interleaved wall clock, on every device (GPU time is printed, not asserted)
  const ms = wall;
  const mesh = { ...meshPour, ms: ms[0], counters: counters[0], overflowSteps: storage[0].overflowSteps, heldSteps: storage[0].heldSteps };
  const box = { ...boxPour, ms: ms[1], counters: counters[1], overflowSteps: storage[1].overflowSteps, heldSteps: storage[1].heldSteps };
  const c = mesh.counters;
  console.log(`case 4 pour, mesh room: lost ${mesh.lost}, centres past a wall plane at some read ${mesh.crossed} (at most ${mesh.crossing.toExponential(2)} m), deepest ${mesh.worst.toExponential(2)} m past the resting line at 15 s, ${mesh.ms.toFixed(3)} ms/step; geometry pairs ${c.geometryPairs}, staged ${c.staged}, manifolds ${c.manifolds}, contacts ${c.contacts}, overflow ${c.overflow}, truncated ${c.geometryTruncated}; overflowing steps ${mesh.overflowSteps} (held ${mesh.heldSteps}, all while storage grew)`);
  console.log(`case 4 pour, box walls: lost ${box.lost}, past the plane ${box.crossed} (at most ${box.crossing.toExponential(2)} m), deepest ${box.worst.toExponential(2)} m, ${box.ms.toFixed(3)} ms/step, manifolds ${box.counters.manifolds}, overflowing steps ${box.overflowSteps}`);
  console.log(`case 4 pour, step time (the rooms alternating): wall clock, median of 20 blocks of 10 steps: mesh room ${wall[0].toFixed(3)} ms, box walls ${wall[1].toFixed(3)} ms; GPU time, timestamp queries, median of 20 steps: ${gpu ? `mesh room ${gpu[0].toFixed(3)} ms, box walls ${gpu[1].toFixed(3)} ms (printed, not asserted)` : 'not available on this adapter'}; the bound reads the wall clock`);
  // Bounds stated before measuring: none escapes or tunnels, no overflow once grown, no truncated pair, and a
  // step at most 3 times the box room's (wall-clock on a shared GPU: reported, see FINDINGS). Added after a
  // first run counted as escapes the bottom layer pressed past the floor's plane under the pile while the
  // overflow guard held steps for storage to grow (box walls: the same, 10 spheres, back by the end): the
  // deepest sphere once settled within 2 cm of its resting line
  assert.equal(mesh.lost, 0);
  assert.ok(mesh.worst < 0.02, `deepest ${mesh.worst} m`);
  assert.equal(c.overflow, 0);
  assert.equal(c.geometryTruncated, 0);
  // 2026-12-05 (STE-3756, lead): the bound is unchanged; what it reads is. Until then each room's 200 steps were timed
  // on the wall clock one room after the other, and in the gate other test files ran beside the mesh room and not the
  // box walls (mesh 8.666 against box 2.706 ms, then 8.585 against 2.493; alone 1.256 against 1.139). Now both rooms
  // are held at once and timed alternately, and the bound reads the median blocks' wall clock on every device (lead: it
  // was written for wall-clock step time). GPU time from timestamp queries is printed beside it and not asserted
  assert.ok(mesh.ms < 3 * box.ms + 0.5, `mesh ${mesh.ms} ms against box ${box.ms} ms a step`);
});

// --- Case 5: one-sided and double-sided ---------------------------------------------------------------------

gpuTest('case 5: a one-sided floor holds from its front only; a double-sided one from both sides', async (device) => {
  const world = await World.create({ device, maxBodies: 16 });
  try {
    const up = gridMesh(4, 4, 1);
    // Reversed winding: faces down
    const down = { positions: up.positions, indices: Uint32Array.from(up.indices, (_, i) => up.indices[i - (i % 3) + [0, 2, 1][i % 3]]) };
    const lanes: [string, GeneratedMesh, boolean, number][] = [
      ['front, one-sided', up, false, 0],
      ['back, one-sided', down, false, 10],
      ['back, double-sided', down, true, 20],
    ];
    const balls = lanes.map(([, g, doubleSided, x]) => {
      world.addStaticMesh(g, { position: [x, 0, 0], doubleSided });
      return world.addSphere({ radius: 0.25, position: [x, 1, 0] })!;
    });
    // And from below: a sphere thrown up at the underside of a one-sided up-facing floor passes through it,
    // then (on its front side) lands on it
    world.addStaticMesh(up, { position: [30, 0, 0] });
    const thrown = world.addSphere({ radius: 0.25, position: [30, -1, 0], velocity: [0, 8, 0] })!;
    // (A drop from 1 m settles to within 1e-3 m of rest in about 5 s, on a box as on a mesh)
    steps(world, 300);
    await world.read();
    const ys = balls.map((b) => b.position[1]);
    console.log(`case 5: ${lanes.map(([name], i) => `${name} y ${ys[i].toFixed(4)}`).join(', ')}; thrown up through an up-facing floor: y ${thrown.position[1].toFixed(3)} after rising to it`);
    assert.ok(Math.abs(ys[0] - (0.25 - MARGIN)) < 1e-3, 'rests on the front of a one-sided floor');
    assert.ok(ys[1] < -1, 'falls through the back of a one-sided floor');
    assert.ok(Math.abs(ys[2] - (0.25 - MARGIN)) < 1e-3, 'rests on a double-sided floor');
    // Thrown at 8 m/s from 1 m below, it passes up through the underside and lands on the front: rests there
    assert.ok(Math.abs(thrown.position[1] - (0.25 - MARGIN)) < 1e-2, `passes up through the underside, lands on the front (y ${thrown.position[1]})`);
  } finally {
    world.destroy();
  }
});

// --- Case 6: rays ------------------------------------------------------------------------------------------

gpuTest('case 6: rays hit a turned, moved mesh where meshRayClosest does, at its distance and normal', async (device) => {
  const world = await World.create({ device, maxBodies: 4 });
  try {
    const g = terrainMesh(20000, 20, 1.5, 11);
    const placed = place(world, g, [3, -2, 5], axisAngle([0.3, 1, 0.2], 0.6));
    const { mesh, q, origin } = placed;
    const rand = random(41);
    const rays = Array.from({ length: 4000 }, () => {
      const target = add(origin, turn(q, [(rand() - 0.5) * 22, (rand() - 0.5) * 3, (rand() - 0.5) * 22]));
      const from = add(target, scale(unit([rand() - 0.5, rand() * 0.8 + (rand() < 0.2 ? -1 : 0.2), rand() - 0.5]), 15));
      return { origin: from, direction: unit(sub(target, from)), maxDistance: 40 };
    });
    const hits = await world.raycasts(rays);
    const stats = { rays: rays.length, both: 0, missMismatch: 0, distance: 0, normal: 0, normalOff: 0 };
    rays.forEach((ray, i) => {
      const o = unturn(q, sub(ray.origin, origin));
      const d = unturn(q, ray.direction);
      const cpu = meshRayClosest(mesh, o, d, ray.maxDistance);
      const gpu = hits[i];
      if (!cpu || !gpu) {
        if (!!cpu !== !!gpu) stats.missMismatch++;
        return;
      }
      stats.both++;
      assert.equal(gpu.body, placed.body);
      stats.distance = Math.max(stats.distance, Math.abs(gpu.distance - cpu.t));
      const v = (k: number): Vec3 => { const at = 4 * mesh.triangles[4 * cpu.triangle + k]; return [mesh.vertices[at], mesh.vertices[at + 1], mesh.vertices[at + 2]]; };
      let n = turn(q, unit(cross(sub(v(1), v(0)), sub(v(2), v(0)))));
      if (dot(n, ray.direction) > 0) n = scale(n, -1);
      const off = angle(n, gpu.normal);
      // (At a shared edge, two triangles at the same distance: either normal)
      if (off > 1e-3) stats.normalOff++;
      else stats.normal = Math.max(stats.normal, off);
    });
    console.log(`case 6 (rays against meshRayClosest, ${mesh.triangleCount} triangles): ${JSON.stringify(stats)}`);
    // Bounds stated before measuring: distance 1e-4 m (f32 at ~20 m), normal 1e-3 rad, at most 0.5% of rays
    // differing in hit or miss or in which of two triangles at a shared edge they report
    assert.ok(stats.both > 1500, `${stats.both} hits`);
    assert.ok(stats.distance < 1e-4, `distance ${stats.distance}`);
    assert.ok(stats.missMismatch <= 0.005 * stats.rays, `${stats.missMismatch} hit/miss differences`);
    assert.ok(stats.normalOff <= 0.005 * stats.rays, `${stats.normalOff} normals of a neighbouring triangle`);
  } finally {
    world.destroy();
  }
});

gpuTest('a ball resting in a triangulated V groove has two manifolds with the mesh and reports one begin', async (device) => {
  const world = await World.create({ device, maxBodies: 8 });
  try {
    // Two 45° faces meeting along z at the origin (a concave crease: inactive), facing up into the groove
    const s = Math.SQRT1_2;
    const positions = [-2 * s, 2 * s, -2, 0, 0, -2, -2 * s, 2 * s, 2, 0, 0, 2, 2 * s, 2 * s, -2, 2 * s, 2 * s, 2];
    const indices = [0, 2, 1, 1, 2, 3, 1, 3, 4, 4, 3, 5];
    const mesh = world.addStaticMesh({ positions, indices }, { reportContacts: true });
    const ball = world.addSphere({ radius: 0.25, position: [0, 1, 0], reportContacts: true })!;
    // The same groove of two boxes, 20 m along z, for comparison
    const a = Math.PI / 4;
    world.addBox({ size: [4, 1, 4], position: [-1 - 0.5 * s, 1 - 0.5 * s, 20], rotation: [0, 0, Math.sin(-a / 2), Math.cos(-a / 2)], fixed: true });
    world.addBox({ size: [4, 1, 4], position: [1 + 0.5 * s, 1 - 0.5 * s, 20], rotation: [0, 0, Math.sin(a / 2), Math.cos(a / 2)], fixed: true });
    const twin = world.addSphere({ radius: 0.25, position: [0, 1, 20] })!;
    const events: string[] = [];
    world.onContact((e) => events.push(`${e.type} ${e.a === mesh ? 'mesh' : 'ball'}-${e.b === mesh ? 'mesh' : 'ball'}`));
    for (let k = 0; k < 6; k++) {
      steps(world, 30);
      await world.read();
    }
    const contacts = (await world.solver.readContactList()).filter((c) => c.b === mesh!.index);
    const normals = new Set(contacts.map((c) => c.normal.map((v) => v.toFixed(3)).join()));
    console.log(`V groove: ball at ${ball.position.map((v) => v.toFixed(4))}, ${contacts.length} contacts, normals ${[...normals].join(' | ')}, box groove ball at y ${twin.position[1].toFixed(4)}, events ${events.join(', ')}`);
    // Resting where the box groove holds it (both sit about 4 mm deeper on each face than one face's rest:
    // two contacts share the load; first written against (r - margin)·√2, which the box groove misses too)
    assert.ok(Math.abs(ball.position[1] - twin.position[1]) < 1e-3, `y ${ball.position[1]} against ${twin.position[1]}`);
    assert.equal(normals.size, 2, 'one manifold a face');
    assert.equal(events.filter((e) => e.startsWith('begin')).length, 1, `one begin: ${events}`);
  } finally {
    world.destroy();
  }
});

gpuTest('case 6b: a query snapshot answers rays on a static mesh body where the GPU ray does, with the triangle hit', async (device) => {
  const world = await World.create({ device, maxBodies: 4 });
  try {
    const g = terrainMesh(2000, 20, 1.5, 11);
    const placed = place(world, g, [3, -2, 5], axisAngle([0.3, 1, 0.2], 0.6));
    const { q, origin } = placed;
    const rand = random(43);
    // From above, so the one-sided snapshot ray and the GPU's (both sides) agree on what is hit
    const rays = Array.from({ length: 400 }, () => {
      const target = add(origin, turn(q, [(rand() - 0.5) * 18, 0, (rand() - 0.5) * 18]));
      const from = add(target, turn(q, [rand() - 0.5, 12, rand() - 0.5]));
      return { origin: from, direction: unit(sub(target, from)), maxDistance: 40 };
    });
    const gpu = await world.raycasts(rays);
    const snap = await world.querySnapshot();
    let both = 0, mismatch = 0, distance = 0;
    rays.forEach((ray, i) => {
      const hit = snap.raycast(ray);
      if (!hit || !gpu[i]) {
        if (!!hit !== !!gpu[i]) mismatch++;
        return;
      }
      both++;
      assert.equal(hit.body, placed.body);
      assert.ok(Number.isInteger(hit.subshape) && hit.subshape! >= 0 && hit.subshape! < g.indices.length / 3, `subshape ${hit.subshape}`);
      distance = Math.max(distance, Math.abs(hit.distance - gpu[i]!.distance));
    });
    console.log(`case 6b (snapshot rays on a mesh body): ${JSON.stringify({ rays: rays.length, both, mismatch, distance })}`);
    // Bounds stated before measuring: distance 1e-4 m (the pose is read back in f32), at most 1% hit/miss differences
    assert.ok(both > 300, `${both} hits`);
    assert.ok(distance < 1e-4, `distance ${distance}`);
    assert.ok(mismatch <= 0.01 * rays.length, `${mismatch} hit/miss differences`);
  } finally {
    world.destroy();
  }
});
