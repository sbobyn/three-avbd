// Capsules on the GPU (STE-3340, docs/SKELETON_COUPLING_DESIGN.md §3.3, §9.2 cases 2-5):
//   - the narrowphase against the f64 reference (../src/avbd3d/ref/capsule.ts) and against closest-point
//     oracles written here (dense sampling, not the narrowphase's search), on 300 random pairs each with
//     spheres, boxes and capsules, and 1,000 particles;
//   - particles resting on, sliding along (at μg) and sliding off a fixed capsule;
//   - resting on a side and on an end, rolling down a slope, a pyramid of logs, a kinematic capsule
//     pushing a box as a driven box does and carrying a sphere, rays, a pile of 1,000, and BodyMesh.
// Bounds are measured on the M4 Max (docs/FINDINGS.md "Capsules"); no claim for other hardware.

import assert from 'node:assert/strict';
import { B_POS, B_VEL, BODY_FLOATS } from '../src/avbd3d/gpu/layout.ts';
import { GpuSolver3D } from '../src/avbd3d/gpu/solver.ts';
import { Particle, Rigid } from '../src/avbd3d/ref/body.ts';
import { Capsule, capsuleBox, capsuleCapsule, capsuleMassProperties, capsuleSphere, segmentOf, type CapsuleHit } from '../src/avbd3d/ref/capsule.ts';
import * as THREE from 'three/webgpu';
import { BodyMesh, type Body, type ContactEvent, type Quat, type Vec3, World } from '../src/lib/index.ts';
import { qnormalize, quat, rotate, rotateInv, vec3 } from '../src/avbd3d/ref/math.ts';
import { Solver } from '../src/avbd3d/ref/solver.ts';
import { sphere } from '../src/avbd3d/shapes.ts';
import { gpuTest } from './device.ts';

type V = ArrayLike<number>;
const sub = (a: V, b: V) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const dot = (a: V, b: V) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const norm = (a: V) => Math.hypot(a[0], a[1], a[2]);
const angle = (a: V, b: V) => Math.acos(Math.min(1, Math.max(-1, dot(a, b) / (norm(a) * norm(b)))));
const ROLLING = 0x20000000;

/** World point of a body-local anchor. */
const world = (b: Rigid, r: V) => {
  const w = rotate(vec3(), b.positionAng, r);
  return [w[0] + b.positionLin[0], w[1] + b.positionLin[1], w[2] + b.positionLin[2]];
};

// --- Closest-point oracles: dense sampling then a fine local scan, in f64 (not the narrowphase's search) --

/** Distance from a point to a box (centre, rotation, half extents), 0 inside. */
function boxDistance(p: V, c: V, q: V, h: V): number {
  const l = rotateInv(vec3(), q, sub(p, c));
  return Math.hypot(Math.max(Math.abs(l[0]) - h[0], 0), Math.max(Math.abs(l[1]) - h[1], 0), Math.max(Math.abs(l[2]) - h[2], 0));
}

/** The least of f over [0, 1]: 4,001 samples, then 2,001 more around the best. */
function sampledMin(f: (t: number) => number): number {
  let best = Infinity;
  let at = 0;
  for (let i = 0; i <= 4000; i++) {
    const v = f(i / 4000);
    if (v < best) [best, at] = [v, i / 4000];
  }
  for (let i = 0; i <= 2000; i++) best = Math.min(best, f(Math.min(1, Math.max(0, at + (i - 1000) / 4000 / 1000))));
  return best;
}

/** Gap between the surfaces (negative: overlap) of a capsule and a sphere, box or capsule, by sampling the segment(s). */
function oracleGap(cap: Capsule, other: Rigid): number {
  const s = segmentOf(cap);
  const point = (t: number) => [s.c[0] + s.u[0] * s.h * (2 * t - 1), s.c[1] + s.u[1] * s.h * (2 * t - 1), s.c[2] + s.u[2] * s.h * (2 * t - 1)];
  if (other instanceof Capsule) {
    const o = segmentOf(other);
    const other1 = (t: number) => [o.c[0] + o.u[0] * o.h * (2 * t - 1), o.c[1] + o.u[1] * o.h * (2 * t - 1), o.c[2] + o.u[2] * o.h * (2 * t - 1)];
    // Distance from a point to the other segment is exact (projection); then sampled along this one
    const toSegment = (p: V) => {
      const d = sub(p, other1(0));
      const e = sub(other1(1), other1(0));
      const t = dot(e, e) > 0 ? Math.min(1, Math.max(0, dot(d, e) / dot(e, e))) : 0;
      return norm(sub(p, other1(t)));
    };
    return sampledMin((t) => toSegment(point(t))) - s.r - o.r;
  }
  if (other.size[0] === other.size[1] && other.radius === other.size[0] / 2) return sampledMin((t) => norm(sub(point(t), other.positionLin))) - s.r - other.radius;
  return sampledMin((t) => boxDistance(point(t), other.positionLin, other.positionAng, [other.size[0] / 2, other.size[1] / 2, other.size[2] / 2])) - s.r;
}

/** The core segment enters the box (the oracle's "gap" is then only a bound). */
const corePenetrates = (cap: Capsule, other: Rigid) => !(other instanceof Capsule) && other.radius !== other.size[0] / 2 && oracleGap(cap, other) + cap.capsuleRadius <= 1e-9;

type Kind = 'sphere' | 'box' | 'capsule';

/** 300 pairs (a capsule, then the other shape) 6 m apart around the origin (f32 positions), posed at random around touching. */
function pairs(kind: Kind, seed: number): Solver {
  const rand = () => ((seed = (Math.imul(seed, 1103515245) + 12345) >>> 0) / 2 ** 32);
  const turn = () => qnormalize(quat(), [rand() - 0.5, rand() - 0.5, rand() - 0.5, rand() - 0.5]);
  const ref = new Solver();
  for (let p = 0; p < 300; p++) {
    const base = [(p % 7) * 6 - 18, (Math.floor(p / 7) % 7) * 6 - 18, Math.floor(p / 49) * 6 - 18];
    const cap = new Capsule(ref, 0.1 + rand() * 0.4, p % 10 === 0 ? 0 : rand() * 1, 1, 0.5, base, turn());
    // Within the bounding spheres, so most pairs touch and some do not
    const dir = qnormalize(quat(), [rand() - 0.5, rand() - 0.5, rand() - 0.5, 0]);
    const reach = cap.radius + 0.6;
    const at = [base[0] + dir[0] * reach * rand(), base[1] + dir[1] * reach * rand(), base[2] + dir[2] * reach * rand()];
    if (kind === 'sphere') sphere(ref, 0.1 + rand() * 0.5, 1, 0.5, at);
    else if (kind === 'box') {
      const box = new Rigid(ref, [0.2 + rand() * 1.8, 0.2 + rand() * 1.8, 0.2 + rand() * 1.8], 1, 0.5, at);
      box.positionAng.set(turn());
    } else new Capsule(ref, 0.1 + rand() * 0.4, p % 7 === 0 ? 0 : rand() * 1, 1, 0.5, at, turn());
  }
  return ref;
}

/** The reference contacts of pair p, as the GPU orders it (a: the other body, b: the capsule). */
function reference(ref: Solver, p: number): CapsuleHit | null {
  const cap = ref.bodies[2 * p] as Capsule;
  const other = ref.bodies[2 * p + 1];
  if (other instanceof Capsule) return capsuleCapsule(segmentOf(other), segmentOf(cap));
  const hit = other.radius === other.size[0] / 2 && other.size[0] === other.size[2]
    ? capsuleSphere(segmentOf(cap), other.positionLin, other.radius)
    : capsuleBox(segmentOf(cap), { c: other.positionLin, q: other.positionAng, half: [other.size[0] / 2, other.size[1] / 2, other.size[2] / 2] });
  // As (a, b) = (other, capsule): first is the other body, normal from it to the capsule
  return hit && { normal: hit.normal.map((v) => -v) as unknown as Float64Array, contacts: hit.contacts.map((c) => ({ feature: c.feature, onFirst: c.onSecond, onSecond: c.onFirst })) };
}

for (const kind of ['sphere', 'box', 'capsule'] as Kind[]) {
  gpuTest(`capsule-${kind} narrowphase agrees with the f64 reference and a closest-point oracle on 300 random pairs`, async (device) => {
    const ref = pairs(kind, { sphere: 3, box: 5, capsule: 9 }[kind]);
    const gpu = new GpuSolver3D(device, ref, { spatialSort: false });
    gpu.params.iterations = 0;
    gpu.params.gravity = 0;
    gpu.step();
    const contacts = await gpu.readContactList();
    const stats = { touching: 0, matched: 0, normal: 0, gap: 0, oracleGap: 0, countMismatch: 0 };
    for (let p = 0; p < 300; p++) {
      const cap = ref.bodies[2 * p] as Capsule;
      const other = ref.bodies[2 * p + 1];
      const cpu = reference(ref, p);
      const mine = contacts.filter((c) => c.a === 2 * p + 1 && c.b === 2 * p);
      const gap = oracleGap(cap, other);
      // A pair within 1e-5 m of touching may go either way in f32
      if (Math.abs(gap) < 1e-5) continue;
      assert.equal(mine.length > 0, gap < 0, `pair ${p}: touching (oracle gap ${gap})`);
      assert.equal(!!cpu, gap < 0, `pair ${p}: reference touching (oracle gap ${gap})`);
      if (!cpu) continue;
      stats.touching++;
      if (mine.length !== cpu.contacts.length) {
        stats.countMismatch++;
        continue;
      }
      // The GPU normal points from B (the capsule) to A: the reference's normal, negated
      const n = mine[0].normal;
      stats.normal = Math.max(stats.normal, angle(n, cpu.normal.map((v) => -v)));
      for (const g of mine) {
        // Lever arms at the step-start rotation: the rolling bit, or the sphere feature (capsule-sphere)
        assert.ok(g.rolling || (kind === 'sphere' && g.feature === 3 << 24), `pair ${p}: capsule contacts evaluate lever arms at the step-start rotation`);
        const xA = world(other, g.rA);
        const xB = world(cap, g.rB);
        const c = cpu.contacts.find((k) => (k.feature & ~ROLLING) === g.feature && norm(sub(k.onFirst, xA)) < 1e-3 && norm(sub(k.onSecond, xB)) < 1e-3);
        assert.ok(c, `pair ${p}: GPU contact ${g.feature & 0xff} at ${xA} is not the reference's`);
        stats.matched++;
        // Separation along the normal, GPU against reference
        const sepGpu = dot(n, sub(xA, xB));
        const sepCpu = dot(cpu.normal.map((v) => -v), sub(c.onFirst, c.onSecond));
        stats.gap = Math.max(stats.gap, Math.abs(sepGpu - sepCpu));
      }
      // The deepest contact against the oracle's gap (not when the core enters a box: the gap is then a bound)
      if (!corePenetrates(cap, other)) {
        const deepest = Math.min(...mine.map((g) => dot(n, sub(world(other, g.rA), world(cap, g.rB)))));
        stats.oracleGap = Math.max(stats.oracleGap, Math.abs(deepest - gap));
      }
    }
    console.log(`capsule-${kind}: ${JSON.stringify(stats)}`);
    assert.ok(stats.touching > 150, `${stats.touching} touching pairs`);
    // Measured (M4 Max): no count differences; separations within 3.4e-6 m of the reference and 3.0e-6 m of
    // the oracle; normals within 1.3e-4 (sphere), 7.7e-4 (box: the golden-section search in f32) and
    // 1.6e-4 rad (capsule). Positions up to 18 m from the origin carry f32 round-off of ~2e-6 m.
    assert.ok(stats.countMismatch <= 3, `${stats.countMismatch} pairs with other contact counts`);
    assert.ok(stats.gap < 2e-5, `separation ${stats.gap} from the reference`);
    assert.ok(stats.oracleGap < 2e-5, `separation ${stats.oracleGap} from the oracle`);
    assert.ok(stats.normal < (kind === 'box' ? 3e-3 : 1e-3), `normal ${stats.normal} rad from the reference`);
    gpu.destroy();
  });
}

// --- Particles (docs/SKELETON_COUPLING_DESIGN.md §9.2 cases 2 and 3; the reference is z-up) -----------

const MARGIN = 0.01;
const at = (ps: Float32Array, k: number) => [ps[k * BODY_FLOATS + B_POS], ps[k * BODY_FLOATS + B_POS + 1], ps[k * BODY_FLOATS + B_POS + 2]];
const speed = (ps: Float32Array, k: number) => Math.hypot(ps[k * BODY_FLOATS + B_VEL], ps[k * BODY_FLOATS + B_VEL + 1], ps[k * BODY_FLOATS + B_VEL + 2]);

gpuTest('particle-capsule narrowphase: 1,000 particles around a turned capsule at the origin, against the closest point', async (device) => {
  let seed = 21;
  const rand = () => ((seed = (Math.imul(seed, 1103515245) + 12345) >>> 0) / 2 ** 32);
  const ref = new Solver();
  const cap = new Capsule(ref, 0.3, 0.5, 0, 0.5, [0, 0, 0], qnormalize(quat(), [0.3, -0.2, 0.5, 0.8]));
  const s = segmentOf(cap);
  const radii: number[] = [];
  for (let i = 0; i < 1000; i++) {
    // Around the side and both caps, inside and outside the surface
    const t = (rand() * 2 - 1) * (s.h + s.r);
    const dir = qnormalize(quat(), [rand() - 0.5, rand() - 0.5, rand() - 0.5, 0]);
    const r = 0.01 + rand() * 0.04;
    const d = s.r + r * (rand() * 2 - 1.2);
    radii.push(r);
    new Particle(ref, 1, r, [s.c[0] + s.u[0] * t + dir[0] * d, s.c[1] + s.u[1] * t + dir[1] * d, s.c[2] + s.u[2] * t + dir[2] * d]);
  }
  const gpu = new GpuSolver3D(device, ref, { spatialSort: false });
  try {
    gpu.params.iterations = 0;
    gpu.params.gravity = 0;
    gpu.step();
    const contacts = await gpu.readContactList();
    let normal = 0, depth = 0, touching = 0;
    for (let i = 0; i < 1000; i++) {
      const centre = ref.bodies[1 + i].positionLin;
      // The closest point of the segment, by projection
      const p = [0, 1, 2].map((k) => s.c[k] + s.u[k] * Math.min(s.h, Math.max(-s.h, dot(sub(centre, s.c), s.u))));
      const gap = norm(sub(centre, p)) - s.r - radii[i];
      const mine = contacts.filter((c) => c.a === gpu.particleBase + i);
      if (Math.abs(gap) < 1e-6) continue;
      assert.equal(mine.length, gap < 0 ? 1 : 0, `particle ${i}: gap ${gap}`);
      if (!mine.length) continue;
      touching++;
      const g = mine[0];
      assert.equal(g.b, 0);
      assert.equal(g.feature, 3 << 24, 'SPHERE_FEATURE');
      normal = Math.max(normal, angle(g.normal, sub(centre, p)));
      const xA = [0, 1, 2].map((k) => centre[k] + g.rA[k]);
      depth = Math.max(depth, Math.abs(dot(g.normal, sub(xA, world(cap, g.rB))) - gap));
    }
    console.log(`particle-capsule: ${touching} touching; normal within ${normal.toExponential(2)} rad, depth within ${depth.toExponential(2)} m`);
    assert.ok(touching > 400);
    // The design's bounds (case 2): 1e-5 rad and 1e-6 m
    assert.ok(normal < 1e-5, `normal ${normal}`);
    assert.ok(depth < 1e-6, `depth ${depth}`);
  } finally {
    gpu.destroy();
  }
});

gpuTest('particles rest on a fixed capsule\'s side and cap at its radius plus theirs less the margin', async (device) => {
  const r = 0.05;
  const R = 0.3;
  // Lying along x (its local y turned onto x) with its top line at z = R; and standing, its top cap at z = 0.5 + R
  for (const [name, rotation, top] of [['side', [0, 0, Math.SQRT1_2, Math.SQRT1_2], R], ['cap', [Math.SQRT1_2, 0, 0, Math.SQRT1_2], 0.5 + R]] as const) {
    const ref = new Solver();
    new Capsule(ref, R, 0.5, 0, 0.5, [0, 0, 0], rotation);
    new Particle(ref, 1, r, [0, 0, top + r + 0.2]);
    const gpu = new GpuSolver3D(device, ref);
    try {
      for (let k = 0; k < 900; k++) gpu.step();
      const ps = await gpu.readParticles();
      const z = at(ps, 0)[2];
      console.log(`particle on a capsule's ${name}: rests at ${z.toFixed(6)}, expected ${top + r - MARGIN}, error ${(z - (top + r - MARGIN)).toExponential(2)}; |v| ${speed(ps, 0).toExponential(2)}`);
      // The design's bound (case 3): 2e-5 m after 15 s
      assert.ok(Math.abs(z - (top + r - MARGIN)) < 2e-5, `${name}: ${z}`);
      assert.ok(Math.abs(at(ps, 0)[0]) < 1e-4 && Math.abs(at(ps, 0)[1]) < 1e-4, `${name}: stays on top`);
    } finally {
      gpu.destroy();
    }
  }
});

gpuTest('particles dropped off a fixed capsule\'s top line slide around it and fall past', async (device) => {
  const ref = new Solver();
  // Along x, top line at z = 0.3
  new Capsule(ref, 0.3, 0.5, 0, 0.5, [0, 0, 0], [0, 0, Math.SQRT1_2, Math.SQRT1_2]);
  // Frictionless, off the top line by 2 cm to 10 cm sideways (y), along the side and over a cap (x 0.7);
  // then with friction (0.2 against 0.5: 0.32, a cone of 17.5°) from 30° off the top line, outside it
  const starts = [[0, 0.02, 0], [0, -0.05, 0], [0.3, 0.1, 0], [0.7, 0.03, 0], [0, 0.33 * Math.sin(Math.PI / 6), 0.2]];
  for (const [x, y, mu] of starts) new Particle(ref, 1, 0.03, [x, y, Math.sqrt(0.36 * 0.36 - y * y)], [0, 0, 0], mu);
  const gpu = new GpuSolver3D(device, ref);
  try {
    const touched = new Set<number>();
    for (let k = 0; k < 240; k++) {
      gpu.step();
      if (k < 60 && k % 5 === 0) for (const c of await gpu.readContactList()) if (c.a >= gpu.particleBase && c.b === 0) touched.add(c.a);
    }
    const ps = await gpu.readParticles();
    assert.equal(touched.size, starts.length, 'each touched the capsule');
    starts.forEach(([, y], i) => {
      const p = at(ps, i);
      console.log(`particle from y ${y}: at ${p.map((v) => v.toFixed(3))}`);
      // Below the axis after 4 s, on the side it started
      assert.ok(p[2] < -0.3, `particle ${i} fell past: z ${p[2]}`);
      assert.ok(Math.sign(p[1]) === Math.sign(y) || Math.abs(p[0]) > 0.5, `particle ${i} left on its side`);
    });
  } finally {
    gpu.destroy();
  }
});

gpuTest('a particle sliding along a fixed capsule\'s top line decelerates at μg', async (device) => {
  // The reference frame is z-up with g = 10; the capsule lies along x, its top line at z = 0.3
  const G = 10;
  for (const mu of [0.1, 0.3, 0.6]) {
    const ref = new Solver();
    new Capsule(ref, 0.3, 20, 0, mu, [0, 0, 0], [0, 0, -Math.SQRT1_2, Math.SQRT1_2]);
    new Particle(ref, 1, 0.1, [-15, 0, 0.3 + 0.1 - MARGIN], [4, 0, 0], mu);
    const gpu = new GpuSolver3D(device, ref);
    try {
      // Least-squares slope of v(t) while it slides (0.3 < v < 3.9 m/s)
      const pts: number[][] = [];
      let drift = 0;
      for (let k = 1; k <= 90; k++) {
        gpu.step();
        const ps = await gpu.readParticles();
        const v = ps[B_VEL];
        drift = Math.max(drift, Math.abs(ps[B_POS + 1]));
        if (v > 0.3 && v < 3.9) pts.push([k / 60, v]);
      }
      const n = pts.length;
      const sx = pts.reduce((a, q) => a + q[0], 0);
      const sy = pts.reduce((a, q) => a + q[1], 0);
      const sxx = pts.reduce((a, q) => a + q[0] * q[0], 0);
      const sxy = pts.reduce((a, q) => a + q[0] * q[1], 0);
      const decel = -(n * sxy - sx * sy) / (n * sxx - sx * sx);
      const rel = decel / (mu * G) - 1;
      console.log(`along a capsule, μ ${mu}: deceleration ${decel.toFixed(5)} m/s² over ${n} steps, μg ${mu * G}, relative error ${rel.toExponential(2)}; off the top line by ${drift.toExponential(2)} m`);
      assert.ok(n > 10 && Math.abs(rel) < 1e-3, `μ ${mu}: ${decel}`);
      // The top line is a ridge (an unstable equilibrium): f32 round-off moves it off slowly
      assert.ok(drift < 1e-2, `stays near the top line: ${drift}`);
    } finally {
      gpu.destroy();
    }
  }
});

// --- Dynamic capsules through the World (y-up, dt 1/60, contact margin 1 cm) ----------------------------

const steps = (world: World, n: number) => {
  for (let k = 0; k < n; k++) world.step();
};
/** A body's local y axis in the world. */
const axisOf = (body: Body) => rotate(vec3(), body.rotation, [0, 1, 0]);
const ALONG_X: Quat = [0, 0, Math.SQRT1_2, Math.SQRT1_2];
const ALONG_Z: Quat = [Math.SQRT1_2, 0, 0, Math.SQRT1_2];

gpuTest('a dynamic capsule rests on its side and on its end on fixed ground', async (device) => {
  const world = await World.create({ device, maxBodies: 8 });
  try {
    world.addBox({ size: [20, 1, 20], position: [0, -0.5, 0], fixed: true });
    const r = 0.25;
    const h = 0.5;
    const side = world.addCapsule({ radius: r, halfLength: h, position: [-3, r + 0.05, 0], rotation: ALONG_X })!;
    const end = world.addCapsule({ radius: r, halfLength: h, position: [3, h + r + 0.05, 0] })!;
    assert.deepEqual(side.size, [2 * r, 2 * (h + r), 2 * r]);
    assert.equal(side.shape, 'capsule');
    steps(world, 600);
    await world.read();
    const sideAxis = axisOf(side);
    const endAxis = axisOf(end);
    console.log(`on its side: y ${side.position[1].toFixed(6)} (expected ${r - MARGIN}), axis y ${sideAxis[1].toExponential(2)}, |v| ${norm(side.velocity).toExponential(2)}`);
    console.log(`on its end: y ${end.position[1].toFixed(6)} (expected ${h + r - MARGIN}), tilt ${Math.acos(Math.min(1, endAxis[1])).toExponential(2)} rad, |v| ${norm(end.velocity).toExponential(2)}`);
    assert.ok(Math.abs(side.position[1] - (r - MARGIN)) < 1e-3, `side: y ${side.position[1]}`);
    assert.ok(Math.abs(sideAxis[1]) < 1e-3, 'side: lies flat');
    assert.ok(norm(side.velocity) < 1e-2, `side: at rest, ${side.velocity}`);
    assert.ok(Math.abs(end.position[1] - (h + r - MARGIN)) < 1e-3, `end: y ${end.position[1]}`);
    assert.ok(endAxis[1] > Math.cos(0.01), 'end: stays upright');
    assert.ok(norm(end.velocity) < 1e-2, `end: at rest, ${end.velocity}`);
  } finally {
    world.destroy();
  }
});

gpuTest('a capsule across a slope rolls down it at the rolling-without-slip acceleration', async (device) => {
  const world = await World.create({ device, maxBodies: 8 });
  try {
    const theta = (10 * Math.PI) / 180;
    // The slope's top face has normal (sin θ, cos θ, 0): downhill is +x
    const n = [Math.sin(theta), Math.cos(theta), 0];
    const down = [Math.cos(theta), -Math.sin(theta), 0];
    world.addBox({ size: [40, 1, 6], position: [0, 0, 0], rotation: [0, 0, Math.sin(-theta / 2), Math.cos(-theta / 2)], fixed: true, friction: 0.8 });
    const r = 0.2;
    const h = 0.4;
    const start: Vec3 = [n[0] * (0.5 + r - MARGIN) - down[0] * 10, n[1] * (0.5 + r - MARGIN) - down[1] * 10, 0];
    const cap = world.addCapsule({ radius: r, halfLength: h, position: start, rotation: ALONG_Z, friction: 0.8 })!;
    const T = 2;
    steps(world, T * 60);
    await world.read();
    // The solver (like upstream avbd-demo3d, ref/solver.ts and wgsl-solve.ts) applies the principal
    // moments about the world axes, unrotated. A capsule lying across the slope (local y on world z)
    // therefore rolls with its transverse moment, not its axial one: a pre-existing solver property, not
    // capsule code. Rolling with the axial moment would reach 0.5 g sin θ T² / (1 + I_axis / m r²).
    const { mass, moments } = capsuleMassProperties(r, h, 1);
    const a = (9.81 * Math.sin(theta)) / (1 + moments[2] / (mass * r * r));
    const axial = (9.81 * Math.sin(theta)) / (1 + moments[1] / (mass * r * r));
    const travelled = dot(sub(cap.position, start), down);
    const spin = Math.abs(dot(cap.angularVelocity, [0, 0, 1]));
    const v = dot(cap.velocity, down);
    console.log(`rolled ${travelled.toFixed(4)} m in ${T} s (rolling with the world-axis moment ${(0.5 * a * T * T).toFixed(4)}, with the axial moment ${(0.5 * axial * T * T).toFixed(4)}, sliding ${(0.5 * 9.81 * Math.sin(theta) * T * T).toFixed(4)}); v ${v.toFixed(4)} (rolling ${(a * T).toFixed(4)}), ω r / v ${(spin * r / v).toFixed(4)}`);
    assert.ok(travelled > 0 && Math.abs(travelled / (0.5 * a * T * T) - 1) < 0.05, `travelled ${travelled}`);
    assert.ok(Math.abs(v / (a * T) - 1) < 0.05, `speed ${v}`);
    assert.ok(Math.abs((spin * r) / v - 1) < 0.05, 'rolls without slipping');
    assert.ok(Math.abs(axisOf(cap)[2]) > 0.999, 'axis stays across the slope');
  } finally {
    world.destroy();
  }
});

gpuTest('a pyramid of capsule logs between chocks stacks and holds', async (device) => {
  const world = await World.create({ device, maxBodies: 16 });
  try {
    const r = 0.25;
    world.addBox({ size: [20, 1, 20], position: [0, -0.5, 0], fixed: true });
    // Chocks against the bottom row's ends of the row
    world.addBox({ size: [0.5, 0.5, 4], position: [-4 * r - 0.25, 0.25, 0], fixed: true });
    world.addBox({ size: [0.5, 0.5, 4], position: [4 * r + 0.25, 0.25, 0], fixed: true });
    const rows: Body[][] = [];
    for (let row = 0; row < 4; row++) {
      rows.push([]);
      for (let k = 0; k < 4 - row; k++) {
        const x = (k - (3 - row) / 2) * 2 * r;
        rows[row].push(world.addCapsule({ radius: r, halfLength: 1, position: [x, r + row * Math.sqrt(3) * r + 0.02 * row, 0], rotation: ALONG_Z, friction: 0.6 })!);
      }
    }
    steps(world, 600);
    await world.read();
    const top = rows[3][0];
    const all = rows.flat();
    const fastest = Math.max(...all.map((b) => norm(b.velocity)));
    // Packed logs touching at the contact margin (centres 2r - margin apart): rows √3 (r - margin / 2)
    // apart vertically, the bottom row at r - margin
    const expected = r - MARGIN + 3 * Math.sqrt(3) * (r - MARGIN / 2);
    console.log(`log pyramid: top at y ${top.position[1].toFixed(4)} (packed ${expected.toFixed(4)}), x ${top.position[0].toExponential(2)}; fastest ${fastest.toExponential(2)} m/s`);
    assert.ok(Math.abs(top.position[1] - expected) < 0.03, `top y ${top.position[1]}`);
    assert.ok(Math.abs(top.position[0]) < 0.02, 'top stays centred');
    assert.ok(fastest < 1e-2, `at rest: ${fastest}`);
    for (const b of all) assert.ok(Math.abs(axisOf(b)[2]) > 0.999, 'logs stay parallel');
  } finally {
    world.destroy();
  }
});

gpuTest('a kinematic capsule pushes a resting box as an equivalent driven box does, and a sphere bounces off it', async (device) => {
  const push = async (driver: 'capsule' | 'box') => {
    const world = await World.create({ device, maxBodies: 8 });
    try {
      world.addBox({ size: [20, 1, 20], position: [0, -0.5, 0], fixed: true, friction: 0.5 });
      const box = world.addBox({ size: [0.5, 0.5, 0.5], position: [0, 0.25 - MARGIN, 0], friction: 0.5 })!;
      // Driven at 1 m/s along x, its front 1 cm behind the box's back face at the box's centre height:
      // the capsule lies across the push (along z); the box is its bounding box in x, as tall as the pushed box
      const x = -0.25 - 0.2 - 0.01;
      const y = 0.25 - MARGIN;
      const options = { position: [x, y, 0] as Vec3, fixed: true, friction: 0.5 };
      const pusher = driver === 'capsule' ? world.addCapsule({ radius: 0.2, halfLength: 0.6, rotation: ALONG_Z, ...options })! : world.addBox({ size: [0.4, 0.5, 1.6], ...options })!;
      pusher.set({ velocity: [1, 0, 0] });
      const track: number[] = [];
      for (let k = 0; k < 120; k++) {
        world.step();
        if (k % 10 === 9) track.push((await world.read(), box.position[0]));
      }
      await world.read();
      return { track, pusher: pusher.position[0], box: [...box.position], tilt: Math.acos(Math.min(1, axisOf(box)[1])) };
    } finally {
      world.destroy();
    }
  };
  const capsule = await push('capsule');
  const box = await push('box');
  const gap = Math.max(...capsule.track.map((x, k) => Math.abs(x - box.track[k])));
  console.log(`pushed 2 s: by the capsule to x ${capsule.box[0].toFixed(4)} (tilt ${capsule.tilt.toExponential(2)}), by the box to ${box.box[0].toFixed(4)} (tilt ${box.tilt.toExponential(2)}); largest difference ${gap.toExponential(2)} m; drivers at ${capsule.pusher.toFixed(4)}, ${box.pusher.toFixed(4)}`);
  assert.ok(Math.abs(capsule.pusher - (-0.46 + 2)) < 1e-3, 'the capsule moves at its velocity');
  assert.ok(capsule.box[0] > 1.5, 'the box was pushed');
  assert.ok(gap < 0.01, `within 1 cm of the driven box: ${gap}`);

  const world = await World.create({ device, maxBodies: 8 });
  try {
    const bat = world.addCapsule({ radius: 0.2, halfLength: 0.5, position: [0, 2, 0], rotation: ALONG_Z, fixed: true })!;
    bat.set({ velocity: [0, 1, 0] });
    const ball = world.addSphere({ radius: 0.15, position: [0.05, 3, 0], velocity: [0, -3, 0] })!;
    let highest = 0;
    for (let k = 0; k < 90; k++) {
      world.step();
      await world.read();
      assert.ok([...ball.position, ...ball.velocity, ...ball.angularVelocity].every(Number.isFinite), 'finite');
      highest = Math.max(highest, ball.velocity[1]);
    }
    console.log(`a sphere falling on a capsule rising at 1 m/s moves up at up to ${highest.toFixed(4)} m/s`);
    assert.ok(highest > 0.9, 'carried up or bounced off');
  } finally {
    world.destroy();
  }
});

gpuTest('a sensor capsule reports a box falling through it without touching its motion', async (device) => {
  const world = await World.create({ device, maxBodies: 8 });
  try {
    const events: ContactEvent[] = [];
    world.onContact((e) => events.push(e));
    const gate = world.addCapsule({ radius: 0.3, halfLength: 1, position: [0, 0, 0], rotation: ALONG_X, fixed: true, sensor: true, reportContacts: true })!;
    const box = world.addBox({ size: [0.2, 0.2, 0.2], position: [0.4, 1, 0.1] })!;
    steps(world, 60);
    await world.read();
    // Free fall for 1 s from 1 m (the World's implicit step lands a little short of ½ g t²)
    console.log(`through a sensor capsule: box at ${box.position.map((v) => v.toFixed(5))}, ${events.map((e) => `${e.type}@${e.step}`).join(' ')}`);
    assert.ok(Math.abs(box.position[0] - 0.4) < 1e-6 && Math.abs(box.position[2] - 0.1) < 1e-6, 'not pushed sideways');
    assert.ok(box.position[1] < 1 - 4.5, `fell through: ${box.position[1]}`);
    assert.deepEqual(events.map((e) => [e.type, e.a === gate || e.b === gate]), [['begin', true], ['end', true]]);
  } finally {
    world.destroy();
  }
});

// --- Rays -------------------------------------------------------------------------------------------

/** Distance along a ray to a capsule's surface by sphere tracing its exact distance field, in f64 (null: none within 50 m). */
function traceCapsule(o: V, d: V, c: V, u: V, h: number, r: number): { t: number; n: number[] } | null {
  const field = (p: V) => {
    const q = sub(p, c);
    const t = Math.max(-h, Math.min(h, dot(q, u)));
    const axis = [c[0] + u[0] * t, c[1] + u[1] * t, c[2] + u[2] * t];
    return { dist: norm(sub(p, axis)) - r, from: sub(p, axis) };
  };
  let t = 0;
  for (let k = 0; k < 10000 && t < 50; k++) {
    const p = [o[0] + d[0] * t, o[1] + d[1] * t, o[2] + d[2] * t];
    const f = field(p);
    if (f.dist < 1e-10) return { t, n: f.from.map((v) => v / norm(f.from)) };
    t += f.dist;
  }
  return null;
}

gpuTest('rays hit capsules on their sides and caps, from inside, past particles, and still hit boxes and spheres', async (device) => {
  const world = await World.create({ device, maxBodies: 16, maxParticles: 8 });
  try {
    const q = qnormalize(quat(), [0.2, 0.4, -0.1, 0.9]);
    const cap = world.addCapsule({ radius: 0.4, halfLength: 0.7, position: [0, 2, 0], rotation: [q[0], q[1], q[2], q[3]] })!;
    const box = world.addBox({ size: [1, 1, 1], position: [6, 2, 0], fixed: true })!;
    const ball = world.addSphere({ radius: 0.5, position: [-6, 2, 0], fixed: true })!;
    // A particle in front of the capsule: rays find rigid bodies only
    world.addParticles({ positions: [0, 2, 3], masses: [0], radius: 0.2 });
    await world.read();
    const u = axisOf(cap);
    let seed = 4;
    const rand = () => ((seed = (Math.imul(seed, 1103515245) + 12345) >>> 0) / 2 ** 32);
    const rays: { origin: Vec3; direction: Vec3 }[] = [];
    // Aimed at points around the capsule from 3 to 5 m away: many hit the side, some a cap, some miss
    for (let k = 0; k < 200; k++) {
      const dir = qnormalize(quat(), [rand() - 0.5, rand() - 0.5, rand() - 0.5, 0]);
      const aim = [(rand() - 0.5) * 1.2, 2 + (rand() - 0.5) * 2.4, (rand() - 0.5) * 1.2];
      const far = 3 + 2 * rand();
      rays.push({ origin: [aim[0] - dir[0] * far, aim[1] - dir[1] * far, aim[2] - dir[2] * far], direction: [dir[0], dir[1], dir[2]] });
    }
    const hits = await world.raycasts(rays, { ignore: [box, ball] });
    let hitCount = 0, capHits = 0, distance = 0, normal = 0;
    rays.forEach((ray, k) => {
      const want = traceCapsule(ray.origin, ray.direction, cap.position, u, 0.7, 0.4);
      const got = hits[k];
      if (!want) return assert.equal(got, null, `ray ${k} misses`);
      assert.ok(got && got.body === cap, `ray ${k} hits the capsule at ${want.t}`);
      hitCount++;
      const point = ray.origin.map((v, i) => v + ray.direction[i] * want.t);
      if (Math.abs(dot(sub(point, cap.position), u)) > 0.7) capHits++;
      distance = Math.max(distance, Math.abs(got.distance - want.t));
      normal = Math.max(normal, angle(got.normal, want.n));
    });
    console.log(`rays: ${hitCount} of ${rays.length} hit (${capHits} on a cap); distance within ${distance.toExponential(2)} m, normal within ${normal.toExponential(2)} rad`);
    assert.ok(hitCount > 100 && capHits > 10 && hitCount < rays.length);
    assert.ok(distance < 1e-4 && normal < 1e-3);
    // From inside: distance 0, the normal against the ray
    const inside = await world.raycast([0, 2, 0], [1, 0, 0]);
    assert.ok(inside && inside.body === cap && inside.distance === 0);
    assert.ok(Math.abs(inside.normal[0] + 1) < 1e-6 && Math.abs(inside.normal[1]) < 1e-6 && Math.abs(inside.normal[2]) < 1e-6, `${inside.normal}`);
    // Past the particle, onto the capsule; and the box and sphere through the capsule variant
    const past = await world.raycast([0, 2, 6], [0, 0, -1]);
    assert.equal(past?.body, cap);
    assert.equal((await world.raycast([6, 6, 0], [0, -1, 0]))?.body, box);
    assert.equal((await world.raycast([-6, 6, 0], [0, -1, 0]))?.body, ball);
    assert.ok(Math.abs((await world.raycast([-6, 6, 0], [0, -1, 0]))!.distance - 3.5) < 1e-5);
    // Query snapshots (STE-3344) have the capsule kernel: a World holding a capsule snapshots, and the same ray finds it
    const snap = await world.querySnapshot();
    const seen = snap.raycast({ origin: [0, 2, 6], direction: [0, 0, -1] });
    assert.equal(seen?.body, cap);
    assert.ok(Math.abs(seen!.distance - past!.distance) < 1e-4, `${seen!.distance} vs the GPU's ${past!.distance}`);
  } finally {
    world.destroy();
  }
});

// --- A pile -----------------------------------------------------------------------------------------

gpuTest('a pile of 1,000 dynamic capsules (with some boxes and spheres) in a bin stays finite and settles', async (device) => {
  const world = await World.create({ device, maxBodies: 1300 });
  try {
    world.addBox({ size: [12, 1, 12], position: [0, -0.5, 0], fixed: true });
    for (const [x, z, sx, sz] of [[6.5, 0, 1, 12], [-6.5, 0, 1, 12], [0, 6.5, 12, 1], [0, -6.5, 12, 1]]) world.addBox({ size: [sx, 14, sz], position: [x, 7, z], fixed: true });
    let seed = 13;
    const rand = () => ((seed = (Math.imul(seed, 1103515245) + 12345) >>> 0) / 2 ** 32);
    const bodies: Body[] = [];
    for (let k = 0; k < 1200; k++) {
      const position: Vec3 = [(k % 10) - 4.5 + (rand() - 0.5) * 0.1, 1 + Math.floor(k / 100) * 1.1, (Math.floor(k / 10) % 10) - 4.5 + (rand() - 0.5) * 0.1];
      const t = qnormalize(quat(), [rand() - 0.5, rand() - 0.5, rand() - 0.5, rand() - 0.5]);
      const rotation: Quat = [t[0], t[1], t[2], t[3]];
      if (k % 12 === 5) bodies.push(world.addBox({ size: [0.3 + rand() * 0.3, 0.3 + rand() * 0.3, 0.3 + rand() * 0.3], position, rotation })!);
      else if (k % 12 === 11) bodies.push(world.addSphere({ radius: 0.15 + rand() * 0.15, position })!);
      else bodies.push(world.addCapsule({ radius: 0.08 + rand() * 0.08, halfLength: 0.05 + rand() * 0.3, position, rotation })!);
    }
    assert.equal(bodies.filter((b) => b.shape === 'capsule').length, 1000);
    steps(world, 1200);
    await world.read();
    let fastest = 0, lowest = Infinity, outside = 0;
    for (const b of bodies) {
      assert.ok([...b.position, ...b.rotation, ...b.velocity, ...b.angularVelocity].every(Number.isFinite), 'finite');
      fastest = Math.max(fastest, norm(b.velocity));
      lowest = Math.min(lowest, b.position[1]);
      if (Math.abs(b.position[0]) > 6 || Math.abs(b.position[2]) > 6) outside++;
    }
    const moving = bodies.filter((b) => norm(b.velocity) > 0.02).length;
    const counters = await world.solver.readCounters();
    console.log(`pile of 1,000 capsules after 20 s: ${moving} of ${bodies.length} above 2 cm/s, fastest ${fastest.toExponential(2)} m/s, lowest centre y ${lowest.toFixed(4)}, ${outside} outside the bin; ${counters.manifolds} pairs, ${counters.contacts} contacts, overflow ${counters.overflow}`);
    assert.equal(counters.overflow, 0);
    assert.equal(outside, 0, 'none escaped the bin');
    assert.ok(lowest > 0.05, `nothing sank into the floor: ${lowest}`);
    // Settled: a capsule rolling freely on the floor keeps rolling (no rolling resistance), so a few may still move
    assert.ok(moving <= 12, `settled: ${moving} bodies above 2 cm/s`);
    assert.ok(fastest < 0.5, `settled: fastest ${fastest} m/s`);
  } finally {
    world.destroy();
  }
});

// --- Drawing (not viewable here: no canvas, no browser) ----------------------------------------------

const load = (path: string) => import(`three/src/renderers/${path}.js`);

gpuTest("BodyMesh 'capsule' draws the World's capsules from a unit capsule whose straight part spans |y| <= 0.5", async (device) => {
  // The vertex mapping (src/lib/mesh.ts) stretches |y| <= 0.5 over the segment and moves each cap, scaled
  // by the diameter, to its end: that needs Three's CapsuleGeometry(0.5, 1) to be a radius-0.5 cylinder
  // there and radius-0.5 half balls about y = ±0.5 beyond
  const unit = new THREE.CapsuleGeometry(0.5, 1, 8, 16).getAttribute('position');
  let worst = 0;
  for (let k = 0; k < unit.count; k++) {
    const [x, y, z] = [unit.getX(k), unit.getY(k), unit.getZ(k)];
    worst = Math.max(worst, Math.abs(Math.hypot(x, Math.max(Math.abs(y) - 0.5, 0), z) - 0.5));
    assert.ok(Math.abs(y) <= 1 + 1e-6);
  }
  assert.ok(worst < 1e-6, `unit capsule off its radius by ${worst}`);

  const [{ default: Backend }, { default: Attributes }, { default: Info }] = await Promise.all([load('webgpu/WebGPUBackend'), load('common/Attributes'), load('common/Info')]);
  const backend = new Backend();
  backend.device = device;
  const info = new Info();
  const renderer = { init: async () => {}, backend, _attributes: new Attributes(backend, info), info } as unknown as THREE.WebGPURenderer;
  const world = await World.create({ renderer, maxBodies: 8 });
  try {
    world.addBox({ size: [1, 1, 1] });
    const a = world.addCapsule({ radius: 0.1, halfLength: 0.4, position: [0, 1, 0] })!;
    world.addSphere({ radius: 0.2, position: [1, 1, 0] });
    const b = world.addCapsule({ radius: 0.2, halfLength: 0, position: [2, 1, 0] })!;
    const capsules = new BodyMesh(world, { bodies: 'capsule' });
    const boxes = new BodyMesh(world);
    world.step();
    capsules.refresh();
    boxes.refresh();
    assert.equal(capsules.geometry.instanceCount, 2);
    assert.equal(boxes.geometry.instanceCount, 1);
    assert.deepEqual([...(capsules as unknown as { ids: THREE.StorageInstancedBufferAttribute }).ids.array].slice(0, 2), [a.index, b.index]);
    a.remove();
    world.step();
    capsules.refresh();
    assert.equal(capsules.geometry.instanceCount, 1);
    capsules.dispose();
    boxes.dispose();
  } finally {
    world.destroy();
  }
});
