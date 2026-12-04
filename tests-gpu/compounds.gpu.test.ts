// Compound bodies on the GPU (STE-3343 WC-10 slice 2, docs/WORLD_COLLIDERS_DESIGN.md §3, §9.2): geometryContacts'
// compound variant (src/avbd3d/gpu/wgsl-compound.ts) against the reference compound (src/avbd3d/ref/compound.ts).
//   - seeded single steps (the GPU given the reference's bodies and contacts, keys translated by compound-keys.ts, one
//     colour a body in the reference's order): an L and a dumbbell at rest on a floor, and in impact (falling at 3 m/s
//     onto the floor, onto a resting compound of their own kind and onto a box). Every reference contact is found at
//     the same point under the same key, nothing else is, and the poses agree;
//   - the compound variants compile beside every geometryContacts variant they can join;
//   - a pile of 1,000 compounds (L-blocks and dumbbells) settling through World.addCompound: a metric envelope over
//     three runs, with storage sized so that no step is held (each run is then the same every time);
//   - raycasts against a compound's parts.
// Bounds are stated before measuring and hold for the M4 Max only (docs/FINDINGS.md "Compounds on the GPU").

import assert from 'node:assert/strict';
import { BODY_FLOATS } from '../src/avbd3d/gpu/layout.ts';
import { compoundKey } from '../src/avbd3d/gpu/compound-keys.ts';
import { makeRaycastWGSL } from '../src/avbd3d/gpu/raycast.ts';
import { GpuSolver3D } from '../src/avbd3d/gpu/solver.ts';
import { makeEmitStagedWGSL, makeGeometryContactsWGSL } from '../src/avbd3d/gpu/wgsl-geometry.ts';
import { Rigid } from '../src/avbd3d/ref/body.ts';
import { childRolls, Compound } from '../src/avbd3d/ref/compound.ts';
import { Manifold } from '../src/avbd3d/ref/manifold.ts';
import { Solver } from '../src/avbd3d/ref/solver.ts';
import { type Body, type CompoundPart, type Quat, type Vec3, World } from '../src/lib/index.ts';
import { axisAngle, DUMBBELL_PARTS, floor, L_PARTS, refCompound } from '../tests/helpers/compounds.ts';
import { perturbedGravity } from './chaotic-counts.ts';
import { gpuTest } from './device.ts';

const dist = (x: ArrayLike<number>, y: ArrayLike<number>) => Math.hypot(x[0] - y[0], x[1] - y[1], x[2] - y[2]);
const manifolds = (s: Solver) => s.forces.filter((f): f is Manifold => f instanceof Manifold);
const norm = (a: ArrayLike<number>) => Math.hypot(a[0], a[1], a[2]);

type Scene = { name: string; build: (s: Solver) => void; at: (s: Solver, frame: number) => boolean };

/** Rest: settled for 2 s. Impact: the first frame the falling compound's manifolds have contacts. */
const touching = (body: () => Rigid) => (s: Solver) => manifolds(s).some((m) => (m.bodyA === body() || m.bodyB === body()) && m.contacts.length > 0);
let falling: Rigid;
const SCENES: Scene[] = [
  { name: 'L at rest', build: (s) => { floor(s); refCompound(s, L_PARTS, { position: [0, 0, 0.11] }); }, at: (_, f) => f === 120 },
  { name: 'dumbbell at rest', build: (s) => { floor(s); refCompound(s, DUMBBELL_PARTS, { position: [0, 0, 0.16] }); }, at: (_, f) => f === 120 },
  {
    name: 'L falling on an L',
    build: (s) => {
      floor(s);
      refCompound(s, L_PARTS, { position: [0, 0, 0.1] });
      falling = refCompound(s, L_PARTS, { position: [0.05, 0.02, 0.75], rotation: axisAngle([0.3, 1, 0.2], 0.4), velocity: [0, 0, -3] });
    },
    at: (s) => touching(() => falling)(s),
  },
  {
    name: 'dumbbell falling on the floor',
    build: (s) => { floor(s); falling = refCompound(s, DUMBBELL_PARTS, { position: [0, 0, 0.5], rotation: axisAngle([1, 0.2, 0], 0.3), velocity: [0, 0, -3] }); },
    at: (s) => touching(() => falling)(s),
  },
  {
    name: 'dumbbell falling on a dumbbell and a box',
    build: (s) => {
      floor(s);
      refCompound(s, DUMBBELL_PARTS, { position: [0, 0, 0.15] });
      new Rigid(s, [0.3, 0.3, 0.3], 1, 0.5, [0, 0.6, 0.15]);
      falling = refCompound(s, DUMBBELL_PARTS, { position: [0.3, 0.3, 0.7], rotation: axisAngle([0, 0, 1], 1.2), velocity: [0, 0, -3] });
    },
    at: (s) => touching(() => falling)(s),
  },
];

gpuTest('seeded single step: compounds at rest and in impact match the reference (contacts, keys, poses)', async (device) => {
  const report: string[] = [];
  for (const scene of SCENES) {
    const ref = new Solver();
    scene.build(ref);
    let frame = 0;
    while (!scene.at(ref, frame)) {
      ref.step();
      frame++;
      assert.ok(frame < 600, `${scene.name}: never reached`);
    }
    const gpu = new GpuSolver3D(device, ref, { spatialSort: false });
    gpu.params.matchNearest = false;
    gpu.params.faceBias = false;
    gpu.params.reuseContacts = false;
    gpu.params.startAtRest = false;
    gpu.params.massPenalty = false;
    gpu.seedFrom(ref);
    gpu.fixedColors = gpu.sequentialColors();
    gpu.step();
    ref.step();
    const where = `${scene.name}, frame ${frame}`;
    const [bodies, counters, contacts] = await Promise.all([gpu.readBodies(), gpu.readCounters(), gpu.readContactList()]);
    assert.equal(counters.overflow, 0, `${where}: overflow`);
    let expected = 0;
    let worstPoint = 0;
    let pairs = 0;
    for (const m of manifolds(ref)) {
      if (m.bodyA!.mass <= 0 && m.bodyB.mass <= 0) continue;
      const a = ref.bodies.indexOf(m.bodyA!);
      const b = ref.bodies.indexOf(m.bodyB);
      const children = m.childA >= 0 || m.childB >= 0;
      const rolling = children && (childRolls(m.bodyA!, m.childA) || childRolls(m.bodyB, m.childB));
      if (m.bodyA instanceof Compound && m.bodyB instanceof Compound && m.contacts.length) pairs++;
      for (const c of m.contacts) {
        expected++;
        const key = children ? compoundKey(c.feature >>> 0, Math.max(m.childA, 0), Math.max(m.childB, 0), rolling) : c.feature >>> 0;
        const g = contacts.find((k) => k.a === a && k.b === b && (k.feature | (k.rolling ? 0x20000000 : 0)) >>> 0 === key);
        assert.ok(g, `${where}: contact ${a}-${b} key ${key.toString(16)} at ${[...c.rA]} not found on the GPU (${contacts.filter((k) => k.a === a && k.b === b).map((k) => k.feature.toString(16))})`);
        worstPoint = Math.max(worstPoint, dist(g.rA, c.rA), dist(g.rB, c.rB));
      }
    }
    assert.equal(contacts.length, expected, `${where}: contact count`);
    let d = 0;
    ref.bodies.forEach((body, i) => {
      for (let k = 0; k < 3; k++) d = Math.max(d, Math.abs(bodies[i * BODY_FLOATS + k] - body.positionLin[k]));
      for (let k = 0; k < 4; k++) d = Math.max(d, Math.abs(bodies[i * BODY_FLOATS + 4 + k] - body.positionAng[k]));
    });
    // The falls onto a compound meet it, not only the floor
    if (/on an L|on a dumbbell/.test(scene.name)) assert.ok(pairs > 0, `${where}: no compound-compound child pair`);
    report.push(`${where}: ${expected} contacts (${pairs} compound-compound child pairs), worst point ${worstPoint.toExponential(2)} m, pose ${d.toExponential(2)}`);
    // Bounds stated before measuring: the box parity test's (1e-4 m points, 1e-5 poses)
    assert.ok(worstPoint < 1e-4, `${where}: contact points ${worstPoint}`);
    assert.ok(d < 1e-5, `${where}: pose diff ${d}`);
    assert.ok(ref.bodies.some((b) => b instanceof Compound));
    gpu.destroy();
  }
  console.log(report.join('\n'));
});

gpuTest('the compound variants compile beside every geometryContacts variant, emitStaged and the raycast', async (device) => {
  const codes: [string, string][] = [['emitStaged', makeEmitStagedWGSL(true)]];
  for (let k = 0; k < 16; k++) {
    const [capsules, heightfields, boxes, hulls] = [k & 1, k & 2, k & 4, k & 8].map(Boolean);
    codes.push([`geometryContacts ${k.toString(2)}`, makeGeometryContactsWGSL(capsules, heightfields, boxes, hulls, true)]);
    if (k < 4) codes.push([`raycast ${k.toString(2)}`, makeRaycastWGSL(capsules, true, heightfields, true)]);
  }
  for (const [name, code] of codes) {
    const info = await device.createShaderModule({ code }).getCompilationInfo();
    const errors = info.messages.filter((m) => m.type === 'error');
    assert.deepEqual(errors.map((m) => m.message), [], name);
  }
});

gpuTest('a ray hits a compound\'s parts: the nearest, with its normal', async (device) => {
  const world = await World.create({ device, maxBodies: 8 });
  try {
    // An L standing on its bar along x (y up): the bar 0.6 × 0.2 × 0.2 at y 0.1, the post's top at y 0.6, its axis at x -0.2
    const parts: CompoundPart[] = [
      { shape: 'box', size: [0.6, 0.2, 0.2], position: [0, 0.1, 0] },
      { shape: 'box', size: [0.2, 0.4, 0.2], position: [-0.2, 0.4, 0] },
      { shape: 'sphere', radius: 0.1, position: [0.4, 0.1, 0] },
    ];
    const L = world.addCompound({ parts, fixed: true })!;
    const cases: [Vec3, Vec3, number, Vec3][] = [
      [[-0.2, 2, 0], [0, -1, 0], 1.4, [0, 1, 0]], // the post's top
      [[0.1, 2, 0], [0, -1, 0], 1.8, [0, 1, 0]], // the bar's top
      [[2, 0.1, 0], [-1, 0, 0], 1.5, [1, 0, 0]], // the sphere's side
      [[-2, 0.5, 0], [1, 0, 0], 1.7, [-1, 0, 0]], // the post's side
    ];
    const hits = await world.raycasts(cases.map(([origin, direction]) => ({ origin, direction })));
    cases.forEach(([origin, , distance, normal], i) => {
      const hit = hits[i];
      assert.ok(hit && hit.body === L, `ray ${i} from ${origin}`);
      assert.ok(Math.abs(hit.distance - distance) < 1e-5, `ray ${i}: ${hit.distance} vs ${distance}`);
      assert.ok(norm([hit.normal[0] - normal[0], hit.normal[1] - normal[1], hit.normal[2] - normal[2]]) < 1e-5, `ray ${i}: normal ${hit.normal}`);
    });
    // Between the post and the sphere, above the bar: misses
    assert.equal(await world.raycast([0.15, 2, 0.15], [0, -1, 0]), null);
  } finally {
    world.destroy();
  }
});

// --- A pile ---------------------------------------------------------------------------------------------

/**
 * The pile, run k: gravity scaled by 1 + (-1)^k k·1e-6 (./chaotic-counts.ts; k 0 unperturbed). Geometry staging starts
 * at 4 manifolds a body slot (storage.perBody.staged), past the pile's demand, so no step overflows and none is held:
 * a held step keeps the contact records that fitted, which depend on thread timing, so default storage re-rolls the
 * pile every time (docs/FINDINGS.md 2026-12-04 "Two chaotic tests made deterministic").
 */
async function pileRun(device: GPUDevice, k: number) {
  const storage = { growth: 'adaptive' as const, perBody: { staged: 4 } };
  const world = await World.create({ device, maxBodies: 1100, storage, ...(k ? { gravity: perturbedGravity(k) } : {}) });
  try {
    world.addBox({ size: [12, 1, 12], position: [0, -0.5, 0], fixed: true });
    for (const [x, z, sx, sz] of [[6.5, 0, 1, 12], [-6.5, 0, 1, 12], [0, 6.5, 12, 1], [0, -6.5, 12, 1]]) world.addBox({ size: [sx, 14, sz], position: [x, 7, z], fixed: true });
    let seed = 29;
    const rand = () => ((seed = (Math.imul(seed, 1103515245) + 12345) >>> 0) / 2 ** 32);
    const bodies: Body[] = [];
    for (let i = 0; i < 1000; i++) {
      const position: Vec3 = [(i % 10) - 4.5 + (rand() - 0.5) * 0.1, 1 + Math.floor(i / 100) * 1.1, (Math.floor(i / 10) % 10) - 4.5 + (rand() - 0.5) * 0.1];
      const rotation = axisAngle([rand() - 0.5, rand() - 0.5, rand() - 0.5], rand() * Math.PI) as Quat;
      bodies.push(world.addCompound({ parts: i % 2 ? DUMBBELL_PARTS : L_PARTS, position, rotation, density: 500 })!);
    }
    assert.ok(bodies.every((b) => b?.shape === 'compound'));
    // Read every 10 steps, as an app reads, so adaptive storage grows with the pile
    const t0 = performance.now();
    for (let r = 0; r < 120; r++) {
      for (let s = 0; s < 10; s++) world.step();
      await world.read();
    }
    const seconds = (performance.now() - t0) / 1000;
    const storage = await world.readContactStorage();
    let fastest = 0, lowest = Infinity, outside = 0;
    for (const b of bodies) {
      assert.ok([...b.position, ...b.rotation, ...b.velocity, ...b.angularVelocity].every(Number.isFinite), 'finite');
      fastest = Math.max(fastest, norm(b.velocity));
      lowest = Math.min(lowest, b.position[1]);
      if (Math.abs(b.position[0]) > 6 || Math.abs(b.position[2]) > 6) outside++;
    }
    const moving = bodies.filter((b) => norm(b.velocity) > 0.02).length;
    const counters = await world.solver.readCounters();
    console.log(`pile of 1,000 compounds, k = ${k}, after 20 s (${seconds.toFixed(1)} s wall, M4 Max): ${moving} above 2 cm/s, fastest ${fastest.toExponential(2)} m/s, lowest centre y ${lowest.toFixed(4)}, ${outside} outside the bin; ${counters.manifolds} manifolds, ${counters.contacts} contacts, overflow ${counters.overflow}; overflowing steps ${storage.overflowSteps} (held ${storage.heldSteps})`);
    return { moving, lowest, outside, overflow: counters.overflow, overflowSteps: storage.overflowSteps };
  } finally {
    world.destroy();
  }
}

gpuTest('a pile of 1,000 compounds (L-blocks and dumbbells) in a bin stays finite and settles, three runs', async (device) => {
  const runs = [];
  for (const k of [0, 1, 2]) runs.push(await pileRun(device, k));
  const moving = runs.map((r) => r.moving);
  const median = [...moving].sort((a, b) => a - b)[1];
  console.log(`pile of 1,000 compounds, k = 0-2: ${moving.join(' ')} above 2 cm/s (median ${median})`);
  // Bounds stated before measuring, each run
  for (const [k, r] of runs.entries()) {
    // No step held, so each run is the same every time
    assert.equal(r.overflowSteps, 0, `run ${k}: a step overflowed storage`);
    assert.equal(r.overflow, 0);
    assert.equal(r.outside, 0, `run ${k}: none escaped the bin`);
    // An L's centre of mass lying flat is 0.1 m up, a dumbbell's 0.15 m: at most 2 cm sunk
    assert.ok(r.lowest > 0.08, `run ${k}: nothing sank into the floor: ${r.lowest}`);
  }
  // Settled: a dumbbell on its spheres rolls freely (no rolling resistance), so a few may still move.
  // 2026-12-04, lead-authorised (STE-3702): replaces `moving <= 20` on one run with default storage, which held 4 steps
  // of the pile and so varied from run to run: 56 runs on #214's and #236's branches had median 2 and up to 35 (one
  // above 20, one at 20, and a gate saw 24); on 43bcb63, unperturbed, 0-13 (median 3) over 20 runs, and k = 1-40 0-15
  // (median 2). Sized staging (as here), k = 1-60: median 1, 59 of 60 runs 0-7 and one 22 (k = 57), so the median of
  // the three runs is bounded, and any run at 30; k = 61-80 confirmed them (FINDINGS). These bounds fail that
  // distribution about once in 140 re-rolled trajectories (the old one failed 1 of these 116 default runs, and gates),
  // and catch every run moving 5 more bodies in 86 re-rolls of 100, where the old one caught 2.
  assert.ok(median <= 5, `settled: median ${median} bodies above 2 cm/s`);
  assert.ok(Math.max(...moving) <= 30, `settled: a run with ${Math.max(...moving)} bodies above 2 cm/s`);
  // The fastest body is logged above, not asserted. 2026-12-04, lead-authorised: the maximum of a long-tailed
  // distribution failed about 1 run in 40 with no code change (30-run distribution 0.012-0.325 m/s, one 0.57 seen);
  // old bound `fastest < 0.5` kept here for the record.
});
