// Cost of a skeleton-coupled scene (STE-3655, D2-7; docs/SKELETON_COUPLING_DESIGN.md §9.3 "cape on a walking
// skeleton"): an n × n sheet hung behind a 20-bone skeleton, three Worlds stepped in lockstep with interleaved
// timing batches (wall time per step, queue drained per batch; the per-frame pose writes are inside the time):
//   none   the sheet on one static target (20 pins), no skeleton, no proxies: the sheet's own cost
//   bound  World.bindSkeleton: 20 bound bones, 13 capsule proxies, 20 pins skinned on two bones, poses written
//          by setPoses each frame, 2 steps a frame
//   spec   the same scene as a version 3 scene spec document (targets with tracks, a target group, capsule
//          bodies and drives, skinned pins) loaded by createSceneWorld, whose step() writes each frame from the
//          tracks; the document is built here from the same bone motion (not the file examples/ holds)
// (both start the bones at rest, unturned, and the first frame's pose is written before the first step); then GPU time per phase (timestamp queries, median of 10 isolated steps each) and the pairs, contacts and
// target links of the coupled rows. Tracking numbers, not a gate: the development machine is an M4 Max, so say
// nothing of an M1 or a GTX 1080 from these. Close other GPU work while it runs, and check
// `pgrep -fl "bench3d|bench2d"` first.
//
// Run: node --experimental-transform-types --no-warnings scripts/bench-skeleton.ts [n]
//   (n × n particles, default 35 = 1,225; 20 bones, 13 proxies, 20 pins at any n ≥ 20)
import { World, type Quat, type Vec3 } from '../src/lib/world.ts';
import { createSceneWorld, type SceneWorld } from '../src/scene/world3d.ts';
import type { BodySpec3D, ElementSpec, SceneSpec3D, TargetSpec } from '../src/scene/spec.ts';
import { device, skip } from '../tests-gpu/device.ts';

if (!device) {
  console.log(`skipped: ${skip}`);
  process.exit(0);
}
const n = Number(process.argv.slice(2).find((a) => !a.startsWith('--')) ?? 35);
const info = device.adapterInfo;
console.log(`adapter: ${[info?.vendor, info?.architecture, info?.description].filter(Boolean).join(' · ') || 'unknown'}`);

const SPACING = 0.02;
const DT = 1 / 120; // two steps a frame: 60 frames a second
const STEPS = 2;
const FRAMES = 600; // the tracks' length (a track that runs out holds still); a run steps about 1,000 times, 500 frames
const BONES = 20;
const PINS = 20;
const width = (n - 1) * SPACING;

// Bones (Z up): 8 along the spine (z 0.9 to 1.6, x 0, y 0), then 6 down each arm from the shoulder (x ±0.25)
const rest: Vec3[] = [];
for (let k = 0; k < 8; k++) rest.push([0, 0, 0.9 + 0.1 * k]);
for (const side of [1, -1]) for (let k = 0; k < 6; k++) rest.push([0.25 * side, 0, 1.5 - 0.1 * k]);
/** Bone b at frame f: it sways, and turns about z. A pure function of (b, f), so every row moves alike. */
function pose(b: number, f: number): [Vec3, Quat] {
  const a = 0.05 * f + 0.3 * b;
  const [x, y, z] = rest[b];
  const turn = 0.25 * Math.sin(a);
  return [[x + 0.04 * Math.sin(a), y + 0.03 * Math.sin(0.7 * a), z], [0, 0, Math.sin(turn / 2), Math.cos(turn / 2)]];
}
// 13 proxies: capsules on the 8 spine bones, and on the first 3 bones of the left arm and 2 of the right; 0.1 m along the bone's local z
const proxyBones = [...Array(8).keys(), 8, 9, 10, 14, 15];
const proxyRadius = 0.06;
// The sheet hangs behind the spine at y = -0.07 (the capsules' backs are at -0.06) from z = 1.6, top row pinned at PINS evenly spaced particles
const particleAt = (i: number, j: number): Vec3 => [-width / 2 + i * SPACING, -0.07, 1.6 - j * SPACING];
const pinned = Array.from({ length: PINS }, (_, k) => Math.round((k * (n - 1)) / (PINS - 1)));
/** Pin k is skinned on spine bones 6 and 7, weights from 1 to 0. */
const skinOf = (k: number): { bones: [number, number]; weights: [number, number] } => ({ bones: [6, 7], weights: [1 - k / (PINS - 1), k / (PINS - 1)] });
const pairs: [number, number][] = [];
for (let j = 0; j < n; j++) for (let i = 0; i < n; i++) {
  for (const [di, dj] of [[1, 0], [0, 1], [1, 1], [-1, 1], [2, 0], [0, 2]]) {
    const k = i + di, l = j + dj;
    if (k >= 0 && k < n && l < n) pairs.push([j * n + i, l * n + k]);
  }
}
const positions: number[] = [];
for (let j = 0; j < n; j++) for (let i = 0; i < n; i++) positions.push(...particleAt(i, j));

type Row = { world: World; step: () => void; frame: () => number; links: number };

async function plain(): Promise<Row> {
  const world = await World.create({ device: device!, maxBodies: 1, maxParticles: n * n, maxTargets: 1, dt: DT, gravity: [0, 0, -9.81] });
  const set = world.addParticles({ positions, mass: SPACING * SPACING, radius: 0.01, friction: 0.4 })!;
  world.addDistanceConstraints(set, pairs, { stiffness: 2e4 });
  const hook = world.addTarget({ position: [0, 0, 0] })!;
  world.attach(set, pinned, hook, { stiffness: 'pin' });
  let steps = 0;
  return { world, step: () => { world.step({ targetFraction: ((steps++ % STEPS) + 1) / STEPS }); }, frame: () => steps / STEPS, links: PINS };
}

async function bound(): Promise<Row> {
  const world = await World.create({ device: device!, maxBodies: 16, maxParticles: n * n, maxTargets: BONES, dt: DT, gravity: [0, 0, -9.81] });
  const set = world.addParticles({ positions, mass: SPACING * SPACING, radius: 0.01, friction: 0.4 })!;
  world.addDistanceConstraints(set, pairs, { stiffness: 2e4 });
  const matrices: number[] = [];
  for (let b = 0; b < BONES; b++) matrices.push(1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, ...rest[b], 1);
  const binding = world.bindSkeleton({
    skeleton: BONES,
    pose: matrices,
    proxies: proxyBones.map((bone) => ({ bone, capsule: { from: [0, 0, 0], to: [0, 0, 0.1], radius: proxyRadius } })),
  })!;
  const bones: number[] = [], weights: number[] = [];
  pinned.forEach((_, k) => {
    const { bones: b, weights: w } = skinOf(k);
    bones.push(b[0], b[1], 0, 0);
    weights.push(w[0], w[1], 0, 0);
  });
  binding.pin(set, pinned, { bones, weights });
  const poses = new Float64Array(7 * BONES);
  let steps = 0;
  const step = () => {
    const k = steps % STEPS, f = (steps - k) / STEPS;
    if (k === 0) {
      for (let b = 0; b < BONES; b++) {
        const [p, q] = pose(b, f);
        poses.set([...p, ...q], 7 * b);
      }
      binding.setPoses(poses);
    }
    world.step({ targetFraction: (k + 1) / STEPS });
    steps++;
  };
  return { world, step, frame: () => steps / STEPS, links: PINS };
}

function specOf(): SceneSpec3D {
  const bodies: BodySpec3D[] = proxyBones.map((bone) => {
    const p = rest[bone];
    // Capsule bodies lie along local y: turn it onto z (+90° about x), the segment's centre 0.05 m up the bone's z
    const S = Math.SQRT1_2;
    return {
      shape: 'capsule', size: [2 * proxyRadius, 2 * (0.05 + proxyRadius), 2 * proxyRadius], position: [p[0], p[1], p[2] + 0.05], rotation: [S, 0, 0, S],
      velocity: [0, 0, 0], angularVelocity: [0, 0, 0], mass: 0, inertia: [0, 0, 0], friction: 0.5, radius: 0.05 + proxyRadius,
    };
  });
  const targets: TargetSpec[] = [];
  for (let b = 0; b < BONES; b++) {
    const poses: number[] = [];
    for (let f = 0; f < FRAMES; f++) poses.push(...pose(b, f)[0], ...pose(b, f)[1]);
    targets.push({ name: `bone${b}`, position: rest[b], rotation: [0, 0, 0, 1], track: { stepsPerFrame: STEPS, poses } });
  }
  const elements: ElementSpec[] = pairs.map(([a, b]) => ({ type: 'distance', blocks: [{ particle: a }, { particle: b }], stiffness: 2e4 }));
  pinned.forEach((p, k) => {
    const { bones, weights } = skinOf(k);
    // The point in each bone's frame: the bones start unturned, so the offset from the bone
    const at = particleAt(p, 0);
    elements.push({ type: 'attachment', blocks: [null, { particle: p }], skin: { targets: bones, weights, anchors: bones.map((b) => [at[0] - rest[b][0], at[1] - rest[b][1], at[2] - rest[b][2]] as Vec3) }, stiffness: 'pin' });
  });
  return {
    version: 3, dimension: '3d', name: 'skeleton bench', seed: null, up: 'z', gravity: -9.81, hulls: [], bodies, constraints: [],
    particles: Array.from({ length: n * n }, (_, i) => ({ position: positions.slice(3 * i, 3 * i + 3) as Vec3, velocity: [0, 0, 0] as Vec3, mass: SPACING * SPACING, radius: 0.01, friction: 0.4 })),
    particleSets: [{ first: 0, count: n * n }], elements, targets, targetGroups: [{ first: 0, count: BONES }],
    drives: proxyBones.map((bone, body) => ({ target: bone, body, offset: { position: [0, 0, 0.05] as Vec3, rotation: [Math.SQRT1_2, 0, 0, Math.SQRT1_2] as Quat } })),
  };
}

async function spec(): Promise<Row> {
  const scene: SceneWorld = await createSceneWorld(specOf(), { device: device!, dt: DT });
  return { world: scene.world, step: () => scene.step(), frame: () => scene.steps / STEPS, links: PINS };
}

const runs: Record<string, Row> = { none: await plain(), bound: await bound(), spec: await spec() };
const names = Object.keys(runs);
for (let k = 0; k < 40; k++) for (const r of Object.values(runs)) r.step();
await device.queue.onSubmittedWorkDone();
const samples: Record<string, number[]> = Object.fromEntries(names.map((x) => [x, []]));
for (let round = 0; round < 6; round++) {
  for (const name of names) {
    for (let b = 0; b < 5; b++) {
      const t = performance.now();
      for (let k = 0; k < 30; k++) runs[name].step();
      await device.queue.onSubmittedWorkDone();
      samples[name].push((performance.now() - t) / 30);
    }
  }
}
const median = (xs: number[]) => xs.slice().sort((a, b) => a - b)[xs.length >> 1];
const mean = (xs: number[]) => xs.reduce((a, b) => a + b, 0) / xs.length;
const profiles: Record<string, Record<string, number>[]> = Object.fromEntries(names.map((x) => [x, []]));
for (let k = 0; k < 10; k++) {
  for (const name of names) {
    runs[name].world.solver.profileNextStep((p) => profiles[name].push(p));
    runs[name].step();
    await device.queue.onSubmittedWorkDone();
    await new Promise((done) => setTimeout(done, 2));
  }
}
const pairsSeen: Record<string, number[]> = Object.fromEntries(names.map((x) => [x, []]));
const contactsSeen: Record<string, number[]> = Object.fromEntries(names.map((x) => [x, []]));
for (let k = 0; k < 40; k++) {
  for (const name of names) {
    runs[name].step();
    const c = await runs[name].world.solver.readCounters();
    pairsSeen[name].push(c.pairs);
    contactsSeen[name].push(c.contacts);
  }
}
for (const name of names) {
  const ps = profiles[name];
  const gpu = ps.length ? ['total', 'collision', 'solve'].map((k) => `${k} ${median(ps.map((p) => p[k])).toFixed(3)}`).join(', ') : 'no timestamps';
  console.log(`${name.padEnd(5)}: wall ${median(samples[name]).toFixed(3)} ms/step median of ${samples[name].length} batches (min ${Math.min(...samples[name]).toFixed(3)}); GPU ms ${gpu}; pairs ${mean(pairsSeen[name]).toFixed(0)} mean / ${Math.max(...pairsSeen[name])} max, contacts ${mean(contactsSeen[name]).toFixed(0)} / ${Math.max(...contactsSeen[name])} a step`);
}
console.log(`${n * n} particles, ${BONES} bones, ${proxyBones.length} capsule proxies, ${PINS} skinned pins, ${STEPS} steps a frame (dt ${DT.toFixed(5)}); frames used: ${runs.spec.frame().toFixed(0)} of ${FRAMES}`);
console.log(`wall change against the sheet alone: bound ${((median(samples.bound) / median(samples.none) - 1) * 100).toFixed(1)}%, spec ${((median(samples.spec) / median(samples.none) - 1) * 100).toFixed(1)}%; spec against bound ${((median(samples.spec) / median(samples.bound) - 1) * 100).toFixed(1)}%`);
for (const r of Object.values(runs)) r.world.destroy();
process.exit(0);
