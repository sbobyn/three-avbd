// World.save and World.restore (STE-3347 slice 1: rigid bodies, joints, sleep; docs/API.md "Save and
// restore"). A reference World steps N, saves (so both runs wait at the same point), steps M more (600,
// the roadmap's L2 count) and saves again; a second World built by the same code restores the first
// snapshot and steps the same M. Both drain their readbacks after every step, so adaptation and sleep
// reads land at the same steps in both (the World's asynchronous reads land by thread timing
// otherwise: docs/FINDINGS.md Stage 8o).
//
// Bounds stated before running (M4 Max, Dawn): after the M steps, every section the snapshot holds
// identical to the byte (bodies, joints, joint info, colours, counters, sleep state and the rest), and
// the World's and solver's CPU state equal, on a settled pile with sleep (woken and kicked after the
// restore), a dropped ragdoll pile (capsules, hinges, swing-twist joints) and a swinging chain whose
// joints break before and after the save. Exempt, by a control run without any restore: the sections
// atomic appends fill (APPEND_ORDERED), whose record order differs between any two runs. The snapshot
// survives structuredClone and a Blob unchanged; an unknown version, a truncated buffer and an altered
// section throw World.SnapshotError with no GPU call; a World built differently is refused.

import assert from 'node:assert/strict';
import { buildRagdollPile, pileLayout, worldOptions } from '../examples/ragdoll-pile-scene.ts';
import * as THREE from 'three/webgpu';
import { type Body, type Cloth, type CompoundPart, type Target, type TargetGroup, World, type WorldSnapshot } from '../src/lib/index.ts';
import { BodyPool } from '../src/lib/pool.ts';
import { gridMesh } from '../tests/helpers/meshes.ts';
import { gpuTest } from './device.ts';

/** The World's readbacks in flight, landed (World.save does the same). */
const drain = (world: World) => (world as unknown as { drain(): Promise<void> }).drain();
async function run(world: World, n: number, at?: (k: number) => void): Promise<void> {
  for (let k = 0; k < n; k++) {
    at?.(k);
    world.step();
    await drain(world);
  }
}

/** Sections that differ between two snapshots, with how many bytes; CPU header fields compared too. */
function diff(a: WorldSnapshot, b: WorldSnapshot): string[] {
  const out: string[] = [];
  for (const { name } of a.header.sections) {
    const x = a.sections[name], y = b.sections[name];
    if (!y || x.byteLength !== y.byteLength) {
      out.push(`${name}: size ${x.byteLength} vs ${y?.byteLength}`);
      continue;
    }
    let n = 0;
    for (let i = 0; i < x.length; i++) if (x[i] !== y[i]) n++;
    if (n) out.push(`${name}: ${n} bytes`);
  }
  const wa = a.header.world, wb = b.header.world;
  for (const key of ['steps', 'sleepStep', 'broken', 'joints', 'cold'] as const) {
    if (JSON.stringify(wa[key]) !== JSON.stringify(wb[key])) out.push(`world.${key}`);
  }
  const sa = a.header.solver, sb = b.header.solver;
  for (const key of ['stepCount', 'skippedSteps', 'colorCap', 'parity', 'capacities', 'freeSlots'] as const) {
    if (JSON.stringify(sa[key]) !== JSON.stringify(sb[key])) out.push(`solver.${key}`);
  }
  return out;
}

/**
 * Sections written by atomic appends, whose record order (not content) changes from run to run with
 * thread timing; the steps sort what they read from them (FINDINGS Stage 8o), so results don't. The
 * control test shows two uninterrupted runs differ in these too.
 */
const APPEND_ORDERED = new Set(['grid', 'pairs', 'adjacency', 'contacts0', 'contacts1', 'manifolds0', 'manifolds1', 'manifoldHash', 'parked']);
const strict = (d: string[]) => d.filter((line) => !APPEND_ORDERED.has(line.split(':')[0]));

/** A ground, a 3 × 3 grid of 5-box columns and four hulls: it settles and sleeps within a few hundred steps. */
async function pile(device: GPUDevice): Promise<{ world: World; boxes: Body[] }> {
  const world = await World.create({ device, maxBodies: 64, sleep: true });
  world.addBox({ size: [20, 1, 20], position: [0, -0.5, 0], fixed: true });
  const boxes: Body[] = [];
  for (let c = 0; c < 9; c++) for (let i = 0; i < 5; i++) {
    boxes.push(world.addBox({ size: [1, 1, 1], position: [(c % 3) * 2.5 - 2.5, 0.5 + i * 1.02, Math.floor(c / 3) * 2.5 - 2.5], rotation: [0, Math.sin(0.01 * (c + i)), 0, Math.cos(0.01 * (c + i))] })!);
  }
  // Four tetrahedral hulls on the ground beside the columns (hull records: geometry by reference)
  for (let k = 0; k < 4; k++) world.addHull({ points: [-0.2, 0, -0.2, 0.2, 0, -0.2, 0, 0, 0.25, 0, 0.35, 0], position: [-5 + 1.2 * k, 0.4, 4] });
  return { world, boxes };
}

/** Reference: N steps, save, M steps (with `act` at step k of them), save. Restored: rebuild, restore, the same M. */
async function compare<S extends { world: World }>(build: () => Promise<S>, n: number, m: number, act: (scene: S, k: number) => void, transport: (s: WorldSnapshot) => Promise<WorldSnapshot> | WorldSnapshot = (s) => s) {
  const a = await build();
  await run(a.world, n);
  const t0 = performance.now();
  const saved = await a.world.save();
  const saveMs = performance.now() - t0;
  await run(a.world, m, (k) => act(a, k));
  const end = await a.world.save();
  a.world.destroy();

  const b = await build();
  const carried = await transport(saved);
  const t1 = performance.now();
  await b.world.restore(carried);
  const restoreMs = performance.now() - t1;
  assert.equal(b.world.stepCount, n);
  await run(b.world, m, (k) => act(b, k));
  const resumed = await b.world.save();
  b.world.destroy();
  return { saved, end, resumed, saveMs, restoreMs };
}

gpuTest('World snapshot: a pile with sleep resumes bit-identically, through a wake', async (device) => {
  const N = 300, M = 600;
  const { saved, end, resumed, saveMs, restoreMs } = await compare(() => pile(device), N, M, (s, k) => {
    if (k === 30) s.boxes[22].wake();
    if (k === 60) s.boxes[44].set({ velocity: [0, 3, 0] });
  });
  const counts = saved.header.world.sleepCounts as { sleeping: number; awake: number } | null;
  const bytes = saved.header.sections.reduce((t, s) => t + s.bytes, 0);
  console.log(`pile with sleep: saved at ${N} (${counts?.sleeping} asleep, ${counts?.awake} awake), ${bytes} bytes in ${saved.header.sections.length} sections, save ${saveMs.toFixed(1)} ms, restore ${restoreMs.toFixed(1)} ms`);
  assert.ok(counts && counts.sleeping > 0, 'some bodies asleep at the save');
  assert.ok(end.header.solver.skippedSteps >= 0);
  console.log(`  differing (append order): ${diff(end, resumed).join(', ') || 'none'}`);
  assert.deepEqual(strict(diff(end, resumed)), []);
});

gpuTest('World snapshot: a ragdoll pile (capsules, hinges, swing-twist) resumes bit-identically', async (device) => {
  const count = 12;
  const build = async () => {
    const world = await World.create({ device, ...worldOptions(pileLayout(count)) });
    const scene = buildRagdollPile(world, count);
    return { world, scene };
  };
  const { saved, end, resumed } = await compare(build, 90, 600, () => {});
  console.log(`ragdoll pile (${count}): ${saved.header.structure.bodies} bodies, ${saved.header.structure.joints} joints, ${saved.header.sections.reduce((t, s) => t + s.bytes, 0)} bytes`);
  assert.ok(saved.header.structure.joints > 0);
  console.log(`  differing (append order): ${diff(end, resumed).join(', ') || 'none'}`);
  assert.deepEqual(strict(diff(end, resumed)), []);
});

gpuTest('World snapshot: joints a readback saw break stay broken after the restore, and the rest resume bit-identically', async (device) => {
  // A chain of five 1 kg boxes under a fixed anchor, swinging; joints break past 25 N (the top ones carry more)
  const build = async () => {
    const world = await World.create({ device, maxBodies: 16 });
    world.readbackEvery = 5;
    const anchor = world.addBox({ size: [0.4, 0.4, 0.4], position: [0, 8, 0], fixed: true })!;
    const links: Body[] = [];
    for (let i = 0; i < 5; i++) links.push(world.addBox({ size: [0.4, 0.4, 0.4], position: [0.5 * (i + 1), 8, 0], massProperties: { mass: 1, moments: [0.03, 0.03, 0.03] } })!);
    const joints = links.map((b, i) => world.addJoint(i ? links[i - 1] : anchor, b, { type: 'ball', anchorA: [0.25, 0, 0], anchorB: [-0.25, 0, 0], breakForce: 25, breakOnPull: true }));
    world.addBox({ size: [20, 1, 20], position: [0, -0.5, 0], fixed: true });
    return { world, joints };
  };
  const { saved, end, resumed } = await compare(build, 60, 600, () => {});
  const broken = saved.header.world.broken;
  console.log(`chain: ${broken.length} of 5 joints broken at the save (placed ${broken.join(', ')}), ${end.header.world.broken.length} at the end`);
  assert.ok(broken.length >= 1, 'a joint broke before the save');
  assert.deepEqual(resumed.header.world.broken, end.header.world.broken);
  assert.deepEqual(strict(diff(end, resumed)), []);
});

/**
 * A flag in the wind (aero, bending, damping, a strain limit, tethers, compensated positions): one
 * corner pinned in the world, one pinned to a target swaying every step, one held softly by a target
 * group's member set every step; a sphere dropped through it onto a ground box.
 */
async function windCloth(device: GPUDevice): Promise<{ world: World; cloth: Cloth; target: Target; group: TargetGroup }> {
  const world = await World.create({ device, maxBodies: 8, maxParticles: 1024, maxTargets: 8, dt: 1 / 120, iterations: 20, positionPrecision: 'compensated' });
  world.wind = { velocity: [8, 0, 1.5], gust: 0.4 };
  world.addBox({ size: [6, 1, 6], position: [0.6, -0.5, 0], fixed: true });
  world.addSphere({ radius: 0.15, position: [0.7, 2.6, 0.05], density: 200 });
  const cloth = world.addCloth(new THREE.PlaneGeometry(1.2, 0.8, 24, 16), {
    matrix: new THREE.Matrix4().makeTranslation(0.6, 1.6, 0), density: 0.15, stretch: 2e4, bending: 1e-4, damping: 0.02,
    pins: [0], aero: true, strainLimit: 0.02, tethers: true,
  })!;
  const target = world.addTarget({ position: [0, 1.2, 0] })!;
  world.attach(cloth.set, 16 * 25, target, { stiffness: 'pin' });
  const group = world.addTargets(2, [1.2, 2.0, 0, 0, 0, 0, 1, 1.2, 1.2, 0, 0, 0, 0, 1])!;
  world.attach(cloth.set, 24, group.target(0), { stiffness: 5e3 });
  return { world, cloth, target, group };
}
const sway = (scene: { world: World; target: Target; group: TargetGroup }) => {
  const t = scene.world.stepCount / 120;
  scene.target.set({ position: [0.1 * Math.sin(3 * t), 1.2, 0.05 * Math.cos(2 * t)] });
  scene.group.setPoses([1.2, 2.0 + 0.1 * Math.sin(5 * t), 0, 0, 0, 0, 1, 1.2, 1.2, 0, 0, 0, 0, 1]);
};

gpuTest('World snapshot: a flag in the wind with world, target and group pins and a sphere through it resumes bit-identically', async (device) => {
  const { saved, end, resumed } = await compare(() => windCloth(device), 120, 600, (s) => sway(s));
  const bytes = saved.header.sections.reduce((t, x) => t + x.bytes, 0);
  console.log(`wind cloth: ${bytes} bytes; differing (append order): ${diff(end, resumed).join(', ') || 'none'}`);
  assert.ok(saved.header.world.targets && saved.header.world.targets.singles.length === 1 && saved.header.world.targets.groups.length === 1);
  assert.ok(saved.header.sections.some((x) => x.name === 'targets'));
  assert.deepEqual(strict(diff(end, resumed)), []);
  // The resumed World reads its particles back as the saved one would
  const a = await windCloth(device);
  await a.world.restore(saved);
  const p = a.cloth.set.positions;
  assert.ok(p.every(Number.isFinite) && p.length === a.cloth.set.count * 3);
  a.world.destroy();
});

/**
 * Compounds (an L of boxes, a capsule dumbbell, a chair with capsule legs) dropped on a
 * rolling heightfield, and boxes on a static mesh beside it; sleep on. `nudge` raises one interior height.
 */
async function terrain(device: GPUDevice, nudge = 0): Promise<{ world: World }> {
  const world = await World.create({ device, maxBodies: 64, sleep: true });
  const n = 17, size = 8;
  const heights = new Float64Array(n * n);
  for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) heights[i * n + j] = 0.3 * Math.sin(0.9 * j) * Math.cos(0.7 * i);
  heights[8 * n + 8] += nudge; // an interior height (0.185 m), well inside the range: the bounds stay
  world.addHeightfield({ heights, rows: n, columns: n, size: [size, size], friction: 0.6 });
  world.addStaticMesh(gridMesh(8, 8, 0.5, (x, z) => 0.05 * (x + z), true), { friction: 0.6, position: [8, 0, 0] });
  const L: CompoundPart[] = [{ shape: 'box', size: [0.6, 0.15, 0.15] }, { shape: 'box', size: [0.15, 0.5, 0.15], position: [-0.22, 0.32, 0] }];
  const dumbbell: CompoundPart[] = [{ shape: 'sphere', radius: 0.15, position: [-0.3, 0, 0] }, { shape: 'sphere', radius: 0.15, position: [0.3, 0, 0] }, { shape: 'capsule', radius: 0.05, halfLength: 0.25, rotation: [0, 0, Math.SQRT1_2, Math.SQRT1_2] }];
  const chair: CompoundPart[] = [
    { shape: 'box', size: [0.45, 0.05, 0.45], position: [0, 0.45, 0] },
    { shape: 'box', size: [0.45, 0.45, 0.05], position: [0, 0.7, -0.2] },
    ...[[-0.18, -0.18], [0.18, -0.18], [-0.18, 0.18], [0.18, 0.18]].map(([x, z]) => ({ shape: 'capsule', radius: 0.025, halfLength: 0.2, position: [x, 0.22, z] }) as CompoundPart),
  ];
  for (let k = 0; k < 18; k++) {
    const a = 0.37 * k;
    const position: [number, number, number] = [-2.5 + (k % 6), 1.2 + 0.5 * Math.floor(k / 6), -1.5 + 1.2 * Math.floor(k / 6)];
    const rotation: [number, number, number, number] = [Math.sin(a) * 0.3, Math.sin(a / 2), 0, Math.cos(a / 2)];
    const l = Math.hypot(...rotation);
    world.addCompound({ parts: [L, dumbbell, chair][k % 3], position, rotation: rotation.map((v) => v / l) as [number, number, number, number], density: 500, friction: 0.5 });
  }
  for (let k = 0; k < 6; k++) world.addBox({ size: [0.4, 0.4, 0.4], position: [7 + (k % 3) * 0.8, 1 + 0.5 * Math.floor(k / 3), -0.5 + 0.3 * k] });
  return { world };
}

gpuTest('World snapshot: compounds on a heightfield and boxes on a static mesh resume bit-identically; other terrain is refused', async (device) => {
  const { saved, end, resumed } = await compare(() => terrain(device), 90, 600, () => {});
  const sections = saved.header.sections.reduce((t, x) => t + x.bytes, 0);
  console.log(`terrain: ${saved.header.structure.bodies} bodies, ${sections} bytes of sections, geometry by reference ${saved.header.world.geometry.bytes} bytes (hash ${saved.header.world.geometry.hash}); differing (append order): ${diff(end, resumed).join(', ') || 'none'}`);
  assert.ok(saved.header.world.geometry.bytes > 0);
  assert.ok(!saved.header.sections.some((x) => x.name === 'hulls'));
  assert.deepEqual(strict(diff(end, resumed)), []);
  // A terrain one height different (same bounds, so the same body records) has other geometry records
  const other = await terrain(device, 0.01);
  await assert.rejects(other.world.restore(saved), (e: Error) => e instanceof World.SnapshotError && /hulls, static meshes, heightfields or compounds differ/.test(e.message));
  other.world.destroy();
});

const FIXED = { growth: 'fixed', pairs: 4096, contacts: 8192, manifolds: 4096, joints: 256, hullVec4s: 4096 } as const;

/**
 * A ground, a sensor gate reporting contacts, a platform moved by
 * moveTo, boxes (every other one reporting) with a standing force on one, and a pool of spheres
 * with four leases, one given back (so the next lease takes a slot freed out of order). Pools need
 * fixed storage, which has no sleep: `pooled` false is the same scene with sleep and no pool.
 */
async function busy(device: GPUDevice, pooled: boolean) {
  const world = await World.create({ device, maxBodies: 48, ...(pooled ? { storage: FIXED } : { sleep: true }) });
  // A readback every step: contact events are delivered, and Body.position (an impulse's point) is current
  world.readbackEvery = 1;
  world.addBox({ size: [20, 1, 20], position: [0, -0.5, 0], fixed: true });
  const gate = world.addBox({ size: [2, 0.5, 2], position: [3, 1.5, 0], fixed: true, sensor: true, reportContacts: true })!;
  const platform = world.addBox({ size: [2, 0.2, 2], position: [-3, 1, 0], fixed: true })!;
  const boxes: Body[] = [];
  for (let i = 0; i < 8; i++) {
    const position: [number, number, number] = i < 2 ? [3 + 0.3 * i, 6 + 4 * i, 0.2 * i] : i < 4 ? [-3 + 0.4 * (i - 2), 2 + 1.1 * (i - 2), 0] : [-6 + 1.5 * (i - 4), 0.5, 4];
    boxes.push(world.addBox({ size: [0.6, 0.6, 0.6], position, reportContacts: i % 2 === 0 })!);
  }
  const made = pooled ? await BodyPool.create(world, { capacity: 6, template: { kind: 'sphere', options: { radius: 0.3 } } }) : null;
  assert.ok(!made || made.ok);
  const pool = made?.ok ? made.pool : null;
  const lease = (k: number) => pool ? (pool.tryAcquire({ position: [-1 + 0.7 * k, 3 + 0.5 * k, -4], rotation: [0, 0, 0, 1] }) as { ok: true; body: Body }).body : null;
  const leases = [0, 1, 2, 3].map(lease);
  if (pool) pool.release(leases[1]!);
  boxes[4].applyForce([2, 0, 0]);
  return { world, gate, platform, boxes, pool, leases, lease };
}

for (const pooled of [true, false]) gpuTest(`World snapshot: forces, impulses, moveTo, a sensor and contact reporting ${pooled ? 'with a body pool' : 'with sleep'} resume bit-identically, events and all`, async (device) => {
  const N = 61, M = 300; // odd: the watch's set parity is 1 at the save
  type Scene = Awaited<ReturnType<typeof busy>>;
  // Steps after the save: more leases, a release, impulses and moves, the same in both runs
  const act = (s: Scene, k: number) => {
    if (k === 20) s.leases.push(s.lease(4));
    if (k === 40) s.pool?.release(s.leases[0]!);
    if (k === 60) s.leases.push(s.lease(5));
    if (k % 50 === 10) s.boxes[5].applyImpulse([0, 2, 0.3], s.boxes[5].position);
    if (k === 90) s.platform.moveTo([-3, 1.5, 0.5]);
    if (k === 150) s.boxes[4].clearForces();
  };
  const listen = (world: World, after: number) => {
    const events: string[] = [];
    world.onContact((e) => { if (e.step > after) events.push(JSON.stringify([e.type, e.a.id, e.b.id, e.step, e.point, e.normal, e.impulse])); });
    return events;
  };
  const a = await busy(device, pooled);
  const eventsA = listen(a.world, N);
  await run(a.world, N);
  // Queued at the save: an impulse (with the standing force) and a moveTo; and a reporting body
  // removed since the last readback (its end event comes after the save, named by its kept identity;
  // with sleep a removal queues a wake, which save keeps since STE-3759)
  if (pooled) a.boxes[2].remove();
  a.boxes[6].applyImpulse([0.5, 1, 0]);
  a.platform.moveTo([-3, 1.3, 0]);
  const saved = await a.world.save();
  await run(a.world, M, (k) => act(a, k));
  const end = await a.world.save();
  a.world.destroy();

  const b = await busy(device, pooled);
  if (pooled) b.boxes[2].remove(); // the same commands, in order
  await b.world.restore(structuredClone(saved));
  const eventsB = listen(b.world, N);
  await run(b.world, M, (k) => act(b, k));
  const resumed = await b.world.save();
  b.world.destroy();

  const w = saved.header.world;
  console.log(`busy (${pooled ? 'pool' : 'sleep'}): saved ${w.pushes.forces.length} force, ${w.pushes.impulses.length} impulses, ${w.moves.length} move; contact watch ${w.contacts?.pairs} pairs; ${eventsA.length} events after the save (${eventsB.length} resumed); differing: ${diff(end, resumed).join(', ') || 'none'}`);
  assert.equal(w.pushes.forces.length, 1);
  assert.equal(w.pushes.impulses.length, 1);
  assert.equal(w.moves.length, 1);
  if (pooled) {
    assert.deepEqual(w.contacts?.retired, [[a.boxes[2].id, N]]);
    assert.ok(eventsA.some((e) => JSON.parse(e)[0] === 'end' && [JSON.parse(e)[1], JSON.parse(e)[2]].includes(a.boxes[2].id)), 'the removed body\'s end event');
  }
  assert.deepEqual(strict(diff(end, resumed)), []);
  assert.ok(eventsA.length > 0, 'contact events after the save');
  assert.ok(eventsA.some((e) => [JSON.parse(e)[1], JSON.parse(e)[2]].includes(a.gate.id)), 'the sensor reported after the save');
  assert.deepEqual([...eventsB].sort(), [...eventsA].sort());
  assert.deepEqual(resumed.header.world.contacts, end.header.world.contacts);
});

gpuTest('World snapshot (control): two uninterrupted runs differ only in append-ordered sections', async (device) => {
  const once = async () => {
    const { world } = await pile(device);
    await run(world, 300);
    await world.save();
    await run(world, 150);
    const s = await world.save();
    world.destroy();
    return s;
  };
  const d = diff(await once(), await once());
  console.log(`control, pile with sleep: differing ${d.join(', ') || 'none'}`);
  assert.deepEqual(strict(d), []);
});

gpuTest('World snapshot: structuredClone and a Blob carry it unchanged', async (device) => {
  const viaClone = await compare(() => pile(device), 40, 40, () => {}, (s) => structuredClone(s));
  assert.deepEqual(strict(diff(viaClone.end, viaClone.resumed)), []);
  const viaBlob = await compare(() => pile(device), 40, 40, () => {}, async (s) => {
    const blob = new Blob([World.encodeSnapshot(s)]);
    const back = World.decodeSnapshot(await blob.arrayBuffer());
    assert.deepEqual(diff(s, back), []);
    assert.deepEqual(back.header, s.header);
    return back;
  });
  assert.deepEqual(strict(diff(viaBlob.end, viaBlob.resumed)), []);
});

gpuTest('World snapshot: an unknown version, a truncated buffer or an altered section throws before any GPU call', async (device) => {
  const { world } = await pile(device);
  await run(world, 5);
  const snapshot = await world.save();
  const bytes = World.encodeSnapshot(snapshot);
  // Every GPU entry point a restore would use, counted
  const queue = device.queue as unknown as Record<string, (...args: unknown[]) => unknown>;
  const dev = device as unknown as Record<string, (...args: unknown[]) => unknown>;
  let calls = 0;
  const wrap = (o: Record<string, (...args: unknown[]) => unknown>, key: string) => {
    const original = o[key];
    o[key] = function (this: unknown, ...args: unknown[]) {
      calls++;
      return original.apply(this, args);
    };
    return () => { o[key] = original; };
  };
  const undo = [wrap(queue, 'writeBuffer'), wrap(queue, 'submit'), wrap(dev, 'createBuffer'), wrap(dev, 'createCommandEncoder')];
  try {
    const version = new Uint8Array(bytes);
    // Version 1 (every buffer whole; never shipped) is refused by number, as any other
    new DataView(version.buffer).setUint32(8, 1, true);
    assert.throws(() => World.decodeSnapshot(version), (e: Error) => e instanceof World.SnapshotError && /version 1 is not supported \(this build reads version 2 only/.test(e.message));
    await assert.rejects(world.restore({ ...snapshot, version: 1 }), (e: Error) => e instanceof World.SnapshotError && /version 1/.test(e.message));
    for (const cut of [4, 12, 40, bytes.byteLength >> 1, bytes.byteLength - 4]) {
      assert.throws(() => World.decodeSnapshot(bytes.subarray(0, cut)), (e: Error) => e instanceof World.SnapshotError && /truncated|AVBDSNAP/.test(e.message), `cut at ${cut}`);
    }
    const short = { ...snapshot, sections: { ...snapshot.sections, joints: snapshot.sections.joints.subarray(4) } };
    await assert.rejects(world.restore(short), (e: Error) => e instanceof World.SnapshotError && /truncated or altered/.test(e.message));
    await assert.rejects(world.restore({ format: 'nope' } as unknown as WorldSnapshot), World.SnapshotError);
    assert.equal(calls, 0, 'no GPU call');
  } finally {
    for (const u of undo) u();
  }
  world.destroy();
});

gpuTest('World snapshot: a World built differently is refused, and what is not covered yet throws by name', async (device) => {
  const a = await pile(device);
  await run(a.world, 20);
  const snapshot = await a.world.save();
  a.world.destroy();
  const b = await pile(device);
  b.world.addBox({ size: [1, 1, 1], position: [8, 0.5, 8] });
  await assert.rejects(b.world.restore(snapshot), (e: Error) => e instanceof World.SnapshotError && /not built as the saved one was/.test(e.message));
  b.world.destroy();
  // A body reporting contacts in only one of them
  const c = await pile(device);
  c.boxes[3].reportContacts = true;
  await assert.rejects(c.world.restore(snapshot), (e: Error) => e instanceof World.SnapshotError && /structure fingerprint differs/.test(e.message));
  c.world.destroy();
  const d = await World.create({ device, maxBodies: 8, sleep: true });
  // A queued wake was refused until STE-3759 (2026-12-05); it is saved now (tests-gpu/snapshot-sleep-queue.gpu.test.ts)
  d.addBox({ size: [1, 1, 1], position: [0, 0.5, 0] })!.wake();
  assert.equal((await d.save()).header.solver.sleep?.requests?.length, 1);
  d.destroy();
});
