// Cloth self-contact (STE-3691; docs/SELF_CONTACT_DESIGN.md §4, §7 and §11): the measurements S1 (vertex–triangle)
// and S2 (edge–edge, and the D2 bake-off of its broadphases) record against their predictions. Headless Dawn on this
// machine only (an M4 Max when this was written): nothing here is a claim for the M1 or the GTX 1080.
//
// `--edges` (default 'off,hash'): edge–edge to run each part with, 'hash' (the edge hash) or 'off' (vertex–triangle only,
// S1). The D2 bake-off's other arm, 'grid', ran from commit 835dd79 (FINDINGS 2026-12-09).
// Parts (`--parts`, default all):
//   cost    the 10K hanging cloth of scripts/nedo-bench.ts (examples/nedo-web-sim-cloth-scene.ts), our side: 'off' (no
//           self-contact, 2 mm radius), 'on' (vertex spheres, 5 mm: the bench's arm) and 'mesh-<edges>' (2 mm radius,
//           self-contact τ 4 mm) for each `--edges`. GPU time a step as the bench takes it: a timestamp pair on every
//           compute pass of each 5-step frame of the 2 s timeline, summed, over 5; p50 over `--runs` fresh worlds.
//   big     a flat hanging cloth of 316 × 316 vertices (99,856), two corners pinned, 'off' and 'mesh-<edges>' (τ 4 mm,
//           its 2 mm radius; storage 4 a body): GPU time a step over 1 s at 300 Hz, the same way.
//   layers  NeDO-Web-Sim's 3-layer scene in mesh mode (§4.1): three 1.1 m sheets of 30 × 30 segments, 8 mm apart, on
//           a sphere of r 0.2 m that settles 2 s then turns (examples/nedo-sheets-scene.ts's timeline, material,
//           iterations and dt 1/300), τ 4 mm, 2 mm radius, for each `--edges`. Every 5 steps to 4 s: edges through
//           triangles over all three sheets (each against itself and the others), finite, overflow; contacts and
//           colours; the rows of each kind at 2 s; GPU ms a step (timestamps on every pass, p50 over the run).
//   classify the 3-layer scene to 2 s (its settle) at τ 4, 8 and 12 mm for each `--edges`, and without self-contact:
//           each edge through a triangle at 2 s, by its endpoints' distance to that triangle and whether it is one of
//           a mutual pair (the edge crosses a triangle of an edge that crosses one of its own triangles: two edges
//           through each other) or a fan (two or more edges of one vertex through one triangle: a vertex through a
//           face).
//   twist   examples/nedo-twist-scene.ts in mesh mode (no spheres; τ 4 mm), for each `--edges`: crossings every 0.5 s
//           to 18 s, the waist at 6 and 12 s, finite, overflow, colours, GPU ms a step.
// `--pad` (default 'relative'): the candidate tests' pad for every mesh arm (§15).
// The layers part also reads the cloth's kinetic energy Σ ½ m v² and its fastest particle (§18; its α arms ran with
// `--mesh-alpha` and a library hook, both removed, recoverable from 251ea9b).
// `--edge-rows` (default 'independent'): how an edge–edge row treats a vertex–triangle row, for every mesh arm (§20).
// `--layers-to` (default 4): the layers part's end in s; the figures past it are null.
// The GPU quiet lock: `--lock <file>` takes it here (scripts/nedo-web-sim-timing.ts takeQuietLock, which also waits for
// every other GPU process); or run the script under a wrapper that holds it, without `--lock`.
//
// Run: node --experimental-transform-types --no-warnings scripts/self-contact-measure.ts [--lock <file>] [--parts cost,big,layers,classify,twist] [--edges off,hash] [--pad relative|directional] [--edge-rows independent|defer|align] [--layers-to 4] [--runs 3] [--json <file>]

import { writeFileSync } from 'node:fs';
import { parseArgs } from 'node:util';
import * as THREE from 'three/webgpu';
import { create, globals } from 'webgpu';
import type { MeshEdgeMode } from '../src/avbd3d/gpu/mesh-contact-stage.ts';
import { MESH_BIT, MESH_EDGE_BIT, type MeshEdgeRows, type MeshPad } from '../src/avbd3d/gpu/wgsl-mesh-contact.ts';
import type { Cloth, World } from '../src/lib/index.ts';
import { quantile, takeQuietLock } from './nedo-web-sim-timing.ts';

Object.assign(globalThis, globals);
const { values } = parseArgs({ options: { lock: { type: 'string' }, parts: { type: 'string', default: 'cost,big,layers,classify,twist' }, edges: { type: 'string', default: 'off,hash' }, pad: { type: 'string', default: 'relative' }, 'edge-rows': { type: 'string', default: 'independent' }, 'layers-to': { type: 'string', default: '4' }, runs: { type: 'string', default: '3' }, json: { type: 'string' } } });
const parts = new Set(values.parts!.split(','));
const modes = values.edges!.split(',') as MeshEdgeMode[];
for (const m of modes) if (!['hash', 'off'].includes(m)) throw new Error(`--edges: hash or off, not ${m}`);
const runs = Number(values.runs);
/** The candidate tests' pad for every mesh arm (docs/SELF_CONTACT_DESIGN.md §15). */
const pad = values.pad as MeshPad;
if (!['relative', 'directional'].includes(pad)) throw new Error(`--pad: relative or directional, not ${pad}`);
/** How an edge–edge row treats a vertex–triangle row of the same contact (docs/SELF_CONTACT_DESIGN.md §20). */
const edgeRows = values['edge-rows'] as MeshEdgeRows;
if (!['independent', 'defer', 'align'].includes(edgeRows)) throw new Error(`--edge-rows: independent, defer or align, not ${edgeRows}`);
/** The layers part's end (s, default 4; §18 ran 0.5 and 0 to 2 s). */
const layersTo = Number(values['layers-to']);
const release = values.lock ? await takeQuietLock(values.lock, 'self-contact-measure.ts') : () => {};

const gpu = create([]);
const adapter = (await gpu.requestAdapter())!;
const requiredFeatures = (['timestamp-query'] as GPUFeatureName[]).filter((f) => adapter.features.has(f));
const device = await adapter.requestDevice({
  requiredFeatures,
  requiredLimits: { maxStorageBufferBindingSize: adapter.limits.maxStorageBufferBindingSize, maxBufferSize: adapter.limits.maxBufferSize, maxStorageBuffersPerShaderStage: adapter.limits.maxStorageBuffersPerShaderStage },
});
(globalThis as { __dawn?: unknown }).__dawn = [gpu, adapter, device];
const errors: string[] = [];
device.onuncapturederror = (e) => { errors.push(e.error.message); };
const info = device.adapterInfo;
const out: Record<string, unknown> = { date: new Date().toISOString(), adapter: [info?.vendor, info?.architecture, info?.description].filter(Boolean).join(' · ') };
console.log(`adapter ${out.adapter}`);

const { World: Worlds } = await import('../src/lib/index.ts');
const nws = await import('../examples/nedo-web-sim-cloth-scene.ts');
const sheets = await import('../examples/nedo-sheets-scene.ts');
const twist = await import('../examples/nedo-twist-scene.ts');

// Pass timestamps (scripts/nedo-bench.ts's method), armed around the timed frames only
const CAP = 4096;
const querySet = device.features.has('timestamp-query') ? device.createQuerySet({ type: 'timestamp', count: CAP }) : null;
const resolveBuffer = device.createBuffer({ size: CAP * 8, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC });
const readback = device.createBuffer({ size: CAP * 8, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
let next = 0, armed = false;
const begin = GPUCommandEncoder.prototype.beginComputePass;
GPUCommandEncoder.prototype.beginComputePass = function (this: GPUCommandEncoder, descriptor?: GPUComputePassDescriptor) {
  if (armed && querySet && !descriptor?.timestampWrites && next + 2 <= CAP) {
    descriptor = { ...descriptor, timestampWrites: { querySet, beginningOfPassWriteIndex: next, endOfPassWriteIndex: next + 1 } };
    next += 2;
  }
  return begin.call(this, descriptor);
};
async function harvest(): Promise<number> {
  const n = next;
  next = 0;
  if (n === 0 || !querySet) return 0;
  const encoder = device.createCommandEncoder();
  encoder.resolveQuerySet(querySet, 0, n, resolveBuffer, 0);
  encoder.copyBufferToBuffer(resolveBuffer, 0, readback, 0, n * 8);
  device.queue.submit([encoder.finish()]);
  await readback.mapAsync(GPUMapMode.READ, 0, n * 8);
  const t = new BigUint64Array(readback.getMappedRange(0, n * 8).slice(0));
  readback.unmap();
  let sum = 0n;
  for (let i = 0; i < n; i += 2) sum += t[i + 1] - t[i];
  return Number(sum) / 1e6;
}
/** GPU ms a step of each `perFrame`-step frame from `from` to `to` steps (`before` poses targets or bodies). */
async function gpuFrames(world: World, from: number, to: number, perFrame: number, before?: (step: number) => void): Promise<number[]> {
  const step = () => { before?.(world.stepCount); world.step(); };
  while (world.stepCount < from) step();
  await world.read();
  const ms: number[] = [];
  while (world.stepCount < to) {
    armed = true;
    for (let k = 0; k < perFrame; k++) step();
    armed = false;
    await device.queue.onSubmittedWorkDone();
    ms.push((await harvest()) / perFrame);
  }
  if (world.error) throw world.error;
  return ms;
}
const r3 = (x: number) => Number(x.toFixed(3));

/** Edges through triangles over several cloths together (examples/nedo-twist-scene.ts countCrossings on their union). */
function crossingsOf(cloths: Cloth[]): number {
  let n = 0;
  const p: number[] = [], edges: number[] = [], tris: number[] = [];
  for (const c of cloths) {
    const pos = c.set.positions;
    for (const e of c.topology.edges) edges.push(n + e);
    for (const t of c.topology.triangles) tris.push(n + t);
    for (const x of pos) p.push(x);
    n += pos.length / 3;
  }
  return twist.countCrossings(p, edges, tris);
}

/** The 3-layer scene (examples/nedo-sheets-scene.ts's sphere, ground, material, dt and iterations), its 31 × 31 sheets 8 mm apart, edge–edge by `mode`. */
async function layerScene(selfThickness: number | null, mode: MeshEdgeMode = 'off') {
  const world = await Worlds.create({ device, maxBodies: 3, maxParticles: 3 * 31 * 31, dt: sheets.WORLD.dt, iterations: sheets.WORLD.iterations, particleMarginFraction: 0.1, particlePairMarginFraction: 0.1, storage: { growth: 'adaptive', perBody: { pairs: 8, manifolds: 8, contacts: 16 } } });
  world.solver.meshEdgeMode = mode;
  world.solver.meshPad = pad;
  world.solver.meshEdgeRows = edgeRows;
  world.addBox({ size: [4, sheets.GROUND.thickness, 4], position: [0, -sheets.GROUND.thickness / 2, 0], fixed: true, friction: sheets.GROUND.friction });
  const sphere = world.addSphere({ radius: sheets.SPHERE.radius, position: [0, sheets.SPHERE.radius, 0], fixed: true, friction: sheets.SPHERE.friction })!;
  const g = new THREE.PlaneGeometry(1.1, 1.1, 30, 30);
  const cloths: Cloth[] = [];
  for (let j = 0; j < 3; j++) {
    const matrix = new THREE.Matrix4().makeTranslation(0, 2 * sheets.SPHERE.radius + sheets.LAYER.drop + j * 0.008, 0).multiply(new THREE.Matrix4().makeRotationY(sheets.LAYER.turn * j)).multiply(new THREE.Matrix4().makeRotationX(-Math.PI / 2));
    cloths.push(world.addCloth(g, { matrix, density: sheets.SHEET.density, thickness: 0.002, stretch: sheets.SHEET.stretch, bending: sheets.SHEET.bending, friction: sheets.SHEET.friction, ...(selfThickness === null ? {} : { selfContact: 'triangles' as const, selfThickness }) })!);
  }
  return { world, sphere, cloths };
}

/** Each edge through a triangle over several cloths, classified (see `classify` above). */
function classifyCrossings(cloths: Cloth[]) {
  const p: number[] = [], edges: number[] = [], tris: number[] = [], sheetOf: number[] = [];
  let n = 0;
  cloths.forEach((c, k) => {
    for (const e of c.topology.edges) edges.push(n + e);
    for (const t of c.topology.triangles) tris.push(n + t);
    for (const x of c.set.positions) p.push(x);
    for (let i = 0; i < c.set.count; i++) sheetOf.push(k);
    n += c.set.count;
  });
  const found: { e: [number, number]; t: [number, number, number]; near: number }[] = [];
  for (let e = 0; e < edges.length; e += 2) {
    for (let t = 0; t < tris.length; t += 3) {
      const i = edges[e], j = edges[e + 1], a = tris[t], b = tris[t + 1], c = tris[t + 2];
      if (twist.countCrossings(p, [i, j], [a, b, c]) === 0) continue;
      const at = (v: number) => new THREE.Vector3(p[3 * v], p[3 * v + 1], p[3 * v + 2]);
      const tri = new THREE.Triangle(at(a), at(b), at(c));
      const q = new THREE.Vector3();
      const near = Math.min(...[i, j].map((v) => at(v).distanceTo(tri.closestPointToPoint(at(v), q))));
      found.push({ e: [i, j], t: [a, b, c], near });
    }
  }
  const key = (a: number, b: number) => `${Math.min(a, b)}-${Math.max(a, b)}`;
  const triEdges = (t: number[]) => [key(t[0], t[1]), key(t[1], t[2]), key(t[0], t[2])];
  const crossedBy = new Map<string, Set<string>>();
  for (const x of found) {
    const k = key(...x.e);
    if (!crossedBy.has(k)) crossedBy.set(k, new Set());
    for (const te of triEdges(x.t)) crossedBy.get(k)!.add(te);
  }
  const fans = new Map<string, number>();
  for (const x of found) for (const v of x.e) fans.set(`${v}|${x.t.join(',')}`, (fans.get(`${v}|${x.t.join(',')}`) ?? 0) + 1);
  return {
    crossings: found.length,
    mutual: found.filter((x) => triEdges(x.t).some((te) => crossedBy.get(te)?.has(key(...x.e)))).length,
    fans: [...fans.values()].filter((c) => c >= 2).length,
    nearestUnder1mm: found.filter((x) => x.near < 0.001).length,
    nearest1to3mm: found.filter((x) => x.near >= 0.001 && x.near < 0.003).length,
    nearestOver3mm: found.filter((x) => x.near >= 0.003).length,
    sameSheet: found.filter((x) => sheetOf[x.e[0]] === sheetOf[x.t[0]]).length,
  };
}

/** The cloths' kinetic energy Σ ½ m v² (J) and fastest particle (m/s), as of the last readback. */
function motionOf(cloths: Cloth[]): { energy: number; fastest: number } {
  let energy = 0;
  let fastest = 0;
  for (const c of cloths) {
    const v = c.set.velocities;
    for (let i = 0; i < c.set.count; i++) {
      const v2 = v[3 * i] ** 2 + v[3 * i + 1] ** 2 + v[3 * i + 2] ** 2;
      energy += 0.5 * c.set.masses[i] * v2;
      fastest = Math.max(fastest, Math.sqrt(v2));
    }
  }
  return { energy, fastest };
}
const mean = (xs: number[]) => Number((xs.reduce((a, b) => a + b, 0) / xs.length).toPrecision(4));

/** Mesh contact rows now held: vertex–triangle and edge–edge (a contact list read). */
async function rowsOf(world: World): Promise<{ vt: number; ee: number }> {
  const list = await world.solver.readContactList();
  const mesh = list.filter((c) => (c.feature & MESH_BIT) !== 0);
  const ee = mesh.filter((c) => (c.feature & MESH_EDGE_BIT) !== 0).length;
  return { vt: mesh.length - ee, ee };
}

try {
  if (parts.has('cost')) {
    // The bench's ours arms, plus mesh: 'off' with self-contact at τ 4 mm (twice their 2 mm radius), one arm a broadphase
    const arms: [string, Record<string, unknown>, MeshEdgeMode][] = [
      ['off', { ...nws.ARMS.off }, 'off'],
      ['on', { ...nws.ARMS.on }, 'off'],
      ...modes.map((m): [string, Record<string, unknown>, MeshEdgeMode] => [`mesh-${m}`, { ...nws.ARMS.off, selfContact: 'triangles', selfThickness: 0.004 }, m]),
    ];
    const result: Record<string, unknown> = {};
    for (const [name, arm, mode] of arms) {
      const p50s: number[] = [];
      let counters: unknown = null;
      for (let r = 0; r <= runs; r++) {
        const world = await Worlds.create({ device, ...nws.worldOptions() });
        world.solver.meshEdgeMode = mode;
        world.solver.meshPad = pad;
        world.solver.meshEdgeRows = edgeRows;
        world.addBox({ size: nws.GROUND.size, position: [0, -nws.GROUND.size[1] / 2, 0], fixed: true, friction: nws.GROUND.friction });
        const cloth = world.addCloth(nws.geometry(), { weld: 0, density: nws.THEIRS.density, stretch: nws.CALIBRATED.stretch, bending: nws.CALIBRATED.bending, friction: nws.THEIRS.friction, pins: nws.THEIRS.pins, ...arm })!;
        cloth.set.damping = nws.THEIRS.dampingRate;
        const ms = await gpuFrames(world, 10, 600, 5);
        counters = await world.solver.readMeshContactCounters();
        world.destroy();
        // (Run 0 warms the pipeline cache, untimed)
        if (r > 0) p50s.push(quantile(ms, 0.5));
      }
      result[name] = { p50s: p50s.map(r3), p50: r3(quantile(p50s, 0.5)), ...(counters ? { counters } : {}) };
      console.log(`cost 10K ${name}: GPU p50 ${r3(quantile(p50s, 0.5))} ms/step (runs ${p50s.map(r3).join(', ')})${counters ? ` ${JSON.stringify(counters)}` : ''}`);
    }
    out.cost = result;
  }

  if (parts.has('big')) {
    const result: Record<string, unknown> = {};
    const n = 316;
    for (const name of ['off', ...modes.map((m) => `mesh-${m}`)]) {
      const mode = (name === 'off' ? 'off' : name.slice(5)) as MeshEdgeMode;
      const p50s: number[] = [];
      let counters: unknown = null;
      for (let r = 0; r <= Math.min(runs, 2); r++) {
        // 4 a body, not 16: the cloth has no ground and no sphere pairs in self-contact, and 16 a particle (1.6M contacts,
        // 102 MB) leaves no room under the 128 MiB binding for the mesh pool
        const world = await Worlds.create({ device, maxBodies: 2, maxParticles: n * n, dt: 1 / 300, iterations: 5, particleMarginFraction: 0.1, particlePairMarginFraction: 0.1, storage: { growth: 'adaptive', perBody: { pairs: 4, manifolds: 4, contacts: 4 } } });
        world.solver.meshEdgeMode = mode;
        world.solver.meshPad = pad;
        world.solver.meshEdgeRows = edgeRows;
        const g = new THREE.PlaneGeometry(2, 2, n - 1, n - 1);
        const cloth = world.addCloth(g, { matrix: new THREE.Matrix4().makeTranslation(0, 1.5, 0), weld: 0, density: 0.2, stretch: 50, bending: 1e-5, thickness: 0.002, pins: [0, n - 1], ...(name !== 'off' ? { selfContact: 'triangles' as const, selfThickness: 0.004 } : {}) })!;
        const ms = await gpuFrames(world, 10, 300, 5);
        if (name !== 'off') counters = await world.solver.readMeshContactCounters();
        void cloth;
        world.destroy();
        if (r > 0) p50s.push(quantile(ms, 0.5));
      }
      result[name] = { p50s: p50s.map(r3), p50: r3(quantile(p50s, 0.5)), ...(counters ? { counters } : {}) };
      console.log(`cost 100K ${name}: GPU p50 ${r3(quantile(p50s, 0.5))} ms/step${counters ? ` ${JSON.stringify(counters)}` : ''}`);
    }
    out.big = result;
  }

  if (parts.has('layers')) {
    const result: Record<string, unknown> = {};
    for (const mode of modes) {
      const { world, sphere, cloths } = await layerScene(0.004, mode);
      const reads: { t: number; crossings: number; finite: boolean; overflow: number; manifolds: number; colors: number; energy: number; fastest: number }[] = [];
      let listed = 0;
      let edgeListed = 0;
      const perStep: number[] = [];
      const edgePerStep: number[] = [];
      const ms: number[] = [];
      let rowsAt2s = { vt: 0, ee: 0 };
      for (let step = 5; step <= Math.round(layersTo / sheets.WORLD.dt); step += 5) {
        armed = true;
        for (let k = 0; k < 5; k++) {
          const t = world.stepCount * sheets.WORLD.dt;
          sphere.moveTo([0, sheets.SPHERE.radius, 0], sheets.turnAboutY(sheets.sphereAngleAt(t)));
          world.step();
        }
        armed = false;
        await device.queue.onSubmittedWorkDone();
        ms.push((await harvest()) / 5);
        await world.read();
        const c = await world.solver.readCounters();
        const m = (await world.solver.readMeshContactCounters())!;
        perStep.push((m.listed - listed) / 5);
        edgePerStep.push((m.edgeListed - edgeListed) / 5);
        listed = m.listed;
        edgeListed = m.edgeListed;
        if (step === 600) rowsAt2s = await rowsOf(world);
        const finite = cloths.every((cl) => cl.set.positions.every(Number.isFinite));
        reads.push({ t: r3(step * sheets.WORLD.dt), crossings: crossingsOf(cloths), finite, overflow: c.overflow, manifolds: c.manifolds, colors: (c as { colors?: number }).colors ?? -1, ...motionOf(cloths) });
      }
      if (world.error) throw world.error;
      const at = (t: number) => reads.find((r) => Math.abs(r.t - t) < 1e-9) ?? null;
      const atRead = (xs: number[], t: number) => { const r = at(t); return r ? r3(xs[reads.indexOf(r)]) : null; };
      const firstCrossing = reads.find((r) => r.crossings > 0)?.t ?? null;
      result[mode] = {
        settle: { maxCrossingsTo2s: Math.max(...reads.filter((r) => r.t <= 2).map((r) => r.crossings)) },
        crossingsAt: Object.fromEntries([1, 2, 2.5, 3, 3.5, 4].map((t) => [t, at(t)?.crossings ?? null])),
        maxCrossings: Math.max(...reads.map((r) => r.crossings)),
        firstCrossing, finite: reads.every((r) => r.finite), overflowReads: reads.filter((r) => r.overflow).length,
        manifoldsAt2s: at(2)?.manifolds ?? null, manifoldsAt4s: at(4)?.manifolds ?? null, rowsAt2s, maxColors: Math.max(...reads.map((r) => r.colors)),
        candidatesPerStep: { at2s: atRead(perStep, 2), at4s: atRead(perStep, 4), max: r3(Math.max(...perStep)) },
        edgeCandidatesPerStep: { at2s: atRead(edgePerStep, 2), at4s: atRead(edgePerStep, 4), max: r3(Math.max(...edgePerStep)) },
        gpuMsPerStep: { p50: r3(quantile(ms, 0.5)), p95: r3(quantile(ms, 0.95)) },
        // §18: jitter and energy (J; m/s)
        energyMean: { from1p5to2s: mean(reads.filter((r) => r.t > 1.5 && r.t <= 2).map((r) => r.energy)), from2to4s: mean(reads.filter((r) => r.t > 2 && r.t <= 4).map((r) => r.energy)) },
        fastest1to2s: Math.max(...reads.filter((r) => r.t > 1 && r.t <= 2).map((r) => r.fastest)),
        meshCounters: await world.solver.readMeshContactCounters(),
      };
      console.log(`layers ${mode}: ${JSON.stringify(result[mode])}`);
      world.destroy();
    }
    out.layers = result;
  }

  if (parts.has('classify')) {
    // The settle only (the sphere still): what crosses at 2 s, by thickness and broadphase
    const result: Record<string, unknown> = {};
    const arms: [string, number | null, MeshEdgeMode][] = [];
    for (const mode of modes) for (const tau of [0.004, 0.008, 0.012]) arms.push([`${mode} tau ${tau * 1000} mm`, tau, mode]);
    arms.push(['no self-contact', null, 'off']);
    for (const [name, tau, mode] of arms) {
      const { world, cloths } = await layerScene(tau, mode);
      for (let step = 0; step < 600; step++) world.step();
      await world.read();
      if (world.error) throw world.error;
      result[name] = { ...classifyCrossings(cloths), ...(tau === null ? {} : { rows: await rowsOf(world) }) };
      console.log(`classify ${name}: ${JSON.stringify(result[name])}`);
      world.destroy();
    }
    out.classify = result;
  }

  if (parts.has('twist')) {
    const result: Record<string, unknown> = {};
    for (const mode of modes) {
      const world = await Worlds.create({ device, ...twist.worldOptions(1) });
      world.solver.meshEdgeMode = mode;
      world.solver.meshPad = pad;
      world.solver.meshEdgeRows = edgeRows;
      const scene = twist.buildNedoTwist(world, 1, { selfCollision: false });
      const cloth = scene.sheets[0];
      world.setSelfContact(cloth.set, { thickness: 0.004 });
      const reads: { t: number; crossings: number; waist: number; strain: number; finite: boolean; overflow: number; colors: number }[] = [];
      const ms: number[] = [];
      const hz = 1 / twist.WORLD.dt;
      for (let half = 1; half <= 36; half++) {
        while (world.stepCount < (half * hz) / 2) {
          const k = world.stepCount;
          armed = true;
          scene.frame(k * twist.WORLD.dt);
          world.step();
          armed = false;
          if (k % 10 === 9) {
            await device.queue.onSubmittedWorkDone();
            ms.push((await harvest()) / 10);
          }
        }
        await world.read();
        const c = await world.solver.readCounters();
        const s = twist.sheetState(cloth, scene.centres[0]);
        reads.push({ t: half / 2, crossings: twist.selfIntersections(cloth), waist: r3(s.reach), strain: r3(s.strain), finite: s.finite, overflow: c.overflow, colors: (c as { colors?: number }).colors ?? -1 });
      }
      if (world.error) throw world.error;
      await device.queue.onSubmittedWorkDone();
      await harvest();
      result[mode] = { reads, maxColors: Math.max(...reads.map((r) => r.colors)), gpuMsPerStep: { p50: r3(quantile(ms, 0.5)), p95: r3(quantile(ms, 0.95)) }, meshCounters: await world.solver.readMeshContactCounters() };
      console.log(`twist ${mode}: crossings ${reads.map((r) => `${r.t}s ${r.crossings}`).join(', ')}; waist 6 s ${reads[11].waist}, 12 s ${reads[23].waist}; colours ≤ ${Math.max(...reads.map((r) => r.colors))}; finite ${reads.every((r) => r.finite)}; overflow reads ${reads.filter((r) => r.overflow).length}; GPU ms/step p50 ${r3(quantile(ms, 0.5))}`);
      world.destroy();
    }
    out.twist = result;
  }
  if (errors.length) out.errors = errors;
} finally {
  release();
}
if (values.json) writeFileSync(values.json, JSON.stringify(out, null, 2));
console.log(errors.length ? `device errors: ${errors.length}` : 'no device errors');
process.exit(0);
