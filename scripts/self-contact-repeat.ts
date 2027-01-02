// Why runs with no reads mid-run do not repeat (docs/SELF_CONTACT_DESIGN.md §21, STE-3691). Measurement only.
//
// The 3-layer scene (as scripts/self-contact-diagnose.ts layerScene), run twice for each step count, comparing the
// cloths' positions bit for bit:
// - `--configs` (default none,off,hash): no self-contact, vertex–triangle only, both (E1).
// - `--sync` (default none): 'none' steps with no reads; 'done' awaits queue.onSubmittedWorkDone() after every step;
//   'read' awaits world.read() after every step (E2).
// - `--steps` (default 150): step counts, each run twice (E3 bisects with a list).
// - `--dump`: at each step count, also read every GPU buffer the solver, its storage and its mesh contact stage hold,
//   and report per buffer the words that differ, and whether the two runs' words are a reordering of each other (the
//   same multiset) or new values (E3).
// - `--clash` (default parallel): the World's clashFallback.
// - `--cap`, `--rounds`: the solver's colour cap and Jones-Plassmann rounds, set after the scene is built (no readback
//   adapts them in a loop that never yields).
// - `--units`: compare all 120 poses of two sheets from the units test (STE-4435) with
//   --sync frames --configs hash --steps 120 --runs 100. `frames` reproduces its read cadence.
//   With --json, include the first and most divergent run's poses (first two if equal).
// - `--runs` (default 2): runs per step count (all compared with the first).
//
// Run: node --experimental-transform-types --no-warnings scripts/self-contact-repeat.ts [--pad relative|directional] [--configs none,off,hash] [--units] [--sync none|done|read|frames] [--steps 150] [--runs 2] [--clash parallel|serial] [--cap n] [--rounds n] [--dump] [--json <file>]

import { sheet } from './units-sheet.ts';
import { createHash } from 'node:crypto';
import { writeFileSync } from 'node:fs';
import { parseArgs } from 'node:util';
import * as THREE from 'three/webgpu';
import { create, globals } from 'webgpu';
import { BODY_FLOATS, B_POS } from '../src/avbd3d/gpu/layout.ts';
import { C_CLASHES, C_NUM_COLORS } from '../src/core/gpu-layout.ts';
import type { MeshPad } from '../src/avbd3d/gpu/wgsl-mesh-contact.ts';
import type { Cloth } from '../src/lib/index.ts';

Object.assign(globalThis, globals);
const { values } = parseArgs({ options: { units: { type: 'boolean' }, pad: { type: 'string', default: 'relative' }, configs: { type: 'string', default: 'none,off,hash' }, sync: { type: 'string', default: 'none' }, steps: { type: 'string', default: '150' }, runs: { type: 'string', default: '2' }, dump: { type: 'boolean', default: false }, clash: { type: 'string', default: 'parallel' }, cap: { type: 'string' }, rounds: { type: 'string' }, json: { type: 'string' } } });
const pad = values.pad as MeshPad;
if (!['relative', 'directional'].includes(pad)) throw new Error(`--pad: relative or directional, not ${pad}`);
const configs = values.configs!.split(',') as ('none' | 'off' | 'hash')[];
for (const c of configs) if (!['none', 'off', 'hash'].includes(c)) throw new Error(`--configs: none, off or hash, not ${c}`);
const sync = values.sync as 'none' | 'done' | 'read' | 'frames';
if (!['none', 'done', 'read', 'frames'].includes(sync)) throw new Error(`--sync: none, done, read or frames, not ${sync}`);
const stepCounts = values.steps!.split(',').map(Number);
const runCount = Number(values.runs);
/** The World's clashFallback (default 'parallel', the library's). */
const clash = values.clash as 'parallel' | 'serial';
if (!['parallel', 'serial'].includes(clash)) throw new Error(`--clash: parallel or serial, not ${clash}`);

const gpu = create([]);
const adapter = (await gpu.requestAdapter())!;
if (!adapter || adapter.info.isFallbackAdapter || /swiftshader|llvmpipe/i.test(adapter.info.description)) throw new Error('Requires a hardware adapter');
const device = await adapter.requestDevice({
  requiredLimits: { maxStorageBufferBindingSize: adapter.limits.maxStorageBufferBindingSize, maxBufferSize: adapter.limits.maxBufferSize, maxStorageBuffersPerShaderStage: adapter.limits.maxStorageBuffersPerShaderStage },
});
(globalThis as { __dawn?: unknown }).__dawn = [gpu, adapter, device];
const errors: string[] = [];
device.onuncapturederror = (e) => { errors.push(e.error.message); };
const info = device.adapterInfo;
const out: Record<string, unknown> = { date: new Date().toISOString(), adapter: [info?.vendor, info?.architecture, info?.description].filter(Boolean).join(' · '), pad, sync, clash, units: !!values.units };
console.log(`adapter ${out.adapter}; pad ${pad}; sync ${sync}; clash ${clash}`);

const { World: Worlds } = await import('../src/lib/index.ts');
const sheets = await import('../examples/nedo-sheets-scene.ts');
/* eslint-disable @typescript-eslint/no-explicit-any */
type Any = any;

/** As scripts/self-contact-diagnose.ts layerScene. */
async function layerScene(config: 'hash' | 'off' | 'none') {
  const world = await Worlds.create({ device, maxBodies: 3, maxParticles: 3 * 31 * 31, dt: sheets.WORLD.dt, iterations: sheets.WORLD.iterations, particleMarginFraction: 0.1, particlePairMarginFraction: 0.1, storage: { growth: 'adaptive', perBody: { pairs: 8, manifolds: 8, contacts: 16 } }, ...(clash === 'serial' ? { clashFallback: 'serial' as const } : {}) });
  world.solver.meshEdgeMode = config === 'off' ? 'off' : 'hash';
  world.solver.meshPad = pad;
  world.addBox({ size: [4, sheets.GROUND.thickness, 4], position: [0, -sheets.GROUND.thickness / 2, 0], fixed: true, friction: sheets.GROUND.friction });
  world.addSphere({ radius: sheets.SPHERE.radius, position: [0, sheets.SPHERE.radius, 0], fixed: true, friction: sheets.SPHERE.friction });
  const g = new THREE.PlaneGeometry(1.1, 1.1, 30, 30);
  const cloths: Cloth[] = [];
  for (let j = 0; j < 3; j++) {
    const matrix = new THREE.Matrix4().makeTranslation(0, 2 * sheets.SPHERE.radius + sheets.LAYER.drop + j * 0.008, 0).multiply(new THREE.Matrix4().makeRotationY(sheets.LAYER.turn * j)).multiply(new THREE.Matrix4().makeRotationX(-Math.PI / 2));
    cloths.push(world.addCloth(g, { matrix, density: sheets.SHEET.density, thickness: 0.002, stretch: sheets.SHEET.stretch, bending: sheets.SHEET.bending, friction: sheets.SHEET.friction, ...(config === 'none' ? {} : { selfContact: 'triangles' as const, selfThickness: 0.004 }) })!);
  }
  return { world, cloths };
}

/** STE-4435, same two sheets, time step and limits as the units regression at scale 1. */
async function unitsScene(config: 'hash' | 'off' | 'none') {
  const world = await Worlds.create({ device, maxBodies: 128, maxParticles: 512, dt: 1 / 60, gravity: [0, -9.81, 0], clashFallback: clash });
  world.solver.meshEdgeMode = config === 'off' ? 'off' : 'hash';
  world.solver.meshPad = pad;
  world.addBox({ size: [40, 1, 40], position: [0, -0.5, 0], fixed: true });
  world.addSphere({ radius: 0.5, position: [0.05, 1, 0.03], fixed: true, density: 1 });
  const cloths = [2, 2.4].map(y => world.addCloth(sheet(1, 6, 1.6, 0, y),
    config === 'none' ? {} : { selfContact: 'triangles' })!);
  return { world, cloths };
}

/** Every GPUBuffer the solver, its storage and its mesh contact stage hold (fields, arrays of them), by name. */
function buffersOf(solver: Any): Map<string, GPUBuffer> {
  const found = new Map<string, GPUBuffer>();
  const seen = new Set<GPUBuffer>();
  const take = (prefix: string, owner: Any) => {
    if (!owner) return;
    for (const [k, v] of Object.entries(owner)) {
      const list = Array.isArray(v) ? v.map((x, i) => [`${k}[${i}]`, x] as const) : [[k, v] as const];
      for (const [name, b] of list) {
        if (b instanceof GPUBuffer && !seen.has(b) && b.usage & GPUBufferUsage.COPY_SRC && !(b.usage & GPUBufferUsage.MAP_READ) && b.size > 0) {
          seen.add(b);
          found.set(`${prefix}.${name}`, b);
        }
      }
    }
  };
  take('solver', solver);
  take('storage', solver.storage);
  take('mesh', solver.meshContact);
  return found;
}

async function readAll(buffers: Map<string, GPUBuffer>): Promise<Map<string, Uint32Array>> {
  const encoder = device.createCommandEncoder();
  const staged: [string, GPUBuffer][] = [];
  for (const [name, b] of buffers) {
    const size = Math.ceil(b.size / 4) * 4;
    const s = device.createBuffer({ size, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    encoder.copyBufferToBuffer(b, 0, s, 0, b.size - (b.size % 4));
    staged.push([name, s]);
  }
  device.queue.submit([encoder.finish()]);
  const result = new Map<string, Uint32Array>();
  for (const [name, s] of staged) {
    await s.mapAsync(GPUMapMode.READ);
    result.set(name, new Uint32Array(s.getMappedRange().slice(0)));
    s.destroy();
  }
  return result;
}

async function run(config: 'hash' | 'off' | 'none', steps: number) {
  const { world, cloths } = await (values.units ? unitsScene : layerScene)(config);
  const solver = world.solver as Any;
  const start = { cap: solver.colorCap, rounds: solver.colorRounds };
  if (values.cap) solver.colorCap = Number(values.cap);
  if (values.rounds) solver.colorRounds = Number(values.rounds);
  // Copy each step's clash count and colours in use in queue order.
  // In the small units scene the two sets occupy one contiguous range.
  // Keep every pose without adding a readback between simulation steps.
  const n = cloths.reduce((k, c) => k + c.set.count, 0);
  const stride = values.units ? n * BODY_FLOATS : 0;
  const trace = device.createBuffer({ size: (8 + 4 * stride) * steps, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
  const counterBuffer: GPUBuffer = solver.storage.counterBuffer;
  for (let s = 0; s < steps; s++) {
    world.step();
    const e = device.createCommandEncoder();
    e.copyBufferToBuffer(counterBuffer, 4 * C_CLASHES, trace, 8 * s, 4);
    e.copyBufferToBuffer(counterBuffer, 4 * C_NUM_COLORS, trace, 8 * s + 4, 4);
    if (stride) e.copyBufferToBuffer(solver.bodyBuffer, solver.particleBase * BODY_FLOATS * 4, trace, 8 * steps + 4 * s * stride, 4 * stride);
    device.queue.submit([e.finish()]);
    if (sync === 'done') await device.queue.onSubmittedWorkDone();
    else if (sync === 'read' || (sync === 'frames' && ((s + 1) % 16 === 0 || s === 9 || s === 59))) await world.read();
  }
  const loopEnd = { cap: solver.colorCap, rounds: solver.colorRounds };
  await trace.mapAsync(GPUMapMode.READ);
  const t = new Uint32Array(trace.getMappedRange().slice(0));
  trace.destroy();
  const clashSteps: [number, number, number][] = [];
  for (let s = 0; s < steps; s++) if (t[2 * s] > 0) clashSteps.push([s + 1, t[2 * s], t[2 * s + 1]]);
  const dump = values.dump ? await readAll(buffersOf(world.solver)) : null;
  const counters = { start, loopEnd, clashSteps, maxColors: Math.max(...Array.from({ length: steps }, (_, s) => t[2 * s + 1])), ...(await world.solver.readCounters()), mesh: await world.solver.readMeshContactCounters() };
  await world.read();
  const p = new Float64Array(3 * n * (stride ? steps : 1));
  if (stride) {
    const f = new Float32Array(t.buffer, 8 * steps);
    for (let i = 0; i < steps * n; i++) {
      const j = i * BODY_FLOATS + B_POS;
      p.set(f.subarray(j, j + 3), 3 * i);
    }
  } else {
    let o = 0;
    for (const c of cloths) { p.set(c.set.positions, o); o += 3 * c.set.count; }
  }
  try {
    if (world.error) throw world.error;
    if (!p.every(Number.isFinite)) throw new Error('Non-finite particle positions');
    if (stride) {
      if (counters.overflowSteps || counters.heldSteps || counters.mesh?.dropped) throw new Error('Incomplete self-contact trace');
      let j = p.length - 3 * n;
      for (const c of cloths) for (const v of c.set.positions) {
        if (p[j++] !== v) throw new Error('Recorded poses do not match the public particle order');
      }
    }
    return { p, dump, counters, n };
  } finally { world.destroy(); }
}

const sha = (p: Float64Array) => createHash('sha256').update(new Uint8Array(p.buffer, p.byteOffset, p.byteLength)).digest('hex').slice(0, 16);

const results: Record<string, unknown>[] = [];
try {
  for (const config of configs) {
    for (const steps of stepCounts) {
      const runs: Awaited<ReturnType<typeof run>>[] = [];
      for (let r = 0; r < runCount; r++) runs.push(await run(config, steps));
      const shas = runs.map((r) => sha(r.p));
      let maxDiff = 0, differing = 0, first = Infinity, worst = 1;
      for (let k = 1; k < runs.length; k++) {
        const r = runs[k];
        for (let i = 0; i < r.p.length; i++) {
          const d = Math.abs(r.p[i] - runs[0].p[i]);
          if (!Object.is(r.p[i], runs[0].p[i])) { differing++; first = Math.min(first, i); }
          if (d > maxDiff) { maxDiff = d; worst = k; }
        }
      }
      const row: Record<string, unknown> = { config, steps, equal: differing === 0, maxDiffM: maxDiff, differingCoords: differing, shas, counters: runs.map((r) => r.counters) };
      if (values.units) row.firstDifferenceStep = Number.isFinite(first) ? Math.floor(first / (3 * runs[0].n)) + 1 : null;
      if (values.dump) {
        const buffers: Record<string, unknown> = {};
        for (const [name, a] of runs[0].dump!) {
          const b = runs[1].dump!.get(name);
          if (!b || b.length !== a.length) { buffers[name] = { sizes: [a.length, b?.length] }; continue; }
          let diff = 0, first = -1;
          for (let i = 0; i < a.length; i++) if (a[i] !== b[i]) { diff++; if (first < 0) first = i; }
          if (!diff) continue;
          const sa = Array.from(a).sort((x, y) => x - y), sb = Array.from(b).sort((x, y) => x - y);
          const reorder = sa.every((x, i) => x === sb[i]);
          buffers[name] = { words: a.length, differ: diff, first, reorder };
        }
        row.buffers = buffers;
      }
      results.push(row);
      const report = values.units && !values.dump ? { ...row, runs: runs.length, shas: [...new Set(shas)],
        counters: runs[0].counters, distinctCounters: new Set(runs.map(r => JSON.stringify(r.counters))).size } : row;
      console.log(`repeat ${config} ${steps} steps: ${JSON.stringify(report)}`);
      if (values.units && values.json && runs.length >= 2) {
        row.poses = [0, worst].map(i => ({ run: i + 1, xyz: Array.from(runs[i].p) }));
      }
    }
  }
  out.results = results;
} finally {
  if (values.json) writeFileSync(values.json, JSON.stringify(out, null, 2));
  console.log(errors.length ? `device errors: ${errors.slice(0, 3).join(' | ')}` : 'no device errors');
  device.destroy();
  if (errors.length) process.exitCode = 1;
}
