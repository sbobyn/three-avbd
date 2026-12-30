// Aerodynamic triangles, host side (STE-3653, D3-5, docs/CLOTH_DESIGN.md §8.3), on a recording fake
// device (no GPU, no shader compilation; the logging device and scenario are tests/bending.test.ts's):
//   - the variant: the default modules hold none of it; its rewrites apply once, after the bending
//     ones, and refuse a module without their anchors;
//   - a cloth World without `aero` (absent or false) makes, writes, compiles and dispatches what
//     origin/main did (the fingerprint tests/bending.test.ts pins for the same scenario);
//   - with it: the aero modules, one T_AERO record per triangle, World.wind, refusals and setEnabled.
// GPU behaviour is in tests-gpu/aero.gpu.test.ts; the force model in tests/aero-ref.test.ts.

import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { test } from 'node:test';
import * as THREE from 'three/webgpu';
import { makeTopologyWGSL } from '../src/core/wgsl-topology.ts';
import { J_AERO_DRAG, J_AERO_ENDS, JOINT_FLOATS, PRELUDE_3D, T_AERO, TOPOLOGY_ACCESSORS_3D } from '../src/avbd3d/gpu/layout.ts';
import { GpuSolver3D } from '../src/avbd3d/gpu/solver.ts';
import { aeroParticlesWGSL, aeroTopologyWGSL } from '../src/avbd3d/gpu/wgsl-aero.ts';
import { bendParticlesWGSL, bendTopologyWGSL } from '../src/avbd3d/gpu/wgsl-bending.ts';
import { makeParticleSolveWGSL } from '../src/avbd3d/gpu/wgsl-particles.ts';
import { solveBodyAuxWGSL, solveWGSLFor } from '../src/avbd3d/gpu/wgsl-solve.ts';
import { positionPrecisionParticlesWGSL } from '../src/avbd3d/gpu/wgsl-position-precision.ts';
import { limitParticlesWGSL } from '../src/avbd3d/gpu/wgsl-strain-limit.ts';
import { Aero, type AeroWind } from '../src/avbd3d/ref/aero.ts';
import { Particle } from '../src/avbd3d/ref/body.ts';
import { Solver } from '../src/avbd3d/ref/solver.ts';
import { World } from '../src/lib/world.ts';
import { fakeDevice } from './helpers/fake-device.ts';
import { INDIRECT } from './helpers/dispatch.ts';

type Any = any; // eslint-disable-line @typescript-eslint/no-explicit-any

/** tests/bending.test.ts's logging device. */
function loggingDevice() {
  const device: Any = fakeDevice();
  const log: string[] = [];
  const writes: { label: string; offset: number; data: Uint8Array }[] = [];
  const bytes = (data: Any, dOff = 0, size?: number) => {
    const unit = ArrayBuffer.isView(data) ? (data as Any).BYTES_PER_ELEMENT ?? 1 : 1;
    const u = ArrayBuffer.isView(data) ? new Uint8Array(data.buffer, data.byteOffset, data.byteLength) : new Uint8Array(data);
    return u.slice(dOff * unit, size === undefined ? undefined : (dOff + size) * unit);
  };
  const wrap = (o: Any, name: string, f: (...a: Any[]) => void) => {
    const inner = o[name].bind(o);
    o[name] = (...a: Any[]) => (f(...a), inner(...a));
  };
  wrap(device, 'createBuffer', (d: Any) => log.push(`buf ${d.label} ${d.size} ${d.usage}`));
  wrap(device.queue, 'writeBuffer', (b: Any, off: number, data: Any, dOff?: number, size?: number) => {
    const u = bytes(data, dOff, size);
    writes.push({ label: b.label, offset: off, data: u });
    log.push(`w ${b.label} @${off} ${[...u].join(',')}`);
  });
  wrap(device, 'createShaderModule', (d: Any) => log.push(`module ${d.code}`));
  wrap(device, 'createComputePipeline', (d: Any) => log.push(`pipeline ${d.label} ${d.compute.entryPoint}`));
  wrap(device, 'createBindGroup', (d: Any) => log.push(`bind ${d?.label ?? ''}`));
  const encoder = device.createCommandEncoder.bind(device);
  device.createCommandEncoder = () => {
    const e = encoder();
    const begin = e.beginComputePass;
    e.beginComputePass = (d: Any) => {
      log.push(`begin ${d?.label}`);
      const p = begin(d);
      return {
        ...p,
        setPipeline: (x: Any) => log.push(`pipe ${x.entryPoint}`),
        dispatchWorkgroups: (x: number) => log.push(`d ${x}`),
        dispatchWorkgroupsIndirect: (_b: unknown, o: number) => log.push(`i ${o}`),
      };
    };
    return e;
  };
  return { device: device as GPUDevice, log, writes };
}

const sha = (log: string[]) => createHash('sha256').update(log.join('\n')).digest('hex');
const modules = (log: string[]) => log.filter((l) => l.startsWith('module ')).map((l) => l.slice(7));
const f32 = (w: { data: Uint8Array }, n: number) => new Float32Array(w.data.buffer.slice(w.data.byteOffset, w.data.byteOffset + 4 * n));

/** tests/bending.test.ts's scenario: a painted 6 × 6 plane (stretch, cross springs, two pins), stepped, repainted, disabled and enabled, stepped. */
async function scenario(options: object, worldOptions: object = {}) {
  const { device, log, writes } = loggingDevice();
  // clashFallback: 'serial': this pins the pre-2026-12-06 default (lead's ruling, 2026-12-06, STE-3768)
  const world = await World.create({ clashFallback: 'serial', device, maxBodies: 4, maxParticles: 128, ...worldOptions });
  world.addBox({ size: [4, 0.2, 4], position: [0, -1, 0], fixed: true });
  const g = new THREE.PlaneGeometry(1, 1, 5, 5);
  const paint = Float32Array.from({ length: 36 }, (_, v) => (v % 6 < 3 ? 0.5 : 1));
  const cloth = world.addCloth(g, { stretch: 2e3, bend: 300, pins: [0, 5], paint: { stiffness: paint }, ...options })!;
  world.step();
  world.step();
  cloth.repaint({ stiffness: Float32Array.from({ length: 36 }, (_, v) => (v < 18 ? 2 : 1)) });
  cloth.setEnabled(false);
  world.step();
  cloth.setEnabled(true);
  world.step();
  world.destroy();
  return { log, writes, cloth };
}

// tests/bending.test.ts's fingerprint of that scenario on origin/main (967ed50, unchanged since)
const MAIN = 'a5db0d210395730617b9b2db77fca15ec75b3555f0fc8502fd9251233022d75e'; // until 2026-12-30 (STE-3003, scan pipelines once per device): 94967ccad8f06baca23b3930b783070ae127e4aadadbdb770e943411c69f7b68 // until 2026-12-08 (STE-3773, moving support default): 0f72eeea71c9c5a452473de1578fe34bc16f664e5c886b78201191138377cdad // until 2026-12-08 (STE-3768, pending colour search): 2c18c7aceb9995d1f118408119b75b7a93bf33fd0ee188a15de2a44b847eeb65 // until 2026-12-06 (STE-3768, adjacency sort): 8e183eb633e5b3117514ff8f6bb14634d28c79d5749965966fb3ebcc7c6b9432

// 2026-12-04, lead-authorised: update guard and hull vertex contacts on by default, STE-3702. MAIN is now the
// scenario's fingerprint with their opt-outs (OPT_OUT, asserted below to reproduce it exactly); DEFAULT is the default
// World's, whose solve and particle modules hold the guard's lines.
const OPT_OUT = { stability: { updateGuard: false }, hullVertexContacts: false };
const DEFAULT = '4d7a4ad430fd4d96a4c1358daa5ef7a274818c35027f7b9543fa372434ea27c2'; // until 2026-12-30 (STE-3003, scan pipelines once per device): 0a1af8aa919ba95f151b92ba76e05b25505594fce881a6605a68afcc88dbaf54 // until 2026-12-08 (STE-3773, moving support default): 9fb0f00cc91a2e6b4f42b33764a0ec05656e6f1efe33d68d51edc47f7db820ca // until 2026-12-08 (STE-3768, pending colour search): 1036c9da14f700ea1dcb34286f0d35b73955499d6598565c516fe0907c8a3d56 // until 2026-12-06 (STE-3768, adjacency sort): 33216a85a9bee9461e9ee69cc5d7e769f7797147505d165f50d0c0dda6c10fde

// 2026-12-04, lead-authorised: overflow guard 'rewind' by default (adaptive storage without sleep), STE-3729. The pins
// above are now those of its opt-out (HOLD, asserted to reproduce them exactly); REWIND is the default World's, whose
// guard also rewinds colours and contacts.
const HOLD = { contactOverflowGuard: 'hold' } as const;
const REWIND = 'a5c0a177a1d6682550cea32eee082e11a856a77dbadd615d027ee2aadd51e2c2'; // until 2026-12-30 (STE-3003, scan pipelines once per device): 2eb1356bc209470d3a97331280483db3218c1b4b3106b9ac93b2771d51593669 // until 2026-12-08 (STE-3773, moving support default): 88828f93f64f2bc0376121b2443a33c6aca0d91840aaafc1640ba5cc2decb468 // until 2026-12-08 (STE-3768, pending colour search): 55821fa5757de78594cac42203c51cccf55ed4ccd5b3ae945de0d77a33415559 // until 2026-12-06 (STE-3768, adjacency sort): ce8fda391986b504c089112614ad15cbb93a54d8f1232327cf25ea9c88885d80

test('aero is a variant: the default modules hold none of it; its rewrites apply once after bending, and refuse other modules', () => {
  const marks = ['T_AERO', 'addAeroRows', 'aeroWindAt'];
  const none = (code: string) => marks.every((m) => !code.includes(m));
  assert.ok(none(solveBodyAuxWGSL));
  for (const distance of ['none', 'particles', 'rigid'] as const) for (const hinge of [false, true]) assert.ok(none(solveWGSLFor(distance, hinge, false)));
  for (const sensors of [false, true]) {
    const base = makeParticleSolveWGSL(sensors);
    assert.ok(none(base));
    for (const code of [base, limitParticlesWGSL(base)]) {
      const on = aeroParticlesWGSL(bendParticlesWGSL(code));
      assert.equal(on.split('fn addAeroRows(').length, 2);
      assert.equal(on.split('  if (t == T_AERO) {\n    addAeroRows(acc, k, j);\n').length, 2);
      assert.ok(on.includes('  if (t == T_BEND) {\n'), 'the bending rows stay');
    }
  }
  for (const particles of [false, true]) {
    const base = makeTopologyWGSL(PRELUDE_3D, TOPOLOGY_ACCESSORS_3D, '', 0, particles);
    assert.ok(none(base));
    const on = aeroTopologyWGSL(bendTopologyWGSL(base));
    assert.ok(on.includes('(info[id].x == T_BEND || info[id].x == T_AERO)'));
    assert.ok(on.includes(`const T_AERO = ${T_AERO};`));
  }
  // Without the bending rewrites first (or on another module): refused loudly
  assert.throws(() => aeroTopologyWGSL(makeTopologyWGSL(PRELUDE_3D, TOPOLOGY_ACCESSORS_3D, '', 0, true)), /aero: the module holds/);
  assert.throws(() => aeroParticlesWGSL(solveBodyAuxWGSL), /aero: the module holds/);
});

test('addCloth without aero (absent or false) makes, writes, compiles and dispatches what origin/main did', async () => {
  assert.equal(sha((await scenario({}, { ...OPT_OUT, ...HOLD, ...INDIRECT })).log), MAIN);
  assert.equal(sha((await scenario({ aero: false }, { ...OPT_OUT, ...HOLD, ...INDIRECT })).log), MAIN);
  assert.equal(sha((await scenario({}, { ...HOLD, ...INDIRECT })).log), DEFAULT);
  assert.equal(sha((await scenario({ aero: false }, { ...HOLD, ...INDIRECT })).log), DEFAULT);
  assert.equal(sha((await scenario({}, INDIRECT)).log), REWIND);
  assert.equal(sha((await scenario({ aero: false }, INDIRECT)).log), REWIND);
});

test('addCloth with aero: the aero modules and one T_AERO record per triangle, with its third particle and drag', async () => {
  const { log, writes, cloth } = await scenario({ aero: { drag: 1.5 } });
  const mods = modules(log);
  assert.ok(mods.some((m) => m.includes('fn addAeroRows(') && m.includes('  if (t == T_AERO) {\n')), 'particles');
  assert.ok(mods.some((m) => m.includes('fn endpoints4(') && m.includes('info[id].x == T_AERO')), 'topology');
  assert.ok(cloth.aero);
  const triangles = cloth.topology.triangles.length / 3;
  assert.equal(cloth.aero.count, triangles);
  assert.equal(cloth.aero.slots.length, triangles);
  const infos = writes.filter((w) => w.label === 'joint info').flatMap((w) => {
    const v = new Int32Array(w.data.buffer.slice(w.data.byteOffset, w.data.byteOffset + w.data.byteLength));
    return Array.from({ length: v.length / 4 }, (_, k) => ({ slot: w.offset / 16 + k, type: v[4 * k] }));
  });
  const aeroSlots = new Set(infos.filter((i) => i.type === T_AERO).map((i) => i.slot));
  assert.deepEqual([...aeroSlots].sort((a, b) => a - b), [...cloth.aero.slots].sort((a, b) => a - b));
  const slot = cloth.aero.slots[0];
  const rec = writes.filter((w) => w.label === 'joints 3d' && w.offset === slot * JOINT_FLOATS * 4 && w.data.byteLength >= JOINT_FLOATS * 4)[0];
  const o = f32(rec, JOINT_FLOATS);
  assert.equal(o[J_AERO_DRAG], 1.5);
  assert.ok(Number.isInteger(o[J_AERO_ENDS]) && o[J_AERO_ENDS + 1] === -1);
  // aero: true is drag 1; unknown keys and lift are refused
  assert.equal((await scenario({ aero: true })).cloth.aero!.drag, 1);
  const world = await World.create({ device: fakeDevice(), maxBodies: 4, maxParticles: 64 });
  const g = new THREE.PlaneGeometry(1, 1, 2, 2);
  assert.throws(() => world.addCloth(g, { aero: { lift: 1 } as Any }), /aero\.lift is not built/);
  assert.throws(() => world.addCloth(g, { aero: { drag: 0 } }), /aero\.drag is finite and above 0/);
  assert.throws(() => world.addCloth(g, { aero: { gust: 1 } as Any }), /aero/);
  world.destroy();
});

test('World.wind: round trip, validation, and the solver parameters it sets', async () => {
  const world = await World.create({ device: fakeDevice(), maxBodies: 4, maxParticles: 64 });
  const before = { ...world.solver.params };
  assert.deepEqual(world.wind.velocity.map((v) => v + 0), [0, 0, 0]);
  world.wind = { velocity: [3, -4, 2], gust: 0.3, pressure: 0.6 };
  const w = world.wind;
  assert.deepEqual(w.velocity.map((v) => +v.toFixed(12)), [3, -4, 2]);
  assert.equal(w.gust, 0.3);
  assert.equal(w.pressure, 0.6);
  assert.equal(world.solver.params.windSpeed, 5);
  assert.equal(world.solver.params.windZ, 2);
  // Partial: velocity alone keeps gust and pressure
  world.wind = { velocity: [1, 0, 0] };
  assert.equal(world.wind.gust, 0.3);
  assert.throws(() => (world.wind = { velocity: [1, 2] as Any }), /three finite numbers/);
  assert.throws(() => (world.wind = { velocity: [1, NaN, 0] }), /three finite numbers/);
  assert.throws(() => (world.wind = { gust: -1 }), /gust is finite and at least 0/);
  assert.throws(() => (world.wind = { pressure: Infinity }), /pressure is finite/);
  assert.throws(() => (world.wind = null as Any), /World\.wind/);
  assert.equal(world.wind.velocity[0], 1, 'a refused value changes nothing');
  assert.equal(before.windZ, 0, 'default windZ is 0');
  world.destroy();
});

test('World.addAero: refusals, setEnabled writes drag 0 and back, removal with its set', async () => {
  const { device, writes } = loggingDevice();
  const world = await World.create({ device, maxBodies: 4, maxParticles: 64 });
  const set = world.addParticles({ positions: Float32Array.of(0, 0, 0, 1, 0, 0, 0, 1, 0), masses: Float32Array.of(1, 1, 1), radius: 0.05 })!;
  assert.throws(() => world.addAero(set, [0, 1]), /three indices each/);
  assert.throws(() => world.addAero(set, [0, 1, 1]), /three different particles/);
  assert.throws(() => world.addAero(set, [0, 1, 9]));
  assert.throws(() => world.addAero(set, [0, 1, 2], { drag: 0 }), /drag is finite and above 0/);
  const aero = world.addAero(set, [[0, 1, 2]], { drag: 2 });
  world.step();
  assert.equal(aero.slots.length, 1);
  const dragWrites = () => writes.filter((w) => w.label === 'joints 3d' && w.offset === (aero.slots[0] * JOINT_FLOATS + J_AERO_DRAG) * 4).map((w) => f32(w, 1)[0]);
  aero.setEnabled(false);
  aero.setEnabled(true);
  assert.deepEqual(dragWrites().slice(-2), [0, 2]);
  assert.equal(aero.enabled, true);
  set.remove();
  assert.equal(aero.holding, false);
  world.destroy();
  // Refused with sleep, as bending is, before any slot is taken
  const sleepy = await World.create({ device: fakeDevice(), maxBodies: 4, maxParticles: 64, sleep: true });
  const s2 = sleepy.addParticles({ positions: Float32Array.of(0, 0, 0, 1, 0, 0, 0, 1, 0), masses: Float32Array.of(1, 1, 1), radius: 0.05 })!;
  assert.throws(() => sleepy.addAero(s2, [0, 1, 2]), /sleep/);
  sleepy.destroy();
  const plain = await World.create({ device: fakeDevice(), maxBodies: 4 });
  assert.throws(() => plain.addAero(set, [0, 1, 2]), /no particle region/);
  plain.destroy();
});

test('GpuSolver3D: an Aero from a reference gives the variants and its record', () => {
  const ref = new Solver();
  const wind: AeroWind = { velocity: [1, 0, 0], pressure: 0.72, gust: 0, up: [0, 0, 1], time: 0 };
  const ps = [[0, 0, 0], [1, 0, 0], [0, 1, 0]].map((p) => new Particle(ref, 1, 0.05, p));
  new Aero(ref, ps[0], ps[1], ps[2], wind, 0.75);
  const { device, writes } = loggingDevice();
  const gpu = new GpuSolver3D(device, ref, { spatialSort: false });
  assert.ok(gpu.aeroCode && gpu.bendingCode);
  const rec = writes.filter((w) => w.label === 'joints 3d' && w.data.byteLength >= JOINT_FLOATS * 4).map((w) => f32(w, JOINT_FLOATS)).find((o) => o[J_AERO_ENDS + 1] === -1 && o[J_AERO_DRAG] === 0.75);
  assert.ok(rec, 'the aero record');
  assert.equal(rec[J_AERO_ENDS], gpu.particleBase + 2);
  gpu.destroy();
  assert.throws(() => new GpuSolver3D(fakeDevice(), ref, { sleep: {} as Any }), /refused with sleep/);
  // A solver without the variant has none of it
  const plain = new Solver();
  [[0, 0, 0], [1, 0, 0], [0, 1, 0]].forEach((p) => new Particle(plain, 1, 0.05, p));
  const solver = new GpuSolver3D(fakeDevice(), plain, { spatialSort: false });
  assert.equal(solver.aeroCode, false);
  solver.destroy();
});

test('addCloth with aero and selfCollision: both variants compile together, and each cloth keeps its elements', async () => {
  const { log, cloth } = await scenario({ aero: true, selfCollision: true });
  const mods = modules(log);
  assert.ok(mods.some((m) => m.includes('fn selfColliding(')), 'the self-collision broadphase');
  assert.ok(mods.some((m) => m.includes('fn addAeroRows(')), 'the aero rows');
  assert.ok(mods.some((m) => m.includes('fn endpoints4(') && m.includes('info[id].x == T_AERO')), 'the aero topology');
  assert.equal(cloth.selfCollision, true);
  assert.equal(cloth.aero!.count, cloth.topology.triangles.length / 3);
});

test('aero composes with the position-precision variant (STE-3701): its rewrites apply on top, once', () => {
  for (const mode of ['compensated', 'displacement'] as const) {
    const code = positionPrecisionParticlesWGSL(aeroParticlesWGSL(bendParticlesWGSL(limitParticlesWGSL(makeParticleSolveWGSL(false)))), mode);
    assert.equal(code.split('fn addAeroRows(').length, 2);
    assert.ok(code.includes('fn transferLo('));
  }
});

test('World.wind.up (STE-3736): the aero frame while gravity is zero; with gravity, up stays against it', async () => {
  const up = (w: World) => w.solver.params.up.map((v: number) => v + 0);
  // Made with gravity, then set to zero: the wind's up (default +y), not the gravity it had
  const world = await World.create({ device: fakeDevice(), maxBodies: 4, gravity: [0, 0, -9.81] });
  assert.deepEqual([up(world), world.wind.up], [[0, 0, 1], [0, 1, 0]]);
  world.gravity = [0, 0, 0];
  assert.deepEqual(up(world), [0, 1, 0]);
  // Set while gravity is zero: scaled to unit length and taken at once; the getter gives it back
  world.wind = { up: [0, 0, 2] };
  assert.deepEqual([up(world), world.wind.up], [[0, 0, 1], [0, 0, 1]]);
  // Gravity back: up against it, whatever the wind's; and the wind's up again at zero
  world.gravity = [3, 0, 0];
  assert.deepEqual(up(world), [-1, 0, 0]);
  world.wind = { up: [0, 1, 1] };
  assert.deepEqual(up(world), [-1, 0, 0]);
  world.gravity = [0, 0, 0];
  assert.deepEqual(up(world), [0, 1 / Math.SQRT2, 1 / Math.SQRT2]);
  // Refused, changing nothing
  for (const bad of [[0, 0, 0], [1, 2], [0, NaN, 1], 'up'] as Any[]) assert.throws(() => (world.wind = { up: bad }), /World\.wind: up is three finite numbers, not all zero/, String(bad));
  assert.deepEqual(world.wind.up, [0, 1 / Math.SQRT2, 1 / Math.SQRT2]);
  world.destroy();
  // A World made with zero gravity starts as one set to it
  const zero = await World.create({ device: fakeDevice(), maxBodies: 4, gravity: [0, 0, 0] });
  assert.deepEqual(up(zero), [0, 1, 0]);
  zero.destroy();
});
