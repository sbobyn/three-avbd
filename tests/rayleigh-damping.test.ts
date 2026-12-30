// Opt-in Rayleigh damping on distance and bending elements, host side (STE-3653, D3-6,
// docs/CLOTH_DESIGN.md §1.4), on a recording fake device (no GPU, no shader compilation; the logging
// device and scenario are tests/bending.test.ts's, as tests/aero.test.ts uses them):
//   - the variant: the default modules hold none of it; its rewrites apply once, with or without the
//     strain-limit and bending rows, compose with aero and position precision, and refuse a module
//     without their anchors;
//   - a cloth World without `damping` (absent or 0) makes, writes, compiles and dispatches what
//     origin/main did (the fingerprint tests/bending.test.ts pins for the same scenario);
//   - with it: the damped particle module, β in every finite distance and bending record (repaint
//     keeps it), the handles, and refusals.
// The element's formulas are tests/rayleigh-damping-ref.test.ts; GPU behaviour
// tests-gpu/rayleigh-damping.gpu.test.ts.

import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { test } from 'node:test';
import * as THREE from 'three/webgpu';
import { J_BEND_DAMPING, J_DIST_DAMPING, J_DIST_STIFFNESS, JOINT_FLOATS, T_BEND, T_DISTANCE } from '../src/avbd3d/gpu/layout.ts';
import { GpuSolver3D } from '../src/avbd3d/gpu/solver.ts';
import { aeroParticlesWGSL } from '../src/avbd3d/gpu/wgsl-aero.ts';
import { bendParticlesWGSL } from '../src/avbd3d/gpu/wgsl-bending.ts';
import { dampParticlesWGSL } from '../src/avbd3d/gpu/wgsl-damping.ts';
import { makeParticleSolveWGSL } from '../src/avbd3d/gpu/wgsl-particles.ts';
import { positionPrecisionParticlesWGSL } from '../src/avbd3d/gpu/wgsl-position-precision.ts';
import { solveBodyAuxWGSL, solveWGSLFor } from '../src/avbd3d/gpu/wgsl-solve.ts';
import { limitParticlesWGSL } from '../src/avbd3d/gpu/wgsl-strain-limit.ts';
import { Particle, Rigid } from '../src/avbd3d/ref/body.ts';
import { QuadraticBending } from '../src/avbd3d/ref/bending.ts';
import { DistanceConstraint } from '../src/avbd3d/ref/forces.ts';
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

const MARKS = ['fn dampStep(', 'k.restStart.z'];
const ROW = "    // DistanceConstraint.updatePrimal's damping";
const BEND = "    // QuadraticBending.updatePrimal's damping";

test('damping is a variant: the default modules hold none of it; its rewrites apply once with or without the limit and bending rows, and refuse other modules', () => {
  const none = (code: string) => MARKS.every((m) => !code.includes(m));
  assert.ok(none(solveBodyAuxWGSL));
  for (const distance of ['none', 'particles', 'rigid'] as const) for (const hinge of [false, true]) assert.ok(none(solveWGSLFor(distance, hinge, false)));
  for (const sensors of [false, true]) {
    const base = makeParticleSolveWGSL(sensors);
    assert.ok(none(base));
    for (const limited of [false, true]) {
      const code = limited ? limitParticlesWGSL(base) : base;
      const plain = dampParticlesWGSL(code, false);
      assert.equal(plain.split('fn dampStep(').length, 2);
      assert.equal(plain.split(ROW).length, 2);
      assert.equal(plain.split(BEND).length, 1, 'no bending rows to damp');
      if (limited) assert.ok(plain.indexOf(ROW) < plain.indexOf('let fl = limitForce(k, len);'), 'the damping row before the limit row, as the reference stamps');
      const bent = dampParticlesWGSL(bendParticlesWGSL(code), true);
      assert.equal(bent.split(BEND).length, 2);
      assert.equal(bent.split(ROW).length, 2);
      // aero and position precision rewrite on top, once
      for (const mode of ['compensated', 'displacement'] as const) {
        const all = positionPrecisionParticlesWGSL(aeroParticlesWGSL(bent), mode);
        assert.equal(all.split('fn addAeroRows(').length, 2);
        assert.equal(all.split('fn dampStep(').length, 2);
        assert.ok(all.includes('fn transferLo('));
      }
    }
    // The bending anchor is asked for but not there
    assert.throws(() => dampParticlesWGSL(base, true), /damping: the module holds the bending element's gradient 0 times/);
  }
  assert.throws(() => dampParticlesWGSL(solveBodyAuxWGSL, false), /damping: the module holds/);
});

test('addCloth without damping (absent or 0) makes, writes, compiles and dispatches what origin/main did', async () => {
  assert.equal(sha((await scenario({}, { ...OPT_OUT, ...HOLD, ...INDIRECT })).log), MAIN);
  assert.equal(sha((await scenario({ damping: 0 }, { ...OPT_OUT, ...HOLD, ...INDIRECT })).log), MAIN);
  assert.equal(sha((await scenario({}, { ...HOLD, ...INDIRECT })).log), DEFAULT);
  assert.equal(sha((await scenario({ damping: 0 }, { ...HOLD, ...INDIRECT })).log), DEFAULT);
  assert.equal(sha((await scenario({}, INDIRECT)).log), REWIND);
  assert.equal(sha((await scenario({ damping: 0 }, INDIRECT)).log), REWIND);
});

test('addCloth with damping: the damped particle module, and β in every distance and bending record, before and after a repaint', async () => {
  const beta = 0.004;
  const { log, writes, cloth } = await scenario({ damping: beta, bending: 1e-3 });
  const mods = modules(log);
  assert.ok(mods.some((m) => m.includes('fn dampStep(') && m.includes(ROW) && m.includes(BEND)), 'the particle module with both damping rows');
  assert.ok(mods.every((m) => !m.includes('fn dampStep(') || m.includes('fn primalParticles(') || m.includes('fn primalParticlesDirect(')), 'only the particle modules');
  // Records: every live T_DISTANCE and T_BEND record written whole holds β (a removed element's slot is written cleared: stiffness 0)
  const types = new Map<number, number>();
  for (const w of writes.filter((x) => x.label === 'joint info')) {
    const v = new Int32Array(w.data.buffer.slice(w.data.byteOffset, w.data.byteOffset + w.data.byteLength));
    for (let k = 0; k < v.length / 4; k++) types.set(w.offset / 16 + k, v[4 * k]);
  }
  const full = writes.filter((w) => w.label === 'joints 3d' && w.data.byteLength >= JOINT_FLOATS * 4);
  let distances = 0;
  let bends = 0;
  for (const w of full) {
    const slot = w.offset / (JOINT_FLOATS * 4);
    const o = f32(w, JOINT_FLOATS);
    if (o[J_DIST_STIFFNESS] === 0) continue;
    if (types.get(slot) === T_DISTANCE) {
      distances++;
      assert.equal(o[J_DIST_DAMPING], Math.fround(beta), `distance slot ${slot}`);
    } else if (types.get(slot) === T_BEND) {
      bends++;
      assert.equal(o[J_BEND_DAMPING], Math.fround(beta), `bend slot ${slot}`);
    }
  }
  assert.ok(distances > 0 && bends > 0, `${distances} distance and ${bends} bending records`);
  // The handles, after the repaint
  assert.ok(cloth.groups.length && cloth.groups.every((g) => g.constraints.damping === beta));
  assert.ok(cloth.bending.length && cloth.bending.every((g) => g.bending.damping === beta));
});

test('damping on a hard stretch: the edges take none, the cross springs and bending do', async () => {
  const { cloth } = await scenario({ stretch: 'hard', damping: 0.004, bending: 1e-3 });
  for (const g of cloth.groups) assert.equal(g.constraints.damping, g.kind === 'stretch' ? 0 : 0.004, g.kind);
  assert.ok(cloth.bending.every((g) => g.bending.damping === 0.004));
});

test('World: damping refusals before anything is made', async () => {
  const world = await World.create({ device: fakeDevice(), maxBodies: 4, maxParticles: 64 });
  const set = world.addParticles({ positions: Float32Array.of(0, 0, 0, 1, 0, 0, 0, 1, 0, 1, 1, 0.1), masses: Float32Array.of(1, 1, 1, 1), radius: 0.05 })!;
  const box = world.addBox({ size: [0.2, 0.2, 0.2], position: [3, 0, 0] })!;
  for (const bad of [-1, NaN, Infinity, 1e39, '0.01']) {
    assert.throws(() => world.addDistanceConstraints(set, [0, 1], { stiffness: 100, damping: bad as Any }), /damping is a finite time of at least 0 s/);
    assert.throws(() => world.addBending(set, [0, 1, 2, 3], { stiffness: 1, damping: bad as Any }), /damping is a finite time of at least 0 s/);
    assert.throws(() => world.addCloth(new THREE.PlaneGeometry(1, 1, 2, 2), { damping: bad as Any }), /damping is a finite time of at least 0 s/);
  }
  assert.throws(() => world.addDistanceConstraints(set, [0, 1], { stiffness: 'hard', damping: 0.01 }), /damping is for finite stiffness/);
  assert.throws(() => world.addDistanceConstraints([[{ set, index: 0 }, { body: box }]], { stiffness: 100, damping: 0.01 }), /damping needs particles or world points at both ends/);
  // A world point is an end it takes; 0 on a rigid end is no damping
  const tied = world.addDistanceConstraints([[{ set, index: 0 }, { point: [0, 1, 0] }]], { stiffness: 100, damping: 0.01 });
  assert.equal(tied.damping, 0.01);
  assert.equal(world.addDistanceConstraints([[{ set, index: 1 }, { body: box }]], { stiffness: 100, damping: 0 }).damping, 0);
  assert.equal(world.addDistanceConstraints(set, [1, 2], { stiffness: 100 }).damping, 0);
  world.step();
  assert.ok(world.solver.dampingCode);
  world.destroy();
});

test('GpuSolver3D: damping from a reference gives the variant and its records; a damped rigid end is refused; appendDistances checks it', () => {
  const ref = new Solver();
  const ps = [[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0.1]].map((p) => new Particle(ref, 1, 0.05, p));
  const e = new DistanceConstraint(ref, ps[0], ps[1], [0, 0, 0], [0, 0, 0], 100);
  e.damping = 0.003;
  const b = new QuadraticBending(ref, ps[0], ps[3], ps[1], ps[2], 1);
  b.damping = 0.005;
  const { device, writes } = loggingDevice();
  const gpu = new GpuSolver3D(device, ref, { spatialSort: false });
  assert.ok(gpu.dampingCode);
  const recs = writes.filter((w) => w.label === 'joints 3d' && w.data.byteLength >= JOINT_FLOATS * 4).map((w) => f32(w, JOINT_FLOATS));
  assert.ok(recs.some((o) => o[J_DIST_DAMPING] === Math.fround(0.003)), 'the distance record');
  assert.ok(recs.some((o) => o[J_BEND_DAMPING] === Math.fround(0.005)), 'the bending record');
  assert.throws(() => gpu.appendDistances([{ a: gpu.particleBase, b: gpu.particleBase + 1, rA: [0, 0, 0], rB: [0, 0, 0], stiffness: 10, rest: 1, damping: -1 }]), /damping is a finite time/);
  gpu.destroy();
  // Without damping: none of the variant
  const plain = new Solver();
  const qs = [[0, 0, 0], [1, 0, 0]].map((p) => new Particle(plain, 1, 0.05, p));
  new DistanceConstraint(plain, qs[0], qs[1], [0, 0, 0], [0, 0, 0], 100);
  const solver = new GpuSolver3D(fakeDevice(), plain, { spatialSort: false });
  assert.equal(solver.dampingCode, false);
  assert.throws(() => solver.seedFrom(ref), /./);
  solver.destroy();
  // A damped element on a rigid body
  const rigid = new Solver();
  const body = new Rigid(rigid, [0.2, 0.2, 0.2], 1, 0.5, [0, 0, 0]);
  const p = new Particle(rigid, 1, 0.05, [1, 0, 0]);
  const d = new DistanceConstraint(rigid, body, p, [0, 0, 0], [0, 0, 0], 100);
  d.damping = 0.01;
  assert.throws(() => new GpuSolver3D(fakeDevice(), rigid, { spatialSort: false }), /damping needs particles or a world point at its ends/);
});
