// Quadratic bending, host side (STE-3653, D3-3 and D3-4, docs/CLOTH_DESIGN.md §8.3), on a recording
// fake device (no GPU, no shader compilation):
//   - the variant: the default modules hold none of it; the rewrites of the solve, particle and
//     topology modules apply once to every variant and compose with the strain limit, joint tuning
//     and body-frame inertia;
//   - a cloth World without `bending` (absent or 0) makes, writes, compiles and dispatches what
//     origin/main did (the fake-device log of tests/cloth-strain-limit.test.ts's scenario, pinned
//     there on 967ed50);
//   - with it: the three bending modules, the adjacency sized for four entries a joint slot, and the
//     records a solver writes (from World.addBending and from a reference);
//   - refusals, removal with the set, setEnabled.
// GPU behaviour is in tests-gpu/bending.gpu.test.ts.

import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { test } from 'node:test';
import * as THREE from 'three/webgpu';
import { makeTopologyWGSL } from '../src/core/wgsl-topology.ts';
import { J_BEND_C, J_BEND_ENDS, J_BEND_K, J_BEND_PENALTY, J_BEND_STIFFNESS, JOINT_FLOATS, PRELUDE_3D, T_BEND, TOPOLOGY_ACCESSORS_3D } from '../src/avbd3d/gpu/layout.ts';
import { GpuSolver3D } from '../src/avbd3d/gpu/solver.ts';
import { bodyFrameInertiaWGSL } from '../src/avbd3d/gpu/wgsl-body-inertia.ts';
import { bendParticlesWGSL, bendSolveWGSL, bendTopologyWGSL } from '../src/avbd3d/gpu/wgsl-bending.ts';
import { checkJointTuning, tuneJointsWGSL } from '../src/avbd3d/gpu/wgsl-joint-tuning.ts';
import { makeParticleSolveWGSL } from '../src/avbd3d/gpu/wgsl-particles.ts';
import { solveBodyAuxWGSL, solveWGSLFor } from '../src/avbd3d/gpu/wgsl-solve.ts';
import { limitParticlesWGSL, limitSolveWGSL } from '../src/avbd3d/gpu/wgsl-strain-limit.ts';
import { Particle } from '../src/avbd3d/ref/body.ts';
import { QuadraticBending } from '../src/avbd3d/ref/bending.ts';
import { DistanceConstraint } from '../src/avbd3d/ref/forces.ts';
import { Solver } from '../src/avbd3d/ref/solver.ts';
import { World } from '../src/lib/world.ts';
import { fakeDevice } from './helpers/fake-device.ts';
import { INDIRECT } from './helpers/dispatch.ts';

type Any = any; // eslint-disable-line @typescript-eslint/no-explicit-any

/** helpers/fake-device.ts's device, logging every buffer, write (with its bytes), module, pipeline, bind group and dispatch (as tests/cloth-strain-limit.test.ts's). */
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

/** tests/cloth-strain-limit.test.ts's scenario: a painted 6 × 6 plane (stretch, cross springs, two pins), stepped, repainted, disabled and enabled, stepped. */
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

// The same log's fingerprint on origin/main (967ed50), before any change of this work (pinned there by
// tests/cloth-strain-limit.test.ts on the D3-2 follow-up branch; the scenario is copied unchanged).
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

test('bending is a variant: the default modules hold none of it; the rewrites apply once to every module and compose', () => {
  const marks = ['fn bendS(', 'T_BEND', 'endpoints4'];
  const none = (code: string) => marks.every((m) => !code.includes(m));
  assert.ok(none(solveBodyAuxWGSL));
  for (const distance of ['none', 'particles', 'rigid'] as const) {
    for (const hinge of [false, true]) {
      for (const sensorProof of [false, true]) {
        const base = solveWGSLFor(distance, hinge, sensorProof);
        assert.ok(none(base));
        for (const code of [base, limitSolveWGSL(distance === 'none' ? solveWGSLFor('particles', hinge, sensorProof) : base)]) {
          const on = bendSolveWGSL(code);
          for (const m of ['fn warmStartBend(', 'fn dualBend(', '    warmStartBend(j);\n', '    dualBend(j);\n']) assert.ok(on.includes(m), `${distance} ${hinge} ${sensorProof}: ${m}`);
          // Joint tuning and body-frame inertia still apply on top
          assert.ok(tuneJointsWGSL(on, checkJointTuning({ alpha: 0.9, loadPenalty: 1 }, 't')).includes('JOINT_ALPHA'));
          assert.ok(bodyFrameInertiaWGSL(tuneJointsWGSL(on, null), true).includes('fn dualBend('));
        }
      }
    }
  }
  assert.ok(bendSolveWGSL(solveBodyAuxWGSL).includes('fn dualBend('));
  for (const sensors of [false, true]) {
    const base = makeParticleSolveWGSL(sensors);
    assert.ok(none(base));
    for (const code of [base, limitParticlesWGSL(base)]) assert.ok(bendParticlesWGSL(code).includes('  if (t == T_BEND) {\n'));
  }
  for (const particles of [false, true]) {
    const base = makeTopologyWGSL(PRELUDE_3D, TOPOLOGY_ACCESSORS_3D, '', 0, particles);
    assert.ok(none(base));
    const on = bendTopologyWGSL(base);
    assert.equal(on.split('3u * atomicLoad(&adj[b])').length - 1, 4, 'every loop over neighbours');
    assert.ok(on.includes('fn endpoints4(') && on.includes('for (var s = 0; s < 4; s++)'));
  }
  // A module without the anchors: refused loudly
  assert.throws(() => bendParticlesWGSL(solveBodyAuxWGSL), /bending: the module holds/);
  assert.throws(() => bendTopologyWGSL(solveBodyAuxWGSL), /bending: the module holds/);
});

test('addCloth without bending (absent or 0) makes, writes, compiles and dispatches what origin/main did', async () => {
  assert.equal(sha((await scenario({}, { ...OPT_OUT, ...HOLD, ...INDIRECT })).log), MAIN);
  assert.equal(sha((await scenario({ bending: 0 }, { ...OPT_OUT, ...HOLD, ...INDIRECT })).log), MAIN);
  assert.equal(sha((await scenario({}, { ...HOLD, ...INDIRECT })).log), DEFAULT);
  assert.equal(sha((await scenario({ bending: 0 }, { ...HOLD, ...INDIRECT })).log), DEFAULT);
  assert.equal(sha((await scenario({}, INDIRECT)).log), REWIND);
  assert.equal(sha((await scenario({ bending: 0 }, INDIRECT)).log), REWIND);
});

test('addCloth with bending: an element on every hinge, the bending modules, a four-entry adjacency, the records', async () => {
  const { log, writes, cloth } = await scenario({ bending: 2e-3 });
  const mods = modules(log);
  assert.ok(mods.some((m) => m.includes('fn dualBend(')), 'solve');
  assert.ok(mods.some((m) => m.includes('fn addParticleJoint(') && m.includes('  if (t == T_BEND) {\n')), 'particles');
  assert.ok(mods.some((m) => m.includes('fn endpoints4(')), 'topology');
  // Hinges grouped by the mean painted scale of their four particles, all of them
  const hinges = cloth.topology.hinges.length / 4;
  assert.ok(hinges > 0);
  assert.equal(cloth.bending.reduce((n, g) => n + g.bending.count, 0), hinges);
  for (const g of cloth.bending) assert.equal(g.bending.stiffness, 2e-3 * g.scale);
  // Adjacency: after the variant, sized with four entries a joint slot (none was before it)
  const adj = log.filter((l) => l.startsWith('buf adjacency ')).map((l) => Number(l.split(' ')[2]));
  const before = (await scenario({})).log.filter((l) => l.startsWith('buf adjacency ')).map((l) => Number(l.split(' ')[2]));
  assert.ok(Math.max(...adj) > Math.max(...before), `adjacency ${Math.max(...adj)} against ${Math.max(...before)}`);
  // A record as the solver wrote it: info T_BEND with the edge, the opposite vertices as floats, K and c
  const infos = writes.filter((w) => w.label === 'joint info');
  const bendInfo = infos.find((w) => new Int32Array(w.data.buffer.slice(w.data.byteOffset, w.data.byteOffset + 16))[0] === T_BEND);
  assert.ok(bendInfo, 'a T_BEND info record');
  const slot = bendInfo.offset / 16;
  const rec = writes.filter((w) => w.label === 'joints 3d' && w.offset === slot * JOINT_FLOATS * 4 && w.data.byteLength >= JOINT_FLOATS * 4)[0];
  const o = new Float32Array(rec.data.buffer.slice(rec.data.byteOffset, rec.data.byteOffset + JOINT_FLOATS * 4));
  assert.equal(o[J_BEND_PENALTY], 0);
  assert.ok(o[J_BEND_STIFFNESS] > 0);
  assert.ok(Math.abs(o[J_BEND_K] + o[J_BEND_K + 1] + o[J_BEND_K + 2] + o[J_BEND_K + 3]) < 1e-4, 'Σ K = 0');
  assert.ok(o[J_BEND_C] > 0);
  assert.ok(Number.isInteger(o[J_BEND_ENDS]) && Number.isInteger(o[J_BEND_ENDS + 1]) && o[J_BEND_ENDS] !== o[J_BEND_ENDS + 1]);
});

test('World.addBending: refusals, setEnabled, and removal with its set', async () => {
  const { device, writes } = loggingDevice();
  const world = await World.create({ device, maxBodies: 4, maxParticles: 64 });
  const set = world.addParticles({ positions: Float32Array.of(0, 0, 0, 1, 0, 0, 0.5, 1, 0, 0.5, -1, 0, 3, 0, 0), masses: Float32Array.of(1, 1, 1, 1, 1), radius: 0.05 })!;
  assert.throws(() => world.addBending(set, [0, 1, 2], { stiffness: 1 }), /four indices each/);
  assert.throws(() => world.addBending(set, [0, 1, 2, 2], { stiffness: 1 }), /four different particles/);
  assert.throws(() => world.addBending(set, [0, 1, 2, 9], { stiffness: 1 }));
  assert.throws(() => world.addBending(set, [0, 1, 2, 3], { stiffness: 0 }), /stiffness is finite and above 0/);
  assert.throws(() => world.addBending(set, [0, 1, 2, 3], { stiffness: Infinity }), /stiffness is finite and above 0/);
  // 0, 1, 4 are on a line: a degenerate triangle
  assert.throws(() => world.addBending(set, [0, 1, 4, 3], { stiffness: 1 }), /degenerate triangle/);
  const bending = world.addBending(set, [[0, 1, 2, 3]], { stiffness: 0.5 });
  assert.equal(bending.count, 1);
  world.step();
  assert.equal(bending.slots.length, 1);
  const stiffnessWrites = () => writes.filter((w) => w.label === 'joints 3d' && w.offset === (bending.slots[0] * JOINT_FLOATS + J_BEND_PENALTY) * 4).map((w) => [...new Float32Array(w.data.buffer.slice(w.data.byteOffset, w.data.byteOffset + 16))]);
  bending.setEnabled(false);
  bending.setEnabled(true);
  // (The first write at that offset is the record itself: penLin is its first lane)
  assert.deepEqual(stiffnessWrites().slice(-2), [[0, 0, 0, 0], [0, 0, 0, 0.5]]);
  set.remove();
  assert.equal(bending.holding, false);
  world.destroy();
  // No particle region
  const plain = await World.create({ device: fakeDevice(), maxBodies: 4 });
  assert.throws(() => plain.addBending(set, [0, 1, 2, 3], { stiffness: 1 }), /no particle region/);
  plain.destroy();
});

test('GpuSolver3D: records from a reference, and the options bending is refused with', () => {
  const ref = new Solver();
  const ps = [[0, 0, 0], [1, 0, 0], [0.5, 1, 0], [0.5, -1, 0]].map((p) => new Particle(ref, 1, 0.05, p));
  new DistanceConstraint(ref, ps[0], ps[1], [0, 0, 0], [0, 0, 0], Infinity);
  const e = new QuadraticBending(ref, ps[0], ps[1], ps[2], ps[3], 0.25);
  e.penalty = 0.125;
  const { device, writes } = loggingDevice();
  const gpu = new GpuSolver3D(device, ref, { spatialSort: false });
  assert.ok(gpu.bendingCode);
  const rec = writes.filter((w) => w.label === 'joints 3d' && w.offset === 1 * JOINT_FLOATS * 4)[0];
  const o = new Float32Array(rec.data.buffer.slice(rec.data.byteOffset, rec.data.byteOffset + JOINT_FLOATS * 4));
  assert.deepEqual([o[J_BEND_PENALTY], o[J_BEND_STIFFNESS]], [0.125, 0.25]);
  assert.deepEqual([...o.subarray(J_BEND_K, J_BEND_K + 4)], [...Float32Array.from(e.K)]);
  assert.equal(o[J_BEND_C], Math.fround(e.c));
  assert.deepEqual([o[J_BEND_ENDS], o[J_BEND_ENDS + 1]], [gpu.particleBase + 2, gpu.particleBase + 3]);
  gpu.destroy();
  assert.throws(() => new GpuSolver3D(fakeDevice(), ref, { islands: true }), /refused with islands/);
  assert.throws(() => new GpuSolver3D(fakeDevice(), ref, { sleep: {} as Any }), /refused with sleep/);
  // A solver without the variant refuses a reference with bending in seedFrom
  const plain = new Solver();
  [[0, 0, 0], [1, 0, 0], [0.5, 1, 0], [0.5, -1, 0]].forEach((p) => new Particle(plain, 1, 0.05, p));
  const solver = new GpuSolver3D(fakeDevice(), plain, { spatialSort: false });
  assert.equal(solver.bendingCode, false);
  assert.throws(() => solver.seedFrom(ref), /bending elements this solver was not made with|joints differ|distance elements differ/);
  solver.destroy();
});
