// Particle self-collision C1, host side (STE-3653 D3-7, docs/CLOTH_DESIGN.md §4.3), on a recording
// fake device (no GPU, no shader compilation):
//   - the variant: the default broadphase texts hold none of it; the rewrite applies once to every
//     particle broadphase (plain, speculative, geometry, both) and refuses a rigid-only one;
//   - a cloth World without `selfCollision` (absent or false) makes, writes, compiles and dispatches
//     what origin/main did (tests/cloth-strain-limit.test.ts's scenario and its pinned log);
//   - with it: the self-collision broadphase, the ranges after the no-collide list, each hinge's
//     opposite vertices in the list (by a cross spring or held by the hinge's edge), removal, and the
//     refusals.
// GPU behaviour is in tests-gpu/self-collision.gpu.test.ts.

import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { test } from 'node:test';
import * as THREE from 'three/webgpu';
import { makeBroadphaseWGSL } from '../src/avbd3d/gpu/wgsl-collision.ts';
import { selfCollisionBroadphaseWGSL } from '../src/avbd3d/gpu/wgsl-self-collision.ts';
import { World } from '../src/lib/world.ts';
import { fakeDevice } from './helpers/fake-device.ts';
import { INDIRECT } from './helpers/dispatch.ts';

type Any = any; // eslint-disable-line @typescript-eslint/no-explicit-any

/** helpers/fake-device.ts's device, logging every buffer, write (with its bytes), module, pipeline, bind group and dispatch (as tests/bending.test.ts's). */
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

// The scenario's fingerprint on origin/main (967ed50), pinned by tests/cloth-strain-limit.test.ts and
// reused by tests/bending.test.ts; the scenario is copied unchanged.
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

/** The statics buffer's last full upload as u32 words. */
function lastStatics(writes: { label: string; offset: number; data: Uint8Array }[]): Uint32Array {
  const w = writes.filter((x) => x.label === 'statics' && x.offset === 0).at(-1)!;
  return new Uint32Array(w.data.buffer.slice(w.data.byteOffset, w.data.byteOffset + w.data.byteLength));
}

test('self-collision is a broadphase variant: the defaults hold none of it; the rewrite applies once to every particle broadphase', () => {
  const none = (code: string) => !code.includes('selfColliding');
  for (const particles of [false, true]) for (const speculative of particles ? [false, true] : [false]) for (const geometry of [false, true]) {
    const base = makeBroadphaseWGSL(particles, speculative, geometry);
    assert.ok(none(base));
    if (!particles) {
      assert.throws(() => selfCollisionBroadphaseWGSL(base), /self-collision: the broadphase holds the particle–particle skip 0 times/);
      continue;
    }
    const on = selfCollisionBroadphaseWGSL(base);
    assert.equal(on.split('fn selfColliding(').length - 1, 1, `${speculative} ${geometry}`);
    assert.ok(on.includes('&& !(selfColliding(j) && selfColliding(P.index))) { return; }'));
    assert.ok(!on.includes('particle-particle contact waits for D8'));
  }
});

test('addCloth without selfCollision (absent or false) makes, writes, compiles and dispatches what origin/main did', async () => {
  assert.equal(sha((await scenario({}, { ...OPT_OUT, ...HOLD, ...INDIRECT })).log), MAIN);
  assert.equal(sha((await scenario({ selfCollision: false }, { ...OPT_OUT, ...HOLD, ...INDIRECT })).log), MAIN);
  assert.equal(sha((await scenario({}, { ...HOLD, ...INDIRECT })).log), DEFAULT);
  assert.equal(sha((await scenario({ selfCollision: false }, { ...HOLD, ...INDIRECT })).log), DEFAULT);
  assert.equal(sha((await scenario({}, INDIRECT)).log), REWIND);
  assert.equal(sha((await scenario({ selfCollision: false }, INDIRECT)).log), REWIND);
});

test('addCloth with selfCollision: the broadphase variant, its range after the no-collide list, each hinge\'s opposite vertices excluded', async () => {
  const { log, writes, cloth } = await scenario({ selfCollision: true });
  assert.equal(cloth.selfCollision, true);
  const mods = modules(log);
  assert.ok(mods.some((m) => m.includes('fn selfColliding(') && m.includes('fn findPairs(')), 'the broadphase variant');
  // Statics: large bodies, then (hi, lo, slot) triples, then the ranges' count and [first, end) each
  const words = lastStatics(writes);
  // The range is the last two words, with its count before them
  const [count, first, end] = Array.from(words.slice(-3));
  assert.equal(count, 1);
  assert.equal(end - first, 36, 'the cloth\'s 36 particles');

  // Each hinge's two opposite vertices are in the list once: by its cross spring with `bend` (the
  // scenario's 300), else held by its interior edge's stretch record; `bending` adds its own edges
  const list = async (options: object) => {
    const { writes, cloth: c } = await scenario({ selfCollision: true, ...options });
    const w = lastStatics(writes);
    const large: number = (c.world.solver as Any).largeCount;
    const entries = new Map<string, number[]>();
    for (let k = large; k + 3 <= w.length - 3; k += 3) {
      const key = `${w[k]},${w[k + 1]}`;
      entries.set(key, [...(entries.get(key) ?? []), w[k + 2]]);
    }
    return { entries, n: (w.length - 3 - large) / 3, base: w.at(-2)!, c };
  };
  const springs = await list({});
  const edges = await list({ bend: 0 });
  const bent = await list({ bend: 0, bending: 1e-3 });
  const q = edges.c.topology.hinges;
  const H = q.length / 4;
  assert.ok(H > 0);
  const key = (x: number, y: number) => `${Math.max(x, y)},${Math.min(x, y)}`;
  for (const { entries, base } of [springs, edges, bent]) {
    for (let h = 0; h < H; h++) assert.equal(entries.get(key(base + q[4 * h + 2], base + q[4 * h + 3]))?.length, 1, `hinge ${h}'s opposite vertices, once`);
  }
  for (let h = 0; h < H; h++) {
    // Held by the interior edge: the same joint slot as the edge's own entry
    const [edge] = edges.entries.get(key(edges.base + q[4 * h], edges.base + q[4 * h + 1]))!;
    assert.deepEqual(edges.entries.get(key(edges.base + q[4 * h + 2], edges.base + q[4 * h + 3])), [edge], `hinge ${h} held by its edge`);
  }
  assert.equal(edges.n, springs.n, 'one entry a hinge either way');
  assert.equal(bent.n - edges.n, H, 'bending: one more entry an element (its edge)');
});

test('self-collision composes with strainLimit and bending: every variant compiled, the opposite vertices excluded once', async () => {
  const { log, writes, cloth } = await scenario({ selfCollision: true, strainLimit: 0.05, bend: 0, bending: 1e-3 });
  const mods = modules(log);
  assert.ok(mods.some((m) => m.includes('fn selfColliding(')), 'the self-collision broadphase');
  assert.ok(mods.some((m) => m.includes('fn limitC(')), 'the strain limit');
  assert.ok(mods.some((m) => m.includes('fn warmStartBend(')), 'bending');
  assert.equal(cloth.selfCollision && cloth.bending.length > 0, true);
  const words = lastStatics(writes);
  assert.equal(words.at(-3), 1, 'one range');
});

test('self-collision: ranges follow sets, removal drops them, refusals', async () => {
  const { device, writes } = loggingDevice();
  const world = await World.create({ device, maxBodies: 4, maxParticles: 256 });
  const g = new THREE.PlaneGeometry(1, 1, 3, 3);
  const a = world.addCloth(g, { selfCollision: true })!;
  const b = world.addCloth(g, {})!;
  const c = world.addCloth(g, { selfCollision: true })!;
  world.step();
  let words = lastStatics(writes);
  const ranges = (w: Uint32Array, n: number) => Array.from(w.slice(w.length - 2 * n - 1));
  assert.deepEqual(ranges(words, 2), [2, world.solver.particleBase + a.set.offset, world.solver.particleBase + a.set.offset + 16, world.solver.particleBase + c.set.offset, world.solver.particleBase + c.set.offset + 16]);
  assert.equal(b.selfCollision, false);
  // Removing a self-colliding cloth's set drops its range at the next step
  a.set.remove();
  world.step();
  words = lastStatics(writes);
  assert.deepEqual(ranges(words, 1), [1, world.solver.particleBase + c.set.offset, world.solver.particleBase + c.set.offset + 16]);
  // Solver-level checks
  assert.throws(() => world.solver.setSelfCollisionRanges([{ first: 250, count: 10 }]), /not within the 256 particle slots/);
  assert.throws(() => world.solver.excludeParticlePairs([{ a: 0, b: 0, slot: 0 }]), /two different particle slots and a live joint slot/);
  world.destroy();
  // Refused in a World made with sleep, before a slot is taken
  const sleepy = await World.create({ device: fakeDevice() as GPUDevice, maxBodies: 4, maxParticles: 64, sleep: true });
  assert.throws(() => sleepy.addCloth(g, { selfCollision: true }), /self-collision is refused with sleep/);
  assert.equal(sleepy.particleSets.length, 0);
  sleepy.destroy();
});
