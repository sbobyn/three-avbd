// Cloth tethers (2026-12-04, STE-3653; src/lib/cloth-tethers.ts, World.addCloth `tethers`), host side:
// the generator on hand-checkable meshes (which anchors, geodesic and straight rest, the cap, ties,
// unreached particles, its checks), and addCloth's option: opt-in, so without it (absent, false or null) a
// cloth World makes, writes, compiles and dispatches what origin/main did (the fake-device log of
// tests/cloth-strain-limit.test.ts' scenario, pinned there on main); with it, one distance constraint
// a pair at TETHER_STIFFNESS with the strain limit, kept through repaint and switched by setEnabled.
// What tethers do to a cloth is measured on the GPU (tests-gpu/cloth-tethers.gpu.test.ts).

import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { test } from 'node:test';
import * as THREE from 'three/webgpu';
import { clothTethers } from '../src/lib/cloth-tethers.ts';
import { TETHER_STIFFNESS } from '../src/lib/cloth.ts';
import { World } from '../src/lib/world.ts';
import { fakeDevice } from './helpers/fake-device.ts';
import { INDIRECT } from './helpers/dispatch.ts';

type Any = any; // eslint-disable-line @typescript-eslint/no-explicit-any

/** A chain of `n` particles along x at 1 m, then turning up y at particle `turn` (an L). */
function chain(n: number, turn = n) {
  const positions: number[] = [];
  const edges: number[] = [];
  for (let i = 0; i < n; i++) {
    positions.push(Math.min(i, turn), Math.max(0, i - turn), 0);
    if (i) edges.push(i - 1, i);
  }
  return { positions, edges };
}

test('clothTethers: each particle to its nearest anchors along the edges, geodesic or straight rest, capped, ties to the lower anchor', () => {
  // A straight chain anchored at 0: one tether a particle, rest the distance either way
  const line = chain(5);
  const one = clothTethers(5, line.edges, line.positions, [0], { rest: 'geodesic', perParticle: 1 });
  assert.deepEqual([...one.pairs], [0, 1, 0, 2, 0, 3, 0, 4]);
  assert.deepEqual([...one.rest], [1, 2, 3, 4]);
  assert.deepEqual([...clothTethers(5, line.edges, line.positions, [0], { rest: 'straight', perParticle: 1 }).rest], [1, 2, 3, 4]);
  // An L (0..3 along x, then up): geodesic is the path, straight the chord
  const l = chain(6, 3);
  const g = clothTethers(6, l.edges, l.positions, [0], { rest: 'geodesic', perParticle: 1 });
  const s = clothTethers(6, l.edges, l.positions, [0], { rest: 'straight', perParticle: 1 });
  assert.deepEqual([...g.rest], [1, 2, 3, 4, 5]);
  assert.deepEqual([...s.rest], [1, 2, 3, Math.hypot(3, 1), Math.hypot(3, 2)]);
  // Anchored at both ends: one each (the nearer; the middle tie goes to the lower anchor), or both with perParticle 2
  const both = clothTethers(5, line.edges, line.positions, [4, 0], { rest: 'geodesic', perParticle: 1 });
  assert.deepEqual([...both.pairs], [0, 1, 0, 2, 4, 3]);
  const two = clothTethers(5, line.edges, line.positions, [0, 4], { rest: 'geodesic', perParticle: 2 });
  assert.deepEqual([...two.pairs], [0, 1, 4, 1, 0, 2, 4, 2, 4, 3, 0, 3]);
  assert.deepEqual([...two.rest], [1, 3, 2, 2, 1, 3]);
  // A cap above the anchors reachable gives what there is; anchors listed twice count once
  assert.equal(clothTethers(5, line.edges, line.positions, [0, 0], { rest: 'geodesic', perParticle: 3 }).rest.length, 4);
  // Particles no anchor reaches get none: two separate chains, one anchored
  const apart = { positions: [...line.positions, ...line.positions.map((x, k) => (k % 3 === 2 ? 5 : x))], edges: [...line.edges, ...line.edges.map((e) => e + 5)] };
  assert.deepEqual([...clothTethers(10, apart.edges, apart.positions, [0], { rest: 'geodesic', perParticle: 1 }).pairs], [0, 1, 0, 2, 0, 3, 0, 4]);
  // A grid's rows from its first column: along the row (a diagonal is longer than the row's edges)
  const plane = new THREE.PlaneGeometry(3, 2, 3, 2);
  const p = Array.from(plane.getAttribute('position').array as ArrayLike<number>);
  const ix = plane.index!.array as ArrayLike<number>;
  const edges: number[] = [];
  for (let t = 0; t < ix.length; t += 3) edges.push(ix[t], ix[t + 1], ix[t + 1], ix[t + 2], ix[t + 2], ix[t]);
  const grid = clothTethers(12, edges, p, [0, 4, 8], { rest: 'geodesic', perParticle: 1 });
  const rows = [];
  for (let k = 0; k < grid.rest.length; k++) rows.push([grid.pairs[2 * k], grid.pairs[2 * k + 1], grid.rest[k]]);
  assert.deepEqual(rows, [[0, 1, 1], [0, 2, 2], [0, 3, 3], [4, 5, 1], [4, 6, 2], [4, 7, 3], [8, 9, 1], [8, 10, 2], [8, 11, 3]]);
});

test('clothTethers: checks its options and anchors', () => {
  const line = chain(4);
  const make = (anchors: number[], options: Any) => () => clothTethers(4, line.edges, line.positions, anchors, options);
  assert.throws(make([0], { rest: 'geodesic', perParticle: 0 }), /perParticle is a whole number of at least 1/);
  assert.throws(make([0], { rest: 'geodesic', perParticle: 1.5 }), /perParticle is a whole number of at least 1/);
  assert.throws(make([0], { rest: 'chord', perParticle: 1 }), /rest is 'geodesic' or 'straight'/);
  assert.throws(make([4], { rest: 'geodesic', perParticle: 1 }), /anchors\[0\] is 4, not one of the 4 particles/);
  assert.throws(make([0, -1], { rest: 'geodesic', perParticle: 1 }), /anchors\[1\] is -1/);
  assert.deepEqual([...clothTethers(4, line.edges, line.positions, [], { rest: 'geodesic', perParticle: 1 }).pairs], [], 'no anchors, no tethers');
});

test('addCloth tethers: from the pins by default or the listed vertices, at TETHER_STIFFNESS with the limit (strainLimit, else 0.02), through repaint and setEnabled', async () => {
  const world = await World.create({ device: fakeDevice(), maxBodies: 4, maxParticles: 256 });
  const g = new THREE.PlaneGeometry(1, 1, 4, 4); // 5 × 5, vertex (i, j) at j * 5 + i
  const plain = world.addCloth(g, {})!;
  assert.equal(plain.tethers, null);
  const pinned = world.addCloth(g, { pins: [0, 4], tethers: true })!;
  const t = pinned.tethers!;
  assert.equal(t.count, 23, 'one for each of the 23 unpinned particles');
  assert.equal(t.stiffness, TETHER_STIFFNESS);
  assert.equal(t.strainLimit, 0.02);
  // Geodesic rests along the edges, from the f32 positions: (i, j) from the nearer top corner
  const map = pinned.renderToParticle;
  const p = pinned.set.positions;
  const edge = Math.hypot(p[3 * map[0]] - p[3 * map[1]], p[3 * map[0] + 1] - p[3 * map[1] + 1]);
  for (let k = 0; k < t.count; k++) assert.ok(t.rest[k] >= edge * 0.999, 'every rest at least one edge');
  const limited = world.addCloth(g, { pins: [0], strainLimit: 0.05, tethers: { rest: 'straight', perParticle: 2 } })!;
  assert.equal(limited.tethers!.strainLimit, 0.05, 'the cloth\'s strainLimit by default');
  assert.equal(limited.tethers!.count, 24, 'one anchor: one a particle, however many are allowed');
  const listed = world.addCloth(g, { tethers: { anchors: [0, 1, 2, 3, 4], limit: 0.01 } })!;
  assert.equal(listed.tethers!.count, 20);
  assert.equal(listed.tethers!.strainLimit, 0.01);
  for (let k = 0; k < 20; k++) assert.ok(Math.abs(listed.tethers!.rest[k] - Math.fround(0.25 * (1 + Math.floor(k / 5)))) < 1e-6, 'a column from the top row, straight down');
  listed.setEnabled(false);
  assert.equal(listed.tethers!.enabled, false);
  listed.setEnabled(true);
  assert.equal(listed.tethers!.enabled, true);
  listed.repaint({ stiffness: Array(25).fill(2) });
  assert.equal(listed.tethers!.holding, true, 'repaint keeps the tethers');
  listed.remove();
  assert.equal(listed.tethers!.holding, false, 'the set takes its tethers with it');
  world.destroy();
});

test('addCloth tethers: validated before a slot is taken', async () => {
  const world = await World.create({ device: fakeDevice(), maxBodies: 4, maxParticles: 128 });
  const g = new THREE.PlaneGeometry(1, 1, 3, 3);
  const refuses = (options: object, message: RegExp) => {
    assert.throws(() => world.addCloth(g, options), message);
    assert.equal(world.particleSets.length, 0, `nothing made for ${JSON.stringify(options)}`);
  };
  refuses({ tethers: 1 }, /tethers is true, false or \{ anchors\?, limit\?, rest\?, perParticle\? \}/);
  refuses({ tethers: { stiffness: 1 } }, /tethers has no option 'stiffness'/);
  refuses({ pins: [0], tethers: { limit: 0 } }, /tethers\.limit is a finite fraction above 0/);
  refuses({ pins: [0], tethers: { limit: Number.NaN } }, /tethers\.limit is a finite fraction above 0/);
  refuses({ pins: [0], tethers: { rest: 'chord' } }, /tethers\.rest is 'geodesic' or 'straight'/);
  refuses({ pins: [0], tethers: { perParticle: 0 } }, /tethers\.perParticle is a whole number of at least 1/);
  refuses({ tethers: { anchors: 3 } }, /tethers\.anchors is a list of vertex indices/);
  refuses({ tethers: { anchors: [16] } }, /tethers\.anchors\[0\] is 16, not one of the 16 vertices/);
  refuses({ tethers: true }, /tethers need anchors: pin some vertices \(weight 1\) or list tethers\.anchors/);
  refuses({ paint: { pin: Array(16).fill(0.5) }, tethers: true }, /tethers need anchors/);
  world.destroy();
});

// --- Without the option: what origin/main did (tests/cloth-strain-limit.test.ts' logging device and scenario) ---

function loggingDevice() {
  const device: Any = fakeDevice();
  const log: string[] = [];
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
  wrap(device.queue, 'writeBuffer', (b: Any, off: number, data: Any, dOff?: number, size?: number) => log.push(`w ${b.label} @${off} ${[...bytes(data, dOff, size)].join(',')}`));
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
  return { device: device as GPUDevice, log };
}
const sha = (log: string[]) => createHash('sha256').update(log.join('\n')).digest('hex');

async function scenario(options: object, worldOptions: object = {}) {
  const { device, log } = loggingDevice();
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
  return log;
}

// tests/cloth-strain-limit.test.ts' MAIN: taken on origin/main (967ed50), unchanged since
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

test('addCloth without tethers (absent, false or null) makes, writes, compiles and dispatches what origin/main did; with them the limit modules appear', async () => {
  for (const tethers of [undefined, false, null]) {
    assert.equal(sha(await scenario(tethers === undefined ? {} : { tethers }, { ...OPT_OUT, ...HOLD, ...INDIRECT })), MAIN);
    assert.equal(sha(await scenario(tethers === undefined ? {} : { tethers }, { ...HOLD, ...INDIRECT })), DEFAULT);
    assert.equal(sha(await scenario(tethers === undefined ? {} : { tethers }, INDIRECT)), REWIND);
  }
  const on = await scenario({ tethers: true });
  assert.notEqual(sha(on), REWIND);
  assert.ok(on.some((l) => l.startsWith('module ') && l.includes('fn limitForce(')), 'strain-limit code compiled for the tethers');
});
