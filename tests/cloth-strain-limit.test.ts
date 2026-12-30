// `addCloth({ strainLimit })` (STE-3653, D3-2 follow-up, docs/CLOTH_DESIGN.md "D3-2 follow-up"):
// opt-in, passed to the stretch edges' `addDistanceConstraints` only. Without it (absent, 0 or null) a
// cloth World makes, writes, compiles and dispatches what origin/main did (a fake-device log pinned on
// main before the change); with it, the strain-limit modules appear and only the stretch handles carry
// it, through `repaint` too. Bit-for-bit equality with a hand-built limited sheet is on the GPU
// (tests-gpu/cloth.gpu.test.ts).

import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { test } from 'node:test';
import * as THREE from 'three/webgpu';
import { World } from '../src/lib/world.ts';
import { fakeDevice } from './helpers/fake-device.ts';
import { INDIRECT } from './helpers/dispatch.ts';

type Any = any; // eslint-disable-line @typescript-eslint/no-explicit-any

/** helpers/fake-device.ts's device, logging every buffer, write (with its bytes), module, pipeline, bind group and dispatch. */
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
const modules = (log: string[]) => log.filter((l) => l.startsWith('module '));

/** A World with a painted 6 × 6 plane (stretch, cross springs, two pins), stepped, repainted, disabled and enabled, stepped. */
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
  return { log, cloth };
}

// Taken on origin/main (967ed50) before the change.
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

test('addCloth without a strain limit (absent, 0, null) makes, writes, compiles and dispatches what origin/main did', async () => {
  const got = sha((await scenario({}, INDIRECT)).log);
  if (process.env.PRINT_FINGERPRINTS) console.log(got);
  assert.equal(got, REWIND);
  assert.equal(sha((await scenario({ strainLimit: 0 }, INDIRECT)).log), REWIND);
  assert.equal(sha((await scenario({ strainLimit: null }, INDIRECT)).log), REWIND);
  for (const strainLimit of [undefined, 0, null]) assert.equal(sha((await scenario(strainLimit === undefined ? {} : { strainLimit }, { ...HOLD, ...INDIRECT })).log), DEFAULT);
  for (const strainLimit of [undefined, 0, null]) assert.equal(sha((await scenario(strainLimit === undefined ? {} : { strainLimit }, { ...OPT_OUT, ...HOLD, ...INDIRECT })).log), MAIN);
  assert.ok(modules((await scenario({}, INDIRECT)).log).every((m) => !m.includes('limitForce')), 'no strain-limit code compiled');
});

test('addCloth with a strain limit: the limit modules appear, the stretch handles carry it (through repaint), the bend handles do not', async () => {
  const { log, cloth } = await scenario({ strainLimit: 0.02 });
  assert.ok(modules(log).some((m) => m.includes('fn limitForce(')), 'strain-limit code compiled');
  const stretch = cloth.groups.filter((g) => g.kind === 'stretch');
  const bend = cloth.groups.filter((g) => g.kind === 'bend');
  assert.ok(stretch.length > 1 && bend.length > 0, 'painted: several stretch groups, and bend groups');
  for (const g of stretch) assert.equal(g.constraints.strainLimit, 0.02);
  for (const g of bend) assert.equal(g.constraints.strainLimit, 0);
});

test('addCloth strainLimit: validated as addDistanceConstraints validates it, before a slot is taken; not with hard stretch', async () => {
  const world = await World.create({ device: fakeDevice(), maxBodies: 4, maxParticles: 128 });
  const g = new THREE.PlaneGeometry(1, 1, 3, 3);
  const refuses = (options: object, message: RegExp) => {
    assert.throws(() => world.addCloth(g, options), message);
    assert.equal(world.particleSets.length, 0, `nothing made for ${JSON.stringify(options)}`);
  };
  for (const bad of [-0.01, Number.NaN, Infinity, 1e39, '0.02', true]) refuses({ strainLimit: bad }, /addCloth: strainLimit is a finite fraction of at least 0/);
  refuses({ stretch: 'hard', strainLimit: 0.02 }, /addCloth: a strainLimit is for finite stretch stiffness; a hard edge already holds its length/);
  assert.ok(world.addCloth(g, { stretch: 'hard', strainLimit: 0 }), 'hard stretch with no limit is fine');
  world.destroy();
});
