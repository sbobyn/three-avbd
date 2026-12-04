// Continuous collision, first slice (STE-3343 WC-12, src/avbd3d/gpu/wgsl-ccd.ts) on a recording fake device (no
// GPU, no shader compilation; the pattern of tests/speculative-variant.test.ts):
//   - every broadphase and contacts module the collision stage can make rewrites into its CCD variant, each anchor
//     found once, and the default text has none of it;
//   - a World without `ccd` (or with minSpeed 0) compiles no CCD module and writes 0 to Params.fineGrid.w; with it,
//     the variants compile from the first step, the threshold is written there, and they stay when it is turned off;
//   - what the option refuses.
// That a default World makes, writes, compiles and dispatches exactly what main did is held by the fingerprints of
// tests/speculative-variant.test.ts and the other module pins, which this change leaves as they were. GPU behaviour
// is in tests-gpu/ccd.gpu.test.ts.

import assert from 'node:assert/strict';
import { test } from 'node:test';
import { ccdBroadphaseWGSL, ccdContactsWGSL } from '../src/avbd3d/gpu/wgsl-ccd.ts';
import { contactsHullWGSL, contactsWGSL, makeBoxWitnessContactsWGSL, makeBroadphaseWGSL, makeCapsuleContactsWGSL, makeParticleContactsWGSL, nativeSensorContactsHullWGSL, nativeSensorContactsWGSL } from '../src/avbd3d/gpu/wgsl-collision.ts';
import { hullVertexContactsWGSL } from '../src/avbd3d/gpu/wgsl-hull-vertices.ts';
import { selfCollisionBroadphaseWGSL } from '../src/avbd3d/gpu/wgsl-self-collision.ts';
import { World, type WorldOptions } from '../src/lib/world.ts';
import { fakeDevice } from './helpers/fake-gpu-log.ts';

type Any = any; // eslint-disable-line @typescript-eslint/no-explicit-any

/** Every broadphase module (particles, speculative particles, geometry routing, self-collision). */
function broadphases(): [string, string][] {
  const out: [string, string][] = [];
  for (const p of [false, true]) for (const sp of [false, true]) for (const g of [false, true]) {
    if (sp && !p) continue;
    out.push([`broadphase p${p} sp${sp} g${g}`, makeBroadphaseWGSL(p, sp, g)]);
    if (p) out.push([`broadphase self p${p} sp${sp} g${g}`, selfCollisionBroadphaseWGSL(makeBroadphaseWGSL(p, sp, g))]);
  }
  return out;
}

/** Every contacts module (hulls, sensors, witness, particles, capsules, speculative particles). */
function contacts(): [string, string][] {
  const out: [string, string][] = [['contacts', contactsWGSL], ['contacts hull', contactsHullWGSL], ['sensor', nativeSensorContactsWGSL], ['sensor hull', nativeSensorContactsHullWGSL]];
  for (const h of [false, true]) for (const s of [false, true]) {
    out.push([`witness h${h} s${s}`, makeBoxWitnessContactsWGSL(h, s)]);
    for (const w of [false, true]) for (const sp of [false, true]) {
      out.push([`particle h${h} s${s} w${w} sp${sp}`, makeParticleContactsWGSL(h, s, w, sp)]);
      for (const p of [false, true]) if (p || !sp) out.push([`capsule h${h} s${s} w${w} p${p} sp${sp}`, makeCapsuleContactsWGSL(h, s, w, p, sp)]);
    }
  }
  return out;
}

const count = (code: string, s: string) => code.split(s).length - 1;

test('every broadphase module rewrites into its CCD variant once; the default text has none of it', () => {
  for (const [name, code] of broadphases()) {
    assert.ok(!/ccd/i.test(code), `${name}: default text`);
    const v = ccdBroadphaseWGSL(code);
    assert.equal(count(v, 'fn ccdPad('), 1, name);
    assert.equal(count(v, 'fn ccdReach('), 1, name);
    assert.ok(v.includes('ccdReach('), name);
  }
});

test('every contacts module rewrites into its CCD variant once (ccdPoly only with hulls); the default text has none of it', () => {
  for (const [name, code] of contacts()) {
    assert.ok(!/ccd/i.test(code), `${name}: default text`);
    const v = ccdContactsWGSL(code);
    assert.equal(count(v, 'fn ccdPad('), 1, name);
    assert.equal(count(v, 'fn ccdSweepHits('), 1, name);
    assert.equal(count(v, 'fn ccdPoly('), code.includes('fn polyOf(') ? 1 : 0, name);
  }
  // the hull vertex fallback is made over the contacts module, after the rewrite
  const v = hullVertexContactsWGSL(ccdContactsWGSL(contactsHullWGSL), true);
  assert.equal(count(v, 'fn ccdPad('), 1);
});

test('a rewrite whose anchor is missing throws instead of compiling the default text', () => {
  assert.throws(() => ccdBroadphaseWGSL('fn main() {}'), /ccd/i);
  assert.throws(() => ccdContactsWGSL('fn main() {}'), /ccd/i);
});

/** A floor, a box thrown at it, and three steps; the CCD modules compiled and Params.fineGrid.w at each step. */
async function thrown(extra: Partial<WorldOptions>, after?: (world: World) => void) {
  const f = fakeDevice(8);
  const world = await World.create({ device: f.device, maxBodies: 8, ...extra });
  world.addBox({ size: [10, 1, 10], position: [0, -0.5, 0], fixed: true });
  world.addBox({ size: [0.1, 0.1, 0.1], position: [0, 1, 0], velocity: [0, -50, 0] });
  const thresholds: number[] = [];
  const params = world.solver as Any;
  for (let k = 0; k < 3; k++) {
    if (k === 2) after?.(world);
    world.step();
    thresholds.push(Math.fround(params.ccdSpeed));
  }
  const ccdModules = f.log.filter((l) => l.startsWith('module ') && l.includes('fn ccdPad(')).length;
  const hasCcd = world.solver.hasCcd;
  world.destroy();
  return { ccdModules, thresholds, hasCcd };
}

test('without ccd (or with minSpeed 0) no CCD module is compiled and the threshold is 0', async () => {
  for (const extra of [{}, { ccd: null }, { ccd: { minSpeed: 0 } }] as Partial<WorldOptions>[]) {
    const r = await thrown(extra);
    assert.equal(r.ccdModules, 0, JSON.stringify(extra));
    assert.deepEqual(r.thresholds, [0, 0, 0]);
    assert.equal(r.hasCcd, false);
  }
});

test('with ccd the broadphase and contacts variants compile from the first step, carry the threshold, and stay when it is turned off', async () => {
  const on = await thrown({ ccd: { minSpeed: 2 } });
  assert.equal(on.ccdModules, 2, 'broadphase and contacts');
  assert.deepEqual(on.thresholds, [2, 2, 2]);
  assert.equal(on.hasCcd, true);
  const off = await thrown({ ccd: { minSpeed: 2 } }, (world) => (world.ccd = null));
  assert.equal(off.ccdModules, 2, 'not remade');
  assert.deepEqual(off.thresholds, [2, 2, 0]);
  assert.equal(off.hasCcd, true);
  const late = await thrown({}, (world) => (world.ccd = { minSpeed: 3 }));
  assert.equal(late.ccdModules, 2);
  assert.deepEqual(late.thresholds, [0, 0, 3]);
});

test('ccd refuses anything but null or a finite speed of at least 0', async () => {
  const f = fakeDevice(8);
  for (const minSpeed of [-1, Infinity, NaN, '2' as unknown as number]) {
    await assert.rejects(World.create({ device: f.device, maxBodies: 4, ccd: { minSpeed } }), RangeError, String(minSpeed));
  }
  await assert.rejects(World.create({ device: f.device, maxBodies: 4, ccd: 3 as Any }), TypeError);
  const world = await World.create({ device: f.device, maxBodies: 4 });
  assert.throws(() => (world.ccd = { minSpeed: -2 }), RangeError);
  assert.equal(world.ccd, null);
  world.ccd = { minSpeed: 4 };
  assert.deepEqual(world.ccd, { minSpeed: 4 });
  world.destroy();
});
