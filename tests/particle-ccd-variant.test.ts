// Speculative contacts for moving particle pairs (STE-3728, src/avbd3d/gpu/wgsl-particle-ccd.ts, World `particleCcd`)
// on a recording fake device (no GPU, no shader compilation; the pattern of tests/ccd-variant.test.ts):
//   - every speculative particle broadphase (with and without self-collision, geometry routing and the CCD rewrite)
//     and contacts module (particles and capsules, hulls, sensors, witness, with and without CCD) rewrites into its
//     particleCcd variant, each anchor found once, the hull vertex and particle margin rewrites composing over it;
//     the default text has none of it, and a missing anchor throws; the cap's private list (STE-3752): offered in
//     testPair, flushed after both probing kernels' walks through the shared append, no storage buffer added;
//   - a World without the option compiles none of it and makes the 16-word counter block it did; with it, the
//     broadphase and contacts variants compile at creation, the self-collision broadphase (compiled later) and the
//     CCD variants carry it too, and the counter block is 18 words;
//   - what the option refuses;
//   - the particle-pair scope (`particleCcd: 'particles'`): one line more in pccdPad, compiled only when asked.
// That a default World makes, writes, compiles and dispatches exactly what main did is held by the fingerprints of
// tests/speculative-variant.test.ts and the other module pins, which this change leaves as they were. GPU behaviour
// is in tests-gpu/particle-ccd.gpu.test.ts.

import assert from 'node:assert/strict';
import { test } from 'node:test';
import * as THREE from 'three/webgpu';
import { COUNTER_WORDS } from '../src/core/gpu-layout.ts';
import { ccdBroadphaseWGSL, ccdContactsWGSL } from '../src/avbd3d/gpu/wgsl-ccd.ts';
import { makeBroadphaseWGSL, makeCapsuleContactsWGSL, makeParticleContactsWGSL } from '../src/avbd3d/gpu/wgsl-collision.ts';
import { hullVertexContactsWGSL } from '../src/avbd3d/gpu/wgsl-hull-vertices.ts';
import { particleCcdBroadphaseWGSL, particleCcdContactsWGSL, PCCD_COUNTER_WORDS } from '../src/avbd3d/gpu/wgsl-particle-ccd.ts';
import { particleMarginWGSL } from '../src/avbd3d/gpu/wgsl-particle-margin.ts';
import { selfCollisionBroadphaseWGSL } from '../src/avbd3d/gpu/wgsl-self-collision.ts';
import { World, type WorldOptions } from '../src/lib/world.ts';
import { fakeDevice } from './helpers/fake-gpu-log.ts';

const count = (code: string, s: string) => code.split(s).length - 1;

/** Every speculative particle broadphase: self-collision, geometry routing, CCD. */
function broadphases(): [string, string][] {
  const out: [string, string][] = [];
  for (const g of [false, true]) for (const self of [false, true]) for (const ccd of [false, true]) {
    const base = makeBroadphaseWGSL(true, true, g);
    const s = self ? selfCollisionBroadphaseWGSL(base) : base;
    out.push([`broadphase g${g} self${self} ccd${ccd}`, ccd ? ccdBroadphaseWGSL(s) : s]);
  }
  return out;
}

/** Every speculative particle contacts module: particles or capsules, hulls, sensors, witness, CCD. */
function contacts(): [string, string][] {
  const out: [string, string][] = [];
  for (const h of [false, true]) for (const s of [false, true]) for (const w of [false, true]) for (const ccd of [false, true]) {
    for (const capsules of [false, true]) {
      const base = capsules ? makeCapsuleContactsWGSL(h, s, w, true, true) : makeParticleContactsWGSL(h, s, w, true);
      out.push([`contacts h${h} s${s} w${w} capsules${capsules} ccd${ccd}`, ccd ? ccdContactsWGSL(base) : base]);
    }
  }
  return out;
}

test('every speculative particle broadphase rewrites into its particleCcd variant once; the default text has none of it', () => {
  for (const [name, code] of broadphases()) {
    assert.ok(!code.includes('pccd'), `${name}: default text`);
    const v = particleCcdBroadphaseWGSL(code);
    assert.equal(count(v, 'fn pccdPad('), 1, name);
    assert.equal(count(v, 'fn pccdTubeWalk('), 1, name);
    assert.equal(count(v, 'pccdTubeWalk(P, c, level, ownLevel'), 1, name);
    assert.equal(count(v, 'return ccdReach(i, level);'), Number(name.endsWith('ccdtrue')), name);
    assert.equal(count(v, 'let pad = max(pccdSpec, pccd);'), 1, name);
    // The cap keeps the soonest to impact in a private list, emitted after the walks (STE-3752): offered once in
    // testPair, flushed at the end of both probing kernels, sharing testPair's original emission; no pair
    // is kept in walk order any more, and no storage buffer is added
    assert.equal(count(v, 'fn pccdOffer('), 1, name);
    assert.equal(count(v, 'pccdOffer(j, '), 1, name);
    assert.equal(count(v, 'fn pccdFlush('), 1, name);
    assert.equal(count(v, '  pccdFlush(i);\n}\n'), 2, `${name}: findPairs and findFixedLarge`);
    assert.equal(count(v, 'pccdKept += 1u'), 0, name);
    assert.equal(count(v, 'var<storage'), count(code, 'var<storage'), name);
    const testPair = code.slice(code.indexOf('fn testPair(P: Probe, j: u32) {'));
    const emission = testPair.slice(testPair.indexOf('  if (ignored(a, b)) { return; }') + '  if (ignored(a, b)) { return; }'.length, testPair.indexOf('\n}\n'));
    assert.equal(count(v, `fn pccdEmit(a: u32, b: u32) {${emission}\n}`), 1, `${name}: pccdEmit is testPair's emission`);
    assert.equal(count(v, 'pairs[slot] = vec2u(a, b);'), 1, `${name}: one shared append`);
  }
  // The default (non-speculative) particle broadphase has no speculative pad to extend
  assert.throws(() => particleCcdBroadphaseWGSL(makeBroadphaseWGSL(true)), /particleCcd: the broadphase module holds the speculative pad 0 times/);
});

test('every speculative particle contacts module rewrites into its particleCcd variant once, under the hull vertex and margin rewrites', () => {
  for (const [name, code] of contacts()) {
    assert.ok(!code.includes('pccd'), `${name}: default text`);
    const v = particleCcdContactsWGSL(code);
    assert.equal(count(v, 'fn pccdPad('), 1, name);
    assert.equal(count(v, 'pccdPad(a, b)'), 2, `${name}: copyContacts and narrowphase`);
    // CollisionStage3D.contactsCode's order: CCD, particleCcd, hull vertices, the particle margin
    const all = particleMarginWGSL(hullVertexContactsWGSL(v, code.includes('fn polyOf(')), 0.1, 2);
    assert.equal(count(all, 'fn pccdPad('), 1, name);
    assert.equal(count(all, 'fn particlePairMargin('), 1, name);
  }
  assert.throws(() => particleCcdContactsWGSL(makeParticleContactsWGSL(false, false, false)), /particleCcd: the contacts module holds/);
});

test('a rewrite whose anchor is missing throws instead of compiling the default text', () => {
  assert.throws(() => particleCcdBroadphaseWGSL('fn main() {}'), /particleCcd/);
  assert.throws(() => particleCcdContactsWGSL('fn main() {}'), /particleCcd/);
});

/** A floor, a box, two self-colliding cloths and three steps (CCD from the second when asked): what was compiled and the counter block. */
async function cloth(extra: Partial<WorldOptions>, ccd = false) {
  const f = fakeDevice(8);
  const world = await World.create({ device: f.device, maxBodies: 8, maxParticles: 64, ...extra });
  world.addBox({ size: [10, 1, 10], position: [0, -0.5, 0], fixed: true });
  world.addBox({ size: [0.2, 0.2, 0.2], position: [0, 2, 0] });
  world.step();
  for (const h of [1, 1.5]) world.addCloth(new THREE.PlaneGeometry(1, 1, 3, 3), { matrix: new THREE.Matrix4().makeTranslation(0, h, 0).multiply(new THREE.Matrix4().makeRotationX(-Math.PI / 2)), selfCollision: true });
  world.step();
  if (ccd) world.ccd = { minSpeed: 2 };
  world.step();
  world.destroy();
  const modules = f.log.filter((l) => l.startsWith('module ')).map((l) => l.slice(7));
  const counterBuffers = f.log.filter((l) => l.startsWith('buf counters ')).map((l) => Number(l.split(' ')[2]));
  return { modules, counterBuffers };
}

test('particle CCD copies both extra counters before yielding, with and without direct dispatch', async () => {
  for (const directPrimal of [false, true]) {
    const { device, log } = fakeDevice();
    const world = await World.create({ device, maxBodies: 4, maxParticles: 16, particleCcd: true, dispatch: { directPrimal } });
    try {
      log.length = 0;
      void world.solver.readCounters(); // The fake device leaves staging maps pending.
      const bytes = PCCD_COUNTER_WORDS * 4;
      const copies = log.filter(line => line.startsWith('copy '));
      assert.equal(copies[0], `copy counters @0  @0 ${bytes}`);
      assert.equal(copies.length, directPrimal ? 2 : 1);
      if (directPrimal) assert.ok(copies[1].includes(` @${bytes} `), 'dispatch arguments follow all counters');
    } finally { world.destroy(); }
  }
});

test('ordered particle CCD budgets colours for distinct moving neighbours across distance batches', async () => {
  for (const particleCcd of [false, true, 'particles'] as const) {
    for (const clashFallback of ['serial', 'parallel'] as const) {
      const { device } = fakeDevice();
      const world = await World.create({ device, maxBodies: 4, maxParticles: 9, particleCcd, clashFallback });
      try {
        const set = world.addParticles({
          positions: Array.from({ length: 9 }, (_, i) => [i, 0, 0]).flat(),
          masses: [1, 1, 1, 1, 1, 1, 1, 0, 1], radius: 0.1,
        })!;
        const first = world.addDistanceConstraints(set, [0, 1, 0, 2, 0, 3], { stiffness: 100 });
        // Three more neighbours, a duplicate, a pinned end and an exclusion.
        world.addDistanceConstraints(set, [4, 0, 5, 0, 6, 0, 1, 0, 0, 7], { stiffness: 200 });
        world.excludeWhileHeld(set, first, Uint32Array.of(0, 0, 8));
        const initial = world.solver.colorCap;
        world.step();
        assert.equal(world.solver.colorCap, initial, 'no self-collision yet');
        world.setSelfCollision(set, true);
        world.step();
        const ordered = particleCcd && clashFallback === 'serial';
        assert.equal(world.solver.colorCap, ordered ? 12 : initial, 'six moving neighbours + one colour + five spare');
        world.step();
        assert.equal(world.solver.colorCap, ordered ? 12 : initial);
      } finally { world.destroy(); }
    }
  }
});

test('only ordered particle CCD keeps its colour budget independent of counter readback timing', async () => {
  for (const particleCcd of [false, true, 'particles'] as const) {
    for (const clashFallback of ['serial', 'parallel'] as const) {
      const { device } = fakeDevice();
      const world = await World.create({ device, maxBodies: 4, maxParticles: 16, particleCcd, clashFallback });
      try {
        const solver = world.solver;
        const { colorCap, colorRounds } = solver;
        const ordered = particleCcd && clashFallback === 'serial';
        solver.adapt({ pairs: 0, manifolds: 0, contacts: 0, overflow: 0, colors: colorCap, clashes: 5 });
        assert.equal(solver.colorCap === colorCap, ordered);
        assert.equal(solver.colorRounds === colorRounds, ordered);
        for (let i = 0; i < 3; i++) {
          solver.adapt({ pairs: 0, manifolds: 0, contacts: 0, overflow: 0, colors: 1, clashes: 0 });
        }
        if (ordered) {
          assert.equal(solver.colorCap, colorCap);
          assert.equal(solver.colorRounds, colorRounds);
        } else {
          assert.ok(solver.colorCap < colorCap);
        }
      } finally { world.destroy(); }
    }
  }
});

test('without particleCcd nothing of it is compiled and the counter block is 16 words; with it, every broadphase and contacts module made carries it, and 18', async () => {
  const off = await cloth({});
  assert.ok(off.modules.every((code) => !code.includes('pccd')));
  assert.deepEqual(off.counterBuffers, [COUNTER_WORDS * 4]);
  for (const ccd of [false, true]) {
    const on = await cloth({ particleCcd: true }, ccd);
    assert.deepEqual(on.counterBuffers, [PCCD_COUNTER_WORDS * 4], `ccd ${ccd}`);
    const broad = on.modules.filter((code) => code.includes('fn findPairs('));
    const narrow = on.modules.filter((code) => code.includes('fn narrowphase('));
    // At creation; again for self-collision; again for CCD (broadphase and contacts)
    assert.equal(broad.length, ccd ? 3 : 2, `ccd ${ccd}: broadphases`);
    assert.ok(broad.every((code) => code.includes('fn pccdTubeWalk(')), `ccd ${ccd}`);
    assert.ok(broad.slice(1).every((code) => code.includes('fn selfColliding(')), `ccd ${ccd}: self-collision`);
    assert.equal(broad.filter((code) => code.includes('fn ccdReach(')).length, Number(ccd));
    assert.ok(narrow.length >= 1 && narrow.every((code) => code.includes('fn pccdPad(')), `ccd ${ccd}: contacts`);
  }
});

test('particleCcd refuses anything but a boolean, and needs maxParticles', async () => {
  const f = fakeDevice(8);
  await assert.rejects(World.create({ device: f.device, maxBodies: 4, maxParticles: 8, particleCcd: 1 as unknown as boolean }), TypeError);
  await assert.rejects(World.create({ device: f.device, maxBodies: 4, particleCcd: true }), /particleCcd needs maxParticles/);
  const world = await World.create({ device: f.device, maxBodies: 4, maxParticles: 8, particleCcd: false });
  assert.ok(f.log.filter((l) => l.startsWith('module ')).every((l) => !l.includes('pccd')));
  world.destroy();
});

// The particle-pair scope (`particleCcd: 'particles'`, 2026-12-04): one line more in pccdPad, in every variant; `true`
// ('all') is the text it was
const SCOPE_LINE = "  if (!(pi && pj)) { return 0.0; }\n";

test("scope 'particles': every broadphase and contacts variant is the 'all' text with one line more in pccdPad; 'all' is the default", () => {
  const strip = (code: string) => code.replace("  // Scope 'particles': two particles only (a rigid partner keeps D2-5's pad alone)\n" + SCOPE_LINE, '');
  for (const [name, code] of broadphases()) {
    const all = particleCcdBroadphaseWGSL(code);
    assert.equal(particleCcdBroadphaseWGSL(code, 'all'), all, name);
    assert.ok(!all.includes(SCOPE_LINE), name);
    const scoped = particleCcdBroadphaseWGSL(code, 'particles');
    assert.equal(count(scoped, SCOPE_LINE), 1, name);
    assert.equal(strip(scoped), all, name);
  }
  for (const [name, code] of contacts()) {
    const all = particleCcdContactsWGSL(code);
    assert.equal(particleCcdContactsWGSL(code, 'all'), all, name);
    const scoped = particleCcdContactsWGSL(code, 'particles');
    assert.equal(count(scoped, SCOPE_LINE), 1, name);
    assert.equal(strip(scoped), all, name);
  }
});

test("a World with particleCcd 'particles' compiles the scoped variants (self-collision and CCD too) and the 18-word counter block; true compiles none of the scope", async () => {
  for (const ccd of [false, true]) {
    const scoped = await cloth({ particleCcd: 'particles' }, ccd);
    assert.deepEqual(scoped.counterBuffers, [PCCD_COUNTER_WORDS * 4], `ccd ${ccd}`);
    const made = scoped.modules.filter((code) => code.includes('fn pccdPad('));
    assert.ok(made.length >= 3, `ccd ${ccd}: ${made.length} modules`);
    assert.ok(made.every((code) => count(code, SCOPE_LINE) === 1), `ccd ${ccd}`);
    const full = await cloth({ particleCcd: true }, ccd);
    assert.ok(full.modules.every((code) => !code.includes(SCOPE_LINE)), `ccd ${ccd}: true`);
  }
  const f = fakeDevice(8);
  await assert.rejects(World.create({ device: f.device, maxBodies: 4, maxParticles: 8, particleCcd: 'rigid' as unknown as boolean }), /particleCcd must be true, false or 'particles'/);
  await assert.rejects(World.create({ device: f.device, maxBodies: 4, particleCcd: 'particles' }), /particleCcd needs maxParticles/);
});
