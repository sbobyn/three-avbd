// Continuous collision, first slice (STE-3343 WC-12, src/avbd3d/gpu/wgsl-ccd.ts) on a recording fake device (no
// GPU, no shader compilation; the pattern of tests/speculative-variant.test.ts):
//   - every broadphase and contacts module the collision stage can make rewrites into its CCD variant, each anchor
//     found once, and the default text has none of it;
//   - a World without `ccd` (or with minSpeed 0) compiles no CCD module and writes 0 to Params.fineGrid.w; with it,
//     the variants compile from the first step, the threshold is written there, and they stay when it is turned off;
//   - what the option refuses;
//   - the CCD text alone is what it was before main's particleMarginFraction (STE-3723) was merged (a pinned hash),
//     and the two rewrites compose (CCD first, the margin over it; the other order throws), so a World with both
//     compiles CCD contacts carrying the margin and a World with either alone compiles nothing of the other.
// That a default World makes, writes, compiles and dispatches exactly what main did is held by the fingerprints of
// tests/speculative-variant.test.ts and the other module pins, which this change leaves as they were. GPU behaviour
// is in tests-gpu/ccd.gpu.test.ts.

import assert from 'node:assert/strict';
import { beforeContactFixes } from './helpers/contact-text.ts';
import { createHash } from 'node:crypto';
import { test } from 'node:test';
import { ccdBroadphaseWGSL, ccdContactsWGSL, ccdEmitStagedWGSL, ccdGeometryWGSL } from '../src/avbd3d/gpu/wgsl-ccd.ts';
import { makeEmitStagedWGSL, makeGeometryContactsWGSL } from '../src/avbd3d/gpu/wgsl-geometry.ts';
import { particleMarginWGSL } from '../src/avbd3d/gpu/wgsl-particle-margin.ts';
import { contactsHullWGSL, contactsWGSL, makeBoxWitnessContactsWGSL, makeBroadphaseWGSL, makeCapsuleContactsWGSL, makeParticleContactsWGSL, nativeSensorContactsHullWGSL, nativeSensorContactsWGSL } from '../src/avbd3d/gpu/wgsl-collision.ts';
import { hullVertexContactsWGSL } from '../src/avbd3d/gpu/wgsl-hull-vertices.ts';
import { selfCollisionBroadphaseWGSL } from '../src/avbd3d/gpu/wgsl-self-collision.ts';
import { OPEN_WGSL } from '../src/lib/contacts.ts';
import { CCD_SWEEP } from '../src/lib/world-validation.ts';
import { World, type WorldOptions } from '../src/lib/world.ts';
import { L_PARTS } from './helpers/compounds.ts';
import { fakeDevice } from './helpers/fake-gpu-log.ts';
import { gridMesh } from './helpers/meshes.ts';
import { beforeCapsuleHull } from './helpers/capsule-hull-text.ts';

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

test('CCD classifies impacts and open contacts with the same projected gap as the solver', () => {
  for (const [name, code] of contacts()) {
    const v = ccdContactsWGSL(code);
    assert.equal(count(v, 'let gap = contactProjection(basis, d);'), 2, name);
    assert.equal(count(v, 'gap.x <= 0.0'), 2, name);
    assert.equal(count(v, 'gap.x + params.contactMargin'), 2, name);
    assert.equal(count(v, 'dot(basis[0], d)'), 0, name);
  }
  for (const compounds of [false, true]) {
    const v = ccdEmitStagedWGSL(makeEmitStagedWGSL(compounds));
    assert.equal(count(v, 'gap = contactProjection(basis, d);'), compounds ? 2 : 1);
    assert.equal(count(v, 'speculative && gap.x > 0.0'), 1);
    assert.equal(count(v, 'speculative && gap.x <= 0.0'), 1);
    assert.equal(count(v, 'gap.x + params.contactMargin'), 1);
  }
});

/** Every geometryContacts module (capsules, heightfields, boxes, hulls, compounds, compounds against meshes, hull parts). */
function geometries(): [string, string, boolean[]][] {
  const out: [string, string, boolean[]][] = [];
  for (let k = 0; k < 128; k++) {
    const f = [0, 1, 2, 3, 4, 5, 6].map((i) => (k & (1 << i)) !== 0) as [boolean, boolean, boolean, boolean, boolean, boolean, boolean];
    if ((f[5] || f[6]) && !f[4]) continue;
    out.push([`geometry ${f.map(Number).join('')}`, makeGeometryContactsWGSL(...f), f]);
  }
  return out;
}

test('every geometryContacts module rewrites into its CCD variant (WC-13), a pad per routine it holds; the default text has none of it', () => {
  for (const [name, code, [capsules, , boxes, hulls, compounds, meshChildren]] of geometries()) {
    assert.ok(!/ccd/i.test(code), `${name}: default text`);
    const v = ccdGeometryWGSL(code);
    const mesh = compounds && meshChildren;
    // Per triangle: spheres (and sphere children), capsules (the capsule code comes with compounds' mesh children too;
    // and capsule children), polyTriangle once for boxes and hulls
    const sites = 1 + Number(mesh) + Number(capsules || mesh) + Number(mesh) + Number(boxes || hulls || mesh);
    assert.equal(count(v, 'fn ccdTriPad('), 1, name);
    assert.equal(count(v, 'ccdTriPad(') - 1, sites, name);
    assert.equal(count(v, 'var<private> ccdKeep'), Number(boxes || hulls || mesh), name);
    assert.equal(count(v, 'fn ccdPiecesMeet('), Number(compounds), name);
    // Every staged header carries the speculative bit when its routine sweeps
    const headers = v.split('\n').filter((line) => line.includes('staging[at] = vec4u('));
    assert.ok(headers.length > 0 && headers.every((line) => line.includes('ccdOn') || line.includes('ccd > 0.0')), name);
  }
  for (const c of [false, true]) {
    const code = makeEmitStagedWGSL(c);
    assert.ok(!/ccd/i.test(code), `emitStaged ${c}: default text`);
    assert.equal(count(ccdEmitStagedWGSL(code), 'stick != 0u && !speculative'), 1);
    // CollisionStage3D.emitCode's order: CCD, then the particle margin
    assert.equal(count(particleMarginWGSL(ccdEmitStagedWGSL(code), 0.1, 1), 'stick != 0u && !speculative'), 1);
  }
});

test('a rewrite whose anchor is missing throws instead of compiling the default text', () => {
  assert.throws(() => ccdBroadphaseWGSL('fn main() {}'), /ccd/i);
  assert.throws(() => ccdContactsWGSL('fn main() {}'), /ccd/i);
  assert.throws(() => ccdGeometryWGSL('fn main() {}'), /ccd/i);
  assert.throws(() => ccdEmitStagedWGSL('fn main() {}'), /ccd/i);
});

/**
 * SHA-256 of every CCD variant above, joined by newlines in this file's order (broadphases, contacts, the hull vertex
 * fallback), taken at 868fa77, before main's particleMarginFraction (STE-3723) was merged in: the CCD text alone is
 * what it was. Retaken on 2026-12-04 (WC-13 slice 2) for one change, checked by diffing the two texts: ccdMover, shared
 * by these modules, counts dynamic compounds as sweeping (`|| shape < -15.5`, and its doc comment says so), which only
 * the broadphase can meet (a compound's pairs never reach the contacts module). Retaken on 2026-12-04 (STE-3734) for
 * one change, checked by diffing the two texts: pads against a fixed body that moves are its relative sweep
 * (ccdSurface, ccdSweepTo, ccdTurnTo and ccdMoverTo in place of ccdSweep, ccdTurn and ccdMover at each pair; each the
 * same number when the fixed body is still), and a fast fixed body in the grid marks its reach in C_STAGED bits 27-30
 * (gridCount's ccdMarkFixed, beginFrame's clear, ccdReach's and findFixedLarge's wider walk). Retaken on 2026-12-04
 * (STE-3732, the rebound) from 502ffe89eca9f69add47b0b8dcaa2ac150d5b11f42e43819dcc37ea113dfe720 (59 texts), checked by
 * diffing each text against origin/main's (58b0634): the 10 broadphases are unchanged, and each of the 49 contacts
 * modules differs at four sites only, all CCD_IMPACT_BIT (key bit 30): copyContacts warm-starts a marked contact's λ at
 * 0 and marks this step's (a padded pair's closed, non-sphere contact); the narrowphase's key match ignores the bit, its
 * warm start takes λ 0 from a marked contact, and its new contact is marked as copyContacts'. Retaken on 2026-12-04
 * (STE-3746, step 1: the mover test counts the mover's own turn) from
 * ef954524517a115b10a95cb38c4492fe27676fbf98e52f20b5f4869483f16232 (59 texts), checked by swapping the change back in
 * every text: each of the 59 holds ccdMoverTo's new spin line and doc comment once, and with both put back the hash is
 * the old one exactly. The spin is (|ω_i| + |ω_j|)·r_i, the mover's own turn as well as the fixed body's (a thin part
 * turned into a surface at less than the speed did not sweep).
 */
const CCD_TEXT = ['dbf51aba44a44008396377e242e3aee6f747ad4dde1f4728b5aa79b49332cebd', 59];

test('CCD variants preserve the pinned modules outside the sphere impact change', () => {
  const texts = [...broadphases().map(([, code]) => ccdBroadphaseWGSL(code)), ...contacts().map(([, code]) => ccdContactsWGSL(code)), hullVertexContactsWGSL(ccdContactsWGSL(contactsHullWGSL), true)];
  // Restore the three native sphere marker sites, capsule code (STE-4440) and edge calculation (STE-4444), then
  // compare all 59 modules with the original pin. The broadphase has none of these edits.
  const paired = texts.filter((code) => beforeCapsuleHull(code) !== code);
  assert.ok(paired.length > 0 && paired.every((code) => code.includes('fn capsulePair(') && code.includes('fn polyOf(')), 'only modules with both');
  assert.equal(texts.some((code) => beforeCapsuleHull(code).includes('fn capsuleHull(')), false);
  const prior = texts.map(code => beforeCapsuleHull(beforeContactFixes(code))
    .replace(' & ~select(0u, SDF_ROLLING_BIT, found.feature[i] == SPHERE_FEATURE)', '')
    .replace('0x40000000u | select(0u, SDF_ROLLING_BIT, found.feature[i] == SPHERE_FEATURE), ccd > 0.0 && dot(basis[0], d) <= 0.0)',
      '0x40000000u, ccd > 0.0 && dot(basis[0], d) <= 0.0 && found.feature[i] != SPHERE_FEATURE)')
    .replace(`    let sphereKey = (k.key & ~(STICK_BIT | SDF_ROLLING_BIT | 0x40000000u)) == SPHERE_FEATURE;
    let rolling = select(0u, SDF_ROLLING_BIT, sphereKey);
    k.key = (k.key & ~(0x40000000u | rolling)) | select(0u, 0x40000000u | rolling, max(ccdPad(a, b), ccdPad(b, a)) > 0.0 && dot(basis[0], d) <= 0.0);`,
      '    k.key = (k.key & ~0x40000000u) | select(0u, 0x40000000u, max(ccdPad(a, b), ccdPad(b, a)) > 0.0 && dot(basis[0], d) <= 0.0 && (k.key & ~STICK_BIT) != SPHERE_FEATURE);'));
  assert.equal(texts.filter((code, i) => beforeCapsuleHull(code) !== prior[i]).length, 49);
  assert.deepEqual([createHash('sha256').update(prior.join('\n')).digest('hex'), texts.length], CCD_TEXT);
});

test('ccd and particleMarginFraction compose: CCD rewrites first, the margin rewrite over it holds both', () => {
  for (const [name, code] of contacts()) {
    // (particleMarginFraction needs a particle solver: its contacts are the particle and particle-capsule modules)
    if (!name.startsWith('particle') && !name.includes(' ptrue')) continue;
    // CollisionStage3D.contactsCode's order
    const both = particleMarginWGSL(hullVertexContactsWGSL(ccdContactsWGSL(code), code.includes('fn polyOf(')), 0.1, 2);
    assert.equal(count(both, 'fn ccdPad('), 1, name);
    assert.equal(count(both, 'fn particlePairMargin('), 1, name);
    assert.equal(count(both, '+ params.contactMargin'), 0, name);
    // The other order cannot work: CCD's anchors hold the margin expression the margin rewrite replaces
    assert.throws(() => ccdContactsWGSL(particleMarginWGSL(code, 0.1, 2)), /CCD: the contacts module holds/, name);
  }
});

/** The modules a particle World compiles with these options: a fast box, particles, a hull, a mesh and a compound. */
async function particleModules(extra: Partial<WorldOptions>): Promise<string[]> {
  const f = fakeDevice(8);
  const world = await World.create({ device: f.device, maxBodies: 32, maxParticles: 8, ...extra });
  world.addBox({ size: [10, 1, 10], position: [0, -0.5, 0], fixed: true });
  world.addBox({ size: [0.5, 0.5, 0.5], position: [0, 1, 0], velocity: [0, -30, 0] });
  world.addParticles({ positions: [0, 2, 0, 0.1, 2, 0], radius: 0.02 });
  world.step();
  world.addHull({ points: [0, 0, 0, 0.4, 0, 0, 0, 0.4, 0, 0, 0, 0.4], position: [2, 1, 0] });
  world.step();
  world.addStaticMesh(gridMesh(2, 2, 1), { position: [4, 0, 0] });
  world.addCompound({ parts: L_PARTS, position: [-2, 1, 0] });
  world.step();
  world.destroy();
  return f.log.filter((l) => l.startsWith('module ')).map((l) => l.slice(7));
}

test('a World with both options compiles CCD contacts with the particle margin; each alone compiles none of the other', async () => {
  const warn = console.warn;
  console.warn = () => {};
  try {
    const both = await particleModules({ ccd: { minSpeed: 2 }, particleMarginFraction: 0.1 });
    const ccd = both.filter((code) => code.includes('fn ccdPad('));
    assert.equal(ccd.length, 3, 'broadphase and contacts, then contacts again for the hull');
    assert.ok(ccd.filter((code) => code.includes('fn ccdSweepHits(')).every((code) => code.includes('fn particlePairMargin(')));
    for (const code of await particleModules({ particleMarginFraction: 0.1 })) assert.ok(!code.includes('ccd'), 'margin alone');
    for (const code of await particleModules({ ccd: { minSpeed: 2 } })) assert.ok(!code.includes('particlePairMargin'), 'ccd alone');
  } finally {
    console.warn = warn;
  }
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

test('ccd refuses anything but true, null or a finite speed of at least 0', async () => {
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

test('ccd: true is the recommended speed, a sweep of CCD_SWEEP (8 cm) a step, and follows dt until set otherwise', async () => {
  const f = fakeDevice(8);
  const world = await World.create({ device: f.device, maxBodies: 4, ccd: true });
  assert.equal(CCD_SWEEP, 0.08);
  assert.deepEqual(world.ccd, { minSpeed: CCD_SWEEP * 60 });
  world.dt = 1 / 120;
  assert.deepEqual(world.ccd, { minSpeed: CCD_SWEEP * 120 });
  world.ccd = { minSpeed: 3 };
  world.dt = 1 / 60;
  assert.deepEqual(world.ccd, { minSpeed: 3 }, 'a set speed does not follow dt');
  world.ccd = true;
  assert.deepEqual(world.ccd, { minSpeed: CCD_SWEEP * 60 });
  world.ccd = null;
  world.dt = 1 / 30;
  assert.equal(world.ccd, null, 'off stays off');
  world.destroy();
  const late = await World.create({ device: f.device, maxBodies: 4, dt: 1 / 240, ccd: true });
  assert.deepEqual(late.ccd, { minSpeed: CCD_SWEEP * 240 }, 'from the created dt');
  late.destroy();
});

test('contact events with CCD (WC-13 slice 3): the touching pass counts closed contacts only, in a module of its own', () => {
  assert.equal(OPEN_WGSL.split('c0x <= params.open').length - 1, 1);
  assert.equal(OPEN_WGSL.split('dt: f32, open: f32 }').length - 1, 1);
  assert.equal(OPEN_WGSL.split('pad: u32').length - 1, 0, 'the last word is open');
});
