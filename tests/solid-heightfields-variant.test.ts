// Solid heightfields (STE-3730, ../src/avbd3d/gpu/wgsl-solid-heightfields.ts), as text (no GPU):
//   - on by default since 2026-12-04 (lead-authorised, STE-3730; layout.ts SOLID_HEIGHTFIELDS); the World tests of
//     tests/heightfield.test.ts and tests/compound-variant.test.ts check that a World compiles the variant by default
//     and the module of before, byte for byte, with `solidHeightfields: false`;
//   - over every geometry module variant (with and without CCD's and hull vertex contacts' rewrites): a module without
//     heightfields is never rewritten, and one with them changes only its box, hull and capsule thickness lines, one
//     per such routine; the rewrites commute;
//   - the default's text pinned beside the pins of before (tests/heightfield.test.ts MAIN);
//   - what the option refuses.
// GPU behaviour is in tests-gpu/solid-heightfields.gpu.test.ts.

import assert from 'node:assert/strict';
import { beforeLocalEdges } from './helpers/hull-edge-text.ts';
import { createHash } from 'node:crypto';
import { test } from 'node:test';
import { makeGeometryContactsWGSL } from '../src/avbd3d/gpu/wgsl-geometry.ts';
import { ccdGeometryWGSL } from '../src/avbd3d/gpu/wgsl-ccd.ts';
import { compoundHullVertexContactsWGSL } from '../src/avbd3d/gpu/wgsl-hull-vertices.ts';
import { solidHeightfieldsWGSL } from '../src/avbd3d/gpu/wgsl-solid-heightfields.ts';
import { SOLID_HEIGHTFIELDS } from '../src/avbd3d/gpu/layout.ts';
import { World } from '../src/lib/world.ts';
import { fakeDevice } from './helpers/fake-device.ts';

const sha = (text: string): string => createHash('sha256').update(beforeLocalEdges(text)).digest('hex');
const OLD_POLY = 'let thickness = min(min(min(P.h.x, P.h.y), P.h.z), GEOMETRY_THICKNESS);';
const NEW_POLY = 'let thickness = select(min(min(min(P.h.x, P.h.y), P.h.z), GEOMETRY_THICKNESS), length(P.h), geometry[h].x == HEIGHTFIELD_KIND);';
const OLD_CAPSULE = 'let thickness = min(r, GEOMETRY_THICKNESS);';
const NEW_CAPSULE = 'let thickness = select(min(r, GEOMETRY_THICKNESS), halfLength + r, geometry[h].x == HEIGHTFIELD_KIND);';
const count = (code: string, s: string) => code.split(s).length - 1;

test('solid heightfields are on by default', () => {
  assert.equal(SOLID_HEIGHTFIELDS, true);
});

test('solid heightfields rewrite only the box, hull and capsule thickness of geometry modules with heightfields, under CCD and hull vertex contacts alike', () => {
  for (let k = 0; k < 128; k++) {
    const choices = [1, 2, 4, 8, 16, 32, 64].map((b) => (k & b) !== 0) as Parameters<typeof makeGeometryContactsWGSL>;
    const [, heightfields, , , compounds, , compoundHulls] = choices;
    const base = makeGeometryContactsWGSL(...choices);
    const vertices = (code: string) => compoundHullVertexContactsWGSL(code, !!compounds && !!compoundHulls);
    for (const code of [base, ccdGeometryWGSL(base), vertices(base), vertices(ccdGeometryWGSL(base))]) {
      assert.equal(solidHeightfieldsWGSL(code, false), code, `variant ${k}: off, unchanged`);
      if (!heightfields) {
        assert.throws(() => solidHeightfieldsWGSL(code, true), /walks no heightfield records/, `variant ${k}`);
        continue;
      }
      const solid = solidHeightfieldsWGSL(code, true);
      const routines = (code.match(/^fn (childPolyContacts|polyContacts|childCapsuleContacts|capsuleContacts)\(/gm) ?? []).length;
      assert.equal(count(solid, NEW_POLY) + count(solid, NEW_CAPSULE), routines, `variant ${k}: one line a routine`);
      assert.equal(count(solid, OLD_POLY), 0, `variant ${k}: no box or hull keeps the old thickness`);
      // Spheres (bodies and compound children) keep theirs: every old capsule-form line left is a sphere's
      assert.equal(count(solid, OLD_CAPSULE), count(code, OLD_CAPSULE) - count(solid, NEW_CAPSULE), `variant ${k}: spheres unchanged`);
      // Only those lines changed
      assert.equal(solid.split(NEW_POLY).join(OLD_POLY).split(NEW_CAPSULE).join(OLD_CAPSULE), code, `variant ${k}: nothing else`);
    }
    if (!heightfields) continue;
    // The order of geometryCode (CCD, hull vertex contacts, solid heightfields) commutes
    assert.equal(solidHeightfieldsWGSL(ccdGeometryWGSL(base), true), ccdGeometryWGSL(solidHeightfieldsWGSL(base, true)), `variant ${k}: CCD commutes`);
    if (compounds && compoundHulls) assert.equal(solidHeightfieldsWGSL(vertices(base), true), vertices(solidHeightfieldsWGSL(base, true)), `variant ${k}: vertex contacts commute`);
  }
});

test('the solid heightfields modules, pinned beside those of before', () => {
  // SHA-256 of makeGeometryContactsWGSL(...) (the text a World with `solidHeightfields: false` compiles, as before) and of
  // solidHeightfieldsWGSL(it, true) (the default's), recorded 2026-12-04 (lead-authorised, STE-3730) when the variant
  // became the default. The module with spheres only has no routine to rewrite (tests/heightfield.test.ts MAIN pins it)
  // The box and hull ones retaken 2026-12-30: a mesh face the centre is beside does not push (STE-4416); were, in
  // order: 8942988f, 47e844d0, 96829e97, 6fc3a063, 9c44a7fb, 92face59, bbd3ba24, 89ec655f
  // STE-4444, 2026-12-30. Box and hull anchors, including compound clips.
  // Previous at 7923f257 in test order: c7300bb1, 980ee3f3, 67152415, 18ae65d2, 5b518288, 73054f91, c9f6f259, 682fdaf3.
  const PINS: [Parameters<typeof makeGeometryContactsWGSL>, string, string][] = [
    [[false, true], '5d9bebc36dca9cc688c2199290764914e440f7f592f5317e8b8546de15512922', '5d9bebc36dca9cc688c2199290764914e440f7f592f5317e8b8546de15512922'],
    [[true, true], 'c3e10f09dc6781ae3870190c1fc70263662f64a533334d5d5e227fca74db8640', '8f7047269631b65566af82a5647cf93c3e469d8ea240bde88e980521f5d165dc'],
    [[false, true, true, false], '80f063e2241ff295609ebd79c97b372ea7437f1ea35189a8dc7d1a4c7a9527aa', 'de642c20ba58078dbdef1534373f297e60532caeddeb3b8bfce92a92a71dad44'],
    [[true, true, true, true], 'cff47af9d4fdc142e6a2aa3ebf0ad36970dd028e1348e890c078ea1b7209256a', 'ec55607ab2503af35dd49afde6411d13bec3ed49bcc16cd759a601b322b123dd'],
    [[false, true, false, false, true, true, false], '4c4b94e92b2cb9f9164a928cbc31d93522a8ebafd1b8d5c202b0a86eb21c8095', '98300738701a1e72851942968fc72fd87b56db46f96fe76683a479e510072ad6'],
    [[true, true, true, true, true, true, true], '96957c82c543e71abad00b3b7bb20f462e2f320f35dbf662242d1843c9d4abdd', 'ac3320f23797a362d5f9eede896423e2c7a67fbb229a21e9c8413b7538053541'],
  ];
  for (const [choices, before, solid] of PINS) {
    const code = makeGeometryContactsWGSL(...choices);
    assert.equal(sha(solidHeightfieldsWGSL(code, false)), before, `${choices.join(', ')}: the opt-out`);
    assert.equal(sha(solidHeightfieldsWGSL(code, true)), solid, `${choices.join(', ')}: the default`);
  }
});

test('World.create refuses a solidHeightfields that is not a boolean', async () => {
  await assert.rejects(World.create({ device: fakeDevice(), maxBodies: 4, solidHeightfields: 1 as unknown as boolean }), /solidHeightfields must be true or false/);
});
