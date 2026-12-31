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
import { createHash } from 'node:crypto';
import { test } from 'node:test';
import { makeGeometryContactsWGSL } from '../src/avbd3d/gpu/wgsl-geometry.ts';
import { ccdGeometryWGSL } from '../src/avbd3d/gpu/wgsl-ccd.ts';
import { compoundHullVertexContactsWGSL } from '../src/avbd3d/gpu/wgsl-hull-vertices.ts';
import { solidHeightfieldsWGSL } from '../src/avbd3d/gpu/wgsl-solid-heightfields.ts';
import { SOLID_HEIGHTFIELDS } from '../src/avbd3d/gpu/layout.ts';
import { World } from '../src/lib/world.ts';
import { fakeDevice } from './helpers/fake-device.ts';
import { beforeExactClips } from './helpers/compound-clip-text.ts';

const sha = (text: string): string => createHash('sha256').update(text).digest('hex');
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
  const PINS: [Parameters<typeof makeGeometryContactsWGSL>, string, string][] = [
    [[false, true], '5d9bebc36dca9cc688c2199290764914e440f7f592f5317e8b8546de15512922', '5d9bebc36dca9cc688c2199290764914e440f7f592f5317e8b8546de15512922'],
    [[true, true], 'c3e10f09dc6781ae3870190c1fc70263662f64a533334d5d5e227fca74db8640', '8f7047269631b65566af82a5647cf93c3e469d8ea240bde88e980521f5d165dc'],
    [[false, true, true, false], 'c7300bb1caf9ab6160daae402b0e2c2321e8e157dff53fe597eb3d4cddefb9e5', '980ee3f353dad498f51d53d543d52043ddb215970a666534341b9a3b813415d0'],
    [[true, true, true, true], '67152415985f43ac45ff7b38115bd96185259da1e281703b88b60c96cfc9c6dd', '18ae65d2a93213292a9fdbe7b3aa74647c4a308547fa09662f722626c2fcf447'],
    [[false, true, false, false, true, true, false], '5b518288cc3c8aff7a958200b39bc9a82521500c028d204b9e6e8b519edaa4db', '73054f913723b1c85657a282e14729c9fe1dab5e8cb9a3afbbb460bd18f56d1c'],
    [[true, true, true, true, true, true, true], 'c9f6f25917db90ceb5dc39e3f9da6724d10d5f91c6feadee27b70bf8008af3d1', '682fdaf3e237ce219f13a17739dbc90b37a3d74e5d949a6de45497bb60588f1c'],
  ];
  for (const [choices, before, solid] of PINS) {
    const code = beforeExactClips(makeGeometryContactsWGSL(...choices));
    assert.equal(sha(solidHeightfieldsWGSL(code, false)), before, `${choices.join(', ')}: the opt-out`);
    assert.equal(sha(solidHeightfieldsWGSL(code, true)), solid, `${choices.join(', ')}: the default`);
  }
});

test('World.create refuses a solidHeightfields that is not a boolean', async () => {
  await assert.rejects(World.create({ device: fakeDevice(), maxBodies: 4, solidHeightfields: 1 as unknown as boolean }), /solidHeightfields must be true or false/);
});
