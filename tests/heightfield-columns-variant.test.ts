// Heightfield columns (STE-3747, ../src/avbd3d/gpu/wgsl-heightfield-columns.ts; opt-in `solidHeightfields: 'columns'`),
// as text (no GPU):
//   - over every geometry module variant with heightfields (with and without CCD's and hull vertex contacts'
//     rewrites, after solid heightfields as geometryCode applies it): each box, hull, capsule and sphere routine is
//     rewritten once (the walk raised, the column after the triangle test; a sphere's, 2026-12-04 PR 2, not for
//     particles), CCD's filter and triangle tests are kept as they are, and `false` changes nothing;
//   - a World with `solidHeightfields: 'columns'` compiles that text; `true` and `false` compile what they did (their
//     pins: tests/solid-heightfields-variant.test.ts, tests/heightfield.test.ts MAIN);
//   - the columns modules pinned (recorded 2026-12-04, when the opt-in was added);
//   - what the option refuses.
// GPU behaviour: tests-gpu/heightfield-columns.gpu.test.ts.

import assert from 'node:assert/strict';
import { beforeLocalEdges } from './helpers/hull-edge-text.ts';
import { createHash } from 'node:crypto';
import { test } from 'node:test';
import { makeGeometryContactsWGSL } from '../src/avbd3d/gpu/wgsl-geometry.ts';
import { ccdGeometryWGSL } from '../src/avbd3d/gpu/wgsl-ccd.ts';
import { compoundHullVertexContactsWGSL } from '../src/avbd3d/gpu/wgsl-hull-vertices.ts';
import { solidHeightfieldsWGSL } from '../src/avbd3d/gpu/wgsl-solid-heightfields.ts';
import { heightfieldColumnsWGSL } from '../src/avbd3d/gpu/wgsl-heightfield-columns.ts';
import { World } from '../src/lib/world.ts';
import { fakeDevice } from './helpers/fake-device.ts';

const sha = (text: string): string => createHash('sha256').update(beforeLocalEdges(text)).digest('hex');
const count = (code: string, s: string) => code.split(s).length - 1;
const RAISE = 'if (walk.hf.on) { walk = meshBoxWalk(h, walk.lo, vec3f(walk.hi.x, max(walk.hi.y, walk.hf.g.hi.y), walk.hi.z)); }';
const routines = (code: string, re: RegExp) => (code.match(re) ?? []).length;

test('heightfield columns rewrite each box, hull and capsule routine of geometry modules with heightfields once, under CCD and hull vertex contacts alike', () => {
  for (let k = 0; k < 128; k++) {
    const choices = [1, 2, 4, 8, 16, 32, 64].map((b) => (k & b) !== 0) as Parameters<typeof makeGeometryContactsWGSL>;
    const [, heightfields, , , compounds, , compoundHulls] = choices;
    const base = makeGeometryContactsWGSL(...choices);
    const vertices = (code: string) => compoundHullVertexContactsWGSL(code, !!compounds && !!compoundHulls);
    for (const [ccd, code0] of [[false, base], [true, ccdGeometryWGSL(base)], [false, vertices(base)], [true, vertices(ccdGeometryWGSL(base))]] as const) {
      assert.equal(heightfieldColumnsWGSL(code0, false), code0, `variant ${k}: off, unchanged`);
      if (!heightfields) {
        assert.throws(() => heightfieldColumnsWGSL(code0, true), /walks no heightfield records/, `variant ${k}`);
        continue;
      }
      const code = solidHeightfieldsWGSL(code0, true);
      const out = heightfieldColumnsWGSL(code, true);
      const polys = routines(code, /^fn (child)?polyContacts\(/gim);
      const capsules = routines(code, /^fn (child)?capsuleContacts\(/gim);
      const spheres = count(code, ' hit = sphereTriangle(');
      if (polys + capsules + spheres === 0) {
        assert.equal(out, code, `variant ${k}: no routine, unchanged`);
        continue;
      }
      assert.equal(count(out, RAISE), polys + capsules + spheres, `variant ${k}: one raised walk a routine`);
      assert.equal(count(out, '    let mark = S.points;\n'), polys, `variant ${k}: one mark a box or hull routine`);
      assert.equal(count(out, 'polyColumn(P, a, b, c, qrotate(qs, vec3f(0.0, 1.0, 0.0)), t, &S);'), polys, `variant ${k}: one box or hull column`);
      assert.equal(count(out, 'column = capsuleColumn(p0, d, r, ta, tb, tc);'), capsules, `variant ${k}: one capsule column`);
      assert.equal(count(out, '    if (hit.count == 0u) { hit = column; }\n'), capsules, `variant ${k}: the capsule test falls back to it`);
      assert.equal(count(out, '{ hit = sphereColumn('), spheres, `variant ${k}: one sphere column a sphere routine`);
      assert.equal(count(out, 'if (!hit.hit && walk.hf.on && !particle) { hit = sphereColumn('), spheres > 0 ? 1 : 0, `variant ${k}: not for particles`);
      // CCD's lines kept as they are (its filter and capsule test inside the new lines)
      for (const line of code.split('\n').filter((l) => /ccd/i.test(l))) assert.ok(out.includes(line.replace(/^ {4}if \(!obbTouches\((.*)\)\) \{ continue; \}$/, '    if (!obbTouches($1)').replace(/^ {4}let hit = (capsule|sphere)Triangle/, '    var hit = $1Triangle')), `variant ${k}${ccd ? ', CCD' : ''}: ${line}`);
      // The rewrite only adds: every line of before is still there, in order
      const lines = out.split('\n');
      let at = 0;
      for (const line of code.split('\n')) {
        const want = line.replace(/^ {4}if \(!obbTouches\((.*)\)\) \{ continue; \}$/, '    if (!obbTouches($1)').replace(/^ {4}let hit = (capsule|sphere)Triangle/, '    var hit = $1Triangle');
        while (at < lines.length && !lines[at].startsWith(want)) at++;
        assert.ok(at < lines.length, `variant ${k}${ccd ? ', CCD' : ''}: lost "${line}"`);
        at++;
      }
    }
  }
});

test('a World with solidHeightfields \'columns\' compiles the columns modules; true and false what they did', async () => {
  const warn = console.warn;
  console.warn = () => {};
  try {
    for (const solid of [false, true, 'columns'] as const) {
      const device = fakeDevice() as GPUDevice & { createShaderModule: (d: GPUShaderModuleDescriptor) => GPUShaderModule };
      const modules: string[] = [];
      const make = device.createShaderModule;
      device.createShaderModule = (d) => {
        modules.push(d.code);
        return make(d);
      };
      const world = await World.create({ device, maxBodies: 16, solidHeightfields: solid });
      assert.equal(world.solver.solidHeightfields, solid);
      world.addBox({ size: [0.5, 0.5, 0.5], position: [0, 2, 0] });
      world.addCapsule({ radius: 0.1, halfLength: 0.3, position: [1, 2, 0] });
      world.addHeightfield({ heights: new Float32Array(81), rows: 9, columns: 9, size: [8, 8] });
      world.step();
      const geometry = modules.filter((code) => code.includes('fn geometryContacts('));
      const plain = makeGeometryContactsWGSL(true, true, true, false);
      const expected = heightfieldColumnsWGSL(solidHeightfieldsWGSL(plain, solid !== false), solid === 'columns');
      assert.equal(geometry.at(-1), expected, `solidHeightfields ${solid}`);
      if (solid !== 'columns') assert.ok(!expected.includes('capsuleColumn'), `solidHeightfields ${solid}: no columns`);
      world.destroy();
    }
  } finally {
    console.warn = warn;
  }
});

test('the heightfield columns modules, pinned', () => {
  // SHA-256 of heightfieldColumnsWGSL(solidHeightfieldsWGSL(makeGeometryContactsWGSL(...), true), true), recorded
  // 2026-12-04 (STE-3747) when the opt-in was added
  const PINS: [Parameters<typeof makeGeometryContactsWGSL>, boolean, string][] = [
      // Retaken 2026-12-04 (STE-3747 PR 2: the sphere column, and a column point only behind the plane), every one; were,
      // in order:
      //   '248386500289fd6655d38d4636fe153c534b1cc9dbc09370837c27b610c065e9', '5c787dd61321712aa1900147aee86865cb5b686504f8523834b092679cd9ecef'
      //   '339d1ddf105e9d20b79adf500a3d161410e38a96a3bc715bbb58f9f518876cfd', '369ba709d32466f255619f0fc55d5f36d6629f63c641fec1619ba13b5ee071e4'
      //   '11d0bcb5dd5f992ec98bb3f8082d61080f7e2afd1a3263eae8e95348247ed6f9', 'b6366dee6b30994b9a4b3afb44f981eabea0dace4713d44b447c547979590a46'
      //   '8ff3c4a3c1960857ccf082f1ef2e28245c4352535d22e26ea358995ca4cbfc00'
      // (the two CCD ones retaken before, the same day, when main's CCD text changed, STE-3746 step 1, from
      // '5169b131bb83853cf8fd8a0c687b88c7a35cd76b628f1fae9ab444c50a2c06ad' and 'ce61f9587abfd152d053189adb601e7f59d4287a8a5740188ef2d7528f58e964')
      // The box and hull ones retaken 2026-12-30: a mesh face the centre is beside does not push (STE-4416); were, in
      // order: cebd5760, a04d95c1, ff45b32a, 66d70a6d, b727bf1c, 48ae8ec6
      // STE-4444, 2026-12-30. Box and hull anchors, including compound clips.
      // Previous at 7923f257 in test order: 93e009ff, ab800d10, cd0b637c, 6ebdd792, f8fde428, 8f52b13d.
      [[true, true], false, 'a51ad8f8ac8bc2c67a5dd74df9fb6a2fbca1bffb3a63971c287566cc22233408'],
      [[false, true, true, false], false, 'd1ce98ccbb631aeeeaf8d53e5e8ff9d3218991ea31522d9381c258f85ae49b1f'],
      [[false, true, true, false], true, '55b2efbb92ec6110cfe7b6c9e7f3b6711f5883bce944440a14fe5a468fabbd9e'],
      [[true, true, true, true], false, '21716cad373718234d8bc6e635abe6b1bd92cde85bbdfa226e14cddbd9d4c5a2'],
      [[false, true, false, false, true, true, false], false, '805f2529d03895b5177d1e47fa304eff03653279cb51167cf9c29b103ee8ea1f'],
      [[true, true, true, true, true, true, true], false, 'd4c5084b7d7305e61735c1dece1016d400f377a6a399b5e46aa18f16f03dc59b'],
      [[true, true, true, true, true, true, true], true, '3e203dc7c4ad93f357f3b60f8d889b04d5c57ec1a523381efa0384f23eae1396'],
  ];
  for (const [choices, ccd, pin] of PINS) {
    const base = makeGeometryContactsWGSL(...choices);
    assert.equal(sha(heightfieldColumnsWGSL(solidHeightfieldsWGSL(ccd ? ccdGeometryWGSL(base) : base, true), true)), pin, `${choices.join(', ')}${ccd ? ', CCD' : ''}`);
  }
});

test('solidHeightfields takes true, false or \'columns\' only', async () => {
  await assert.rejects(World.create({ device: fakeDevice(), maxBodies: 4, solidHeightfields: 'column' as unknown as boolean }), /solidHeightfields must be true or false \(or 'columns'\)/);
});
