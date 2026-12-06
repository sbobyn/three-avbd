// The CCD turn check for compounds (STE-3746, src/avbd3d/gpu/wgsl-ccd.ts makeCcdTurnWGSL `compounds`,
// GpuSolverOptions and WorldOptions `ccdTurnCompounds`) on a recording fake device (no GPU, no shader compilation).
// Bounds fixed with the lead before the first run (2026-12-05), bound 4 of the PR's eight (the others are GPU,
// tests-gpu/ccd-turn-compounds.gpu.test.ts and the scripts):
//   - with the path off the turn check's text is what it was (a pinned hash of both hull settings, taken at main
//     c74f42a before the change), and makeCcdTurnWGSL(hulls, false) is makeCcdTurnWGSL(hulls);
//   - with it on, undoing its insertions gives the default text back exactly;
//   - a World without the option compiles the default turn module with ccd on, and with it the compound one; with
//     ccd off it compiles no turn module either way (no effect while ccd is off); a non-boolean is refused.
// The other CCD modules are held by tests/ccd-variant.test.ts' pin, which this change leaves as it was.

import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { test } from 'node:test';
import { makeCcdTurnWGSL } from '../src/avbd3d/gpu/wgsl-ccd.ts';
import { World, type WorldOptions } from '../src/lib/world.ts';
import { L_PARTS } from './helpers/compounds.ts';
import { fakeDevice } from './helpers/fake-gpu-log.ts';

// ccd: false: this pins the pre-2026-12-06 default (the lead's ruling of 2026-12-06 on STE-3760; `ccd` is on by default since)
const NO_CCD = { ccd: false } as const;

/** SHA-256 of makeCcdTurnWGSL(false) and makeCcdTurnWGSL(true), joined by a newline, at main c74f42a (2026-12-05). */
const TURN_TEXT = ['87038c4224c8e8bd11567782a1fddeb9b584399f12e2a689d4774a43dbe05011', 2];

test('with the path off the turn check is the text it was', () => {
  const texts = [makeCcdTurnWGSL(false), makeCcdTurnWGSL(true)];
  assert.deepEqual([createHash('sha256').update(texts.join('\n')).digest('hex'), texts.length], TURN_TEXT);
  for (const hulls of [false, true]) {
    assert.equal(makeCcdTurnWGSL(hulls, false), makeCcdTurnWGSL(hulls));
    assert.ok(!makeCcdTurnWGSL(hulls).includes('ompound'), `hulls ${hulls}: no compound text`);
  }
});

/** The compound path's insertions, each found once, taken back out. */
function undo(code: string, hulls: boolean): string {
  const once = (s: string, from: string, to = '') => {
    assert.equal(s.split(from).length, 2, `once: ${from.slice(0, 60)}`);
    return s.replace(from, to);
  };
  let s = once(code, '\nconst SHAPE_CAPSULE = -2.0;\nconst SHAPE_GEOMETRY = -16.0;\nconst COMPOUND_KIND = 3u;\nconst CCD_NO_COMPOUND = 0xffffffffu;');
  if (!hulls) s = once(s, '@group(0) @binding(6) var<storage, read> hulls: array<vec4u>;\n');
  const from = s.indexOf('\n/** Dynamic body i\'s compound record header');
  const to = s.indexOf('  return depth;\n}\n', from) + '  return depth;\n}\n'.length;
  assert.ok(from > 0 && to > from);
  s = s.slice(0, from) + s.slice(to);
  s = once(s, '\n  let compound = ccdCompound(i);');
  s = once(s, ' || compound != CCD_NO_COMPOUND');
  s = once(s, 'select(ccdCornerCount(i), 0u, compound != CCD_NO_COMPOUND)', 'ccdCornerCount(i)');
  s = once(s, '\n    if (compound != CCD_NO_COMPOUND) { depth = ccdCompoundDepth(compound, b, pos, n, plane, margin); }');
  return s;
}

test('with the path on, undoing its insertions gives the default text back', () => {
  for (const hulls of [false, true]) {
    const on = makeCcdTurnWGSL(hulls, true);
    assert.equal((on.match(/fn ccdCompoundDepth\(/g) ?? []).length, 1);
    assert.equal(undo(on, hulls), makeCcdTurnWGSL(hulls), `hulls ${hulls}`);
  }
});

/** The turn modules a World compiles over three steps with a floor, a box and an L compound. */
async function turnModules(extra: Partial<WorldOptions>): Promise<string[]> {
  const f = fakeDevice(8);
  const world = await World.create({ device: f.device, maxBodies: 8, ...extra });
  world.addBox({ size: [10, 1, 10], position: [0, -0.5, 0], fixed: true });
  world.addBox({ size: [0.2, 0.2, 0.2], position: [0, 1, 0], velocity: [0, -30, 0] });
  world.addCompound({ parts: L_PARTS, position: [2, 1, 0] });
  for (let k = 0; k < 3; k++) world.step();
  world.destroy();
  return f.log.filter((l) => l.startsWith('module ') && l.includes('fn ccdTurnCheck(')).map((l) => l.slice(7));
}

test('ccdTurnCompounds compiles the compound turn module with ccd on, the default without it, and nothing with ccd off', async () => {
  const warn = console.warn;
  console.warn = () => {};
  try {
    // ccdTurnCompounds: false (lead's ruling, 2026-12-06): this pins the pre-2026-12-06 default, where `{ ccd: true }`
    // alone compiled the turn module without compounds; the option now follows ccd (STE-3746)
    const plain = await turnModules({ ccd: true, ccdTurnCompounds: false });
    assert.equal(plain.length, 1);
    assert.equal(plain[0], makeCcdTurnWGSL(false));
    // Added 2026-12-06: `{ ccd: true }` alone now compiles the compound turn module
    const byDefault = await turnModules({ ccd: true });
    assert.equal(byDefault.length, 1);
    assert.equal(byDefault[0], makeCcdTurnWGSL(false, true));
    const on = await turnModules({ ccd: true, ccdTurnCompounds: true });
    assert.equal(on.length, 1);
    assert.equal(on[0], makeCcdTurnWGSL(false, true));
    assert.deepEqual(await turnModules({ ccdTurnCompounds: true, ...NO_CCD }), [], 'ccd off: no turn module');
    await assert.rejects(World.create({ device: fakeDevice(8).device, maxBodies: 8, ccdTurnCompounds: 'yes' as unknown as boolean }), /ccdTurnCompounds must be true or false/);
  } finally {
    console.warn = warn;
  }
});
