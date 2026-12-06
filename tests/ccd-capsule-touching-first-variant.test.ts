// `ccdCapsuleTouchingFirst` (STE-3760, 2026-12-06; src/avbd3d/gpu/wgsl-ccd.ts ccdCapsuleTouchingFirstWGSL,
// GpuSolverOptions and WorldOptions) on a recording fake device (no GPU, no shader compilation; the pattern of
// tests/ccd-turn-compounds-variant.test.ts). Stated before the first run (2026-12-06):
//   - off, the rewrite returns the text it was given, for every CCD geometry module; a module without a capsule
//     routine is returned as it was with the option on too;
//   - on, undoing its insertions gives the CCD geometry text back exactly, with one rewrite per capsule routine
//     (capsule bodies, and compounds' capsule children);
//   - it needs a CCD geometry module (the plain one throws);
//   - a World with `ccd` and the option compiles every module a World with `ccd` alone compiles, but for the
//     geometry module, which is the variant; with the option and no `ccd` it compiles exactly what a World with
//     neither does; a non-boolean is refused.
// That `ccd` alone and no `ccd` compile what they did is held by the existing pins (tests/ccd-variant.test.ts,
// tests/mesh-variant.test.ts, tests/capsule-variant.test.ts and the others), which this change leaves as they were.

import assert from 'node:assert/strict';
import { test } from 'node:test';
import { ccdCapsuleTouchingFirstWGSL, ccdGeometryWGSL } from '../src/avbd3d/gpu/wgsl-ccd.ts';
import { makeGeometryContactsWGSL } from '../src/avbd3d/gpu/wgsl-geometry.ts';
import { GpuSolver3D } from '../src/avbd3d/gpu/solver.ts';
import { Solver } from '../src/avbd3d/ref/solver.ts';
import { World, type WorldOptions } from '../src/lib/world.ts';
import { fakeDevice } from './helpers/fake-gpu-log.ts';
import { gridMesh } from './helpers/meshes.ts';

/** Every geometryContacts module (tests/ccd-variant.test.ts' list) as its CCD variant. */
function geometries(): [string, string][] {
  const out: [string, string][] = [];
  for (let k = 0; k < 128; k++) {
    const f = [0, 1, 2, 3, 4, 5, 6].map((i) => (k & (1 << i)) !== 0) as [boolean, boolean, boolean, boolean, boolean, boolean, boolean];
    if ((f[5] || f[6]) && !f[4]) continue;
    out.push([`geometry ${f.map(Number).join('')}`, ccdGeometryWGSL(makeGeometryContactsWGSL(...f))]);
  }
  return out;
}
const count = (code: string, s: string) => code.split(s).length - 1;

/** The option's insertions, taken back out. */
function undo(code: string): string {
  let s = code;
  const tail = '\n// CCD (ccdCapsuleTouchingFirst): whether a slot\'s low and high points are open ones\nvar<private> ccdLo: array<u32, 4>;\nvar<private> ccdHi: array<u32, 4>;\n';
  assert.ok(s.endsWith(tail));
  s = s.slice(0, -tail.length);
  s = s.replaceAll('      // CCD (STE-3760, ccdCapsuleTouchingFirst): padded by its turn only, a touching point is not displaced by an open one\n      let ccdOpen = select(0u, 1u, depth < 0.0 && length(ccdW) <= params.fineGrid.w * params.dt);\n', '');
  s = s.replaceAll('if (fresh || ccdOpen < ccdLo[best] || (ccdOpen == ccdLo[best] && (ti < lt[best] || (ti == lt[best] && key < lk[best])))) {', 'if (fresh || ti < lt[best] || (ti == lt[best] && key < lk[best])) {');
  s = s.replaceAll('if (fresh || ccdOpen < ccdHi[best] || (ccdOpen == ccdHi[best] && (ti > ht[best] || (ti == ht[best] && key < hk[best])))) {', 'if (fresh || ti > ht[best] || (ti == ht[best] && key < hk[best])) {');
  return s.replaceAll(' ccdLo[best] = ccdOpen; }', ' }').replaceAll(' ccdHi[best] = ccdOpen; }', ' }');
}

test('off, every CCD geometry module is the text it was; on, one rewrite per capsule routine, and undoing it gives the text back', () => {
  let withCapsules = 0;
  for (const [name, code] of geometries()) {
    assert.equal(ccdCapsuleTouchingFirstWGSL(code, false), code, name);
    const routines = count(code, 'fn capsuleContacts(') + count(code, 'fn childCapsuleContacts(');
    const on = ccdCapsuleTouchingFirstWGSL(code, true);
    if (routines === 0) {
      assert.equal(on, code, `${name}: no capsule routine`);
      continue;
    }
    withCapsules++;
    assert.equal(count(on, 'let ccdOpen = '), routines, name);
    assert.equal(count(on, 'var<private> ccdLo'), 1, name);
    assert.equal(undo(on), code, name);
  }
  assert.ok(withCapsules > 0);
});

test('the rewrite needs a CCD geometry module', () => {
  const plain = makeGeometryContactsWGSL(true, false, false, false, false, false, false);
  assert.ok(plain.includes('fn capsuleContacts('));
  assert.throws(() => ccdCapsuleTouchingFirstWGSL(plain, true), /ccdGeometryWGSL first/);
  assert.equal(ccdCapsuleTouchingFirstWGSL(plain, false), plain);
});

/** The modules a World compiles over three steps with a floor, a mesh, and a capsule thrown at it. */
async function modules(extra: Partial<WorldOptions>): Promise<string[]> {
  const f = fakeDevice(8);
  const world = await World.create({ device: f.device, maxBodies: 8, ...extra });
  world.addBox({ size: [10, 1, 10], position: [0, -0.5, 0], fixed: true });
  world.addStaticMesh(gridMesh(2, 2, 1), { position: [4, 0, 0] });
  world.addCapsule({ radius: 0.2, halfLength: 0.3, position: [4, 1, 0], velocity: [0, -30, 0] });
  for (let k = 0; k < 3; k++) world.step();
  world.destroy();
  return f.log.filter((l) => l.startsWith('module ')).map((l) => l.slice(7));
}

test('a World compiles the variant geometry module with ccd and the option, nothing else changed; without ccd the option changes nothing', async () => {
  const warn = console.warn;
  console.warn = () => {};
  try {
    const ccd = await modules({ ccd: true }), both = await modules({ ccd: true, ccdCapsuleTouchingFirst: true });
    assert.equal(both.length, ccd.length);
    const changed = both.map((code, k) => (code === ccd[k] ? -1 : k)).filter((k) => k >= 0);
    assert.ok(changed.length >= 1, 'a geometry module differs');
    for (const k of changed) {
      assert.ok(ccd[k].includes('fn capsuleContacts(') && ccd[k].includes('fn ccdTriPad('), 'only CCD geometry modules with capsules differ');
      assert.equal(undo(both[k]), ccd[k]);
    }
    for (const code of ccd) assert.ok(!code.includes('ccdOpen'), 'ccd alone holds none of it');
    assert.deepEqual(await modules({ ccd: true, ccdCapsuleTouchingFirst: false }), ccd);
    assert.deepEqual(await modules({ ccdCapsuleTouchingFirst: true }), await modules({}));
  } finally {
    console.warn = warn;
  }
});

test('a non-boolean is refused', async () => {
  const f = fakeDevice(8);
  await assert.rejects(World.create({ device: f.device, maxBodies: 8, ccdCapsuleTouchingFirst: 1 as unknown as boolean }), /ccdCapsuleTouchingFirst must be true or false/);
  assert.throws(() => new GpuSolver3D(f.device, new Solver(), { ccdCapsuleTouchingFirst: 'yes' as unknown as boolean }), /ccdCapsuleTouchingFirst must be boolean/);
});
