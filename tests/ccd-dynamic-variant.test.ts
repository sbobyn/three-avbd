// CCD between two dynamic bodies (STE-3760, src/avbd3d/gpu/wgsl-ccd-dynamic.ts, GpuSolverOptions and WorldOptions
// `ccdDynamic`) on a recording fake device (no GPU, no shader compilation). Bounds fixed before the first run
// (2026-12-06); the GPU bounds are tests-gpu/ccd-dynamic.gpu.test.ts:
//   - off or absent, the rewrites return the CCD text they were given, and a World compiles the same modules in the
//     same order as one without the option, with `ccd` on and with it off; with the option on and `ccd` off a World
//     compiles what one with neither does (no effect while ccd is off);
//   - on, undoing the rewrite's insertions gives the CCD text back exactly, for every broadphase and contacts variant
//     (particles, speculative, geometry; hulls, sensors, witness, particles, capsules);
//   - a World with `ccd` and the option compiles every CCD broadphase and contacts module with the dynamic pads;
//   - a non-boolean is refused, and a solver with a caller's contacts module refuses the option.
// The CCD modules themselves are held by tests/ccd-variant.test.ts' pin, which this change leaves as it was.
//   - added 2026-12-06 at the merge with `ccdCapsuleTouchingFirst` (#397; the two options rewrite different modules:
//     this one the broadphase and contacts, that one the geometry modules with capsules): a World with `ccd` and both
//     compiles, module for module, either the one `ccd` with this option compiles or the one `ccd` with that option
//     does; and each option alone compiles the same whether the other is absent or false.
// No module-text hash is pinned in this file: every check is of text against text made in the same run.
// STE-4492 adds one lazy specialization of the dual. Check the entire module
// against its source before comparing the rest in their original order.

import assert from 'node:assert/strict';
import { test } from 'node:test';
import { makeBroadphaseWGSL, makeBoxWitnessContactsWGSL, makeCapsuleContactsWGSL, makeContactsWGSL, makeParticleContactsWGSL, nativeSensorContactsHullWGSL, nativeSensorContactsWGSL } from '../src/avbd3d/gpu/wgsl-collision.ts';
import { ccdBroadphaseWGSL, ccdContactsWGSL } from '../src/avbd3d/gpu/wgsl-ccd.ts';
import { ccdDynamicBroadphaseWGSL, ccdDynamicContactsWGSL } from '../src/avbd3d/gpu/wgsl-ccd-dynamic.ts';
import { dynamicDualWGSL } from '../src/avbd3d/gpu/wgsl-ccd-convex.ts';
import { GpuSolver3D } from '../src/avbd3d/gpu/solver.ts';
import { Solver } from '../src/avbd3d/ref/solver.ts';
import { World, type WorldOptions } from '../src/lib/world.ts';
import { fakeDevice } from './helpers/fake-gpu-log.ts';
import { gridMesh } from './helpers/meshes.ts';

const BROADPHASES: [string, string][] = [
  ['plain', makeBroadphaseWGSL(false)], ['particles', makeBroadphaseWGSL(true)], ['speculative particles', makeBroadphaseWGSL(true, true)],
  ['geometry', makeBroadphaseWGSL(false, false, true)], ['particles, speculative, geometry', makeBroadphaseWGSL(true, true, true)],
];
const CONTACTS: [string, string][] = [
  ['boxes', makeContactsWGSL(false)], ['hulls', makeContactsWGSL(true)], ['sensors', nativeSensorContactsWGSL], ['sensors, hulls', nativeSensorContactsHullWGSL],
  ['witness', makeBoxWitnessContactsWGSL(false, false)], ['witness, hulls, sensors', makeBoxWitnessContactsWGSL(true, true)],
  ['particles', makeParticleContactsWGSL(false, false, false)], ['particles, hulls, speculative', makeParticleContactsWGSL(true, false, false, true)],
  ['capsules', makeCapsuleContactsWGSL(false, false, false, false)], ['capsules, hulls, sensors, witness, particles, speculative', makeCapsuleContactsWGSL(true, true, true, true, true)],
];

test('off, the rewrites return the CCD text they were given', () => {
  for (const [name, code] of BROADPHASES) assert.equal(ccdDynamicBroadphaseWGSL(ccdBroadphaseWGSL(code), false), ccdBroadphaseWGSL(code), name);
  for (const [name, code] of CONTACTS) assert.equal(ccdDynamicContactsWGSL(ccdContactsWGSL(code), false), ccdContactsWGSL(code), name);
});

/** Each insertion found once and taken back out. */
const once = (s: string, from: string, to = ''): string => {
  assert.equal(s.split(from).length, 2, `once: ${from.slice(0, 70)}`);
  return s.replace(from, to);
};
/** The text from `from` up to (not including) `to`, removed. */
const cut = (s: string, from: string, to: string): string => {
  const a = s.indexOf(from), b = s.indexOf(to, a);
  assert.ok(a >= 0 && b > a, `cut: ${from.slice(0, 50)}`);
  assert.equal(s.indexOf(from, a + 1), -1, `cut once: ${from.slice(0, 50)}`);
  return s.slice(0, a) + s.slice(b);
};

test('on, undoing the insertions gives the CCD broadphase back', () => {
  for (const [name, code] of BROADPHASES) {
    const ccd = ccdBroadphaseWGSL(code);
    let s = ccdDynamicBroadphaseWGSL(ccd, true);
    assert.notEqual(s, ccd, name);
    s = cut(s, '\n/** ccdDynamic (STE-3760, ./wgsl-ccd-dynamic.ts): i and j are both dynamic bodies', '@compute @workgroup_size(64)\nfn findPairs(');
    s = once(s, '  // ccdDynamic (STE-3760): a dynamic partner of a built-in shape is padded too\n');
    s = once(s, '(bodies[j].size.w > 0.0 && !ccdDynamicPair(i, j)) || !ccdMoverTo(i, j)', 'bodies[j].size.w > 0.0 || !ccdMoverTo(i, j)');
    s = once(s, ' + ccdDynamicSlack(j);\n', ';\n');
    s = once(s, '              // ccdDynamic (STE-3760): a higher partner whose own walk does not reach this body leaves the pair to it\n');
    s = once(s, ' && !ccdDynamicOwns(i, j, level, vec3i(ox, oy, oz))');
    assert.equal(s, ccd, name);
  }
});

test('on, undoing the insertions gives the CCD contacts module back', () => {
  for (const [name, code] of CONTACTS) {
    const ccd = ccdContactsWGSL(code);
    let s = ccdDynamicContactsWGSL(ccd, true);
    assert.notEqual(s, ccd, name);
    s = cut(s, '\n/** ccdDynamic (STE-3760, ./wgsl-ccd-dynamic.ts): i and j are both dynamic bodies', '@compute @workgroup_size(64)\nfn reuseManifolds(');
    s = once(s, '  // ccdDynamic (STE-3760): a dynamic pair of built-in shapes is padded from its higher index (the narrowphase\'s a)\n');
    s = once(s, '(bodies[j].size.w > 0.0 && (i < j || !ccdDynamicPair(i, j))) || bodies[j].angVel.w == -1.0', 'bodies[j].size.w > 0.0 || bodies[j].angVel.w == -1.0');
    s = once(s, ' + ccdDynamicSlack(j);\n', ';\n');
    s = once(s, 'ccdTurnTo(i, j) + ccdDynamicSlack(j));', 'ccdTurnTo(i, j));');
    assert.equal(s, ccd, name);
  }
});

/** Every module a World compiles over three steps with a floor, a resting box and a fast box over it. */
async function modules(extra: Partial<WorldOptions>): Promise<string[]> {
  const f = fakeDevice(8);
  const world = await World.create({ device: f.device, maxBodies: 8, ...extra });
  world.addBox({ size: [10, 1, 10], position: [0, -0.5, 0], fixed: true });
  world.addBox({ size: [1, 0.5, 1], position: [0, 0.24, 0] });
  world.addBox({ size: [1, 0.5, 1], position: [0, 1.5, 0], velocity: [0, -10, 0] });
  for (let k = 0; k < 3; k++) world.step();
  world.destroy();
  return f.log.filter((l) => l.startsWith('module '));
}

function checkDynamicDual(modules: string[]): string[] {
  const extra = modules.filter(m => m.includes('fn dualManifold(') && m.includes('!sweptPatch'));
  assert.equal(extra.length, 1, 'one dual specialization for all steps');
  const [dual] = extra;
  const source = modules.slice(0, modules.indexOf(dual)).reverse().find(m => m.includes('fn dualManifold(') &&
    m.includes('fn dualDirect(') === dual.includes('fn dualDirect(') && !m.includes('fn primalDirect('));
  assert.ok(source);
  assert.equal(dual, dynamicDualWGSL(source));
  return modules.filter(m => m !== dual);
}

test('a World compiles what it did without the option, and the dynamic pads and dual with it and ccd', async () => {
  const warn = console.warn;
  console.warn = () => {};
  try {
    const off = await modules({}), ccd = await modules({ ccd: true });
    assert.deepEqual(await modules({ ccdDynamic: false }), off);
    assert.deepEqual(await modules({ ccdDynamic: true }), off, 'no effect while ccd is off');
    assert.deepEqual(await modules({ ccd: true, ccdDynamic: false }), ccd);
    assert.ok(!ccd.some((m) => m.includes('ccdDynamic')), 'ccd alone holds none of it');
    const on = checkDynamicDual(await modules({ ccd: true, ccdDynamic: true }));
    assert.equal(on.length, ccd.length);
    const padded = on.filter((m) => m.includes('fn ccdPad('));
    assert.ok(padded.length >= 2, 'a broadphase and a contacts module');
    for (const m of padded) assert.ok(m.includes('fn ccdDynamicPair('), 'every padded module pads dynamic pairs');
    // Every other module is the one ccd alone compiles
    assert.deepEqual(on.filter((m) => !m.includes('fn ccdPad(')), ccd.filter((m) => !m.includes('fn ccdPad(')));
  } finally {
    console.warn = warn;
  }
});

/** As `modules`, with a static mesh and a capsule thrown at it, so the geometry modules with capsules compile too. */
async function modulesWithMesh(extra: Partial<WorldOptions>): Promise<string[]> {
  const f = fakeDevice(8);
  const world = await World.create({ device: f.device, maxBodies: 8, ...extra });
  world.addBox({ size: [10, 1, 10], position: [0, -0.5, 0], fixed: true });
  world.addStaticMesh(gridMesh(2, 2, 1), { position: [4, 0, 0] });
  world.addCapsule({ radius: 0.2, halfLength: 0.3, position: [4, 1, 0], velocity: [0, -30, 0] });
  world.addBox({ size: [1, 0.5, 1], position: [0, 0.24, 0] });
  world.addBox({ size: [1, 0.5, 1], position: [0, 1.5, 0], velocity: [0, -10, 0] });
  for (let k = 0; k < 3; k++) world.step();
  world.destroy();
  return f.log.filter((l) => l.startsWith('module '));
}

test('ccd, ccdCapsuleTouchingFirst and ccdDynamic together: each module is one of the two options\' own; each alone is unchanged by the other', async () => {
  const warn = console.warn;
  console.warn = () => {};
  try {
    const ccd = await modulesWithMesh({ ccd: true });
    const dynamic = checkDynamicDual(await modulesWithMesh({ ccd: true, ccdDynamic: true })), capsule = await modulesWithMesh({ ccd: true, ccdCapsuleTouchingFirst: true });
    const all = checkDynamicDual(await modulesWithMesh({ ccd: true, ccdDynamic: true, ccdCapsuleTouchingFirst: true }));
    assert.equal(all.length, ccd.length);
    assert.equal(dynamic.length, ccd.length);
    assert.equal(capsule.length, ccd.length);
    let fromDynamic = 0, fromCapsule = 0;
    all.forEach((m, k) => {
      // No module is rewritten by both: where one option changes ccd's module the other leaves it
      assert.ok(dynamic[k] === ccd[k] || capsule[k] === ccd[k], `module ${k} is rewritten by both`);
      assert.equal(m, dynamic[k] !== ccd[k] ? dynamic[k] : capsule[k], `module ${k}`);
      if (dynamic[k] !== ccd[k]) fromDynamic++;
      if (capsule[k] !== ccd[k]) fromCapsule++;
    });
    assert.ok(fromDynamic >= 2 && fromCapsule >= 1, `${fromDynamic} and ${fromCapsule} modules`);
    assert.deepEqual(checkDynamicDual(await modulesWithMesh({ ccd: true, ccdDynamic: true, ccdCapsuleTouchingFirst: false })), dynamic);
    assert.deepEqual(await modulesWithMesh({ ccd: true, ccdDynamic: false, ccdCapsuleTouchingFirst: true }), capsule);
    assert.deepEqual(await modulesWithMesh({ ccd: true, ccdDynamic: false, ccdCapsuleTouchingFirst: false }), ccd);
    assert.deepEqual(await modulesWithMesh({ ccdDynamic: true, ccdCapsuleTouchingFirst: true }), await modulesWithMesh({}), 'neither acts while ccd is off');
  } finally {
    console.warn = warn;
  }
});

test('a non-boolean is refused, and a caller\'s contacts module refuses the option', async () => {
  const f = fakeDevice(8);
  await assert.rejects(World.create({ device: f.device, maxBodies: 8, ccdDynamic: 1 as unknown as boolean }), /ccdDynamic must be true or false/);
  assert.throws(() => new GpuSolver3D(f.device, new Solver(), { ccdDynamic: 'yes' as unknown as boolean }), /ccdDynamic must be boolean/);
  assert.throws(() => new GpuSolver3D(f.device, new Solver(), { ccdDynamic: true, shaders: { contacts: makeContactsWGSL(false) } }), /ccdDynamic needs the built-in contact shaders/);
});
