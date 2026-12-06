// stickByForce on the GPU (STE-3767, src/avbd3d/gpu/wgsl-stick-by-force.ts, World `stickByForce`), as text on a
// recording fake device (no GPU, no shader compilation):
//   - every built-in solve module (through the other solve variants) holds dualManifold's penalty write once; every
//     built-in contacts module (hulls, sensors, the box witness, particles, capsules, CCD and particle CCD rewrites,
//     through releaseSlidingAnchors) holds copyContacts' copy once; the compound emitStaged holds its reuse branch's
//     B anchor once and the plain one has no reuse branch; the variant adds only its lines, off returns the module
//     itself, no storage binding is added (at most 8), and a missing anchor throws;
//   - a World without the option compiles none of it; with it, the same modules with only those lines added (boxes,
//     a capsule, a heightfield, a mesh, compounds; alone and with frictionPenaltyReset, releaseSlidingAnchors,
//     stepStartArms, CCD), and no layout changes;
//   - what the option refuses; the reference's default.
// That a default World makes and compiles exactly what main did is held by the module pins and fingerprints this
// change leaves as they were. GPU behaviour: tests-gpu/stick-by-force.gpu.test.ts.

import assert from 'node:assert/strict';
import { test } from 'node:test';
import { STICK_FORCE_FRACTION, stickByForceContactsWGSL, stickByForceEmitStagedWGSL, stickByForceSolveWGSL } from '../src/avbd3d/gpu/wgsl-stick-by-force.ts';
import { releaseSlidingAnchorsEmitStagedWGSL, releaseSlidingAnchorsWGSL } from '../src/avbd3d/gpu/wgsl-release-sliding-anchors.ts';
import { frictionPenaltyResetWGSL } from '../src/avbd3d/gpu/wgsl-friction-reset.ts';
import { makeEmitStagedWGSL } from '../src/avbd3d/gpu/wgsl-geometry.ts';
import { particleMarginWGSL } from '../src/avbd3d/gpu/wgsl-particle-margin.ts';
import { nativeSensorSolveWGSL, sensorProofSolveWGSL, solveBodyAuxWGSL, solveWGSL, solveWGSLFor, type DistanceCode } from '../src/avbd3d/gpu/wgsl-solve.ts';
import { contactsHullWGSL, contactsWGSL, makeBoxWitnessContactsWGSL, makeCapsuleContactsWGSL, makeParticleContactsWGSL, nativeSensorContactsHullWGSL, nativeSensorContactsWGSL, sensorProofContactsWGSL } from '../src/avbd3d/gpu/wgsl-collision.ts';
import { ccdContactsWGSL, ccdEmitStagedWGSL } from '../src/avbd3d/gpu/wgsl-ccd.ts';
import { particleCcdContactsWGSL } from '../src/avbd3d/gpu/wgsl-particle-ccd.ts';
import { hullVertexContactsWGSL } from '../src/avbd3d/gpu/wgsl-hull-vertices.ts';
import { GpuSolver3D } from '../src/avbd3d/gpu/solver.ts';
import { Solver } from '../src/avbd3d/ref/solver.ts';
import { World, type WorldOptions } from '../src/lib/world.ts';
import { fakeDevice } from './helpers/fake-gpu-log.ts';

const count = (code: string, s: string) => code.split(s).length - 1;
const DUAL_ADDED =
  '    // Stick by force (./wgsl-stick-by-force.ts): the bit from the force alone, cleared at the cone\n' +
  `    let held = e.F.x < 0.0 && length(e.F.yz) < ${STICK_FORCE_FRACTION} * e.bounds;\n` +
  '    contacts[c].key = (k.key & ~STICK_BIT) | select(0u, STICK_BIT, held);\n';
const COPY_ADDED =
  '    // Stick by force (./wgsl-stick-by-force.ts): a contact that is not stuck takes fresh tangential anchors here too\n' +
  '    if ((k.key & STICK_BIT) == 0u) {\n' +
  '      let d0 = (qrotate(qA, k.rA) + pA) - (qrotate(qB, k.rB) + pB);\n' +
  '      k.rB = k.rB + qrotate(qconj(qB), basis[1] * dot(basis[1], d0) + basis[2] * dot(basis[2], d0));\n' +
  '    }\n';
const REUSE_ADDED =
  '      // Stick by force (./wgsl-stick-by-force.ts): a contact that is not stuck takes fresh tangential anchors here too\n' +
  '      if (stick == 0u) {\n' +
  '        let d1 = (qrotate(qA, rA) + pA) - (qrotate(qB, rB) + pB);\n' +
  '        rB = rB + qrotate(qconj(qB), basis[1] * dot(basis[1], d1) + basis[2] * dot(basis[2], d1));\n' +
  '      }\n';
const undo = (code: string) => code.replace(DUAL_ADDED, '').replace(COPY_ADDED, '').replace(REUSE_ADDED, '');

test('every solve module holds the penalty write once; the variant adds only its lines there', () => {
  assert.equal(STICK_FORCE_FRACTION, 0.99);
  const bases: [string, string][] = [['solveWGSL', solveWGSL], ['solveBodyAuxWGSL', solveBodyAuxWGSL], ['sensorProofSolveWGSL', sensorProofSolveWGSL], ['nativeSensorSolveWGSL', nativeSensorSolveWGSL]];
  for (const distance of ['none', 'particles', 'rigid'] as DistanceCode[]) for (const hinge of [false, true]) for (const sensors of [false, true]) for (const swingTwist of [false, true]) {
    bases.push([`solveWGSLFor ${distance} hinge ${hinge} sensors ${sensors} swingTwist ${swingTwist}`, solveWGSLFor(distance, hinge, sensors, swingTwist)]);
  }
  const modules: [string, string][] = [];
  for (const [name, code] of bases) modules.push([name, code], [`frictionPenaltyReset ${name}`, frictionPenaltyResetWGSL(code, true)]);
  for (const [name, code] of modules) {
    assert.equal(count(code, '    contacts[c].pen = pen;\n  }\n}\n'), 1, `${name}: dualManifold's penalty write`);
    assert.equal(stickByForceSolveWGSL(code, false), code, `${name}: off is the module itself`);
    const v = stickByForceSolveWGSL(code, true);
    assert.equal(count(v, DUAL_ADDED), 1, name);
    assert.equal(undo(v), code, `${name}: nothing else changed`);
    assert.equal(count(v, 'var<storage'), count(code, 'var<storage'), `${name}: no binding added`);
  }
  assert.throws(() => stickByForceSolveWGSL('fn main() {}', true), /stickByForceSolveWGSL: the module holds dualManifold's penalty write 0 times/);
});

test('every contacts module holds copyContacts\' copy once; the variant adds only its lines there', () => {
  const modules: [string, string][] = [
    ['contactsWGSL', contactsWGSL], ['contactsHullWGSL', contactsHullWGSL], ['sensorProofContactsWGSL', sensorProofContactsWGSL],
    ['nativeSensorContactsWGSL', nativeSensorContactsWGSL], ['nativeSensorContactsHullWGSL', nativeSensorContactsHullWGSL],
    ['hull vertex contacts', hullVertexContactsWGSL(contactsHullWGSL, true)],
  ];
  for (const hulls of [false, true]) for (const sensors of [false, true]) {
    modules.push([`witness hulls ${hulls} sensors ${sensors}`, makeBoxWitnessContactsWGSL(hulls, sensors)]);
    for (const witness of [false, true]) for (const speculative of [false, true]) {
      modules.push([`particles hulls ${hulls} sensors ${sensors} witness ${witness} speculative ${speculative}`, makeParticleContactsWGSL(hulls, sensors, witness, speculative)]);
      for (const particles of [false, true]) if (particles || !speculative) modules.push([`capsules hulls ${hulls} sensors ${sensors} witness ${witness} particles ${particles} speculative ${speculative}`, makeCapsuleContactsWGSL(hulls, sensors, witness, particles, speculative)]);
    }
  }
  for (const [name, code] of [...modules]) modules.push([`ccd ${name}`, ccdContactsWGSL(code)]);
  modules.push(['particle ccd', particleCcdContactsWGSL(ccdContactsWGSL(makeParticleContactsWGSL(false, false, false, true)))]);
  for (const [name, code] of [...modules]) modules.push([`releaseSlidingAnchors ${name}`, releaseSlidingAnchorsWGSL(code, true)]);
  for (const [name, code] of modules) {
    assert.equal(count(code, '    var k = prevContacts[prev.ids.z + i];\n'), 1, `${name}: copyContacts' copy`);
    assert.equal(stickByForceContactsWGSL(code, false), code, `${name}: off is the module itself`);
    const v = stickByForceContactsWGSL(code, true);
    assert.equal(count(v, COPY_ADDED), 1, name);
    assert.equal(undo(v), code, `${name}: nothing else changed`);
    // No binding added (a contacts module declares more than 8 across its entry points; each pipeline's limit is
    // the World tests' fakeDevice(8))
    assert.equal(count(v, 'var<storage'), count(code, 'var<storage'), `${name}: no binding added`);
  }
  assert.throws(() => stickByForceContactsWGSL('fn main() {}', true), /stickByForceContactsWGSL: the module holds copyContacts' copy 0 times/);
});

test('emitStaged: the compound variant holds its reuse branch\'s B anchor once, the plain one is unchanged; only the lines, and no binding', () => {
  const modules: [string, string][] = [];
  for (const compounds of [false, true]) {
    const base = makeEmitStagedWGSL(compounds);
    for (const ccd of [false, true]) for (const margin of [undefined, 0.5]) for (const release of [false, true]) {
      const code = releaseSlidingAnchorsEmitStagedWGSL(particleMarginWGSL(ccd ? ccdEmitStagedWGSL(base) : base, margin, 1, margin === undefined ? undefined : 0.25), release);
      modules.push([`emitStaged compounds ${compounds} ccd ${ccd} margin ${margin} release ${release}`, code]);
    }
  }
  for (const [name, code] of modules) {
    const compound = name.includes('compounds true');
    assert.equal(count(code, '      rB = k.rB;\n'), compound ? 1 : 0, `${name}: the compound reuse branch's B anchor`);
    assert.equal(stickByForceEmitStagedWGSL(code, false), code, `${name}: off is the module itself`);
    const v = stickByForceEmitStagedWGSL(code, true);
    assert.equal(count(v, REUSE_ADDED), compound ? 1 : 0, name);
    assert.equal(undo(v), code, `${name}: nothing else changed`);
    assert.equal(count(v, 'var<storage'), count(code, 'var<storage'), `${name}: no binding added`);
    assert.ok(count(v, 'var<storage') <= 8, `${name}: at most 8 storage buffers`);
  }
  assert.throws(() => stickByForceEmitStagedWGSL('    if (reuse >= 0) {\n', true), /stickByForceEmitStagedWGSL: the module holds emitStaged's compound reuse branch 0 times/);
});

/** A floor, a box given a slide and a capsule, two steps: what is compiled and bound. */
async function scene(extra: Partial<WorldOptions>) {
  const f = fakeDevice(8);
  const world = await World.create({ device: f.device, maxBodies: 8, ...extra });
  world.addBox({ size: [10, 1, 10], position: [0, -0.5, 0], fixed: true });
  world.addBox({ size: [0.3, 0.3, 0.3], position: [0, 0.15, 0], velocity: [2, 0, 0] });
  // A capsule recompiles every contacts module (makeCapsuleContactsWGSL): the variant must follow it there
  world.addCapsule({ radius: 0.1, halfLength: 0.15, position: [1, 0.3, 0] });
  world.step();
  world.step();
  world.destroy();
  return { modules: f.log.filter((l) => l.startsWith('module ')).map((l) => l.slice(7)), layouts: f.layouts };
}

test('a World without the option compiles none of it; with it, the same modules with only its lines added', async () => {
  for (const extra of [{}, { frictionPenaltyReset: true, exactSpin: true }, { releaseSlidingAnchors: true, stepStartArms: true }] as Partial<WorldOptions>[]) {
    const off = await scene(extra);
    assert.ok(off.modules.every((code) => !code.includes('Stick by force')), 'off: none of it');
    const on = await scene({ ...extra, stickByForce: true });
    assert.ok(on.modules.some((code) => count(code, DUAL_ADDED) === 1), 'the solve module carries it');
    assert.ok(on.modules.some((code) => count(code, COPY_ADDED) === 1), 'the contacts module carries it');
    assert.ok(on.modules.every((code) => count(code, DUAL_ADDED) + count(code, COPY_ADDED) + count(code, REUSE_ADDED) <= 1));
    assert.deepEqual(on.modules.map(undo), off.modules, `${JSON.stringify(extra)}: every module otherwise the default's`);
    assert.deepEqual(on.layouts, off.layouts, 'no layout changes');
  }
});

/** A heightfield, a static mesh, a box on each and two compounds, two steps: what is compiled and bound. */
async function geometryScene(extra: Partial<WorldOptions>) {
  const f = fakeDevice(8);
  const world = await World.create({ device: f.device, maxBodies: 8, ...extra });
  world.addHeightfield({ heights: new Float32Array(9 * 9), rows: 9, columns: 9, size: [8, 8], position: [-6, 0, 0] });
  world.addStaticMesh({ positions: [0, 0, -4, 0, 0, 4, 8, 0, -4, 8, 0, 4], indices: [0, 1, 2, 2, 1, 3] }, { position: [2, 0, 0] });
  world.addBox({ size: [0.3, 0.3, 0.3], position: [-6, 0.15, 0], velocity: [2, 0, 0] });
  world.addBox({ size: [0.3, 0.3, 0.3], position: [6, 0.15, 0], velocity: [2, 0, 0] });
  const parts = [{ shape: 'box' as const, size: [0.6, 0.2, 0.2] as [number, number, number], position: [0, 0, 0] as [number, number, number] }, { shape: 'box' as const, size: [0.2, 0.4, 0.2] as [number, number, number], position: [-0.2, 0.3, 0] as [number, number, number] }];
  world.addCompound({ parts, position: [-5, 0.11, 2] });
  world.addCompound({ parts, position: [-5, 0.11, 2.8] });
  world.step();
  world.step();
  world.destroy();
  return { modules: f.log.filter((l) => l.startsWith('module ')).map((l) => l.slice(7)), layouts: f.layouts };
}

test('a World with meshes, heightfields and compounds: without the option no module carries it; with it, only its lines', async () => {
  for (const extra of [{}, { solidHeightfields: 'columns' as const }, { ccd: true }, { releaseSlidingAnchors: true }] as Partial<WorldOptions>[]) {
    const off = await geometryScene(extra);
    assert.ok(off.modules.some((code) => code.includes('fn emitStaged(')), 'the geometry path is compiled');
    assert.ok(off.modules.every((code) => !code.includes('Stick by force')), 'off: none of it');
    const on = await geometryScene({ ...extra, stickByForce: true });
    const emit = on.modules.filter((code) => code.includes('fn emitStaged('));
    assert.ok(emit.some((code) => count(code, REUSE_ADDED) === 1), `${JSON.stringify(extra)}: the compound variant's reuse branch carries it`);
    assert.deepEqual(on.modules.map(undo), off.modules, `${JSON.stringify(extra)}: every module otherwise the default's`);
    assert.deepEqual(on.layouts, off.layouts, 'no layout changes');
  }
});

test('stickByForce refuses a non-boolean and custom solve or contacts modules; the reference defaults to off', async () => {
  const f = fakeDevice(8);
  for (const bad of [1, 'true', null]) {
    await assert.rejects(World.create({ device: f.device, maxBodies: 4, stickByForce: bad as never }), /World\.create: stickByForce must be true or false/, String(bad));
  }
  assert.throws(() => new GpuSolver3D(f.device, new Solver(), { stickByForce: true, shaders: { contacts: contactsWGSL } }), /stickByForce needs the built-in contact shaders/);
  assert.throws(() => new GpuSolver3D(f.device, new Solver(), { stickByForce: true, shaders: { solve: solveWGSL } }), /stickByForce needs the built-in solve shaders/);
  assert.throws(() => new GpuSolver3D(f.device, new Solver(), { stickByForce: 1 as never }), /stickByForce must be boolean/);
  assert.equal(new Solver().stickByForce, false);
});
