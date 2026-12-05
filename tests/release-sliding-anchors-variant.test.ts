// releaseSlidingAnchors (STE-3764, src/avbd3d/gpu/wgsl-release-sliding-anchors.ts, World `releaseSlidingAnchors`), as
// text on a recording fake device (no GPU, no shader compilation):
//   - every built-in contacts module (hulls, sensors, the box witness, particles, capsules, CCD and particle CCD
//     rewrites) holds the narrowphase's stick warm start and copyContacts' C(x-) once; the variant adds its lines there
//     and its function at the end, and nothing else changes; off, it returns the module itself; a missing anchor throws;
//   - a World without the option compiles none of it; with it, the same modules with only those lines added, and no
//     layout changes;
//   - what the option refuses; the reference's default.
// That a default World makes and compiles exactly what main did is held by the module pins and fingerprints this
// change leaves as they were. GPU behaviour: tests-gpu/release-sliding-anchors.gpu.test.ts.

import assert from 'node:assert/strict';
import { test } from 'node:test';
import { releaseSlidingAnchorsWGSL, SLIDING_CONE_FRACTION } from '../src/avbd3d/gpu/wgsl-release-sliding-anchors.ts';
import { contactsHullWGSL, contactsWGSL, makeBoxWitnessContactsWGSL, makeCapsuleContactsWGSL, makeParticleContactsWGSL, nativeSensorContactsHullWGSL, nativeSensorContactsWGSL, sensorProofContactsWGSL } from '../src/avbd3d/gpu/wgsl-collision.ts';
import { ccdContactsWGSL } from '../src/avbd3d/gpu/wgsl-ccd.ts';
import { particleCcdContactsWGSL } from '../src/avbd3d/gpu/wgsl-particle-ccd.ts';
import { hullVertexContactsWGSL } from '../src/avbd3d/gpu/wgsl-hull-vertices.ts';
import { GpuSolver3D } from '../src/avbd3d/gpu/solver.ts';
import { Solver } from '../src/avbd3d/ref/solver.ts';
import { World, type WorldOptions } from '../src/lib/world.ts';
import { fakeDevice } from './helpers/fake-gpu-log.ts';

const count = (code: string, s: string) => code.split(s).length - 1;
const NARROWPHASE_ADDED =
  '      // Release sliding anchors (./wgsl-release-sliding-anchors.ts): last step\'s force was at the cone\n' +
  '      if (slidingAtCone(prev.lam, sqrt(bodies[a].pos.w * bodies[b].pos.w))) { stick = 0u; }\n';
const COPY_D = '    let d = (qrotate(qA, k.rA) + pA) - (qrotate(qB, k.rB) + pB);\n';
const COPY_RELEASE =
  '    var d = (qrotate(qA, k.rA) + pA) - (qrotate(qB, k.rB) + pB);\n' +
  '    // Release sliding anchors (./wgsl-release-sliding-anchors.ts): B\'s anchor under A\'s along the tangents\n' +
  '    if (slidingAtCone(k.lam, prev.geo.w)) {\n' +
  '      k.key = k.key & ~STICK_BIT;\n' +
  '      k.rB = k.rB + qrotate(qconj(qB), basis[1] * dot(basis[1], d) + basis[2] * dot(basis[2], d));\n' +
  '      d = (qrotate(qA, k.rA) + pA) - (qrotate(qB, k.rB) + pB);\n' +
  '    }\n';
const FUNCTION = `
/** Release sliding anchors (./wgsl-release-sliding-anchors.ts): last step's tangential force at the cone. */
fn slidingAtCone(lam: vec3f, friction: f32) -> bool {
  let t = length(lam.yz);
  return t > 0.0 && t >= ${SLIDING_CONE_FRACTION} * friction * abs(lam.x);
}
`;
const undo = (code: string) => (code.endsWith(FUNCTION) ? code.slice(0, -FUNCTION.length) : code).replace(NARROWPHASE_ADDED, '').replace(COPY_RELEASE, COPY_D);

test('every contacts module holds both anchors once; the variant adds only its lines and function', () => {
  assert.equal(SLIDING_CONE_FRACTION, 0.999);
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
  for (const [name, code] of modules) {
    assert.equal(count(code, '      stick = prev.key & STICK_BIT;\n'), 1, `${name}: the narrowphase's stick warm start`);
    assert.equal(count(code, COPY_D), 1, `${name}: copyContacts' C(x-)`);
    assert.equal(releaseSlidingAnchorsWGSL(code, false), code, `${name}: off is the module itself`);
    const v = releaseSlidingAnchorsWGSL(code, true);
    assert.equal(count(v, NARROWPHASE_ADDED), 1, name);
    assert.equal(count(v, COPY_RELEASE), 1, name);
    assert.ok(v.endsWith(FUNCTION), name);
    assert.equal(undo(v), code, `${name}: nothing else changed`);
  }
  assert.throws(() => releaseSlidingAnchorsWGSL('fn main() {}', true), /releaseSlidingAnchorsWGSL: the contacts module holds the narrowphase's stick warm start 0 times/);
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
  for (const extra of [{}, { frictionPenaltyReset: true, exactSpin: true }] as Partial<WorldOptions>[]) {
    const off = await scene(extra);
    assert.ok(off.modules.every((code) => !code.includes('Release sliding anchors')), 'off: none of it');
    const on = await scene({ ...extra, releaseSlidingAnchors: true });
    const changed = on.modules.filter((code) => code.includes(NARROWPHASE_ADDED));
    assert.ok(changed.length >= 1, 'the contacts module carries it');
    assert.ok(changed.every((code) => count(code, NARROWPHASE_ADDED) === 1 && count(code, COPY_RELEASE) === 1));
    assert.deepEqual(on.modules.map(undo), off.modules, `${JSON.stringify(extra)}: every module otherwise the default's`);
    assert.deepEqual(on.layouts, off.layouts, 'no layout changes');
  }
});

test('releaseSlidingAnchors refuses a non-boolean and a custom contacts module; the reference defaults to off', async () => {
  const f = fakeDevice(8);
  for (const bad of [1, 'true', null]) {
    await assert.rejects(World.create({ device: f.device, maxBodies: 4, releaseSlidingAnchors: bad as never }), /World\.create: releaseSlidingAnchors must be true or false/, String(bad));
  }
  assert.throws(() => new GpuSolver3D(f.device, new Solver(), { releaseSlidingAnchors: true, shaders: { contacts: contactsWGSL } }), /releaseSlidingAnchors needs the built-in contact shaders/);
  assert.throws(() => new GpuSolver3D(f.device, new Solver(), { releaseSlidingAnchors: 1 as never }), /releaseSlidingAnchors must be boolean/);
  assert.equal(new Solver().releaseSlidingAnchors, false);
});
