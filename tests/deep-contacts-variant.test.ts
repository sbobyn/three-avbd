// Opt-in deep-contact recovery (STE-3739, src/avbd3d/gpu/wgsl-deep-contacts.ts, World `deepContacts`), as text on a
// recording fake device (no GPU, no shader compilation):
//   - every built-in solve module (sensors, native sensors, distance elements, hinges, swing-twist) and the particle
//     primal (with and without sensors) rewrites evalContact's normal row once, with only the constants asked for,
//     and nothing else changes; without the option the text is the default's, and a missing anchor throws;
//   - a World without the option compiles none of it; with it, every module holding evalContact (the solve module,
//     the particle primal, the hinge recompile) carries it;
//   - what the option refuses, and when it changes nothing.
// That a default World makes and compiles exactly what main did is held by the module pins and fingerprints this
// change leaves as they were. GPU behaviour and the comparison with the reference's opt-in are in
// tests-gpu/deep-contacts.gpu.test.ts.

import assert from 'node:assert/strict';
import { test } from 'node:test';
import * as THREE from 'three/webgpu';
import { checkDeepContacts, deepContactsWGSL } from '../src/avbd3d/gpu/wgsl-deep-contacts.ts';
import { makeParticleSolveWGSL } from '../src/avbd3d/gpu/wgsl-particles.ts';
import { nativeSensorSolveWGSL, sensorProofSolveWGSL, solveBodyAuxWGSL, solveWGSL, solveWGSLFor, type DistanceCode } from '../src/avbd3d/gpu/wgsl-solve.ts';
import { World, type WorldOptions } from '../src/lib/world.ts';
import { fakeDevice } from './helpers/fake-gpu-log.ts';

const count = (code: string, s: string) => code.split(s).length - 1;
const NORMAL = '    k.c0x * keep + dot(n, A.dLin)';

function modules(): [string, string][] {
  const out: [string, string][] = [['solveWGSL', solveWGSL], ['solveBodyAuxWGSL', solveBodyAuxWGSL], ['sensorProofSolveWGSL', sensorProofSolveWGSL], ['nativeSensorSolveWGSL', nativeSensorSolveWGSL]];
  for (const distance of ['none', 'particles', 'rigid'] as DistanceCode[]) for (const hinge of [false, true]) for (const sensors of [false, true]) for (const swingTwist of [false, true]) {
    out.push([`solveWGSLFor ${distance} hinge ${hinge} sensors ${sensors} swingTwist ${swingTwist}`, solveWGSLFor(distance, hinge, sensors, swingTwist)]);
  }
  for (const sensors of [false, true]) out.push([`particles sensors ${sensors}`, makeParticleSolveWGSL(sensors)]);
  return out;
}

test('every module holding evalContact rewrites its normal row once, with only the constants asked for', () => {
  const options = [{ alpha: 0.9 }, { speed: 1 }, { alpha: 0.9, depth: 0.05, speed: 1 }, { alpha: 0, depth: 0 }];
  for (const [name, code] of modules()) {
    assert.equal(count(code, 'fn evalContact('), 1, name);
    assert.ok(!code.includes('DEEP_DEPTH'), `${name}: the default's text`);
    assert.equal(deepContactsWGSL(code, null), code, `${name}: off`);
    for (const o of options) {
      const d = checkDeepContacts(o, 'test')!;
      const v = deepContactsWGSL(code, d);
      const what = `${name} ${JSON.stringify(o)}`;
      assert.equal(count(v, 'const DEEP_DEPTH: f32 = '), 1, what);
      assert.equal(count(v, 'const DEEP_ALPHA: f32 = '), Number(o.alpha !== undefined), what);
      assert.equal(count(v, 'const DEPENETRATION_SPEED: f32 = '), Number(o.speed !== undefined), what);
      // The default's form, c0 * keep + dot(...), with c0 the step-start depth through a min and a max, no branch
      assert.equal(count(v, '  var c0 = k.c0x;\n'), 1, what);
      assert.equal(count(v, '    c0 * keep + dot(n, A.dLin)'), 1, what);
      assert.ok(!/\bif\b|select\(|\?/.test(v.split('  // Deep contacts ')[1].split('  e.C = vec3f(')[0]), `${what}: no branch or select over the row`);
      assert.equal(count(v, NORMAL), 0, what);
      // Nothing else: the rewritten lines and the header taken out give the default text back
      const back = v
        .replace(/const DEEP_DEPTH: f32 = [^\n]*\n(const DEEP_ALPHA: f32 = [^\n]*\n)?(const DEPENETRATION_SPEED: f32 = [^\n]*\n)?\n(?=fn evalContact\()/, '')
        .replace(/  \/\/ Deep contacts [^\n]*\n  var c0 = k\.c0x;\n(  c0 = c0 \+ min\(c0 \+ DEEP_DEPTH, 0\.0\) \* \(\(1\.0 - DEEP_ALPHA\) \/ keep - 1\.0\);\n)?(  c0 = max\(c0, -DEPENETRATION_SPEED \* params\.dt \/ keep\);\n)?/, '')
        .replace('    c0 * keep + dot(n, A.dLin)', NORMAL.slice(0));
      assert.equal(back, code, `${what}: nothing else changed`);
    }
  }
  assert.throws(() => deepContactsWGSL('fn main() {}', checkDeepContacts({ alpha: 0.9 }, 'test')), /deepContactsWGSL: the module holds evalContact 0 times/);
});

test('the option refuses values out of range, and is null when it changes nothing', () => {
  assert.equal(checkDeepContacts(undefined, 'World.create'), null);
  assert.equal(checkDeepContacts({}, 'World.create'), null);
  assert.equal(checkDeepContacts({ depth: 0.05 }, 'World.create'), null);
  assert.deepEqual(checkDeepContacts({ alpha: 0.9 }, 'World.create'), { depth: 0.01, alpha: 0.9 });
  for (const alpha of [-0.1, 1.1, NaN, Infinity, '0.9']) assert.throws(() => checkDeepContacts({ alpha } as never, 'World.create'), /World\.create: deepContacts\.alpha must be a number in \[0, 1\]/, String(alpha));
  for (const depth of [-0.01, NaN, Infinity, 1e39]) assert.throws(() => checkDeepContacts({ alpha: 0.9, depth } as never, 'World.create'), /deepContacts\.depth must be a finite number >= 0/, String(depth));
  for (const speed of [0, -1, NaN, Infinity]) assert.throws(() => checkDeepContacts({ speed } as never, 'World.create'), /deepContacts\.speed must be a finite number > 0/, String(speed));
  assert.throws(() => checkDeepContacts(1 as never, 'World.create'), /deepContacts must be an object/);
});

/** A floor, two boxes hinged, a cloth and two steps: the modules compiled. */
async function scene(extra: Partial<WorldOptions>) {
  const f = fakeDevice(8);
  const world = await World.create({ device: f.device, maxBodies: 8, maxParticles: 64, ...extra });
  world.addBox({ size: [10, 1, 10], position: [0, -0.5, 0], fixed: true });
  const a = world.addBox({ size: [0.2, 0.2, 0.2], position: [0, 2, 0] })!;
  world.addCloth(new THREE.PlaneGeometry(1, 1, 3, 3), { matrix: new THREE.Matrix4().makeTranslation(0, 1, 0).multiply(new THREE.Matrix4().makeRotationX(-Math.PI / 2)) });
  world.step();
  const b = world.addBox({ size: [0.2, 0.2, 0.2], position: [0.3, 2, 0] })!;
  world.addJoint(a, b, { type: 'hinge', axisA: [0, 0, 1] });
  world.step();
  world.destroy();
  return f.log.filter((l) => l.startsWith('module ')).map((l) => l.slice(7));
}

test('a World without deepContacts compiles none of it; with it, every module holding evalContact carries it', async () => {
  const off = await scene({});
  assert.ok(off.every((code) => !code.includes('DEEP_DEPTH')));
  const on = await scene({ deepContacts: { alpha: 0.9, depth: 0.05, speed: 1 } });
  const evals = on.filter((code) => code.includes('fn evalContact('));
  // The solve module, the particle primal, and the hinge recompile's solve module
  assert.ok(evals.length >= 3, `${evals.length} modules with evalContact`);
  assert.ok(evals.some((code) => code.includes('fn primalParticles(')), 'the particle primal');
  assert.ok(evals.some((code) => code.includes('fn warmStartHinge(')), 'the hinge recompile');
  assert.ok(evals.every((code) => code.includes('const DEEP_ALPHA: f32 = 0.8999999761581421;') && code.includes('const DEEP_DEPTH: f32 = 0.05000000074505806;') && code.includes('const DEPENETRATION_SPEED: f32 = 1.0;')));
  assert.equal(on.length, off.length, 'the same modules, rewritten');
});

test('World.create refuses a deepContacts out of range', async () => {
  const f = fakeDevice(8);
  await assert.rejects(World.create({ device: f.device, maxBodies: 4, deepContacts: { alpha: 2 } }), /World\.create: deepContacts\.alpha must be a number in \[0, 1\]/);
  await assert.rejects(World.create({ device: f.device, maxBodies: 4, deepContacts: { speed: 0 } }), /deepContacts\.speed must be a finite number > 0/);
  // The row divides by 1 - alpha: a step at alpha above 0.999 is refused, before anything of it is written
  const world = await World.create({ device: f.device, maxBodies: 4, deepContacts: { alpha: 0.9 } });
  world.solver.params.alpha = 0.9995;
  assert.throws(() => world.step(), /deepContacts needs alpha at most 0\.999/);
  world.solver.params.alpha = 0.99;
  world.step();
  world.destroy();
});
