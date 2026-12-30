// The hull shaders as FXC gets them (STE-4419, 2026-12-30; src/avbd3d/gpu/wgsl-fxc.ts). Text only: what the rewritten
// shaders compute is compared on a GPU by tests-gpu/fxc-shaders.gpu.test.ts.
import assert from 'node:assert/strict';
import { test } from 'node:test';
import { fxcWGSL, usesFxc } from '../src/avbd3d/gpu/wgsl-fxc.ts';
import { makeContactsWGSL, makeCapsuleContactsWGSL, makeParticleContactsWGSL } from '../src/avbd3d/gpu/wgsl-collision.ts';
import { makeGeometryContactsWGSL } from '../src/avbd3d/gpu/wgsl-geometry.ts';

const modules: Record<string, string> = {
  contacts: makeContactsWGSL(true),
  'contacts, sensors and particles': makeParticleContactsWGSL(true, true, false),
  'contacts, capsules': makeCapsuleContactsWGSL(true, false, false, false),
  'mesh contacts of hulls': makeGeometryContactsWGSL(false, false, true, true),
  'compounds with hulls': makeGeometryContactsWGSL(true, false, false, false, true, false, true),
  'compounds with hulls, on meshes': makeGeometryContactsWGSL(true, true, true, true, true, true, true),
};
const calls = (code: string, helper: string): number =>
  code.split(`${helper}(`).length - 1 - (code.includes(`fn ${helper}(`) ? 1 : 0);

test('off, or without hulls, a module is as written', () => {
  for (const [name, code] of Object.entries(modules)) assert.equal(fxcWGSL(code, false), code, name);
  const boxes = makeContactsWGSL(false);
  assert.equal(fxcWGSL(boxes, true), boxes);
});

test('each large hull helper is called from one place', () => {
  for (const [name, code] of Object.entries(modules)) {
    const out = fxcWGSL(code, true);
    assert.equal(out !== code, code.includes('fn hullFaceContact('), name);
    for (const helper of ['hullFaceContact', 'sphereHull', 'collidePoly']) assert.ok(calls(out, helper) <= 1, `${name}: ${helper} called ${calls(out, helper)} times`);
    assert.equal(calls(out, 'clipHull'), 0, name);
  }
  assert.ok(calls(modules.contacts, 'hullFaceContact') > 1, 'the shader as written calls it more than once');
});

test('a hull helper that has changed is refused, not left out', () => {
  assert.throws(() => fxcWGSL(modules.contacts.replace('return hullFaceContact(A, B, true, fa.face);', 'return hullFaceContact(A, B, true, fa.face) ;'), true), /collidePoly.*update/);
});

test('used for Dawn in Node on Windows alone', () => {
  const device = { adapterInfo: {} } as unknown as GPUDevice;
  const platform = Object.getOwnPropertyDescriptor(process, 'platform')!;
  const on = (value: string): void => { Object.defineProperty(process, 'platform', { ...platform, value }); };
  try {
    on('win32');
    assert.equal(usesFxc(device), true);
    assert.equal(usesFxc({} as GPUDevice), false, 'a stand-in for a device');
    for (const other of ['darwin', 'linux']) { on(other); assert.equal(usesFxc(device), false, other); }
  } finally {
    Object.defineProperty(process, 'platform', platform);
  }
});
