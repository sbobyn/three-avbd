// The checks behind TetElements.setMaterial and World.addTets (checkTetMaterial, src/lib/world-validation.ts) and
// ParticleSet.friction (checkBodyMaterial), on the CPU, and TET_ATTRIBUTES on the public entry (STE-3658, 2026-12-06).
// The setters themselves run through World in tests-gpu/tet-setters.gpu.test.ts.
import assert from 'node:assert/strict';
import { test } from 'node:test';
import { snhParameters, TET_ATTRIBUTES } from '../src/lib/index.ts';
import { TET_ATTRIBUTES as MESH_ATTRIBUTES } from '../src/lib/mesh.ts';
import { checkRayleighDamping } from '../src/avbd3d/gpu/solver.ts';
import { checkBodyMaterial, checkTetMaterial } from '../src/lib/world-validation.ts';

test('tet material: Young\'s modulus is finite and above 0, Poisson\'s ratio in [0, 0.5), and μ and λ are snhParameters\'', () => {
  assert.deepEqual(checkTetMaterial(1e5, 0.3, snhParameters, 'addTets'), snhParameters(1e5, 0.3));
  assert.deepEqual(checkTetMaterial(2e4, 0, snhParameters, 'TetElements.setMaterial'), snhParameters(2e4, 0));
  assert.deepEqual(checkTetMaterial(1e6, 0.49, snhParameters, 'TetElements.setMaterial'), snhParameters(1e6, 0.49));
  for (const bad of [0, -1, NaN, Infinity, -Infinity, '1e5', null, undefined, {}]) {
    assert.throws(() => checkTetMaterial(bad, 0.3, snhParameters, 'TetElements.setMaterial'), { name: 'RangeError', message: /TetElements\.setMaterial: youngs is finite and above 0 \(Pa\)/ }, String(bad));
  }
  for (const bad of [-0.01, 0.5, 0.6, NaN, Infinity, '0.3', null, undefined]) {
    assert.throws(() => checkTetMaterial(1e5, bad, snhParameters, 'TetElements.setMaterial'), { name: 'RangeError', message: /TetElements\.setMaterial: poisson is in \[0, 0\.5\)/ }, String(bad));
  }
  // The messages addTets gave before the check was shared
  assert.throws(() => checkTetMaterial(0, 0.3, snhParameters, 'addTets'), /^RangeError: addTets: youngs is finite and above 0 \(Pa\), not 0$/);
  assert.throws(() => checkTetMaterial(1e5, 0.5, snhParameters, 'addTets'), /^RangeError: addTets: poisson is in \[0, 0\.5\), not 0\.5$/);
});

test('tet material: μ and λ must be finite and above 0 as f32', () => {
  // A modulus finite in f64 whose λ overflows f32 near ν = 0.5, and one whose μ underflows it
  assert.throws(() => checkTetMaterial(1e38, 0.4999, snhParameters, 'TetElements.setMaterial'), /the energy's λ .* is not finite and above 0 as f32/);
  assert.throws(() => checkTetMaterial(1e-46, 0.3, snhParameters, 'TetElements.setMaterial'), /the energy's μ .* is not finite and above 0 as f32/);
  assert.throws(() => checkTetMaterial(1, 0.3, () => ({ mu: 1, lambda: NaN }), 'x'), /x: the energy's λ/);
});

test('tet damping and particle friction: finite and at least 0', () => {
  for (const ok of [0, 0.002, 1]) checkRayleighDamping(ok, 'TetElements.setMaterial');
  for (const bad of [-1e-3, NaN, Infinity, 1e39, '0.002', null]) assert.throws(() => checkRayleighDamping(bad, 'TetElements.setMaterial'), /TetElements\.setMaterial: damping is a finite time of at least 0 s/, String(bad));
  for (const ok of [0, 0.5, 2]) checkBodyMaterial({ friction: ok }, 'ParticleSet.friction');
  for (const bad of [-0.1, NaN, Infinity, null, '0.5']) assert.throws(() => checkBodyMaterial({ friction: bad as number }, 'ParticleSet.friction'), /ParticleSet\.friction/, String(bad));
});

test('TET_ATTRIBUTES is on the public entry: the attribute names a TetMesh\'s geometry carries', () => {
  assert.equal(TET_ATTRIBUTES, MESH_ATTRIBUTES);
  assert.deepEqual(TET_ATTRIBUTES, { slot: 'tetSlot', ring0: 'tetRing0', ring1: 'tetRing1' });
  assert.ok(Object.isFrozen(TET_ATTRIBUTES));
});
