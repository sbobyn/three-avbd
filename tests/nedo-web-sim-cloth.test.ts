// NeDO-Web-Sim's 10K hanging cloth on our side (examples/nedo-web-sim-cloth-scene.ts, STE-3774), on the CPU: their
// mesh, pins and cotton, and the calibration (scripts/nedo-web-sim-cloth-calibrate.ts) rerun: the scene's CALIBRATED
// values are what it fits today, and the residual it reports stays what docs/FINDINGS.md states. The physics is
// tests-gpu/nedo-web-sim-cloth.gpu.test.ts.

import assert from 'node:assert/strict';
import { test } from 'node:test';
import { ARMS, CALIBRATED, geometry, GRID, THEIRS, WORLD, worldOptions } from '../examples/nedo-web-sim-cloth-scene.ts';
import { clothMasses } from '../examples/nedo-web-sim-meshes.ts';
import { calibrate, COTTON, SIGMA } from '../scripts/nedo-web-sim-cloth-calibrate.ts';

test('their mesh, pins, cotton and step: the cloth is their 10K benchmark cloth', () => {
  assert.deepEqual([GRID.vertexCount, GRID.triangleCount], [10201, 20000]);
  assert.deepEqual([...THEIRS.pins], [0, 100]);
  assert.deepEqual([THEIRS.density, THEIRS.triKe, THEIRS.triKa, THEIRS.edgeKe, THEIRS.friction, THEIRS.dampingRate], [0.2, 10, 20, 3e-4, 0.6, 0.2]);
  assert.deepEqual([COTTON.density, COTTON.triKe, COTTON.triKa, COTTON.edgeKe], [THEIRS.density, THEIRS.triKe, THEIRS.triKa, THEIRS.edgeKe]);
  assert.deepEqual([WORLD.dt, WORLD.iterations], [1 / 300, 5]);
  assert.equal(worldOptions().maxParticles, 10201);
  assert.equal(ARMS.off.thickness, THEIRS.contactRadius);
  // The 'on' arm closes the gaps between vertex spheres at rest: at least 0.36 × the 12 mm spacing
  assert.ok(ARMS.on.thickness >= 0.36 * 0.012);
  const g = geometry();
  assert.deepEqual(g.getAttribute('position').array, GRID.positions);
  assert.deepEqual(g.getIndex()!.array, GRID.triangles);
  assert.ok(Math.abs(clothMasses(GRID, THEIRS.density).reduce((a, b) => a + b, 0) - 0.288) < 1e-6);
});

test('the calibration fits what the scene uses, and its residual is the one stated', () => {
  const c = calibrate();
  assert.ok(Math.abs(SIGMA - 0.2 * 9.81 * 1.2) < 1e-12);
  assert.ok(c.largestResidualN < 1e-9, `solves converged: ${c.largestResidualN}`);
  // Stretch: our strip's strain equals theirs at σ (fitted), the fitted k is the scene's to 0.5%
  const atSigma = c.stretch[1];
  assert.ok(Math.abs(atSigma.ourStrain / atSigma.theirStrain - 1) < 1e-4);
  assert.ok(Math.abs(c.stretchK / CALIBRATED.stretch - 1) < 0.005, `${c.stretchK}`);
  // The fitted k falls as the load rises (their membrane softens), and ours contracts less sideways (ν 1/3 against 0.5)
  const ks = c.stretch.map((r) => r.k);
  assert.ok(ks.every((k, i) => i === 0 || k < ks[i - 1]), `${ks}`);
  for (const r of c.stretch) assert.ok(r.ourLateral > r.theirLateral && r.ourLateral < 0, JSON.stringify(r));
  // Bending: the scene's k is the mean fit to 0.5%; the axes differ by 22% (alternating diagonals)
  assert.ok(Math.abs(c.bendingK / CALIBRATED.bending - 1) < 0.005, `${c.bendingK}`);
  assert.ok(c.bendingAnisotropy > 0.15 && c.bendingAnisotropy < 0.3, `${c.bendingAnisotropy}`);
  assert.ok(Math.abs(c.bendingRatioAtSmallCurvature / c.bend[0].ratio - 1) < 1e-3, 'both quadratic in curvature');
});
