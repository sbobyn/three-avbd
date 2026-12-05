// GpuSolver3D.patchBody's options form (2026-12-05, STE-3757; solver.ts PatchBodyOptions; docs/API.md "The
// step-start pose"): `{ mass, freshContacts, writeStart }` names the positional `fixed`, `marker` and `writeStart`.
// Headless Dawn.
//
// Bounds, stated before the first run (the design note the lead approved 2026-12-05):
//   For each of the 8 combinations of the three flags, with the fields {position, rotation}, {velocity} and {} (24
//   cases, one body each), the body records after the options form are the same byte for byte as after the
//   positional form, and again after one step of each solver (stated here as well: the patch's other effects, mass,
//   radii and colour, reach the step).
//   `{}` and an undefined fourth argument each give what passing none gives, byte for byte (each field set).
//   A fourth argument of null or a number throws a TypeError naming GpuSolver3D.patchBody, and writes nothing.
//   Every existing test passes unchanged (the gate; no positional call is changed).

import assert from 'node:assert/strict';
import { GpuSolver3D } from '../src/avbd3d/gpu/solver.ts';
import type { BodyField } from '../src/avbd3d/gpu/layout.ts';
import { Rigid } from '../src/avbd3d/ref/body.ts';
import { Solver } from '../src/avbd3d/ref/solver.ts';
import { axisAngle } from '../tests/helpers/compounds.ts';
import { gpuTest } from './device.ts';

const SETS: ReadonlySet<BodyField>[] = [new Set(['position', 'rotation']), new Set(['velocity']), new Set()];
const COMBOS = [0, 1, 2, 3, 4, 5, 6, 7].map((k) => ({ fixed: (k & 1) !== 0, marker: (k & 2) !== 0, writeStart: (k & 4) !== 0 }));
/** 24 cases, then 3 for `{}` and 3 for undefined. */
const BODIES = COMBOS.length * SETS.length + 2 * SETS.length;

function solver(device: GPUDevice): GpuSolver3D {
  const ref = new Solver();
  new Rigid(ref, [40, 40, 1], 0, 0.5, [0, 0, -0.5]);
  for (let k = 0; k < BODIES; k++) new Rigid(ref, [0.3, 0.3, 0.3], 1, 0.5, [(k % 6) * 1.2 - 3, Math.floor(k / 6) * 1.2 - 3, 0.6], [0.1, 0, 0]);
  return new GpuSolver3D(device, ref, { spatialSort: false });
}

/** The body a case writes: moved, turned, faster and twice as dense. */
function replacement(k: number): Rigid {
  const r = new Rigid(new Solver(), [0.3, 0.3, 0.3], 2, 0.5, [(k % 6) * 1.2 - 3 + 0.05, Math.floor(k / 6) * 1.2 - 3, 0.7], [0.4, 0.2, 0]);
  r.positionAng.set(axisAngle([0, 0, 1], 0.3));
  r.velocityAng.set([0, 0, 0.5]);
  return r;
}

const words = (r: Float32Array) => new Uint32Array(r.buffer, r.byteOffset, r.length);

gpuTest('patchBody options form: the same records as the positional form, byte for byte', async (device) => {
  const positional = solver(device);
  const named = solver(device);
  try {
    for (let s = 0; s < 3; s++) { positional.step(); named.step(); }
    assert.deepEqual(words(await named.readBodies()), words(await positional.readBodies()), 'the two solvers agree before any patch');
    let k = 0;
    for (const fields of SETS) {
      for (const c of COMBOS) {
        const slot = 1 + k;
        positional.patchBody(slot, fields, replacement(k), c.fixed, c.marker, c.writeStart);
        named.patchBody(slot, fields, replacement(k), { mass: c.fixed, freshContacts: c.marker, writeStart: c.writeStart });
        k++;
      }
    }
    for (const fields of SETS) {
      const slot = 1 + k;
      positional.patchBody(slot, fields, replacement(k));
      named.patchBody(slot, fields, replacement(k), {});
      k++;
    }
    for (const fields of SETS) {
      const slot = 1 + k;
      positional.patchBody(slot, fields, replacement(k));
      named.patchBody(slot, fields, replacement(k), undefined);
      k++;
    }
    assert.deepEqual(words(await named.readBodies()), words(await positional.readBodies()), 'after the patches');
    positional.step();
    named.step();
    assert.deepEqual(words(await named.readBodies()), words(await positional.readBodies()), 'after one step');

    // Neither an object nor a boolean
    const before = words(await named.readBodies()).slice();
    for (const bad of [null, 3]) {
      assert.throws(() => named.patchBody(1, SETS[0], replacement(0), bad as never), (e: Error) => e instanceof TypeError && /GpuSolver3D\.patchBody/.test(e.message), String(bad));
    }
    assert.deepEqual(words(await named.readBodies()), before, 'a refused patch writes nothing');
  } finally {
    positional.destroy();
    named.destroy();
  }
});
