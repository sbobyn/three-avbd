// `ccdSkipQuiet` (STE-3760, 2026-12-11, src/avbd3d/gpu/wgsl-ccd-gate.ts, GpuSolverOptions and WorldOptions) on a
// recording fake device (no GPU, no shader compilation). Bounds fixed before the first run (2026-12-11); the GPU bounds
// are tests-gpu/ccd-skip-quiet.gpu.test.ts:
//   - off or absent, a World compiles the same modules in the same order as one without the option, with `ccd` on and
//     off; on with `ccd` off, the same too (nothing is compiled for it until CCD's variants are);
//   - on with `ccd`, every module is one of: a module `ccd` alone compiles, unchanged (not a CCD variant); a CCD
//     variant `ccd` alone compiles, through ccdGateWGSL; or a plain twin, which with its gate line and appended gate
//     function taken out is a module a World without `ccd` compiles for the same scene. At least the broadphase, the
//     contacts and the geometry module have a twin;
//   - a non-boolean is refused.
// No module-text hash is pinned in this file: every check is of text against text made in the same run.

import assert from 'node:assert/strict';
import { test } from 'node:test';
import { ccdGateWGSL, isCcdModule } from '../src/avbd3d/gpu/wgsl-ccd-gate.ts';
import { GpuSolver3D } from '../src/avbd3d/gpu/solver.ts';
import { Solver } from '../src/avbd3d/ref/solver.ts';
import { World, type WorldOptions } from '../src/lib/world.ts';
import { fakeDevice } from './helpers/fake-gpu-log.ts';
import { gridMesh } from './helpers/meshes.ts';

/** Every module a World compiles over three steps: a floor, a static mesh, a capsule thrown at it, a brick dropped on a brick. */
async function modules(extra: Partial<WorldOptions>): Promise<string[]> {
  const f = fakeDevice(8);
  const world = await World.create({ device: f.device, maxBodies: 8, ...extra });
  world.addBox({ size: [10, 1, 10], position: [0, -0.5, 0], fixed: true });
  world.addStaticMesh(gridMesh(2, 2, 1), { position: [4, 0, 0] });
  world.addCapsule({ radius: 0.2, halfLength: 0.3, position: [4, 1, 0], velocity: [0, -30, 0] });
  world.addBox({ size: [1, 0.5, 1], position: [0, 0.24, 0] });
  world.addBox({ size: [1, 0.5, 1], position: [0, 1.5, 0], velocity: [0, -10, 0] });
  for (let k = 0; k < 3; k++) world.step();
  world.destroy();
  return f.log.filter((l) => l.startsWith('module ')).map((l) => l.slice('module '.length));
}

const TWIN_LINE = /  if \(ccdGateOn\(\)\) \{ return; \} \/\/ ccdSkipQuiet: a plain step only\n/g;
const GATE_HEAD = '\n// ccdSkipQuiet (STE-3760, ./wgsl-ccd-gate.ts): whether this step runs CCD\'s kernels\n';
const isTwin = (m: string) => TWIN_LINE.test(m) && ((TWIN_LINE.lastIndex = 0), true);
const untwin = (m: string) => m.slice(0, m.lastIndexOf(GATE_HEAD)).replace(TWIN_LINE, '');

test('off or absent, and on with ccd off, a World compiles what it did', async () => {
  const warn = console.warn;
  console.warn = () => {};
  try {
    for (const ccd of [{}, { ccd: true }] as Partial<WorldOptions>[]) {
      const base = await modules(ccd);
      assert.deepEqual(await modules({ ...ccd, ccdSkipQuiet: false }), base);
    }
    assert.deepEqual(await modules({ ccdSkipQuiet: true }), await modules({}));
  } finally {
    console.warn = warn;
  }
});

test('on with ccd: the CCD variants gated, the rest unchanged, and plain twins of the gated modules', async () => {
  const warn = console.warn;
  console.warn = () => {};
  try {
    const off = new Set(await modules({}));
    const ccd = await modules({ ccd: true });
    const gated = new Set(ccd.map((m) => (isCcdModule(m) ? ccdGateWGSL(m, false) : m)));
    const on = await modules({ ccd: true, ccdSkipQuiet: true });
    let twins = 0, variants = 0;
    const kinds = new Set<string>();
    for (const m of on) {
      if (isTwin(m)) {
        twins++;
        assert.ok(off.has(untwin(m)), 'a twin is a module a World without ccd compiles, with its gate');
        for (const k of ['findPairs', 'narrowphase', 'geometryContacts']) if (m.includes(`fn ${k}(`)) kinds.add(k);
        continue;
      }
      if (isCcdModule(m)) variants++;
      assert.ok(gated.has(m), 'every other module is ccd\'s own, a CCD variant through the gate');
    }
    assert.ok(variants >= 3 && twins >= 3, `variants ${variants}, twins ${twins}`);
    assert.deepEqual([...kinds].sort(), ['findPairs', 'geometryContacts', 'narrowphase']);
    // Every module ccd alone compiles is there, gated where it is a variant
    for (const m of gated) assert.ok(on.includes(m), 'a module of ccd alone is missing');
  } finally {
    console.warn = warn;
  }
});

test('a non-boolean is refused', async () => {
  const f = fakeDevice(8);
  await assert.rejects(World.create({ device: f.device, maxBodies: 8, ccdSkipQuiet: 1 as unknown as boolean }), /ccdSkipQuiet must be true or false/);
  assert.throws(() => new GpuSolver3D(f.device, new Solver(), { ccdSkipQuiet: 'yes' as unknown as boolean }), /ccdSkipQuiet must be boolean/);
});
