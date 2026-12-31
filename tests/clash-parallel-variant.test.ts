// clashFallback 'parallel' (STE-3768, src/avbd3d/gpu/wgsl-clash-parallel.ts, World `clashFallback`), as text on a
// recording fake device (no GPU, no shader compilation):
//   - every built-in solve module and the particle module hold clashingColor once; the rigid variant also guards
//     workgroup ownership; off, it returns the module itself; a missing anchor throws;
//   - a World with 'serial' compiles none of it, and exactly the modules main compiled
//     (pinned below); with 'parallel', the same modules with the clash policy, rigid workgroup owner and the colours' dispatch
//     arguments changed, in every module that holds them (the solve, particle and direct modules); no layout changes;
//   - what the option refuses.
// GPU behaviour is tests-gpu/clash-parallel.gpu.test.ts.

import { beforeProjection } from './helpers/contact-text.ts';
import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { test } from 'node:test';
import { CLASH_PARALLEL_REWRITE, clashParallelWGSL } from '../src/avbd3d/gpu/wgsl-clash-parallel.ts';
import { makeParticleSolveWGSL } from '../src/avbd3d/gpu/wgsl-particles.ts';
import { sensorProofSolveWGSL, solveBodyAuxWGSL, solveWGSL, solveWGSLFor, type DistanceCode } from '../src/avbd3d/gpu/wgsl-solve.ts';
import { GpuSolver3D } from '../src/avbd3d/gpu/solver.ts';
import { Solver } from '../src/avbd3d/ref/solver.ts';
import { World, type WorldOptions } from '../src/lib/world.ts';
import { fakeDevice } from './helpers/fake-gpu-log.ts';
import { INDIRECT } from './helpers/dispatch.ts';

const count = (code: string, s: string) => code.split(s).length - 1;
const { from: CLASHING, to: NEVER_SERIAL, bounded: BOUNDED, chunks: CHUNKS, owner: OWNER } = CLASH_PARALLEL_REWRITE;
const SERIAL_ARGS = 'setArgs(IA_COLOR + 3u * c, select(n, 64u, clashing));';
const PARALLEL_ARGS = 'setArgs(IA_COLOR + 3u * c, n);';
const SERIAL_PARTICLE_ARGS = 'select(colorThreads(pn), 64u, clashing && pn > 0u));';
const PARALLEL_PARTICLE_ARGS = 'colorThreads(pn));';
const undo = (code: string) => code.replace(NEVER_SERIAL, CLASHING).replace(BOUNDED, CLASHING).replace(OWNER, CHUNKS).replace(PARALLEL_ARGS, SERIAL_ARGS).replace(PARALLEL_PARTICLE_ARGS, SERIAL_PARTICLE_ARGS);

test('every solve and particle module holds clashingColor once; the variant replaces its policy and the rigid workgroup owner', () => {
  const modules: [string, string][] = [['solveWGSL', solveWGSL], ['solveBodyAuxWGSL', solveBodyAuxWGSL], ['sensorProofSolveWGSL', sensorProofSolveWGSL], ['particles', makeParticleSolveWGSL(false)], ['particles, sensors', makeParticleSolveWGSL(true)]];
  for (const distance of ['none', 'particles', 'rigid'] as DistanceCode[]) for (const hinge of [false, true]) for (const sensors of [false, true]) for (const swingTwist of [false, true]) {
    modules.push([`solveWGSLFor ${distance} hinge ${hinge} sensors ${sensors} swingTwist ${swingTwist}`, solveWGSLFor(distance, hinge, sensors, swingTwist)]);
  }
  for (const [name, code] of modules) {
    assert.equal(count(code, CLASHING), 1, name);
    assert.equal(clashParallelWGSL(code, false), code, `${name}: off is the module itself`);
    const v = clashParallelWGSL(code, true);
    const particle = name.startsWith('particles');
    assert.equal(count(v, NEVER_SERIAL), particle ? 1 : 0, name);
    assert.equal(count(v, BOUNDED), particle ? 0 : 1, name);
    assert.equal(count(v, OWNER), particle ? 0 : 1, name);
    assert.equal(count(v, 'C_CLASHING_COLORS +'), particle ? 0 : 1, name);
    assert.equal(undo(v), code, `${name}: nothing else changed`);
  }
  assert.match(BOUNDED, /count <= 256u/);
  assert.throws(() => clashParallelWGSL(solveWGSL.replace(CHUNKS, ''), true), /indirect primal owner/);
  assert.throws(() => clashParallelWGSL('fn main() {}', true), /clashParallelWGSL: the module holds clashingColor 0 times/);
});

/** A floor, a box given a slide and (with a particle region) two joined particles, two steps: what is compiled and bound. */
async function scene(extra: Partial<WorldOptions>) {
  const f = fakeDevice(8);
  // clashFallback: 'serial': this pins the pre-2026-12-06 default (lead's ruling, 2026-12-06, STE-3768)
  const world = await World.create({ clashFallback: 'serial', device: f.device, maxBodies: 8, ...extra });
  world.addBox({ size: [10, 1, 10], position: [0, -0.5, 0], fixed: true });
  world.addBox({ size: [0.3, 0.3, 0.3], position: [0, 0.15, 0], velocity: [2, 0, 0] });
  if (extra.maxParticles) {
    const p = world.addParticles({ positions: [0, 2, 0, 0.5, 2, 0], radius: 0.05 })!;
    world.addDistanceConstraints([[{ set: p, index: 0 }, { set: p, index: 1 }]], { stiffness: 'hard' });
  }
  world.step();
  world.step();
  world.destroy();
  return { modules: f.log.filter((l) => l.startsWith('module ')).map((l) => l.slice(7)), layouts: f.layouts };
}

// INDIRECT and directDual: false keep the encodings these pins were taken on (defaults changed 2026-12-11, STE-3690)
const SCENES: Record<string, Partial<WorldOptions>> = {
  rigid: INDIRECT,
  'rigid, direct primal': { dispatch: { directPrimal: true, directDual: false } },
  particles: { maxParticles: 16, ...INDIRECT },
  'particles, direct primal': { maxParticles: 16, dispatch: { directPrimal: true, directDual: false } },
};

// sha256 over the modules each scene compiles, in order (JSON of the array), taken on main at 3ba2acc (2026-12-05,
// before this option existed) by this file's scene() and hash(). A default World must keep compiling exactly these.
const MAIN_MODULES: Record<string, string> = {
  rigid: '3d3739a8948c60ef2fa575637e61cd5f5369571a8d4349cbb290d81e4f733d4b', // until 2026-12-30 (STE-3003, scan pipelines once per device): 39f06890a4dec27f7ec4b05cd6d691dbcf97c57b2246318ace1e5721163a1da1 // until 2026-12-08 (STE-3773, moving support default): 3d24b27ee76d4b8d8dcb3a12adaccb7669318bcdfb782d915406a94cc6d526dd // until 2026-12-08 (STE-3768, pending colour search): cfe450c8ae07163109f87503dbf11c1ef1896515de674783a7caf289c977a606 // until 2026-12-06 (STE-3768, adjacency sort): 1ed5adf0ee38263a6f6f1fdcff959e9c286c7f80b3d06d7be59802234a3aaec9
  'rigid, direct primal': '73503008e5fcc6a3b2c5445423eeca292c36a82d124172c9c3b346abb32f9999', // until 2026-12-30 (STE-3003, scan pipelines once per device): 0ae70b6a609d0ae0024a2a7cad5f2025dcc23eb1f7f5d7b2608ddb74b77ff946 // until 2026-12-08 (STE-3773, moving support default): a0e2b110e5cfa9e673508856e02448e4c1c3d369e9c874b784ab21cfa302214e // until 2026-12-08 (STE-3768, pending colour search): 2d8f39722c76e384df0ea0d9da38c7d05b75a9a6d0dfbfb19c90d22963e6b923 // until 2026-12-06 (STE-3768, adjacency sort): 08e5d53c59a6457c3350f294762f7fed23883c4defee197882a7aba3296fba25
  particles: 'e3193bc1044ba46ac6384ff51bb2eed1b33a4c74204256d4bb10d6843ebb5697', // until 2026-12-30 (STE-3003, scan pipelines once per device): 22bb92e5ba165168b9fcdaea570ffdfa5be6f44b89c933c4e00b20facc2bc52a // until 2026-12-08 (STE-3773, moving support default): 24ff8f19a45d6eb8c7878a99cb617c7f36c78dbb09c35e4754f626f556ea5b5e // until 2026-12-08 (STE-3768, pending colour search): f3c9a2d7102fb67c114f7a0c19781ef3fc0916e692441437ac11ba872018827f // until 2026-12-06 (STE-3768, adjacency sort): a2d503b7b1f35f84e1346b25c799f8c198d57f14093978ce555d5a8e5bfd1438
  'particles, direct primal': 'ea2d1bceb546c3ec2944f83e00cdad1bcfc7c711c1c7a40bb0821096c618289a', // until 2026-12-30 (STE-3003, scan pipelines once per device): e8fff1216b7ab29571bfbacdb9730428d8eff47d70f1d574afef3af81969bbd2 // until 2026-12-08 (STE-3773, moving support default): 13a27a91f8e65f715412bb8399c38a40cca2efe0c710e0af7f34f5ba0ebb8a52 // until 2026-12-08 (STE-3768, pending colour search): bf416d81de16af8691fa4b01091a8d81ad581dbbe25754b6e13d0a6ba0a7406e // until 2026-12-06 (STE-3768, adjacency sort): 90cd97b3917c42c608bd349fc3e93a2981f3f5c318ee763a2606afaa2408d3ea
};
const hash = (modules: string[]) => createHash('sha256').update(JSON.stringify(modules.map(beforeProjection))).digest('hex');

test("a World without the option compiles main's modules, byte for byte, and none of the variant", async () => {
  for (const [name, extra] of Object.entries(SCENES)) {
    for (const [what, options] of [['absent', extra], ["'serial'", { ...extra, clashFallback: 'serial' as const }]] as const) {
      const off = await scene(options);
      assert.equal(hash(off.modules), MAIN_MODULES[name], `${name}, ${what}: the modules main compiled`);
      assert.ok(off.modules.every((code) => !code.includes(NEVER_SERIAL) && !code.includes(PARALLEL_ARGS) && !code.includes(PARALLEL_PARTICLE_ARGS)), `${name}, ${what}: none of the variant`);
    }
  }
});

test("with 'parallel', the same modules with the clash policy, rigid workgroup owner and the colour arguments changed", async () => {
  for (const [name, extra] of Object.entries(SCENES)) {
    const off = await scene(extra);
    const on = await scene({ ...extra, clashFallback: 'parallel' });
    const holders = off.modules.filter((code) => code.includes(CLASHING)).length;
    assert.ok(holders >= 1, `${name}: some module holds clashingColor`);
    assert.equal(on.modules.filter((code) => code.includes(NEVER_SERIAL) || code.includes(BOUNDED)).length, holders, `${name}: every module holding clashingColor is rewritten`);
    assert.ok(on.modules.every((code) => !code.includes(CLASHING)), `${name}: no module keeps the serial test`);
    assert.equal(on.modules.filter((code) => code.includes(PARALLEL_ARGS)).length, 1, `${name}: the rigid colours' arguments`);
    assert.ok(on.modules.every((code) => !code.includes(SERIAL_ARGS) && !code.includes(SERIAL_PARTICLE_ARGS)), `${name}: no colour launched as one workgroup`);
    assert.equal(on.modules.filter((code) => code.includes(PARALLEL_PARTICLE_ARGS)).length, extra.maxParticles ? 1 : 0, `${name}: the particle colours' arguments`);
    assert.deepEqual(on.modules.map(undo), off.modules, `${name}: every module otherwise the default's`);
    assert.deepEqual(on.layouts, off.layouts, `${name}: no layout changes`);
  }
});

test('clashFallback refuses other values and a custom solve module', async () => {
  const f = fakeDevice(8);
  for (const bad of [true, 'chunks', 'Parallel', null, 1]) {
    await assert.rejects(World.create({ device: f.device, maxBodies: 4, clashFallback: bad as never }), /World\.create: clashFallback must be 'serial' or 'parallel'/, String(bad));
    assert.throws(() => new GpuSolver3D(f.device, new Solver(), { clashFallback: bad as never }), /GpuSolver3D: clashFallback must be 'serial' or 'parallel'/, String(bad));
  }
  assert.throws(() => new GpuSolver3D(f.device, new Solver(), { clashFallback: 'parallel', shaders: { solve: solveWGSL } }), /clashFallback 'parallel' needs the built-in solve shaders/);
  const serial = new GpuSolver3D(f.device, new Solver(), { clashFallback: 'serial', shaders: { solve: solveWGSL } });
  assert.equal(serial.clashFallback, 'serial');
  serial.destroy();
});
