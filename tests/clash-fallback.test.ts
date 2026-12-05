// clashFallback 'chunks' (STE-3768, src/avbd3d/gpu/wgsl-clash-chunks.ts), host side, on a recording fake device (no
// GPU). Bound 1: absent, every module, buffer, write and dispatch is exactly the default's (the variants return their
// input unchanged). On, the only differences are the four named variants (topology, solve primal, particle primal,
// the args kernel's two launches) and the colour buffer's size (one bit per body slot more); no module's declared
// type for the colour buffer changes, every binding count stays, and the args buffer stays ARGS_WORDS + 3 words (plus
// a particle solver's triples). Plus the refusals and the validation.

import assert from 'node:assert/strict';
import { test } from 'node:test';
import { colorGroups } from '../src/avbd3d/gpu/buffer-descriptor.ts';
import { GpuSolver3D } from '../src/avbd3d/gpu/solver.ts';
import { clashChunkWords, clashChunksParticleArgs, clashChunksParticlesWGSL, clashChunksRigidArgs, clashChunksSolveWGSL, clashChunksTopologyWGSL } from '../src/avbd3d/gpu/wgsl-clash-chunks.ts';
import { solveWGSL } from '../src/avbd3d/gpu/wgsl-solve.ts';
import { particleSolveWGSL } from '../src/avbd3d/gpu/wgsl-particles.ts';
import { fakeDevice } from './helpers/fake-gpu-log.ts';
import { rigidScene, rigidWorld, solverScenarios } from './helpers/sleep-scenarios.ts';

const isTopology = (code: string) => code.includes('fn colorCount(');
const isParticles = (code: string) => code.includes('fn primalParticles(');
const isSolve = (code: string) => code.includes('fn primal(');
const isArgs = (code: string) => code.includes('fn argsColors(');

/** The log a solver with the option makes, from the default's: the named variants and the colour buffer's size. */
function withChunks(plain: string[], particles: boolean): string[] {
  return plain.map((l) => {
    if (l.startsWith('module ')) {
      const code = l.slice('module '.length);
      if (isTopology(code)) return `module ${clashChunksTopologyWGSL(code, true, particles)}`;
      if (isParticles(code)) return `module ${clashChunksParticlesWGSL(code, true)}`;
      if (isSolve(code)) return `module ${clashChunksSolveWGSL(code, true)}`;
      if (isArgs(code)) {
        let out = code.split(clashChunksRigidArgs(false)).join(clashChunksRigidArgs(true));
        if (particles) out = out.split(clashChunksParticleArgs(false)).join(clashChunksParticleArgs(true));
        return `module ${out}`;
      }
      return l;
    }
    const buf = /^buf colours (\d+) (\d+)$/.exec(l);
    if (buf) {
      // The default's bytes: (3 cap + 65 + 64 groups + 1) × 4; the bitmap follows
      const bytes = Number(buf[1]);
      let cap = 0;
      for (let g = 1; !cap && g < 4096; g++) {
        const c = (bytes / 4 - 66 - 64 * g) / 3;
        if (Number.isInteger(c) && colorGroups(c) === g) cap = c;
      }
      assert.ok(cap > 0, 'the default colour buffer');
      return `buf colours ${bytes + clashChunkWords(colorGroups(cap)) * 4} ${buf[2]}`;
    }
    return l;
  });
}
const declarations = (log: string[]) => log.filter((l) => l.startsWith('module ')).map((l) => l.match(/var<storage[^>]*> colou?rs?: [^;]*;/g)?.join(' ') ?? '');

test('clashFallback variants: off, each returns its input unchanged; on, each rewrite matches once', () => {
  const sample = clashChunksTopologyWGSL('x', false, true);
  assert.equal(sample, 'x');
  assert.equal(clashChunksSolveWGSL(solveWGSL, false), solveWGSL);
  assert.equal(clashChunksParticlesWGSL(particleSolveWGSL, false), particleSolveWGSL);
  assert.notEqual(clashChunksSolveWGSL(solveWGSL, true), solveWGSL);
  assert.notEqual(clashChunksParticlesWGSL(particleSolveWGSL, true), particleSolveWGSL);
  // A text the rewrite cannot find fails loudly
  assert.throws(() => clashChunksSolveWGSL('fn other() {}', true), /primal's clashing-colour call 0 times/);
  assert.throws(() => clashChunksParticlesWGSL('fn other() {}', true), /clashing-colour loop 0 times/);
  assert.throws(() => clashChunksTopologyWGSL('fn other() {}', true, false), /no neighbour loop/);
});

test('clashFallback: a solver or World without it is the default exactly; with it, only the named variants and the colour buffer differ', async () => {
  for (const [name, run] of Object.entries(solverScenarios)) {
    const plain = run({});
    assert.deepEqual(run({ clashFallback: undefined }), plain, name);
    const on = run({ clashFallback: 'chunks' });
    const expected = withChunks(plain, name === 'particles');
    assert.equal(on.length, plain.length, `${name}: as many records`);
    for (let i = 0; i < on.length; i++) assert.equal(on[i], expected[i], `${name}: record ${i}`);
    assert.ok(on.some((l, i) => l !== plain[i] && l.startsWith('module ') && isTopology(l)), `${name}: the topology variant`);
    assert.ok(on.some((l, i) => l !== plain[i] && l.startsWith('module ') && isSolve(l)), `${name}: the solve variant`);
    assert.ok(on.some((l, i) => l !== plain[i] && l.startsWith('buf colours')), `${name}: the colour buffer`);
    if (name === 'particles') assert.ok(on.some((l, i) => l !== plain[i] && l.startsWith('module ') && isParticles(l)), `${name}: the particle variant`);
    // No module's declared type for the colour buffer changes; the bind group layouts are the default's
    assert.deepEqual(declarations(on), declarations(plain), `${name}: colour buffer declarations`);
    assert.deepEqual(on.filter((l) => l.startsWith('layout ')), plain.filter((l) => l.startsWith('layout ')), `${name}: layouts`);
    assert.deepEqual(on.filter((l) => l.startsWith('buf indirect args')), plain.filter((l) => l.startsWith('buf indirect args')), `${name}: args buffer`);
  }
  for (const extra of [{}, { sleep: true, dispatch: { directPrimal: false } }] as const) {
    const plain = await rigidWorld(extra);
    assert.deepEqual(await rigidWorld({ ...extra, clashFallback: undefined }), plain);
    assert.deepEqual(await rigidWorld({ ...extra, clashFallback: 'chunks' }), withChunks(plain, false));
  }
});

test('clashFallback: validated, and refused with a custom solve module and with the direct primal', async () => {
  const make = (options: object) => new GpuSolver3D(fakeDevice(8).device, rigidScene(), options);
  for (const bad of ['tail', true, 1, null]) {
    assert.throws(() => make({ clashFallback: bad }), /clashFallback must be 'chunks' or absent/);
    await assert.rejects(rigidWorld({ clashFallback: bad as never }), /clashFallback must be 'chunks' or absent/);
  }
  assert.throws(() => make({ clashFallback: 'chunks', shaders: { solve: solveWGSL } }), /clashFallback needs the built-in solve shaders/);
  assert.throws(() => make({ clashFallback: 'chunks', directPrimal: true }), /not yet built for directPrimal \(pass directPrimal: false\)/);
  // A World with sleep uses the direct primal by default
  await assert.rejects(rigidWorld({ sleep: true, clashFallback: 'chunks' }), /pass dispatch: \{ directPrimal: false \}/);
  await assert.rejects(rigidWorld({ dispatch: { directPrimal: true }, clashFallback: 'chunks' }), /not yet built for the direct primal/);
});
