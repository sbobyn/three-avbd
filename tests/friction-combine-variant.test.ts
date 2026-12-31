// frictionCombine (STE-3288, src/avbd3d/gpu/wgsl-friction-combine.ts, World `frictionCombine`) as text on a recording
// fake device (no GPU, no shader compilation):
//   - every place a GPU source file combines two friction coefficients is one the rewrite finds (so a new site cannot
//     be missed silently), and 'geometric' returns each module itself;
//   - a World without the option, or with 'geometric', compiles the same modules. Apart from the rigid clash fix, the
//     hashes of both scenes' module text were taken from origin/main at 630c33d (2026-12-10) before this change;
//   - with a rule, the same modules with only the combine rewritten (undoing it gives the default's), no layout
//     changes, in a box scene and in one with a heightfield, a static mesh and compounds (the geometry path);
//   - what the option refuses.
// GPU behaviour: tests-gpu/friction-combine.gpu.test.ts.

import { beforeProjection } from './helpers/contact-text.ts';
import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { readdirSync, readFileSync } from 'node:fs';
import { test } from 'node:test';
import { contactsWGSL } from '../src/avbd3d/gpu/wgsl-collision.ts';
import { FRICTION_SQRT, frictionCombineWGSL } from '../src/avbd3d/gpu/wgsl-friction-combine.ts';
import { makeGeometryContactsWGSL } from '../src/avbd3d/gpu/wgsl-geometry.ts';
import { meshContactsWGSL } from '../src/avbd3d/gpu/wgsl-mesh-contact.ts';
import { GpuSolver3D } from '../src/avbd3d/gpu/solver.ts';
import { FRICTION_COMBINE_RULES, type FrictionCombine } from '../src/avbd3d/ref/friction-combine.ts';
import { Solver } from '../src/avbd3d/ref/solver.ts';
import { World, type WorldOptions } from '../src/lib/world.ts';
import { CLASH_PARALLEL_REWRITE } from '../src/avbd3d/gpu/wgsl-clash-parallel.ts';
import { fakeDevice } from './helpers/fake-gpu-log.ts';
import { INDIRECT } from './helpers/dispatch.ts';

/**
 * sha256 of each scene's modules joined by NUL, a default World on origin/main at 630c33d (14 and 23 modules). geometryScene
 * retaken 2026-12-30: a mesh face the centre is beside does not push (STE-4416); was 5e3d6421...
 */
// STE-4444, 2026-12-31. geometryScene with the shape origin for carried points. At aee7da8b: 5ea90184, 327a6100: 7b64080f.
// Before storing the gap at 71731ee7: 8a0b97dd.
// Before the projection split at eb97b219: 378f1850a4be6e75.
// Previous at 7923f257 in test order: aed92111.
const MAIN = { boxScene: '67a5f4d4c87a5ebaf6d71c21cc69f9b580135a48c43f35a93b0ac34cf2c139f4', geometryScene: 'c6240234104fe86eaa8d3aa424f9f0802461fa51f5371769503c629356b07ac0' }; // until 2026-12-30 (STE-3003, scan pipelines once per device): 69680ba82e35288c0816bf2f3a827ef5a513c6ff115c2e65b0da645d38ba4560 and c83ebc6d924ab254ace19936490e805a60cdddb8a88d5541fc646781314a982a
const GPU_DIR = new URL('../src/avbd3d/gpu/', import.meta.url);
const RULES = FRICTION_COMBINE_RULES.filter((r) => r !== 'geometric') as Exclude<FrictionCombine, 'geometric'>[];
/** Each rule's expression's opening, as the rewrite writes it. */
const OPENINGS = { min: 'min(bodies[', max: 'max(bodies[', average: '(0.5 * (bodies[', multiply: '(bodies[' };

/** A module rewritten by `rule` with each of its expressions turned back into sqrt(X * Y). */
function undo(code: string, rule: Exclude<FrictionCombine, 'geometric'>): string {
  const op = String.raw`bodies\[[A-Za-z0-9_.]+\]\.pos\.w|[A-Z]\.friction`;
  const pattern = { min: String.raw`min\((${op}), (${op})\)`, max: String.raw`max\((${op}), (${op})\)`, average: String.raw`\(0\.5 \* \((${op}) \+ (${op})\)\)`, multiply: String.raw`\((${op}) \* (${op})\)` }[rule];
  return code.replace(new RegExp(pattern, 'g'), 'sqrt($1 * $2)');
}

test('every friction combine in the GPU sources is a site the rewrite finds', () => {
  // Any sqrt whose argument multiplies a body's friction (pos.w) or a part's (.friction): the sites (STE-3288 audit,
  // 2026-12-10): the narrowphase, capsule/sphere/polytope/compound geometry contacts, compound SAT, the mesh contact
  // stage (two), the SDF bridge and release-sliding-anchors' cone test
  const broad = /sqrt\(\s*[^;]*?(?:pos\.w|\.friction)\s*\*[^;]*?\)/g;
  let sites = 0;
  for (const name of readdirSync(GPU_DIR).filter((f) => f.endsWith('.ts'))) {
    const text = readFileSync(new URL(name, GPU_DIR), 'utf8').replace(/\s+'\s*\+\s*'/g, '');
    for (const m of text.matchAll(broad)) {
      if (m[0].includes('FRICTION_SQRT')) continue;
      assert.match(m[0], new RegExp(FRICTION_SQRT.source), `${name}: ${m[0]}`);
      sites++;
    }
  }
  assert.ok(sites >= 12, `sites found: ${sites}`);
});

test("'geometric' returns each module itself; a rule replaces each combine and nothing else", () => {
  const modules = [contactsWGSL, makeGeometryContactsWGSL(true, true, true, true, true, true, true), meshContactsWGSL(0.1, 'relative')];
  for (const code of modules) {
    assert.equal(frictionCombineWGSL(code, 'geometric'), code);
    const n = [...code.matchAll(FRICTION_SQRT)].length;
    assert.ok(n >= 1, 'combines friction');
    for (const rule of RULES) {
      const out = frictionCombineWGSL(code, rule);
      assert.equal([...out.matchAll(FRICTION_SQRT)].length, 0, `${rule}: no geometric mean left`);
      assert.equal(undo(out, rule), code, `${rule}: only the combine changed`);
    }
  }
  assert.ok(frictionCombineWGSL(contactsWGSL, 'min').includes('min(bodies[a].pos.w, bodies[b].pos.w)'));
  assert.ok(frictionCombineWGSL(contactsWGSL, 'average').includes('(0.5 * (bodies[a].pos.w + bodies[b].pos.w))'));
  assert.ok(frictionCombineWGSL(contactsWGSL, 'multiply').includes('(bodies[a].pos.w * bodies[b].pos.w)'));
});

async function boxScene(extra: Partial<WorldOptions>) {
  const f = fakeDevice(8);
  const world = await World.create({ device: f.device, maxBodies: 8, ...extra });
  world.addBox({ size: [10, 1, 10], position: [0, -0.5, 0], fixed: true });
  world.addBox({ size: [1, 1, 1], position: [0, 0.5, 0] });
  world.addSphere({ radius: 0.3, position: [2, 0.3, 0] });
  world.step();
  world.step();
  world.destroy();
  return { modules: f.log.filter((l) => l.startsWith('module ')).map((l) => l.slice(7)), layouts: f.layouts };
}

async function geometryScene(extra: Partial<WorldOptions>) {
  const f = fakeDevice(8);
  const world = await World.create({ device: f.device, maxBodies: 8, ...extra });
  world.addHeightfield({ heights: new Float32Array(9 * 9), rows: 9, columns: 9, size: [8, 8], position: [-6, 0, 0] });
  world.addStaticMesh({ positions: [0, 0, -4, 0, 0, 4, 8, 0, -4, 8, 0, 4], indices: [0, 1, 2, 2, 1, 3] }, { position: [2, 0, 0] });
  world.addBox({ size: [0.3, 0.3, 0.3], position: [-6, 0.15, 0], velocity: [2, 0, 0] });
  world.addCapsule({ radius: 0.15, halfLength: 0.2, position: [6, 0.15, 0] });
  const parts = [{ shape: 'box' as const, size: [0.6, 0.2, 0.2] as [number, number, number], position: [0, 0, 0] as [number, number, number] }, { shape: 'box' as const, size: [0.2, 0.4, 0.2] as [number, number, number], position: [-0.2, 0.3, 0] as [number, number, number] }];
  world.addCompound({ parts, position: [-5, 0.11, 2] });
  world.addCompound({ parts, position: [-5, 0.11, 2.8] });
  world.step();
  world.step();
  world.destroy();
  return { modules: f.log.filter((l) => l.startsWith('module ')).map((l) => l.slice(7)), layouts: f.layouts };
}

test("a World without the option or with 'geometric' compiles the same modules; with a rule, only the combines differ", async () => {
  for (const scene of [boxScene, geometryScene]) {
    const off = await scene(INDIRECT);
    // Keep the original fingerprints by reversing only STE-3768's two rigid solver edits.
    const { bounded, to, owner, chunks } = CLASH_PARALLEL_REWRITE;
    assert.ok(off.modules.some(code => code.includes(bounded) && code.includes(owner)));
    const prior = off.modules.map(code => code.replace(bounded, to).replace(owner, chunks));
    assert.equal(createHash('sha256').update(prior.map(beforeProjection).join('\0')).digest('hex'), MAIN[scene.name as keyof typeof MAIN], `${scene.name}: no unrelated changes to the pinned modules`);
    assert.deepEqual((await scene({ ...INDIRECT, frictionCombine: 'geometric' })).modules, off.modules, `${scene.name}: 'geometric' is the default, byte for byte`);
    assert.ok(off.modules.some((code) => FRICTION_SQRT.test(code)), `${scene.name}: the default combines by the geometric mean`);
    FRICTION_SQRT.lastIndex = 0;
    for (const rule of RULES) {
      const on = await scene({ ...INDIRECT, frictionCombine: rule });
      assert.equal(on.modules.length, off.modules.length, `${scene.name} ${rule}: as many modules`);
      assert.ok(on.modules.every((code) => [...code.matchAll(FRICTION_SQRT)].length === 0), `${scene.name} ${rule}: every combine rewritten`);
      assert.ok(on.modules.some((code) => code.includes(OPENINGS[rule])), `${scene.name} ${rule}: the rule's expression is compiled`);
      assert.deepEqual(on.modules.map((code) => undo(code, rule)), off.modules, `${scene.name} ${rule}: every module otherwise the default's`);
      assert.deepEqual(on.layouts, off.layouts, `${scene.name} ${rule}: no layout changes`);
    }
  }
});

test('frictionCombine refuses an unknown rule and a custom contacts module; the reference defaults to geometric', async () => {
  const f = fakeDevice(8);
  for (const bad of ['mean', 1, null, 'Min']) {
    await assert.rejects(World.create({ device: f.device, maxBodies: 4, frictionCombine: bad as never }), /World\.create: frictionCombine must be one of/, String(bad));
  }
  assert.throws(() => new GpuSolver3D(f.device, new Solver(), { frictionCombine: 'min', shaders: { contacts: contactsWGSL } }), /frictionCombine needs the built-in contact shaders/);
  assert.throws(() => new GpuSolver3D(f.device, new Solver(), { frictionCombine: 'median' as never }), /GpuSolver3D: frictionCombine must be one of/);
  assert.doesNotThrow(() => new GpuSolver3D(f.device, new Solver(), { frictionCombine: 'geometric', shaders: { contacts: contactsWGSL } }), 'the default with a custom module');
  assert.equal(new Solver().frictionCombine, 'geometric');
});
