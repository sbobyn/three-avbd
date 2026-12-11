// Position precision (2026-12-04, docs/API.md "Position precision") on a recording fake device (the pattern of
// tests/body-frame-inertia-variant.test.ts; no GPU, no shader compilation):
//   - without the option every built-in solve and particle module is returned unchanged (the default's
//     fingerprints are pinned there, in tests/body-frame-inertia-variant.test.ts, and are not touched here);
//   - with it, a World's log differs from the default's in solve and particle module texts only (no buffer,
//     write, layout, binding, pipeline or dispatch added), and every such module holds the variant;
//   - each rewrite fails loudly if the line it replaces moved; what the option refuses;
//   - absent, the option turns 'compensated' on with the first bending element (lead decision, 2026-12-04), at
//     construction from a reference or at the World's first addCloth/addBending; 'f32' opts out.
// GPU behaviour is in tests-gpu/position-precision.gpu.test.ts.

import assert from 'node:assert/strict';
import { test } from 'node:test';
import * as THREE from 'three/webgpu';
import { GpuSolver3D } from '../src/avbd3d/gpu/solver.ts';
import { bendParticlesWGSL, bendSolveWGSL } from '../src/avbd3d/gpu/wgsl-bending.ts';
import { makeParticleSolveWGSL } from '../src/avbd3d/gpu/wgsl-particles.ts';
import { positionPrecisionParticlesWGSL, positionPrecisionWGSL } from '../src/avbd3d/gpu/wgsl-position-precision.ts';
import { DIRECT_PRIMAL_WGSL, nativeSensorSolveWGSL, sensorProofSolveWGSL, solveBodyAuxWGSL, solveWGSL, solveWGSLFor } from '../src/avbd3d/gpu/wgsl-solve.ts';
import { stabilityParticlesWGSL, stabilityWGSL } from '../src/avbd3d/gpu/wgsl-stability.ts';
import { Particle, Rigid } from '../src/avbd3d/ref/body.ts';
import { QuadraticBending } from '../src/avbd3d/ref/bending.ts';
import { Solver } from '../src/avbd3d/ref/solver.ts';
import { World, type WorldOptions } from '../src/lib/world.ts';
import { INDIRECT } from './helpers/dispatch.ts';

type Any = any; // eslint-disable-line @typescript-eslint/no-explicit-any

const g = globalThis as Any;
g.GPUBufferUsage ??= { MAP_READ: 1, MAP_WRITE: 2, COPY_SRC: 4, COPY_DST: 8, INDEX: 16, VERTEX: 32, UNIFORM: 64, STORAGE: 128, INDIRECT: 256, QUERY_RESOLVE: 512 };
g.GPUShaderStage ??= { VERTEX: 1, FRAGMENT: 2, COMPUTE: 4 };
g.GPUMapMode ??= { READ: 1, WRITE: 2 };

const LIMITS = { maxBufferSize: 2 ** 30, maxStorageBufferBindingSize: 2 ** 30, maxComputeWorkgroupsPerDimension: 65535, minUniformBufferOffsetAlignment: 256, maxUniformBufferBindingSize: 65536 };

/** Logs every buffer, write, module, layout, pipeline, bind group, clear and dispatch. */
function fakeDevice(storage = 8) {
  const log: string[] = [];
  const modules: string[] = [];
  const pass = {
    setPipeline: (p: Any) => log.push(`pipe ${p.entryPoint}`),
    setBindGroup: (i: number) => log.push(`group ${i}`),
    dispatchWorkgroups: (x: number, y?: number) => log.push(`d ${x}${y === undefined ? '' : ` ${y}`}`),
    dispatchWorkgroupsIndirect: (_b: unknown, o: number) => log.push(`i ${o}`),
    writeTimestamp() {},
    end() {},
  };
  const device: Any = {
    limits: { maxStorageBuffersPerShaderStage: storage, ...LIMITS },
    features: new Set<string>(),
    lost: new Promise(() => undefined),
    queue: {
      writeBuffer(b: Any, off: number, data: Any) {
        log.push(`w ${b.label} @${off} ${ArrayBuffer.isView(data) ? data.byteLength : (data as ArrayBuffer).byteLength}`);
      },
      submit() {},
      onSubmittedWorkDone: () => Promise.resolve(),
    },
    createBuffer(d: GPUBufferDescriptor) {
      log.push(`buf ${d.label} ${d.size} ${d.usage}`);
      return { label: d.label ?? '', size: d.size, usage: d.usage, destroy() {}, getMappedRange: () => new ArrayBuffer(d.size), unmap() {}, mapAsync: () => new Promise(() => undefined) };
    },
    createBindGroupLayout: (d: Any) => (log.push(`layout ${d.label} ${JSON.stringify(d.entries)}`), { label: d.label ?? '', entries: [...d.entries] }),
    createPipelineLayout: (d: Any) => ({ bindGroupLayouts: [...d.bindGroupLayouts] }),
    createShaderModule: (d: Any) => (log.push(`module ${d.code}`), modules.push(d.code), { code: d.code }),
    createComputePipeline: (d: Any) => {
      log.push(`pipeline ${d.label} ${d.compute.entryPoint}`);
      return { label: d.label, entryPoint: d.compute.entryPoint, module: d.compute.module, getBindGroupLayout: () => ({}) };
    },
    createBindGroup: (d: Any) => (log.push(`bind ${d.label ?? ''}`), {}),
    createQuerySet: () => ({ destroy() {} }),
    createCommandEncoder: () => ({
      clearBuffer: (b: Any, o?: number, s?: number) => log.push(`clear ${b.label} ${o} ${s}`),
      copyBufferToBuffer() {},
      resolveQuerySet() {},
      finish: () => ({}),
      beginComputePass: (d: Any) => (log.push(`begin ${d?.label}`), pass),
    }),
    pushErrorScope() {},
    popErrorScope: () => Promise.resolve(null),
  };
  return { device: device as GPUDevice, log, modules };
}

/** A World with boxes, a sphere, joints (one to the world), and particles with bending when asked; stepped. */
async function world(extra: Partial<WorldOptions>) {
  const f = fakeDevice(8);
  const w = await World.create({ device: f.device, maxBodies: 64, ...extra });
  w.addBox({ size: [10, 1, 10], position: [0, -0.5, 0], fixed: true });
  const boxes = [0, 1, 2].map((i) => w.addBox({ size: [0.2, 0.2, 0.8], position: [i * 0.6, 0.5, 0] })!);
  w.addSphere({ radius: 0.2, position: [0, 1, 1] });
  w.addJoint(boxes[0], boxes[1], { anchorA: [0.3, 0, 0], anchorB: [-0.3, 0, 0] });
  w.addJoint(boxes[1], boxes[2], { type: 'hinge', axisA: [0, 0, 1], anchorA: [0.3, 0, 0], anchorB: [-0.3, 0, 0] });
  w.addWorldJoint(boxes[2], { anchorWorld: [2, 2, 0], anchorBody: [0, 0.4, 0] });
  if (extra.maxParticles) w.addParticles({ positions: [0, 2, 0, 0.1, 2, 0], radius: 0.02 });
  w.step();
  w.update(3 / 60);
  w.destroy();
  return f;
}

const solveModule = (code: string) => code.includes('fn updateVelocities(');
const particleModule = (code: string) => code.includes('fn finishParticle(');
const VARIANT = 'fn transferLo(';

/** Every built-in solve module's text, as named (bending included). */
function solveModules(): [string, string][] {
  const out: [string, string][] = [
    ['solveWGSL', solveWGSL],
    ['solveBodyAuxWGSL', solveBodyAuxWGSL],
    ['sensorProofSolveWGSL', sensorProofSolveWGSL],
    ['nativeSensorSolveWGSL', nativeSensorSolveWGSL],
  ];
  for (const distance of ['none', 'particles', 'rigid'] as const) {
    for (const hinge of [false, true]) {
      const code = solveWGSLFor(distance, hinge, false, false);
      out.push([`solveWGSLFor(${distance}, ${hinge})`, code]);
      if (distance === 'particles') out.push([`bending ${hinge}`, bendSolveWGSL(code)]);
    }
  }
  return out;
}

test('without positionPrecision every built-in solve and particle module is returned unchanged', () => {
  for (const [name, code] of solveModules()) assert.equal(positionPrecisionWGSL(code, null), code, name);
  for (const sensors of [false, true]) {
    const code = makeParticleSolveWGSL(sensors);
    assert.equal(positionPrecisionParticlesWGSL(code, null), code);
    assert.equal(positionPrecisionParticlesWGSL(bendParticlesWGSL(code), null), bendParticlesWGSL(code));
  }
});

test('with positionPrecision a World differs in solve and particle module texts only, and each holds the variant', async () => {
  // With the update guard's opt-out (2026-12-04, lead-authorised: update guard and hull vertex contacts on by default,
  // STE-3702; these Worlds were made without it): the guard composes on top of the precision, below
  for (const extra of [{}, { maxParticles: 16 }, { maxParticles: 16, dispatch: { directPrimal: true } }].map((e) => ({ ...e, stability: { updateGuard: false } })) as Partial<WorldOptions>[]) {
    for (const mode of ['compensated', 'displacement'] as const) {
      const off = await world(extra);
      const on = await world({ ...extra, positionPrecision: mode });
      const name = `${JSON.stringify(extra)} ${mode}`;
      assert.equal(on.log.length, off.log.length, name);
      for (let k = 0; k < off.log.length; k++) {
        if (off.log[k].startsWith('module ')) continue;
        assert.equal(on.log[k], off.log[k], `${name}: line ${k}`);
      }
      assert.equal(on.modules.length, off.modules.length, name);
      let changed = 0;
      for (const [k, code] of on.modules.entries()) {
        const base = off.modules[k];
        if (solveModule(base) || particleModule(base)) {
          changed++;
          assert.equal(code.split(VARIANT).length, 2, `${name}: module ${k} holds the variant once`);
          if (solveModule(base) && !base.endsWith(DIRECT_PRIMAL_WGSL)) assert.equal(code, positionPrecisionWGSL(base, mode), `${name}: module ${k}`);
        } else {
          assert.equal(code, base, `${name}: module ${k} (neither solve nor particle) is unchanged`);
        }
      }
      assert.ok(changed >= (extra.maxParticles ? 2 : 1), `${name}: ${changed} modules`);
    }
  }
});

test('the variant rewrites each site once (bending included) and refuses a module whose line moved', () => {
  for (const [name, code] of solveModules()) {
    for (const mode of ['compensated', 'displacement'] as const) {
      const on = positionPrecisionWGSL(code, mode);
      assert.equal(on.split('transferLo(&hi, &lo);').length, 3, `${name}: warm start and finishBody`);
      assert.equal(on.split('+ (loOf(a) - loOf(b));').length, 2, `${name}: jointLinC`);
      // Each hi difference behind the barrier: jointLinC (2), pairBody, the inertia residual, the velocity, bendS (3)
      assert.equal(on.split('opaque3(').length - 2, name.startsWith('bending') ? 8 : 5, `${name}: opaque hi differences`);
      assert.equal(on.split('+ loMoved(i), qsub(rot, bodies[i].initialRot)').length, 2, `${name}: pairBody`);
      assert.equal(on.includes('let l0 = loOf(i32(e.x));'), name.startsWith('bending'), `${name}: bendS`);
      assert.equal(on.includes('bodies[i].pos = vec4f(bodies[i].pos.xyz + bodies[i].inertialPos.xyz'), mode === 'displacement', name);
    }
  }
  const particles = positionPrecisionParticlesWGSL(bendParticlesWGSL(makeParticleSolveWGSL(false)), 'compensated');
  assert.equal(particles.split('transferLo(&hi, &lo);').length, 2);
  assert.ok(particles.includes('let l0 = loOf(i32(e.x));'));
  assert.throws(() => positionPrecisionWGSL(solveWGSL.replace('  var inertialPos = pos.xyz + vel.xyz * dt;\n', ''), 'compensated'), /no longer holds warmStartBodies' inertial target/);
  assert.throws(() => positionPrecisionWGSL(solveWGSL.replace('    acc.rLin = m * (pos.xyz - bodies[i].inertialPos.xyz);\n', ''), 'compensated'), /no longer holds accumulate's inertial residual/);
  assert.throws(() => positionPrecisionParticlesWGSL(makeParticleSolveWGSL(false).replace('    acc.r = m * (bodies[i].pos.xyz - bodies[i].inertialPos.xyz);\n', ''), 'compensated'), /no longer holds accumulateParticle's inertial residual/);
});

test('positionPrecision refusals', async () => {
  const scene = new Solver();
  new Rigid(scene, [1, 1, 1], 1, 0.5, [0, 0, 0]);
  assert.throws(() => new GpuSolver3D(fakeDevice().device, scene, { spatialSort: false, bodyCapacity: 8, hulls: false, positionPrecision: 'double' as Any }), /positionPrecision must be 'compensated', 'displacement' or 'f32'/);
  assert.throws(() => new GpuSolver3D(fakeDevice().device, scene, { spatialSort: false, bodyCapacity: 8, hulls: false, positionPrecision: 'compensated', shaders: { solve: solveWGSL } }), /positionPrecision needs the built-in solve shaders/);
  await assert.rejects(World.create({ device: fakeDevice().device, maxBodies: 8, positionPrecision: true as Any }), /positionPrecision must be 'compensated', 'displacement' or 'f32'/);
  const gpu = new GpuSolver3D(fakeDevice().device, scene, { spatialSort: false, bodyCapacity: 8, hulls: false, positionPrecision: 'compensated' });
  assert.equal(gpu.positionPrecision, 'compensated');
  gpu.destroy();
});

/** A World stepped with a box, then a cloth (bending `bend` N·m, 0: none; `more`: other cloth options) added and stepped. */
async function clothWorld(bend: number, positionPrecision?: 'compensated' | 'f32', more: object = {}, options: Partial<WorldOptions> = {}) {
  const f = fakeDevice(8);
  const w = await World.create({ device: f.device, maxBodies: 8, maxParticles: 64, ...(positionPrecision ? { positionPrecision } : {}), ...options });
  w.addBox({ size: [4, 0.2, 4], position: [0, -1, 0], fixed: true });
  w.addBox({ size: [0.2, 0.2, 0.2], position: [0, 0.5, 0] });
  w.step();
  const modulesBefore = f.modules.length;
  w.addCloth(new THREE.PlaneGeometry(1, 1, 3, 3), { stretch: 2e3, pins: [0, 3], ...(bend ? { bending: bend } : {}), ...more });
  w.step();
  w.step();
  w.destroy();
  return { ...f, modulesBefore };
}

test('absent, positionPrecision turns compensated on with the first bending element; f32 opts out', async () => {
  // Without bending: no module holds the variant (the default's fingerprints are pinned elsewhere)
  const plain = await clothWorld(0);
  assert.ok(!plain.modules.some((m) => m.includes(VARIANT)), 'a cloth World without bending stays f32');
  // With bending: the modules compiled before the first bending element are f32; the solve and particle modules
  // the bending variant compiles hold the precision variant, the others do not
  const auto = await clothWorld(2e-3);
  assert.ok(!auto.modules.slice(0, auto.modulesBefore).some((m) => m.includes(VARIANT)), 'f32 before bending');
  const recompiled = auto.modules.slice(auto.modulesBefore).filter((m) => m.includes('fn bendS('));
  assert.ok(recompiled.length >= 2, `${recompiled.length} bending modules`);
  for (const m of recompiled) {
    if (solveModule(m) || particleModule(m)) assert.equal(m.split(VARIANT).length, 2, 'compensated with bending');
  }
  assert.ok(recompiled.some(solveModule) && recompiled.some(particleModule));
  // 'f32': the same log but for those module texts, none of which holds the variant
  const f32 = await clothWorld(2e-3, 'f32');
  assert.ok(!f32.modules.some((m) => m.includes(VARIANT)), "'f32' opts out");
  assert.equal(f32.log.length, auto.log.length);
  for (let k = 0; k < auto.log.length; k++) {
    if (auto.log[k].startsWith('module ')) continue;
    assert.equal(f32.log[k], auto.log[k], `line ${k}`);
  }
  // 'compensated' given: from creation, so the bending World compiles the same bending modules as when absent
  const given = await clothWorld(2e-3, 'compensated');
  assert.deepEqual(given.modules.slice(given.modulesBefore), auto.modules.slice(auto.modulesBefore));
  // Aero elements compile the bending variant, so an aero cloth (without bending) turns it on too
  const aero = await clothWorld(0, undefined, { aero: true });
  assert.ok(!aero.modules.slice(0, aero.modulesBefore).some((m) => m.includes(VARIANT)), 'f32 before aero');
  const last = (pick: (m: string) => boolean) => aero.modules.filter(pick).at(-1)!;
  assert.equal(last(solveModule).split(VARIANT).length, 2, 'the aero World solves compensated');
  assert.equal(last(particleModule).split(VARIANT).length, 2, 'and its particle primal');
  // Damping under it reads the step's displacement with lo's change (dampStep); 'f32' keeps the damping module's line
  const DAMP_LO = '  return opaque3(bodies[x].pos.xyz - bodies[x].initialPos.xyz) + loMoved(u32(x));\n';
  const damped = await clothWorld(2e-3, undefined, { damping: 0.01 });
  const dampedParticles = damped.modules.filter(particleModule).at(-1)!;
  assert.equal(dampedParticles.split(DAMP_LO).length, 2, 'compensated damping reads hi + lo');
  const dampedF32 = await clothWorld(2e-3, 'f32', { damping: 0.01 });
  const f32Particles = dampedF32.modules.filter(particleModule).at(-1)!;
  assert.ok(!f32Particles.includes(DAMP_LO) && f32Particles.includes('  return bodies[x].pos.xyz - bodies[x].initialPos.xyz;\n'), "'f32' damping as D3-6 wrote it");
});

test('stability composes with the precision the first bending element turns on (STE-3702)', async () => {
  // Every solve module of a World with stability is its stability-less twin's through stabilityWGSL: before the
  // first bending element the f32 form (the update written, then read back), after it the compensated form (the
  // update tested and scaled before anything is written); every particle module its twin's through
  // stabilityParticlesWGSL (STE-3703); every other module is the same
  const stability = { updateGuard: true, trustRegion: { rotation: 0.25, translation: 0.25 } };
  for (const positionPrecision of [undefined, 'f32'] as const) {
    // The guard's opt-out (2026-12-04, STE-3702: was made without stability, the guard then off by default)
    // startAtRestMovingSupport: false pins the pre-2026-12-08 default (STE-3773, moving support default): the moving-support
    // copy of a solve module is rewritten after every other variant, so it is not stabilityWGSL of its twin's copy;
    // INDIRECT pins the pre-2026-12-11 dispatch encoding (STE-3690), whose direct primal variant is appended after them
    const plain = await clothWorld(2e-3, positionPrecision, {}, { stability: { updateGuard: false }, startAtRestMovingSupport: false, ...INDIRECT });
    const both = await clothWorld(2e-3, positionPrecision, {}, { stability, startAtRestMovingSupport: false, ...INDIRECT });
    assert.equal(both.modules.length, plain.modules.length);
    let changed = 0;
    both.modules.forEach((m, k) => {
      if (particleModule(plain.modules[k])) return assert.equal(m, stabilityParticlesWGSL(plain.modules[k], stability), `module ${k}`);
      if (!solveModule(plain.modules[k])) return assert.equal(m, plain.modules[k], `module ${k}`);
      assert.equal(m, stabilityWGSL(plain.modules[k], stability), `module ${k}`);
      changed++;
    });
    const bent = both.modules.slice(both.modulesBefore).filter((m) => solveModule(m) && m.includes('fn bendS(')).at(-1)!;
    assert.ok(changed >= 2 && bent.includes('fn trustScale(') && bent.includes('fn saneUpdate('));
    assert.equal(bent.includes(VARIANT), positionPrecision === undefined, `${positionPrecision}: the bending solve module's precision`);
    assert.equal(bent.includes('  if (!saneUpdate((vec3f(v1, v2, v3) * trust.x), qadd(rot, -(vec3f(w1, w2, w3) * trust.y)))) { return; }\n'), positionPrecision === undefined);
  }
});

test('a GpuSolver3D made from a reference with bending elements is compensated unless f32 is given', () => {
  const ref = new Solver();
  const ps = [[0, 0, 0], [1, 0, 0], [0.5, 1, 0], [0.5, -1, 0]].map((p) => new Particle(ref, 1, 0.05, p));
  new QuadraticBending(ref, ps[0], ps[1], ps[2], ps[3], 0.25);
  const auto = new GpuSolver3D(fakeDevice().device, ref, { spatialSort: false, bodyCapacity: 8 });
  assert.equal(auto.positionPrecision, 'compensated');
  auto.destroy();
  const f32 = new GpuSolver3D(fakeDevice().device, ref, { spatialSort: false, bodyCapacity: 8, positionPrecision: 'f32' });
  assert.equal(f32.positionPrecision, null);
  f32.destroy();
  const plain = new Solver();
  new Particle(plain, 1, 0.05, [0, 0, 0]);
  const none = new GpuSolver3D(fakeDevice().device, plain, { spatialSort: false, bodyCapacity: 8 });
  assert.equal(none.positionPrecision, null);
  none.destroy();
});
