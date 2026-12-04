// Position precision (2026-12-04, docs/API.md "Position precision") on a recording fake device (the pattern of
// tests/body-frame-inertia-variant.test.ts; no GPU, no shader compilation):
//   - without the option every built-in solve and particle module is returned unchanged (the default's
//     fingerprints are pinned there, in tests/body-frame-inertia-variant.test.ts, and are not touched here);
//   - with it, a World's log differs from the default's in solve and particle module texts only (no buffer,
//     write, layout, binding, pipeline or dispatch added), and every such module holds the variant;
//   - each rewrite fails loudly if the line it replaces moved; what the option refuses.
// GPU behaviour is in tests-gpu/position-precision.gpu.test.ts.

import assert from 'node:assert/strict';
import { test } from 'node:test';
import { GpuSolver3D } from '../src/avbd3d/gpu/solver.ts';
import { bendParticlesWGSL, bendSolveWGSL } from '../src/avbd3d/gpu/wgsl-bending.ts';
import { makeParticleSolveWGSL } from '../src/avbd3d/gpu/wgsl-particles.ts';
import { positionPrecisionParticlesWGSL, positionPrecisionWGSL } from '../src/avbd3d/gpu/wgsl-position-precision.ts';
import { DIRECT_PRIMAL_WGSL, nativeSensorSolveWGSL, sensorProofSolveWGSL, solveBodyAuxWGSL, solveWGSL, solveWGSLFor } from '../src/avbd3d/gpu/wgsl-solve.ts';
import { Rigid } from '../src/avbd3d/ref/body.ts';
import { Solver } from '../src/avbd3d/ref/solver.ts';
import { World, type WorldOptions } from '../src/lib/world.ts';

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
  for (const extra of [{}, { maxParticles: 16 }, { maxParticles: 16, dispatch: { directPrimal: true } }] as Partial<WorldOptions>[]) {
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
  assert.throws(() => new GpuSolver3D(fakeDevice().device, scene, { spatialSort: false, bodyCapacity: 8, hulls: false, positionPrecision: 'double' as Any }), /positionPrecision must be 'compensated' or 'displacement'/);
  assert.throws(() => new GpuSolver3D(fakeDevice().device, scene, { spatialSort: false, bodyCapacity: 8, hulls: false, positionPrecision: 'compensated', shaders: { solve: solveWGSL } }), /positionPrecision needs the built-in solve shaders/);
  await assert.rejects(World.create({ device: fakeDevice().device, maxBodies: 8, positionPrecision: true as Any }), /positionPrecision must be 'compensated' or 'displacement'/);
  const gpu = new GpuSolver3D(fakeDevice().device, scene, { spatialSort: false, bodyCapacity: 8, hulls: false, positionPrecision: 'compensated' });
  assert.equal(gpu.positionPrecision, 'compensated');
  gpu.destroy();
});
