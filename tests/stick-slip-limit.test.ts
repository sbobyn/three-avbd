// stickSlipLimit (STE-3767, 2026-12-06; src/avbd3d/gpu/wgsl-stick-by-force.ts stickSlipLimitWGSL, World
// `stickSlipLimit`, the reference's Solver.stickSlipLimit): an opt-in beside stickByForce. As text on a recording fake
// device (no GPU, no shader compilation), and in the CPU reference:
//   - absent, a solve module made with stickByForce is itself, byte for byte; with a limit only the force test's line
//     changes, no storage binding is added, and a module without stickByForce's line throws;
//   - a World with stickByForce and no limit compiles exactly what stickByForce alone does; with a limit, the same
//     modules with that one line changed, and no layout changes;
//   - what the option refuses;
//   - the reference: Infinity by default; with the limit at Infinity stickByForce runs as it did, bit for bit; without
//     stickByForce a finite limit changes nothing; with both, a contact whose anchors are over the limit apart is not
//     stuck.
// GPU behaviour: tests-gpu/stick-slip-limit.gpu.test.ts. What it is for: docs/FINDINGS.md 2026-12-06.

import assert from 'node:assert/strict';
import { test } from 'node:test';
import { STICK_FORCE_FRACTION, stickByForceSolveWGSL, stickSlipLimitWGSL } from '../src/avbd3d/gpu/wgsl-stick-by-force.ts';
import { frictionPenaltyResetWGSL } from '../src/avbd3d/gpu/wgsl-friction-reset.ts';
import { nativeSensorSolveWGSL, sensorProofSolveWGSL, solveBodyAuxWGSL, solveWGSL, solveWGSLFor, type DistanceCode } from '../src/avbd3d/gpu/wgsl-solve.ts';
import { GpuSolver3D } from '../src/avbd3d/gpu/solver.ts';
import { Manifold } from '../src/avbd3d/ref/manifold.ts';
import { scenes } from '../src/avbd3d/ref/scenes.ts';
import { Solver } from '../src/avbd3d/ref/solver.ts';
import { World, type WorldOptions } from '../src/lib/world.ts';
import { fakeDevice } from './helpers/fake-gpu-log.ts';

const count = (code: string, s: string) => code.split(s).length - 1;
const FORCE = `    let held = e.F.x < 0.0 && length(e.F.yz) < ${STICK_FORCE_FRACTION} * e.bounds;\n`;
const LIMITED = (limit: string) =>
  '    // Stick slip limit (./wgsl-stick-by-force.ts): not stuck once the anchors are that far apart along the plane\n' +
  `    let held = e.F.x < 0.0 && length(e.F.yz) < ${STICK_FORCE_FRACTION} * e.bounds && length(e.C.yz + pc.alpha * vec2f(k.c0y, k.c0z)) < ${limit};\n`;

test('absent, the module itself; with a limit only the force test changes, and no binding is added', () => {
  const bases: [string, string][] = [['solveWGSL', solveWGSL], ['solveBodyAuxWGSL', solveBodyAuxWGSL], ['sensorProofSolveWGSL', sensorProofSolveWGSL], ['nativeSensorSolveWGSL', nativeSensorSolveWGSL]];
  for (const distance of ['none', 'particles', 'rigid'] as DistanceCode[]) for (const hinge of [false, true]) bases.push([`solveWGSLFor ${distance} hinge ${hinge}`, solveWGSLFor(distance, hinge, false, false)]);
  for (const [name, base] of bases) for (const reset of [false, true]) {
    const code = stickByForceSolveWGSL(frictionPenaltyResetWGSL(base, reset), true);
    assert.equal(stickSlipLimitWGSL(code, undefined), code, `${name}: absent is the module itself`);
    const v = stickSlipLimitWGSL(code, 0.01);
    assert.equal(count(v, LIMITED('0.01')), 1, name);
    assert.equal(count(v, FORCE), 0, name);
    assert.equal(v.replace(LIMITED('0.01'), FORCE), code, `${name}: nothing else changed`);
    assert.equal(count(v, 'var<storage'), count(code, 'var<storage'), `${name}: no binding added`);
    assert.equal(count(v, '@binding('), count(code, '@binding('), `${name}: no binding added`);
  }
  // A whole number of metres is still an f32 literal
  assert.equal(count(stickSlipLimitWGSL(stickByForceSolveWGSL(solveWGSL, true), 1), LIMITED('1.0')), 1);
  // Without stickByForce's line there is nothing to extend
  assert.throws(() => stickSlipLimitWGSL(solveWGSL, 0.01), /stickSlipLimitWGSL: the module holds the dual's force test \(stickByForce\) 0 times/);
  assert.equal(stickSlipLimitWGSL(solveWGSL, undefined), solveWGSL);
});

/** A floor, a box given a slide and a capsule, two steps: what is compiled and bound. */
async function scene(extra: Partial<WorldOptions>) {
  const f = fakeDevice(8);
  const world = await World.create({ device: f.device, maxBodies: 8, ...extra });
  world.addBox({ size: [10, 1, 10], position: [0, -0.5, 0], fixed: true });
  world.addBox({ size: [0.3, 0.3, 0.3], position: [0, 0.15, 0], velocity: [2, 0, 0] });
  world.addCapsule({ radius: 0.1, halfLength: 0.15, position: [1, 0.3, 0] });
  world.step();
  world.step();
  world.destroy();
  return { modules: f.log.filter((l) => l.startsWith('module ')).map((l) => l.slice(7)), layouts: f.layouts };
}

test('a World with stickByForce and a limit compiles stickByForce\'s modules with that one line changed', async () => {
  for (const extra of [{}, { frictionPenaltyReset: true, exactSpin: true }, { releaseSlidingAnchors: true, stepStartArms: true }] as Partial<WorldOptions>[]) {
    const plain = await scene({ ...extra, stickByForce: true });
    assert.ok(plain.modules.every((code) => !code.includes('Stick slip limit')), 'stickByForce alone: none of it');
    const on = await scene({ ...extra, stickByForce: true, stickSlipLimit: 0.003 });
    assert.ok(on.modules.some((code) => count(code, LIMITED('0.003')) === 1), 'the solve module carries it');
    assert.deepEqual(on.modules.map((code) => code.replace(LIMITED('0.003'), FORCE)), plain.modules, `${JSON.stringify(extra)}: every module otherwise stickByForce's`);
    assert.deepEqual(on.layouts, plain.layouts, 'no layout changes');
  }
});

test('stickSlipLimit refuses what is not a positive finite number, and a World or solver without stickByForce', async () => {
  const f = fakeDevice(8);
  for (const bad of [0, -0.01, Infinity, NaN, '0.01', true, null]) {
    await assert.rejects(World.create({ device: f.device, maxBodies: 4, stickByForce: true, stickSlipLimit: bad as never }), /World\.create: stickSlipLimit must be a positive finite number of metres/, String(bad));
  }
  await assert.rejects(World.create({ device: f.device, maxBodies: 4, stickSlipLimit: 0.01 }), /World\.create: stickSlipLimit needs stickByForce/);
  assert.throws(() => new GpuSolver3D(f.device, new Solver(), { stickSlipLimit: 0.01 }), /stickSlipLimit needs stickByForce/);
  assert.throws(() => new GpuSolver3D(f.device, new Solver(), { stickByForce: true, stickSlipLimit: 0 }), /stickSlipLimit must be a positive finite number/);
  assert.throws(() => new GpuSolver3D(f.device, new Solver(), { stickByForce: true, stickSlipLimit: Infinity }), /stickSlipLimit must be a positive finite number/);
});

const state = (s: Solver) => JSON.stringify(s.bodies.map((b) => [...b.positionLin, ...b.positionAng, ...b.velocityLin, ...b.velocityAng]));
function run(name: string, set: (s: Solver) => void, steps: number): Solver {
  const s = new Solver();
  scenes.find((x) => x.name === name)!.build(s);
  set(s);
  for (let k = 0; k < steps; k++) s.step();
  return s;
}

test('the reference: Infinity by default and then stickByForce as it was; nothing without stickByForce', () => {
  assert.equal(new Solver().stickSlipLimit, Infinity);
  for (const name of ['Pyramid', 'Static Friction', 'Bridge']) {
    const plain = run(name, (s) => { s.stickByForce = true; }, 120);
    const atInfinity = run(name, (s) => { s.stickByForce = true; s.stickSlipLimit = Infinity; }, 120);
    assert.equal(state(atInfinity), state(plain), `${name}: the limit at Infinity is stickByForce`);
    const dflt = run(name, () => {}, 120);
    const limitAlone = run(name, (s) => { s.stickSlipLimit = 0.001; }, 120);
    assert.equal(state(limitAlone), state(dflt), `${name}: a limit without stickByForce changes nothing`);
  }
});

test('the reference: with both, no stuck contact ends a step with its anchors over the limit apart; without the limit some do', () => {
  // The Pyramid's landings: stickByForce alone keeps anchors that have come millimetres apart (FINDINGS 2026-12-06)
  const over = (limit: number) => {
    const s = new Solver();
    scenes.find((x) => x.name === 'Pyramid')!.build(s);
    s.stickByForce = true;
    s.stickSlipLimit = limit;
    let n = 0;
    for (let k = 0; k < 120; k++) {
      s.step();
      for (const m of s.forces) {
        if (!(m instanceof Manifold)) continue;
        for (const c of m.contacts) {
          if (!c.stick) continue;
          // The anchors' separation along the plane at the step's end, from the poses
          const A = m.bodyA!, B = m.bodyB, b = m.basis;
          const world = (body: typeof A, r: ArrayLike<number>) => {
            const q = body.positionAng, x = q[0], y = q[1], z = q[2], w = q[3];
            const tx = 2 * (y * r[2] - z * r[1]), ty = 2 * (z * r[0] - x * r[2]), tz = 2 * (x * r[1] - y * r[0]);
            return [r[0] + w * tx + (y * tz - z * ty) + body.positionLin[0], r[1] + w * ty + (z * tx - x * tz) + body.positionLin[1], r[2] + w * tz + (x * ty - y * tx) + body.positionLin[2]];
          };
          const a = world(A, c.rA), bb = world(B, c.rB), d = [a[0] - bb[0], a[1] - bb[1], a[2] - bb[2]];
          const t1 = b[3] * d[0] + b[4] * d[1] + b[5] * d[2], t2 = b[6] * d[0] + b[7] * d[1] + b[8] * d[2];
          // The rule tests the dual's linearised |C_t + α·C0_t|; the poses' exact separation is within 20% of it here
          if (Math.hypot(t1, t2) > 1.2 * 0.001) n++;
        }
      }
    }
    return n;
  };
  assert.ok(over(Infinity) > 100, 'stickByForce alone: stuck contacts over 1.2 mm apart');
  assert.equal(over(0.001), 0, 'with a 1 mm limit: none');
});
