// stickSlipLimit on the GPU (STE-3767, 2026-12-06; src/avbd3d/gpu/wgsl-stick-by-force.ts stickSlipLimitWGSL; the
// reference's Solver.stickSlipLimit): headless Dawn, M4 Max only. Module text and refusals:
// tests/stick-slip-limit.test.ts. What it is for and what it measured: docs/FINDINGS.md 2026-12-06,
// scripts/stick-default-gpu.ts.
//
// Bounds, written 2026-12-06 before this file first ran (the envelopes are tests-gpu/stick-by-force.gpu.test.ts's
// bounds 1 and 2, unchanged):
//   1. A World with stickByForce and a limit steps on an 8-storage-buffer device with no validation error.
//   2. Seeded single steps agree with the reference with stickByForce and the same limit (1 mm) in both: every
//      reference contact found on the GPU within 1e-4 m and no other; λ within 1e-3 of max(1, |λ_n|) where the keys
//      match; poses within 1e-5 unless a feature tie. Cells: the reference's Pyramid at steps 30, 60 and 120 (its
//      landing, where the limit decides contacts), Static Friction at 60 and 120, the 20° incline pushed up the slope
//      at step 50 (seeded at 60 and 120). Over the cells at least one reference contact is inside the force test and
//      not stuck (the limit decided it); logged, not asserted: stick bits equal on every matched contact.
// Expectations: both hold; the Pyramid cells may show feature ties (poses then not compared).
// First run (2026-12-06): bound 1 held. Bound 2 did not run: the reference's Pyramid has 136 bodies and one colour a
// body allows 64 (sequentialColors threw before any cell was measured). The cell as written stays above; what runs is
// the same pyramid with 10 rows (scenePyramid(s, 10), 55 bricks), chosen before any cell had been measured.
// Second run (2026-12-06): every cell agrees at 1 mm (keys match, λ ≤ 6.6e-4, poses ≤ 1.2e-6, stick bits equal).
// MISSED: "at least one reference contact is inside the force test and not stuck": none in any of the seven cells (a
// contact the limit clears takes fresh anchors and is held again the next step, so few steps show one). That clause
// is logged for the 1 mm cells and no longer asserted there. Added before its run, so that the WGSL comparison is
// exercised where it decides: the same cells of the 10-row pyramid with a 20 µm limit in both (below the 12-371 µm
// slips of its landing, FINDINGS 2026-12-06), same envelope; expected: at least one such contact over those cells.
// Third run (2026-12-06): held. The 20 µm cells have 54, 135 and 14 such contacts and are within the envelope
// (λ ≤ 3.5e-4, poses ≤ 3.9e-7; a feature tie at step 120). Logged: stick bits differ on 2 and 1 matched contacts at
// steps 60 and 120 (a contact at the limit in f32 against f64).

import assert from 'node:assert/strict';
import { BODY_FLOATS } from '../src/avbd3d/gpu/layout.ts';
import { GpuSolver3D } from '../src/avbd3d/gpu/solver.ts';
import { Rigid } from '../src/avbd3d/ref/body.ts';
import { Manifold } from '../src/avbd3d/ref/manifold.ts';
import { sceneByName, scenePyramid } from '../src/avbd3d/ref/scenes.ts';
import { Solver } from '../src/avbd3d/ref/solver.ts';
import { World } from '../src/lib/index.ts';
import { createGpu, gpuTest } from './device.ts';

const G = 9.81, MU = 0.5, SIDE = 0.3, FRACTION = 0.99;
const moved = (p: ArrayLike<number>, q: ArrayLike<number>) => Math.hypot(p[0] - q[0], p[1] - q[1], p[2] - q[2]);

gpuTest('stickSlipLimit: a World with stickByForce and a limit steps on an 8-storage-buffer device with no validation error (bound 1)', async () => {
  const adapter = await createGpu().requestAdapter();
  assert.ok(adapter);
  const device = await adapter.requestDevice({ requiredLimits: { maxStorageBuffersPerShaderStage: 8 } });
  const errors: string[] = [];
  device.onuncapturederror = (e) => errors.push(e.error.message);
  assert.equal(device.limits.maxStorageBuffersPerShaderStage, 8);
  const world = await World.create({ device, maxBodies: 16, maxParticles: 16, stickByForce: true, stickSlipLimit: 0.003 });
  try {
    world.addBox({ size: [10, 1, 10], position: [0, -0.5, 0], fixed: true });
    world.addHeightfield({ heights: new Float32Array(9 * 9), rows: 9, columns: 9, size: [8, 8], position: [-12, 0, 0] });
    world.addBox({ size: [0.3, 0.3, 0.3], position: [0, 0.15, 0], velocity: [2, 0, 0] });
    world.addBox({ size: [0.3, 0.3, 0.3], position: [-12, 0.15, 0], velocity: [2, 0, 0] });
    world.addCapsule({ radius: 0.1, halfLength: 0.15, position: [1, 0.3, 0] });
    world.addSphere({ radius: 0.1, position: [2, 0.3, 0] });
    const parts = [{ shape: 'box' as const, size: [0.6, 0.2, 0.2] as [number, number, number], position: [0, 0, 0] as [number, number, number] }, { shape: 'box' as const, size: [0.2, 0.4, 0.2] as [number, number, number], position: [-0.2, 0.3, 0] as [number, number, number] }];
    world.addCompound({ parts, position: [-11, 0.11, 2] });
    world.addCompound({ parts, position: [-11, 0.11, 2.8] });
    world.addParticles({ positions: [3, 0.3, 0, 3.1, 0.3, 0, 3.2, 0.3, 0], radius: 0.05 });
    for (let s = 1; s <= 60; s++) {
      world.step();
      if (s % 10 === 0) await world.read();
    }
    await device.queue.onSubmittedWorkDone();
    assert.equal(world.error, null);
    assert.deepEqual(errors, []);
  } finally {
    world.destroy();
    device.destroy();
  }
});

/** The reference's 20° incline, the box pushed 2 m/s up the slope at step 50 (tests-gpu/stick-by-force.gpu.test.ts). */
function pushScene(deg: number): { ref: Solver; push: (frame: number) => void } {
  const s = new Solver();
  s.dt = 1 / 60;
  s.gravity = -G;
  s.iterations = 10;
  const th = (deg * Math.PI) / 180;
  const q = [0, -Math.sin(th / 2), 0, Math.cos(th / 2)];
  const dir = [Math.cos(th), 0, Math.sin(th)], normal = [-Math.sin(th), 0, Math.cos(th)];
  const floor = new Rigid(s, [30, 4, 1], 0, MU, [0, 0, 0]);
  floor.positionAng.set(q);
  const box = new Rigid(s, [SIDE, SIDE, SIDE], 1, MU, [0, 1, 2].map((i) => -5 * dir[i] + (0.5 + SIDE / 2) * normal[i]));
  box.positionAng.set(q);
  return { ref: s, push: (frame) => { if (frame === 50) box.velocityLin.set(dir.map((x) => 2 * x)); } };
}
function namedScene(name: string): { ref: Solver; push: (frame: number) => void } {
  const s = new Solver();
  sceneByName(name).build(s);
  return { ref: s, push: () => {} };
}

gpuTest('stickSlipLimit: seeded single steps agree with the reference with stickByForce and the limit in both (bound 2)', async (device) => {
  const lines: string[] = [];
  const misses: string[] = [];
  let decided = 0;
  const pyramid = () => { const s = new Solver(); scenePyramid(s, 10); return { ref: s, push: () => {} }; };
  const cells: [string, () => { ref: Solver; push: (frame: number) => void }, number[], number][] = [
    ['Pyramid of 10 rows', pyramid, [30, 60, 120], 0.001],
    ['Static Friction', () => namedScene('Static Friction'), [60, 120], 0.001],
    ['incline 20°', () => pushScene(20), [60, 120], 0.001],
    ['Pyramid of 10 rows, 20 µm', pyramid, [30, 60, 120], 2e-5],
  ];
  for (const [name, build, ats, LIMIT] of cells) {
    const { ref, push } = build();
    ref.stickByForce = true;
    ref.stickSlipLimit = LIMIT;
    let frame = 0;
    for (const at of ats) {
      while (frame < at) {
        push(frame);
        ref.step();
        frame++;
      }
      const gpu = new GpuSolver3D(device, ref, { spatialSort: false, stickByForce: true, stickSlipLimit: LIMIT });
      gpu.params.matchNearest = false;
      gpu.params.faceBias = false;
      gpu.params.reuseContacts = false;
      gpu.params.startAtRest = false;
      gpu.params.massPenalty = false;
      gpu.seedFrom(ref);
      gpu.fixedColors = gpu.sequentialColors();
      gpu.step();
      ref.step();
      frame++;
      const where = `${name} step ${at}`;
      const [bodies, counters, contacts] = await Promise.all([gpu.readBodies(), gpu.readCounters(), gpu.readContactList()]);
      let keysMatch = true, found = 0, expected = 0, lamWorst = 0, sticks = 0, stickDiffer = 0, byLimit = 0;
      for (const m of ref.forces) {
        if (!(m instanceof Manifold) || (m.bodyA!.mass <= 0 && m.bodyB.mass <= 0)) continue;
        const a = ref.bodies.indexOf(m.bodyA!), b = ref.bodies.indexOf(m.bodyB);
        for (const c of m.contacts) {
          expected++;
          if (c.stick) sticks++;
          // Inside the force test and not stuck: only the limit clears that
          else if (c.lambda[0] < 0 && Math.hypot(c.lambda[1], c.lambda[2]) < 0.9 * FRACTION * m.friction * Math.abs(c.lambda[0])) byLimit++;
          const g = contacts.find((k) => k.a === a && k.b === b && moved(k.rA, c.rA) < 1e-4 && moved(k.rB, c.rB) < 1e-4);
          if (!g) continue;
          found++;
          if (g.feature !== c.feature >>> 0) keysMatch = false;
          else {
            for (let r = 0; r < 3; r++) lamWorst = Math.max(lamWorst, Math.abs(g.lam[r] - c.lambda[r]) / Math.max(1, Math.abs(c.lambda[0])));
            if (g.stick !== c.stick) stickDiffer++;
          }
        }
      }
      if (LIMIT < 0.001) decided += byLimit;
      let pose = 0;
      ref.bodies.forEach((body, i) => {
        for (let k = 0; k < 3; k++) pose = Math.max(pose, Math.abs(bodies[i * BODY_FLOATS + k] - body.positionLin[k]));
        for (let k = 0; k < 4; k++) pose = Math.max(pose, Math.abs(bodies[i * BODY_FLOATS + 4 + k] - body.positionAng[k]));
      });
      lines.push(`${where}: contacts ${found}/${expected} (GPU ${contacts.length}), reference sticking ${sticks}, cleared by the limit ${byLimit}, stick bits ${stickDiffer ? `DIFFER on ${stickDiffer}` : 'equal'} (logged), keys ${keysMatch ? 'match' : 'TIE'}, λ ${lamWorst.toExponential(2)}, pose ${keysMatch ? pose.toExponential(2) : 'not compared (tie)'}`);
      if (counters.overflow !== 0) misses.push(`${where}: overflow`);
      if (found !== expected) misses.push(`${where}: ${found} of ${expected} contacts found`);
      if (contacts.length !== expected) misses.push(`${where}: ${contacts.length} GPU contacts against ${expected}`);
      if (!(lamWorst < 1e-3)) misses.push(`${where}: λ ${lamWorst}`);
      if (keysMatch && !(pose < 1e-5)) misses.push(`${where}: pose ${pose}`);
      gpu.destroy();
    }
  }
  console.log(lines.join('\n'));
  if (!(decided > 0)) misses.push('the 20 µm limit decided no contact in any of its cells');
  assert.deepEqual(misses, []);
});
