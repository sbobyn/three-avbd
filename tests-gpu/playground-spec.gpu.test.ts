// The 3D playground's GPU sim loads its scenes from scene specs (src/avbd3d/gpu/sim.ts
// createGpuSim3D): loaded so, a scene steps and is drawn as the playground's GPU sim did when
// it was built by the scene's builder and grown by its emitter (docs/BACKEND_CONTRACT.md, 2026-12-03).
import assert from 'node:assert/strict';
import { gpuTest } from './device.ts';
import type { SceneOptions } from '../src/avbd3d/bench-scenes.ts';
import { createGpuSim3D, GpuSim3D, type GpuLooks3D } from '../src/avbd3d/gpu/sim.ts';
import { gpuParams3D, GpuSolver3D, REF_UP } from '../src/avbd3d/gpu/solver.ts';
import { Joint, Spring } from '../src/avbd3d/ref/forces.ts';
import { Solver } from '../src/avbd3d/ref/solver.ts';
import { sceneByName3D, type Sim3D } from '../src/avbd3d/sim.ts';
import { clothsOf, cutsOf, labelsOf, ropesOf, visualOf } from '../src/avbd3d/visuals.ts';

/**
 * The playground's GPU sim as it was built before it loaded specs (createGpuSim3D at the parent
 * commit): the builder's solver and its tags moved to the GPU's body order, and the emitter.
 */
function builtBefore(device: GPUDevice, name: string, params: object, options: SceneOptions) {
  const scene = sceneByName3D(name);
  const ref = new Solver();
  scene.build(ref, options);
  const emitter = scene.emitter?.(options) ?? null;
  const capacity = ref.bodies.length + (emitter?.bodies ?? 0) + 4096;
  // clashFallback: 'serial' on both sims: this is an exact-equality test over scenes that leave bodies pending (Custom
  // failed 2 runs in 10 without it); it needs the serial path (lead's ruling, 2026-12-06, STE-3768)
  const solver = new GpuSolver3D(device, ref, { clashFallback: 'serial', bodyCapacity: capacity, capacity: scene.capacity?.(options) });
  Object.assign(solver.params, params, { up: REF_UP });
  const gpu = solver.refToGpu;
  const index = new Map(ref.bodies.map((b, i) => [b, gpu[i]]));
  const looks: GpuLooks3D = { visuals: [], level: [], springs: [], cloths: [], ropes: [], labels: [] };
  ref.bodies.forEach((b, i) => {
    looks.visuals[gpu[i]] = visualOf(b);
    looks.level[gpu[i]] = Math.abs(b.positionAng[3]) > 0.9999;
  });
  looks.springs = ref.forces.filter((f): f is Spring => f instanceof Spring).map((f) => ({ a: index.get(f.bodyA!)!, b: index.get(f.bodyB)!, rA: f.rA, rB: f.rB }));
  looks.cloths = clothsOf(ref).map((grid) => grid.map((row) => row.map((b) => index.get(b)!)));
  looks.ropes = ropesOf(ref).map((r) => ({ ...r, links: r.links.map((b) => index.get(b)!) }));
  looks.labels = labelsOf(ref).map((l) => ({ bodies: l.bodies.map((b) => index.get(b)!), text: l.text }));
  const slots = ref.forces.filter((f) => f instanceof Joint || f instanceof Spring);
  looks.cuts = cutsOf(ref).map((j) => slots.indexOf(j));
  const sim = new GpuSim3D(solver, looks, undefined, scene.capacity !== undefined);
  const scratch = new Solver();
  let steps = 0;
  return {
    sim,
    /** Its step then: the emitter's bodies for this step first. */
    step() {
      if (emitter) {
        emitter.spawn(steps, scratch);
        if (scratch.bodies.length) solver.addBodies(scratch.bodies);
        scratch.clear();
      }
      steps++;
      sim.step();
    },
  };
}

/** What the playground draws of a sim, besides poses. */
function drawn(sim: Sim3D) {
  const bodies = Array.from({ length: sim.bodyCount }, (_, i) => [sim.visual(i) ?? null, sim.isDynamic(i), sim.isLevel(i), sim.isSphere(i), Array.from(sim.size(i))]);
  const springs = sim.springs().map((s) => ({ ...s, rA: Array.from(s.rA), rB: Array.from(s.rB) }));
  return { bodies, springs, cloths: sim.cloths(), ropes: sim.ropes(), labels: sim.labels() };
}

/** Scenes with each kind of thing the playground draws or does, small enough to step quickly. */
const CASES: [string, SceneOptions?, number?][] = [
  ['Pyramid'], ['Soft Body'], ['Bridge'], ['Breakable'], ['Rope'], ['Spring Ratio'], ['Plastic Beam', { weight: 8 }],
  ['Heavy Pendulum'], ['Flag in the Wind (1.5k)'], ['Chain Mail (1.6k)'], ['Wall Smash (2k)'], ['Breakable Wall (600)'],
  // Brick ring (a sphere) and ragdolls on cloth (spheres, cloth, visuals) at a small size
  ['Custom', { kind: 0, bodies: 1500 }], ['Custom', { kind: 4, bodies: 1000 }],
  // Sized up front (deterministic); the painting's emitter runs to its last body
  ['Mona Lisa Tower (50k)', { bricks: 400 }], ['Starry Night (20k)', { bodies: 300 }, 1820],
];

gpuTest('playground scenes loaded from their specs step bit for bit as the GPU sim built them from their builders, and are drawn the same', async (device) => {
  for (const [name, options, steps = 120] of CASES) {
    const scene = sceneByName3D(name), all = { ...scene.options, ...options };
    const params = { ...gpuParams3D(), ...(typeof scene.params === 'function' ? scene.params(all) : scene.params) };
    // clashFallback: 'serial': as builtBefore above (lead's ruling, 2026-12-06, STE-3768)
    const sim = createGpuSim3D(device, name, params, undefined, all, undefined, { clashFallback: 'serial' });
    const before = builtBefore(device, name, params, all);
    try {
      assert.deepEqual(drawn(sim), drawn(before.sim), name);
      for (let s = 0; s < steps; s += 30) {
        for (let k = s; k < Math.min(steps, s + 30); k++) {
          if (k === 60) {
            // Cutting what the scene offers cuts the same joints
            sim.cut();
            before.sim.cut();
          }
          sim.step();
          before.step();
        }
        await sim.sync();
        await before.sim.sync();
      }
      assert.equal(sim.bodyCount, before.sim.bodyCount, name);
      assert.deepEqual(drawn(sim), drawn(before.sim), `${name} after ${steps} steps`);
      assert.deepEqual(await sim.solver.readBodies(), await before.sim.solver.readBodies(), name);
      const { gpuStepMs: _a, ...stats } = sim.stats(), { gpuStepMs: _b, ...expected } = before.sim.stats();
      assert.deepEqual(stats, expected, name);
    } finally {
      sim.destroy();
      before.sim.destroy();
    }
  }
});
