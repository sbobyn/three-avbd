// GpuSolverOptions.gridLevels 'median' against the default (STE-3757): the same pairs, manifolds and contacts, and the
// same bodies and joints to the bit, at every step. Two runs of each scene side by side from the same start, dt 1/60,
// storage sized for the worst case and no adapt(), so neither overflows and each is the same bits every time
// (GpuSolverOptions.capacity). Scenes:
//   collapse   three-destruction's bench/collapse-building.json (1,909 bodies, 3,954 breakable ball joints; read in place
//              from `--collapse <path>` or COLLAPSE_BUILDING, never copied here), standing, 7 iterations
//   pile       2,000 boxes falling into a pile (src/avbd3d/bench-scenes.ts boxPile 10 × 10 × 20), 7 iterations
//   mixed      tests/helpers/mixed-sizes.ts: 1,500 boxes of 0.3-0.5 m dropped onto 150 of 1.5-2.5 m, 7 iterations
//   compounds  the compounds page's pour of 2,000 (examples/compounds-scene.ts) in a World, 10 iterations; its storage
//              adaptive (heightfields need it) but started at 16 pairs and 64 contacts a body, so it never grows
// Each step: both runs' counters (pairs, manifolds, contacts, the overflow bits) and an FNV-1a hash of their body (and
// joint) buffers. At the first step whose hashes differ, both pair buffers are read and sorted, to tell different pairs
// from the same pairs in another order; the run stops there. Then (`guard`) the compounds pour in a World as the page
// makes it (adaptive storage, the default overflow guard; read every 10 steps), and again with its storage started
// large, 300 steps under each rule, and the steps it held.
// Every loop awaits the GPU each step. M4 Max only.
//
//   node --experimental-transform-types --no-warnings scripts/grid-levels.ts [parts] [steps] [scenes] [--collapse <path>]
//   parts: equal,guard (default both); steps: 300; scenes: collapse,pile,mixed,compounds
import { readFileSync } from 'node:fs';
import { buildCompounds, groundHeights, pileLayout, worldOptions } from '../examples/compounds-scene.ts';
import { boxPile } from '../src/avbd3d/bench-scenes.ts';
import { GpuSolver3D, type GpuSolverOptions } from '../src/avbd3d/gpu/solver.ts';
import { Solver } from '../src/avbd3d/ref/solver.ts';
import { World } from '../src/lib/world.ts';
import { toReference3D } from '../src/scene/reference3d.ts';
import { type SceneSpec3D, validateSceneSpec } from '../src/scene/spec.ts';
import { mixedSizes } from '../tests/helpers/mixed-sizes.ts';
import { device, skip } from '../tests-gpu/device.ts';

if (!device) {
  console.log(`skipped: ${skip}`);
  process.exit(0);
}
const gpu: GPUDevice = device;
const args = process.argv.slice(2);
const at = args.indexOf('--collapse');
const collapsePath = at >= 0 ? args.splice(at, 2)[1] : process.env.COLLAPSE_BUILDING;
const parts = (args[0] ?? 'equal,guard').split(',');
const STEPS = Number(args[1] ?? 300);
const COMPOUNDS = 2000;

let collapseSpec: SceneSpec3D | null = null;
if (collapsePath) {
  const { destruction: _, ...rest } = JSON.parse(readFileSync(collapsePath, 'utf8'));
  collapseSpec = validateSceneSpec(rest) as SceneSpec3D;
}

/** FNV-1a over the words of `a`. */
function hash(a: Float32Array): string {
  const u = new Uint32Array(a.buffer, a.byteOffset, a.length);
  let h = 0x811c9dc5;
  for (let i = 0; i < u.length; i++) h = Math.imul(h ^ u[i], 0x01000193) >>> 0;
  return h.toString(16);
}

interface Run { solver: GpuSolver3D; step(): void; destroy(): void; label: string }

/** Storage for the worst case of every scene here: no step overflows, nothing adapts. */
const CAPACITY = { pairs: 65536, manifolds: 65536, contacts: 262144, colors: 64 };

async function make(scene: string, options: GpuSolverOptions): Promise<Run> {
  if (scene === 'compounds') {
    const world = await World.create({
      device: gpu, ...worldOptions(pileLayout(COMPOUNDS)), ...(options.gridLevels ? { gridLevels: options.gridLevels } : {}),
      // Heightfields need adaptive storage: started large enough that it never grows (perBody), the World's guard held 0
      storage: { growth: 'adaptive', perBody: { pairs: 16, manifolds: 16, contacts: 64, staged: 16 } },
    });
    buildCompounds(world, COMPOUNDS, groundHeights()).fill();
    return { solver: world.solver, step: () => world.step(), destroy: () => world.destroy(), label: `World, ${world.bodies.length} bodies` };
  }
  let ref: Solver;
  if (scene === 'collapse') {
    if (!collapseSpec) throw new Error('the collapse scene needs --collapse <collapse-building.json> or COLLAPSE_BUILDING');
    ref = toReference3D(collapseSpec);
  } else if (scene === 'mixed') ref = mixedSizes(1500, 150);
  else {
    ref = new Solver();
    boxPile(ref, 10, 20);
  }
  const solver = new GpuSolver3D(gpu, ref, { bodyCapacity: ref.bodies.length + 64, spatialSort: false, capacity: CAPACITY, ...options });
  Object.assign(solver.params, { dt: 1 / 60, iterations: 7 });
  return { solver, step: () => solver.step(), destroy: () => solver.destroy(), label: `${ref.bodies.length} bodies` };
}

/** The broadphase levels uploadStatics picked. */
function levels(solver: GpuSolver3D): string {
  const s = solver as unknown as { cellSize: number; fineCellSize: number; fineRadius: number; coarseDynamic: boolean; large: number[] };
  return `cells ${s.fineCellSize.toFixed(3)} / ${s.cellSize.toFixed(3)} m, fine radius ≤ ${s.fineRadius.toFixed(3)}, coarse dynamic ${s.coarseDynamic}, ${s.large.length} large`;
}

async function state(s: GpuSolver3D): Promise<string> {
  return `${hash(await s.readBodies())}${s.jointCount > 0 ? `/${hash(await s.readJoints())}` : ''}`;
}

async function sortedPairs(s: GpuSolver3D): Promise<string[]> {
  const raw = await s.readPairs(), out: string[] = [];
  for (let k = 0; k < raw.length; k += 2) out.push(`${Math.min(raw[k], raw[k + 1])}-${Math.max(raw[k], raw[k + 1])}`);
  return out.sort();
}

if (parts.includes('equal')) {
  for (const scene of (args[2] ?? 'collapse,pile,mixed,compounds').split(',')) {
    if (scene === 'collapse' && !collapseSpec) {
      console.log('collapse: skipped (no --collapse <path>)');
      continue;
    }
    const a = await make(scene, {}), b = await make(scene, { gridLevels: 'median' });
    try {
      a.step();
      b.step();
      console.log(`\n== ${scene}: ${a.label}, ${STEPS} steps\n  default: ${levels(a.solver)}\n  median:  ${levels(b.solver)}`);
      let countsEqual = 0, statesEqual = 0, overflow = 0, peak = { pairs: 0, manifolds: 0, contacts: 0 };
      let stopped = '';
      for (let step = 1; step <= STEPS; step++) {
        if (step > 1) {
          a.step();
          b.step();
        }
        const [ca, cb] = await Promise.all([a.solver.readCounters(), b.solver.readCounters()]);
        overflow += Number(ca.overflow !== 0) + Number(cb.overflow !== 0);
        if (ca.pairs === cb.pairs && ca.manifolds === cb.manifolds && ca.contacts === cb.contacts) countsEqual++;
        peak = { pairs: Math.max(peak.pairs, ca.pairs), manifolds: Math.max(peak.manifolds, ca.manifolds), contacts: Math.max(peak.contacts, ca.contacts) };
        const [ha, hb] = [await state(a.solver), await state(b.solver)];
        if (ha === hb) statesEqual++;
        else {
          const [pa, pb] = [await sortedPairs(a.solver), await sortedPairs(b.solver)];
          const same = pa.length === pb.length && pa.every((p, i) => p === pb[i]);
          stopped = `step ${step}: state hashes differ (${ha} / ${hb}); counts pairs ${ca.pairs} / ${cb.pairs}, manifolds ${ca.manifolds} / ${cb.manifolds}, contacts ${ca.contacts} / ${cb.contacts}; sorted pair sets ${same ? 'EQUAL (order reaches the state)' : 'DIFFERENT'}`;
          break;
        }
        if (step % 100 === 0) {
          // The pair buffers themselves: the same set, in the order each run's atomics wrote it
          const [ra, rb] = [await a.solver.readPairs(), await b.solver.readPairs()];
          const order = ra.length === rb.length && ra.every((x, i) => x === rb[i]) ? 'the same order' : 'another order';
          const [pa, pb] = [await sortedPairs(a.solver), await sortedPairs(b.solver)];
          const set = pa.length === pb.length && pa.every((p, i) => p === pb[i]) ? 'equal' : 'DIFFERENT';
          console.log(`  step ${step}: pairs ${ca.pairs}, manifolds ${ca.manifolds}, contacts ${ca.contacts}${a.solver.jointCount ? `, joints ${a.solver.jointCount}` : ''}; hash ${ha}; pair sets ${set} (${pa.length}), written in ${order}`);
        }
      }
      console.log(`  counts equal at ${countsEqual} steps, states equal at ${statesEqual}${stopped ? `; STOPPED at ${stopped}` : ''}; overflowing reads ${overflow}; peaks: ${peak.pairs} pairs, ${peak.manifolds} manifolds, ${peak.contacts} contacts (storage ${CAPACITY.pairs} / ${CAPACITY.manifolds} / ${CAPACITY.contacts})`);
    } finally {
      a.destroy();
      b.destroy();
    }
  }
}

if (parts.includes('guard')) {
  console.log(`\n== guard: the compounds pour of ${COMPOUNDS} in a World as the page makes it (adaptive storage, the default guard), ${STEPS} steps`);
  for (const [gridLevels, perBody] of [['largest', false], ['median', false], ['largest', true], ['median', true]] as const) {
    const world = await World.create({ device: gpu, ...worldOptions(pileLayout(COMPOUNDS)), gridLevels, ...(perBody ? { storage: { growth: 'adaptive', perBody: { pairs: 16, manifolds: 16, contacts: 64, staged: 16 } } } : {}) });
    try {
      buildCompounds(world, COMPOUNDS, groundHeights()).fill();
      for (let k = 1; k <= STEPS; k++) {
        world.step();
        if (k % 10 === 0) await world.read();
      }
      await world.read();
      const c = world.contactStorage;
      console.log(`  ${gridLevels}${perBody ? ', storage started at 16 pairs and 64 contacts a body' : ''}: ${levels(world.solver)}; held steps ${c.heldSteps}, overflow steps ${c.overflowSteps}; storage ${c.capacity.pairs} pairs / ${c.capacity.manifolds} manifolds / ${c.capacity.contacts} contacts`);
    } finally {
      world.destroy();
    }
  }
}
process.exit(0);
