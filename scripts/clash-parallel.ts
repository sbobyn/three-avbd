// A/B of the clashing-colour fallback (STE-3768): the default `clashFallback: 'serial'` (STE-2858, 82fb1d3: a colour
// holding a pending body runs its chunks one after another in one workgroup) against the opt-in `'parallel'` (the
// colour launched and solved like any other, as before 82fb1d3; src/avbd3d/gpu/wgsl-clash-parallel.ts). The question:
// are the stalled steps of Brick Ring (110k) (docs/FINDINGS.md 2026-12-05, "How often the shipped scenes leave bodies
// pending at the colour cap") the serial fallback's, and does the race 'parallel' brings back do visible harm.
// Headless Dawn on the M4 Max only; nothing here says anything about an M1 or a GTX 1080.
//
// Scenes: the playground's Brick Ring (110k), Brick Ring (28k) and Ragdolls on Cloth (24k), through createGpuSim3D
// with the parameters the page sets (gpuParams3D, z up, the GPU backend's, the scene's own), as scripts/cap-hits.ts.
// Per scene: RUNS runs of each build, interleaved (serial, parallel, serial, ...), each a fresh sim, 600 steps, one
// step a "frame", the GPU awaited after every step (so the sim's readback every 10 steps lands before the next step).
// Per step: wall time from submit to queue done, then the counters read raw (bodies pending after the colouring
// rounds, C_CLASHES; whether the step was held).
// Per run: the median step over steps 11-600 (steps 1-10 include pipeline compilation); the steps of 11-600 over 2, 5
// and 10 times that median; the worst step of 11-600; the steps with pending bodies and their times.
// Physics at step 600, from the body buffer: non-finite words; dynamic bodies whose centre is under the floor's top
// face (z < 0.5: the scenes' ground is a slab with its top there); the highest speed; kinetic energy (as GpuSim3D's);
// the deepest point of a dynamic box or sphere under the floor's top (the boxes' corners, a sphere's lowest point; no
// body-against-body depth: that needs a narrowphase); and the dynamic bodies more than 1 cm and more than 1 m from
// where the first serial run has them (serial's other runs give the A/A for that count).
//
// Predictions, stated and committed before the first run (2026-12-05). "Median" is the run's own, steps 11-600.
//   Q1 Brick Ring 110k, serial, every run: median 9.2-9.8 ms; 30-45 steps with pending bodies after step 10; 25-40
//      steps over 10 times the median; worst step 250-500 ms.
//   Q2 Brick Ring 110k, parallel, every run (the lead's reading of the cause): no step of 11-600 over 5 times the
//      median (so none over 10); at most 12 over 2 times, all in steps 11-20 (cap-hits.ts' buckets run: step 17 cost
//      2.6 times with 3 serial chunks, so those steps cost more for other reasons too); every step with pending
//      bodies after step 20 under 1.5 times the median.
//   Q3 The builds' medians (the middle run of each) agree: parallel / serial 0.97-1.03 in Brick Ring 110k and
//      Ragdolls on Cloth, 0.95-1.05 in Brick Ring 28k.
//   Q4 Serial repeats itself: its runs have the same pending steps with the same counts, and at step 600 no body is
//      over 1 cm from the first serial run's. Parallel has serial's pending steps and counts up to and including the
//      first pending step after step 10; later ones may differ (the race moves bodies); 15-80 pending steps after
//      step 10 a run in Brick Ring 110k.
//   Q5 Physics at step 600, Brick Ring 110k, parallel against serial: no non-finite word in either; no dynamic body
//      under the floor's top in either; kinetic energy and highest speed within a factor 1.5 of serial's; deepest
//      floor penetration at most serial's + 2 cm; more than 5% of the dynamic bodies over 1 cm from the first serial
//      run's (the smash is chaotic and the first race is at step 14), and the parallel runs as far from each other
//      (the race is not repeatable).
//   Q6 Brick Ring 28k: serial has 1 pending step after step 10 (near step 231) at 5-9 times the median; parallel has
//      no step of 11-600 over 3 times the median.
//   Q7 Ragdolls on Cloth: serial has 5-9 pending steps, in steps 101-110, at 8-16 times the median; parallel has no
//      step with pending bodies over 3 times the median and no step of 11-600 over 5 times.
//   Q8 Noise: in every run of every scene and build, at most 2 steps of 11-600 without pending bodies cost over 5
//      times the median.
//
//   node --experimental-transform-types --no-warnings scripts/clash-parallel.ts [scene name,...] [runs]

import { createGpuSim3D } from '../src/avbd3d/gpu/sim.ts';
import { B_ANGVEL, B_MOMENT, B_POS, B_ROT, B_SIZE, B_VEL, BODY_FLOATS, C_STEP_HELD, SHAPE_BOX, SHAPE_SPHERE } from '../src/avbd3d/gpu/layout.ts';
import { type ClashFallback, gpuParams3D, REF_UP } from '../src/avbd3d/gpu/solver.ts';
import { allScenes3D } from '../src/avbd3d/sim.ts';
import { C_CLASHES, COUNTER_WORDS } from '../src/core/gpu-layout.ts';
import { backendParams3D } from '../src/ui/viewer-ui.ts';
import { device, skip } from '../tests-gpu/device.ts';
import { execSync } from 'node:child_process';

if (skip || !device) {
  console.log(`skipped: ${skip}`);
  process.exit(0);
}
const gpu = device;
const STEPS = 600;
const FLOOR_TOP = 0.5;
const SCENES = (process.argv[2] ?? 'Brick Ring (110k),Brick Ring (28k),Ragdolls on Cloth (24k)').split(',');
const RUNS = Number(process.argv[3] ?? 3);
const BUILDS: ClashFallback[] = ['serial', 'parallel'];
const load = () => { try { return execSync('uptime').toString().trim().replace(/.*load/, 'load'); } catch { return 'load averages unavailable'; } };
const gpuJobs = () => { try { return Number(execSync("pgrep -f 'node.*(--test|bench|colour-|cap-hits)' | wc -l").toString().trim()); } catch { return NaN; } };
const f2 = (x: number) => x.toFixed(2);
const median = (v: number[]) => (v.length ? [...v].sort((a, b) => a - b)[v.length >> 1] : NaN);
const range = (v: number[], f: (x: number) => string = String) => (Math.min(...v) === Math.max(...v) ? f(v[0]) : `${f(Math.min(...v))}-${f(Math.max(...v))}`);

type Inner = { read(b: GPUBuffer, size: number, offset?: number): Promise<ArrayBuffer>; storage: { counterBuffer: GPUBuffer } };
interface Physics { nonFinite: number; dynamic: number; under: number; maxSpeed: number; kinetic: number; deepest: number; pos: Float32Array }
interface Run { build: ClashFallback; ms: number[]; pending: number[]; held: number; med: number; over: [number, number, number]; worst: { step: number; ms: number }; physics: Physics; load: string; jobs: number; bodies: number }

/** The state at the end of a run (the header's physics list). */
function physics(b: Float32Array): Physics {
  const n = b.length / BODY_FLOATS;
  const p: Physics = { nonFinite: 0, dynamic: 0, under: 0, maxSpeed: 0, kinetic: 0, deepest: -Infinity, pos: new Float32Array(n * 3) };
  for (const x of b) if (!Number.isFinite(x)) p.nonFinite++;
  for (let i = 0; i < n; i++) {
    const o = i * BODY_FLOATS;
    p.pos.set(b.subarray(o + B_POS, o + B_POS + 3), i * 3);
    const m = b[o + B_SIZE + 3];
    if (!(m > 0)) { p.pos[i * 3] = NaN; continue; }
    p.dynamic++;
    const z = b[o + B_POS + 2];
    if (z < FLOOR_TOP) p.under++;
    const v = b.subarray(o + B_VEL, o + B_VEL + 3), w = b.subarray(o + B_ANGVEL, o + B_ANGVEL + 3), I = b.subarray(o + B_MOMENT, o + B_MOMENT + 3);
    p.maxSpeed = Math.max(p.maxSpeed, Math.hypot(v[0], v[1], v[2]));
    p.kinetic += 0.5 * m * (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]) + 0.5 * (I[0] * w[0] * w[0] + I[1] * w[1] * w[1] + I[2] * w[2] * w[2]);
    const shape = b[o + B_ANGVEL + 3], s = b.subarray(o + B_SIZE, o + B_SIZE + 3);
    if (shape === SHAPE_SPHERE) p.deepest = Math.max(p.deepest, FLOOR_TOP - (z - s[2] / 2));
    else if (shape === SHAPE_BOX) {
      // The box's lowest corner: the world z row of its rotation against its half extents
      const [qx, qy, qz, qw] = b.subarray(o + B_ROT, o + B_ROT + 4);
      const zx = 2 * (qx * qz - qw * qy), zy = 2 * (qy * qz + qw * qx), zz = 1 - 2 * (qx * qx + qy * qy);
      p.deepest = Math.max(p.deepest, FLOOR_TOP - (z - 0.5 * (Math.abs(zx) * s[0] + Math.abs(zy) * s[1] + Math.abs(zz) * s[2])));
    }
  }
  return p;
}

/** Dynamic bodies of `a` over `d` metres from where `b` has them. */
function apart(a: Physics, b: Physics, d: number): number {
  let n = 0;
  for (let i = 0; i < a.pos.length; i += 3) {
    if (Number.isNaN(a.pos[i]) || Number.isNaN(b.pos[i])) continue;
    if (!(Math.hypot(a.pos[i] - b.pos[i], a.pos[i + 1] - b.pos[i + 1], a.pos[i + 2] - b.pos[i + 2]) <= d)) n++;
  }
  return n;
}

async function one(name: string, build: ClashFallback): Promise<Run> {
  const scene = allScenes3D.find((s) => s.name === name);
  if (!scene) throw new Error(`no playground scene named ${name}`);
  const own = typeof scene.params === 'function' ? scene.params(scene.options ?? {}) : scene.params;
  const params = { ...gpuParams3D(), up: REF_UP, ...backendParams3D('gpu'), ...(own ?? {}) };
  const at = load(), jobs = gpuJobs();
  const sim = createGpuSim3D(gpu, name, params, undefined, undefined, undefined, build === 'serial' ? {} : { clashFallback: build });
  const s = sim.solver as unknown as Inner;
  const ms: number[] = [], pending: number[] = [];
  let held = 0;
  for (let n = 1; n <= STEPS; n++) {
    await gpu.queue.onSubmittedWorkDone();
    const t = performance.now();
    Object.assign(sim.params, params);
    sim.step();
    await gpu.queue.onSubmittedWorkDone();
    ms.push(performance.now() - t);
    const c = new Uint32Array(await s.read(s.storage.counterBuffer, COUNTER_WORDS * 4));
    const h = c[C_STEP_HELD] !== 0;
    if (h) held++;
    pending.push(h ? 0 : c[C_CLASHES]);
  }
  const ph = physics(await sim.solver.readBodies());
  const bodies = sim.solver.bodyCount;
  sim.destroy();
  const late = ms.slice(10), med = median(late);
  const over = [2, 5, 10].map((k) => late.filter((x) => x > k * med).length) as [number, number, number];
  const worstMs = Math.max(...late);
  return { build, ms, pending, held, med, over, worst: { step: 11 + late.indexOf(worstMs), ms: worstMs }, physics: ph, load: at, jobs, bodies };
}

const pendingSteps = (r: Run) => r.pending.map((p, i) => ({ step: i + 1, p, ms: r.ms[i] })).filter((x) => x.p > 0);

for (const name of SCENES) {
  console.log(`\n## ${name}: ${RUNS} runs a build, interleaved, ${STEPS} steps`);
  const runs: Run[] = [];
  for (let k = 0; k < RUNS; k++) {
    for (const build of BUILDS) {
      const r = await one(name, build);
      runs.push(r);
      const pend = pendingSteps(r), late = pend.filter((x) => x.step > 10);
      const quietOver5 = r.ms.filter((x, i) => i >= 10 && r.pending[i] === 0 && x > 5 * r.med).length;
      console.log(`\n${build} run ${k + 1} (${r.bodies} body slots; ${r.load}, other GPU jobs ${r.jobs}): median ${f2(r.med)} ms; steps 11-${STEPS} over 2× ${r.over[0]}, 5× ${r.over[1]}, 10× ${r.over[2]}; worst step ${r.worst.step} ${f2(r.worst.ms)} ms (${f2(r.worst.ms / r.med)}×); held ${r.held}; without pending bodies over 5×: ${quietOver5}`);
      console.log(`  pending steps ${pend.length} (after step 10: ${late.length}; after step 20: ${late.filter((x) => x.step > 20).length}); after step 10 worst ${late.length ? `${f2(Math.max(...late.map((x) => x.ms)) / r.med)}×` : '-'}, after step 20 worst ${late.some((x) => x.step > 20) ? `${f2(Math.max(...late.filter((x) => x.step > 20).map((x) => x.ms)) / r.med)}×` : '-'}`);
      console.log(`  step:pending(ms) ${pend.map((x) => `${x.step}:${x.p}(${f2(x.ms)})`).join(' ') || '-'}`);
      const over2 = r.ms.map((x, i) => ({ step: i + 1, x })).filter((y) => y.step > 10 && y.x > 2 * r.med);
      console.log(`  steps over 2× (step:ms, * pending): ${over2.slice(0, 60).map((y) => `${y.step}${r.pending[y.step - 1] > 0 ? '*' : ''}:${f2(y.x)}`).join(' ') || '-'}${over2.length > 60 ? ' …' : ''}`);
      const p = r.physics, base = runs[0].physics;
      console.log(`  step ${STEPS}: non-finite ${p.nonFinite}; dynamic ${p.dynamic}, under the floor's top ${p.under}; highest speed ${p.maxSpeed.toFixed(3)} m/s; kinetic energy ${p.kinetic.toFixed(1)}; deepest floor penetration ${(p.deepest * 1000).toFixed(1)} mm; from serial run 1: over 1 cm ${apart(p, base, 0.01)}, over 1 m ${apart(p, base, 1)}`);
    }
  }
  console.log(`\n### ${name}: summary`);
  for (const build of BUILDS) {
    const rs = runs.filter((r) => r.build === build);
    const lists = rs.map((r) => pendingSteps(r).map((x) => `${x.step}:${x.p}`).join(' '));
    console.log(`${build}: median ${range(rs.map((r) => r.med), f2)} ms (middle run ${f2(median(rs.map((r) => r.med)))}); over 2× ${range(rs.map((r) => r.over[0]))}, 5× ${range(rs.map((r) => r.over[1]))}, 10× ${range(rs.map((r) => r.over[2]))}; worst ${range(rs.map((r) => r.worst.ms), f2)} ms (${range(rs.map((r) => r.worst.ms / r.med), f2)}×); pending steps after step 10 ${range(rs.map((r) => pendingSteps(r).filter((x) => x.step > 10).length))}; pending lists ${lists.every((l) => l === lists[0]) ? 'the same in every run' : 'differ between runs'}`);
    console.log(`  step ${STEPS}: non-finite ${range(rs.map((r) => r.physics.nonFinite))}; under the floor's top ${range(rs.map((r) => r.physics.under))}; highest speed ${range(rs.map((r) => r.physics.maxSpeed), (x) => x.toFixed(2))} m/s; kinetic energy ${range(rs.map((r) => r.physics.kinetic), (x) => x.toFixed(0))}; deepest floor penetration ${range(rs.map((r) => r.physics.deepest * 1000), (x) => x.toFixed(1))} mm; over 1 cm from serial run 1: ${rs.map((r) => apart(r.physics, runs[0].physics, 0.01)).join(', ')} of ${rs[0].physics.dynamic}; from the build's own first run: ${rs.map((r) => apart(r.physics, rs[0].physics, 0.01)).join(', ')}`);
  }
  const mid = (b: ClashFallback) => median(runs.filter((r) => r.build === b).map((r) => r.med));
  console.log(`parallel / serial median (middle runs): ${(mid('parallel') / mid('serial')).toFixed(3)}`);
}
console.log(`\nend: ${load()}, other GPU jobs ${gpuJobs()}`);
process.exit(0);
