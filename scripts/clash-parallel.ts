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
// First run (2026-12-05, the three scenes, 3 runs a build; load averages 2.1-3.7, no other GPU test process).
//   Q1 held: medians 9.24-9.35 ms; 38 pending steps after step 10; 32-33 steps over 10 times; worst 404-408 ms.
//   Q2: no step over 5 times the median, as predicted (worst 38-41 ms at step 20, 4.1-4.4 times; serial's worst 404-408
//      ms). MISSED (2026-12-05) on the steps over 2 times: 23-28, not at most 12, in steps 14-27 and 391-405; serial
//      has the same two runs of steps without pending bodies at 2-3 times (21-26, 393-403). MISSED (2026-12-05) on
//      "every pending step after step 20 under 1.5 times": the worst were 2.16, 2.10 and 1.60 times (steps 401-406 and
//      390-391, inside that second run of slow steps).
//   Q3 held in Brick Ring 110k (0.998) and Ragdolls on Cloth (1.016). MISSED (2026-12-05) in Brick Ring 28k: 1.090
//      (parallel 3.48-3.63 ms, serial 3.21-3.26).
//   Q4 held for serial (the same pending lists, no body over 1 cm from the first run's, in all three scenes) and for
//      parallel in Brick Ring 110k (serial's counts through step 19; 25, 27 and 36 pending steps after step 10) and
//      Ragdolls on Cloth (serial's whole list). MISSED (2026-12-05) in Brick Ring 28k: step 10 itself is pending (12
//      bodies) and the builds part there; parallel's next pending steps are 233 and 234, serial's is 231.
//   Q5: no non-finite word; kinetic energy (6.48-6.54 M against 6.44 M) and highest speed (31.7-35.0 against 33.1
//      m/s) within the factor; 72-74% of the bodies over 1 cm from serial's, and the parallel runs as far from each
//      other: held. MISSED (2026-12-05): bodies under the floor's top, 9 in serial and 19-25 in parallel, not 0; and
//      the deepest floor penetration, 1.50-1.64 m in parallel against serial's 1.08 m, not within 2 cm. Both measures
//      count bodies thrown past the slab's edge and falling (Brick Ring 28k: 233 and 196 bodies, 127 m and 102 m
//      "deep"); the second run counts over the slab only.
//   Q6 held for serial (step 231, 6.8-7.1 times). MISSED (2026-12-05) for parallel in one run of three: step 15 (no
//      pending bodies) cost 3.44 times the median; 2.19 and 2.01 times in the others.
//   Q7 held on the 7 pending steps (101-110) and on parallel (pending steps at most 1.07 times, no step over 1.61).
//      MISSED (2026-12-05) on serial's range: steps 108 and 110 cost 6.0-6.3 times, the other five 8.5-11.8.
//   Q8 held: at most 1.
//   Not predicted: in Brick Ring 28k and Ragdolls on Cloth the three parallel runs ended in the same state as each
//   other (no body over 1 cm apart), though not serial's; in Brick Ring 110k they did not.
//
// Second run, predictions before it (2026-12-05). Added measures: the run's median over steps 11-100, 101-300 and
// 301-600; the colour cap, the colouring rounds and the contacts at step 600; bodies differing at all from the first
// serial run's; and the two floor measures again over the slab only (centre within the ground slab's edges).
//   Q9  Box Pile (32k), which leaves no body pending: none pending in either build; at step 600 no body differs
//       from the first serial run's in any run of either build; parallel / serial median 0.98-1.02. So a step
//       without pending bodies costs the same with the option.
//   Q10 Brick Ring 28k again: parallel / serial 1.05-1.12, and it is the scene's state, not the kernels: at step 600
//       parallel has a higher colour cap, more rounds or at least 3% more contacts than serial.
//   Q11 Over the slab, Brick Ring 28k and 110k: no dynamic body's centre under the floor's top in either build;
//       deepest floor penetration under 50 mm in serial, and parallel's at most serial's + 20 mm.
//
// Second run (2026-12-05, Box Pile (32k), Brick Ring (28k), Brick Ring (110k), 3 runs a build; load averages 1.7-2.4,
// no other GPU test process).
//   Q9  held: no pending body, no body differing in any run, parallel / serial 1.002 (5.02-5.06 ms in both).
//   Q10 MISSED (2026-12-05), both parts: the ratio was 1.048 (parallel 3.20-3.39 ms, serial 3.14-3.19), and at step
//       600 parallel had the lower cap (13 against 14), the same rounds (4) and 2% fewer contacts (272,698 against
//       278,044). The medians agree over steps 11-100 and 101-300 (within 1%); over 301-600 parallel's three runs,
//       which end in one state, cost 3.13, 3.37 and 3.50 ms against serial's 3.05-3.11. Not explained.
//   Q11 held in Brick Ring 28k (none under the floor's top; 34.7 mm serial, 40.8 mm parallel). MISSED (2026-12-05) in
//       Brick Ring 110k: serial's deepest point over the slab is 468 mm under the floor's top, not under 50 mm
//       (parallel's 281-412 mm), and one parallel run of three has 1 body's centre under it (serial none).
//   The first run's timings repeated: Brick Ring 110k serial 9.36-9.39 ms with 32 steps over 10 times and a worst
//   of 406-408 ms; parallel 9.19-9.42 ms, none over 5 times, worst 38-41 ms (step 20).
//
// Third run, on a quiet GPU (2026-12-06, the three scenes, 5 runs a build; this worker is the only GPU job, checked
// with ps before the run). Script fix first, same date: `clashFallback` has defaulted to 'parallel' since #387 and
// one() passed nothing for 'serial', so from #387 on this script's "serial" arm ran 'parallel'. Both arms now pass
// the option explicitly (the two runs above predate #387 and are as labelled). The header's first line is history:
// 'serial' is no longer the default. Predictions before this run, a clean record of what the new default bought:
//   Q12 Brick Ring 110k serial, every run: median 9.2-9.5 ms; 38 pending steps after step 10; 32-33 steps over 10
//       times the median; worst step 400-410 ms. Its 5 medians agree within 1%.
//   Q13 Brick Ring 110k parallel, every run: median within 1% of serial's middle run (0.99-1.01); no step over 5
//       times; 23-28 over 2 times; worst step 36-42 ms, at step 20. Its 5 medians agree within 1%.
//   Q14 Brick Ring 28k: serial median 3.14-3.26 ms, 1 pending step after step 10 (231) at 22-23 ms, its 5 medians
//       within 2%; parallel's 5 medians do NOT agree within 1% (3.13-3.63 ms on 2026-12-05), its worst step under
//       12 ms; parallel / serial of the middle runs 0.98-1.06, so by the 1% rule the ratio does not count.
//   Q15 Ragdolls on Cloth: serial 7 pending steps (101-110) at 36-72 ms each, median 6.1-6.5 ms; parallel no step of
//       11-600 over 2 times its median, worst under 11 ms; parallel / serial of the middle runs 0.98-1.03; each
//       build's 5 medians within 3% (not within 1%: the cloth scene's medians ranged 6.24-7.15 ms on 2026-12-05).
//   Q16 Serial repeats itself in all three scenes (the same pending lists, no body over 1 cm from serial run 1).
//
// Third run, results (2026-12-06, 12:58-13:02, load averages 4.7-7.9, no other GPU test process at any run's start;
// before the workers' GPU lock existed).
//   Q12 38 pending steps, 32 steps over 10 times, 5 medians within 0.5%: held. MISSED (2026-12-06) on the median
//       (9.48-9.53 ms, not 9.2-9.5) and the worst step (410.1-411.9 ms, not 400-410).
//   Q13 No step over 5 times, worst 38.7-41.3 ms at step 20, 5 medians within 0.6%: held. MISSED (2026-12-06) on
//       "every run within 1% of serial's middle" (9.37-9.43 against 9.50 ms: 0.986-0.993; middle runs 0.991) and on
//       the steps over 2 times (23-29, not 23-28).
//   Q14 Parallel's medians 3.33-3.40 ms (2.1%, so the ratio 1.038 does not count), worst 7.3-8.1 ms, serial's within
//       0.6%: held. MISSED (2026-12-06) on serial's median (3.25-3.27 ms, not 3.14-3.26) and step 231 (22.7-23.2 ms).
//   Q15 7 pending steps, parallel none over 2 times, ratio 1.011: held. MISSED (2026-12-06) on serial's pending steps
//       (37-88 ms, not 36-72: its fifth run), on parallel's worst (11.09 ms, not under 11) and on the spreads: serial
//       6.10-6.44 ms (5.6%) and parallel 6.13-6.73 ms (9.8%), the fourth and fifth runs of both higher. So the cloth
//       scene's ratio does not count either. Serial's fifth run has one step (421, nothing pending) at 508 ms.
//   Q16 held in all three scenes.
//
//   node --experimental-transform-types --no-warnings scripts/clash-parallel.ts [scene name,...] [runs]

import { createGpuSim3D } from '../src/avbd3d/gpu/sim.ts';
import { B_ANGVEL, B_MOMENT, B_POS, B_ROT, B_SIZE, B_VEL, BODY_FLOATS, C_STEP_HELD, SHAPE_BOX, SHAPE_SPHERE } from '../src/avbd3d/gpu/layout.ts';
import { type ClashFallback, gpuParams3D, REF_UP } from '../src/avbd3d/gpu/solver.ts';
import { allScenes3D } from '../src/avbd3d/sim.ts';
import { C_CLASHES, C_CONTACTS, COUNTER_WORDS } from '../src/core/gpu-layout.ts';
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

type Inner = { colorCap: number; colorRounds: number; read(b: GPUBuffer, size: number, offset?: number): Promise<ArrayBuffer>; storage: { counterBuffer: GPUBuffer } };
interface Physics { nonFinite: number; dynamic: number; under: number; maxSpeed: number; kinetic: number; deepest: number; underOnSlab: number; deepestOnSlab: number; pos: Float32Array }
interface Run { build: ClashFallback; ms: number[]; pending: number[]; held: number; med: number; over: [number, number, number]; worst: { step: number; ms: number }; physics: Physics; load: string; jobs: number; bodies: number; windows: [number, number, number]; cap: number; rounds: number; contacts: number }

/** The state at the end of a run (the header's physics list). */
function physics(b: Float32Array): Physics {
  const n = b.length / BODY_FLOATS;
  const p: Physics = { nonFinite: 0, dynamic: 0, under: 0, maxSpeed: 0, kinetic: 0, deepest: -Infinity, underOnSlab: 0, deepestOnSlab: -Infinity, pos: new Float32Array(n * 3) };
  for (const x of b) if (!Number.isFinite(x)) p.nonFinite++;
  // The ground slab: the widest body without mass
  let slab = -1;
  for (let i = 0; i < n; i++) if (!(b[i * BODY_FLOATS + B_SIZE + 3] > 0) && (slab < 0 || b[i * BODY_FLOATS + B_SIZE] > b[slab * BODY_FLOATS + B_SIZE])) slab = i;
  const so = slab * BODY_FLOATS;
  const onSlab = (x: number, y: number) => slab >= 0 && Math.abs(x - b[so + B_POS]) < b[so + B_SIZE] / 2 && Math.abs(y - b[so + B_POS + 1]) < b[so + B_SIZE + 1] / 2;
  for (let i = 0; i < n; i++) {
    const o = i * BODY_FLOATS;
    p.pos.set(b.subarray(o + B_POS, o + B_POS + 3), i * 3);
    const m = b[o + B_SIZE + 3];
    if (!(m > 0)) { p.pos[i * 3] = NaN; continue; }
    p.dynamic++;
    const z = b[o + B_POS + 2];
    const on = onSlab(b[o + B_POS], b[o + B_POS + 1]);
    if (z < FLOOR_TOP) { p.under++; if (on) p.underOnSlab++; }
    const v = b.subarray(o + B_VEL, o + B_VEL + 3), w = b.subarray(o + B_ANGVEL, o + B_ANGVEL + 3), I = b.subarray(o + B_MOMENT, o + B_MOMENT + 3);
    p.maxSpeed = Math.max(p.maxSpeed, Math.hypot(v[0], v[1], v[2]));
    p.kinetic += 0.5 * m * (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]) + 0.5 * (I[0] * w[0] * w[0] + I[1] * w[1] * w[1] + I[2] * w[2] * w[2]);
    const shape = b[o + B_ANGVEL + 3], s = b.subarray(o + B_SIZE, o + B_SIZE + 3);
    let depth = -Infinity;
    if (shape === SHAPE_SPHERE) depth = FLOOR_TOP - (z - s[2] / 2);
    else if (shape === SHAPE_BOX) {
      // The box's lowest corner: the world z row of its rotation against its half extents
      const [qx, qy, qz, qw] = b.subarray(o + B_ROT, o + B_ROT + 4);
      const zx = 2 * (qx * qz - qw * qy), zy = 2 * (qy * qz + qw * qx), zz = 1 - 2 * (qx * qx + qy * qy);
      depth = FLOOR_TOP - (z - 0.5 * (Math.abs(zx) * s[0] + Math.abs(zy) * s[1] + Math.abs(zz) * s[2]));
    }
    p.deepest = Math.max(p.deepest, depth);
    if (on) p.deepestOnSlab = Math.max(p.deepestOnSlab, depth);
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
  const sim = createGpuSim3D(gpu, name, params, undefined, undefined, undefined, { clashFallback: build });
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
  const contacts = new Uint32Array(await s.read(s.storage.counterBuffer, COUNTER_WORDS * 4))[C_CONTACTS];
  const cap = s.colorCap, rounds = s.colorRounds;
  const windows = [[10, 100], [100, 300], [300, STEPS]].map(([a, z]) => median(ms.slice(a, z))) as [number, number, number];
  const bodies = sim.solver.bodyCount;
  sim.destroy();
  const late = ms.slice(10), med = median(late);
  const over = [2, 5, 10].map((k) => late.filter((x) => x > k * med).length) as [number, number, number];
  const worstMs = Math.max(...late);
  return { build, ms, pending, held, med, over, worst: { step: 11 + late.indexOf(worstMs), ms: worstMs }, physics: ph, load: at, jobs, bodies, windows, cap, rounds, contacts };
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
      console.log(`  median over steps 11-100 ${f2(r.windows[0])}, 101-300 ${f2(r.windows[1])}, 301-${STEPS} ${f2(r.windows[2])} ms; at step ${STEPS}: colour cap ${r.cap}, rounds ${r.rounds}, contacts ${r.contacts}; differing at all from serial run 1: ${apart(p, base, 0)}; over the slab: under the floor's top ${p.underOnSlab}, deepest floor penetration ${(p.deepestOnSlab * 1000).toFixed(1)} mm`);
    }
  }
  console.log(`\n### ${name}: summary`);
  for (const build of BUILDS) {
    const rs = runs.filter((r) => r.build === build);
    const lists = rs.map((r) => pendingSteps(r).map((x) => `${x.step}:${x.p}`).join(' '));
    console.log(`${build}: median ${range(rs.map((r) => r.med), f2)} ms (middle run ${f2(median(rs.map((r) => r.med)))}); over 2× ${range(rs.map((r) => r.over[0]))}, 5× ${range(rs.map((r) => r.over[1]))}, 10× ${range(rs.map((r) => r.over[2]))}; worst ${range(rs.map((r) => r.worst.ms), f2)} ms (${range(rs.map((r) => r.worst.ms / r.med), f2)}×); pending steps after step 10 ${range(rs.map((r) => pendingSteps(r).filter((x) => x.step > 10).length))}; pending lists ${lists.every((l) => l === lists[0]) ? 'the same in every run' : 'differ between runs'}`);
    console.log(`  step ${STEPS}: non-finite ${range(rs.map((r) => r.physics.nonFinite))}; under the floor's top ${range(rs.map((r) => r.physics.under))}; highest speed ${range(rs.map((r) => r.physics.maxSpeed), (x) => x.toFixed(2))} m/s; kinetic energy ${range(rs.map((r) => r.physics.kinetic), (x) => x.toFixed(0))}; deepest floor penetration ${range(rs.map((r) => r.physics.deepest * 1000), (x) => x.toFixed(1))} mm; over 1 cm from serial run 1: ${rs.map((r) => apart(r.physics, runs[0].physics, 0.01)).join(', ')} of ${rs[0].physics.dynamic}; from the build's own first run: ${rs.map((r) => apart(r.physics, rs[0].physics, 0.01)).join(', ')}`);
    console.log(`  medians over steps 11-100 ${range(rs.map((r) => r.windows[0]), f2)}, 101-300 ${range(rs.map((r) => r.windows[1]), f2)}, 301-${STEPS} ${range(rs.map((r) => r.windows[2]), f2)} ms; at step ${STEPS}: colour cap ${range(rs.map((r) => r.cap))}, rounds ${range(rs.map((r) => r.rounds))}, contacts ${range(rs.map((r) => r.contacts))}; differing at all from serial run 1: ${rs.map((r) => apart(r.physics, runs[0].physics, 0)).join(', ')}; over the slab: under the floor's top ${range(rs.map((r) => r.physics.underOnSlab))}, deepest floor penetration ${range(rs.map((r) => r.physics.deepestOnSlab * 1000), (x) => x.toFixed(1))} mm`);
  }
  const mid = (b: ClashFallback) => median(runs.filter((r) => r.build === b).map((r) => r.med));
  console.log(`parallel / serial median (middle runs): ${(mid('parallel') / mid('serial')).toFixed(3)}`);
}
console.log(`\nend: ${load()}, other GPU jobs ${gpuJobs()}`);
process.exit(0);
