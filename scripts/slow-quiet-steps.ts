// What the slow steps with nothing pending cost on Brick Ring (STE-3768, measurement only: no change under src/, no
// test change; docs/FINDINGS.md 2026-12-05 "`clashFallback: 'parallel'`" left three things unexplained):
//   1. with 'parallel', Brick Ring (110k)'s steps 14-20 still cost 19-41 ms (2-4.4 times the median);
//   2. in both builds its steps 21-27 and about 391-405 run at 2-3 times the median with no pending bodies;
//   3. Brick Ring (28k)'s median is 5-9% higher with 'parallel', only in steps 301-600.
// The lead's guess, to be tested and not assumed: after a readback reporting clashes adaptColors doubles the
// Jones-Plassmann rounds (up to 32) and grows the colour cap by at least 4, so the next steps pay for extra colouring
// rounds and extra (mostly empty) colour dispatches until three quiet readbacks shrink them; contact, pair and manifold
// capacity growth (buffer reallocation, bind-group rebuilds) may account for others; more pending bodies under
// 'parallel' may keep the rounds high for longer.
// Headless Dawn on the M4 Max only; nothing here says anything about an M1 or a GTX 1080. Nothing runs in a browser.
//
// Scenes: the playground's Brick Ring (110k) and Brick Ring (28k), through createGpuSim3D with the parameters the page
// sets (gpuParams3D, z up, the GPU backend's, the scene's own), as scripts/clash-parallel.ts. 600 steps, one step a
// "frame", the GPU awaited after every step (so the sim's readback every 10 steps lands before the next step).
// Per step: the colour cap, the rounds and the pair, manifold and contact capacities the step ran with (read before
// it; "grew" marks a step whose capacities differ from the step before's: the readback after the step before
// reallocated); wall time from submit to queue done; then the counters, read raw: pairs, manifolds, contacts, bodies
// pending after the rounds (C_CLASHES), colours counted (C_NUM_COLORS), overflow bits. In "profiled" runs, also the
// solver's own timestamp-query split of every step (profileNextStep: collision, adjacency, colouring, solve; the sim's
// own request every 30 steps is passed on to it); "the rest" is wall time less the profile's total. A profiled step
// runs as four compute passes where a plain one runs as one, so the profiled runs give the split and the plain runs
// the times.
// "Median" is the run's own over steps 11-600 (steps 1-10 include pipeline compilation). A step is "slow" over 1.5
// times it, "quiet" with no pending body. "Excess" is a step's time less the median; a window's excess is the sum over
// its slow steps.
//
// Script-only overrides (nothing under src/ is patched: these wrap or set the solver's own fields from here, so they
// are not shipped behaviour and not proposals):
//   rounds4     colorRounds held at 4 (the settled value) from the first step: adaptColors runs, then the rounds are
//               put back. Removes the extra rounds; may leave more bodies pending.
//   rounds32    colorRounds held at 32 from the first step. Every step pays the most rounds, so if the rounds are the
//               slow steps' cost the median rises to meet them; never more pending bodies than shipped.
//   capmax      colorCap held at the highest cap any base run of the scene reached (the rounds adapt as shipped).
//               Every step pays every colour dispatch: as rounds32, for the cap.
//   presized    pair, manifold and contact storage allocated before the first step at the largest capacities any
//               base run of the scene reached (adapt left as shipped: growth past that is printed).
//   noposes     the sim's readback every 10 steps copies the counters only (needPoses and needJoints off): without
//               the 17.6 MB body-buffer copy at 110k bodies.
//   Dose: one serial run to step 600 as shipped, then adaptColors held off and blocks of 20 steps at rounds 4, 8, 16
//   and 32 and at the settled cap +0, +4 and +8 (the first 5 steps of a block dropped), with the settled setting
//   repeated first, in the middle and last as the drift control. Gives the cost of a round and of an empty colour.
//
// Predictions, stated and committed before the first run (2026-12-06). The lead's guess is tested by R3-R6; R7 is my
// own. A miss is recorded as missed with the date.
//   R1  Timestamp queries work under headless Dawn: every step of a profiled run returns a profile, and in Brick Ring
//       110k the median of "the rest" (wall less the profile's total) over steps 11-600 is under 1 ms.
//   R2  The rounds' path in Brick Ring 110k, both builds, every base run: 16 through step 20 (no clash at the step-10
//       readback), 32 over steps 21-50, and not back at 4 before step 231. So steps 21-27 run with the same rounds as
//       steps 28-50.
//   R3  The split of the slow quiet steps (profiled runs, Brick Ring 110k, steps 21-30 and 385-410, both builds):
//       colouring is under 25% of their excess (each phase's time less that phase's median over steps 11-600); the
//       largest share is solve's or collision's.
//   R4  Dose, Brick Ring 110k: a round costs 10-60 µs and an empty colour 45-230 µs (0.5-2.5% of the median step). So
//       28 extra rounds and 8 extra colours cost under 3.6 ms, which is not the 9-24 ms the slow quiet steps cost
//       over the median.
//   R5  rounds32 raises Brick Ring 110k's median by under 20%, capmax by under 20%; under each, and under rounds4,
//       the quiet steps of 21-30 and 385-410 over 2 times the BASE median (same build, middle base run) number at
//       least 70% of base's. So holding the rounds or the cap does not remove them.
//   R6  Capacities: in Brick Ring 110k's base runs storage grows after the readback at step 10 or 20 and after one of
//       steps 380-400. presized has no growth after step 1 and removes under half of the excess of the quiet slow
//       steps in 21-30 and 385-410.
//   R7  My own guess: those steps are the smash's work. On the slow quiet steps of 21-27 the contacts counted are at
//       least 1.15 times the median contacts of steps 31-60, or the colours counted at least 1.5 times theirs.
//   R8  Item 1: 'parallel' steps 14-20 have the same largest phase of excess as steps 21-27 (profiled runs).
//   R9  Item 3 is not real: with 6 runs a build in Brick Ring 28k (order alternating), the builds' ranges of the
//       median over steps 301-600 overlap, and parallel / serial of the middle runs is nearer 1 than the larger of the
//       two builds' own spreads (highest run / lowest run - 1).
//   R10 The rounds stay high no longer under 'parallel': in Brick Ring 110k the steps of 11-600 run with more than 4
//       rounds number within 60 of serial's (middle runs).
//   R11 A/A: the base runs' medians of a build agree within 2% in Brick Ring 110k; noposes changes the median by
//       under 2% and removes none of the slow quiet steps.
// Bounds: a ratio between settings counts only where the same setting's runs agree within 1%; the load averages and
// other GPU test processes at each run's start are printed.
//
// First run (2026-12-06, Brick Ring 110k; load averages 2.2-4.4 through the base and profiled runs, then 9-10: another
// worker's GPU script (scripts/clash-parallel-safety.ts, from another worktree) started three minutes in and ran through
// everything after the base runs. So the overrides, the dose and Brick Ring 28k of this run do not count for timing
// (the override controls' medians ran 10.8-53 ms, the dose's control drifted 12.7%); they are run again below.)
//   R1  Profiles landed on 600 of 600 steps. MISSED (2026-12-06) on "the rest under 1 ms": 1.12-1.13 ms.
//   R2  held: 16 through step 20, 32 over 21-50, 4 from step 231, in every base run of both builds.
//   R3  Colouring is 4-6% of the slow quiet steps' excess: held. MISSED (2026-12-06) on the largest share: it is
//       neither solve's (3-11%) nor collision's (0-1%) but ADJACENCY's, 77-87% (0.33-0.39 ms on a normal step, up to
//       15-17 ms on steps 14-23 and 392-405).
//   R6  MISSED (2026-12-06): storage never grew in any run (pairs 1,766,810, manifolds 345,301, contacts 1,726,504
//       from step 1 to 600), so `presized` allocates what is already there and tests nothing.
//   R7  MISSED (2026-12-06): on steps 21-27 the contacts are 1.00-1.01 times the median of steps 31-60 and the colours
//       counted are the same 14.
//   R8  held: with 'parallel', adjacency is the largest share of steps 14-20's excess (65%; colouring 31%, on steps
//       18-20) as of steps 21-30's (86%).
//   R10 held: 280-310 steps with more than 4 rounds under 'parallel', 310 under serial.
//   R11 held on the A/A (0.7-0.8% a build; medians 11.2-11.4 ms, against 9.2-9.4 ms in clash-parallel.ts' runs of
//       2026-12-05: not explained, the split's phases sum to 10.2 ms). noposes: see the second run.
//   R4, R5, R9: the second run.
//
// Second run, predictions before it (2026-12-06). The adjacency phase ends with sortAdjacency (src/core/
// wgsl-topology.ts): one thread a body insertion-sorts that body's constraint list, which costs the square of the
// list's length, and its comment allows "a few dozen constraints at most". The scene's ball (8 m radius in Brick Ring
// 110k, 4 m in 28k) is a dynamic body touching many bricks at once as it goes through the near wall (steps 11-30) and
// the far wall (about 387-415). Added: the `degree` part (the adjacency's head read after every step of a profiled
// run: the longest constraint list, and the ball's; the ball's colour word; a fit of the adjacency phase's excess
// against the square of the ball's constraints), the `noball` setting (script-only: the scene's ball starts at rest 1
// km off the slab, so nothing is smashed), and the colouring phase's median by rounds on the profiled runs.
//   R12 On every slow quiet step of 21-30 and 385-410 (Brick Ring 110k, both builds) the longest constraint list is
//       the ball's, 300-5,000 constraints; over steps 101-380 (the ball crossing the arena) it has under 50; no other
//       body's list is ever over 64.
//   R13 The adjacency phase's excess over its median is k × (the ball's constraints)²: over the steps with at least
//       100, R² at least 0.9 in each run, and Brick Ring 28k's k within 30% of 110k's.
//   R14 noball, both scenes, both builds: no quiet step over 1.5 times the median in 21-30 or 385-410, no pending step
//       after step 10, and the means of steps 14-20, 21-27 and 391-405 within 10% of the run's median.
//   R15 The steps with colouring over 3 ms (18-20 in the first run, 13.6-14.0 ms at 16 rounds) are the steps the
//       rounds leave the ball itself pending: a pending body walks its whole list twice a round.
//   R16 A round costs under 20 µs in Brick Ring 110k: the colouring phase's median on quiet steps at 32 rounds less
//       that at 4 rounds, over 28 (profiled runs; the ball's constraints under 100).
//   R4, R5, R9 and R11's noposes stand as stated, for this run: the overrides, the dose and Brick Ring 28k again,
//   counting only if no other GPU test process is running (printed with each run).
//
// Second run (2026-12-06, the `degree` part only, both scenes; load averages 11-84 with other workers' GPU test
// suites and scripts running throughout, so NO step time of this run counts; the counts stand).
//   R12 held in Brick Ring 110k: the ball's list is the longest on every slow quiet step (18 of 18 serial, 25 of 25
//       parallel), 387-736 constraints; 1-10 over steps 101-380; no other body's list over 18. (Brick Ring 28k: the
//       ball's list reaches 265-268 at the near wall, step 16, and 150 at the far wall, which it meets before step
//       380; other bodies at most 18.)
//   R13 MISSED (2026-12-06) as stated, on timings that do not count: R² 0.77 and 0.86 in Brick Ring 110k, 0.68-0.70 in
//       28k, whose k was 1.8 times 110k's (74-77 ns against 37-44). After the fact, not predicted: serial repeats
//       itself step for step (all 600 steps' contacts and pending counts equal), so this run's counts were set against
//       the first run's two serial profiled runs (load 3.4-4.2): R² 0.934 and 0.946, k 25.8 and 38.0 ns (the second
//       had two other GPU jobs), and k × constraints² sums to 247 of the 249 ms and 368 of the 370 ms of adjacency
//       excess on the slow quiet steps.
//   R14 noball: no pending step after step 10 in any run of either scene or build (held). In Brick Ring 110k the
//       first run of each build had no slow quiet step in the two windows and the three means within 10% of the
//       median; MISSED (2026-12-06) in the second (1-2 slow quiet steps, steps 391-405 at 1.12-1.30 times, load
//       50-84) and in Brick Ring 28k (1-7 slow quiet steps): timings that do not count.
//   R15 The ball is pending on steps 18, 19 and 20 of Brick Ring 110k and on no other step after step 10, in both
//       builds: held for the first run's profiled steps over 3 ms (18-20, and step 21 at 3.3-3.6 ms in two runs of
//       four, the ball not pending). MISSED (2026-12-06) in this run, where 6-34 other steps were over 3 ms under load.
//   R16 held on the first run's profiled runs (0.33-0.39 ms at 4 rounds, 0.59-0.72 ms at 32: 7-12 µs a round);
//       this run's (19 and 28 µs) do not count.
//   R4, R5, R9, R11's noposes: NOT MEASURED. The overrides, the dose and the Brick Ring 28k A/A ran only under
//       another GPU job (first run) and were not repeated: the machine did not come quiet (load 28-84).
//
// Third run, on a quiet GPU (2026-12-06, parts base,overrides,dose, both scenes; this worker is the only GPU job, checked
// with ps before the run and printed with each run). Script fix first, same date: `clashFallback` has defaulted to
// 'parallel' since #387, and makeSim passed nothing for 'serial', so from #387 on the "serial" arm of this script ran
// 'parallel'. Both arms now pass the option explicitly. (The first and second runs above predate #387 and are as
// labelled.) Predictions before this run:
//   R4, R5, R9 and R11's noposes stand as written above, measured for the first time. My own readings, committed now:
//   S1  A/A, Brick Ring 110k base: each build's 3 medians within 1% of each other, and 9.2-9.8 ms (the 11.2-11.4 ms of
//       the first run was the load, not this script).
//   S2  Brick Ring 110k base: serial 38 pending steps after step 10 in every run; parallel / serial of the middle
//       runs' medians 0.99-1.01.
//   S3  Item 3 (R9) is not real: Brick Ring 28k, 6 runs a build, medians over steps 301-600: parallel / serial of the
//       middle runs 0.97-1.03 and the two builds' ranges overlap. Serial's 6 agree within 2%; parallel's do not agree
//       within 1% (on 2026-12-05 three parallel runs ending in one state cost 3.13-3.50 ms).
//   S4  Dose: a round costs 5-15 µs (the first run's profiles gave 7-12), so R4's range (10-60) may miss low; an empty
//       colour costs under 45 µs, so R4's range (45-230) misses low; the control drifts under 1%.
//   S5  Overrides, Brick Ring 110k: the controls' medians agree within 1% a build; rounds32 raises the median by 1-4%,
//       capmax by under 2%, rounds4 and noposes change it by under 1%, presized by under 1% (it allocates what is
//       there); none removes a quiet slow step of 21-30 or 385-410 (each keeps at least 90% of the control's count).
//
// Third run, results (2026-12-06, 14:44-14:56, under the workers' GPU lock, load averages 2.0-3.9. Every run prints
// "other GPU jobs 1": the count is a pgrep over command lines and matched another worker's wrapper shell waiting on
// the lock; ps showed no other node GPU process when the lock was taken or released. An earlier attempt the same day,
// 13:02-13:13 without the lock, had a CPU test run land on its second round of overrides and is not used.)
//   S1  The A/A held: serial 10.00-10.08 ms (0.8%), parallel 9.86-9.95 ms (0.9%). MISSED (2026-12-06) on the level:
//       not 9.2-9.8 ms (clash-parallel.ts read 9.37-9.53 ms the same afternoon; not explained).
//   S2  38 pending steps in every serial run: held. MISSED (2026-12-06) on the ratio: parallel / serial 0.982.
//   S3, R9  MISSED (2026-12-06). Brick Ring 28k over steps 301-600: serial 3.11-3.14 ms (6 runs, 0.9%), parallel
//       3.15-3.70 ms (17.5%): the ranges do not overlap, and the middle runs' ratio is 1.079. Serial within 2% and
//       parallel not within 1%: held. So parallel is slower there in every run, by 0.3% to 18%; by the 1% rule its
//       ratio does not count as a figure.
//   R4  Brick Ring 28k (control drift 1.5%): a round 1.3-4.5 µs, an empty colour 36-43 µs: MISSED (2026-12-06), both
//       below their ranges. Brick Ring 110k's dose does not count (its control drifted 14%: the first block read
//       10.51 ms). The conclusion held: 28 extra rounds and 8 extra colours cost 0.43-0.44 ms, not 9-24 ms.
//   S4  MISSED (2026-12-06) on a round (1.3-4.5 µs, not 5-15) and on the drift (1.5% and 14%, not under 1%). An empty
//       colour under 45 µs: held in Brick Ring 28k.
//   R5  held: rounds32 raises Brick Ring 110k's median by 0.4-0.7% (serial) and 1.1-1.6% (parallel), capmax by
//       0.7-1.0% and 1.0-3.0%; the quiet steps over 2 times the base median stay (rounds4 12-13 and 9-13 against
//       base's 15-16 and 12-16, rounds32 15-17, capmax 19-26).
//   R11 noposes: the median changes by -1.3% to +1.3% and all 29-30 quiet slow steps stay: held.
//   S5  MISSED (2026-12-06) in part: serial's controls agree within 2.2%, not 1% (parallel's 0.3%); rounds32 serial
//       +0.4-0.7%, not 1-4%; capmax parallel up to 3.0%; noposes and parallel's presized up to 1.3% and 1.2%; and
//       rounds4 leaves 17-20 quiet slow steps of the control's 29-30, because it leaves 69-76 steps pending where
//       the control has 26-43: those steps are still slow, no longer quiet.
//
//   node --experimental-transform-types --no-warnings scripts/slow-quiet-steps.ts [scene name,...] [runs] [parts]
//   parts: base,profile,overrides,dose,degree (default all). SLOW_QUIET_OUT=<dir> also writes every run's rows as JSON.

import { createGpuSim3D } from '../src/avbd3d/gpu/sim.ts';
import { C_MANIFOLDS, C_STEP_HELD } from '../src/avbd3d/gpu/layout.ts';
import { type ClashFallback, gpuParams3D, REF_UP } from '../src/avbd3d/gpu/solver.ts';
import { allScenes3D, sceneData3D } from '../src/avbd3d/sim.ts';
import { C_CLASHES, C_CONTACTS, C_NUM_COLORS, C_OVERFLOW, C_PAIRS, COUNTER_WORDS, PHASES, type StepProfile } from '../src/core/gpu-layout.ts';
import { backendParams3D } from '../src/ui/viewer-ui.ts';
import { device, skip } from '../tests-gpu/device.ts';
import { execSync } from 'node:child_process';
import { mkdirSync, writeFileSync } from 'node:fs';

if (skip || !device) {
  console.log(`skipped: ${skip}`);
  process.exit(0);
}
const gpu = device;
const STEPS = 600;
const SCENES = (process.argv[2] || 'Brick Ring (110k),Brick Ring (28k)').split(',');
const RUNS = Number(process.argv[3] || 3);
const PARTS = (process.argv[4] || 'base,profile,overrides,dose,degree').split(',');
const OUT = process.env.SLOW_QUIET_OUT;
const BUILDS: ClashFallback[] = ['serial', 'parallel'];
/** The windows the question names (Brick Ring 110k), and the rest. */
const WINDOWS: [string, number, number][] = [['11-13', 11, 13], ['14-20', 14, 20], ['21-30', 21, 30], ['31-384', 31, 384], ['385-410', 385, 410], ['411-600', 411, STEPS]];
const load = () => { try { return execSync('uptime').toString().trim().replace(/.*load/, 'load'); } catch { return 'load averages unavailable'; } };
const gpuJobs = () => { try { return Number(execSync("pgrep -f 'node.*(--test|bench|colour-|cap-hits|clash-parallel)' | wc -l").toString().trim()); } catch { return NaN; } };
const f2 = (x: number) => x.toFixed(2);
const median = (v: number[]) => (v.length ? [...v].sort((a, b) => a - b)[v.length >> 1] : NaN);
const range = (v: number[], f: (x: number) => string = String) => (Math.min(...v) === Math.max(...v) ? f(v[0]) : `${f(Math.min(...v))}-${f(Math.max(...v))}`);
const sum = (v: number[]) => v.reduce((a, b) => a + b, 0);

type Inner = {
  colorCap: number; colorRounds: number; pairCapacity: number; manifoldCapacity: number; contactCapacity: number;
  adaptColors(c: unknown): void; allocateContacts(contacts: number, pairs: number, manifolds: number, exact?: boolean): void;
  profileNextStep(cb: (p: StepProfile) => void): void;
  read(b: GPUBuffer, size: number, offset?: number): Promise<ArrayBuffer>; storage: { counterBuffer: GPUBuffer; adjBuffer: GPUBuffer; colorBuffer: GPUBuffer; timing: unknown };
  bodyCount: number; bodies: { dynamic: boolean; sphere: boolean; size: ArrayLike<number> }[];
};
interface Setting { name: string; build: ClashFallback; rounds?: number; cap?: number; presize?: [number, number, number]; noPoses?: boolean; profile?: boolean; degree?: boolean; noBall?: boolean }
/** The adjacency after a step: the longest constraint list and its body, the ball's list, whether the rounds left the ball pending. */
interface Degree { most: number; body: number; ball: number; ballPending: boolean }
interface Row { step: number; ms: number; cap: number; rounds: number; caps: [number, number, number]; grew: boolean; pairs: number; manifolds: number; contacts: number; pending: number; colours: number; overflow: number; held: boolean; profile?: StepProfile; degree?: Degree }
interface Run { setting: Setting; rows: Row[]; med: number; load: string; jobs: number; bodies: number; profiles: number }

function makeSim(name: string, setting: Setting) {
  const scene = allScenes3D.find((s) => s.name === name);
  if (!scene) throw new Error(`no playground scene named ${name}`);
  const own = typeof scene.params === 'function' ? scene.params(scene.options ?? {}) : scene.params;
  const params = { ...gpuParams3D(), up: REF_UP, ...backendParams3D('gpu'), ...(own ?? {}) };
  // noball: the scene's ball (its one dynamic sphere) starts at rest 1 km off the slab, so nothing is smashed
  let data: ReturnType<typeof sceneData3D> | undefined;
  if (setting.noBall) {
    data = sceneData3D(name);
    const ball = data.spec.bodies.find((b) => b.shape === 'sphere' && b.mass > 0);
    if (!ball) throw new Error(`${name} has no ball`);
    ball.position = [ball.position[0] + 1000, ball.position[1], ball.position[2]];
    ball.velocity = [0, 0, 0];
    ball.angularVelocity = [0, 0, 0];
  }
  const sim = createGpuSim3D(gpu, name, params, undefined, undefined, data, { clashFallback: setting.build });
  const s = sim.solver as unknown as Inner;
  // Script-only overrides (the header's list)
  if (setting.rounds !== undefined || setting.cap !== undefined) {
    const adaptColors = s.adaptColors.bind(s);
    const pin = () => {
      if (setting.rounds !== undefined) s.colorRounds = setting.rounds;
      if (setting.cap !== undefined) s.colorCap = setting.cap;
    };
    s.adaptColors = (c) => { adaptColors(c); pin(); };
    pin();
  }
  if (setting.presize) s.allocateContacts(setting.presize[0], setting.presize[1], setting.presize[2]);
  if (setting.noPoses) { sim.needPoses = false; sim.needJoints = false; }
  return { sim, s, params };
}

/** One step, awaited: its row. `profiled`: with the solver's timestamp split (the sim's own request passed on). */
const PENDING_BIT = 256; // src/core/gpu-layout.ts PENDING
/** The scene's ball: its largest dynamic sphere. */
function ballOf(s: Inner): number {
  let ball = -1;
  for (let i = 0; i < s.bodyCount; i++) if (s.bodies[i]?.dynamic && s.bodies[i].sphere && (ball < 0 || s.bodies[i].size[0] > s.bodies[ball].size[0])) ball = i;
  return ball;
}
async function degreeOf(s: Inner): Promise<Degree> {
  // The adjacency's head: each body's list start (src/core/wgsl-topology.ts: start[bodies + 1] | fill | list)
  const start = new Uint32Array(await s.read(s.storage.adjBuffer, (s.bodyCount + 1) * 4));
  let most = 0, body = -1;
  for (let i = 0; i < s.bodyCount; i++) if (start[i + 1] - start[i] > most) { most = start[i + 1] - start[i]; body = i; }
  const ball = ballOf(s);
  const word = ball < 0 ? 0 : new Uint32Array(await s.read(s.storage.colorBuffer, 4, ball * 4))[0];
  return { most, body, ball: ball < 0 ? 0 : start[ball + 1] - start[ball], ballPending: (word & PENDING_BIT) !== 0 };
}

async function stepRow(sim: ReturnType<typeof makeSim>['sim'], s: Inner, params: object, n: number, prev: Row | undefined, profiled: boolean, degree = false): Promise<Row> {
  const cap = s.colorCap, rounds = s.colorRounds;
  const caps: [number, number, number] = [s.pairCapacity, s.manifoldCapacity, s.contactCapacity];
  let landed: Promise<StepProfile | undefined> = Promise.resolve(undefined);
  let restore = () => {};
  if (profiled && s.storage.timing) {
    const own = s.profileNextStep;
    let simCallback: ((p: StepProfile) => void) | null = null;
    landed = new Promise((resolve) => {
      s.profileNextStep.call(s, (p) => { simCallback?.(p); resolve(p); });
      // The sim asks for its own profile every 30 steps: it would replace this one
      (s as { profileNextStep: Inner['profileNextStep'] }).profileNextStep = (cb) => { simCallback = cb; };
      setTimeout(() => resolve(undefined), 5000);
    });
    restore = () => { (s as { profileNextStep: Inner['profileNextStep'] }).profileNextStep = own; };
  }
  await gpu.queue.onSubmittedWorkDone();
  const t = performance.now();
  Object.assign(sim.params, params);
  sim.step();
  await gpu.queue.onSubmittedWorkDone();
  const ms = performance.now() - t;
  restore();
  const profile = profiled ? await landed : undefined;
  const c = new Uint32Array(await s.read(s.storage.counterBuffer, COUNTER_WORDS * 4));
  const held = c[C_STEP_HELD] !== 0;
  return {
    step: n, ms, cap, rounds, caps, grew: !!prev && caps.some((x, i) => x !== prev.caps[i]),
    pairs: c[C_PAIRS], manifolds: c[C_MANIFOLDS], contacts: c[C_CONTACTS], pending: held ? 0 : c[C_CLASHES], colours: c[C_NUM_COLORS], overflow: c[C_OVERFLOW], held, profile,
    degree: degree ? await degreeOf(s) : undefined,
  };
}

async function one(name: string, setting: Setting): Promise<Run> {
  const at = load(), jobs = gpuJobs();
  const { sim, s, params } = makeSim(name, setting);
  const rows: Row[] = [];
  for (let n = 1; n <= STEPS; n++) rows.push(await stepRow(sim, s, params, n, rows[rows.length - 1], !!setting.profile, !!setting.degree));
  const bodies = sim.solver.bodyCount;
  sim.destroy();
  return { setting, rows, med: median(rows.slice(10).map((r) => r.ms)), load: at, jobs, bodies, profiles: rows.filter((r) => r.profile).length };
}

const late = (r: Run) => r.rows.slice(10);
const inWindow = (r: Run, a: number, z: number) => r.rows.filter((x) => x.step >= a && x.step <= z);
const slowQuiet = (r: Run, a: number, z: number, k = 1.5, med = r.med) => inWindow(r, a, z).filter((x) => x.pending === 0 && x.ms > k * med);
const excess = (rows: Row[], med: number) => sum(rows.map((x) => x.ms - med));
/** The quiet steps of the two windows the question names. */
const named = (r: Run, k = 1.5, med = r.med) => [...slowQuiet(r, 21, 30, k, med), ...slowQuiet(r, 385, 410, k, med)];
const path = (rows: Row[], key: (x: Row) => string) => rows.filter((x, i) => i === 0 || key(x) !== key(rows[i - 1])).map((x) => `${x.step}:${key(x)}`).join(' ');
const phaseOf = (x: Row, p: string) => (p === 'rest' ? x.ms - x.profile!.total : (x.profile as unknown as Record<string, number>)[p]);
const SPLIT = [...PHASES, 'rest'];

function describe(r: Run): void {
  const s = r.setting;
  const over = [1.5, 2, 5].map((k) => late(r).filter((x) => x.ms > k * r.med).length);
  const pend = late(r).filter((x) => x.pending > 0);
  console.log(`\n${s.name} ${s.build} (${r.bodies} body slots; ${r.load}, other GPU jobs ${r.jobs}): median ${f2(r.med)} ms; steps 11-${STEPS} over 1.5× ${over[0]}, 2× ${over[1]}, 5× ${over[2]}; pending steps after step 10: ${pend.length}, most pending ${Math.max(0, ...pend.map((x) => x.pending))}; overflow steps ${r.rows.filter((x) => x.overflow).length}; held ${r.rows.filter((x) => x.held).length}${s.profile ? `; profiles landed ${r.profiles} of ${STEPS}` : ''}`);
  console.log(`  medians over steps 11-100 ${f2(median(inWindow(r, 11, 100).map((x) => x.ms)))}, 101-300 ${f2(median(inWindow(r, 101, 300).map((x) => x.ms)))}, 301-${STEPS} ${f2(median(inWindow(r, 301, STEPS).map((x) => x.ms)))} ms`);
  console.log(`  cap/rounds path (step:cap/rounds) ${path(r.rows, (x) => `${x.cap}/r${x.rounds}`)}`);
  console.log(`  capacity path (step:pairs/manifolds/contacts, the step that first ran with them) ${path(r.rows, (x) => x.caps.join('/'))}`);
  console.log(`  steps with more than 4 rounds (11-${STEPS}): ${late(r).filter((x) => x.rounds > 4).length}; colours counted ${range(late(r).map((x) => x.colours))}; contacts ${range(late(r).map((x) => x.contacts))}`);
  console.log(`  window: steps, slow quiet (over 1.5×), their excess ms, slow pending, their excess ms`);
  for (const [label, a, z] of WINDOWS) {
    const q = slowQuiet(r, a, z), p = inWindow(r, a, z).filter((x) => x.pending > 0 && x.ms > 1.5 * r.med);
    console.log(`    ${label}: ${z - a + 1}, ${q.length}, ${f2(excess(q, r.med))}, ${p.length}, ${f2(excess(p, r.med))}`);
  }
  const slow = late(r).filter((x) => x.ms > 1.5 * r.med);
  console.log(`  slow steps (step[* pending count][^ grew]:ms cap/rounds colours contacts): ${slow.slice(0, 80).map((x) => `${x.step}${x.pending ? `*${x.pending}` : ''}${x.grew ? '^' : ''}:${f2(x.ms)} ${x.cap}/r${x.rounds} ${x.colours} ${x.contacts}`).join(' | ') || '-'}${slow.length > 80 ? ' …' : ''}`);
  if (s.profile && r.profiles > 0) {
    const have = late(r).filter((x) => x.profile);
    const base = Object.fromEntries(SPLIT.map((p) => [p, median(have.map((x) => phaseOf(x, p)))]));
    console.log(`  split, median over steps 11-${STEPS} (ms): ${SPLIT.map((p) => `${p} ${f2(base[p])}`).join(', ')}; profile total ${f2(median(have.map((x) => x.profile!.total)))}`);
    for (const [label, a, z] of WINDOWS) {
      for (const kind of ['quiet', 'pending'] as const) {
        const rows = inWindow(r, a, z).filter((x) => x.profile && x.ms > 1.5 * r.med && (kind === 'quiet' ? x.pending === 0 : x.pending > 0));
        if (!rows.length) continue;
        const ex = SPLIT.map((p) => sum(rows.map((x) => phaseOf(x, p) - base[p])));
        const total = sum(ex);
        console.log(`    ${label} slow ${kind} (${rows.length} steps): excess ${f2(total)} ms = ${SPLIT.map((p, i) => `${p} ${f2(ex[i])} (${((100 * ex[i]) / total).toFixed(0)}%)`).join(', ')}`);
      }
    }
    const calm = have.filter((x) => x.pending === 0 && !(x.degree && x.degree.ball >= 100) && phaseOf(x, 'adjacency') < 2 * base.adjacency);
    console.log(`  colouring by rounds, quiet steps with a normal adjacency phase (rounds: steps, median ms): ${[...new Set(calm.map((x) => x.rounds))].sort((a, b) => a - b).map((n) => `${n}: ${calm.filter((x) => x.rounds === n).length}, ${median(calm.filter((x) => x.rounds === n).map((x) => phaseOf(x, 'coloring'))).toFixed(3)}`).join('; ')}`);
    const show = r.rows.filter((x) => x.profile && ((x.step >= 11 && x.step <= 32) || (x.step >= 385 && x.step <= 410) || x.step % 50 === 0));
    console.log(`  per step (step[*pending][^grew] wall = ${SPLIT.join(' + ')}; cap/rounds colours contacts):`);
    for (const x of show) console.log(`    ${x.step}${x.pending ? `*${x.pending}` : ''}${x.grew ? '^' : ''} ${f2(x.ms)} = ${SPLIT.map((p) => f2(phaseOf(x, p))).join(' + ')}; ${x.cap}/r${x.rounds} ${x.colours} ${x.contacts}`);
  }
}

function save(name: string, tag: string, r: Run): void {
  if (!OUT) return;
  mkdirSync(OUT, { recursive: true });
  writeFileSync(`${OUT}/${name.replace(/[^a-z0-9]+/gi, '-')}${tag}.json`, JSON.stringify({ setting: r.setting, med: r.med, load: r.load, jobs: r.jobs, rows: r.rows }));
}

/** The dose (the header): the cost of a round and of an empty colour, on the scene after step 600. */
async function dose(name: string): Promise<void> {
  const { sim, s, params } = makeSim(name, { name: 'dose', build: 'serial' });
  let prev: Row | undefined;
  for (let n = 1; n <= STEPS; n++) prev = await stepRow(sim, s, params, n, prev, false);
  const cap0 = s.colorCap, rounds0 = s.colorRounds, used = prev!.colours;
  let rounds = rounds0, cap = cap0;
  s.adaptColors = () => { s.colorRounds = rounds; s.colorCap = cap; };
  const blocks: [number, number][] = [[rounds0, 0], [32, 0], [rounds0, 4], [16, 0], [rounds0, 8], [rounds0, 0], [8, 0], [32, 8], [4, 0], [rounds0, 4], [32, 0], [rounds0, 0]];
  console.log(`\n### ${name}: dose after step ${STEPS} (settled cap ${cap0}, rounds ${rounds0}, colours counted ${used}; ${load()}, other GPU jobs ${gpuJobs()})`);
  const out: { rounds: number; extra: number; ms: number }[] = [];
  let n = STEPS;
  for (const [r, extra] of blocks) {
    rounds = r; cap = cap0 + extra;
    s.colorRounds = rounds; s.colorCap = cap;
    const ms: number[] = [];
    let pending = 0, colours = 0;
    for (let k = 0; k < 20; k++) {
      prev = await stepRow(sim, s, params, ++n, prev, false);
      if (k >= 5) ms.push(prev.ms);
      pending += prev.pending;
      colours = Math.max(colours, prev.colours);
    }
    out.push({ rounds: r, extra, ms: median(ms) });
    console.log(`  rounds ${r}, cap ${cap} (+${extra}): median ${f2(median(ms))} ms (${range(ms, f2)}); pending ${pending}, colours counted up to ${colours}`);
  }
  sim.destroy();
  const control = out.filter((b) => b.rounds === rounds0 && b.extra === 0).map((b) => b.ms);
  const ctl = median(control);
  const at = (r: number, e: number) => out.filter((b) => b.rounds === r && b.extra === e).map((b) => b.ms);
  console.log(`  control (rounds ${rounds0}, +0) ${control.map(f2).join(', ')} ms: drift ${(100 * (Math.max(...control) / Math.min(...control) - 1)).toFixed(1)}%`);
  for (const r of [8, 16, 32]) if (r !== rounds0 && at(r, 0).length) console.log(`  a round: rounds ${r} against ${rounds0}: ${at(r, 0).map((m) => `${((1000 * (m - ctl)) / (r - rounds0)).toFixed(1)} µs`).join(', ')} a round`);
  for (const e of [4, 8]) if (at(rounds0, e).length) console.log(`  an empty colour: cap +${e}: ${at(rounds0, e).map((m) => `${((1000 * (m - ctl)) / e).toFixed(1)} µs`).join(', ')} a colour`);
  if (at(32, 8).length) console.log(`  rounds 32 and cap +8 together: +${f2(at(32, 8)[0] - ctl)} ms on ${f2(ctl)} ms`);
}

/** Least squares through the origin of y = k x² over (x, y). */
const fitK = (p: [number, number][]) => sum(p.map(([x, y]) => x * x * y)) / sum(p.map(([x]) => x ** 4));
const r2Of = (p: [number, number][], k: number) => {
  const mean = sum(p.map(([, y]) => y)) / p.length;
  return 1 - sum(p.map(([x, y]) => (y - k * x * x) ** 2)) / sum(p.map(([, y]) => (y - mean) ** 2));
};
interface Fit { label: string; k: number; r2: number; points: [number, number][] }
const fits: Fit[] = [];

/**
 * The second run: the constraint lists behind the adjacency phase (profiled runs with the adjacency's head read after
 * every step), and the scene without its ball.
 */
async function degrees(name: string): Promise<Fit[]> {
  const out: Fit[] = [];
  console.log(`\n## ${name}: the longest constraint list a step (profiled, one run a build), and the scene without its ball`);
  for (const build of BUILDS) {
    const r = await one(name, { name: 'degree', build, profile: true, degree: true });
    describe(r);
    save(name, `-degree-${build}`, r);
    const have = late(r).filter((x) => x.profile && x.degree);
    const base = Object.fromEntries(SPLIT.map((p) => [p, median(have.map((x) => phaseOf(x, p)))]));
    const slow = [...slowQuiet(r, 21, 30), ...slowQuiet(r, 385, 410)].filter((x) => x.degree);
    console.log(`  the ball's constraints on the slow quiet steps of 21-30 and 385-410: ${slow.length ? range(slow.map((x) => x.degree!.ball)) : '-'}; the longest list is the ball's on ${slow.filter((x) => x.degree!.body >= 0 && x.degree!.most === x.degree!.ball).length} of ${slow.length}; the ball's constraints over steps 101-380: ${range(inWindow(r, 101, 380).map((x) => x.degree!.ball))}; the longest list of any other body, steps 11-${STEPS}: ${Math.max(...have.map((x) => (x.degree!.most === x.degree!.ball ? 0 : x.degree!.most)))}`);
    const points = have.filter((x) => x.degree!.ball >= 100).map((x): [number, number] => [x.degree!.ball, phaseOf(x, 'adjacency') - base.adjacency]);
    if (points.length > 2) {
      const k = fitK(points);
      out.push({ label: `${name} ${build}`, k, r2: r2Of(points, k), points });
      console.log(`  adjacency excess = k × (the ball's constraints)², steps with at least 100: k ${(k * 1e6).toFixed(2)} ns, R² ${r2Of(points, k).toFixed(3)} over ${points.length} steps`);
    }
    const col = have.filter((x) => phaseOf(x, 'coloring') > 3);
    console.log(`  steps with colouring over 3 ms: ${col.map((x) => `${x.step}${x.degree!.ballPending ? ' (ball pending)' : ''}`).join(', ') || '-'}; the ball pending on ${have.filter((x) => x.degree!.ballPending).length} steps of 11-${STEPS}: ${have.filter((x) => x.degree!.ballPending).map((x) => x.step).join(' ') || '-'}`);
    const show = r.rows.filter((x) => x.profile && x.degree && ((x.step >= 9 && x.step <= 34) || (x.step >= 383 && x.step <= 416) || x.step % 50 === 0));
    console.log(`  per step (step[*pending] the ball's constraints[!: the ball pending] adjacency ms (k × constraints²) colouring ms rounds):`);
    const k = out.length ? out[out.length - 1].k : 0;
    for (const x of show) console.log(`    ${x.step}${x.pending ? `*${x.pending}` : ''} ${x.degree!.ball}${x.degree!.ballPending ? '!' : ''} ${f2(phaseOf(x, 'adjacency'))} (${f2(base.adjacency + k * x.degree!.ball ** 2)}) ${f2(phaseOf(x, 'coloring'))} r${x.rounds}`);
  }
  for (let k = 0; k < 2; k++) {
    for (const build of BUILDS) {
      for (const setting of [{ name: 'control', build }, { name: 'noball', build, noBall: true }] as Setting[]) {
        const r = await one(name, setting);
        describe(r);
        save(name, `-${setting.name}2-${build}-${k + 1}`, r);
        console.log(`  ${setting.name} ${build}: quiet steps over 1.5× in 21-30 and 385-410: ${named(r).length}; pending steps after step 10: ${late(r).filter((x) => x.pending > 0).length}; steps 14-20 mean ${f2(sum(inWindow(r, 14, 20).map((x) => x.ms)) / 7)} ms, 21-27 mean ${f2(sum(inWindow(r, 21, 27).map((x) => x.ms)) / 7)} ms, 391-405 mean ${f2(sum(inWindow(r, 391, 405).map((x) => x.ms)) / 15)} ms against the median ${f2(r.med)}`);
      }
    }
  }
  return out;
}

for (const name of SCENES) {
  const runs = name === 'Brick Ring (28k)' ? Math.max(RUNS, 6) : RUNS;
  const base: Run[] = [];
  const mid = (b: ClashFallback, of: Run[] = base) => of.filter((r) => r.setting.build === b).sort((x, y) => x.med - y.med)[of.filter((r) => r.setting.build === b).length >> 1];
  if (PARTS.includes('base') || PARTS.includes('overrides')) {
    console.log(`\n## ${name}: base, ${runs} runs a build, interleaved (order alternating), ${STEPS} steps`);
    for (let k = 0; k < runs; k++) {
      for (const build of k % 2 === 0 ? BUILDS : [...BUILDS].reverse()) {
        const r = await one(name, { name: `base run ${k + 1}`, build });
        base.push(r);
        describe(r);
        save(name, `-base-${build}-${k + 1}`, r);
      }
    }
    console.log(`\n### ${name}: base summary`);
    for (const build of BUILDS) {
      const rs = base.filter((r) => r.setting.build === build);
      const w = (a: number, z: number) => rs.map((r) => median(inWindow(r, a, z).map((x) => x.ms)));
      const spread = (v: number[]) => `${(100 * (Math.max(...v) / Math.min(...v) - 1)).toFixed(1)}%`;
      console.log(`${build}: median ${range(rs.map((r) => r.med), f2)} ms (spread ${spread(rs.map((r) => r.med))}); 11-100 ${range(w(11, 100), f2)}; 101-300 ${range(w(101, 300), f2)}; 301-${STEPS} ${range(w(301, STEPS), f2)} (spread ${spread(w(301, STEPS))}; runs in order ${w(301, STEPS).map(f2).join(', ')})`);
      console.log(`  quiet steps over 1.5× in 21-30 ${range(rs.map((r) => slowQuiet(r, 21, 30).length))}, in 385-410 ${range(rs.map((r) => slowQuiet(r, 385, 410).length))}; their excess ${range(rs.map((r) => excess(named(r), r.med)), f2)} ms; over 2× there ${range(rs.map((r) => named(r, 2).length))}; steps with more than 4 rounds ${range(rs.map((r) => late(r).filter((x) => x.rounds > 4).length))}; highest cap ${range(rs.map((r) => Math.max(...r.rows.map((x) => x.cap))))}; most pending ${range(rs.map((r) => Math.max(...late(r).map((x) => x.pending))))}`);
    }
    const m = (b: ClashFallback) => median(inWindow(mid(b), 301, STEPS).map((x) => x.ms));
    console.log(`parallel / serial, middle runs: median ${(mid('parallel').med / mid('serial').med).toFixed(3)}; over steps 301-${STEPS} ${(m('parallel') / m('serial')).toFixed(3)}`);
  }
  if (PARTS.includes('profile')) {
    console.log(`\n## ${name}: profiled runs (every step split by timestamp queries), 2 a build`);
    for (let k = 0; k < 2; k++) {
      for (const build of BUILDS) {
        const r = await one(name, { name: `profiled run ${k + 1}`, build, profile: true });
        describe(r);
        save(name, `-profiled-${build}-${k + 1}`, r);
      }
    }
  }
  if (PARTS.includes('overrides')) {
    const top = Math.max(...base.flatMap((r) => r.rows.map((x) => x.cap)));
    const most = ([0, 1, 2] as const).map((i) => Math.max(...base.flatMap((r) => r.rows.map((x) => x.caps[i])))) as [number, number, number];
    // presize takes (contacts, pairs, manifolds); the rows hold (pairs, manifolds, contacts)
    const settings = (build: ClashFallback): Setting[] => [
      { name: 'control', build },
      { name: 'rounds4', build, rounds: 4 },
      { name: 'rounds32', build, rounds: 32 },
      { name: `capmax (${top})`, build, cap: top },
      { name: `presized (${most.join('/')})`, build, presize: [most[2], most[0], most[1]] },
      { name: 'noposes', build, noPoses: true },
    ];
    console.log(`\n## ${name}: script-only overrides, ${RUNS} runs each, interleaved with a control (the base setting again)`);
    const all: Run[] = [];
    for (let k = 0; k < RUNS; k++) {
      for (const build of BUILDS) {
        for (const setting of settings(build)) {
          const r = await one(name, setting);
          all.push(r);
          describe(r);
          save(name, `-${setting.name.split(' ')[0]}-${build}-${k + 1}`, r);
        }
      }
    }
    console.log(`\n### ${name}: overrides summary (quiet steps of 21-30 and 385-410; "over 2× base": against the middle base run's median of the build)`);
    for (const build of BUILDS) {
      const baseMed = mid(build).med;
      const control = all.filter((r) => r.setting.build === build && r.setting.name === 'control');
      console.log(`${build}: base middle median ${f2(baseMed)} ms; base runs' quiet steps over 2× ${range(base.filter((r) => r.setting.build === build).map((r) => named(r, 2).length))}`);
      for (const setting of settings(build)) {
        const rs = all.filter((r) => r.setting.build === build && r.setting.name === setting.name);
        console.log(`  ${setting.name}: median ${range(rs.map((r) => r.med), f2)} ms (${range(rs.map((r) => r.med / median(control.map((c) => c.med))), (x) => x.toFixed(3))}× the controls' middle); quiet over 1.5× own median ${range(rs.map((r) => named(r).length))}, their excess ${range(rs.map((r) => excess(named(r), r.med)), f2)} ms; quiet over 2× base ${range(rs.map((r) => named(r, 2, baseMed).length))}; steps 14-20 mean ${range(rs.map((r) => sum(inWindow(r, 14, 20).map((x) => x.ms)) / 7), f2)} ms, 21-27 mean ${range(rs.map((r) => sum(inWindow(r, 21, 27).map((x) => x.ms)) / 7), f2)} ms; pending steps after step 10 ${range(rs.map((r) => late(r).filter((x) => x.pending > 0).length))}; steps that grew storage ${range(rs.map((r) => r.rows.filter((x) => x.grew).length))}`);
      }
    }
  }
  if (PARTS.includes('dose')) await dose(name);
  if (PARTS.includes('degree')) fits.push(...(await degrees(name)));
}
if (fits.length) {
  console.log(`\n### The ball's constraints against the adjacency phase: one k for every run (ms = k × constraints²)`);
  const k = fitK(fits.flatMap((f) => f.points));
  for (const f of fits) console.log(`  ${f.label}: own k ${(f.k * 1e6).toFixed(2)} ns, R² ${f.r2.toFixed(3)}; with the common k ${(k * 1e6).toFixed(2)} ns: R² ${r2Of(f.points, k).toFixed(3)} (${f.points.length} steps)`);
}
console.log(`\nend: ${load()}, other GPU jobs ${gpuJobs()}`);
process.exit(0);
