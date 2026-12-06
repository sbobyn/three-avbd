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
//   node --experimental-transform-types --no-warnings scripts/slow-quiet-steps.ts [scene name,...] [runs] [parts]
//   parts: base,profile,overrides,dose (default all). SLOW_QUIET_OUT=<dir> also writes every run's rows as JSON.

import { createGpuSim3D } from '../src/avbd3d/gpu/sim.ts';
import { C_MANIFOLDS, C_STEP_HELD } from '../src/avbd3d/gpu/layout.ts';
import { type ClashFallback, gpuParams3D, REF_UP } from '../src/avbd3d/gpu/solver.ts';
import { allScenes3D } from '../src/avbd3d/sim.ts';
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
const PARTS = (process.argv[4] || 'base,profile,overrides,dose').split(',');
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
  read(b: GPUBuffer, size: number, offset?: number): Promise<ArrayBuffer>; storage: { counterBuffer: GPUBuffer; timing: unknown };
};
interface Setting { name: string; build: ClashFallback; rounds?: number; cap?: number; presize?: [number, number, number]; noPoses?: boolean; profile?: boolean }
interface Row { step: number; ms: number; cap: number; rounds: number; caps: [number, number, number]; grew: boolean; pairs: number; manifolds: number; contacts: number; pending: number; colours: number; overflow: number; held: boolean; profile?: StepProfile }
interface Run { setting: Setting; rows: Row[]; med: number; load: string; jobs: number; bodies: number; profiles: number }

function makeSim(name: string, setting: Setting) {
  const scene = allScenes3D.find((s) => s.name === name);
  if (!scene) throw new Error(`no playground scene named ${name}`);
  const own = typeof scene.params === 'function' ? scene.params(scene.options ?? {}) : scene.params;
  const params = { ...gpuParams3D(), up: REF_UP, ...backendParams3D('gpu'), ...(own ?? {}) };
  const sim = createGpuSim3D(gpu, name, params, undefined, undefined, undefined, setting.build === 'serial' ? {} : { clashFallback: setting.build });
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
async function stepRow(sim: ReturnType<typeof makeSim>['sim'], s: Inner, params: object, n: number, prev: Row | undefined, profiled: boolean): Promise<Row> {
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
  };
}

async function one(name: string, setting: Setting): Promise<Run> {
  const at = load(), jobs = gpuJobs();
  const { sim, s, params } = makeSim(name, setting);
  const rows: Row[] = [];
  for (let n = 1; n <= STEPS; n++) rows.push(await stepRow(sim, s, params, n, rows[rows.length - 1], !!setting.profile));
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
}
console.log(`\nend: ${load()}, other GPU jobs ${gpuJobs()}`);
process.exit(0);
