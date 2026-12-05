// One quiet-GPU slot for the timing bounds that other workers' GPU load left open (STE-3003). The runner checks that
// no other bench or GPU test process is running, then runs each section's measurements as child processes in order,
// with paired A/A controls. It records the other GPU processes beside every run (polled every second), aborts a
// section as soon as one appears (the child is killed and the rest of the section skipped), and writes one JSON.
//
// Sections, in order:
//   ccd         scripts/ccd-cost.ts (its own off and CCD Worlds in lockstep), once per arm: --ccd-arms name=checkout,...
//               (default: this checkout only), the first arm A and the others B, C, .... Each round runs A, the other
//               arms, then A' (A again), the others' order rotated each round (A, B, C, A' then A, C, B, A'), so every
//               arm's ratio to A has an A'/A control from the same round; with one arm, A and A' only. --ccd-script
//               names the script inside each checkout (default scripts/ccd-cost.ts), so every arm can run the same
//               copy against its own library. Its rows are parsed from its table, held steps included; a run that
//               exits non-zero (ccd-cost: a scene not at rest by step 6,000, or a World holding over 1% of its steps)
//               enters no ratio, and its first error line is kept. Owed: the CCD turn check's falling-phase cost (#293)
//               and the mover-turn change's (#296).
//   pccd        scripts/cloth-pile.ts, 64 sheets (--json), particleCcd off (A) against 'particles' (B), at 120 Hz × 10
//               iterations and at 60 Hz × 20; each round off, particles, off.
//   compaction  scripts/compaction-trace.ts, the eight scenes of STE-3748: per scene the option run (A against D in
//               one process, interleaved) and the control run (A against A'), alternating which goes first.
//   spikes      scripts/compaction-trace.ts on the mixed scene, 300-step window: 5 option and 5 control runs,
//               alternating, counting steps over 3× the copy's median.
//   tet         scripts/tet-measure.ts scale (soft-body cubes at rest, 10 and 20 iterations, ms a 60 Hz frame of two
//               steps): 5 runs; each row's median over them, and per run the most cubes within 16 ms. (Its own count
//               of other GPU processes includes this runner, whose command names a script.)
//
//   node --experimental-transform-types --no-warnings scripts/quiet-slot.ts [--sections ccd,pccd,compaction,spikes,tet]
//     [--ccd-arms name=path,...] [--ccd-script scripts/ccd-cost.ts] [--ccd-args "2 5 box,mesh"] [--rounds 3]
//     [--out file] [--dry [--ignore-load]]
//
// --dry runs every section at tiny sizes, to prove the runner end to end (not numbers). --ignore-load (dry only) still
// records the other GPU processes but neither refuses, skips nor aborts for them. Without --out, the JSON goes to
// docs/measurements/quiet-slot-<date>.json (dry: quiet-slot-dry-<date>.json). M4 Max only; not a claim for an M1 or a
// GTX 1080.

import { execSync, spawn } from 'node:child_process';
import { existsSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

const ROOT = resolve(dirname(fileURLToPath(import.meta.url)), '..');
const arg = (name: string) => { const i = process.argv.indexOf(name); return i < 0 ? undefined : process.argv[i + 1]; };
const flag = (name: string) => process.argv.includes(name);
const DRY = flag('--dry');
const IGNORE_LOAD = DRY && flag('--ignore-load');
const SECTIONS = (arg('--sections') ?? 'ccd,pccd,compaction,spikes,tet').split(',');
const ROUNDS = Number(arg('--rounds') ?? (DRY ? 1 : 3));
const ARMS = (arg('--ccd-arms') ?? 'here=.').split(',').map((a) => { const [name, path] = a.split('='); return { name, cwd: resolve(ROOT, path) }; });
const CCD_SCRIPT = arg('--ccd-script') ?? 'scripts/ccd-cost.ts';
const CCD_ARGS = (arg('--ccd-args') ?? (DRY ? '2 1 box' : '2 5 box,mesh')).split(' ');
const date = new Date().toISOString().slice(0, 10);
const OUT = resolve(arg('--out') ?? join(ROOT, 'docs/measurements', `quiet-slot-${DRY ? 'dry-' : ''}${date}.json`));
const PARTS = `${OUT}.parts`;
mkdirSync(PARTS, { recursive: true });

// Other GPU work: node processes running tests, benches or scripts, or a pnpm check/test, outside this runner's tree
const GPU_WORK = /(--test\b|tests-gpu|bench|scripts\/[\w.-]+\.ts|pnpm (check|test|bench))/;
interface Proc { pid: number; command: string }
function otherGpuWork(): Proc[] {
  const rows = execSync('ps -axo pid=,ppid=,command=', { maxBuffer: 1 << 24 }).toString().trim().split('\n').map((l) => {
    const m = /^\s*(\d+)\s+(\d+)\s+(.*)$/.exec(l)!;
    return { pid: Number(m[1]), ppid: Number(m[2]), command: m[3] };
  });
  const ours = new Set([process.pid]);
  for (let grew = true; grew;) { grew = false; for (const r of rows) if (!ours.has(r.pid) && ours.has(r.ppid)) { ours.add(r.pid); grew = true; } }
  return rows.filter((r) => !ours.has(r.pid) && /\b(node|pnpm)\b/.test(r.command) && GPU_WORK.test(r.command)).map(({ pid, command }) => ({ pid, command: command.slice(0, 160) }));
}
const foreign = otherGpuWork;

interface Run {
  section: string; label: string; arm: string; round: number; cwd: string; args: string[];
  startedAt: string; seconds: number; exit: number | null; aborted: boolean;
  otherGpuProcesses: { atStart: number; most: number; atEnd: number; seen: Proc[] };
  metrics: unknown; failure?: string; stdoutTail: string;
}
const report = {
  what: 'scripts/quiet-slot.ts: timing bounds owed a quiet GPU (STE-3003). Each run records the other GPU processes beside it (polled every second; most is the largest count seen during the run).',
  dry: DRY, ignoreLoad: IGNORE_LOAD, startedAt: new Date().toISOString(), finishedAt: '',
  source: { commit: git('rev-parse HEAD'), branch: git('rev-parse --abbrev-ref HEAD'), dirty: git('status --porcelain') !== '' },
  adapter: adapter(), node: process.version, argv: process.argv.slice(2),
  sections: [] as { name: string; status: string; reason?: string; seconds: number; runs: Run[]; summary?: unknown }[],
};
function git(cmd: string): string { try { return execSync(`git ${cmd}`, { cwd: ROOT }).toString().trim(); } catch { return ''; } }
function adapter(): string {
  try {
    return execSync(`node --input-type=module -e "import { create } from 'webgpu'; const a = await create([]).requestAdapter(); const i = a?.info; console.log(i ? [i.vendor, i.architecture, i.description].join(' · ') : 'none'); process.exit(0)"`, { cwd: ROOT }).toString().trim();
  } catch { return 'unknown'; }
}
const save = () => writeFileSync(OUT, JSON.stringify(report, null, 1));

/** Runs one child to completion, or kills it when other GPU work appears. */
async function run(section: string, label: string, arm: string, round: number, cwd: string, script: string, args: string[], metrics: (stdout: string) => unknown): Promise<Run> {
  const atStart = foreign();
  const seen = new Map(atStart.map((p) => [p.pid, p]));
  let most = atStart.length;
  const t0 = performance.now();
  const startedAt = new Date().toISOString();
  const child = spawn(process.execPath, ['--experimental-transform-types', '--no-warnings', script, ...args], { cwd, stdio: ['ignore', 'pipe', 'pipe'] });
  let stdout = '';
  child.stdout.on('data', (d) => { stdout += d; });
  child.stderr.on('data', (d) => { stdout += d; });
  let aborted = false;
  const poll = setInterval(() => {
    const now = foreign();
    for (const p of now) seen.set(p.pid, p);
    most = Math.max(most, now.length);
    if (now.length > 0 && !aborted && !IGNORE_LOAD) {
      aborted = true;
      child.kill('SIGTERM');
      setTimeout(() => child.kill('SIGKILL'), 3000).unref();
    }
  }, 1000);
  const exit = await new Promise<number | null>((done) => child.on('close', (code) => done(code)));
  clearInterval(poll);
  const atEnd = foreign().length;
  let parsed: unknown = null;
  if (!aborted && exit === 0) { try { parsed = metrics(stdout); } catch (e) { parsed = { error: String(e) }; } }
  const r: Run = {
    section, label, arm, round, cwd: cwd === ROOT ? '.' : cwd, args: [script, ...args], startedAt, seconds: (performance.now() - t0) / 1000,
    exit, aborted, otherGpuProcesses: { atStart: atStart.length, most, atEnd, seen: [...seen.values()] }, metrics: parsed,
    // A failed child's own reason (its first error line), which a long stack can push out of the tail
    ...(!aborted && exit !== 0 ? { failure: stdout.split('\n').find((l) => /^\w*Error\b/.test(l)) ?? 'no error line' } : {}),
    stdoutTail: stdout.split('\n').slice(-12).join('\n'),
  };
  console.log(`  ${section} ${label} (${arm}, round ${round}): ${r.seconds.toFixed(1)} s, exit ${exit}${aborted ? ', ABORTED: other GPU work appeared' : ''}${r.failure ? ` (${r.failure})` : ''}; other GPU processes ${atStart.length}/${most}/${atEnd}`);
  return r;
}

// Parsers: ccd-cost's markdown rows (its held steps, lead-in/timed, from the eighth column where present); cloth-pile's
// and compaction-trace's JSON. Lines that are not rows, such as ccd-cost's "(… at rest by step N: …)", are skipped
const ccdRows = (stdout: string) => stdout.split('\n').filter((l) => /^\| .+ \| [\d.]+ \| [\d.]+-[\d.]+ \|/.test(l)).map((l) => {
  const c = l.split('|').slice(1, -1).map((x) => x.trim());
  const [lo, hi] = c[2].split('-').map(Number);
  const held = c[7]?.split('/').map(Number);
  return { row: c[0], msPerStep: Number(c[1]), spread: [lo, hi], ofOff: Number(c[3]), manifolds: Number(c[4]), contacts: Number(c[5]), reachCapped: c[6], ...(held ? { held: { lead: held[0], timed: held[1] } } : {}) };
});
const jsonFile = (file: string) => () => JSON.parse(readFileSync(file, 'utf8'));

const median = (v: number[]) => [...v].sort((a, b) => a - b)[v.length >> 1];
/** Per key: each other label's ratio to the round's first A (B/A, C/A, ...) and the A'/A control, per round, and their
 * medians. */
function pairs(runs: Run[], value: (r: Run) => Record<string, number>) {
  const out: Record<string, { ratio: Record<string, number[]>; control: number[]; ratioMedian: Record<string, number>; controlMedian?: number }> = {};
  for (const round of new Set(runs.map((r) => r.round))) {
    const inRound = runs.filter((r) => r.round === round && r.metrics);
    const a = inRound.find((r) => r.label === 'A');
    if (!a) continue;
    const va = value(a);
    // (A key whose A value is 0, such as held steps when none were held, has no ratio: its values stay in each run's metrics)
    for (const key of Object.keys(va).filter((k) => va[k] > 0)) {
      out[key] ??= { ratio: {}, control: [], ratioMedian: {} };
      for (const r of inRound.filter((x) => x.label !== 'A')) {
        if (r.label === "A'") out[key].control.push(value(r)[key] / va[key]);
        else (out[key].ratio[r.label] ??= []).push(value(r)[key] / va[key]);
      }
    }
  }
  for (const v of Object.values(out)) {
    for (const [label, ratios] of Object.entries(v.ratio)) v.ratioMedian[label] = median(ratios);
    if (v.control.length) v.controlMedian = median(v.control);
  }
  return out;
}

/** One section: refused unless quiet at its start; `add` records each run and stops the section at an aborted one. */
async function section(name: string, body: (add: (r: Run) => void) => Promise<void>, summary?: (runs: Run[]) => unknown) {
  const t0 = performance.now();
  const entry: (typeof report.sections)[number] = { name, status: 'running', seconds: 0, runs: [] };
  report.sections.push(entry);
  const busy = foreign();
  console.log(`\n## ${name}`);
  if (busy.length && !IGNORE_LOAD) {
    entry.status = 'skipped';
    entry.reason = `not quiet at the section's start: ${busy.map((p) => `${p.pid} ${p.command}`).join(' | ')}`;
    console.log(`  skipped: ${entry.reason}`);
  } else {
    const add = (r: Run) => { entry.runs.push(r); save(); if (r.aborted) throw new Error('aborted'); };
    try {
      await body(add);
      entry.status = 'done';
    } catch (e) {
      if (String(e).includes('aborted')) { entry.status = 'aborted'; entry.reason = 'other GPU work appeared during a run; the rest of the section was skipped'; }
      else { entry.status = 'failed'; entry.reason = String(e); }
      console.log(`  ${entry.status}: ${entry.reason}`);
    }
    if (summary) entry.summary = summary(entry.runs);
  }
  entry.seconds = (performance.now() - t0) / 1000;
  save();
}

console.log(`quiet-slot${DRY ? ' (dry run: tiny sizes, not numbers)' : ''}: sections ${SECTIONS.join(', ')}; ${ROUNDS} rounds; writing ${OUT}`);
const atStart = otherGpuWork();
if (atStart.length && !IGNORE_LOAD) {
  console.log(`not quiet: ${atStart.map((p) => `${p.pid} ${p.command}`).join(' | ')}`);
  report.sections.push({ name: 'start', status: 'refused', reason: 'other GPU work at the start', seconds: 0, runs: [] });
  report.finishedAt = new Date().toISOString();
  save();
  process.exit(1);
}

if (SECTIONS.includes('ccd')) {
  const [a, ...others] = ARMS.map((arm, i) => ({ ...arm, label: String.fromCharCode(65 + i) }));
  await section('ccd', async (add) => {
    const missing = ARMS.filter((arm) => !existsSync(join(arm.cwd, CCD_SCRIPT)));
    if (missing.length) throw new Error(`${CCD_SCRIPT} not found in ${missing.map((arm) => `${arm.name} (${arm.cwd})`).join(', ')}`);
    for (let round = 0; round < ROUNDS; round++) {
      add(await run('ccd', 'A', a.name, round, a.cwd, CCD_SCRIPT, CCD_ARGS, ccdRows));
      // The other arms in an order rotated each round, so none always runs right after A
      for (let i = 0; i < others.length; i++) {
        const arm = others[(i + round) % others.length];
        add(await run('ccd', arm.label, arm.name, round, arm.cwd, CCD_SCRIPT, CCD_ARGS, ccdRows));
      }
      add(await run('ccd', "A'", a.name, round, a.cwd, CCD_SCRIPT, CCD_ARGS, ccdRows));
    }
  }, (runs) => ({
    arms: Object.fromEntries([a, ...others].map((arm) => [arm.label, { name: arm.name, checkout: arm.cwd === ROOT ? '.' : arm.cwd }])),
    script: CCD_SCRIPT,
    ...pairs(runs, (r) => Object.fromEntries((r.metrics as ReturnType<typeof ccdRows>).flatMap((x) => [[`${x.row} ms`, x.msPerStep], [`${x.row} of off`, x.ofOff]]))),
  }));
}

if (SECTIONS.includes('pccd')) {
  const sheets = DRY ? '4' : '64';
  for (const [rate, extra] of [['120 Hz x 10', []], ['60 Hz x 20', ['--hz', '60', '--iterations', '20']]] as const) {
    await section(`pccd ${rate}`, async (add) => {
      for (let round = 0; round < ROUNDS; round++) {
        for (const [label, scope] of [['A', []], ['B', ['--particle-ccd', 'particles']], ["A'", []]] as const) {
          const file = join(PARTS, `pccd-${rate.replace(/\W+/g, '')}-${round}-${label === "A'" ? 'A2' : label}.json`);
          add(await run(`pccd ${rate}`, label, label === 'B' ? "particleCcd 'particles'" : 'off', round, ROOT, 'scripts/cloth-pile.ts', [sheets, ...extra, ...scope, '--json', file], jsonFile(file)));
        }
      }
    }, (runs) => pairs(runs, (r) => {
      const row = (r.metrics as { rows: Record<string, number>[] }).rows[0];
      return { wallMsPerFrame: row.wallMsPerFrame, heldSteps: row.heldSteps ?? 0, pairsAt10s: row.pairsAt10s };
    }));
  }
}

const traceArgs = DRY ? ['--tiny', '--settle', '60', '--rounds', '1', '--window', '20'] : ['--rounds', '3', '--window', '100'];
if (SECTIONS.includes('compaction')) {
  const scenes = ['box pile 10k', 'box pile 32k', 'ragdolls on cloth 24k', 'jointed drop 34k', 'brick ring 28k', 'brick ring 110k', 'mixed shapes 10k', 'compounds pour 10k'];
  await section('compaction', async (add) => {
    for (const [i, scene] of scenes.entries()) {
      for (const control of i % 2 ? [true, false] : [false, true]) {
        const file = join(PARTS, `compaction-${i}-${control ? 'control' : 'option'}.json`);
        add(await run('compaction', control ? 'control' : 'option', scene, 0, ROOT, 'scripts/compaction-trace.ts', ['--scenes', scene, ...traceArgs, ...(control ? ['--control'] : []), '--json', file], jsonFile(file)));
      }
    }
  }, (runs) => Object.fromEntries(runs.filter((r) => r.metrics).map((r) => {
    const x = (r.metrics as { results: { ratioMedianOfRounds: number; worstRatio: number; copies: { worstMs: number; medianMs: number; spikesOver3xMedian: number }[] }[] }).results[0];
    return [`${r.arm}, ${r.label}`, { ratioMedianOfRounds: x.ratioMedianOfRounds, worstRatio: x.worstRatio, medianMs: x.copies.map((c) => c.medianMs), worstMs: x.copies.map((c) => c.worstMs), spikes: x.copies.map((c) => c.spikesOver3xMedian) }];
  })));
}

if (SECTIONS.includes('spikes')) {
  const repeats = DRY ? 1 : 5;
  const window = DRY ? ['--tiny', '--settle', '60', '--window', '30'] : ['--window', '300'];
  await section('spikes', async (add) => {
    for (let k = 0; k < repeats; k++) {
      for (const control of k % 2 ? [true, false] : [false, true]) {
        const file = join(PARTS, `spikes-${k}-${control ? 'control' : 'option'}.json`);
        add(await run('spikes', control ? 'control' : 'option', 'mixed shapes 10k', k, ROOT, 'scripts/compaction-trace.ts', ['--scenes', 'mixed', '--rounds', '1', ...window, ...(control ? ['--control'] : []), '--json', file], jsonFile(file)));
      }
    }
  }, (runs) => {
    const spikes = (label: string, copy: number) => runs.filter((r) => r.metrics && r.label === label).map((r) => (r.metrics as { results: { copies: { spikesOver3xMedian: number }[] }[] }).results[0].copies[copy].spikesOver3xMedian);
    const option = { A: spikes('option', 0), D: spikes('option', 1) }, control = { A: spikes('control', 0), "A'": spikes('control', 1) };
    const withSpike = (v: number[]) => v.filter((x) => x > 0).length;
    return { option, control, runsWithASpike: { optionA: withSpike(option.A), optionD: withSpike(option.D), controlA: withSpike(control.A), "controlA'": withSpike(control["A'"]) } };
  });
}

if (SECTIONS.includes('tet')) {
  const repeats = DRY ? 1 : 5;
  const sizes = DRY ? ['--cubes', '64', '--iterations', '10'] : [];
  await section('tet', async (add) => {
    for (let k = 0; k < repeats; k++) {
      const file = join(PARTS, `tet-${k}.json`);
      add(await run('tet', 'scale', 'tet cubes', k, ROOT, 'scripts/tet-measure.ts', ['scale', ...sizes, '--json', file], jsonFile(file)));
    }
  }, (runs) => {
    type Row = { iterations: number; cubes: number; msFrame: number; held: number };
    const rows = runs.filter((r) => r.metrics).map((r) => (r.metrics as { scale: Row[] }).scale);
    const out: Record<string, { msFrame: number[]; msFrameMedian: number; held: number[] }> = {};
    for (const run of rows) for (const x of run) {
      const v = (out[`${x.iterations} iterations, ${x.cubes} cubes`] ??= { msFrame: [], msFrameMedian: 0, held: [] });
      v.msFrame.push(x.msFrame);
      v.held.push(x.held);
    }
    for (const v of Object.values(out)) v.msFrameMedian = median(v.msFrame);
    // Per run and iteration count, the most cubes measured whose frame fits 16 ms (null: none did)
    const within16ms = Object.fromEntries([...new Set(rows.flat().map((x) => x.iterations))].map((it) => [`${it} iterations`, rows.map((run) => {
      const fit = run.filter((x) => x.iterations === it && x.msFrame < 16).map((x) => x.cubes);
      return fit.length ? Math.max(...fit) : null;
    })]));
    return { rows: out, mostCubesWithin16ms: within16ms };
  });
}

report.finishedAt = new Date().toISOString();
save();
console.log(`\nwrote ${OUT}; other GPU processes at the end: ${foreign().length}`);
process.exit(report.sections.every((s) => s.status === 'done') ? 0 : 2);
