// A box that lands deep falls asleep deep (STE-3759, item 1; docs/FINDINGS.md 2026-12-05 "A box dropped 1 m at 30 Hz
// sleeps 8.5 mm past the margin"). Headless Dawn, World level (Y up), a 40 × 1 × 40 m fixed floor, a 0.3 m box. No
// solver change: every setting here exists today.
//
// Part `cases` (the reproduction; bounds stated before its first run, 2026-12-05):
//   A   the arrival-blend scene (tests-gpu/arrival-blend.gpu.test.ts, without interpolate; the rider falls off a fixed
//       platform moved by moveTo as x = −4 + sin(k/30)), dt 1/30, sleep on, 600 steps: the rider rests with its centre
//       below 0.135 (a box resting at the 10 mm contact margin has it at 0.140), then sleeps and wakes in turn, about
//       15 steps awake (sleep time 0.5 s), rising about 1 mm a stretch. A2: the platform and the rider alone.
//   B   a box dropped 1 m onto the floor, 30 Hz, sleep on: falls asleep below 0.135 and never moves again (no creep);
//       B0, B03, B2: dropped 0, 0.3 and 2 m (added, no bound)
//   C   B with sleep off: rises toward 0.140, about 1% of the depth past the margin a step
//   D   B at 60 Hz: lands shallower than at 30 Hz
//   E   B with deepContacts { alpha: 0 } (depth 0.01): no different from B under 10 mm past the margin (missed: see FINDINGS)
//   E2  B with deepContacts { alpha: 0, depth: 0 } (added, no bound)
//   F   B beside a fixed platform moved by moveTo that never touches it: woken by the mover, creeps as in A
//   I4, I20  B at 4 and 20 iterations (added, no bound)
//
// Part `options` (settings a user has today; bounds stated before its first run, 2026-12-05). The same drop (1 m) at
// 30 and 60 Hz, and a 2,000-box pile (10 × 10 × 20 boxes of 0.5-1.2 m, as src/avbd3d/bench-scenes.ts boxPile, Y up)
// at 30 Hz, one run each. Rows: the sleep rule's `depth` (m past the margin; defaultSleep's 0.01) at 0.01, 0.005,
// 0.002 and 0; deepContacts at its documented setting { alpha: 0.9, depth: 0.05, speed: 1 } with sleep depth 0.01,
// and with sleep depth 0.002.
//   Drop: with sleep depth d, the box falls asleep with at most d past the margin (centre at least 0.140 − d, to
//     0.1 mm), later the smaller d is (the excess shrinks 1% a step); with d = 0 it may not sleep within 60 s.
//     deepContacts (depth 0.05) shortens only the recovery past 5 cm, so it sleeps sooner than its row without it, at
//     about the same height.
//   Pile: with the default it gets to 99% asleep (the 1,000-box pile does, FINDINGS 2026-12-03/04). A smaller d
//     takes longer or never gets there; reported as counts (asleep at each 10 s), not timings.
//   Corrected 2026-12-05: the pile's 48 m floor is smaller than the pour, and some boxes leave it (over its edge, or
//     one down through it) and fall for good, awake. The shares (first asleep, 90%, 99%) now count only the boxes on
//     the floor (centre above y = −1, the floor's underside), and the run prints how many left and when. The scene
//     and its steps are unchanged, so the earlier runs' bodies are these. Part `pile` runs the options' pile alone.
//
//   node --experimental-transform-types --no-warnings scripts/rest-depth.ts [cases,options,pile] [case names]
import { B_POS, BODY_FLOATS } from '../src/avbd3d/gpu/layout.ts';
import { type Body, type SleepParams, World, type WorldOptions } from '../src/lib/index.ts';
import { device, skip } from '../tests-gpu/device.ts';

if (!device) {
  console.log(`skipped: ${skip}`);
  process.exit(0);
}
const gpu: GPUDevice = device;
const parts = (process.argv[2] ?? 'cases,options').split(',');
const only = process.argv[3]?.split(',');
const info = gpu.adapterInfo;
console.log(`adapter: ${[info?.vendor, info?.architecture, info?.description].filter(Boolean).join(' · ') || 'unknown'}`);

/** defaultSleep() (src/avbd3d/ref/sleep.ts), what `sleep: true` is, with another depth. */
const sleepWith = (depth: number): SleepParams => ({ linear: 0.05, angular: 0.05, time: 0.5, smooth: 16, depth, quorum: 0.05, warm: true, spinners: 0.5 });
/** The box's centre height resting at the contact margin (10 mm into the floor). */
const MARGIN_REST = 0.14;

const floor = (w: World) => w.addBox({ size: [40, 1, 40], position: [0, -0.5, 0], fixed: true });
const drop = (h: number) => (w: World) => {
  floor(w);
  return { box: w.addBox({ size: [0.3, 0.3, 0.3], position: [0, 0.15 + h, 0] })! };
};

interface Trace { ys: number[]; asleep: boolean[]; dt: number }

/** Steps the World `steps` times, reading the box's height (and whether it is asleep) after each. */
async function trace(options: Partial<WorldOptions>, build: (w: World) => { box: Body; tick?: (s: number) => void }, steps: number): Promise<Trace> {
  const world = await World.create({ device: gpu, maxBodies: 32, ...options } as WorldOptions);
  const { box, tick } = build(world);
  world.flushCommands();
  const ys: number[] = [], asleep: boolean[] = [];
  try {
    for (let s = 1; s <= steps; s++) {
      tick?.(s);
      world.step();
      const b = await world.solver.readBodies();
      ys.push(b[box.index * BODY_FLOATS + B_POS + 1]);
      if (options.sleep) await world.readSleep();
      asleep.push(options.sleep ? box.sleeping : false);
    }
  } finally {
    world.destroy();
  }
  return { ys, asleep, dt: options.dt ?? 1 / 60 };
}

const at = (t: Trace, s: number) => (s >= 1 && s <= t.ys.length ? t.ys[s - 1].toFixed(4) : '-');

if (parts.includes('cases')) {
  const base: Partial<WorldOptions> = { dt: 1 / 30, sleep: true };
  const platformScene = (others: boolean) => (w: World) => {
    floor(w);
    if (others) {
      for (let k = 0; k < 6; k++) w.addBox({ size: [0.5, 0.5, 0.5], position: [(k % 3) * 0.6 - 0.6, 0.3 + Math.floor(k / 3) * 0.6, 0] });
      w.addSphere({ radius: 0.3, position: [3, 2, 0], velocity: [-0.5, 0, 0] });
    }
    const platform = w.addBox({ size: [2, 0.2, 2], position: [-4, 1, -4], fixed: true })!;
    const box = w.addBox({ size: [0.3, 0.3, 0.3], position: [-4, 1.25, -4] })!;
    return { box, tick: (s: number) => platform.moveTo([-4 + Math.sin(s / 30), 1, -4]) };
  };
  const cases: [string, string, Partial<WorldOptions>, (w: World) => { box: Body; tick?: (s: number) => void }, number][] = [
    ['A', 'the arrival-blend scene (rider)', base, platformScene(true), 600],
    ['A2', 'the platform and rider only', base, platformScene(false), 600],
    ['B', 'a box dropped 1 m, sleep on', base, drop(1), 300],
    ['B0', 'a box placed resting (0 m), sleep on', base, drop(0), 300],
    ['B03', 'dropped 0.3 m, sleep on', base, drop(0.3), 300],
    ['B2', 'dropped 2 m, sleep on', base, drop(2), 300],
    ['C', 'dropped 1 m, sleep off', { dt: 1 / 30 }, drop(1), 600],
    ['D', 'dropped 1 m, 60 Hz, sleep on', { dt: 1 / 60, sleep: true }, drop(1), 600],
    ['E', 'dropped 1 m, deepContacts { alpha: 0 }, sleep on', { ...base, deepContacts: { alpha: 0 } }, drop(1), 300],
    ['E2', 'dropped 1 m, deepContacts { alpha: 0, depth: 0 }, sleep on', { ...base, deepContacts: { alpha: 0, depth: 0 } }, drop(1), 300],
    ['I4', 'dropped 1 m, 4 iterations, sleep on', { ...base, iterations: 4 }, drop(1), 300],
    ['I20', 'dropped 1 m, 20 iterations, sleep on', { ...base, iterations: 20 }, drop(1), 300],
    ['F', 'dropped 1 m beside a platform moved by moveTo (not touching), sleep on', base, (w) => {
      const r = drop(1)(w);
      const platform = w.addBox({ size: [2, 0.2, 2], position: [1.5, 1, 0], fixed: true })!;
      return { ...r, tick: (s: number) => platform.moveTo([1.5 + 0.2 * Math.sin(s / 30), 1, 0]) };
    }, 600],
  ];
  for (const [name, label, options, build, steps] of cases) {
    if (only && !only.includes(name)) continue;
    const t = await trace(options, build, steps);
    const { ys, asleep } = t;
    const wakes: number[] = [], sleeps: number[] = [];
    for (let s = 1; s < asleep.length; s++) {
      if (asleep[s] && !asleep[s - 1]) sleeps.push(s + 1);
      if (!asleep[s] && asleep[s - 1]) wakes.push(s + 1);
    }
    const min = Math.min(...ys);
    const stretches = sleeps.slice(1).map((sl, k) => sl - (wakes[k] ?? sl)).filter((x) => x > 0);
    console.log(`\n${name}: ${label} (dt 1/${Math.round(1 / t.dt)}, ${steps} steps)`);
    console.log(`  lowest ${min.toFixed(4)} at step ${ys.indexOf(min) + 1}; heights at steps 100, 150, 200, 300, 400, 500, 600: ${[100, 150, 200, 300, 400, 500, 600].map((s) => at(t, s)).join(', ')}; end ${at(t, ys.length)}`);
    if (options.sleep) {
      console.log(`  fell asleep ${sleeps.length} times (first at step ${sleeps[0] ?? '-'}, at ${sleeps[0] ? at(t, sleeps[0]) : '-'}), woke ${wakes.length} times; awake between a wake and the next sleep: ${stretches.length ? `${Math.min(...stretches)}-${Math.max(...stretches)} steps` : '-'}; asleep at the end ${asleep[asleep.length - 1]}`);
      if (sleeps.length > 1) console.log(`  height at successive sleeps: ${sleeps.slice(0, 8).map((s) => at(t, s)).join(', ')}`);
    }
  }
}

if (parts.includes('options') || parts.includes('pile')) {
  const DOCUMENTED = { alpha: 0.9, depth: 0.05, speed: 1 };
  const rows: [string, Partial<WorldOptions>][] = [
    ['sleep depth 0.01 (default)', { sleep: sleepWith(0.01) }],
    ['sleep depth 0.005', { sleep: sleepWith(0.005) }],
    ['sleep depth 0.002', { sleep: sleepWith(0.002) }],
    ['sleep depth 0', { sleep: sleepWith(0) }],
    ['deepContacts documented, sleep depth 0.01', { sleep: sleepWith(0.01), deepContacts: DOCUMENTED }],
    ['deepContacts documented, sleep depth 0.002', { sleep: sleepWith(0.002), deepContacts: DOCUMENTED }],
  ];
  console.log('\n== options: a 0.3 m box dropped 1 m (60 s), and a 2,000-box pile at 30 Hz (120 s, read every 10 steps)');
  for (const [label, options] of rows) {
    if (only && !only.some((o) => label.includes(o))) continue;
    const drops: string[] = [];
    for (const hz of parts.includes('options') ? [30, 60] : []) {
      const t = await trace({ ...options, dt: 1 / hz }, drop(1), 60 * hz);
      // Landing: the first step the box is within its half size of the floor (touching)
      const landed = t.ys.findIndex((y) => y <= 0.15) + 1;
      const slept = t.asleep.findIndex((a, s) => a && s + 1 > landed) + 1;
      const woke = t.asleep.slice(slept).some((a) => !a);
      drops.push(slept
        ? `${hz} Hz: asleep ${((slept - landed) / hz).toFixed(2)} s after landing at ${at(t, slept)} (${(1000 * (MARGIN_REST - t.ys[slept - 1])).toFixed(1)} mm past the margin)${woke ? ', woke again' : ''}`
        : `${hz} Hz: not asleep in 60 s; ${at(t, t.ys.length)} at the end (${(1000 * (MARGIN_REST - t.ys[t.ys.length - 1])).toFixed(1)} mm past the margin)`);
    }
    // The pile
    const world = await World.create({ device: gpu, maxBodies: 2100, dt: 1 / 30, ...options } as WorldOptions);
    let seed = 12345;
    const rand = () => ((seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0) / 2 ** 32);
    const n = 10, spacing = 1.6;
    world.addBox({ size: [n * spacing * 3, 1, n * spacing * 3], position: [0, -0.5, 0], fixed: true });
    for (let y = 0; y < 20; y++) {
      for (let x = 0; x < n; x++) {
        for (let z = 0; z < n; z++) {
          const q = [rand() - 0.5, rand() - 0.5, rand() - 0.5, rand() - 0.5];
          const l = Math.hypot(...q);
          world.addBox({ size: [0.5 + rand() * 0.7, 0.5 + rand() * 0.7, 0.5 + rand() * 0.7], position: [(x - n / 2) * spacing, 2 + y * spacing, (z - n / 2) * spacing], rotation: q.map((c) => c / l) as [number, number, number, number] });
        }
      }
    }
    const asleepAt: number[] = [], onFloorAt: number[] = [], left = new Map<number, string>();
    let first = 0, ninety = 0, all99 = 0;
    try {
      for (let s = 1; s <= 3600; s++) {
        world.step();
        if (s % 10 === 0) {
          const st = await world.readSleep();
          // Boxes that left the floor (centre below its underside) never come back: counted out of the shares
          const b = await world.solver.readBodies();
          for (let i = 1; i < world.bodies.length; i++) {
            const p = world.bodies[i].index * BODY_FLOATS + B_POS;
            if (!left.has(i) && b[p + 1] < -1) left.set(i, `#${world.bodies[i].index} step ${s} at (${b[p].toFixed(1)}, ${b[p + 1].toFixed(1)}, ${b[p + 2].toFixed(1)})`);
          }
          const share = st.sleeping / Math.max(1, 2000 - left.size);
          if (!first && st.sleeping > 0) first = s;
          if (!ninety && share >= 0.9) ninety = s;
          if (!all99 && share >= 0.99) all99 = s;
          if (s % 300 === 0) {
            asleepAt.push(st.sleeping);
            onFloorAt.push(2000 - left.size);
          }
        }
      }
    } finally {
      world.destroy();
    }
    const sec = (s: number) => (s ? `${(s / 30).toFixed(0)} s` : 'never');
    console.log(`  ${label}:${drops.length ? `\n    drop ${drops.join('; ')}` : ''}\n    pile (shares of the boxes on the floor): first asleep ${sec(first)}, 90% ${sec(ninety)}, 99% ${sec(all99)}; asleep / on the floor at 10, 20, ... 120 s: ${asleepAt.map((a, k) => `${a}/${onFloorAt[k]}`).join(', ')}\n    left the floor: ${left.size} (${[...left.values()].join('; ') || '-'})`);
  }
}
process.exit(0);
