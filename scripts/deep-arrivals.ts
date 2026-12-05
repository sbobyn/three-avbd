// Boxes that arrive at a fixed floor fast enough to enter it before any contact exists (STE-3760; docs/FINDINGS.md
// 2026-12-05 "Deep arrivals"). Headless Dawn, World level (Y up), M4 Max only. No solver change: every setting here
// exists today.
//
// The pour is scripts/rest-depth.ts's pile: a World at dt 1/30 with sleep: true (defaultSleep()), 10 iterations, a
// 48 × 1 × 48 m fixed floor (top y = 0, underside −1, |x|, |z| ≤ 24) and 2,000 boxes of 0.5-1.2 m in 20 layers of
// 10 × 10 at spacing 1.6 m from y = 2 (LCG seed 12345), all released at once: the upper layers reach the floor at
// 15-20 m/s. readSleep every 10 steps, as there. "Deep" is a box's lowest corner below the floor's top, counted while
// its centre is over the floor (|x|, |z| ≤ 24) and above y = −1.7. Any setting change reroutes the whole pour, so a
// named box's fate under another setting can be a different path rather than a fix: the all-box counts are the measure.
//
//   trace     the base run, from step 55 to two steps after box slot 1804's centre passes the floor's underside: its
//             centre, deepest corner, speed, its contacts from the last step's buffers (other body, normal onto it,
//             C0, λ), its colour and the counters (overflow bits, held and overflow steps, pairs, manifolds, contacts).
//             λ is the contact buffer's word as read after the step: indicative, not the end-of-step force for sure.
//   variants  one change at a time, 900 steps (60 Hz: 1,800): whether slot 1804 goes through (centre below −1), its
//             deepest corner, and how many boxes are ever more than 0.25 m and 0.10 m deep; bodies read every step
//             while the pour lands (to step 450), then every 10. Changes: none, ccd: true, contact storage doubled,
//             the documented deepContacts, 60 Hz, 20 iterations, sleep off.
//   low       the same 2,000 boxes poured a layer at a time, a layer of 100 every 45 steps, then 300 steps more; ccd
//             off, and on as the control. Two release heights: `tall`, each layer 1.85 m above the tallest box top
//             there (centre + 0.6 m), and `column`, each box 1.6 m above the tallest box top within 0.9 m of its own x
//             and z (or the floor). The run reports each box's fastest fall in its first second. Bodies read every step.
//   cost      what ccd: true costs on the all-at-once pour: two Worlds (off, ccd: true) built alike, stepped in batches
//             of 10 with the queue drained, timed alternately (the order swapped every batch), the untimed readSleep
//             between; ms per step and the ccd/off ratio per window: falling (steps 11-50; 1-10 untimed, where the pipelines
//             compile), landing (51-250),
//             settling (251-600), and each World's asleep count at each window's end. Three runs in one process. Each
//             World follows its own pour, so the landing and settling windows compare two different piles. Wall time
//             on whatever GPU load there is: stated, not arranged; ratios only.
//
// Expectations, stated before each part's first run (2026-12-05):
//   trace: box 1804 lands and is pressed in over several steps by boxes above, its floor contacts' C0 growing
//     negative under contacts from above with large λ; once its centre is past the floor's mid-plane (−0.5) the
//     floor's normal turns over and pushes it out the underside; maybe a held or overflowing step. (Wrong, except the
//     last part: see FINDINGS.)
//   variants: ccd: true does not help (the box is already in contact); 20 iterations and 60 Hz keep it on the floor;
//     storage doubled changes nothing unless the trace shows an overflow; deepContacts helps only while the normal is
//     still up; sleep off changes nothing. A few boxes other than 1804 deeper than 0.25 m. (ccd and the count wrong.)
//   low: arriving at about 5 m/s, a box enters at most 0.17 m in its contact-free step, against a least thickness of
//     0.5 m, and the new contact stops it within a few centimetres more: some boxes (under 20) deeper than 0.10 m,
//     none deeper than 0.25 m; with ccd, none deeper than 0.10 m. (Run 1 released 1.85 m above the tallest top, `tall`:
//     the boxes arrived at a median 7.5 m/s, not 5, and 9 went deeper than 0.25 m, 185 deeper than 0.10 m.)
//     Stated before `column` (2026-12-05): it arrives at a median near 5 m/s; deeper than 0.10 m, under 50; deeper
//     than 0.25 m, 0-2.
//   cost: ccd: true costs 2-5% a step while the pour falls and lands (the box pour on a quiet GPU: 1.045 of off,
//     FINDINGS 2026-12-05 "CCD cost on a quiet GPU"), and within 3% of off settling; under load the ratios spread
//     wider, so each run's ratio is stated. (Run 1: 1.08-1.24 falling and landing, 1.63-1.68 settling; wrong.)
//     Stated before the rerun with asleep counts: the settling window's ratio comes from the ccd pile being less
//     asleep than the off one, not from the pass. (Wrong as measured: 1,981 against 1,977 asleep at its end.) Stated
//     before leaving steps 1-10 untimed: the falling ratio drops to within 5% of off. (Wrong: 1.23-1.24, steadier.)
//
//   node --experimental-transform-types --no-warnings scripts/deep-arrivals.ts [trace,variants,low,cost] [variant names]
import { B_POS, B_ROT, B_SIZE, B_VEL, BODY_FLOATS, CONTACT_WORDS, K_LAM, K_RB, M_GEO, MANIFOLD_WORDS } from '../src/avbd3d/gpu/layout.ts';
import type { GpuCounters3D } from '../src/avbd3d/gpu/solver.ts';
import { type Body, type Quat, World, type WorldOptions } from '../src/lib/index.ts';
import { device, skip } from '../tests-gpu/device.ts';

if (!device) {
  console.log(`skipped: ${skip}`);
  process.exit(0);
}
const gpu: GPUDevice = device;
const parts = (process.argv[2] ?? 'trace,variants,low,cost').split(',');
const onlyVariants = process.argv[3]?.split(',');
const info = gpu.adapterInfo;
console.log(`adapter: ${[info?.vendor, info?.architecture, info?.description].filter(Boolean).join(' · ') || 'unknown'}`);
const TARGET = 1804;
const N = 10, SPACING = 1.6, HALF_FLOOR = 24;
const f = (x: number, d = 3) => x.toFixed(d);

/** Lowest y of box slot i's corners: centre y − Σ_k |R_yk| h_k. */
function lowest(b: Float32Array, i: number): number {
  const o = i * BODY_FLOATS;
  const [x, y, z, w] = [b[o + B_ROT], b[o + B_ROT + 1], b[o + B_ROT + 2], b[o + B_ROT + 3]];
  const r = [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)];
  return b[o + B_POS + 1] - (Math.abs(r[0]) * b[o + B_SIZE] + Math.abs(r[1]) * b[o + B_SIZE + 1] + Math.abs(r[2]) * b[o + B_SIZE + 2]) / 2;
}
/** Centre over the floor and not yet through it. */
const overFloor = (b: Float32Array, i: number) => {
  const o = i * BODY_FLOATS;
  return Math.abs(b[o + B_POS]) <= HALF_FLOOR && Math.abs(b[o + B_POS + 2]) <= HALF_FLOOR && b[o + B_POS + 1] >= -1.7;
};

/** The 2,000 boxes' sizes and rotations, in rest-depth.ts's order (layer y, then x, then z). */
function boxSpecs(): { size: [number, number, number]; rotation: Quat; x: number; z: number; layer: number }[] {
  let seed = 12345;
  const rand = () => ((seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0) / 2 ** 32);
  const out: ReturnType<typeof boxSpecs> = [];
  for (let y = 0; y < 20; y++) for (let x = 0; x < N; x++) for (let z = 0; z < N; z++) {
    const q = [rand() - 0.5, rand() - 0.5, rand() - 0.5, rand() - 0.5];
    const l = Math.hypot(...q);
    out.push({ rotation: q.map((c) => c / l) as Quat, size: [0.5 + rand() * 0.7, 0.5 + rand() * 0.7, 0.5 + rand() * 0.7], x: (x - N / 2) * SPACING, z: (z - N / 2) * SPACING, layer: y });
  }
  return out;
}

async function makeWorld(options: Partial<WorldOptions>): Promise<World> {
  const world = await World.create({ device: gpu, maxBodies: 2100, dt: 1 / 30, sleep: true, ...options } as WorldOptions);
  world.addBox({ size: [N * SPACING * 3, 1, N * SPACING * 3], position: [0, -0.5, 0], fixed: true });
  return world;
}
/** The all-at-once pour. */
async function pour(options: Partial<WorldOptions>): Promise<{ world: World; boxes: Body[] }> {
  const world = await makeWorld(options);
  const boxes = boxSpecs().map((s) => world.addBox({ size: s.size, position: [s.x, 2 + s.layer * SPACING, s.z], rotation: s.rotation })!);
  return { world, boxes };
}
const sleeps = (options: Partial<WorldOptions>) => options.sleep !== false;

interface Internals { read(b: GPUBuffer, size: number, offset?: number): Promise<ArrayBuffer>; storage: { parity: number; manifoldBuffers: GPUBuffer[]; contactBuffers: GPUBuffer[]; colorBuffer: GPUBuffer }; manifoldCapacity: number; contactCapacity: number }

/** The last step's manifolds touching slot i (normal onto i, C0 and λ per point), its colour and the counters. */
async function contactsOf(world: World, i: number): Promise<{ counters: GpuCounters3D; out: { other: number; normal: number[]; c0: number[]; lam: number[] }[]; color: number }> {
  const s = world.solver as unknown as Internals;
  const counters = await world.solver.readCounters();
  const pairs = Math.min(counters.manifolds, s.manifoldCapacity);
  const points = Math.min(counters.contacts, s.contactCapacity);
  const last = 1 - s.storage.parity;
  const [mw, cw] = await Promise.all([s.read(s.storage.manifoldBuffers[last], Math.max(1, pairs) * MANIFOLD_WORDS * 4), s.read(s.storage.contactBuffers[last], Math.max(1, points) * CONTACT_WORDS * 4)]);
  const mu = new Uint32Array(mw), mf = new Float32Array(mw), cf = new Float32Array(cw);
  const out: { other: number; normal: number[]; c0: number[]; lam: number[] }[] = [];
  for (let m = 0; m < pairs; m++) {
    const o = m * MANIFOLD_WORDS;
    if (mu[o] !== i && mu[o + 1] !== i) continue;
    // The manifold's normal points from b to a (a > b): onto i when i is a
    const sign = mu[o] === i ? 1 : -1;
    const c0: number[] = [], lam: number[] = [];
    for (let c = mu[o + 2]; c < mu[o + 2] + (mu[o + 3] & 15) && c < points; c++) {
      c0.push(cf[c * CONTACT_WORDS + K_RB + 3]);
      lam.push(cf[c * CONTACT_WORDS + K_LAM]);
    }
    out.push({ other: mu[o] === i ? mu[o + 1] : mu[o], normal: [...mf.subarray(o + M_GEO, o + M_GEO + 3)].map((v) => v * sign), c0, lam });
  }
  const color = new Uint32Array(await s.read(s.storage.colorBuffer, 4, i * 4))[0];
  return { counters, out, color };
}

if (parts.includes('trace')) {
  const { world, boxes } = await pour({});
  const floor = world.bodies[0].index;
  console.log(`\n== trace: the all-at-once pour, ccd off; floor slot ${floor}; storage at the start ${JSON.stringify(world.contactStorage.capacity)}`);
  let after = 0;
  for (let s = 1; s <= 120 && after < 3; s++) {
    world.step();
    if (s % 10 === 0) await world.readSleep();
    if (s < 55) continue;
    const b = await world.solver.readBodies();
    const o = TARGET * BODY_FLOATS, y = b[o + B_POS + 1];
    const { counters, out, color } = await contactsOf(world, TARGET);
    if (s === 55) console.log(`  slot ${TARGET}: box ${boxes.findIndex((x) => x.index === TARGET)} of the pour, size ${[0, 1, 2].map((k) => f(b[o + B_SIZE + k], 2)).join(' × ')}`);
    const desc = out.map((c) => `${c.other === floor ? 'FLOOR' : `#${c.other}${b[c.other * BODY_FLOATS + B_POS + 1] > y ? ' (above)' : ' (below)'}`} n (${c.normal.map((x) => f(x, 2)).join(', ')}) C0 [${c.c0.map((x) => f(x)).join(' ')}] λ [${c.lam.map((x) => f(x, 0)).join(' ')}]`);
    console.log(`step ${s}: centre (${f(b[o + B_POS], 2)}, ${f(y)}, ${f(b[o + B_POS + 2], 2)}), deepest corner ${f(-lowest(b, TARGET))}, |v| ${f(Math.hypot(b[o + B_VEL], b[o + B_VEL + 1], b[o + B_VEL + 2]), 2)} (vy ${f(b[o + B_VEL + 1], 2)}), colour ${color}; overflow ${counters.overflow}, held ${counters.heldSteps ?? '-'}, overflow steps ${counters.overflowSteps ?? '-'}, pairs ${counters.pairs}, manifolds ${counters.manifolds}, contacts ${counters.contacts}\n    ${out.length} manifolds: ${desc.join('\n                  ') || '-'}`);
    if (y < -1) after++;
  }
  console.log(`  storage after: ${JSON.stringify(world.contactStorage)}`);
  world.destroy();
}

/** Per box, the deepest it ever is. */
function track(deepest: Map<number, number>, b: Float32Array, slots: number[]): void {
  for (const i of slots) {
    if (!overFloor(b, i)) continue;
    const d = -lowest(b, i);
    if (d > (deepest.get(i) ?? 0)) deepest.set(i, d);
  }
}
const counts = (deepest: Map<number, number>) => {
  const deep = [...deepest].filter(([, d]) => d > 0.25).sort((a, c) => c[1] - a[1]);
  return `boxes ever > 0.25 m deep: ${deep.length} (${deep.slice(0, 6).map(([i, d]) => `#${i} ${f(d)}`).join(', ') || '-'}); > 0.10 m: ${[...deepest].filter(([, d]) => d > 0.1).length}; deepest ${f(Math.max(0, ...deepest.values()))}`;
};

if (parts.includes('variants')) {
  const probe = await pour({});
  const cap = probe.world.contactStorage.capacity;
  probe.world.destroy();
  const doubled = { growth: 'adaptive' as const, perBody: { pairs: (2 * cap.pairs) / 2100, manifolds: (2 * cap.manifolds) / 2100, contacts: (2 * cap.contacts) / 2100, staged: 1 } };
  console.log(`\n== variants: storage at the start ${JSON.stringify(cap)}; doubled: perBody ${JSON.stringify(doubled.perBody)} (maxBodies 2100)`);
  const variants: [string, Partial<WorldOptions>, number][] = [
    ['none', {}, 1],
    ['ccd', { ccd: true }, 1],
    ['storage2x', { storage: doubled }, 1],
    ['deepContacts', { deepContacts: { alpha: 0.9, depth: 0.05, speed: 1 } }, 1],
    ['60Hz', { dt: 1 / 60 }, 2],
    ['iterations20', { iterations: 20 }, 1],
    ['sleepOff', { sleep: false }, 1],
  ];
  for (const [name, options, k] of variants) {
    if (onlyVariants && !onlyVariants.includes(name)) continue;
    const { world, boxes } = await pour(options);
    const slots = boxes.map((x) => x.index);
    const deepest = new Map<number, number>();
    let through = 0, targetDeepest = 0;
    try {
      for (let s = 1; s <= 900 * k; s++) {
        world.step();
        if (s % (10 * k) === 0 && sleeps(options)) await world.readSleep();
        if (s > 450 * k && s % (10 * k)) continue;
        const b = await world.solver.readBodies();
        track(deepest, b, slots);
        if (overFloor(b, TARGET)) targetDeepest = Math.max(targetDeepest, -lowest(b, TARGET));
        if (!through && b[TARGET * BODY_FLOATS + B_POS + 1] < -1) through = s;
      }
      const c = await world.solver.readCounters();
      console.log(`  ${name}: slot ${TARGET} ${through ? `through the floor at step ${through}` : 'stays on the floor'}, its deepest corner ${f(targetDeepest)}; ${counts(deepest)}; held steps ${c.heldSteps ?? '-'}, overflow steps ${c.overflowSteps ?? '-'}`);
    } finally {
      world.destroy();
    }
  }
}

if (parts.includes('low')) {
  console.log('\n== low: the 2,000 boxes a layer of 100 at a time, every 45 steps; 1,200 steps');
  for (const [release, options] of [['tall', {}], ['tall', { ccd: true }], ['column', {}], ['column', { ccd: true }]] as [string, Partial<WorldOptions>][]) {
    const world = await makeWorld(options);
    const specs = boxSpecs();
    const slots: number[] = [], born = new Map<number, number>(), fastest = new Map<number, number>();
    const deepest = new Map<number, number>();
    let b = await world.solver.readBodies();
    try {
      for (let s = 1; s <= 1200; s++) {
        if ((s - 1) % 45 === 0 && slots.length < specs.length) {
          // The top of what is there: the tallest box's centre plus its largest half size (a bound on its top)
          let top = 0;
          for (const i of slots) if (overFloor(b, i)) top = Math.max(top, b[i * BODY_FLOATS + B_POS + 1] + 0.6);
          for (const spec of specs.slice(slots.length, slots.length + 100)) {
            let local = 0;
            for (const i of slots) {
              const o = i * BODY_FLOATS;
              if (overFloor(b, i) && Math.abs(b[o + B_POS] - spec.x) < 0.9 && Math.abs(b[o + B_POS + 2] - spec.z) < 0.9) local = Math.max(local, b[o + B_POS + 1] + 0.6);
            }
            const y = release === 'tall' ? top + 1.85 : local + 1.6;
            const body = world.addBox({ size: spec.size, position: [spec.x, y, spec.z], rotation: spec.rotation })!;
            slots.push(body.index);
            born.set(body.index, s);
          }
        }
        world.step();
        if (s % 10 === 0) await world.readSleep();
        b = await world.solver.readBodies();
        track(deepest, b, slots);
        for (const i of slots) {
          if (s - born.get(i)! >= 30) continue;
          const v = -b[i * BODY_FLOATS + B_VEL + 1];
          if (v > (fastest.get(i) ?? 0)) fastest.set(i, v);
        }
      }
      const v = [...fastest.values()].sort((a, c) => a - c);
      const pick = (q: number) => f(v[Math.min(v.length - 1, Math.floor(q * v.length))], 2);
      const c = await world.solver.readCounters();
      const left = slots.filter((i) => b[i * BODY_FLOATS + B_POS + 1] < -1).length;
      console.log(`  ${release}, ccd ${options.ccd ? 'on' : 'off'}: fastest fall in a box's first second (m/s): median ${pick(0.5)}, 95% ${pick(0.95)}, max ${pick(1)}; ${counts(deepest)}; below the floor at the end ${left}; held steps ${c.heldSteps ?? '-'}`);
    } finally {
      world.destroy();
    }
  }
}

if (parts.includes('cost')) {
  const windows: [string, number, number][] = [['warm-up', 1, 10], ['falling', 11, 50], ['landing', 51, 250], ['settling', 251, 600]];
  console.log('\n== cost: ccd: true against off on the all-at-once pour, batches of 10 steps timed alternately (queue drained)');
  for (let run = 1; run <= 3; run++) {
    const off = await pour({}), on = await pour({ ccd: true });
    const ms = { off: new Map<string, number>(), on: new Map<string, number>() };
    const asleep = { off: new Map<string, number>(), on: new Map<string, number>() };
    try {
      for (let s0 = 1, k = 0; s0 <= 600; s0 += 10, k++) {
        const order = k % 2 ? [['on', on.world], ['off', off.world]] as const : [['off', off.world], ['on', on.world]] as const;
        const w = windows.find(([, a, z]) => s0 >= a && s0 <= z)![0];
        for (const [name, world] of order) {
          const t0 = performance.now();
          for (let s = 0; s < 10; s++) world.step();
          await gpu.queue.onSubmittedWorkDone();
          ms[name].set(w, (ms[name].get(w) ?? 0) + performance.now() - t0);
          asleep[name].set(w, (await world.readSleep()).sleeping);
        }
      }
      const rows = windows.slice(1).map(([w, a, z]) => {
        const n = z - a + 1, o = ms.off.get(w)! / n, c = ms.on.get(w)! / n;
        return `${w} off ${f(o)} ms/step, ccd ${f(c)} (${f(c / o)} of off), asleep at its end ${asleep.off.get(w)} / ${asleep.on.get(w)}`;
      });
      const [co, cc] = [await off.world.solver.readCounters(), await on.world.solver.readCounters()];
      console.log(`  run ${run}: ${rows.join('; ')}; held steps off ${co.heldSteps ?? '-'}, ccd ${cc.heldSteps ?? '-'}`);
    } finally {
      off.world.destroy();
      on.world.destroy();
    }
  }
}
process.exit(0);
