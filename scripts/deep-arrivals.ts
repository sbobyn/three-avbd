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
//   switch    (added 2026-12-05) whether cost's settling ratio is ccd's work or a different pile: four Worlds of the
//             pour, escaped boxes (centre below y = −1) removed at step 250 and after, switched at step 250: A off
//             throughout, B off then ccd: true (A's pile at 250), C ccd: true throughout, D ccd then off (C's pile).
//             Steps 251-260 untimed (B's variants compile), comparing A's poses with B's and D's with C's every step;
//             261-900 in batches of 10, the four timed in a rotating order with the queue drained; asleep counts every
//             10 steps; the GPU phases of one profiled step a batch over 261-400.
//   first-contact  (added 2026-12-05) low's `column` pour, ccd off, one setting at a time among those that reach a
//             new contact's starting penalty, its ramp or its recovery (solver params set after World.create, before
//             the first step; massPenalty is already on by default, so its row turns it off): boxes ever > 0.25 m and
//             > 0.10 m deep, the deepest, and the asleep count of the boxes on the floor at steps 1,000, 1,100, 1,200
//             (the last layer is released at step 856).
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
//     Stated before a scratch run of the settling window (2026-12-05): the extra time is in the collision phase and
//     comes from the escaped boxes, which ccd sweeps every step; with them removed, or a floor wide enough that none
//     leaves, settling is within 1.1 of off. (Wrong: 2.65 as is, 2.68 removed, 1.73 on a 400 m floor; the ccd pile
//     was 180 asleep at step 400 against 1,977.)
//   switch: B falls asleep within 10 steps of A and costs at most 1.1 of A while both settle; C and D fall asleep late
//     alike and cost alike. Then the settling ratio is ccd's pour leaving a pile that sleeps later, and ccd's work is
//     B / A. (Right but for D: it fell asleep at 430, C at 560.) That run switched B and D only, and the switch woke
//     every island of theirs (a solver parameter changed): B's 64 sleepers and D's 154 were the only poses differing
//     at step 251. Stated before waking A and C at the same step: A and B, and C and D, bit-identical through step
//     260, the sleep steps as before, B / A 1.0-1.1. (A and B first differ within the batch from 261; C and D are
//     identical to the batch from 381; C now falls asleep at 430 with D: see FINDINGS.)
//   first-contact: a box arriving at 4.9 m/s is 0.16 m in before its contact exists, so no setting brings the
//     > 0.10 m count near 0 (right); a stiffer first contact brings the > 0.25 m count down: massPenalty off is worse
//     than 5 (wrong: 3), betaLin ×10 and ×100 bring it to 0-2 (met, but ×100 does not settle); a faster recovery
//     (alpha 0.9, 0.5, deepContacts) changes either count little, the deepest being reached before it acts (right);
//     alpha 0.5 may keep the pile from sleeping by step 1,200 (wrong).
//
//   node --experimental-transform-types --no-warnings scripts/deep-arrivals.ts [support,arrivals,trace,variants,low,cost,switch,first-contact]
//     [variant names, or first-contact row prefixes]
import { B_ANGVEL, B_POS, B_SIZE, B_VEL, BODY_FLOATS, CONTACT_WORDS, K_LAM, K_RB, M_GEO, MANIFOLD_WORDS } from '../src/avbd3d/gpu/layout.ts';
import type { GpuCounters3D, GpuSolver3D, StepProfile } from '../src/avbd3d/gpu/solver.ts';
import { type Body, World, type WorldOptions } from '../src/lib/index.ts';
import { cornerMotion, boxSpecs, HALF_FLOOR, lowest, N, SPACING } from '../tests/helpers/deep-arrivals.ts';
import { device, skip } from '../tests-gpu/device.ts';

if (!device) {
  console.log(`skipped: ${skip}`);
  process.exit(0);
}
const gpu: GPUDevice = device;
const parts = (process.argv[2] ?? 'trace,variants,low,cost,switch,first-contact').split(',');
const onlyVariants = process.argv[3]?.split(',');
const info = gpu.adapterInfo;
console.log(`adapter: ${[info?.vendor, info?.architecture, info?.description].filter(Boolean).join(' · ') || 'unknown'}`);
const TARGET = 1804;
const f = (x: number, d = 3) => x.toFixed(d);

/** Centre over the floor and not yet through it. */
const overFloor = (b: Float32Array, i: number) => {
  const o = i * BODY_FLOATS;
  return Math.abs(b[o + B_POS]) <= HALF_FLOOR && Math.abs(b[o + B_POS + 2]) <= HALF_FLOOR && b[o + B_POS + 1] >= -1.7;
};

async function makeWorld(options: Partial<WorldOptions>): Promise<World> {
  const world = await World.create({ device: gpu, maxBodies: 2100, dt: 1 / 30, sleep: true, ...options } as WorldOptions);
  world.addBox({ size: [N * SPACING * 3, 1, N * SPACING * 3], position: [0, -0.5, 0], fixed: true });
  return world;
}
/** The all-at-once pour. */
async function pour(options: Partial<WorldOptions>, seed = 12345): Promise<{ world: World; boxes: Body[] }> {
  const world = await makeWorld(options);
  const boxes = boxSpecs(seed).map((s) => world.addBox({ size: s.size, position: [s.x, 2 + s.layer * SPACING, s.z], rotation: s.rotation })!);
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

// Explicit comparison at the same 60 Hz step, capacity and read cadence.
// Never discard a body that has already fallen below the slab.
if (parts.includes('support')) {
  const storage = { growth: 'adaptive', perBody: { pairs: 8, manifolds: 4, contacts: 8, staged: 1 } } as const;
  const deepContacts = { alpha: .9, depth: .01, speed: 1 };
  for (const seed of [12345, 12346, 12347, 12348, 12349, 12350]) {
    for (const [name, extra] of [['ccd', {}], ['dynamic', { ccdDynamic: true }],
      ['recovery', { deepContacts }], ['combined', { ccdDynamic: true, deepContacts }]] as const) {
      const { world, boxes } = await pour({ dt: 1 / 60, ccd: true, storage, ...extra }, seed);
      try {
        const slots = boxes.map(b => b.index);
        let maxDepth = 0, maxUp = 0, maxSpin = 0, deepSamples = 0;
        const escaped = new Set<number>();
        for (let step = 1; step <= 240; step++) {
          world.step();
          if (step % 20 === 0) await world.readSleep();
          const b = await world.solver.readBodies();
          for (const slot of slots) {
            const o = slot * BODY_FLOATS;
            const x = b[o + B_POS], y = b[o + B_POS + 1], z = b[o + B_POS + 2];
            const w = o + B_ANGVEL;
            const up = b[o + B_VEL + 1], spin = Math.hypot(b[w], b[w + 1], b[w + 2]);
            const depth = -lowest(b, slot);
            if (![x, y, z, up, spin, depth].every(Number.isFinite)) throw new Error(`Invalid box ${slot} at step ${step}`);
            if (Math.abs(x) > HALF_FLOOR || Math.abs(z) > HALF_FLOOR) continue;
            if (y < -1) escaped.add(slot);
            if (depth > .05) deepSamples++;
            maxDepth = Math.max(maxDepth, depth);
            maxUp = Math.max(maxUp, up);
            maxSpin = Math.max(maxSpin, spin);
          }
        }
        const { heldSteps, overflowSteps } = await world.readContactStorage();
        console.log(JSON.stringify({ seed, name, heldSteps, overflowSteps, escaped: escaped.size,
          maxDepth, deepSamples, maxUp, maxSpin }));
      } finally {
        world.destroy();
      }
    }
  }
}

// Opt-in, continuous per-step observations for the first four seconds. Separate
// a first crossing from a later push-through without inferring solver causes.
if (parts.includes('arrivals')) {
  for (const [name, options, k] of [['none', {}, 1], ['ccd', { ccd: true }, 1], ['60Hz', { dt: 1 / 60 }, 2], ['60Hz+ccd', { dt: 1 / 60, ccd: true }, 2], ['120Hz+ccd', { dt: 1 / 120, ccd: true }, 4]] as const) {
    const { world, boxes } = await pour(options);
    try {
      const slots = boxes.map(b => b.index);
      const first = new Map<number, number>();
      const deep = new Map<number, number>();
      const escaped = new Map<number, number>();
      function sample(before: Float32Array, after: Float32Array, slot: number, step: number) {
        const o = slot * BODY_FLOATS;
        return { slot, step, ...cornerMotion(before, after, slot), vy: before[o + B_VEL + 1],
          omega: Math.hypot(...before.subarray(o + B_ANGVEL, o + B_ANGVEL + 3)) };
      }
      const peaks = new Map<number, ReturnType<typeof sample>>();
      // All authored starting boxes clear the floor. Capture the first simulated
      // state before comparing subsequent steps, and verify that premise.
      world.step();
      let before = await world.solver.readBodies();
      if (slots.some(i => !(lowest(before, i) > 0))) throw new Error('Unexpected contact on step 1');
      for (let step = 2; step <= 120 * k; step++) {
        world.step();
        if (step % (10 * k) === 0) await world.readSleep();
        const after = await world.solver.readBodies();
        for (const i of slots) {
          const y = after[i * BODY_FLOATS + B_POS + 1];
          const depth = -lowest(after, i);
          if (!Number.isFinite(depth)) throw new Error('Non-finite pose at step ' + step);
          if (!overFloor(after, i) || depth <= 0) continue;
          if (!first.has(i)) first.set(i, step);
          if (depth > .25 && !deep.has(i)) deep.set(i, step);
          if (y < -1 && !escaped.has(i)) escaped.set(i, step);
          if (depth > (peaks.get(i)?.depth ?? 0)) peaks.set(i, sample(before, after, i, step));
        }
        before = after;
      }
      const rows = [...peaks.values()].sort((a, b) => b.depth - a.depth);
      const { heldSteps, overflowSteps } = await world.readContactStorage();
      console.log(JSON.stringify({ name, heldSteps, overflowSteps, deep: deep.size, escaped: escaped.size,
        deepOnFirst: [...deep].filter(([i, step]) => first.get(i) === step).length,
        rows: rows.filter((r, i) => i === 0 || deep.has(r.slot) || escaped.has(r.slot)).map(r =>
          ({ ...r, first: first.get(r.slot), firstDeep: deep.get(r.slot), escaped: escaped.get(r.slot) })) }));
    } finally {
      world.destroy();
    }
  }
}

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

/** Remove the boxes whose centre is below y = −1 (through the floor, or off its edge); how many. */
async function prune(world: World, alive: Set<Body>): Promise<number> {
  const b = await world.solver.readBodies();
  let n = 0;
  for (const box of [...alive]) {
    if (b[box.index * BODY_FLOATS + B_POS + 1] < -1) {
      box.remove();
      alive.delete(box);
      n++;
    }
  }
  return n;
}
const median = (a: number[]) => [...a].sort((x, y) => x - y)[Math.floor(a.length / 2)] ?? NaN;

if (parts.includes('switch')) {
  console.log('\n== switch: four Worlds of the all-at-once pour, ccd switched at step 250 (escaped boxes removed at 250 and after)');
  const names = ['A', 'B', 'C', 'D'] as const;
  const runs = Object.fromEntries(await Promise.all(names.map(async (n) => {
    const { world, boxes } = await pour(n === 'C' || n === 'D' ? { ccd: true } : {});
    return [n, { world, alive: new Set(boxes) }];
  }))) as Record<(typeof names)[number], { world: World; alive: Set<Body> }>;
  try {
    for (let s = 1; s <= 250; s++) {
      for (const n of names) {
        runs[n].world.step();
        if (s % 10 === 0) await runs[n].world.readSleep();
      }
    }
    const removed = await Promise.all(names.map((n) => prune(runs[n].world, runs[n].alive)));
    // Changing a solver parameter (ccdMinSpeed) wakes every island (GpuSolver3D.step), so A and C are woken at the
    // same step: the four differ from their twins by ccd alone
    runs.B.world.ccd = true;
    runs.D.world.ccd = null;
    runs.A.world.solver.wakeAll();
    runs.C.world.solver.wakeAll();
    // A against B and D against C: the first step (251-260) or batch end (to 900) at which a box's pose differs (the
    // four step alike: each batch's profiled step is one more step for each)
    const firstDiff: Record<string, string> = {};
    const compare = async (at: string) => {
      for (const [x, y] of [['A', 'B'], ['D', 'C']] as const) {
        if (firstDiff[x + y]) continue;
        const [bx, by] = [await runs[x].world.solver.readBodies(), await runs[y].world.solver.readBodies()];
        let count = 0, most = 0, fastest = 0;
        for (const box of runs[x].alive) {
          const o = box.index * BODY_FLOATS;
          let d = 0;
          for (const k of [0, 1, 2, 4, 5, 6, 7]) d = Math.max(d, Math.abs(bx[o + B_POS + k] - by[o + B_POS + k]));
          if (d === 0) continue;
          count++;
          most = Math.max(most, d);
          fastest = Math.max(fastest, Math.hypot(bx[o + B_VEL], bx[o + B_VEL + 1], bx[o + B_VEL + 2]));
        }
        if (count) firstDiff[x + y] = `first differs at ${at}: ${count} boxes' poses, by up to ${most.toExponential(1)}; the fastest of them ${fastest.toExponential(1)} m/s`;
      }
    };
    // Steps 251-260 untimed (B's variants compile)
    for (let s = 251; s <= 260; s++) {
      for (const n of names) runs[n].world.step();
      await compare(`step ${s}`);
    }
    for (const n of names) await runs[n].world.readSleep();
    const asleep: Record<string, number[]> = Object.fromEntries(names.map((n) => [n, []]));
    const windows = ['261-400', '401-600', '601-900'];
    const ms: Record<string, Record<string, number[]>> = Object.fromEntries(names.map((n) => [n, Object.fromEntries(windows.map((w) => [w, []]))]));
    const prof: Record<string, StepProfile[]> = Object.fromEntries(names.map((n) => [n, []]));
    for (let s0 = 261, k = 0; s0 <= 900; s0 += 10, k++) {
      const w = s0 <= 400 ? windows[0] : s0 <= 600 ? windows[1] : windows[2];
      for (const n of names.map((_, i) => names[(i + k) % names.length])) {
        const world = runs[n].world;
        const t0 = performance.now();
        for (let s = 0; s < 10; s++) world.step();
        await gpu.queue.onSubmittedWorkDone();
        ms[n][w].push((performance.now() - t0) / 10);
        asleep[n].push((await world.readSleep()).sleeping);
        if (s0 <= 400) {
          // One profiled step a batch, after the timed ten
          const got = new Promise<StepProfile | null>((done) => world.solver.profileNextStep(done));
          world.step();
          const p = await Promise.race([got, new Promise<null>((done) => setTimeout(() => done(null), 2000))]);
          if (p) prof[n].push(p);
        }
        await prune(world, runs[n].alive);
      }
      await compare(`the end of the batch from ${s0}`);
    }
    const allAt = (n: string) => {
      const i = asleep[n].findIndex((a) => a >= runs[n as 'A'].alive.size);
      return i < 0 ? 'never' : `${270 + 10 * i}`;
    };
    console.log(`  removed at 250: ${names.map((n, i) => `${n} ${removed[i]}`).join(', ')}; A vs B (the same pile): ${firstDiff.AB ?? 'identical to 900'}; D vs C: ${firstDiff.DC ?? 'identical to 900'}`);
    for (const n of names) {
      const phases = ['collision', 'coloring', 'solve', 'total'].map((p) => `${p} ${f(median(prof[n].map((q) => q[p as keyof StepProfile] as number)))}`).join(', ');
      console.log(`  ${n}: asleep at 270 ${asleep[n][0]}, 400 ${asleep[n][13]}, 600 ${asleep[n][33]}; all asleep at step ${allAt(n)}; ms/step median ${windows.map((w) => `${w} ${f(median(ms[n][w]))}`).join(', ')}; GPU 261-400 (median of ${prof[n].length}) ${phases}`);
    }
    for (const [x, y] of [['B', 'A'], ['C', 'A'], ['C', 'D']] as const) {
      console.log(`  ${x}/${y}: ${windows.map((w) => `${w} ${f(median(ms[x][w]) / median(ms[y][w]))}`).join(', ')}`);
    }
  } finally {
    for (const n of names) runs[n].world.destroy();
  }
}

if (parts.includes('first-contact')) {
  console.log('\n== first-contact: the low pour (`column`), ccd off, one first-contact or recovery setting at a time; 1,200 steps');
  const rows: [string, Partial<WorldOptions>, Partial<GpuSolver3D['params']>][] = [
    ['none (massPenalty on, betaLin 10,000, alpha 0.99)', {}, {}],
    ['massPenalty off', {}, { massPenalty: false }],
    ['betaLin 100,000', {}, { betaLin: 1e5 }],
    ['betaLin 1,000,000', {}, { betaLin: 1e6 }],
    ['alpha 0.9 (every row, joints too)', {}, { alpha: 0.9 }],
    ['alpha 0.5', {}, { alpha: 0.5 }],
    ['deepContacts { alpha: 0.9, depth: 0.05, speed: 1 }', { deepContacts: { alpha: 0.9, depth: 0.05, speed: 1 } }, {}],
    ['deepContacts { alpha: 0.5, depth: 0.01 }', { deepContacts: { alpha: 0.5, depth: 0.01 } }, {}],
  ];
  for (const [label, options, params] of rows) {
    if (onlyVariants && !onlyVariants.some((o) => label.startsWith(o))) continue;
    const world = await makeWorld(options);
    Object.assign(world.solver.params, params);
    const specs = boxSpecs();
    const slots: number[] = [];
    const deepest = new Map<number, number>();
    const asleepAt: string[] = [];
    let b = await world.solver.readBodies();
    try {
      for (let s = 1; s <= 1200; s++) {
        if ((s - 1) % 45 === 0 && slots.length < specs.length) {
          for (const spec of specs.slice(slots.length, slots.length + 100)) {
            let local = 0;
            for (const i of slots) {
              const o = i * BODY_FLOATS;
              if (overFloor(b, i) && Math.abs(b[o + B_POS] - spec.x) < 0.9 && Math.abs(b[o + B_POS + 2] - spec.z) < 0.9) local = Math.max(local, b[o + B_POS + 1] + 0.6);
            }
            slots.push(world.addBox({ size: spec.size, position: [spec.x, local + 1.6, spec.z], rotation: spec.rotation })!.index);
          }
        }
        world.step();
        const st = s % 10 === 0 ? await world.readSleep() : null;
        b = await world.solver.readBodies();
        track(deepest, b, slots);
        if (st && s >= 1000 && s % 100 === 0) asleepAt.push(`${s} ${st.sleeping} / ${slots.filter((i) => overFloor(b, i)).length}`);
      }
      const c = await world.solver.readCounters();
      console.log(`  ${label}: ${counts(deepest)}; asleep / on the floor at ${asleepAt.join(', ')}; held steps ${c.heldSteps ?? '-'}`);
    } finally {
      world.destroy();
    }
  }
}
process.exit(0);
