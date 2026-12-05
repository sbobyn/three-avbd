// STE-3747 acceptance: the compounds page's pour (examples/compounds-scene.ts, tests-gpu/compounds-page.gpu.test.ts's
// loss rule) with `solidHeightfields: 'columns'` against `true` (the default, the control), CCD off and `ccd: true`,
// at 2,000 and 10,000 compounds and four seeds each. Headless Dawn, World level, M4 Max only.
//
// The pour is the page's (the same layout, kinds, mix, terrain and World settings: dt 1/60, 10 iterations), but its
// generator's seed is a parameter here: the page seeds it with the count, so the page's own pour is seed = count. This
// file copies the page's placement with that one change (`place` below); the example is untouched.
//
//   pour  each count × seed × ccd (off, true) × solidHeightfields (true, 'columns'): 600 steps (10 s). Every 10 steps
//         the poses are read: the deepest any part point is below the ground (the test's part points: box corners, a
//         capsule end's or a sphere's bottom), over the run and at step 600; at every 60th step a compound with a part
//         point more than 0.2 m under, off the grid or not finite is lost (the page test's rule). Every step the
//         counters: the steps with an overflow flag. At the end world.error, and held against overflowing steps.
//   cost  'columns' over `true` on the page's pour of 10,000 (seed 10,000), CCD off: two Worlds built alike, batches
//         of 10 steps with the queue drained, timed alternately (the order swapped each batch); steps 1-10 untimed;
//         windows 11-180 (falling and landing) and 181-600; ratios only, on whatever load there is (stated).
//
// Bounds and expectations, stated 2026-12-05 before the first run (bounds lead-set or lead-approved):
//   seeds: 2,000 at 2000 (the page's), 2001, 2002, 2003; 10,000 at 10000 (the page's), 10001, 10002, 10003.
//   'columns', every run: 0 lost; world.error null; every overflowing step held; no step with an overflow flag that
//     `true` at the same count, seed and ccd does not raise at that step; the deepest part point ever below the ground
//     at a read under 0.15 m with CCD off (the top layer of 10,000 lands at about 9.3 m/s, 0.155 m a step: a contact
//     is found up to a step's travel deep, STE-3746's gap 1, not this ticket's) and under 0.05 m with ccd: true; at
//     step 600 the deepest under 0.02 m (every part back near the 1 cm margin).
//   `true`, the control (expected to fail the bound): seed 10000, CCD off, loses 5923 and 7473 (recorded over 180
//     steps; more possible over 600); with ccd: true it loses at least 1 (STE-3740's table 5607); 2,000 at seed 2000
//     loses 0 either way. The other seeds: some losses at 10,000, few or none at 2,000.
//   cost: 'columns' over `true` within 1.05 in both windows (scripts/solid-heightfields-cost.ts --columns recorded
//     the rule's cost on the walk; this is the whole step).
//   Results (docs/FINDINGS.md "Heightfield columns, acceptance"): 'columns' lost 0 in 15 of 16 runs (2,000 at seed
//     2002 without CCD loses 1550 under both settings); both depth bounds missed in every run (0.151-0.208 m without
//     CCD, 0.106-0.174 m with); at step 600 one run at 0.021 m; cost 1.08-1.10 (wrong: FINDINGS had already recorded
//     +6.9% on 2,000). The control: ccd: true lost 0 at every seed (wrong).
//
//   node --experimental-transform-types --no-warnings scripts/columns-acceptance.ts [pour,cost] [counts] [seed offsets] [ccd off,on] [solid true,columns]
import { COUNTS, DROP, JITTER, KINDS, MIX, PILE, PITCH, pileLayout, TERRAIN, groundHeights, worldOptions } from '../examples/compounds-scene.ts';
import { transform, vec3 } from '../src/avbd3d/ref/math.ts';
import { heightfieldCorners, type Heightfield } from '../src/queries/heightfield.ts';
import { type Body, type Quat, type Vec3, World } from '../src/lib/index.ts';
import { device, skip } from '../tests-gpu/device.ts';

if (!device) {
  console.log(`skipped: ${skip}`);
  process.exit(0);
}
const gpu: GPUDevice = device;
const info = gpu.adapterInfo;
console.log(`adapter: ${[info?.vendor, info?.architecture, info?.description].filter(Boolean).join(' · ') || 'unknown'}`);
const arg = (i: number, d: string) => (process.argv[i] ?? d).split(',');
const parts = arg(2, 'pour,cost');
const counts = arg(3, `${COUNTS.start},${COUNTS.max}`).map(Number);
const offsets = arg(4, '0,1,2,3').map(Number);
const ccds = arg(5, 'off,on');
const solids = arg(6, 'true,columns').map((s) => (s === 'true' ? true : (s as 'columns')));
const STEPS = 600, READ = 10, LOSS_READ = 60, UNDER = 0.2;
const f = (x: number, d = 3) => x.toFixed(d);

/** mulberry32, as the page's generator. */
function random(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
/** The highest sample of the grid cells within `r` of (x, z), as the page's. */
function areaTop(heights: ArrayLike<number>, x: number, z: number, r: number): number {
  const n = TERRAIN.samples, cell = TERRAIN.size / (n - 1);
  const at = (v: number) => Math.min(Math.max(Math.floor((v + TERRAIN.size / 2) / cell), 0), n - 1);
  let top = -Infinity;
  for (let i = at(z - r); i <= Math.min(at(z + r) + 1, n - 1); i++) for (let j = at(x - r); j <= Math.min(at(x + r) + 1, n - 1); j++) top = Math.max(top, heights[i * n + j]);
  return top;
}
/** The page's terrain and pour (buildCompounds with fill()), its generator seeded with `seed`. */
function place(world: World, count: number, seed: number, heights: Float32Array): { terrain: Body; pile: Body[] } {
  const { columns, half } = pileLayout(count);
  const n = TERRAIN.samples;
  const terrain = world.addHeightfield({ heights, rows: n, columns: n, size: [TERRAIN.size, TERRAIN.size], friction: TERRAIN.friction })!;
  const rand = random(seed);
  const pile: Body[] = [];
  for (let k = 0; k < count; k++) {
    const per = columns * columns;
    const layer = Math.floor(k / per);
    const x = (k % columns) * PITCH - half + (rand() - 0.5) * JITTER;
    const z = Math.floor((k % per) / columns) * PITCH - half + (rand() - 0.5) * JITTER;
    const position: Vec3 = [x, areaTop(heights, x, z, 0.8) + DROP + layer * PITCH, z];
    const q = [rand() - 0.5, rand() - 0.5, rand() - 0.5, rand() - 0.5];
    const l = Math.hypot(...q) || 1;
    const body = world.addCompound({ parts: [...KINDS[MIX[k % MIX.length]]], position, rotation: q.map((c) => c / l) as Quat, ...PILE });
    if (!body) throw new Error(`the World refused compound ${k}`);
    pile.push(body);
  }
  return { terrain, pile };
}

/** World y of the ground under (x, z), or null off the grid (tests-gpu/compounds-page.gpu.test.ts). */
function groundY(hf: Heightfield, x: number, z: number): number | null {
  const u = (x - hf.xs[0]) / hf.cell[0], v = (z - hf.zs[0]) / hf.cell[1];
  if (!(u >= 0 && v >= 0 && u <= hf.columns - 1 && v <= hf.rows - 1)) return null;
  const j = Math.min(Math.floor(u), hf.columns - 2), i = Math.min(Math.floor(v), hf.rows - 2);
  const t = 2 * (i * (hf.columns - 1) + j) + (u - j >= v - i ? 0 : 1);
  const [a, b, c] = heightfieldCorners(hf, t).map(([r, s]) => [hf.xs[s], hf.local[r * hf.columns + s], hf.zs[r]]);
  const e1 = [b[0] - a[0], b[1] - a[1], b[2] - a[2]], e2 = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
  const nn = [e1[1] * e2[2] - e1[2] * e2[1], e1[2] * e2[0] - e1[0] * e2[2], e1[0] * e2[1] - e1[1] * e2[0]];
  return a[1] - (nn[0] * (x - a[0]) + nn[2] * (z - a[2])) / nn[1] + hf.center[1];
}
/** The lowest points of a compound's parts: box corners, capsule-end and sphere bottoms (the page test's). */
function partPoints(body: Body): number[][] {
  const out: number[][] = [];
  for (const c of body.compound!.shape.children) {
    const [x, y, z] = c.size;
    if (c.shape === 'box') {
      for (let k = 0; k < 8; k++) out.push([...transform(vec3(), body.position, body.rotation, transform(vec3(), c.position, c.rotation, [(k & 1 ? 0.5 : -0.5) * x, (k & 2 ? 0.5 : -0.5) * y, (k & 4 ? 0.5 : -0.5) * z]))]);
      continue;
    }
    const r = x / 2;
    const h = Math.max(y / 2 - r, 0);
    for (const s of [-1, 1]) {
      const p = transform(vec3(), body.position, body.rotation, transform(vec3(), c.position, c.rotation, [0, s * h, 0]));
      out.push([p[0], p[1] - r, p[2]]);
    }
  }
  return out;
}

async function make(count: number, seed: number, ccd: string, solid: true | 'columns', heights: Float32Array) {
  const world = await World.create({ device: gpu, ...worldOptions(pileLayout(count)), solidHeightfields: solid, ...(ccd === 'on' ? { ccd: true } : {}) });
  return { world, ...place(world, count, seed, heights) };
}

const heights = groundHeights();
const flagSteps = new Map<string, Set<number>>();

if (parts.includes('pour')) {
  console.log(`\n== pour: ${STEPS} steps, poses read every ${READ}, lost at every ${LOSS_READ}th (a part point ${UNDER} m under, off the grid or not finite)`);
  for (const count of counts) for (const offset of offsets) for (const ccd of ccds) for (const solid of solids) {
    const seed = count + offset;
    const { world, terrain, pile } = await make(count, seed, ccd, solid, heights);
    const hf = terrain.heightfield!.heightfield;
    const lost = new Map<number, number>();
    const flags = new Set<number>();
    let deepest = 0, deepestAt = 0, deepestBody = -1, endDeepest = 0;
    try {
      for (let step = 1; step <= STEPS; step++) {
        world.step();
        if ((await world.solver.readCounters()).overflow) flags.add(step);
        if (step % READ) continue;
        await world.read();
        let now = 0;
        for (const b of pile) {
          let worst = 0, out = false;
          for (const p of partPoints(b)) {
            const g = p.every(Number.isFinite) ? groundY(hf, p[0], p[2]) : null;
            if (g === null) { out = true; break; }
            worst = Math.max(worst, g - p[1]);
          }
          if (step % LOSS_READ === 0 && !lost.has(b.index) && (out || worst > UNDER)) lost.set(b.index, step);
          if (out) continue;
          now = Math.max(now, worst);
          if (worst > deepest) { deepest = worst; deepestAt = step; deepestBody = b.index; }
        }
        if (step === STEPS) endDeepest = now;
      }
      const { heldSteps, overflowSteps } = await world.readContactStorage();
      const key = `${count} ${seed} ${ccd}`;
      let extra = '';
      if (solid === true) flagSteps.set(key, flags);
      else if (flagSteps.has(key)) {
        const control = flagSteps.get(key)!;
        const more = [...flags].filter((s) => !control.has(s));
        extra = `; overflow-flag steps \`true\` has not: ${more.length ? more.join(' ') : 'none'}`;
      }
      console.log(`  ${count}, seed ${seed}${offset === 0 ? ' (the page)' : ''}, ccd ${ccd}, solidHeightfields ${solid}: lost ${lost.size}${lost.size ? ` [${[...lost].map(([i, s]) => `${i} at ${s}`).join(', ')}]` : ''}; deepest part point ever ${f(deepest)} m (body ${deepestBody}, step ${deepestAt}), at step ${STEPS} ${f(endDeepest)} m; error ${world.error ?? 'null'}; overflowing steps ${overflowSteps}, held ${heldSteps}; steps with an overflow flag ${flags.size}${extra}`);
    } finally {
      world.destroy();
    }
  }
}

if (parts.includes('cost')) {
  const windows: [string, number, number][] = [['warm-up', 1, 10], ['11-180', 11, 180], ['181-600', 181, 600]];
  console.log(`\n== cost: 'columns' over \`true\`, the page's pour of ${COUNTS.max} (seed ${COUNTS.max}), CCD off; batches of 10 timed alternately (queue drained)`);
  for (let run = 1; run <= 3; run++) {
    const t = await make(COUNTS.max, COUNTS.max, 'off', true, heights), c = await make(COUNTS.max, COUNTS.max, 'off', 'columns', heights);
    const ms = { t: new Map<string, number>(), c: new Map<string, number>() };
    try {
      for (let s0 = 1, k = 0; s0 <= STEPS; s0 += 10, k++) {
        const w = windows.find(([, a, z]) => s0 >= a && s0 <= z)![0];
        for (const [name, world] of (k % 2 ? [['c', c.world], ['t', t.world]] : [['t', t.world], ['c', c.world]]) as ['t' | 'c', World][]) {
          const t0 = performance.now();
          for (let s = 0; s < 10; s++) world.step();
          await gpu.queue.onSubmittedWorkDone();
          ms[name].set(w, (ms[name].get(w) ?? 0) + performance.now() - t0);
        }
      }
      console.log(`  run ${run}: ${windows.slice(1).map(([w, a, z]) => { const n = z - a + 1, x = ms.t.get(w)! / n, y = ms.c.get(w)! / n; return `${w} true ${f(x)} ms/step, 'columns' ${f(y)} (${f(y / x)})`; }).join('; ')}`);
    } finally {
      t.world.destroy();
      c.world.destroy();
    }
  }
}
process.exit(0);
