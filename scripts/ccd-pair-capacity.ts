// STE-3760, the lead's ruling of 2026-12-06 (C): what broadphase pair capacity a body slot `ccd` needs across the
// shipped scenes, and what 17 a slot would cost. Background (docs/FINDINGS.md 2026-12-06, trace (d) on #384's
// branch): the 1,000-compound pile test overflows its pair buffer by 7 of 4,400 with `ccd` on (4,321 wanted without);
// storage grows at a readback, at 80% full, and the pile's demand grows 1.5 times in ten steps. Measurement and a
// proposal only: no default capacity changes. Headless Dawn on the M4 Max only; counts and bytes, no timings. No M1
// or GTX 1080 figures.
//
//   node --experimental-transform-types --no-warnings scripts/ccd-pair-capacity.ts [scene ...]
//
// Scenes: the 15 World pages as scripts/cap-hits.ts builds them (copied from its lines 289-387 at this commit: each
// page's scene module at its start count, the same interactions before the same steps), 600 steps, one step a frame
// with the GPU awaited after each. Each without `ccd` and with `ccd: true`, storage as the page has it.
// Every step, from the counter buffer read raw (so this script's reads change nothing; the World's own readbacks
// grow storage as on the page): pairs wanted (body pairs plus geometry pairs, which share the buffer, records that
// did not fit included), the pair capacity, and the overflow bits. At the end: overflowSteps and heldSteps.
// Reported per scene and setting: body slots; the pair capacity at the start and the end, per slot; the most pairs
// wanted, per slot, and its step; the largest wanted / capacity on any step; steps with the pairs bit set; and, from
// the wanted series alone, the smallest whole number of pairs a slot at the start for which the World's rule (grow
// to twice the demand at a readback every 10 steps when over 80% full; the 4,096 floor kept) never overflows.
// Memory: a pair record is 8 bytes and nothing else is sized by the pair capacity (buffer-descriptor.ts), so a
// start of n a slot costs 8 n bytes a slot; the table prints today's against 17 a slot for each scene.
// Predictions (stated before the first run, 2026-12-06):
//   P1 `ccd` raises the most pairs wanted by at most 5% in every scene (the compound pile: 0.8%).
//   P2 no page overflows its pair buffer, with or without `ccd`.
//   P3 with `ccd` the most wanted is at most 8 a slot in every scene, and above today's floor of 4 a slot in at
//      least 3 of the 15 (storage grows in time on the pages).
//   P4 the smallest start that never overflows is the same with and without `ccd` in at least 13 of the 15.
//
// Added 2026-12-06 after the first run (P1, P2 and P4 held; P3 half held: at most 7.66 a slot, but above 4 a slot in
// one page only, showcase-mass-ratio, at step 1): no page comes near its pair buffer, so the scene that did overflow
// is added, `test pile`: the 1,000 compounds of tests-gpu/compounds.gpu.test.ts in its run 2 (its pileRun, copied,
// lines 178-190 and its storage), 1,100 slots.
//   Q1 (stated before its first run) the test pile's smallest start that never overflows is 5 a slot with `ccd` and
//      4 without; its most wanted is under 6 a slot in both.

import { buildClothPile, START as CLOTH_START, worldOptions as clothOptions } from '../examples/cloth-pile-scene.ts';
import { buildCompounds, COUNTS as COMPOUND_COUNTS, pileLayout as compoundLayout, worldOptions as compoundOptions } from '../examples/compounds-scene.ts';
import { buildCrowd, COUNTS as CAPE_COUNTS, worldOptions as capeOptions } from '../examples/cape-crowd-scene.ts';
import { buildFlagField, COUNTS as FLAG_COUNTS, worldOptions as flagFieldOptions } from '../examples/flag-field-scene.ts';
import { buildFlagPole, WORLD as FLAG_POLE_WORLD } from '../examples/flag-pole-scene.ts';
import { buildGarmentCrowd, COUNTS as GARMENT_COUNTS, worldOptions as garmentOptions } from '../examples/garment-crowd-scene.ts';
import { JellyPour, POUR, START as JELLY_START, worldOptions as jellyOptions } from '../examples/jelly-pour-scene.ts';
import { buildPans, COUNTS as PAN_COUNTS, panLayout, worldOptions as panOptions } from '../examples/kinematic-meshes-scene.ts';
import { buildParticleSheet, WORLD as SHEET_WORLD } from '../examples/particle-sheet-scene.ts';
import { buildRagdollCloth, START as RAGDOLL_CLOTH_START, worldOptions as ragdollClothOptions } from '../examples/ragdoll-cloth-scene.ts';
import { buildRagdollPile, COUNTS as RAGDOLL_COUNTS, pileLayout as ragdollLayout, worldOptions as ragdollOptions } from '../examples/ragdoll-pile-scene.ts';
import { buildMassRatio, START_RATIO, worldOptions as massRatioOptions } from '../examples/showcase-mass-ratio-scene.ts';
import { buildScale, COUNTS as SCALE_COUNTS, scaleLayout, STORAGE as SCALE_STORAGE, worldOptions as scaleOptions } from '../examples/showcase-scale-scene.ts';
import { buildTablecloth, COUNTS as TABLE_COUNTS, PULL, worldOptions as tableOptions } from '../examples/tablecloth-scene.ts';
import { buildTerrain, COUNTS as TERRAIN_COUNTS, terrainLayout, worldOptions as terrainOptions } from '../examples/terrain-scene.ts';
import { C_GEOMETRY_PAIRS } from '../src/avbd3d/gpu/layout.ts';
import { C_OVERFLOW, C_PAIRS, COUNTER_WORDS } from '../src/core/gpu-layout.ts';
import { World, type WorldOptions } from '../src/lib/index.ts';
import { device, skip } from '../tests-gpu/device.ts';

if (skip || !device) {
  console.log(`skipped: ${skip}`);
  process.exit(0);
}
const gpu = device;
const STEPS = 600;
const only = process.argv.slice(2);

interface Runner {
  world: World;
  step?(n: number): void | Promise<void>;
  acts?: { at: number; act(): void | Promise<void> }[];
}
type Extra = Partial<WorldOptions>;

// ---- Copied from scripts/cap-hits.ts (the World pages), with World options added ----------------------------------------

const PAGES: Record<string, (extra: Extra) => Promise<Runner>> = {
  compounds: async (extra) => {
    const count = COMPOUND_COUNTS.start, world = await World.create({ device: gpu, ...compoundOptions(compoundLayout(count)), ...extra });
    const pour = buildCompounds(world, count);
    while (pour.remaining > 0) pour.fill(1000);
    return { world, acts: [{ at: 301, act: () => pour.restack() }] };
  },
  terrain: async (extra) => {
    const count = TERRAIN_COUNTS.start, world = await World.create({ device: gpu, ...terrainOptions(terrainLayout(count)), ...extra });
    const pour = buildTerrain(world, count);
    while (pour.remaining > 0) pour.fill(8000);
    return { world, acts: [{ at: 301, act: () => pour.restack() }] };
  },
  'kinematic-meshes': async (extra) => {
    const count = PAN_COUNTS.start, world = await World.create({ device: gpu, ...panOptions(panLayout(count)), ...extra });
    const pans = buildPans(world, count);
    while (pans.remaining > 0) pans.fill(2500);
    return { world, acts: [{ at: 301, act: () => pans.restack() }] };
  },
  'showcase-scale': async (extra) => {
    const count = SCALE_COUNTS.start, world = await World.create({ device: gpu, ...scaleOptions(scaleLayout(count)), storage: SCALE_STORAGE, ...extra });
    const pile = buildScale(world, count);
    while (pile.remaining > 0) pile.fill(25000);
    return { world, acts: [301, 341, 381].map((at) => ({ at, act: () => { pile.fire([0, 20, -30], [0, 0, 0]); } })) };
  },
  'showcase-mass-ratio': async (extra) => {
    const world = await World.create({ device: gpu, ...massRatioOptions(), ...extra });
    const scene = buildMassRatio(world, START_RATIO);
    return { world, acts: [{ at: 301, act: () => { const t = scene.nearest(0, 0); if (t) scene.knock(t); } }] };
  },
  'ragdoll-pile': async (extra) => {
    const count = RAGDOLL_COUNTS.start, world = await World.create({ device: gpu, ...ragdollOptions(ragdollLayout(count)), ...extra });
    const pile = buildRagdollPile(world, count);
    return { world, acts: [{ at: 301, act: () => pile.dropAgain() }] };
  },
  'ragdoll-cloth': async (extra) => {
    const world = await World.create({ device: gpu, ...ragdollClothOptions(RAGDOLL_CLOTH_START), ...extra });
    buildRagdollCloth(world, RAGDOLL_CLOTH_START);
    return { world };
  },
  'cloth-pile': async (extra) => {
    const world = await World.create({ device: gpu, ...clothOptions(CLOTH_START), ...extra });
    buildClothPile(world, CLOTH_START);
    return { world };
  },
  'jelly-pour': async (extra) => {
    const world = await World.create({ device: gpu, ...jellyOptions(JELLY_START), ...extra });
    const pour = new JellyPour(world, JELLY_START);
    pour.pourWave(0);
    let lastWave = 0;
    return {
      world,
      step: async (n) => {
        if (pour.remaining > 0 && (n - 1 - lastWave) * world.dt >= POUR.every) {
          await world.read();
          pour.pourWave(pour.top());
          lastWave = n - 1;
        }
        world.step();
      },
    };
  },
  'cape-crowd': async (extra) => {
    const world = await World.create({ device: gpu, ...capeOptions(CAPE_COUNTS.start), ...extra });
    const crowd = buildCrowd(world, CAPE_COUNTS.start);
    let time = 0;
    return { world, step: () => { time += world.dt; crowd.frame(time); world.step(); } };
  },
  'garment-crowd': async (extra) => {
    const world = await World.create({ device: gpu, ...garmentOptions(GARMENT_COUNTS.start), ...extra });
    const crowd = buildGarmentCrowd(world, GARMENT_COUNTS.start);
    let time = 0;
    return { world, step: () => { time += world.dt; crowd.frame(time); world.step(); } };
  },
  'flag-field': async (extra) => {
    const world = await World.create({ device: gpu, ...flagFieldOptions(FLAG_COUNTS.start), ...extra });
    buildFlagField(world, FLAG_COUNTS.start);
    return { world };
  },
  tablecloth: async (extra) => {
    const world = await World.create({ device: gpu, ...tableOptions(TABLE_COUNTS.start), ...extra });
    const table = buildTablecloth(world, TABLE_COUNTS.start);
    let time = 0;
    let pull: { start: number; speed: number } | null = null;
    return { world, step: () => { time += world.dt; table.frame(time, pull); world.step(); }, acts: [{ at: 301, act: () => { pull = { start: time, speed: PULL.slow }; } }] };
  },
  'flag-pole': async (extra) => {
    const world = await World.create({ device: gpu, ...FLAG_POLE_WORLD, ...extra });
    const pole = buildFlagPole(world);
    return { world, acts: [301, 361].map((at) => ({ at, act: () => { pole.throwBall([4, 3, 6], [0, 2.5, 0]); } })) };
  },
  'particle-sheet': async (extra) => {
    const world = await World.create({ device: gpu, ...SHEET_WORLD, ...extra });
    buildParticleSheet(world);
    return { world };
  },
};

PAGES['test pile'] = async (extra) => {
  const { axisAngle, DUMBBELL_PARTS, L_PARTS } = await import('../tests/helpers/compounds.ts');
  const { perturbedGravity } = await import('../tests-gpu/chaotic-counts.ts');
  const world = await World.create({ device: gpu, maxBodies: 1100, storage: { growth: 'adaptive', perBody: { staged: 4 } }, gravity: perturbedGravity(2), ...extra });
  world.addBox({ size: [12, 1, 12], position: [0, -0.5, 0], fixed: true });
  for (const [x, z, sx, sz] of [[6.5, 0, 1, 12], [-6.5, 0, 1, 12], [0, 6.5, 12, 1], [0, -6.5, 12, 1]]) world.addBox({ size: [sx, 14, sz], position: [x, 7, z], fixed: true });
  let seed = 29;
  const rand = () => ((seed = (Math.imul(seed, 1103515245) + 12345) >>> 0) / 2 ** 32);
  for (let i = 0; i < 1000; i++) {
    const position: [number, number, number] = [(i % 10) - 4.5 + (rand() - 0.5) * 0.1, 1 + Math.floor(i / 100) * 1.1, (Math.floor(i / 10) % 10) - 4.5 + (rand() - 0.5) * 0.1];
    const rotation = axisAngle([rand() - 0.5, rand() - 0.5, rand() - 0.5], rand() * Math.PI) as [number, number, number, number];
    world.addCompound({ parts: i % 2 ? DUMBBELL_PARTS : L_PARTS, position, rotation, density: 500 });
  }
  // The test reads the bodies every 10 steps
  return { world, step: async (n) => { world.step(); if (n % 10 === 0) await world.read(); } };
};

// ---- The measurement ----------------------------------------------------------------------------------------------------

type Inner = { bodyCapacity: number; pairCapacity: number; read(b: GPUBuffer, size: number, offset?: number): Promise<ArrayBuffer>; storage: { counterBuffer: GPUBuffer } };

/** The smallest whole pairs a slot at the start for which growth at a readback every 10 steps never overflows `wanted`. */
function smallestStart(wanted: number[], slots: number): number {
  for (let n = 1; n <= 256; n++) {
    let capacity = Math.max(4096, n * slots), ok = true;
    for (let s = 1; s <= wanted.length && ok; s++) {
      const w = wanted[s - 1];
      if (w > capacity) ok = false;
      if (s % 10 === 0 && w > 0.8 * capacity) capacity = Math.max(2 * w, 1.25 * capacity);
    }
    if (ok) return n;
  }
  return Infinity;
}

async function measure(name: string, extra: Extra) {
  const r = await PAGES[name](extra);
  const s = r.world.solver as unknown as Inner;
  try {
    const slots = s.bodyCapacity, start = s.pairCapacity;
    const wanted: number[] = [];
    let most = 0, mostStep = 0, fullest = 0, bitSteps = 0;
    for (let n = 1; n <= STEPS; n++) {
      for (const a of r.acts ?? []) if (a.at === n) await a.act();
      if (r.step) await r.step(n); else r.world.step();
      await gpu.queue.onSubmittedWorkDone();
      const capacity = s.pairCapacity;
      const c = new Uint32Array(await s.read(s.storage.counterBuffer, COUNTER_WORDS * 4));
      const w = c[C_PAIRS] + c[C_GEOMETRY_PAIRS];
      wanted.push(w);
      if (w > most) { most = w; mostStep = n; }
      fullest = Math.max(fullest, w / capacity);
      if (c[C_OVERFLOW] & 1) bitSteps++;
    }
    const stats = await r.world.readContactStorage();
    return { slots, start, end: s.pairCapacity, most, mostStep, fullest, bitSteps, overflowSteps: stats.overflowSteps, heldSteps: stats.heldSteps, growth: stats.growth, least: smallestStart(wanted, slots) };
  } finally {
    r.world.destroy();
  }
}

const mb = (bytes: number) => (bytes / 2 ** 20).toFixed(2);
for (const name of Object.keys(PAGES)) {
  if (only.length && !only.includes(name)) continue;
  const rows: Awaited<ReturnType<typeof measure>>[] = [];
  for (const [label, extra] of [['no ccd', {}], ['ccd: true', { ccd: true }]] as [string, Extra][]) {
    let r: Awaited<ReturnType<typeof measure>>;
    try { r = await measure(name, extra); } catch (e) { console.log(`${name}, ${label}: not run: ${String(e).slice(0, 200)}`); continue; }
    rows.push(r);
    console.log(`${name}, ${label}: ${r.slots} slots (${r.growth}); pair capacity ${r.start} at the start (${(r.start / r.slots).toFixed(2)} a slot), ${r.end} at the end (${(r.end / r.slots).toFixed(2)}); most wanted ${r.most} (${(r.most / r.slots).toFixed(2)} a slot) at step ${r.mostStep}; fullest ${(100 * r.fullest).toFixed(0)}% of capacity; steps with the pairs bit ${r.bitSteps}; overflowSteps ${r.overflowSteps}, heldSteps ${r.heldSteps}; smallest start that never overflows ${r.least} a slot`);
  }
  if (rows.length === 2) console.log(`  ${name}: ccd's most wanted is ${(100 * (rows[1].most / rows[0].most - 1)).toFixed(1)}% above no ccd's; the pair buffer at the start ${mb(8 * rows[1].start)} MB, at 17 a slot ${mb(8 * 17 * rows[1].slots)} MB`);
}
process.exit(0);
