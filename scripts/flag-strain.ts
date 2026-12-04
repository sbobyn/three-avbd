// The aero flag's strain, read every step (STE-3653, D3-5 follow-up): tests-gpu/aero.gpu.test.ts' flag
// (1.2 × 0.8 m, 25 × 17, 0.15 kg/m², 2e4 N/m, bending 1e-4 N·m, aero, top and bottom of the hoist
// pinned, wind [12, 0, 1.5] m/s with gusts of 40%, dt 1/120) for 10 s with `strainLimit` 0.02, and
// without it. Its test read the strain every 15th frame and asserted ≤ 3%; read every frame the
// strain passed 3% (3.77% at frame 4, gusts 2.7–3.75%, measured by the lead). Measured here: the
// largest edge strain every step, split into the release (the flag starts flat and still in a 12 m/s
// wind: the first 1 s) and the gusts (1 to 10 s), with the step and frame it peaks at, at 20, 40 and
// 80 iterations: if the excess over the limit falls with iterations, it is the unconverged one-sided
// rows (expected at an iteration count), not a defect in them.
//
// Expected before running: at 20 iterations the release peak above 3% (the wind loads the flat flag
// all at once) and the gust peaks near 3%; both falling towards 2% with iterations.
//
// Run: node --experimental-transform-types --no-warnings scripts/flag-strain.ts [--json <file>]
import { writeFileSync } from 'node:fs';
import * as THREE from 'three/webgpu';
import type { Cloth } from '../src/lib/index.ts';
import { World } from '../src/lib/world.ts';
import { buildFlagField, COUNTS, worldOptions as fieldOptions } from '../examples/flag-field-scene.ts';
import { device, skip } from '../tests-gpu/device.ts';

if (!device) {
  console.log(`skipped: ${skip}`);
  process.exit(0);
}
const gpu: GPUDevice = device;
const args = process.argv.slice(2);
const jsonAt = args.indexOf('--json');
const jsonPath = jsonAt >= 0 ? args.splice(jsonAt, 2)[1] : null;
const info = gpu.adapterInfo;
const adapter = [info?.vendor, info?.architecture, info?.description].filter(Boolean).join(' · ') || 'unknown';
console.log(`adapter: ${adapter}`);

function worstStrain(cloth: Cloth): { strain: number; edge: number } {
  const p = cloth.set.positions;
  const e = cloth.topology.edges;
  const r = cloth.topology.positions;
  let strain = 0;
  let edge = -1;
  for (let k = 0; k < e.length; k += 2) {
    const [a, b] = [e[k], e[k + 1]];
    const now = Math.hypot(p[3 * a] - p[3 * b], p[3 * a + 1] - p[3 * b + 1], p[3 * a + 2] - p[3 * b + 2]);
    const rest = Math.hypot(r[3 * a] - r[3 * b], r[3 * a + 1] - r[3 * b + 1], r[3 * a + 2] - r[3 * b + 2]);
    if (now / rest - 1 > strain) {
      strain = now / rest - 1;
      edge = k / 2;
    }
  }
  return { strain, edge };
}

/**
 * The cases: the test's single flag at 20, 40 and 80 iterations with and without the limit (the World
 * default precision, compensated since #197), the same at 20 iterations with f32 positions, and the
 * test's two self-colliding flags (hoisted 55 mm apart in [10, 0, 3] m/s, the near one at three times
 * the drag), strain over both.
 */
const cases: { name: string; iterations: number; limited: boolean; precision?: 'f32'; pair?: boolean }[] = [
  ...[20, 40, 80].flatMap((iterations) => [true, false].map((limited) => ({ name: 'flag', iterations, limited }))),
  { name: 'flag, f32 positions', iterations: 20, limited: true, precision: 'f32' },
  ...[20, 40].map((iterations) => ({ name: 'two self-colliding flags', iterations, limited: true, pair: true })),
];
const rows = [];
for (const { name, iterations, limited, precision, pair } of cases) {
  {
    const world = await World.create({ device: gpu, maxBodies: 4, maxParticles: 1024, dt: 1 / 120, iterations, ...(precision ? { positionPrecision: precision } : {}) });
    world.wind = { velocity: pair ? [10, 0, 3] : [12, 0, 1.5], gust: 0.4 };
    const make = (z: number, drag: number) => world.addCloth(new THREE.PlaneGeometry(1.2, 0.8, 24, 16), {
      matrix: new THREE.Matrix4().makeTranslation(0.6, 1.6, z), density: 0.15, stretch: 2e4, bending: 1e-4, pins: [0, 16 * 25],
      ...(pair ? { selfCollision: true, aero: { drag } } : { aero: true }), ...(limited ? { strainLimit: 0.02 } : {}),
    })!;
    const cloths = pair ? [make(0, 3), make(0.055, 1)] : [make(0, 1)];
    const release = { strain: 0, step: 0, edge: -1 };
    const gusts = { strain: 0, step: 0, edge: -1 };
    /** Every step's largest strain, and how many steps (of the gusts' 1080) are above 2%, 2.5% and 3%. */
    const series: number[] = [];
    const above = { '0.02': 0, '0.025': 0, '0.03': 0 };
    for (let s = 1; s <= 1200; s++) {
      world.step();
      await world.read();
      const w = cloths.map(worstStrain).reduce((a, b) => (b.strain > a.strain ? b : a));
      series.push(w.strain);
      const into = s <= 120 ? release : gusts;
      if (w.strain > into.strain) Object.assign(into, { strain: w.strain, step: s, edge: w.edge });
      if (s > 120) for (const t of Object.keys(above) as (keyof typeof above)[]) if (w.strain > Number(t)) above[t]++;
    }
    const finite = cloths.every((c) => c.set.positions.every(Number.isFinite));
    world.destroy();
    // Sampled as the test did (every 15th frame of two steps)
    let sampled = 0;
    for (let f = 15; f <= 600; f += 15) sampled = Math.max(sampled, series[2 * f - 1]);
    const row = { name, iterations, limited, precision: precision ?? 'default (compensated)', release, gusts, gustStepsAbove: above, sampledEvery15thFrame: sampled, finite, series: series.map((x) => +x.toFixed(6)) };
    rows.push(row);
    const pct = (x: number) => `${(100 * x).toFixed(2)}%`;
    console.log(`${name}, ${iterations} it ${limited ? 'limit 2%' : 'no limit'}: release ${pct(release.strain)} at step ${release.step} (frame ${Math.ceil(release.step / 2)}), gusts ${pct(gusts.strain)} at step ${gusts.step} (${(gusts.step / 120).toFixed(2)} s); gust steps above 2/2.5/3%: ${above['0.02']}/${above['0.025']}/${above['0.03']} of 1080; sampled every 15th frame ${pct(sampled)}${finite ? '' : ' NON-FINITE'}`);
  }
}
// The flag field (examples/flag-field-scene.ts) at its test's three settings, read every step (its test reads every 0.5 s)
const field = [];
for (const [count, seconds, speed] of [[COUNTS.start, 10, 9], [COUNTS.start, 5, 20], [COUNTS.max, 2, 9]] as const) {
  const world = await World.create({ device: gpu, ...fieldOptions(count) });
  const f = buildFlagField(world, count, speed);
  const series: number[] = [];
  for (let s = 1; s <= seconds * 120; s++) {
    world.step();
    await world.read();
    series.push(worstStrain(f.cloth).strain);
  }
  world.destroy();
  const peak = Math.max(...series);
  const after = Math.max(...series.slice(120));
  const sampled = Math.max(...series.filter((_, k) => (k + 1) % 60 === 0));
  field.push({ count, seconds, speed, peak, peakStep: series.indexOf(peak) + 1, afterFirstSecond: after, sampledEvery05s: sampled });
  console.log(`flag field ${count} flags, ${speed} m/s, ${seconds} s: peak ${(100 * peak).toFixed(2)}% at step ${series.indexOf(peak) + 1}, after 1 s ${(100 * after).toFixed(2)}%, sampled every 0.5 s ${(100 * sampled).toFixed(2)}%`);
}
if (jsonPath) writeFileSync(jsonPath, JSON.stringify({ script: 'scripts/flag-strain.ts', started: new Date().toISOString(), adapter, rows, field }, null, 1));
