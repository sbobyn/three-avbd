// STE-3767, the throws of stickByForce: is the compounds page as shipped throwing bodies, why the option throws, and
// what follows. Headless Dawn and the CPU reference on the M4 Max only: nothing here says anything about an M1 or a
// GTX 1080. Follows docs/FINDINGS.md 2026-12-06 "`stickByForce` as a default" (#386), which found the option alone
// throwing bodies as they land and measured an opt-in `stickSlipLimit`.
//
//   node --experimental-transform-types --no-warnings scripts/stick-throws.ts [compounds]
//
// Parts, criteria and predictions, each written before its run (the commit that adds it precedes the run).
//
//   compounds  the public compounds page since #379 runs PAGE_OPTIONS (examples/compounds-scene.ts): stepStartArms and
//              stickByForce, both on. #386's 976 J sample against 76 J was stickByForce ALONE (its builder used
//              worldOptions and no stepStartArms; a fact of that script, not a measurement here). Here: the page's
//              World (worldOptions, the pour filled before the first step, as the page does) under four settings:
//              both off; stickByForce alone (#386's); the page (both on); the page with stickSlipLimit 0.003. Five
//              pours each: the page seeds its pour by its count, so the counts 1,990, 1,995, 2,000 (the page's
//              start), 2,005 and 2,010 are five different pours of about the same size. 2,400 steps (40 s, as
//              tests-gpu/compounds-page-options.gpu.test.ts), body records read every 5 steps.
//              Criteria, fixed here. Settled is from step 600 (that test's). THROWN: a compound whose linear speed
//              is over 3 m/s at any sample from step 600 (a 0.46 m free fall; #386 read the default's fastest body
//              over 300-900 at 1.44 m/s and the option's at 5.08). LOST: not finite, over 1 km from the origin, or
//              under y −50. Per run also: the largest kinetic-energy sample and the fastest body from step 600, the
//              largest angular speed from step 600 (the page test's bound is 15 rad/s), compounds over 1.5 m/s from
//              600, and compounds moving over 1 mm over the last 600 steps.
//              Predicted: both off: no compound thrown in any pour, largest sample under 200 J. stickByForce alone:
//              a compound thrown in at least 2 of 5 pours and a largest sample over 300 J in at least 2. The page
//              (both on): none thrown in at least 4 of 5 pours and the largest sample within 3× of both off's in at
//              least 4 (the 976 J event is one of #360's spin-ups, which stepStartArms removes; about 65%). The
//              page with the 3 mm limit: none thrown in any pour; moving count within 30% of the page's in at least
//              4 of 5. Nothing lost under any setting.

import { buildCompounds, PAGE_OPTIONS, pileLayout, worldOptions } from '../examples/compounds-scene.ts';
import { B_ANGVEL, B_MOMENT, B_ROT, B_SIZE, B_VEL, BODY_FLOATS } from '../src/avbd3d/gpu/layout.ts';
import { World } from '../src/lib/index.ts';
import { device, skip } from '../tests-gpu/device.ts';
import { execSync } from 'node:child_process';

const parts = process.argv.slice(2);
const want = (p: string) => parts.length === 0 || parts.includes(p);
const load = () => { try { return execSync('uptime').toString().trim().replace(/.*load averages?:?\s*/, 'load '); } catch { return 'load unavailable'; } };
const f = (x: number, d = 3) => (Number.isFinite(x) ? x.toFixed(d) : String(x));
const e = (x: number) => x.toExponential(2);

if (skip || !device) { console.log(`skipped: ${skip}`); process.exit(0); }
const gpu = device;

/** A body record's kinetic energy (½ m v² + ½ ω·Iω in the principal frame), linear speed and angular speed. */
function record(b: Float32Array, i: number) {
  const o = i * BODY_FLOATS, m = b[o + B_SIZE + 3];
  const v = Math.hypot(b[o + B_VEL], b[o + B_VEL + 1], b[o + B_VEL + 2]);
  const q = b.subarray(o + B_ROT, o + B_ROT + 4), w = b.subarray(o + B_ANGVEL, o + B_ANGVEL + 3);
  // ω in the body frame: rotate by the conjugate
  const x = -q[0], y = -q[1], z = -q[2], s = q[3];
  const tx = 2 * (y * w[2] - z * w[1]), ty = 2 * (z * w[0] - x * w[2]), tz = 2 * (x * w[1] - y * w[0]);
  const l = [w[0] + s * tx + (y * tz - z * ty), w[1] + s * ty + (z * tx - x * tz), w[2] + s * tz + (x * ty - y * tx)];
  const ke = 0.5 * m * v * v + 0.5 * (b[o + B_MOMENT] * l[0] * l[0] + b[o + B_MOMENT + 1] * l[1] * l[1] + b[o + B_MOMENT + 2] * l[2] * l[2]);
  const finite = [b[o], b[o + 1], b[o + 2]].every(Number.isFinite);
  const gone = !finite || Math.hypot(b[o], b[o + 1], b[o + 2]) > 1000 || b[o + 1] < -50;
  return { m, v, spin: Math.hypot(w[0], w[1], w[2]), ke, gone };
}

// ---- compounds (stated in the header before its run) ---------------------------------------------------------------------

if (want('compounds')) {
  const STEPS = 2400, SETTLED = 600, EVERY = 5;
  type Setting = { name: string; opts: Record<string, unknown> };
  const settings: Setting[] = [
    { name: 'both off', opts: {} },
    { name: 'stickByForce alone', opts: { stickByForce: true } },
    { name: 'the page (stepStartArms, stickByForce)', opts: { ...PAGE_OPTIONS } },
    { name: 'the page with stickSlipLimit 3 mm', opts: { ...PAGE_OPTIONS, stickSlipLimit: 0.003 } },
  ];
  console.log(`compounds, M4 Max, headless Dawn; ${STEPS} steps, records every ${EVERY}; thrown: over 3 m/s at a sample from step ${SETTLED}`);
  for (const setting of settings) {
    const rows: string[] = [];
    const sum = { thrown: [] as number[], most: [] as number[], fastest: [] as number[], moving: [] as number[], lost: [] as number[], spin: [] as number[] };
    for (const count of [1990, 1995, 2000, 2005, 2010]) {
      const world = await World.create({ device: gpu, ...worldOptions(pileLayout(count)), ...setting.opts });
      const scene = buildCompounds(world, count);
      while (scene.remaining > 0) scene.fill(1000);
      let n = world.bodies.length;
      const thrown = new Set<number>(), quick = new Set<number>(), lost = new Set<number>();
      let most = 0, mostStep = 0, fastest = 0, fastStep = 0, fastBody = -1, spin = 0, from: Float32Array | null = null, end: Float32Array | null = null;
      for (let step = 1; step <= STEPS; step++) {
        world.step();
        if (step % EVERY !== 0) continue;
        const b = await world.solver.readBodies();
        n = Math.floor(b.length / BODY_FLOATS);
        let ke = 0;
        for (let i = 0; i < n; i++) {
          const r = record(b, i);
          if (!(r.m > 0)) continue;
          if (r.gone) { lost.add(i); continue; }
          if (Number.isFinite(r.ke)) ke += r.ke;
          if (step < SETTLED) continue;
          if (r.v > 3) thrown.add(i);
          if (r.v > 1.5) quick.add(i);
          if (r.v > fastest) { fastest = r.v; fastStep = step; fastBody = i; }
          spin = Math.max(spin, r.spin);
        }
        if (step >= SETTLED && ke > most) { most = ke; mostStep = step; }
        if (step === STEPS - 600) from = b.slice();
        if (step === STEPS) end = b;
      }
      let moving = 0;
      for (let i = 0; i < n; i++) {
        const o = i * BODY_FLOATS;
        if (!(end![o + B_SIZE + 3] > 0)) continue;
        if (!(Math.hypot(end![o] - from![o], end![o + 1] - from![o + 1], end![o + 2] - from![o + 2]) <= 1e-3)) moving++;
      }
      const err = world.error;
      world.destroy();
      rows.push(`  pour ${count}: thrown ${thrown.size}${thrown.size ? ` (${[...thrown].slice(0, 6).join(', ')})` : ''}; over 1.5 m/s ${quick.size}; fastest ${f(fastest)} m/s (step ${fastStep}, body ${fastBody}); largest KE sample ${e(most)} J (step ${mostStep}); largest spin ${f(spin, 2)} rad/s; lost ${lost.size}; moving over 1 mm over ${STEPS - 600}-${STEPS}: ${moving}${err ? `; ERROR ${err}` : ''}`);
      sum.thrown.push(thrown.size); sum.most.push(most); sum.fastest.push(fastest); sum.moving.push(moving); sum.lost.push(lost.size); sum.spin.push(spin);
    }
    console.log(`\n### compounds, ${setting.name} (${load()})`);
    console.log(rows.join('\n'));
    console.log(`  summary: pours with a thrown compound ${sum.thrown.filter((x) => x > 0).length} of 5 (${sum.thrown.join(', ')}); largest KE sample ${sum.most.map(e).join(', ')} J; fastest ${sum.fastest.map((x) => f(x, 2)).join(', ')} m/s; largest spin ${sum.spin.map((x) => f(x, 1)).join(', ')} rad/s; lost ${sum.lost.join(', ')}; moving ${sum.moving.join(', ')}`);
  }
}

process.exit(0);
