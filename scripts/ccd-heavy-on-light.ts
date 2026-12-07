// STE-3760, the heavy brick on a light one under `ccd` (the lead's follow-up to #402, 2026-12-06). With `ccd` alone a
// heavy brick (density ratio 10) dropped at 20-30 m/s on a light dynamic brick resting on the floor leaves upward at
// 3.56-5.38 m/s, against 0.81-1.70 without `ccd` (scripts/dynamic-landings.ts `energy`; no energy is added, it is a
// bounce). Which row returns it, how common the configuration is in the shipped scenes, and the narrowest change that
// removes it, as a script-only variant (the device's createShaderModule wrapped here; nothing in src changes).
// Headless Dawn on the M4 Max only; nothing here says anything about an M1 or a GTX 1080. No default is changed.
//
//   node --experimental-transform-types --no-warnings scripts/ccd-heavy-on-light.ts <part>...
//
// The case (as `energy`'s floor case): World defaults (dt 1/60, 10 iterations, margin 10 mm), sleep off; a fixed floor,
// B a 1 × 0.5 × 1 m brick of density 1 at rest on it, A the same brick of density `ratio` dropped level on it at v,
// 8 phases of the step. A has the higher index.
//
// Parts and predictions, each committed before its run.
//   trace    ratio 10, 30 m/s, the phase with the largest upward speed of A under `ccd: { minSpeed: 1 }`; arms: no
//            ccd, ccd at 1 m/s. Every step from A's release for 40 steps: A's and B's height and vertical velocity,
//            the A-B overlap and B's depth in the floor (both past rest), and for each of the two pairs (A-B, B-floor)
//            its points, how many are open (anchors over 1 mm apart along the normal), the sum of the normal λ and
//            the largest normal penalty as left by the step.
//            Predicted (2026-12-06): H1 (55%) under ccd the B-floor pair's normal λ, summed, is under a tenth of the
//            A-B pair's in at least 3 of the steps in which B sinks (its push is not carried: the impact bit, set while
//            B is a mover), where without ccd it is over half; H2 (50%) A's upward speed first passes 1 m/s in a
//            step in which B's depth in the floor falls by over 50 mm (the floor throws B, and B throws A); H3 (60%)
//            in that step the B-floor points are closed, not open (it is not the speculative row).

import { execSync } from 'node:child_process';
import { World, type Body, type WorldOptions } from '../src/lib/index.ts';
import { device, skip } from '../tests-gpu/device.ts';

const parts = process.argv.slice(2);
const load = () => { try { return execSync('uptime').toString().trim().replace(/.*load averages?:?\s*/, 'load '); } catch { return 'load unavailable'; } };
const f = (x: number, d = 1) => (Number.isFinite(x) ? x.toFixed(d) : String(x));
if (skip || !device) { console.log(`skipped: ${skip}`); process.exit(0); }
const gpu = device;
console.log(`adapter: ${gpu.adapterInfo.vendor} · ${gpu.adapterInfo.architecture} · ${gpu.adapterInfo.description} (headless Dawn; ${load()})`);

const G = 9.81, T = 0.5, SIZE: [number, number, number] = [1, T, 1], MARGIN = 0.01, DT = 1 / 60, PHASES = 8;
type Row = { k: number; yA: number; vA: number; yB: number; vB: number; overlap: number; floor: number; ab: Pair; bf: Pair };
type Pair = { points: number; open: number; lam: number; pen: number };

/** One drop, every step read. `steps` after A's release. */
async function drop(world: Partial<WorldOptions>, v: number, ratio: number, phase: number, steps: number): Promise<Row[]> {
  const w = await World.create({ device: gpu, maxBodies: 16, sleep: false, dt: DT, iterations: 10, gravity: [0, -G, 0], ...world } as WorldOptions);
  const F = w.addBox({ size: [40, 1, 40], position: [0, -0.5, 0], fixed: true, friction: 0.5 })!;
  const B = w.addBox({ size: SIZE, position: [0, T / 2 - MARGIN, 0], friction: 0.5 })!;
  for (let k = 0; k < 60; k++) w.step();
  await w.read();
  const rest = B.position[1];
  const A = w.addBox({ size: SIZE, position: [0, B.position[1] + T + ((phase + 0.5) / PHASES) * v * DT, 0], friction: 0.5, density: ratio, velocity: [0, -v, 0] })!;
  const index = (b: Body) => (b as unknown as { index: number }).index;
  const rows: Row[] = [];
  for (let k = 1; k <= steps; k++) {
    w.step();
    await w.read();
    const cs = await w.solver.readContactList();
    const pair = (x: Body, y: Body): Pair => {
      const out = { points: 0, open: 0, lam: 0, pen: 0 };
      for (const c of cs) {
        if (!((c.a === index(x) && c.b === index(y)) || (c.a === index(y) && c.b === index(x)))) continue;
        const pa = (c.a === index(x) ? x : y).position, pb = (c.a === index(x) ? y : x).position;
        // Level bricks: the anchors' separation along the normal from the centres and the lever arms (no rotation)
        const d = c.normal[0] * (pa[0] + c.rA[0] - pb[0] - c.rB[0]) + c.normal[1] * (pa[1] + c.rA[1] - pb[1] - c.rB[1]) + c.normal[2] * (pa[2] + c.rA[2] - pb[2] - c.rB[2]);
        out.points++; if (Math.abs(d) > 1e-3 && d * Math.sign(c.normal[1] * (pa[1] - pb[1])) > 0) out.open++;
        out.lam += c.lam[0]; out.pen = Math.max(out.pen, c.pen[0]);
      }
      return out;
    };
    rows.push({ k, yA: A.position[1], vA: A.velocity[1], yB: B.position[1], vB: B.velocity[1], overlap: T - (A.position[1] - B.position[1]) - MARGIN, floor: rest - B.position[1], ab: pair(A, B), bf: pair(B, F) });
  }
  w.destroy();
  return rows;
}

if (parts.includes('trace')) {
  console.log(`\n### trace: ratio 10, 30 m/s (${load()})`);
  const CCD = { ccd: { minSpeed: 1 } } as Partial<WorldOptions>;
  let worst = 0, up = -Infinity;
  for (let p = 0; p < PHASES; p++) { const u = Math.max(...(await drop(CCD, 30, 10, p, 60)).map((r) => r.vA)); console.log(`  ccd at 1 m/s, phase ${p}: A's largest upward speed ${f(u, 2)} m/s`); if (u > up) { up = u; worst = p; } }
  for (const [name, world] of [['no ccd', {}], ['ccd at 1 m/s', CCD]] as [string, Partial<WorldOptions>][]) {
    console.log(`  ${name}, phase ${worst}: step | A y, v | B y, v | A-B overlap past rest mm | B in the floor mm | A-B points/open, Σλn, pen | B-floor points/open, Σλn, pen`);
    for (const r of await drop(world, 30, 10, worst, 40)) {
      const pr = (x: Pair) => `${x.points}/${x.open}, ${x.lam.toExponential(2)}, ${x.pen.toExponential(2)}`;
      console.log(`    ${r.k} | ${f(r.yA, 3)}, ${f(r.vA, 2)} | ${f(r.yB, 3)}, ${f(r.vB, 2)} | ${f(r.overlap * 1000)} | ${f(r.floor * 1000)} | ${pr(r.ab)} | ${pr(r.bf)}`);
    }
  }
}

process.exit(0);
