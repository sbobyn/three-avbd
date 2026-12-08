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
//            Outcome (2026-12-06, load 83-167, on the stack's top b36b6bc, default text = main's): the bounce is ONE
//            step, the first in which A and B have contacts (step 2). Upward speed of A by phase under ccd 0.24-5.38
//            m/s (phases 3-7 over 1). In phase 7: without ccd A stops (0.17 m/s) and B lifts 2.4 mm; with ccd A
//            leaves at 5.38 and B at 3.08, both moved up in that one step (90 and 51 mm), and B is never below its
//            rest in that phase. H1 MISSED: B does not sink in phase 7, and in step 2 the B-floor Σλn (-1.08e4) equals
//            A-B's (-1.07e4). H2 held (B rises 51.4 mm in the step A passes 1 m/s). H3 NOT MEASURED: this readout's
//            "open" is the anchors' separation at the step's END, so it counts contacts that came apart in the step,
//            not speculative rows; `trace2` reads the stored C0 and the impact bit instead.
//   trace2   the same case, phases 7 and the one with B deepest in the floor under ccd, both arms; per step and per
//            pair (A-B, B-floor and A-floor), from the raw contact records as the step left them: points, those
//            open at the step's start (C0 normal over the margin: a speculative row), those carrying CCD_IMPACT_BIT,
//            Σ normal λ, largest normal penalty.
//            Predicted (2026-12-08, before its run): K1 (60%) under ccd, in the step A first meets B, an A-floor
//            manifold exists and every point of it is open (A's sweep reaches the floor), and no B-floor point
//            carries the impact bit. K2 (55%) in the phase where B sinks deepest, B-floor points carry the impact bit
//            in at least one step in which B sinks (B a mover toward the floor; its warm start then zeroed). K3
//            (50%) without ccd no point of any pair is open or carries the bit (the bit is ccd's; no speculative
//            rows without it).

import { execSync } from 'node:child_process';
import { World, type Body, type WorldOptions } from '../src/lib/index.ts';
import { device, skip } from '../tests-gpu/device.ts';
import { CONTACT_WORDS, K_LAM, K_PEN, K_RA, K_RB, MANIFOLD_WORDS } from '../src/avbd3d/gpu/layout.ts';
import { CCD_IMPACT_BIT } from '../src/avbd3d/gpu/wgsl-ccd.ts';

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

/** The contact records as the last step left them, with the stored C0 normal and the raw key (the solver's own readout strips the impact bit). */
async function rawContacts(world: World): Promise<{ a: number; b: number; key: number; c0x: number; lam: number; pen: number }[]> {
  const solver = world.solver as unknown as { readCounters(): Promise<{ manifolds: number; contacts: number }>; manifoldCapacity: number; contactCapacity: number; storage: { parity: number; manifoldBuffers: GPUBuffer[]; contactBuffers: GPUBuffer[] }; read(b: GPUBuffer, n: number): Promise<ArrayBuffer> };
  const c = await solver.readCounters();
  const pairs = Math.min(c.manifolds, solver.manifoldCapacity), points = Math.min(c.contacts, solver.contactCapacity), last = 1 - solver.storage.parity;
  const [mw, cw] = await Promise.all([solver.read(solver.storage.manifoldBuffers[last], pairs * MANIFOLD_WORDS * 4), solver.read(solver.storage.contactBuffers[last], points * CONTACT_WORDS * 4)]);
  const mu = new Uint32Array(mw), cu = new Uint32Array(cw), cf = new Float32Array(cw);
  const out = [];
  for (let m = 0; m < pairs; m++) {
    const o = m * MANIFOLD_WORDS;
    for (let k = mu[o + 2]; k < mu[o + 2] + (mu[o + 3] & 15); k++) {
      const w = k * CONTACT_WORDS;
      out.push({ a: mu[o], b: mu[o + 1], key: cu[w + K_RA + 3], c0x: cf[w + K_RB + 3], lam: cf[w + K_LAM], pen: cf[w + K_PEN] });
    }
  }
  return out;
}

if (parts.includes('trace2')) {
  console.log(`\n### trace2: ratio 10, 30 m/s, the raw contact records (${load()})`);
  const CCD = { ccd: { minSpeed: 1 } } as Partial<WorldOptions>;
  let deepest = 0, depth = -Infinity;
  for (let p = 0; p < PHASES; p++) { const d = Math.max(...(await drop(CCD, 30, 10, p, 60)).map((r) => r.floor)); console.log(`  ccd at 1 m/s, phase ${p}: B deepest in the floor ${f(d * 1000)} mm`); if (d > depth) { depth = d; deepest = p; } }
  for (const phase of [...new Set([7, deepest])]) for (const [name, world] of [['no ccd', {}], ['ccd at 1 m/s', CCD]] as [string, Partial<WorldOptions>][]) {
    const w = await World.create({ device: gpu, maxBodies: 16, sleep: false, dt: DT, iterations: 10, gravity: [0, -G, 0], ...world } as WorldOptions);
    const F = w.addBox({ size: [40, 1, 40], position: [0, -0.5, 0], fixed: true, friction: 0.5 })!;
    const B = w.addBox({ size: SIZE, position: [0, T / 2 - MARGIN, 0], friction: 0.5 })!;
    for (let k = 0; k < 60; k++) w.step();
    await w.read();
    const rest = B.position[1];
    const A = w.addBox({ size: SIZE, position: [0, B.position[1] + T + ((phase + 0.5) / PHASES) * 30 * DT, 0], friction: 0.5, density: 10, velocity: [0, -30, 0] })!;
    const ix = (b: Body) => (b as unknown as { index: number }).index;
    console.log(`  ${name}, phase ${phase}: step | A v | B v | B in the floor mm | per pair points / open at the start / impact bit, Σλn, largest penalty: A-B | B-floor | A-floor`);
    for (let k = 1; k <= 12; k++) {
      w.step();
      await w.read();
      const cs = await rawContacts(w);
      const pr = (x: Body, y: Body) => {
        const l = cs.filter((c) => (c.a === ix(x) && c.b === ix(y)) || (c.a === ix(y) && c.b === ix(x)));
        if (!l.length) return '-';
        return `${l.length} / ${l.filter((c) => c.c0x > MARGIN + 1e-4).length} / ${l.filter((c) => (c.key & CCD_IMPACT_BIT) !== 0).length}, ${l.reduce((t, c) => t + c.lam, 0).toExponential(2)}, ${Math.max(...l.map((c) => c.pen)).toExponential(2)}`;
      };
      console.log(`    ${k} | ${f(A.velocity[1], 2)} | ${f(B.velocity[1], 2)} | ${f((rest - B.position[1]) * 1000)} | ${pr(A, B)} | ${pr(B, F)} | ${pr(A, F)}`);
    }
    w.destroy();
  }
}

process.exit(0);
