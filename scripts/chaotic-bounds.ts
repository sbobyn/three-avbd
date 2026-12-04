// Pass rates of two chaotic GPU test bounds over perturbed runs (STE-3702; docs/FINDINGS.md 2026-12-04 "Light-body
// launch"). Any change to a solve module's compiled arithmetic sends these scenes down another path, so one run says
// little about a change: this runs the scene `--runs` times (default 10), run k with gravity scaled by
// 1 + (-1)^k k·1e-6 (the perturbation of FINDINGS 2026-12-04 "Friction anisotropy"), or with `--jitter m` every pile
// body (or each ragdoll as a whole) moved by up to m on each axis before the first step instead, seeded by k; `--base`
// adds the unperturbed run first. `--world '{...}'` is merged into World.create's options.
//
//   showcase  the 1,000-body scale showcase with the ball (tests-gpu/showcase-scale.gpu.test.ts): the farthest pile
//             body from the middle in x and z after 300 steps, bound < the arena's half width (6.5 m), and the bodies
//             the ball stirred (bound ≥ 20); also how many pile bodies end past the half width (no bound)
//   stairs    200 hinge ragdolls on stairs, 30 s (tests-gpu/hinges-scene.gpu.test.ts): the largest share of bodies
//             faster than 0.1 (m/s or rad/s) over the last second (bound ≤ 2%), the fastest (< 10), the worst past a
//             hinge limit (< 30°) and the worst anchor separation (< 0.1 m); also how many hinges were ever more than
//             30° past a limit and how many joints ever more than 0.1 m apart (no bound)
//
//   node --experimental-transform-types scripts/chaotic-bounds.ts showcase|stairs [--runs n] [--jitter m] [--base] [--world '{...}']
//
// M4 Max numbers in FINDINGS; nothing here is a claim for other hardware.

import { device, skip } from '../tests-gpu/device.ts';
import { buildScale, scaleLayout, worldOptions } from '../examples/showcase-scale-scene.ts';
import { buildRagdollStairs, WORLD } from '../examples/hinges-scene.ts';
import { type Body, type Vec3, World } from '../src/lib/index.ts';
import { random } from '../tests/helpers/meshes.ts';

const which = process.argv[2] ?? '';
const arg = (k: string, d: string) => { const i = process.argv.indexOf(k); return i > 0 ? process.argv[i + 1] : d; };
const runs = +arg('--runs', '10'), jitter = +arg('--jitter', '0'), extra = JSON.parse(arg('--world', '{}'));
/** Run k's World options: gravity scaled unless jittering. */
const options = (k: number) => (jitter || k === 0 ? extra : { gravity: [0, -9.81 * (1 + (-1) ** k * k * 1e-6), 0], ...extra });
if (!device) throw new Error(`GPU unavailable: ${skip}`);

/** With `--jitter`, moves each group of bodies by one offset of up to that an axis (run 0: none). */
function perturb(groups: Body[][], run: number): void {
  if (run === 0 || !jitter) return;
  const rand = random(run);
  for (const g of groups) {
    const d = [0, 1, 2].map(() => (2 * rand() - 1) * jitter);
    for (const b of g) b.set({ position: b.position.map((x, k) => x + d[k]) as Vec3 });
  }
}

async function showcase(run: number): Promise<{ pass: boolean; line: string }> {
  const layout = scaleLayout(1_000);
  const world = await World.create({ device: device!, ...worldOptions(layout), ...options(run) });
  const scene = buildScale(world, 1_000);
  scene.fill();
  perturb(scene.pile.map((b) => [b]), run);
  const aim: Vec3 = [0, layout.latticeHeight * 0.25, 0];
  let stirred = 0;
  for (let step = 1; step <= 300; step++) {
    if (step === 181) scene.fire([0, layout.wallHeight + 6, layout.half * 0.7], aim);
    world.step();
    if (step % 10 === 0) await device!.queue.onSubmittedWorkDone();
    if (step === 255) {
      await world.read();
      for (const b of scene.pile) if (Math.hypot(...b.position.map((x, k) => x - aim[k])) < 6 && Math.hypot(...b.velocity) > 1) stirred++;
    }
  }
  await world.read();
  let reach = 0, out = 0;
  for (const b of scene.pile) {
    const r = Math.max(Math.abs(b.position[0]), Math.abs(b.position[2]));
    reach = Math.max(reach, r);
    if (!(r < layout.half)) out++;
  }
  world.destroy();
  return { pass: reach < layout.half && stirred >= 20, line: `farthest ${reach.toFixed(2)} m (< ${layout.half}), stirred ${stirred} (≥ 20), ${out} past ${layout.half} m` };
}

async function stairs(run: number): Promise<{ pass: boolean; line: string }> {
  const world = await World.create({ device: device!, maxBodies: WORLD.maxBodies, ...options(run) });
  const scene = buildRagdollStairs(world);
  perturb(scene.ragdolls.map((d) => d.bodies), run);
  const bodies = scene.ragdolls.flatMap((d) => d.bodies);
  const joints = scene.ragdolls.flatMap((d) => d.joints);
  const steps = 30 * 60;
  let moving = 0, fastest = 0, pastLimit = 0, separation = 0;
  const overrun = new Set<number>(), apart = new Set<number>();
  const at = (b: Body, p: Vec3): Vec3 => {
    const [x, y, z, w] = b.rotation;
    const t = [2 * (y * p[2] - z * p[1]), 2 * (z * p[0] - x * p[2]), 2 * (x * p[1] - y * p[0])];
    return [p[0] + w * t[0] + (y * t[2] - z * t[1]) + b.position[0], p[1] + w * t[1] + (z * t[0] - x * t[2]) + b.position[1], p[2] + w * t[2] + (x * t[1] - y * t[0]) + b.position[2]];
  };
  for (let s = 1; s <= steps; s++) {
    world.step();
    if (s % 10 === 0 || (s > steps - 60 && s % 6 === 0)) {
      await world.read();
      joints.forEach((j, i) => {
        const gap = Math.hypot(...at(j.a, j.anchorA).map((x, k) => x - at(j.b, j.anchorB)[k]));
        separation = Math.max(separation, gap);
        if (gap >= 0.1) apart.add(i);
        if (j.type === 'hinge' && j.limits) {
          const past = Math.max(j.limits[0] - j.angle, j.angle - j.limits[1]);
          pastLimit = Math.max(pastLimit, past);
          if (past >= Math.PI / 6) overrun.add(i);
        }
      });
      if (s > steps - 60) {
        const v = bodies.map((b) => Math.max(Math.hypot(...b.velocity), Math.hypot(...b.angularVelocity)));
        fastest = Math.max(fastest, ...v);
        moving = Math.max(moving, v.filter((x) => x > 0.1).length / bodies.length);
      }
    }
  }
  world.destroy();
  const pass = moving <= 0.02 && fastest < 10 && pastLimit < Math.PI / 6 && separation < 0.1 && joints.every((j) => j.holding);
  return { pass, line: `moving ${(100 * moving).toFixed(2)}% (≤ 2%), fastest ${fastest.toFixed(2)} (< 10), worst past a limit ${((pastLimit * 180) / Math.PI).toFixed(2)}° (< 30), separation ${(1000 * separation).toFixed(1)} mm (< 100); ${overrun.size} of ${joints.length} joints past 30°, ${apart.size} apart 0.1 m` };
}

const cases: Record<string, (run: number) => Promise<{ pass: boolean; line: string }>> = { showcase, stairs };
if (!cases[which]) throw new Error(`chaotic-bounds: one of ${Object.keys(cases).join(', ')}`);
let passed = 0;
const first = process.argv.includes('--base') ? 0 : 1;
for (let run = first; run <= runs; run++) {
  const r = await cases[which](run);
  if (run > 0 && r.pass) passed++;
  console.log(`${which} run ${run}${run === 0 ? ' (unperturbed)' : ''}: ${r.pass ? 'pass' : 'FAIL'}; ${r.line}`);
}
console.log(`${which}${arg('--world', '')}: ${passed} of ${runs} perturbed runs (${jitter ? `jitter ${jitter} m` : 'gravity ×(1 ± k·1e-6)'}) pass`);
