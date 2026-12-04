// Pass rates of two chaotic GPU test bounds over perturbed runs (STE-3702; docs/FINDINGS.md 2026-12-04 "Light-body
// launch"). Any change to a solve module's compiled arithmetic sends these scenes down another path, so one run says
// little about a change: this runs the scene `--runs` times (default 10), run k with gravity scaled by
// 1 + (-1)^k k·1e-6 (the perturbation of FINDINGS 2026-12-04 "Friction anisotropy"), or with `--jitter m` every pile
// body (or each ragdoll as a whole) moved by up to m on each axis before the first step instead, seeded by k; `--base`
// adds the unperturbed run first, `--from k` starts at run k (default 1: k = 11 gives ten fresh runs). `--world '{...}'` is
// merged into World.create's options. After the runs it prints the counts the count-based tests bound
// (tests-gpu/chaotic-counts.gpu.test.ts; the scenes are tests-gpu/chaotic-counts.ts).
//
//   showcase  the 1,000-body scale showcase with the ball (tests-gpu/showcase-scale.gpu.test.ts): the farthest pile
//             body from the middle in x and z after 300 steps, bound < the arena's half width (6.5 m), and the bodies
//             the ball stirred (bound ≥ 20); also how many pile bodies end past the half width (no bound)
//   stairs    200 hinge ragdolls on stairs, 30 s (tests-gpu/hinges-scene.gpu.test.ts): the largest share of bodies
//             faster than 0.1 (m/s or rad/s) over the last second (bound ≤ 2%), the fastest (< 10), the worst past a
//             hinge limit (< 30°) and the worst anchor separation (< 0.1 m); also how many hinges were ever more than
//             30° past a limit and how many joints ever more than 0.1 m apart (no bound)
//
//   node --experimental-transform-types scripts/chaotic-bounds.ts showcase|stairs [--runs n] [--from k] [--jitter m] [--base] [--world '{...}']
//
// M4 Max numbers in FINDINGS; nothing here is a claim for other hardware.

import { device, skip } from '../tests-gpu/device.ts';
import { median, showcaseRun, stairsRun, type ShowcaseRun, type StairsRun } from '../tests-gpu/chaotic-counts.ts';

const which = process.argv[2] ?? '';
const arg = (k: string, d: string) => { const i = process.argv.indexOf(k); return i > 0 ? process.argv[i + 1] : d; };
const runs = +arg('--runs', '10'), from = +arg('--from', '1'), jitter = +arg('--jitter', '0'), extra = JSON.parse(arg('--world', '{}'));
if (!device) throw new Error(`GPU unavailable: ${skip}`);
if (which !== 'showcase' && which !== 'stairs') throw new Error('chaotic-bounds: one of showcase, stairs');

const deg = (r: number) => ((r * 180) / Math.PI).toFixed(2);
const showcaseLine = (r: ShowcaseRun) => ({ pass: r.farthest < r.half && r.stirred >= 20, line: `farthest ${r.farthest.toFixed(2)} m (< ${r.half}), stirred ${r.stirred} (≥ 20), ${r.out} past ${r.half} m` });
const stairsLine = (r: StairsRun) => ({
  pass: r.moving <= 0.02 && r.fastest < 10 && r.pastLimit < Math.PI / 6 && r.separation < 0.1 && r.holding,
  line: `moving ${(100 * r.moving).toFixed(2)}% (≤ 2%), fastest ${r.fastest.toFixed(2)} (< 10), worst past a limit ${deg(r.pastLimit)}° (< 30), separation ${(1000 * r.separation).toFixed(1)} mm (< 100); ${r.overrun} of 2000 joints past 30°, ${r.apart} apart 0.1 m`,
});

let passed = 0;
const shows: ShowcaseRun[] = [], stairs: StairsRun[] = [];
const ks = [...(process.argv.includes('--base') ? [0] : []), ...Array.from({ length: runs }, (_, i) => from + i)];
for (const k of ks) {
  const t0 = performance.now();
  const r = which === 'showcase' ? showcaseLine(await showcaseRun(device, k, extra, jitter).then((x) => (k > 0 && shows.push(x), x))) : stairsLine(await stairsRun(device, k, extra, jitter).then((x) => (k > 0 && stairs.push(x), x)));
  if (k > 0 && r.pass) passed++;
  console.log(`${which} run ${k}${k === 0 ? ' (unperturbed)' : ''}: ${r.pass ? 'pass' : 'FAIL'}; ${r.line}; ${((performance.now() - t0) / 1000).toFixed(1)} s`);
}
console.log(`${which}${arg('--world', '')}: ${passed} of ${runs} perturbed runs (${jitter ? `jitter ${jitter} m` : `gravity ×(1 ± k·1e-6), k = ${from}-${from + runs - 1}`}) pass`);
if (which === 'showcase') {
  const outs = shows.map((r) => r.out);
  console.log(`counts: past the half width mean ${(outs.reduce((a, b) => a + b, 0) / runs).toFixed(2)}, most ${Math.max(...outs)}; fewest stirred ${Math.min(...shows.map((r) => r.stirred))}; all finite ${shows.every((r) => r.finite)}`);
} else {
  console.log(`counts: hinges past 30° ${stairs.reduce((a, r) => a + r.overrun, 0)}, joints 0.1 m apart ${stairs.reduce((a, r) => a + r.apart, 0)}; median moving ${(100 * median(stairs.map((r) => r.moving))).toFixed(2)}%, median fastest ${median(stairs.map((r) => r.fastest)).toFixed(2)}; all holding ${stairs.every((r) => r.holding)}, all finite ${stairs.every((r) => r.finite)}`);
}
