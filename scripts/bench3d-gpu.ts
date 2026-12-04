// The 3D GPU benchmark suite (../src/avbd3d/bench-cases.ts) headless through Dawn: wall time
// per step (queue kept busy) and GPU time per phase (timestamp queries, median of 10 isolated
// steps, which run at lower clocks and so read high). bench3d.html runs the same suite in a
// browser on the target hardware. Close other GPU work (browser tabs) while it runs.
// Usage: pnpm bench3d:gpu [tier,tier,...|case name,...] [--json file --machine "name"] [--dispatches]
//   (--dispatches counts what one step after the timing window encodes: src/avbd3d/dispatch-count.ts)
//   (default tiers: small,paper; --json writes a report for results.html, docs/data/bench3d/;
//   the tier `deformable` is never a default: particle cases from src/avbd3d/bench-deformables.ts)
import { writeFileSync } from 'node:fs';
import { BENCH_CASES, type BenchReport, type BenchResult, measureCase } from '../src/avbd3d/bench-cases.ts';
import { DEFORMABLE_CASES } from '../src/avbd3d/bench-deformables.ts';
import { PHASES } from '../src/avbd3d/gpu/solver.ts';
import { device, skip } from '../tests-gpu/device.ts';

if (!device) {
  console.log(`skipped: ${skip}`);
  process.exit(0);
}
const args = process.argv.slice(2);
const option = (name: string) => {
  const i = args.indexOf(name);
  return i >= 0 ? args.splice(i, 2)[1] : undefined;
};
const jsonPath = option('--json');
const machine = option('--machine');
const flag = (name: string) => {
  const i = args.indexOf(name);
  return i >= 0 && args.splice(i, 1).length > 0;
};
const dispatches = flag('--dispatches');
const only = (args[0] ?? 'small,paper').split(',');
const info = device.adapterInfo;
const adapter = [info?.vendor, info?.architecture, info?.device, info?.description].filter(Boolean).join(' · ') || 'unknown adapter';
console.log(`adapter: ${adapter}`);

const results: BenchResult[] = [];
for (const c of [...BENCH_CASES, ...DEFORMABLE_CASES]) {
  if (!only.includes(c.tier) && !only.includes(c.name)) continue;
  const r = await measureCase(device, c, undefined, { dispatches });
  results.push(r);
  const gpu = r.gpu ? `GPU ${r.gpu.total.toFixed(2)} = ${PHASES.map((p) => `${p} ${r.gpu![p].toFixed(2)}`).join(', ')}` : 'GPU —';
  console.log(
    `${r.scene.padEnd(30)} ${String(r.iterations).padStart(2)} it ${String(r.bodies).padStart(7)} bodies ` +
      `${r.particles === undefined ? '' : `${String(r.particles).padStart(6)} particles ${String(r.elements).padStart(6)} elements `}${String(r.contacts).padStart(8)} contacts ` +
      `${r.particleContacts === undefined ? '' : `(${String(r.particleContacts).padStart(6)} particle) `}` +
      `${String(r.colors).padStart(2)} colours (clashes ${r.clashes}, overflow ${r.overflow}): wall ${r.wallMs.toFixed(2)} ms/step | ${gpu}` +
      `${r.dispatches ? ` | ${r.dispatches.total} dispatches (${r.dispatches.empty} empty, ${r.dispatches.passes} pass) ${Object.entries(r.dispatches.byStage).map(([k, v]) => `${k} ${v}`).join(' ')}` : ''}` +
      `${r.paper ? ` | paper ${r.paper}` : ''}${r.error ? ` | ERROR ${r.error}` : ''} [${(r.gpuBytes / 2 ** 20).toFixed(0)} MB of buffers, built in ${(r.buildMs / 1000).toFixed(1)} s]`,
  );
}
if (jsonPath) {
  const report: BenchReport = {
    machine: machine ?? adapter,
    adapter,
    source: `headless: Node ${process.version}, Dawn (webgpu package)`,
    date: new Date().toISOString().slice(0, 10),
    timestamps: device.features.has('timestamp-query'),
    results,
  };
  writeFileSync(jsonPath, `${JSON.stringify(report, null, 1)}\n`);
  console.log(`wrote ${jsonPath}`);
}
// A deformable case that errored (including its end-state guard) fails the run; rigid rows keep exiting 0
process.exit(results.some((r) => r.error && r.particles !== undefined) ? 1 : 0);
