// Run the frozen G7 suite with Node and Dawn. See docs/STABILITY.md for criteria and exit codes.
import { readFileSync, writeFileSync } from 'node:fs';
import { cpus, release } from 'node:os';
import { fileURLToPath } from 'node:url';
import { gitProvenance } from '../scripts/git-provenance.ts';
import { sanitizeMessage } from '../src/comparison/interlocking-trial.ts';
import { QualificationRefusal, toJsonSafe, type GpuSession } from './qualification-core.ts';
import { acquireOwnedGpu, checkOutputTarget } from './qualification.ts';
import { APEX, FLIGHT_STEPS, LIMITS, PERIOD, SECONDS, STEPS } from './stability-core.ts';
import { acceptable, RATE_STORAGE, runStability, WALL_STORAGE, WORLD, type Row } from './stability-run.ts';

const USAGE = 'node --experimental-transform-types --no-warnings tools/stability.ts [--json <new file>.json]';

export function parseArgs(args: string[]) {
  if (args.length === 0) return;
  if (args.length !== 2 || args[0] !== '--json' || !/\.json$/i.test(args[1])) throw new Error(USAGE);
  checkOutputTarget(args[1]);
  return args[1];
}

async function main(args: string[]) {
  if (args.length === 1 && args[0] === '--help') { console.log(USAGE); return 0; }
  let output: string | undefined;
  try { output = parseArgs(args); } catch (e) { console.error(sanitizeMessage(e)); return 2; }
  const source = gitProvenance(fileURLToPath(new URL('..', import.meta.url)));
  const backend = process.platform === 'darwin' ? 'metal' : 'vulkan';
  const dawn = JSON.parse(readFileSync(new URL('../node_modules/webgpu/package.json', import.meta.url), 'utf8')).version;
  const host = { node: process.version, dawn, backend, platform: process.platform, os: release(), cpu: cpus()[0]?.model };
  const rows: Row[] = [], errors: string[] = [];
  const started = new Date().toISOString();
  const keep: unknown[] = [];
  (globalThis as { __stabilityDawn?: unknown }).__stabilityDawn = keep;
  let gpu: GpuSession | undefined;
  let refused = false;
  try {
    gpu = await acquireOwnedGpu(keep, backend);
    console.error('Dawn', backend, gpu.adapter);
    await runStability(gpu, rows);
  } catch (e) {
    refused = e instanceof QualificationRefusal && e.code === 'gpu';
    errors.push(sanitizeMessage(e));
  } finally {
    if (gpu) errors.push(...await gpu.close(), ...gpu.gpuErrors().map(e => sanitizeMessage(e)));
  }
  const failures = rows.filter(r => !acceptable(r)).map(r => r.id);
  const incomplete = errors.length || rows.some(r => r.verdict === 'error');
  const result = refused ? 'refused' : incomplete ? 'incomplete' : failures.length ? 'fail' : 'pass';
  const report = { schema: 'three-avbd/stability/1', started, source, host, adapter: gpu?.adapter, limits: gpu?.requiredLimits,
    protocol: { iterations: 10, loadHz: 60, loadSteps: STEPS, wallSteps: FLIGHT_STEPS, secondsPerRate: SECONDS,
      referencePeriod: PERIOD, referenceApex: APEX, world: WORLD, wallStorage: WALL_STORAGE, rateStorage: RATE_STORAGE, thresholds: LIMITS },
    result, errors, failures, rows };
  const json = JSON.stringify(toJsonSafe(report)) + '\n';
  if (output) writeFileSync(output, json, { flag: 'wx' });
  else await new Promise<void>((resolve, reject) => process.stdout.write(json, e => e ? reject(e) : resolve()));
  for (const row of rows) if (row.error) console.error(row.id, row.error);
  for (const error of errors) console.error(error);
  console.error(result, rows.length, 'rows including', rows.filter(r => r.controlCrossed !== undefined).length, 'negative controls');
  if (failures.length) console.error('Outside criteria:', failures.join(', '));
  return refused ? 3 : incomplete ? 1 : failures.length ? 4 : 0;
}

if (process.argv[1] === fileURLToPath(import.meta.url)) {
  try { process.exit(await main(process.argv.slice(2))); }
  catch (e) { console.error(sanitizeMessage(e)); process.exit(1); }
}
