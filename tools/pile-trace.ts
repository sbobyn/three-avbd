// G7 Q2. Compare A and B at identical wall contacts and retain poses on request.
import { writeFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { gitProvenance } from '../scripts/git-provenance.ts';
import { sceneHash } from '../src/comparison/scenes.ts';
import { PILE_FRACTION, tracePile } from './pile-load.ts';
import { acquireOwnedGpu, checkOutputTarget } from './qualification.ts';
import { AVBD_CONFIGS } from './qualification-core.ts';
import { loadScene, type Witness } from './stability-core.ts';

async function main() {
  const args = process.argv.slice(2);
  const capped = args[0] === '--cap';
  if (capped) args.shift();
  const [out] = args;
  if (args.length > 1 || (out && !out.endsWith('.json'))) throw new Error('Usage: tools/pile-trace.ts [--cap] [output.json]');
  if (out) checkOutputTarget(out);
  const options = capped ? { rigidMarginFraction: PILE_FRACTION } : {};
  const scene = loadScene('sphere-pile-hcp-100', 1);
  const source = gitProvenance(fileURLToPath(new URL('..', import.meta.url)));
  const keep: unknown[] = [];
  (globalThis as { __dawn?: unknown }).__dawn = keep;
  const gpu = await acquireOwnedGpu(keep, process.platform === 'darwin' ? 'metal' : 'vulkan');
  console.log(source, gpu.adapter);
  const trials = [];
  let targets: Witness[] = [];
  try {
    for (const config of ['A', 'B'] as const) {
      const { margin } = AVBD_CONFIGS[config];
      const frames: number[][] = [];
      const result = await tracePile(gpu.device, margin, options, targets, out ? (_, state) => frames.push(Array.from(state)) : undefined);
      gpu.guard();
      const row = { config, margin, ...options, ...result };
      console.log(JSON.stringify(row));
      if (config === 'A') targets = [row.first120.witness, row.full.witness];
      if (out) trials.push({ ...row, frames });
    }
  } finally {
    const errors = await gpu.close();
    gpu.guard();
    if (errors.length) throw new Error(errors.join(', '));
  }
  if (out) writeFileSync(out, JSON.stringify({ source, adapter: gpu.adapter, hash: sceneHash(scene), scene, trials }) + '\n', { flag: 'wx' });
}
try { await main(); process.exit(0); }
catch (e) { console.error(e); process.exit(1); }
