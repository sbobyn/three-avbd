#!/usr/bin/env node
import { open, writeFile, readFile } from 'node:fs/promises';
import { cookHairGuides, cookCharacterGLB, cookPhysicsGLB, sidecarToJSON } from 'three-avbd/cook';

const usage = 'three-avbd-cook guides.json --hair 16 --out groom.hair.json\nthree-avbd-cook rig.glb --character recipe.json --out rig.physics.json\nthree-avbd-cook model.glb --out model.collider.json [--mesh Name] [--level box|sphere|capsule|hull] [--density kg/m³] [--friction number]';

async function run([input, ...args]) {
  if (input === '--help') return console.log(usage);
  if (!input || input.startsWith('-') || args.length % 2) throw new Error(usage);
  const flags = new Map();
  for (let i = 0; i < args.length; i += 2) {
    const key = args[i], value = args[i + 1];
    if (!['--hair', '--character', '--mesh', '--out', '--level', '--density', '--friction'].includes(key) ||
        flags.has(key) || !value.trim() || value.startsWith('--')) throw new Error(usage);
    flags.set(key, value);
  }
  const output = flags.get('--out');
  if (!output) throw new Error(usage);
  const file = await open(input, 'r');
  let bytes;
  try {
    const stat = await file.stat();
    if (!stat.isFile() || stat.size > 16 * 1024 * 1024) throw new Error('Expected an input file up to 16 MiB');
    bytes = new Uint8Array(stat.size);
    for (let offset = 0; offset < bytes.length;) {
      const { bytesRead } = await file.read(bytes, offset, bytes.length - offset);
      if (!bytesRead) throw new Error("Truncated input");
      offset += bytesRead;
    }
  } finally {
    await file.close();
  }
  if (flags.has('--hair')) {
    if (flags.size !== 2) throw new Error(usage);
    const asset = cookHairGuides(JSON.parse(new TextDecoder('utf-8', { fatal: true }).decode(bytes)),
      { verts: Number(flags.get('--hair')) });
    await writeFile(output, JSON.stringify(asset) + '\n', { flag: 'wx' });
    console.log(JSON.stringify({ guides: asset.positions.length / (3 * asset.verts), verts: asset.verts }));
    return;
  }
  if (flags.has('--character')) {
    if (flags.size !== 2) throw new Error(usage);
    const recipe = JSON.parse(await readFile(flags.get('--character'), 'utf8'));
    const asset = await cookCharacterGLB(bytes.buffer, recipe);
    await writeFile(output, JSON.stringify(asset) + '\n', { flag: 'wx' });
    console.log(JSON.stringify({ skin: asset.skin, proxies: asset.proxies.length, skipped: asset.skipped,
      regions: asset.regions.map(r => r.mesh) }));
    return;
  }
  const asset = await cookPhysicsGLB(bytes.buffer, {
    mesh: flags.get('--mesh'), level: flags.get('--level') ?? 'box',
    density: Number(flags.get('--density') ?? 1), friction: Number(flags.get('--friction') ?? .5),
  });
  await writeFile(output, sidecarToJSON(asset), { flag: 'wx' });
  const [name, collider] = Object.entries(asset.colliders)[0];
  console.log(JSON.stringify({ name, level: asset.options.level, hash: asset.source.hash, report: collider.report }));
}

run(process.argv.slice(2)).catch(error => {
  console.error(error.message);
  process.exitCode = 1;
});
