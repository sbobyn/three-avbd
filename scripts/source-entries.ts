// The package's public entries ('three-avbd', 'three-avbd/sdf', ...) as this repository's source files, so the
// library examples import what an installed project imports and still run from source here (STE-3288,
// 2026-12-08). One list for every tool: vite.config.ts (alias), scripts/use-source.ts (Node), and
// tests/library-examples.test.ts, which also holds tsconfig.json's `paths` to it. Read from package.json
// `exports`: each entry's './build/lib/<name>.js' is built from 'src/lib/<name>.ts' (tsconfig.lib.json).
import { existsSync, readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';

/** Specifier ('three-avbd', 'three-avbd/sdf', ...) to the absolute path of its source file. */
export function sourceEntries(root: URL = new URL('../', import.meta.url)): Map<string, string> {
  const pkg = JSON.parse(readFileSync(new URL('package.json', root), 'utf8')) as { name: string; exports: Record<string, { import: string }> };
  const entries = new Map<string, string>();
  for (const [key, target] of Object.entries(pkg.exports)) {
    const built = /^\.\/build\/lib\/([\w-]+)\.js$/.exec(target.import);
    if (!built) throw new Error(`package.json exports["${key}"].import is ${target.import}, not ./build/lib/<name>.js`);
    const source = fileURLToPath(new URL(`src/lib/${built[1]}.ts`, root));
    if (!existsSync(source)) throw new Error(`package.json exports["${key}"]: no source file ${source}`);
    entries.set(key === '.' ? pkg.name : `${pkg.name}/${key.slice(2)}`, source);
  }
  return entries;
}
