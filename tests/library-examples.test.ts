// The gallery's "Build with the library" examples can be copied into a project that installs three-avbd
// (STE-3288, 2026-12-08): every module they reach imports only the package's public entries, Three.js and
// files beside it in examples/, never a repository path such as '../src/lib/index.ts'. Here those entries
// resolve to src/lib (scripts/source-entries.ts: vite.config.ts, scripts/use-source.ts and tsconfig.json's
// `paths`, held equal below). Also: the scene file page's samples are valid scene specs.

import assert from 'node:assert/strict';
import { existsSync, readdirSync, readFileSync } from 'node:fs';
import { relative } from 'node:path';
import { test } from 'node:test';
import { fileURLToPath } from 'node:url';
import { ENTRIES } from '../src/gallery/catalog.ts';
import { sceneSpecFromJSON, sceneSpecToJSON, validateSceneSpec } from '../src/lib/index.ts';
import { sourceEntries } from '../scripts/source-entries.ts';

const root = new URL('../', import.meta.url);
const read = (path: string) => readFileSync(new URL(path, root), 'utf8');
/** A repository path ('examples/x.ts', 'src/lib/index.ts') from an absolute path or file URL. */
const repo = (path: string | URL) => relative(fileURLToPath(root), typeof path === 'string' ? path : fileURLToPath(path));
const PACKAGE = JSON.parse(read('package.json')) as { name: string; exports: Record<string, unknown> };
const PUBLIC = new Set(Object.keys(PACKAGE.exports).map(k => k === '.' ? PACKAGE.name : `${PACKAGE.name}/${k.slice(2)}`));

/** Module specifiers a source file names: static imports and re-exports (type-only too), dynamic imports, and `new URL(…, import.meta.url)`. */
function specifiers(source: string): string[] {
  const code = source.replace(/^\s*\/\/.*$/gm, '').replace(/\/\*[\s\S]*?\*\//g, '');
  const found = [
    ...code.matchAll(/(?:^|[\n;])\s*(?:import|export)\s[^'"`;]*?\bfrom\s*['"]([^'"]+)['"]/g),
    ...code.matchAll(/(?:^|[\n;])\s*import\s*['"]([^'"]+)['"]/g),
    ...code.matchAll(/\bimport\(\s*['"]([^'"]+)['"]\s*\)/g),
    ...code.matchAll(/\bnew URL\(\s*['"]([^'"]+)['"]\s*,\s*import\.meta\.url\s*\)/g),
  ];
  return found.map(m => m[1]);
}

/** Why `specifier`, named by examples/…/`from`, would not resolve in a copied example; null when it would. */
function problem(from: string, specifier: string): string | null {
  if (specifier.startsWith('./')) {
    const path = new URL(specifier, new URL(from, root));
    return existsSync(path) ? null : `${from}: ${specifier} does not exist`;
  }
  if (specifier.startsWith('../') || specifier.startsWith('/')) return `${from}: ${specifier} is a repository path, not a file beside the example or a package entry`;
  if (specifier === 'three' || specifier.startsWith('three/')) return null;
  if (specifier === PACKAGE.name || specifier.startsWith(`${PACKAGE.name}/`)) return PUBLIC.has(specifier) ? null : `${from}: ${specifier} is not in package.json exports`;
  return `${from}: ${specifier} is not three, three-avbd or a file beside the example`;
}

/** The library examples' entry files: each card's source and the modules its page loads. */
function libraryRoots(): string[] {
  const roots = new Set<string>();
  for (const e of ENTRIES.filter(e => e.group === 'library' || e.libraryExample)) {
    if (e.source?.startsWith('examples/')) roots.add(e.source);
    if (e.href?.startsWith('./') && e.href.endsWith('.html')) {
      const page = `examples/${e.href.slice(2)}`;
      for (const m of read(page).matchAll(/<script type="module"(?: src="\.\/([\w.-]+)")?>([\s\S]*?)<\/script>/g)) {
        if (m[1]) roots.add(`examples/${m[1]}`);
        for (const s of specifiers(m[2])) if (s.startsWith('./')) roots.add(`examples/${s.slice(2)}`);
      }
    }
  }
  return [...roots];
}

/** Every examples/ module reachable from `roots` through relative imports, with the problems found. */
function closure(roots: string[]): { files: string[]; problems: string[] } {
  const files = new Set<string>(), problems: string[] = [], queue = [...roots];
  while (queue.length > 0) {
    const file = queue.pop()!;
    if (files.has(file)) continue;
    files.add(file);
    if (!/\.(ts|js)$/.test(file)) continue;
    for (const s of specifiers(read(file))) {
      const why = problem(file, s);
      if (why) problems.push(why);
      else if (s.startsWith('./') && /\.(ts|js)$/.test(s)) queue.push(repo(new URL(s, new URL(file, root))));
    }
  }
  return { files: [...files].sort(), problems };
}

test('every library example reaches only three-avbd\'s public entries, Three.js and files beside it', () => {
  const roots = libraryRoots();
  assert.ok(roots.length >= 25, `only ${roots.length} library example roots found`);
  const { files, problems } = closure(roots);
  assert.deepEqual(problems, []);
  assert.ok(files.includes('examples/startup.ts') && files.includes('examples/run-headless.ts'), 'shared helpers are followed');
  assert.ok(files.every(f => f.startsWith('examples/')));
  // Each example imports the package by name at least once (an example that uses no library is not one)
  for (const root of roots.filter(r => r !== 'examples/pose-playback.ts')) {
    assert.ok(closure([root]).files.some(f => specifiers(read(f)).some(s => PUBLIC.has(s))), `${root} never imports three-avbd`);
  }
});

test('the check refuses a repository path, a private subpath and an unknown package', () => {
  assert.deepEqual(specifiers("import { World } from '../src/lib/index.ts';\nimport type {\n  Body,\n} from 'three-avbd';\n// import x from '../nope.ts'\nconst u = new URL('./scenes/a.json', import.meta.url);"),
    ['../src/lib/index.ts', 'three-avbd', './scenes/a.json']);
  assert.match(problem('examples/x.ts', '../src/lib/index.ts')!, /repository path/);
  assert.match(problem('examples/x.ts', 'three-avbd/world')!, /not in package.json exports/);
  assert.match(problem('examples/x.ts', 'rapier')!, /not three, three-avbd/);
  assert.equal(problem('examples/x.ts', 'three-avbd/cook'), null);
  assert.equal(problem('examples/x.ts', 'three/addons/controls/OrbitControls.js'), null);
});

test('tsconfig.json paths, the Vite alias and the Node hook map the same entries to src/lib', () => {
  const entries = sourceEntries();
  assert.deepEqual([...entries.keys()].sort(), [...PUBLIC].sort());
  const paths = (JSON.parse(read('tsconfig.json')) as { compilerOptions: { paths: Record<string, string[]> } }).compilerOptions.paths;
  assert.deepEqual(Object.fromEntries(Object.entries(paths).sort()),
    Object.fromEntries([...entries].sort().map(([k, v]) => [k, [`./${repo(v)}`]])));
  assert.match(read('vite.config.ts'), /alias: \[\.\.\.sourceEntries\(\)\]/);
  for (const script of ['test', 'test:gpu']) assert.match((PACKAGE as unknown as { scripts: Record<string, string> }).scripts[script], /--import \.\/scripts\/use-source\.ts /, script);
});

test('the scene file page\'s samples are valid scene specs that round-trip through JSON', () => {
  const samples = readdirSync(new URL('examples/scenes/', root)).filter(f => f.endsWith('.scene.json')).sort();
  assert.deepEqual(samples, ['joints.scene.json', 'pyramid.scene.json']);
  const page = read('examples/scene-file.ts');
  for (const file of samples) {
    assert.ok(page.includes(`'./scenes/${file}'`), `scene-file.ts offers ${file}`);
    const spec = sceneSpecFromJSON(read(`examples/scenes/${file}`));
    assert.deepEqual(validateSceneSpec(JSON.parse(sceneSpecToJSON(spec))), spec);
  }
});
