import assert from 'node:assert/strict';
import { existsSync, readdirSync, readFileSync } from 'node:fs';
import { test } from 'node:test';
import { allScenes2D } from '../src/avbd2d/sim.ts';
import { allScenes3D } from '../src/avbd3d/sim.ts';
import { CASES } from '../src/comparison/scenes.ts';
import { parseSettings } from '../src/comparison/side-model.ts';
import { releasedScenes } from '../src/sdf-released/scenes.ts';
import { sceneMenu } from '../src/ui/scene-menu.ts';
import { ENTRIES, type Entry, FEATURED, HEAVY_NOTE, REQUIREMENT_LABELS, SECTIONS } from '../src/gallery/catalog.ts';
import { filterEntries, formatFilters, matchedItems, NO_FILTERS, parseFilters } from '../src/gallery/filter.ts';
import { KIND_LABELS, PAPER_LABELS, SOLVER_LABELS } from '../src/gallery/catalog.ts';
import { CAPTURE_PARAMS, canonicalJson, captureStepper, captureUrl, EMPTY_MANIFEST, parseCaptureParams, parseManifest, recipeHash, resolveThumb, softwareRendererReason } from '../src/gallery/capture.ts';
import { backHref, entryHref, GALLERY_PAGE, GALLERY_PATH, locate, navigable, neighbours, pageLinks, pagePath, sceneChoices, sectionEntries } from '../src/gallery/nav.ts';
import { CASES as PAPER_CASES } from '../examples/paper-cases-scene.ts';
import { adapterLabel, type AdapterProbe, defaultChromePaths, hardwareRefusal, mergeManifest, parseArgs, selectJobs } from '../tools/capture-gallery.ts';

const root = new URL('../', import.meta.url);
const read = (path: string) => readFileSync(new URL(path, root), 'utf8');
const byId = (id: string) => ENTRIES.find(e => e.id === id)!;

/** Page inputs of the Vite build, as repository paths (e.g. 'compare-side.html', 'examples/basic.html'). */
const PAGES = [...read('vite.config.ts').matchAll(/^\s+\w+: '([^']+\.html)',$/gm)].map(m => m[1]);

/** Every link a card can show, resolved from /examples/index.html to a repository path + query. */
function internalLinks(e: Entry) {
  const hrefs = [e.href, e.pair?.rapier, e.pair?.avbd, ...(e.items ?? []).map(i => i.href), ...(e.links ?? []).map(l => l.href)];
  return hrefs.filter((h): h is string => !!h && !/^https?:/.test(h)).map(h => {
    const url = new URL(h, 'http://x/examples/index.html');
    return { href: h, page: url.pathname.slice(1), scene: url.searchParams.get('scene') };
  });
}
const allLinks = ENTRIES.flatMap(internalLinks);
const itemsLinkingTo = (page: string) => new Set(ENTRIES.flatMap(e => (e.items ?? []).filter(i => i.href)
  .map(i => new URL(i.href!, 'http://x/examples/index.html')).filter(u => u.pathname === `/${page}`).map(u => u.searchParams.get('scene'))));
/** Option labels of a <select id> in a static page. */
const options = (page: string, id: string) => {
  const select = new RegExp(`<select id="${id}">(.*?)</select>`).exec(read(page))![1];
  return [...select.matchAll(/<option[^>]*>([^<]+)<\/option>/g)].map(m => m[1].replace(/ · \d+ bodies$/, ''));
};
/** Option values of a <select id> in a static page. */
const optionValues = (page: string, id: string) => {
  const select = new RegExp(`<select id="${id}">(.*?)</select>`).exec(read(page))![1];
  return [...select.matchAll(/<option value="([^"]*)"/g)].map(m => m[1]);
};

test('every scene the 3D and 2D viewers list in their menus has a direct gallery link', () => {
  for (const [dim, page, all] of [['3d', 'index.html', allScenes3D], ['2d', '2d.html', allScenes2D]] as const) {
    const listed = sceneMenu(dim, all.map(s => s.name), []).own.flatMap(g => g.items.map(i => i.value));
    assert.ok(listed.length > 20, `${dim} menu unexpectedly small`);
    const linked = itemsLinkingTo(page);
    assert.deepEqual(listed.filter(n => !linked.has(n)), [], `${dim} scenes missing from the gallery`);
  }
});

test('every comparison case, released SDF scene and SDF playground preset is findable', () => {
  const side = byId('side-by-side').items!;
  const covered = new Set(side.flatMap(i => i.covers ?? []));
  assert.deepEqual(CASES.filter(c => !covered.has(c)), []);
  for (const c of CASES) {
    assert.ok(filterEntries(ENTRIES, { ...NO_FILTERS, query: c }).some(e => e.id === 'side-by-side'), c);
    assert.ok(side.some(i => new URL(i.href!, 'http://x').searchParams.get('scene') === c), `${c} must select its own input, not another family size`);
  }
  assert.deepEqual(byId('sdf-released').items!.map(i => i.label), releasedScenes.map(s => s.name));
  assert.deepEqual(options('sdf-released.html', 'scene'), releasedScenes.map(s => s.name));
  assert.deepEqual(byId('sdf-playground').items!.map(i => i.label), options('sdf.html', 'preset'));
});

test('every built page is reachable, and the internal frame helper sits under its comparison', () => {
  const linked = new Set(allLinks.map(l => l.page === '' ? 'index.html' : l.page));
  assert.deepEqual(PAGES.filter(p => p !== 'examples/index.html' && !linked.has(p)), []);
  const frame = ENTRIES.filter(e => internalLinks(e).some(l => l.page === 'compare-frame.html'));
  assert.deepEqual(frame.map(e => e.id), ['side-by-side']);
  assert.ok(frame.every(e => e.href !== '../compare-frame.html' && e.diagnostic === true));
});

test('internal links resolve to built pages and only select scenes those pages accept', () => {
  const valid: Record<string, Set<string>> = {
    'index.html': new Set(allScenes3D.map(s => s.name)), '2d.html': new Set(allScenes2D.map(s => s.name)), 'compare-side.html': new Set<string>(CASES),
    'sdf-released.html': new Set(optionValues('sdf-released.html', 'scene')),
  };
  for (const l of allLinks) {
    assert.ok(PAGES.includes(l.page), `${l.href} is not a built page`);
    if (l.scene !== null) assert.ok(valid[l.page]?.has(l.scene), `${l.href}: ${l.page} does not select scene "${l.scene}"`);
  }
  // Pages without a scene parameter list their contents as plain names with instructions instead
  for (const e of ENTRIES) if (e.items?.some(i => !i.href)) assert.ok(e.pick && e.items.every(i => !i.href), e.id);
});

test('catalog entries are unique, sectioned, sourced and illustrated by an existing thumbnail', () => {
  assert.equal(new Set(ENTRIES.map(e => e.id)).size, ENTRIES.length);
  assert.equal(new Set(ENTRIES.map(e => e.title)).size, ENTRIES.length);
  for (const s of SECTIONS) assert.ok(ENTRIES.some(e => e.section === s.id), `empty section ${s.id}`);
  for (const f of FEATURED) assert.ok(byId(f.id), f.id);
  // Files only: public/gallery/captures/ holds the captured assets and their manifest (checked below)
  const thumbs = readdirSync(new URL('public/gallery/', root), { withFileTypes: true }).filter(d => d.isFile()).map(d => d.name);
  for (const e of ENTRIES) {
    assert.ok(e.href || e.command, `${e.id} has no action`);
    assert.ok(e.description.length > 40 && e.description.length < 220, `${e.id} description length`);
    assert.ok(thumbs.includes(e.thumb), `${e.id}: missing thumbnail ${e.thumb}`);
    if (e.source) assert.ok(existsSync(new URL(e.source, root)), `${e.id}: missing source ${e.source}`);
    if (e.pair) assert.ok(e.solvers.includes('rapier') && e.limits, `${e.id}: a pair must disclose its limits`);
  }
  // No orphaned images; each is a static SVG with an accessible title and no external references
  assert.deepEqual(thumbs.filter(t => !ENTRIES.some(e => e.thumb === t)), []);
  for (const t of thumbs) {
    const svg = read(`public/gallery/${t}`);
    assert.match(svg, /^<svg xmlns="http:\/\/www\.w3\.org\/2000\/svg" viewBox="0 0 320 180"[^>]*>\n<title>[^<]+<\/title>/, t);
    assert.doesNotMatch(svg, /<script|<image|href=|url\((?!#)/, t);
  }
});

test('filters combine, clear and report no results honestly', () => {
  const all = filterEntries(ENTRIES, NO_FILTERS);
  assert.equal(all.length, ENTRIES.length);
  const rapierDiagnostics = filterEntries(ENTRIES, { ...NO_FILTERS, section: 'rapier', solver: 'rapier' }).filter(e => e.diagnostic);
  assert.deepEqual(rapierDiagnostics.map(e => e.id).sort(), ['compare-cli', 'quality-runner', 'side-by-side']);
  assert.deepEqual(filterEntries(ENTRIES, { ...NO_FILTERS, section: 'sdf', solver: 'rapier' }), []);
  // A solver filter keeps the entries that run it: every comparison runs AVBD too
  assert.equal(filterEntries(ENTRIES, { ...NO_FILTERS, solver: 'avbd' }).length, ENTRIES.length);
  assert.deepEqual(filterEntries(ENTRIES, { ...NO_FILTERS, solver: 'vbd' }).map(e => e.id), ['paper-cases']);
  assert.ok(filterEntries(ENTRIES, { ...NO_FILTERS, dimension: '2D' }).every(e => e.dimension === '2D'));
  // A scene name finds the collection that holds it, and the matched scene is marked
  const ring = filterEntries(ENTRIES, { ...NO_FILTERS, query: 'brick ring 110k' });
  assert.deepEqual(ring.map(e => e.id), ['fig1-brick-ring', 'side-by-side']);
  assert.deepEqual([...matchedItems(ring[0], 'brick ring 110k')], ['Brick Ring (110k)']);
  assert.deepEqual([...matchedItems(ring[1], 'brick ring 110k')], ['Brick ring · 110k']);
  assert.ok(filterEntries(ENTRIES, { ...NO_FILTERS, query: 'Torus' }).some(e => e.id === 'sdf-hollow'));
  assert.deepEqual(filterEntries(ENTRIES, { ...NO_FILTERS, query: 'ragdolls', kind: 'headless' }), []);
  assert.deepEqual(filterEntries(ENTRIES, { ...NO_FILTERS, query: 'x'.repeat(500) }), []);
  assert.deepEqual(filterEntries(ENTRIES, { ...NO_FILTERS, query: '  ¿¡ ' }).length, ENTRIES.length);
});

test('filter state round-trips through the page URL and ignores unknown values', () => {
  const f = { query: 'heavy rope', section: 'rigid', solver: 'avbd', kind: 'playable', dimension: '3D' } as const;
  assert.deepEqual(parseFilters(formatFilters(f)), f);
  assert.equal(formatFilters(NO_FILTERS), '');
  assert.deepEqual(parseFilters('?section=nope&kind=fast&solver=physx&dim=4D&q=' + 'a'.repeat(400)),
    { query: 'a'.repeat(200), section: null, solver: null, kind: null, dimension: null });
  // Links from before the sections (?group=, ?engine=) are ignored, not misread
  assert.deepEqual(parseFilters('?group=joints&engine=rapier'), NO_FILTERS);
});

test('the gallery page loads only gallery code: no solver, Three.js, Rapier or GPU request', () => {
  const html = read('examples/index.html');
  assert.deepEqual([...html.matchAll(/<script[^>]*src="([^"]+)"/g)].map(m => m[1]), ['/src/gallery/main.ts']);
  for (const file of readdirSync(new URL('src/gallery/', root)).filter(f => f.endsWith('.ts'))) {
    const source = read(`src/gallery/${file}`);
    const imports = [...source.matchAll(/^import [^'"]*['"]([^'"]+)['"]/gm)].map(m => m[1]);
    assert.ok(imports.every(i => /^\.\/[\w-]+\.(ts|css)$/.test(i)), `${file} imports ${imports}`);
    assert.doesNotMatch(source, /navigator\.gpu|requestAdapter|import\(/, file);
  }
});

// --- Static page chrome: links that survive deployment, one gallery label, one title pattern ---------------

/** Files `vite build` emits besides the page inputs (the licences plugin in vite.config.ts) and public/. */
const EMITTED = ['LICENSE', 'THIRD_PARTY_NOTICES.md'];
const FILE_ATTRS = /<(a|link|script|img|source|iframe)\b[^>]*?\s(href|src)="([^"]*)"[^>]*>/g;

/**
 * Problems with the local links of a page as the deployed build serves them: an `a`/`img`/icon must be another
 * built page, a file in public/ or an emitted licence. Only module scripts and stylesheets may name a source file
 * (Vite bundles those). The dev server also serves the whole repository, so a link to docs/ works there and 404s once deployed.
 */
function deployedLinkProblems(page: string, html: string): string[] {
  const problems: string[] = [];
  for (const m of html.matchAll(FILE_ATTRS)) {
    const [tag, name, , target] = m;
    if (/^([a-z][a-z0-9+.-]*:|#|\/\/)/i.test(target) || target === '') continue;
    const url = new URL(target, `http://x/${page}`);
    let path = url.pathname.slice(1);
    if (path === '' || path.endsWith('/')) path += 'index.html';
    const bundled = (name === 'script' && /\stype="module"/.test(tag)) || (name === 'link' && /\srel="stylesheet"/.test(tag));
    const served = PAGES.includes(path) || EMITTED.includes(path) || existsSync(new URL(`public/${path}`, root));
    if (!served && !(bundled && existsSync(new URL(path, root)))) problems.push(`${page}: ${target} is not served by the build`);
  }
  return problems;
}

test('deployed-link check rejects repository-only targets and accepts built pages and public files', () => {
  assert.deepEqual(deployedLinkProblems('examples/x.html', '<a href="../docs/PAIRED_STUDIES.md">Study</a>'), ['examples/x.html: ../docs/PAIRED_STUDIES.md is not served by the build']);
  assert.equal(deployedLinkProblems('examples/x.html', '<a href="/src/ui/page.css">css</a>').length, 1, 'a source file is not a link target');
  assert.equal(deployedLinkProblems('examples/x.html', '<a href="../README.md">readme</a><a href="./missing.html">gone</a>').length, 2);
  assert.deepEqual(deployedLinkProblems('examples/x.html', [
    '<a href="./">gallery</a><a href="../THIRD_PARTY_NOTICES.md">n</a><a href="https://github.com/sbobyn/three-avbd/blob/main/docs/PAIRED_STUDIES.md">g</a>',
    '<img src="/favicon.svg"><a href="../results.html#top">r</a><a href="#main">skip</a>',
    '<link rel="stylesheet" href="./example.css"><script type="module" src="./basic.ts"></script>',
  ].join('')), []);
});

test('no built page links to a file the deployed site does not serve', () => {
  assert.equal(PAGES.length, 24);
  assert.deepEqual(PAGES.flatMap(page => deployedLinkProblems(page, read(page))), []);
});

test('every page except the internal frame helper links back to the "Demo gallery" by that name', () => {
  for (const page of PAGES.filter(p => p !== 'examples/index.html' && p !== 'compare-frame.html')) {
    const anchors = [...read(page).matchAll(/<a\b[^>]*?\shref="([^"]*)"[^>]*>([^<]*)<\/a>/g)];
    const gallery = anchors.filter(a => /^(←\s*)?Demo gallery$/.test(a[2].trim()));
    assert.ok(gallery.length > 0, `${page} has no "Demo gallery" link`);
    for (const a of gallery) {
      const path = new URL(a[1], `http://x/${page}`).pathname.slice(1);
      assert.equal(path.endsWith('/') ? path + 'index.html' : path, 'examples/index.html', `${page}: "Demo gallery" goes to ${a[1]}`);
    }
    // The old labels for the same place are gone
    assert.doesNotMatch(read(page), />\s*(←\s*)?(All examples|Examples|Back to demo)\s*</, page);
  }
});

test('titles of the static pages follow "Page · three-avbd" and match what the gallery calls them', () => {
  const titled = PAGES;
  assert.deepEqual(titled.filter(p => !/<title>[^<]+ · three-avbd<\/title>/.test(read(p))), [], 'title pattern');
  const title = (page: string) => /<title>([^<]+) · three-avbd<\/title>/.exec(read(page))![1];
  assert.equal(title('examples/index.html'), 'Demo gallery');
  for (const [id, page] of [['basic-world', 'examples/basic.html'], ['body-lifecycle', 'examples/body-lifecycle.html'], ['body-pool', 'examples/body-pool.html'],
    ['pose-playback', 'examples/pose-playback.html'], ['results', 'results.html'], ['quality-runner', 'compare.html']] as const) assert.equal(title(page), byId(id).title, page);
  assert.equal(title('bench3d.html'), '3D benchmark');
  assert.equal(title('bench.html'), '2D benchmark');
});

test('the Write-your-own page has a title, instructions, gallery and source links and a status line; the examples report startup failures', () => {
  const html = read('examples/basic.html');
  const heading = /<h1>([\s\S]*?)<\/h1>/.exec(html)?.[1];
  assert.ok(heading, 'the starter has a heading');
  assert.equal(heading.replace(/<[^>]*>/g, '').trim(), 'Basic world');
  assert.match(heading, /<img[^>]+src="\/favicon\.svg"[^>]+alt=""/, 'the brand mark is decorative');
  assert.match(html, /<a href="\.\/index\.html">Demo gallery<\/a>/);
  assert.match(html, /<a href="https:\/\/github\.com\/sbobyn\/three-avbd\/blob\/main\/examples\/basic\.ts">Source<\/a>/);
  assert.match(html, /id="status"/);
  assert.match(html, /rel="stylesheet" href="\.\/example\.css"/);
  // The card is bounded by the window; the dark pages say so (native buttons and inputs follow) and keep usable targets
  const css = read('examples/example.css');
  assert.match(css, /color-scheme:\s*dark/);
  assert.match(css, /max-width:\s*min\(360px,\s*calc\(100vw - 24px\)\)/);
  assert.match(css, /max-height:\s*calc\(100vh - 24px\)/);
  assert.match(css, /button\s*\{[^}]*min-height:\s*(2[4-9]|[3-9]\d)px/);
  assert.match(read('examples/headless.css'), /color-scheme:\s*dark/);
  assert.match(read('examples/headless.css'), /button, select\s*\{[^}]*min-height:\s*(2[4-9]|[3-9]\d)px/);
  for (const f of ['basic', 'sdf-gear', 'sdf-hollow', 'sdf-from-mesh']) {
    const source = read(`examples/${f}.ts`);
    assert.match(source, /startExample\(status\)/, f);
    assert.match(source, /catch \(error\) \{\s*await startup\.fail\(error\);/, f);
    assert.match(source, /startup\.own\(await World\.create\(/, f);
  }
  // Headless output is announced
  for (const f of ['body-lifecycle', 'body-pool']) assert.match(read(`examples/${f}.html`), /<pre id="output" role="status">/, f);
});

test('the pose playback page is physics-free, says it needs your own captured file, and is honest in the catalog', () => {
  const entry = byId('pose-playback');
  assert.equal(entry.href, './pose-playback.html');
  assert.equal(entry.requires, 'webgpu');
  assert.match(entry.limits ?? '', /none ships with the site/);
  assert.match(entry.limits ?? '', /no velocities.*cannot restore a World.*repeatable replay/);
  assert.doesNotMatch(entry.description, /replay|deterministic|benchmark|fast|restore/i);
  assert.ok(entry.links?.some(l => l.href.endsWith('examples/pose-capture.ts')));
  // The player draws with plain Three.js: no World, solver, library entry or Rapier
  const player = read('examples/pose-playback.ts');
  const imports = [...player.matchAll(/^import [^'"]*['"]([^'"]+)['"]/gm)].map(m => m[1]);
  assert.deepEqual(imports, ['three/webgpu', 'three/addons/controls/OrbitControls.js', './pose-track.ts', './startup.ts']);
  assert.doesNotMatch(player.replace(/^\s*\/\/.*$/gm, ''), /World\.create|rapier|localStorage|sessionStorage|indexedDB|fetch\(/i);
  // Shared startup and failure lifecycle, a status line, and a visible refusal of the WebGL fallback
  assert.match(player, /startExample\(status\)/);
  assert.match(player, /catch \(error\) \{[\s\S]*await startup\.fail\(error\);/);
  assert.match(player, /await startup\.animate\(renderer,/);
  assert.match(player, /isWebGPUBackend/);
  assert.match(player, /checkTrackBytes\(file\.size\)/, 'the file is size-checked before it is read');
  const html = read('examples/pose-playback.html');
  assert.match(html, /id="status"/);
  assert.match(html, /id="track-status" role="status"/);
  assert.match(html, /<input type="file" id="file" accept="\.json,application\/json" disabled/);
  assert.match(html, /rel="stylesheet" href="\.\/example\.css"/);
  assert.match(html, /<a href="\.\/index\.html">Demo gallery<\/a>/);
  assert.doesNotMatch(html, /innerHTML/);
  assert.match(read('examples/pose-capture.ts'), /await import\('webgpu'\)/, 'the capture script loads the GPU binding lazily, after validation');
});

test('comparison chips of 9k bodies and up open paused, are marked heavy, and the page really reads paused', () => {
  const items = byId('side-by-side').items!;
  const heavy = items.filter(i => i.heavy).map(i => i.covers![0]);
  assert.deepEqual(heavy, ['rest-grid-10k', 'pile-10k', 'pile-10k-settled', 'ring-9k', 'ring-110k']);
  for (const item of items) {
    const url = new URL(item.href!, 'http://x/examples/index.html');
    assert.equal(url.searchParams.get('paused'), item.heavy ? '1' : null, item.label);
    assert.ok(CASES.includes(url.searchParams.get('scene') as never), item.label);
    if (item.heavy) {
      const settings = parseSettings(url.search);
      assert.equal(settings.paused, true, item.label);
      assert.equal(settings.scene, item.covers![0], `${item.label} keeps its exact case`);
    }
  }
  assert.match(HEAVY_NOTE, /paused/);
  assert.match(HEAVY_NOTE, /not qualified/);
  assert.doesNotMatch(HEAVY_NOTE, /safe|bounded|prevents|avoids/);
  // The cards and the filter find them by name
  assert.ok(filterEntries(ENTRIES, { ...NO_FILTERS, query: 'ring-110k' }).some(e => e.id === 'side-by-side'));
  // The page marks and explains them
  const page = read('src/gallery/main.ts');
  assert.match(page, /i\.heavy \? el\('span', \{ class: 'heavy' \}, 'heavy'\)/);
  assert.match(page, /HEAVY_NOTE/);
});

test('labels do not imply features the library lacks', () => {
  // (a)/(b) soft body and cloth are rigid bodies on joints
  assert.match(byId('joints-3d').limits ?? '', /Soft Body.*rigid boxes.*not a continuum or finite-element/);
  assert.match(byId('joints-2d').limits ?? '', /Soft Body.*rigid boxes.*not a continuum/);
  for (const id of ['fig14-ragdolls', 'flag-wind']) assert.match(byId(id).limits ?? '', /thin rigid plates on ball joints, not a cloth simulation/, id);
  assert.doesNotMatch(byId('fig14-ragdolls').description, /on cloth/);
  for (const e of ENTRIES.filter(x => x.section === 'particles')) assert.doesNotMatch(`${e.title} ${e.description}`, /\bcloth\b(?! surface)/i, e.id);
  // (d) the 2D solver is not in the published package; the package exports no 2D entry
  const exports = Object.keys(JSON.parse(read('package.json')).exports);
  assert.deepEqual(exports, ['.', './sdf', './queries', './advanced', './pool']);
  const twoD = ENTRIES.filter(e => internalLinks(e).some(l => l.page === '2d.html'));
  assert.deepEqual(twoD.map(e => e.id), ['contacts-2d', 'joints-2d', 'scale-2d', 'custom']);
  for (const e of twoD) assert.match(e.limits ?? '', /2D solver is a TypeScript port.*not part of the published three-avbd package/, e.id);
  // (e) the landing scene is one of three fixed scenes chosen from a one-time speed check
  const landing = byId('playground-3d').description;
  assert.doesNotMatch(landing, /largest scene/);
  assert.match(landing, /one-time GPU speed check/);
  for (const name of ['Brick Ring (28k)', 'Wall Smash (2k)']) assert.match(read('src/app3d/main.ts'), new RegExp(name.replace(/[()]/g, '\\$&')));
  // (f) a static report needs no GPU
  assert.equal(byId('results').requires, 'none');
  assert.equal(REQUIREMENT_LABELS.none, 'No GPU needed');
});

test('commands are real commands; a written procedure is a guide that links its document', () => {
  for (const e of ENTRIES.filter(x => x.command)) assert.match(e.command!, /^(pnpm|node|npm|npx) \S/, `${e.id}: ${e.command}`);
  const fresh = byId('fresh-project');
  assert.equal(fresh.kind, 'guide');
  assert.equal(fresh.command, undefined);
  assert.equal(fresh.href, 'https://github.com/sbobyn/three-avbd/blob/main/docs/SETUP.md#fresh-threejs-consumer');
  assert.ok(read('docs/SETUP.md').includes('## Fresh Three.js consumer') || /^#+ Fresh Three\.js consumer/mi.test(read('docs/SETUP.md')));
  assert.equal(filterEntries(ENTRIES, { ...NO_FILTERS, kind: 'guide' }).length, 1);
  // No link renders an empty title attribute
  assert.doesNotMatch(read('src/gallery/main.ts'), /title:\s*[^,}]*\?\?\s*''/);
});

test('shared tokens expose light and dark primitives without styling any page; the gallery maps them itself', () => {
  const tokens = read('src/ui/tokens.css').replace(/\/\*[\s\S]*?\*\//g, '');
  assert.deepEqual([...tokens.matchAll(/([^{}]+)\{/g)].map(m => m[1].trim()), [':root']);
  assert.doesNotMatch(tokens, /@media|@import|color-scheme|background|prefers-/);
  const names = [...tokens.matchAll(/(--[\w-]+)\s*:/g)].map(m => m[1]);
  assert.ok(names.every(n => n.startsWith('--avbd-')), 'every token is --avbd- namespaced');
  for (const role of ['paper', 'surface', 'sunk', 'ink', 'muted', 'accent', 'accent-ink', 'link', 'focus']) {
    for (const mode of ['light', 'dark']) assert.ok(names.includes(`--avbd-${mode}-${role}`), `--avbd-${mode}-${role}`);
  }
  assert.ok(names.includes('--avbd-badge-play') && names.includes('--avbd-badge-exp'));
  // The gallery imports only the tokens, maps light by default and dark under its own media query
  const css = read('src/gallery/gallery.css');
  assert.deepEqual([...css.matchAll(/@import\s+['"]([^'"]+)['"]/g)].map(m => m[1]), ['../ui/tokens.css']);
  assert.match(css, /--paper:\s*var\(--avbd-light-paper\)/);
  assert.match(css, /@media \(prefers-color-scheme: dark\)\s*\{\s*:root\s*\{\s*--paper:\s*var\(--avbd-dark-paper\)/);
  assert.doesNotMatch(css, /#[0-9a-f]{6}\b[^;]*;[^}]*--paper/i);
  // The existing viewer and control styles are untouched by this file
  for (const f of ['src/ui/page.css', 'src/ui/controls.css']) {
    assert.match(read(f), /@import '\.\/tokens\.css'/, `${f} adopts shared primitives`);
    assert.match(read(f), /var\(--avbd-light-(?:ink|accent)\)/);
    assert.doesNotMatch(read(f), /prefers-color-scheme/, 'viewer theme stays intentionally light');
  }
  // The dark example pages take only link and focus colours from it
  for (const f of ['examples/example.css', 'examples/headless.css']) {
    const sheet = read(f);
    assert.match(sheet, /@import '\.\.\/src\/ui\/tokens\.css'/);
    assert.doesNotMatch(sheet, /var\(--avbd-light-/);
    assert.match(sheet, /background: #101216/);
  }
});

// --- Sections and tags (STE-3288 gallery audit) --------------------------------------------------------------

test('every entry has exactly one known section, valid tags, and entries are listed in section order', () => {
  const sectionIds = SECTIONS.map(s => s.id);
  assert.equal(new Set(sectionIds).size, sectionIds.length);
  for (const e of ENTRIES) {
    assert.equal(sectionIds.filter(id => id === e.section).length, 1, `${e.id}: section`);
    assert.ok(e.solvers.length > 0 && e.solvers.every(s => s in SOLVER_LABELS), `${e.id}: solvers`);
    assert.equal(new Set(e.solvers).size, e.solvers.length, `${e.id}: duplicate solver`);
    assert.ok(e.kind in KIND_LABELS, `${e.id}: kind`);
    assert.ok(e.requires in REQUIREMENT_LABELS, `${e.id}: requires`);
    assert.ok(e.dimension === undefined || e.dimension === '2D' || e.dimension === '3D', `${e.id}: dimension`);
    if (e.paper) {
      assert.ok(e.paper.paper in PAPER_LABELS, `${e.id}: paper`);
      if (e.paper.figure) assert.match(e.paper.figure, /^Figs?\. \d+( and \d+)?$/, `${e.id}: figure label`);
    }
    for (const i of e.items ?? []) if (i.figure) assert.match(i.figure, /^Fig\. \d+(\/\d+)?$/, `${e.id}: ${i.label}`);
    if (e.solvers.includes('rapier')) assert.equal(e.section, 'rapier', `${e.id}: Rapier entries are the comparisons`);
    if (e.solvers.includes('vbd')) assert.equal(e.section, 'vbd', `${e.id}: the VBD switch lives in its section`);
  }
  // ENTRIES is in display order: sections contiguous and in SECTIONS order (the scale section waits for showcases too)
  const order = ENTRIES.map(e => sectionIds.indexOf(e.section));
  assert.deepEqual(order, [...order].sort((a, b) => a - b));
  assert.deepEqual(sectionIds, ['avbd-paper', 'vbd', 'sdf', 'rigid', 'particles', 'scale', 'library', 'rapier', 'results']);
});

test('AVBD paper cards each name a figure the scene sources document, and the VBD section claims no VBD paper demo', () => {
  const sources = read('src/avbd3d/bench-scenes.ts') + read('examples/paper-cases-scene.ts');
  for (const e of ENTRIES.filter(x => x.section === 'avbd-paper')) {
    assert.equal(e.paper?.paper, 'avbd', e.id);
    assert.ok(e.paper.figure, `${e.id} names its figure`);
    for (const n of e.paper.figure.match(/\d+/g)!) assert.match(sources, new RegExp(`Fig\\. ${n}\\b`), `${e.id}: Fig. ${n} is documented in the scene source`);
    assert.ok(e.items?.every(i => i.figure), `${e.id}: every scene names its figure`);
  }
  for (const n of byId('paper-cases').paper!.figure!.match(/\d+/g)!) assert.match(sources, new RegExp(`Fig\\. ${n}\\b`));
  // The paper-cases items match the page's real cases
  assert.deepEqual(byId('paper-cases').items!.map(i => new URL(i.href!, 'http://x/examples/index.html').searchParams.get('case')), PAPER_CASES.map(c => c.id));
  const vbd = SECTIONS.find(s => s.id === 'vbd')!;
  assert.match(vbd.blurb, /VBD paper's own .* not reproduced/);
  assert.deepEqual(ENTRIES.filter(e => e.section === 'vbd').map(e => e.id), ['paper-cases']);
  // Diagnostics are marked, and the gallery lists them after the showpieces of their section
  assert.deepEqual(ENTRIES.filter(e => e.diagnostic).map(e => e.id).sort(), ['compare-cli', 'quality-runner', 'sdf-from-mesh', 'side-by-side']);
  for (const s of SECTIONS) {
    const listed = sectionEntries(s.id);
    const firstTool = listed.findIndex(e => e.diagnostic);
    assert.ok(firstTool === -1 || listed.slice(firstTool).every(e => e.diagnostic), s.id);
  }
  assert.match(read('src/gallery/main.ts'), /'Diagnostic tools'/);
});

// --- Shared demo navigation ------------------------------------------------------------------------------------

const NAV_SCRIPT = '<script type="module" src="/src/gallery/demo-nav.ts"></script>';
const NAV_FAMILIES = ['flow', 'viewer', 'example', 'sdf', 'sdf-gears'];
const DEMO_PAGES = PAGES.filter(p => p !== GALLERY_PAGE);

test('every demo page includes the shared navigation bar once, first among its modules, with a layout family', () => {
  assert.ok(PAGES.includes(GALLERY_PAGE));
  const css = read('src/gallery/demo-nav.css');
  for (const page of DEMO_PAGES) {
    const html = read(page);
    assert.equal(html.split(NAV_SCRIPT).length - 1, 1, `${page}: one navigation script`);
    const modules = [...html.matchAll(/<script type="module"[^>]*>/g)].map(m => m[0]);
    assert.equal(modules[0], NAV_SCRIPT.replace('</script>', ''), `${page}: the bar runs before the page's own module (capture mode pins the pixel ratio first)`);
    const family = /<html lang="en" data-demo-nav="([\w-]+)">/.exec(html)?.[1];
    assert.ok(family && NAV_FAMILIES.includes(family), `${page}: layout family ${family}`);
    if (family !== 'flow') assert.match(css, new RegExp(`html\\[data-demo-nav='${family}'\\]`), `${page}: ${family} offsets exist`);
  }
  // The gallery itself has no bar; the dev-only probe is not a built page
  assert.doesNotMatch(read(GALLERY_PAGE), /demo-nav/);
  // One constant for the way back: only nav.ts spells the gallery path
  for (const f of ['src/gallery/demo-nav.ts', 'src/gallery/main.ts']) assert.doesNotMatch(read(f), /['"`]\/examples\//, f);
  assert.equal(GALLERY_PATH, '/examples/');
});

test('the back link resolves to the gallery, keeps saved filters, scrolls to the card and rejects odd stored values', () => {
  const back = (id: string | null, saved: string | null) => new URL(backHref(id, saved), 'https://site.invalid');
  for (const page of DEMO_PAGES) {
    const located = locate(`/${page}`, '');
    assert.ok(located, `${page} belongs to a catalog entry`);
    const url = back(located.entry.id, null);
    assert.equal(pagePath(url.pathname), GALLERY_PAGE, page);
    assert.ok(PAGES.includes(pagePath(url.pathname)));
    assert.equal(url.hash, `#${located.entry.id}`);
  }
  assert.equal(backHref('fig1-brick-ring', '?section=avbd-paper&q=ring'), '/examples/?section=avbd-paper&q=ring#fig1-brick-ring');
  assert.equal(backHref('x', 'javascript:alert(1)'), '/examples/#x');
  assert.equal(backHref('x', '?q=<script>'), '/examples/#x');
  assert.equal(backHref(null, null), '/examples/');
  // The gallery remembers its filters under the key the bar reads, and reveals the card named in the hash
  const main = read('src/gallery/main.ts');
  assert.match(main, /sessionStorage\.setItem\(FILTERS_KEY, formatFilters\(filters\)\)/);
  assert.match(main, /scrollIntoView/);
  assert.match(read('src/gallery/demo-nav.ts'), /backHref\(located\?\.entry\.id \?\? null, storage\.get\(FILTERS_KEY\)\)/);
});

test('pages and scene links locate their own entry; a scene on two cards keeps the card the visitor came from', () => {
  assert.equal(pagePath('/'), 'index.html');
  assert.equal(pagePath('/examples/'), 'examples/index.html');
  assert.equal(pagePath('/2d'), '2d.html');
  assert.equal(pagePath('/examples/basic.html'), 'examples/basic.html');
  assert.equal(locate('/examples/', ''), null);
  assert.equal(locate('/index.html', '')!.entry.id, 'playground-3d');
  assert.equal(locate('/', '?scene=Brick+Ring+%2828k%29&backend=gpu')!.entry.id, 'fig1-brick-ring');
  assert.equal(locate('/', '?scene=Jointed+Drop+%2834k%29')!.entry.id, 'fig14-ragdolls');
  assert.equal(locate('/', '?scene=Jointed+Drop+%2834k%29', 'scale-3d')!.entry.id, 'scale-3d');
  assert.equal(locate('/compare-frame.html', '')!.label, 'Rendered workflow benchmark');
  assert.equal(locate('/compare-side.html', '?scene=ring-110k&paused=1')!.current?.label, 'Brick ring · 110k');
  assert.equal(locate('/examples/interlocking-avbd.html', '')!.current?.label, 'AVBD counterpart');
  for (const e of ENTRIES) {
    for (const l of pageLinks(e).filter(x => x.via === 'item')) {
      const url = new URL(l.href, 'https://site.invalid');
      const found = locate(url.pathname, url.search, e.id);
      assert.equal(found?.entry.id, e.id, `${e.id}: ${l.label}`);
      assert.equal(found?.current?.label, l.label, `${e.id}: ${l.label} is the selected scene`);
      // Without a preference it still lands on an entry that lists this scene
      assert.ok(pageLinks(locate(url.pathname, url.search)!.entry).some(x => x.href === l.href), l.href);
    }
  }
  // The bar's scene menu lists an entry's scenes (or both sides of a pair) and marks the current one
  const choices = sceneChoices(locate('/2d.html', '?scene=Net')!);
  assert.equal(choices.length, byId('joints-2d').items!.length);
  assert.deepEqual(choices.filter(c => c.current).map(c => c.label), ['Net']);
  assert.deepEqual(sceneChoices(locate('/examples/interlocking-rapier.html', '')!).map(c => [c.label, c.current]), [['Rapier first', true], ['AVBD counterpart', false]]);
  assert.deepEqual(sceneChoices(locate('/sdf-gears.html', '')!), []);
});

test('previous and next form one consistent chain per section over every openable entry', () => {
  for (const s of SECTIONS) {
    const chain = sectionEntries(s.id).filter(navigable);
    chain.forEach((e, i) => {
      const n = neighbours(e.id);
      assert.equal(n.index, i, e.id);
      assert.equal(n.total, chain.length);
      assert.equal(n.prev?.id ?? null, chain[i - 1]?.id ?? null, `${e.id} prev`);
      assert.equal(n.next?.id ?? null, chain[i + 1]?.id ?? null, `${e.id} next`);
      if (n.next) assert.equal(neighbours(n.next.id).prev?.id, e.id, `${e.id}: next then prev returns`);
      const href = entryHref(e);
      assert.ok(href && PAGES.includes(pagePath(new URL(href, 'https://site.invalid').pathname)), `${e.id}: opens a built page`);
    });
    // Commands and external guides have no page, so they are skipped, never linked
    for (const e of sectionEntries(s.id).filter(x => !navigable(x))) assert.ok(e.command || /^https:/.test(e.href ?? ''), e.id);
  }
  assert.deepEqual(neighbours('nope'), { prev: null, next: null, index: -1, total: 0 });
});

// --- Capture recipes, capture mode and the manifest -----------------------------------------------------------

/** Query parameters a page's own scripts read: its module scripts (not the bar) and their direct relative imports. */
function acceptedParams(page: string): Set<string> {
  const html = read(page);
  const scripts = [...html.matchAll(/<script type="module" src="([^"]+)"/g)].map(m => m[1]).filter(src => !src.includes('demo-nav'));
  const files = new Set<string>();
  for (const src of scripts) {
    const file = new URL(src, `http://x/${page}`).pathname.slice(1);
    files.add(file);
    for (const m of read(file).matchAll(/^import [^'"]*['"](\.[^'"]+\.ts)['"]/gm)) files.add(new URL(m[1], `http://x/${file}`).pathname.slice(1));
  }
  const params = new Set<string>();
  for (const f of files) for (const m of read(f).matchAll(/\.(?:get|has)\('([A-Za-z]+)'\)/g)) params.add(m[1]);
  return params;
}

test('every catalog link and capture recipe opens a built page with parameters that page actually reads', () => {
  for (const e of ENTRIES) {
    for (const l of pageLinks(e)) {
      assert.ok(PAGES.includes(l.page), `${e.id}: ${l.href}`);
      const accepted = acceptedParams(l.page);
      for (const [k] of l.params) assert.ok(accepted.has(k), `${e.id}: ${l.page} does not read ?${k}=`);
    }
  }
  const captureReads = new Set([...read('src/gallery/capture.ts').matchAll(/q\.get\('([A-Za-z]+)'\)/g)].map(m => m[1]));
  assert.deepEqual([...captureReads].sort(), [...CAPTURE_PARAMS].sort(), 'capture.ts reads exactly the capture parameters');
  for (const e of ENTRIES) {
    assert.ok(!!e.capture !== !!e.noCapture, `${e.id}: a recipe, or a reason there is none`);
    if (!e.capture) continue;
    const r = e.capture;
    const url = captureUrl(r, 'https://site.invalid/examples/index.html');
    const page = pagePath(url.pathname);
    assert.ok(PAGES.includes(page) && page !== GALLERY_PAGE, `${e.id}: recipe page ${page}`);
    assert.ok(pageLinks(e).some(l => l.page === page), `${e.id}: the recipe captures one of the entry's own pages`);
    const accepted = acceptedParams(page);
    for (const k of new URL(r.url, 'https://site.invalid/examples/index.html').searchParams.keys()) assert.ok(accepted.has(k), `${e.id}: ${page} does not read ?${k}=`);
    for (const k of url.searchParams.keys()) assert.ok(accepted.has(k) || (CAPTURE_PARAMS as readonly string[]).includes(k), `${e.id}: ${k}`);
    // Step-exact readiness only where the page implements the hook
    if ('steps' in r.ready) assert.match(read(new URL([...read(page).matchAll(/<script type="module" src="([^"]+)"/g)].map(m => m[1]).find(s => !s.includes('demo-nav'))!, `http://x/${page}`).pathname.slice(1)), /captureStepper\(location\.search\)/, `${e.id}: ${page} has no step hook`);
    assert.equal(r.size[0] * 9, r.size[1] * 16, `${e.id}: 16:9 like the card frame`);
    assert.ok(r.dpr >= 1 && r.dpr <= 2, `${e.id}: dpr`);
    if (r.output === 'loop') assert.ok(r.seconds && r.seconds >= 2 && r.seconds <= 8, `${e.id}: loop length`);
    else assert.equal(r.seconds, undefined, `${e.id}: a still has no length`);
    if (r.target === 'canvas') assert.ok(e.kind === 'playable', `${e.id}: canvas captures are of playable pages`);
  }
  // The pages that gained deep links keep their old behaviour without the parameter
  assert.match(read('src/sdf-showcase/main.ts'), /if \(kind && \['rings', 'warps', 'gears'\]\.includes\(kind\)\) preset\.value = kind;/);
  assert.match(read('src/sdf-released/main.ts'), /if \(qualificationOptions\(query\) && \(requestedProfile === 'reference'/, 'the contact profile is still qualification-only');
  assert.match(read('examples/paper-cases.ts'), /if \(CASES\.some\(c => c\.id === requestedCase\)\) caseSelect\.value = requestedCase!;/);
});

test('capture mode is off for ordinary visits, parses only bounded values, and the step hook pauses exactly at its step', () => {
  for (const search of ['', '?scene=Pyramid', '?capture=1', '?capture=true&captureSteps=5', '?captureSteps=5']) assert.equal(parseCaptureParams(search), null, search);
  assert.equal(captureStepper('?scene=Pyramid'), null);
  assert.equal(captureStepper('?capture=canvas&captureWait=100'), null, 'wall-clock pages are signalled by the bar, not the step hook');
  assert.deepEqual(parseCaptureParams('?capture=page&captureDpr=9&captureSteps=-1&captureWait=abc'), { target: 'page', dpr: null, steps: null, hold: true, waitMs: null });
  assert.deepEqual(parseCaptureParams('?capture=canvas&captureDpr=2&captureSteps=60&captureHold=0'), { target: 'canvas', dpr: 2, steps: 60, hold: false, waitMs: null });
  // A recipe's URL round-trips through the page's parser
  const loop = { url: '../index.html?scene=Bridge', ready: { steps: 30 }, output: 'loop', seconds: 4, size: [640, 360], dpr: 1, target: 'canvas' } as const;
  const url = captureUrl({ ...loop, size: [640, 360] }, 'https://site.invalid/examples/index.html');
  assert.equal(url.pathname, '/index.html');
  assert.equal(url.searchParams.get('scene'), 'Bridge');
  assert.deepEqual(parseCaptureParams(url.search), { target: 'canvas', dpr: 1, steps: 30, hold: false, waitMs: null });
  // The hook (pure apart from markCaptureReady, stubbed here with a minimal DOM)
  const g = globalThis as unknown as Record<string, unknown>;
  const saved = { window: g.window, document: g.document, CustomEvent: g.CustomEvent };
  const dataset: Record<string, string> = {};
  const events: string[] = [];
  g.document = { documentElement: { dataset } };
  g.window = { dispatchEvent: (e: { type: string }) => events.push(e.type) };
  g.CustomEvent = class { type: string; constructor(type: string) { this.type = type; } };
  try {
    const hold = captureStepper('?capture=canvas&captureSteps=3')!;
    let paused = false, steps = 0;
    for (let frame = 0; frame < 10; frame++) {
      for (let i = 0; i < 2 && hold.canStep(); i++) { hold.stepped(); steps++; }
      hold.afterFrame(() => { paused = true; });
      if (paused) break;
    }
    assert.equal(steps, 3, 'never steps past the limit');
    assert.ok(paused);
    assert.equal(dataset.avbdCaptureReady, '1');
    assert.deepEqual(events, ['avbd-capture-ready']);
    hold.afterFrame(() => assert.fail('signals once'));
    const run = captureStepper('?capture=canvas&captureSteps=2&captureHold=0')!;
    let runPaused = false;
    for (let i = 0; i < 5; i++) { assert.ok(run.canStep()); run.stepped(); run.afterFrame(() => { runPaused = true; }); }
    assert.equal(runPaused, false, 'a loop keeps running after its ready point');
  } finally {
    Object.assign(g, saved);
  }
  // The viewers use the hook only through optional chaining, so an ordinary visit takes none of its branches
  for (const f of ['src/app3d/main.ts', 'src/app2d/main.ts']) {
    const source = read(f);
    assert.match(source, /const capture = captureStepper\(location\.search\);/);
    assert.doesNotMatch(source, /\bcapture(\.(?!ts\b)|!\.|\()/, `${f}: every use is capture?.`);
    assert.equal([...source.matchAll(/\bcapture\?\./g)].length, 3, `${f}: canStep, stepped and afterFrame`);
  }
});

test('the gallery shows a capture only when the manifest matches the current recipe, else the marked illustration', () => {
  const recipe = { url: './basic.html', ready: { waitMs: 4000 }, output: 'still', size: [960, 540], dpr: 1, target: 'canvas' } as const;
  const entry = { id: 'basic-world', thumb: 'basic-world.svg', capture: { ...recipe, size: [960, 540] as [number, number] } };
  // canonical JSON and the hash ignore key order and change with any setting
  assert.equal(canonicalJson({ b: 1, a: [{ d: 2, c: 3 }] }), '{"a":[{"c":3,"d":2}],"b":1}');
  assert.equal(recipeHash(entry.capture), recipeHash({ target: 'canvas', dpr: 1, size: [960, 540], output: 'still', ready: { waitMs: 4000 }, url: './basic.html' }));
  assert.notEqual(recipeHash(entry.capture), recipeHash({ ...entry.capture, ready: { waitMs: 4001 } }));
  assert.match(recipeHash(entry.capture), /^[0-9a-f]{14}$/);
  const record = { recipeHash: recipeHash(entry.capture), still: 'basic-world.webp', loop: 'basic-world.webm', width: 960, height: 540, commit: 'abc', adapter: 'nvidia blackwell', browser: 'Chrome/140', date: '2026-12-04T10:00:00.000Z' };
  const match = resolveThumb(entry, parseManifest({ version: 1, captures: { 'basic-world': record } }));
  assert.deepEqual(match, { kind: 'capture', status: 'match', still: '/gallery/captures/basic-world.webp', loop: '/gallery/captures/basic-world.webm', caption: 'Captured from the demo 2026-12-04 on nvidia blackwell' });
  const stale = resolveThumb(entry, parseManifest({ version: 1, captures: { 'basic-world': { ...record, recipeHash: '00000000000000' } } }));
  assert.deepEqual(stale, { kind: 'illustration', status: 'stale', src: '/gallery/basic-world.svg' });
  assert.deepEqual(resolveThumb(entry, EMPTY_MANIFEST), { kind: 'illustration', status: 'missing', src: '/gallery/basic-world.svg' });
  assert.deepEqual(resolveThumb({ ...entry, capture: undefined }, parseManifest({ version: 1, captures: { 'basic-world': record } })), { kind: 'illustration', status: 'no-recipe', src: '/gallery/basic-world.svg' });
  // Untrusted manifests: only plain file names in the captures folder, version 1, complete records
  for (const bad of ['../x.webp', 'https://evil.example/x.webp', '/x.webp', 'x.svg', 'X Y.webp']) {
    assert.deepEqual(parseManifest({ version: 1, captures: { a: { ...record, still: bad } } }).captures, {}, bad);
  }
  assert.deepEqual(parseManifest({ version: 1, captures: { a: { ...record, loop: 'javascript:1' } } }).captures, {});
  assert.deepEqual(parseManifest({ version: 2, captures: { a: record } }).captures, {});
  assert.deepEqual(parseManifest(null), EMPTY_MANIFEST);
  assert.deepEqual(parseManifest({ version: 1, captures: { a: { ...record, width: 'wide' } } }).captures, {});
  // The committed manifest parses losslessly and names files that exist
  const committed = JSON.parse(read('public/gallery/captures/manifest.json'));
  assert.deepEqual(parseManifest(committed), committed);
  for (const [id, r] of Object.entries(parseManifest(committed).captures)) {
    assert.ok(byId(id), `manifest entry ${id} is a catalog entry`);
    for (const f of [r.still, r.loop].filter(Boolean)) assert.ok(existsSync(new URL(`public/gallery/captures/${f}`, root)), f!);
  }
  // The page labels what it shows, plays loops only on hover or focus and never with reduced motion
  const main = read('src/gallery/main.ts');
  assert.match(main, /'Illustration'/);
  assert.match(main, /'Captured'/);
  assert.match(main, /prefers-reduced-motion: reduce/);
  assert.match(main, /if \(!reducedMotion\.matches\) void video\.play\(\)/);
  assert.match(main, /muted: '', loop: '', playsinline: '', preload: 'none'/);
  assert.match(read('src/gallery/gallery.css'), /@media \(prefers-reduced-motion: reduce\) \{[^@]*?\.thumb video \{ display: none; \}/);
});

test('the capture tool refuses software renderers, parses its options, and is not wired into checks or CI', () => {
  const hw = (description: string, webgl = 'ANGLE (NVIDIA, NVIDIA GeForce RTX 5080 (0x00002C02) Direct3D11 vs_5_0 ps_5_0, D3D11)'): AdapterProbe => ({
    webgpu: { vendor: 'nvidia', architecture: 'blackwell', device: '', description, isFallbackAdapter: false }, webgl: { vendor: 'Google Inc. (NVIDIA)', renderer: webgl }, system: ['NVIDIA', 'NVIDIA GeForce RTX 5080'],
  });
  assert.equal(hardwareRefusal(hw('NVIDIA GeForce RTX 5080')), null);
  assert.equal(hardwareRefusal({ webgpu: { vendor: 'apple', architecture: 'metal-3', device: '', description: '', isFallbackAdapter: false }, webgl: { vendor: 'Google Inc. (Apple)', renderer: 'ANGLE (Apple, ANGLE Metal Renderer: Apple M4 Max, Unspecified Version)' }, system: ['Apple', 'Apple M4 Max'] }), null);
  assert.equal(hardwareRefusal(hw('Warped Tour GPU (not a renderer name)')), null, 'a word containing "warp" is not WARP');
  const software: [string, AdapterProbe][] = [
    ['SwiftShader', hw('', 'ANGLE (Google, Vulkan 1.3.0 (SwiftShader Device (Subzero) (0x0000C0DE)), SwiftShader driver)')],
    ['SwiftShader', { ...hw(''), webgpu: { vendor: 'google', architecture: 'swiftshader', device: '', description: 'SwiftShader Device (Subzero)', isFallbackAdapter: false } }],
    ['llvmpipe', hw('llvmpipe (LLVM 15.0.7, 256 bits)')],
    ['softpipe', hw('softpipe')],
    ['lavapipe', hw('', 'ANGLE (Mesa, lavapipe, Vulkan)')],
    ['Microsoft Basic Render Driver', { ...hw('NVIDIA'), system: ['Microsoft', 'Microsoft Basic Render Driver'] }],
    ['WARP', hw('', 'ANGLE (Microsoft, Microsoft WARP (0x0000008C) Direct3D11, D3D11-10.0)')],
    ['fallback', { ...hw('NVIDIA GeForce RTX 5080'), webgpu: { ...hw('').webgpu!, isFallbackAdapter: true } }],
    ['no WebGPU adapter', { webgpu: null, webgl: null, system: [] }],
  ];
  for (const [name, probe] of software) {
    const reason = hardwareRefusal(probe);
    assert.ok(reason, `${name} must be refused`);
    if (!['fallback', 'no WebGPU adapter'].includes(name)) assert.match(reason, new RegExp(name.split(' ')[0], 'i'));
  }
  assert.equal(softwareRendererReason([]), 'the browser reported no GPU adapter description');
  assert.match(adapterLabel(hw('NVIDIA GeForce RTX 5080')), /^nvidia blackwell \(NVIDIA GeForce RTX 5080\)$/);
  // Options and jobs
  const args = parseArgs(['--base', 'http://127.0.0.1:5317', '--only', 'basic-world,fig1-brick-ring', '--timeout', '60', '--headless']);
  assert.deepEqual([args.base, args.only, args.timeoutS, args.headless, args.list], ['http://127.0.0.1:5317', ['basic-world', 'fig1-brick-ring'], 60, true, false]);
  assert.throws(() => parseArgs(['--base', 'file:///etc']), /http/);
  assert.throws(() => parseArgs(['--timeout', '0']), /timeout/);
  assert.throws(() => parseArgs(['--base']), /needs a value/);
  assert.throws(() => parseArgs(['--fast']), /unknown option/);
  assert.equal(selectJobs(null).length, ENTRIES.filter(e => e.capture).length);
  assert.throws(() => selectJobs(['pose-playback']), /no.*recipe|capture recipe/);
  assert.ok(defaultChromePaths('win32', { PROGRAMFILES: 'C:\\Program Files' }).some(p => /chrome\.exe$/.test(p)));
  assert.ok(defaultChromePaths('darwin', {})[0].endsWith('Google Chrome'));
  assert.deepEqual(Object.keys(mergeManifest({ version: 1, captures: { b: {} as never } }, { a: {} as never }).captures), ['a', 'b']);
  // The tool checks the adapter before capturing anything, and nothing runs it automatically
  const tool = read('tools/capture-gallery.ts');
  assert.ok(tool.indexOf('= hardwareRefusal(probe)') > 0 && tool.indexOf('= hardwareRefusal(probe)') < tool.indexOf('const page = await openTab('), 'refusal comes before the first capture');
  assert.match(tool, /if \(refusal\) throw new Error/);
  assert.doesNotMatch(tool, /from ['"](playwright|puppeteer)/);
  assert.doesNotMatch(JSON.stringify(JSON.parse(read('package.json')).scripts), /capture-gallery/);
  assert.ok(!existsSync(new URL('.github/', root)) || !readdirSync(new URL('.github/', root), { recursive: true }).some(f => String(f).endsWith('.yml') && read(`.github/${f}`).includes('capture-gallery')));
});
