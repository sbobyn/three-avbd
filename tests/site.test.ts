// The public site pages (STE-3693): home (index.html), docs.html, project.html, the shared
// navigation they have with the gallery, the old-root redirect to the playground, and the
// feature and roadmap data modules. Links of every built page are checked in gallery.test.ts.

import assert from 'node:assert/strict';
import { existsSync, readdirSync, readFileSync } from 'node:fs';
import { test } from 'node:test';
import { formatDate } from '../src/site/dom.ts';
import { FEATURE_GROUPS, FEATURES, type FeatureStatus } from '../src/site/features.ts';
import { legacyPlaygroundUrl, PLAYGROUND_PARAMS, PLAYGROUND_PATH } from '../src/site/legacy-redirect.ts';
import { IN_DEVELOPMENT, lastUpdated, UPCOMING, UPDATE_LOG } from '../src/site/roadmap.ts';

const root = new URL('../', import.meta.url);
const read = (path: string) => readFileSync(new URL(path, root), 'utf8');
const SITE_PAGES = ['index.html', 'docs.html', 'project.html', 'examples/index.html'];
const DOCS = 'https://github.com/sbobyn/three-avbd/blob/main/';
const ISO_DATE = /^\d{4}-\d{2}-\d{2}$/;

test('old root links to the playground go to /playground.html with their query and hash', () => {
  assert.equal(PLAYGROUND_PATH, '/playground.html');
  assert.equal(legacyPlaygroundUrl('?scene=Pyramid', ''), '/playground.html?scene=Pyramid');
  assert.equal(legacyPlaygroundUrl('?scene=Brick%20Ring%20(28k)&backend=gpu', '#x'), '/playground.html?scene=Brick%20Ring%20(28k)&backend=gpu#x');
  assert.equal(legacyPlaygroundUrl('?paused', ''), '/playground.html?paused', 'a bare flag counts');
  assert.equal(legacyPlaygroundUrl('?shadows=0&ao=0', ''), '/playground.html?shadows=0&ao=0');
  assert.equal(legacyPlaygroundUrl('?utm=x&scene=Stack', '#top'), '/playground.html?utm=x&scene=Stack#top', 'other parameters are kept');
  // The home page itself stays: no query, unrelated parameters, or only a hash (its own section anchors)
  assert.equal(legacyPlaygroundUrl('', ''), null);
  assert.equal(legacyPlaygroundUrl('?', ''), null);
  assert.equal(legacyPlaygroundUrl('?q=bridge', ''), null);
  assert.equal(legacyPlaygroundUrl('', '#features'), null);
  assert.equal(legacyPlaygroundUrl('?Scene=Pyramid', ''), null, 'parameter names are case-sensitive, as the playground reads them');
});

test('the redirect knows every parameter the playground reads, and the home page runs it first', () => {
  const read3d = new Set([...read('src/app3d/main.ts').matchAll(/url\.searchParams\.(?:get|has)\('([^']+)'\)/g)].map(m => m[1]));
  assert.deepEqual([...PLAYGROUND_PARAMS].sort(), [...read3d].sort());
  const home = read('src/site/home.ts');
  assert.match(home, /const moved = legacyPlaygroundUrl\(location\.search, location\.hash\);\s*if \(moved\) \{\s*location\.replace\(moved\);\s*\} else \{/);
  // The playground page is the old root page, moved: its own script, card and gallery link
  const playground = read('playground.html');
  assert.match(playground, /<script type="module" src="\/src\/app3d\/main\.ts"><\/script>/);
  assert.match(playground, /<title>3D physics playground · three-avbd<\/title>/);
  assert.doesNotMatch(read('index.html'), /app3d/);
  assert.match(read('src/ui/scene-menu.ts'), /'3d': '\/playground\.html'/, 'the 2D demo menu opens 3D scenes on the playground');
});

test('site pages share one navigation bar and footer, mark the current page, and keep their landmarks', () => {
  const navOf = (html: string) => /<nav class="site-nav" aria-label="Site">[\s\S]*?<\/nav>/.exec(html)?.[0];
  const footOf = (html: string) => /<footer class="site-foot">[\s\S]*?<\/footer>/.exec(html)?.[0];
  const current: Record<string, string> = { 'index.html': '/', 'docs.html': '/docs.html', 'project.html': '/project.html', 'examples/index.html': '/examples/' };
  const navs = SITE_PAGES.map(p => navOf(read(p)));
  const foots = SITE_PAGES.map(p => footOf(read(p)));
  for (const [i, page] of SITE_PAGES.entries()) {
    const nav = navs[i];
    assert.ok(nav && foots[i], `${page} has the shared navigation and footer`);
    const marked = [...nav.matchAll(/<a [^>]*href="([^"]+)"[^>]*aria-current="page"/g)].map(m => m[1]);
    assert.deepEqual(marked, [current[page]], `${page} marks itself in the navigation`);
    const html = read(page);
    assert.match(html, /<html lang="en">/, page);
    assert.match(html, /<meta name="viewport" content="width=device-width, initial-scale=1" \/>/, page);
    assert.match(html, /<a class="skip" href="#(main|results)">/, page);
    assert.equal([...html.matchAll(/<main\b/g)].length, 1, `${page} has one main landmark`);
    for (const img of html.matchAll(/<img\b[^>]*>/g)) assert.match(img[0], /\salt="[^"]*"/, `${page}: ${img[0]}`);
    assert.match(html, /<link rel="stylesheet" href="\/src\/site\/site\.css" \/>/, page);
    assert.doesNotMatch(html, /fonts\.googleapis|<script[^>]+src="https?:|analytics|gtag/i, `${page} loads nothing from elsewhere`);
  }
  const plain = (s: string) => s.replace(/ aria-current="page"/g, '');
  assert.equal(new Set(navs.map(n => plain(n!))).size, 1, 'one navigation bar');
  assert.equal(new Set(foots.map(f => f!)).size, 1, 'one footer');
  assert.match(navs[0]!, /href="https:\/\/github\.com\/sbobyn\/three-avbd">GitHub</);
  for (const label of ['Demo gallery', 'Docs', 'Project']) assert.match(navs[0]!, new RegExp(`>${label}</a>`));
});

test('site pages load only site code: no solver, Three.js, Rapier or GPU request', () => {
  const scripts = (page: string) => [...read(page).matchAll(/<script[^>]*src="([^"]+)"/g)].map(m => m[1]);
  assert.deepEqual(scripts('index.html'), ['/src/site/home.ts']);
  assert.deepEqual(scripts('project.html'), ['/src/site/project.ts']);
  assert.deepEqual(scripts('docs.html'), []);
  for (const file of readdirSync(new URL('src/site/', root)).filter(f => f.endsWith('.ts'))) {
    const source = read(`src/site/${file}`);
    const imports = [...source.matchAll(/^import [^'"]*['"]([^'"]+)['"]/gm)].map(m => m[1]);
    assert.ok(imports.every(i => /^\.\/[\w-]+\.ts$/.test(i)), `${file} imports ${imports}`);
    assert.doesNotMatch(source, /navigator\.gpu|requestAdapter|import\(|innerHTML|localStorage|fetch\(/, file);
  }
  for (const file of ['features.ts', 'roadmap.ts', 'legacy-redirect.ts']) assert.doesNotMatch(read(`src/site/${file}`), /^import /m, `${file} is plain data`);
});

test('the feature list is well formed, grouped, sourced and honest about what is missing', () => {
  const statuses: FeatureStatus[] = ['available', 'experimental', 'unsupported'];
  assert.deepEqual(FEATURE_GROUPS.map(g => g.status), statuses);
  assert.equal(new Set(FEATURES.map(f => f.title)).size, FEATURES.length, 'unique titles');
  for (const s of statuses) assert.ok(FEATURES.some(f => f.status === s), `empty group ${s}`);
  for (const f of FEATURES) {
    assert.ok(statuses.includes(f.status), f.title);
    assert.ok(f.title.length > 3 && f.title.length <= 60, `${f.title}: title length`);
    assert.ok(f.detail.length > 20 && f.detail.length <= 160 && /[.]$/.test(f.detail), `${f.title}: one sentence`);
    if (f.doc) {
      assert.ok(f.doc.startsWith(DOCS), `${f.title}: ${f.doc}`);
      assert.ok(existsSync(new URL(f.doc.slice(DOCS.length).replace(/#.*$/, ''), root)), `${f.title}: missing ${f.doc}`);
    }
    // No performance numbers here: those need a dated, device-named measurement
    assert.doesNotMatch(`${f.title} ${f.detail}`, /\d\s*(ms|fps|k\b|×|x faster)|faster|fastest|blazing|best|powerful|seamless/i, f.title);
    assert.doesNotMatch(`${f.title} ${f.detail}`, /@/, 'no addresses');
  }
  const titles = (s: FeatureStatus) => FEATURES.filter(f => f.status === s).map(f => f.title).join(' | ');
  for (const word of [/SDF/, /Particles/, /targets/]) assert.match(titles('experimental'), word);
  for (const word of [/CPU or WebGL/, /sleeping/, /hinge/, /capsule/, /continuous collision/]) assert.match(titles('unsupported'), word);
  // Tied to the capability flags: when one of these becomes true, move its line out of "Not supported"
  const caps = read('src/lib/capabilities.ts');
  assert.match(caps, /readonly nativeSleeping: false;/);
  assert.match(caps, /readonly capsules: false;/);
  assert.match(caps, /readonly compounds: false;/);
  assert.match(titles('unsupported'), /compound/);
  // The gallery's experimental entries are the SDF ones, which the list marks experimental too
  assert.match(read('src/gallery/catalog.ts'), /id: 'sdf-playground'[^\n]*experimental: true/);
});

test('the roadmap data is well formed, dated and newest first', () => {
  assert.match(lastUpdated, ISO_DATE);
  assert.ok(UPDATE_LOG.length >= 5);
  const prs = UPDATE_LOG.flatMap(e => e.prs);
  assert.equal(new Set(prs).size, prs.length, 'each pull request appears once');
  assert.ok(prs.every(n => Number.isSafeInteger(n) && n > 0));
  for (const [i, e] of UPDATE_LOG.entries()) {
    assert.match(e.date, ISO_DATE, e.title);
    assert.ok(!Number.isNaN(Date.parse(`${e.date}T00:00:00Z`)), e.date);
    if (i) assert.ok(e.date <= UPDATE_LOG[i - 1].date, `${e.title} is out of order`);
    assert.ok(e.title.length > 3 && e.detail.length > 20, e.title);
  }
  assert.ok(lastUpdated >= UPDATE_LOG[0].date, 'lastUpdated is not older than the newest entry');
  for (const list of [IN_DEVELOPMENT, UPCOMING]) {
    assert.ok(list.length > 0);
    assert.equal(new Set(list.map(i => i.title)).size, list.length);
    for (const item of list) assert.ok(item.title.length > 3 && item.detail.length > 20 && /[.]$/.test(item.detail), item.title);
  }
  for (const item of [...UPDATE_LOG, ...IN_DEVELOPMENT, ...UPCOMING]) {
    assert.doesNotMatch(`${item.title} ${item.detail}`, /@|\b(amazing|blazing|powerful|seamless|revolutionary|best-in-class)\b/i, item.title);
  }
  assert.equal(formatDate('2026-12-03'), '3 December 2026');
  assert.equal(formatDate('2026-11-02'), '2 November 2026');
});

test('in development and upcoming list technical work only: no future features, demos or simulation types', () => {
  // Owner's rule (STE-3693): the project page names no planned big feature, demo or new simulation type
  const DENYLIST = /cloth|soft[\s-]*bod|flesh|muscle|hair|vehicle|car\b|destruction|fractur|character|ragdoll|demo|showcase/i;
  for (const item of [...IN_DEVELOPMENT, ...UPCOMING]) assert.doesNotMatch(`${item.title} ${item.detail}`, DENYLIST, item.title);
  // The rule is checked against the words it is meant to catch
  for (const bad of ['Cloth simulation', 'soft bodies', 'Soft-body', 'Flesh and muscle', 'Hair strands', 'Vehicles', 'Destruction kit', 'Characters', 'a showcase demo']) {
    assert.match(bad, DENYLIST, bad);
  }
  // The page's static text adds nothing to those lists
  const main = /<main[\s\S]*<\/main>/.exec(read('project.html'))![0];
  assert.doesNotMatch(main, DENYLIST);
});

test('the home page says it needs WebGPU, offers no unreleased install, and credits both papers', () => {
  const html = read('index.html');
  assert.match(html, /<strong>Requires WebGPU\.<\/strong>/);
  assert.match(html, /no CPU or WebGL fallback/);
  // npm has 0.3.0; main is unpublished 0.4.0, so no registry install command is offered
  assert.doesNotMatch(html, /npm (i|install) three-avbd|pnpm add three-avbd|yarn add three-avbd/);
  assert.match(html, /The npm registry’s latest is 0\.3\.0/);
  assert.match(html, /version 0\.4\.0 and is not published/);
  assert.equal(JSON.parse(read('package.json')).version, '0.4.0');
  assert.match(html, /git clone https:\/\/github\.com\/sbobyn\/three-avbd\.git\ncd three-avbd\npnpm install --frozen-lockfile\npnpm dev/);
  assert.ok(read('README.md').includes('git clone https://github.com/sbobyn/three-avbd.git\ncd three-avbd\npnpm install --frozen-lockfile\npnpm dev'), 'the snippet is the README\'s');
  assert.match(html, /https:\/\/doi\.org\/10\.1145\/3731195/);
  assert.match(html, /Chris Giles, Elie Diaz and Cem Yuksel/);
  assert.match(html, /<cite>Vertex Block Descent<\/cite>/);
  // Demos shown by link and existing illustration, never a live simulation on the home page
  for (const m of html.matchAll(/<img src="\/gallery\/([^"]+)"/g)) assert.ok(existsSync(new URL(`public/gallery/${m[1]}`, root)), m[1]);
  assert.doesNotMatch(html, /<canvas/);
  assert.doesNotMatch(html, /@[a-z0-9-]+\.[a-z]/i, 'no addresses');
});
