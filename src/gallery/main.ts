// The examples gallery page (examples/index.html). Static: it renders ./catalog.ts by section and filters it;
// it never imports the solver, Three.js or Rapier and never requests a GPU device. Thumbnails are captures from
// the demos themselves when the capture manifest (./capture.ts) has one for the entry's current recipe, and the
// labelled illustration otherwise.

import { type Entry, ENTRIES, FEATURED, HEAVY_NOTE, type Kind, KIND_LABELS, paperLabel, REQUIREMENT_LABELS, SECTIONS, type Solver, SOLVER_LABELS, sourceUrl } from './catalog.ts';
import { CAPTURE_DIR, type CaptureManifest, EMPTY_MANIFEST, MANIFEST_FILE, parseManifest, resolveThumb } from './capture.ts';
import { DIMENSIONS, filterEntries, type Filters, formatFilters, isFiltered, matchedItems, NO_FILTERS, parseFilters } from './filter.ts';
import { FILTERS_KEY, sectionEntries } from './nav.ts';
import './gallery.css';

let filters: Filters = parseFilters(location.search);
let manifest: CaptureManifest = EMPTY_MANIFEST;
const reducedMotion = matchMedia('(prefers-reduced-motion: reduce)');

function el<K extends keyof HTMLElementTagNameMap>(tag: K, attrs: Record<string, string> = {}, ...children: (Node | string | null | undefined)[]) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, v);
  for (const c of children) if (c !== null && c !== undefined) node.append(c);
  return node;
}

function thumb(e: Entry, size: 'card' | 'feature') {
  const t = resolveThumb(e, manifest);
  // Feature tiles are links named by their text; their picture is decorative there
  const alt = size === 'feature' ? '' : e.thumbAlt;
  if (t.kind === 'illustration') {
    return el('figure', { class: `thumb thumb-${size}` },
      el('img', { src: t.src, alt, width: '320', height: '180', loading: 'lazy', decoding: 'async' }),
      el('figcaption', { class: 'thumb-label' }, e.thumb === 'pending.svg' ? 'No picture yet' : 'Illustration'));
  }
  const fig = el('figure', { class: `thumb thumb-${size} captured`, title: t.caption },
    el('img', { src: t.still, alt: size === 'feature' ? '' : `${e.title}: captured from the demo`, width: '320', height: '180', loading: 'lazy', decoding: 'async' }));
  if (t.loop) {
    // Muted loop over its still; plays only while the card is hovered or focused, never with reduced motion
    const video = el('video', { muted: '', loop: '', playsinline: '', preload: 'none', 'aria-hidden': 'true', tabindex: '-1', poster: t.still }) as HTMLVideoElement;
    video.muted = true;
    video.append(el('source', { src: t.loop, type: t.loop.endsWith('.mp4') ? 'video/mp4' : 'video/webm' }));
    fig.append(video);
    fig.dataset.loop = '';
  }
  fig.append(el('figcaption', { class: 'thumb-label' }, 'Captured'));
  return fig;
}

/** Start and stop a card's loop with hover and keyboard focus anywhere in the card. */
function wireLoop(root: HTMLElement) {
  const video = root.querySelector<HTMLVideoElement>('figure[data-loop] video');
  if (!video) return;
  const play = () => { if (!reducedMotion.matches) void video.play().catch(() => { /* autoplay refused: the still stays */ }); };
  const stop = () => { video.pause(); };
  root.addEventListener('mouseenter', play);
  root.addEventListener('mouseleave', stop);
  root.addEventListener('focusin', play);
  root.addEventListener('focusout', e => { if (!root.contains(e.relatedTarget as Node | null)) stop(); });
}

function badges(e: Entry) {
  const list = el('ul', { class: 'badges', 'aria-label': 'Details' });
  const add = (text: string, cls: string) => list.append(el('li', { class: `badge ${cls}` }, text));
  add(KIND_LABELS[e.kind], `kind-${e.kind}`);
  if (e.diagnostic) add('Diagnostic', 'kind-diagnostic');
  if (e.command) add('Command', 'kind-command');
  if (e.experimental) add('Experimental', 'experimental');
  if (e.dimension) add(e.dimension, 'plain');
  if (e.paper) add(`${paperLabel(e.paper)}${e.paper.note ? ` (${e.paper.note})` : ''}`, 'paper');
  if (e.solvers.includes('rapier')) add('Rapier + three-avbd', 'engine-rapier');
  if (e.solvers.includes('vbd')) add('AVBD / VBD switch', 'plain');
  add(REQUIREMENT_LABELS[e.requires], 'plain');
  return list;
}

function card(e: Entry) {
  const hits = matchedItems(e, filters.query);
  const body = el('div', { class: 'card-body' },
    el('h3', { id: `t-${e.id}` }, e.href ? el('a', { href: e.pair?.rapier ?? e.href, class: 'card-link' }, e.title) : e.title),
    badges(e),
    el('p', { class: 'desc' }, e.description));
  if (e.pair) {
    body.append(el('div', { class: 'pair', role: 'group', 'aria-label': 'Open one engine' },
      el('a', { class: 'btn primary', href: e.pair.rapier }, el('span', { class: 'step' }, '1'), 'Rapier first'),
      el('a', { class: 'btn', href: e.pair.avbd }, el('span', { class: 'step' }, '2'), 'AVBD counterpart')));
  } else if (e.command) {
    body.append(el('p', { class: 'command' }, el('code', {}, e.command)));
  }
  if (e.items?.length) {
    const wrap = el('div', { class: 'items' });
    wrap.append(el('p', { class: 'items-hint' }, e.pick ?? (e.items.length === 1 ? 'Opens directly:' : `${e.items.length} scenes, each opens directly:`)));
    const list = el('ul', { class: 'chips' });
    for (const i of e.items) {
      const cls = `chip${hits.has(i.label) ? ' hit' : ''}`;
      const mark = i.heavy ? el('span', { class: 'heavy' }, 'heavy') : null;
      const fig = i.figure && i.figure !== e.paper?.figure ? el('span', { class: 'fig' }, i.figure) : null;
      list.append(el('li', {}, i.href ? el('a', { class: cls, href: i.href }, i.label, fig, mark) : el('span', { class: `${cls} static` }, i.label)));
    }
    wrap.append(list);
    if (e.items.some(i => i.heavy)) wrap.append(el('p', { class: 'items-hint' }, HEAVY_NOTE));
    body.append(wrap);
  }
  if (e.limits) body.append(el('details', { class: 'limits' }, el('summary', {}, 'Limits'), el('p', {}, e.limits)));
  const foot = el('p', { class: 'foot' });
  if (e.href && !e.pair) foot.append(el('a', { class: 'open', href: e.href }, 'Open', el('span', { 'aria-hidden': 'true' }, ' →')));
  for (const l of e.links ?? []) foot.append(el('a', l.note ? { href: l.href, title: l.note } : { href: l.href }, l.label));
  if (e.source) foot.append(el('a', { class: 'muted', href: sourceUrl(e.source) }, 'Source'));
  body.append(foot);
  const article = el('article', { class: `card${e.diagnostic ? ' diagnostic' : ''}`, 'aria-labelledby': `t-${e.id}`, id: e.id }, thumb(e, 'card'), body);
  wireLoop(article);
  return article;
}

function featured() {
  const row = el('ol', { class: 'featured' });
  for (const f of FEATURED) {
    const e = ENTRIES.find(x => x.id === f.id)!;
    const link = el('a', { class: 'feature', href: e.pair?.rapier ?? e.href ?? `#${e.id}` },
      thumb(e, 'feature'), el('span', { class: 'why' }, f.why), el('span', { class: 'feature-title' }, e.title));
    wireLoop(link);
    row.append(el('li', {}, link));
  }
  return el('section', { class: 'start', 'aria-labelledby': 'start-h' }, el('h2', { id: 'start-h' }, 'Start here'), row);
}

type FilterKey = 'section' | 'solver' | 'kind' | 'dimension';
/** A row of toggle buttons for one filter; pressing the active one turns it off. */
function chipRow<K extends FilterKey>(key: K, label: string, options: [NonNullable<Filters[K]>, string][]) {
  const row = el('div', { class: 'filter-row', role: 'group', 'aria-label': label }, el('span', { class: 'filter-label', 'aria-hidden': 'true' }, label));
  for (const [value, text] of [[null, 'All'], ...options] as [Filters[K], string][]) {
    const b = el('button', { type: 'button', class: 'fchip', 'data-key': key, 'data-value': value ?? '' }, text);
    b.addEventListener('click', () => update({ [key]: value === null || filters[key] === value ? null : value } as Partial<Filters>));
    row.append(b);
  }
  return row;
}

const results = document.getElementById('results')!;
const toolbar = document.getElementById('filters')!;
const filterRows = document.getElementById('filter-rows')!;
const count = document.getElementById('count')!;
const search = document.getElementById('search') as HTMLInputElement;
const clear = document.getElementById('clear') as HTMLButtonElement;
const start = document.getElementById('start')!;

/** Remembered for the demo pages' "Demo gallery" link (nav.ts backHref), so it returns to the same view. */
function remember() {
  try { sessionStorage.setItem(FILTERS_KEY, formatFilters(filters)); } catch { /* storage blocked: the link still opens the gallery */ }
}

function update(next: Partial<Filters>) {
  filters = { ...filters, ...next };
  history.replaceState(null, '', location.pathname + formatFilters(filters) + location.hash);
  remember();
  render();
}

function buildToolbar() {
  filterRows.replaceChildren(
    chipRow('section', 'Section', SECTIONS.map((s): [typeof s.id, string] => [s.id, s.title])),
    chipRow('solver', 'Solver', (Object.keys(SOLVER_LABELS) as Solver[]).map((s): [Solver, string] => [s, SOLVER_LABELS[s]])),
    chipRow('kind', 'Type', (Object.keys(KIND_LABELS) as Kind[]).map((k): [Kind, string] => [k, KIND_LABELS[k]])),
    chipRow('dimension', 'Dimension', DIMENSIONS.map((d): [typeof d, string] => [d, d])),
  );
}

function render() {
  for (const b of filterRows.querySelectorAll<HTMLButtonElement>('button.fchip')) {
    const current = filters[b.dataset.key as FilterKey] ?? '';
    b.setAttribute('aria-pressed', String(current === b.dataset.value));
  }
  if (search.value !== filters.query) search.value = filters.query;
  const shown = new Set(filterEntries(ENTRIES, filters));
  const active = isFiltered(filters);
  clear.hidden = !active;
  start.replaceChildren(featured());
  start.hidden = active;
  count.textContent = active ? `${shown.size} of ${ENTRIES.length} entries` : `${ENTRIES.length} entries`;
  results.replaceChildren();
  if (!shown.size) {
    const reset = el('button', { type: 'button', class: 'btn primary' }, 'Clear filters');
    reset.addEventListener('click', () => { update(NO_FILTERS); search.focus(); });
    results.append(el('div', { class: 'empty' },
      el('p', {}, 'Nothing matches ', el('strong', {}, filters.query.trim() ? `“${filters.query.trim()}”` : 'these filters'), '.'),
      el('p', { class: 'muted' }, 'Try a scene name such as “bridge” or “torus”, or clear the filters.'), reset));
    return;
  }
  for (const s of SECTIONS) {
    const members = sectionEntries(s.id).filter(e => shown.has(e));
    if (!members.length) continue;
    const showpieces = members.filter(e => !e.diagnostic), tools = members.filter(e => e.diagnostic);
    const section = el('section', { class: 'group', 'aria-labelledby': `g-${s.id}`, id: `section-${s.id}` },
      el('header', { class: 'group-head' }, el('h2', { id: `g-${s.id}` }, s.title), el('p', {}, s.blurb)));
    if (showpieces.length) section.append(el('div', { class: 'grid' }, ...showpieces.map(card)));
    if (tools.length) {
      section.append(el('h3', { class: 'tools-head', id: `g-${s.id}-tools` }, 'Diagnostic tools'),
        el('div', { class: 'grid tools', 'aria-labelledby': `g-${s.id}-tools`, role: 'group' }, ...tools.map(card)));
    }
    results.append(section);
  }
}

/** Arriving from a demo's "Demo gallery" link (#entry-id): bring that card back into view once it exists. */
function revealHash() {
  const id = decodeURIComponent(location.hash.slice(1));
  const target = id ? document.getElementById(id) : null;
  if (target) target.scrollIntoView({ block: 'start' });
}

async function loadCaptures() {
  try {
    const response = await fetch(`/${CAPTURE_DIR}/${MANIFEST_FILE}`, { cache: 'no-cache' });
    if (!response.ok) return;
    manifest = parseManifest(await response.json());
    if (Object.keys(manifest.captures).length) render();
  } catch { /* no manifest: illustrations stay */ }
}

buildToolbar();
search.addEventListener('input', () => update({ query: search.value }));
search.addEventListener('keydown', e => { if (e.key === 'Escape' && search.value) { e.preventDefault(); update({ query: '' }); } });
clear.addEventListener('click', () => { update(NO_FILTERS); search.focus(); });
document.addEventListener('keydown', e => {
  const typing = e.target instanceof HTMLInputElement || e.target instanceof HTMLTextAreaElement;
  if (e.key === '/' && !typing && !e.metaKey && !e.ctrlKey) { e.preventDefault(); search.focus(); }
});
toolbar.hidden = false;
filterRows.hidden = false;
remember();
render();
revealHash();
void loadCaptures();
