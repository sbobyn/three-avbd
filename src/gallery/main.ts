// The examples gallery page (examples/index.html). Static: it renders ./catalog.ts and filters it;
// it never imports the solver, Three.js or Rapier and never requests a GPU device.

import { ENGINE_LABELS, type Engine, type Entry, FEATURED, LISTED, GROUPS, type GroupId, HEAVY_NOTE, type Kind, KIND_LABELS, REQUIREMENT_LABELS, sourceUrl } from './catalog.ts';
import { filterEntries, type Filters, formatFilters, isFiltered, matchedItems, NO_FILTERS, parseFilters, searchFilters } from './filter.ts';
import { initTrace } from './trace.ts';
import { mountCargo } from './cargo.ts';
import './gallery.css';

mountCargo(document.getElementById('cargo-preview')!);

const THUMBS = '/captures/';
let filters: Filters = parseFilters(location.search);

function el<K extends keyof HTMLElementTagNameMap>(tag: K, attrs: Record<string, string> = {}, ...children: (Node | string | null | undefined)[]) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, v);
  for (const c of children) if (c !== null && c !== undefined) node.append(c);
  return node;
}

function thumb(e: Entry, size: 'card' | 'feature', eager = false) {
  if (e.thumbKind !== 'capture') return null;
  const img = el('img', { alt: '', width: '720', height: '405',
    loading: eager ? 'eager' : 'lazy', decoding: 'async', src: THUMBS + e.id + '.webp' });
  const href = e.pair?.rapier ?? e.href;
  return el('figure', { class: `thumb thumb-${size}` },
    size === 'card' && href ? el('a', { href, 'aria-label': e.title, tabindex: '-1' }, img) : img);
}

function badges(e: Entry) {
  const list = el('ul', { class: 'badges', 'aria-label': 'Details' });
  const add = (text: string, cls: string) => list.append(el('li', { class: `badge ${cls}` }, text));
  add(KIND_LABELS[e.kind], `kind-${e.kind}`);
  if (e.experimental) add('Experimental', 'experimental');
  if (e.dimension) add(e.dimension, 'plain');
  if (e.engines.includes('rapier')) add('Rapier + three-avbd', 'engine-rapier');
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
    wrap.append(el('p', { class: 'items-hint' }, e.pick ?? `${e.items.length} scenes, each opens directly:`));
    const list = el('ul', { class: 'chips' });
    for (const i of e.items) {
      const cls = `chip${hits.has(i.label) ? ' hit' : ''}`;
      const mark = i.heavy ? el('span', { class: 'heavy' }, 'heavy') : null;
      list.append(el('li', {}, i.href ? el('a', { class: cls, href: i.href }, i.label, mark) : el('span', { class: `${cls} static` }, i.label)));
    }
    wrap.append(list);
    if (e.items.some(i => i.heavy)) wrap.append(el('p', { class: 'items-hint' }, HEAVY_NOTE));
    if (e.items.length > 6) {
      const details = el('details', { class: 'scenes' },
        el('summary', {}, e.items.length + ' scenes' + (hits.size ? ' · ' + hits.size + ' matched' : '')), wrap);
      details.open = hits.size > 0;
      body.append(details);
    } else body.append(wrap);
  }
  if (e.limits) body.append(el('details', { class: 'limits' }, el('summary', {}, 'Limits'), el('p', {}, e.limits)));
  const foot = el('p', { class: 'foot' });
  if (e.href && !e.pair) foot.append(el('a', { class: 'open', href: e.href, 'aria-label': 'Open ' + e.title }, 'Open', el('span', { 'aria-hidden': 'true' }, ' →')));
  for (const l of e.links ?? []) foot.append(el('a', l.note ? { href: l.href, title: l.note } : { href: l.href }, l.label));
  if (e.source) foot.append(el('a', { class: 'muted', href: sourceUrl(e.source), 'aria-label': 'Source for ' + e.title }, 'Source'));
  body.append(foot);
  return el('article', { class: 'card', 'aria-labelledby': `t-${e.id}`, id: e.id }, thumb(e, 'card'), body);
}

function featured() {
  const row = el('ol', { class: 'featured' });
  for (const f of [...FEATURED.slice(3), ...FEATURED.slice(0, 3)]) {
    const e = LISTED.find(x => x.id === f.id)!;
    const scene = f.scene && e.items?.find(i => i.label === f.scene);
    const href = (scene && scene.href) || e.href!;
    row.append(el('li', {}, el('a', { class: 'feature', href },
      thumb(e, 'feature', row.childElementCount < 3), el('span', { class: 'why' }, f.why),
      el('span', { class: 'feature-title' }, f.title),
      el('span', { class: 'feature-copy' }, f.scene ? 'Pull a card from the stack and watch the balance shift in the 2D reference solver.' : e.description))));
  }
  return el('section', { class: 'start', 'aria-label': 'Selected demos' }, row,
    el('a', { class: 'browse', href: '?view=all' }, 'Browse all ' + LISTED.length + ' entries →'));
}

/** A row of toggle buttons for one filter; pressing the active one turns it off. */
function chipRow<K extends 'group' | 'kind' | 'engine'>(key: K, label: string, options: [NonNullable<Filters[K]>, string][]) {
  const row = el('div', { class: 'filter-row', role: 'group', 'aria-label': label }, el('span', { class: 'filter-label', 'aria-hidden': 'true' }, label));
  for (const [value, text] of [[null, 'All'], ...options] as [Filters[K], string][]) {
    const b = el('button', { type: 'button', class: 'fchip', 'data-key': key, 'data-value': value ?? '' }, text);
    b.addEventListener('click', () => update({ [key]: value === null || filters[key] === value ? null : value } as Partial<Filters>));
    row.append(b);
  }
  return row;
}

const results = document.getElementById('catalog')!;
const toolbar = document.getElementById('filters')!;
const filterRows = document.getElementById('filter-rows')!;
const count = document.getElementById('count')!;
const search = document.getElementById('search') as HTMLInputElement;
const clear = document.getElementById('clear') as HTMLButtonElement;
const start = document.getElementById('start')!;

const params = new URLSearchParams(location.search);
const all = params.get('view') === 'all' || LISTED.some(e => location.hash === '#' + e.id) || isFiltered(filters);
// The Compare shortcut is a starting view. Explicit topic choices narrow subsequent searches.
let fromCompare = filters.group === 'rapier' && !filters.kind && !filters.engine && !filters.query.trim();
const refine = document.getElementById('refine') as HTMLDetailsElement;
refine.open = isFiltered(filters);

function update(next: Partial<Filters>) {
  filters = { ...filters, ...next };
  if (filters.group !== 'rapier' || filters.kind || filters.engine) fromCompare = false;
  const home = showroomQuery();
  history.replaceState(null, '', location.pathname + (formatFilters(filters) || (all ? '?view=all' : home)));
  render();
}

function buildToolbar() {
  filterRows.replaceChildren(
    chipRow('group', 'Topic', GROUPS.map((g): [GroupId, string] => [g.id, g.title])),
    chipRow('kind', 'Type', (Object.keys(KIND_LABELS) as Kind[]).map((k): [Kind, string] => [k, KIND_LABELS[k]])),
    chipRow('engine', 'Engine', [['avbd', `${ENGINE_LABELS.avbd} only`], ['rapier', 'Includes Rapier']] as [Engine, string][]),
  );
}

const showroom = document.getElementById('showroom')!;
const paths = document.querySelectorAll<HTMLButtonElement>('.paths button');
const picks = showroom.querySelectorAll<HTMLButtonElement>('.picks button');
const prompt = showroom.querySelector<HTMLTextAreaElement>('#prompt')!;
const copyStatus = document.getElementById('copy-status')!;
const playTitle = showroom.querySelector('#play h2')!;
const action = showroom.querySelector('#action')!;
const remix = showroom.querySelector<HTMLDetailsElement>('#play details')!;
const scenes = [
  { id: 'jelly-pour', title: playTitle.textContent, action: action.textContent, prompt: prompt.value },
  { id: 'marble-collapse', title: 'Shatter marble.', action: 'Fire a cannonball into a thousand pieces of marble. Switch on glue to see how the impact spreads.',
    prompt: 'In examples/marble-collapse.ts, add a double-shot button. Reuse the existing throw action twice, 300 ms apart. Cancel the second shot on reset. Keep the solver unchanged.' },
  { id: 'hair', title: 'Catch the wind.', action: 'Choose a cut, then drag with the Wind tool to push the strands sideways. Switch to Comb and reshape a lock.',
    prompt: 'In examples/hair.ts, add a Gust button that sets Ambient wind to 80 for one second, then restores the previous value. Reuse the slider logic.' },
];
let pick = scenes.find(x => x.id === params.get('demo')) ?? scenes[0];
let path = Array.from(paths).find(b => b.getAttribute('aria-controls') === params.get('path'))?.getAttribute('aria-controls') ?? 'play';

function showroomQuery() {
  if (path === 'play' && pick === scenes[0]) return '';
  return '?path=' + path + (path === 'play' ? '&demo=' + pick.id : '');
}

function showPick() {
  const demo = LISTED.find(e => e.id === pick.id)!;
  for (const b of picks) b.setAttribute('aria-pressed', String(b.dataset.scene === pick.id));
  playTitle.textContent = pick.title;
  action.textContent = pick.action;
  remix.open = false;
  prompt.value = pick.prompt;
  copyStatus.textContent = '';
  const image = showroom.querySelector<HTMLImageElement>('#play .shot img')!;
  image.src = THUMBS + demo.id + '.webp';
  image.alt = 'Open ' + demo.title;
  const link = showroom.querySelector<HTMLAnchorElement>('#play .primary')!;
  link.textContent = '▶  Play demo';
  link.setAttribute('aria-label', 'Play ' + demo.title);
  link.href = demo.href!;
  showroom.querySelector<HTMLAnchorElement>('#play .shot')!.href = demo.href!;
}

const pauseTrace = initTrace(showroom);

function choosePath() {
  if (path !== 'study') pauseTrace();
  document.getElementById('experiments')!.hidden = path !== 'study';
  for (const button of paths) {
    const target = button.getAttribute('aria-controls')!;
    button.setAttribute('aria-pressed', String(target === path));
    document.getElementById(target)!.hidden = target !== path;
  }
}
showPick();
choosePath();
for (const button of paths) {
  button.addEventListener('click', () => {
    path = button.getAttribute('aria-controls')!;
    if (showroom.hidden) { location.assign(location.pathname + showroomQuery()); return; }
    choosePath();
    history.replaceState(null, '', location.pathname + showroomQuery());
  });
}
for (const button of picks) {
  button.addEventListener('click', () => {
    if (button.dataset.scene === pick.id) return;
    pick = scenes.find(x => x.id === button.dataset.scene)!;
    showPick();
    history.replaceState(null, '', location.pathname + showroomQuery());
  });
}

document.getElementById('copy-prompt')!.addEventListener('click', async () => {
  const scene = pick;
  try {
    await navigator.clipboard.writeText(prompt.value);
    if (pick === scene) copyStatus.textContent = 'Prompt copied';
  } catch {
    if (pick !== scene || !remix.open || path !== 'play' || showroom.hidden) return;
    prompt.focus();
    prompt.select();
    copyStatus.textContent = 'Text selected. Use Copy on your device.';
  }
});

function render() {
  for (const b of filterRows.querySelectorAll<HTMLButtonElement>('button.fchip')) {
    const current = filters[b.dataset.key as 'group' | 'kind' | 'engine'] ?? '';
    b.setAttribute('aria-pressed', String(current === b.dataset.value));
  }
  if (search.value !== filters.query) search.value = filters.query;
  const shown = filterEntries(LISTED, filters);
  const active = isFiltered(filters);
  clear.hidden = !active;
  const index = all || active;
  start.hidden = index;
  showroom.hidden = index;
  for (const button of paths) button.setAttribute('aria-pressed', String(!index && button.getAttribute('aria-controls') === path));
  if (index) pauseTrace();
  refine.hidden = !index;
  const selected = Array.from(filterRows.querySelectorAll('button[aria-pressed="true"][data-value]:not([data-value=""])'), b => b.textContent);
  refine.querySelector('summary')!.textContent = selected.length ? 'Filters · ' + selected.join(' · ') : 'Filter by topic, type or engine';
  const view = !index ? 'selection' : filters.group === 'rapier' ? 'compare' : 'all';
  for (const a of toolbar.querySelectorAll('nav a')) {
    if (view === a.id) a.setAttribute('aria-current', 'page');
    else a.removeAttribute('aria-current');
  }
  results.replaceChildren();
  if (!index) {
    if (!start.hasChildNodes()) start.append(featured());
    count.textContent = FEATURED.length + ' picks';
    return;
  }
  count.textContent = active ? `${shown.length} of ${LISTED.length} entries` : `${LISTED.length} entries`;
  if (!shown.length) {
    const reset = el('button', { type: 'button', class: 'btn primary' }, 'Clear filters');
    reset.addEventListener('click', () => { update(NO_FILTERS); search.focus(); });
    results.append(el('div', { class: 'empty' },
      el('p', {}, 'Nothing matches ', el('strong', {}, filters.query.trim() ? `“${filters.query.trim()}”` : 'these filters'), '.'),
      el('p', { class: 'muted' }, 'Try a scene name such as “bridge” or “torus”, or clear the filters.'), reset));
    return;
  }
  for (const g of GROUPS) {
    const members = shown.filter(e => e.group === g.id);
    if (!members.length) continue;
    results.append(el('section', { class: 'group', 'aria-labelledby': `g-${g.id}` },
      el('header', { class: 'group-head' }, el('h2', { id: `g-${g.id}` }, g.title), el('p', {}, g.blurb)),
      el('div', { class: 'grid' }, ...members.filter(e => e.thumbKind === 'capture').map(card)),
      el('div', { class: 'grid resources' }, ...members.filter(e => e.thumbKind === 'resource').map(card))));
  }
}

buildToolbar();
search.addEventListener('input', () => {
  const pinned = getComputedStyle(toolbar).position === 'sticky' && toolbar.getBoundingClientRect().top <= 0;
  update(searchFilters(filters, search.value, fromCompare));
  if (pinned) {
    // A sticky element already appears at the top even when the user is many
    // rows down. Scroll to the results themselves, respecting their top margin.
    document.getElementById('results')!.scrollIntoView();
  }
});
search.addEventListener('keydown', e => { if (!e.isComposing && e.key === 'Escape' && search.value) { e.preventDefault(); update({ query: '' }); } });
clear.addEventListener('click', () => { update(NO_FILTERS); search.focus(); });
document.addEventListener('keydown', e => {
  const typing = e.target instanceof HTMLInputElement || e.target instanceof HTMLTextAreaElement;
  if (e.key === '/' && !typing && !e.isComposing && !e.metaKey && !e.ctrlKey && !e.altKey) { e.preventDefault(); search.focus(); }
});
toolbar.hidden = false;
render();
