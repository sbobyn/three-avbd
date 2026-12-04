// DOM-free navigation between the demo pages and the gallery, derived from ./catalog.ts: which entry a page
// (and its scene parameter) belongs to, the previous/next chain within a section, the scenes a page offers
// and the way back to the gallery. Used by the shared navigation bar (./demo-nav.ts) and the gallery itself.

import { type Entry, ENTRIES, type Item, type SectionId, SECTIONS } from './catalog.ts';

/** Where the gallery is served. The one place every demo page's way back comes from. */
export const GALLERY_PATH = '/examples/';
/** The gallery as a repository page path (the Vite input). */
export const GALLERY_PAGE = 'examples/index.html';
/** Catalog links are written relative to the gallery page; resolve them against this to get site paths. */
const CATALOG_BASE = 'https://site.invalid/examples/index.html';

/** sessionStorage keys: the gallery's last filters (written by the gallery) and the entry a page was last shown as. */
export const FILTERS_KEY = 'avbd-gallery-filters';
export const ENTRY_KEY = 'avbd-demo-entry';

/** Repository page path for a URL path: '/' → 'index.html', '/examples/' → 'examples/index.html', '/2d' → '2d.html'. */
export function pagePath(pathname: string): string {
  let path = decodeURIComponent(pathname).replace(/^\/+/, '');
  if (path === '' || path.endsWith('/')) path += 'index.html';
  else if (!/\.[a-z0-9]+$/i.test(path)) path += '.html';
  return path;
}

const isExternal = (href: string) => /^[a-z][a-z0-9+.-]*:/i.test(href);

/** A catalog link as a site URL (path and query from the site root), e.g. '../2d.html?scene=Rope' → '/2d.html?scene=Rope'. */
export function siteHref(href: string): string {
  if (isExternal(href)) return href;
  const url = new URL(href, CATALOG_BASE);
  return url.pathname + url.search + url.hash;
}

export interface PageLink {
  /** Repository page path, e.g. 'index.html', 'examples/basic.html'. */
  page: string;
  /** Query parameters the link sets (the deep link), e.g. scene=Rope. */
  params: [string, string][];
  /** Site URL. */
  href: string;
  via: 'primary' | 'pair' | 'item' | 'link';
  label: string;
  item?: Item;
}

/** Every same-site link an entry shows, in card order: primary, pair, scene items, extra links. */
export function pageLinks(e: Entry): PageLink[] {
  const out: PageLink[] = [];
  const add = (h: string | undefined, via: PageLink['via'], label: string, item?: Item) => {
    if (!h || isExternal(h)) return;
    const url = new URL(h, CATALOG_BASE);
    out.push({ page: pagePath(url.pathname), params: [...url.searchParams], href: url.pathname + url.search, via, label, ...(item ? { item } : {}) });
  };
  if (!e.pair) add(e.href, 'primary', e.title);
  if (e.pair) { add(e.pair.rapier, 'pair', 'Rapier first'); add(e.pair.avbd, 'pair', 'AVBD counterpart'); }
  for (const i of e.items ?? []) add(i.href, 'item', i.label, i);
  for (const l of e.links ?? []) add(l.href, 'link', l.label);
  return out;
}

/** Parameters that only change how a deep link starts (not which scene it opens) and are ignored when matching. */
const START_ONLY = new Set(['paused']);

function matchesParams(link: PageLink, current: URLSearchParams): boolean {
  const fixed = link.params.filter(([k]) => !START_ONLY.has(k));
  return fixed.length > 0 && fixed.every(([k, v]) => current.get(k) === v);
}

export interface Located {
  entry: Entry;
  /** The scene or pair side the URL selects, if any. */
  current: PageLink | null;
  /** What this page is called in the bar: the entry title, or an extra link's own label (e.g. a helper page). */
  label: string;
}

/**
 * The catalog entry a page belongs to. A deep link (scene, preset, case) picks the entry holding that scene; a
 * bare page picks the entry whose primary link it is; `preferId` (the entry the visitor came from, when it also
 * holds this page) wins ties, so a scene listed on two cards keeps the card the visitor chose.
 */
export function locate(pathname: string, search: string, preferId: string | null = null, entries: readonly Entry[] = ENTRIES): Located | null {
  const page = pagePath(pathname);
  if (page === GALLERY_PAGE) return null;
  const current = new URLSearchParams(search);
  const links = entries.flatMap(e => pageLinks(e).map(l => ({ e, l }))).filter(x => x.l.page === page);
  if (!links.length) return null;
  const pick = (cands: typeof links) => cands.find(x => x.e.id === preferId) ?? cands[0];
  const located = (x: (typeof links)[number], current: PageLink | null): Located =>
    ({ entry: x.e, current, label: x.l.via === 'link' ? x.l.label : x.e.title });
  // A scene the primary link also opens is reported as that scene, so try scenes and pair sides first
  const deep = links.filter(x => x.l.via !== 'link' && matchesParams(x.l, current)).sort((a, b) => Number(a.l.via === 'primary') - Number(b.l.via === 'primary'));
  if (deep.length) { const x = pick(deep); return located(x, x.l.via === 'primary' ? null : x.l); }
  const bare = links.filter(x => x.l.params.length === 0);
  if (bare.length) {
    const x = pick(bare.filter(y => y.l.via !== 'link').length ? bare.filter(y => y.l.via !== 'link') : bare);
    return located(x, x.l.via === 'pair' ? x.l : null);
  }
  const x = pick(links);
  return located(x, null);
}

/** An entry the bar can open: one with a same-site page (commands and external guides have none). */
export const navigable = (e: Entry) => pageLinks(e).some(l => l.via === 'primary' || l.via === 'pair');

/** A section's entries in display order: showpieces first, then its diagnostic tools. */
export function sectionEntries(section: SectionId, entries: readonly Entry[] = ENTRIES): Entry[] {
  const inSection = entries.filter(e => e.section === section);
  return [...inSection.filter(e => !e.diagnostic), ...inSection.filter(e => e.diagnostic)];
}

/** Where an entry opens: the Rapier side of a pair first, else its primary link. */
export function entryHref(e: Entry): string | null {
  const h = e.pair?.rapier ?? e.href;
  return h && !isExternal(h) ? siteHref(h) : null;
}

export interface Neighbours { prev: Entry | null; next: Entry | null; index: number; total: number }

/** Previous and next openable entries in the entry's section (no wrap-around). */
export function neighbours(id: string, entries: readonly Entry[] = ENTRIES): Neighbours {
  const e = entries.find(x => x.id === id);
  if (!e) return { prev: null, next: null, index: -1, total: 0 };
  const chain = sectionEntries(e.section, entries).filter(navigable);
  const index = chain.findIndex(x => x.id === id);
  return { prev: chain[index - 1] ?? null, next: chain[index + 1] ?? null, index, total: chain.length };
}

export const sectionOf = (e: Entry) => SECTIONS.find(s => s.id === e.section)!;

/** The way back: the gallery with the visitor's last filters (if any), scrolled to this entry's card. */
export function backHref(entryId: string | null, savedFilters: string | null): string {
  const filters = savedFilters && /^\?[\w%=&.+-]{1,400}$/.test(savedFilters) ? savedFilters : '';
  return GALLERY_PATH + filters + (entryId ? `#${entryId}` : '');
}

/** The gallery filtered to one section. */
export const sectionHref = (section: SectionId) => `${GALLERY_PATH}?section=${section}`;

export interface SceneChoice { label: string; href: string; current: boolean }

/** The scenes (or pair sides) a page's bar offers for its entry; empty when the entry has a single view. */
export function sceneChoices(located: Located): SceneChoice[] {
  const links = pageLinks(located.entry).filter(l => l.via === 'item' || l.via === 'pair');
  if (links.length < 2) return [];
  return links.map(l => ({ label: l.label, href: l.href, current: located.current?.href === l.href }));
}
