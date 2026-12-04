// DOM-free gallery filtering and URL state (examples/index.html via ./main.ts).

import { type Dimension, type Entry, type Kind, KIND_LABELS, paperLabel, REQUIREMENT_LABELS, type SectionId, SECTIONS, type Solver, SOLVER_LABELS } from './catalog.ts';

export interface Filters {
  query: string;
  section: SectionId | null;
  /** Entries that run this solver (a Rapier comparison also runs AVBD). */
  solver: Solver | null;
  kind: Kind | null;
  dimension: Dimension | null;
}
export const NO_FILTERS: Filters = { query: '', section: null, solver: null, kind: null, dimension: null };
export const DIMENSIONS: Dimension[] = ['3D', '2D'];

/** Lower case, accents and punctuation folded to spaces, so "Brick-Ring (28k)" matches "brick ring 28k". */
export function normalize(text: string): string {
  return text.normalize('NFKD').replace(/[̀-ͯ]/g, '').toLowerCase().replace(/[^a-z0-9]+/g, ' ').trim();
}

/** Everything a search can match for an entry: its words, tags, and every named scene it contains. */
export function searchText(e: Entry): string {
  const section = SECTIONS.find(s => s.id === e.section)!;
  return normalize([
    e.title, e.description, section.title, KIND_LABELS[e.kind], REQUIREMENT_LABELS[e.requires], e.dimension ?? '',
    ...e.solvers.map(x => SOLVER_LABELS[x]), e.experimental ? 'experimental' : '', e.diagnostic ? 'diagnostic' : '',
    e.paper ? paperLabel(e.paper) : '', e.command ? `command ${e.command}` : '', e.source ?? '',
    ...(e.items ?? []).flatMap(i => [i.label, ...(i.covers ?? []), i.figure ?? '']), ...(e.links ?? []).map(l => l.label),
  ].join(' '));
}

/** Every word of the query must appear (as a word prefix) somewhere in the entry. */
export function matchesQuery(e: Entry, query: string): boolean {
  const words = normalize(query).split(' ').filter(Boolean);
  if (!words.length) return true;
  const hay = ` ${searchText(e)}`;
  return words.every(w => hay.includes(` ${w}`));
}

export function matches(e: Entry, f: Filters): boolean {
  return (!f.section || e.section === f.section) && (!f.solver || e.solvers.includes(f.solver)) && (!f.kind || e.kind === f.kind)
    && (!f.dimension || e.dimension === f.dimension) && matchesQuery(e, f.query);
}

export const filterEntries = (entries: readonly Entry[], f: Filters) => entries.filter(e => matches(e, f));
export const isFiltered = (f: Filters) => f.query.trim() !== '' || f.section !== null || f.solver !== null || f.kind !== null || f.dimension !== null;

/** Names inside an entry that the query matched, to highlight them on its card. */
export function matchedItems(e: Entry, query: string): Set<string> {
  const words = normalize(query).split(' ').filter(Boolean);
  const hit = new Set<string>();
  if (!words.length) return hit;
  for (const i of e.items ?? []) {
    const hay = ` ${normalize([i.label, ...(i.covers ?? [])].join(' '))}`;
    if (words.every(w => hay.includes(` ${w}`))) hit.add(i.label);
  }
  return hit;
}

const pick = <T extends string>(value: string | null, allowed: readonly T[]): T | null =>
  value !== null && (allowed as readonly string[]).includes(value) ? value as T : null;

/** Filters from the page's query string (?q=&section=&solver=&kind=&dim=); unknown values are ignored. */
export function parseFilters(search: string): Filters {
  const q = new URLSearchParams(search);
  return {
    query: (q.get('q') ?? '').slice(0, 200),
    section: pick(q.get('section'), SECTIONS.map(s => s.id)),
    solver: pick(q.get('solver'), Object.keys(SOLVER_LABELS) as Solver[]),
    kind: pick(q.get('kind'), Object.keys(KIND_LABELS) as Kind[]),
    dimension: pick(q.get('dim'), DIMENSIONS),
  };
}

export function formatFilters(f: Filters): string {
  const q = new URLSearchParams();
  if (f.query.trim()) q.set('q', f.query.trim());
  if (f.section) q.set('section', f.section);
  if (f.solver) q.set('solver', f.solver);
  if (f.kind) q.set('kind', f.kind);
  if (f.dimension) q.set('dim', f.dimension);
  const s = q.toString();
  return s ? `?${s}` : '';
}
