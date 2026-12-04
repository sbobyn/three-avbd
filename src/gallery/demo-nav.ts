// The shared navigation bar of every demo page: back to the gallery (to the same card and filters), the
// demo's section and title, its scenes, and previous/next within the section. Everything comes from
// ./catalog.ts through ./nav.ts, so a new demo needs only its catalog entry and this one script tag:
//
//   <html lang="en" data-demo-nav="flow">   (layout family: flow, viewer, example, sdf or sdf-gears; see demo-nav.css)
//   <script type="module" src="/src/gallery/demo-nav.ts"></script>   (first module script in <head>)
//
// It changes no page parameter and no simulation: it only adds a bar (and, in capture mode, the capture
// protocol of ./capture.ts). It must run before the page's own module so capture mode can pin the pixel ratio.

import './demo-nav.css';
import { markCaptureError, markCaptureReady, parseCaptureParams, type CaptureParams } from './capture.ts';
import { backHref, ENTRY_KEY, entryHref, FILTERS_KEY, locate, type Located, neighbours, sceneChoices, sectionHref, sectionOf } from './nav.ts';

const storage = {
  get(key: string): string | null { try { return sessionStorage.getItem(key); } catch { return null; } },
  set(key: string, value: string) { try { sessionStorage.setItem(key, value); } catch { /* private mode: the bar still works */ } },
};

function el<K extends keyof HTMLElementTagNameMap>(tag: K, attrs: Record<string, string> = {}, ...children: (Node | string | null)[]) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, v);
  for (const c of children) if (c !== null) node.append(c);
  return node;
}

function bar(located: Located | null): HTMLElement {
  const nav = el('nav', { class: 'avbd-demo-nav', 'aria-label': 'Demo gallery navigation' });
  const back = el('a', { class: 'dn-back', 'data-dn': 'back', href: backHref(located?.entry.id ?? null, storage.get(FILTERS_KEY)) },
    el('span', { 'aria-hidden': 'true' }, '← '), 'Demo gallery');
  nav.append(back);
  if (!located) return nav;
  const { entry } = located;
  const section = sectionOf(entry);
  nav.append(el('p', { class: 'dn-where' },
    el('a', { class: 'dn-section', 'data-dn': 'section', href: sectionHref(section.id), title: `All ${section.title} demos` }, section.title),
    el('span', { class: 'dn-sep', 'aria-hidden': 'true' }, '›'),
    el('span', { class: 'dn-title', 'aria-current': 'page' }, located.label)));

  const scenes = sceneChoices(located);
  if (scenes.length) {
    const select = el('select', { class: 'dn-select', 'data-dn': 'select', 'aria-label': entry.pair ? 'Engine' : 'Scene' });
    if (!scenes.some(s => s.current)) select.append(el('option', { value: '', disabled: '', selected: '' }, entry.pair ? 'Engine…' : 'Scene…'));
    for (const s of scenes) select.append(el('option', s.current ? { value: s.href, selected: '' } : { value: s.href }, s.label));
    select.addEventListener('change', () => { if (select.value) location.assign(select.value); });
    nav.append(el('span', { class: 'dn-scenes' }, select));
  }

  const { prev, next, index, total } = neighbours(entry.id);
  const step = (target: typeof prev, rel: 'prev' | 'next') => {
    const label = rel === 'prev' ? 'Previous' : 'Next';
    const href = target ? entryHref(target) : null;
    const arrow = el('span', { 'aria-hidden': 'true' }, rel === 'prev' ? '‹' : '›');
    const text = el('span', { class: 'dn-step-text' }, label);
    return href
      ? el('a', { class: `dn-step dn-${rel}`, 'data-dn': rel, href, rel, title: `${label} in ${section.title}: ${target!.title}`, 'aria-label': `${label} in ${section.title}: ${target!.title}` }, ...(rel === 'prev' ? [arrow, text] : [text, arrow]))
      : el('span', { class: `dn-step dn-${rel}`, 'aria-disabled': 'true', title: `No ${label.toLowerCase()} demo in this section` }, ...(rel === 'prev' ? [arrow, text] : [text, arrow]));
  };
  nav.append(el('span', { class: 'dn-steps' }, step(prev, 'prev'),
    index >= 0 ? el('span', { class: 'dn-count', 'aria-label': `${index + 1} of ${total} in ${section.title}` }, `${index + 1}/${total}`) : null,
    step(next, 'next')));
  return nav;
}

function mountBar() {
  if (!document.documentElement.dataset.demoNav) document.documentElement.dataset.demoNav = 'flow';
  let shown = '';
  let nav: HTMLElement | null = null;
  const render = () => {
    const key = location.pathname + location.search;
    if (key === shown) return;
    shown = key;
    const located = locate(location.pathname, location.search, storage.get(ENTRY_KEY));
    if (located) storage.set(ENTRY_KEY, located.entry.id);
    const next = bar(located);
    // Keep keyboard focus on the same control when a page's own scene menu changes its URL
    const focused = nav?.contains(document.activeElement) ? (document.activeElement as HTMLElement).dataset.dn ?? null : null;
    if (nav) nav.replaceWith(next); else document.body.prepend(next);
    nav = next;
    if (focused) nav.querySelector<HTMLElement>(`[data-dn="${focused}"]`)?.focus();
  };
  render();
  // The viewers switch scenes in place and record the scene with history.replaceState, which fires no event
  setInterval(() => { if (!document.hidden) render(); }, 1000);
}

function startCapture(capture: CaptureParams) {
  const root = document.documentElement;
  root.dataset.avbdCapture = capture.target;
  if (capture.dpr !== null) {
    const dpr = capture.dpr;
    Object.defineProperty(window, 'devicePixelRatio', { configurable: true, get: () => dpr });
  }
  addEventListener('error', e => markCaptureError(String(e.message || e.error || 'error')));
  addEventListener('unhandledrejection', e => markCaptureError(String((e.reason as Error)?.message ?? e.reason)));
  // Pages with the step hook (captureSteps) signal readiness themselves; every other page waits on the clock
  if (capture.steps !== null) return;
  const wait = capture.waitMs ?? 0;
  const frames = () => new Promise<void>(resolve => requestAnimationFrame(() => requestAnimationFrame(() => resolve())));
  const begin = () => setTimeout(() => void frames().then(() => markCaptureReady({ waitMs: wait })), wait);
  if (document.readyState === 'complete') begin(); else addEventListener('load', begin, { once: true });
}

const capture = parseCaptureParams(location.search);
if (capture) startCapture(capture);
else mountBar();

