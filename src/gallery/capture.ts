// Real gallery thumbnails: the capture protocol shared by the demo pages, the gallery and the capture tool
// (tools/capture-gallery.ts, run on a hardware GPU; see docs/MEDIA.md). Pure functions except
// markCaptureReady/markCaptureError, which touch the DOM only when a page was opened in capture mode.
//
// A page opened with `?capture=canvas` or `?capture=page` (by the tool, never by a visitor's link) hides the
// navigation bar, with `canvas` also hides the page's own UI, pins devicePixelRatio to `captureDpr`, and says
// when its frame is ready: after exactly `captureSteps` simulation steps on pages with the step hook (the 3D and
// 2D viewers, which then pause unless `captureHold=0`), or `captureWait` milliseconds after the first frames on
// any page. Readiness is `<html data-avbd-capture-ready>` plus `window.__avbdCapture`; a page error sets
// `data-avbd-capture-error` instead. Without `capture` none of this runs and pages behave exactly as before.

import type { CaptureRecipe, Entry } from './catalog.ts';

// --- Recipe identity -------------------------------------------------------------------------------------

/** JSON with object keys sorted at every level, so equal recipes always serialize the same way. */
export function canonicalJson(value: unknown): string {
  if (Array.isArray(value)) return `[${value.map(canonicalJson).join(',')}]`;
  if (value !== null && typeof value === 'object') {
    const entries = Object.entries(value as Record<string, unknown>).filter(([, v]) => v !== undefined).sort(([a], [b]) => (a < b ? -1 : a > b ? 1 : 0));
    return `{${entries.map(([k, v]) => `${JSON.stringify(k)}:${canonicalJson(v)}`).join(',')}}`;
  }
  return JSON.stringify(value);
}

/** A short, stable fingerprint of a recipe (53-bit cyrb53 over its canonical JSON): not cryptographic, only change detection. */
export function recipeHash(recipe: CaptureRecipe): string {
  const text = canonicalJson(recipe);
  let h1 = 0xdeadbeef, h2 = 0x41c6ce57;
  for (let i = 0; i < text.length; i++) {
    const c = text.charCodeAt(i);
    h1 = Math.imul(h1 ^ c, 2654435761);
    h2 = Math.imul(h2 ^ c, 1597334677);
  }
  h1 = Math.imul(h1 ^ (h1 >>> 16), 2246822507) ^ Math.imul(h2 ^ (h2 >>> 13), 3266489909);
  h2 = Math.imul(h2 ^ (h2 >>> 16), 2246822507) ^ Math.imul(h1 ^ (h1 >>> 13), 3266489909);
  return (4294967296 * (2097151 & h2) + (h1 >>> 0)).toString(16).padStart(14, '0');
}

// --- Capture URLs ----------------------------------------------------------------------------------------

/** Every query parameter the capture protocol adds to a page URL. */
export const CAPTURE_PARAMS = ['capture', 'captureDpr', 'captureSteps', 'captureHold', 'captureWait'] as const;

/** The page URL the tool opens for a recipe: the recipe's own URL (relative to the gallery) plus the capture parameters. */
export function captureUrl(recipe: CaptureRecipe, galleryUrl: string): URL {
  const url = new URL(recipe.url, galleryUrl);
  url.searchParams.set('capture', recipe.target);
  url.searchParams.set('captureDpr', String(recipe.dpr));
  if ('steps' in recipe.ready) {
    url.searchParams.set('captureSteps', String(recipe.ready.steps));
    // A loop records the motion after the ready point, so it must not pause there
    if (recipe.output === 'loop') url.searchParams.set('captureHold', '0');
  } else {
    url.searchParams.set('captureWait', String(recipe.ready.waitMs));
  }
  return url;
}

export interface CaptureParams {
  /** Hide the page's own UI (`canvas`) or keep the whole page (`page`). */
  target: 'canvas' | 'page';
  dpr: number | null;
  steps: number | null;
  hold: boolean;
  waitMs: number | null;
}

const bounded = (value: string | null, min: number, max: number, integer: boolean): number | null => {
  if (value === null || value.trim() === '') return null;
  const n = Number(value);
  return Number.isFinite(n) && n >= min && n <= max && (!integer || Number.isInteger(n)) ? n : null;
};

/** The capture request in a page's query string, or null for an ordinary visit (no or unknown `capture`). */
export function parseCaptureParams(search: string): CaptureParams | null {
  const q = new URLSearchParams(search);
  const target = q.get('capture');
  if (target !== 'canvas' && target !== 'page') return null;
  return {
    target,
    dpr: bounded(q.get('captureDpr'), 0.5, 4, false),
    steps: bounded(q.get('captureSteps'), 0, 100_000, true),
    hold: q.get('captureHold') !== '0',
    waitMs: bounded(q.get('captureWait'), 0, 120_000, true),
  };
}

// --- Readiness (browser only) ------------------------------------------------------------------------------

export interface CaptureReady { steps?: number; waitMs?: number }

/** Tells the capture tool the frame is ready. Called once, only in capture mode. */
export function markCaptureReady(detail: CaptureReady): void {
  (window as unknown as { __avbdCapture?: CaptureReady & { ready: true } }).__avbdCapture = { ...detail, ready: true };
  document.documentElement.dataset.avbdCaptureReady = '1';
  window.dispatchEvent(new CustomEvent('avbd-capture-ready', { detail }));
}

/** Tells the capture tool the page failed, so it stops waiting. */
export function markCaptureError(message: string): void {
  document.documentElement.dataset.avbdCaptureError = message.slice(0, 300) || 'error';
}

/**
 * The step hook for a page with its own simulation loop (the 3D and 2D viewers). Null unless the page was opened
 * with `capture` and `captureSteps`, so an ordinary visit takes none of these branches:
 * `canStep()` stops stepping at the limit when holding, `stepped()` counts a step, and `afterFrame(pause)` signals
 * readiness after the first frame drawn at the limit, pausing the page through `pause` when holding.
 */
export function captureStepper(search: string) {
  const params = parseCaptureParams(search);
  if (!params || params.steps === null) return null;
  const limit = params.steps, hold = params.hold;
  let count = 0, signalled = false;
  return {
    canStep: () => !hold || count < limit,
    stepped: () => { count++; },
    afterFrame(pause: () => void) {
      if (signalled || count < limit) return;
      signalled = true;
      if (hold) pause();
      markCaptureReady({ steps: count });
    },
  };
}

// --- The manifest the tool writes, and what the gallery shows ---------------------------------------------

/** Where captures and their manifest live, under public/ (served at /gallery/captures/). */
export const CAPTURE_DIR = 'gallery/captures';
export const MANIFEST_FILE = 'manifest.json';

export interface CaptureRecord {
  recipeHash: string;
  /** File names inside CAPTURE_DIR. */
  still: string;
  loop?: string;
  width: number;
  height: number;
  /** Source commit of the checkout that ran the tool, with `-dirty` when it had local changes. */
  commit: string;
  /** The GPU adapter the browser reported, e.g. "nvidia blackwell (NVIDIA GeForce RTX 5080)". */
  adapter: string;
  browser: string;
  /** ISO 8601. */
  date: string;
}
export interface CaptureManifest { version: 1; captures: Record<string, CaptureRecord> }

export const EMPTY_MANIFEST: CaptureManifest = { version: 1, captures: {} };

const ASSET = /^[a-z0-9][a-z0-9-]*\.(webp|avif|png|jpg|webm|mp4)$/;
const isString = (v: unknown, max = 200): v is string => typeof v === 'string' && v.length > 0 && v.length <= max;

/** A manifest from untrusted JSON: malformed records are dropped and asset names must be plain files in CAPTURE_DIR. */
export function parseManifest(json: unknown): CaptureManifest {
  const captures: Record<string, CaptureRecord> = {};
  const raw = (json as { version?: unknown; captures?: unknown } | null)?.captures;
  if ((json as { version?: unknown } | null)?.version !== 1 || raw === null || typeof raw !== 'object') return { version: 1, captures };
  for (const [id, r] of Object.entries(raw as Record<string, Partial<CaptureRecord>>)) {
    if (!r || typeof r !== 'object' || !isString(r.recipeHash, 32) || !isString(r.still) || !ASSET.test(r.still)) continue;
    if (r.loop !== undefined && !(isString(r.loop) && ASSET.test(r.loop))) continue;
    if (!(Number.isFinite(r.width) && Number.isFinite(r.height))) continue;
    captures[id] = {
      recipeHash: r.recipeHash, still: r.still, ...(r.loop ? { loop: r.loop } : {}), width: r.width!, height: r.height!,
      commit: isString(r.commit) ? r.commit : 'unknown', adapter: isString(r.adapter) ? r.adapter : 'unknown',
      browser: isString(r.browser) ? r.browser : 'unknown', date: isString(r.date) ? r.date : 'unknown',
    };
  }
  return { version: 1, captures };
}

export type ThumbStatus = 'match' | 'stale' | 'missing' | 'no-recipe';
export type Thumb =
  | { kind: 'capture'; status: 'match'; still: string; loop?: string; caption: string }
  | { kind: 'illustration'; status: Exclude<ThumbStatus, 'match'>; src: string };

/**
 * What a card shows: the captured asset when the manifest has one for this entry made from its current recipe;
 * otherwise its illustration (stale capture, no capture yet, or no recipe). `base` is where public/ is served.
 */
export function resolveThumb(entry: Pick<Entry, 'id' | 'thumb' | 'capture'>, manifest: CaptureManifest, base = '/'): Thumb {
  const illustration = (status: Exclude<ThumbStatus, 'match'>): Thumb => ({ kind: 'illustration', status, src: `${base}gallery/${entry.thumb}` });
  if (!entry.capture) return illustration('no-recipe');
  const record = manifest.captures[entry.id];
  if (!record) return illustration('missing');
  if (record.recipeHash !== recipeHash(entry.capture)) return illustration('stale');
  const dir = `${base}${CAPTURE_DIR}/`;
  const day = record.date.slice(0, 10);
  return {
    kind: 'capture', status: 'match', still: dir + record.still, ...(record.loop ? { loop: dir + record.loop } : {}),
    caption: `Captured from the demo ${day} on ${record.adapter}`,
  };
}

// --- Refusing software rendering ---------------------------------------------------------------------------

/** Renderer names that mean the GPU work runs on the CPU. Matched case-insensitively against every adapter string. */
export const SOFTWARE_RENDERERS: { name: string; pattern: RegExp }[] = [
  { name: 'SwiftShader', pattern: /swift\s*shader/i },
  { name: 'llvmpipe', pattern: /llvmpipe/i },
  { name: 'softpipe', pattern: /softpipe/i },
  { name: 'lavapipe', pattern: /lavapipe/i },
  { name: 'Microsoft Basic Render Driver', pattern: /microsoft basic render/i },
  { name: 'WARP', pattern: /\bwarp\b/i },
  { name: 'software rasterizer', pattern: /software (rasterizer|renderer|adapter)/i },
];

/**
 * Why these adapter strings describe a software renderer, or null when none does. An adapter that reports itself
 * as a fallback, or no adapter description at all, is refused too: the tool must prove a hardware GPU.
 */
export function softwareRendererReason(strings: readonly (string | null | undefined)[], isFallbackAdapter = false): string | null {
  if (isFallbackAdapter) return 'the browser reports a fallback (software) WebGPU adapter';
  const text = strings.filter((s): s is string => typeof s === 'string' && s.trim() !== '');
  if (!text.length) return 'the browser reported no GPU adapter description';
  for (const { name, pattern } of SOFTWARE_RENDERERS) {
    const hit = text.find(s => pattern.test(s));
    if (hit) return `software renderer ${name} in "${hit}"`;
  }
  return null;
}
