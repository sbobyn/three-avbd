// Captures the gallery's real thumbnails from the demo pages themselves, on a hardware GPU.
//
//   node --experimental-transform-types tools/capture-gallery.ts --base http://127.0.0.1:5317 [options]
//
// Walks every catalog entry with a capture recipe (src/gallery/catalog.ts), opens its page in Chrome in capture
// mode (src/gallery/capture.ts), waits for the page's readiness signal, and writes a WebP still, plus a short
// muted WebM loop for loop recipes, into public/gallery/captures/ with a manifest recording the source commit,
// browser, GPU adapter, date and recipe hash. The gallery shows a capture only while its recipe hash matches.
//
// It refuses to run on a software renderer (SwiftShader, llvmpipe, softpipe, lavapipe, WARP / Microsoft Basic
// Render Driver, or a fallback WebGPU adapter). It is a manual tool: not part of `pnpm check` or any CI, and it
// needs no dependency beyond Node 22+ (built-in WebSocket) and an installed Chrome. See docs/MEDIA.md.
//
// Options:
//   --base <url>      where the site is served (required), e.g. a `pnpm build` + `vite preview` of this checkout
//   --chrome <path>   Chrome executable (default: CHROME_PATH, else the usual install location for this OS)
//   --only <ids>      comma-separated entry ids to capture (default: every entry with a recipe)
//   --out <dir>       output directory (default: public/gallery/captures)
//   --timeout <s>     seconds to wait for each page to be ready (default: 180)
//   --headless        run Chrome headless (a visible window is the default: headless may not get the GPU)
//   --list            print the recipes and their hashes, then exit without starting Chrome

import { type ChildProcess, spawn } from 'node:child_process';
import { existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join, resolve } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { type CaptureRecipe, type Entry, ENTRIES } from '../src/gallery/catalog.ts';
import { CAPTURE_DIR, type CaptureManifest, type CaptureRecord, captureUrl, MANIFEST_FILE, parseManifest, recipeHash, softwareRendererReason } from '../src/gallery/capture.ts';
import { gitProvenance } from '../scripts/git-provenance.ts';

const ROOT = fileURLToPath(new URL('../', import.meta.url));

// --- Pure parts (unit-tested in tests/gallery.test.ts) ------------------------------------------------------

export interface Args { base: string | null; chrome: string | null; only: string[] | null; out: string; timeoutS: number; headless: boolean; list: boolean; help: boolean }

export function parseArgs(argv: readonly string[]): Args {
  const args: Args = { base: null, chrome: null, only: null, out: join(ROOT, 'public', CAPTURE_DIR), timeoutS: 180, headless: false, list: false, help: false };
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i], value = () => {
      const v = argv[++i];
      if (v === undefined || v.startsWith('--')) throw new Error(`${a} needs a value`);
      return v;
    };
    if (a === '--base') args.base = value();
    else if (a === '--chrome') args.chrome = value();
    else if (a === '--only') args.only = value().split(',').map(s => s.trim()).filter(Boolean);
    else if (a === '--out') args.out = resolve(value());
    else if (a === '--timeout') {
      const t = Number(value());
      if (!(Number.isFinite(t) && t > 0 && t <= 3600)) throw new Error('--timeout takes seconds between 1 and 3600');
      args.timeoutS = t;
    } else if (a === '--headless') args.headless = true;
    else if (a === '--list') args.list = true;
    else if (a === '--help' || a === '-h') args.help = true;
    else throw new Error(`unknown option ${a}`);
  }
  if (args.base !== null) {
    const url = new URL(args.base);
    if (url.protocol !== 'http:' && url.protocol !== 'https:') throw new Error('--base must be an http(s) URL');
  }
  return args;
}

/** The entries with a recipe, optionally only the named ones (an unknown or recipe-less id is an error). */
export function selectJobs(only: string[] | null, entries: readonly Entry[] = ENTRIES): { entry: Entry; recipe: CaptureRecipe }[] {
  const withRecipe = entries.filter((e): e is Entry & { capture: CaptureRecipe } => e.capture !== undefined);
  if (!only) return withRecipe.map(entry => ({ entry, recipe: entry.capture }));
  return only.map(id => {
    const entry = withRecipe.find(e => e.id === id);
    if (!entry) throw new Error(`${id} is not a catalog entry with a capture recipe`);
    return { entry, recipe: entry.capture };
  });
}

/** What the browser says about its GPU: the WebGPU adapter, the WebGL renderer and the primary system GPU. */
export interface AdapterProbe {
  webgpu: { vendor: string; architecture: string; device: string; description: string; isFallbackAdapter: boolean } | null;
  webgl: { vendor: string; renderer: string } | null;
  /** CDP SystemInfo: the primary (first) graphics device's vendor and device strings. */
  system: string[];
}

/** Why this probe must not be used for captures, or null when it shows a hardware GPU. */
export function hardwareRefusal(probe: AdapterProbe): string | null {
  if (!probe.webgpu) return 'the browser exposes no WebGPU adapter';
  const g = probe.webgpu;
  return softwareRendererReason([g.vendor, g.architecture, g.device, g.description, probe.webgl?.vendor, probe.webgl?.renderer, ...probe.system], g.isFallbackAdapter);
}

/** A readable adapter name for the manifest, e.g. "nvidia blackwell (ANGLE (NVIDIA, NVIDIA GeForce RTX 5080 ...))". */
export function adapterLabel(probe: AdapterProbe): string {
  const g = probe.webgpu!;
  const detail = g.description || g.device || probe.webgl?.renderer || probe.system.join(' ');
  return [g.vendor, g.architecture].filter(Boolean).join(' ') + (detail ? ` (${detail})` : '');
}

export function defaultChromePaths(platform: NodeJS.Platform, env: NodeJS.ProcessEnv): string[] {
  if (platform === 'win32') {
    return [env.PROGRAMFILES, env['PROGRAMFILES(X86)'], env.LOCALAPPDATA].filter((d): d is string => !!d)
      .map(d => join(d, 'Google', 'Chrome', 'Application', 'chrome.exe'));
  }
  if (platform === 'darwin') return ['/Applications/Google Chrome.app/Contents/MacOS/Google Chrome'];
  return ['/usr/bin/google-chrome-stable', '/usr/bin/google-chrome', '/usr/bin/chromium'];
}

/** The manifest with these records added or replaced, keys in a stable order. */
export function mergeManifest(existing: CaptureManifest, records: Record<string, CaptureRecord>): CaptureManifest {
  const all = { ...existing.captures, ...records };
  return { version: 1, captures: Object.fromEntries(Object.keys(all).sort().map(id => [id, all[id]])) };
}

// --- Chrome DevTools Protocol --------------------------------------------------------------------------------

type Json = Record<string, unknown>;
interface CdpMessage { id?: number; method?: string; params?: Json; result?: Json; error?: { message: string }; sessionId?: string }

class Cdp {
  private next = 0;
  private readonly pending = new Map<number, { resolve: (r: Json) => void; reject: (e: Error) => void; method: string }>();
  private readonly listeners = new Set<(m: CdpMessage) => void>();
  private readonly socket: WebSocket;
  private constructor(socket: WebSocket) {
    this.socket = socket;
    socket.addEventListener('message', event => {
      const message = JSON.parse(String(event.data)) as CdpMessage;
      if (message.id !== undefined) {
        const p = this.pending.get(message.id);
        this.pending.delete(message.id);
        if (message.error) p?.reject(new Error(`${p.method}: ${message.error.message}`)); else p?.resolve(message.result ?? {});
      } else for (const l of this.listeners) l(message);
    });
    socket.addEventListener('close', () => { for (const p of this.pending.values()) p.reject(new Error(`${p.method}: connection closed`)); this.pending.clear(); });
  }
  static connect(url: string): Promise<Cdp> {
    if (typeof WebSocket === 'undefined') throw new Error('this tool needs Node 22 or later (built-in WebSocket)');
    const socket = new WebSocket(url);
    return new Promise((ok, fail) => {
      socket.addEventListener('open', () => ok(new Cdp(socket)), { once: true });
      socket.addEventListener('error', () => fail(new Error(`cannot connect to ${url}`)), { once: true });
    });
  }
  send<T = Json>(method: string, params: Json = {}, sessionId?: string): Promise<T> {
    const id = ++this.next;
    this.socket.send(JSON.stringify({ id, method, params, ...(sessionId ? { sessionId } : {}) }));
    return new Promise((resolve, reject) => this.pending.set(id, { resolve: r => resolve(r as T), reject, method }));
  }
  on(listener: (m: CdpMessage) => void): () => void { this.listeners.add(listener); return () => this.listeners.delete(listener); }
  close() { this.socket.close(); }
}

const sleep = (ms: number) => new Promise(r => setTimeout(r, ms));

async function evaluate<T>(cdp: Cdp, session: string, expression: string): Promise<T> {
  const r = await cdp.send<{ result: { value?: T }; exceptionDetails?: { text: string; exception?: { description?: string } } }>(
    'Runtime.evaluate', { expression, awaitPromise: true, returnByValue: true }, session);
  if (r.exceptionDetails) throw new Error(r.exceptionDetails.exception?.description ?? r.exceptionDetails.text);
  return r.result.value as T;
}

/** A fresh tab with its own session, auto-accepting the heavy-scene confirmation dialogs. */
async function openTab(cdp: Cdp, width: number, height: number, dpr: number) {
  const { targetId } = await cdp.send<{ targetId: string }>('Target.createTarget', { url: 'about:blank' });
  const { sessionId } = await cdp.send<{ sessionId: string }>('Target.attachToTarget', { targetId, flatten: true });
  const off = cdp.on(m => {
    if (m.sessionId === sessionId && m.method === 'Page.javascriptDialogOpening') void cdp.send('Page.handleJavaScriptDialog', { accept: true }, sessionId).catch(() => {});
  });
  await cdp.send('Page.enable', {}, sessionId);
  await cdp.send('Emulation.setDeviceMetricsOverride', { width, height, deviceScaleFactor: dpr, mobile: false }, sessionId);
  await cdp.send('Emulation.setFocusEmulationEnabled', { enabled: true }, sessionId);
  await cdp.send('Page.bringToFront', {}, sessionId);
  return { sessionId, close: async () => { off(); await cdp.send('Target.closeTarget', { targetId }).catch(() => {}); } };
}

const PROBE = `(async () => {
  const out = { webgpu: null, webgl: null };
  if (navigator.gpu) {
    const a = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
    if (a) {
      const i = a.info || {};
      out.webgpu = { vendor: i.vendor || '', architecture: i.architecture || '', device: i.device || '', description: i.description || '',
        isFallbackAdapter: Boolean(a.isFallbackAdapter ?? i.isFallbackAdapter) };
    }
  }
  try {
    const gl = document.createElement('canvas').getContext('webgl2');
    const ext = gl && gl.getExtension('WEBGL_debug_renderer_info');
    if (gl) out.webgl = { vendor: String(gl.getParameter(ext ? ext.UNMASKED_VENDOR_WEBGL : gl.VENDOR)), renderer: String(gl.getParameter(ext ? ext.UNMASKED_RENDERER_WEBGL : gl.RENDERER)) };
  } catch {}
  return out;
})()`;

const LARGEST_CANVAS = `(() => {
  const area = r => r.width * r.height;
  const canvases = [...document.querySelectorAll('canvas')].map(c => c.getBoundingClientRect()).filter(r => area(r) > 0);
  if (!canvases.length) return null;
  const r = canvases.sort((a, b) => area(b) - area(a))[0];
  const x = Math.max(0, r.left), y = Math.max(0, r.top);
  return { x, y, width: Math.min(innerWidth, r.right) - x, height: Math.min(innerHeight, r.bottom) - y };
})()`;

const record = (seconds: number) => `(async () => {
  const canvases = [...document.querySelectorAll('canvas')].filter(c => c.width * c.height > 0);
  const canvas = canvases.sort((a, b) => b.width * b.height - a.width * a.height)[0];
  if (!canvas) throw new Error('no canvas to record');
  const type = ['video/webm;codecs=vp9', 'video/webm;codecs=vp8', 'video/webm'].find(t => MediaRecorder.isTypeSupported(t));
  if (!type) throw new Error('this browser cannot record WebM');
  const recorder = new MediaRecorder(canvas.captureStream(30), { mimeType: type, videoBitsPerSecond: 2000000 });
  const chunks = [];
  recorder.ondataavailable = e => { if (e.data.size) chunks.push(e.data); };
  const stopped = new Promise(r => { recorder.onstop = r; });
  recorder.start(250);
  await new Promise(r => setTimeout(r, ${Math.round(seconds * 1000)}));
  recorder.stop();
  await stopped;
  const bytes = new Uint8Array(await new Blob(chunks, { type }).arrayBuffer());
  let text = '';
  for (let i = 0; i < bytes.length; i += 0x8000) text += String.fromCharCode(...bytes.subarray(i, i + 0x8000));
  return { type, width: canvas.width, height: canvas.height, data: btoa(text) };
})()`;

async function waitReady(cdp: Cdp, session: string, timeoutMs: number) {
  const deadline = Date.now() + timeoutMs;
  while (Date.now() < deadline) {
    const state = await evaluate<{ ready: boolean; error: string | null } | null>(cdp, session,
      `(() => { const d = document.documentElement.dataset; return { ready: d.avbdCaptureReady === '1', error: d.avbdCaptureError || null }; })()`).catch(() => null);
    if (state?.error) throw new Error(`the page reported an error: ${state.error}`);
    if (state?.ready) return;
    await sleep(250);
  }
  throw new Error(`not ready after ${Math.round(timeoutMs / 1000)} s`);
}

async function startChrome(executable: string, headless: boolean): Promise<{ proc: ChildProcess; profile: string; wsUrl: string }> {
  const profile = mkdtempSync(join(tmpdir(), 'avbd-capture-'));
  const flags = [
    `--user-data-dir=${profile}`, '--remote-debugging-port=0', '--no-first-run', '--no-default-browser-check',
    '--disable-background-timer-throttling', '--disable-backgrounding-occluded-windows', '--disable-renderer-backgrounding',
    '--window-size=1280,800', ...(headless ? ['--headless=new'] : []), 'about:blank',
  ];
  const proc = spawn(executable, flags, { stdio: 'ignore' });
  const portFile = join(profile, 'DevToolsActivePort');
  for (let i = 0; i < 150; i++) {
    if (proc.exitCode !== null) throw new Error(`Chrome exited (code ${proc.exitCode}) before opening DevTools`);
    if (existsSync(portFile)) {
      const [port, path] = readFileSync(portFile, 'utf8').trim().split(/\r?\n/);
      if (port && path) return { proc, profile, wsUrl: `ws://127.0.0.1:${port}${path}` };
    }
    await sleep(200);
  }
  proc.kill();
  throw new Error('Chrome did not open its DevTools port within 30 s');
}

async function stopChrome(proc: ChildProcess, profile: string) {
  if (proc.exitCode === null) {
    const exited = new Promise(r => proc.once('exit', r));
    proc.kill();
    await Promise.race([exited, sleep(5000)]);
  }
  rmSync(profile, { recursive: true, force: true, maxRetries: 5, retryDelay: 500 });
}

async function main() {
  const args = parseArgs(process.argv.slice(2));
  if (args.help) { console.log(readFileSync(fileURLToPath(import.meta.url), 'utf8').split('\n').filter(l => l.startsWith('//')).map(l => l.slice(3)).join('\n')); return; }
  const jobs = selectJobs(args.only);
  if (args.list) {
    for (const { entry, recipe } of jobs) console.log(`${entry.id.padEnd(22)} ${recipeHash(recipe)}  ${recipe.output.padEnd(5)} ${recipe.url}`);
    return;
  }
  if (!args.base) throw new Error('--base <url> is required, e.g. --base http://127.0.0.1:5317');
  const gallery = new URL('examples/index.html', args.base.endsWith('/') ? args.base : `${args.base}/`).href;
  const executable = args.chrome ?? process.env.CHROME_PATH ?? defaultChromePaths(process.platform, process.env).find(p => existsSync(p));
  if (!executable) throw new Error('Chrome not found: pass --chrome <path> or set CHROME_PATH');

  const git = gitProvenance(ROOT);
  const commit = git.source === 'git' ? `${git.head}${git.dirty ? '-dirty' : ''}` : 'unknown';
  const { proc, profile, wsUrl } = await startChrome(executable, args.headless);
  const records: Record<string, CaptureRecord> = {};
  const failures: string[] = [];
  let cdp: Cdp | null = null;
  try {
    cdp = await Cdp.connect(wsUrl);
    const browser = (await cdp.send<{ product: string }>('Browser.getVersion')).product;
    const system = await cdp.send<{ gpu: { devices: { vendorString?: string; deviceString?: string }[] } }>('SystemInfo.getInfo').catch(() => null);
    const primary = system?.gpu.devices[0];
    const tab = await openTab(cdp, 800, 600, 1);
    await cdp.send('Page.navigate', { url: gallery }, tab.sessionId);
    await sleep(1500);
    const probe: AdapterProbe = { ...(await evaluate<Omit<AdapterProbe, 'system'>>(cdp, tab.sessionId, PROBE)), system: [primary?.vendorString, primary?.deviceString].filter((s): s is string => !!s) };
    await tab.close();
    const refusal = hardwareRefusal(probe);
    if (refusal) throw new Error(`refusing to capture: ${refusal}. Run on a machine whose browser uses a hardware GPU (see docs/MEDIA.md).`);
    const adapter = adapterLabel(probe);
    console.log(`${browser} on ${adapter}; source ${commit}; ${jobs.length} recipe(s)`);
    mkdirSync(args.out, { recursive: true });

    for (const { entry, recipe } of jobs) {
      const page = await openTab(cdp, recipe.size[0], recipe.size[1], recipe.dpr);
      try {
        const url = captureUrl(recipe, gallery);
        await cdp.send('Page.navigate', { url: url.href }, page.sessionId);
        await waitReady(cdp, page.sessionId, args.timeoutS * 1000);
        const clip = recipe.target === 'canvas' ? await evaluate<{ x: number; y: number; width: number; height: number } | null>(cdp, page.sessionId, LARGEST_CANVAS) : null;
        if (recipe.target === 'canvas' && !clip) throw new Error('no visible canvas');
        const shot = await cdp.send<{ data: string }>('Page.captureScreenshot', { format: 'webp', quality: 90, ...(clip ? { clip: { ...clip, scale: 1 } } : {}) }, page.sessionId);
        const still = `${entry.id}.webp`;
        writeFileSync(join(args.out, still), Buffer.from(shot.data, 'base64'));
        const width = Math.round((clip?.width ?? recipe.size[0]) * recipe.dpr), height = Math.round((clip?.height ?? recipe.size[1]) * recipe.dpr);
        let loop: string | undefined;
        if (recipe.output === 'loop') {
          const video = await evaluate<{ data: string }>(cdp, page.sessionId, record(recipe.seconds ?? 4));
          loop = `${entry.id}.webm`;
          writeFileSync(join(args.out, loop), Buffer.from(video.data, 'base64'));
        }
        records[entry.id] = { recipeHash: recipeHash(recipe), still, ...(loop ? { loop } : {}), width, height, commit, adapter, browser, date: new Date().toISOString() };
        console.log(`ok    ${entry.id}${loop ? ' (still + loop)' : ''}`);
      } catch (error) {
        failures.push(`${entry.id}: ${(error as Error).message}`);
        console.error(`FAIL  ${entry.id}: ${(error as Error).message}`);
      } finally {
        await page.close();
      }
    }
  } finally {
    cdp?.close();
    await stopChrome(proc, profile);
  }
  const manifestPath = join(args.out, MANIFEST_FILE);
  const existing = existsSync(manifestPath) ? parseManifest(JSON.parse(readFileSync(manifestPath, 'utf8'))) : { version: 1 as const, captures: {} };
  writeFileSync(manifestPath, `${JSON.stringify(mergeManifest(existing, records), null, 2)}\n`);
  console.log(`${Object.keys(records).length} captured, ${failures.length} failed; manifest ${manifestPath}`);
  if (failures.length) process.exitCode = 1;
}

if (process.argv[1] && import.meta.url === pathToFileURL(resolve(process.argv[1])).href) {
  main().catch(error => { console.error(`capture-gallery: ${(error as Error).message}`); process.exitCode = 1; });
}
