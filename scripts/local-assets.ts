// Local-only assets for the Vite dev server (STE-3785): files that may not be committed, hosted or deployed (the
// SMPL body meshes, licensed for non-commercial research only) served at /local-assets/ from a directory outside the
// repository, $THREE_AVBD_LOCAL_ASSETS or by default ~/dev/three-avbd-assets. Dev server only (`apply: 'serve'`):
// the production build has no such route and nothing under it. Read-only: GET and HEAD of a file with an allowed
// extension, no directory listing, no dot files, nothing outside the directory (by path or symbolic link).
// docs/GALLERY_DESIGN.md "Local body meshes" says how a page uses it.

import { createReadStream, realpathSync, statSync } from 'node:fs';
import type { IncomingMessage, ServerResponse } from 'node:http';
import { homedir } from 'node:os';
import { extname, isAbsolute, join, relative, resolve } from 'node:path';
import type { Plugin } from 'vite';

export const LOCAL_ASSETS_URL = '/local-assets/';
export const LOCAL_ASSETS_ENV = 'THREE_AVBD_LOCAL_ASSETS';
/** The extensions served, and their types. */
const TYPES: Readonly<Record<string, string>> = { '.glb': 'model/gltf-binary' };

/** The directory served: the environment variable (a leading ~ is the home directory), else ~/dev/three-avbd-assets. */
export function localAssetsRoot(env: Record<string, string | undefined> = process.env, home: string = homedir()): string {
  const given = env[LOCAL_ASSETS_ENV]?.trim();
  return resolve(given ? given.replace(/^~(?=$|\/)/, home) : join(home, 'dev', 'three-avbd-assets'));
}

/**
 * The file a request URL names under `root`, or null when it names none that may be served: outside the prefix, not
 * decodable, a directory (trailing slash), an empty, `.` or `..` segment, a dot file, a backslash or NUL, or an
 * extension not in the list. A query string is ignored. Symbolic links are checked when serving (localAssetFile).
 */
export function resolveLocalAsset(root: string, url: string): string | null {
  if (!url.startsWith(LOCAL_ASSETS_URL)) return null;
  let path: string;
  try {
    path = decodeURIComponent(url.slice(LOCAL_ASSETS_URL.length).split(/[?#]/)[0]);
  } catch {
    return null;
  }
  if (!path || path.includes('\0') || path.includes('\\')) return null;
  const parts = path.split('/');
  if (parts.some((p) => p === '' || p.startsWith('.'))) return null;
  if (!Object.hasOwn(TYPES, extname(path).toLowerCase())) return null;
  const file = resolve(root, ...parts);
  const inside = relative(root, file);
  return inside && !inside.startsWith('..') && !isAbsolute(inside) ? file : null;
}

/** The file to serve and its type, or null: as resolveLocalAsset, and the file must exist, be a regular file and really lie under `root` (links followed). */
export function localAssetFile(root: string, url: string): { file: string; type: string; size: number } | null {
  const file = resolveLocalAsset(root, url);
  if (!file) return null;
  try {
    const real = realpathSync(file);
    const realRoot = realpathSync(root);
    const inside = relative(realRoot, real);
    if (!inside || inside.startsWith('..') || isAbsolute(inside)) return null;
    const stat = statSync(real);
    if (!stat.isFile()) return null;
    return { file: real, type: TYPES[extname(file).toLowerCase()], size: stat.size };
  } catch {
    return null;
  }
}

/** The middleware: anything under the prefix is a file served read-only or a 404 (never passed on to Vite's fallback page). */
export function localAssetsMiddleware(root: string) {
  return (req: IncomingMessage, res: ServerResponse, next: () => void): void => {
    const url = req.url ?? '';
    if (!url.startsWith(LOCAL_ASSETS_URL)) return next();
    const found = req.method === 'GET' || req.method === 'HEAD' ? localAssetFile(root, url) : null;
    if (!found) {
      res.statusCode = req.method === 'GET' || req.method === 'HEAD' ? 404 : 405;
      res.setHeader('Cache-Control', 'no-store');
      res.end();
      return;
    }
    res.statusCode = 200;
    res.setHeader('Content-Type', found.type);
    res.setHeader('Content-Length', String(found.size));
    res.setHeader('Cache-Control', 'no-store');
    res.setHeader('X-Content-Type-Options', 'nosniff');
    if (req.method === 'HEAD') {
      res.end();
      return;
    }
    createReadStream(found.file).on('error', () => res.destroy()).pipe(res);
  };
}

/** The Vite plugin: the dev server only (absent from builds and previews). */
export function localAssets(): Plugin {
  return {
    name: 'local-assets',
    apply: 'serve',
    configureServer(server) {
      server.middlewares.use(localAssetsMiddleware(localAssetsRoot()));
    },
  };
}
