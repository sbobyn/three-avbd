// The dev server's local-only assets route (scripts/local-assets.ts, STE-3785): the directory it serves, which URLs
// name a servable file (no traversal, no dot files, no directories, only listed extensions), symbolic links that
// leave the directory refused, and the middleware answering read-only with 404 for anything else under its prefix
// (never Vite's fallback page). Disposable fixtures in a temporary directory; no real asset is read.
import assert from 'node:assert/strict';
import { mkdirSync, mkdtempSync, realpathSync, rmSync, symlinkSync, writeFileSync } from 'node:fs';
import { createServer, request } from 'node:http';
import type { AddressInfo } from 'node:net';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { after, test } from 'node:test';
import { localAssetFile, localAssets, localAssetsMiddleware, localAssetsRoot, LOCAL_ASSETS_ENV, resolveLocalAsset } from '../scripts/local-assets.ts';

const base = realpathSync(mkdtempSync(join(tmpdir(), 'three-avbd-local-assets-')));
after(() => rmSync(base, { recursive: true, force: true }));
const root = join(base, 'assets');
mkdirSync(join(root, 'smpl', 'gltf'), { recursive: true });
writeFileSync(join(root, 'smpl', 'gltf', 'body.glb'), 'glTF-fixture');
writeFileSync(join(root, 'notes.txt'), 'not served');
writeFileSync(join(root, '.hidden.glb'), 'hidden');
mkdirSync(join(root, 'dir.glb'));
writeFileSync(join(base, 'outside.glb'), 'outside');
symlinkSync(join(base, 'outside.glb'), join(root, 'escape.glb'));
symlinkSync(join(root, 'smpl', 'gltf', 'body.glb'), join(root, 'inside-link.glb'));

test('local assets: the directory is the environment variable (~ expanded) or ~/dev/three-avbd-assets', () => {
  assert.equal(localAssetsRoot({}, '/home/someone'), '/home/someone/dev/three-avbd-assets');
  assert.equal(localAssetsRoot({ [LOCAL_ASSETS_ENV]: '  ' }, '/home/someone'), '/home/someone/dev/three-avbd-assets');
  assert.equal(localAssetsRoot({ [LOCAL_ASSETS_ENV]: '~/elsewhere' }, '/home/someone'), '/home/someone/elsewhere');
  assert.equal(localAssetsRoot({ [LOCAL_ASSETS_ENV]: '/srv/assets/' }, '/home/someone'), '/srv/assets');
});

test('local assets: only listed files strictly inside the directory are named; traversal, dot files and directories are not', () => {
  assert.equal(resolveLocalAsset(root, '/local-assets/smpl/gltf/body.glb'), join(root, 'smpl', 'gltf', 'body.glb'));
  assert.equal(resolveLocalAsset(root, '/local-assets/smpl/gltf/body.glb?v=1#x'), join(root, 'smpl', 'gltf', 'body.glb'));
  assert.equal(resolveLocalAsset(root, '/local-assets/smpl/gltf/BODY.GLB'), join(root, 'smpl', 'gltf', 'BODY.GLB'));
  for (const url of [
    '/other/smpl/gltf/body.glb', '/local-assets/', '/local-assets/smpl/', '/local-assets/smpl/gltf/',
    '/local-assets/../outside.glb', '/local-assets/smpl/../../outside.glb', '/local-assets/%2e%2e/outside.glb',
    '/local-assets/smpl/%2e%2e%2f%2e%2e%2foutside.glb', '/local-assets/..%5coutside.glb', '/local-assets/smpl//gltf/body.glb',
    '/local-assets/./smpl/gltf/body.glb', '/local-assets/.hidden.glb', '/local-assets/notes.txt', '/local-assets/body.glb%00.txt',
    '/local-assets/%E0%A4%A', '/local-assets//etc/passwd.glb', `/local-assets/${encodeURIComponent(join(base, 'outside.glb'))}`,
  ]) assert.equal(resolveLocalAsset(root, url), null, url);
});

test('local assets: a served file exists, is a regular file and stays inside through symbolic links', () => {
  assert.deepEqual(localAssetFile(root, '/local-assets/smpl/gltf/body.glb'), { file: join(root, 'smpl', 'gltf', 'body.glb'), type: 'model/gltf-binary', size: 12 });
  assert.equal(localAssetFile(root, '/local-assets/inside-link.glb')?.file, join(root, 'smpl', 'gltf', 'body.glb'));
  assert.equal(localAssetFile(root, '/local-assets/escape.glb'), null, 'a link out of the directory');
  assert.equal(localAssetFile(root, '/local-assets/dir.glb'), null, 'a directory');
  assert.equal(localAssetFile(root, '/local-assets/missing.glb'), null);
  assert.equal(localAssetFile(join(base, 'no-such-dir'), '/local-assets/smpl/gltf/body.glb'), null, 'no directory at all');
});

test('local assets: the middleware serves files read-only, 404s the rest of its prefix and passes other URLs on', async () => {
  const handle = localAssetsMiddleware(root);
  const server = createServer((req, res) => handle(req, res, () => { res.statusCode = 200; res.end('fallback'); }));
  await new Promise<void>((done) => server.listen(0, '127.0.0.1', done));
  const at = `http://127.0.0.1:${(server.address() as AddressInfo).port}`;
  try {
    const ok = await fetch(`${at}/local-assets/smpl/gltf/body.glb`);
    assert.equal(ok.status, 200);
    assert.equal(ok.headers.get('content-type'), 'model/gltf-binary');
    assert.equal(ok.headers.get('cache-control'), 'no-store');
    assert.equal(await ok.text(), 'glTF-fixture');
    const head = await fetch(`${at}/local-assets/smpl/gltf/body.glb`, { method: 'HEAD' });
    assert.equal(head.status, 200);
    assert.equal(head.headers.get('content-length'), '12');
    // Sent as written (fetch would resolve dot segments before sending)
    const raw = (path: string) => new Promise<{ status: number; body: string }>((done, fail) => {
      const req = request({ host: '127.0.0.1', port: (server.address() as AddressInfo).port, path }, (res) => {
        let body = '';
        res.on('data', (c) => { body += c; }).on('end', () => done({ status: res.statusCode ?? 0, body }));
      });
      req.on('error', fail).end();
    });
    for (const path of ['/local-assets/', '/local-assets/smpl/', '/local-assets/notes.txt', '/local-assets/escape.glb', '/local-assets/../outside.glb', '/local-assets/%2e%2e/outside.glb', '/local-assets/missing.glb']) {
      const r = await raw(path);
      assert.equal(r.status, 404, path);
      assert.equal(r.body, '', `${path}: no body, no listing`);
    }
    assert.equal((await fetch(`${at}/local-assets/smpl/gltf/body.glb`, { method: 'PUT', body: 'x' })).status, 405);
    assert.equal(await (await fetch(`${at}/examples/index.html`)).text(), 'fallback');
  } finally {
    await new Promise((done) => server.close(done));
  }
});

test('local assets: the plugin is the dev server only', () => {
  assert.equal(localAssets().apply, 'serve');
});
