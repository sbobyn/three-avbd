import assert from 'node:assert/strict';
import { test } from 'node:test';
import { PerspectiveCamera, Vector3 } from 'three/webgpu';
import { hairFrame, nextHairSettings } from '../examples/hair-panel.ts';
import { A_MAX_GUIDES, DEFAULTS } from '../examples/hair-scene.ts';

test('the camera centres the bust beside the desktop card or below the mobile card', () => {
  for (const [width, height] of [[1440, 900], [810, 1050], [390, 844], [640, 360]]) {
    for (const open of [true, false]) {
      const panel = { right: 364, bottom: Math.min(520, height * .4 + 12) };
      const { w, h, left, top, zoom } = hairFrame(width, height, panel, open);
      const camera = new PerspectiveCamera(35, w / h, .02, 50);
      camera.zoom = zoom;
      camera.setViewOffset(w, h, -left / 2, -top / 2, w, h);
      const projected = new Vector3(0, 0, -1.23).project(camera);
      const insetX = open && width > 780 ? panel.right : 0;
      const insetY = open && width <= 780 ? panel.bottom : 0;
      assert.ok(Math.abs((projected.x + 1) * w / 2 - (width + insetX) / 2) < 1e-7);
      assert.ok(Math.abs((1 - projected.y) * h / 2 - (height + insetY) / 2) < 1e-7);
      for (const x of [-.25, .25]) {
        for (const y of [-.29, .29]) {
          const p = new Vector3(x, y, -1.1).project(camera);
          assert.ok((p.x + 1) * w / 2 > insetX && p.x < 1);
          assert.ok((1 - p.y) * h / 2 > insetY && p.y > -1);
        }
      }
    }
  }
});

test('changes during a build retain the requested style and cap guides before entering AVBD', () => {
  const original = { ...DEFAULTS, guides: 20000 };
  const long = nextHairSettings(original, null, { style: 'long' });
  const switched = nextHairSettings(original, long, { method: 'A' });
  const during = nextHairSettings(original, switched, { guides: 10000 });
  assert.deepEqual(during, { ...original, style: 'long', method: 'A', guides: A_MAX_GUIDES });
  assert.deepEqual(nextHairSettings(original, during, {}), during);
  assert.equal(nextHairSettings(original, during, { method: 'S', guides: 20000 }).guides, 20000);
  assert.equal(long.guides, 20000);
  assert.equal(original.style, DEFAULTS.style);
});
