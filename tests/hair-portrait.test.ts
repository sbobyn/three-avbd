import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { test } from 'node:test';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import type { Mesh } from 'three/webgpu';
import { fitPortrait } from '../examples/hair-portrait.ts';

test('CC0 portrait has continuous temple widths, unchanged eye positions and a neck inside the collar', async () => {
  const bytes = readFileSync(new URL('../public/mannequins/hair-head.glb', import.meta.url));
  const asset = await new GLTFLoader().parseAsync(Uint8Array.from(bytes).buffer, '');
  const mesh = asset.scene.children[0] as Mesh;
  const g = mesh.geometry;
  const original = g.attributes.position.array.slice(), red = g.attributes.color.array.slice();
  fitPortrait(g);
  const p = g.attributes.position, c = g.attributes.color;
  const mask = g.attributes.eyeMask;
  assert.equal(p.count, mask.count);
  assert.equal(p.count, c.count);
  assert.equal(p.count, g.attributes.normal.count);
  assert.equal(p.count - original.length/3, 8*21);
  // Every cut edge must be stitched in both directions, including the new cap.
  const edges = new Set<string>(), idx = g.index!;
  for (let i=0; i<idx.count; i+=3) for (let j=0;j<3;j++) {
    const a=idx.getX(i+j), b=idx.getX(i+(j+1)%3);
    assert.ok(a<p.count && b<p.count && a!==b);
    assert.ok(!edges.has(a+':'+b));
    edges.add(a+':'+b);
  }
  for (const edge of edges) assert.ok(edges.has(edge.split(':').reverse().join(':')));
  const widths = [0,0,0,0];
  let eyes = 0;
  for (let i=0; i<p.count; i++) {
    const band = Math.floor(p.getY(i)*100)-1;
    if (band >= 0 && band < widths.length) widths[band] = Math.max(widths[band],Math.abs(p.getX(i)));
    const eye = red[3*i] > .7 || red[3*i] < .4;
    assert.equal(mask.getX(i), eye ? 1 : 0);
    // Limit sculpting to small corrections on the face below the brow.
    const j = 3*i;
    if (original[j+2] > .062 && original[j+1] < .009) {
      const shift = Math.hypot(p.getX(i)-original[j],p.getY(i)-original[j+1],p.getZ(i)-original[j+2]);
      assert.ok(shift < .002);
    }
    if (eye) {
      assert.deepEqual(p.array.slice(3*i,3*i+3), original.slice(3*i,3*i+3));
      eyes++;
    }
  }
  assert.ok(eyes>500);
  assert.ok(widths.every(r => r>.062 && r<.077));
  assert.ok(Math.max(...widths)-Math.min(...widths)<.009);
  assert.ok(g.boundingBox!.min.y < -.18);
  for (const a of [p,c,g.attributes.normal]) assert.ok(a.array.every(Number.isFinite));
});
