import { tiedCrown } from '../examples/hair-tied.ts';
import { portraitScalp } from '../examples/hair-scalp.ts';
import { layeredGroom } from '../examples/hair-quiff.ts';
import { layeredCuts } from '../examples/hair-layered.ts';
import { groom, STYLE_ORDER, STYLES, HEAD } from '../examples/hair-scene.ts';
import { DoubleSide, Raycaster, Vector3, type Material } from 'three';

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

test('the two portraits have distinct jaw profiles and root anchors on the actual scalp', async () => {
  const bytes = readFileSync(new URL('../public/mannequins/hair-head.glb', import.meta.url));
  const asset = await new GLTFLoader().parseAsync(Uint8Array.from(bytes).buffer, '');
  const source = asset.scene.children[0] as Mesh;
  const widths: number[] = [];
  for (const name of ['female','male'] as const) {
    const mesh = source.clone();
    const g = mesh.geometry = source.geometry.clone();
    (mesh.material as Material).side = DoubleSide;
    fitPortrait(g,name);
    const p = g.attributes.position;
    let jaw = 0;
    for (let i=0;i<p.count;i++) {
      if (p.getY(i)<-.05 && p.getY(i)>-.07 && p.getZ(i)>.02) jaw = Math.max(jaw,Math.abs(p.getX(i)));
      if (g.attributes.eyeMask.getX(i)) {
        assert.deepEqual(new Vector3().fromBufferAttribute(p,i),new Vector3().fromBufferAttribute(source.geometry.attributes.position,i));
      }
    }
    widths.push(jaw);
    const project = portraitScalp(g);
    const check = (positions:Float32Array,verts:number) => {
      const radii = project(positions,verts);
      assert.equal(radii.length,positions.length/(3*verts));
      assert.ok(radii.every(r=>r>.065 && r<.1));
      for(let i=0;i<radii.length;i+=97) {
        const dir = new Vector3().fromArray(positions,i*3*verts).sub(new Vector3(...HEAD)).normalize();
        const ray = new Raycaster(dir.clone().multiplyScalar(.2),dir.negate());
        const surface = .2-ray.intersectObject(mesh)[0].distance;
        assert.ok(Math.abs(surface-radii[i]-.001)<.0001);
      }
    };
    for (const style of STYLE_ORDER) check(groom(style,500).positions,STYLES[style].verts);
    for (const cut of layeredCuts) {
      const { rest } = layeredGroom(cut);
      check(rest.positions,rest.verts);
    }
    for (const style of ['low','ponytail'] as const) {
      const crown = tiedCrown(style,project);
      const hair = crown.group.children[0] as Mesh;
      assert.ok(hair.geometry.attributes.position.array.every(Number.isFinite));
      assert.ok(hair.geometry.attributes.normal.array.every(Number.isFinite));
      crown.dispose();
    }
    g.dispose();
  }
  assert.ok(widths[1] > widths[0]+.004);
});
