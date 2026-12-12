import assert from 'node:assert/strict';
import test from 'node:test';
import { readFile } from 'node:fs/promises';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { Vector3 } from 'three/webgpu';
import { readStudio } from '../examples/studio-skin.ts';
import { studioContact, alignStudio } from '../examples/studio-contact.ts';
import { CAPE, capeLocal, makeSkeleton, PROXIES as crowd } from '../examples/cape-crowd-scene.ts';
import { makeMannequin, poseMannequin, walkerStart, gaitAt, PACE, OUTFITS, garmentShape, THICKNESS, type OutfitName } from '../examples/fashion-runway-scene.ts';
import { nearestGap, proxyShapes } from '../examples/fashion-runway-shapes.ts';
import { runwaySkin } from '../examples/runway-skin.ts';

for (const sex of ['male','female']) {
  for (const detail of ['hero','standard','crowd']) test(`${sex} ${detail} fitted contact frames`,async () => {
    const file = await readFile(new URL(`../public/mannequins/${sex}-${detail}.glb`,import.meta.url));
    const model = readStudio((await new GLTFLoader().parseAsync(Uint8Array.from(file).buffer,'')).scene);
    const fit = studioContact(model);
    assert.deepEqual(fit.compact.map(s=>s.bone),crowd.map(s=>s.bone));
    const simple = makeSkeleton();
    alignStudio(simple.bones,fit);
    for (const {bones} of [simple,makeMannequin(fit)]) {
      for (const side of ['L','R']) {
        for (const [driver,role] of [['arm','upperArm'],['forearm','forearm']]) {
          const pivot = new Vector3(...model.pivots.get(role+side)!);
          const actual = bones.find(b=>b.name===driver+side)!.getWorldPosition(new Vector3());
          assert.ok(actual.distanceTo(pivot)<1e-6);
        }
      }
    }
    for (const s of [...fit.proxies,...fit.compact]) {
      assert.ok('capsule' in s ? s.capsule.radius>0 && s.capsule.radius<.13 : 'sphere' in s);
    }
    function checkShoulders(points: Vector3[]) {
      const middle = points[Math.floor(points.length / 2)];
      for (const side of ['R', 'L']) {
        const end = points[side === 'R' ? 0 : points.length - 1];
        const [x, y] = fit.pivots.get('upperArm' + side)!;
        assert.ok(Math.abs(end.x - x) < .01 && Math.abs(end.z) < .03, 'collar reaches shoulder');
        assert.ok(end.y - y > .04 && end.y - y < .08, 'cloth sits above the arm joint');
        assert.ok(middle.y > end.y && middle.z < end.z - .07, 'collar wraps behind the nape');
      }
    }
    const cape = capeLocal(fit);
    checkShoulders(Array.from({ length: CAPE.nx }, (_, i) => new Vector3().fromArray(cape, 3 * i)));
    assert.ok(cape[cape.length - 1] < cape[2] && cape[cape.length - 3] > Math.abs(cape[0]));
    if (detail!=='hero') return;
    const {root,bones,skeleton} = makeMannequin(fit);
    const mesh = runwaySkin(model,skeleton).meshes[0];
    for (let k=0;k<model.positions.length/3;k+=13) {
      const p = mesh.getVertexPosition(k,new Vector3());
      assert.ok(p.distanceTo(new Vector3().fromArray(model.positions,k*3))<1e-5);
    }
    poseMannequin(root,bones,gaitAt(PACE.start),walkerStart(),fit);
    const shapes = proxyShapes(bones,fit.proxies);
    for (const name of Object.keys(OUTFITS) as OutfitName[]) {
      const s = garmentShape(name,root,bones,fit);
      if (name === 'cape') {
        assert.equal(s.pins.vertices.length, 21);
        checkShoulders(s.pins.vertices.map(i => root.worldToLocal(new Vector3().fromArray(s.positions, 3 * i))));
      }
      for (let i=0;i<s.positions.length;i+=3) {
        assert.ok(nearestGap(s.positions.slice(i,i+3),THICKNESS,shapes).gap>.001,name);
      }
      for (let k=0;k<s.index.length;k+=3) {
        const [a,b,c] = s.index.slice(k,k+3).map(i=>new Vector3().fromArray(s.positions,i*3));
        assert.ok(b.sub(a).cross(c.sub(a)).length()>1e-9,name+' collapsed triangle');
      }
    }
    mesh.geometry.dispose();
    mesh.material.dispose();
    skeleton.dispose();
  });
}

test('the linen shirt follows the torso and keeps the button placket together', async () => {
  const { linenShirt } = await import('../examples/runway-tailoring.ts');
  const {skeleton,bones,root} = makeMannequin();
  const shirt = linenShirt(skeleton);
  try {
    const buttons = shirt.meshes.slice(-6);
    const points = () => buttons.map(m=>m.getVertexPosition(0,new Vector3()));
    const start = points();
    assert.ok(start.every((p,i)=>!i || p.y<start[i-1].y));
    bones[0].position.x += .2;
    root.updateMatrixWorld(true);
    points().forEach((p,i)=>assert.ok(p.distanceTo(start[i].add(new Vector3(.2,0,0)))<1e-6));
    // A raised arm must carry both edges of the cuff with the sleeve.
    bones.find(b=>b.name==='armR')!.rotation.z = -1.1;
    root.updateMatrixWorld(true);
    for (const [row,trim] of [[16,0],[18,3]]) {
      for (let i=0;i<=40;i++) {
        const sleeve = shirt.meshes[1].getVertexPosition(row*41+i,new Vector3());
        const cuff = shirt.meshes[2].getVertexPosition(trim*41+i,new Vector3());
        assert.ok(sleeve.distanceTo(cuff)<.005);
      }
    }
    for (const m of shirt.meshes) {
      const v = new Vector3();
      for (let i=0;i<m.geometry.attributes.position.count;i++) {
        assert.ok(Number.isFinite(m.getVertexPosition(i,v).lengthSq()));
      }
    }
  } finally {
    for (const m of shirt.meshes) m.geometry.dispose();
    for (const m of shirt.materials) m.dispose();
    skeleton.dispose();
  }
});
