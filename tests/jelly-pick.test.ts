import assert from 'node:assert/strict';
import { test } from 'node:test';
import { Ray, Vector3 } from 'three/webgpu';
import { LATTICE, RADIUS } from '../examples/jelly-pour-scene.ts';
import { pickJelly, springPatch } from '../examples/jelly-pick.ts';

const piece = (z: number) => Float32Array.from(LATTICE.positions, (x,i) => x - .05 + (i%3 === 2 ? z : 0));
const ray = (x = 0, y = 0) => new Ray(new Vector3(x,y,1), new Vector3(0,0,-1));

test('nearest mould wins, and empty box corners do not capture a drag', () => {
  for (const [tray,compact] of [[true,false],[false,false],[false,true]]) {
    assert.equal(pickJelly(ray(), [piece(0),piece(.3)], RADIUS,true,tray,compact)?.piece,1);
    assert.equal(pickJelly(ray(), [piece(.3),piece(0)], RADIUS,true,tray,compact)?.piece,0);
    const corner = ray(.062,.06);
    assert.ok(pickJelly(corner,[piece(0)],RADIUS,false,tray,compact));
    assert.equal(pickJelly(corner,[piece(0)],RADIUS,true,tray,compact),null);
  }
});

test('picking follows the displaced lattice and the spring starts at rest', () => {
  const points = piece(0);
  for (let i=0;i<points.length;i+=3) points[i] += .2 + .3*points[i+1];
  assert.equal(pickJelly(ray(),[points],RADIUS,true,true),null);
  const hit = pickJelly(ray(.2),[points],RADIUS,true,true)!;
  const patch = springPatch(points,hit.point,1000);
  assert.equal(new Set(patch.indices).size,8);
  patch.indices.forEach((index,i) => {
    const restored = new Vector3().fromArray(patch.local,i*3).add(hit.point);
    assert.ok(restored.distanceTo(new Vector3().fromArray(points,index*3)) < 1e-8);
  });
  assert.ok(patch.stiffness > 0 && Number.isFinite(patch.stiffness));
  assert.equal(springPatch(points,hit.point,2000).stiffness,2*patch.stiffness);
});
