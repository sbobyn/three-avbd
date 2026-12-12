import assert from 'node:assert/strict';
import { test } from 'node:test';
import { Matrix4, Vector3 } from 'three/webgpu';
import { vec3 } from 'three/tsl';
import { advanceTray, JELLY, LATTICE, layout, RADIUS, TRAY } from '../examples/jelly-pour-scene.ts';
import { latticePoint, MOULDS, mould, usesDenseMoulds } from '../examples/jelly-mould.ts';
import { mouldGeometry, mouldMaterial } from '../examples/jelly-surface.ts';

test('tray is 2×2, previous pours keep their layout, large counts use the light surface', () => {
  assert.equal(layout(TRAY).across, 2);
  assert.equal(layout(TRAY).waves, 1);
  assert.equal(layout(64).across, 4);
  assert.equal(layout(512).across, 8);
  for (const n of [4,64,128,256,512]) {
    assert.equal(usesDenseMoulds(n), n <= 64);
  }
  assert.ok(mould(0, RADIUS, false, true).index.length < mould(0, RADIUS, false).index.length);
});

test('all moulds are closed oriented surfaces with finite smooth normals, no degenerate faces and distinct profiles', () => {
  for (const [hero,compact] of [[true,false],[false,false],[false,true]]) {
    const names = new Set<string>();
    for (let i = 0; i < MOULDS.length; i++) {
      const m = mould(i, RADIUS, hero, compact);
      names.add(m.position.join(','));
      assert.ok(m.coat.includes(0) && m.coat.includes(1));
      const edges = new Map<string,number>();
      const v = (j: number) => new Vector3().fromArray(m.position,j*3);
      let volume = 0;
      for (let j = 0; j < m.index.length; j += 3) {
        const [a,b,c] = m.index.slice(j,j+3);
        for (const [p,q] of [[a,b],[b,c],[c,a]]) {
          const key = p + ':' + q;
          assert.ok(!edges.has(key));
          edges.set(key, 1);
        }
        const face = v(b).sub(v(a)).cross(v(c).sub(v(a)));
        assert.ok(face.length() > 1e-8);
        volume += face.dot(v(a)) / 6;
      }
      assert.ok(volume > 2 && volume < 8);
      for (const key of edges.keys()) assert.ok(edges.has(key.split(':').reverse().join(':')));
      const g = mouldGeometry([37], i, RADIUS, hero, compact);
      assert.equal(g.index!.count, m.index.length);
      for (let j = 0; j < g.attributes.normal.count; j++) {
        const normal = new Vector3().fromBufferAttribute(g.attributes.normal, j);
        assert.ok(Math.abs(normal.length() - 1) < 1e-5);
      }
      g.dispose();
    }
    assert.equal(names.size, MOULDS.length);
  }
});

test('cell binding reproduces translated, rotated and sheared skin without sampling another piece', () => {
  const matrix = new Matrix4().makeRotationY(.63).multiply(new Matrix4().makeShear(.15, .12, 0, 0, -.1, .09)).scale(new Vector3(.95,1.12,.85)).setPosition(2,3,-4);
  const deformed = Array.from({length:64}, (_,k) => new Vector3().fromArray(LATTICE.positions,3*k).applyMatrix4(matrix));
  for (const radius of [RADIUS*.8, RADIUS, RADIUS*1.2]) {
    const firsts = [77,266,511,2048];
    const g = mouldGeometry(firsts, 0, radius, true);
    const cell = g.attributes.jellyCell;
    const ids = new Set(firsts);
    for (let i = 0; i < cell.count; i++) {
      const base = cell.getX(i);
      const first = firsts.find(s => base >= s && base < s+64);
      assert.ok(first !== undefined);
      ids.delete(first);
      const local = base - first;
      const x = cell.getY(i), y = cell.getZ(i), z = cell.getW(i);
      const corners = [0,1,4,5,16,17,20,21];
      const p = new Vector3();
      for (const [j,offset] of corners.entries()) {
        const w = (j&1 ? x : 1-x)*(j&2 ? y : 1-y)*(j&4 ? z : 1-z);
        assert.ok(local+offset < 64);
        p.addScaledVector(deformed[local+offset],w);
      }
      const expected = new Vector3().fromBufferAttribute(g.attributes.position,i)
        .multiplyScalar(JELLY.side/2 + radius).addScalar(JELLY.side/2).applyMatrix4(matrix);
      assert.ok(p.distanceTo(expected) < 1e-7);
    }
    assert.equal(ids.size,0);
    g.dispose();
  }
});

test('neighboring cell limits agree along a deformed cell face', () => {
  const h = JELLY.side/2 + RADIUS;
  const field = (x: number) => {
    const [base, u, v, w] = latticePoint(x, -.29, .64, RADIUS);
    return [0,1,4,5,16,17,20,21].reduce((sum, offset, j) =>
      sum + Math.sin(base + offset)*(j&1 ? u : 1-u)*(j&2 ? v : 1-v)*(j&4 ? w : 1-w), 0);
  };
  for (const sign of [-1,1]) {
    const boundary = sign*JELLY.side / 6 / h;
    assert.ok(Math.abs(field(boundary-1e-8)-field(boundary+1e-8)) < 1e-6);
  }
});

test('physical skin builds its position and both normal graphs without a renderer', () => {
  const material = mouldMaterial(i => vec3(i,i,i), vec3(1).x);
  assert.ok(material.useTransmission && material.useClearcoat);
  assert.ok(material.positionNode && material.normalNode);
  assert.equal(material.clearcoatNormalNode,material.normalNode);
  material.dispose();
});

test('a tray jiggle releases gravity on the eighth step, including a two-step frame across the boundary', () => {
  const samples: number[] = [];
  let carry = 0;
  const world = {
    dt: 1/120, stepCount: 17, gravity: [0,10,0] as [number,number,number],
    update(seconds: number) {
      carry += seconds;
      const before = this.stepCount;
      while (carry >= this.dt) {
        samples.push(this.gravity[1]);
        this.stepCount++;
        carry -= this.dt;
      }
      return this.stepCount - before;
    },
  };
  const end = world.stepCount + 8;
  for (const n of [1,2,2,2,.5,2,1.5]) advanceTray(world, world.dt*n, end, [0,-9.81,0]);
  assert.deepEqual(samples.slice(0, 8), Array(8).fill(10));
  assert.deepEqual(samples.slice(8), [-9.81,-9.81,-9.81]);
});
