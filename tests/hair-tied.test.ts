import type { Mesh } from 'three/webgpu';
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { CUTS, HEAD, parseSettings, DEFAULTS, formatSettings, STYLES } from '../examples/hair-scene.ts';
import { tailGroom, tiePoint, tiedCrown } from '../examples/hair-tied.ts';

test('all six cuts survive a shared link', () => {
  for (const style of CUTS) assert.equal(parseSettings(formatSettings({...DEFAULTS,style})).style,style);
});

for (const style of ['low','ponytail'] as const) {
  test(style+' roots fill the elastic and lengths are equal across a chunk boundary', () => {
    const {verts,length}=STYLES[style], count=500;
    const make=()=>({positions:new Float32Array(count*verts*3),dirs:new Float64Array(count*3)});
    const a=make(), b=make();
    tailGroom(style,count,verts,length,0,count,a);
    tailGroom(style,count,verts,length,0,217,b);
    tailGroom(style,count,verts,length,217,count,b);
    assert.deepEqual(a,b);
    const p=a.positions;
    const [,y,z]=tiePoint(style);
    for(let c=0;c<count;c++) {
      const k=c*verts*3;
      assert.ok(Math.hypot(p[k],p[k+1]-HEAD[1]-y,p[k+2]-z)<.01501);
      for(let j=k+3;j<k+verts*3;j+=3) {
        const chord=Math.hypot(p[j]-p[j-3],p[j+1]-p[j-2],p[j+2]-p[j-1]);
        assert.ok(Math.abs(chord-length/(verts-1))<1e-6);
      }
    }
  });
  test(style+' crown and elastic follow the rotated skull together', () => {
    const crown=tiedCrown(style);
    try {
      crown.colour('brown');
      crown.update({rotation:[0,1,0,0],offset:[.1,0,0]});
      const mesh = crown.group.children[0] as Mesh;
      const indices = mesh.geometry.index!.array;
      // Neighbouring triangles must traverse their shared diagonal in
      // opposite directions or their lighting normals cancel.
      for (let i=0;i<indices.length;i+=6) {
        assert.equal(indices[i],indices[i+5]);
        assert.equal(indices[i+2],indices[i+3]);
      }
      const knot=crown.group.children[1];
      const positions=mesh.geometry.getAttribute('position');
      // The swept shell must leave the eyes clear and reach the elastic
      // on both sides, including the longer path to the low tie.
      let left=false, right=false;
      for(let i=0;i<positions.count;i++) {
        const x=positions.getX(i), y=positions.getY(i), z=positions.getZ(i);
        assert.ok(Number.isFinite(x+y+z));
        if(z>.067) assert.ok(y>.032);
        if(Math.abs(z-knot.position.z)<.007 && Math.hypot(x,y-knot.position.y)<.020) {
          if(x<-.001) left=true;
          if(x>.001) right=true;
        }
      }
      assert.ok(left && right);
      const p=crown.group.localToWorld(knot.position.clone());
      assert.ok(Math.abs(p.x-.1)<1e-6 && Math.abs(p.z+tiePoint(style)[2])<1e-6);
    } finally { crown.dispose(); }
  });
}
