// Small sewn details in the mannequin's bind frame. The shirt is skinned,
// so only the trousers consume simulated particles in the linen ensemble.
import * as T from 'three/webgpu';
import { runwayFabric } from './runway-studio.ts';

type Point = [number,number,number];
export function linenShirt(skeleton: T.Skeleton) {
  const cotton = runwayFabric(0xebe5d8,false);
  const trim = runwayFabric(0xfaf7eb,false);
  const horn = new T.MeshStandardNodeMaterial({color:0x654632,roughness:.52});
  const meshes: T.SkinnedMesh[] = [];
  const slot = (name:string) => skeleton.bones.findIndex(b=>b.name===name);
  const spine = slot('spine'), hips = slot('hips');
  function panel(cols:number, rows:number, material:T.Material,
    at:(u:number,v:number)=>Point, arm = -1, cuff = false) {
    const p:number[]=[], indices:number[]=[], weights:number[]=[], faces:number[]=[];
    for (let j=0;j<=rows;j++) for (let i=0;i<=cols;i++) {
      const [x,y,z]=at(i/cols,j/rows);
      p.push(x,y,z);
      const f = arm<0 ? T.MathUtils.smoothstep(1.21-y,0,.21) : cuff ? 1 : T.MathUtils.smoothstep(j/rows,0,.45);
      indices.push(spine,arm<0?hips:arm,0,0);
      weights.push(1-f,f,0,0);
      const a=j*(cols+1)+i,b=a+cols+1;
      if(i<cols && j<rows) faces.push(a,b,a+1,b,b+1,a+1);
    }
    const g=new T.BufferGeometry();
    g.setAttribute('position',new T.Float32BufferAttribute(p,3));
    g.setAttribute('skinIndex',new T.Uint16BufferAttribute(indices,4));
    g.setAttribute('skinWeight',new T.Float32BufferAttribute(weights,4));
    g.setIndex(faces);
    g.computeVertexNormals();
    material.side=T.DoubleSide;
    const m=new T.SkinnedMesh(g,material);
    m.bindMode=T.DetachedBindMode;
    m.bind(skeleton,new T.Matrix4());
    m.frustumCulled=false;
    meshes.push(m);
  }
  // Camp collar shirt, open at the throat. Tuck the hem into the waistband.
  const levels = [
    [1.492,.072,.081],[1.463,.165,.109],[1.418,.222,.13],
    [1.35,.186,.142],[1.275,.176,.141],[1.18,.173,.132],
    [1.075,.181,.137],[1.046,.176,.129],[1.029,.165,.117],[.999,.145,.09],
  ];
  function shirt(u:number,v:number):Point {
    const k=Math.min(levels.length-2,Math.floor(v*9));
    const [y,x,z]=levels[k].map((a,i)=>T.MathUtils.lerp(a,levels[k+1][i],v*9-k));
    const gap=.57*Math.max(0,1-v*3);
    const a=gap+u*(Math.PI*2-2*gap);
    const fold=(.001+.002*v)*(Math.sin(13*a+v*3)+.5*Math.sin(19*a-v*4));
    return [(x+fold)*Math.sin(a),y+.003*v**4*Math.cos(a*5), (z+fold)*Math.cos(a)];
  }
  panel(84,54,cotton,shirt);
  for(const side of [-1,1]) {
    const arm=slot(side>0?'armL':'armR');
    const sleeve=(u:number,v:number):Point=>{
      const a=u*Math.PI*2;
      const cap=Math.min(1,v/.36);
      const r=(.076+.003*Math.sin(5*a+v))*Math.sin(cap*Math.PI/2);
      return [side*(.168+.055*v+r*Math.sin(a)),1.456-.293*v+.032*Math.sin(v*Math.PI)*Math.sin(a),r*Math.cos(a)];
    };
    panel(40,18,cotton,sleeve,arm);
    panel(40,3,trim,(u,v)=>{
      const [x,y,z]=sleeve(u,.89+.11*v);
      return [x+.003*side*Math.sin(u*2*Math.PI),y-.002,z+.003*Math.cos(u*2*Math.PI)];
    },arm,true);
    // Folded lapel from the nape to a point on the chest.
    panel(28,6,trim,(u,v)=>{
      const a=Math.PI*u;
      return [side*((.067+.053*v)*Math.sin(a)+(.027+.055*v)*u**6),
        1.506-.046*v-(.065+.085*v)*u**4,-(.082+.047*v)*Math.cos(a)+.035*u**4];
    });
  }
  panel(3,36,trim,(u,v)=>{
    const [,y,z]=shirt(0,1/3+v*2/3);
    return [(u-.5)*.022,y,z+.005];
  });
  for(let i=0;i<6;i++) {
    const [,y,z]=shirt(0,.365+.115*i);
    panel(16,8,horn,(u,v)=>[.008*Math.sin(v*Math.PI)*Math.cos(2*Math.PI*u),
      y+.008*Math.sin(v*Math.PI)*Math.sin(2*Math.PI*u),z+.011+.003*Math.cos(v*Math.PI)]);
  }
  return {meshes,materials:[cotton,trim,horn]};
}
