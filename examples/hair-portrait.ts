// Asset-specific rest-space corrections for the gallery's CC0 hair-head.glb.
// The separate eyeballs and the guides' reference collision sphere stay intact.
import { MathUtils, BufferGeometry, Float32BufferAttribute } from 'three/webgpu';

export function fitPortrait(head: BufferGeometry, model: 'male' | 'female' = 'female') {
  const p = head.getAttribute('position'), colour = head.getAttribute('color');
  const smooth = MathUtils.smoothstep;
  const eyes = new Float32Array(p.count);
  for (let i = 0; i < p.count; i++) {
    const x = Math.abs(p.getX(i))*1000, y = p.getY(i)*1000, z = p.getZ(i)*1000;
    const r = colour.getX(i);
    if (r < .4 || r > .7) {
      // The eyeballs are disconnected shells. Keep their catchlights off the lids.
      eyes[i] = 1;
      continue;
    }
    const skull = smooth(y, 9, 25) * smooth(x, 34, 76);
    if (skull) p.setX(i, p.getX(i) * (1 - .17*skull));
    // Colour zones in millimetres. Keep the warmth subtle under moving light.
    const spot = (cx:number, cy:number, w:number, h:number) => Math.exp(-(((x-cx)/w)**2 + ((y-cy)/h)**2));
    const front = smooth(z, 40, 78);
    const cheeks = front * (spot(43,-22,22,17) + .5*spot(0,-30,14,9));
    const socket = front * spot(31,2,21,10);
    const mouth = smooth(z, 86, 97) * (1-smooth(x,16,24));
    const seam = y+56.5+.65*Math.sin(x*.24);
    const lip = mouth * (1-smooth(Math.abs(seam),2,10-.24*Math.min(x,24)));
    const crease = mouth * (1-smooth(Math.abs(seam),.3,1.8));
    const nostril = smooth(z,94,100) * (1-smooth(z,104,109)) * spot(7,-32,5,3);
    // Follow the upper lid from the tear duct to the outer corner.
    const lid = y-3.9+.021*(x-31)**2;
    const lash = front * (1-smooth(x,40,45)) * smooth(x,19,25) * (1-smooth(Math.abs(lid),.25,1.4));
    const base = (1-.18*socket-.14*(1-smooth(y,-148,-80))) * (1-.42*lash-.48*nostril-.52*crease);
    colour.setXYZ(i, r*base*(1+.045*cheeks-.15*lip), colour.getY(i)*base*(1-.15*cheeks-.49*lip),
      colour.getZ(i)*base*(1-.09*cheeks-.26*lip));

    // Bring out the cheekbone above a softer hollow. Recess the bridge
    // and upper lip slightly while retaining the tip and Cupid's bow.
    const cheek = 1.65*spot(42,-17,17,10)-1.1*spot(46,-40,13,16);
    const nose = -1.35*spot(0,-12,8,13)+.8*spot(12,-29,5,5);
    const lips = -1.2*spot(0,-50,15,6)+.45*spot(5,-48,3,4)-.6*spot(0,-69,14,4);
    p.setZ(i, p.getZ(i)+.001*front*smooth(-y,7,15)*(1-smooth(-y,70,78))*(cheek+nose+lips));
    p.setY(i, p.getY(i)+.001*mouth*(.9*spot(19,-57,7,9)-.35*spot(0,-57,8,7)));
  }

  // Relax the sparse scalp rings only. Lock the eyelids, ears and lower face.
  const index = head.index!;
  const neighbours = Array.from({length:p.count}, () => new Set<number>());
  for (let i=0; i<index.count; i+=3) for (let j=0; j<3; j++) {
    const a = index.getX(i+j), b = index.getX(i+(j+1)%3);
    neighbours[a].add(b);
    neighbours[b].add(a);
  }
  for (let pass=0; pass<3; pass++) {
    const old = p.array.slice();
    neighbours.forEach((ring,i) => {
      const weight = .46*smooth(p.getY(i),.011,.024)*(1-smooth(p.getY(i),.045,.075));
      if (!weight || !ring.size) return;
      let x=0, y=0, z=0;
      for (const j of ring) { x+=old[j*3]; y+=old[j*3+1]; z+=old[j*3+2]; }
      const k = weight/ring.size;
      p.setXYZ(i, p.getX(i)*(1-weight)+k*x, p.getY(i)*(1-weight)+k*y, p.getZ(i)*(1-weight)+k*z);
    });
  }
  // Ease the flared last jaw loops into the circular neck cut. Preserve
  // the chin in front and the arch of the jaw above the throat.
  for (let i=0; i<p.count; i++) {
    const x=p.getX(i), y=p.getY(i), z=p.getZ(i);
    if (y>=-.066 || z>=.062) continue;
    const t=smooth(y,-.114,-.066);
    const radius=.0425+.006*t;
    const weight=(1-smooth(y,-.094,-.066))*(1-smooth(z,.028,.061));
    const factor=1+weight*(radius/Math.max(.001,Math.hypot(x,z))-1);
    p.setX(i,x*factor);
    p.setZ(i,z*factor);
  }
  // A second sculpt on the same CC0 topology. Work in millimetres and
  // preserve the eyelid socket, the neck seam and the upper guide surface.
  if (model === 'male') for (let i=0; i<p.count; i++) {
    if (eyes[i]) continue;
    const x=p.getX(i)*1000, y=p.getY(i)*1000, z=p.getZ(i)*1000;
    const a=Math.abs(x), front=smooth(z,14,70);
    const zone=(cx:number,cy:number,w:number,h:number) => Math.exp(-(((a-cx)/w)**2+((y-cy)/h)**2));
    const jaw=zone(50,-62,30,27)*smooth(y,-102,-73)*smooth(z,-30,16);
    const chin=zone(0,-84,34,19)*front;
    const brow=zone(24,14,24,8)*smooth(y,6,12)*front;
    const bridge=zone(0,-14,9,23)*front;
    const nose=zone(11,-29,7,7)*front;
    const dx=6.8*jaw + 3*zone(22,-82,12,17)*front + 1.4*nose + 1.7*zone(61,-16,18,14);
    const beard=front*smooth(-y,43,78)*(1-smooth(-y,87,104));
    p.setXYZ(i,(x+Math.sign(x)*smooth(a,0,17)*dx)*.001,
      (y-4.8*chin-1.6*jaw)*.001,(z+4.2*chin+3.4*brow+2.6*bridge+1.2*nose)*.001);
    colour.setXYZ(i,colour.getX(i)*(1-.135*beard),colour.getY(i)*(1-.082*beard),colour.getZ(i)*(1-.048*beard));
  }
  // Extend the 21-vertex cut with intermediate rings. With only one long
  // triangle strip, a turn collapses the throat and leaves a hard hinge.
  const positions = Array.from(p.array), colours = Array.from(colour.array);
  const rim = neighbours.flatMap((_,i) => p.getY(i)<-.117 ? [i] : []);
  const order = new Map(rim.map((v,i) => [v,i]));
  const rings = 8, triangles: number[] = [];
  for (let row=1; row<=rings; row++) {
    const t = row/rings;
    for (const i of rim) {
      const width = 1 + .29*t*t;
      positions.push(p.getX(i)*width, -.118-.087*t, p.getZ(i)*(1+.19*t*t)-.004*t);
      for (let k=0;k<3;k++) colours.push(colour.array[3*i+k]*(1-.18*t));
    }
  }
  const at = (i:number,row:number) => row ? p.count + (row-1)*rim.length + order.get(i)! : i;
  for (let i=0; i<index.count; i+=3) {
    const ids = [index.getX(i),index.getX(i+1),index.getX(i+2)];
    if (ids.every(id=>order.has(id))) {
      triangles.push(...ids.map(id=>at(id,rings)));
      continue;
    }
    triangles.push(...ids);
    for (let j=0;j<3;j++) {
      const a=ids[j], b=ids[(j+1)%3];
      if (!order.has(a) || !order.has(b)) continue;
      for (let k=0;k<rings;k++) {
        triangles.push(at(b,k),at(a,k),at(a,k+1),at(b,k),at(a,k+1),at(b,k+1));
      }
    }
  }
  head.setAttribute('position',new Float32BufferAttribute(positions,3));
  head.setAttribute('color',new Float32BufferAttribute(colours,3));
  const eyeMask = new Float32Array(positions.length/3);
  eyeMask.set(eyes);
  head.setAttribute('eyeMask',new Float32BufferAttribute(eyeMask,1));
  head.deleteAttribute('normal');
  head.setIndex(triangles);
  head.computeVertexNormals();
  head.computeBoundingBox();
  head.computeBoundingSphere();
}
