// The knot moves with the skull. Only the free length below the elastic is simulated.
import type { PortraitScalp } from './hair-scalp.ts';
import * as THREE from 'three/webgpu';
import { HEAD, headCentreAt, type Pose, type Style, type V3 } from './hair-scene.ts';
import { HAIR_COLOURS } from './hair-look-shading.ts';

export type Tied = 'ponytail' | 'low';
export const tied = (style: Style): style is Tied => style === 'ponytail' || style === 'low';
export function tiePoint(style: Tied): V3 {
  return style === 'ponytail' ? [0,.055,-.108] : [0,-.044,-.109];
}

// A sunflower disc gives quasi-uniform roots, including at low guide counts.
// Neighbour searches use the two disc coordinates, with no wrap across the rim.
export function tailGroom(style:Tied, count:number, verts:number, length:number, first:number, end:number,
    out:{positions:Float32Array; dirs:Float64Array}) {
  const [,y,z] = tiePoint(style);
  for (let i=first; i<end; i++) {
    const a = i * 2.399963229728653, r = Math.sqrt((i+.5)/count);
    const x = r*Math.cos(a), v = r*Math.sin(a);
    out.dirs.set([x,v,0],3*i);
    let px = x*.015, py = HEAD[1]+y+v*.015, pz = z;
    const h = length/(verts-1);
    for (let k=0;k<verts;k++) {
      out.positions.set([px,py,pz],3*(i*verts+k));
      const s = k*h;
      const bend = (style==='low' ? .98 : 1.84)*Math.exp(-s/.055) + .08;
      const spread = .24*Math.exp(-s/.115);
      const dx = x*spread+.045*Math.sin(32*s+v);
      const dy = -Math.cos(bend)+v*spread*Math.sin(bend);
      const dz = -Math.sin(bend)-v*spread*Math.cos(bend);
      const scale = h/Math.hypot(dx,dy,dz);
      px+=scale*dx; py+=scale*dy; pz+=scale*dz;
    }
  }
}

// Interpolate the hairline to the tie along the skull. Preserve a small band
// of irregular baby hairs, and gather the nape upward under the knot.
export function tiedCrown(style:Tied, scalp?: PortraitScalp) {
  const group = new THREE.Group();
  const tie = new THREE.Vector3(...tiePoint(style));
  const axis = tie.clone().normalize();
  const edge = new THREE.Vector3(), point = new THREE.Vector3();
  const rows=40, count=960;
  const positions = new Float32Array(count*(rows+1)*3);
  const locks = new Float32Array(count);
  const shell:number[] = [];
  const noise = (i:number) => THREE.MathUtils.euclideanModulo(Math.sin(i*12.9898)*43758.5453,1);
  for (let i=0;i<count;i++) {
    const a = 2*Math.PI*(i+.52*(noise(i+224)-.5))/count, c=Math.cos(a);
    const brow = THREE.MathUtils.smoothstep(c,.25,.9);
    const peak = Math.exp(-(((Math.sin(a)+.11)/.23)**2))*brow;
    const lock = Math.sin(17*a+1.9*Math.sin(4*a))+.45*Math.sin(33*a+Math.cos(9*a));
    locks[i] = lock;
    const height = -.035+.079*brow+.019*c + .054*Math.exp(-((c-.015)**2)/.108)
      - .007*peak + .0013*Math.sin(9*a)+.0006*Math.sin(47*a)
      + .001*lock - .003*noise(i+329)**4;
    const radial = Math.sqrt(1-(height/.108)**2);
    edge.set(Math.sin(a)*radial,height/.108,c*radial);
    const theta = Math.acos(THREE.MathUtils.clamp(edge.dot(axis),-1,1));
    // Sweep a little more volume over the long side of the front hairline.
    // Ridges and their darker grooves follow the same locks into the elastic.
    const lift = .005*Math.sin(7*a+.5*Math.sin(a*3))+.0038*lock
      + .046*brow*THREE.MathUtils.smoothstep(Math.sin(a),-.25,.35);
    for(let j=0;j<=rows;j++) {
      const t=j/rows, u=t*.94;
      point.copy(edge).multiplyScalar(Math.sin((1-u)*theta)).addScaledVector(axis,Math.sin(u*theta)).normalize();
      const vol=1+(.055+lift)*Math.sin(t*Math.PI);
      point.x+=.039*brow*Math.sin(2*Math.PI*t)*(1-t);
      point.x*=.082*vol; point.y*=.109*vol; point.z*=.101*vol;
      const nape = THREE.MathUtils.smoothstep(-point.z,.035,.095)*(1-THREE.MathUtils.smoothstep(point.y,-.052,.006));
      point.z+=.016*nape;
      point.x*=1-.16*nape;
      point.lerp(tie,THREE.MathUtils.smoothstep(t,.81,1));
      // Flow above the ears, feather toward the temple rather than cutting across it.
      point.y+=.018*Math.exp(-(((point.z+.011)/.035)**2))*THREE.MathUtils.smoothstep(Math.abs(point.x),.05,.076)*(1-THREE.MathUtils.smoothstep(point.y,0,.04));
      const k = i*(rows+1)+j;
      point.toArray(positions,k*3);
      if (j) {
        const next=((i+1)%count)*(rows+1)+j;
        shell.push(k-1,k,next,next,next-1,k-1);
      }
    }
  }
  if (scalp) {
    // The gathered crown is modelled around the tie, so only fit the front
    // edge and the temples. The nape runs down onto the neck.
    const roots = new Float32Array(3*count);
    for (let i=0; i<count; i++) {
      point.fromArray(positions,3*i*(rows+1));
      roots.set([point.x,point.y+HEAD[1],point.z],3*i);
    }
    const radii = scalp(roots,1);
    for (let i=0; i<count; i++) {
      edge.fromArray(positions,3*i*(rows+1));
      const blend = THREE.MathUtils.smoothstep(edge.y,-.012,.009);
      edge.multiplyScalar(blend*(radii[i]/edge.length()-1));
      for (let j=0; j<rows*.15; j++) {
        const k = 3*(i*(rows+1)+j);
        point.fromArray(positions,k).addScaledVector(edge,1-THREE.MathUtils.smoothstep(j/rows,0,.15)).toArray(positions,k);
      }
    }
  }
  const base = new THREE.BufferGeometry();
  base.setAttribute('position',new THREE.BufferAttribute(positions,3));
  base.setIndex(shell);
  base.computeVertexNormals();
  // The last ring converges at one point. Average each strand normal with
  // its neighbours so narrow triangles do not give a woven highlight.
  const normals = base.getAttribute('normal'), original = normals.array.slice();
  const n = new THREE.Vector3();
  for (let i=0;i<count;i++) for(let j=0;j<rows;j++) {
    n.set(0,0,0);
    for (let d=-3;d<=3;d++) {
      const k = 3*(((i+d+count)%count)*(rows+1)+j);
      n.x+=original[k]; n.y+=original[k+1]; n.z+=original[k+2];
    }
    n.normalize();
    normals.setXYZ(i*(rows+1)+j,n.x,n.y,n.z);
  }
  const backing = new THREE.MeshStandardMaterial({side:THREE.DoubleSide,roughness:.68,vertexColors:true});
  const values = new Float32Array(positions.length);
  base.setAttribute('color',new THREE.BufferAttribute(values,3));
  const band = new THREE.CylinderGeometry(.020,.021,.014,36,1,true);
  const elastic = new THREE.MeshStandardMaterial({color:0x392631,roughness:.78});
  const knot = new THREE.Mesh(band,elastic);
  knot.rotation.x=Math.PI/2;
  knot.position.copy(tie);
  group.add(new THREE.Mesh(base,backing),knot);
  return {
    group,
    colour(name:string) {
      const [r,g,b]=HAIR_COLOURS[name].fibre;
      const dye=new THREE.Color(r**1.45,g**1.45,b**1.45);
      backing.color.setScalar(.98);
      backing.emissive.copy(dye).multiplyScalar(.085);
      for(let i=0;i<count;i++) for(let j=0;j<=rows;j++) {
        const t=j/rows, a=i*2*Math.PI/count;
        const shine = Math.exp(-(((t-.32+.06*Math.sin(a*3))/.14)**2));
        const f=(.27+.22*noise(i)+.028*locks[i]+.035*Math.sin(a*69+.8*Math.sin(a*13)))*(.62+.66*shine+.16*Math.sin(a+.7));
        const k=3*(i*(rows+1)+j);
        values[k]=dye.r*f; values[k+1]=dye.g*f; values[k+2]=dye.b*f;
      }
      base.attributes.color.needsUpdate=true;
    },
    update(pose:Pose) { group.position.set(...headCentreAt(pose)); group.quaternion.set(...pose.rotation); },
    dispose() { for(const x of [base,backing,band,elastic]) x.dispose(); },
  };
}
