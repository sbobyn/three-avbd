// Offline-authored skin, measured once at load. The animated bones own both
// representations. Never infer the skeleton's scale from a collider's end cap.
import type * as THREE from 'three/webgpu';
import type { ProxySpec, Vec3 } from 'three-avbd';
import type { StudioModel } from './studio-skin.ts';
import type { Role } from './smpl-retarget.ts';

export type StudioContact = {
  pivots: StudioModel['pivots'];
  proxies: ProxySpec[];
  compact: ProxySpec[];
};

export function alignStudio(bones: readonly THREE.Bone[], fit: StudioContact) {
  for (const side of ['L','R']) {
    const arm = bones.find(b => b.name === 'arm'+side)!;
    const elbow = bones.find(b => b.name === 'forearm'+side)!;
    const a = fit.pivots.get('upperArm'+side)!;
    const e = fit.pivots.get('forearm'+side)!;
    arm.position.set(a[0]-arm.parent!.position.x, a[1]-1.41, a[2]);
    elbow.position.set(e[0]-a[0], e[1]-a[1], e[2]-a[2]);
  }
}

function quantile(xs: number[], k: number) {
  return xs.sort((a,b) => a-b)[Math.floor((xs.length-1)*k)];
}

export function studioContact(m: StudioModel): StudioContact {
  const points = new Map<Role,Vec3[]>();
  for (let i=0; i<m.positions.length/3; i++) {
    let j = 4*i;
    for (let k=j+1; k<4*i+4; k++) if (m.weights[k]>m.weights[j]) j=k;
    const name = m.joints[m.indices[j]];
    if (!points.has(name)) points.set(name,[]);
    points.get(name)!.push([m.positions[3*i],m.positions[3*i+1],m.positions[3*i+2]]);
  }
  // Trim the tails where blended joints borrow vertices from the next segment.
  const band = (name: Role, y: number, width = .035) => {
    const pts = points.get(name)!.filter(p => Math.abs(p[1]-y)<width);
    if (!pts.length) throw new Error('Missing skin section for '+name);
    const range = (axis: number) => {
      const values = pts.map(p => p[axis]);
      const lo = quantile(values,.03), hi = quantile(values,.97);
      return { mid:(lo+hi)/2, radius:(hi-lo)/2 };
    };
    return { x:range(0), z:range(2) };
  };
  const proxies: ProxySpec[] = [], compact: ProxySpec[] = [];
  const cap = (bone:string, from:Vec3, to:Vec3, radius:number):ProxySpec => ({ bone, capsule:{from,to,radius} });
  const trunk = (name:'pelvis'|'torso', y:number, bottom:number) => {
    const {x,z} = band(name,y,.05);
    const r = Math.max(.055,z.radius-.002);
    const half = Math.max(.01,x.radius-r);
    return cap(name==='pelvis'?'hips':'spine',[-half,y-bottom,z.mid],[half,y-bottom,z.mid],r);
  };
  // Clothing needs support along the cheeks of the pelvis and the exposed
  // side of the ribcage, where one circular section leaves a hollow.
  const hip = trunk('pelvis',.946,.95);
  proxies.push(cap('hips',[-.06,-.063,.047],[.06,-.063,.047],.059));
  const head:ProxySpec = { bone:'head',sphere:{ center:[0,.098,.008], radius:.084 } };
  proxies.push(hip, trunk('torso',1.071,1.05), trunk('torso',1.197,1.05),
    trunk('torso',1.307,1.05), trunk('torso',1.383,1.05),
    cap('neck',[0,-.055,0],[0,.079,0],.047), head);
  compact.push(hip,cap('spine',[0,.035,0],[0,.30,0],.108),head);
  for (const side of ['L','R'] as const) {
    const sign = side==='L'?1:-1;
    const chest = band('torso',1.315);
    const edge = sign*(chest.x.radius-.033);
    proxies.push(cap('spine',[edge,.224,0],[edge,.29,0],.04),
      cap('hips',[sign*.058,-.05,-.044],[sign*.058,-.096,-.039],.062));
    for (const [part, bone, levels] of [
      ['upperArm','arm',[1.354,1.232,1.13]], ['forearm','forearm',[1.078,.974,.88]],
      ['thigh','thigh',[.856,.674,.47]], ['shin','shin',[.425,.29,.105]],
    ] as const) {
      const name = (part+side) as Role;
      const pivot = m.pivots.get(name)!;
      const slices = levels.map(y => {
        const {x,z} = band(name,y,.047);
        const center:Vec3 = [x.mid-pivot[0],y-pivot[1],z.mid-pivot[2]];
        const r = Math.max(.022,Math.sqrt(x.radius*z.radius)-.002);
        return { center,r };
      });
      const [a,b,c] = slices;
      compact.push(cap(bone+side,a.center,c.center,b.r));
      proxies.push(cap(bone+side,a.center,b.center,(a.r+b.r)/2),
        cap(bone+side,b.center,c.center,(b.r+c.r)/2));
      // Longitudinal lobes follow the broader front and lateral quadriceps
      // without expanding the medial surface into the trouser inseam.
      if (part === 'thigh') {
        const sidePoint = (v:Vec3, dx:number, dz:number):Vec3 => [v[0]+sign*dx,v[1],v[2]+dz];
        proxies.push(cap(bone+side,[0,-.13,-.018],[0,-.294,-.017],b.r*.8),
          cap(bone+side,sidePoint(a.center,.036,.019),sidePoint(b.center,.026,.015),b.r*.85),
          cap(bone+side,sidePoint(a.center,.012,.042),sidePoint(b.center,.006,.035),b.r*.85),
          cap(bone+side,sidePoint(b.center,.013,.027),sidePoint(c.center,.006,.014),c.r*1.11));
      }
      if (part === 'shin') proxies.push(cap(bone+side,[sign*.009,-.067,-.035],[0,-.265,-.029],b.r*.94),
        cap(bone+side,[0,-.035,.015],[0,-.23,.002],b.r*1.02));
      if (part === 'forearm') proxies.push(cap(bone+side,c.center,[0,-.36,.028],.026));
      if (part === 'shin') proxies.push(cap(bone+side,[0,-.39,-.01],[0,-.395,.102],.038));
    }
  }
  // Compact arrays must stay in the same order as the existing figure slots.
  const order = ['hips','spine','head','armL','forearmL','armR','forearmR','thighL','shinL','thighR','shinR'];
  compact.sort((a,b) => order.indexOf(String(a.bone))-order.indexOf(String(b.bone)));
  return { pivots:m.pivots, proxies, compact };
}

export type CrowdFits = readonly [StudioContact, StudioContact];
