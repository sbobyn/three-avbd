// Adapted from Three Destruction b799cdd2 (Steven Bobyn, MIT), packages/destruction/src/effects: `Smoke` (index.ts) with its
// noise (smoke-noise.ts, noise.ts) in one file, without its lower-resolution pass and its bursts from many places,
// and fading into the ground.
import {AdditiveBlending,Color,Data3DTexture,LinearFilter,NoColorSpace,NormalBlending,RedFormat,RepeatWrapping,Sprite,SpriteNodeMaterial,UnsignedByteType,Vector3,type ComputeNode,type Renderer} from 'three/webgpu';
import {Fn,If,cameraPosition,cameraViewMatrix,cameraWorldMatrix,cos,exp,float,hash,instanceIndex,instancedArray,max,positionView,select,sin,smoothstep,sqrt,texture3D,uint,uniform,uv,varying,vec2,vec3,vec4} from 'three/tsl';

const hashed=(x:number)=>{x=(x^(x>>>16))>>>0;x=Math.imul(x,0x7feb352d)>>>0;x=(x^(x>>>15))>>>0;x=Math.imul(x,0x846ca68b)>>>0;return (x^(x>>>16))>>>0;};
const hash3=(x:number,y:number,z:number,seed:number)=>hashed((x+hashed((y+hashed((z+seed)>>>0))>>>0))>>>0);
const ease=(t:number)=>t*t*t*(t*(t*6-15)+10),wrap=(k:number,c:number)=>((k%c)+c)%c;
function grad(h:number,x:number,y:number,z:number){const b=h&15,u=b<8?x:y,v=b<4?y:b===12||b===14?x:z;return ((b&1)===0?u:-u)+((b&2)===0?v:-v);}
/** Gradient noise with `c` cells per unit tile, at q in cell units. */
function perlin(qx:number,qy:number,qz:number,c:number,seed:number){
  const ix=Math.floor(qx),iy=Math.floor(qy),iz=Math.floor(qz),fx=qx-ix,fy=qy-iy,fz=qz-iz;
  const corner=(dx:number,dy:number,dz:number)=>grad(hash3(wrap(ix+dx,c),wrap(iy+dy,c),wrap(iz+dz,c),seed),fx-dx,fy-dy,fz-dz);
  const u=ease(fx),v=ease(fy),w=ease(fz),lerp=(a:number,b:number,t:number)=>a+(b-a)*t;
  return lerp(lerp(lerp(corner(0,0,0),corner(1,0,0),u),lerp(corner(0,1,0),corner(1,1,0),u),v),lerp(lerp(corner(0,0,1),corner(1,0,1),u),lerp(corner(0,1,1),corner(1,1,1),u),v),w);
}
/** The billow: two octaves of noise over a tile of PERIOD units. */
const PERIOD=4,TEXELS=64;
function billows():Data3DTexture{
  const out=new Uint8Array(TEXELS**3),scale=PERIOD/TEXELS,seed=0x5e0c;
  for(let k=0;k<TEXELS;k++)for(let j=0;j<TEXELS;j++)for(let i=0;i<TEXELS;i++){
    const x=i*scale,y=j*scale,z=k*scale,f=perlin(x,y,z,PERIOD,seed)+0.5*perlin(2*x,2*y,2*z,2*PERIOD,seed+1);
    out[i+TEXELS*(j+TEXELS*k)]=Math.round(255*Math.min(1,Math.max(0,f*0.5+0.5)));
  }
  const t=new Data3DTexture(out,TEXELS,TEXELS,TEXELS);
  t.format=RedFormat;t.type=UnsignedByteType;t.wrapS=t.wrapT=t.wrapR=RepeatWrapping;t.minFilter=t.magFilter=LinearFilter;t.colorSpace=NoColorSpace;t.unpackAlignment=1;t.needsUpdate=true;
  return t;
}

class ParticleRing {
  next=0;
  used=1;
  private readonly capacity:number;
  constructor(capacity:number){this.capacity=capacity;}
  append(requested:number){
    const count=requested>0?Math.min(Math.floor(requested),this.capacity):0;
    if(count){
      const end=this.next+count;
      this.used=Math.max(this.used,Math.min(end,this.capacity));
      this.next=end%this.capacity;
    }
    return count;
  }
  // Subsequent bursts keep their original place in the seeded sequence.
  clear(){this.used=1;}
}

export interface SmokeOptions {
  /** Puffs alive at once. Draw up to the highest slot used since clearAir. Default 1024. */
  capacity?:number;
  /**
   * 'normal' for smoke and dust (soft, dark-to-light, sorted by nothing: keep it one colour family);
   * 'additive' for fire, flashes and embers (bright, adds up). Default 'normal'.
   */
  blending?:'normal'|'additive';
  /** Height puffs stay above (their centre, less a third of their size); null for none. Default 0. */
  ground?:number|null;
  /**
   * Puffs fade out as the camera gets inside them, so a cloud around a first-person camera thins
   * instead of filling the screen. Default true.
   */
  fadeInside?:boolean;
  /**
   * How a puff thins as it spreads: its opacity × (starting size / size now) ^ thinning. Dust does: the
   * same amount spread over a bigger cloud. 0 keeps it as dense as it started (fading only with age),
   * 1 is a sheet spreading out, 2-3 a volume. Several blasts close together then haze over rather than
   * stacking into a wall. Default 0; negative or non-finite values throw.
   */
  thinning?:number;
}

export interface PuffOptions {
  point:{x:number;y:number;z:number};
  /** Preferred direction; puffs spread around it. Default up. */
  direction?:{x:number;y:number;z:number};
  /** Number of puffs. Default 24. */
  count?:number;
  /** Launch speed (m/s); each puff gets 20–100% of it. Default 3. */
  speed?:number;
  /** 0 = a jet along `direction`, 1 = every way. Default 0.9. */
  spread?:number;
  /** Starting radius (world units). Default 0.5. */
  size?:number;
  /** How many times bigger a puff ends. Default 4. */
  grow?:number;
  /** Seconds a puff lives (± 30%). Default 4. */
  lifetime?:number;
  /** How quickly puffs lose speed (1/s). Default 2. */
  drag?:number;
  /** Upward acceleration (m/s²; hot smoke rises, dust sinks with a negative value). Default 0.3. */
  rise?:number;
  /** Peak opacity. Default 0.6. */
  opacity?:number;
  color?:Color|string|number;
  /** Brightness multiplier (above 1 for fire with 'additive' blending). Default 1. */
  intensity?:number;
  /**
   * Launch the puffs flat, evenly round the vertical through `point` (jittered within their share), as the front of a blast on the ground rolls
   * out: `direction` and `spread` are then unused, and the speeds stay within 75-100% of `speed` (a front with an edge, not a cloud). The value
   * is how much each is lifted off the horizontal (0 flat … 1 about 45° up). Default off.
   */
  ring?:number;
}

export class Smoke extends Sprite {
  readonly capacity:number;
  private readonly ring:ParticleRing;
  private readonly queue:PuffOptions[]=[];
  private readonly spawn:ComputeNode;
  private readonly integrate:ComputeNode;
  private readonly noise:Data3DTexture;
  /** Ends every puff (`clear`). */
  private readonly kill:ComputeNode;
  private readonly light={direction:uniform(new Vector3(0,1,0)),color:uniform(new Vector3(1,1,1)),ambient:uniform(new Vector3(0.45,0.45,0.5)),on:uniform(0)};
  private readonly u={
    start:uniform(0,'uint'),count:uniform(0,'uint'),point:uniform(new Vector3()),direction:uniform(new Vector3(0,1,0)),
    speed:uniform(3),spread:uniform(0.9),size:uniform(0.5),grow:uniform(4),lifetime:uniform(4),drag:uniform(2),rise:uniform(0.3),
    opacity:uniform(0.6),color:uniform(new Vector3(1,1,1)),seed:uniform(0),dt:uniform(1/60),ground:uniform(0),hasGround:uniform(1),ring:uniform(0),
  };

  constructor(options:SmokeOptions={}){
    const capacity=options.capacity??1024;
    if(options.thinning!==undefined&&!(options.thinning>=0&&Number.isFinite(options.thinning)))throw new RangeError(`Smoke: thinning must be a finite number >= 0, got ${options.thinning}`);
    const additive=options.blending==='additive';
    const material=new SpriteNodeMaterial({transparent:true,depthWrite:false,blending:additive?AdditiveBlending:NormalBlending});
    super(material);
    this.noise=billows();
    this.count=1;
    this.capacity=capacity;
    this.ring=new ParticleRing(capacity);
    this.frustumCulled=false;
    this.renderOrder=additive?2:1;
    this.u.ground.value=options.ground??0;
    this.u.hasGround.value=options.ground===null?0:1;
    const position=instancedArray(capacity,'vec3'),velocity=instancedArray(capacity,'vec3');
    // x: age, y: lifetime (0 = dead), z: start size, w: grow.
    const life=instancedArray(capacity,'vec4');
    // xyz: colour, w: peak opacity.
    const tint=instancedArray(capacity,'vec4');
    // x: drag, y: rise, z: spin, w: noise seed.
    const motion=instancedArray(capacity,'vec4');
    const u=this.u;
    this.spawn=Fn(()=>{
      const rel=instanceIndex;
      If(rel.lessThan(u.count),()=>{
        const i=u.start.add(rel).mod(uint(capacity)).toVar();
        const r=(k:number)=>hash(i.add(uint(k*capacity)).add(u.seed.mul(7919).toUint()));
        const random=vec3(r(1),r(2),r(3)).mul(2).sub(1).normalize();
        // A ring (the front of a ground blast): flat, one puff to each share of the circle, lifted a little at random.
        const around=float(rel).add(r(10)).div(float(u.count).max(1)).mul(6.2831853);
        const flat=vec3(cos(around),0,sin(around));
        const rolling=u.ring.greaterThan(0);
        const dir=rolling.select(flat.add(vec3(0,r(11).mul(u.ring),0)).normalize(),u.direction.mul(float(1).sub(u.spread)).add(random.mul(u.spread)).normalize());
        const offset=rolling.select(flat.mul(u.size.mul(0.35)).add(random.mul(u.size.mul(0.15))),random.mul(u.size.mul(0.5)));
        position.element(i).assign(u.point.add(offset));
        // A ring keeps nearly one speed (a clean front); a burst 20-100% (a cloud).
        velocity.element(i).assign(dir.mul(u.speed).mul(rolling.select(r(4).mul(0.25).add(0.75),r(4).mul(0.8).add(0.2))));
        life.element(i).assign(vec4(0,u.lifetime.mul(r(5).mul(0.6).add(0.7)),u.size.mul(r(6).mul(0.6).add(0.7)),u.grow));
        tint.element(i).assign(vec4(u.color.mul(r(7).mul(0.2).add(0.9)),u.opacity));
        motion.element(i).assign(vec4(u.drag,u.rise,r(8).sub(0.5).mul(0.8),r(9).mul(100)));
      });
    })().compute(capacity);
    this.integrate=Fn(()=>{
      const i=instanceIndex;
      const l=life.element(i);
      If(l.x.lessThan(l.y),()=>{
        const p=position.element(i),v=velocity.element(i),m=motion.element(i);
        v.mulAssign(exp(m.x.negate().mul(u.dt)));
        v.y.addAssign(m.y.mul(u.dt));
        p.addAssign(v.mul(u.dt));
        const radius=l.z.mul(float(1).add(l.w.sub(1).mul(float(1).sub(exp(l.x.div(l.y).mul(-3))))));
        If(u.hasGround.greaterThan(0).and(p.y.lessThan(u.ground.add(radius.mul(0.35)))),()=>{
          p.y.assign(u.ground.add(radius.mul(0.35)));
          v.y.assign(max(v.y,0));
        });
        l.x.addAssign(u.dt);
      });
    })().compute(capacity);
    // A puff whose lifetime is 0 is dead (its age is never below it): the air is clear.
    this.kill=Fn(()=>{life.element(instanceIndex).y.assign(0);})().compute(capacity);
    const L=life.toAttribute(),T=tint.toAttribute(),M=motion.toAttribute();
    const t=L.x.div(max(L.y,1e-4)).min(1),alive=L.x.lessThan(L.y);
    // Grows fast, then slowly (ease-out).
    const radius=L.z.mul(float(1).add(L.w.sub(1).mul(float(1).sub(exp(t.mul(-3))))));
    material.positionNode=position.toAttribute();
    material.scaleNode=select(alive,radius.mul(2),float(0));
    const turn=M.z.mul(L.x).add(M.w);
    material.rotationNode=turn;
    // Per-sprite factors moved to varyings so deep overdraw stacks only compute them per vertex.
    const fade=smoothstep(0,0.06,t).mul(float(1).sub(t).pow(1.4));
    const thin=options.thinning?L.z.div(max(radius,1e-4)).pow(options.thinning):float(1);
    const inside=smoothstep(0.3,1,cameraPosition.distance(position.toAttribute()).div(max(radius,1e-3)));
    const spriteAlpha=varying(options.fadeInside===false?fade.mul(T.w).mul(thin):fade.mul(T.w).mul(thin).mul(inside));
    const noiseSlice=varying(M.w.add(L.x.mul(0.25)).div(PERIOD));
    const rotCS=varying(vec2(cos(turn),sin(turn)));
    const toLight=varying(cameraViewMatrix.mul(vec4(this.light.direction,0)).xyz.normalize());
    // A soft disc broken up by noise that drifts with age, so clouds billow (two octaves: puffs
    // overlap many deep, so this is per pixel per layer).
    const centred=uv().sub(0.5).mul(2);
    const disc=float(1).sub(smoothstep(0.35,1,centred.length()));
    // (The two octaves come from a baked volume, `smoke-noise.ts`: one sample a layer, not two 3D noise evaluations; STE-2538.)
    const billow=texture3D(this.noise,vec3(centred.mul(1.6/PERIOD),noiseSlice)).r;
    // Thinner towards the ground, so a puff ends in it softly and not in a straight line.
    const above=options.ground===null?float(1):smoothstep(0,1,cameraWorldMatrix.mul(vec4(positionView,1)).y.sub(this.u.ground).div(varying(max(radius.mul(0.6),1e-3))));
    material.opacityNode=disc.mul(billow.mul(1.3).sub(0.15).clamp(0,1)).mul(spriteAlpha).mul(above);
    // Lit as a soft sphere: its normal from where on the disc the pixel is (turned with the sprite),
    // lit by the light's direction (view space) over an ambient term. Without a light: lighter on top.
    const flat=vec3(centred.x.mul(rotCS.x).sub(centred.y.mul(rotCS.y)),centred.x.mul(rotCS.y).add(centred.y.mul(rotCS.x)),0);
    const normal=vec3(flat.x,flat.y,sqrt(max(float(1).sub(flat.x.mul(flat.x)).sub(flat.y.mul(flat.y)),0.05))).normalize();
    // Wrapped diffuse: smoke scatters light round its edges, so the dark side isn't black.
    const lambert=normal.dot(toLight).mul(0.5).add(0.5);
    const lit=this.light.ambient.add(this.light.color.mul(lambert.mul(lambert)));
    material.colorNode=T.xyz.mul(this.light.on.greaterThan(0).select(lit,vec3(float(0.7).add(uv().y.mul(0.45)))));
  }

  /** Queues puffs; they spawn on the GPU at the next `update`. */
  puff(options:PuffOptions){this.queue.push(options);}

  /**
   * Lights the puffs like soft spheres: `direction` towards the light (world space, e.g. the sun's
   * position), its colour and intensity, and the ambient (sky) light. Without, they're lighter on top.
   */
  setLight(direction:{x:number;y:number;z:number},lightColor:Color|string|number,ambient:Color|string|number){
    this.light.direction.value.set(direction.x,direction.y,direction.z).normalize();
    const c=new Color(lightColor),a=new Color(ambient);
    this.light.color.value.set(c.r,c.g,c.b);
    this.light.ambient.value.set(a.r,a.g,a.b);
    this.light.on.value=1;
  }

  /** Spawns queued puffs and advances every puff by `dt` seconds. */
  update(renderer:Renderer,dt:number){
    const u=this.u;
    for(const burst of this.queue.splice(0)){
      u.start.value=this.ring.next;
      const count=this.ring.append(burst.count??24);
      // Warm-up with zero puffs should not keep the smoke pass on.
      if(count)this.quietIn=Math.max(this.quietIn,(burst.lifetime??4)*1.3+0.1);
      u.count.value=count;
      u.point.value.set(burst.point.x,burst.point.y,burst.point.z);
      const d=burst.direction??{x:0,y:1,z:0};
      u.direction.value.set(d.x,d.y,d.z).normalize();
      u.speed.value=burst.speed??3;
      u.spread.value=burst.spread??0.9;
      u.size.value=burst.size??0.5;
      u.grow.value=burst.grow??4;
      u.lifetime.value=burst.lifetime??4;
      u.drag.value=burst.drag??2;
      u.rise.value=burst.rise??0.3;
      u.opacity.value=burst.opacity??0.6;
      u.ring.value=burst.ring??0;
      const c=new Color(burst.color??0x8a8580).multiplyScalar(burst.intensity??1);
      u.color.value.set(c.r,c.g,c.b);
      u.seed.value=(u.seed.value+1)%65536;
      this.spawn.count=Math.max(count,1);
      void renderer.compute(this.spawn);
    }
    u.dt.value=dt;
    this.count=this.ring.used;
    this.integrate.count=this.ring.used;
    void renderer.compute(this.integrate);
    this.quietIn=Math.max(0,this.quietIn-dt);
  }

  /** Seconds until no puff can be alive (see `active`). */
  private quietIn=0;
  /**
   * Whether a puff may be alive, or one is waiting to spawn: from the bursts' lifetimes, on the CPU (the puffs themselves are on the GPU). A pass that draws only the smoke can
   * skip its frames while this is false (STE-2858).
   */
  get active(){return this.queue.length>0||this.quietIn>0;}

  /** Ends every puff now, and drops the ones queued (the air is clear): nothing is drawn at the next frame. */
  clearAir(renderer:Renderer){
    this.queue.length=0;
    this.quietIn=0;
    this.ring.clear();this.count=this.ring.used;
    void renderer.compute(this.kill);
  }

  dispose(){
    (this.material as SpriteNodeMaterial).dispose();
    this.noise.dispose();
  }
}
