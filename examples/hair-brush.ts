// Gallery tools operate directly on the simulated guides. A grab records
// offsets once, so crossing a different lock cannot pick it up mid-stroke.
import type { V3 } from './hair-scene.ts';

export interface HairBrush {
  kind: 'grab' | 'comb' | 'wind';
  stroke: number;
  origin: V3;
  ray: V3;
  travel: V3;
  velocity: V3;
  radius: number;
  head: V3;
  headRadius: number;
}

const code = /* wgsl */ `
struct Brush {
  eye: vec4f, ray: vec4f, drag: vec4f, speed: vec4f, counts: vec4u, head: vec4f
}
@group(0) @binding(0) var<uniform> b: Brush;
@group(0) @binding(1) var<storage,read> pos: array<vec4f>;
@group(0) @binding(2) var<storage,read_write> vel: array<vec4f>;
@group(0) @binding(3) var<storage,read_write> picked: array<vec4f>;
@group(0) @binding(4) var<storage,read_write> depth: atomic<u32>;

// Reject occluded samples independently across the brush disc. A ray
// through a temple can still catch the visible edge of a lock.
fn visible(p: vec3f) -> bool {
  let centre=b.head.xyz-b.eye.xyz;
  let t=clamp(dot(centre,p)/max(dot(p,p),1e-10),0.0,1.0);
  let d=centre-p*t;
  return dot(d,d)>=b.head.w*b.head.w;
}

@compute @workgroup_size(64)
fn nearest(@builtin(global_invocation_id) id:vec3u) {
  let i=id.x;
  if (i>=b.counts.x || i%b.counts.y==0u) {return;}
  let p=pos[i].xyz-b.eye.xyz;
  let z=dot(p,b.ray.xyz);
  if (z>0.0 && visible(p) && length(p-b.ray.xyz*z)<b.eye.w) {
    atomicMin(&depth,bitcast<u32>(z));
  }
}

@compute @workgroup_size(64)
fn brush(@builtin(global_invocation_id) id:vec3u) {
  let i=id.x;
  if (i>=b.counts.x || i%b.counts.y==0u) {return;}
  let x=pos[i].xyz;
  let p=x-b.eye.xyz;
  let z=dot(p,b.ray.xyz);
  let r=length(p-b.ray.xyz*z);
  let weight=1.0-smoothstep(0.18*b.eye.w,b.eye.w,r);
  let v=vel[i];
  var dv=vec3f(0);
  if (b.counts.z==0u) {
    if (b.counts.w==1u) {
      let front=bitcast<f32>(atomicLoad(&depth));
      let w=weight*(1.0-smoothstep(.012,.055,z-front));
      picked[i]=vec4f(x,select(0.0,w,z>0.0 && visible(p)));
    }
    let lock=picked[i];
    dv=((lock.xyz+b.drag.xyz-x)*1350.0-v.xyz*48.0)*(lock.w/120.0);
  } else if (z<=0.0 || !visible(p)) {
    return;
  } else if (b.counts.z==1u) {
    let activity=min(1.0,length(b.speed.xyz)*5.0);
    dv=(b.speed.xyz-v.xyz)*(weight*activity*.26);
  } else {
    dv=normalize(b.ray.xyz*.38+b.drag.xyz*12.0)*(weight*.33);
  }
  let impulse=dv*min(1.0,.48/max(length(dv),.00001));
  vel[i]=vec4f(v.xyz+impulse,v.w);
}`;

export function buildHairBrush(device:GPUDevice, particles:{pos:GPUBuffer;vel:GPUBuffer}, guides:number, verts:number) {
  const count=guides*verts;
  let resources: GPUBuffer[] = [];
  let state: {start:GPUComputePipeline; apply:GPUComputePipeline; group:GPUBindGroup} | undefined;
  let stroke=-1;
  function destroy() {
    for (const buffer of resources) buffer.destroy();
    resources=[];
    state=undefined;
    stroke=-1;
  }
  function init() {
    const buffer=(size:number,usage:number) => {
      const item=device.createBuffer({size,usage,label:'Hair tool'});
      resources.push(item);
      return item;
    };
    const params=buffer(96,GPUBufferUsage.UNIFORM|GPUBufferUsage.COPY_DST);
    const picked=buffer(count*16,GPUBufferUsage.STORAGE);
    const depth=buffer(4,GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_DST);
    const layout=device.createBindGroupLayout({entries: (['uniform','read-only-storage','storage','storage','storage'] as const)
      .map((type,binding)=>({binding,visibility:GPUShaderStage.COMPUTE,buffer:{type}}))});
    const group=device.createBindGroup({layout,entries:[params,particles.pos,particles.vel,picked,depth]
      .map((buffer,binding)=>({binding,resource:{buffer}}))});
    const pipelineLayout=device.createPipelineLayout({bindGroupLayouts:[layout]});
    const module=device.createShaderModule({code,label:'Hair tools'});
    const make=(entryPoint:string)=>device.createComputePipeline({layout:pipelineLayout,compute:{module,entryPoint}});
    return {start:make('nearest'),apply:make('brush'),group};
  }
  const data=new Float32Array(24), words=new Uint32Array(data.buffer);
  return {
    encode(pass:GPUComputePassEncoder,b:HairBrush) {
      if (!state) {
        try { state=init(); } catch (error) { destroy(); throw error; }
      }
      const first=b.kind==='grab' && b.stroke!==stroke;
      stroke=b.stroke;
      data.set(b.origin); data[3]=b.radius;
      data.set(b.ray,4); data.set(b.travel,8); data.set(b.velocity,12);
      data.set(b.head,20); data[23]=b.headRadius;
      words.set([count,verts,b.kind==='grab'?0:b.kind==='comb'?1:2,Number(first)],16);
      device.queue.writeBuffer(resources[0],0,data);
      pass.setBindGroup(0,state.group);
      if(first) {
        device.queue.writeBuffer(resources[2],0,new Uint32Array([0x7f7fffff]));
        pass.setPipeline(state.start);
        pass.dispatchWorkgroups(Math.ceil(count/64));
      }
      pass.setPipeline(state.apply);
      pass.dispatchWorkgroups(Math.ceil(count/64));
    },
    destroy,
  };
}
