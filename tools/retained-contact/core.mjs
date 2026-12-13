import { readFileSync } from 'node:fs';
import { createHash } from 'node:crypto';
import assert from 'node:assert/strict';
const src = readFileSync(new URL('./fixtures.json', import.meta.url));
export const sha = createHash('sha256').update(src).digest('hex');
assert.equal(sha, '6c0dcac6bb787cd9466c8360b688a6b37acf4791ecf55c29991ffa620ac08e7d');
const { cases, thresholdN } = JSON.parse(src);
assert.equal(thresholdN, .001);
const gaps = x => [x[1]-x[0],x[2]-x[0],x[2]-x[1]];
const first = c => c.config.kind==='approach' ? 0 : 1;
const stride = c => c.config.solver==='joint' ? 2 : 4-first(c);
const max = a => Math.max(...a.map(Math.abs));
const edges = [[0,1],[0,2],[1,2]];
export function pack() {
  const rows = new Float32Array(6*8);
  const configs = new Float32Array(6*8), u = new Uint32Array(configs.buffer);
  cases.forEach((c,i)=>{
    configs.set(gaps(c.initial),8*i);
    configs.set(c.target.map((t,k)=>t-c.initial[k]),8*i+4);
    u[8*i+3] = first(c);
    u[8*i+7] = stride(c);
  });
  return { rows, configs, steps:48, count:6, size:6*48*12*4 };
}
function law(d) {
  assert.ok(Number.isFinite(d) && d>0);
  if (d>=.004) return [0,0];
  if (d>=.002) return [5000*(d-.004)**2,1e4*(d-.004)];
  return [.02-.04*Math.log(d/.002),-.04/d];
}
function evaluate(c,s,absolute=false) {
  const world = c.initial.map((x,k)=>first(c)&&!k ? x : x+(s[k]+s[3]));
  if (absolute) world.forEach((x,k)=>world[k]=Math.fround(x));
  const f = c.target.map((x,k)=>90*(x-world[k]));
  let value = f.slice(first(c)).reduce((a,x)=>a+x*x/180,0);
  const rest = gaps(c.initial);
  const d = gaps(world);
  for (const [k,[i,j]] of edges.entries()) {
    const [energy,g] = law(d[k]), load = law(rest[k])[1];
    value += energy-load*(d[k]-rest[k]);
    f[i]+=g-load;
    f[j]-=g-load;
  }
  if (first(c)) f[0]=0;
  return { world, f, d, value };
}
// Reference records exercise admission independently from hardware. They never
// enter the shader, which receives only initial gaps, target offsets and flags.
export function reference() {
  const out = new Float32Array(pack().size/4);
  cases.forEach((c,i)=>c.splitF32.path.forEach(({state,fraction},j)=>{
    const s = [...state.relative,state.common];
    const {d,f} = evaluate(c,s);
    out.set([...s,...d,fraction,...f,j+1],12*(48*i+j));
  }));
  return out;
}
export function check(out) {
  assert.equal(out.length,pack().size/4);
  assert.ok(out.every(Number.isFinite));
  return cases.map((c,i)=>{
    let prev = evaluate(c,[0,0,0,0]), minGap=1, maxGapDelta=0, forceError=0, maxRise=0, final, exported, shaderN, absolute, moved=0;
    for(let j=0;j<12*stride(c);j++) {
      const k=12*(48*i+j);
      const s=[...out.slice(k,k+4)], d=[...out.slice(k+4,k+7)], t=out[k+7], f=[...out.slice(k+8,k+11)];
      assert.equal(out[k+11],j+1,'dispatch stamp');
      assert.ok(t>=0 && t<=1);
      if(t>0) moved++;
      if(first(c)) assert.equal(s[0],0);
      const r=evaluate(c,s);
      const exp=evaluate(c,s,true);
      for(let p=0;p<3;p++) {
        assert.ok(r.d[p]>=.1*prev.d[p] && d[p]>0 && exp.d[p]>0,'clearance');
        maxGapDelta=Math.max(maxGapDelta,Math.abs(r.d[p]-d[p]));
        forceError=Math.max(forceError,Math.abs(f[p]-r.f[p]));
        minGap=Math.min(minGap,r.d[p]);
      }
      maxRise=Math.max(maxRise,r.value-prev.value);
      prev=r;
      final=max(r.f);
      exported=max(exp.f);
      shaderN=max(f);
      absolute=c.absoluteF32.residualN;
    }
    const poseError=max(prev.world.map((x,j)=>x-c.splitF64.x[j]));
    const accepted=moved>0 && maxGapDelta<=2e-9 && forceError<=thresholdN && maxRise<=1e-9 &&
      final<=thresholdN && shaderN<=thresholdN && poseError<=1e-6 && absolute>thresholdN && exported>thresholdN;
    return { kind:c.config.kind, solver:c.config.solver, final, shaderN, absolute, exported, maxGapDelta, forceError, maxRise,minGap,poseError,moved,accepted };
  });
}
