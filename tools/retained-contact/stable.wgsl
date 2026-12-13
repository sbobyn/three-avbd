// One work item per three-sheet fixture. All lengths in metres, stiffness in N/m.
struct CaseData { rest: vec3f, first: u32, goal: vec3f, stride: u32 }
struct Sample { state: vec4f, gap: vec4f, force: vec4f }
@group(0) @binding(0) var<storage,read_write> states: array<vec4f>;
@group(0) @binding(1) var<storage,read> configs: array<CaseData>;
@group(0) @binding(2) var<storage,read_write> outData: array<Sample>;

fn diff(x: vec3f) -> vec3f { return x.yzz-x.xxy; }
fn gaps(c: CaseData, s: vec4f) -> vec3f {
  var change = diff(s.xyz);
  if c.first == 1u { change.x += s.w; change.y += s.w; }
  return c.rest + change;
}
fn miss(c: CaseData, s: vec4f) -> vec3f {
  var e = c.goal - s.xyz - vec3f(s.w);
  if c.first == 1u { e.x = 0; }
  return e;
}
fn law(d: f32) -> vec3f {
  if d >= .004 { return vec3f(0); }
  if d >= .002 {
    let u = d-.004;
    return vec3f(5000*u*u, 10000*u, 10000);
  }
  return vec3f(.02-.04*log(d/.002), -.04/d, .04/(d*d));
}
// Compute force changes directly on the stiff inner branch.
fn load(d: f32, r: f32) -> f32 {
  if d < .002 && r < .002 { return .04*(d-r)/(d*r); }
  return law(d).y-law(r).y;
}
fn forces(c: CaseData, s: vec4f) -> vec3f {
  let g = gaps(c,s);
  let v = vec3f(load(g.x,c.rest.x),load(g.y,c.rest.y),load(g.z,c.rest.z));
  var f = 90*miss(c,s) + vec3f(v.x+v.y,v.z-v.x,-v.y-v.z);
  if c.first == 1u { f.x = 0; }
  return f;
}
// Energy change relative to current state. Avoid subtracting large log constants.
fn change(d: f32, dx: f32, r: f32) -> f32 {
  let g = d+dx;
  let u = dx/d;
  if g < .002 && d < .002 && abs(u)<.01 {
    return load(d,r)*dx+.04*u*u*(.5-u/3+u*u/4);
  }
  if g >= .002 && d >= .002 && g < .004 && d < .004 {
    return load(d,r)*dx+5000*dx*dx;
  }
  return law(g).x-law(d).x-law(r).y*dx;
}
fn mean(v: vec3f, fixedBase: bool) -> f32 {
  if fixedBase { return (v.y+v.z)*.5; }
  return (v.x+v.y+v.z)/3;
}
fn direction(c: CaseData, s: vec4f, phase: u32) -> vec3f {
  let fixedBase = c.first == 1u;
  let f = forces(c,s);
  let g = gaps(c,s);
  let a = law(g.x).z;
  let b = law(g.y).z;
  let h = law(g.z).z;
  let x = 90+a+b;
  let y = 90+a+h;
  let z = 90+b+h;
  if phase == 0u {
    if fixedBase { return vec3f(0,vec2f((f.y+f.z)/(180+a+b))); }
    return vec3f(mean(miss(c,s),false));
  }
  if c.stride != 2u {
    let j = c.first+phase-1u;
    var dx = vec3f(0);
    dx[j] = f[j]/vec3f(x,y,z)[j];
    return dx;
  }
  // Joint Newton. Replace one row by the sum to eliminate the stiff pair.
  if fixedBase {
    let total = f.y+f.z;
    let dz = (f.z*(90+a)+h*total)/(z*(90+a)+h*(90+b));
    return vec3f(0,(total-(90+b)*dz)/(90+a),dz);
  }
  let total = dot(miss(c,s),vec3f(1));
  let p = (f.x+a*total)/(x+a);
  let q = (b-a)/(x+a);
  let dz = (f.z+h*total+(b-h)*p)/(z+h-(b-h)*q);
  let dx = p+q*dz;
  return vec3f(dx,total-dx-dz,dz);
}
@compute @workgroup_size(1)
fn advance(@builtin(global_invocation_id) id: vec3u) {
  let i = id.x;
  let c = configs[i];
  let k = i*2u;
  let step = u32(states[k+1u].x);
  if step >= 12u*c.stride { return; }
  let s = states[k];
  let d = gaps(c,s);
  let dx = direction(c,s,step%c.stride);
  let dd = diff(dx);
  let shift = mean(dx,c.first == 1u);
  var ds = vec4f(dx-vec3f(shift),shift);
  if c.first == 1u { ds.x = 0; }
  var t = 1.0;
  for (var j=0u;j<3u;j++) {
    if dd[j]<0.0 { t = min(t,-.9*d[j]/dd[j]); }
  }
  var result = s;
  var accepted = 0.0;
  for (var j=0u;j<25u;j++) {
    let trial = s+t*ds;
    let g = gaps(c,trial);
    if all(g>=.1*d) {
      let e = miss(c,s);
      // Include both the achieved relative and common changes, rather than
      // differencing two nearly equal gaps or inertial residuals.
      let dsActual = trial-s;
      var stepX = dsActual.xyz + vec3f(dsActual.w);
      if c.first==1u { stepX.x = 0; }
      let dg = diff(stepX);
      let delta = 45*dot(stepX,stepX-2*e)+change(d.x,dg.x,c.rest.x)+change(d.y,dg.y,c.rest.y)+change(d.z,dg.z,c.rest.z);
      if delta<=0.0 {
        result = trial;
        accepted = t;
        break;
      }
    }
    t *= .5;
  }
  states[k] = result;
  states[k+1u].x = f32(step+1u);
  outData[i*48u+step] = Sample(result, vec4f(gaps(c,result),accepted), vec4f(forces(c,result),f32(step+1u)));
}
