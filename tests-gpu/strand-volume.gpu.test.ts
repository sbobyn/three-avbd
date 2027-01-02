import assert from 'node:assert/strict';
import { createStrandContacts } from '../src/hair/strand-contact.ts';
import { createStrandVolume, type StrandVolumeOptions } from '../src/hair/strand-volume.ts';
import { StrandSolver, type Q, type V3 } from '../src/hair/strand-solver.ts';
import { gpuTest } from './device.ts';

const dt = 1/120;
const head = { position: [0,0,0] as V3, rotation: [0,0,0,1] as Q };
const bundle = (gap: number, n = 2) => Float32Array.from({ length: n*6 }, (_, i) => {
  if (i%3 === 0) return gap * (Math.floor(i/6) - (n-1)/2);
  return i%6 === 1 ? .02 : 0;
});

function rods(device: GPUDevice, positions: Float32Array, verts = 2, masses: Float32Array = new Float32Array(positions.length/3).fill(1e-6)) {
  return new StrandSolver({
    device, frameDt: dt, substeps: 8, iterations: 8, damping: 2,
    contactRadius: .003, friction: 0, colliders: [], timestamps: false,
  }, { positions, verts, masses, stretchShear: 38, bendTwist: 3.5e-8, head });
}

async function fixture(device: GPUDevice, options: Partial<StrandVolumeOptions>, masses?: Float32Array) {
  const { positions = bundle(.014), verts = 2 } = options;
  const solver = rods(device, positions, verts, masses);
  const volume = createStrandVolume(device, solver.particles, { positions, verts, dt, ...options });
  const initial = await solver.read();
  return {
    volume,
    async sample(live: Float32Array, a: V3 = [0,0,0], b: V3 = [0,0,0]) {
      const p = initial.pos.slice(), v = initial.vel.slice();
      for (let i = 0; i < live.length/3; i++) {
        p.set(live.subarray(i*3,i*3+3), 4*i);
        v.set(i%verts === 0 ? [0,0,0] : (i < verts ? a : b), 4*i);
        v[4*i+3] = .5+i;
      }
      device.queue.writeBuffer(solver.particles.pos, 0, p);
      device.queue.writeBuffer(solver.particles.vel, 0, v);
      const encoder = device.createCommandEncoder();
      const pass = encoder.beginComputePass();
      volume.encode(pass);
      pass.end();
      device.queue.submit([encoder.finish()]);
      const { pos, vel } = await solver.read();
      assert.deepEqual(pos, p, 'position and mass are read only');
      assert.ok(vel.every(Number.isFinite));
      for (let i = 0; i < live.length/3; i++) {
        const j = 4*i;
        assert.equal(vel[j+3], v[j+3]);
        if(i%verts===0) assert.deepEqual(vel.slice(j,j+4), v.slice(j,j+4), 'root');
        assert.ok(Math.hypot(...[0,1,2].map(k => vel[j+k]-v[j+k])) <= (options.maxSpeed ?? .12)+1e-6);
      }
      return { vel, counters: await volume.readCounters() };
    },
    destroy() { volume.destroy(); solver.destroy(); },
  };
}

gpuTest('guide pressure follows density, leaving rotated rest, separated or disabled locks untouched', async device => {
  const rest = bundle(.014);
  const rotated = rest.slice();
  for (let i=0; i<rest.length; i+=3) {
    rotated.set([.076 + rest[i+1], .18-rest[i], .035], i);
  }
  for (const pressure of [0,8]) {
    const t = await fixture(device, { positions: rest, pressure }, Float32Array.of(0,1,0,2));
    try {
      for (const x of [rest,rotated,bundle(.04)]) {
        const {counters} = await t.sample(x);
        assert.equal(counters.compressed+counters.changed+counters.dropped+counters.restDropped,0);
      }
      const {vel, counters} = await t.sample(bundle(.006));
      if (!pressure) {
        assert.equal(counters.changed + counters.compressed, 0);
      } else {
        assert.equal(counters.compressed, 2);
        assert.ok(vel[4] < -.02 && vel[12] > .01);
        assert.ok(Math.abs(vel[4] + 2*vel[12]) < 1e-5, 'opposite impulses');
        assert.ok(counters.peakCompression > .9 && counters.peakCompression <= 1);
        t.volume.setDt(dt/2);
        const half = await t.sample(bundle(.006));
        assert.ok(Math.abs(vel[4] - 2*half.vel[4]) < 1e-5);
      }
    } finally { t.destroy(); }
  }
});

gpuTest('a chain in the last volume bucket contributes as much as in the first', async device => {
  // All three neighbours of the first free tip occupy its (+1,+1,+1)
  // cell. Reflecting the layout moves them to (-1,-1,-1). Exchange
  // along x is transverse to the guides in both arrangements.
  const tips = Float32Array.from({ length: 24 }, (_, i) => (i < 6 ? -.002 : .002) + (i%6 === 1 ? .02 : 0));
  const t = await fixture(device, { positions: tips, support: .016, exchange: 40 });
  try {
    const last = await t.sample(tips, [0,0,0], [.12,0,0]);
    const first = await t.sample(tips.map(x => -x), [0,0,0], [.12,0,0]);
    assert.equal(last.counters.changed, 4);
    assert.equal(last.counters.dropped, 0);
    assert.ok(last.vel[4] > .01);
    assert.deepEqual(first, last);
  } finally { t.destroy(); }
});

gpuTest('separated pairs compress equally across whole and partial volume workgroups', async device => {
  // 17 independent pairs cover 68 points, including a partial final group.
  // Binary spacings make the translated neighbourhoods exactly equal.
  function pairs(gap: number) {
    return bundle(gap, 34).map((x, i) => i%3 ? x : Math.floor(i/12)/8 + gap*(Math.floor(i/6)%2));
  }
  const rest = pairs(1/64);
  const t = await fixture(device, { positions: rest, pressure: 8, support: 1/64 });
  try {
    const { vel, counters } = await t.sample(pairs(1/128));
    assert.equal(counters.compressed, 34);
    assert.equal(counters.changed, 34);
    assert.equal(counters.dropped + counters.restDropped, 0);
    assert.ok(vel[4] < -.01);
    for (let j=0; j<17; j++) {
      assert.equal(vel[16*j+4], vel[4]);
      assert.equal(vel[16*j+12], -vel[4]);
    }
  } finally { t.destroy(); }
});

gpuTest('velocity exchange respects common motion, masses and axial slip', async device => {
  const g = bundle(.006);
  const t = await fixture(device, { positions: g, exchange: 40 }, Float32Array.of(0,1,0,2));
  try {
    const shared: V3 = [.21,-.19,.52];
    const common = await t.sample(g,shared,shared);
    assert.equal(common.counters.changed,0);
    const across = await t.sample(g,[.2,0,0]);
    const along = await t.sample(g,[0,.2,0]);
    assert.equal(across.counters.compressed,0);
    assert.ok(across.vel[4]<.2 && across.vel[12]>0);
    assert.ok(Math.abs(across.vel[4]+2*across.vel[12]-.2)<1e-5);
    assert.ok(Math.abs(along.vel[13]/across.vel[12]-.15)<.001);
    assert.equal((await t.sample(bundle(.03),shared)).counters.changed,0);
    assert.deepEqual(await t.sample(g,[.2,0,0]),across);
  } finally { t.destroy(); }
});

gpuTest('air drag is directional, responds to caller-driven gusts, and needs no other guides', async device => {
  const g = bundle(.01,1);
  const t = await fixture(device,{positions:g, drag:10, wind:[1,0,0]});
  try {
    const first = await t.sample(g);
    const blend = 1 - Math.exp(-10*dt);
    assert.ok(Math.abs(first.vel[4]-blend)<1e-6);
    t.volume.setWind([0,1,0]);
    assert.ok(Math.abs((await t.sample(g)).vel[5]-.15*blend)<1e-6);
    assert.equal((await t.sample(g,[0,1,0])).counters.changed,0);
    t.volume.setWind([10,0,0]);
    assert.ok(Math.abs((await t.sample(g)).vel[4]-.12)<1e-6,'speed change cap');
  } finally {t.destroy()}
  const gust = await fixture(device,{positions:g, drag:8, curl: .8});
  try {
    gust.volume.setWind([0,0,0],.7);
    const a = await gust.sample(g);
    assert.equal(a.counters.changed,1);
    gust.volume.setWind([0,0,0],2.5);
    assert.notDeepEqual(await gust.sample(g),a);
    gust.volume.setWind([0,0,0],.7);
    assert.deepEqual(await gust.sample(g),a);
  } finally {gust.destroy()}
});

gpuTest('saturated reference or current grid suspends both internal forces and retains air drag', async device => {
  const crowded = bundle(0,520), sparse = bundle(.002,520);
  for (const atRest of [false,true]) {
    const t = await fixture(device, { positions: atRest?crowded:sparse, pressure:5, exchange:20, drag:2, wind:[1,0,0] });
    try {
      const {vel,counters} = await t.sample(atRest?sparse:crowded,[.1,0,0]);
      assert.equal(counters.compressed,0);
      assert.equal(counters.changed,520);
      assert.equal(counters.dropped,atRest?0:8);
      assert.equal(counters.restDropped,atRest?8:0);
      assert.equal(counters.overflowBuckets,atRest?0:1);
      assert.ok(Math.abs(vel[4]-(1-.9*Math.exp(-2*dt)))<1e-6);
      if(!atRest) assert.equal((await t.sample(sparse)).counters.dropped,0);
    } finally {t.destroy()}
  }
});

gpuTest('pressure and exchange reduce crowding on approach without lateral drift or a kick on recovery', async device => {
  const verts = 11, n = 2*verts;
  const positions = new Float32Array(n*3), velocities = new Float32Array(n*4);
  for (let i=0; i<n; i++) {
    positions.set([i<verts ? -.006 : .006, 1.6-.015*(i%verts), 0], 3*i);
    velocities[4*i] = i%verts/(verts-1) * (i<verts ? .19 : -.19);
  }
  const gaps: number[] = [];
  for (const enabled of [false,true]) {
    const solver = rods(device, positions, verts, new Float32Array(n).fill(6.25e-7));
    const contact = createStrandContacts(device,solver.particles,{positions,verts,dt,radius:.003});
    const volume = createStrandVolume(device,solver.particles,{positions,verts,dt,pressure:8,exchange:18});
    try {
      device.queue.writeBuffer(solver.particles.vel,0,velocities);
      let gap = Infinity, peak = 0, rebound = 0, drift = 0, strain = 0;
      for (let frame=0; frame<120; frame++) {
        solver.step(head,pass=>{
          if(enabled)volume.encode(pass);
          contact.encode(pass);
        });
        const {pos,vel}=await solver.read();
        const a = 4*(verts-1), b=4*(n-1);
        gap = Math.min(gap,pos[b]-pos[a]);
        rebound = Math.max(rebound,vel[b]);
        drift = Math.max(drift,Math.abs(pos[b]+pos[a]));
        for(let i=0;i<n;i++){
          peak=Math.max(peak,Math.hypot(...vel.slice(4*i,4*i+3)));
          if(i%verts)strain=Math.max(strain,Math.abs(Math.hypot(...[0,1,2].map(k=>pos[4*i+k]-pos[4*i-4+k]))/.015-1));
        }
      }
      console.log('guide volume', {enabled,gap,rebound,peak,drift,strain});
      assert.ok(gap>0 && drift<1e-6 && peak<.25 && strain<.01);
      assert.ok(rebound<.16);
      gaps.push(gap);
    } finally {volume.destroy();contact.destroy();solver.destroy()}
  }
  assert.ok(gaps[1]>gaps[0]+.0005);
});
