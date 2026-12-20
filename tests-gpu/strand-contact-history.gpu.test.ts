import assert from 'node:assert/strict';
import { createPersistentStrandContacts } from '../src/hair/strand-contact.ts';
import { StrandSolver } from '../src/hair/strand-solver.ts';
import { gpuTest } from './device.ts';

const dt = 1/120;
// Two 40 mm segments with interior closest points unless x reaches 20 mm.
// The host prescribes slide, gap and approach to isolate the impulse response.
function crossing(z: number, x = 0) {
  return Float32Array.of(-.02,0,0, .02,0,0, x,-.02,z, x,.02,z);
}

async function fixture(device: GPUDevice, maxBucket = 512) {
  const positions = crossing(.006);
  const solver = new StrandSolver({
    device, frameDt:dt, substeps:1, iterations:1, contactRadius:0, friction:0, colliders:[], timestamps:false,
  }, { positions, verts:2, masses:Float32Array.of(0,1,0,1), stretchShear:38, bendTwist:3.5e-8,
    head:{ position:[0,0,0], rotation:[0,0,0,1] } });
  const contacts = createPersistentStrandContacts(device, solver.particles, { positions, verts:2, dt, radius:.003, maxSpeed:.65, maxBucket });
  const initial = await solver.read();
  const pos = initial.pos.slice(), vel = initial.vel.slice();
  return {
    contacts,
    async step(live: Float32Array, speed = 0) {
      for(let i=0;i<4;i++) {
        pos.set(live.subarray(i*3,i*3+3),i*4);
        vel[4*i+2] = i<2 ? -.5*speed : .5*speed;
      }
      device.queue.writeBuffer(solver.particles.pos,0,pos);
      device.queue.writeBuffer(solver.particles.vel,0,vel);
      const encoder = device.createCommandEncoder();
      const pass = encoder.beginComputePass();
      contacts.encode(pass);
      pass.end();
      device.queue.submit([encoder.finish()]);
      const result = await solver.read();
      assert.deepEqual(result.pos,pos);
      for(const i of [0,8])assert.deepEqual(result.vel.slice(i,i+4),vel.slice(i,i+4),'root');
      assert.ok(result.vel.every(Number.isFinite));
      for(const i of [4,12])assert.ok(Math.abs(result.vel[i+2] - vel[i+2])<=.650001);
      const stats = await contacts.readHistoryCounters();
      return { z: result.vel[14]-result.vel[6], ...stats };
    },
    destroy() {contacts.destroy(); solver.destroy()},
  };
}

gpuTest('persistent guide contacts retain their side over grazing, reversal and tangential slide, then release at a tip', async device => {
  const t = await fixture(device);
  try {
    const first = await t.step(crossing(.004,-.012));
    assert.equal(first.tracked,0);
    assert.ok(first.z>0);
    const near = await t.step(crossing(.00002,-.006));
    const coincident = await t.step(crossing(0));
    const swapped = await t.step(crossing(-.00002,.006));
    assert.ok(near.z>0 && coincident.z>0 && swapped.z>0);
    assert.equal(swapped.retained,1);
    const edge = await t.step(crossing(-.001,.021));
    assert.equal(edge.tracked,0);
    assert.ok(edge.z<0);
    const fresh = await t.step(crossing(-.001,.012));
    assert.equal(fresh.tracked,0);
    assert.ok(fresh.z<0);
    await t.step(crossing(.01));
    assert.equal((await t.step(crossing(.002))).tracked,0);
  } finally { t.destroy(); }
});

gpuTest('side history catches a fast crossing within reach, expires and resets on demand', async device => {
  const t = await fixture(device);
  try {
    const first = await t.step(crossing(.007),-2.25);
    const z = .007 + first.z*dt;
    assert.ok(z<0);
    const correction = await t.step(crossing(z),first.z);
    assert.equal(correction.reversals,1);
    assert.equal(correction.retained,1);
    assert.ok(correction.z>0 && z+correction.z*dt>0);
    for(let i=0;i<3;i++) await t.step(crossing(-.00001));
    const expired = await t.step(crossing(-.00001));
    assert.equal(expired.retained,0);
    assert.ok(expired.z<0);
    t.contacts.resetHistory();
    const reset = await t.step(crossing(.00001));
    assert.equal(reset.tracked,0);
    assert.ok(reset.z>0);
  } finally {t.destroy()}
  assert.throws(()=>t.contacts.resetHistory(),/destroyed/);
  await assert.rejects(t.contacts.readHistoryCounters(),/destroyed/);
});

gpuTest('recovering through an expiring witness does not reverse the response a second time', async device => {
  const t = await fixture(device);
  try {
    for (const speed of [2.25, 2.4, 2.6]) {
      t.contacts.resetHistory();
      let z = .007, velocity = -speed, crossed = false;
      for (let k = 0; k < 10; k++) {
        const next = await t.step(crossing(z, .006*Math.sin(.42*k)), velocity);
        assert.ok(next.z + 1e-6 >= velocity, 'no second kick on recovery');
        velocity = next.z;
        z += velocity*dt;
        crossed ||= z < 0;
      }
      assert.ok(crossed && z > .006 && velocity > 0 && velocity < speed);
    }
  } finally { t.destroy(); }
});

gpuTest('overflow or overstretch invalidates the whole history window for the next step', async device => {
  for(const cap of [1,512]) {
    const t=await fixture(device,cap);
    try {
      await t.step(crossing(.002));
      const bad=crossing(.002);
      if(cap===512)bad[3]=1;
      assert.equal((await t.step(bad)).tracked,0);
      const counts=await t.contacts.readCounters();
      assert.ok(cap===1?counts.dropped>0:counts.overlongSegments===1);
      assert.equal((await t.step(crossing(-.002))).retained,0);
    } finally {t.destroy()}
  }
});
