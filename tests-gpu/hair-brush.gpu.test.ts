import assert from 'node:assert/strict';
import { buildHairBrush, type HairBrush } from '../examples/hair-brush.ts';
import { gpuTest } from './device.ts';

gpuTest('hair tools pin roots, retain front locks per stroke and direct free velocities', async device => {
  const make = (usage: number) => device.createBuffer({ size: 96, usage });
  const pos = make(GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST);
  const vel = make(GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC);
  const out = make(GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST);
  const brush = buildHairBrush(device, { pos, vel }, 2, 3);
  const input: HairBrush = { kind: 'grab', stroke: 1, origin: [0,0,1], ray: [0,0,-1], travel: [.05,0,0], velocity: [1,0,0], radius: .04, head: [0,0,-.1], headRadius: .08 };
  async function apply() {
    device.queue.writeBuffer(vel, 0, new Float32Array(24).map((_,i) => i % 4 === 3 ? .25 : 0));
    const encoder = device.createCommandEncoder();
    const pass = encoder.beginComputePass();
    brush.encode(pass, input);
    pass.end();
    encoder.copyBufferToBuffer(vel,0,out,0,96);
    device.queue.submit([encoder.finish()]);
    await out.mapAsync(GPUMapMode.READ);
    const v = new Float32Array(out.getMappedRange().slice(0));
    out.unmap();
    for (let i=0;i<24;i+=4) {
      assert.equal(v[i+3], .25);
      if (i % 12 === 0 || i % 12 === 8) assert.deepEqual([...v.slice(i,i+3)], [0,0,0]);
    }
    return v;
  }
  try {
    device.queue.writeBuffer(pos,0,new Float32Array([0,0,0,1, 0,0,0,1, .3,0,0,1, 0,0,-.2,1, 0,0,-.2,1, .3,0,-.2,1]));
    const first = await apply();
    assert.ok(first[4] > 0);
    assert.equal(first[16], 0);
    input.origin = [1,0,1];
    assert.deepEqual(await apply(), first);
    input.stroke++;
    assert.equal((await apply())[4], 0);
    input.origin = [0,0,1];
    input.head = [0,0,.2];
    input.stroke++;
    const hidden = await apply();
    assert.equal(hidden[4], 0);
    assert.equal(hidden[16], 0);
    input.head = [0,0,-.1];
    input.kind = 'comb';
    assert.ok((await apply())[4] > 0);
    input.kind = 'wind';
    const wind = await apply();
    assert.ok(wind[4] > 0 && wind[6] < 0);
  } finally {
    brush.destroy();
    for (const buffer of [pos,vel,out]) buffer.destroy();
  }
});
