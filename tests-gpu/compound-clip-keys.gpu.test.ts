// STE-4444. The contact buffer must distinguish even the clip indices that share a readback key.
import assert from 'node:assert/strict';
import {
  COMPOUND_HULL_KEYS_WGSL, COMPOUND_KEYS_WGSL, compoundContactFeature, compoundHullKey,
  compoundHullVertexKeysWGSL, compoundMeshKey, HULL_VERTEX_INDEX,
} from '../src/avbd3d/gpu/compound-keys.ts';
import { SDF_ROLLING_BIT } from '../src/avbd3d/gpu/layout.ts';
import { gpuTest } from './device.ts';

gpuTest('compound hull warm starts distinguish all 64 clips and 32 vertices on either face without changing readback', async (device) => {
  const code = `
    const SDF_ROLLING_BIT = ${SDF_ROLLING_BIT}u;
    ${COMPOUND_KEYS_WGSL}
    ${compoundHullVertexKeysWGSL(COMPOUND_HULL_KEYS_WGSL)}
    @group(0) @binding(0) var<storage, read_write> keys: array<u32>;
    @compute @workgroup_size(64)
    fn main(@builtin(global_invocation_id) id: vec3u) {
      let i = id.x % 96u;
      let p = select(i, i + ${HULL_VERTEX_INDEX - 64}u, i >= 64u);
      keys[id.x] = compoundHullKey(((id.x / 96u) << 24u) | (59u << 16u) | (58u << 8u) | p, 15u, 14u, false);
    }`;
  const pipeline = device.createComputePipeline({ layout: 'auto', compute: { module: device.createShaderModule({ code }), entryPoint: 'main' } });
  const size = 2 * 96 * 4;
  const keys = device.createBuffer({ size, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
  const read = device.createBuffer({ size, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
  try {
    const encoder = device.createCommandEncoder();
    const pass = encoder.beginComputePass();
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, device.createBindGroup({ layout: pipeline.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: keys } }] }));
    pass.dispatchWorkgroups(3);
    pass.end();
    encoder.copyBufferToBuffer(keys, 0, read, 0, size);
    device.queue.submit([encoder.finish()]);
    await read.mapAsync(GPUMapMode.READ);
    const packed = new Uint32Array(read.getMappedRange());
    assert.equal(new Set(packed).size, packed.length);
    for (const [i, key] of packed.entries()) {
      const n = i % 96;
      const raw = (Math.floor(i / 96) << 24) | (59 << 16) | (58 << 8) | (n < 64 ? n : HULL_VERTEX_INDEX + n - 64);
      assert.equal(compoundContactFeature(key), compoundHullKey(raw, 15, 14, false));
    }
    const mesh = compoundMeshKey(0x3ffffff, 15);
    assert.equal(compoundContactFeature(mesh), mesh);
  } finally {
    read.destroy();
    keys.destroy();
  }
});
