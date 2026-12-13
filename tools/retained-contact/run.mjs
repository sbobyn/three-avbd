import { readFileSync, writeFileSync, lstatSync } from 'node:fs';
import { createHash } from 'node:crypto';
import { pack, reference, check, sha } from './core.mjs';

const code = readFileSync(new URL('./stable.wgsl', import.meta.url), 'utf8');
const shaderSHA = createHash('sha256').update(code).digest('hex');
const args = process.argv.slice(2);
const input = pack();
const cpu = check(reference());
if (!cpu.every(row => row.accepted)) throw new Error("CPU reference failed");
if (args.length === 0) {
  console.log(JSON.stringify({ cpu, sha, shaderSHA }, null, 2));
} else if (args.length !== 2 || args[0] !== '--gpu' || !args[1] || lstatSync(args[1], { throwIfNoEntry: false })) {
  console.error('Expected no arguments (CPU) or --gpu NEW_REPORT.json');
  process.exitCode = 2;
} else {
  const report = { sha, shaderSHA, cpu, errors: [], accepted: false };
  const buffers = [];
  let device;
  try {
    const { create, globals } = await import('webgpu');
    Object.assign(globalThis, globals);
    const gpu = create([]);
    globalThis.__storageKeep = [gpu];
    const adapter = await gpu.requestAdapter();
    if (!adapter) throw new Error('No hardware');
    globalThis.__storageKeep.push(adapter);
    const { vendor, architecture, isFallbackAdapter } = adapter.info;
    report.adapter = { vendor, architecture, isFallbackAdapter };
    if (vendor !== 'apple' || architecture !== 'metal-3' || isFallbackAdapter !== false)
      throw new Error('Hardware gate refused');
    device = await adapter.requestDevice();
    globalThis.__storageKeep.push(device);
    device.addEventListener('uncapturederror', e => report.errors.push(e.error.message));
    void device.lost.then(info => {
      if (info.reason !== 'destroyed') report.errors.push('device lost: ' + info.message);
    });
    device.pushErrorScope('validation');
    try {
      const module = device.createShaderModule({code});
      const compilation = await module.getCompilationInfo();
      report.compilation = compilation.messages.map(({type, message, lineNum}) => ({type, message, lineNum}));
      if (report.compilation.some(m => m.type === 'error')) throw new Error('Shader compilation failed');
      const bind = device.createBindGroupLayout({ entries: ['storage','read-only-storage','storage'].map((type,binding) =>
        ({ binding, visibility: GPUShaderStage.COMPUTE, buffer: { type } })) });
      const layout = device.createPipelineLayout({bindGroupLayouts: [bind]});
      const pipelines = [];
      for (const entryPoint of ['advance']) {
        pipelines.push(await device.createComputePipelineAsync({layout,compute:{module,entryPoint}}));
      }
      const buffer = (size, usage) => {
        const b = device.createBuffer({size,usage});
        buffers.push(b);
        return b;
      };
      const u = GPUBufferUsage;
      const data = [input.rows,input.configs].map(x => {
        const b = buffer(x.byteLength,u.STORAGE|u.COPY_DST);
        device.queue.writeBuffer(b,0,x);
        return b;
      });
      const size = input.size;
      const output = buffer(size,u.STORAGE|u.COPY_SRC);
      const read = buffer(size,u.MAP_READ|u.COPY_DST);
      const group = device.createBindGroup({layout:bind,entries:[...data,output].map((buffer,binding) =>
        ({ binding,resource:{buffer} })) });
      for (let step=0; step<input.steps; step++) {
        const encoder = device.createCommandEncoder();
        const pass = encoder.beginComputePass();
        pass.setBindGroup(0,group);
        for (const pipeline of pipelines) {
          pass.setPipeline(pipeline);
          pass.dispatchWorkgroups(input.count);
        }
        pass.end();
        if (step===input.steps-1) encoder.copyBufferToBuffer(output,0,read,0,size);
        device.queue.submit([encoder.finish()]);
      }
      await read.mapAsync(GPUMapMode.READ);
      let result;
      try { result = new Float32Array(read.getMappedRange().slice(0)); }
      finally { read.unmap(); }
      report.rawWords = [...new Uint32Array(result.buffer)];
      report.rows = check(result);
    } finally {
      const error = await device.popErrorScope();
      if (error) report.errors.push(error.message);
    }
  } catch (e) { report.errors.push(e.message); }
  finally {
    for (const b of buffers) {
      try { b.destroy(); } catch (e) { report.errors.push(e.message); }
    }
    if (device) {
      try { device.destroy(); await device.lost; } catch (e) { report.errors.push(e.message); }
    }
  }
  report.accepted = !!report.rows && report.rows.every(r=>r.accepted) && report.errors.length === 0;
  writeFileSync(args[1],JSON.stringify(report,null,2)+'\n',{flag:'wx'});
  if (!report.accepted) { console.error(report.errors); if(report.rows) console.table(report.rows); process.exitCode = 1; }
  else console.table(report.rows);
}
