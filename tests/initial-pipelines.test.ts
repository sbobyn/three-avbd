import assert from 'node:assert/strict';
import { test } from 'node:test';
import { World, cylinderHull } from '../src/lib/index.ts';
import { fakeDevice } from './helpers/fake-gpu-log.ts';
import { gridMesh } from './helpers/meshes.ts';

const points = [0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1];
const contacts = new Set(['hashInsert', 'narrowphase', 'reuseManifolds']);
const fixed = { growth: 'fixed', pairs: 4096, contacts: 8192, manifolds: 4096, joints: 256, hullVec4s: 4096 } as const;

function recording(parallel: boolean) {
  const { device, log } = fakeDevice(9);
  const built: GPUComputePipelineDescriptor[] = [];
  const sync = device.createComputePipeline;
  device.createComputePipeline = d => {
    built.push(d);
    return sync(d);
  };
  if (parallel) device.createComputePipelineAsync = async d => device.createComputePipeline(d);
  const narrow = () => built.filter(d => d.compute.entryPoint === 'narrowphase');
  return { device, log, built, narrow };
}

test('an adaptive World waits for all independent pipelines, even when they finish in reverse order', async () => {
  const { device, log, narrow } = recording(true);
  const pending: (() => void)[] = [];
  const requested: string[] = [];
  device.createComputePipelineAsync = d => {
    assert.notEqual(d.layout, 'auto');
    requested.push(d.compute.entryPoint!);
    return new Promise(resolve => pending.push(() => resolve(device.createComputePipeline(d))));
  };
  let published = false;
  const started = World.create({ device, maxBodies: 8, maxParticles: 64, maxTargets: 2 }).then(w => { published = true; return w; });
  for (const entry of ['findPairs', 'argsColors', 'colorScatter', 'primal', 'primalParticles', 'dualDirect', 'rewindContacts']) {
    assert.ok(requested.includes(entry), entry);
  }
  assert.ok(!requested.some(name => contacts.has(name)));
  const first = pending.shift()!;
  for (const complete of pending.reverse()) complete();
  await new Promise(resolve => setImmediate(resolve));
  assert.equal(published, false);
  first();
  const world = await started;
  assert.equal(narrow().length, 0);
  world.addBox({ size: [1, 1, 1] });
  const set = world.addParticles({ positions: [0, 2, 0], radius: 0.1 })!;
  world.attach(set, 0, world.addTarget({ position: [0, 2, 0] })!);
  world.step();
  for (const entry of ['applyTargets', 'moveTargetAnchors', 'warmStartBodies', 'primal', 'primalParticles', 'dual', 'updateVelocities']) {
    assert.ok(log.includes(`pipe ${entry}`), entry);
  }
  assert.equal(narrow().length, 1);
  world.destroy();
});

test('hull, capsule, particle speculation and CCD compile only their final contact pipelines, with the same shader and step commands', async () => {
  for (const particles of [false, true]) {
    const run = async (parallel: boolean) => {
      const { device, log, built, narrow } = recording(parallel);
      const world = await World.create({ device, maxBodies: 8, ...(particles ? { maxParticles: 16, particleContactDistance: 0.01, ccd: true } : {}) });
      world.addBox({ size: [20, 1, 20], position: [0, -0.5, 0], fixed: true });
      world.addHull({ points, position: [0, 1.5, 0] });
      world.addCapsule({ radius: 0.2, halfLength: 0.5, position: [2, 1.5, 0] });
      if (particles) world.addParticles({ positions: [0, 2, 0], radius: 0.02 });
      world.step();
      const count = built.length;
      world.step({ reuseManifolds: true });
      assert.equal(built.length, count, 'no second build');
      const entries = built.filter(d => contacts.has(d.compute.entryPoint!));
      assert.equal(narrow().length, parallel ? 1 : particles ? 5 : 3);
      assert.equal(entries.length, 3 * narrow().length);
      world.destroy();
      return {
        final: entries.slice(-3),
        other: built.filter(d => !contacts.has(d.compute.entryPoint!)).sort((a, b) => (a.label ?? '').localeCompare(b.label ?? '')),
        operations: log.filter(line => !line.startsWith('pipeline ')),
      };
    };
    assert.deepEqual(await run(true), await run(false));
  }
});

test('mixed geometry builds only the final contact and emission pipelines, equivalent to eager setup', async () => {
  for (const angular of [false, true]) {
    const run = async (parallel: boolean) => {
      const { device, log, built } = recording(parallel);
      Object.assign(device.limits, { maxComputeWorkgroupSizeX: 256, maxComputeInvocationsPerWorkgroup: 256 });
      const world = await World.create({ device, maxBodies: 16, ccd: angular ? true : null, ccdRotation: angular });
      try {
        const wheel = cylinderHull(0.5, 0.2, 8, { rolling: true });
        world.addStaticMesh(gridMesh(2, 2));
        world.addCompound({ parts: [{ shape: 'sphere', radius: 0.2 }] });
        world.addCompound({ parts: [{ shape: 'hull', hull: wheel }] });
        world.addHeightfield({ rows: 3, columns: 3, size: [2, 2], heights: new Float32Array(9) });
        world.addCapsule({ radius: 0.2, halfLength: 0.4 });
        world.addHull({ shape: wheel });
        world.addBox({ size: [1, 1, 1] });
        world.flushCommands();
        const entries = ['geometryContacts', 'emitStaged', ...(angular ? ['turnChildren'] : [])];
        const staged = () => built.filter(d => entries.includes(d.compute.entryPoint!));
        if (parallel) assert.equal(staged().length, 0);
        else assert.ok(staged().length > entries.length);
        log.length = 0;
        world.step();
        const count = built.length;
        world.step();
        assert.equal(built.length, count);
        const last = entries.map(name => {
          const pipelines = staged().filter(d => d.compute.entryPoint === name);
          if (parallel) assert.equal(pipelines.length, 1, name);
          assert.ok(log.includes(`pipe ${name}`));
          return pipelines.at(-1)!;
        });
        return { last, commands: log.filter(line => /^(pipe |group |d |i )/.test(line)) };
      } finally { world.destroy(); }
    };
    assert.deepEqual(await run(true), await run(false));
  }
});

test('a failed first geometry build preserves the queued impulse and picks up a new shape on retry', async () => {
  for (const entry of ['geometryContacts', 'turnChildren', 'emitStaged', 'narrowphase']) {
    const { device, log, built } = recording(true);
    Object.assign(device.limits, { maxComputeWorkgroupSizeX: 256, maxComputeInvocationsPerWorkgroup: 256 });
    const world = await World.create({ device, maxBodies: 8, ccd: true, ccdRotation: true });
    try {
      const body = world.addCompound({ parts: [{ shape: 'sphere', radius: 0.2 }] })!;
      body.applyImpulse([1, 0, 0]);
      const compile = device.createComputePipeline;
      device.createComputePipeline = d => {
        if (d.compute.entryPoint === entry) throw new Error('injected failure at ' + entry);
        return compile(d);
      };
      assert.throws(() => world.step(), new RegExp('injected failure at ' + entry));
      assert.equal(world.stepCount, 0);
      assert.ok(!log.includes('pipe main') && !log.includes('pipe beginFrame'));
      device.createComputePipeline = compile;
      world.addHull({ points });
      world.step();
      const geometry = built.filter(d => d.compute.entryPoint === 'geometryContacts').at(-1)!;
      assert.match((geometry.compute.module as unknown as { code: string }).code, /fn polyOfPiece\(/);
      assert.ok(log.includes('pipe turnChildren'));
      world.step();
      assert.equal(log.filter(line => line === 'pipe main').length, 1, 'applied once on retry');
    } finally { world.destroy(); }
  }
});

test('fixed storage stays eager, a replacement backend avoids native contact pipelines until it is removed', async () => {
  const f = recording(true);
  f.device.createComputePipelineAsync = () => { throw new Error('unexpected async build'); };
  const pooled = await World.create({ device: f.device, maxBodies: 8, storage: fixed });
  assert.equal(f.narrow().length, 1);
  pooled.destroy();

  const { device, narrow } = recording(true);
  const world = await World.create({ device, maxBodies: 8 });
  world.addBox({ size: [1, 1, 1] });
  world.solver.setCollisionBackend({ prepare() {}, encode() {}, destroy() {} });
  world.step();
  assert.equal(narrow().length, 0);
  world.solver.setCollisionBackend(null);
  world.step();
  assert.equal(narrow().length, 1);
  world.solver.params.deepestBoxWitness = true;
  world.step();
  world.solver.params.deepestBoxWitness = false;
  world.step();
  assert.equal(narrow().length, 2, 'the plain pipeline survives toggling the witness');
  world.destroy();
});

test('a failed first narrowphase can be retried, and sensors activated before the first step retain their pipeline', async () => {
  for (const sensor of [false, true]) {
    const { device, log, narrow } = recording(true);
    const world = await World.create({ device, maxBodies: 8 });
    world.addBox({ size: [1, 1, 1], sensor });
    const original = device.createComputePipeline;
    device.createComputePipeline = d => {
      if (d.compute.entryPoint === 'narrowphase') throw new Error('injected narrowphase error');
      return original(d);
    };
    if (!sensor) {
      assert.throws(() => world.step(), /injected narrowphase/);
      assert.equal(world.stepCount, 0);
      assert.ok(!log.includes('pipe beginFrame'));
      device.createComputePipeline = original;
    }
    world.step();
    assert.equal(log.includes('pipe prepareSensors'), sensor);
    assert.ok(log.includes('pipe hashInsert'));
    assert.equal(narrow().length, 1);
    world.destroy();
  }
});

test('two Worlds can compile on the same device while one fails independently', async () => {
  const { device, log } = recording(true);
  const compile = device.createComputePipelineAsync;
  let rejectFirst!: (error: Error) => void;
  device.createComputePipelineAsync = d => d.compute.entryPoint === 'primalParticles'
    ? new Promise((_, reject) => { rejectFirst = reject; })
    : compile(d);
  const first = World.create({ device, maxBodies: 8, maxParticles: 8 });
  const sibling = await World.create({ device, maxBodies: 8 });
  rejectFirst(new Error('injected particle compiler failure'));
  await assert.rejects(first, /particle compiler failure/);
  sibling.addSphere({ radius: 0.5 });
  sibling.step();
  assert.ok(log.includes('pipe primal'));
  assert.ok(!log.includes('pipe primalParticles'));
  sibling.destroy();
});

test('a device lost during compilation cannot publish a World even if every pipeline resolves', async () => {
  const { device } = recording(true);
  let lose!: (info: GPUDeviceLostInfo) => void;
  Object.defineProperty(device, 'lost', { value: new Promise<GPUDeviceLostInfo>(resolve => { lose = resolve; }) });
  const first = World.create({ device, maxBodies: 8 });
  lose({ reason: 'unknown', message: 'lost during startup' } as GPUDeviceLostInfo);
  await assert.rejects(first, /lost during startup/);
});

test('a rejected or throwing compiler releases owned buffers and does not poison the device', async () => {
  for (const sync of [false, true]) {
    const { device } = recording(true);
    const make = device.createBuffer;
    const live = new Set<GPUBuffer>();
    device.createBuffer = descriptor => {
      const buffer = make(descriptor);
      live.add(buffer);
      buffer.destroy = () => { live.delete(buffer); };
      return buffer;
    };
    const compile = device.createComputePipelineAsync;
    const failure = new Error('injected pipeline error');
    device.createComputePipelineAsync = d => {
      if (d.compute.entryPoint === 'primal') {
        if (sync) throw failure;
        return Promise.reject(failure);
      }
      return compile(d);
    };
    await assert.rejects(World.create({ device, maxBodies: 8 }), failure);
    assert.equal(live.size, 0);
    device.createComputePipelineAsync = compile;
    const next = await World.create({ device, maxBodies: 8 });
    next.addSphere({ radius: 0.5 });
    next.step();
    next.destroy();
    assert.equal(live.size, 0);
  }
});
