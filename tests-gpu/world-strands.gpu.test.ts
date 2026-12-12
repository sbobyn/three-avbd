import assert from 'node:assert/strict';
import { World, type StrandOptions, type StrandPose } from '../src/lib/index.ts';
import { StrandSolver } from '../src/hair/strand-solver.ts';
import { gpuTest } from './device.ts';

function groom(): StrandOptions {
  return { verts: 4, positions: new Float32Array([.01,0,0, .03,0,0, .05,0,0, .07,0,0]),
    masses: new Float32Array([0,1e-6,1e-6,1e-6]), stretchShear: 38, bendTwist: 3.5e-8 };
}
const at = (x: number): StrandPose => ({ position: [x,0,0], rotation: [0,0,0,1] });
const near = (x: number, y: number) => assert.ok(Math.abs(x-y) < 2e-6, x+' vs '+y);

gpuTest('World strands match the original kernel through catch-up, gravity, contact and dt changes', async device => {
  const dt = 1/120;
  const world = await World.create({ device, dt, maxBodies: 4 });
  const o = groom();
  const a = world.addStrands(o);
  const direct = new StrandSolver({ device, frameDt: dt, substeps: 8, iterations: 8, timestamps: false,
    contactRadius: 0, friction: 0, gravity: world.gravity, colliders: [] }, { ...o, head: at(0) });
  try {
    o.positions.fill(NaN);
    const target = at(.004);
    a.moveTo(at(1));
    a.moveTo(target);
    target.position[0] = 2;
    assert.equal(world.update(0), 0);
    assert.equal(world.update(dt*2), 2);
    direct.step(at(.002));
    direct.step(at(.004));
    const read = a.read();
    const ref = direct.read();
    world.dt = 1/240;
    world.gravity = [0,0,-2];
    const sphere = at(.055).position;
    a.setColliders([{ a: sphere, radius: .018 }]);
    sphere.fill(9);
    direct.configure({ frameDt: world.dt, gravity: world.gravity, colliders: [
      { a: [.055,0,0], b: [.055,0,0], radius: .018, attached: false },
    ] });
    direct.step(at(.004));
    world.step();
    const initial = await read;
    assert.equal(initial.step, 2);
    assert.deepEqual(initial.positions, (await ref).pos);
    const next = await a.read(), expected = await direct.read();
    assert.equal(next.step, 3);
    assert.ok(next.positions.every(Number.isFinite));
    assert.deepEqual(next.positions, expected.pos);
    assert.deepEqual(next.velocities, expected.vel);
    assert.deepEqual(next.orientations, expected.quat);
    assert.throws(() => world.describe(), /strands/);
    await assert.rejects(world.save(), /strands/);
    assert.throws(() => { world.dt = 1e-10; }, /dt/);
    assert.equal(world.dt, 1/240);
    a.remove();
    a.remove();
    assert.equal(a.alive, false);
    await assert.rejects(a.read(), /removed/);
    assert.doesNotThrow(() => world.describe());
  } finally { direct.destroy(); world.destroy(); }
});

gpuTest('body roots read the solved GPU pose without readback and never follow a replacement', async device => {
  const world = await World.create({ device, maxBodies: 1, dt: 1/120, gravity: [0,0,0] });
  try {
    const parent = world.addSphere({ radius: .01, fixed: true })!;
    const s = world.addStrands({ ...groom(), parent });
    assert.throws(() => s.moveTo(at(0)), /parent/);
    const manual = world.addStrands(groom());
    const goal: StrandPose = { position: [.02,0,0], rotation: [0,0,Math.SQRT1_2,Math.SQRT1_2] };
    manual.moveTo(goal);
    parent.moveTo(goal.position, goal.rotation);
    world.step();
    const moved = await s.read();
    near(moved.positions[0], .02);
    near(moved.positions[1], .01);
    const reference = await manual.read();
    // Also compare the free tips: the root alone cannot detect lost substep history.
    for (let i = 0; i < moved.positions.length; i++) near(moved.positions[i], reference.positions[i]);
    manual.remove();
    parent.setEnabled(false);
    world.step();
    assert.deepEqual((await s.read()).positions, moved.positions);
    parent.setEnabled(true);
    world.step();
    parent.remove();
    assert.equal(s.alive, false);
    const replacement = world.addSphere({ radius: .01, velocity: [1,0,0] })!;
    assert.equal(replacement.index, parent.index);
    assert.throws(() => world.addStrands({ ...groom(), parent }), /parent/);
    const fresh = world.addStrands({ ...groom(), parent: replacement });
    world.step();
    near((await fresh.read()).positions[0], .01+world.dt);
  } finally { world.destroy(); }
});

gpuTest('strand sets own independent state, return borrowed storage and invalidate pending reads', async device => {
  const buffer = device.createBuffer({ size: 64, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC });
  const world = await World.create({ device, maxBodies: 2 });
  try {
    const a = world.addStrands({ ...groom(), positionBuffer: buffer });
    assert.equal(a.positionBuffer, buffer);
    assert.throws(() => world.addStrands({ ...groom(), positionBuffer: buffer }), /already in use/);
    const b = world.addStrands(groom());
    a.moveTo(at(.01));
    world.step();
    near((await a.read()).positions[0], .02);
    near((await b.read()).positions[0], .01);
    const pending = a.read();
    a.remove();
    await assert.rejects(pending, /removed/);
    world.destroy();
    assert.equal(b.alive, false);
    assert.throws(() => b.positionBuffer, /destroyed/);
    device.queue.writeBuffer(buffer, 0, new Float32Array(16));
    await device.queue.onSubmittedWorkDone();
  } finally { world.destroy(); buffer.destroy(); }
});

gpuTest('strands reject fixed storage, foreign parents and partial snapshots', async device => {
  const fixed = await World.create({ device, maxBodies: 8, storage: { growth: 'fixed', pairs: 4096, contacts: 8192, manifolds: 4096, joints: 256, hullVec4s: 4096 } });
  const world = await World.create({ device, maxBodies: 2 });
  try {
    assert.throws(() => fixed.addStrands(groom()), /adaptive/);
    const parent = fixed.addSphere({ radius: .05 })!;
    assert.throws(() => world.addStrands({ ...groom(), parent }), /parent/);
    const saving = world.save();
    assert.throws(() => world.addStrands(groom()), /progress/);
    const snapshot = await saving;
    const set = world.addStrands(groom());
    await assert.rejects(world.restore(snapshot), /strands/);
    set.remove();
    await world.restore(snapshot);
  } finally { fixed.destroy(); world.destroy(); }
});
