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

gpuTest('overlapping moving spheres: refine both normals without destabilizing the strand', async device => {
  // The second projection can move the tip back into the first sphere.
  // Advance the pair 18 mm and back in one second, then let the strand settle.
  for (const order of [1, -1]) {
    const world = await World.create({ device, maxBodies: 1, dt: 1/120 });
    try {
      const verts = 13;
      const positions = new Float32Array(verts * 3);
      for (let i = 0; i < verts; i++) positions[3*i+1] = .15 - i*.01;
      const masses = new Float32Array(verts).fill(1e-6);
      masses[0] = 0;
      const options = { verts, positions, masses, stretchShear: 38, bendTwist: 3.5e-8, damping: 12, friction: .2 };
      const control = world.addStrands(options);
      const refined = world.addStrands({ ...options, refineContacts: true });
      let baseline = 0, depth = 0, speed = 0, strain = 0, settled = 0;
      for (let step = 1; step <= 240; step++) {
        const y = .009 * (1 - Math.cos(2*Math.PI*Math.min(step,120)/120));
        const obstacles = [order, -order].map(k => ({ a: [k*.034, y, 0] as [number,number,number], radius: .04 }));
        control.setColliders(obstacles);
        refined.setColliders(obstacles);
        world.step();
        for (const set of [control, refined]) {
          const { positions: p, velocities: v, orientations } = await set.read();
          assert.ok(p.every(Number.isFinite) && v.every(Number.isFinite) && orientations.every(Number.isFinite));
          near(p[0], 0); near(p[1], .15); near(p[2], 0);
          for (let j = 4; j < p.length; j += 4) {
            const overlap = .04 - Math.hypot(Math.abs(p[j]) - .034, p[j+1] - y, p[j+2]);
            if (set === control) { baseline = Math.max(baseline, overlap); continue; }
            depth = Math.max(depth, overlap);
            const length = Math.hypot(p[j]-p[j-4], p[j+1]-p[j-3], p[j+2]-p[j-2]);
            strain = Math.max(strain, Math.abs(length/.01 - 1));
            const u = Math.hypot(v[j], v[j+1], v[j+2]);
            speed = Math.max(speed, u);
            if (step > 210) settled = Math.max(settled, u);
          }
        }
      }
      console.log({ order, baseline, depth, speed, strain, settled });
      assert.ok(depth < 1e-5 && depth < baseline / 5, 'reduce sampled penetration below 10 micrometres');
      assert.ok(strain < .03 && speed < .6 && settled < .01, 'bounded stretch and speed through settling');
    } finally { world.destroy(); }
  }
});
