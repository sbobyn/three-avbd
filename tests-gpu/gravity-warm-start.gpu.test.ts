// STE-4516. Public World, Y up, reversed allocation order, independent gravity
// scales and a non-centred load. The solver must account for moments as well as force.
import assert from 'node:assert/strict';
import { World, type ContactForceEvent } from '../src/lib/world.ts';
import { AVBD_CONFIGS } from '../tools/qualification-core.ts';
import { RATIOS } from '../tools/stability-core.ts';
import { stackScene, traceStack } from '../tools/stack-load.ts';
import { gpuTest } from './device.ts';

// Use the unmodified G7 observation window, including the transient and every
// intersecting pair. Forces are a separate check on how the state was reached.
gpuTest('gravityWarmStart carries all G7 box loads at ten iterations, including a direct support', async device => {
  for (const { margin } of Object.values(AVBD_CONFIGS)) for (const ratio of RATIOS) {
    for (const direct of ratio === 1000 ? [false, true] : [false]) {
      const scene = stackScene(ratio, direct);
      const result = await traceStack(device, scene, margin, { gravityWarmStart: true });
      const { verdict, metrics, firstUnloaded, firstMissing } = result;
      const label = `${direct ? 'direct' : 'stack'} ${ratio}× ${margin} m`;
      console.log(label, verdict, JSON.stringify(metrics), result.initial.at(-1), result.final.at(-1));
      assert.equal(verdict, 'pass', label);
      assert.equal(firstUnloaded, null, label);
      assert.equal(firstMissing, null, label);
      let weight = 0;
      for (let i = scene.bodies.length - 1; i > 0; i--) {
        weight += scene.bodies[i].mass * Math.abs(scene.gravity);
        for (const sample of [result.initial, result.final]) {
          const normal = sample[i - 1];
          assert.ok(Math.abs(normal - weight) <= 0.001 * weight, `${label} body ${i} supports ${normal} N, expected ${weight}`);
        }
      }
    }
  }
});

gpuTest('gravityWarmStart balances actual weights and moments and lets go when the base is removed', async device => {
  const world = await World.create({ device, gravity: [0, -10, 0], dt: 1 / 60, iterations: 10,
    maxBodies: 8, gravityWarmStart: true });
  try {
    const top = world.addBox({ position: [0.125, 1.5, 0], size: [1, 1, 1], density: 500, gravityScale: 2 })!;
    const bottom = world.addBox({ position: [0, 0.5, 0], size: [1, 1, 1], density: 1, contactForceThreshold: 0 })!;
    const floor = world.addBox({ position: [0, -0.5, 0], size: [5, 1, 5], fixed: true })!;
    const forces: ContactForceEvent[] = [];
    world.onContactForce(f => forces.push(f));
    world.step();
    await world.read();
    if (world.error) throw world.error;
    const base = forces.find(f => f.a === floor || f.b === floor);
    const load = forces.find(f => f.a === top || f.b === top);
    assert.ok(base && Math.abs(base.force - 10010) < 1);
    assert.ok(load && Math.abs(load.force - 10000) < 1);
    assert.ok(Math.abs(base.point[0] - 0.125 * 10000 / 10010) < 0.0001);
    floor.remove();
    for (let i = 1; i <= 12; i++) {
      world.step();
      await world.read();
      if (world.error) throw world.error;
      assert.ok(top.velocity[1] < 0 && bottom.velocity[1] < 0);
    }
    // Different gravity scales. The top falls twice as hard, pushing the bottom down with it.
    assert.ok(Math.abs(top.velocity[1] + 4) < 0.2 && Math.abs(bottom.velocity[1] + 4) < 0.2);
  } finally { world.destroy(); }
});

// A seeded multiplier must not pin bodies when their support changes. The
// free-fall check includes the first step and stops before any second impact.
for (const kind of ['floor', 'cut', 'lift'] as const) gpuTest(`gravityWarmStart releases the right bodies on ${kind}`, async device => {
  const world = await World.create({ device, maxBodies: 12, dt: 1 / 60, iterations: 10,
    gravity: [0, -10, 0], gravityWarmStart: true });
  try {
    const floor = world.addBox({ fixed: true, size: [10, 1, 10], position: [0, -0.5, 0] })!;
    const boxes = Array.from({ length: 10 }, (_, i) => world.addBox({
      position: [0, i + 0.5, 0], size: [1, 1, 1], density: i === 9 ? 1000 : 1,
    })!);
    for (let j = 0; j < 10; j++) world.step();
    await world.read();
    if (world.error) throw world.error;
    assert.ok(Math.abs(boxes[9].position[1] - 9.5) < 1e-4);
    if (kind === 'floor') floor.remove();
    if (kind === 'cut') boxes[4].remove();
    if (kind === 'lift') boxes[9].applyImpulse([0, 3000, 0]);
    const last = kind === 'floor' ? 30 : 12;
    for (let j = 1; j <= last; j++) {
      world.step();
      if (j !== 1 && j !== 6 && j !== last) continue;
      await world.read();
      if (world.error) throw world.error;
      boxes.forEach((b, i) => {
        if (kind === 'cut' && i === 4) return;
        const free = kind === 'floor' || (kind === 'cut' ? i > 4 : i === 9);
        const expected = free ? (kind === 'lift' ? 3 : 0) - j / 6 : 0;
        assert.ok(Math.abs(b.velocity[1] - expected) < (kind === 'lift' ? 0.05 : 0.005),
          `${kind} step ${j} body ${i}: ${b.velocity[1]} vs ${expected}`);
      });
    }
  } finally { world.destroy(); }
});

// The caller can explicitly keep the previous patch for a substep. Move
// the load past the edge and stop it, once in each horizontal direction and
// with reversed body order. Neither stale nor shifted friction anchors may
// supply a normal force outside the base.
gpuTest('gravityWarmStart rejects stale anchors on an explicitly retained patch', async device => {
  const travel = 1 / 512, speed = 60 * travel;
  async function step(gravityWarmStart: boolean, stickByForce: boolean) {
    const w = await World.create({ device, maxBodies: 4, dt: 1 / 60, iterations: 10,
      gravity: [0, 0, 0], gravityWarmStart, stickByForce });
    try {
      const unit = { size: [1, 1, 1] as [number, number, number], friction: 0, density: 1 };
      const x = w.addBox({ ...unit, position: [0, 0.5, 0], velocity: [speed, 0, 0] })!;
      w.addBox({ ...unit, position: [-0.5, -0.5, 0], fixed: true });
      w.addBox({ ...unit, position: [4, -0.5, -0.5], fixed: true });
      const z = w.addBox({ ...unit, position: [4, 0.5, 0], velocity: [0, 0, speed] })!;
      w.step();
      x.applyImpulse([-speed, 0, 0]);
      z.applyImpulse([0, 0, -speed]);
      w.gravity = [0, -8, 0];
      w.step({ reuseManifolds: true });
      await w.read();
      if (w.error) throw w.error;
      const contacts = await w.solver.readContactList();
      for (const [box, axis] of [[x, 0], [z, 2]] as const) {
        const patch = contacts.filter(c => c.a === box.index || c.b === box.index);
        assert.equal(patch.length, 4);
        assert.ok(Math.abs(box.position[axis] - travel) < 1e-6);
        assert.ok(box.velocity[1] < 0);
        if (stickByForce) {
          // Friction moved one anchor into alignment, past its own box face.
          const extent = Math.max(...patch.flatMap(c => [Math.abs(c.rA[axis]), Math.abs(c.rB[axis])]));
          assert.ok(Math.abs(extent - (0.5 + travel)) < 1e-6);
        } else {
          // The retained edge is still under the centre in the box's frame.
          assert.equal(Math.max(...patch.map(c => (c.a === box.index ? c.rA : c.rB)[axis])), 0);
        }
      }
      return [x, z].flatMap(b => [...b.position, ...b.rotation, ...b.velocity, ...b.angularVelocity]);
    } finally { w.destroy(); }
  }
  for (const stickByForce of [false, true]) {
    const stock = await step(false, stickByForce), enabled = await step(true, stickByForce);
    assert.deepEqual(enabled, stock, 'a stale patch must use the ordinary contact solve');
  }
});

// Reuse normally tolerates 2 mm of motion. A smaller slide either way can
// change which side of the edge carries the weight, even with zero normal gap.
gpuTest('gravityWarmStart updates both edges of the balance threshold when a base stops', async device => {
  const travel = 1 / 512;
  for (const { margin } of Object.values(AVBD_CONFIGS)) {
    const w = await World.create({ device, maxBodies: 16, gravity: [0, 0, 0], dt: 1 / 60,
      iterations: 10, contactMargin: margin, gravityWarmStart: true });
    try {
      const unit = { size: [1, 1, 1] as [number, number, number], friction: 0 };
      const loads = [-travel, 0, travel].flatMap((edge, i) => {
        const x = 6 + i * 4, z = i * 4;
        const a = w.addBox({ ...unit, position: [0, 0.5, z] })!;
        const left = w.addBox({ ...unit, position: [-0.5, -0.5, z], fixed: true })!;
        const back = w.addBox({ ...unit, position: [x, -0.5, -0.5], fixed: true })!;
        const b = w.addBox({ ...unit, position: [x, 0.5, 0] })!;
        if (edge) {
          left.moveTo([edge - 0.5, -0.5, z]);
          back.moveTo([x, -0.5, edge - 0.5]);
        }
        return [{ edge, box: a, base: left, axis: 0 }, { edge, box: b, base: back, axis: 2 }];
      });
      w.addBox({ size: [50, 1, 50], position: [0, -2, 4], fixed: true, friction: 0 });
      w.step();
      w.gravity = [0, -8, 0];
      w.step();
      await w.read();
      if (w.error) throw w.error;
      const contacts = await w.solver.readContactList();
      for (const { edge, box, base, axis } of loads) {
        const patch = contacts.filter(c => c.a === box.index || c.b === box.index);
        assert.equal(patch.length, 4);
        assert.equal(base.position[axis] + 0.5, edge);
        assert.equal(Math.max(...patch.map(c => (c.a === box.index ? c.rA : c.rB)[axis])), edge);
        if (edge < 0) assert.ok(box.velocity[1] < 0 && (axis === 0 ? box.angularVelocity[2] < 0 : box.angularVelocity[0] > 0));
      }
      for (let i = 1; i < 240; i++) w.step();
      await w.read();
      if (w.error) throw w.error;
      for (const { edge, box, axis } of loads) {
        if (edge < 0) assert.ok(box.position[axis] > 0.5 && box.position[1] < 0);
        else {
          assert.ok(Math.abs(box.position[1] - 0.5) < 1e-5 && Math.abs(box.position[axis]) < 1e-5);
          assert.ok(Math.hypot(...box.velocity, ...box.angularVelocity) < 1e-5);
        }
      }
    } finally { w.destroy(); }
  }
});

// Near a corner a balanced load can require zero pressure at the far
// point. An unconstrained least-squares fit would pull at that point.
gpuTest('gravityWarmStart supports a corner without tension and releases past it', async device => {
  const travel = 1 / 512;
  for (const { margin } of Object.values(AVBD_CONFIGS)) {
    const w = await World.create({ device, maxBodies: 8, dt: 1 / 60, iterations: 10,
      gravity: [0, 0, 0], contactMargin: margin, gravityWarmStart: true });
    try {
      const unit = { size: [1, 1, 1] as [number, number, number], friction: 0 };
      const loads = [travel, 0, -travel].map((edge, i) => {
        const z = 6 * i;
        const box = w.addBox({ ...unit, position: [0, 0.5, z], density: 1 })!;
        const base = w.addBox({ ...unit, position: [-0.5, -0.5, z - 0.5], fixed: true })!;
        if (edge) base.moveTo([edge - 0.5, -0.5, z - 0.5 + edge]);
        return { edge, box, z };
      });
      w.addBox({ size: [50, 1, 50], position: [0, -2, 6], fixed: true, friction: 0 });
      w.step();
      w.gravity = [0, -8, 0];
      w.step();
      const contacts = await w.solver.readContactList();
      for (const { box, edge } of loads) {
        if (edge < 0) continue;
        const patch = contacts.filter(c => c.a === box.index || c.b === box.index);
        assert.equal(patch.length, 4);
        assert.ok(patch.every(c => c.lam[0] <= 0));
        assert.ok(Math.abs(patch.reduce((sum, c) => sum - c.lam[0], 0) - 8) < 0.001);
        for (const axis of [0, 2]) {
          const moment = patch.reduce((sum, c) => sum + c.lam[0] * (c.a === box.index ? c.rA : c.rB)[axis], 0);
          assert.ok(Math.abs(moment) < 0.001);
        }
      }
      for (let i = 1; i < 360; i++) w.step();
      await w.read();
      if (w.error) throw w.error;
      for (const { box, edge, z } of loads) {
        const [x, y, p] = box.position;
        if (edge < 0) assert.ok(x > 0.5 && p > z + 0.5 && y < 0);
        else assert.ok(Math.hypot(x, y - 0.5, p - z) < 1e-5);
      }
    } finally { w.destroy(); }
  }
});

// The pressure centre can be exactly on one edge and close to another.
// Round-off in the first rotation update must not drop it on step two.
gpuTest('gravityWarmStart respects the entire support square on all three gravity axes', async device => {
  const offsets = [-9 / 16, -0.5, -7 / 16, 0, 7 / 16, 0.5, 9 / 16];
  for (const axis of [0, 1, 2]) {
    const dir = axis === 0 ? 1 : -1;
    const gravity: [number, number, number] = [0, 0, 0];
    gravity[axis] = 8 * dir;
    const w = await World.create({ device, maxBodies: 128, dt: 1 / 60, iterations: 10, gravity, gravityWarmStart: true });
    try {
      const unit = { size: [1, 1, 1] as [number, number, number], density: 1, friction: 0 };
      const u = (axis + 1) % 3, v = (axis + 2) % 3;
      const cases = offsets.flatMap((x, j) => offsets.map((y, k) => {
        const p: [number, number, number] = [0, 0, 0];
        p[axis] = -dir / 2;
        p[u] = 4 * (j - 3);
        p[v] = 4 * (k - 3);
        const q: [number, number, number] = [...p];
        q[axis] += dir;
        q[u] += x;
        q[v] += y;
        const baseFirst = (j + k + axis) % 2 === 1;
        if (baseFirst) w.addBox({ ...unit, position: q, fixed: true });
        const box = w.addBox({ ...unit, position: p })!;
        if (!baseFirst) w.addBox({ ...unit, position: q, fixed: true });
        return { box, p, inside: Math.max(Math.abs(x), Math.abs(y)) <= 0.5, label: `axis ${axis}, offset (${x}, ${y})` };
      }));
      for (let i = 1; i <= 12; i++) {
        w.step();
        if (i > 2 && i < 12) continue;
        await w.read();
        if (w.error) throw w.error;
        for (const { box, p, inside, label } of cases) {
          if (inside) assert.ok(Math.hypot(...box.position.map((c, a) => c - p[a])) < 1e-5, `${label}, step ${i}`);
          else if (i === 1) assert.ok(dir * box.velocity[axis] > 0, label);
        }
      }
    } finally { w.destroy(); }
  }
});

// If any link fails, leave even the otherwise eligible patches above it alone.
// Include two leaves sharing a base, a tipping load, a moving base, a gap and
// a sub-rest-speed launch. None admits the static pressure solution.
gpuTest('gravityWarmStart leaves ineligible contact paths to the normal solve', async device => {
  async function pose(gravityWarmStart: boolean) {
    const world = await World.create({ device, maxBodies: 24, gravity: [0, -10, 0], dt: 1 / 60,
      iterations: 10, gravityWarmStart });
    try {
      const unit: [number, number, number] = [1, 1, 1];
      for (let i = 0; i < 6; i++) {
        const x = i * 8;
        world.addBox({ fixed: true, size: [5, 1, 5], position: [x, -0.5, 0],
          velocity: [i === 2 ? 0.2 : 0, 0, 0], sensor: i === 5 });
        if (i !== 3) world.addBox({ size: i === 0 ? [4, 1, 1] : unit, position: [x, 0.5, 0], density: 1 });
        if (i === 0) world.addBox({ size: unit, position: [x - 1, 1.5, 0], density: 1 });
        world.addBox({ size: unit, position: [x + (i === 0 ? 1 : i === 1 ? 0.7 : 0), i === 3 ? 0.502 : 1.5, 0],
          velocity: [0, i === 4 ? 0.04 : 0, 0], density: 1000 });
      }
      world.step();
      await world.read();
      if (world.error) throw world.error;
      return world.bodies.flatMap(b => [...b.position, ...b.rotation, ...b.velocity, ...b.angularVelocity]);
    } finally { world.destroy(); }
  }
  const before = await pose(false), after = await pose(true);
  assert.equal(after.length, before.length);
  for (let i = 0; i < before.length; i++) assert.ok(Math.abs(after[i] - before[i]) < 1e-5,
    `component ${i}: ${after[i]} vs ${before[i]}`);
});
