import assert from 'node:assert/strict';
import { closestSegmentParams } from '../src/avbd3d/ref/capsule.ts';
import { World } from '../src/lib/world.ts';
import { createStrandContacts, type StrandContactOptions } from '../src/hair/strand-contact.ts';
import { StrandSolver, type Q, type V3 } from '../src/hair/strand-solver.ts';
import { gpuTest } from './device.ts';

const dt = 1 / 120;
const head = { position: [0, 0, 0] as V3, rotation: [0, 0, 0, 1] as Q };
function rods(device: GPUDevice, positions: Float32Array, verts: number, masses: Float32Array = new Float32Array(positions.length / 3).fill(6.25e-7)) {
  return new StrandSolver({
    device, frameDt: dt, substeps: 8, iterations: 8, damping: 2, contactRadius: .003, friction: 0, colliders: [], timestamps: false,
  }, { positions, verts, masses, stretchShear: 38, bendTwist: 3.5e-8, head });
}

// Two perpendicular, 4 cm segments. None of the endpoints comes closer than
// 2 cm to the other segment. The candidate must come from the interiors.
const crossing = (z: number) => new Float32Array([-.02, 0, 0, .02, 0, 0, 0, -.02, z, 0, .02, z]);

async function trial(device: GPUDevice, positions: Float32Array, change: Partial<StrandContactOptions> = {}, masses?: Float32Array) {
  const verts = change.verts ?? 2;
  const solver = rods(device, positions, verts, masses);
  const contacts = createStrandContacts(device, solver.particles, { positions, dt, verts, radius: .003, strength: 1, ...change });
  const initial = await solver.read();
  return {
    async measure(live: Float32Array, speed: V3 = [0, 0, 0]) {
      const p = initial.pos.slice(), v = initial.vel.slice();
      for (let i = 0; i < live.length / 3; i++) {
        p.set(live.subarray(i * 3, i * 3 + 3), 4 * i);
        v[4 * i + 3] = i + .25;
      }
      v.set(speed, 4);
      device.queue.writeBuffer(solver.particles.pos, 0, p);
      device.queue.writeBuffer(solver.particles.vel, 0, v);
      const encoder = device.createCommandEncoder();
      const pass = encoder.beginComputePass();
      contacts.encode(pass);
      pass.end();
      device.queue.submit([encoder.finish()]);
      const { pos, vel } = await solver.read();
      assert.deepEqual(pos, p, 'does not displace the groom or change masses');
      assert.ok(vel.every(Number.isFinite));
      for (let i = 0; i < live.length / 3; i++) {
        assert.equal(vel[4 * i + 3], v[4 * i + 3], 'adaptive history');
        if (i % verts === 0) assert.deepEqual(vel.slice(4 * i, 4 * i + 4), v.slice(4 * i, 4 * i + 4), 'kinematic root');
        assert.ok(Math.hypot(...[0, 1, 2].map(k => vel[4 * i + k] - v[4 * i + k])) <= (change.maxSpeed ?? .25) + 1e-6);
      }
      return { vel, counts: await contacts.readCounters() };
    },
    destroy() { contacts.destroy(); solver.destroy(); },
  };
}

gpuTest('strand contacts find a new interior crossing once and clear it on separation', async device => {
  const t = await trial(device, crossing(.1));
  try {
    assert.equal((await t.measure(crossing(.1))).counts.contacts, 0);
    const { counts, vel } = await t.measure(crossing(.002));
    assert.deepEqual(counts, { contacts: 1, speculative: 0, overflowBuckets: 0, dropped: 0, overlongSegments: 0, correctedVertices: 2 });
    assert.ok(vel[6] < -.14 && vel[14] > .14);
    assert.equal(vel[6], -vel[14]);
    assert.deepEqual((await t.measure(crossing(.002))).vel, vel);
    const reverse = await t.measure(crossing(-.002));
    assert.equal(reverse.vel[6], -vel[6]);
    const apart = await t.measure(crossing(.1));
    assert.equal(apart.counts.contacts, 0);
    assert.equal(apart.counts.correctedVertices, 0);
    assert.equal(apart.vel[6], 0);
    const exact = await t.measure(crossing(0));
    assert.ok(Math.abs(exact.vel[6]) > .2 && exact.vel[6] === -exact.vel[14]);
  } finally { t.destroy(); }
  // Same crossing, this time as two legs of a single bent guide.
  const folded = await trial(device, crossing(.002), { verts: 4 });
  try {
    const { counts } = await folded.measure(crossing(.002));
    assert.equal(counts.contacts, 0);
    assert.equal(counts.correctedVertices, 0);
  } finally { folded.destroy(); }
});

gpuTest('segment contact visits the far cells on both sides and forgets old links', async device => {
  // The rest pose and zero shell give 25 mm cells. The two live segments
  // meet only at their free tips in cell (1,1,1). From their lower corners
  // the offsets are (2,2,0) and (0,0,2), whatever the insertion order.
  const t = await trial(device, crossing(.1), { shell: 0 });
  try {
    const tips = Float32Array.of(-.017, -.017, .031, .031, .031, .031, .032, .032, -.017, .032, .032, .031);
    const first = await t.measure(tips);
    assert.equal(first.counts.contacts, 1);
    assert.equal(first.counts.correctedVertices, 2);
    assert.equal(first.counts.dropped + first.counts.overlongSegments, 0);
    assert.ok(first.vel[4] < 0 && first.vel[4] === -first.vel[12]);
    // Both now fit in their own cell. None of the other 26 links is valid.
    const short = Float32Array.of(.006, .006, .006, .010, .006, .006, .032, .032, .032, .036, .032, .032);
    assert.equal((await t.measure(short)).counts.contacts, 0);
    assert.deepEqual(await t.measure(tips), first);
  } finally { t.destroy(); }
});

gpuTest('dynamic hash visits the same pairs as an exhaustive CPU search across multiple workgroups', async device => {
  // Independent brute force catches repeated links across cells and missed
  // pairs with negative coordinates. No broadphase or GPU ordering assumed.
  let seed = 12345;
  const random = () => (seed = (Math.imul(1664525, seed) + 1013904223) >>> 0) / 2 ** 32;
  const positions = Float32Array.from({ length: 128 * 6 }, () => .08 * (random() - .5));
  const segments = Array.from({ length: 128 }, (_, i) => {
    const a = [...positions.subarray(6 * i, 6 * i + 3)];
    return { a, u: a.map((x, k) => positions[6 * i + k + 3] - x) };
  });
  let pairs = 0;
  for (let i = 0; i < segments.length; i++) {
    const { a, u } = segments[i];
    for (let j = 0; j < i; j++) {
      const { a: b, u: v } = segments[j];
      const [s, t] = closestSegmentParams(a, u, b, v);
      if (s === 0 && t === 0) continue; // two fixed roots
      if (Math.hypot(...a.map((x, k) => x - b[k] + s * u[k] - t * v[k])) < .006) pairs++;
    }
  }
  const t = await trial(device, positions);
  try {
    const first = await t.measure(positions);
    assert.equal(first.counts.dropped + first.counts.overlongSegments, 0);
    assert.ok(pairs > segments.length);
    assert.equal(first.counts.contacts, pairs);
    assert.deepEqual(await t.measure(positions), first, 'list order cannot affect the fixed-point reduction');
  } finally { t.destroy(); }
});

gpuTest('strand contacts limit friction, respect masses and test closing motion in the speculative shell', async device => {
  for (const friction of [0, .25]) {
    const t = await trial(device, crossing(.002), { friction }, new Float32Array([0, 1, 0, 2]));
    try {
      const { vel } = await t.measure(crossing(.002), [1, 0, 0]);
      assert.ok(Math.abs(vel[6] + 2 * vel[14]) < 2e-5);
      assert.ok(Math.abs((1 - vel[4]) - friction * Math.abs(vel[6])) < 2e-5);
      assert.ok(Math.abs((1 - vel[4]) - 2 * vel[12]) < 2e-5);
      const closing = await t.measure(crossing(.007), [0, 0, .4]);
      assert.equal(closing.counts.speculative, 1);
      assert.ok(closing.vel[6] < .4 && closing.vel[14] > 0);
      assert.equal((await t.measure(crossing(.007), [0, 0, -.4])).counts.contacts, 0);
      assert.equal((await t.measure(crossing(.002), [0, 0, -.4])).counts.contacts, 0);
    } finally { t.destroy(); }
  }
});

gpuTest('strand contacts handle coincident locks, inactive guides, overlong segments and bucket overflow', async device => {
  const rest = new Float32Array([0, 0, 0, 0, -.02, 0, 0, 0, 0, 0, -.02, 0]);
  for (const options of [{ strength: 0 }, { radius: Float32Array.of(.002, 0) }, { maxSpeed: .03 }]) {
    const t = await trial(device, rest, options);
    try {
      const { vel, counts } = await t.measure(rest);
      if (options.maxSpeed) {
        assert.equal(counts.contacts, 1);
        assert.ok(Math.hypot(...vel.slice(4, 7)) > .029);
      } else {
        assert.equal(counts.contacts, 0);
        assert.deepEqual([...vel.slice(4, 7)], [0, 0, 0]);
      }
    } finally { t.destroy(); }
  }
  const dense = new Float32Array(64 * 6);
  for (let i = 0; i < dense.length; i += 12) dense.set(rest, i);
  const t = await trial(device, dense, { maxBucket: 4 });
  try {
    const { counts } = await t.measure(dense);
    assert.ok(counts.overflowBuckets > 0 && counts.dropped > 0);
    dense[4] = -1;
    assert.equal((await t.measure(dense)).counts.overlongSegments, 1);
  } finally { t.destroy(); }
});

gpuTest('strand contacts recover moving guide volume while bounding strain in a coupled rod solve', async device => {
  // Free tips 12 mm apart approach one another at 0.38 m/s. Rest axes
  // down, fixed roots. Require improvement on the control, not zero overlap.
  const verts = 11, points = 2 * verts;
  const positions = new Float32Array(points * 3);
  const initial = new Float32Array(points * 4);
  for (let i = 0; i < points; i++) {
    positions.set([i < verts ? -.006 : .006, 1.6 - .015 * (i % verts), 0], 3 * i);
    initial[4 * i] = (i % verts) / (verts - 1) * (i < verts ? .19 : -.19);
  }
  const gaps: number[] = [];
  for (const on of [false, true]) {
    const solver = rods(device, positions, verts);
    const contacts = createStrandContacts(device, solver.particles, { positions, dt, verts, radius: .003 });
    try {
      device.queue.writeBuffer(solver.particles.vel, 0, initial);
      let min = Infinity, strain = 0, peak = 0;
      for (let frame = 0; frame < 60; frame++) {
        solver.step(head, on ? pass => contacts.encode(pass) : undefined);
        const { pos, vel } = await solver.read();
        min = Math.min(min, pos[4 * (points - 1)] - pos[4 * (verts - 1)]);
        for (let i = 0; i < points; i++) {
          assert.ok(Math.hypot(...vel.slice(4 * i, 4 * i + 3)) < .25);
          if (i % verts === 0) {
            assert.deepEqual(pos.slice(4 * i, 4 * i + 3), positions.slice(3 * i, 3 * i + 3));
            continue;
          }
          const s = Math.hypot(...[0, 1, 2].map(k => pos[4 * i + k] - pos[4 * i + k - 4]));
          strain = Math.max(strain, Math.abs(s / .015 - 1));
        }
        if (on) {
          const counters = await contacts.readCounters();
          peak = Math.max(peak, counters.contacts);
          assert.equal(counters.dropped + counters.overlongSegments, 0);
        }
      }
      assert.ok(strain < .01 && min > 0);
      if (on) assert.ok(peak > 0);
      gaps.push(min);
      console.log(`strand contacts ${on ? 'on' : 'off'}: min tip gap ${(min * 1000).toFixed(3)} mm, peak strain ${(strain * 100).toFixed(4)}%`);
    } finally { contacts.destroy(); solver.destroy(); }
  }
  assert.ok(gaps[1] > gaps[0] + .0015);
});

gpuTest('World snapshots guide contact settings and follows dt changes without touching the disabled path', async device => {
  const world = await World.create({ device, maxBodies: 1, dt, gravity: [0, 0, 0] });
  const positions = crossing(.002);
  const masses = new Float32Array(4).fill(6.25e-7);
  const input = { positions, masses, verts: 2, stretchShear: 38, bendTwist: 3.5e-8, damping: 2 };
  const selfContact = { radius: Float32Array.of(.003, .003), friction: .25, strength: .4 };
  const plain = world.addStrands(input);
  const set = world.addStrands({ ...input, selfContact });
  const solver = rods(device, positions, 2, masses);
  const contacts = createStrandContacts(device, solver.particles, { ...selfContact, positions, verts: 2, dt });
  try {
    selfContact.radius.fill(0);
    selfContact.strength = 0;
    positions.fill(NaN);
    assert.equal(await plain.readContactCounters(), null);
    assert.equal((await set.readContactCounters())?.contacts, 0);
    for (const frameDt of [dt, dt / 2, dt]) {
      world.dt = frameDt;
      solver.configure({ frameDt, gravity: [0, 0, 0] });
      contacts.setDt(frameDt);
      world.step();
      solver.step(head, contacts.encode);
      const expected = await solver.read();
      const state = await set.read();
      assert.deepEqual(state.positions, expected.pos);
      assert.deepEqual(state.velocities, expected.vel);
      assert.deepEqual(await set.readContactCounters(), await contacts.readCounters());
      assert.equal((await set.readContactCounters())?.contacts, 1);
      assert.ok(state.positions[6] < (await plain.read()).positions[6]);
    }
    const pending = set.readContactCounters();
    set.remove();
    await assert.rejects(pending, /removed/);
    await assert.rejects(set.readContactCounters(), /removed/);
  } finally {
    contacts.destroy();
    solver.destroy();
    world.destroy();
  }
});
