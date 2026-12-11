// The rope page's scene (examples/rope-scene.ts) through the public World API, headless on Dawn (STE-3785): one
// rope of particles and strain-limited distance constraints, a crate tied to it, a beam on two legs, a post. The
// page has not been seen in a browser; this runs its World setup (worldOptions, buildRope) with the pointer
// replaced by a script moving the same Target the page moves. M4 Max only; nothing here is a claim for the M1 or
// the GTX 1080.
//
// Bounds, stated before this file's first run from a probe of the same cases (2026-12-11, M4 Max):
// 1. Over the beam: a 40-segment rope dropped 5 cm onto the beam with a 5 kg ball tied to each end (25× the
//    rope's mass each) stays on it: read every 5 steps for 4 s, every particle's centre at most half a rope
//    radius inside the beam's surface; at 4 s the rope's middle above the beam's axis and both balls hanging
//    between the ground and the beam, within 5 cm of each other's height. Then a 120-segment rope thrown over
//    the beam (its free end carried over the beam at 4 m/s and let go): read every step, no centre inside the
//    beam's surface and no particle under the beam's axis on the far side of it from where it was carried
//    (nothing tunnels through).
// 2. Round the post: a 120-segment rope laid from the crate (100× the rope's mass) round the far side of the
//    post and back, its free end pulled back past the post at 1 m/s for 4 s: read every 5 steps, no particle's
//    centre inside the post's surface; the crate dragged at least 2 m towards the post; stretch at most 8%.
// 3. Drag: the page's starting scene (120 segments, crate 100× the rope), the free end lifted to 1 m and pulled
//    away at 1 m/s: the crate moves at least 0.5 m in 5 s, the rope's stretch at most 6%, the held particle within
//    3 cm of the hand at every read.
// The 1,000× crate in cases 2 and 3, coiling (self-contact) and GPU time a step are printed, not bounded, except
// that a coil of 120 segments with self-contact keeps every pair of particles three or more apart at least a rope
// radius apart (no centre inside another particle).
//
// Settings these cases chose (the probe, 2026-12-11): the post was 8 cm in radius with friction 0.4 at first; the
// rope wrapped half round it cut through under the pull (a particle's centre 65 mm inside it at 100×), because the
// post's friction multiplies the pull the hand needs (the capstan effect, about e^(0.45π) ≈ 4 at 180°) and 30
// particle iterations did not hold that tension. A 12 cm post at friction 0.25 holds (centre 12.8 mm outside its
// surface at 100×). More particle iterations (60) or a smaller step (1/240) also held it; `particleCcd` and
// `particleContactDistance` changed little.

import assert from 'node:assert/strict';
import { BEAM, buildRope, CRATE, POST, ROPE, type RopeScene, ropeMass, TIE, worldOptions } from '../examples/rope-scene.ts';
import { World, type Vec3 } from '../src/lib/index.ts';
import { gpuTest } from './device.ts';

const AWAIT = 10;

interface Sample {
  finite: boolean;
  /** Path length over rest length, less 1. */
  stretch: number;
  /** The deepest a particle's centre is inside the beam's or the post's surface (m; below 0: outside). */
  inBeam: number;
  inPost: number;
}

function sample(rope: RopeScene): Sample {
  const p = rope.set.positions;
  let length = 0, finite = true, inBeam = -Infinity, inPost = -Infinity;
  for (let i = 0; i < rope.set.count; i++) {
    const [x, y, z] = [p[3 * i], p[3 * i + 1], p[3 * i + 2]];
    if (!Number.isFinite(x + y + z)) finite = false;
    if (i > 0) length += Math.hypot(x - p[3 * i - 3], y - p[3 * i - 2], z - p[3 * i - 1]);
    inBeam = Math.max(inBeam, BEAM.radius - Math.hypot(x - BEAM.x, y - BEAM.height, Math.max(Math.abs(z) - BEAM.halfLength, 0)));
    if (y < POST.height - POST.radius) inPost = Math.max(inPost, POST.radius - Math.hypot(x - POST.x, z - POST.z));
  }
  return { finite: finite && Number.isFinite(length), stretch: length / (rope.segments * ROPE.segment) - 1, inBeam, inPost };
}
const worst = (a: Sample, b: Sample): Sample => ({ finite: a.finite && b.finite, stretch: Math.max(a.stretch, b.stretch), inBeam: Math.max(a.inBeam, b.inBeam), inPost: Math.max(a.inPost, b.inPost) });
const NONE: Sample = { finite: true, stretch: -Infinity, inBeam: -Infinity, inPost: -Infinity };
const particle = (rope: RopeScene, i: number): Vec3 => {
  const p = rope.set.positions;
  return [p[3 * i], p[3 * i + 1], p[3 * i + 2]];
};
const mm = (x: number) => `${(1000 * x).toFixed(1)} mm`;
const pct = (x: number) => `${(100 * x).toFixed(2)}%`;

/** Points `ROPE.segment` apart along a path of straight pieces and arcs, given as a function of arc length. */
const along = (segments: number, at: (s: number) => Vec3): Vec3[] => Array.from({ length: segments + 1 }, (_, i) => at(i * ROPE.segment));

/** Hold the free end, then step `steps` times moving the hand by `hand(step)`, reading every `every`. */
async function pull(world: World, rope: RopeScene, steps: number, every: number, hand: (step: number, start: Vec3) => Vec3, after?: (step: number) => void) {
  await world.read();
  const end = rope.set.count - 1;
  const start = particle(rope, end);
  rope.grab(end, start);
  let over = NONE, lag = 0, to = start;
  for (let step = 1; step <= steps; step++) {
    to = hand(step, start);
    rope.moveHand(to);
    world.step();
    after?.(step);
    if (step % every === 0) {
      await world.read();
      over = worst(over, sample(rope));
      const at = particle(rope, end);
      lag = Math.max(lag, Math.hypot(at[0] - to[0], at[1] - to[1], at[2] - to[2]));
    }
  }
  return { over, lag };
}

/** GPU time of one step (median of 20, timestamp queries), or null without them. */
async function gpuStepMs(device: GPUDevice, world: World, before?: () => void): Promise<number | null> {
  if (!device.features.has('timestamp-query')) return null;
  const samples: number[] = [];
  for (let k = 0; k < 20; k++) {
    let got: { total: number } | null = null;
    world.solver.profileNextStep((profile) => (got = profile));
    before?.();
    world.step();
    await device.queue.onSubmittedWorkDone();
    for (let wait = 0; !got && wait < 1000; wait++) await new Promise((r) => setTimeout(r, 1));
    if (got) samples.push((got as { total: number }).total);
  }
  return samples.length ? [...samples].sort((a, b) => a - b)[samples.length >> 1] : null;
}

gpuTest('rope: dropped over the beam with a weight at each end it stays on, and thrown over it it does not tunnel through', async (device) => {
  // A: 40 segments over the beam, a ball of 25× the rope's mass at each end
  {
    const segments = 40;
    const R = BEAM.radius + ROPE.radius + 0.05; // dropped from 5 cm above
    const arc = Math.PI * R;
    const side = (segments * ROPE.segment - arc) / 2;
    const z = 0.3;
    const path = along(segments, (s) => {
      if (s < side) return [BEAM.x - R, BEAM.height - (side - s), z];
      if (s < side + arc) { const a = (s - side) / R; return [BEAM.x - R * Math.cos(a), BEAM.height + R * Math.sin(a), z]; }
      return [BEAM.x + R, BEAM.height - (s - side - arc), z];
    });
    const world = await World.create({ device, ...worldOptions(segments) });
    try {
      const rope = buildRope(world, { segments, path, tied: false, crateAt: [CRATE.x, CRATE.size / 2, -2] });
      const radius = 0.08;
      const mass = 25 * ropeMass(segments);
      const density = mass / ((4 / 3) * Math.PI * radius ** 3);
      const hang = radius + ROPE.radius;
      const balls = [path[0], path[segments]].map((p) => world.addSphere({ radius, density, position: [p[0], p[1] - hang, p[2]] })!);
      world.attach(rope.set, 0, balls[0], { local: [0, hang, 0] });
      world.attach(rope.set, segments, balls[1], { local: [0, hang, 0] });
      let over = NONE;
      for (let step = 1; step <= 480; step++) {
        world.step();
        if (step % 5 === 0) { await world.read(); over = worst(over, sample(rope)); }
        else if (step % AWAIT === 0) await device.queue.onSubmittedWorkDone();
      }
      const middle = particle(rope, segments / 2);
      const heights = balls.map((b) => b.position[1]);
      console.log(`rope over the beam (${segments} segments, two ${mass.toFixed(1)} kg balls): deepest centre ${mm(over.inBeam)} inside the beam's surface (bound ${mm(ROPE.radius / 2)}); middle at ${middle[1].toFixed(3)} m (axis ${BEAM.height}); balls at ${heights.map((h) => h.toFixed(3)).join(' and ')} m; stretch at most ${pct(over.stretch)}`);
      assert.equal(world.error, null);
      assert.ok(over.finite, 'finite');
      assert.ok(over.inBeam <= ROPE.radius / 2, `inside the beam: ${over.inBeam}`);
      assert.ok(middle[1] > BEAM.height, `the rope's middle is above the beam's axis: ${middle[1]}`);
      for (const h of heights) assert.ok(h > radius && h < BEAM.height, `a ball hangs between the ground and the beam: ${h}`);
      assert.ok(Math.abs(heights[0] - heights[1]) <= 0.05, `balls level: ${heights}`);
    } finally {
      world.destroy();
    }
  }
  // B: the page's rope, its free end carried over the beam at 4 m/s and let go on the far side
  {
    const segments = 120;
    const world = await World.create({ device, ...worldOptions(segments) });
    try {
      const rope = buildRope(world, { segments });
      for (let step = 0; step < 60; step++) world.step();
      await world.read();
      const end = rope.set.count - 1;
      const start = particle(rope, end);
      // An arc in the plane z = start z: up from the free end, over the beam 0.5 m above its axis, down past it
      const from: Vec3 = [BEAM.x - 1.2, 1.0, start[2]];
      const to: Vec3 = [BEAM.x + 1.2, 1.0, start[2]];
      const apex = BEAM.height + 0.5;
      const speed = 4;
      const lift = Math.hypot(from[0] - start[0], from[1] - start[1]);
      const across = to[0] - from[0];
      const steps = Math.ceil((lift + 1.5 * across) / (speed * world.dt));
      rope.grab(end, start);
      let over = NONE, under = 0;
      let released = false;
      for (let step = 1; step <= steps + 240; step++) {
        const d = step * speed * world.dt;
        if (step <= steps) {
          let hand: Vec3;
          if (d < lift) { const u = d / lift; hand = [start[0] + u * (from[0] - start[0]), start[1] + u * (from[1] - start[1]), start[2]]; }
          else { const u = Math.min((d - lift) / (1.5 * across), 1); hand = [from[0] + u * across, from[1] + (apex - from[1]) * Math.sin(Math.PI * u), start[2]]; }
          rope.moveHand(hand);
        } else if (!released) { rope.release(); released = true; }
        world.step();
        await world.read();
        over = worst(over, sample(rope));
        // Under the beam's axis within its reach along x and across its length: a particle there came through it
        const p = rope.set.positions;
        for (let i = 0; i < rope.set.count; i++) {
          const [x, y, z] = [p[3 * i], p[3 * i + 1], p[3 * i + 2]];
          if (Math.abs(z) < BEAM.halfLength && Math.abs(x - BEAM.x) < BEAM.radius && y < BEAM.height && y > BEAM.height - BEAM.radius - ROPE.radius) under++;
        }
      }
      const over2 = particle(rope, end);
      console.log(`rope thrown over the beam (${segments} segments, hand at ${speed} m/s, read every step): deepest centre ${mm(over.inBeam)} inside the beam's surface; particles found just under the beam: ${under}; free end let go at x ${over2[0].toFixed(2)} (beam ${BEAM.x}), stretch at most ${pct(over.stretch)}`);
      assert.equal(world.error, null);
      assert.ok(over.finite, 'finite');
      assert.ok(over.inBeam <= 0, `a centre inside the beam: ${over.inBeam}`);
      assert.equal(under, 0, 'a particle came up through the beam');
    } finally {
      world.destroy();
    }
  }
});

/** The rope laid from the crate past the post's +z side, half round its far side and back along its -z side. */
function roundPost(segments: number): { path: Vec3[]; crateAt: Vec3 } {
  const R = POST.radius + ROPE.radius + 0.005;
  const z = POST.z + R;
  const start: Vec3 = [CRATE.x + TIE[0], ROPE.radius, z];
  const lead = POST.x - start[0];
  const arc = Math.PI * R;
  const path = along(segments, (s) => {
    if (s < lead) return [start[0] + s, ROPE.radius, z];
    if (s < lead + arc) { const a = (s - lead) / R; return [POST.x + R * Math.sin(a), ROPE.radius, POST.z + R * Math.cos(a)]; }
    return [POST.x - (s - lead - arc), ROPE.radius, POST.z - R];
  });
  return { path, crateAt: [CRATE.x, CRATE.size / 2, z] };
}

gpuTest('rope: wrapped round the post and pulled taut, it does not cut through and drags the crate', async (device) => {
  const segments = 120;
  for (const ratio of [100, 1000]) {
    const world = await World.create({ device, ...worldOptions(segments) });
    try {
      const rope = buildRope(world, { segments, ratio, ...roundPost(segments) });
      for (let step = 0; step < 30; step++) world.step();
      await world.read();
      const crate0 = rope.crate.position[0];
      const speed = 1;
      const { over } = await pull(world, rope, 480, 5, (step, start) => [start[0] - speed * step * world.dt, Math.min(0.5, start[1] + 0.5 * step * world.dt), start[2]]);
      const moved = rope.crate.position[0] - crate0;
      console.log(`rope round the post, crate ${ratio}× (${(ratio * ropeMass(segments)).toFixed(0)} kg), pulled back at ${speed} m/s for 4 s: deepest centre ${mm(over.inPost)} inside the post's surface (rope radius ${mm(ROPE.radius)}); crate dragged ${moved.toFixed(2)} m; stretch at most ${pct(over.stretch)}${ratio === 100 ? '' : ' (printed only)'}`);
      assert.equal(world.error, null);
      assert.ok(over.finite, 'finite');
      if (ratio === 100) {
        assert.ok(over.inPost <= 0, `a centre inside the post: ${over.inPost}`);
        assert.ok(moved >= 2, `crate dragged: ${moved}`);
        assert.ok(over.stretch <= 0.08, `stretch: ${over.stretch}`);
      }
    } finally {
      world.destroy();
    }
  }
});

gpuTest('rope: the free end drags a crate 100 times the rope\'s mass (1,000 printed), with the GPU time of a step', async (device) => {
  for (const ratio of [100, 1000]) {
    const segments = 120;
    const world = await World.create({ device, ...worldOptions(segments) });
    try {
      const rope = buildRope(world, { segments, ratio });
      for (let step = 0; step < 60; step++) world.step();
      const crate0 = (await world.read(), rope.crate.position[0]);
      const speed = 1;
      const { over, lag } = await pull(world, rope, 600, 10, (step, start) => step <= 60
        ? [start[0], start[1] + ((1 - start[1]) * step) / 60, start[2]]
        : [start[0] + speed * (step - 60) * world.dt, 1, start[2]]);
      const moved = rope.crate.position[0] - crate0;
      console.log(`rope drags the crate, ${ratio}× (${(ratio * ropeMass(segments)).toFixed(0)} kg on a ${ropeMass(segments).toFixed(2)} kg rope): crate moved ${moved.toFixed(2)} m in 5 s; stretch at most ${pct(over.stretch)}; held particle at most ${mm(lag)} from the hand${ratio === 100 ? '' : ' (printed only)'}`);
      assert.equal(world.error, null);
      assert.ok(over.finite, 'finite');
      if (ratio === 100) {
        assert.ok(moved >= 0.5, `crate moved: ${moved}`);
        assert.ok(over.stretch <= 0.06, `stretch: ${over.stretch}`);
        assert.ok(lag <= 0.03, `lag: ${lag}`);
      }
    } finally {
      world.destroy();
    }
  }
  // GPU time a step (timestamp queries; other agents share the GPU: indicative), each segment count, self-contact
  // off and on, while the hand drags the crate
  const lines: string[] = [];
  for (const segments of [60, 120, 240]) {
    for (const selfContact of [false, true]) {
      const world = await World.create({ device, ...worldOptions(segments) });
      try {
        const rope = buildRope(world, { segments, selfContact });
        for (let step = 0; step < 60; step++) world.step();
        await world.read();
        const end = rope.set.count - 1;
        const start = particle(rope, end);
        rope.grab(end, start);
        let x = start[0];
        const move = () => { x += world.dt; rope.moveHand([x, 1, start[2]]); };
        for (let step = 0; step < 60; step++) { move(); world.step(); }
        const ms = await gpuStepMs(device, world, move);
        lines.push(`${segments}${selfContact ? ' self' : ''} ${ms === null ? 'n/a' : `${ms.toFixed(3)} ms`}`);
      } finally {
        world.destroy();
      }
    }
  }
  console.log(`rope GPU time a step (median of 20, M4 Max, shared GPU): ${lines.join('; ')}`);
});

gpuTest('rope: dropped in a heap with self-contact it piles instead of passing through itself (120 segments bounded, 240 printed)', async (device) => {
  for (const [segments, selfContact] of [[120, false], [120, true], [240, true]] as const) {
    const world = await World.create({ device, ...worldOptions(segments) });
    try {
      // Hanging almost straight down above one spot, then let fall: a heap where the rope lands on itself
      const centre: Vec3 = [BEAM.x, 0, 1.5];
      const path = along(segments, (s) => [centre[0] + 0.02 * Math.sin(s * 14), 0.2 + 0.98 * s, centre[2] + 0.02 * Math.cos(s * 14)]);
      const rope = buildRope(world, { segments, selfContact, path, tied: false, crateAt: [CRATE.x, CRATE.size / 2, -2] });
      let closest = Infinity;
      for (let step = 1; step <= 480; step++) {
        world.step();
        if (step % 10 === 0) {
          await world.read();
          const p = rope.set.positions;
          for (let i = 0; i < rope.set.count; i++) {
            for (let j = i + 3; j < rope.set.count; j++) {
              closest = Math.min(closest, Math.hypot(p[3 * i] - p[3 * j], p[3 * i + 1] - p[3 * j + 1], p[3 * i + 2] - p[3 * j + 2]));
            }
          }
        }
      }
      const p = rope.set.positions;
      let top = 0, layered = 0, finite = true;
      for (let i = 0; i < rope.set.count; i++) {
        if (!Number.isFinite(p[3 * i] + p[3 * i + 1] + p[3 * i + 2])) finite = false;
        top = Math.max(top, p[3 * i + 1]);
        if (p[3 * i + 1] > 3 * ROPE.radius) layered++;
      }
      console.log(`rope heap, ${segments} segments, self-contact ${selfContact ? 'on' : 'off'}: closest pair three or more apart ${mm(closest)} (touching ${mm(2 * ROPE.radius)}), heap ${top.toFixed(3)} m high, ${layered} of ${rope.set.count} particles on a layer above the ground`);
      assert.equal(world.error, null);
      assert.ok(finite, 'finite');
      if (selfContact && segments === 120) assert.ok(closest >= ROPE.radius, `a centre inside another particle: ${closest}`);
    } finally {
      world.destroy();
    }
  }
});
