// Particle collision on the GPU (docs/DEFORMABLES_DESIGN.md §5, D1-5): a particle collides as a
// sphere of its radius with rigid boxes, spheres and hulls, through the built-in broadphase and
// narrowphase, and takes its contact rows (normal and friction) in primalParticles. The CPU
// reference has no sphere collision (§7), so these are analytic cases.
//
// - Rest: a particle dropped on a fixed box, sphere and hull rests at its radius less the contact
//   margin from the surface.
// - Friction: sliding on a flat box decelerates at μg; on a slope, μ = 0.5 holds below the friction
//   angle and slides above it at g(sin θ − μ cos θ).
// - A chain on distance elements draped over a box stays outside it and finite; a dynamic box rests
//   on pinned particles and on free ones on the ground, and a particle hitting a floating box
//   shares its momentum (contact forces act on both sides).
// - No particle pair or contact is ever made, and blocks joined by an element or joint do not collide.
// - Every contacts variant: hulls (9 storage buffers) or not (8), native sensors, the box witness.
// - Readers: readContactList reports a particle contact with the particle's slot; the raycast skips
//   particles; contact events never report them.

import assert from 'node:assert/strict';
import { B_ANGVEL, B_POS, B_VEL, BODY_FLOATS } from '../src/avbd3d/gpu/layout.ts';
import { Raycaster } from '../src/avbd3d/gpu/raycast.ts';
import { GpuSolver3D } from '../src/avbd3d/gpu/solver.ts';
import { convexHull } from '../src/avbd3d/hull.ts';
import { Particle, Rigid } from '../src/avbd3d/ref/body.ts';
import { DistanceConstraint, Joint } from '../src/avbd3d/ref/forces.ts';
import { Solver } from '../src/avbd3d/ref/solver.ts';
import { hull, sphere } from '../src/avbd3d/shapes.ts';
import { avbdGpu3D } from '../src/harness/backend.ts';
import { ContactWatch } from '../src/lib/contacts.ts';
import { specFromSolver3D } from '../src/scene/reference3d.ts';
import { gpuTest } from './device.ts';

const G = 10;
const MARGIN = 0.01;

/** Particle k's position and velocity, from a readParticles record. */
const at = (ps: Float32Array, k: number) => [ps[k * BODY_FLOATS + B_POS], ps[k * BODY_FLOATS + B_POS + 1], ps[k * BODY_FLOATS + B_POS + 2]];
const vel = (ps: Float32Array, k: number) => [ps[k * BODY_FLOATS + B_VEL], ps[k * BODY_FLOATS + B_VEL + 1], ps[k * BODY_FLOATS + B_VEL + 2]];
const finite = (a: ArrayLike<number>) => Array.from(a).every(Number.isFinite);

/** A box-shaped hull of half extents h, centred. */
const boxHull = (h: number[]) => {
  const pts: number[] = [];
  for (const x of [-1, 1]) for (const y of [-1, 1]) for (const z of [-1, 1]) pts.push(x * h[0], y * h[1], z * h[2]);
  const shape = convexHull(new Float32Array(pts));
  assert.ok(shape);
  return shape;
};

gpuTest('particle collision: a particle dropped on a fixed box, sphere and hull rests at its radius less the margin', async (device) => {
  const r = 0.1;
  for (const kind of ['box', 'sphere', 'hull'] as const) {
    const ref = new Solver();
    // The top of each collider is at z = 0
    if (kind === 'box') new Rigid(ref, [4, 4, 1], 0, 0.5, [0, 0, -0.5]);
    else if (kind === 'sphere') sphere(ref, 1, 0, 0.5, [0, 0, -1]);
    else hull(ref, boxHull([2, 2, 0.5]), 0, 0.5, [0, 0, -0.5]);
    new Particle(ref, 1, r, [0, 0, 1]);
    const gpu = new GpuSolver3D(device, ref, { hulls: kind === 'hull' });
    try {
      if (kind === 'hull') assert.ok(gpu.hulls, 'the device binds nine storage buffers');
      // The stabilization (alpha 0.99) removes the last of the drop's overshoot slowly: 15 s
      for (let s = 0; s < 900; s++) gpu.step();
      const ps = await gpu.readParticles();
      const z = at(ps, 0)[2];
      const contacts = (await gpu.readContactList()).filter((c) => c.a >= gpu.particleBase);
      console.log(`${kind}: rests at ${z.toFixed(6)}, radius less margin ${r - MARGIN}, error ${(z - (r - MARGIN)).toExponential(2)}; |v| ${Math.hypot(...vel(ps, 0)).toExponential(2)}`);
      assert.equal(contacts.length, 1, 'one contact, the particle with the collider');
      assert.equal(contacts[0].b, 0);
      assert.ok(Math.abs(z - (r - MARGIN)) < 2e-5, `${kind}: ${z}`);
    } finally {
      gpu.destroy();
    }
  }
});

gpuTest('particle collision: a particle takes the same contact as a rigid sphere of its mass and radius', async (device) => {
  // Dropped with a sideways velocity on a fixed box: the particle and the sphere trace the same path
  const build = (particle: boolean) => {
    const ref = new Solver();
    new Rigid(ref, [4, 4, 1], 0, 0.4, [0, 0, -0.5]);
    if (particle) new Particle(ref, 1, 0.1, [0, 0, 0.3], [1, 0, 0], 0.4);
    else sphere(ref, 0.1, 1 / ((4 / 3) * Math.PI * 0.001), 0.4, [0, 0, 0.3], [1, 0, 0]);
    return ref;
  };
  const p = new GpuSolver3D(device, build(true));
  const s = new GpuSolver3D(device, build(false));
  try {
    let worst = 0;
    for (let k = 0; k < 120; k++) {
      p.step();
      s.step();
      const [ps, bs] = await Promise.all([p.readParticles(), s.readBodies()]);
      // The sphere rolls (friction turns it) and the particle slides, so they part along x; the
      // normal row is the same contact
      worst = Math.max(worst, Math.abs(at(ps, 0)[2] - bs[BODY_FLOATS + B_POS + 2]));
    }
    console.log(`particle vs rigid sphere: largest height difference over 2 s ${worst.toExponential(2)}`);
    assert.ok(worst < 1e-5, `height difference ${worst}`);
  } finally {
    p.destroy();
    s.destroy();
  }
});

gpuTest('particle collision: sliding on a flat box decelerates at μg', async (device) => {
  for (const mu of [0.1, 0.3, 0.6]) {
    const ref = new Solver();
    new Rigid(ref, [40, 4, 1], 0, mu, [0, 0, -0.5]);
    new Particle(ref, 1, 0.1, [-15, 0, 0.1 - MARGIN], [4, 0, 0], mu);
    const gpu = new GpuSolver3D(device, ref);
    try {
      // Least-squares slope of v(t) while it slides (0.3 < v < 3.9 m/s)
      const pts: number[][] = [];
      for (let s = 1; s <= 90; s++) {
        gpu.step();
        const v = vel(await gpu.readParticles(), 0)[0];
        if (v > 0.3 && v < 3.9) pts.push([s / 60, v]);
      }
      const n = pts.length;
      const sx = pts.reduce((a, q) => a + q[0], 0);
      const sy = pts.reduce((a, q) => a + q[1], 0);
      const sxx = pts.reduce((a, q) => a + q[0] * q[0], 0);
      const sxy = pts.reduce((a, q) => a + q[0] * q[1], 0);
      const decel = -(n * sxy - sx * sy) / (n * sxx - sx * sx);
      const rel = decel / (mu * G) - 1;
      console.log(`μ ${mu}: deceleration ${decel.toFixed(5)} m/s² over ${n} steps, μg ${mu * G}, relative error ${rel.toExponential(2)}`);
      assert.ok(Math.abs(rel) < 5e-3, `μ ${mu}: ${decel}`);
    } finally {
      gpu.destroy();
    }
  }
});

gpuTest('particle collision: μ = 0.5 holds a particle on a slope below the friction angle and lets it slide above', async (device) => {
  const mu = 0.5; // friction angle atan(0.5) = 26.6°
  const r = 0.1;
  for (const deg of [20, 25, 30, 35]) {
    const th = (deg * Math.PI) / 180;
    const ref = new Solver();
    // A long fixed box turned about y: its top faces n = (−sin θ, 0, cos θ), downhill is t
    const q = [0, Math.sin(-th / 2), 0, Math.cos(-th / 2)];
    const box = new Rigid(ref, [40, 4, 1], 0, mu, [0, 0, 0]);
    for (const rot of [box.positionAng, box.initialAng, box.inertialAng]) rot.set(q);
    const n = [-Math.sin(th), 0, Math.cos(th)];
    const t = [-Math.cos(th), 0, -Math.sin(th)];
    new Particle(ref, 1, r, n.map((c) => c * (0.5 + r - MARGIN)), [0, 0, 0], mu);
    const gpu = new GpuSolver3D(device, ref);
    try {
      const along: number[] = [];
      for (let s = 1; s <= 150; s++) {
        gpu.step();
        const p = at(await gpu.readParticles(), 0);
        along.push(p[0] * t[0] + p[2] * t[2]);
      }
      if (deg < 26.6) {
        // After the first second (the friction rows' penalties ramp up from the start), it stays put
        const creep = Math.abs(along[149] - along[59]);
        console.log(`${deg}°: moved ${along[59].toExponential(2)} m in the first second, ${creep.toExponential(2)} m in the next 1.5 s`);
        assert.ok(Math.abs(along[59]) < 0.02 && creep < 1e-3, `${deg}°: ${along[59]}, ${creep}`);
      } else {
        // Second differences over the last 1.5 s against g(sin θ − μ cos θ)
        let sum = 0;
        for (let i = 60; i < 148; i++) sum += (along[i + 2] - 2 * along[i + 1] + along[i]) * 3600;
        const a = sum / 88;
        const expected = G * (Math.sin(th) - mu * Math.cos(th));
        console.log(`${deg}°: slides at ${a.toFixed(5)} m/s², g(sin θ − μ cos θ) ${expected.toFixed(5)}, relative error ${(a / expected - 1).toExponential(2)}`);
        assert.ok(Math.abs(a / expected - 1) < 1e-2, `${deg}°: ${a}`);
      }
    } finally {
      gpu.destroy();
    }
  }
});

/** How deep particle sphere (centre p, radius r) is inside an axis-aligned box (centre c, half h): 0 when outside. */
function depthInBox(p: number[], r: number, c: number[], h: number[]): number {
  const d = p.map((x, k) => Math.abs(x - c[k]) - h[k]);
  const outside = Math.hypot(...d.map((x) => Math.max(x, 0)));
  const signed = outside > 0 ? outside : Math.max(...d);
  return Math.max(0, r - signed);
}

gpuTest('particle collision: a chain on distance elements draped over a fixed box stays outside it and finite', async (device) => {
  const r = 0.05;
  const n = 31;
  const ref = new Solver();
  const c = [0, 0, 0.5];
  const h = [0.5, 0.5, 0.5];
  new Rigid(ref, [1, 1, 1], 0, 0.5, c);
  // Laid straight across the top 0.3 above it, 0.1 apart on hard elements: it falls, wraps the top and hangs both sides
  let prev: Particle | null = null;
  for (let i = 0; i < n; i++) {
    const p = new Particle(ref, 0.05, r, [-1.5 + i * 0.1, 0.05, 1.3]);
    if (prev) new DistanceConstraint(ref, prev, p, [0, 0, 0], [0, 0, 0], null, 0.1);
    prev = p;
  }
  const gpu = new GpuSolver3D(device, ref);
  try {
    let worst = 0;
    let worstLate = 0;
    const steps = 1800;
    for (let s = 1; s <= steps; s++) {
      gpu.step();
      if (s % 10 !== 0) continue;
      const ps = await gpu.readParticles();
      assert.ok(finite(ps.subarray(0, n * BODY_FLOATS)), `finite at step ${s}`);
      for (let k = 0; k < n; k++) {
        const d = depthInBox(at(ps, k), r, c, h);
        worst = Math.max(worst, d);
        if (s > steps / 2) worstLate = Math.max(worstLate, d);
      }
    }
    const ps = await gpu.readParticles();
    const z = [0, (n - 1) / 2, n - 1].map((k) => at(ps, k)[2]);
    // No continuous detection (§5): a contact found at the start of a step stops a particle within
    // it, so the landing (2.24 m/s after falling 0.25 m) can go one step's travel deeper than the margin
    const landing = Math.sqrt(2 * G * 0.25) / 60;
    console.log(`draped chain: deepest particle ${worst.toExponential(2)} m into the box (margin ${MARGIN}, one landing step ${landing.toExponential(2)}), ${worstLate.toExponential(2)} over the last 15 s; ends at z ${z[0].toFixed(3)}, ${z[2].toFixed(3)}, middle ${z[1].toFixed(4)}`);
    assert.ok(z[1] > 1 && z[0] < 0.9 && z[2] < 0.9, 'it lies over the top and hangs down both sides');
    assert.ok(worst < MARGIN + landing, `deepest ${worst}`);
    assert.ok(worstLate < MARGIN + 2e-3, `deepest at rest ${worstLate}`);
  } finally {
    gpu.destroy();
  }
});

gpuTest('particle collision: a dynamic box rests on pinned particles and on free ones on the ground', async (device) => {
  const r = 0.1;
  const corners = [[-0.3, -0.3], [0.3, -0.3], [-0.3, 0.3], [0.3, 0.3]];
  for (const pinned of [true, false]) {
    const ref = new Solver();
    if (!pinned) new Rigid(ref, [4, 4, 1], 0, 0.5, [0, 0, -0.5 - r]);
    // Particle centres at z = 0 (resting on the ground at z = -r when free), the box 2 kg on top
    for (const [x, y] of corners) new Particle(ref, pinned ? 0 : 0.1, r, [x, y, pinned ? 0 : MARGIN]);
    new Rigid(ref, [1, 1, 0.2], 10, 0.5, [0, 0, r + 0.1]);
    const gpu = new GpuSolver3D(device, ref);
    try {
      for (let s = 0; s < 600; s++) gpu.step();
      const [bodies, ps] = await Promise.all([gpu.readBodies(), gpu.readParticles()]);
      const boxZ = bodies[(gpu.bodyCount - 1) * BODY_FLOATS + B_POS + 2];
      const pz = corners.map((_, k) => at(ps, k)[2]);
      // Each contact holds its pair MARGIN deep. Pinned: the box's bottom at r − margin. Free: the
      // particles at −margin (on the ground's top, −r), the box's bottom at r − 2 margin
      const expected = pinned ? r - MARGIN + 0.1 : -MARGIN + r - MARGIN + 0.1;
      console.log(`box on ${pinned ? 'pinned' : 'free'} particles: box at z ${boxZ.toFixed(5)}, expected ${expected.toFixed(5)}; particles at ${pz.map((z) => z.toFixed(5)).join(', ')}`);
      assert.ok(Math.abs(boxZ - expected) < 2e-3, `box z ${boxZ}`);
      if (!pinned) for (const z of pz) assert.ok(Math.abs(z + MARGIN) < 2e-3, `particle z ${z}: pressed into the ground by the box, held up by it`);
    } finally {
      gpu.destroy();
    }
  }
});

gpuTest('particle collision: a particle hitting a floating box gives it momentum (contact acts on both)', async (device) => {
  // Without gravity, frictionless, head on; a rigid sphere of the same mass and radius beside it
  const m = 0.5;
  const run = async (particle: boolean) => {
    const ref = new Solver();
    ref.gravity = 0;
    const box = new Rigid(ref, [1, 1, 1], 1, 0, [0, 0, 0]);
    if (particle) new Particle(ref, m, 0.1, [-1, 0, 0], [2, 0, 0], 0);
    else sphere(ref, 0.1, m / ((4 / 3) * Math.PI * 0.001), 0, [-1, 0, 0], [2, 0, 0]);
    const gpu = new GpuSolver3D(device, ref, { spatialSort: false });
    gpu.params.gravity = 0;
    try {
      for (let s = 0; s < 60; s++) gpu.step();
      const bodies = await gpu.readBodies();
      const vb = bodies[B_VEL];
      const vp = particle ? vel(await gpu.readParticles(), 0)[0] : bodies[BODY_FLOATS + B_VEL];
      const spin = Math.hypot(bodies[B_ANGVEL], bodies[B_ANGVEL + 1], bodies[B_ANGVEL + 2]);
      return { vb, vp, spin, momentum: box.mass * vb + m * vp };
    } finally {
      gpu.destroy();
    }
  };
  const p = await run(true);
  const s = await run(false);
  console.log(`after the hit: box ${p.vb.toFixed(5)} m/s, particle ${p.vp.toFixed(5)} m/s, momentum ${p.momentum.toFixed(5)} (before ${m * 2}, with a rigid sphere ${s.momentum.toFixed(5)}); box spin ${p.spin.toExponential(2)}`);
  assert.ok(p.vb > 0.5 && p.spin < 1e-6, 'the box is pushed, straight');
  // Block Gauss-Seidel at 10 iterations does not make the two sides' forces exactly equal: the
  // particle loses what a rigid sphere does
  assert.ok(Math.abs(p.momentum - m * 2) < 5e-3 * m * 2, `momentum ${p.momentum}`);
  assert.ok(Math.abs(p.momentum - s.momentum) < 1e-4, `momentum ${p.momentum} against the sphere's ${s.momentum}`);
});

gpuTest('particle collision: no particle pair is ever made, and blocks joined by an element or joint do not collide', async (device) => {
  const ref = new Solver();
  ref.gravity = 0;
  const box = new Rigid(ref, [1, 1, 1], 0, 0.5, [0, 0, 0]);
  // Two particles overlapping each other, moving through each other, away from the box
  new Particle(ref, 1, 0.2, [3, 0, 0], [1, 0, 0]);
  new Particle(ref, 1, 0.2, [3.2, 0, 0], [-1, 0, 0]);
  // Inside the box: one on a distance element to it, one on a ball joint (anchor 0 on the particle), one free
  const tied = new Particle(ref, 1, 0.1, [0.2, 0, 0]);
  new DistanceConstraint(ref, box, tied, [0.2, 0, 0], [0, 0, 0], null);
  const jointed = new Particle(ref, 1, 0.1, [0, 0.2, 0]);
  new Joint(ref, box, jointed, [0, 0.2, 0], [0, 0, 0], Infinity, 0);
  new Particle(ref, 1, 0.1, [0, 0, 0.3]);
  // And a particle on an element to the first one: particles never collide anyway
  new DistanceConstraint(ref, ref.bodies[1] as Particle, new Particle(ref, 1, 0.2, [3.1, 0.1, 0]), [0, 0, 0], [0, 0, 0], null);
  const gpu = new GpuSolver3D(device, ref);
  gpu.params.gravity = 0;
  try {
    const free = gpu.particleBase + 4;
    for (let s = 0; s < 30; s++) {
      gpu.step();
      const [pairs, contacts] = await Promise.all([gpu.readPairs(), gpu.readContactList()]);
      for (let k = 0; k < pairs.length; k += 2) assert.ok(pairs[k + 1] < gpu.bodyCount, `step ${s}: particle pair ${pairs[k]}, ${pairs[k + 1]}`);
      // Only the free particle in the box collides with it (while it is still inside)
      assert.ok(contacts.every((c) => c.a === free && c.b === 0), `step ${s}: ${contacts.map((c) => `${c.a}-${c.b}`)}`);
      if (s === 0) assert.equal(contacts.length, 1, 'the free particle in the box has its contact');
    }
    // The two crossing particles passed through each other
    const ps = await gpu.readParticles();
    assert.ok(at(ps, 0)[0] > at(ps, 1)[0], `crossed: ${at(ps, 0)[0]}, ${at(ps, 1)[0]}`);
  } finally {
    gpu.destroy();
  }
});

/** A ground, a dynamic box on it, a particle on each, a fixed sensor box with a particle falling through it, and a fixed hull with a particle on it (with hulls). */
function variantScene(hulls: boolean): Solver {
  const ref = new Solver();
  new Rigid(ref, [20, 20, 1], 0, 0.5, [0, 0, -0.5]);
  new Rigid(ref, [1, 1, 1], 1, 0.5, [0, 0, 0.5 - MARGIN]);
  new Rigid(ref, [1, 1, 1], 0, 0.5, [3, 0, 2]); // the sensor, when sensors are on
  if (hulls) hull(ref, boxHull([0.5, 0.5, 0.5]), 0, 0.5, [-3, 0, 0.5]);
  new Particle(ref, 1, 0.1, [2, 0, 0.1 - MARGIN]);
  new Particle(ref, 1, 0.1, [0, 0, 1.1 - MARGIN]);
  new Particle(ref, 1, 0.1, [3, 0, 3]);
  if (hulls) new Particle(ref, 1, 0.1, [-3, 0, 1.1 - MARGIN]);
  return ref;
}

gpuTest('particle collision: every contacts variant (hulls at 9 storage buffers or not at 8, native sensors, the box witness) collides particles', async (device) => {
  for (const hulls of [false, true]) for (const sensors of [false, true]) for (const witness of [false, true]) {
    const name = `hulls ${hulls}, native sensors ${sensors}, witness ${witness}`;
    const gpu = new GpuSolver3D(device, variantScene(hulls), { hulls, spatialSort: false });
    try {
      assert.equal(gpu.hulls, hulls, name);
      if (sensors) gpu.setNativeSensorFlags([2], [true]);
      gpu.params.deepestBoxWitness = witness;
      const seen = new Set<string>();
      for (let s = 0; s < 120; s++) {
        gpu.step();
        if (s % 20 === 19) for (const c of await gpu.readContactList()) if (c.a >= gpu.particleBase) seen.add(`${c.a - gpu.particleBase}-${c.b}`);
      }
      const ps = await gpu.readParticles();
      const bodies = await gpu.readBodies();
      // Resting particles: on the ground, on the dynamic box (itself on the ground), on the hull
      assert.ok(Math.abs(at(ps, 0)[2] - (0.1 - MARGIN)) < 2e-3, `${name}: on the ground ${at(ps, 0)[2]}`);
      assert.ok(Math.abs(at(ps, 1)[2] - (1.1 - 2 * MARGIN)) < 5e-3, `${name}: on the box ${at(ps, 1)[2]}`);
      assert.ok(Math.abs(bodies[BODY_FLOATS + B_POS + 2] - (0.5 - MARGIN)) < 2e-3, `${name}: the box on the ground ${bodies[BODY_FLOATS + B_POS + 2]}`);
      if (hulls) assert.ok(Math.abs(at(ps, 3)[2] - (1.1 - MARGIN)) < 2e-3, `${name}: on the hull ${at(ps, 3)[2]}`);
      // The falling one passes through the sensor box (it still reports the contact) or lands on it
      const z2 = at(ps, 2)[2];
      if (sensors) assert.ok(z2 < 1.5 - 0.1, `${name}: through the sensor, at ${z2}`);
      // (Landed at 2.8 m/s a second ago: the stabilization is still taking out the overshoot)
      else assert.ok(Math.abs(z2 - (2.6 - MARGIN)) < 1e-2, `${name}: on the box, at ${z2}`);
      const expected = ['0-0', '1-1', '2-2', ...(hulls ? ['3-3'] : [])];
      for (const pair of expected) assert.ok(seen.has(pair), `${name}: contact ${pair} (seen ${[...seen]})`);
      console.log(`${name}: particle contacts ${[...seen].sort().join(' ')}; heights ${[0, 1, 2, 3].slice(0, hulls ? 4 : 3).map((k) => at(ps, k)[2].toFixed(4)).join(', ')}`);
    } finally {
      gpu.destroy();
    }
  }
});

gpuTest('particle collision readers: readContactList gives the particle slot, the raycast skips particles, contact events never report them', async (device) => {
  const ref = new Solver();
  new Rigid(ref, [4, 4, 1], 0, 0.5, [0, 0, -0.5]);
  new Rigid(ref, [0.5, 0.5, 0.5], 1, 0.5, [1, 0, 0.25 - MARGIN]);
  new Particle(ref, 1, 0.1, [0, 0, 0.3]);
  const gpu = new GpuSolver3D(device, ref, { spatialSort: false });
  // Every block slot watched, the rigid bodies reporting (the World's shape: lifetime IDs from 1)
  const watch = new ContactWatch(device, gpu.bodyBuffer, gpu.bodyCapacity, gpu.manifoldCapacity, 64);
  watch.setWatched([0, 1], [1, 2], [true, true]);
  try {
    const events: { a: number; b: number }[] = [];
    for (let s = 0; s < 60; s++) {
      gpu.step();
      watch.run(gpu.contactStorage, gpu.manifoldCapacity, s, 1 / 60);
      if (s % 10 === 9) events.push(...(await watch.read()).events);
    }
    const contacts = await gpu.readContactList();
    const particle = contacts.filter((c) => c.a >= gpu.particleBase);
    assert.equal(particle.length, 1);
    assert.equal(particle[0].a, gpu.particleBase, 'a is the particle\'s slot: particle a − particleBase');
    assert.equal(particle[0].b, 0);
    assert.ok(Math.abs(particle[0].normal[2] - 1) < 1e-6, 'normal from the ground to the particle');
    assert.ok(particle[0].lam[0] < 0, 'pushing');
    // The box's begin event comes; the particle's slot is not watched, so its pair never reports
    assert.ok(events.some((e) => e.a === 2 && e.b === 1), `box events ${JSON.stringify(events)}`);
    assert.ok(events.every((e) => e.a <= 2 && e.b <= 2), `events ${JSON.stringify(events)}`);
    const b = gpu.buffers();
    const [hit] = await new Raycaster(device).cast(b.bodies, b.hulls, b.filters, gpu.blockSlots, [{ origin: [0, 0, 2], direction: [0, 0, -1] }]);
    assert.ok(hit && hit.index === 0, `the ray passes the particle and hits the ground: ${hit?.index}`);
  } finally {
    watch.destroy();
    gpu.destroy();
  }
});

gpuTest('particle collision readers: the harness GPU backend counts contact events of rigid pairs only', async (device) => {
  // The same ground and box with and without particles touching both: the same events
  const count = async (particles: boolean) => {
    const s = new Solver();
    new Rigid(s, [4, 4, 1], 0, 0.5, [0, 0, -0.5]);
    new Rigid(s, [0.5, 0.5, 0.5], 1, 0.5, [1, 0, 0.3]);
    if (particles) {
      new Particle(s, 1, 0.1, [0, 0, 0.2]);
      new Particle(s, 1, 0.1, [1, 0, 0.7]);
    }
    const backend = await avbdGpu3D.create(specFromSolver3D(s, 'particle events'), { dt: 1 / 60, iterations: 10 }, { device });
    try {
      backend.capabilities.contactEvents!.watch();
      for (let k = 0; k < 30; k++) backend.step();
      await backend.complete();
      return await backend.capabilities.contactEvents!.read();
    } finally {
      backend.dispose();
    }
  };
  const [plain, withParticles] = [await count(false), await count(true)];
  assert.ok(plain > 0);
  assert.equal(withParticles, plain);
});
