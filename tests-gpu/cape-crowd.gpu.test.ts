// The cape crowd's scene (examples/cape-crowd-scene.ts, D2-8 of docs/SKELETON_COUPLING_DESIGN.md)
// through the public World API, headless on Dawn: figures on Three.js skeletons bound with
// bindSkeleton, capsule and sphere proxies, a particle cape each pinned at the collar through skin
// weights, and crates and balls in their path, all in one World.
//
// 1. Sixteen walking figures for 4 s: collar pins on the linear-blend skin computed here in f64 from
//    the bones' matrixWorld; cape stretch; no cape particle deeper into any proxy than resting
//    contact plus a bound; nothing non-finite; nothing through the ground or out of the arena; the
//    props pushed; no contact overflow.
// 2. A sweep of gaits from walk to beyond the run, at dt 1/120 (the page's) and 1/60: how deep
//    particles get into the proxies, against the limbs' peak speed.
// 3. Step time and counts at 1, 16, 64 and 256 figures (CAPE_CROWD_SCALE=1 goes on doubling while a
//    step stays under 16.6 ms; the numbers are logged, not asserted: other jobs share the GPU).

import assert from 'node:assert/strict';
import { Matrix4, Quaternion, Vector3 } from 'three/webgpu';
import { readFile } from 'node:fs/promises';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { readStudio } from '../examples/studio-skin.ts';
import { studioContact, type CrowdFits } from '../examples/studio-contact.ts';
import { buildCrowd, CAPE, CAPE_PARTICLES, type CapeCrowd, capeAt, contactDistanceFor, type Gait, GAITS, gaitAt, PROPS, peakLimbSpeed, WORLD, worldOptions } from '../examples/cape-crowd-scene.ts';
import { type Body, World } from '../src/lib/index.ts';
import { gpuTest } from './device.ts';

const MARGIN = 0.01;
/** Where a particle centre rests against a proxy: proxy radius plus particle radius less the margin. */
const REST = CAPE.radius - MARGIN;

/** A proxy as a segment (a = b for a sphere) and radius, from its body as read back. */
interface Shape { a: number[]; b: number[]; r: number }
function shapeOf(body: Body): Shape {
  const p = body.position;
  const r = body.size[0] / 2;
  if (body.shape === 'sphere') return { a: [...p], b: [...p], r };
  const h = body.size[1] / 2 - r;
  const axis = new Vector3(0, h, 0).applyQuaternion(new Quaternion(...body.rotation));
  return { a: [p[0] - axis.x, p[1] - axis.y, p[2] - axis.z], b: [p[0] + axis.x, p[1] + axis.y, p[2] + axis.z], r };
}
function segmentDistance(q: ArrayLike<number>, s: Shape): number {
  const d = [s.b[0] - s.a[0], s.b[1] - s.a[1], s.b[2] - s.a[2]];
  const l2 = d[0] ** 2 + d[1] ** 2 + d[2] ** 2;
  const t = l2 > 0 ? Math.min(1, Math.max(0, ((q[0] - s.a[0]) * d[0] + (q[1] - s.a[1]) * d[1] + (q[2] - s.a[2]) * d[2]) / l2)) : 0;
  return Math.hypot(q[0] - s.a[0] - t * d[0], q[1] - s.a[1] - t * d[1], q[2] - s.a[2] - t * d[2]);
}

/** Each collar particle's point in each of its bones' rigid frames at bind time (what bindSkeleton's pin computes), in f64. */
interface Collar { bones: number[]; weights: number[]; locals: Vector3[] }
function collarLocals(crowd: CapeCrowd): Collar[][] {
  return crowd.figures.map((f) => {
    const p = f.cape.positions; // as added (no step yet): the positions the pins were computed from
    return f.collar.map((index, k) => {
      const bones: number[] = [];
      const weights: number[] = [];
      const locals: Vector3[] = [];
      for (let s = 0; s < 4; s++) {
        const w = f.collarSkin.weights[4 * k + s];
        if (w === 0) continue;
        const b = f.collarSkin.bones[4 * k + s];
        const { position, rotation } = rigid(f.bones[b].matrixWorld);
        bones.push(b);
        weights.push(w);
        locals.push(new Vector3(p[3 * index], p[3 * index + 1], p[3 * index + 2]).sub(position).applyQuaternion(rotation.invert()));
      }
      return { bones, weights, locals };
    });
  });
}
const scratch = new Vector3();
function rigid(m: Matrix4): { position: Vector3; rotation: Quaternion } {
  const position = new Vector3();
  const rotation = new Quaternion();
  m.decompose(position, rotation, scratch);
  return { position, rotation };
}
/** The linear-blend skinned point of a collar particle at the bones' current matrixWorld. */
function skinned(f: CapeCrowd['figures'][number], c: Collar): Vector3 {
  const out = new Vector3();
  let sum = 0;
  c.bones.forEach((b, s) => {
    const { position, rotation } = rigid(f.bones[b].matrixWorld);
    out.addScaledVector(c.locals[s].clone().applyQuaternion(rotation).add(position), c.weights[s]);
    sum += c.weights[s];
  });
  return out.divideScalar(sum);
}

interface Worst { pin: number; depth: number; inside: number; stretch: number; lowestCape: number; lowestProp: number; farthestProp: number; bad: number }

/** The scene's invariants at one readback, folded into `worst`. */
function check(crowd: CapeCrowd, collars: Collar[][] | null, worst: Worst): void {
  const shapes = crowd.figures.flatMap((f) => f.binding.proxies.map(shapeOf));
  const { nx, ny, spacing } = CAPE;
  crowd.figures.forEach((f, n) => {
    const p = f.cape.positions;
    const v = f.cape.velocities;
    for (let i = 0; i < p.length; i++) if (!Number.isFinite(p[i]) || !Number.isFinite(v[i])) worst.bad++;
    if (collars) f.collar.forEach((index, k) => {
      const e = skinned(f, collars[n][k]);
      worst.pin = Math.max(worst.pin, Math.hypot(p[3 * index] - e.x, p[3 * index + 1] - e.y, p[3 * index + 2] - e.z));
    });
    for (let i = 0; i < CAPE_PARTICLES; i++) {
      const q = p.subarray(3 * i, 3 * i + 3);
      worst.lowestCape = Math.min(worst.lowestCape, q[1] - REST);
      if (i < nx) continue; // the pinned collar sits by the spine and shoulders by construction
      for (const s of shapes) {
        if (Math.abs(q[0] - s.a[0]) > 1.2 || Math.abs(q[2] - s.a[2]) > 1.2) continue;
        const d = segmentDistance(q, s);
        worst.depth = Math.max(worst.depth, s.r + REST - d);
        if (d < s.r) worst.inside++;
      }
    }
    for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) for (const [k, l] of [[i + 1, j], [i, j + 1]]) {
      if (k >= nx || l >= ny) continue;
      const a = 3 * capeAt(i, j);
      const b = 3 * capeAt(k, l);
      worst.stretch = Math.max(worst.stretch, Math.hypot(p[a] - p[b], p[a + 1] - p[b + 1], p[a + 2] - p[b + 2]) / spacing - 1);
    }
  });
  for (const body of crowd.props) {
    if (![...body.position, ...body.rotation, ...body.velocity].every(Number.isFinite)) worst.bad++;
    worst.lowestProp = Math.min(worst.lowestProp, body.position[1]);
    worst.farthestProp = Math.max(worst.farthestProp, Math.abs(body.position[0]), Math.abs(body.position[2]));
  }
}

interface Run { worst: Worst; built: Worst; moved: number[]; overflow: number | null; held: number | null; crowd: CapeCrowd }
const worstStart = (): Worst => ({ pin: 0, depth: -Infinity, inside: 0, stretch: 0, lowestCape: Infinity, lowestProp: Infinity, farthestProp: 0, bad: 0 });

/**
 * `count` figures in `gait` for `frames` 60 Hz frames, read back every `every` frames; with the
 * page's speculative contact distance for that gait and step (worldOptions), or none.
 */
async function run(device: GPUDevice, count: number, gait: Gait, frames: number, options: { dt?: number; every?: number; pins?: boolean; fits?: CrowdFits; speculative?: boolean } = {}): Promise<Run> {
  const sized = worldOptions(count, gait, options.dt ?? WORLD.dt);
  const world = await World.create({ device, ...sized, particleContactDistance: options.speculative === false ? 0 : sized.particleContactDistance });
  const crowd = buildCrowd(world, count, gait, options.fits);
  const collars = options.pins ? collarLocals(crowd) : null;
  const start = crowd.props.map((b) => [...b.position]);
  // As built, before the first step (the figures stand in the rest pose the capes hang from: START)
  const built = worstStart();
  check(crowd, null, built);
  const worst = worstStart();
  const every = options.every ?? 5;
  for (let frame = 1; frame <= frames; frame++) {
    crowd.frame(frame / 60);
    world.update(1 / 60);
    if (frame % every) continue;
    await world.read();
    check(crowd, collars, worst);
  }
  assert.equal(world.error, null);
  const moved = crowd.props.map((b, k) => Math.hypot(b.position[0] - start[k][0], b.position[2] - start[k][2]));
  const { overflowSteps: overflow, heldSteps: held } = await world.readContactStorage();
  world.destroy();
  return { worst, built, moved, overflow, held, crowd };
}

const cm = (m: number) => `${(100 * m).toFixed(2)} cm`;

gpuTest('cape crowd: fitted shoulder arcs follow both walking mannequins', async (device) => {
  async function load(sex: string) {
    const file = await readFile(new URL(`../public/mannequins/${sex}-crowd.glb`, import.meta.url));
    return studioContact(readStudio((await new GLTFLoader().parseAsync(Uint8Array.from(file).buffer, '')).scene));
  }
  const fits: CrowdFits = [await load('male'), await load('female')];
  const { worst, held, overflow } = await run(device, 2, GAITS.walk, 120, { pins: true, fits });
  assert.equal(worst.bad, 0);
  assert.ok(worst.pin < 1e-5);
  assert.equal(worst.inside, 0);
  assert.equal(held, 0);
  assert.equal(overflow, 0);
});

gpuTest('cape crowd: 16 walking figures for 4 s keep collars on the skin, capes out of the proxies and in one piece, props pushed and on the ground, no contact overflow', async (device) => {
  const count = 16;
  const frames = 240; // 4 s, 480 steps at dt 1/120
  const r = await run(device, count, GAITS.walk, frames, { pins: true });
  const { worst, moved } = r;
  const sorted = [...moved].sort((a, b) => a - b);
  const median = sorted[sorted.length >> 1];
  const counts = r.crowd.counts;
  console.log(`cape crowd ${count} walking, ${frames} frames (${counts.bodies} bodies, ${counts.particles} particles, ${counts.constraints} distance elements, ${counts.targets} targets): ` +
    `collar pins within ${worst.pin.toExponential(2)} m of the skin; deepest past resting contact ${cm(worst.depth)} (centres inside a proxy: ${worst.inside} samples); ` +
    `largest structural stretch ${(100 * worst.stretch).toFixed(1)}%; lowest cape particle ${worst.lowestCape.toFixed(3)} m above resting on the ground; ` +
    `props: lowest centre ${worst.lowestProp.toFixed(3)} m, farthest ${worst.farthestProp.toFixed(2)} of ${r.crowd.layout.half.toFixed(2)} m, pushed ${median.toFixed(2)} m (median), ${sorted[sorted.length - 1].toFixed(2)} m (most); overflow steps ${r.overflow}, held ${r.held}`);
  assert.equal(worst.bad, 0, 'non-finite state');
  // As built, no free cape particle past resting contact (any overlap within the 1 cm contact margin):
  // added 2026-12-04, when figures built in mid-stride were found with arms and legs through their
  // capes (up to 4.02 cm walking, 7.80 cm running; scripts/crowd-start.ts) and the crowds were made to
  // start standing (START). Measured: −2.70 cm (1.7 cm clear of touching), none inside
  console.log(`cape crowd ${count} walking as built: deepest past resting contact ${cm(r.built.depth)}, centres inside ${r.built.inside}`);
  assert.ok(r.built.depth <= 0 && r.built.inside === 0, `as built, ${r.built.depth} m past resting contact (${r.built.inside} inside)`);
  // Bounds (D2-8 brief): pins on the skin within 1e-5 m (f32 poses about 10 m from the origin);
  // vertex-only contact: no particle centre inside a proxy, and with the speculative distance sized
  // to the limbs' travel per step within 5 mm of resting depth (stated before this test's first run
  // with it; 2 cm, the flag-pole's bound, before D2-5 landed); structural stretch under 10%
  assert.ok(worst.pin < 1e-5, `collar pins ${worst.pin} m off the skin`);
  assert.ok(worst.depth < 0.005, `deepest past resting contact ${worst.depth} m`);
  assert.equal(worst.inside, 0, 'cape particle centres inside a proxy');
  assert.ok(worst.stretch < 0.1, `structural stretch ${worst.stretch}`);
  // Nothing through the ground or out of the arena: capes clear of the ground, props on it (a ball's
  // centre rests at its radius less the margin) and inside the walls
  assert.ok(worst.lowestCape > -0.02, `a cape particle ${worst.lowestCape} m into the ground`);
  assert.ok(worst.lowestProp > Math.min(PROPS.ball, PROPS.crate / 2) - MARGIN - 0.02, `a prop at y ${worst.lowestProp}`);
  assert.ok(worst.farthestProp < r.crowd.layout.half, `a prop at ${worst.farthestProp} m, walls at ${r.crowd.layout.half} m`);
  // The figures walk into every prop on their rings: most are pushed a body length or more
  assert.ok(median > 0.5, `props pushed ${median} m (median)`);
  assert.equal(r.overflow, 0, 'contact overflow');
  assert.equal(r.held, 0, 'held steps');
});

gpuTest('cape crowd: gaits from walk to twice the run, at dt 1/120 and 1/60, with and without speculative contacts: how deep cape particles get into the proxies against the limbs\' speed', async (device) => {
  const rows: string[] = [];
  const results = new Map<string, Worst>();
  for (const dt of [1 / 120, 1 / 60]) {
    for (const pace of [0, 0.5, 1, 1.5, 2]) {
      const gait = gaitAt(pace);
      const speed = peakLimbSpeed(gait);
      const s = contactDistanceFor(gait, dt);
      const cells: string[] = [];
      for (const speculative of [false, true]) {
        const { worst } = await run(device, 4, gait, 120, { dt, every: 2, speculative });
        results.set(`${pace}@${Math.round(1 / dt)}${speculative ? '+s' : ''}`, worst);
        cells.push(`${cm(worst.depth)}, ${worst.inside}, ${(100 * worst.stretch).toFixed(1)}%`);
        assert.equal(worst.bad, 0, `non-finite state at pace ${pace}, dt 1/${Math.round(1 / dt)}, s ${speculative ? s : 0}`);
      }
      rows.push(`| ${Math.round(1 / dt)} Hz | ${pace} | ${speed.world.toFixed(1)} / ${speed.relative.toFixed(1)} | ${cells[0]} | ${s.toFixed(3)} | ${cells[1]} |`);
    }
  }
  console.log(['cape crowd gait sweep, 4 figures, 2 s, read every 2 frames: step rate | pace (0 walk, 1 run) | peak forearm/shin end speed m/s (world / relative to the spine) | s = 0: deepest past resting contact, samples with a particle centre inside a proxy, largest structural stretch | s (m) | with s: the same', ...rows].join('\n'));
  // The page's settings (dt 1/120, s sized to the gait): walk and run keep every particle centre
  // outside the proxies, within 5 mm (walk) and 1 cm (run) of resting depth; without s, within 2 cm
  // and 3 cm (bounds stated before the first runs of each)
  const bound = (key: string, depth: number) => {
    const w = results.get(key)!;
    assert.ok(w.inside === 0 && w.depth < depth, `${key}: ${w.inside} inside, ${w.depth} m`);
  };
  bound('0@120+s', 0.005);
  bound('1@120+s', 0.01);
  bound('0@120', 0.02);
  bound('1@120', 0.03);
});

const SCALE_COUNTS = [1, 16, 64, 256];
const AWAIT = 10; // steps submitted between waits for the GPU, as tests-gpu/showcase-scale.gpu.test.ts

gpuTest(`cape crowd: step time and counts at ${SCALE_COUNTS.join(', ')} figures${process.env.CAPE_CROWD_SCALE ? ' and on, doubling, while a step stays under 16.6 ms' : ''}; host cost of posing and updating every skeleton`, async (device) => {
  const rows: string[] = [];
  const counts = [...SCALE_COUNTS];
  for (let k = 0; k < counts.length; k++) {
    const count = counts[k];
    const world = await World.create({ device, ...worldOptions(count) }); // the page's settings: walk, dt 1/120, s 0.031 m
    const crowd = buildCrowd(world, count);
    let frame = 0;
    // 60 frames to settle (and compile), then 60 timed: each block of AWAIT steps ends with a wait for the GPU
    let pose = 0;
    let bind = 0;
    let encode = 0;
    let timed = -1;
    let steps = 0;
    for (; frame < 120; frame++) {
      if (frame === 60) {
        await device.queue.onSubmittedWorkDone();
        timed = performance.now();
        steps = world.stepCount;
      }
      const t0 = performance.now();
      crowd.pose((frame + 1) / 60);
      const t1 = performance.now();
      for (const f of crowd.figures) f.binding.update();
      const t2 = performance.now();
      world.update(1 / 60);
      const t3 = performance.now();
      if (frame >= 60) {
        pose += t1 - t0;
        bind += t2 - t1;
        encode += t3 - t2;
      }
      if (world.stepCount % AWAIT === 0) await device.queue.onSubmittedWorkDone();
    }
    await device.queue.onSubmittedWorkDone();
    const elapsed = performance.now() - timed;
    steps = world.stepCount - steps;
    const { overflowSteps, heldSteps } = await world.readContactStorage();
    assert.equal(world.error, null);
    world.destroy();
    const step = elapsed / steps;
    const c = crowd.counts;
    rows.push(`| ${count} | ${c.bodies} | ${c.particles} | ${c.constraints} | ${c.targets} | ${step.toFixed(2)} | ${(pose / 60).toFixed(2)} | ${(bind / 60).toFixed(2)} | ${(encode / 60).toFixed(2)} | ${overflowSteps}/${heldSteps} |`);
    if (process.env.CAPE_CROWD_SCALE && k === counts.length - 1 && step < 16.6 && count < 16384) counts.push(2 * count);
  }
  console.log([`cape crowd scale (walk, dt 1/120, 10 iterations, particleContactDistance ${worldOptions(1).particleContactDistance} m): figures | bodies | particles | distance elements | targets | ms a step (GPU waited every 10 steps) | host ms a frame: pose skeletons | binding.update | world.update (encode, 2 steps) | overflow/held steps`, ...rows].join('\n'));
});
