// WorldOptions.units (STE-4434, 2026-12-30; src/avbd3d/gpu/units.ts; docs/API.md "World units"; docs/FINDINGS.md
// 2026-12-30 "The same scene at any size"). Headless on Dawn, M4 Max only.
//
// A scene is built three times: as it is, in a World without `units`; with lengths × 1/16, times × 1/4 and masses × 2⁻¹⁵; and with lengths × 16,
// times × 4 and masses × 2¹⁰ (so densities differ too, and gravity is the same number in all three). Every factor is a
// power of two, so each f32 the solver holds should differ in its exponent alone, and positions and rotations taken
// back to the scene's own units must be equal bit for bit. A number with a unit that is missing from wgsl-units.ts, or
// not scaled on the host, breaks that at the step it first matters.
//
// Bounds, written before the first run of this file (the measurements they come from had been read):
//   1. Every scene, both scales, after 10, 60 and 120 steps: equal, bit for bit.
//      STE-4435, 2027-01-02. The triangle scene originally needed up to three baseline and six scaled
//      attempts. Small clashing mesh buckets are now ordered and the same single-run bound applies.
//   2. The control: without `units` each of them differs by more than 1e-3 of a body at the smaller scale.
//   3. A stack of ten 1 cm blocks (0.01, not a power of two) after 2 s: every block within 1e-3 of a block of where a
//      1 m block is; without `units`, more than half a block away (it sinks: what this option is for).

import assert from 'node:assert/strict';
import { MAX_COLORS } from '../src/core/gpu-layout.ts';
import { sheet } from '../scripts/units-sheet.ts';
import { World, type Body, type ParticleSet, type StrandSet, type Vec3, type WorldOptions } from '../src/lib/index.ts';
import { gpuTest } from './device.ts';

interface Scale { L: number; M: number; T: number }
type Thing = Body | ParticleSet | StrandSet;

/** A scene in units of its own: every quantity goes through one of these. */
class Kit {
  readonly world: World;
  readonly s: Scale;
  constructor(world: World, s: Scale) { this.world = world; this.s = s; }
  at(x: number, y: number, z: number): Vec3 { return [x * this.s.L, y * this.s.L, z * this.s.L]; }
  speed(x: number, y: number, z: number): Vec3 { const k = this.s.L / this.s.T; return [x * k, y * k, z * k]; }
  /** v in length^l mass^m time^t */
  q(v: number, l: number, m: number, t: number): number { return v * this.s.L ** l * this.s.M ** m * this.s.T ** t; }
  get density(): number { return this.q(1, -3, 1, 0); }
  box(size: Vec3, position: Vec3, more: object = {}): Body { return this.world.addBox({ size: this.at(...size), position: this.at(...position), density: this.density, ...more })!; }
  fixed(size: Vec3, position: Vec3, more: object = {}): Body { return this.world.addBox({ size: this.at(...size), position: this.at(...position), fixed: true, ...more })!; }
  ball(radius: number, position: Vec3, more: object = {}): Body { return this.world.addSphere({ radius: radius * this.s.L, position: this.at(...position), density: this.density, ...more })!; }
  capsule(position: Vec3): Body { return this.world.addCapsule({ radius: 0.2 * this.s.L, halfLength: 0.3 * this.s.L, rotation: [0.6, 0, 0, 0.8], position: this.at(...position), density: this.density })!; }
  hull(position: Vec3): Body { return this.world.addHull({ points: [0, 0.5, 0, 0.4, -0.3, 0.3, -0.4, -0.3, 0.3, 0, -0.3, -0.45].map((x) => x * this.s.L), position: this.at(...position), density: this.density })!; }
  /** Balls, boxes and (`pointed`) hulls or capsules. */
  heap(n: number, x: number, pointed: boolean): Body[] {
    return Array.from({ length: n }, (_, i) => {
      const p: Vec3 = [x + 1.1 * ((i % 3) - 1) + 0.03 * (i % 7), 1.4 + 0.9 * Math.floor(i / 6), 1.1 * ((Math.floor(i / 3) % 2) - 0.5) + 0.02 * (i % 5)];
      return i % 3 === 0 ? this.ball(0.3, p) : i % 3 === 1 ? (pointed ? this.hull(p) : this.capsule(p)) : this.box([0.6, 0.4, 0.5], p);
    });
  }
}

/** A cube of n³ cells h wide, six tetrahedra each. */
function lattice(n: number, h: number): { points: number[]; tets: number[] } {
  const points: number[] = [], tets: number[] = [];
  const id = (i: number, j: number, k: number) => (i * (n + 1) + j) * (n + 1) + k;
  for (let i = 0; i <= n; i++) for (let j = 0; j <= n; j++) for (let k = 0; k <= n; k++) points.push(i * h, j * h, k * h);
  for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) for (let k = 0; k < n; k++) {
    // Each path from corner 0 to corner 7 along the axes is a tetrahedron; an odd order of axes swaps two corners
    for (const [a, b, odd] of [[4, 2, 0], [2, 1, 0], [1, 4, 0], [2, 4, 1], [1, 2, 1], [4, 1, 1]]) {
      const c = (m: number) => id(i + ((m >> 2) & 1), j + ((m >> 1) & 1), k + (m & 1));
      const [p, q] = [c(a), c(a | b)];
      tets.push(c(0), ...(odd ? [q, p] : [p, q]), c(7));
    }
  }
  return { points, tets };
}

const TRIANGLES = 'cloth on cloth by triangles';
const SCENES: Record<string, { options: (s: Scale) => Partial<WorldOptions>; build: (k: Kit) => Thing[]; during?: (k: Kit, things: Thing[], step: number) => void }> = {
  'shapes, bounces and pushes': {
    options: () => ({}),
    build: (k) => {
      k.fixed([40, 1, 40], [0, -0.5, 0], { restitution: 0.5 });
      const compound = k.world.addCompound({ parts: [{ shape: 'box', size: k.at(1.2, 0.2, 0.4) }, { shape: 'box', size: k.at(0.2, 0.8, 0.4), position: k.at(0.4, 0.4, 0) }], position: k.at(3.2, 1, 0), density: k.density })!;
      return [...k.heap(18, 0, false), compound, k.ball(0.3, [6, 2, 0], { restitution: 0.6 }), k.box([1, 0.5, 1], [-8, 0.25, 0], { velocity: k.speed(6, 0, 1) })];
    },
    during: (k, things, step) => { if (step === 40) (things[1] as Body).applyImpulse(k.speed(0, 3 * k.s.M, 1 * k.s.M), k.at(0, 0.6, 0.1)); },
  },
  'capsules and hulls': {
    options: () => ({ requireHulls: true, ccd: true }),
    build: (k) => {
      k.fixed([40, 1, 40], [0, -0.5, 0]);
      const hull = [0, 0.3, 0, 0.3, -0.2, 0.2, -0.3, -0.2, 0.2, 0, -0.2, -0.3].map((x) => x * k.s.L);
      const both = [0, 1, 2].map((i) => k.world.addCompound({ parts: [{ shape: 'capsule', radius: 0.12 * k.s.L, halfLength: 0.4 * k.s.L }, { shape: 'hull', points: hull, position: k.at(0, 0.6, 0) }], position: k.at(0.4 * i, 4 + 0.9 * i, 0.1), rotation: [0, 0, 0.6, 0.8], density: k.density })!);
      return [...k.heap(12, 0, true), ...Array.from({ length: 8 }, (_, i) => k.capsule([0.35 * (i % 3) - 0.3, 3.4 + 0.5 * i, 0.3 * (i % 2)])), ...both];
    },
  },
  'terrain, a mesh and fast bodies': {
    options: () => ({ requireHulls: true, ccd: true }),
    build: (k) => {
      const N = 13, L = k.s.L, height = (i: number, j: number) => L * 0.4 * Math.sin(i * 0.9) * Math.cos(j * 0.7);
      const heights = Float32Array.from({ length: N * N }, (_, i) => height(Math.floor(i / N), i % N));
      k.world.addHeightfield({ rows: N, columns: N, heights, size: [12 * L, 12 * L] });
      const p: number[] = [], t: number[] = [];
      for (let i = 0; i < N; i++) for (let j = 0; j < N; j++) p.push((j + 10) * L, heights[i * N + j], (i - 6) * L);
      for (let i = 0; i + 1 < N; i++) for (let j = 0; j + 1 < N; j++) { const a = i * N + j; t.push(a, a + N, a + 1, a + 1, a + N, a + N + 1); }
      k.world.addStaticMesh({ positions: Float32Array.from(p), indices: Uint32Array.from(t) });
      k.fixed([0.1, 6, 6], [30, 3, 0]);
      return [...k.heap(12, 0, true), ...k.heap(12, 16, true), k.ball(0.2, [24, 4, 0], { velocity: k.speed(80, 0, 0) }), k.box([0.3, 0.3, 0.3], [24, 5, 1], { velocity: k.speed(60, 0, 1) })];
    },
  },
  'every joint': {
    options: () => ({}),
    build: (k) => {
      const w = k.world, torque = (v: number) => k.q(v, 2, 1, -2), out: Body[] = [];
      const post = (x: number) => k.fixed([0.2, 0.2, 0.2], [x, 6, 0]);
      const arm = (x: number) => { const b = k.box([2, 0.2, 0.2], [x + 1, 6, 0]); out.push(b); return b; };
      const hang = { anchorB: k.at(-1, 0, 0), axisA: [0, 0, 1] as Vec3 };
      let prev = post(0);
      for (let i = 0; i < 6; i++) { const b = k.box([0.8, 0.2, 0.2], [0.5 + i, 6, 0]); w.addJoint(prev, b, { type: 'ball', anchorA: i ? k.at(0.5, 0, 0) : [0, 0, 0], anchorB: k.at(-0.5, 0, 0) }); out.push(b); prev = b; }
      const stiff = arm(10), tip = k.box([0.5, 0.5, 0.5], [12, 6, 0.4]);
      w.addJoint(post(10), stiff, { anchorB: k.at(-1, 0, 0) });
      w.addJoint(stiff, tip, { anchorA: k.at(1, 0, 0.2), anchorB: k.at(0, 0, -0.2) });
      w.addJoint(post(15), arm(15), { type: 'hinge', ...hang, limits: [-1, 1] });
      w.addJoint(post(20), arm(20), { type: 'hinge', ...hang, motor: { type: 'velocity', speed: 2 / k.s.T, maxTorque: torque(60) } });
      w.addJoint(post(25), arm(25), { type: 'hinge', ...hang, motor: { type: 'position', targetAngle: 0.8, maxTorque: torque(60) } });
      const slide = k.box([0.5, 0.5, 0.5], [30.5, 6, 0]);
      w.addJoint(post(30), slide, { type: 'slider', anchorB: k.at(-0.5, 0, 0), axisA: [1, 0, 0], limits: [-k.s.L, 0.7 * k.s.L], motor: { type: 'velocity', speed: k.q(1, 1, 0, -1), maxForce: k.q(20, 1, 1, -2) } });
      const upper = k.box([0.4, 0.8, 0.3], [35, 5.6, 0.1]), lower = k.box([0.2, 0.6, 0.2], [35, 4.9, 0.1], { angularVelocity: [2 / k.s.T, 1 / k.s.T, 0] });
      w.addJoint(post(35), upper, { type: 'ball', anchorB: k.at(0, 0.4, -0.1) });
      w.addJoint(upper, lower, { type: 'ball', anchorA: k.at(0, -0.4, 0), anchorB: k.at(0, 0.3, 0), swingTwist: { axisA: [0, 1, 0], swing: 0.6, twist: [-0.4, 0.4] } });
      const bob = k.box([0.4, 0.4, 0.4], [40.3, 5, 0]);
      w.addSpring(post(40), bob, { stiffness: k.q(40, 0, 1, -2), rest: 0.8 * k.s.L });
      return [...out, tip, slide, upper, lower, bob];
    },
  },
  'cloth, soft bodies, ropes, rods and strands': {
    options: () => ({ maxParticles: 1024 }),
    build: (k) => {
      const w = k.world, stiff = (v: number) => k.q(v, 0, 1, -2), n = 10;
      w.wind = { velocity: k.speed(6, 0, 2), gust: 0.3 };
      k.fixed([60, 1, 40], [0, -0.5, 0]);
      const cloths = [
        { bend: stiff(20), strainLimit: 0.03, damping: 0.002 * k.s.T, stretch: stiff(2000), density: k.q(0.3, -2, 1, 0) },
        { bending: k.q(4, 2, 1, -2), aero: true, tethers: { anchors: [0, 6] } },
        { stretch: 'hard' as const, aero: { drag: 0.5 } },
      ].map((o, i) => { k.ball(0.5, [4 * i + 0.05, 1, 0.03], { fixed: true }); return w.addCloth(sheet(k.s.L, 6, 1.6, 4 * i, 2), o)!.set; });
      const { points, tets } = lattice(2, 0.4);
      const jelly = w.addParticles({ positions: points.map((v, i) => k.s.L * (v + [-5, 0.4, 0][i % 3])), mass: (5 / 27) * k.s.M, radius: 0.05 * k.s.L, damping: 0.2 / k.s.T })!;
      w.addTets(jelly, tets, { youngs: k.q(3000, -1, 1, -2), poisson: 0.35, damping: 0.004 * k.s.T });
      const chain = (x: number, curl: number) => w.addParticles({ positions: Array.from({ length: n + 1 }, (_, i) => k.at(x + 0.12 * i, 3 + curl * i ** 1.5, 0)).flat(), masses: Array.from({ length: n + 1 }, (_, i) => (i ? 0.02 * k.s.M : 0)), radius: 0.02 * k.s.L })!;
      const links = Array.from({ length: n }, (_, i) => [i, i + 1] as const);
      const rope = chain(-10, 0.01), rod = chain(-15, 0.02), load = k.box([0.3, 0.3, 0.3], [-8.8, 3, 0]);
      w.addDistanceConstraints(rope, links, { stiffness: 'hard' });
      w.attach(rope, n, load);
      w.addDistanceConstraints(rod, links, { stiffness: 'hard' });
      w.addRods(rod, [Array.from({ length: n + 1 }, (_, i) => i)], { stretchShear: k.q(60, 1, 1, -2), bendTwist: k.q(0.05, 3, 1, -2) });
      const verts = 12, positions = Float32Array.from({ length: 3 * verts }, (_, i) => k.at(-20 + 0.08 * Math.floor(i / 3), 2 + 0.01 * Math.floor(i / 3), 0)[i % 3]);
      const strands = w.addStrands({ verts, positions, masses: new Float32Array(verts).fill(0.01 * k.s.M), stretchShear: k.q(60, 1, 1, -2), bendTwist: k.q(0.02, 3, 1, -2), damping: 0.5 / k.s.T, contactRadius: 0.01 * k.s.L, friction: 0.4, pose: { position: k.at(-20, 2, 0), rotation: [0, 0, 0, 1] }, colliders: [{ a: k.at(-19.8, 1.4, 0), radius: 0.5 * k.s.L }] });
      return [...cloths, jelly, k.box([0.5, 0.5, 0.5], [-4.6, 1.9, 0.45]), rope, load, rod, strands];
    },
  },
  'cloth on cloth': {
    options: () => ({ maxParticles: 512 }),
    build: (k) => {
      k.fixed([40, 1, 40], [0, -0.5, 0]);
      k.ball(0.5, [0.05, 1, 0.03], { fixed: true });
      return [2, 2.4].map((y) => k.world.addCloth(sheet(k.s.L, 6, 1.6, 0, y), { selfCollision: true })!.set);
    },
  },
  [TRIANGLES]: {
    options: () => ({ maxParticles: 512 }),
    build: (k) => {
      k.fixed([40, 1, 40], [0, -0.5, 0]);
      k.ball(0.5, [0.05, 1, 0.03], { fixed: true });
      return [2, 2.4].map((y) => k.world.addCloth(sheet(k.s.L, 6, 1.6, 0, y), { selfContact: 'triangles' })!.set);
    },
  },
  'a stack that falls asleep': {
    options: () => ({ sleep: true }),
    build: (k) => { k.fixed([40, 1, 40], [0, -0.5, 0]); return Array.from({ length: 6 }, (_, i) => k.box([1, 1, 1], [0, 0.5 + 1.01 * i, 0])); },
  },
};

async function run(gpu: GPUDevice, name: string, s: Scale, units: boolean, frames: readonly number[]): Promise<Float64Array[]> {
  const scene = SCENES[name], g = (9.81 * s.L) / s.T ** 2;
  const world = await World.create({ device: gpu, maxBodies: 128, dt: s.T / 60, gravity: [0, -g, 0], ...scene.options(s), ...(units ? { units: { length: s.L, mass: s.M } } : {}) });
  try {
    if (units) assert.equal(world.units!.time, s.T);
    const k = new Kit(world, s), things = scene.build(k), out: Float64Array[] = [];
    let step = 0;
    for (const frame of frames) {
      for (; step < frame; step++) { scene.during?.(k, things, step); world.step(); if (step % 16 === 15) await world.read(); }
      await world.read();
      const all: number[] = [];
      for (const t of things) {
        if ('rotation' in t) all.push(...t.position.map((x) => x / s.L), ...t.rotation);
        else if ('verts' in t) (await t.read()).positions.forEach((x, i) => all.push(i % 4 === 3 ? x / s.M : x / s.L));
        else for (let i = 0; i < 3 * t.count; i++) all.push(t.positions[i] / s.L);
      }
      out.push(Float64Array.from(all));
    }
    if (world.error) throw world.error;
    return out;
  } finally {
    world.destroy();
  }
}
const apart = (a: Float64Array, b: Float64Array) => a.reduce((m, x, i) => Math.max(m, Number.isFinite(x) ? Math.abs(x - b[i]) : Infinity), 0);

const ONE: Scale = { L: 1, M: 1, T: 1 };
const SMALL: Scale = { L: 1 / 16, M: 2 ** -15, T: 1 / 4 };
const LARGE: Scale = { L: 16, M: 2 ** 10, T: 4 };
const FRAMES = [10, 60, 120];

for (const name of Object.keys(SCENES)) {
  gpuTest(`units: ${name}, the same bit for bit at 1/16 and 16 times the size`, async (device) => {
    const base = await run(device, name, ONE, false, FRAMES);
    assert.ok(base.every((frame) => frame.every(Number.isFinite)), 'finite');
    assert.ok(apart(base[0], base[2]) > (name.includes('asleep') ? 1e-3 : 0.1), 'the scene moves');
    for (const [label, s] of [['1/16', SMALL], ['16', LARGE]] as const) {
      const other = await run(device, name, s, true, FRAMES);
      FRAMES.forEach((frame, i) => {
        const wrong = base[i].findIndex((x, j) => !Object.is(x + 0, other[i][j] + 0));
        assert.equal(wrong, -1, `× ${label}, step ${frame}: number ${wrong} is ${other[i][wrong]}, not ${base[i][wrong]}`);
      });
    }
    const without = await run(device, name, SMALL, false, FRAMES), d = apart(base[2], without[2]);
    console.log(`units: without units, at 1/16: ${d.toPrecision(3)} apart after 2 s`);
    assert.ok(d > 1e-3, `the control: without units the small scene differs (${d})`);
  });
}

// STE-4435. Make the default and the ordered oracle encounter the same
// unsettled colours. Both the indirect and over-dispatched direct entry
// points must give ownership of the ordered chunks to just one workgroup.
gpuTest('triangle self-contact agrees with serial at the first clashing colours, direct and indirect', async device => {
  const trial = async (clashFallback: 'serial' | 'parallel', directPrimal: boolean) => {
    const world = await World.create({ device, maxBodies: 128, maxParticles: 512, dt: 1 / 60,
      gravity: [0, -9.81, 0], clashFallback, dispatch: { directPrimal } });
    try {
      const layers = SCENES[TRIANGLES].build(new Kit(world, ONE)) as ParticleSet[];
      const solver = world.solver;
      solver.colorCap = 8;
      for (let s = 1; s <= 26; s++) {
        if (directPrimal) solver.forceDirectWorkgroups(new Array(2 * MAX_COLORS).fill(4));
        world.step();
      }
      const c = await solver.readCounters();
      assert.ok(c.clashes > 0, 'the sheets must share a pending colour');
      assert.equal(c.overflow, 0);
      await world.read();
      if (world.error) throw world.error;
      const positions = layers.flatMap(set => Array.from(set.positions));
      assert.ok(positions.every(Number.isFinite));
      return positions;
    } finally { world.destroy(); }
  };
  const oracle = await trial('serial', false);
  for (const direct of [false, true]) {
    const p = await trial('parallel', direct);
    assert.equal(p.length, oracle.length);
    assert.equal(p.findIndex((v, i) => !Object.is(v, oracle[i])), -1, direct ? 'direct' : 'indirect');
  }
});

gpuTest('units: a stack of 1 cm blocks stands as a stack of 1 m blocks does', async (device) => {
  const s: Scale = { L: 0.01, M: 1e-6, T: 0.1 };
  const stack = 'a stack of ten';
  SCENES[stack] = { options: () => ({}), build: (k) => { k.fixed([40, 1, 40], [0, -0.5, 0]); return Array.from({ length: 10 }, (_, i) => k.box([1, 1, 1], [0, 0.5 + 1.01 * i, 0])); } };
  const [metre] = await run(device, stack, ONE, false, [120]);
  const [small] = await run(device, stack, s, true, [120]);
  const [sunk] = await run(device, stack, s, false, [120]);
  console.log(`units: from the 1 m stack: ${apart(metre, small).toExponential(2)} of a block with units, ${apart(metre, sunk).toPrecision(3)} without`);
  assert.ok(apart(metre, small) < 1e-3);
  assert.ok(apart(metre, sunk) > 0.5);
});

gpuTest('units: the options kept, and what is refused', async (device) => {
  await assert.rejects(World.create({ device: device, maxBodies: 4, units: { length: 0 } }), /units\.length/);
  await assert.rejects(World.create({ device: device, maxBodies: 4, units: { length: 1e-9 } }), /32-bit/);
  const make = (units?: WorldOptions['units'], gravity: Vec3 = [0, -9.81, 0]) => World.create({ device: device, maxBodies: 4, gravity, ...(units ? { units } : {}) });
  const plain = await make(), cm = await make({ length: 100 }, [0, -981, 0]), other = await make({ length: 0.01 });
  try {
    assert.equal(plain.units, null);
    assert.deepEqual({ ...cm.units }, { length: 100, mass: 1e6, time: 1 });
    for (const w of [plain, cm, other]) { w.addBox({ size: [1, 1, 1], position: [0, 1, 0] }); w.step(); await w.read(); }
    // A snapshot goes back only into a World of the same units
    const kept = await other.save();
    await assert.rejects(async () => plain.restore(kept));
    await assert.doesNotReject(async () => other.restore(kept));
  } finally {
    for (const w of [plain, cm, other]) w.destroy();
  }
});
