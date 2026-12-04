// Speculative particle contacts on the GPU (STE-3655, D2-5, docs/SKELETON_COUPLING_DESIGN.md §3.4 and §9.2
// case 6): GpuParams3D.particleContactDistance / WorldOptions.particleContactDistance.
//   - a kinematic capsule and a kinematic box swept through a hanging sheet at 1 to 24 m/s, at dt 1/60 and
//     1/120: without the option particles are pushed in by about v·dt and cross the proxy above
//     (r_c + r_p)/dt; with s = v·dt none crosses and none is deeper than the margin plus 5 mm; with a fixed
//     s, crossing returns above (s + r_c + r_p)/dt;
//   - resting and sliding particle contacts on a capsule and a box keep the capsule tests' bounds with it on;
//   - a contact opened within s stores its gap over 1 − α and pushes nothing: a sheet a kinematic capsule
//     passes 2 cm away, inside s, moves as it does without the option;
//   - the speculative variants compile with hulls, capsules, the box witness and native sensors.
// Bounds were stated before measuring (the design's, or here where it had none); measured values are in
// docs/FINDINGS.md "Speculative particle contacts", on the M4 Max only.

import assert from 'node:assert/strict';
import { B_POS, B_VEL, BODY_FLOATS, CONTACT_WORDS, K_LAM, K_RA, K_RB, MANIFOLD_WORDS } from '../src/avbd3d/gpu/layout.ts';
import { GpuSolver3D } from '../src/avbd3d/gpu/solver.ts';
import { Particle, Rigid } from '../src/avbd3d/ref/body.ts';
import { Capsule } from '../src/avbd3d/ref/capsule.ts';
import { Solver } from '../src/avbd3d/ref/solver.ts';
import { type Body, World } from '../src/lib/index.ts';
import { gpuTest } from './device.ts';

type Any = any; // eslint-disable-line @typescript-eslint/no-explicit-any

const MARGIN = 0.01;
/** The sheet: N × N particles SPACING apart, radius R, 1 kg/m², hung from its pinned top row. */
const N = 21;
const SPACING = 0.02;
const R = 0.01;
/** The proxies: a capsule of radius RC along x, and a box of the same cross-section, both wider than the sheet. */
const RC = 0.04;
const HALF = 0.3;
const BOX_HALF_X = 0.35;
const Y0 = 1.0;

/** Crossed: particles through the proxy. Depth: the most any was inside while it moved; hold: after it stopped. */
interface Sweep { crossed: number; depth: number; hold: number; finite: boolean }

/** A sheet hanging in the x-y plane at z = 0, its top row at y 1.2 pinned to a target. */
async function hangingSheet(device: GPUDevice, dt: number, s: number) {
  const world = await World.create({ device, maxBodies: 8, maxParticles: N * N, maxTargets: 2, dt, particleContactDistance: s });
  const positions: number[] = [];
  for (let j = 0; j < N; j++) for (let i = 0; i < N; i++) positions.push(-0.2 + i * SPACING, 1.2 - j * SPACING, 0);
  const set = world.addParticles({ positions, mass: SPACING * SPACING, radius: R, friction: 0.4 })!;
  const pairs = (di: number, dj: number) => {
    const out: [number, number][] = [];
    for (let j = 0; j < N; j++) for (let i = 0; i < N; i++) {
      const k = i + di;
      const l = j + dj;
      if (k >= 0 && k < N && l < N) out.push([j * N + i, l * N + k]);
    }
    return out;
  };
  // The flag example's cloth (examples/flag-pole-scene.ts): structural and shear 2e4 N/m, bend 2e3
  world.addDistanceConstraints(set, [...pairs(1, 0), ...pairs(0, 1), ...pairs(1, 1), ...pairs(-1, 1)], { stiffness: 2e4 });
  world.addDistanceConstraints(set, [...pairs(2, 0), ...pairs(0, 2)], { stiffness: 2e3 });
  const hook = world.addTarget({ position: [0, 0, 0] })!;
  world.attach(set, Array.from({ length: N }, (_, i) => i), hook, { stiffness: 'pin' });
  return { world, set };
}

/** Surface distance from a particle centre to the proxy at z (negative inside), and whether it is in the proxy's middle band. */
function proxyGap(shape: 'capsule' | 'box', p: ArrayLike<number>, i: number, z: number): { gap: number; middle: boolean } {
  const x = p[3 * i];
  const y = p[3 * i + 1];
  const pz = p[3 * i + 2];
  if (shape === 'capsule') {
    const cx = Math.max(-HALF, Math.min(HALF, x));
    return { gap: Math.hypot(x - cx, y - Y0, pz - z) - RC, middle: Math.abs(x) < HALF && Math.abs(y - Y0) < (RC + R) / 2 };
  }
  const q = [Math.abs(x) - BOX_HALF_X, Math.abs(y - Y0) - RC, Math.abs(pz - z) - RC];
  const gap = Math.hypot(Math.max(q[0], 0), Math.max(q[1], 0), Math.max(q[2], 0)) + Math.min(Math.max(...q), 0);
  return { gap, middle: Math.abs(x) < BOX_HALF_X && Math.abs(y - Y0) < RC / 2 };
}

/**
 * Sweep a fixed proxy (moved by moveTo, one step a frame) along +z through the settled sheet at y = 1, from
 * z = -0.25 less `phase` of a step to 0.1 past the sheet, then hold it 10 steps. Crossed: particles whose
 * centre went from in front of the proxy to behind it within its middle band (through it, not around it).
 * Depth: the most any free particle's centre was inside the proxy's surface plus its radius while the
 * proxy moved; hold: the same over the 10 steps after it stopped at once, with the sheet stretched over it.
 */
async function sweep(device: GPUDevice, shape: 'capsule' | 'box', v: number, dt: number, s: number, phase = 0, driven = false): Promise<Sweep> {
  const { world, set } = await hangingSheet(device, dt, s);
  try {
    const z0 = -0.25 - phase * v * dt;
    const rotation: [number, number, number, number] = [0, 0, Math.SQRT1_2, Math.SQRT1_2];
    const proxy = shape === 'capsule'
      ? world.addCapsule({ radius: RC, halfLength: HALF, position: [0, Y0, z0], rotation, fixed: true })!
      : world.addBox({ size: [2 * BOX_HALF_X, 2 * RC, 2 * RC], position: [0, Y0, z0], fixed: true })!;
    // Or carried by a kinematic target, as a bone's proxy is (Target.drive)
    const bone = driven ? world.addTarget({ position: [0, Y0, z0], rotation })! : null;
    bone?.drive(proxy);
    for (let k = 0; k < Math.round(0.5 / dt); k++) world.update(dt);
    const n = Math.ceil((0.1 - z0) / (v * dt));
    const crossed = new Set<number>();
    let depth = -Infinity;
    let hold = -Infinity;
    let finite = true;
    let before: Float32Array | null = null;
    let zBefore = z0;
    for (let k = 1; k <= n + 10; k++) {
      const z = z0 + v * dt * Math.min(k, n);
      if (bone) bone.set({ position: [0, Y0, z], rotation });
      else proxy.moveTo([0, Y0, z]);
      world.update(dt);
      await world.read();
      const p = set.positions;
      for (let i = N; i < N * N; i++) {
        if (!Number.isFinite(p[3 * i] + p[3 * i + 1] + p[3 * i + 2])) finite = false;
        const now = proxyGap(shape, p, i, z);
        if (k <= n) depth = Math.max(depth, R - now.gap);
        else hold = Math.max(hold, R - now.gap);
        if (before && now.middle && proxyGap(shape, before, i, zBefore).middle && before[3 * i + 2] > zBefore && p[3 * i + 2] < z) crossed.add(i);
      }
      before = p;
      zBefore = z;
    }
    return { crossed: crossed.size, depth, hold, finite };
  } finally {
    world.destroy();
  }
}

const PHASES = [0, 0.25, 0.5, 0.75];

/** The worst of `PHASES` sweeps. */
async function worst(device: GPUDevice, shape: 'capsule' | 'box', v: number, dt: number, s: number, phases = PHASES): Promise<Sweep> {
  const out: Sweep = { crossed: 0, depth: -Infinity, hold: -Infinity, finite: true };
  for (const phase of phases) {
    const r = await sweep(device, shape, v, dt, s, phase);
    out.crossed = Math.max(out.crossed, r.crossed);
    out.depth = Math.max(out.depth, r.depth);
    out.hold = Math.max(out.hold, r.hold);
    out.finite &&= r.finite;
  }
  return out;
}

const log = (shape: string, v: number, dt: number, s: number, r: Sweep) => console.log(`${shape} at ${v} m/s, dt 1/${Math.round(1 / dt)}, s ${s.toFixed(4)} m: ${r.crossed} crossed, depth ${r.depth.toFixed(4)} m moving, ${r.hold.toFixed(4)} m held`);

gpuTest('without particleContactDistance, a capsule and a box at 1 to 6 m/s push sheet particles in by v·dt and pass through them above (r_c + r_p)/dt', async (device) => {
  const dt = 1 / 60;
  for (const shape of ['capsule', 'box'] as const) {
    for (const v of [1, 2, 4, 6]) {
      const r = await worst(device, shape, v, dt, 0, [0, 0.5]);
      log(shape, v, dt, 0, r);
      assert.ok(r.finite);
      // The design's §3.4: depth up to the motion a step; through the proxy once that passes r_c + r_p (0.05 m, 3 m/s)
      if (v <= 2) {
        assert.equal(r.crossed, 0, `${shape} at ${v} m/s`);
        assert.ok(r.depth > MARGIN + 0.005, `${shape} at ${v} m/s: pushed in ${r.depth}`);
      } else {
        assert.ok(r.crossed > 0, `${shape} at ${v} m/s: tunnels`);
      }
    }
  }
});

gpuTest('with particleContactDistance = v·dt, no sheet particle crosses a capsule or a box up to 12 m/s at 1/60 and 24 m/s at 1/120, and none is deeper than the margin plus 5 mm', async (device) => {
  for (const [dt, speeds] of [[1 / 60, [3, 6, 12]], [1 / 120, [8, 24]]] as const) {
    for (const shape of ['capsule', 'box'] as const) {
      for (const v of speeds) {
        const r = await worst(device, shape, v, dt, v * dt);
        log(shape, v, dt, v * dt, r);
        assert.ok(r.finite);
        // The design's case 6 bounds, while the proxy moves
        assert.equal(r.crossed, 0, `${shape} at ${v} m/s, dt ${dt}`);
        assert.ok(r.depth <= MARGIN + 0.005, `${shape} at ${v} m/s, dt ${dt}: depth ${r.depth}`);
        // After an instant stop the stretched sheet presses on the proxy's edges as a resting load (11 mm on the
        // box at 0.5 m/s without the option): its centres stay outside the proxy (the design gave no bound here)
        assert.ok(r.hold < MARGIN + R, `${shape} at ${v} m/s, dt ${dt}: held ${r.hold}`);
      }
    }
  }
});

gpuTest('a capsule carried by a kinematic target (a bone) at 12 m/s crosses no particle with particleContactDistance = v·dt', async (device) => {
  const dt = 1 / 60;
  for (const s of [0, 0.2]) {
    const r = { crossed: 0, depth: -Infinity };
    for (const phase of PHASES) {
      const one = await sweep(device, 'capsule', 12, dt, s, phase, true);
      r.crossed = Math.max(r.crossed, one.crossed);
      r.depth = Math.max(r.depth, one.depth);
    }
    console.log(`target-driven capsule at 12 m/s, s ${s}: ${r.crossed} crossed, depth ${r.depth.toFixed(4)} m moving`);
    if (s === 0) assert.ok(r.crossed > 0);
    else {
      assert.equal(r.crossed, 0);
      assert.ok(r.depth <= MARGIN + 0.005, `depth ${r.depth}`);
    }
  }
});

gpuTest('a fixed particleContactDistance s holds up to (s + r_c + r_p)/dt and no further', async (device) => {
  const dt = 1 / 60;
  const s = 0.05;
  // (s + r_c + r_p)/dt = 6 m/s: below it a particle is either reached by a contact or not passed
  for (const shape of ['capsule', 'box'] as const) {
    const held = await worst(device, shape, 5, dt, s);
    const past = await worst(device, shape, 9, dt, s);
    log(shape, 5, dt, s, held);
    log(shape, 9, dt, s, past);
    assert.equal(held.crossed, 0, `${shape} at 5 m/s`);
    assert.ok(past.crossed > 0, `${shape} at 9 m/s crosses at some phase`);
  }
});

// --- Contacts that touch are unchanged by the option (the capsule tests' cases 3 and 4; reference z-up, g = 10) --

const at = (ps: Float32Array, k: number) => [ps[k * BODY_FLOATS + B_POS], ps[k * BODY_FLOATS + B_POS + 1], ps[k * BODY_FLOATS + B_POS + 2]];

gpuTest('with particleContactDistance on, particles rest on a fixed capsule\'s side and cap and on a box at their radius plus its less the margin', async (device) => {
  const r = 0.05;
  const R0 = 0.3;
  const cases = [['capsule side', R0], ['capsule cap', 0.5 + R0], ['box top', 0.25]] as const;
  for (const [name, top] of cases) {
    for (const s of [0, 0.05, 0.2]) {
      const ref = new Solver();
      if (name === 'box top') new Rigid(ref, [1, 1, 0.5], 0, 0.5, [0, 0, 0]);
      else new Capsule(ref, R0, 0.5, 0, 0.5, [0, 0, 0], name === 'capsule side' ? [0, 0, Math.SQRT1_2, Math.SQRT1_2] : [Math.SQRT1_2, 0, 0, Math.SQRT1_2]);
      new Particle(ref, 1, r, [0, 0, top + r + 0.2]);
      const gpu = new GpuSolver3D(device, ref);
      gpu.params.particleContactDistance = s;
      try {
        for (let k = 0; k < 900; k++) gpu.step();
        const z = at(await gpu.readParticles(), 0)[2];
        const error = z - (top + r - MARGIN);
        console.log(`particle on a ${name}, s ${s}: error ${error.toExponential(2)} m`);
        // The capsule test's bound (case 3): 2e-5 m after 15 s
        assert.ok(Math.abs(error) < 2e-5, `${name}, s ${s}: ${z}`);
        assert.equal(gpu.hasSpeculativeParticles, s > 0);
      } finally {
        gpu.destroy();
      }
    }
  }
});

gpuTest('with particleContactDistance on, a particle sliding along a fixed capsule\'s top line decelerates at μg', async (device) => {
  const G = 10;
  for (const mu of [0.1, 0.3, 0.6]) {
    const ref = new Solver();
    new Capsule(ref, 0.3, 20, 0, mu, [0, 0, 0], [0, 0, -Math.SQRT1_2, Math.SQRT1_2]);
    new Particle(ref, 1, 0.1, [-15, 0, 0.3 + 0.1 - MARGIN], [4, 0, 0], mu);
    const gpu = new GpuSolver3D(device, ref);
    gpu.params.particleContactDistance = 0.1;
    try {
      const pts: number[][] = [];
      for (let k = 1; k <= 90; k++) {
        gpu.step();
        const v = (await gpu.readParticles())[B_VEL];
        if (v > 0.3 && v < 3.9) pts.push([k / 60, v]);
      }
      const n = pts.length;
      const sx = pts.reduce((a, q) => a + q[0], 0);
      const sy = pts.reduce((a, q) => a + q[1], 0);
      const sxx = pts.reduce((a, q) => a + q[0] * q[0], 0);
      const sxy = pts.reduce((a, q) => a + q[0] * q[1], 0);
      const rel = -(n * sxy - sx * sy) / (n * sxx - sx * sx) / (mu * G) - 1;
      console.log(`along a capsule with s 0.1, μ ${mu}: deceleration relative error ${rel.toExponential(2)}`);
      // The capsule test's bound (case 4)
      assert.ok(n > 10 && Math.abs(rel) < 1e-3, `μ ${mu}: ${rel}`);
    } finally {
      gpu.destroy();
    }
  }
});

// --- Open contacts: their stored gap, and no force at a distance --------------------------------------------

gpuTest('a contact opened within particleContactDistance stores (gap + margin)/(1 − α) and pushes nothing', async (device) => {
  // Particles 1, 2 and 3 cm from a fixed capsule's surface and a fixed box's face, no gravity, s = 5 cm
  const ref = new Solver();
  new Capsule(ref, 0.3, 0.5, 0, 0.5, [0, 0, 0], [0, 0, Math.SQRT1_2, Math.SQRT1_2]);
  new Rigid(ref, [1, 1, 1], 0, 0.5, [3, 0, 0]);
  const gaps = [0.01, 0.02, 0.03];
  const r = 0.05;
  for (const g of gaps) new Particle(ref, 1, r, [0, 0, 0.3 + r + g]);
  for (const g of gaps) new Particle(ref, 1, r, [3, 0, 0.5 + r + g]);
  new Particle(ref, 1, r, [0, 0, 0.3 + r + 0.06]);
  const gpu = new GpuSolver3D(device, ref);
  gpu.params.gravity = 0;
  gpu.params.particleContactDistance = 0.05;
  try {
    gpu.step();
    // The raw records (readContactList does not return c0): per pair a, b, first contact, count
    const { manifolds, contacts: points } = await gpu.readCounters();
    const parity = 1 - (gpu as Any).storage.parity;
    const read = (buffer: GPUBuffer, bytes: number): Promise<ArrayBuffer> => (gpu as Any).read(buffer, bytes);
    const mw = new Uint32Array(await read((gpu as Any).storage.manifoldBuffers[parity], manifolds * MANIFOLD_WORDS * 4));
    const cw = await read((gpu as Any).storage.contactBuffers[parity], points * CONTACT_WORDS * 4);
    const raw = new Float32Array(cw);
    const keys = new Uint32Array(cw);
    const first = new Map<number, number>();
    for (let m = 0; m < manifolds; m++) if ((mw[m * MANIFOLD_WORDS + 3] & 15) === 1) first.set(mw[m * MANIFOLD_WORDS], mw[m * MANIFOLD_WORDS + 2]);
    const ps = await gpu.readParticles();
    let worstC = 0;
    for (let k = 0; k < 6; k++) {
      const c = first.get(gpu.particleBase + k);
      assert.ok(c !== undefined, `particle ${k} has one speculative contact`);
      // (The dual may set the stick bit on an open contact at rest; a sphere's anchors are never kept)
      assert.equal((keys[c * CONTACT_WORDS + K_RA + 3] >>> 24) & 0x7f, 3, 'a sphere feature');
      const c0x = raw[c * CONTACT_WORDS + K_RB + 3];
      const C = c0x * (1 - Math.fround(gpu.params.alpha));
      worstC = Math.max(worstC, Math.abs(C - (gaps[k % 3] + MARGIN)));
      const lam = raw.subarray(c * CONTACT_WORDS + K_LAM, c * CONTACT_WORDS + K_LAM + 3);
      assert.ok(lam.every((l) => l === 0), `no force on particle ${k}: ${lam}`);
      // Still where it was: nothing pushed it
      const p = at(ps, k);
      assert.ok(Math.abs(p[2] - (k < 3 ? 0.3 : 0.5) - r - gaps[k % 3]) < 1e-6, `particle ${k} at ${p}`);
    }
    console.log(`open contacts: C = c0x(1 - α) within ${worstC.toExponential(2)} m of gap + margin`);
    // f32 round-off of positions near 0.4 m (ulp 3e-8) over 1 − α = 0.01: 1e-5 m (stated before measuring)
    assert.ok(worstC < 1e-5, `C ${worstC}`);
    // A particle 6 cm away (beyond s) gets none
    assert.ok(!first.has(gpu.particleBase + 6) && manifolds === 6, `${manifolds} pairs`);
  } finally {
    gpu.destroy();
  }
});

gpuTest('a hanging sheet that a kinematic capsule passes 2 cm away, inside particleContactDistance, moves as it does without the option', async (device) => {
  const dt = 1 / 60;
  const runs: Float32Array[][] = [];
  const speeds: number[] = [];
  for (const s of [0, 0.05, 0.2]) {
    const { world, set } = await hangingSheet(device, dt, s);
    try {
      // Along x, beside the sheet: its surface 2 cm from the particles' surfaces (centres at z = 0)
      const zc = -(RC + R + 0.02);
      const capsule: Body = world.addCapsule({ radius: RC, halfLength: 0.1, position: [-0.6, Y0, zc], rotation: [0, 0, Math.SQRT1_2, Math.SQRT1_2], fixed: true })!;
      for (let k = 0; k < 30; k++) world.update(dt);
      const frames: Float32Array[] = [];
      let fastest = 0;
      for (let k = 1; k <= 40; k++) {
        capsule.moveTo([-0.6 + 0.03 * k, Y0, zc]);
        world.update(dt);
        await world.read();
        frames.push(set.positions);
        const vel = set.velocities;
        for (let i = N; i < N * N; i++) fastest = Math.max(fastest, Math.hypot(vel[3 * i], vel[3 * i + 1], vel[3 * i + 2]));
      }
      runs.push(frames);
      speeds.push(fastest);
    } finally {
      world.destroy();
    }
  }
  for (const [k, s] of [[1, 0.05], [2, 0.2]] as const) {
    let moved = 0;
    for (let f = 0; f < runs[0].length; f++) for (let i = 0; i < 3 * N * N; i++) moved = Math.max(moved, Math.abs(runs[k][f][i] - runs[0][f][i]));
    console.log(`capsule 2 cm past a hanging sheet at 1.8 m/s, s ${s}: positions within ${moved.toExponential(2)} m of s = 0; fastest particle ${speeds[k].toExponential(2)} m/s (s = 0: ${speeds[0].toExponential(2)})`);
    // Stated before measuring: 0.1 mm, and no particle faster than without the option (plus f32 noise)
    assert.ok(moved < 1e-4, `s ${s}: ${moved}`);
    assert.ok(speeds[k] <= speeds[0] + 1e-4, `s ${s}: ${speeds[k]} against ${speeds[0]}`);
  }
});

gpuTest('the speculative variants compile and run with hulls, capsules, the box witness and native sensors', async (device) => {
  const world = await World.create({ device, maxBodies: 16, maxParticles: 64, particleContactDistance: 0.05 });
  try {
    world.addBox({ size: [4, 1, 4], position: [0, -0.5, 0], fixed: true });
    world.addCapsule({ radius: 0.1, halfLength: 0.2, position: [0, 0.5, 0], fixed: true });
    world.addSphere({ radius: 0.1, position: [1, 0.5, 0], fixed: true });
    world.addBox({ size: [0.3, 0.3, 0.3], position: [-1, 0.5, 0] });
    world.addBox({ size: [0.5, 0.5, 0.5], position: [1, 1.5, 1], fixed: true, sensor: true });
    const positions: number[] = [];
    for (let i = 0; i < 40; i++) positions.push(-1 + (i % 10) * 0.2, 0.75 + Math.floor(i / 10) * 0.25, 0.2 * Math.floor(i / 20));
    const set = world.addParticles({ positions, radius: 0.02 })!;
    for (let k = 0; k < 10; k++) world.step();
    world.solver.params.deepestBoxWitness = true;
    for (let k = 0; k < 10; k++) world.step();
    await world.read();
    assert.ok(set.positions.every(Number.isFinite));
    assert.equal(world.solver.hasSpeculativeParticles, true);
  } finally {
    world.destroy();
  }
  // Native hulls (capsules and native hulls refuse each other): the hull variant, and the setter after create
  const hulls = await World.create({ device, maxBodies: 16, maxParticles: 16 });
  try {
    assert.equal(hulls.solver.hulls, true, 'this device binds nine storage buffers');
    const cube: number[] = [];
    for (const x of [-0.3, 0.3]) for (const y of [0, 0.4]) for (const z of [-0.3, 0.3]) cube.push(x, y, z);
    hulls.addHull({ points: cube, fixed: true });
    const set = hulls.addParticles({ positions: [0, 0.6, 0, 0.05, 0.7, 0], radius: 0.02 })!;
    hulls.step();
    assert.equal(hulls.solver.hasSpeculativeParticles, false);
    hulls.particleContactDistance = 0.1;
    for (let k = 0; k < 60; k++) hulls.step();
    await hulls.read();
    assert.equal(hulls.solver.hasSpeculativeParticles, true);
    assert.ok(set.positions.every(Number.isFinite));
    // On the hull's top face (0.4) within its radius (a run check; resting depth is not this test's subject)
    for (const y of [set.positions[1], set.positions[4]]) assert.ok(y > 0.4 && y < 0.42, `on the hull: ${y}`);
  } finally {
    hulls.destroy();
  }
});
