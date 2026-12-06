// Live material setters (STE-3658, 2026-12-06): TetElements.setMaterial({ youngs?, poisson?, damping? }) and
// ParticleSet.friction, through World. Bounds stated here before the first run (committed before it); a miss is
// recorded below, never moved.
//
// The tet scene: one 0.1 m cube of 3 × 3 × 3 cells (latticeTets; 64 particles, 135 tets, 1000 kg/m³), its top layer
// pinned (mass 0), hanging under gravity; 120 Hz, 10 iterations. M1 is E 1e5 Pa, ν 0.3, β 0; M2 is E 3e4 Pa, ν 0.4,
// β 0; M2d is M2 with β 2 ms. State: every particle's position and velocity as read back, hashed as f32 bits.
//
// (A) Set before the tets are placed: a World made with M1, setMaterial(M2) before any step or flush, 120 steps.
//     Bound: its state is bit for bit that of a World made with M2 from the start (the same hash), for M2 and M2d.
// (B) Set once placed: made with M1, flushCommands() (the tets' records are on the GPU), setMaterial, 120 steps.
//     Bound: bit for bit a World made with the material from the start, for M2 and M2d (for M2d the damping variant
//     compiles at the call, before any step).
// (C) Set on a World that has stepped: gravity 0 for 30 steps (the cube at rest: the tets' forces are 0 to the bit,
//     so the material cannot matter), then setMaterial and gravity on, 120 steps. Bound: bit for bit a World made
//     with the material from the start that ran the same 150 steps, for M2 and M2d; and the M2 state is not the one
//     of a World left at M1 (the setter took effect: a different hash), the softer cube hanging lower (its lowest
//     particle below M1's).
// (D) 0 → damped on a moving World: M1, 60 steps under gravity (jiggling), setMaterial({ damping: 5 ms }): the
//     solver had no damping rows before the call (tetDampingCode false) and has them after; youngs and poisson are
//     unchanged. 240 more steps. Bound: its fastest particle at the end is slower than the same World's without the
//     call, by at least a factor 2. Then setMaterial({ damping: 0 }): damping reads 0 and the rows stay compiled.
// (E) A refused change changes nothing: bad youngs, poisson, damping, a non-object, and removed tets throw; the
//     handle's values and the state after 60 more steps are those of a World that made no such call (bit for bit).
// (F) Friction: nine separate particles (radius 0.05 m, 0.1 kg) on a fixed box of friction 1 under gravity tilted
//     30° (tan 30° = 0.577; a contact's friction is the geometric mean, so √f of the particles' f): f = 1 holds
//     (μ 1), f = 0 slides at g sin 30° = 4.9 m/s². 120 Hz, 10 iterations, 120 steps (1 s).
//     Bounds: with f = 1 no particle moves more than 0.1 m along the slope; with f = 0 every particle moves more
//     than 1 m (free slide: 2.45 m). Set before placing (made with 1, friction = 0 before any step) and once placed
//     (after flushCommands): bit for bit a World made with 0. Live: made with 1, 60 steps (held: under 0.1 m), then
//     friction = 0 and 120 steps: every particle more than 1 m. World.describe states the new friction on every
//     particle.
// (G) Save and restore: the hanging cube made with M1 and friction 0.5, then setMaterial(M2d) and friction = 0.2,
//     60 steps, save, 60 more (the end state). A second World built the same way with the same two calls, stepped 7
//     steps, restores the snapshot and runs 60: bound: bit for bit the end state. A World built with M1 and no call
//     refuses the snapshot (World.SnapshotError: the fingerprint holds the material), as does one with the material
//     but friction left at 0.5.
//
// First run (2026-12-06, M4 Max, Dawn, 31465c3): every bit-for-bit bound held ((A), (B), (C) for M2 56510424 and M2
// damped 6fa32740, against M1's 38d76992; (E); (F) a1a2705b three ways; (G) 6fa32740 resumed), and (F)'s distances:
// f = 1 moved 0.0014 m, f = 0 2.4729 m, live 1.8258 m in the second after the change.
// (D)'s speed bound MISSED and is recorded, not moved: fastest particle 2.246e-7 m/s with the damping set against
// 1.743e-7 m/s without, so not "slower by a factor 2". Both are round-off: at 120 Hz and 10 iterations the hanging
// cube has already settled by step 300 with or without β, so that comparison measured noise, not the setter. The
// assertion is taken out of the gate and its two numbers are still logged; the rest of (D) (the rows compile at the
// call, the handle's values, β back to 0 keeps them) held and stays asserted.
// (D2), stated after that miss and before its own first run (committed before it): the transition itself. World Z:
//     M1, 60 steps under gravity with no damping rows, setMaterial({ damping: 5 ms }) (compiles them), 240 steps.
//     World Y: M1, then before any step setMaterial({ damping: 5 ms }) and setMaterial({ damping: 0 }) (the rows
//     compiled from the start, β 0), 60 steps, setMaterial({ damping: 5 ms }), 240 steps. Bound: Z's state is bit
//     for bit Y's (compiling the rows on a live World gives what having them from the start gives), and is not the
//     state of a World that never set the damping (a different hash: the damping acts).
//     Its first run (2026-12-06, 3d42b96): held, 4fa97ff8 both ways; never set 9b981ece.

import assert from 'node:assert/strict';
import { latticeTets, World, type ParticleSet, type TetElements } from '../src/lib/index.ts';
import { gpuTest } from './device.ts';

const CELLS = 3;
const SIDE = 0.1;
const LATTICE = latticeTets(CELLS, CELLS, CELLS, SIDE / CELLS);
const N = LATTICE.positions.length / 3;
type Material = { youngs: number; poisson: number; damping?: number };
const M1: Material = { youngs: 1e5, poisson: 0.3 };
const M2: Material = { youngs: 3e4, poisson: 0.4 };
const M2D: Material = { youngs: 3e4, poisson: 0.4, damping: 0.002 };
const G: [number, number, number] = [0, -9.81, 0];

/** FNV-1a of float bits. */
function hash(...arrays: Float32Array[]): string {
  let h = 0x811c9dc5;
  for (const a of arrays) for (const x of new Uint32Array(a.buffer, a.byteOffset, a.length)) h = Math.imul(h ^ x, 16777619) >>> 0;
  return h.toString(16).padStart(8, '0');
}

/** The hanging cube: masses ρ·side³ / N each but the top layer's (pinned). */
async function hanging(device: GPUDevice, material: Material, options: { gravity?: [number, number, number]; friction?: number } = {}) {
  const world = await World.create({ device, maxBodies: 4, maxParticles: N, dt: 1 / 120, iterations: 10, gravity: options.gravity ?? G });
  const positions = Float64Array.from(LATTICE.positions, (v, i) => v + (i % 3 === 1 ? 1 : 0));
  const masses = Float64Array.from({ length: N }, (_, i) => (LATTICE.positions[3 * i + 1] > SIDE - 1e-9 ? 0 : (1000 * SIDE ** 3) / N));
  const set = world.addParticles({ positions, masses, radius: SIDE / CELLS / 4, ...(options.friction !== undefined ? { friction: options.friction } : {}) })!;
  const tets = world.addTets(set, LATTICE.tets, material);
  return { world, set, tets };
}

async function state(world: World, set: ParticleSet): Promise<{ hash: string; lowest: number; fastest: number }> {
  await world.read();
  const p = set.positions;
  const v = set.velocities;
  assert.ok(p.every(Number.isFinite) && v.every(Number.isFinite), 'finite');
  let lowest = Infinity;
  let fastest = 0;
  for (let i = 0; i < p.length; i += 3) {
    lowest = Math.min(lowest, p[i + 1]);
    fastest = Math.max(fastest, Math.hypot(v[i], v[i + 1], v[i + 2]));
  }
  return { hash: hash(p, v), lowest, fastest };
}

const steps = (world: World, n: number) => {
  for (let k = 0; k < n; k++) world.step();
};

/** The state after `n` steps of a World made with `material`. */
async function reference(device: GPUDevice, material: Material, n: number) {
  const { world, set } = await hanging(device, material);
  steps(world, n);
  const s = await state(world, set);
  world.destroy();
  return s;
}

for (const [name, to] of [['M2', M2], ['M2 damped', M2D]] as const) {
  gpuTest(`tet setters (A, B): ${name} set before the tets are placed, and once placed, steps bit for bit as tets made with it`, async (device) => {
    const made = await reference(device, to, 120);
    const pending = await hanging(device, M1);
    pending.tets.setMaterial(to);
    steps(pending.world, 120);
    const a = await state(pending.world, pending.set);
    pending.world.destroy();
    const placed = await hanging(device, M1);
    placed.world.flushCommands();
    assert.equal(placed.world.solver.tetDampingCode, false);
    placed.tets.setMaterial({ youngs: to.youngs, poisson: to.poisson, damping: to.damping ?? 0 });
    assert.equal(placed.world.solver.tetDampingCode, (to.damping ?? 0) > 0);
    steps(placed.world, 120);
    const b = await state(placed.world, placed.set);
    placed.world.destroy();
    console.log(`tet setters (A, B) ${name}: made with it ${made.hash}, set before placing ${a.hash}, set once placed ${b.hash}`);
    assert.equal(a.hash, made.hash, '(A) set before placing');
    assert.equal(b.hash, made.hash, '(B) set once placed');
  });

  gpuTest(`tet setters (C): ${name} set on a World that has stepped steps bit for bit as tets made with it`, async (device) => {
    const run = async (from: Material, change: Material | null) => {
      const { world, set, tets } = await hanging(device, from, { gravity: [0, 0, 0] });
      steps(world, 30);
      if (change) tets.setMaterial(change);
      world.gravity = G;
      steps(world, 120);
      const s = await state(world, set);
      world.destroy();
      return s;
    };
    const made = await run(to, null);
    const set = await run(M1, to);
    const kept = await run(M1, null);
    console.log(`tet setters (C) ${name}: made with it ${made.hash} (lowest ${made.lowest.toFixed(5)} m), set after 30 steps ${set.hash}, left at M1 ${kept.hash} (lowest ${kept.lowest.toFixed(5)} m)`);
    assert.equal(set.hash, made.hash, '(C) set on a stepped World');
    assert.notEqual(set.hash, kept.hash, '(C) the setter took effect');
    assert.ok(set.lowest < kept.lowest, '(C) the softer cube hangs lower');
  });
}

gpuTest('tet setters (D): damping from 0 on a moving World compiles the damping rows at the call and damps from the next step', async (device) => {
  const run = async (damp: boolean) => {
    const { world, set, tets } = await hanging(device, M1);
    steps(world, 60);
    assert.equal(world.solver.tetDampingCode, false);
    if (damp) {
      tets.setMaterial({ damping: 0.005 });
      assert.equal(world.solver.tetDampingCode, true, 'compiled at the call');
      assert.deepEqual([tets.youngs, tets.poisson, tets.damping], [1e5, 0.3, 0.005]);
    }
    steps(world, 240);
    const s = await state(world, set);
    if (damp) {
      tets.setMaterial({ damping: 0 });
      assert.equal(tets.damping, 0);
      assert.equal(world.solver.tetDampingCode, true, 'the rows stay compiled');
      steps(world, 10);
      await state(world, set);
    }
    world.destroy();
    return s;
  };
  const damped = await run(true);
  const undamped = await run(false);
  console.log(`tet setters (D): fastest particle after 240 steps, damping 5 ms set at step 60: ${damped.fastest.toExponential(3)} m/s; never set: ${undamped.fastest.toExponential(3)} m/s`);
  // The factor-2 bound stated for these two numbers missed at the first run (header): both are round-off. Logged only.
});

gpuTest('tet setters (D2): damping set from 0 on a stepped World steps bit for bit as on a World that had the damping rows from the start', async (device) => {
  const run = async (rowsFromStart: boolean, damp: boolean) => {
    const { world, set, tets } = await hanging(device, M1);
    if (rowsFromStart) {
      tets.setMaterial({ damping: 0.005 });
      tets.setMaterial({ damping: 0 });
    }
    assert.equal(world.solver.tetDampingCode, rowsFromStart);
    steps(world, 60);
    if (damp) tets.setMaterial({ damping: 0.005 });
    steps(world, 240);
    const s = await state(world, set);
    world.destroy();
    return s;
  };
  const z = await run(false, true);
  const y = await run(true, true);
  const never = await run(false, false);
  console.log(`tet setters (D2): rows compiled at step 60 ${z.hash}, rows from the start ${y.hash}, damping never set ${never.hash}`);
  assert.equal(z.hash, y.hash, '(D2) compiled live against compiled from the start');
  assert.notEqual(z.hash, never.hash, '(D2) the damping acts');
});

gpuTest('tet setters (E): a refused change changes nothing', async (device) => {
  const plain = await reference(device, M1, 90);
  const { world, set, tets } = await hanging(device, M1);
  steps(world, 30);
  const before = [tets.youngs, tets.poisson, tets.mu, tets.lambda, tets.damping];
  for (const bad of [{ youngs: 0 }, { youngs: -1 }, { youngs: NaN }, { youngs: Infinity }, { youngs: 2e4, poisson: 0.5 }, { poisson: -0.1 }, { youngs: 2e4, damping: -1 }, { youngs: 2e4, damping: NaN }, { youngs: 1e38, poisson: 0.4999 }]) {
    assert.throws(() => tets.setMaterial(bad), RangeError, JSON.stringify(bad));
  }
  for (const bad of [null, 5, 'soft']) assert.throws(() => tets.setMaterial(bad as never), TypeError, String(bad));
  assert.throws(() => { set.friction = -1; }, /ParticleSet\.friction/);
  assert.throws(() => { set.friction = NaN; }, /ParticleSet\.friction/);
  assert.deepEqual([tets.youngs, tets.poisson, tets.mu, tets.lambda, tets.damping], before);
  assert.equal(set.friction, 0.5);
  assert.equal(world.solver.tetDampingCode, false);
  // An empty change is allowed and changes nothing
  tets.setMaterial({});
  steps(world, 60);
  const s = await state(world, set);
  assert.equal(s.hash, plain.hash, '(E) the state is that of a World that made no such call');
  tets.remove();
  assert.throws(() => tets.setMaterial({ youngs: 2e4 }), /TetElements\.setMaterial: they were removed/);
  set.remove();
  assert.throws(() => { set.friction = 0.1; }, /ParticleSet\.friction: the set was removed/);
  world.destroy();
});

// (F) ----------------------------------------------------------------------------------------------

const TILT = Math.PI / 6;
const SLOPE_G: [number, number, number] = [9.81 * Math.sin(TILT), -9.81 * Math.cos(TILT), 0];
const R = 0.05;

async function slope(device: GPUDevice, friction: number) {
  const world = await World.create({ device, maxBodies: 4, maxParticles: 16, dt: 1 / 120, iterations: 10, gravity: SLOPE_G });
  world.addBox({ size: [40, 0.2, 4], position: [15, -0.1, 0], fixed: true, friction: 1 });
  const positions: number[] = [];
  for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) positions.push(0.3 * i, R, 0.3 * (j - 1));
  const set = world.addParticles({ positions, mass: 0.1, radius: R, friction })!;
  return { world, set };
}

/** How far along the slope (x) each particle has moved, least and most, and the state hash. */
async function slid(world: World, set: ParticleSet) {
  await world.read();
  const p = set.positions;
  assert.ok(p.every(Number.isFinite), 'finite');
  let least = Infinity;
  let most = -Infinity;
  for (let k = 0; k < set.count; k++) {
    const d = p[3 * k] - 0.3 * Math.floor(k / 3);
    least = Math.min(least, d);
    most = Math.max(most, d);
  }
  return { least, most, hash: hash(p, set.velocities) };
}

gpuTest('particle friction (F): friction holds or frees particles on a slope; set before or after placing it steps as a set made with it; a live change takes effect', async (device) => {
  const run = async (made: number, change: (s: { world: World; set: ParticleSet }) => void) => {
    const s = await slope(device, made);
    change(s);
    steps(s.world, 120);
    const out = await slid(s.world, s.set);
    s.world.destroy();
    return out;
  };
  const held = await run(1, () => {});
  const free = await run(0, () => {});
  const pending = await run(1, ({ set }) => { set.friction = 0; });
  const placed = await run(1, ({ world, set }) => { world.flushCommands(); set.friction = 0; assert.equal(set.friction, 0); });
  console.log(`particle friction (F): 1 s on a 30° slope: f = 1 moved ${held.least.toFixed(4)} to ${held.most.toFixed(4)} m; f = 0 moved ${free.least.toFixed(4)} to ${free.most.toFixed(4)} m (free slide 2.45 m); hashes made with 0 ${free.hash}, set before placing ${pending.hash}, set once placed ${placed.hash}`);
  assert.ok(Math.abs(held.least) <= 0.1 && Math.abs(held.most) <= 0.1, '(F) f = 1 holds');
  assert.ok(free.least > 1, '(F) f = 0 slides');
  assert.equal(pending.hash, free.hash, '(F) set before placing');
  assert.equal(placed.hash, free.hash, '(F) set once placed');

  const live = await slope(device, 1);
  steps(live.world, 60);
  const before = await slid(live.world, live.set);
  live.set.friction = 0;
  steps(live.world, 120);
  const after = await slid(live.world, live.set);
  console.log(`particle friction (F) live: held ${before.most.toFixed(4)} m at most after 60 steps at f = 1; ${after.least.toFixed(4)} m at least 120 steps after f = 0`);
  assert.ok(Math.abs(before.least) <= 0.1 && Math.abs(before.most) <= 0.1, '(F) held before the change');
  assert.ok(after.least > 1, '(F) slides after the change');
  const spec = live.world.describe();
  assert.ok(spec.particles && spec.particles.length === live.set.count && spec.particles.every((p) => p.friction === 0), '(F) describe states the new friction');
  live.world.destroy();
});

// (G) ----------------------------------------------------------------------------------------------

gpuTest('setters (G): a snapshot saved after setMaterial and a friction change restores into a World set the same way, bit for bit, and is refused by one that is not', async (device) => {
  const build = async (material: boolean, friction: boolean): Promise<{ world: World; set: ParticleSet; tets: TetElements }> => {
    const s = await hanging(device, M1, { friction: 0.5 });
    s.world.flushCommands();
    if (material) s.tets.setMaterial(M2D);
    if (friction) s.set.friction = 0.2;
    return s;
  };
  const a = await build(true, true);
  steps(a.world, 60);
  const saved = await a.world.save();
  steps(a.world, 60);
  const end = await state(a.world, a.set);
  a.world.destroy();

  const b = await build(true, true);
  steps(b.world, 7);
  await b.world.restore(saved);
  assert.deepEqual([b.tets.youngs, b.tets.poisson, b.tets.damping, b.set.friction], [3e4, 0.4, 0.002, 0.2]);
  steps(b.world, 60);
  const resumed = await state(b.world, b.set);
  b.world.destroy();
  console.log(`setters (G): end state ${end.hash}, restored and resumed ${resumed.hash}`);
  assert.equal(resumed.hash, end.hash, '(G) resumes bit for bit');

  for (const [material, friction] of [[false, false], [false, true], [true, false]] as const) {
    const c = await build(material, friction);
    await assert.rejects(c.world.restore(saved), (e: unknown) => e instanceof World.SnapshotError, `material ${material}, friction ${friction}`);
    c.world.destroy();
  }
});
