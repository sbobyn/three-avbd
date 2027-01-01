// Continuous collision, first slice (STE-3343 WC-12, docs/WORLD_COLLIDERS_DESIGN.md §5, src/avbd3d/gpu/wgsl-ccd.ts):
// World.create({ ccd: { minSpeed } }) gives fast dynamic bodies speculative contacts with fixed ones. Bounds were stated
// before this file's first run (after scratch runs of the same scenes while the variant was written):
//
// - Bullets (a 5 cm sphere, a 10 cm box, a capsule of radius 5 cm and half segment 10 cm) at 50, 100 and 200 m/s, dt
//   1/60, at three phases, into a fixed wall 2 cm thick (a box, 4 m × 4 m): with CCD none has its centre past the
//   wall's mid-plane at any step; no point deeper into the wall than the margin + 2 mm; the impact step ends with the
//   body no more than 2 mm short of the margin (a speculative contact stopping it early is the "stopped short" ghost
//   error); never moving away from the wall faster than 0.5 m/s (no bounce: AVBD has no restitution; after the first
//   run, measured only while its lowest point is more than 20 cm above the floor: a capsule left the wall at 0.29 m/s
//   and reached 0.74 m/s tumbling after it landed on the floor); at rest on the floor at 2 s (not held up by the wall:
//   its lowest point within 1 cm of the floor). Corrected after the first runs, the question being mid-air, not depth:
//   within 5 cm of the floor (a resting body sits the 1 cm margin into it by design: a sphere measured -10.03 mm; a
//   capsule that tumbled off the wall -14.9 mm, still recovering from its landing, as a capsule dropped 1.9 m is 33 mm
//   deep at 2 s without CCD and 9.9 mm with it), or still going down the wall, at least 2 cm in its last second: a
//   10 cm box at 50 m/s hung 1.87 m up the wall at 2 s, creeping down at 3.5 cm/s on two lower contacts that keep a
//   normal force, as the same box pushed into the wall at 3 m/s without CCD does (4.9 cm/s; at 1 m/s it falls): the
//   solver's wall friction after a firm impact. A capsule at 50 m/s crept the same way at 7.8 cm/s; without CCD
//   capsules pass the wall from 5 m/s, so that case has no control (with CCD at 5 and 7 m/s they fall). Without CCD
//   each one passes.
// - Bullets at 30° and 60° (tilted boxes and capsules, no spin): none crosses.
// - Misses past the wall's edge (clearances 1, 3 and 10 cm from the body's own extent; a box turned 45° too) at 50 and
//   200 m/s: deflected less than 0.5° and slowed less than 1% (the "deflected by a surface it would have missed" error).
// - Small fixed plates in the broadphase grid (the swept cell walk) at 10, 20 and 50 m/s: none crossed.
// - The STE-3702 pour (4,096 boxes of 0.12-0.2 m thrown into a closed room of six fixed boxes) at dt 1/60, where it
//   loses 100-109 without CCD. Since 2026-12-04 (STE-3702, lead-authorised) three runs with storage sized so that no
//   step is held, which makes each run the same every time: at most 5 lost a run on average, at most 10 in any run
//   (it was one run with default storage, at most 4 lost; see the test).
//
// - Since 2026-12-04 (STE-3746, the turn check after the solve, src/avbd3d/gpu/wgsl-ccd.ts makeCcdTurnWGSL), stated
//   before the check's first run: the tilted bullets above and the pour, each as its test here, in a World with
//   `exactSpin`, hold the same bounds (none crosses; no step overflows, at most 5 lost a run on average, 10 in any). On
//   main (1300009, M4 Max) they do not: the box at 50 m/s, 30°, tilt 0.7 crosses, and the pour loses 28, 22 and 31
//   (docs/FINDINGS.md 2026-12-04 "Exact spin in contact scenes").
//
// See ccd-rotation.gpu.test.ts for spinning bodies and ccd-convex.gpu.test.ts for hulls.
// Not covered here: two dynamic bodies, hull against hull, static
// meshes and heightfields. A World without `ccd` compiles nothing of it (the module pins elsewhere stay as they were).

import assert from 'node:assert/strict';
import { type Body, type Quat, type Vec3, World } from '../src/lib/index.ts';
import { random } from '../tests/helpers/meshes.ts';
import { perturbedGravity } from './chaotic-counts.ts';
import { gpuTest } from './device.ts';

type Kind = 'sphere' | 'box' | 'capsule';
const R = 0.05;
const HALF_SEGMENT = 0.1;
const TH = 0.01;
const MARGIN = 0.01;
const unit = (a: ArrayLike<number>): Vec3 => {
  const n = Math.hypot(a[0], a[1], a[2]);
  return [a[0] / n, a[1] / n, a[2] / n];
};
const axisAngle = (axis: ArrayLike<number>, a: number): Quat => {
  const u = unit(axis);
  return [u[0] * Math.sin(a / 2), u[1] * Math.sin(a / 2), u[2] * Math.sin(a / 2), Math.cos(a / 2)];
};
const rotate = (q: ArrayLike<number>, v: Vec3): Vec3 => {
  const [x, y, z, w] = [q[0], q[1], q[2], q[3]];
  const t = [2 * (y * v[2] - z * v[1]), 2 * (z * v[0] - x * v[2]), 2 * (x * v[1] - y * v[0])];
  return [v[0] + w * t[0] + (y * t[2] - z * t[1]), v[1] + w * t[1] + (z * t[0] - x * t[2]), v[2] + w * t[2] + (x * t[1] - y * t[0])];
};

/** The body's least coordinate along `axis` (0: x, 1: y). */
function lowest(kind: Kind, b: Body, axis: 0 | 1): number {
  const p = b.position;
  if (kind === 'sphere') return p[axis] - R;
  if (kind === 'capsule') {
    const a = rotate(b.rotation, [0, HALF_SEGMENT, 0]);
    return p[axis] - Math.abs(a[axis]) - R;
  }
  let m = Infinity;
  for (let k = 0; k < 8; k++) m = Math.min(m, p[axis] + rotate(b.rotation, [k & 1 ? R : -R, k & 2 ? R : -R, k & 4 ? R : -R])[axis]);
  return m;
}

/** The floor (top at y = 0) and a wall 2 cm thick across x = 0, 4 m × 4 m, standing on it. */
async function wallWorld(device: GPUDevice, ccd: boolean, maxBodies = 8, exactSpin = false, ccdRotation = false): Promise<World> {
  const world = await World.create({ device, maxBodies, ccdRotation, ...(ccd ? { ccd: { minSpeed: 2 } } : {}), ...(exactSpin ? { exactSpin: true } : {}) });
  world.addBox({ size: [40, 1, 40], position: [0, -0.5, 0], fixed: true });
  world.addBox({ size: [2 * TH, 4, 4], position: [0, 2, 0], fixed: true });
  return world;
}

function addShot(world: World, kind: Kind, position: Vec3, velocity: Vec3, rotation: Quat = [0, 0, 0, 1]): Body {
  if (kind === 'sphere') return world.addSphere({ radius: R, position, velocity })!;
  if (kind === 'box') return world.addBox({ size: [2 * R, 2 * R, 2 * R], position, rotation, velocity })!;
  return world.addCapsule({ radius: R, halfLength: HALF_SEGMENT, position, rotation, velocity })!;
}

gpuTest('ccd: a World without it compiles nothing; turned on, the variants compile at the next step and stay', async (device) => {
  const world = await World.create({ device, maxBodies: 4 });
  try {
    world.addBox({ size: [4, 1, 4], position: [0, -0.5, 0], fixed: true });
    world.addSphere({ radius: R, position: [0, 1, 0] });
    world.step();
    await world.read();
    assert.equal(world.ccd, null);
    assert.equal(world.solver.hasCcd, false);
    world.ccd = { minSpeed: 2 };
    assert.deepEqual(world.ccd, { minSpeed: 2 });
    assert.equal(world.solver.hasCcd, false, 'compiled at the next step, not on assignment');
    world.step();
    await world.read();
    assert.equal(world.solver.hasCcd, true);
    world.ccd = null;
    world.step();
    await world.read();
    assert.equal(world.ccd, null);
    assert.equal(world.solver.hasCcd, true, 'turned off, the variants stay compiled (the threshold is 0)');
    assert.throws(() => { world.ccd = { minSpeed: -1 }; }, RangeError);
    assert.throws(() => { world.ccd = { minSpeed: Number.NaN }; }, RangeError);
  } finally {
    world.destroy();
  }
});

gpuTest('ccd with particleMarginFraction: both variants compile together, and a fast box still stops on the floor', async (device) => {
  const warn = console.warn;
  console.warn = () => {};
  device.pushErrorScope('validation');
  const world = await World.create({ device, maxBodies: 8, maxParticles: 8, ccd: { minSpeed: 2 }, particleMarginFraction: 0.1 });
  try {
    world.addBox({ size: [4, 1, 4], position: [0, -0.5, 0], fixed: true });
    const box = world.addBox({ size: [2 * R, 2 * R, 2 * R], position: [0, 1, 0], velocity: [0, -100, 0] })!;
    world.addParticles({ positions: [1, 0.5, 0, 1.1, 0.5, 0], radius: 0.02 });
    world.addHull({ points: [0, 0, 0, 0.4, 0, 0, 0, 0.4, 0, 0, 0, 0.4], position: [-1, 0.5, 0] });
    for (let s = 0; s < 30; s++) world.step();
    await world.read();
    assert.equal(world.solver.hasCcd, true);
    assert.ok(box.position[1] > 0, `the box passed the floor: y ${box.position[1]}`);
  } finally {
    world.destroy();
    console.warn = warn;
  }
  assert.equal(await device.popErrorScope(), null, 'no validation error');
});

gpuTest('ccd: a snapshot restores only into a World with CCD on or off as saved, and continues bit for bit', async (device) => {
  const build = async (ccd: boolean) => {
    const world = await wallWorld(device, ccd, 16);
    const shots = [0, 1, 2].map((k) => addShot(world, (['sphere', 'box', 'capsule'] as Kind[])[k], [3 + k, 2, -1 + k], [-100, 0, 0]));
    return { world, shots };
  };
  const a = await build(true);
  const b = await build(false);
  const c = await build(true);
  try {
    for (let s = 0; s < 2; s++) a.world.step();
    const snapshot = World.decodeSnapshot(World.encodeSnapshot(await a.world.save()));
    // Saved on, restored into a World made without it: refused, nothing switched
    await assert.rejects(b.world.restore(snapshot), (e: Error) => e instanceof World.SnapshotError && /saved with ccd on and this World has it off/.test(e.message));
    assert.equal(b.world.ccd, null);
    // And the other way
    const off = World.decodeSnapshot(World.encodeSnapshot(await b.world.save()));
    await assert.rejects(c.world.restore(off), (e: Error) => e instanceof World.SnapshotError && /saved with ccd off and this World has it on/.test(e.message));
    await c.world.restore(snapshot);
    assert.deepEqual(c.world.ccd, { minSpeed: 2 });
    for (let s = 0; s < 40; s++) {
      a.world.step();
      c.world.step();
    }
    await a.world.read();
    await c.world.read();
    for (let k = 0; k < 3; k++) {
      assert.ok(a.shots[k].position[0] > 0, `shot ${k} crossed`);
      assert.deepEqual([...c.shots[k].position, ...c.shots[k].velocity], [...a.shots[k].position, ...a.shots[k].velocity], `shot ${k}`);
    }
  } finally {
    a.world.destroy();
    b.world.destroy();
    c.world.destroy();
  }
});

gpuTest('ccd: bullets at 50-200 m/s stop at a 2 cm wall without passing, stopping short, bouncing or sticking to it', async (device) => {
  const rows: string[] = [];
  const creeping: string[] = [];
  for (const kind of ['sphere', 'box', 'capsule'] as Kind[]) {
    for (const speed of [50, 100, 200]) {
      for (const phase of [0.1, 0.5, 0.9]) {
        for (const ccd of [false, true]) {
          const world = await wallWorld(device, ccd);
          try {
            const b = addShot(world, kind, [2 + phase * speed / 60, 2, 0], [-speed, 0, 0]);
            let crossed = false, deepest = -Infinity, outward = 0, impactGap = Number.NaN, heightAt1s = Number.NaN;
            for (let s = 0; s < 120; s++) {
              world.step();
              await world.read();
              const gap = lowest(kind, b, 0) - TH;
              if (b.position[0] < 0) crossed = true;
              if (s === 59) heightAt1s = lowest(kind, b, 1);
              deepest = Math.max(deepest, -gap);
              if (Number.isNaN(impactGap) && b.velocity[0] > -0.5 * speed) impactGap = gap;
              // (Away from the wall while still beside it: not the tumble after landing on the floor)
              if (!Number.isNaN(impactGap) && lowest(kind, b, 1) > 0.2) outward = Math.max(outward, b.velocity[0]);
            }
            const floorGap = lowest(kind, b, 1);
            const what = `${kind} at ${speed} m/s, phase ${phase}, ccd ${ccd ? 'on' : 'off'}`;
            if (!ccd) {
              assert.ok(crossed, `${what}: passes without CCD`);
              continue;
            }
            rows.push(`${kind} ${speed}/${phase}: deepest ${(1000 * deepest).toFixed(2)} mm, impact gap ${(1000 * impactGap).toFixed(2)} mm, outward ${outward.toFixed(3)} m/s, floor gap ${(1000 * floorGap).toFixed(1)} mm`);
            assert.ok(!crossed, `${what}: crossed`);
            assert.ok(deepest <= MARGIN + 0.002, `${what}: ${deepest} m into the wall`);
            assert.ok(impactGap <= -MARGIN + 0.002, `${what}: stopped ${impactGap + MARGIN} m short`);
            assert.ok(outward < 0.5, `${what}: away from the wall at ${outward} m/s`);
            // On the floor, or still going down the wall (see the header: some creep down it after the impact)
            const descent = heightAt1s - floorGap;
            if (Math.abs(floorGap) > 0.05) creeping.push(`${kind} ${speed}/${phase} ${(100 * descent).toFixed(1)} cm/s at ${floorGap.toFixed(2)} m`);
            assert.ok(Math.abs(floorGap) <= 0.05 || descent >= 0.02, `${what}: ${floorGap} m above the floor at 2 s, ${descent} m lower than at 1 s`);
          } finally {
            world.destroy();
          }
        }
      }
    }
  }
  console.log(`ccd bullets: ${rows.join('; ')}; creeping down the wall at 2 s: ${creeping.join(', ') || 'none'}`);
});

async function tiltedBullets(device: GPUDevice, exactSpin: boolean, ccdRotation = false): Promise<void> {
  const kinds: Kind[] = ccdRotation ? ['box'] : ['sphere', 'box', 'capsule'];
  for (const kind of kinds) {
    for (const speed of [50, 200]) {
      for (const angle of [30, 60]) {
        for (const tilt of [0.7, 1.3]) {
          const world = await wallWorld(device, true, 8, exactSpin, ccdRotation);
          try {
            const a = (angle * Math.PI) / 180;
            const b = addShot(world, kind, [1 + 0.37 * speed / 60 * Math.cos(a), 2, -0.9], [-speed * Math.cos(a), 0, speed * Math.sin(a)], axisAngle([0.6, 0.48, 0.64], tilt));
            let crossed = false;
            for (let s = 0; s < 60; s++) {
              world.step();
              await world.read();
              if (b.position[0] < 0 && Math.abs(b.position[2]) < 2) crossed = true;
            }
            assert.ok(!crossed, `${kind} at ${speed} m/s, ${angle}°, tilt ${tilt}${exactSpin ? ', exactSpin' : ''}: crossed`);
          } finally {
            world.destroy();
          }
        }
      }
    }
  }
}

gpuTest('ccd: tilted bullets at 30° and 60° do not cross the wall', (device) => tiltedBullets(device, false));

gpuTest('ccd: tilted bullets at 30° and 60° do not cross the wall with exactSpin (STE-3746, the turn check)', (device) => tiltedBullets(device, true));

gpuTest('rotational CCD retains the wall corner check after a tilted box starts spinning on impact', async device => {
  await tiltedBullets(device, false, true);
  await tiltedBullets(device, true, true);
});

gpuTest('ccd: bullets past the wall\'s edge are not deflected by it', async (device) => {
  let worst = 0, slowest = Infinity;
  const shots: [Kind, Quat, number][] = [['sphere', [0, 0, 0, 1], R], ['box', [0, 0, 0, 1], R], ['capsule', [0, 0, 0, 1], R], ['box', axisAngle([0, 1, 0], Math.PI / 4), R * Math.SQRT2]];
  for (const [kind, rotation, extent] of shots) {
    for (const speed of [50, 200]) {
      for (const clearance of [0.01, 0.03, 0.1]) {
        const world = await wallWorld(device, true);
        try {
          const b = addShot(world, kind, [2, 2, 2 + extent + clearance], [-speed, 0, 0], rotation);
          for (let s = 0; s < 6; s++) {
            world.step();
            await world.read();
            worst = Math.max(worst, (Math.atan2(Math.abs(b.velocity[2]), -b.velocity[0]) * 180) / Math.PI);
            slowest = Math.min(slowest, -b.velocity[0] / speed);
          }
        } finally {
          world.destroy();
        }
      }
    }
  }
  console.log(`ccd edge misses: largest deflection ${worst.toFixed(3)}°, least speed kept ${(100 * slowest).toFixed(2)}%`);
  assert.ok(worst < 0.5, `deflected ${worst}°`);
  assert.ok(slowest > 0.99, `slowed to ${slowest} of its speed`);
});

gpuTest('ccd: small fixed plates in the grid stop a sphere at 10-50 m/s (the swept cell walk)', async (device) => {
  for (const speed of [10, 20, 50]) {
    const world = await World.create({ device, maxBodies: 16, gravity: [0, 0, 0], ccd: { minSpeed: 2 } });
    try {
      world.addBox({ size: [40, 1, 40], position: [0, -0.5, 0], fixed: true });
      for (let k = 0; k < 4; k++) world.addBox({ size: [0.3, 0.3, 0.02], position: [k * 0.5 - 0.75, 1, 0], fixed: true });
      const b = world.addSphere({ radius: R, position: [0.25, 1, 1.2 + 0.43 * speed / 60], velocity: [0, 0, -speed] })!;
      let crossed = false;
      for (let s = 0; s < 30; s++) {
        world.step();
        await world.read();
        if (b.position[2] < 0) crossed = true;
      }
      assert.ok(!crossed, `${speed} m/s: crossed a plate`);
    } finally {
      world.destroy();
    }
  }
});

/**
 * The pour, run k: gravity scaled by 1 + (-1)^k k·1e-6 (./chaotic-counts.ts; k 0 unperturbed). Storage starts at 6 pairs,
 * 4 manifolds and 12 contacts a body slot (storage.perBody), past the pour's demand, so no step overflows and none is
 * held: a held step keeps the contact records that fitted, which depend on thread timing, so default storage
 * re-rolls the run every time (docs/FINDINGS.md 2026-12-04 "Two chaotic tests made deterministic").
 */
async function pourRun(device: GPUDevice, k: number, exactSpin = false, ccdRotation = false): Promise<{ lost: number; overflowSteps: number | null }> {
  const N = 4096, half = 4;
  const storage = { growth: 'adaptive' as const, perBody: { pairs: 6, manifolds: 4, contacts: 12 } };
  const world = await World.create({ device, maxBodies: N + 8, ccd: { minSpeed: 2 }, ccdRotation, storage, ...(k ? { gravity: perturbedGravity(k) } : {}), ...(exactSpin ? { exactSpin: true } : {}) });
  try {
    for (const a of [0, 1, 2]) for (const s of [-1, 1]) {
      const size: Vec3 = [2 * half + 2, 2 * half + 2, 2 * half + 2];
      size[a] = 1;
      const position: Vec3 = [0, 0, 0];
      position[a] = s * (half + 0.5);
      world.addBox({ size, position, fixed: true, friction: 0.4 });
    }
    const bodies: Body[] = [];
    const rand = random(37);
    // As small-fast-bodies.gpu.test.ts, at the World's default dt (1/60)
    for (let i = 0; i < N; i++) {
      const a = i % 16, j = Math.floor(i / 16) % 16, l = Math.floor(i / 256);
      const rotation = axisAngle([rand() - 0.5, rand() - 0.5, rand() - 0.5], Math.PI * rand());
      const position: Vec3 = [-1.9 + 0.25 * a + 0.02 * rand(), -1.9 + 0.36 * l, -1.9 + 0.25 * j + 0.02 * rand()];
      const velocity: Vec3 = [3 * (rand() - 0.5), -2, 3 * (rand() - 0.5)];
      bodies.push(world.addBox({ size: [0.12 + 0.08 * rand(), 0.12 + 0.08 * rand(), 0.12 + 0.08 * rand()], position, rotation, velocity, friction: 0.4 })!);
    }
    const lost = new Set<Body>();
    // 5 s, read every 10 steps
    for (let r = 1; r <= 30; r++) {
      for (let s = 0; s < 10; s++) world.step();
      await world.read();
      for (const b of bodies) if (!(Math.max(...b.position.map(Math.abs)) < half)) lost.add(b);
    }
    return { lost: lost.size, overflowSteps: (await world.readContactStorage()).overflowSteps };
  } finally {
    world.destroy();
  }
}

gpuTest('ccd: at dt 1/60 the pour of 4,096 boxes into a closed room, three runs: at most 5 lost a run on average, 10 in any', async (device) => {
  const runs = [];
  for (const k of [0, 1, 2]) runs.push(await pourRun(device, k));
  const lost = runs.map((r) => r.lost);
  const mean = lost.reduce((a, b) => a + b, 0) / runs.length;
  console.log(`ccd pour at dt 1/60, k = 0-2: ${lost.join(' ')} of 4096 lost (mean ${mean.toFixed(2)})`);
  // No step held, so each run is the same every time
  for (const [k, r] of runs.entries()) assert.equal(r.overflowSteps, 0, `run ${k}: a step overflowed storage`);
  // 2026-12-04, lead-authorised (STE-3702): replaces `lost.size <= 4` on one run with default storage, which held 15-16
  // steps of the pour and so varied from run to run: unperturbed, 180 runs lost 0-6 (median 1), 4 of them more than 4,
  // two of those 457 and 439 (storage that grew on another path: docs/FINDINGS.md, not covered here); k = 1-40, 0-6
  // (median 2), 2 above 4. Sized storage (as here), k = 1-40: 0-6, median 2, mean 2.48; k = 41-60 confirmed them
  // (0-5). On those 60 runs these bounds fail about once in 1,400 re-rolled trajectories and the old one in 9; a
  // single-run bound as safe (at most 7) catches every run losing 4 more one time in 4, these 96 times in 100.
  assert.ok(mean <= 5, `mean ${mean} lost`);
  assert.ok(Math.max(...lost) <= 10, `a run lost ${Math.max(...lost)}`);
});

async function exactSpinPour(device: GPUDevice, ccdRotation: boolean) {
  const runs = [];
  for (const k of [0, 1, 2]) runs.push(await pourRun(device, k, true, ccdRotation));
  const lost = runs.map((r) => r.lost);
  const mean = lost.reduce((a, b) => a + b, 0) / runs.length;
  console.log(`ccd pour at dt 1/60 with exactSpin${ccdRotation ? ' and ccdRotation' : ''}, k = 0-2: ${lost.join(' ')} of 4096 lost (mean ${mean.toFixed(2)})`);
  for (const [k, r] of runs.entries()) assert.equal(r.overflowSteps, 0, `run ${k}: a step overflowed storage`);
  assert.ok(mean <= 5, `mean ${mean} lost`);
  assert.ok(Math.max(...lost) <= 10, `a run lost ${Math.max(...lost)}`);
}

gpuTest('ccd: the pour with exactSpin, three runs: at most 5 lost a run on average, 10 in any (STE-3746, the turn check)',
  device => exactSpinPour(device, false));
gpuTest('rotational CCD holds the same 4,096-box pour bounds with exactSpin',
  device => exactSpinPour(device, true));
