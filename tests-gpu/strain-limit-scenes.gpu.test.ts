// The strain limit (STE-3653, D3-2) in the existing cloth scenes, enabled from here only: the pages'
// defaults (examples/flag-pole-scene.ts, examples/cape-crowd-scene.ts) are unchanged. Each scene is
// built with World.addDistanceConstraints wrapped so that every call is split into its structural
// (warp and weft) elements, which get `strainLimit`, and the rest (shear and bend, unlimited: a 2%
// limit on a shear diagonal would hold shear to about 4°); without the limit the same split is made
// with strainLimit 0, so the two runs differ only in the limit. Per scene: everything finite, the
// scene's attachments, pins and contacts within the bounds of its own test (tests-gpu/flag-pole,
// tests-gpu/cape-crowd), no contact overflow, and the largest structural stretch with the limit below
// the stretch without it (both logged).
//   - flag pole: hard attachments to a sprung pole of rigid segments; a ball thrown at the flag; the
//     base swaying on its target;
//   - cape crowd: skinned collar pins, target-driven capsule and sphere proxies, particle–rigid
//     contacts: 16 walking figures and 4 running, at the page's dt 1/120;
//   - a cape on a moving target group: two targets (shoulders) carried round a circle at 2 m/s, the
//     cape's top row pinned to them at the middle and hard-attached at the ends, swept against a
//     fixed sphere.

import assert from 'node:assert/strict';
import { at, buildFlagPole, FLAG, type FlagPole, WORLD } from '../examples/flag-pole-scene.ts';
import { buildCrowd, CAPE, GAITS, type Gait, worldOptions } from '../examples/cape-crowd-scene.ts';
import { type Body, type ParticleSet, type Vec3, World } from '../src/lib/index.ts';
import { gpuTest } from './device.ts';

const EPS = 0.02;

/**
 * Make every later addDistanceConstraints(set, pairs, options) on `world` two calls: the structural
 * elements of an nx-wide grid (neighbours along a row or a column) with `strainLimit: limit`, then
 * the others as given. Pairs as [a, b] tuples (the scenes' form).
 */
function limitStructural(world: World, nx: number, limit: number): void {
  const add = world.addDistanceConstraints.bind(world) as (set: ParticleSet, pairs: [number, number][], options: object) => unknown;
  (world as unknown as { addDistanceConstraints: unknown }).addDistanceConstraints = (set: ParticleSet, pairs: [number, number][], options: object) => {
    const structural = (a: number, b: number) => Math.abs((a % nx) - (b % nx)) + Math.abs(Math.floor(a / nx) - Math.floor(b / nx)) === 1;
    const s = pairs.filter(([a, b]) => structural(a, b));
    const o = pairs.filter(([a, b]) => !structural(a, b));
    if (s.length) add(set, s, { ...options, strainLimit: limit });
    return o.length ? add(set, o, options) : undefined;
  };
}

const dist = (a: ArrayLike<number>, b: ArrayLike<number>) => Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);
const point = (p: ArrayLike<number>, i: number): Vec3 => [p[3 * i], p[3 * i + 1], p[3 * i + 2]];
function rotate(q: readonly number[], v: readonly number[]): Vec3 {
  const [x, y, z, w] = q;
  const tx = 2 * (y * v[2] - z * v[1]);
  const ty = 2 * (z * v[0] - x * v[2]);
  const tz = 2 * (x * v[1] - y * v[0]);
  return [v[0] + w * tx + (y * tz - z * ty), v[1] + w * ty + (z * tx - x * tz), v[2] + w * tz + (x * ty - y * tx)];
}
/** Largest structural stretch of an nx × ny grid at `spacing`, and whether every position is finite. */
function gridStretch(p: ArrayLike<number>, nx: number, ny: number, spacing: number, skip?: (i: number, j: number) => boolean): number {
  let worst = 0;
  for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) {
    if (skip?.(i, j)) continue;
    for (const [k, l] of [[i + 1, j], [i, j + 1]]) {
      if (k >= nx || l >= ny) continue;
      worst = Math.max(worst, dist(point(p, j * nx + i), point(p, l * nx + k)) / spacing - 1);
    }
  }
  return worst;
}
const finite = (...arrays: ArrayLike<number>[]) => arrays.every((a) => Array.prototype.every.call(a, Number.isFinite));
const pct = (x: number) => `${(100 * x).toFixed(1)}%`;

interface FlagWorst { attach: number; stretch: number; corner: number; ground: number }

/** The flag-pole scene for 300 frames, 1,200 steps at its dt 1/240 (600 at 1/120 until 2026-12-09) (tests-gpu/flag-pole.gpu.test.ts's run, reading every 5th frame), a ball thrown at the flag at 2 s, or the base swaying. */
async function flag(device: GPUDevice, limit: number, mode: 'ball' | 'sway'): Promise<FlagWorst & { overflow: number | null }> {
  const world = await World.create({ device, ...WORLD });
  limitStructural(world, FLAG.nx, limit);
  const scene: FlagPole = buildFlagPole(world);
  if (mode === 'sway') scene.setSway(true, 0);
  const worst: FlagWorst = { attach: 0, stretch: 0, corner: 0, ground: Infinity };
  const top = scene.pole[scene.pole.length - 1];
  for (let frame = 1; frame <= 300; frame++) {
    if (frame === 121 && mode === 'ball') {
      await world.read();
      const p = scene.flag.positions;
      const c: Vec3 = [0, 0, 0];
      for (let k = 0; k < p.length; k++) c[k % 3] += p[k] / (p.length / 3);
      assert.ok(scene.throwBall([c[0], c[1], c[2] + 3], c), 'a ball is thrown');
    }
    scene.frame(frame / 60);
    world.update(1 / 60);
    if (frame % 5) continue;
    await world.read();
    const p = scene.flag.positions;
    assert.ok(finite(p, scene.flag.velocities), `flag finite at frame ${frame}`);
    for (const b of [...scene.pole, ...scene.balls] as Body[]) assert.ok(finite(b.position, b.rotation), `bodies finite at frame ${frame}`);
    for (const { index, local } of scene.attachments) worst.attach = Math.max(worst.attach, dist(point(p, index), rotate(top.rotation, local).map((v, a) => v + top.position[a])));
    worst.stretch = Math.max(worst.stretch, gridStretch(p, FLAG.nx, FLAG.ny, FLAG.spacing, (i, j) => i === 0 && j === 0));
    worst.corner = Math.max(worst.corner, dist(point(p, at(0, 0)), point(p, at(1, 0))) / FLAG.spacing - 1, dist(point(p, at(0, 0)), point(p, at(0, 1))) / FLAG.spacing - 1);
    for (let k = 1; k < p.length; k += 3) worst.ground = Math.min(worst.ground, p[k] - (FLAG.radius - 0.01));
  }
  const { overflowSteps } = await world.readContactStorage();
  world.destroy();
  return { ...worst, overflow: overflowSteps };
}

gpuTest('strain limit in the flag-pole scene: attached, finite, no overflow, and less stretched than without the limit (ball at the flag; swaying base)', async (device) => {
  for (const mode of ['ball', 'sway'] as const) {
    const off = await flag(device, 0, mode);
    const on = await flag(device, EPS, mode);
    console.log(`flag pole (${mode}), structural stretch without → with a ${pct(EPS)} limit: ${pct(off.stretch)} → ${pct(on.stretch)} (at the top attachment ${pct(off.corner)} → ${pct(on.corner)}); attachment error ${off.attach.toExponential(2)} → ${on.attach.toExponential(2)} m; lowest particle ${off.ground.toFixed(3)} → ${on.ground.toFixed(3)} m above resting; overflow steps ${off.overflow} → ${on.overflow}`);
    // The flag-pole test's bounds (attachments within 2 cm, nothing 2 cm into the ground), and no overflow
    for (const r of [off, on]) {
      assert.ok(r.attach < 2e-2, `attachment error ${r.attach}`);
      assert.ok(r.ground > -2e-2, `into the ground ${r.ground}`);
      assert.equal(r.overflow, 0, 'contact overflow');
    }
    assert.ok(on.stretch < off.stretch, `the limit lowers the stretch: ${on.stretch} against ${off.stretch}`);
  }
});

interface CapeWorst { stretch: number; inside: number; lowest: number; bad: number }

/** `count` figures in `gait` for `frames` 60 Hz frames at the page's settings (dt 1/120), read every 5th frame. */
async function crowd(device: GPUDevice, limit: number, count: number, gait: Gait, frames: number): Promise<CapeWorst & { overflow: number | null; held: number | null }> {
  const world = await World.create({ device, ...worldOptions(count, gait) });
  limitStructural(world, CAPE.nx, limit);
  const c = buildCrowd(world, count, gait);
  const worst: CapeWorst = { stretch: 0, inside: 0, lowest: Infinity, bad: 0 };
  for (let frame = 1; frame <= frames; frame++) {
    c.frame(frame / 60);
    world.update(1 / 60);
    if (frame % 5) continue;
    await world.read();
    for (const f of c.figures) {
      const p = f.cape.positions;
      if (!finite(p, f.cape.velocities)) worst.bad++;
      worst.stretch = Math.max(worst.stretch, gridStretch(p, CAPE.nx, CAPE.ny, CAPE.spacing));
      for (let k = 1; k < p.length; k += 3) worst.lowest = Math.min(worst.lowest, p[k] - (CAPE.radius - 0.01));
      // Particle centres inside a proxy (the cape-crowd test's bound: none)
      for (const body of f.binding.proxies) {
        const r = body.size[0] / 2;
        const h = body.shape === 'sphere' ? 0 : body.size[1] / 2 - r;
        const axis = rotate(body.rotation, [0, h, 0]);
        for (let i = CAPE.nx; i < p.length / 3; i++) {
          const q = point(p, i);
          const d = q.map((v, a) => v - body.position[a] + axis[a]);
          const l2 = 4 * (axis[0] ** 2 + axis[1] ** 2 + axis[2] ** 2);
          const t = l2 > 0 ? Math.min(1, Math.max(0, (2 * (d[0] * axis[0] + d[1] * axis[1] + d[2] * axis[2])) / l2)) : 0;
          if (Math.hypot(d[0] - 2 * t * axis[0], d[1] - 2 * t * axis[1], d[2] - 2 * t * axis[2]) < r) worst.inside++;
        }
      }
    }
    for (const body of c.props) if (!finite(body.position, body.rotation, body.velocity)) worst.bad++;
  }
  assert.equal(world.error, null);
  const { overflowSteps, heldSteps } = await world.readContactStorage();
  world.destroy();
  return { ...worst, overflow: overflowSteps, held: heldSteps };
}

gpuTest('strain limit in the cape crowd (skinned pins, driven proxies, contacts): 16 walking and 4 running at dt 1/120, finite, no centre inside a proxy, no overflow, less stretched', async (device) => {
  for (const [name, count, gait, frames] of [['16 walking, 4 s', 16, GAITS.walk, 240], ['4 running, 2 s', 4, GAITS.run, 120]] as const) {
    const off = await crowd(device, 0, count, gait, frames);
    const on = await crowd(device, EPS, count, gait, frames);
    console.log(`cape crowd (${name}), structural stretch without → with a ${pct(EPS)} limit: ${pct(off.stretch)} → ${pct(on.stretch)}; centres inside a proxy ${off.inside} → ${on.inside}; lowest cape particle ${off.lowest.toFixed(3)} → ${on.lowest.toFixed(3)} m above resting; overflow/held steps ${off.overflow}/${off.held} → ${on.overflow}/${on.held}`);
    for (const r of [off, on]) {
      assert.equal(r.bad, 0, 'non-finite state');
      assert.equal(r.inside, 0, 'cape particle centres inside a proxy');
      assert.ok(r.lowest > -0.02, `a cape particle ${r.lowest} m into the ground`);
      assert.equal(r.overflow, 0, 'contact overflow');
      assert.equal(r.held, 0, 'held steps');
    }
    assert.ok(on.stretch < off.stretch, `the limit lowers the stretch: ${on.stretch} against ${off.stretch}`);
  }
});

/** A 10 × 16 cape (the crowd's) under two targets carried round a 1 m circle at 2 m/s for 4 s, past a fixed sphere. */
async function carried(device: GPUDevice, limit: number) {
  const { nx, ny, spacing } = CAPE;
  const world = await World.create({ device, maxBodies: 8, maxParticles: nx * ny, maxTargets: 2, dt: 1 / 120, iterations: 10 });
  limitStructural(world, nx, limit);
  world.addBox({ size: [10, 1, 10], position: [0, -0.5, 0], fixed: true });
  const sphere = world.addSphere({ radius: 0.3, position: [0, 1.4, -1.1], fixed: true, friction: 0.4 })!;
  const R = 1;
  const width = (nx - 1) * spacing;
  /** The shoulders' poses at time t: on the circle, facing along it (the cape trails behind, outside). */
  const poses = (t: number) => {
    const a = 2 * t; // 2 rad/s at 1 m: 2 m/s
    const c = [R * Math.cos(a), 2, R * Math.sin(a)];
    const tangent = [-Math.sin(a), 0, Math.cos(a)];
    const half = Math.sin(-a / 2);
    const q = [0, half, 0, Math.cos(-a / 2)];
    return [-1, 1].flatMap((s) => [c[0] + (s * width * tangent[0]) / 2, c[1], c[2] + (s * width * tangent[2]) / 2, ...q]);
  };
  const group = world.addTargets(2, poses(0))!;
  const start = poses(0);
  const positions: number[] = [];
  for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) {
    const s = i / (nx - 1);
    positions.push(start[0] + s * (start[7] - start[0]), 2 - j * spacing, start[2] + s * (start[9] - start[2]));
  }
  const cape = world.addParticles({ positions, mass: CAPE.mass, radius: CAPE.radius, friction: CAPE.friction })!;
  const pairs = (di: number, dj: number) => {
    const out: [number, number][] = [];
    for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) if (i + di >= 0 && i + di < nx && j + dj < ny) out.push([j * nx + i, (j + dj) * nx + i + di]);
    return out;
  };
  world.addDistanceConstraints(cape, [...pairs(1, 0), ...pairs(0, 1), ...pairs(1, 1), ...pairs(-1, 1)], { stiffness: CAPE.stiffness });
  world.addDistanceConstraints(cape, [...pairs(2, 0), ...pairs(0, 2)], { stiffness: CAPE.bend });
  // The top row's middle pinned to the nearer shoulder; its two ends hard-attached
  const middle = Array.from({ length: nx - 2 }, (_, k) => k + 1);
  world.attach(cape, middle.filter((i) => i < nx / 2), group.target(0), { stiffness: 'pin' });
  world.attach(cape, middle.filter((i) => i >= nx / 2), group.target(1), { stiffness: 'pin' });
  const ends = [world.attach(cape, 0, group.target(0)), world.attach(cape, nx - 1, group.target(1))];
  const locals = [0, nx - 1].map((i, k) => {
    // Where the end sits in its target's frame (attach's default: where it is now)
    const p = point(positions, i);
    return rotate([0, 0, 0, 1], [p[0] - start[7 * k], p[1] - start[7 * k + 1], p[2] - start[7 * k + 2]]);
  });
  let stretch = 0;
  let attach = 0;
  let pin = 0;
  let near = Infinity;
  for (let frame = 1; frame <= 240; frame++) {
    group.setPoses(poses(frame / 60));
    world.update(1 / 60);
    if (frame % 2) continue;
    await world.read();
    const p = cape.positions;
    assert.ok(finite(p, cape.velocities), `cape finite at frame ${frame}`);
    stretch = Math.max(stretch, gridStretch(p, nx, ny, spacing));
    const now = poses(frame / 60);
    const q = now.slice(3, 7);
    [0, nx - 1].forEach((i, k) => {
      const anchor = rotate(q, locals[k]).map((v, a) => v + now[7 * k + a]);
      attach = Math.max(attach, dist(point(p, i), anchor));
    });
    for (const i of middle) {
      const k = i < nx / 2 ? 0 : 1;
      const p0 = point(positions, i);
      const local = [p0[0] - start[7 * k], p0[1] - start[7 * k + 1], p0[2] - start[7 * k + 2]];
      const anchor = rotate(q, local).map((v, a) => v + now[7 * k + a]);
      pin = Math.max(pin, dist(point(p, i), anchor));
    }
    for (let i = 0; i < nx * ny; i++) near = Math.min(near, dist(point(p, i), sphere.position) - 0.3);
  }
  const { overflowSteps } = await world.readContactStorage();
  assert.ok(ends.every(Boolean));
  world.destroy();
  return { stretch, attach, pin, near, overflow: overflowSteps };
}

gpuTest('strain limit on a cape carried by a moving target group (pins and hard attachments), swept against a sphere: finite, pinned, attached, no overflow, less stretched', async (device) => {
  const off = await carried(device, 0);
  const on = await carried(device, EPS);
  console.log(`cape on a target group, structural stretch without → with a ${pct(EPS)} limit: ${pct(off.stretch)} → ${pct(on.stretch)}; pins off their targets ${off.pin.toExponential(2)} → ${on.pin.toExponential(2)} m; hard attachments ${off.attach.toExponential(2)} → ${on.attach.toExponential(2)} m; closest centre to the sphere's surface ${off.near.toFixed(4)} → ${on.near.toFixed(4)} m; overflow steps ${off.overflow} → ${on.overflow}`);
  for (const r of [off, on]) {
    // Pins lie on their targets at each step's end (f32 poses 1 m out: 1e-5); a hard attachment to a
    // moving target trails it about a centimetre at π m/s (World.attach): 2 cm at 2 m/s
    assert.ok(r.pin < 1e-5, `pins ${r.pin} m off their targets`);
    assert.ok(r.attach < 2e-2, `hard attachments ${r.attach} m off their targets`);
    assert.ok(r.near < 0.05, `the cape reaches the sphere: ${r.near}`);
    assert.ok(r.near > -0.3 + 0.01, 'no centre through the sphere');
    assert.equal(r.overflow, 0, 'contact overflow');
  }
  assert.ok(on.stretch < off.stretch, `the limit lowers the stretch: ${on.stretch} against ${off.stretch}`);
});
