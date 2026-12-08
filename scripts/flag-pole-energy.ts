// STE-3771: the flag pole's energy gain (examples/flag-pole-scene.ts; docs/FINDINGS.md 2026-12-06 "Is `clashFallback:
// 'parallel'` safe as the default?", "The flag pole"). With no ball thrown and no wind its kinetic energy rose from
// 0.009-0.10 J at step 450 to 1.5-3.0 J at 1,500 in 5 of 6 parallel runs and 1 of 6 serial runs nudged by 1 µm; plain
// serial fell to 5e-5 J. This script finds the first step the energy rises, which elements carry it, and whether it is
// the scene's settings or the solver. Measurement only: nothing in `src` changes. Headless Dawn on the M4 Max only;
// nothing here says anything about an M1 or a GTX 1080. No timings. Nothing is rendered.
//
//   node --experimental-transform-types --no-warnings scripts/flag-pole-energy.ts find
//   node --experimental-transform-types --no-warnings scripts/flag-pole-energy.ts vary [arm,arm,...]
//
// Every run: the scene's World (WORLD, dt 1/120, 10 iterations) unless an arm says otherwise, no ball, no sway, no wind,
// World.step() 1,800 times (15 s; an arm at dt 1/240 steps 3,600), the GPU awaited and the body and joint buffers read
// after every step. Measures, over the dynamic bodies and the particles:
//   kinetic      ½mv² + ½Σ Iᵢωᵢ² (the solver's moments, about world axes as the default solver applies them), split
//                into the flag (four bands of 10 columns, i from the hoist; and the out-of-plane z part of all of it)
//                and the pole's four dynamic segments (linear; angular about y, the twist; angular about x and z, the
//                bend).
//   elastic      ½k(|pA − pB| − rest)² over every finite-stiffness distance row, k its material stiffness: the cloth's
//                structural and shear rows (2e4), its bend rows (2e3) and the pole's springs (2e5).
//   mechanical   kinetic + elastic + m|g|h. Hard rows (the ball joints and the two attachments) store none; their
//                largest separation is printed beside it.
//   onset        the step of the smallest kinetic energy over 120 to the step of the largest after it (the motion
//                the growth starts from), and the first step after that at which the kinetic energy is 10 times it.
//   gains        steps whose mechanical energy is above the previous step's, counted per 150 steps, with their sum.
//   contact      the closest any flag particle comes to the three lower pole segments (box distance less the
//                particle's radius and the 1 cm margin, as tests-gpu/flag-pole.gpu.test.ts measures it): under 0 is
//                in contact. The top segment does not collide with the flag (jointed to it).
//   moving       particles and bodies faster than 0.05 m/s at the end (the safety script's measure).
// A run "grows" when its kinetic energy at the end is over 0.1 J and over 10 times its onset minimum.
//
// Part `find`: the scene as the page has it, three runs with clashFallback 'parallel' (the default, which reaches the
// growth more often) and one with 'serial' (the page). Per-step series every 30 steps, the onset, the gains and where the
// kinetic energy is at the onset, at the 10-times step and at the end.
//
// Part `vary`: one change each from the parallel page scene, two runs an arm, each with no push and with a push (every
// flag particle given +0.3 m/s along z, out of the flag's plane, after step 240: 0.11 J, the same start for every arm,
// above the 0.1 m/s rest threshold). An arm that does not grow from the push either has no growth to give.
//   page           the scene as is, clashFallback 'parallel'
//   serial         clashFallback 'serial' (the page)
//   it20, it40     iterations 20, 40
//   pit20, pit40   particleIterations 20, 40 (the rigid bodies keep 10)
//   dt240          dt 1/240, 3,600 steps (the same 15 s, twice the steps)
//   rigid, off     startAtRest 'rigid', false (the particles not started at rest; FINDINGS 2026-12-06 "Start at rest
//                  holds a soft body up": the flags hang stiller with the rule)
//   polefixed      every pole segment fixed (the flag held by a still body)
//   worldheld      the two attachments to their points in the world, not the top segment (the pole stands free)
//   soft           the cloth's structural and shear rows at 5e3 N/m (a quarter), bend at 5e2
//   nobend         no bend rows
// The arms polefixed, worldheld, soft and nobend build the scene with this file's copy of buildFlagPole, which is the
// scene's code line for line with the one change; page and the others call buildFlagPole itself.
//
// Predictions (2026-12-08, before the first run):
//   F1 find: at least 2 of the 3 parallel runs grow; the serial run does not (its kinetic energy at the end under 1e-3 J).
//   F2 find: in each growing run the onset minimum is before step 600, and at the end the flag holds over 80% of the
//      kinetic energy, most of it (over 60%) out of plane; the pole's twist holds more of the rest than its bend.
//   F3 find: the flag never touches the lower segments (closest over 0) in any run: contact is not the source.
//   V1 vary: page grows from the push in both runs; so do rigid and off, and off grows without the push too.
//   V2 vary: it40 and pit40 grow in neither run, with or without the push; dt240 grows in neither.
//   V3 vary: polefixed and worldheld still grow from the push (the flag's own solve gains energy, not its coupling
//      to the pole); soft grows in neither run.
//   So: the scene's settings (a flag this stiff for its mass, at dt 1/120 and 10 iterations, solved short of
//   convergence) and not a solver fault; the start-at-rest rule only hides it below 0.1 m/s.
//
// Corrections to the measures after the first `find` run (2026-12-08; the predictions above are not changed):
//   - onset: the first run's largest kinetic energy is the flag's first swing (3.3 J at step 121: it starts flat out
//     from the pole and swings down in its plane), so "the smallest over 120 to the largest after it" was step 121
//     itself. Now the smallest over 120 to the largest from step 600 on.
//   - elastic: the pole's springs are T_SPRING rows (layout.ts: stiffness and rest in the distance row's words), which
//     the first run left out (read 0 J). Now counted.
//   - contact: the closest point over the whole run includes the first swing. Now also from step 600 on, with the
//     number of steps under 0.
//
// Outcomes of `find` and `vary` (2026-12-08, the corrected measures; one run each part):
//   F1 held: the three parallel runs end in one state and grow (onset 0.0078 J at step 455, 10 times at 543, largest
//      2.94 J at 1,536, 0.38 J and 934 moving at the end); serial ends at 5.2e-5 J.
//   F2 held on the onset (455) and the flag's share (93.5% at the end, 99.8% at the 10-times step, the outer 20
//      columns 99% of it then). MISSED on the plane: 16.7% of the flag's kinetic energy is out of plane at the end,
//      32.8% at 10 times; the growth is in the flag's plane. MISSED on the pole: twist 0.0%, bend 0.8%, linear 5.7%.
//   F3 MISSED: the flag touches the lower segments in every run (from step 600: 5.1 mm in, 325 steps, in the growing
//      state; 3.4 mm, 138 steps, in serial). dt240 touches on 373 and 1,837 steps and does not grow: not sufficient.
//   V1 MISSED: page's push decays in both runs (2.6e-5 J at the end). rigid and off do not meet "grows" (their onset
//      minima are 0.10-0.20 J) but never settle: 0.04-0.43 J and 486-1,001 moving at the end in all 8 runs.
//   V2 held by the measure: it40, pit40 and dt240 grow in no run. But it40 without the push ends with 61 moving (0.0015
//      J), and pit40's second run without the push with 399 (0.029 J, from an onset at step 1,126).
//   V3 held for polefixed (still without a push: 4e-9 J; pushed, it grows to 5.84 J). MISSED for worldheld (the push
//      decays; without it 3.19 J at step 1,180, 446 moving at the end, not "grows" by its onset) and for soft (the push
//      grows, 1.06 J at 1,650).
//   Not predicted: nobend settles in all 4 runs (2.6e-5 and 3.9e-5 J at the end, at most 1 moving). it20 pushed grows
//   (1.31 J); pit20 settles pushed, and ends with 55 moving (0.008 J) without the push. page's two runs without the
//   push differ: one settles (3.2e-5 J), one is the growing state above.
//
// Part `fix` (added 2026-12-08 after `vary`, before its first run): a bake-off of scene changes that keep its elements
// (structural, shear and bend rows, after the paper's Fig. 5; nobend explains the growth but is not a candidate).
// Each candidate with clashFallback 'parallel' (so the page can drop 'serial'): 4 runs without a push, 2 with the z
// push, 2 with a y push (every flag particle +0.3 m/s along y, in the flag's plane, after step 240).
//   candidates  dt240; pit30; pit40; bend1000 (bend rows at 1e3 N/m); bend500 (5e2).
//   settled     at the last step, kinetic energy under 1e-3 J and at most 6 moving (the safety script's B9 count).
// Rule, fixed before the run: a candidate passes if every one of its 8 runs is settled. Of those that pass, the one
// with the least solver work per simulated second (steps a second × the larger of iterations and particle iterations:
// page 1,200, pit30 3,600, pit40 4,800, dt240 2,400, bend 1,200) is the fix; it must then pass
// tests-gpu/flag-pole.gpu.test.ts unchanged, or the next passing one is taken. None passes: no fix in this PR.
// Predictions (2026-12-08, before its first run):
//   X1 dt240 passes (it settled in all 4 `vary` runs).
//   X2 pit30 and pit40 fail (pit40 left 399 moving in one `vary` run).
//   X3 bend1000 and bend500 fail: soft (bend at 5e2 with the cloth rows at 5e3) grew from the push.
//   So the fix is dt240 (the page steps 4 times a 60 Hz frame at dt 1/240).
// Outcomes of `fix` (2026-12-08, first run): X1 held: dt240 settles in 8 of 8 (at most 4.1e-5 J, none moving). X2 held:
//   pit30 2 of 8 (three runs without a push grow to 2.13 J, 727 moving: more than pit20 did), pit40 4 of 8 (the 399
//   moving of `vary` in all 4 runs without a push). X3 held: bend1000 5 of 8, bend500 2 of 8. By the rule, dt240.
// Added after `fix` (2026-12-08, before its run): tests/clash-fallback-default.test.ts pins that the scene asks for
// clashFallback 'serial' (and the page's caption says so), so the page keeps 'serial' with dt 1/240. dt240serial is
// that arm, run as `fix dt240serial` (8 runs; serial repeats, so 3 distinct).
//   X4 dt240serial settles in 8 of 8.
//   X4 held (2026-12-08): 8 of 8 settled (at most 1.4e-5 J, none moving).
// The rule's last step (2026-12-08): dt240 (and dt240serial) do not pass tests-gpu/flag-pole.gpu.test.ts unchanged. It
//   pins two steps a frame (world.stepCount === 2 × frames: 1,200 against 600). A scratch copy outside the repo with only
//   that line at 4 steps a frame then fails "the ball thrown at the flag never touches the pole" (closest to the pole
//   0.0187 m inside, against over 0.01 m clear; every other bound held, and the swaying test passed). No other
//   candidate passed the bake-off, so by the rule there is no fix: the page is not changed.
// Outcomes: docs/FINDINGS.md 2026-12-08 "The flag pole's growing swing". Predictions stay as written.

import { at, buildFlagPole, CLOTH, FLAG, POLE, SEGMENTS, TOP_SEGMENT, WORLD } from '../examples/flag-pole-scene.ts';
import { B_ANGVEL, B_MOMENT, B_POS, B_ROT, B_SIZE, B_VEL, BODY_FLOATS, J_DIST_REST, J_DIST_STIFFNESS, J_RA, J_RB, JOINT_FLOATS, T_DISTANCE, T_HINGE, T_JOINT, T_SPRING, T_SWING_TWIST } from '../src/avbd3d/gpu/layout.ts';
import { type Vec3, World, type WorldOptions } from '../src/lib/index.ts';
import { device, skip } from '../tests-gpu/device.ts';

if (skip || !device) {
  console.log(`skipped: ${skip}`);
  process.exit(0);
}
const gpu = device;
const HARD = 1e30, MOVING = 0.05, PUSH = 0.3, PUSH_AT = 240, STEPS = 1800;

type Inner = {
  bodyCount: number; particleBase: number; particleCount: number; jointCount: number;
  bodyBuffer: GPUBuffer; params: { gravity: number };
  read(b: GPUBuffer, size: number, offset?: number): Promise<ArrayBuffer>; jointInfo(): Int32Array;
  storage: { jointBuffer: GPUBuffer };
};

interface Arm { world?: Partial<WorldOptions>; build?: 'polefixed' | 'worldheld' | 'soft' | 'nobend' | 'bend1000' | 'bend500'; steps?: number }
const ARMS: Record<string, Arm> = {
  page: {},
  serial: { world: { clashFallback: 'serial' } },
  it20: { world: { iterations: 20 } },
  it40: { world: { iterations: 40 } },
  pit20: { world: { particleIterations: 20 } },
  pit40: { world: { particleIterations: 40 } },
  dt240: { world: { dt: 1 / 240 }, steps: 2 * STEPS },
  dt240serial: { world: { dt: 1 / 240, clashFallback: 'serial' }, steps: 2 * STEPS },
  rigid: { world: { startAtRest: 'rigid' } },
  off: { world: { startAtRest: false } },
  polefixed: { build: 'polefixed' },
  worldheld: { build: 'worldheld' },
  soft: { build: 'soft' },
  nobend: { build: 'nobend' },
  pit30: { world: { particleIterations: 30 } },
  bend1000: { build: 'bend1000' },
  bend500: { build: 'bend500' },
};

/** examples/flag-pole-scene.ts buildFlagPole, line for line, with one change (the arm's), and no target or balls. */
function buildChanged(world: World, change: NonNullable<Arm['build']>): void {
  const { nx, ny, spacing, mass, radius } = FLAG;
  const { width, length, density, lever, reach, stiffness } = POLE;
  world.addBox({ size: [12, 1, 12], position: [0, -0.5, 0], fixed: true, friction: 0.6 });
  const pole = [];
  let y = 0;
  for (const [s, h] of SEGMENTS.entries()) {
    const segment = world.addBox({ size: [width, h, width], position: [0, y + h / 2, 0], density, fixed: s === 0 || change === 'polefixed' })!;
    const below = pole[pole.length - 1];
    if (below && change !== 'polefixed') {
      const hb = SEGMENTS[s - 1];
      world.addJoint(below, segment, { type: 'ball', anchorA: [0, hb / 2, 0], anchorB: [0, -h / 2, 0] });
      for (let q = 0; q < 4; q++) {
        const a = (q * Math.PI) / 2;
        for (const turn of [0, Math.PI / 4]) {
          const anchorA: Vec3 = [lever * Math.cos(a), hb / 2 - reach, lever * Math.sin(a)];
          const anchorB: Vec3 = [lever * Math.cos(a + turn), -h / 2 + reach, lever * Math.sin(a + turn)];
          world.addSpring(below, segment, { anchorA, anchorB, stiffness });
        }
      }
    }
    pole.push(segment);
    y += h;
  }
  const top = pole[pole.length - 1];
  const x0 = width / 2 + spacing;
  const y0 = y - 0.05;
  const positions: number[] = [];
  for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) positions.push(x0 + i * spacing, y0 - j * spacing, 0);
  const flag = world.addParticles({ positions, mass, radius, friction: 0.4 })!;
  const pairs = (di: number, dj: number) => {
    const out: [number, number][] = [];
    for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) {
      const [k, l] = [i + di, j + dj];
      if (k >= 0 && k < nx && l < ny) out.push([at(i, j), at(k, l)]);
    }
    return out;
  };
  const cloth = change === 'soft' ? CLOTH.stiffness / 4 : CLOTH.stiffness;
  const bend = change === 'soft' ? CLOTH.bend / 4 : change === 'bend1000' ? 1000 : change === 'bend500' ? 500 : CLOTH.bend;
  world.addDistanceConstraints(flag, [...pairs(1, 0), ...pairs(0, 1), ...pairs(1, 1), ...pairs(-1, 1)], { stiffness: cloth });
  if (change !== 'nobend') world.addDistanceConstraints(flag, [...pairs(2, 0), ...pairs(0, 2)], { stiffness: bend });
  for (const index of [at(0, 0), at(0, ny - 1)]) {
    if (change === 'worldheld') { world.attach(flag, index, [positions[3 * index], positions[3 * index + 1], positions[3 * index + 2]]); continue; }
    const local: Vec3 = [x0, y0 - (index / nx) * spacing - (y - TOP_SEGMENT / 2), 0];
    world.attach(flag, index, top, { local });
  }
  // The base's target (held still: no sway in these runs)
  world.addTarget({ position: [0, length / 2, 0] })!.drive(pole[0]);
}

const rot = (q: ArrayLike<number>, o: number, v: ArrayLike<number>, vo: number): [number, number, number] => {
  const x = q[o], y = q[o + 1], z = q[o + 2], w = q[o + 3], a = v[vo], b = v[vo + 1], c = v[vo + 2];
  const tx = 2 * (y * c - z * b), ty = 2 * (z * a - x * c), tz = 2 * (x * b - y * a);
  return [a + w * tx + (y * tz - z * ty), b + w * ty + (z * tx - x * tz), c + w * tz + (x * ty - y * tx)];
};
const fmt = (v: number) => (Math.abs(v) >= 1e-3 || v === 0 ? v.toFixed(4) : v.toExponential(2));

interface Parts { flag: number[]; flagZ: number; lin: number[]; twist: number[]; bend: number[]; cloth: number; bendEl: number; springs: number; kinetic: number; mech: number }
const share = (p: Parts) => {
  const pole = [...p.lin, ...p.twist, ...p.bend].reduce((s, v) => s + v, 0), flag = p.flag.reduce((s, v) => s + v, 0);
  const t = p.kinetic || 1;
  return `flag ${(100 * flag / t).toFixed(1)}% (bands ${p.flag.map((v) => (100 * v / t).toFixed(1)).join('/')}; out of plane ${(100 * p.flagZ / (flag || 1)).toFixed(1)}% of it), pole ${(100 * pole / t).toFixed(1)}% (linear ${(100 * p.lin.reduce((s, v) => s + v, 0) / t).toFixed(1)}, twist ${(100 * p.twist.reduce((s, v) => s + v, 0) / t).toFixed(1)}, bend ${(100 * p.bend.reduce((s, v) => s + v, 0) / t).toFixed(1)}); elastic cloth ${fmt(p.cloth)} J, bend ${fmt(p.bendEl)} J, springs ${fmt(p.springs)} J`;
};

async function run(name: string, arm: Arm, push: false | 'z' | 'y', verbose: boolean) {
  const options = { device: gpu, ...WORLD, clashFallback: 'parallel', ...arm.world } as WorldOptions;
  const world = await World.create(options);
  if (arm.build) buildChanged(world, arm.build);
  else buildFlagPole(world);
  const s = world.solver as unknown as Inner;
  const steps = arm.steps ?? STEPS, scale = steps / STEPS;
  const g = Math.abs(s.params.gravity);
  const series: string[] = [], gainsBy: { n: number; sum: number }[] = [];
  const ke: number[] = [], parts: Parts[] = [];
  let lastMech = NaN, closest = Infinity, closestLate = Infinity, touching = 0, hardGap = 0, moving = 0;
  for (let n = 1; n <= steps; n++) {
    if (push && n === Math.round((PUSH_AT + 1) * scale)) {
      // After step PUSH_AT (scaled): every flag particle +PUSH m/s along z
      const b = new Float32Array(await s.read(s.bodyBuffer, (s.particleBase + s.particleCount) * BODY_FLOATS * 4));
      for (let k = 0; k < s.particleCount; k++) {
        const o = (s.particleBase + k) * BODY_FLOATS + B_VEL + (push === 'y' ? 1 : 2);
        gpu.queue.writeBuffer(s.bodyBuffer, o * 4, new Float32Array([b[o] + PUSH]));
      }
    }
    world.step();
    await gpu.queue.onSubmittedWorkDone();
    const [bw, jw] = await Promise.all([s.read(s.bodyBuffer, (s.particleBase + s.particleCount) * BODY_FLOATS * 4), s.read(s.storage.jointBuffer, s.jointCount * JOINT_FLOATS * 4)]);
    const b = new Float32Array(bw), j = new Float32Array(jw);
    const p: Parts = { flag: [0, 0, 0, 0], flagZ: 0, lin: [], twist: [], bend: [], cloth: 0, bendEl: 0, springs: 0, kinetic: 0, mech: 0 };
    let potential = 0, near = Infinity;
    moving = 0;
    const kin = (o: number) => {
      const m = b[o + B_SIZE + 3];
      const lin = 0.5 * m * (b[o + B_VEL] ** 2 + b[o + B_VEL + 1] ** 2 + b[o + B_VEL + 2] ** 2);
      const ang = [0, 1, 2].map((a) => 0.5 * b[o + B_MOMENT + a] * b[o + B_ANGVEL + a] ** 2);
      potential += m * g * b[o + B_POS + 1];
      if (Math.hypot(b[o + B_VEL], b[o + B_VEL + 1], b[o + B_VEL + 2]) > MOVING) moving++;
      return { lin, ang, z: 0.5 * m * b[o + B_VEL + 2] ** 2 };
    };
    // Rigid bodies: the dynamic ones are the pole's segments (slots in the order added)
    for (let i = 0; i < s.bodyCount; i++) {
      const o = i * BODY_FLOATS;
      if (!(b[o + B_SIZE + 3] > 0)) continue;
      const k = kin(o);
      p.lin.push(k.lin); p.twist.push(k.ang[1]); p.bend.push(k.ang[0] + k.ang[2]);
    }
    for (let q = 0; q < s.particleCount; q++) {
      const o = (s.particleBase + q) * BODY_FLOATS;
      if (!(b[o + B_SIZE + 3] > 0)) continue;
      const k = kin(o);
      p.flag[Math.min(3, Math.floor((q % FLAG.nx) / 10))] += k.lin;
      p.flagZ += k.z;
      // Closest to the three lower segments (slots 1-3 hold the base and the segments above it; the ground is 0)
      for (let seg = 1; seg <= SEGMENTS.length - 1; seg++) {
        const so = seg * BODY_FLOATS, h = SEGMENTS[seg - 1];
        const d: Vec3 = [b[o] - b[so], b[o + 1] - b[so + 1], b[o + 2] - b[so + 2]];
        const local = rot([-b[so + B_ROT], -b[so + B_ROT + 1], -b[so + B_ROT + 2], b[so + B_ROT + 3]], 0, d, 0);
        const gap = Math.max(Math.abs(local[0]) - POLE.width / 2, Math.abs(local[1]) - h / 2, Math.abs(local[2]) - POLE.width / 2) - (FLAG.radius - 0.01);
        near = Math.min(near, gap);
      }
    }
    closest = Math.min(closest, near);
    if (n > Math.round(600 * scale)) { closestLate = Math.min(closestLate, near); if (near < 0) touching++; }
    // Rows
    const info = s.jointInfo();
    const worldAt = (i: number, r: number): [number, number, number] => {
      const o = i * BODY_FLOATS, q = rot(b, o + B_ROT, j, r);
      return [q[0] + b[o + B_POS], q[1] + b[o + B_POS + 1], q[2] + b[o + B_POS + 2]];
    };
    for (let q = 0; q < s.jointCount; q++) {
      const type = info[q * 4], o = q * JOINT_FLOATS, a = info[q * 4 + 1];
      const pa = a >= 0 ? worldAt(a, o + J_RA) : [j[o + J_RA], j[o + J_RA + 1], j[o + J_RA + 2]], pb = worldAt(info[q * 4 + 2], o + J_RB);
      const d = Math.hypot(pa[0] - pb[0], pa[1] - pb[1], pa[2] - pb[2]);
      if (type === T_DISTANCE || type === T_SPRING) {
        const k = j[o + J_DIST_STIFFNESS];
        if (k >= HARD) { hardGap = Math.max(hardGap, Math.abs(d - j[o + J_DIST_REST])); continue; }
        if (!(k > 0)) continue;
        const e = 0.5 * k * (d - j[o + J_DIST_REST]) ** 2;
        if (k >= 1e5) p.springs += e; else if (k >= CLOTH.stiffness / 4 - 1) p.cloth += e; else p.bendEl += e;
        // the soft arm's bend rows (5e2) fall in bendEl, its cloth rows (5e3) in cloth
      } else if (type === T_JOINT || type === T_HINGE || type === T_SWING_TWIST) hardGap = Math.max(hardGap, d);
    }
    p.kinetic = p.flag.reduce((x, v) => x + v, 0) + [...p.lin, ...p.twist, ...p.bend].reduce((x, v) => x + v, 0);
    p.mech = p.kinetic + potential + p.cloth + p.bendEl + p.springs;
    ke.push(p.kinetic); parts.push(p);
    const w = Math.floor((n - 1) / (150 * scale));
    gainsBy[w] ??= { n: 0, sum: 0 };
    if (n > 1 && p.mech > lastMech) { gainsBy[w].n++; gainsBy[w].sum += p.mech - lastMech; }
    lastMech = p.mech;
    if (n % Math.round(30 * scale) === 0 && verbose) series.push(`${n}:${fmt(p.kinetic)}`);
  }
  // Onset: the smallest kinetic energy over [120, the largest from 600 on]
  const from = Math.round(120 * scale);
  let peak = Math.round(600 * scale);
  for (let n = peak; n < steps; n++) if (ke[n] > ke[peak]) peak = n;
  let low = from;
  for (let n = from; n <= peak; n++) if (ke[n] < ke[low]) low = n;
  let ten = -1;
  for (let n = low; n < steps; n++) if (ke[n] > 10 * ke[low]) { ten = n; break; }
  const end = ke[steps - 1], grows = end > 0.1 && end > 10 * ke[low];
  const settled = end < 1e-3 && moving <= 6;
  console.log(`${name}${push ? ` push ${push}` : ''}: kinetic at the end ${fmt(end)} J (${grows ? 'GROWS' : 'does not grow'}; ${settled ? 'settled' : 'NOT SETTLED'}); largest from 600 ${fmt(ke[peak])} at ${peak + 1}; onset minimum ${fmt(ke[low])} at ${low + 1}; 10× at ${ten < 0 ? 'never' : ten + 1}; moving at the end ${moving}; closest to the lower segments ${(closest * 1000).toFixed(1)} mm (from step 600: ${(closestLate * 1000).toFixed(1)} mm, ${touching} steps under 0); hard rows' largest gap ${(hardGap * 1000).toFixed(2)} mm`);
  console.log(`  mechanical-energy gains per 150 steps (count, J): ${gainsBy.map((x) => `${x.n}/${fmt(x.sum)}`).join(' ')}`);
  if (verbose) {
    console.log(`  at the onset: ${share(parts[low])}`);
    if (ten >= 0) console.log(`  at 10×: ${share(parts[ten])}`);
    console.log(`  at the end: ${share(parts[steps - 1])}`);
    console.log(`  kinetic every 30 steps: ${series.join(' ')}`);
  }
  world.destroy();
  return settled;
}

const part = process.argv[2];
if (part === 'find') {
  for (let r = 1; r <= 3; r++) await run(`parallel run ${r}`, ARMS.page, false, true);
  await run('serial (the page)', ARMS.serial, false, true);
} else if (part === 'vary') {
  const names = process.argv[3] ? process.argv[3].split(',') : Object.keys(ARMS);
  for (const name of names) {
    if (!ARMS[name]) throw new Error(`no arm ${name}`);
    for (const push of [false, 'z'] as const) for (let r = 1; r <= 2; r++) await run(`${name} run ${r}`, ARMS[name], push, false);
  }
} else if (part === 'fix') {
  const names = process.argv[3] ? process.argv[3].split(',') : ['dt240', 'pit30', 'pit40', 'bend1000', 'bend500'];
  for (const name of names) {
    let ok = 0, all = 0;
    for (const [push, runs] of [[false, 4], ['z', 2], ['y', 2]] as const) for (let r = 1; r <= runs; r++) { all++; if (await run(`${name} run ${r}`, ARMS[name], push, false)) ok++; }
    console.log(`${name}: settled in ${ok} of ${all} runs: ${ok === all ? 'PASSES' : 'fails'}`);
  }
} else {
  console.log('part: find | vary [arm,...] | fix [arm,...]');
}
process.exit(0);
