// Hinge limit under contact pressure (STE-3745; FINDINGS 2026-12-04 "A hinge limit under contact pressure"). In the 200
// ragdolls on stairs with exactSpin (examples/hinges-scene.ts), ragdoll 124's left elbow jumps 36° past its limit in one
// step and its forearm spins up to 220 rad/s, about 25 s in (FINDINGS 2026-12-04 "Exact spin in contact scenes").
//
//   swap     the stairs run with exactSpin to `from` (default step 1495), saved (World.save), then restored into Worlds
//            built the same way with other solver options (the restore fingerprint holds bodies and joints, not those),
//            and stepped 120 more: the elbow's angle, its limit row's λ and penalty (the joint record), the forearm's
//            contacts (partners, Σλn) and |ω|, step by step
//   state    the same saved state: ragdoll 124's bodies and the forearm's contact partners
//   replica  ragdoll 124 (replica3: with its neighbours 123 and 143) rebuilt alone at its saved poses, 300 steps
//   iters    restored, 7 steps, then the blow-up step at n = 1..12 iterations
//   stairs   the stairs test's guards and settle bounds over gravity runs k = 1..8 (HINGE_KS=1,2,... to choose)
//   small    a fixed upper arm, its forearm level at the elbow's limit, boxes set down on the forearm, 600 steps
//
//   HINGE_SNAPSHOT=<file> (optional) keeps the saved state in a file (written once, then read), so a run with a
//   changed shader starts from the original state.
//   node --experimental-transform-types --no-warnings scripts/hinge-limit-contact.ts <mode> [from] [more|base] [filter] [trace] [all]
//     more: swap into the other existing opt-ins (iterations, limitFloor 1 and 2, joint alpha, loadPenalty, trust region)
//     filter: only the variants whose name contains it; trace: per-step lines (replica, small); all: every joint (swap)
//
// M4 Max only; Dawn.

import { existsSync, readFileSync, writeFileSync } from 'node:fs';
import { J_HINGE_ANGLE, J_HINGE_LIMIT_LAMBDA, J_HINGE_LIMIT_PENALTY, JOINT_FLOATS } from '../src/avbd3d/gpu/layout.ts';
import { type Body, type Quat, type Vec3, World, type WorldOptions, type WorldSnapshot } from '../src/lib/index.ts';
import { buildRagdoll, buildRagdollStairs, buildStairs, RAGDOLL, STAIRS, WORLD } from '../examples/hinges-scene.ts';
import { perturbedGravity } from '../tests-gpu/chaotic-counts.ts';
import { device, skip } from '../tests-gpu/device.ts';

if (skip || !device) {
  console.log(`skipped: ${skip}`);
  process.exit(0);
}
const gpu = device;
const what = process.argv[2] ?? 'swap';
const from = Number(process.argv[3] ?? 1495);
const DOLL = 124;
const norm = (a: ArrayLike<number>) => Math.hypot(a[0], a[1], a[2]);
const deg = (r: number) => (r * 180) / Math.PI;

type Extra = Omit<WorldOptions, 'device' | 'maxBodies'>;
async function build(extra: Extra) {
  const world = await World.create({ device: gpu, maxBodies: WORLD.maxBodies, ...extra });
  const scene = buildRagdollStairs(world);
  return { world, scene, bodies: scene.ragdolls.flatMap((d) => d.bodies), joints: scene.ragdolls.flatMap((d) => d.joints) };
}

/**
 * The stairs run with exactSpin, saved at `from`. With HINGE_SNAPSHOT set (a file path), the snapshot is read from that
 * file when it exists and written to it when not, so a run with a changed shader can start from the same state.
 */
async function saved(): Promise<{ snapshot: WorldSnapshot; run: Awaited<ReturnType<typeof build>> }> {
  const file = process.env.HINGE_SNAPSHOT;
  const run = await build({ exactSpin: true });
  if (file && existsSync(file)) {
    const snapshot = World.decodeSnapshot(readFileSync(file));
    await run.world.restore(snapshot);
    await run.world.read();
    return { snapshot, run };
  }
  for (let s = 1; s <= from; s++) {
    run.world.step();
    if (s % 10 === 0) await run.world.read();
  }
  await run.world.read();
  const snapshot = await run.world.save();
  if (file) writeFileSync(file, World.encodeSnapshot(snapshot));
  return { snapshot, run };
}

const BASE: [string, Extra][] = [
  ['default', {}],
  ['exactSpin', { exactSpin: true }],
  ['default, limitFloor 0.25', { joints: { limitFloor: 0.25 } }],
  ['exactSpin, limitFloor 0.25', { exactSpin: true, joints: { limitFloor: 0.25 } }],
];
const MORE: [string, Extra][] = [
  ['iterations 20', { iterations: 20 }],
  ['iterations 40', { iterations: 40 }],
  ['limitFloor 1', { joints: { limitFloor: 1 } }],
  ['limitFloor 2', { joints: { limitFloor: 2 } }],
  ['joints alpha 0.9', { joints: { alpha: 0.9 } }],
  ['loadPenalty 1', { joints: { loadPenalty: 1 } }],
  ['trust region 0.25', { stability: { trustRegion: { rotation: 0.25, translation: 0.25 } } }],
];
const ONLY = process.argv[5];
const VARIANTS: [string, Extra][] = process.argv[4] === 'more'
  ? MORE.flatMap(([n, e]) => [[`default, ${n}`, e], [`exactSpin, ${n}`, { exactSpin: true, ...e }]] as [string, Extra][])
  : BASE;
if (ONLY) VARIANTS.splice(0, VARIANTS.length, ...VARIANTS.filter(([n]) => n.includes(ONLY)));
const VERBOSE = process.argv[4] !== 'more' || ONLY !== undefined;
const TRACE = process.argv.includes('trace');
const ALL = process.argv.includes('all');

async function swap(): Promise<void> {
  const { snapshot, run: source } = await saved();
  source.world.destroy();
  for (const [name, extra] of VARIANTS) {
    const run = await build(extra);
    await run.world.restore(snapshot);
    // restore brings back the saved params, iterations among them: set them after it
    if (extra.iterations) run.world.iterations = extra.iterations;
    const doll = run.scene.ragdolls[DOLL];
    const elbow = doll.joints[3];
    const fore = doll.bodies[5];
    const upper = doll.bodies[3];
    const names = new Map<number, string>();
    run.scene.stairs.forEach((b, k) => names.set(b.index, `stair ${k}`));
    run.scene.ragdolls.forEach((d, r) => d.bodies.forEach((b, p) => names.set(b.index, `doll ${r} part ${p}`)));
    let worst = 0, peak = 0;
    const lines: string[] = [];
    for (let s = 1; s <= 120; s++) {
      run.world.step();
      await run.world.read();
      const jr = await run.world.solver.readJoints();
      const o = elbow.slot * JOINT_FLOATS;
      const cs = (await run.world.solver.readContactList()).filter((c) => c.a === fore.index || c.b === fore.index);
      const past = elbow.limits ? Math.max(elbow.limits[0] - elbow.angle, elbow.angle - elbow.limits[1]) : 0;
      worst = Math.max(worst, past);
      peak = Math.max(peak, norm(fore.angularVelocity));
      if (ALL && s <= 10) {
        const jl = doll.joints.map((j, k) => {
          const oo = j.slot * JOINT_FLOATS;
          const lim = j.type === 'hinge' && j.limits ? ` ${deg(j.angle).toFixed(1)}° [${j.limits.map((x) => deg(x).toFixed(1)).join(',')}] λ ${jr[oo + J_HINGE_LIMIT_LAMBDA].toFixed(1)} k ${jr[oo + J_HINGE_LIMIT_PENALTY].toExponential(1)}` : '';
          return `j${k}${lim}`;
        });
        const all = await run.world.solver.readContactList();
        const inDoll = new Set(doll.bodies.map((b) => b.index));
        const per = doll.bodies.map((b, k) => {
          const mine = all.filter((c) => c.a === b.index || c.b === b.index);
          return `p${k} ω ${norm(b.angularVelocity).toFixed(1)} c ${mine.length} Σλ ${mine.reduce((x, c) => x + c.lam[0], 0).toFixed(0)}${mine.some((c) => !inDoll.has(c.a) || !inDoll.has(c.b)) ? '*' : ''}`;
        });
        console.log(`  ${from + s}: ${jl.filter((x) => x.includes('°')).join('; ')}\n         ${per.join(' | ')}`);
      }
      if (s <= 14 || s % 20 === 0) {
        const partners = [...new Set(cs.map((c) => names.get(c.a === fore.index ? c.b : c.a) ?? `slot ${c.a === fore.index ? c.b : c.a}`))].join(', ');
        lines.push(`  ${from + s}: elbow ${deg(elbow.angle).toFixed(2)}° (record ${deg(jr[o + J_HINGE_ANGLE]).toFixed(2)}°), past ${deg(past).toFixed(2)}°; limit λ ${jr[o + J_HINGE_LIMIT_LAMBDA].toExponential(2)} penalty ${jr[o + J_HINGE_LIMIT_PENALTY].toExponential(2)}; forearm |ω| ${norm(fore.angularVelocity).toFixed(2)}, upper ${norm(upper.angularVelocity).toFixed(2)}; ${cs.length} contacts Σλn ${cs.reduce((a, c) => a + c.lam[0], 0).toFixed(1)} pen ${cs.map((c) => c.pen[0].toExponential(1)).join(' ')} (${partners})`);
      }
    }
    console.log(`${name}: elbow at most ${deg(worst).toFixed(2)}° past its limit over 120 steps, forearm at most ${peak.toFixed(1)} rad/s${VERBOSE ? `\n${lines.join('\n')}` : ''}`);
    run.world.destroy();
  }
}

async function state(): Promise<void> {
  const { run } = await saved();
  const doll = run.scene.ragdolls[DOLL];
  const fore = doll.bodies[5];
  const names = new Map<number, Body>();
  for (const b of [...run.scene.stairs, ...run.bodies]) names.set(b.index, b);
  run.world.step();
  await run.world.read();
  const cs = (await run.world.solver.readContactList()).filter((c) => c.a === fore.index || c.b === fore.index);
  const show = (b: Body) => `size ${b.size.map((v) => v.toFixed(3))} position ${b.position.map((v) => v.toFixed(4))} rotation ${b.rotation.map((v) => v.toFixed(5))} velocity ${b.velocity.map((v) => v.toFixed(4))} ω ${b.angularVelocity.map((v) => v.toFixed(4))} fixed ${b.fixed}`;
  doll.bodies.forEach((b, p) => console.log(`part ${p}: ${show(b)}`));
  doll.joints.forEach((j, k) => console.log(`joint ${k}: ${j.type} a part ${doll.bodies.indexOf(j.a)} b part ${doll.bodies.indexOf(j.b)} angle ${j.angle !== undefined ? deg(j.angle).toFixed(2) : '-'}`));
  for (const c of cs) {
    const other = names.get(c.a === fore.index ? c.b : c.a)!;
    const where = run.scene.stairs.includes(other) ? `stair ${run.scene.stairs.indexOf(other)}` : `doll ${Math.floor(run.bodies.indexOf(other) / 11)} part ${run.bodies.indexOf(other) % 11}`;
    console.log(`contact with ${where}: normal ${c.normal.map((v) => v.toFixed(3))} λ ${c.lam.map((v) => v.toFixed(2))} rA ${c.rA.map((v) => v.toFixed(3))} rB ${c.rB.map((v) => v.toFixed(3))}; it: ${show(other)}`);
  }
  run.world.destroy();
}

interface Pose { position: Vec3; rotation: Quat; velocity: Vec3; angularVelocity: Vec3 }

/**
 * The saved state's ragdolls `dolls` rebuilt alone on the stairs (fresh: no warm start, no contacts carried), each part
 * set to its pose and velocities at `from`, stepped 300 times in each mode: ragdoll 124's elbow and forearm.
 */
async function replica(dolls: number[]): Promise<void> {
  const { run } = await saved();
  const poses: Pose[][] = dolls.map((d) => run.scene.ragdolls[d].bodies.map((b) => ({ position: [...b.position] as Vec3, rotation: [...b.rotation] as Quat, velocity: [...b.velocity] as Vec3, angularVelocity: [...b.angularVelocity] as Vec3 })));
  run.world.destroy();
  console.log(`\n== replica: ragdolls ${dolls.join(', ')} alone on the stairs at their step-${from} poses, 300 steps`);
  for (const [name, extra] of VARIANTS) {
    const world = await World.create({ device: gpu, maxBodies: 64, ...extra });
    buildStairs(world, STAIRS.steps * STAIRS.rise, 0);
    const built = dolls.map((_, k) => buildRagdoll(world, [k * 3, 20, -10]));
    built.forEach((d, k) => d.bodies.forEach((b, p) => b.set(poses[k][p])));
    const doll = built[dolls.indexOf(DOLL)];
    const elbow = doll.joints[3];
    const fore = doll.bodies[5];
    let worst = -Infinity, peak = 0, engaged = -1, worstAll = 0;
    const angles: string[] = [];
    for (let s = 1; s <= 300; s++) {
      world.step();
      await world.read();
      const past = Math.max(elbow.limits![0] - elbow.angle, elbow.angle - elbow.limits![1]);
      if (engaged < 0 && past > 0) engaged = s;
      worst = Math.max(worst, past);
      peak = Math.max(peak, norm(fore.angularVelocity));
      for (const d of built) for (const j of d.joints) if (j.type === 'hinge' && j.limits) worstAll = Math.max(worstAll, j.limits[0] - j.angle, j.angle - j.limits[1]);
      if (s % 30 === 0) angles.push(deg(elbow.angle).toFixed(1));
      if (TRACE && s <= 24) {
        const jr = await world.solver.readJoints();
        const o = elbow.slot * JOINT_FLOATS;
        const parts = new Map(doll.bodies.map((p, k) => [p.index, `part ${k}`]));
        const cs = (await world.solver.readContactList()).filter((c) => c.a === fore.index || c.b === fore.index);
        const partners = [...new Set(cs.map((c) => parts.get(c.a === fore.index ? c.b : c.a) ?? 'stair'))].join(', ');
        console.log(`  ${s}: elbow ${deg(elbow.angle).toFixed(2)}°, limit λ ${jr[o + J_HINGE_LIMIT_LAMBDA].toExponential(2)} penalty ${jr[o + J_HINGE_LIMIT_PENALTY].toExponential(2)}; forearm |ω| ${norm(fore.angularVelocity).toFixed(2)} upper ${norm(doll.bodies[3].angularVelocity).toFixed(2)} torso ${norm(doll.bodies[1].angularVelocity).toFixed(2)}; ${cs.length} contacts Σλn ${cs.reduce((x, c) => x + c.lam[0], 0).toFixed(1)} (${partners})`);
      }
    }
    console.log(`${name}: elbow first past its limit at step ${engaged}, at most ${deg(worst).toFixed(2)}° past, forearm at most ${peak.toFixed(1)} rad/s; any hinge at most ${deg(worstAll).toFixed(2)}° past; elbow every 30 steps ${angles.join(' ')}°`);
    world.destroy();
  }
}

/**
 * The blow-up step taken with n = 1..12 iterations: restored at `from`, stepped to `from` + 7 at 10, then one step at n.
 * Shows whether the step's own iterations diverge (the error grows with n) or the step starts wrong (already at n = 1).
 */
async function iters(): Promise<void> {
  const { snapshot, run: source } = await saved();
  source.world.destroy();
  for (const [name, extra] of VARIANTS) {
    const out: string[] = [];
    for (let n = 1; n <= 12; n++) {
      const run = await build(extra);
      await run.world.restore(snapshot);
      for (let s = 1; s <= 7; s++) run.world.step();
      run.world.iterations = n;
      run.world.step();
      await run.world.read();
      const doll = run.scene.ragdolls[DOLL];
      const elbow = doll.joints[3];
      const jr = await run.world.solver.readJoints();
      const cs = (await run.world.solver.readContactList()).filter((c) => c.a === doll.bodies[5].index || c.b === doll.bodies[5].index);
      out.push(`  n ${n}: elbow ${deg(elbow.angle).toFixed(2)}°, limit λ ${jr[elbow.slot * JOINT_FLOATS + J_HINGE_LIMIT_LAMBDA].toFixed(1)}, forearm |ω| ${norm(doll.bodies[5].angularVelocity).toFixed(2)} upper ${norm(doll.bodies[3].angularVelocity).toFixed(2)} torso ${norm(doll.bodies[1].angularVelocity).toFixed(2)}, contacts Σλn ${cs.reduce((x, c) => x + c.lam[0], 0).toFixed(1)}`);
      run.world.destroy();
    }
    console.log(`${name}, step ${from + 8} at n iterations:\n${out.join('\n')}`);
  }
}

/**
 * The stairs test (tests-gpu/hinges-scene.gpu.test.ts, 30 s, read every 10th step and every 6th in the last second)
 * over gravity runs k = 1..8 (tests-gpu/chaotic-counts.ts perturbedGravity) in each variant: the test's guards (anchor
 * separation < 0.1 m, past a limit < 30°) and its settle bounds (at most 2 % of bodies faster than 0.1 over the last
 * second, none faster than 10), and the fastest |ω| seen.
 */
async function stairs(): Promise<void> {
  const ks = (process.env.HINGE_KS ?? '1,2,3,4,5,6,7,8').split(',').map(Number);
  const rotate = (q: ArrayLike<number>, v: ArrayLike<number>) => {
    const [x, y, z, w] = [q[0], q[1], q[2], q[3]];
    const t = [2 * (y * v[2] - z * v[1]), 2 * (z * v[0] - x * v[2]), 2 * (x * v[1] - y * v[0])];
    return [v[0] + w * t[0] + (y * t[2] - z * t[1]), v[1] + w * t[1] + (z * t[0] - x * t[2]), v[2] + w * t[2] + (x * t[1] - y * t[0])];
  };
  const at = (b: Body, local: ArrayLike<number>) => rotate(b.rotation, local).map((v, k) => v + b.position[k]);
  for (const [name, extra] of VARIANTS) {
    const rows: string[] = [];
    let fails = 0;
    for (const k of ks) {
      const run = await build({ ...extra, gravity: perturbedGravity(k) });
      let separation = 0, past = 0, pastJoint = -1, peak = 0, moving = 0, fastest = 0;
      const steps = 1800;
      for (let s = 1; s <= steps; s++) {
        run.world.step();
        if (s % 10 && !(s > steps - 60 && s % 6 === 0)) continue;
        await run.world.read();
        run.joints.forEach((j, q) => {
          const a = at(j.a, j.anchorA), b = at(j.b, j.anchorB);
          separation = Math.max(separation, Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]));
          const p = j.type === 'hinge' && j.limits ? Math.max(j.limits[0] - j.angle, j.angle - j.limits[1]) : 0;
          if (p > past) { past = p; pastJoint = q; }
        });
        for (const b of run.bodies) peak = Math.max(peak, norm(b.angularVelocity));
        if (s > steps - 60) {
          const v = run.bodies.map((b) => Math.max(norm(b.velocity), norm(b.angularVelocity)));
          fastest = Math.max(fastest, ...v);
          moving = Math.max(moving, v.filter((x) => x > 0.1).length / run.bodies.length);
        }
      }
      const ok = separation < 0.1 && past < (30 * Math.PI) / 180 && moving <= 0.02 && fastest < 10;
      if (!ok) fails++;
      rows.push(`k ${k}: separation ${(1000 * separation).toFixed(1)} mm, past ${deg(past).toFixed(2)}° (joint ${pastJoint}, ragdoll ${Math.floor(pastJoint / 10)} slot ${pastJoint % 10}), moving ${(100 * moving).toFixed(2)} %, fastest ${fastest.toFixed(2)}, peak |ω| ${peak.toFixed(0)}${ok ? '' : ' FAIL'}`);
      run.world.destroy();
    }
    console.log(`${name}: ${fails} of ${ks.length} runs outside a guard or settle bound\n  ${rows.join('\n  ')}`);
  }
}

/**
 * The small scene: a fixed upper arm turned so that the elbow's limit (-2.4 rad) holds its forearm level with gravity
 * closing it, and `loads` boxes (mass kg, at m along the forearm from the elbow) set down on the forearm 1 cm up: the
 * forearm pressed slowly into its limit by contacts, nothing else. 600 steps: the elbow's angle past the limit, the
 * forearm's |ω|, the limit row's λ and penalty.
 */
async function small(): Promise<void> {
  const R = RAGDOLL;
  const loads: [number, number][][] = [
    [[24, 0.2]],
    [[24, 0.2], [3.6, 0.08]],
    [[50, 0.2], [10, 0.08]],
  ];
  const phi = -2.312;
  const rx = (a: number): Quat => [Math.sin(a / 2), 0, 0, Math.cos(a / 2)];
  const turn = (a: number, v: Vec3): Vec3 => [v[0], v[1] * Math.cos(a) - v[2] * Math.sin(a), v[1] * Math.sin(a) + v[2] * Math.cos(a)];
  const uh = R.upperArm[1] / 2, fh = R.forearm[1] / 2;
  const E: Vec3 = [0, 1, 0];
  for (const load of loads) {
    for (const [name, extra] of VARIANTS) {
      const world = await World.create({ device: gpu, maxBodies: 16, ...extra });
      world.addBox({ size: [10, 1, 10], position: [0, -0.5, 0], fixed: true });
      const ua = turn(phi, [0, -uh - 0.005, 0]);
      const upper = world.addBox({ size: R.upperArm, position: [E[0] - ua[0], E[1] - ua[1], E[2] - ua[2]], rotation: rx(phi), fixed: true })!;
      const theta = -2.35;
      const fb = turn(phi + theta, [0, fh + 0.005, 0]);
      const fore = world.addBox({ size: R.forearm, position: [E[0] - fb[0], E[1] - fb[1], E[2] - fb[2]], rotation: rx(phi + theta), density: R.density, damping: { angular: R.damping } })!;
      const elbow = world.addJoint(upper, fore, { type: 'hinge', anchorA: [0, -uh - 0.005, 0], anchorB: [0, fh + 0.005, 0], axisA: [1, 0, 0], limits: [...R.elbow] as [number, number] });
      for (const [mass, at] of load) {
        const side = Math.cbrt(mass / R.density);
        world.addBox({ size: [side, side, side], position: [0, E[1] + 0.035 + side / 2 + 0.01 + at * Math.sin(-(theta - R.elbow[0])), -at], density: R.density });
      }
      let worst = -Infinity, peak = 0, first = -1;
      const trace: string[] = [];
      for (let s = 1; s <= 600; s++) {
        world.step();
        await world.read();
        const past = Math.max(elbow.limits![0] - elbow.angle, elbow.angle - elbow.limits![1]);
        if (first < 0 && past > (5 * Math.PI) / 180) first = s;
        worst = Math.max(worst, past);
        peak = Math.max(peak, norm(fore.angularVelocity));
        if (TRACE && (s <= 30 || s % 60 === 0)) {
          const jr = await world.solver.readJoints();
          const o = elbow.slot * JOINT_FLOATS;
          const cs = (await world.solver.readContactList()).filter((c) => c.a === fore.index || c.b === fore.index);
          trace.push(`  ${s}: elbow ${deg(elbow.angle).toFixed(2)}°, λ ${jr[o + J_HINGE_LIMIT_LAMBDA].toExponential(2)} penalty ${jr[o + J_HINGE_LIMIT_PENALTY].toExponential(2)}, |ω| ${norm(fore.angularVelocity).toFixed(2)}, ${cs.length} contacts Σλn ${cs.reduce((x, c) => x + c.lam[0], 0).toFixed(1)} pen ${cs.map((c) => c.pen[0].toExponential(1)).join(' ')}`);
        }
      }
      console.log(`loads ${load.map(([m, a]) => `${m} kg at ${a} m`).join(', ')}; ${name}: elbow at most ${deg(worst).toFixed(2)}° past (first past 5° at step ${first}), forearm at most ${peak.toFixed(1)} rad/s${TRACE ? `\n${trace.join('\n')}` : ''}`);
      world.destroy();
    }
  }
}

if (what === 'swap') await swap();
else if (what === 'state') await state();
else if (what === 'replica') await replica([DOLL]);
else if (what === 'iters') await iters();
else if (what === 'stairs') await stairs();
else if (what === 'small') await small();
else if (what === 'replica3') await replica([123, DOLL, 143]);
process.exit(0);
