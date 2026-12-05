// STE-3764 slice 3: releaseSlidingAnchors on SDF contacts, MISSED and not merged (the lead's ruling, 2026-12-05;
// docs/FINDINGS.md 2026-12-05 "`releaseSlidingAnchors` on SDF contacts"). Headless Dawn, M4 Max only; poses, contact
// records and counts, no timings.
//
//   node --experimental-transform-types --no-warnings scripts/release-sliding-anchors-sdf.ts [b1] [b2] [b3] [b4] [b5] [i7] [i8] [i9]
//
// The SDF variant lived in src/ on branch ste-3764-sdf-release at 4ae644b (releaseSlidingAnchorsSdfWGSL in
// src/avbd3d/gpu/wgsl-release-sliding-anchors.ts, applied to the SDF bridge's exportContacts; the reference's in
// src/avbd3d/ref/sdf/adapter.ts PointForce.refresh) with its bounds in tests-gpu/release-sliding-anchors-sdf.gpu.test.ts
// and tests/release-sliding-anchors-sdf-ref.test.ts. Four bounds missed on the first run, and the lead ruled that it is
// not merged. Here both edits are SCRIPT-ONLY OVERRIDES, NOT solver behaviour (below): a shader-text rewrite of
// exportContacts through the device's createShaderModule, and a wrapper of the reference's PointForce.refresh. Each
// arm with the option is a World (or reference Solver) with main's releaseSlidingAnchors on, as at 4ae644b, so its
// contacts modules carry main's variant as they did there. Every figure below reproduces that first run.
//
// The bounds and expectations as committed in 4ae644b, before the first run (verbatim; misses marked after it):
//
// Scratch (2026-12-05, default World, no rewrite; docs/FINDINGS.md "`releaseSlidingAnchors` on the geometry path"): the
// box below on the SDF floor pulls back 67.56 / 352.79 mm at dt 1/30, 10 / 40 iterations and 16.49 / 369.14 mm at 1/60.
// The bounds and expectations below were fixed by the lead (2026-12-05) after those figures were seen, and committed
// before this file first ran.
//
// World level (Y up), g 9.81, sleep off. The box: 0.3 m, density 1, μ 0.5. The floor: a fixed 8 × 0.4 × 8 box (μ 0.5),
// top at y 0; SDF collisions through enableSdfCollisions() (automatic analytic box fields). Rested 60 steps, then 2 m/s
// along +x with the contact history kept (patchBody, freshContacts false). The stop: the first step with velocity along
// the push ≤ 0 within 200 steps; in a cell where it never crosses zero (as the reference did not at 40 iterations,
// #351), the first step with velocity along the push below 1e-3 m/s (the lead's ruling, 2026-12-05), said per cell.
//   1. Pull-back, 8 cells: dt 1/30 and 1/60 × 10 and 40 iterations × refreshDeeperContacts off (the default) and on.
//      (a) in every cell, the move along the push over the 300 steps after the stop with the option is at most the
//          default's + 0.1 mm;
//      (b) in every cell where the default's contacts at its stop still carry a stick bit and a floor-side anchor from
//          before the push (bitwise equal to one read after step 60; stated per cell), the move with the option is
//          under 1 mm.
//      [First run: (a) held in all 8 cells. (b) MISSED in 4 of 8: every 10-iteration cell, 6.39 mm.]
//      Expected, per arm (stated before the run):
//        refreshDeeperContacts off: the default stale in 4 of 4 contacts in every cell, pulling back about the
//          scratch's figures (67.56, 352.79, 16.49, 369.14 mm); the option under 1 mm in every cell.
//          [MISSED at 10 iterations, 6.39 mm; the default as expected.]
//        refreshDeeperContacts on: the same (stale in every cell, within 1 mm of the off arm's default): that flag
//          clears a stick bit only where the fresh point moved more than 3 × tolerance and is more than 1 tolerance
//          deeper than the kept anchors put it, and on a flat floor the depths are about equal. A guess; if it fires,
//          those cells are not stale and only (a) applies there. The option under 1 mm in every cell.
//          [Stale in every cell, held; within 1 mm of the off arm's default MISSED at dt 1/60, 10 iterations (19.14
//          against 16.49 mm); the option MISSED at 10 iterations, 6.39 mm.]
//        Either arm: a 40-iteration cell may stop dead without crossing zero, and so take the 1e-3 m/s stop.
//          [Every cell crossed zero.]
//   2. Incline: the floor tilted 20° about z, the box pushed 2 m/s up the slope, dt 1/60, 10 and 40 iterations: with
//      the option, at most 10 mm along the slope over the 300 steps after the stop (#351's bound 2).
//      [10 iterations held, 1.97 mm; 40 iterations MISSED, 18.24 mm.]
//   3. (The reference, from tests/release-sliding-anchors-sdf-ref.test.ts at 4ae644b.) The 0.3 m box (density 1, μ 0.5)
//      through SdfCollisionAdapter (z up, g 9.81), on a fixed box floor (flat) and a fixed box ramp tilted 20°, both μ 0.5
//      with analytic box fields; rested 60 steps, then 2 m/s along the floor (up the slope); dt 1/60, 10 and 40
//      iterations. The stop: the first step with speed along the push below 1e-3 m/s (#351's ruled stop). With the
//      option, at most 10 mm along the push over the 300 steps after the stop on 20°, and under 1 mm on the flat where
//      the default's contacts at its stop still carry a stick bit and a floor-side anchor from before the push (bitwise
//      equal to one held after step 60; stated per cell). Without it: logged.
//      Expected (stated before the run): the reference keeps an SDF point's anchors by its identity, so the default is
//      stale at its stop on the flat and on 20° and pulls back (tens to hundreds of mm, as the GPU's scratch figures);
//      with the option under 1 mm in every cell.
//      [Flat held; 20° 40 iterations held; 20° 10 iterations MISSED, 28.49 mm. The expectation "under 1 mm in every
//      cell" MISSED there; the default as expected, but stale in 2 of 3 at 20°, 10 iterations.]
//   4. (World part) A World with SDF collisions compiles the same modules with and without the option, the bridge's
//      exportContacts with only the variant's lines and function added, and no storage binding added (the bridge's
//      pipelines take 'auto' layouts from their module text, so equal text but for those lines is equal layouts).
//      [Held. At 4ae644b the module-text part (every point capacity 2-20) was in tests/; here too.]
//   5. Still scenes, dt 1/60, 10 iterations: the box resting on the 20° SDF floor (360 steps) and a stack of 5 1 m
//      boxes (density 1, μ 0.5) on the flat SDF floor (600 steps): every body within 0.1 mm of the default's pose at
//      every 10th step, and stick bits equal on every contact whose body pair and point identity match; contacts under
//      other identities counted and logged.
//      [MISSED in both: the box 0.0702 mm but stick bits differ on 4 of 144; the stack 3.04 mm, 37 of 1,198 differ.]
// Logged, not bounded:
//   7. The most populated SDF example, examples/sdf-hollow.ts (40 balls of radius 0.16, μ 0.4, dropped into a fixed
//      torus on a 10 × 1 × 10 floor, 12 iterations), 600 steps with and without the option: lost, the deepest ball
//      below the floor top, balls faster than 0.5 m/s at the end; and per step the SDF contacts ending it at the cone
//      with their stick bit set (total, peak, every 50 steps). Expected: every pair there has a sphere or the torus,
//      whose SDF contacts are rolling and never keep a stick bit, so 0 in both arms and the poses as the default's.
//      [The count expectation was WRONG: 8,793 in both arms (the solve sets a rolling contact's stick bit within the
//      step; exportContacts clears it at the next); the poses held, 0.00 mm.]
//      Added before the run, since that scene cannot show the option acting: a pile of 27 0.3 m SDF boxes (density 1,
//      μ 0.5) dropped in a 3 × 3 × 3 grid on the flat floor, dt 1/60, 10 iterations, 600 steps, the same figures.
//      Expected: tens of such contacts a step while it lands, as the compounds pour (STE-3764 slice 2, item 7).
//      [Option 4,158 (peak 15), default 17,338 (peak 53, still rising at step 600); end poses differ by 43.54 mm.]
//   8. GPU against the reference: the stop step and the move after it in bound 3's cells (flat and 20°, dt 1/60, 10 and
//      40 iterations, refreshDeeperContacts off), side by side. Not asserted: the SDF optimizer's sampling differs.
//   9. The non-convex ring (a torus field, major radius 0.65, minor 0.2, on a 1.7 × 0.4 × 1.7 proxy box of density 1),
//      pushed 2 m/s on the box floor at dt 1/30, 10 iterations, with and without the option: the move after the stop.
//      Expected: a torus's contacts are rolling, so no stick bit and no pull-back in either arm. [Held: 0.18 mm in both.]

import type { BodyField } from '../src/avbd3d/gpu/layout.ts';
import type { GpuContact } from '../src/avbd3d/gpu/solver.ts';
import { SLIDING_CONE_FRACTION } from '../src/avbd3d/gpu/wgsl-release-sliding-anchors.ts';
import { sdfExportSource } from '../src/avbd3d/gpu/wgsl-sdf-bridge.ts';
import { Rigid, SLIDING_CONE_FRACTION as REF_SLIDING_CONE_FRACTION } from '../src/avbd3d/ref/body.ts';
import type { V3 } from '../src/avbd3d/ref/math.ts';
import { Solver } from '../src/avbd3d/ref/solver.ts';
import { SdfCollisionAdapter } from '../src/avbd3d/ref/sdf/adapter.ts';
import { AnalyticField as RefAnalyticField } from '../src/avbd3d/ref/sdf/shapes.ts';
import { type Body, type Quat, World } from '../src/lib/index.ts';
import { AnalyticField, curvatureSeeds } from '../src/lib/sdf.ts';
import { device, skip } from '../tests-gpu/device.ts';

const parts = process.argv.slice(2);
const want = (p: string) => parts.length === 0 || parts.includes(p);
const G = 9.81;
const f = (x: number, d = 2) => x.toFixed(d);
const mm = (x: number) => f(x * 1000, 2);
const dot = (a: ArrayLike<number>, b: ArrayLike<number>) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const count = (code: string, s: string) => code.split(s).length - 1;
const missed: string[] = [];

// ---- The SDF variant: SCRIPT-ONLY OVERRIDES, NOT solver behaviour ---------------------------------------------------
// (2026-12-05: the option's SDF coverage first lived in src/ at 4ae644b on ste-3764-sdf-release; not merged by the
// lead's ruling after its bounds missed, and moved here unchanged in effect.)

/** exportContacts' stick bit for a matched SDF point (sdfExportSource): rolling pairs keep none. */
const SDF_STICK = '            stick=select(k.key&STICK_BIT,0u,result.stats.w!=0u);\n';
const SDF_ADDED =
  '            // Release sliding anchors (./wgsl-release-sliding-anchors.ts): last step\'s force was at the cone\n' +
  '            if(slidingAtCone(k.lam,sqrt(bodies[a].pos.w*bodies[b].pos.w))) { stick=0u; }\n';
const SLIDING_AT_CONE = /* wgsl */ `
/** Release sliding anchors (./wgsl-release-sliding-anchors.ts): last step's tangential force at the cone. */
fn slidingAtCone(lam: vec3f, friction: f32) -> bool {
  let t = length(lam.yz);
  return t > 0.0 && t >= ${SLIDING_CONE_FRACTION} * friction * abs(lam.x);
}
`;
/** The text 4ae644b's releaseSlidingAnchorsSdfWGSL made: the test after the stick warm start, the function appended. */
function releaseSdf(code: string): string {
  const pieces = code.split(SDF_STICK);
  if (pieces.length !== 2) throw new Error(`exportContacts holds its stick warm start ${pieces.length - 1} times, not once`);
  return pieces.join(SDF_STICK + SDF_ADDED) + SLIDING_AT_CONE;
}

/** The reference's test as at 4ae644b (src/avbd3d/ref/manifold.ts slidingAtCone, the same float operations). */
function refSlidingAtCone(lambda: V3, friction: number): boolean {
  const t = Math.sqrt(lambda[1] * lambda[1] + lambda[2] * lambda[2]);
  return t > 0 && t >= REF_SLIDING_CONE_FRACTION * friction * Math.abs(lambda[0]);
}
type PointForce = { solver: Solver; bodyA: Rigid | null; bodyB: Rigid; point?: unknown; contacts: { rA: V3; rB: V3; stick: boolean; lambda: V3 }[]; refresh(a: unknown, b: unknown): void };
/**
 * PointForce.refresh (src/avbd3d/ref/sdf/adapter.ts, not exported) wrapped once for the whole script: with
 * Solver.releaseSlidingAnchors on, a contact still stuck whose last tangential force was at the cone has its stick bit
 * cleared before refresh runs. At 4ae644b the same test sat inside refresh after `const c = old ?? …`; nothing refresh
 * computes before that line reads the stick bit, so this is the same. Off (main's Solver default), it does nothing.
 */
{
  const s = new Solver();
  const ad = new SdfCollisionAdapter(s);
  const a = new Rigid(s, [1, 1, 1], 0, 0.5, [0, 0, 0]), b = new Rigid(s, [1, 1, 1], 1, 0.5, [0, 0, 0.99]);
  ad.attach(a, new RefAnalyticField({ kind: 'box', halfExtents: [0.5, 0.5, 0.5] }));
  ad.attach(b, new RefAnalyticField({ kind: 'box', halfExtents: [0.5, 0.5, 0.5] }));
  s.step();
  const force = (s.forces as unknown as PointForce[]).find((x) => 'point' in x);
  if (!force) throw new Error('no SDF point force to find PointForce by');
  const proto = Object.getPrototypeOf(force) as PointForce;
  const refresh = proto.refresh;
  proto.refresh = function (this: PointForce, sa: unknown, sb: unknown) {
    const old = this.contacts[0];
    if (old?.stick && this.solver.releaseSlidingAnchors && refSlidingAtCone(old.lambda, Math.sqrt(this.bodyA!.friction * this.bodyB.friction))) old.stick = false;
    refresh.call(this, sa, sb);
  };
  ad.dispose();
}

if (!device) {
  console.log(`skipped: ${skip}`);
  process.exit(0);
}
const gpu = device;
const info = gpu.adapterInfo;
const adapter = [info?.vendor, info?.architecture, info?.description].filter(Boolean).join(' · ') || 'unknown';
console.log(`adapter: ${adapter}`);
if (/swiftshader|llvmpipe|softpipe|software|cpu/i.test(adapter)) {
  console.log('STOP: a software adapter');
  process.exit(1);
}
/** The device's module factory, wrapped for the whole script: while `override` is on, exportContacts is rewritten; `log` records what is compiled. */
const createShaderModule = gpu.createShaderModule.bind(gpu);
let override = false;
let log: string[] | null = null;
gpu.createShaderModule = (descriptor: GPUShaderModuleDescriptor) => {
  const code = override && descriptor.code.includes('fn exportContacts(') ? releaseSdf(descriptor.code) : descriptor.code;
  log?.push(code);
  return createShaderModule({ ...descriptor, code });
};
/** enableSdfCollisions with the variant when `release`. */
async function enableSdf(release: boolean, enable: () => Promise<void>) {
  override = release;
  try {
    await enable();
  } finally {
    override = false;
  }
}

// ---- The GPU scenes (as tests-gpu/release-sliding-anchors-sdf.gpu.test.ts at 4ae644b) --------------------------------

type Raw = { index: number; state: { velocity: number[] } };
const raw = (b: Body) => b as unknown as Raw;
function pushKeep(world: World, b: Body, v: number[]): void {
  raw(b).state = { ...raw(b).state, velocity: v };
  const rigid = (world as unknown as { rigid(b: Body): Rigid }).rigid(b);
  world.solver.patchBody(raw(b).index, new Set<BodyField>(['velocity']), rigid, { freshContacts: false });
}

type Arm = { dt: number; iterations: number; release: boolean; refresh?: boolean };
async function make(slopeDegrees: number, arm: Arm, fill: (world: World, q: Quat, at: (h: number) => [number, number, number]) => Body[], maxBodies = 8) {
  const world = await World.create({ device: gpu, maxBodies, sleep: false, dt: arm.dt, iterations: arm.iterations, gravity: [0, -G, 0], ...(arm.release ? { releaseSlidingAnchors: true } : {}) });
  const th = (slopeDegrees * Math.PI) / 180;
  const q: Quat = [0, 0, Math.sin(th / 2), Math.cos(th / 2)];
  const dir = [Math.cos(th), Math.sin(th), 0], normal = [-Math.sin(th), Math.cos(th), 0];
  world.addBox({ size: [slopeDegrees ? 30 : 8, 0.4, 8], position: [0, 1, 2].map((i) => -0.2 * normal[i]) as [number, number, number], rotation: q, fixed: true, friction: 0.5 });
  const back = slopeDegrees ? 5 : 2;
  const at = (h: number) => [0, 1, 2].map((i) => -back * dir[i] + h * normal[i] + (i === 2 ? 0.13 : 0)) as [number, number, number];
  const bodies = fill(world, q, at);
  return { world, bodies, dir, normal };
}
const boxOn = (world: World, q: Quat, at: (h: number) => [number, number, number]) => [world.addBox({ size: [0.3, 0.3, 0.3], position: at(0.151), rotation: q, friction: 0.5 })!];

const ofBody = (cs: GpuContact[], i: number) => cs.filter((c) => c.a === i || c.b === i);
const floorAnchor = (c: GpuContact, i: number) => (c.a === i ? c.rB : c.rA);
const same = (u: number[], v: number[]) => u[0] === v[0] && u[1] === v[1] && u[2] === v[2];

async function push(slopeDegrees: number, arm: Arm, fill = boxOn, sdf: (world: World, bodies: Body[]) => Promise<void> = (w) => w.enableSdfCollisions([], arm.refresh ? { refreshDeeperContacts: true } : {})) {
  const { world, bodies, dir } = await make(slopeDegrees, arm, fill);
  try {
    await enableSdf(arm.release, () => sdf(world, bodies));
    const body = bodies[0];
    for (let k = 0; k < 60; k++) world.step();
    await world.read();
    const i = raw(body).index;
    const rest = ofBody(await world.solver.readContactList(), i).map((c) => floorAnchor(c, i));
    pushKeep(world, body, dir.map((x) => 2 * x));
    type Stop = { step: number; from: number[]; stale: number; contacts: number; along: number };
    let zero: Stop | null = null, slow: Stop | null = null;
    const at = async (k: number): Promise<Stop> => {
      const cs = ofBody(await world.solver.readContactList(), i);
      return { step: k, from: [...body.position], stale: cs.filter((c) => c.stick && rest.some((r) => same(r, floorAnchor(c, i)))).length, contacts: cs.length, along: 0 };
    };
    for (let k = 1; k <= 520; k++) {
      world.step();
      await world.read();
      const v = dot(body.velocity, dir);
      for (const s of [zero, slow]) if (s) s.along = Math.max(s.along, Math.abs(dot([0, 1, 2].map((j) => body.position[j] - s.from[j]), dir)));
      if (!slow && k <= 200 && v < 1e-3) slow = await at(k);
      if (!zero && k <= 200 && v <= 0) zero = slow!.step === k ? { ...slow!, from: [...slow!.from] } : await at(k);
      if (zero && k >= zero.step + 300) break;
      if (!zero && k >= 200 && (!slow || k >= slow.step + 300)) break;
    }
    const stop = zero ?? slow;
    return { stop: stop?.step ?? 0, rule: zero ? '≤ 0' : slow ? '< 1e-3 m/s' : 'none', along: stop?.along ?? 0, stale: stop?.stale ?? 0, contacts: stop?.contacts ?? 0 };
  } finally {
    world.destroy();
  }
}
const show = (r: Awaited<ReturnType<typeof push>>) => (r.stop ? `stop ${r.stop} (${r.rule}), ${mm(r.along)} mm along after it` : 'no stop');
const gpuCells = new Map<string, Awaited<ReturnType<typeof push>>>();

// ---- The reference scene (tests/helpers/release-sliding-anchors-sdf-ref.ts at 4ae644b) -------------------------------

function sdfReferencePush(slopeDegrees: number, dt: number, iterations: number, release: boolean) {
  const MU = 0.5, SIDE = 0.3;
  const s = new Solver();
  s.dt = dt;
  s.gravity = -G;
  s.iterations = iterations;
  s.releaseSlidingAnchors = release;
  const th = (slopeDegrees * Math.PI) / 180;
  const q = [0, -Math.sin(th / 2), 0, Math.cos(th / 2)];
  const dir = [Math.cos(th), 0, Math.sin(th)], normal = [-Math.sin(th), 0, Math.cos(th)];
  const floor = new Rigid(s, [30, 8, 1], 0, MU, [0, 0, 0]);
  floor.positionAng.set(q);
  const box = new Rigid(s, [SIDE, SIDE, SIDE], 1, MU, [0, 1, 2].map((i) => -5 * dir[i] + (0.5 + SIDE / 2 + 0.001) * normal[i]));
  box.positionAng.set(q);
  const ad = new SdfCollisionAdapter(s);
  ad.attach(floor, new RefAnalyticField({ kind: 'box', halfExtents: [15, 4, 0.5] }));
  ad.attach(box, new RefAnalyticField({ kind: 'box', halfExtents: [SIDE / 2, SIDE / 2, SIDE / 2] }));
  const ofBox = () => (s.forces as unknown as PointForce[]).filter((x) => 'point' in x && (x.bodyA === box || x.bodyB === box));
  const fa = (x: PointForce) => [...(x.bodyA === box ? x.contacts[0].rB : x.contacts[0].rA)];
  try {
    for (let k = 0; k < 60; k++) s.step();
    const rest = ofBox().map(fa);
    box.velocityLin.set(dir.map((x) => 2 * x));
    let stop = 0, stale = 0, contacts = 0;
    for (let k = 1; k <= 200 && !stop; k++) {
      s.step();
      if (dot(box.velocityLin, dir) < 1e-3) {
        stop = k;
        const fs = ofBox();
        contacts = fs.length;
        stale = fs.filter((x) => x.contacts[0].stick && rest.some((r) => same(r, fa(x)))).length;
      }
    }
    let along = 0;
    if (stop) {
      const p = dot(box.positionLin, dir);
      for (let k = 1; k <= 300; k++) {
        s.step();
        along = Math.max(along, Math.abs(dot(box.positionLin, dir) - p));
      }
    }
    return { stop, along, stale, contacts };
  } finally {
    ad.dispose();
  }
}

// ---- Bound 1 ----------------------------------------------------------------------------------------------------------

if (want('b1') || want('i8')) {
  const lines: string[] = [];
  for (const refresh of [false, true]) for (const [dt, it] of [[1 / 30, 10], [1 / 30, 40], [1 / 60, 10], [1 / 60, 40]]) {
    const cell = `refreshDeeperContacts ${refresh ? 'on' : 'off'}, dt 1/${Math.round(1 / dt)}, ${it} it`;
    const off = await push(0, { dt, iterations: it, release: false, refresh }), on = await push(0, { dt, iterations: it, release: true, refresh });
    if (!refresh && dt === 1 / 60) gpuCells.set(`flat ${it}`, on), gpuCells.set(`flat ${it} default`, off);
    lines.push(`${cell}: default ${show(off)}, stale anchors at its stop ${off.stale} of ${off.contacts}; option ${show(on)}`);
    if (!off.stop || !on.stop) { missed.push(`bound 1 ${cell}: no stop`); continue; }
    if (!(on.along <= off.along + 1e-4)) missed.push(`bound 1 ${cell}: (a) ${on.along} m against the default's ${off.along}`);
    if (off.stale > 0 && !(on.along < 1e-3)) missed.push(`bound 1 ${cell}: (b) ${on.along} m with stale anchors in the default`);
  }
  console.log(`bound 1:\n${lines.join('\n')}`);
}

// ---- Bound 2 ----------------------------------------------------------------------------------------------------------

if (want('b2') || want('i8')) {
  const lines: string[] = [];
  for (const it of [10, 40]) {
    const off = await push(20, { dt: 1 / 60, iterations: it, release: false }), on = await push(20, { dt: 1 / 60, iterations: it, release: true });
    gpuCells.set(`20° ${it}`, on), gpuCells.set(`20° ${it} default`, off);
    lines.push(`${it} it: option ${show(on)}; default ${show(off)} (stale anchors at its stop ${off.stale} of ${off.contacts})`);
    if (!on.stop) missed.push(`bound 2 ${it} it: no stop`);
    else if (!(on.along <= 0.01)) missed.push(`bound 2 ${it} it: ${on.along} m after the stop`);
  }
  console.log(`bound 2, SDF 20°: ${lines.join('; ')}`);
}

// ---- Bound 3 (the reference) ------------------------------------------------------------------------------------------

if (want('b3')) {
  const lines: string[] = [];
  for (const slope of [0, 20]) for (const iterations of [10, 40]) {
    const cell = `${slope ? '20°' : 'flat'}, dt 1/60, ${iterations} it`;
    const off = sdfReferencePush(slope, 1 / 60, iterations, false), on = sdfReferencePush(slope, 1 / 60, iterations, true);
    lines.push(`${cell}: default stop ${off.stop}, ${mm(off.along)} mm after it, stale anchors at its stop ${off.stale} of ${off.contacts}; option stop ${on.stop}, ${mm(on.along)} mm`);
    if (!on.stop) { missed.push(`bound 3 ${cell}: no stop`); continue; }
    if (slope && !(on.along <= 0.01)) missed.push(`bound 3 ${cell}: ${on.along} m after the stop`);
    if (!slope && off.stale > 0 && !(on.along < 1e-3)) missed.push(`bound 3 ${cell}: ${on.along} m with stale anchors in the default`);
  }
  console.log(`bound 3, reference SDF:\n${lines.join('\n')}`);
}

// ---- Bound 4 ----------------------------------------------------------------------------------------------------------

if (want('b4')) {
  const FUNCTION_START = "\n/** Release sliding anchors (./wgsl-release-sliding-anchors.ts): last step's tangential force at the cone. */\n";
  for (let points = 2; points <= 20; points++) {
    const code = sdfExportSource(points), v = releaseSdf(code);
    const undone = v.slice(0, v.indexOf(FUNCTION_START)).replace(SDF_ADDED, '');
    if (count(code, SDF_STICK) !== 1 || count(v, SDF_STICK + SDF_ADDED) !== 1 || undone !== code || count(v, 'var<storage') !== 8) missed.push(`bound 4: exportContacts at ${points} points`);
  }
  const modules = async (release: boolean) => {
    log = [];
    try {
      const { world } = await make(0, { dt: 1 / 60, iterations: 10, release }, boxOn);
      try {
        await enableSdf(release, () => world.enableSdfCollisions());
        world.step();
        world.step();
        await world.read();
      } finally {
        world.destroy();
      }
      return log;
    } finally {
      log = null;
    }
  };
  const off = await modules(false), on = await modules(true);
  let exports = 0, contacts = 0, other = 0;
  on.forEach((code, k) => {
    if (code === off[k]) return;
    if (off[k].includes('fn exportContacts(')) {
      exports++;
      const undone = code.slice(0, code.indexOf(FUNCTION_START)).replace(SDF_ADDED, '');
      if (count(code, SDF_ADDED) !== 1 || undone !== off[k] || count(code, 'var<storage') !== count(off[k], 'var<storage')) other++;
    } else if (code.includes('if (slidingAtCone(prev.lam, sqrt(bodies[a].pos.w * bodies[b].pos.w))) { stick = 0u; }')) contacts++;
    else other++;
  });
  if (on.length !== off.length || exports !== 1 || other) missed.push(`bound 4: World modules ${on.length} against ${off.length}, ${exports} exportContacts, ${other} other differences`);
  console.log(`bound 4: exportContacts at 2-20 points: the edit once, 8 storage buffers; World with SDF collisions: ${on.length} modules, ${exports} exportContacts carrying the variant, ${contacts} contacts modules carrying theirs, ${other ? `${other} OTHER` : 'the rest equal'}`);
}

// ---- Bound 5 ----------------------------------------------------------------------------------------------------------

async function still(scene: 'box on the 20° SDF floor' | 'stack of 5 on the SDF floor', release: boolean) {
  const steps = scene === 'box on the 20° SDF floor' ? 360 : 600;
  const fill = scene === 'box on the 20° SDF floor' ? boxOn : (world: World) => Array.from({ length: 5 }, (_, k) => world.addBox({ size: [1, 1, 1], position: [0, 0.5 + k, 0], friction: 0.5 })!);
  const { world, bodies } = await make(scene === 'box on the 20° SDF floor' ? 20 : 0, { dt: 1 / 60, iterations: 10, release }, fill);
  try {
    await enableSdf(release, () => world.enableSdfCollisions());
    const ps: number[][] = [], keys: Map<string, boolean>[] = [];
    for (let k = 1; k <= steps; k++) {
      world.step();
      if (k % 10 === 0) {
        await world.read();
        for (const b of bodies) ps.push([...b.position]);
        keys.push(new Map((await world.solver.readContactList()).map((c) => [`${c.a}-${c.b}:${c.feature.toString(16)}`, c.stick])));
      }
    }
    return { ps, keys };
  } finally {
    world.destroy();
  }
}

if (want('b5')) {
  const lines: string[] = [];
  for (const scene of ['box on the 20° SDF floor', 'stack of 5 on the SDF floor'] as const) {
    const on = await still(scene, true), off = await still(scene, false);
    let d = 0;
    on.ps.forEach((p, i) => { d = Math.max(d, Math.hypot(p[0] - off.ps[i][0], p[1] - off.ps[i][1], p[2] - off.ps[i][2])); });
    let matched = 0, differ = 0, other = 0, sticking = 0;
    const notes: string[] = [];
    on.keys.forEach((m, r) => {
      const o = off.keys[r];
      for (const [key, stick] of m) {
        if (!o.has(key)) { other++; notes.push(`step ${(r + 1) * 10} ${key} (option only)`); continue; }
        matched++;
        if (stick) sticking++;
        if (o.get(key) !== stick) differ++;
      }
      for (const key of o.keys()) if (!m.has(key)) { other++; notes.push(`step ${(r + 1) * 10} ${key} (default only)`); }
    });
    lines.push(`${scene}: largest pose difference ${f(d * 1000, 4)} mm, stick bits ${differ ? `DIFFER on ${differ}` : 'equal'} of ${matched} matched contact-reads (${sticking} with the option's set), ${other} contact-reads under another identity${notes.length ? `\n    ${notes.slice(0, 20).join('\n    ')}` : ''}`);
    if (!(d <= 1e-4)) missed.push(`bound 5 ${scene}: ${d} m`);
    if (differ) missed.push(`bound 5 ${scene}: stick bits differ on ${differ}`);
  }
  console.log(`bound 5:\n${lines.join('\n')}`);
}

// ---- Item 7 -----------------------------------------------------------------------------------------------------------

function atCone(cs: GpuContact[], friction: (slot: number) => number): number {
  const limit = Math.fround(SLIDING_CONE_FRACTION);
  let n = 0;
  for (const c of cs) {
    const t = Math.hypot(c.lam[1], c.lam[2]);
    if (c.stick && t > 0 && t >= limit * Math.sqrt(friction(c.a) * friction(c.b)) * Math.abs(c.lam[0])) n++;
  }
  return n;
}

async function populated(scene: 'sdf-hollow' | 'pile of 27 SDF boxes', release: boolean) {
  const hollow = scene === 'sdf-hollow';
  const world = await World.create({ device: gpu, maxBodies: 44, sleep: false, ...(hollow ? { iterations: 12 } : { dt: 1 / 60, iterations: 10 }), ...(release ? { releaseSlidingAnchors: true } : {}) });
  try {
    const frictions = new Map<number, number>();
    const add = (b: Body | null, mu: number) => { frictions.set(raw(b!).index, mu); return b!; };
    let bodies: Body[], top: number, size: number;
    if (hollow) {
      const MAJOR = 1.4, MINOR = 0.35, BALL = 0.16;
      add(world.addBox({ size: [10, 1, 10], position: [0, -0.5, 0], fixed: true }), 0.5);
      const torus = new AnalyticField({ kind: 'torus', majorRadius: MAJOR, minorRadius: MINOR });
      torus.seeds = curvatureSeeds(torus, { candidateCount: 500 });
      const ring = add(world.addBox({ size: [1, 1, 1], position: [0, MINOR, 0], fixed: true }), 0.5);
      const start = (i: number): [number, number, number] => {
        const layer = Math.floor(i / 9), shift = layer % 2 ? 0.1 : -0.1;
        return [((i % 3) - 1) * 0.4 + shift, 1.2 + layer * 0.4, ((Math.floor(i / 3) % 3) - 1) * 0.4 + shift];
      };
      bodies = Array.from({ length: 40 }, (_, i) => add(world.addSphere({ radius: BALL, position: start(i), friction: 0.4 }), 0.4));
      await enableSdf(release, () => world.enableSdfCollisions([{ body: ring, field: torus }]));
      top = 0; size = BALL;
    } else {
      add(world.addBox({ size: [8, 0.4, 8], position: [0, -0.2, 0], fixed: true, friction: 0.5 }), 0.5);
      bodies = [];
      for (let i = 0; i < 27; i++) bodies.push(add(world.addBox({ size: [0.3, 0.3, 0.3], position: [((i % 3) - 1) * 0.4, 0.3 + Math.floor(i / 9) * 0.4, ((Math.floor(i / 3) % 3) - 1) * 0.4], friction: 0.5 }), 0.5));
      await enableSdf(release, () => world.enableSdfCollisions());
      top = 0; size = 0.15;
    }
    let total = 0, peak = 0, peakStep = 0, steps = 0, deepest = 0;
    const by: number[] = [];
    const lost = new Set<number>();
    for (let s = 1; s <= 600; s++) {
      world.step();
      const n = atCone(await world.solver.readContactList(), (slot) => frictions.get(slot) ?? 0.5);
      total += n;
      if (n > 0) steps++;
      if (n > peak) { peak = n; peakStep = s; }
      if (s % 50 === 0) {
        by.push(n);
        await world.read();
        for (const b of bodies) {
          if (!b.position.every(Number.isFinite) || b.position[1] < top - 1) lost.add(raw(b).index);
          else deepest = Math.max(deepest, top - (b.position[1] - size));
        }
      }
    }
    await world.read();
    const moving = bodies.filter((b) => Math.hypot(...b.velocity) > 0.5).length;
    return { total, peak, peakStep, steps, by, lost: lost.size, deepest, moving, positions: bodies.map((b) => [...b.position]) };
  } finally {
    world.destroy();
  }
}

if (want('i7')) {
  for (const scene of ['sdf-hollow', 'pile of 27 SDF boxes'] as const) {
    const on = await populated(scene, true), off = await populated(scene, false);
    let d = 0;
    on.positions.forEach((p, i) => { d = Math.max(d, Math.hypot(p[0] - off.positions[i][0], p[1] - off.positions[i][1], p[2] - off.positions[i][2])); });
    const line = (r: typeof on) => `at the cone with a stick bit ${r.total} over 600 steps (in ${r.steps}), peak ${r.peak} at step ${r.peakStep}; at steps 50, ..., 600: ${r.by.join(', ')}; lost ${r.lost}, deepest ${mm(r.deepest)} mm below the floor top (every 50 steps), ${r.moving} faster than 0.5 m/s at the end`;
    console.log(`item 7, ${scene}, option: ${line(on)}\nitem 7, ${scene}, default: ${line(off)}\nitem 7, ${scene}: largest end-pose difference ${mm(d)} mm`);
  }
}

// ---- Item 8 -----------------------------------------------------------------------------------------------------------

if (want('i8')) {
  const lines: string[] = [];
  for (const slope of [0, 20]) for (const it of [10, 40]) {
    const key = `${slope ? '20°' : 'flat'} ${it}`;
    const g = gpuCells.get(key), gOff = gpuCells.get(`${key} default`);
    const ref = sdfReferencePush(slope, 1 / 60, it, true), refOff = sdfReferencePush(slope, 1 / 60, it, false);
    const r = (x: typeof ref) => (x.stop ? `stop ${x.stop}, ${mm(x.along)} mm` : 'no stop');
    lines.push(`${slope ? '20°' : 'flat'}, dt 1/60, ${it} it: option GPU ${g ? show(g) : 'not run'}, reference ${r(ref)} (stop < 1e-3 m/s); default GPU ${gOff ? show(gOff) : 'not run'}, reference ${r(refOff)}`);
  }
  console.log(`item 8:\n${lines.join('\n')}`);
}

// ---- Item 9 -----------------------------------------------------------------------------------------------------------

if (want('i9')) {
  const ringOn = (world: World, q: Quat, at: (h: number) => [number, number, number]) => [world.addBox({ size: [1.7, 0.4, 1.7], position: at(0.201), rotation: q, friction: 0.5 })!];
  const torus = new AnalyticField({ kind: 'torus', majorRadius: 0.65, minorRadius: 0.2 });
  torus.seeds = Array.from({ length: 16 }, (_, i) => [0.85 * Math.cos((i * Math.PI) / 8), 0, 0.85 * Math.sin((i * Math.PI) / 8)]);
  const lines: string[] = [];
  for (const release of [false, true]) {
    const r = await push(0, { dt: 1 / 30, iterations: 10, release }, ringOn, (w, bodies) => w.enableSdfCollisions([{ body: bodies[0], field: torus }]));
    lines.push(`${release ? 'option' : 'default'}: ${show(r)}, sticking contacts with an anchor from before the push at the stop ${r.stale} of ${r.contacts}`);
  }
  console.log(`item 9, ring on the box floor, dt 1/30, 10 it: ${lines.join('; ')}`);
}

console.log(missed.length ? `MISSED (as at 4ae644b's first run):\n  ${missed.join('\n  ')}` : 'no bound missed');
process.exit(0);
