// STE-3764: why a box pushed from rest is drawn back after it stops, and releaseSlidingAnchors
// (src/avbd3d/gpu/wgsl-release-sliding-anchors.ts, Solver.releaseSlidingAnchors). The per-step contact readout on the
// GPU and in the CPU reference, the GPU flags the flat difference is not, and the option against the default.
// Headless Dawn (M4 Max only) and the reference; poses, no timings. Box: a 0.3 m cube of density 1 (0.027 kg), μ 0.5,
// g 9.81, rested 60 steps, then 2 m/s with its contact history kept.
//
//   node --experimental-transform-types --no-warnings scripts/release-sliding-anchors.ts [trace] [dense] [incline] [ref] [flags] [variants]
//
// Readout line (the box's pair, after each step): s and v along the push; each contact's stick bit (S or .); how far
// the floor-side anchor has moved since the push (the box-local one cannot move); C0 along the push (the step-start
// error, mean over the contacts); the friction on the box along the push over μΣ|λ_n| (−1: at the cone, against the
// push); the largest tangential penalty.
//
// These parts were first run in scratch on 2026-12-05 (docs/FINDINGS.md "A box drawn back after it stops"), each with
// its expectation written before it ran; the outcomes:
//   trace    flat dt 1/30, 10 and 40 it: stick bits and anchors kept through the slide, C0 the distance slid (held);
//            after the stop friction at the cone pulling back (MISSED: friction is about 0, 0.007 μN; the box moves
//            back by (1 − α)·C0 a step, 0.1125 m/s predicted against 0.111-0.113 measured, C0 decaying as 0.99^k).
//            dt 1/60: two contacts clear in the push's first step (held: penalty β·32 mm = 320), no pull-back (held).
//            The first version compared the box-local anchor (it cannot move); `dense` and the readout use B's.
//   incline  20°, dt 1/60: anchors refreshed from the second step, so the overshoot is not stale anchors (MISSED: all
//            four stick bits and the rest anchors kept through the up-slide; the slide back is 0.01 × C0 / dt, 141.3
//            mm/s predicted and read; friction at +0.746 μN up the slope from the second step after the stop).
//   ref      the reference does the same as the GPU, within 10% (held on the incline, figure for figure; MISSED on the
//            flat: the reference's keys change at the second step, its reference face flipping, so its contacts start
//            fresh, ramp to 515 and slide 3.1× Coulomb at 10 iterations, with no pull-back).
//   flags    the flat difference is massPenalty (MISSED: no single flag; with massPenalty, startAtRest, reuseContacts
//            and matchNearest all off the GPU's keys change at the first step and it slides 1271.3 mm, the reference's
//            1271.7; with any one of them on, the pull-back).
//   variants the option (then a scratch rewrite of the contacts module through shaders.contacts) moves under 1 mm after
//            a stop (MISSED as a 3D distance, 3.7-4.6 mm, which the default shows too; held along the slide, at most
//            0.21 mm, the rest along the normal); the slide back down 20° under 15 mm (held, at most 0.21 mm); a box at
//            rest on 20°, a stack of 10 and a 3 × 3 × 3 pile within 0.1 mm of the default (held, 0.01 mm).
// Expected of this committed script's first run: every default figure as in scratch to 0.1 mm, and the option's as
// the scratch rewrite's to 0.01 mm (the same lines, compiled through the option instead of shaders.contacts).

import { World } from '../src/lib/index.ts';
import type { Body, Quat } from '../src/lib/index.ts';
import { CONTACT_WORDS, K_LAM, K_PEN, K_RA, K_RB, M_GEO, MANIFOLD_WORDS, STICK_BIT } from '../src/avbd3d/gpu/layout.ts';
import type { BodyField } from '../src/avbd3d/gpu/layout.ts';
import { Rigid } from '../src/avbd3d/ref/body.ts';
import { Manifold } from '../src/avbd3d/ref/manifold.ts';
import { Solver } from '../src/avbd3d/ref/solver.ts';
import { device, skip } from '../tests-gpu/device.ts';

const parts = process.argv.slice(2);
const want = (p: string) => parts.length === 0 || parts.includes(p);
if (!device && parts.some((p) => p !== 'ref')) {
  console.log(`skipped: ${skip}`);
  process.exit(0);
}
if (device) {
  const info = device.adapterInfo;
  const adapter = [info?.vendor, info?.architecture, info?.description].filter(Boolean).join(' · ') || 'unknown';
  console.log(`adapter: ${adapter}`);
  if (/swiftshader|llvmpipe|softpipe|software|cpu/i.test(adapter)) {
    console.log('STOP: a software adapter');
    process.exit(1);
  }
}

const G = 9.81, MU = 0.5, SIDE = 0.3;
type V = number[];
const dot = (a: ArrayLike<number>, b: ArrayLike<number>) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const cross = (a: V, b: V) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const norm = (a: V) => { const l = Math.hypot(a[0], a[1], a[2]); return a.map((x) => x / l); };
/** The contact basis (layout.ts orthonormal; UP_AWARE_CONTACT_BASIS is off). */
function basis(n: V): V[] {
  const t1 = norm(Math.abs(n[0]) > Math.abs(n[2]) ? [-n[1], n[0], 0] : [0, -n[2], n[1]]);
  return [n, t1, cross(n, t1)];
}

type Raw = { index: number; state: { velocity: number[] } };
const raw = (b: Body) => b as unknown as Raw;
function pushKeep(world: World, b: Body, v: V) {
  raw(b).state = { ...raw(b).state, velocity: v };
  const rigid = (world as unknown as { rigid(b: Body): Rigid }).rigid(b);
  world.solver.patchBody(raw(b).index, new Set<BodyField>(['velocity']), rigid, { freshContacts: false });
}

type C = { feature: number; stick: boolean; rB: V; c0: V; pen: V; lam: V; n: V };
/** The pair (a, b)'s contacts from the last step, with C0 (readContactList leaves it out). */
async function contacts(world: World, a: number, b: number): Promise<C[]> {
  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  const s = world.solver as any;
  const counters = await s.readCounters();
  const pairs = Math.min(counters.manifolds, s.manifoldCapacity), points = Math.min(counters.contacts, s.contactCapacity);
  const last = 1 - s.storage.parity;
  const [mw, cw] = await Promise.all([s.read(s.storage.manifoldBuffers[last], pairs * MANIFOLD_WORDS * 4), s.read(s.storage.contactBuffers[last], points * CONTACT_WORDS * 4)]);
  const mu = new Uint32Array(mw), mf = new Float32Array(mw), cu = new Uint32Array(cw), cf = new Float32Array(cw);
  const out: C[] = [];
  for (let m = 0; m < pairs; m++) {
    const o = m * MANIFOLD_WORDS;
    if (mu[o] !== a || mu[o + 1] !== b) continue;
    const n = [...mf.subarray(o + M_GEO, o + M_GEO + 3)];
    for (let c = mu[o + 2]; c < mu[o + 2] + (mu[o + 3] & 15); c++) {
      const k = c * CONTACT_WORDS, key = cu[k + K_RA + 3];
      out.push({ feature: (key & ~STICK_BIT) >>> 0, stick: (key & STICK_BIT) !== 0, rB: [...cf.subarray(k + K_RB, k + K_RB + 3)],
        c0: [cf[k + K_RB + 3], cf[k + K_PEN + 3], cf[k + K_LAM + 3]], pen: [...cf.subarray(k + K_PEN, k + K_PEN + 3)], lam: [...cf.subarray(k + K_LAM, k + K_LAM + 3)], n });
    }
  }
  return out.sort((p, q) => p.feature - q.feature);
}

/** One readout line. `sg` is +1 when the box is the pair's A (the GPU's a > b; the reference's bodyA). */
function line(k: number, s: number, v: number, cs: { feature: number; stick: boolean; rB: V; c0: V; lam: V; pen: V }[], t: V[], ref: Map<number, V>, dir: V, sg = 1) {
  let anchor = 0, c0 = 0, fd = 0, ln = 0, pen = 0, fresh = 0;
  for (const c of cs) {
    const r = ref.get(c.feature);
    if (r) anchor = Math.max(anchor, Math.hypot(c.rB[0] - r[0], c.rB[1] - r[1], c.rB[2] - r[2])); else fresh++;
    c0 += (sg * (c.c0[1] * dot(t[1], dir) + c.c0[2] * dot(t[2], dir))) / cs.length;
    fd += -sg * (c.lam[1] * dot(t[1], dir) + c.lam[2] * dot(t[2], dir));
    ln += Math.abs(c.lam[0]);
    pen = Math.max(pen, c.pen[1], c.pen[2]);
  }
  return `${String(k).padStart(4)}: s ${(s * 1000).toFixed(1).padStart(7)} mm v ${(v * 1000).toFixed(1).padStart(7)} mm/s | stick ${cs.map((c) => (c.stick ? 'S' : '.')).join('')}${fresh ? ` new ${fresh}` : ''} | anchor moved ${(anchor * 1000).toFixed(2).padStart(7)} mm | C0·dir ${(c0 * 1000).toFixed(2).padStart(8)} mm | friction/μN ${(ln > 0 ? fd / (MU * ln) : NaN).toFixed(3).padStart(6)} | pen_t ${pen.toPrecision(3)}`;
}

type Run = { dt: number; iterations: number; incline: number; reset?: boolean; release?: boolean; params?: Record<string, boolean>; steps: number; show: (k: number, stop: number) => boolean };

/** The World (Y up): a fixed plane turned `incline` degrees about z, the box on it; the readout after the push. */
async function gpuTrace(o: Run) {
  const world = await World.create({ device: device!, maxBodies: 8, sleep: false, dt: o.dt, iterations: o.iterations, gravity: [0, -G, 0], frictionPenaltyReset: o.reset ?? false, releaseSlidingAnchors: o.release ?? false });
  Object.assign(world.solver.params, o.params ?? {});
  const th = (o.incline * Math.PI) / 180;
  const q: Quat = [0, 0, Math.sin(th / 2), Math.cos(th / 2)];
  const dir = [Math.cos(th), Math.sin(th), 0], normal = [-Math.sin(th), Math.cos(th), 0];
  world.addBox({ size: [30, 1, 4], position: [0, 10, 0], rotation: q, fixed: true, friction: MU });
  const box = world.addBox({ size: [SIDE, SIDE, SIDE], position: [0, 10, 0].map((c, i) => c - 5 * dir[i] + (0.5 + SIDE / 2) * normal[i]) as [number, number, number], rotation: q, friction: MU })!;
  for (let s = 0; s < 60; s++) world.step();
  await world.read();
  const a = raw(box).index; // the plane is slot 0
  const pre = await contacts(world, a, 0);
  const ref = new Map(pre.map((c) => [c.feature, c.rB]));
  const p0 = dot(box.position, dir);
  const lines = [`GPU dt 1/${Math.round(1 / o.dt)}, ${o.iterations} it, ${o.incline ? `incline ${o.incline}° (dir up the slope)` : 'flat'}${o.reset ? ', frictionPenaltyReset' : ''}${o.release ? ', releaseSlidingAnchors' : ''}${o.params ? ' ' + JSON.stringify(o.params) : ''}: γ ${world.solver.params.gamma}, β ${world.solver.params.betaLin}`,
    line(0, 0, dot(box.velocity, dir), pre, basis(pre[0].n), ref, dir)];
  pushKeep(world, box, dir.map((x) => 2 * x));
  let stop = 0;
  for (let k = 1; k <= o.steps; k++) {
    world.step();
    await world.read();
    const v = dot(box.velocity, dir);
    if (!stop && v <= 0) stop = k;
    if (o.show(k, stop)) {
      const cs = await contacts(world, a, 0);
      lines.push(line(k, dot(box.position, dir) - p0, v, cs, basis(cs[0].n), ref, dir) + (k === stop ? '  <- stop' : ''));
    }
  }
  world.destroy();
  console.log(lines.join('\n'));
}

if (want('trace')) {
  for (const dt of [1 / 30, 1 / 60]) for (const iterations of [10, 40]) {
    await gpuTrace({ dt, iterations, incline: 0, steps: 300, show: (k, st) => k <= 3 || (st > 0 && k <= st + 3 && k >= st - 2) || k % 50 === 0 || (k <= 30 && k % 5 === 0) });
  }
}
if (want('dense')) {
  await gpuTrace({ dt: 1 / 30, iterations: 10, incline: 0, steps: 60, show: (k) => k <= 2 || (k >= 10 && k <= 50) });
  await gpuTrace({ dt: 1 / 60, iterations: 10, incline: 0, steps: 40, show: (k) => k <= 3 || k >= 18 });
  await gpuTrace({ dt: 1 / 30, iterations: 10, incline: 0, reset: true, steps: 60, show: (k) => k <= 2 || (k >= 10 && k <= 20) || k % 10 === 0 });
}
if (want('incline')) {
  for (const [iterations, reset, release] of [[10, false, false], [40, false, false], [10, true, false], [10, false, true]] as [number, boolean, boolean][]) {
    await gpuTrace({ dt: 1 / 60, iterations, reset, release, incline: 20, steps: 200, show: (k) => k <= 3 || (k >= 12 && k <= 40) || k % 20 === 0 });
  }
}

/** The reference (z up): a fixed ramp turned about −y so that +x tilts up, the box on it; the same readout. */
function refTrace(dt: number, iterations: number, incline: number, steps: number, show: (k: number, stop: number) => boolean, release = false) {
  const s = new Solver();
  s.dt = dt;
  s.gravity = -G;
  s.iterations = iterations;
  s.releaseSlidingAnchors = release;
  const th = (incline * Math.PI) / 180;
  const q = [0, -Math.sin(th / 2), 0, Math.cos(th / 2)];
  const dir = [Math.cos(th), 0, Math.sin(th)], normal = [-Math.sin(th), 0, Math.cos(th)];
  const floor = new Rigid(s, [30, 4, 1], 0, MU, [0, 0, 0]);
  floor.positionAng.set(q);
  const box = new Rigid(s, [SIDE, SIDE, SIDE], 1, MU, [0, 1, 2].map((i) => -5 * dir[i] + (0.5 + SIDE / 2) * normal[i]));
  box.positionAng.set(q);
  const manifold = () => s.forces.find((f) => f instanceof Manifold) as Manifold;
  const read = (k: number, p0: number, ref: Map<number, V>) => {
    const m = manifold();
    const sg = m.bodyA === box ? 1 : -1;
    const b = m.basis;
    const cs = m.contacts.map((c) => ({ feature: c.feature, stick: c.stick, rB: [...(sg > 0 ? c.rB : c.rA)], c0: [...c.C0], lam: [...c.lambda], pen: [...c.penalty] }));
    return line(k, dot(box.positionLin, dir) - p0, dot(box.velocityLin, dir), cs, [[b[0], b[1], b[2]], [b[3], b[4], b[5]], [b[6], b[7], b[8]]], ref, dir, sg) + ` keys ${m.contacts.map((c) => c.feature.toString(16)).join(',')}`;
  };
  for (let k = 0; k < 60; k++) s.step();
  const m0 = manifold();
  const ref = new Map<number, V>(m0.contacts.map((c) => [c.feature, [...(m0.bodyA === box ? c.rB : c.rA)]]));
  const p0 = dot(box.positionLin, dir);
  const out = [`reference dt 1/${Math.round(1 / dt)}, ${iterations} it, ${incline ? `incline ${incline}°` : 'flat'}${release ? ', releaseSlidingAnchors' : ''}`, read(0, p0, ref)];
  box.velocityLin.set(dir.map((x) => 2 * x));
  let stop = 0;
  for (let k = 1; k <= steps; k++) {
    s.step();
    if (!stop && dot(box.velocityLin, dir) <= 0) stop = k;
    if (show(k, stop)) out.push(read(k, p0, ref) + (k === stop ? '  <- stop' : ''));
  }
  console.log(out.join('\n'));
}

if (want('ref')) {
  for (const dt of [1 / 30, 1 / 60]) for (const iterations of [10, 40]) refTrace(dt, iterations, 0, 300, (k, st) => k <= 3 || (st > 0 && k >= st - 2 && k <= st + 3) || (k <= 50 && k % 5 === 0) || k % 50 === 0);
  for (const iterations of [10, 40]) for (const release of [false, true]) refTrace(1 / 60, iterations, 20, 200, (k) => k <= 3 || (k >= 13 && k <= 22) || k % 20 === 0, release);
}

if (want('flags')) {
  const all = { massPenalty: false, startAtRest: false, reuseContacts: false, matchNearest: false };
  const sets: Record<string, boolean>[] = [{ massPenalty: false }, { startAtRest: false }, { reuseContacts: false }, { matchNearest: false }, all];
  for (const on of Object.keys(all)) sets.push({ ...all, [on]: true });
  for (const params of sets) await gpuTrace({ dt: 1 / 30, iterations: 10, incline: 0, params, steps: 60, show: (k, st) => k <= 3 || (st > 0 && k >= st - 1 && k <= st + 2) || k % 20 === 0 });
}

/** Rested 60 steps on a fixed plane tilted `deg` (z up, GpuSolver3D from the reference), 2 m/s along it: the stop, and the moves from the stop pose over the next 300 steps (along the push and along the normal). */
async function push(release: boolean, reset: boolean, dt: number, iterations: number, deg: number) {
  const { GpuSolver3D } = await import('../src/avbd3d/gpu/solver.ts');
  const { BODY_FLOATS } = await import('../src/avbd3d/gpu/layout.ts');
  const s = new Solver();
  s.dt = dt;
  s.gravity = -G;
  s.iterations = iterations;
  const th = (deg * Math.PI) / 180;
  const q = [0, -Math.sin(th / 2), 0, Math.cos(th / 2)];
  const dir = [Math.cos(th), 0, Math.sin(th)], normal = [-Math.sin(th), 0, Math.cos(th)];
  const floor = new Rigid(s, [30, 4, 1], 0, MU, [0, 0, 0]);
  floor.positionAng.set(q);
  const box = new Rigid(s, [SIDE, SIDE, SIDE], 1, MU, [0, 1, 2].map((i) => -5 * dir[i] + (0.5 + SIDE / 2) * normal[i]));
  box.positionAng.set(q);
  const g = new GpuSolver3D(device!, s, { releaseSlidingAnchors: release, frictionPenaltyReset: reset });
  try {
    const slot = g.gpuIndex(s.bodies.indexOf(box));
    const state = async () => {
      const r = await g.readBodies();
      return { p: [r[slot * BODY_FLOATS], r[slot * BODY_FLOATS + 1], r[slot * BODY_FLOATS + 2]], v: [r[slot * BODY_FLOATS + 32], r[slot * BODY_FLOATS + 33], r[slot * BODY_FLOATS + 34]] };
    };
    for (let k = 0; k < 60; k++) g.step();
    const p0 = dot((await state()).p, dir);
    box.velocityLin.set(dir.map((x) => 2 * x));
    g.patchBody(slot, new Set<BodyField>(['velocity']), box, { freshContacts: false });
    let stop = 0, at: V = [], dist = 0;
    for (let k = 1; k <= 200 && !stop; k++) {
      g.step();
      const st = await state();
      if (dot(st.v, dir) <= 0) { stop = k; at = st.p; dist = dot(st.p, dir) - p0; }
    }
    let along = 0, off = 0;
    for (let k = 1; k <= 300; k++) {
      g.step();
      const st = await state();
      const d = [0, 1, 2].map((i) => st.p[i] - at[i]);
      along = Math.max(along, Math.abs(dot(d, dir)));
      off = Math.max(off, Math.abs(dot(d, normal)));
    }
    return `stop ${stop} at ${(dist * 1000).toFixed(1)} mm, then ${(along * 1000).toFixed(2)} mm along, ${(off * 1000).toFixed(2)} mm along the normal`;
  } finally {
    g.destroy();
  }
}

/** The largest move of any listed body from its step-60 pose over steps 60-600 (dt 1/60, 10 it, z up, read every 10th step). */
async function still(release: boolean, reset: boolean, build: (s: Solver) => Rigid[]) {
  const { GpuSolver3D } = await import('../src/avbd3d/gpu/solver.ts');
  const { BODY_FLOATS } = await import('../src/avbd3d/gpu/layout.ts');
  const s = new Solver();
  s.dt = 1 / 60;
  s.gravity = -G;
  s.iterations = 10;
  const bodies = build(s);
  const g = new GpuSolver3D(device!, s, { releaseSlidingAnchors: release, frictionPenaltyReset: reset });
  try {
    const slots = bodies.map((b) => g.gpuIndex(s.bodies.indexOf(b)));
    let ref: V[] = [], worst = 0;
    for (let k = 1; k <= 600; k++) {
      g.step();
      if (k >= 60 && k % 10 === 0) {
        const r = await g.readBodies();
        const ps = slots.map((j) => [r[j * BODY_FLOATS], r[j * BODY_FLOATS + 1], r[j * BODY_FLOATS + 2]]);
        if (k === 60) ref = ps;
        else ps.forEach((p, i) => { worst = Math.max(worst, Math.hypot(p[0] - ref[i][0], p[1] - ref[i][1], p[2] - ref[i][2])); });
      }
    }
    return worst;
  } finally {
    g.destroy();
  }
}
const ground = (s: Solver) => new Rigid(s, [100, 100, 1], 0, MU, [0, 0, 0]);
const STILL: [string, (s: Solver) => Rigid[]][] = [
  ['box at rest on 20°', (s) => {
    const th = (20 * Math.PI) / 180, q = [0, -Math.sin(th / 2), 0, Math.cos(th / 2)];
    const ramp = new Rigid(s, [30, 4, 1], 0, MU, [0, 0, 0]);
    ramp.positionAng.set(q);
    const b = new Rigid(s, [SIDE, SIDE, SIDE], 1, MU, [-Math.sin(th) * 0.65, 0, Math.cos(th) * 0.65]);
    b.positionAng.set(q);
    return [b];
  }],
  ['stack of 10', (s) => { ground(s); return Array.from({ length: 10 }, (_, i) => new Rigid(s, [1, 1, 1], 1, MU, [0, 0, 1 + i])); }],
  ['pile 3 × 3 × 3', (s) => { ground(s); const out: Rigid[] = []; for (let z = 0; z < 3; z++) for (let y = -1; y <= 1; y++) for (let x = -1; x <= 1; x++) out.push(new Rigid(s, [1, 1, 1], 1, MU, [x * 1.02, y * 1.02, 1 + z])); return out; }],
];

if (want('variants')) {
  for (const reset of [false, true]) for (const release of [false, true]) {
    const out: string[] = [];
    for (const [dt, iterations] of [[1 / 30, 10], [1 / 30, 40], [1 / 60, 10], [1 / 60, 40]]) out.push(`flat 1/${Math.round(1 / dt)} ${iterations} it: ${await push(release, reset, dt, iterations, 0)}`);
    for (const iterations of [10, 40]) out.push(`incline 20° 1/60 ${iterations} it: ${await push(release, reset, 1 / 60, iterations, 20)}`);
    for (const [name, build] of STILL) out.push(`${name}: moved ${((await still(release, reset, build)) * 1000).toFixed(3)} mm over steps 60-600`);
    console.log(`${release ? 'releaseSlidingAnchors' : 'default'}${reset ? ', frictionPenaltyReset' : ''}:\n  ${out.join('\n  ')}`);
  }
}
process.exit(0);
