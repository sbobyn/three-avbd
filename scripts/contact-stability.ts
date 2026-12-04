// Rigid contact stability probes (STE-3702; docs/FINDINGS.md 2026-12-04 "Hull and box contact stability"). Each case
// builds one scene in the 3D CPU reference (z up) and runs it there in f64 (`--mode ref`), there with every body's
// state rounded to f32 after each step (`--mode f32`), or on GpuSolver3D seeded from it (`--mode gpu`, the World's
// default GPU options, `--params '{...}'` to change them; `--ref-options` turns the GPU-only rules off; `--stability
// '{...}'` its contact-stability variants, src/avbd3d/gpu/wgsl-stability.ts; `--hull-vertices` opt-in hull vertex
// contacts, src/avbd3d/gpu/wgsl-hull-vertices.ts).
//
//   node --experimental-transform-types scripts/contact-stability.ts <case> [--mode ref|f32|gpu] [options]
//
//   pour   4,096 bodies (0.1 m cubes, or `--hulls` 0.1 m hulls of four shapes, `--hull-scale`) thrown into a closed room
//          of six fixed boxes; counts bodies lost (faster than 15 m/s or past a wall), the fastest seen (every 10th
//          step) and prints the first ones. `--hull <shape>` only that shape, `--only-hulls` no boxes. `--n`, `--seed`,
//          `--steps`; `--trace i` prints body i (and on the GPU its contacts) every step from `--trace-from` until it is
//          lost. Slow in the reference (minutes). `--every-step` reads and adapts storage every step, as a World does
//          (read every 10th step, a pour can overflow contact storage between reads); with it, the lost bodies are
//          also counted by kind, slower (sinking) or faster than 15 m/s.
//   drop   one body (`--box '[x,y,z]'` or `--hull <shape>`) dropped turned at random onto a floor at `--v` m/s,
//          `--trials` times: how many end below the floor's top or leave faster than they came.
//   hit    a 0.18 m box at `--v` m/s hits a light body (`--light box|tetrahedron`) in zero gravity: its top speed.
//   slap   a 0.4 m cube pivoting on one edge slaps onto its face at `--w` rad/s: depth below its own rest.
//   slide  a box slides at 3 m/s across a dynamic slab; `--y-up` builds the same scene with y up (GPU only).
//   stack  a 10-box stack, each box turned 17° more about up, 600 steps; `--y-up` as above. Counts contact basis
//          branch changes per pair (the rule the GPU's shader uses, or `--legacy-count` orthonormal()'s).
//   stop   a 0.4 m box set down sliding at `--v` m/s (μ `--mu`) at each of `--headings` degrees from the basis's x axis
//          on a fixed floor (or `--slab`, a dynamic slab whose face gives a noisy normal); `--y-up` as above. Its
//          stopping distance against v² / (2 μ g) and how far off its heading it ends.
//   fused  the 1,000-box dense drop of scripts/sleep-s2b.ts (reference only): its deepest contact and how many are
//          deeper than 0.1 m each second for `--seconds`.
//
// `--refopts '{...}'` sets reference Solver fields (alpha, dt, depenetrationSpeed, deepAlpha, deepDepth); with a dt in
// it or in `--params`, every case keeps its duration in seconds.
//
// M4 Max numbers in FINDINGS; nothing here is a claim for other hardware.

import { device, skip } from '../tests-gpu/device.ts';
import { Solver } from '../src/avbd3d/ref/solver.ts';
import { Rigid } from '../src/avbd3d/ref/body.ts';
import { Manifold } from '../src/avbd3d/ref/manifold.ts';
import { transform, vec3 } from '../src/avbd3d/ref/math.ts';
import { hull } from '../src/avbd3d/shapes.ts';
import { convexHull, type HullShape } from '../src/avbd3d/hull.ts';
import { GpuSolver3D, gpuParams3D, REF_UP } from '../src/avbd3d/gpu/solver.ts';
import { BODY_FLOATS, B_ANGVEL, B_VEL, UP_AWARE_CONTACT_BASIS } from '../src/avbd3d/gpu/layout.ts';
import { random } from '../tests/helpers/meshes.ts';
import type { Body } from '../src/lib/index.ts';

type V = number[];
const which = process.argv[2] ?? '';
const arg = (k: string, d: string) => { const i = process.argv.indexOf(k); return i > 0 ? process.argv[i + 1] : d; };
const flag = (k: string) => process.argv.includes(k);
const mode = arg('--mode', 'ref');
const unit = (a: V) => { const n = Math.hypot(a[0], a[1], a[2]); return a.map((x) => x / n); };
const axisAngle = (axis: V, a: number) => { const u = unit(axis); const s = Math.sin(a / 2); return [u[0] * s, u[1] * s, u[2] * s, Math.cos(a / 2)]; };
const REF_OPTIONS = { matchNearest: false, faceBias: false, reuseContacts: false, startAtRest: false, massPenalty: false, contactMargin: 0 };

/** The hull shapes of tests-gpu/box-hull-mesh.gpu.test.ts, unit size. */
function hullPoints(): Record<string, number[]> {
  const rand = random(7);
  const prism: number[] = [];
  for (let k = 0; k < 6; k++) for (const y of [-0.6, 0.6]) prism.push(Math.cos((k * Math.PI) / 3), y, Math.sin((k * Math.PI) / 3));
  const irregular: number[] = [];
  for (let k = 0; k < 20; k++) { const u = unit([rand() - 0.5, rand() - 0.5, rand() - 0.5]); irregular.push(u[0], 0.7 * u[1], 0.9 * u[2]); }
  return { tetrahedron: [0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1], octahedron: [1, 0, 0, -1, 0, 0, 0, 1, 0, 0, -1, 0, 0, 0, 1, 0, 0, -1], prism, irregular };
}
const hullOf = (name: string, s: number): HullShape => convexHull(hullPoints()[name].map((x) => x * s))!;

/** The GPU solver run() is stepping (for traces), or null. */
let current: GpuSolver3D | null = null;

/** Steps a scene built in `ref` in the chosen mode; `each` sees every step's bodies (GPU layout, z up). */
async function run(ref: Solver, steps: number, each: (bodies: Float32Array | null, step: number) => void | Promise<void>, read = 1, options: { up?: V; gravity?: number } = {}) {
  if (mode === 'gpu') {
    if (!device) throw new Error(`GPU unavailable: ${skip}`);
    const gpu = new GpuSolver3D(device, ref, { spatialSort: false, overflowGuard: 'hold', stability: JSON.parse(arg('--stability', 'null')) ?? undefined, hullVertexContacts: flag('--hull-vertices') });
    current = gpu;
    Object.assign(gpu.params, gpuParams3D(), { up: options.up ?? REF_UP, gravity: options.gravity ?? ref.gravity }, flag('--ref-options') ? REF_OPTIONS : {}, JSON.parse(arg('--params', '{}')));
    try {
      for (let s = 0; s < steps; s++) {
        gpu.step();
        if ((s + 1) % read === 0) {
          gpu.adapt(await gpu.readCounters());
          await each(await gpu.readBodies(), s + 1);
        }
      }
    } finally {
      gpu.destroy();
    }
    return;
  }
  Object.assign(ref, JSON.parse(arg('--refopts', '{}')));
  for (let s = 0; s < steps; s++) {
    ref.step();
    if (mode === 'f32') for (const b of ref.bodies) for (const a of [b.positionLin, b.positionAng, b.velocityLin, b.velocityAng]) for (let i = 0; i < a.length; i++) a[i] = Math.fround(a[i]);
    if ((s + 1) % read === 0) {
      const out = new Float32Array(ref.bodies.length * BODY_FLOATS);
      ref.bodies.forEach((b, i) => { out.set(b.positionLin, i * BODY_FLOATS); out.set(b.positionAng, i * BODY_FLOATS + 4); out.set(b.velocityLin, i * BODY_FLOATS + B_VEL); out.set(b.velocityAng, i * BODY_FLOATS + B_ANGVEL); });
      await each(out, s + 1);
    }
  }
}
/** Steps per 1/60 s at the dt given with --refopts or --params (default 1/60): scenes keep their durations. */
const per60 = Math.round(1 / 60 / (JSON.parse(arg('--refopts', '{}')).dt ?? JSON.parse(arg('--params', '{}')).dt ?? 1 / 60));
const speed = (d: Float32Array, i: number) => Math.hypot(d[i * BODY_FLOATS + B_VEL], d[i * BODY_FLOATS + B_VEL + 1], d[i * BODY_FLOATS + B_VEL + 2]);
const spin = (d: Float32Array, i: number) => Math.hypot(d[i * BODY_FLOATS + B_ANGVEL], d[i * BODY_FLOATS + B_ANGVEL + 1], d[i * BODY_FLOATS + B_ANGVEL + 2]);

async function pour() {
  const N = +arg('--n', '4096'), hulls = flag('--hulls'), scale = +arg('--hull-scale', '0.1');
  const names = Object.keys(hullPoints()).filter((n) => !flag('--hull') || n === arg('--hull', ''));
  const onlyHulls = flag('--only-hulls');
  const shapes = names.map((n) => hullOf(n, scale));
  const ref = new Solver();
  const half = 4;
  for (const a of [0, 1, 2]) for (const s of [-1, 1]) {
    const size = [2 * half + 2, 2 * half + 2, 2 * half + 2]; size[a] = 1;
    const position = [0, 0, 0]; position[a] = s * (half + 0.5);
    new Rigid(ref, size, 0, 0.4, position);
  }
  const kinds: string[] = [];
  const rand = random(+arg('--seed', '37'));
  // The first run of the WC-6 pour (box-hull-mesh.gpu.test.ts), z up: 16 × 16 columns 0.25 m apart, layers 0.36 m
  for (let k = 0; k < N; k++) {
    const i = k % 16, j = Math.floor(k / 16) % 16, l = Math.floor(k / 256);
    const rotation = axisAngle([rand() - 0.5, rand() - 0.5, rand() - 0.5], Math.PI * rand());
    const position = [-1.9 + 0.25 * i + 0.02 * rand(), -1.9 + 0.25 * j + 0.02 * rand(), -1.9 + 0.36 * l];
    const velocity = [3 * (rand() - 0.5), 3 * (rand() - 0.5), -2];
    if (hulls && (onlyHulls || k % 2 === 1)) {
      const si = (onlyHulls ? k : k >> 1) % shapes.length;
      hull(ref, shapes[si], 1, 0.4, position, rotation, velocity);
      kinds.push(`${names[si]} hull`);
    } else {
      const size = hulls ? [0.12 + 0.08 * rand(), 0.12 + 0.08 * rand(), 0.12 + 0.08 * rand()] : [0.1, 0.1, 0.1];
      const b = new Rigid(ref, size, 1, 0.4, position, velocity);
      b.positionAng.set(rotation);
      kinds.push(`box ${size.map((x) => x.toFixed(3))}`);
    }
  }
  const lost = new Map<number, string>();
  const byKind = new Map<string, number>();
  let top = 0;
  // --trace i: body i's state and (GPU) contacts every step from --trace-from until it is lost
  const traced = +arg('--trace', '-1'), from = +arg('--trace-from', '1');
  await run(ref, +arg('--steps', '300') * per60, async (d, step) => {
    if (traced >= 0 && step >= from && !lost.has(traced)) {
      const o = traced * BODY_FLOATS;
      console.log(`step ${step}: body ${traced} at ${[d![o], d![o + 1], d![o + 2]].map((x) => x.toFixed(3))}, ${speed(d!, traced).toFixed(2)} m/s, ${spin(d!, traced).toFixed(1)} rad/s`);
      if (current) for (const c of await current.readContactList()) {
        if (c.a !== traced && c.b !== traced) continue;
        console.log(`  ${c.a}-${c.b} feature ${c.feature.toString(16)} n ${[...c.normal].map((x) => x.toFixed(3))} pen ${[...c.pen].map((x) => x.toExponential(1))} λ ${[...c.lam].map((x) => x.toExponential(2))}${c.stick ? ' stick' : ''}`);
      }
    }
    for (let i = 6; i < 6 + N; i++) {
      const o = i * BODY_FLOATS;
      top = Math.max(top, speed(d!, i));
      const out = Math.max(Math.abs(d![o]), Math.abs(d![o + 1]), Math.abs(d![o + 2]));
      if (!lost.has(i) && (!(speed(d!, i) < 15) || !(out < half + 0.2))) {
        lost.set(i, `step ${step}: body ${i} (${kinds[i - 6]}) ${speed(d!, i).toFixed(2)} m/s, ${spin(d!, i).toFixed(1)} rad/s at ${[d![o], d![o + 1], d![o + 2]].map((x) => x.toFixed(2))}`);
        const kind = `${kinds[i - 6].startsWith('box') ? 'box' : kinds[i - 6]} ${speed(d!, i) < 15 ? 'sinking' : 'fast'}`;
        byKind.set(kind, (byKind.get(kind) ?? 0) + 1);
      }
    }
  }, traced >= 0 || flag('--every-step') ? 1 : 10 * per60);
  console.log(`pour (${mode}${flag('--ref-options') ? ', reference options' : ''}), ${N} ${hulls ? `boxes and ${scale} m hulls` : '0.1 m cubes'}, seed ${arg('--seed', '37')}${arg('--refopts', '') || arg('--params', '')}: ${lost.size} lost, fastest ${top.toFixed(1)} m/s (every 10th step)`);
  if (flag('--every-step')) console.log(`  read every step${flag('--hull-vertices') ? ', hullVertexContacts' : ''}: ${[...byKind].map(([k, n]) => `${n} ${k}`).join(', ') || 'none lost'}`);
  for (const line of [...lost.values()].slice(0, 6)) console.log(`  ${line}`);
}

async function drop() {
  const v = +arg('--v', '8'), trials = +arg('--trials', '100');
  const shape = flag('--hull') ? hullOf(arg('--hull', 'tetrahedron'), +arg('--hull-scale', '0.1')) : null;
  const size = JSON.parse(arg('--box', '[0.1,0.1,0.1]'));
  const rand = random(3);
  let through = 0, launched = 0, deepest = 0, top = 0;
  for (let t = 0; t < trials; t++) {
    const rotation = axisAngle([rand() - 0.5, rand() - 0.5, rand() - 0.5], Math.PI * rand());
    const ref = new Solver();
    new Rigid(ref, [4, 4, 1], 0, 0.4, [0, 0, -0.5]);
    if (shape) hull(ref, shape, 1, 0.4, [0, 0, 0.3], rotation, [0, 0, -v]);
    else new Rigid(ref, size, 1, 0.4, [0, 0, 0.3], [0, 0, -v]).positionAng.set(rotation);
    let low = 1, fast = 0, last = 0;
    await run(ref, 90 * per60, (d, step) => { low = Math.min(low, d![BODY_FLOATS + 2]); last = d![BODY_FLOATS + 2]; if (step > 4 * per60) fast = Math.max(fast, speed(d!, 1)); });
    deepest = Math.min(deepest, low);
    top = Math.max(top, fast);
    if (flag('--show')) console.log(`  trial ${t}: final centre height ${last.toFixed(4)} m, lowest ${low.toFixed(4)}`);
    if (last < 0) through++;
    else if (fast > v + 1) launched++;
  }
  console.log(`drop (${mode}${flag('--ref-options') ? ', reference options' : ''}${arg('--refopts', '') || arg('--params', '')}): ${shape ? `${arg('--hull', 'tetrahedron')} hull of ${arg('--hull-scale', '0.1')}` : `box ${size}`} at ${v} m/s, ${trials} drops: ${through} end below the floor's top, ${launched} launched (fastest after landing ${top.toFixed(2)} m/s); lowest centre ${deepest.toFixed(3)} m`);
}

async function hit() {
  const v = +arg('--v', '3'), trials = +arg('--trials', '40'), light = arg('--light', 'box'), ls = +arg('--size', '0.06');
  const tet = hullOf('tetrahedron', 0.1);
  const rand = random(5);
  let top = 0;
  for (let t = 0; t < trials; t++) {
    const ref = new Solver();
    ref.gravity = 0;
    const r1 = axisAngle([rand() - 0.5, rand() - 0.5, rand() - 0.5], Math.PI * rand());
    const r2 = axisAngle([rand() - 0.5, rand() - 0.5, rand() - 0.5], Math.PI * rand());
    const off = [(rand() - 0.5) * 0.1, (rand() - 0.5) * 0.1];
    if (light === 'tetrahedron') hull(ref, tet, 1, 0.4, [0, 0, 0], r1);
    else new Rigid(ref, [ls, ls * 0.8, ls * 1.2], 1, 0.4, [0, 0, 0]).positionAng.set(r1);
    new Rigid(ref, [0.18, 0.18, 0.18], 1, 0.4, [-0.25, off[0], off[1]], [v, 0, 0]).positionAng.set(r2);
    await run(ref, 60, (d) => { top = Math.max(top, speed(d!, 0)); }, 1, { gravity: 0 });
  }
  const ma = light === 'tetrahedron' ? tet.volume : ls ** 3 * 0.96, mb = 0.18 ** 3;
  console.log(`hit (${mode}): a ${light} of ${ma.toExponential(2)} kg hit by a 0.18 m box of ${mb.toExponential(2)} kg at ${v} m/s, ${trials} times: top speed ${top.toFixed(2)} m/s (elastic limit ${(2 * mb / (ma + mb) * v).toFixed(2)})`);
}

/** A 0.4 m cube with one bottom edge on the floor, turned `tilt` up from it and turning down at w (or flat at rest). */
function slapScene(w: number, tilt: number, margin: number) {
  const ref = new Solver();
  ref.gravity = -9.81;
  new Rigid(ref, [10, 10, 1], 0, 0.6, [0, 0, -0.5]);
  const h = 0.2, c = Math.cos(tilt), s = Math.sin(tilt);
  const edge = [h * c - h * s, 0, -h * s - h * c];
  const b = new Rigid(ref, [0.4, 0.4, 0.4], 1, 0.6, [-edge[0], 0, -edge[2] - margin]);
  b.positionAng.set([0, Math.sin(tilt / 2), 0, Math.cos(tilt / 2)]);
  b.velocityAng.set([0, -w, 0]);
  b.velocityLin.set([w * edge[2], 0, -w * edge[0]]);
  return ref;
}

async function slap() {
  const margin = mode === 'gpu' && !flag('--ref-options') ? 0.01 : 0;
  // Its own rest: the same cube set down flat, after 2 s
  let rest = 0;
  await run(slapScene(0, 0, margin), 120 * per60, (d) => { rest = d![BODY_FLOATS + 2]; }, 1, { gravity: -9.81 });
  for (const w of (arg('--w', '4,8,12')).split(',').map(Number)) {
    const z: number[] = [];
    await run(slapScene(w, (30 * Math.PI) / 180, margin), 120 * per60, (d) => { z.push(d![BODY_FLOATS + 2]); }, 1, { gravity: -9.81 });
    const low = Math.min(...z);
    console.log(`slap (${mode}${flag('--ref-options') ? ', reference options' : ''}${arg('--refopts', '') || arg('--params', '')}) at ${w} rad/s: deepest ${((rest - low) * 100).toFixed(2)} cm below its rest (${rest.toFixed(4)} m) at ${((z.indexOf(low) + 1) / (60 * per60)).toFixed(3)} s; ${[30, 60, 120].map((k) => ((rest - z[k * per60 - 1]) * 100).toFixed(2)).join(' / ')} cm at 0.5 / 1 / 2 s`);
  }
}

/** z-up scene coordinates, or the same scene with y up: (x, y, z) -> (x, z, -y). */
const yUp = flag('--y-up');
const sw = (v: V) => (yUp ? [v[0], v[2], -v[1]] : v);
const swq = (q: V) => (yUp ? [q[0], q[2], -q[1], q[3]] : q);
const unsw = (v: ArrayLike<number>) => (yUp ? [v[0], -v[2], v[1]] : [v[0], v[1], v[2]]);
const sizeUp = (v: V) => sw(v).map(Math.abs);
/** Which t1 the shader's basis takes for n (1: from x, 2: from z of the permuted normal). */
const branch = (n: V) => (yUp && UP_AWARE_CONTACT_BASIS && !flag('--legacy-count') ? (Math.abs(n[2]) > Math.abs(n[1]) ? 1 : 2) : Math.abs(n[0]) > Math.abs(n[2]) ? 1 : 2);

async function slide() {
  const ref = new Solver();
  ref.gravity = -10;
  new Rigid(ref, sizeUp([40, 40, 1]), 0, 0.5, sw([0, 0, -0.5]));
  new Rigid(ref, sizeUp([6, 6, 0.2]), 5, 0.5, sw([0, 0, 0.1]));
  const heading = Math.PI / 6, yaw = Math.PI / 6;
  const b = new Rigid(ref, sizeUp([0.5, 0.3, 0.4]), 1, 0.5, sw([0, 0, 0.2 + 0.19 - 0.01]), sw([3 * Math.cos(heading), 3 * Math.sin(heading), 0]));
  b.positionAng.set(swq([0, 0, Math.sin(yaw / 2), Math.cos(yaw / 2)]));
  let end = new Float32Array();
  await run(ref, 60, (d) => { end = d!.slice(); }, 1, { up: yUp ? [0, 1, 0] : REF_UP });
  const p = unsw(end.subarray(2 * BODY_FLOATS, 2 * BODY_FLOATS + 3));
  const q = end.subarray(2 * BODY_FLOATS + 4, 2 * BODY_FLOATS + 8);
  const qz = yUp ? [q[0], -q[2], q[1], q[3]] : [...q];
  const turned = 2 * Math.atan2(qz[2], qz[3]) - yaw;
  console.log(`slide (${mode}, ${yUp ? 'y' : 'z'} up): ${Math.hypot(p[0], p[1]).toFixed(4)} m in 1 s, ${(((Math.atan2(p[1], p[0]) - heading) * 180) / Math.PI).toFixed(3)}° off its heading, turned ${((turned * 180) / Math.PI).toFixed(3)}°`);
}

async function stop() {
  // A box set down sliding at v along `heading` from the basis's x axis on a floor (fixed, or a dynamic slab with
  // --slab, whose turned face supplies a noisy normal); its stopping distance against v² / (2 μ g)
  const v = +arg('--v', '3'), mu = +arg('--mu', '0.5'), g = 10;
  const rows: string[] = [];
  for (const deg of arg('--headings', '0,22.5,45').split(',').map(Number)) {
    const heading = (deg * Math.PI) / 180;
    const ref = new Solver();
    ref.gravity = -g;
    new Rigid(ref, sizeUp([40, 40, 1]), 0, mu, sw([0, 0, -0.5]));
    const slab = flag('--slab');
    if (slab) new Rigid(ref, sizeUp([12, 12, 0.2]), 50, mu, sw([0, 0, 0.1 - 0.01]));
    const base = slab ? 0.2 - 0.01 : 0;
    const yaw = (+arg('--yaw', '0') * Math.PI) / 180;
    const b = new Rigid(ref, sizeUp([0.4, 0.4, 0.4]), 1, mu, sw([0, 0, base + 0.2 - 0.01]), sw([v * Math.cos(heading), v * Math.sin(heading), 0]));
    b.positionAng.set(swq([0, 0, Math.sin(yaw / 2), Math.cos(yaw / 2)]));
    const i = slab ? 2 : 1;
    let end = new Float32Array(), t = 0;
    await run(ref, +arg('--steps', '90'), (d, step) => { end = d!.slice(); if (!t && speed(d!, i) < 1e-3) t = step; }, 1, { up: yUp ? [0, 1, 0] : REF_UP, gravity: -g });
    const p = unsw(end.subarray(i * BODY_FLOATS, i * BODY_FLOATS + 3));
    const dist = Math.hypot(p[0], p[1]), off = ((Math.atan2(p[1], p[0]) - heading) * 180) / Math.PI;
    rows.push(`${deg}°: ${dist.toFixed(4)} m (${((dist / ((v * v) / (2 * mu * g)) - 1) * 100).toFixed(2)}% from theory), ${off.toFixed(3)}° off heading, stopped at step ${t || '-'}`);
  }
  console.log(`stop (${mode}${flag('--ref-options') ? ', reference options' : ''}, ${yUp ? 'y' : 'z'} up${flag('--slab') ? ', on a dynamic slab' : ''}, basis ${UP_AWARE_CONTACT_BASIS ? 'up-aware' : 'orthonormal()'}) at ${v} m/s, μ ${mu}, theory ${((v * v) / (2 * mu * g)).toFixed(4)} m: ${rows.join('; ')}`);
}

async function fused() {
  // The 1,000-box dense drop of scripts/sleep-s2b.ts (pile(): 10 × 10 × 10 boxes of 0.8-1 × 0.8-1 × 0.6 m), reference
  // only: its deepest contact and how many are deeper than 0.1 m, each second
  if (mode === 'gpu') throw new Error('fused reads the reference manifolds: --mode ref or f32');
  const ref = new Solver();
  new Rigid(ref, [200, 200, 1], 0, 0.5, [0, 0, 0]);
  let state = 1;
  const rnd = (): number => ((state = (state * 1664525 + 1013904223) >>> 0) / 2 ** 32) * 2 - 1;
  for (let k = 0; k < 10; k++) for (let j = 0; j < 10; j++) for (let i = 0; i < 10; i++) {
    const b = new Rigid(ref, [0.8 + 0.2 * rnd(), 0.8 + 0.2 * rnd(), 0.6], 1, 0.5, [i * 1.2 + 0.2 * rnd(), j * 1.2 + 0.2 * rnd(), 1 + k * 0.9]);
    const a = 0.3 * rnd();
    b.positionAng.set([0, 0, Math.sin(a / 2), Math.cos(a / 2)]);
  }
  const xA = vec3(), xB = vec3();
  const depths = () => {
    const out: number[] = [];
    for (const f of ref.forces) {
      if (!(f instanceof Manifold)) continue;
      for (const c of f.contacts) {
        transform(xA, f.bodyA!.positionLin, f.bodyA!.positionAng, c.rA);
        transform(xB, f.bodyB.positionLin, f.bodyB.positionAng, c.rB);
        out.push(-(f.basis[0] * (xA[0] - xB[0]) + f.basis[1] * (xA[1] - xB[1]) + f.basis[2] * (xA[2] - xB[2])));
      }
    }
    return out;
  };
  const rows: string[] = [];
  let top = 0;
  await run(ref, +arg('--seconds', '6') * 60 * per60, (d, step) => {
    for (let i = 1; i < ref.bodies.length; i++) top = Math.max(top, speed(d!, i));
    if (step % (60 * per60) === 0) {
      const ds = depths();
      rows.push(`${step / (60 * per60)} s: deepest ${Math.max(...ds).toFixed(3)} m, ${ds.filter((x) => x > 0.1).length} deeper than 0.1 m`);
    }
  });
  console.log(`fused (${mode}${arg('--refopts', '')}), 1,000 boxes: ${rows.join('; ')}; fastest ${top.toFixed(2)} m/s`);
}

async function stack() {
  if (mode !== 'gpu') throw new Error('stack counts the GPU contact basis: --mode gpu');
  if (!device) throw new Error(`GPU unavailable: ${skip}`);
  const N = 10;
  const ref = new Solver();
  new Rigid(ref, sizeUp([40, 40, 1]), 0, 0.5, sw([0, 0, -0.5]));
  for (let i = 0; i < N; i++) {
    const a = ((17 * Math.PI) / 180) * i;
    new Rigid(ref, sizeUp([0.5, 0.5, 0.5]), 1, 0.5, sw([0, 0, 0.25 + 0.5 * i])).positionAng.set(swq([0, 0, Math.sin(a / 2), Math.cos(a / 2)]));
  }
  const start = ref.bodies.map((b) => unsw(b.positionLin));
  const gpu = new GpuSolver3D(device, ref, { spatialSort: false });
  Object.assign(gpu.params, gpuParams3D(), { up: yUp ? [0, 1, 0] : REF_UP });
  const last = new Map<string, number>();
  let flips = 0, samples = 0;
  try {
    for (let s = 0; s < 600; s++) {
      gpu.step();
      for (const c of await gpu.readContactList()) {
        const key = `${c.a}-${c.b}`, br = branch(c.normal), l = last.get(key);
        if (l && l !== br) flips++;
        last.set(key, br);
        samples++;
      }
    }
    const d = await gpu.readBodies();
    let drift = 0;
    for (let i = 1; i <= N; i++) { const p = unsw(d.subarray(i * BODY_FLOATS, i * BODY_FLOATS + 3)); drift = Math.max(drift, Math.hypot(p[0] - start[i][0], p[1] - start[i][1])); }
    console.log(`stack (gpu, ${yUp ? 'y' : 'z'} up, contact basis ${UP_AWARE_CONTACT_BASIS ? 'up-aware' : 'orthonormal()'}${flag('--legacy-count') ? ', counted as orthonormal()' : ''}): ${flips} branch changes in ${samples} contact samples; drift at most ${drift.toExponential(2)} m`);
  } finally {
    gpu.destroy();
  }
}

/** The WC-6 first-run pour through World (y up, or `--z-up`): `--n` bodies, half 0.1 m hulls of four shapes (`--hull`
 *  only that shape, `--only-hulls` no boxes), half 0.12-0.2 m boxes, at dt 1 / `--hz` (default 60) for `--seconds`, read
 *  every 1/6 s (or `--per` steps). Lost (as \`pour\`): at any read, a centre 0.2 m past a wall's plane, faster than
 *  15 m/s or not finite. Prints the first non-finite read. */
async function world() {
  if (!device) throw new Error(`GPU unavailable: ${skip}`);
  const N = +arg('--n', '4096'), half = 4, dt = 1 / +arg('--hz', '60'), zUp = flag('--z-up');
  const only = arg('--hull', ''), onlyHulls = flag('--only-hulls');
  const up = (v: V): [number, number, number] => (zUp ? [v[0], v[1], v[2]] : [v[0], v[2], -v[1]]);
  const upq = (q: V): [number, number, number, number] => (zUp ? [q[0], q[1], q[2], q[3]] : [q[0], q[2], -q[1], q[3]]);
  const { World } = await import('../src/lib/index.ts');
  const w = await World.create({ device, maxBodies: N + 8, dt, gravity: up([0, 0, -9.81]), ...JSON.parse(arg('--world', '{}')) });
  Object.assign(w.solver.params, JSON.parse(arg('--params', '{}')));
  try {
    for (const a of [0, 1, 2]) for (const s of [-1, 1]) {
      const size: [number, number, number] = [2 * half + 2, 2 * half + 2, 2 * half + 2]; size[a] = 1;
      const position: [number, number, number] = [0, 0, 0]; position[a] = s * (half + 0.5);
      w.addBox({ size, position, fixed: true, friction: 0.4 });
    }
    const names = Object.keys(hullPoints()).filter((n) => !only || n === only);
    const shapes = names.map((n) => hullOf(n, +arg('--hull-scale', '0.1')));
    const rand = random(+arg('--seed', '37'));
    const bodies: { body: Body; kind: string }[] = [];
    for (let k = 0; k < N; k++) {
      const i = k % 16, j = Math.floor(k / 16) % 16, l = Math.floor(k / 256);
      const rotation = upq(axisAngle([rand() - 0.5, rand() - 0.5, rand() - 0.5], Math.PI * rand()));
      const position = up([-1.9 + 0.25 * i + 0.02 * rand(), -1.9 + 0.25 * j + 0.02 * rand(), -1.9 + 0.36 * l]);
      const velocity = up([3 * (rand() - 0.5), 3 * (rand() - 0.5), -2]);
      if (onlyHulls || k % 2 === 1) {
        const si = (onlyHulls ? k : k >> 1) % shapes.length;
        bodies.push({ body: w.addHull({ shape: shapes[si], position, rotation, velocity, friction: 0.4 })!, kind: `${names[si]} hull` });
      } else {
        const size = up([0.12 + 0.08 * rand(), 0.12 + 0.08 * rand(), 0.12 + 0.08 * rand()]).map(Math.abs) as [number, number, number];
        bodies.push({ body: w.addBox({ size, position, rotation, velocity, friction: 0.4 })!, kind: 'box' });
      }
    }
    const per = +arg('--per', String(Math.round(1 / 6 / dt))), reads = Math.round((+arg('--seconds', '5') / dt) / per);
    const lost = new Map<number, string>();
    let top = 0, firstNonFinite = '';
    for (let r = 1; r <= reads; r++) {
      for (let k = 0; k < per; k++) w.step();
      await w.read();
      bodies.forEach(({ body, kind }, i) => {
        const out = Math.max(...body.position.map(Math.abs)), v = Math.hypot(...body.velocity);
        if ((!(out < half + 0.2) || !(v < 15)) && !lost.has(i)) lost.set(i, `read ${r}: body ${i} (${kind}) at ${body.position.map((x) => x.toFixed(2))}, ${v.toFixed(1)} m/s`);
        if (!firstNonFinite && ![...body.position, ...body.velocity].every(Number.isFinite)) firstNonFinite = `read ${r} (step ${r * per}): body ${i} (${kind}) at ${body.position.map((x) => x.toFixed(2))}`;
        if (Number.isFinite(v)) top = Math.max(top, v);
      });
    }
    console.log(`world pour (${zUp ? 'z' : 'y'} up, dt 1/${Math.round(1 / dt)}, seed ${arg('--seed', '37')}${only ? `, ${only} only` : ''}${onlyHulls ? ', hulls only' : ''}${arg('--params', '')}${arg('--world', '')}): ${lost.size} of ${N} lost, fastest ${top.toExponential(2)} m/s${firstNonFinite ? `; first non-finite at ${firstNonFinite}` : ''}`);
    for (const line of [...lost.values()].slice(0, +arg('--show', '0'))) console.log(`  ${line}`);
  } finally {
    w.destroy();
  }
}

const cases: Record<string, () => Promise<void>> = { pour, drop, hit, slap, slide, stack, stop, fused, world };
if (!cases[which]) throw new Error(`contact-stability: one of ${Object.keys(cases).join(', ')}`);
await cases[which]();
