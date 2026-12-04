// Hull contacts on a box floor against exact geometry, tetrahedra against their bounding boxes, and the zero-gap
// contact tie (STE-3702; docs/FINDINGS.md 2026-12-04 "Hull face contacts drop vertices"). z up, a box floor with its
// top at 0. The CPU reference has no hull narrowphase: it collides a hull as its bounding box (../src/avbd3d/shapes.ts).
//
//   node --experimental-transform-types scripts/hull-vertices.ts <case> [--hull-vertices]
//
//   manifold  each of the four hull shapes of tests-gpu/poly-oracle.ts (0.1 m) at 200 random rotations, its lowest
//             vertex 2 mm and 3 cm into the floor: one GPU step's contacts against its vertices behind the floor's top
//             (missed, contacts elsewhere, C0 against depth + margin, normal). `--hull-vertices` turns the option on.
//   cube      a box-shaped hull on the GPU against the reference's box of the same size (60 rotations, resting 2 mm
//             and striking at 3 m/s 3 cm deep): point count, points, normal and C0 of one step's manifold.
//   drop      the 0.1 m tetrahedron of scripts/contact-stability.ts `drop --hull tetrahedron --v 3` (40 drops, seed 3)
//             on the GPU, and its bounding box (the reference's view of it, at its mass and moments) in the reference
//             and on the GPU: deepest point during the run and at its end, centres below the floor's top, after
//             `--steps` (90: the drop case's 1.5 s).
//   tie       a box, a sphere and a lying capsule placed exactly touching floors of five thicknesses: whether the
//             first step finds a contact in the reference and on the GPU, and the gap each precision computes.
//
// The mixed pour is scripts/contact-stability.ts `pour --hulls [--n 256] --every-step [--hull-vertices]`.
// M4 Max numbers in FINDINGS; nothing here is a claim for other hardware.

import { device, skip } from '../tests-gpu/device.ts';
import { hullOf, hullPoints } from '../tests-gpu/poly-oracle.ts';
import { Solver } from '../src/avbd3d/ref/solver.ts';
import { Rigid } from '../src/avbd3d/ref/body.ts';
import { Capsule } from '../src/avbd3d/ref/capsule.ts';
import { Manifold } from '../src/avbd3d/ref/manifold.ts';
import { hull } from '../src/avbd3d/shapes.ts';
import { convexHull, type HullShape } from '../src/avbd3d/hull.ts';
import { GpuSolver3D, gpuParams3D, REF_UP } from '../src/avbd3d/gpu/solver.ts';
import { BODY_FLOATS, CONTACT_WORDS, K_RB } from '../src/avbd3d/gpu/layout.ts';
import { random } from '../tests/helpers/meshes.ts';

type V = number[];
const which = process.argv[2] ?? '';
const arg = (k: string, d: string) => { const i = process.argv.indexOf(k); return i > 0 ? process.argv[i + 1] : d; };
const vertices = process.argv.includes('--hull-vertices');
const unit = (a: V) => { const n = Math.hypot(a[0], a[1], a[2]); return a.map((x) => x / n); };
const axisAngle = (axis: V, a: number) => { const u = unit(axis); const s = Math.sin(a / 2); return [u[0] * s, u[1] * s, u[2] * s, Math.cos(a / 2)]; };
const turn = (q: V, v: V) => {
  const [x, y, z, w] = q;
  const t = [2 * (y * v[2] - z * v[1]), 2 * (z * v[0] - x * v[2]), 2 * (x * v[1] - y * v[0])];
  return [v[0] + w * t[0] + (y * t[2] - z * t[1]), v[1] + w * t[1] + (z * t[0] - x * t[2]), v[2] + w * t[2] + (x * t[1] - y * t[0])];
};
const dist = (a: V, b: V) => Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);
const vertex = (shape: HullShape, k: number) => [...shape.vertices.subarray(3 * k, 3 * k + 3)];
const corners = (s: V) => { const o: V[] = []; for (const x of [-1, 1]) for (const y of [-1, 1]) for (const z of [-1, 1]) o.push([x * s[0] / 2, y * s[1] / 2, z * s[2] / 2]); return o; };
const median = (a: number[]) => [...a].sort((x, y) => x - y)[a.length >> 1];
function gpuDevice(): GPUDevice {
  if (!device) throw new Error(`GPU unavailable: ${skip}`);
  return device;
}

/** One GPU step (no gravity, no iterations) of a reference scene: its contacts with their normal-row C0. */
async function contactsOf(ref: Solver) {
  const gpu = new GpuSolver3D(gpuDevice(), ref, { spatialSort: false, hullVertexContacts: vertices });
  Object.assign(gpu.params, gpuParams3D(), { up: REF_UP, gravity: 0, iterations: 0 });
  gpu.step();
  const list = await gpu.readContactList();
  // C0 of the normal row is K_RB.w, which GpuContact leaves out: the contact buffer this step wrote, in the same order
  const counters = await gpu.readCounters();
  const internal = gpu as unknown as { read(b: GPUBuffer, bytes: number): Promise<ArrayBuffer>; storage: { contactBuffers: GPUBuffer[]; parity: number } };
  const raw = new Float32Array(await internal.read(internal.storage.contactBuffers[1 - internal.storage.parity], counters.contacts * CONTACT_WORDS * 4));
  gpu.destroy();
  return list.map((c, i) => ({ ...c, C0: raw[i * CONTACT_WORDS + K_RB + 3] }));
}

async function manifold() {
  const rand = random(11);
  for (const [name, points] of Object.entries(hullPoints())) {
    const shape = hullOf(points, 0.1);
    const nv = shape.vertices.length / 3;
    let poses = 0, missed = 0, missedPoses = 0, deepestMissed = 0, capped = 0, stray = 0, worstC0 = 0, worstNormal = 0;
    for (let t = 0; t < 200; t++) {
      const q = axisAngle([rand() - 0.5, rand() - 0.5, rand() - 0.5], Math.PI * rand());
      for (const depth of [0.002, 0.03]) {
        const heights = Array.from({ length: nv }, (_, k) => turn(q, vertex(shape, k))[2]);
        const z = -Math.min(...heights) - depth;
        const ref = new Solver();
        new Rigid(ref, [4, 4, 1], 0, 0.4, [0, 0, -0.5]);
        hull(ref, shape, 1, 0.4, [0, 0, z], q);
        const found = await contactsOf(ref);
        poses++;
        const behind = heights.map((h, k) => ({ k, d: h + z })).filter((v) => v.d <= 1e-5);
        if (behind.length > 8) capped++;
        let m = 0;
        for (const v of behind) {
          const hit = found.find((c) => dist(c.rA, vertex(shape, v.k)) < 1e-4);
          if (!hit) { m++; deepestMissed = Math.max(deepestMissed, -v.d); continue; }
          worstC0 = Math.max(worstC0, Math.abs(hit.C0 - (v.d + 0.01)));
          worstNormal = Math.max(worstNormal, dist(hit.normal, [0, 0, 1]));
        }
        if (m) { missed += m; missedPoses++; }
        stray += found.filter((c) => !behind.some((v) => dist(c.rA, vertex(shape, v.k)) < 1e-4)).length;
      }
    }
    console.log(`${name}${vertices ? ' (hullVertexContacts)' : ''}: ${poses} poses; vertices behind the floor missed ${missed} in ${missedPoses} poses (deepest ${deepestMissed.toFixed(4)} m; poses with more than 8 behind ${capped}); contacts elsewhere ${stray}; C0 within ${worstC0.toExponential(2)} m of depth + margin; normal within ${worstNormal.toExponential(2)}`);
  }
}

async function cube() {
  const size = [0.07, 0.075, 0.08];
  const shape = convexHull(corners(size).flat())!;
  const rand = random(11);
  let cases = 0, countDiff = 0, worstPoint = 0, worstNormal = 0, worstC0 = 0, apart = 0, points = 0;
  for (let t = 0; t < 60; t++) {
    const q = t < 3 ? [[0, 0, 0, 1], axisAngle([1, 0, 0], Math.PI / 4), axisAngle([1, 1, 0], 0.9553)][t] : axisAngle([rand() - 0.5, rand() - 0.5, rand() - 0.5], Math.PI * rand());
    for (const [depth, v] of [[0.002, 0], [0.03, 3]]) {
      const low = Math.min(...corners(size).map((c) => turn(q, c)[2]));
      const make = (asHull: boolean) => {
        const r = new Solver();
        r.gravity = 0;
        new Rigid(r, [4, 4, 1], 0, 0.4, [0, 0, -0.5]);
        if (asHull) hull(r, shape, 1, 0.4, [0, 0, -low - depth], q, [0, 0, -v]);
        else new Rigid(r, size, 1, 0.4, [0, 0, -low - depth], [0, 0, -v]).positionAng.set(q);
        return r;
      };
      const seeded = make(true);
      const body = seeded.bodies[1];
      const gpu = (await contactsOf(seeded)).map((c) => ({ w: turn([...body.positionAng], c.rA).map((x, k) => x + body.positionLin[k]), n: c.normal, C0: c.C0 }));
      const ref = make(false);
      const box = ref.bodies[1];
      // Contact points are body-local: both through the step-start pose (the step moves the box)
      const at = [...box.positionLin], turned = [...box.positionAng];
      ref.step();
      const cpu: { w: V; n: V; C0: number }[] = [];
      for (const m of ref.forces) {
        if (!(m instanceof Manifold)) continue;
        const boxIsA = m.bodyA === box;
        for (const c of m.contacts) cpu.push({ w: turn(turned, [...(boxIsA ? c.rA : c.rB)]).map((x, k) => x + at[k]), n: [m.basis[0], m.basis[1], m.basis[2]], C0: c.C0[0] });
      }
      cases++;
      if (gpu.length !== cpu.length) { countDiff++; continue; }
      for (const r of cpu) {
        const g = gpu.reduce((a, b) => (dist(b.w, r.w) < dist(a.w, r.w) ? b : a));
        worstPoint = Math.max(worstPoint, dist(g.w, r.w));
        points++;
        if (dist(g.w, r.w) > 1e-4) { apart++; if (process.argv.includes('--detail')) console.log(`  rotation ${t}, ${depth} m: reference point ${r.w.map((x) => x.toFixed(4))}, nearest GPU point ${g.w.map((x) => x.toFixed(4))}, C0 ${r.C0.toExponential(3)} / ${g.C0.toExponential(3)}`); }
        worstNormal = Math.max(worstNormal, Math.min(dist(g.n, r.n), dist(g.n, r.n.map((x) => -x))));
        worstC0 = Math.max(worstC0, Math.abs(g.C0 - r.C0));
      }
    }
  }
  console.log(`box-shaped hull (GPU) against the reference box: ${cases} cases, ${countDiff} with another point count; nearest point within ${worstPoint.toExponential(2)} m (${apart} of ${points} farther than 0.1 mm), normal ${worstNormal.toExponential(2)}, C0 ${worstC0.toExponential(2)} m`);
}

async function drop() {
  const shape = convexHull([0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1].map((x) => x * 0.1))!;
  const steps = +arg('--steps', '90');
  const lowestOf = (c: V, q: V, asBox: boolean) => Math.min(...(asBox ? corners(shape.size) : Array.from({ length: 4 }, (_, k) => vertex(shape, k))).map((p) => c[2] + turn(q, p)[2]));
  for (const [label, asBox, inRef] of [['tetrahedron, GPU', false, false], ['its bounding box, reference', true, true], ['its bounding box, GPU', true, false]] as const) {
    const rand = random(3);
    const deepest: number[] = [], end: number[] = [];
    let centresBelow = 0;
    for (let t = 0; t < 40; t++) {
      const q = axisAngle([rand() - 0.5, rand() - 0.5, rand() - 0.5], Math.PI * rand());
      const ref = new Solver();
      new Rigid(ref, [4, 4, 1], 0, 0.4, [0, 0, -0.5]);
      if (asBox) {
        const b = new Rigid(ref, shape.size, 1, 0.4, [0, 0, 0.3], [0, 0, -3]);
        b.positionAng.set(q);
        b.mass = shape.volume;
        b.moment.set(shape.moments);
      } else hull(ref, shape, 1, 0.4, [0, 0, 0.3], q, [0, 0, -3]);
      let low = 0, last = 0, centre = 0;
      if (inRef) {
        for (let s = 0; s < steps; s++) {
          ref.step();
          const b = ref.bodies[1];
          last = lowestOf([...b.positionLin], [...b.positionAng], asBox);
          low = Math.min(low, last);
          centre = b.positionLin[2];
        }
      } else {
        const gpu = new GpuSolver3D(gpuDevice(), ref, { spatialSort: false, overflowGuard: 'hold', hullVertexContacts: vertices });
        Object.assign(gpu.params, gpuParams3D(), { up: REF_UP, gravity: ref.gravity });
        for (let s = 0; s < steps; s++) {
          gpu.step();
          gpu.adapt(await gpu.readCounters());
          const d = await gpu.readBodies();
          const o = gpu.gpuIndex(1) * BODY_FLOATS;
          last = lowestOf([d[o], d[o + 1], d[o + 2]], [d[o + 4], d[o + 5], d[o + 6], d[o + 7]], asBox);
          low = Math.min(low, last);
          centre = d[o + 2];
        }
        gpu.destroy();
      }
      deepest.push(low);
      end.push(last);
      if (centre < 0) centresBelow++;
    }
    console.log(`drop at 3 m/s, ${steps} steps, 40 drops, ${label}${vertices && !inRef ? ' (hullVertexContacts)' : ''}: deepest point during the run median ${median(deepest).toFixed(4)} m, deeper than 5 cm ${deepest.filter((x) => x < -0.05).length}; at the end median ${median(end).toFixed(4)} m, deeper than 2 cm ${end.filter((x) => x < -0.02).length}, through the floor ${end.filter((x) => x < -1).length}; centre below the floor's top ${centresBelow}`);
  }
}

async function tie() {
  const f32 = Math.fround;
  for (const shape of ['box', 'sphere', 'capsule']) for (const half of [0.5, 0.35, 0.3, 0.7, 0.45]) {
    const low = shape === 'capsule' ? 0.1 : 0.2;
    const make = () => {
      const s = new Solver();
      new Rigid(s, [10, 10, 2 * half], 0, 0.5, [0, 0, -half]);
      if (shape === 'box') new Rigid(s, [0.4, 0.4, 0.4], 1, 0.5, [0, 0, low]);
      else if (shape === 'sphere') new Capsule(s, 0.2, 0, 1, 0.5, [0, 0, low]);
      else new Capsule(s, 0.1, 0.2, 1, 0.5, [0, 0, low]);
      return s;
    };
    const ref = make();
    ref.step();
    let inRef = 0;
    for (const m of ref.forces) inRef += (m as unknown as { contacts?: unknown[] }).contacts?.length ?? 0;
    const gpu = new GpuSolver3D(gpuDevice(), make(), {});
    gpu.step();
    const onGpu = (await gpu.readContactList()).length;
    gpu.destroy();
    // The gap each precision computes in the floor's frame: (centre − floor centre) − half − radius
    const g64 = (low + half) - half - low;
    const g32 = f32(f32(f32(low) + f32(half)) - f32(half)) - f32(low);
    console.log(`${shape} placed touching a floor ${2 * half} m thick: reference ${inRef} contacts (f64 gap ${g64.toExponential(2)} m), GPU ${onGpu} (f32 gap ${g32.toExponential(2)} m)`);
  }
}

const cases: Record<string, () => Promise<void>> = { manifold, cube, drop, tie };
if (!cases[which]) throw new Error(`hull-vertices: case ${which}? (${Object.keys(cases).join(', ')})`);
await cases[which]();
